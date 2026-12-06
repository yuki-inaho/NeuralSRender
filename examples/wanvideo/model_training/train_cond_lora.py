from ast import parse
from email.mime import audio
from unittest import skip
from numpy import add, save
import torch, os, argparse, accelerate, warnings
from diffsynth.core import UnifiedDataset, load_state_dict
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video_contlora import (
    CG_BEAUTY_INPUT_NAME,
    CG_BEAUTY_PROJECTION_NAME,
    CG_BEAUTY_REQUIRED_CONDITIONS,
    WanVideoPipeline,
    ModelConfig,
)
from diffsynth.diffusion import *
from diffsynth.diffusion.runner import launch_training_task_with_tensorboard, launch_data_process_task
from diffsynth.diffusion.logger import TensorboardLogger
os.environ["TOKENIZERS_PARALLELISM"] = "false"


_CG_BEAUTY_TRAINABLE_MODEL = f"dit.{CG_BEAUTY_PROJECTION_NAME}"
_CG_BEAUTY_PROJECTION_WEIGHT = f"{CG_BEAUTY_PROJECTION_NAME}.weight"
# Native checkpoints may still store the full pipeline wrapper because the CLI
# used to drop --remove_prefix_in_ckpt.  Only this exact wrapper is normalized;
# bare published LoRA keys are left untouched.
_CG_BEAUTY_CHECKPOINT_PREFIX = "pipe.dit."
_CG_BEAUTY_FORBIDDEN_EXTRA_INPUTS = (
    # The FlowMatch target is only the input_video lane; these fields either
    # overwrite it or derive an RGB reference frame from the training target.
    "input_video",
    "input_image",
    "end_image",
    "reference_image",
    "vace_reference_image",
)
_CG_BEAUTY_LORA_TOKENS = ("lora_A", "lora_B", "lora_down", "lora_up")
_CG_BEAUTY_ALLOWED_EXTRA_INPUTS = frozenset(
    CG_BEAUTY_REQUIRED_CONDITIONS + (CG_BEAUTY_INPUT_NAME, "name", "type")
)


def _strip_cg_beauty_checkpoint_prefix(key):
    if key.startswith(_CG_BEAUTY_CHECKPOINT_PREFIX):
        return key[len(_CG_BEAUTY_CHECKPOINT_PREFIX):]
    return key


def _normalized_first_frame_prob(enable_cg_beauty, replace_first_frame_prob):
    """F-RGB cannot use the optional first-frame teacher replacement."""
    if enable_cg_beauty and replace_first_frame_prob == 0:
        return None
    return replace_first_frame_prob


def _frames_share_underlying_data(a, b):
    """Detect reused frame objects/buffers without comparing pixel values."""
    if a is b:
        return True
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.shape == b.shape and a.data_ptr() == b.data_ptr()
    try:
        import numpy as np
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            return np.shares_memory(a, b)
    except Exception:
        pass
    image_a = getattr(a, "im", None)
    image_b = getattr(b, "im", None)
    return image_a is not None and image_a is image_b


def _validate_cg_beauty_training_options(
    enable_cg_beauty,
    extra_inputs,
    replace_first_frame_prob,
):
    """Enforce the explicit, independent CG-beauty training contract."""
    if CG_BEAUTY_INPUT_NAME in extra_inputs and not enable_cg_beauty:
        raise ValueError(
            f"`{CG_BEAUTY_INPUT_NAME}` was requested in --extra_inputs; "
            "pass --enable_cg_beauty to construct the F-RGB projection"
        )
    if not enable_cg_beauty:
        return

    missing = [
        name for name in CG_BEAUTY_REQUIRED_CONDITIONS if name not in extra_inputs
    ]
    if missing:
        raise ValueError(
            "F-RGB cg_beauty training requires all five G-buffer conditions; "
            "missing from --extra_inputs: " + ", ".join(missing)
        )
    if CG_BEAUTY_INPUT_NAME not in extra_inputs:
        raise ValueError(
            f"F-RGB training requires the independent `{CG_BEAUTY_INPUT_NAME}` "
            "clip in --extra_inputs; it is never derived from the training target"
        )

    forbidden = [
        name for name in _CG_BEAUTY_FORBIDDEN_EXTRA_INPUTS if name in extra_inputs
    ]
    if forbidden:
        raise ValueError(
            "F-RGB training must not use teacher-derived/teacher-overwriting "
            "extra inputs: " + ", ".join(forbidden)
        )

    unexpected = sorted(set(extra_inputs) - _CG_BEAUTY_ALLOWED_EXTRA_INPUTS)
    if unexpected:
        raise ValueError(
            "F-RGB training accepts only the five G-buffer conditions plus "
            f"`{CG_BEAUTY_INPUT_NAME}` (and optional name/type); unexpected "
            "extra inputs: " + ", ".join(unexpected)
        )
    if replace_first_frame_prob not in (None, 0):
        raise ValueError(
            "F-RGB training rejects replace_first_frame_prob because it derives "
            "a condition from the training target"
        )


def build_additional_model_configs(args, extra_inputs):
    """Build the single config source consumed by the hosted pipeline loader."""
    extra_video_inputs = [x for x in extra_inputs if x.endswith("_video")]
    return {
        "additional_cond_num": len(extra_video_inputs),
        "no_clip": args.no_clip,
        "drop_all_cond_prob": args.drop_all_cond_prob,
        "drop_basecolor_cond_prob": args.drop_basecolor_cond_prob,
        "drop_other_cond_prob": args.drop_other_cond_prob,
        "inject_noise_strenghth": args.inject_noise_strenghth,
        "replace_first_frame_prob": _normalized_first_frame_prob(
            args.enable_cg_beauty, args.replace_first_frame_prob
        ),
        "enable_cg_beauty": bool(args.enable_cg_beauty),
    }


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        additional_model_configs: dict = {},
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True
        
        # Multi-condition training configs
        self.additonal_cond_num = additional_model_configs.get("additional_cond_num", None)
        self.no_clip = additional_model_configs.get("no_clip", False)
        self.drop_all_cond_prob = additional_model_configs.get("drop_all_cond_prob", None)
        self.drop_basecolor_cond_prob = additional_model_configs.get("drop_basecolor_cond_prob", None)
        self.drop_other_cond_prob = additional_model_configs.get("drop_other_cond_prob", None)
        self.inject_noise_strenghth = additional_model_configs.get("inject_noise_strenghth", None)
        self.enable_cg_beauty = bool(additional_model_configs.get("enable_cg_beauty", False))
        self.replace_first_frame_prob = _normalized_first_frame_prob(
            self.enable_cg_beauty,
            additional_model_configs.get("replace_first_frame_prob", None),
        )
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []

        _validate_cg_beauty_training_options(
            self.enable_cg_beauty,
            self.extra_inputs,
            self.replace_first_frame_prob,
        )
        if self.enable_cg_beauty:
            if trainable_models not in (None, "", _CG_BEAUTY_TRAINABLE_MODEL):
                raise ValueError(
                    "F-RGB training enables only "
                    f"`{_CG_BEAUTY_TRAINABLE_MODEL}` plus the active LoRA; "
                    f"got --trainable_models={trainable_models!r}"
                )
            if lora_base_model != "dit":
                raise ValueError(
                    "F-RGB training requires --lora_base_model dit so only the "
                    "active real LoRA is updated alongside the projection"
                )
            if preset_lora_path is not None and preset_lora_model != "dit":
                raise ValueError(
                    "F-RGB training loads the G1 preset into `dit` only; "
                    f"got --preset_lora_model={preset_lora_model!r}"
                )
        effective_trainable_models = (
            _CG_BEAUTY_TRAINABLE_MODEL if self.enable_cg_beauty else trainable_models
        )

        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = None
        audio_processor_config = None

        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config, additional_model_configs=additional_model_configs, redirect_common_files=False)

        if self.enable_cg_beauty and self.pipe.cg_beauty_projection is None:
            raise ValueError(
                "F-RGB requested but the hosted pipeline did not construct "
                f"`{CG_BEAUTY_PROJECTION_NAME}`"
            )

        # The G1 preset is applied exactly once inside
        # switch_pipe_to_training_mode, after freezing and before adding the
        # active LoRA. Loading it here as well would fuse it twice.
        self.pipe = self.split_pipeline_units(task, self.pipe, effective_trainable_models, lora_base_model)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, effective_trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task, additonal_cond_num=self.additonal_cond_num,
        )

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train_2lr": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary

        total_params = sum(p.numel() for p in self.pipe.parameters())

        trainable_params = sum(p.numel() for p in self.pipe.parameters() if p.requires_grad)

        print(f"Trainable models: {effective_trainable_models}")
        print(f"Total Parameters: {total_params}")
        print(f"Trainable Parameters: {trainable_params}")
        print(f"Trainable Ratio: {trainable_params / total_params:.4f}")

    

    
    def switch_pipe_to_training_mode(
        self,
        pipe,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        task="sft", additonal_cond_num=None
    ):
        if self.enable_cg_beauty:
            # F-RGB trains the dedicated projection plus the active LoRA only.
            trainable_models = _CG_BEAUTY_TRAINABLE_MODEL

        # Scheduler
        pipe.scheduler.set_timesteps(1000, training=True)

        # Freeze untrainable models
        pipe.freeze_except([] if trainable_models is None else trainable_models.split(","))
        
        # Preset LoRA (the one and only G1 application)
        if preset_lora_path is not None:
            if preset_lora_model is None:
                raise ValueError("preset_lora_path requires preset_lora_model")
            preset_target = getattr(pipe, preset_lora_model)
            if preset_target is None:
                raise ValueError(
                    f"preset LoRA target `{preset_lora_model}` is not present in the pipeline"
                )
            if additonal_cond_num is None:
                pipe.load_lora(preset_target, preset_lora_path)
            else:
                pipe.load_lora_and_patch_embedding(preset_target, preset_lora_path)
        
        # FP8
        # FP8 relies on a model-specific memory management scheme.
        # It is delegated to the subclass.
        
        # Add LoRA to the base models
        if lora_base_model is not None and not task.endswith(":data_process"):
            if (not hasattr(pipe, lora_base_model)) or getattr(pipe, lora_base_model) is None:
                print(f"No {lora_base_model} models in the pipeline. We cannot patch LoRA on the model. If this occurs during the data processing stage, it is normal.")
                return
            model = self.add_lora_to_model(
                getattr(pipe, lora_base_model),
                target_modules=lora_target_modules.split(","),
                lora_rank=lora_rank,
                upcast_dtype=pipe.torch_dtype,
            )
            if lora_checkpoint is not None:
                if self.enable_cg_beauty:
                    self._load_cg_beauty_lora_checkpoint(pipe, model, lora_checkpoint)
                else:
                    state_dict = load_state_dict(lora_checkpoint)
                    state_dict = self.mapping_lora_state_dict(state_dict)
                    load_result = model.load_state_dict(state_dict, strict=False)
                    print(f"LoRA checkpoint loaded: {lora_checkpoint}, total {len(state_dict)} keys")
                    if len(load_result[1]) > 0:
                        print(f"Warning, LoRA key mismatch! Unexpected keys in LoRA checkpoint: {load_result[1]}")
            setattr(pipe, lora_base_model, model)

        pipe.activate_module([] if trainable_models is None else trainable_models.split(","))
        if self.enable_cg_beauty and not task.endswith(":data_process"):
            self._assert_cg_beauty_trainables(pipe)


    @staticmethod
    def _is_cg_beauty_lora_key(key):
        return any(token in key for token in _CG_BEAUTY_LORA_TOKENS) or key.endswith(".alpha")


    def _load_cg_beauty_lora_checkpoint(self, pipe, model, lora_checkpoint):
        """Load the G2/F-RGB checkpoint into the active LoRA and projection.

        Adapter-only checkpoints keep the fresh zero projection.  When the
        checkpoint carries ``cg_beauty_projection.weight`` it is restored only
        after an exact shape/dtype match; the projection stays zero otherwise.
        """
        state_dict = load_state_dict(lora_checkpoint)
        if not isinstance(state_dict, dict):
            raise ValueError(
                f"F-RGB LoRA checkpoint must contain a state dict: {lora_checkpoint}"
            )
        normalized = {}
        for key, value in state_dict.items():
            normalized[_strip_cg_beauty_checkpoint_prefix(key)] = value

        projection = getattr(model, CG_BEAUTY_PROJECTION_NAME, None)
        projection_tensor = None
        lora_state = {}
        unexpected = []
        for key, value in normalized.items():
            if key == _CG_BEAUTY_PROJECTION_WEIGHT:
                if projection_tensor is not None:
                    raise ValueError(
                        f"F-RGB checkpoint contains duplicate `{key}` entries"
                    )
                projection_tensor = value
            elif self._is_cg_beauty_lora_key(key):
                lora_state[key] = value
            else:
                unexpected.append(key)
        if unexpected:
            raise ValueError(
                "F-RGB LoRA checkpoint contains unsupported keys: "
                + ", ".join(sorted(unexpected)[:8])
            )

        if projection_tensor is not None:
            if projection is None:
                raise ValueError(
                    "F-RGB checkpoint contains the projection weight but the "
                    "pipeline has no cg_beauty projection"
                )
            reference = projection.weight
            if not isinstance(projection_tensor, torch.Tensor):
                raise ValueError("cg_beauty_projection.weight must be a tensor")
            if tuple(projection_tensor.shape) != tuple(reference.shape):
                raise ValueError(
                    "cg_beauty_projection.weight shape mismatch: checkpoint "
                    f"{tuple(projection_tensor.shape)} vs model {tuple(reference.shape)}"
                )
            if projection_tensor.dtype != reference.dtype:
                raise ValueError(
                    "cg_beauty_projection.weight dtype mismatch: checkpoint "
                    f"{projection_tensor.dtype} vs model {reference.dtype}"
                )
            if not projection_tensor.is_floating_point():
                raise ValueError("cg_beauty_projection.weight must be floating point")

        loader = pipe.lora_loader(torch_dtype=pipe.torch_dtype, device=pipe.device)
        lora = self.mapping_lora_state_dict(loader.convert_state_dict(lora_state))
        active_lora = {
            name for name, param in model.named_parameters()
            if param.requires_grad and ("lora_A" in name or "lora_B" in name)
        }
        if not active_lora:
            raise ValueError("F-RGB checkpoint loading found no active LoRA keys")
        missing = sorted(active_lora - set(lora))
        if missing:
            raise ValueError(
                f"F-RGB LoRA checkpoint is missing {len(missing)} active LoRA "
                f"keys, first: {missing[0]}"
            )
        unexpected_lora = sorted(set(lora) - set(model.state_dict()))
        if unexpected_lora:
            raise ValueError(
                "F-RGB LoRA checkpoint has LoRA keys that do not match the model: "
                + ", ".join(unexpected_lora[:8])
            )

        load_result = model.load_state_dict(lora, strict=False)
        if load_result[1]:
            raise ValueError(
                "F-RGB LoRA checkpoint has unexpected model keys: "
                + ", ".join(load_result[1][:8])
            )
        if projection_tensor is not None:
            with torch.no_grad():
                projection.weight.copy_(projection_tensor)
        print(
            f"F-RGB LoRA checkpoint loaded: {lora_checkpoint}, "
            f"{len(lora)} LoRA keys, projection="
            f"{'restored' if projection_tensor is not None else 'fresh-zero'}"
        )


    def _assert_cg_beauty_trainables(self, pipe):
        projection_name = f"dit.{_CG_BEAUTY_PROJECTION_WEIGHT}"
        projection = pipe.cg_beauty_projection
        if projection is None:
            raise ValueError("F-RGB training has no cg_beauty projection")
        if not projection.weight.requires_grad:
            raise ValueError("F-RGB cg_beauty projection weight is frozen")

        lora_names = []
        unexpected = []
        for name, param in pipe.named_parameters():
            if not param.requires_grad:
                continue
            if name == projection_name:
                continue
            if ".lora_A." in name or ".lora_B." in name:
                lora_names.append(name)
                continue
            unexpected.append(name)
        if unexpected:
            raise ValueError(
                "F-RGB training must freeze the VAE and base DiT/G1; unexpected "
                "trainable parameters: " + ", ".join(unexpected[:8])
            )
        if not lora_names:
            raise ValueError("F-RGB training requires an active real LoRA")


    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared
    
    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
            "additonal_cond_num": self.additonal_cond_num,
            "no_clip": self.no_clip,
            "drop_all_cond_prob": self.drop_all_cond_prob,
            "drop_basecolor_cond_prob": self.drop_basecolor_cond_prob,
            "drop_other_cond_prob": self.drop_other_cond_prob,
            "inject_noise_strenghth": self.inject_noise_strenghth,
            "replace_first_frame_prob": self.replace_first_frame_prob,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        if self.enable_cg_beauty:
            self._validate_cg_beauty_batch(data, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def _validate_cg_beauty_batch(self, data, inputs_shared):
        target = inputs_shared["input_video"]
        cg_beauty = inputs_shared.get(CG_BEAUTY_INPUT_NAME)
        if cg_beauty is None:
            raise ValueError(
                f"F-RGB training requires data[{CG_BEAUTY_INPUT_NAME!r}]"
            )
        if cg_beauty is target or (
            hasattr(cg_beauty, "__len__")
            and hasattr(target, "__len__")
            and len(cg_beauty) == len(target)
            and all(
                _frames_share_underlying_data(a, b)
                for a, b in zip(cg_beauty, target)
            )
        ):
            raise ValueError(
                f"F-RGB `{CG_BEAUTY_INPUT_NAME}` must be a separate aligned clip; "
                "it must not reuse the FlowMatch training target"
            )
        if len(cg_beauty) != len(target):
            raise ValueError(
                f"F-RGB `{CG_BEAUTY_INPUT_NAME}` must align with the training "
                f"target: {len(cg_beauty)} vs {len(target)} frames"
            )
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def add_mulcond_config(parser: argparse.ArgumentParser):
    parser.add_argument("--no_clip", action='store_true', help="Whether to use CLIP feature.")
    parser.add_argument("--second_learning_rate", type=float, default=None, help="Learning rate for the second parameter group.")
    parser.add_argument("--drop_all_cond_prob", type=float, default=None, help="drop all condition probability for multi-condition training.")
    parser.add_argument("--drop_basecolor_cond_prob", type=float, default=None, help="drop basecolor condition probability for multi-condition training.")
    parser.add_argument("--drop_other_cond_prob", type=float, default=None, help="drop basecolor condition probability for multi-condition training.")
    parser.add_argument("--inject_noise_strenghth", type=float, default=None, help="inject noise strength for multi-condition training.")
    parser.add_argument("--replace_first_frame_prob", type=float, default=None, help="replace first frame probability for multi-condition training.")
    parser.add_argument("--enable_cg_beauty", action="store_true", help="Enable the optional F-RGB CG-beauty residual projection. Requires --extra_inputs to list the five G-buffer clips plus the independent cg_beauty clip.")
    return parser

def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser = add_mulcond_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=4,
            time_division_remainder=1,
        ),
        special_operator_map={
            "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
            #"input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
            "prompt": UnifiedDataset.safetensor_prompt_operator(base_path=args.dataset_base_path),
            "type": lambda x: x, "name": lambda x: x
        }
    )

    extra_inputs = args.extra_inputs.split(",")
    additional_model_configs = build_additional_model_configs(args, extra_inputs)

    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        additional_model_configs=additional_model_configs,
    )
    model_logger = TensorboardLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )
    
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task_with_tensorboard,
        "sft:train": launch_training_task_with_tensorboard,
        "direct_distill": launch_training_task_with_tensorboard,
        "direct_distill:train": launch_training_task_with_tensorboard,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
