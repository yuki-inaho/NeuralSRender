"""Focused trainer regressions for optional F-RGB CG-beauty training.

The tests run the real ``WanTrainingModule`` against a tiny native WanModel and
synthetic frozen VAE.  They do not download weights, touch production
checkpoints, or require a GPU.
"""

import importlib.util
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

from diffsynth.models.wan_video_dit import WanModel
from diffsynth.pipelines.wan_video_contlora import WanVideoPipeline

LATENT_CHANNELS = 4
CONDITIONS = (
    "basecolor_video",
    "depth_video",
    "normal_video",
    "metallic_video",
    "roughness_video",
)
ALL_EXTRA_INPUTS = CONDITIONS + ("cg_beauty",)
SIZE = 32
FRAMES = 5
LORA_TARGETS = "q,k,v,o,ffn.0,ffn.2"


def _load_trainer():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/wanvideo/model_training/train_cond_lora.py"
    )
    spec = importlib.util.spec_from_file_location("train_cond_lora_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


trainer = _load_trainer()


class TinyVAE(torch.nn.Module):
    def __init__(self, z_dim=LATENT_CHANNELS, upsampling_factor=8):
        super().__init__()
        self.z_dim = z_dim
        self.upsampling_factor = upsampling_factor
        self.model = types.SimpleNamespace(z_dim=z_dim)

    def encode(self, videos, device=None, tiled=False, tile_size=None, tile_stride=None):
        batch, _, frames, height, width = videos.shape
        latent_frames = 1 + (frames - 1) // 4
        pooled = F.adaptive_avg_pool3d(
            videos.float(),
            (
                latent_frames,
                height // self.upsampling_factor,
                width // self.upsampling_factor,
            ),
        )
        base = pooled.mean(dim=1, keepdim=True)
        weights = torch.arange(
            1, self.z_dim + 1, dtype=torch.float32, device=videos.device
        ).view(1, self.z_dim, 1, 1, 1)
        return (base * weights / weights.sum()).to(dtype=videos.dtype)


def make_clip(value, size=SIZE, frames=FRAMES):
    frame = Image.new("RGB", (size, size), (value, value, value))
    return [frame.copy() for _ in range(frames)]


def g_buffer_conditions():
    values = {
        "basecolor_video": 10,
        "depth_video": 20,
        "normal_video": 30,
        "metallic_video": 40,
        "roughness_video": 50,
    }
    return {name: make_clip(value) for name, value in values.items()}


def make_data(cg_value=160, video_value=200):
    data = {
        "video": make_clip(video_value),
        "prompt": torch.ones(3, 8),
        "cg_beauty": make_clip(cg_value),
    }
    data.update(g_buffer_conditions())
    return data


CONDITION_COUNT = len(CONDITIONS)


def build_pipe(additional_cond_num=CONDITION_COUNT, enable_projection=False):
    pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe.model_name = "Wan2.2-TI2V-5B"
    pipe.no_clip = True
    pipe.additional_cond_num = additional_cond_num
    pipe.drop_all_cond_prob = None
    pipe.drop_basecolor_cond_prob = None
    pipe.drop_other_cond_prob = None
    pipe.inject_noise_strenghth = None
    pipe.replace_first_frame_prob = None
    torch.manual_seed(0)
    pipe.dit = WanModel(
        in_dim=LATENT_CHANNELS,
        out_dim=LATENT_CHANNELS,
        dim=16,
        ffn_dim=32,
        freq_dim=8,
        text_dim=8,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=2,
        num_layers=1,
        has_image_input=False,
        require_vae_embedding=True,
        require_clip_embedding=False,
    )
    pipe.vae = TinyVAE()
    pipe._modify_patch_embedding(pipe.dit)
    if enable_projection:
        pipe.enable_cg_beauty_conditioning()
    pipe.eval()
    return pipe


def make_module(
    monkeypatch,
    *,
    enable_cg_beauty=True,
    extra_inputs=ALL_EXTRA_INPUTS,
    trainable_models=None,
    lora_base_model="dit",
    lora_checkpoint=None,
    preset_lora_path=None,
    replace_first_frame_prob=None,
    configure_pipe=None,
):
    captured = {}

    def fake_from_pretrained(*args, **kwargs):
        config = kwargs["additional_model_configs"]
        pipe = build_pipe(
            additional_cond_num=config["additional_cond_num"],
            enable_projection=config["enable_cg_beauty"],
        )
        pipe.no_clip = config["no_clip"]
        if configure_pipe is not None:
            configure_pipe(pipe)
        captured["pipe"] = pipe
        return pipe

    monkeypatch.setattr(
        trainer.WanVideoPipeline, "from_pretrained", fake_from_pretrained
    )
    module = trainer.WanTrainingModule(
        trainable_models=trainable_models,
        lora_base_model=lora_base_model,
        lora_target_modules=LORA_TARGETS,
        lora_rank=2,
        lora_checkpoint=lora_checkpoint,
        preset_lora_path=preset_lora_path,
        preset_lora_model="dit" if preset_lora_path is not None else None,
        extra_inputs=",".join(extra_inputs),
        device="cpu",
        task="sft",
        additional_model_configs={
            "additional_cond_num": len(
                [name for name in extra_inputs if name.endswith("_video")]
            ),
            "no_clip": True,
            "drop_all_cond_prob": None,
            "drop_basecolor_cond_prob": None,
            "drop_other_cond_prob": None,
            "inject_noise_strenghth": None,
            "replace_first_frame_prob": replace_first_frame_prob,
            "enable_cg_beauty": enable_cg_beauty,
        },
    )
    return module, captured["pipe"]


def trainable_names(module):
    return {
        name for name, param in module.named_parameters() if param.requires_grad
    }


def test_frgb_extra_inputs_allowlist_and_first_frame_normalization():
    allowed = list(ALL_EXTRA_INPUTS) + ["name", "type"]
    trainer._validate_cg_beauty_training_options(True, allowed, None)
    trainer._validate_cg_beauty_training_options(True, list(ALL_EXTRA_INPUTS), 0)

    for forbidden in (
        "latents",
        "input_latents",
        "first_frame_latents",
        "y",
        "input_video",
        "input_image",
        "end_image",
        "reference_image",
        "vace_reference_image",
    ):
        with pytest.raises(ValueError, match="unexpected|teacher"):
            trainer._validate_cg_beauty_training_options(
                True, list(ALL_EXTRA_INPUTS) + [forbidden], None
            )

    with pytest.raises(ValueError, match="replace_first_frame_prob"):
        trainer._validate_cg_beauty_training_options(True, list(ALL_EXTRA_INPUTS), 0.1)
    with pytest.raises(ValueError, match="five G-buffer"):
        trainer._validate_cg_beauty_training_options(
            True, list(CONDITIONS[:-1]) + ["cg_beauty"], None
        )
    with pytest.raises(ValueError, match="independent"):
        trainer._validate_cg_beauty_training_options(True, list(CONDITIONS), None)
    with pytest.raises(ValueError, match="enable_cg_beauty"):
        trainer._validate_cg_beauty_training_options(False, list(ALL_EXTRA_INPUTS), None)

    assert trainer._normalized_first_frame_prob(True, 0) is None
    assert trainer._normalized_first_frame_prob(True, None) is None
    assert trainer._normalized_first_frame_prob(False, 0) == 0


def test_get_pipeline_inputs_keeps_teacher_and_cg_routes_separate(monkeypatch):
    module, pipe = make_module(monkeypatch, replace_first_frame_prob=0)
    assert module.enable_cg_beauty is True
    assert module.replace_first_frame_prob is None
    assert pipe.cg_beauty_projection is not None
    assert pipe.cg_beauty_projection.weight.abs().sum().item() == 0.0

    data = make_data()
    inputs_shared, inputs_posi, inputs_nega = module.get_pipeline_inputs(data)

    assert inputs_shared["input_video"] is data["video"]
    assert inputs_shared["cg_beauty"] is data["cg_beauty"]
    assert inputs_shared["replace_first_frame_prob"] is None
    assert "first_frame_latents" not in inputs_shared
    assert "input_image" not in inputs_shared
    assert inputs_posi["prompt"] is data["prompt"]
    assert inputs_nega == {}
    for name in CONDITIONS:
        assert inputs_shared[name] is data[name]

    with pytest.raises(ValueError, match="training target"):
        module._validate_cg_beauty_batch(
            data, {"input_video": data["video"], "cg_beauty": data["video"]}
        )
    shared_target = data["video"]
    with pytest.raises(ValueError, match="training target"):
        module._validate_cg_beauty_batch(
            data, {"input_video": shared_target, "cg_beauty": list(shared_target)}
        )


def test_forward_cg_route_and_optimizer_update_only_projection_and_lora(monkeypatch):
    module, pipe = make_module(monkeypatch, replace_first_frame_prob=0)
    projection = pipe.cg_beauty_projection
    with torch.no_grad():
        projection.weight.normal_(
            0.0, 0.25, generator=torch.Generator().manual_seed(7)
        )

    data_a = make_data(cg_value=80)
    data_b = make_data(cg_value=240)
    torch.manual_seed(123)
    loss_a = module(data_a)
    torch.manual_seed(123)
    loss_b = module(data_b)

    assert torch.isfinite(loss_a) and torch.isfinite(loss_b)
    assert not torch.equal(loss_a, loss_b)

    names = trainable_names(module)
    assert "pipe.dit.cg_beauty_projection.weight" in names
    assert any(".lora_A." in name for name in names)
    assert any(".lora_B." in name for name in names)
    assert all(
        name == "pipe.dit.cg_beauty_projection.weight"
        or ".lora_A." in name
        or ".lora_B." in name
        for name in names
    )

    frozen_before = {
        name: param.detach().clone()
        for name, param in module.named_parameters()
        if not param.requires_grad
    }
    projection_before = projection.weight.detach().clone()
    lora_before = {
        name: param.detach().clone()
        for name, param in module.named_parameters()
        if ".lora_" in name
    }

    optimizer = torch.optim.AdamW(
        [param for param in module.parameters() if param.requires_grad],
        lr=0.01,
        weight_decay=0.0,
    )
    optimizer.zero_grad()
    torch.manual_seed(321)
    loss = module(make_data(cg_value=160))
    loss.backward()

    grads = {
        name: param.grad
        for name, param in module.named_parameters()
        if param.requires_grad
    }
    assert all(grad is not None for grad in grads.values())
    assert all(torch.isfinite(grad).all() for grad in grads.values())
    assert projection.weight.grad is not None
    assert projection.weight.grad.abs().sum().item() > 0
    assert any(
        grad.abs().sum().item() > 0
        for name, grad in grads.items()
        if ".lora_" in name
    )

    optimizer.step()

    assert not torch.equal(projection.weight, projection_before)
    assert any(
        not torch.equal(param, lora_before[name])
        for name, param in module.named_parameters()
        if ".lora_" in name
    )
    for name, before in frozen_before.items():
        assert torch.equal(dict(module.named_parameters())[name], before), name


def test_checkpoint_roundtrip_canonical_prefix_and_raw_published_lora(
    monkeypatch, tmp_path
):
    source, _ = make_module(monkeypatch, replace_first_frame_prob=0)
    with torch.no_grad():
        source.pipe.cg_beauty_projection.weight.normal_(
            0.0, 0.4, generator=torch.Generator().manual_seed(11)
        )
        for name, param in source.named_parameters():
            if ".lora_" in name:
                param.normal_(0.0, 0.2, generator=torch.Generator().manual_seed(12))

    expected_projection = source.pipe.cg_beauty_projection.weight.detach().clone()
    expected_lora = {
        name.replace("pipe.dit.", ""): param.detach().clone()
        for name, param in source.named_parameters()
        if ".lora_" in name
    }
    assert expected_lora

    canonical = source.export_trainable_state_dict(
        source.state_dict(), remove_prefix="pipe.dit."
    )
    assert "cg_beauty_projection.weight" in canonical
    assert all(not key.startswith("pipe.dit.") for key in canonical)
    assert any(key.endswith("lora_A.default.weight") for key in canonical)
    assert any(key.endswith("lora_B.default.weight") for key in canonical)

    canonical_path = tmp_path / "canonical.safetensors"
    save_file(canonical, canonical_path)
    canonical_module, _ = make_module(
        monkeypatch, lora_checkpoint=str(canonical_path), replace_first_frame_prob=0
    )
    assert torch.equal(
        canonical_module.pipe.cg_beauty_projection.weight, expected_projection
    )
    reloaded_lora = {
        name.replace("pipe.dit.", ""): param
        for name, param in canonical_module.named_parameters()
        if ".lora_" in name
    }
    for name, value in expected_lora.items():
        assert torch.equal(reloaded_lora[name], value), name

    prefixed_path = tmp_path / "prefixed.safetensors"
    save_file({f"pipe.dit.{key}": value for key, value in canonical.items()}, prefixed_path)
    prefixed_module, _ = make_module(
        monkeypatch, lora_checkpoint=str(prefixed_path), replace_first_frame_prob=0
    )
    assert torch.equal(
        prefixed_module.pipe.cg_beauty_projection.weight, expected_projection
    )

    raw = {}
    for name, value in expected_lora.items():
        if name.endswith("lora_A.default.weight"):
            raw[name.replace("lora_A.default.weight", "lora_down.weight")] = value
        elif name.endswith("lora_B.default.weight"):
            raw[name.replace("lora_B.default.weight", "lora_up.weight")] = value
    raw = {key: value.contiguous() for key, value in raw.items()}
    raw_path = tmp_path / "published_raw_lora.safetensors"
    save_file(raw, raw_path)
    adapter_module, _ = make_module(
        monkeypatch, lora_checkpoint=str(raw_path), replace_first_frame_prob=0
    )
    assert adapter_module.pipe.cg_beauty_projection.weight.abs().sum().item() == 0.0
    adapter_lora = {
        name.replace("pipe.dit.", ""): param
        for name, param in adapter_module.named_parameters()
        if ".lora_" in name
    }
    for name, value in expected_lora.items():
        assert torch.equal(adapter_lora[name], value), name


def test_preset_loader_is_applied_exactly_once(monkeypatch, tmp_path):
    raw_preset = {
        "blocks.0.self_attn.q.lora_down.weight": torch.zeros(2, 16),
        "blocks.0.self_attn.q.lora_up.weight": torch.zeros(16, 2),
    }
    preset_path = tmp_path / "g1_preset.safetensors"
    save_file(raw_preset, preset_path)

    calls = {"count": 0}

    def configure_pipe(pipe):
        original = pipe.load_lora_and_patch_embedding

        def counted(*args, **kwargs):
            calls["count"] += 1
            return original(*args, **kwargs)

        pipe.load_lora_and_patch_embedding = counted

    module, pipe = make_module(
        monkeypatch,
        preset_lora_path=str(preset_path),
        configure_pipe=configure_pipe,
        replace_first_frame_prob=0,
    )
    assert calls["count"] == 1
    assert pipe.cg_beauty_projection.weight.abs().sum().item() == 0.0
    assert module.enable_cg_beauty is True


def test_g_path_keeps_legacy_options(monkeypatch):
    module, pipe = make_module(
        monkeypatch,
        enable_cg_beauty=False,
        extra_inputs=CONDITIONS,
        trainable_models="dit",
        replace_first_frame_prob=0,
    )
    assert module.enable_cg_beauty is False
    assert module.replace_first_frame_prob == 0
    assert pipe.cg_beauty_projection is None
    assert sorted(module.extra_inputs) == sorted(CONDITIONS)
