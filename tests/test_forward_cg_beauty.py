"""Focused inference regressions for optional F-RGB CG-beauty conditioning.

These tests use a deliberately tiny WanModel and a synthetic frozen VAE.  They
exercise the real ``WanVideoPipeline.__call__`` and ``model_fn_wan_video`` code
paths without network access, weight downloads, or production checkpoints.
"""

import inspect
import types

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from diffsynth.models.wan_video_dit import WanModel
from diffsynth.pipelines.wan_video_contlora import (
    CG_BEAUTY_PROJECTION_NAME,
    WanVideoPipeline,
    model_fn_wan_video,
)

LATENT_CHANNELS = 4
CONDITIONS = (
    "basecolor_video",
    "depth_video",
    "normal_video",
    "metallic_video",
    "roughness_video",
)
SIZE = 32
FRAMES = 5


class TinyVAE(torch.nn.Module):
    """Frozen Wan-VAE lookalike with deterministic encode/decode and logs."""

    def __init__(self, z_dim=LATENT_CHANNELS, upsampling_factor=8):
        super().__init__()
        self.z_dim = z_dim
        self.upsampling_factor = upsampling_factor
        self.model = types.SimpleNamespace(z_dim=z_dim)
        self.encode_inputs = []
        self.encode_grad_states = []
        self.decode_latents = []

    def encode(self, videos, device=None, tiled=False, tile_size=None, tile_stride=None):
        self.encode_inputs.append(videos.detach().clone())
        self.encode_grad_states.append(torch.is_grad_enabled())
        batch, _, frames, height, width = videos.shape
        latent_frames = 1 + (frames - 1) // 4
        pooled = F.adaptive_avg_pool3d(
            videos.float(),
            (latent_frames, height // self.upsampling_factor, width // self.upsampling_factor),
        )
        base = pooled.mean(dim=1, keepdim=True)
        weights = torch.arange(
            1, self.z_dim + 1, dtype=torch.float32, device=videos.device
        ).view(1, self.z_dim, 1, 1, 1)
        return (base * weights / weights.sum()).to(dtype=videos.dtype)

    def decode(self, latents, device=None, tiled=False, tile_size=None, tile_stride=None):
        self.decode_latents.append(latents.detach().clone())
        _, _, frames, height, width = latents.shape
        output = F.interpolate(
            latents.float(),
            size=(frames * 4, height * self.upsampling_factor, width * self.upsampling_factor),
            mode="trilinear",
            align_corners=False,
        )
        return torch.tanh(output[:, :3])


def make_clip(value, size=SIZE, frames=FRAMES, mode="RGB"):
    color = (value, value, value) if mode == "RGB" else value
    frame = Image.new(mode, (size, size), color)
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


def call_kwargs(seed=99, cfg_scale=1.0, cfg_merge=False):
    return dict(
        prompt=torch.ones(3, 8),
        negative_prompt=torch.zeros(3, 8),
        height=SIZE,
        width=SIZE,
        num_frames=FRAMES,
        seed=seed,
        num_inference_steps=1,
        cfg_scale=cfg_scale,
        cfg_merge=cfg_merge,
        tiled=False,
        progress_bar_cmd=lambda iterable: iterable,
    )


def build_pipe(enable_projection=False):
    pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe.model_name = "Wan2.2-TI2V-5B"
    pipe.no_clip = True
    pipe.additional_cond_num = len(CONDITIONS)
    pipe.drop_all_cond_prob = None
    pipe.drop_basecolor_cond_prob = None
    pipe.drop_other_cond_prob = None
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


def final_latent(pipe):
    return pipe.vae.decode_latents[-1].clone()


def test_forward_public_api_has_one_cg_beauty_argument():
    parameters = list(inspect.signature(WanVideoPipeline.__call__).parameters)
    assert parameters[-1] == "cg_beauty"
    assert parameters.count("cg_beauty") == 1
    assert "cg_beauty_video" not in parameters


def test_forward_default_legacy_path_has_no_cg_state_and_no_extra_vae_call():
    pipe = build_pipe()
    torch.manual_seed(11)
    video = pipe(**call_kwargs(seed=7), **g_buffer_conditions())

    assert pipe.cg_beauty_projection is None
    assert len(pipe.vae.encode_inputs) == len(CONDITIONS)
    assert all(state is False for state in pipe.vae.encode_grad_states)
    assert len(video) > 0


def test_forward_zero_projection_matches_g_buffer_exactly_with_fixed_seed():
    g_pipe = build_pipe()
    torch.manual_seed(12)
    g_pipe(**call_kwargs(seed=123), **g_buffer_conditions())

    f_pipe = build_pipe()
    cg_clip = make_clip(255)
    torch.manual_seed(12)
    f_pipe(**call_kwargs(seed=123), **g_buffer_conditions(), cg_beauty=cg_clip)

    projection = f_pipe.cg_beauty_projection
    assert projection is not None
    assert projection.weight.abs().sum().item() == 0.0
    assert projection.bias is None
    assert projection.in_channels == LATENT_CHANNELS
    assert projection.out_channels == f_pipe.dit.patch_embedding.out_channels
    assert tuple(projection.kernel_size) == tuple(f_pipe.dit.patch_embedding.kernel_size)
    assert tuple(projection.stride) == tuple(f_pipe.dit.patch_embedding.stride)
    assert f_pipe.dit.patch_embedding.in_channels == LATENT_CHANNELS * (1 + len(CONDITIONS))

    # The five legacy G-buffer encodes are untouched and the CG clip is a sixth
    # independent encode.
    assert len(f_pipe.vae.encode_inputs) == len(CONDITIONS) + 1
    for legacy_index, name in enumerate(CONDITIONS):
        assert torch.equal(
            g_pipe.vae.encode_inputs[legacy_index],
            f_pipe.vae.encode_inputs[legacy_index],
        ), name
    cg_video = f_pipe.vae.encode_inputs[-1]
    assert cg_video.ndim == 5
    assert torch.allclose(cg_video, torch.ones_like(cg_video))
    for legacy in f_pipe.vae.encode_inputs[:-1]:
        assert not torch.equal(legacy, cg_video)
    assert f_pipe.vae.encode_grad_states[-1] is False

    assert torch.equal(final_latent(g_pipe), final_latent(f_pipe))


def test_forward_true_black_cg_is_encoded_and_keeps_g_result():
    pipe = build_pipe(enable_projection=True)
    torch.manual_seed(13)
    pipe(**call_kwargs(seed=31), **g_buffer_conditions())
    g_latent = final_latent(pipe)
    encode_count = len(pipe.vae.encode_inputs)

    torch.manual_seed(13)
    pipe(**call_kwargs(seed=31), **g_buffer_conditions(), cg_beauty=make_clip(0))

    assert len(pipe.vae.encode_inputs) == encode_count + len(CONDITIONS) + 1
    black_cg = pipe.vae.encode_inputs[-1]
    assert torch.allclose(black_cg, -torch.ones_like(black_cg))
    assert pipe.vae.encode_grad_states[-1] is False
    assert torch.equal(g_latent, final_latent(pipe))


def test_forward_nonzero_projection_responds_to_independent_cg_clip():
    pipe = build_pipe(enable_projection=True)
    projection = pipe.cg_beauty_projection
    with torch.no_grad():
        projection.weight.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(5))
    assert projection.weight.abs().sum().item() > 0.0

    torch.manual_seed(14)
    pipe(**call_kwargs(seed=41), **g_buffer_conditions())
    g_latent = final_latent(pipe)

    torch.manual_seed(14)
    pipe(**call_kwargs(seed=41), **g_buffer_conditions(), cg_beauty=make_clip(64))
    cg_a = final_latent(pipe)

    torch.manual_seed(14)
    pipe(**call_kwargs(seed=41), **g_buffer_conditions(), cg_beauty=make_clip(192))
    cg_b = final_latent(pipe)

    assert not torch.equal(g_latent, cg_a)
    assert not torch.equal(g_latent, cg_b)
    assert not torch.equal(cg_a, cg_b)
    assert torch.isfinite(cg_a).all() and torch.isfinite(cg_b).all()


def test_forward_cg_path_handles_normal_cfg_and_cfg_merge():
    pipe = build_pipe(enable_projection=True)
    with torch.no_grad():
        pipe.cg_beauty_projection.weight.normal_(
            0.0, 0.5, generator=torch.Generator().manual_seed(6)
        )

    for cfg_merge in (False, True):
        torch.manual_seed(15)
        pipe(**call_kwargs(seed=51, cfg_scale=2.0, cfg_merge=cfg_merge), **g_buffer_conditions())
        g_latent = final_latent(pipe)

        torch.manual_seed(15)
        pipe(
            **call_kwargs(seed=51, cfg_scale=2.0, cfg_merge=cfg_merge),
            **g_buffer_conditions(),
            cg_beauty=make_clip(160),
        )
        cg_latent = final_latent(pipe)

        assert torch.isfinite(cg_latent).all(), cfg_merge
        assert not torch.equal(g_latent, cg_latent), cfg_merge


def test_forward_projection_only_gradient_is_finite_and_nonzero():
    pipe = build_pipe(enable_projection=True)
    projection = pipe.cg_beauty_projection
    pipe.dit.requires_grad_(False)
    projection.weight.requires_grad_(True)
    projection.weight.grad = None

    torch.manual_seed(16)
    latents = torch.randn(1, LATENT_CHANNELS, 2, 4, 4)
    y = torch.randn(1, LATENT_CHANNELS * len(CONDITIONS), 2, 4, 4)
    cg_latents = torch.randn(1, LATENT_CHANNELS, 2, 4, 4)
    context = torch.randn(1, 3, 8)

    output = model_fn_wan_video(
        dit=pipe.dit,
        latents=latents,
        y=y,
        cg_beauty_latents=cg_latents,
        timestep=torch.tensor([500.0]),
        context=context,
    )
    assert output.shape == latents.shape
    output.float().pow(2).mean().backward()

    grad = projection.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0
    assert pipe.dit.patch_embedding.weight.grad is None


def test_forward_cg_shape_rgb_and_missing_condition_failures():
    pipe = build_pipe(enable_projection=True)

    with pytest.raises(ValueError, match="num_frames=5"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            cg_beauty=make_clip(128, frames=FRAMES - 1),
        )
    with pytest.raises(ValueError, match="width=32, height=32"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            cg_beauty=make_clip(128, size=SIZE // 2),
        )
    with pytest.raises(ValueError, match="true RGB"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            cg_beauty=make_clip(128, mode="L"),
        )
    with pytest.raises(ValueError, match="PIL image"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            cg_beauty=[object() for _ in range(FRAMES)],
        )

    conditions = g_buffer_conditions()
    conditions.pop("roughness_video")
    with pytest.raises(ValueError, match="missing: roughness_video"):
        pipe(**call_kwargs(), **conditions, cg_beauty=make_clip(128))


def test_forward_cg_rejects_teacher_routes_and_unsupported_windowing():
    pipe = build_pipe(enable_projection=True)

    with pytest.raises(ValueError, match="teacher"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            input_video=make_clip(128),
            cg_beauty=make_clip(128),
        )
    with pytest.raises(ValueError, match="teacher"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            input_image=make_clip(128)[0],
            cg_beauty=make_clip(128),
        )
    with pytest.raises(ValueError, match="sliding-window"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            sliding_window_size=2,
            sliding_window_stride=1,
            cg_beauty=make_clip(128),
        )
    with pytest.raises(ValueError, match="input_audio"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            input_audio=torch.zeros(160).numpy(),
            cg_beauty=make_clip(128),
        )
    with pytest.raises(ValueError, match="audio_embeds"):
        pipe(
            **call_kwargs(),
            **g_buffer_conditions(),
            audio_embeds=torch.zeros(1, 2, 8),
            cg_beauty=make_clip(128),
        )

    pipe.dit2 = pipe.dit
    with pytest.raises(ValueError, match="exactly one Wan DiT"):
        pipe(**call_kwargs(), **g_buffer_conditions(), cg_beauty=make_clip(128))


def test_forward_registered_projection_does_not_leak_into_g_path():
    pipe = build_pipe(enable_projection=True)
    projection = pipe.cg_beauty_projection
    assert projection is not None
    with torch.no_grad():
        projection.weight.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(8))

    torch.manual_seed(17)
    pipe(**call_kwargs(seed=61), **g_buffer_conditions())
    with_projection = final_latent(pipe)

    baseline = build_pipe()
    torch.manual_seed(17)
    baseline(**call_kwargs(seed=61), **g_buffer_conditions())
    without_projection = final_latent(baseline)

    assert len(pipe.vae.encode_inputs) == len(CONDITIONS)
    assert torch.equal(without_projection, with_projection)
    assert getattr(pipe.dit, CG_BEAUTY_PROJECTION_NAME) is projection
