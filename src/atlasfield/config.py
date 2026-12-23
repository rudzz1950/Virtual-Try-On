"""Configuration and scaling presets for Garment-AtlasField.

Addresses ISSUE-001 (Compute Scale) by keeping the exact paper architecture
(Tables S1-S6 of arXiv:2612.08203v1) parameterized across three hardware presets:
  - micro: Local GTX 1650 (4 GB VRAM) / CPU rapid development & overfit checks
  - garment_base: Single Cloud GPU (24-80 GB VRAM) multi-garment training
  - paper_full: Exact AtlasField paper configuration (190.9M VAE + 1.42B Flow)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

PresetName = Literal["micro", "garment_base", "paper_full"]


@dataclass
class SamplerConfig:
    """Table S1 sample counts and UV support grid settings."""

    n_uniform: int = 2048
    n_curvature: int = 1024
    n_boundary: int = 1024
    n_texture: int = 1024
    n_support: int = 1536
    min_uniform_per_chart: int = 16
    atlas_grid_res: int = 256
    sdf_truncation_ratio: float = 0.008  # 0.8% of atlas side (8 px at 1024^2)


@dataclass
class VAEConfig:
    """Table S2 AtlasField-VAE architecture configuration."""

    num_latents: int = 256
    latent_dim: int = 32
    model_dim: int = 192
    num_heads: int = 6
    mlp_ratio: float = 2.0
    refiner_blocks: int = 2
    siren_width: int = 128
    siren_layers: int = 4
    boundary_neck_layers: int = 3
    siren_w0: float = 60.0
    uv_fourier_octaves: int = 11
    xyz_fourier_octaves: int = 10
    query_uv_fourier_octaves: int = 10
    appearance_channels: int = 4  # RGBA (albedo + opacity); extensible to PBR (ISSUE-004)
    decode_chunk_size: int = 4096  # Keeps peak VRAM low during dense UV queries


@dataclass
class LossConfig:
    """Table S3 loss weights, warm-up schedules, and VTO collision hook."""

    w_pos: float = 3.0
    w_support_surface: float = 1.0
    w_support_boundary: float = 3.0
    w_rgb: float = 1.0
    w_opacity: float = 1.0
    w_normal: float = 0.25
    w_tangent: float = 0.1
    tangent_smooth_l1_beta: float = 0.05
    w_cut_normal: float = 0.25
    w_paired_pos: float = 1.0
    w_cut_seg_pos: float = 1.0
    w_cut_seg_dir: float = 0.1
    w_cut_anti_collapse: float = 0.1
    w_partner_uv: float = 1.0
    partner_uv_beta: float = 0.1
    w_open_bce: float = 0.15
    open_label_smoothing: float = 0.05
    w_kl: float = 0.02
    # VTO extension (ISSUE-004): body-garment / inter-layer collision repulsion
    w_collision: float = 0.0
    collision_margin: float = 0.005
    # Warm-up ramp steps (start, end); scaled down for micro runs
    diff_ramp: tuple[int, int] = (200, 600)
    cut_seg_pos_ramp: tuple[int, int] = (0, 200)
    cut_seg_dir_ramp: tuple[int, int] = (100, 400)
    partner_uv_ramp: tuple[int, int] = (0, 100)
    kl_ramp: tuple[int, int] = (0, 100)
    max_diff_samples_per_set: int = 512


@dataclass
class FlowConfig:
    """Table S5 Two-Stream Latent Flow Generator configuration."""

    latent_blocks: int = 6
    image_blocks: int = 2
    latent_heads: int = 6
    image_heads: int = 4
    head_dim: int = 64
    latent_ffn_dim: int = 768
    image_ffn_dim: int = 512
    image_embed_dim: int = 384
    fusion_hidden_dim: int = 512
    hilbert_grid_res: int = 1024
    cond_dropout_prob: float = 0.1
    heun_steps: int = 50
    cfg_scale: float = 7.5
    # VTO extension (ISSUE-003): SMPL-X body conditioning
    use_body_conditioning: bool = False
    body_shape_dim: int = 10
    body_pose_dim: int = 72


@dataclass
class MesherConfig:
    """Table S6 Metric-guided meshing tolerances and grid settings."""

    uv_grid_res: int = 256
    texture_res: int = 512
    texture_gutter_px: int = 8
    theta_deg: float = 10.0  # Normal turn tolerance
    eps_ratio: float = 2e-4  # Midpoint gap tolerance relative to bbox diagonal L
    hmax_divisor: float = 32.0  # Max surface edge length L / hmax_divisor
    metric_smooth_passes: int = 6
    site_lattice_res: int = 64
    open_drop_fraction: float = 0.5


@dataclass
class AtlasFieldConfig:
    """Top-level configuration bundle for Garment-AtlasField."""

    preset: PresetName = "micro"
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    mesher: MesherConfig = field(default_factory=MesherConfig)


def get_preset_config(preset: PresetName = "micro") -> AtlasFieldConfig:
    """Return a validated preset configuration for the target hardware tier."""
    if preset == "micro":
        return AtlasFieldConfig(preset="micro")

    if preset == "garment_base":
        return AtlasFieldConfig(
            preset="garment_base",
            sampler=SamplerConfig(
                n_uniform=16384,
                n_curvature=8192,
                n_boundary=8192,
                n_texture=8192,
                n_support=12288,
                min_uniform_per_chart=32,
                atlas_grid_res=512,
            ),
            vae=VAEConfig(
                num_latents=1024,
                latent_dim=64,
                model_dim=512,
                num_heads=8,
                refiner_blocks=4,
                siren_width=256,
                siren_layers=5,
                boundary_neck_layers=4,
                decode_chunk_size=16384,
            ),
            loss=LossConfig(
                diff_ramp=(5000, 15000),
                cut_seg_pos_ramp=(0, 5000),
                cut_seg_dir_ramp=(2500, 10000),
                partner_uv_ramp=(0, 1500),
                kl_ramp=(0, 1500),
                max_diff_samples_per_set=2048,
            ),
            flow=FlowConfig(
                latent_blocks=18,
                image_blocks=6,
                latent_heads=8,
                image_heads=8,
                head_dim=96,
                latent_ffn_dim=3072,
                image_ffn_dim=2048,
                image_embed_dim=1024,
                fusion_hidden_dim=1024,
                heun_steps=99,
                cfg_scale=8.5,
            ),
            mesher=MesherConfig(
                uv_grid_res=1024,
                texture_res=1024,
                site_lattice_res=128,
            ),
        )

    if preset == "paper_full":
        return AtlasFieldConfig(
            preset="paper_full",
            sampler=SamplerConfig(
                n_uniform=65536,
                n_curvature=32768,
                n_boundary=32768,
                n_texture=32768,
                n_support=49152,
                min_uniform_per_chart=32,
                atlas_grid_res=1024,
            ),
            vae=VAEConfig(
                num_latents=4096,
                latent_dim=64,
                model_dim=1024,
                num_heads=16,
                refiner_blocks=8,
                siren_width=512,
                siren_layers=5,
                boundary_neck_layers=4,
                decode_chunk_size=32768,
            ),
            loss=LossConfig(
                diff_ramp=(20000, 55000),
                cut_seg_pos_ramp=(0, 20000),
                cut_seg_dir_ramp=(10000, 40000),
                partner_uv_ramp=(0, 5000),
                kl_ramp=(0, 5000),
                max_diff_samples_per_set=4096,
            ),
            flow=FlowConfig(
                latent_blocks=30,
                image_blocks=9,
                latent_heads=12,
                image_heads=8,
                head_dim=128,
                latent_ffn_dim=6144,
                image_ffn_dim=4096,
                image_embed_dim=1024,
                fusion_hidden_dim=2048,
                heun_steps=99,
                cfg_scale=8.5,
            ),
            mesher=MesherConfig(
                uv_grid_res=2048,
                texture_res=2048,
                metric_smooth_passes=8,
                site_lattice_res=256,
            ),
        )

    raise ValueError(f"Unknown preset: {preset!r}")
