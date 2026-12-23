"""Two-stream Image-Conditioned Latent Flow Transformer (Paper Sec. 3.4, A.2, Fig. S1, Table S5).

Architecture:
  - Input: noisy Hilbert-ordered latents Z_t of shape (B, N, latent_dim)
  - Image stream: fused multi-layer features from frozen DINOv3 ViT-L/16 (layers 6, 12, 18, 24)
    or any compatible vision encoder, projected through a fusion MLP
  - Shared condition vector c: sinusoidal time embedding + pooled image global token
    (+ optional SMPL-X body shape/pose embedding for VTO ISSUE-003)
  - Alternating stages: 3 latent-stream blocks per image-stream block, with Hunyuan-DiT
    long skip merges across mirrored latent blocks in the second half
  - 1D RoPE applied ONLY in latent-stream self-attention over Hilbert sequence rank
  - AdaLN with residual gates driven by shared condition c
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FlowConfig
from .layers import QKNormAttention, RMSNorm


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Embed scalar flow time t in [0, 1] into a sinusoidal vector of dimension `dim`."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / max(half, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class AdaLNModulation(nn.Module):
    """Adaptive LayerNorm shift/scale/gate modulation conditioned on shared vector c."""

    def __init__(self, cond_dim: int, hidden_dim: int, num_params: int = 3) -> None:
        super().__init__()
        self.num_params = num_params
        self.proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, num_params * hidden_dim))
        # Zero-init residual gates for stable flow training
        nn.init.zeros_(self.proj[1].weight)
        nn.init.zeros_(self.proj[1].bias)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, ...]:
        chunks = self.proj(c).chunk(self.num_params, dim=-1)
        return tuple(ch.unsqueeze(1) for ch in chunks)


class LatentStreamBlock(nn.Module):
    """Latent-stream DiT block (Fig. S1b): RoPE self-attn + image cross-attn + FFN + optional skip merge."""

    def __init__(
        self,
        latent_dim: int,
        image_dim: int,
        cond_dim: int,
        num_heads: int,
        ffn_dim: int,
        use_skip_merge: bool = False,
    ) -> None:
        super().__init__()
        self.skip_merge = (
            nn.Sequential(nn.Linear(latent_dim * 2, latent_dim), nn.LayerNorm(latent_dim))
            if use_skip_merge
            else None
        )

        self.norm1 = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.ada1 = AdaLNModulation(cond_dim, latent_dim, num_params=3)
        self.self_attn = QKNormAttention(dim=latent_dim, num_heads=num_heads, use_rope=True)

        # Latent-stream cross-attention has NO residual gate (Paper Sec. A.2)
        self.norm_cross_q = nn.LayerNorm(latent_dim)
        self.norm_cross_kv = nn.LayerNorm(image_dim)
        self.cross_ctx_proj = nn.Linear(image_dim, latent_dim)
        self.cross_attn = QKNormAttention(dim=latent_dim, num_heads=num_heads, use_rope=False)
        self.img_affine = AdaLNModulation(cond_dim, image_dim, num_params=2)

        self.norm2 = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.ada2 = AdaLNModulation(cond_dim, latent_dim, num_params=3)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, latent_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        img_tokens: torch.Tensor,
        c: torch.Tensor,
        skip_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.skip_merge is not None and skip_feat is not None:
            h = self.skip_merge(torch.cat([h, skip_feat], dim=-1))

        shift1, scale1, gate1 = self.ada1(c)
        h_n1 = self.norm1(h) * (1.0 + scale1) + shift1
        h = h + gate1 * self.self_attn(h_n1)

        # Cross-attend to image stream with c-modulated affine transform on image tokens
        img_shift, img_scale = self.img_affine(c)
        img_mod = self.norm_cross_kv(img_tokens) * (1.0 + img_scale) + img_shift
        h = h + self.cross_attn(self.norm_cross_q(h), context=self.cross_ctx_proj(img_mod))

        shift2, scale2, gate2 = self.ada2(c)
        h_n2 = self.norm2(h) * (1.0 + scale2) + shift2
        h = h + gate2 * self.ffn(h_n2)
        return h


class ImageStreamBlock(nn.Module):
    """Image-stream DiT block (Fig. S1c): cross-attn to latent stream + FFN with AdaLN."""

    def __init__(
        self,
        image_dim: int,
        latent_dim: int,
        cond_dim: int,
        num_heads: int,
        ffn_dim: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(image_dim, elementwise_affine=False)
        self.norm_kv = nn.LayerNorm(latent_dim)
        self.cross_ctx_proj = nn.Linear(latent_dim, image_dim)
        self.ada1 = AdaLNModulation(cond_dim, image_dim, num_params=3)
        self.cross_attn = QKNormAttention(dim=image_dim, num_heads=num_heads, use_rope=False)
        self.norm2 = nn.LayerNorm(image_dim, elementwise_affine=False)
        self.ada2 = AdaLNModulation(cond_dim, image_dim, num_params=3)
        self.ffn = nn.Sequential(
            nn.Linear(image_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, image_dim),
        )

    def forward(self, img_tokens: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1 = self.ada1(c)
        x1 = self.norm1(img_tokens) * (1.0 + scale1) + shift1
        img_tokens = img_tokens + gate1 * self.cross_attn(
            x1, context=self.cross_ctx_proj(self.norm_kv(h))
        )

        shift2, scale2, gate2 = self.ada2(c)
        x2 = self.norm2(img_tokens) * (1.0 + scale2) + shift2
        img_tokens = img_tokens + gate2 * self.ffn(x2)
        return img_tokens


class AtlasFieldFlowGenerator(nn.Module):
    """Two-stream Flow Matching DiT predicting velocities over Hilbert-ordered AtlasField latents."""

    def __init__(self, cfg: FlowConfig, latent_dim: int = 32) -> None:
        super().__init__()
        self.cfg = cfg
        self.latent_dim = latent_dim

        self.model_dim = cfg.latent_heads * cfg.head_dim
        self.image_dim = cfg.image_heads * cfg.head_dim
        self.cond_dim = self.model_dim

        self.latent_in = nn.Linear(latent_dim, self.model_dim)

        # Fusion MLP projecting frozen DINOv3 / ViT features into the image stream
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(cfg.image_embed_dim),
            nn.Linear(cfg.image_embed_dim, cfg.fusion_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.fusion_hidden_dim),
            nn.Linear(cfg.fusion_hidden_dim, self.image_dim),
        )

        # Shared conditioning vector c = time_mlp(t) + global_img_mlp(img_global) (+ optional body_mlp)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        self.global_img_mlp = nn.Sequential(
            nn.LayerNorm(cfg.image_embed_dim),
            nn.Linear(cfg.image_embed_dim, self.cond_dim),
            nn.SiLU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

        # VTO Extension (ISSUE-003): optional SMPL-X body shape (beta) & pose (theta) conditioning
        self.body_mlp: nn.Module | None = None
        if cfg.use_body_conditioning:
            self.body_mlp = nn.Sequential(
                nn.Linear(cfg.body_shape_dim + cfg.body_pose_dim, self.cond_dim),
                nn.SiLU(),
                nn.Linear(self.cond_dim, self.cond_dim),
            )

        # Learned unconditional null tokens for Classifier-Free Guidance (CFG)
        self.null_image_token = nn.Parameter(torch.zeros(1, 1, self.image_dim))
        self.null_global_cond = nn.Parameter(torch.zeros(1, self.cond_dim))

        # Long skip connections on the second half of latent blocks (Hunyuan-DiT style, Fig. S1)
        self.n_latent_blocks = cfg.latent_blocks
        self.n_skip = self.n_latent_blocks // 2
        self.latent_blocks = nn.ModuleList(
            [
                LatentStreamBlock(
                    latent_dim=self.model_dim,
                    image_dim=self.image_dim,
                    cond_dim=self.cond_dim,
                    num_heads=cfg.latent_heads,
                    ffn_dim=cfg.latent_ffn_dim,
                    use_skip_merge=(i >= self.n_latent_blocks - self.n_skip),
                )
                for i in range(self.n_latent_blocks)
            ]
        )

        # Interleave image-stream blocks every 3 latent blocks (Paper Table S5)
        self.img_block_positions = set(
            min(self.n_latent_blocks - 1, (k + 1) * max(1, self.n_latent_blocks // max(cfg.image_blocks, 1)))
            for k in range(cfg.image_blocks)
        )
        self.image_blocks = nn.ModuleList(
            [
                ImageStreamBlock(
                    image_dim=self.image_dim,
                    latent_dim=self.model_dim,
                    cond_dim=self.cond_dim,
                    num_heads=cfg.image_heads,
                    ffn_dim=cfg.image_ffn_dim,
                )
                for _ in range(len(self.img_block_positions))
            ]
        )

        self.out_norm = RMSNorm(self.model_dim)
        self.out_ada = AdaLNModulation(self.cond_dim, self.model_dim, num_params=2)
        self.vel_out = nn.Linear(self.model_dim, latent_dim)
        nn.init.zeros_(self.vel_out.weight)
        nn.init.zeros_(self.vel_out.bias)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        image_tokens: torch.Tensor,
        image_global: torch.Tensor | None = None,
        cond_drop_mask: torch.Tensor | None = None,
        body_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity field v_hat(Z_t, t | image, [body]).

        Args:
            z_t: (B, N, latent_dim) noisy Hilbert-ordered latents.
            t: (B,) flow timesteps in [0, 1].
            image_tokens: (B, M, image_embed_dim) fused frozen ViT/DINOv3 patch tokens.
            image_global: Optional (B, image_embed_dim) CLS/register pooled vector.
            cond_drop_mask: Optional (B,) bool tensor; True drops image cond for CFG.
            body_params: Optional (B, body_shape_dim + body_pose_dim) SMPL-X params (ISSUE-003).

        Returns:
            Velocity prediction (B, N, latent_dim).
        """
        b = z_t.shape[0]
        h = self.latent_in(z_t)
        img_h = self.fusion_mlp(image_tokens)

        if image_global is None:
            image_global = image_tokens.mean(dim=1)
        g_cond = self.global_img_mlp(image_global)

        # Apply CFG condition dropout cleanly per batch item
        if cond_drop_mask is not None:
            drop_img = cond_drop_mask.view(b, 1, 1)
            drop_g = cond_drop_mask.view(b, 1)
            img_h = torch.where(drop_img, self.null_image_token.expand_as(img_h), img_h)
            g_cond = torch.where(drop_g, self.null_global_cond.expand_as(g_cond), g_cond)

        t_emb = self.time_mlp(_sinusoidal_time_embedding(t, self.cond_dim).to(z_t.dtype))
        c = t_emb + g_cond

        if self.body_mlp is not None and body_params is not None:
            c = c + self.body_mlp(body_params.to(z_t.dtype))

        skips: list[torch.Tensor] = []
        img_idx = 0
        for i, l_block in enumerate(self.latent_blocks):
            skip_feat = None
            if i >= self.n_latent_blocks - self.n_skip:
                mirror_idx = (self.n_latent_blocks - 1) - i
                if mirror_idx < len(skips):
                    skip_feat = skips[mirror_idx]
            h = l_block(h, img_h, c, skip_feat=skip_feat)
            if i < self.n_skip:
                skips.append(h)

            if (i + 1) in self.img_block_positions and img_idx < len(self.image_blocks):
                img_h = self.image_blocks[img_idx](img_h, h, c)
                img_idx += 1

        shift, scale = self.out_ada(c)
        h = self.out_norm(h) * (1.0 + scale) + shift
        return self.vel_out(h)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
