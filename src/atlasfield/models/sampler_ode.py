"""Rectified flow training loss and 2nd-order Heun ODE sampler (Paper Sec. A.2 & Table S5).

Training:
  - Linear path Z_t = (1 - t) Z_0 + t Z_1, target velocity v = Z_1 - Z_0
  - Noise-shifted time distribution: t <- 0.76 t / (1 - 0.24 t)
    with half of samples restricted to [0.038, 0.336]
  - Random CFG condition dropout (default p=0.1)

Sampling:
  - 2nd-order Heun ODE solver over uniform time points from t=0 (noise) -> t=1 (data)
  - Classifier-Free Guidance (CFG) scale (paper default: 8.5)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .flow_generator import AtlasFieldFlowGenerator


def sample_flow_times(
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample noise-shifted flow timesteps matching Paper Table S5."""
    u = torch.rand(batch_size, device=device, dtype=torch.float32)
    t_shifted = (0.76 * u) / (1.0 - 0.24 * u)

    # Half of the samples drawn from the shifted distribution restricted to [0.038, 0.336]
    # Invert t = 0.76 u / (1 - 0.24 u) => u = t / (0.76 + 0.24 t)
    u_lo = 0.038 / (0.76 + 0.24 * 0.038)
    u_hi = 0.336 / (0.76 + 0.24 * 0.336)
    u_band = u_lo + (u_hi - u_lo) * torch.rand(batch_size, device=device, dtype=torch.float32)
    t_band = (0.76 * u_band) / (1.0 - 0.24 * u_band)

    use_band = torch.rand(batch_size, device=device) < 0.5
    t = torch.where(use_band, t_band, t_shifted).clamp(1e-4, 1.0 - 1e-4)
    return t.to(dtype)


def rectified_flow_loss(
    model: AtlasFieldFlowGenerator,
    z1: torch.Tensor,
    image_tokens: torch.Tensor,
    image_global: torch.Tensor | None = None,
    cond_dropout_prob: float = 0.1,
    body_params: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute velocity MSE loss along the rectified flow path Z_t = (1-t)Z_0 + tZ_1."""
    b = z1.shape[0]
    z0 = torch.randn_like(z1)
    t = sample_flow_times(b, device=z1.device, dtype=z1.dtype)
    t_view = t.view(b, 1, 1)

    z_t = (1.0 - t_view) * z0 + t_view * z1
    v_target = z1 - z0

    drop_mask = None
    if cond_dropout_prob > 0.0 and model.training:
        drop_mask = torch.rand(b, device=z1.device) < cond_dropout_prob

    v_pred = model(
        z_t,
        t,
        image_tokens=image_tokens,
        image_global=image_global,
        cond_drop_mask=drop_mask,
        body_params=body_params,
    )
    loss = F.mse_loss(v_pred, v_target)
    return loss, {"flow/mse": float(loss.detach()), "flow/t_mean": float(t.mean().detach())}


@torch.no_grad()
def heun_ode_sample(
    model: AtlasFieldFlowGenerator,
    image_tokens: torch.Tensor,
    num_latents: int,
    latent_dim: int,
    image_global: torch.Tensor | None = None,
    body_params: torch.Tensor | None = None,
    num_steps: int = 50,
    cfg_scale: float = 7.5,
    seed: int | None = None,
) -> torch.Tensor:
    """Generate Hilbert-ordered AtlasField latents using Heun's 2nd-order ODE solver with CFG."""
    b = image_tokens.shape[0]
    device = image_tokens.device
    dtype = image_tokens.dtype

    gen = None
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((b, num_latents, latent_dim), device=device, dtype=dtype, generator=gen)

    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
    drop_true = torch.ones(b, dtype=torch.bool, device=device)
    drop_false = torch.zeros(b, dtype=torch.bool, device=device)

    def _guided_velocity(z_cur: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
        t_vec = t_scalar.expand(b)
        v_cond = model(
            z_cur,
            t_vec,
            image_tokens=image_tokens,
            image_global=image_global,
            cond_drop_mask=drop_false,
            body_params=body_params,
        )
        if cfg_scale == 1.0:
            return v_cond
        v_uncond = model(
            z_cur,
            t_vec,
            image_tokens=image_tokens,
            image_global=image_global,
            cond_drop_mask=drop_true,
            body_params=body_params,
        )
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    for i in range(num_steps):
        t_cur = ts[i]
        t_nxt = ts[i + 1]
        dt = t_nxt - t_cur

        v1 = _guided_velocity(z, t_cur)
        z_euler = z + dt * v1
        if i == num_steps - 1:
            z = z_euler
        else:
            v2 = _guided_velocity(z_euler, t_nxt)
            z = z + 0.5 * dt * (v1 + v2)

    return z
