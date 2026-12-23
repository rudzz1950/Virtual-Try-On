"""Hybrid Muon + AdamW optimizer and EMA tracker (Paper Sec. A.1 & Table S4).

Muon [Jordan et al., 2024] updates 2D weight matrices via Newton-Schulz
orthogonalization of Nesterov momentum (scaled to match AdamW's RMS update norm),
while AdamW updates biases, normalization weights, and non-2D parameters.
"""

from __future__ import annotations

import copy
import math
from typing import Iterable

import torch
import torch.nn as nn
from torch.optim import Optimizer


def _zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate orthogonalization of a 2D gradient matrix via quintic Newton-Schulz."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True
    else:
        transposed = False

    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        mat_a = x @ x.T
        mat_b = b * mat_a + c * (mat_a @ mat_a)
        x = a * x + mat_b @ x

    if transposed:
        x = x.T
    return x.type_as(g)


class Muon(Optimizer):
    """Muon optimizer for 2D weight matrices with AdamW-matched RMS update scaling."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
        momentum: float = 0.95,
        weight_decay: float = 1e-1,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    continue

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - mom)
                update = g.lerp(buf, mom) if nesterov else buf

                ortho = _zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Scale to match AdamW's RMS update norm (0.2 * sqrt(max(rows, cols)))
                rows, cols = p.shape
                rms_scale = 0.2 * math.sqrt(max(rows, cols))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * rms_scale)

        return loss


class HybridMuonAdamW:
    """Pairs Muon for 2D weight matrices with AdamW for 1D/bias/norm parameters."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        muon_weight_decay: float = 1e-1,
        adamw_weight_decay: float = 1e-2,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        momentum: float = 0.95,
    ) -> None:
        muon_params = []
        adamw_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "norm" not in name.lower() and "bias" not in name.lower():
                muon_params.append(p)
            else:
                adamw_params.append(p)

        self.muon = (
            Muon(muon_params, lr=lr, momentum=momentum, weight_decay=muon_weight_decay)
            if muon_params
            else None
        )
        self.adamw = (
            torch.optim.AdamW(
                adamw_params,
                lr=lr,
                betas=adamw_betas,
                weight_decay=adamw_weight_decay,
            )
            if adamw_params
            else None
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def set_lr(self, lr: float) -> None:
        for opt in (self.muon, self.adamw):
            if opt is not None:
                for pg in opt.param_groups:
                    pg["lr"] = lr

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()


class ModelEMA:
    """Exponential moving average of model weights (Paper Sec. A.1: decay=0.9999)."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for s_p, m_p in zip(self.shadow.parameters(), model.parameters()):
            s_p.data.mul_(d).add_(m_p.data, alpha=1.0 - d)
        for s_b, m_b in zip(self.shadow.buffers(), model.buffers()):
            s_b.data.copy_(m_b.data)
