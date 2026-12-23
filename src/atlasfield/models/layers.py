import math

import torch
from torch import nn
from torch.nn import functional as F


def fourier(x, octaves, smooth=False):
    freq = 2. ** torch.arange(octaves, device=x.device, dtype=x.dtype)
    phase = x.unsqueeze(-1) * (math.pi * freq)
    # Bound high-frequency contributions to the decoder's UV derivatives.
    scale = freq.square() if smooth else 1.
    return torch.cat((x, (phase.sin()/scale).flatten(-2),
                      (phase.cos()/scale).flatten(-2)), -1)


RMSNorm = nn.RMSNorm


class FourierFeatures(nn.Module):
    def __init__(self, in_dim, octaves, include_raw=True):
        super().__init__()
        self.octaves = octaves
        self.in_dim = in_dim
        self.include_raw = include_raw

    def forward(self, x):
        y = fourier(x, self.octaves)
        return y if self.include_raw else y[..., self.in_dim:]


class RotaryEmbedding1D(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, -1)
        phase = torch.arange(x.size(-2), device=x.device)[:, None] * (
            10000. ** (-torch.arange(a.size(-1), device=x.device)/a.size(-1)))
        return torch.cat((a*phase.cos()-b*phase.sin(), b*phase.cos()+a*phase.sin()), -1)


class QKNormAttention(nn.Module):
    def __init__(self, dim, num_heads, use_rope=False):
        super().__init__()
        self.h = num_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2*dim)
        self.out = nn.Linear(dim, dim)
        self.rope = RotaryEmbedding1D() if use_rope else nn.Identity()

    def forward(self, x, context=None):
        k, v = self.kv(x if context is None else context).chunk(2, -1)
        q, k, v = [a.unflatten(-1, (self.h, -1)).transpose(-3, -2)
                   for a in (self.q(x), k, v)]
        q, k = [self.rope(F.rms_norm(a, (a.size(-1),), eps=1e-6)) for a in (q, k)]
        att = F.scaled_dot_product_attention(q, k, v)
        return self.out(att.transpose(-3, -2).reshape_as(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w = cfg.model_dim
        self.norm = nn.RMSNorm(w)
        self.attn = QKNormAttention(w, cfg.num_heads)
        hidden = int(w * cfg.mlp_ratio)
        self.ff = nn.Sequential(nn.RMSNorm(w), nn.Linear(w, hidden),
                                nn.GELU(), nn.Linear(hidden, w))

    def forward(self, x, context=None):
        x = x + self.attn(self.norm(x), context)
        return x + self.ff(x)


class Sine(nn.Module):
    def __init__(self, n, m, omega, first):
        super().__init__()
        self.fc = nn.Linear(n, m)
        self.omega = omega
        limit = 1/n if first else math.sqrt(6/n)/omega
        nn.init.uniform_(self.fc.weight, -limit, limit)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return torch.sin(self.omega * self.fc(x))


class SIREN(nn.Sequential):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers, omega_0):
        super().__init__(*(Sine(hidden_dim if i else in_dim, hidden_dim, omega_0, i == 0)
                           for i in range(num_layers - 1)), nn.Linear(hidden_dim, out_dim))


def siren(cfg, outputs, boundary=False):
    layers = cfg.boundary_neck_layers + 1 if boundary else cfg.siren_layers
    return SIREN(cfg.model_dim, cfg.siren_width, outputs, layers, cfg.siren_w0)
