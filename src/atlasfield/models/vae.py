"""Single-asset AtlasField VAE. All query coordinates are supplied in [0, 1]."""
import torch
from torch import nn
from dataclasses import dataclass
from torch.nn.attention import SDPBackend, sdpa_kernel
from .layers import TransformerBlock as Block, fourier, siren


@dataclass
class FieldOutputs:
    """Batched field values with optional UV derivatives."""
    xyz: torch.Tensor | None = None
    appearance: torch.Tensor | None = None
    support: torch.Tensor | None = None
    partner_uv: torch.Tensor | None = None
    open_logit: torch.Tensor | None = None
    du: torch.Tensor | None = None
    dv: torch.Tensor | None = None
    normal: torch.Tensor | None = None
    tangent_norm: torch.Tensor | None = None


class AtlasFieldEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        w = cfg.model_dim
        self.input = nn.Linear(10 + 4*cfg.uv_fourier_octaves + 6*cfg.xyz_fourier_octaves, w)
        self.initial = Block(cfg)
        self.stages = nn.ModuleList(nn.ModuleList(Block(cfg) for _ in range(3))
                                    for _ in range(4))
        self.mean = nn.Linear(w, cfg.latent_dim)
        self.logvar = nn.Parameter(torch.tensor(-4.))

    def features(self, p):
        return torch.cat((fourier(2*p["uv"]-1, self.cfg.uv_fourier_octaves),
                          fourier(p["xyz"], self.cfg.xyz_fourier_octaves),
                          p["support"], p["appearance"]), -1)

    def forward(self, anchor_inputs, sample_sets):
        x = self.initial(self.input(self.features(anchor_inputs)))
        for (cross, a, b), key in zip(self.stages, ("uniform", "curvature", "boundary", "texture")):
            x = b(a(cross(x, self.input(self.features(sample_sets[key])))))
        return self.mean(x), self.logvar.expand(len(x), 1, 1)


class AtlasFieldDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        w = cfg.model_dim
        self.refiner = nn.Sequential(nn.Linear(cfg.latent_dim, w),
                                     *(Block(cfg) for _ in range(cfg.refiner_blocks)))
        self.query = nn.Linear(2 + 4*cfg.query_uv_fourier_octaves, w)
        self.cross = Block(cfg)
        self.norm = nn.RMSNorm(w)
        self.xyz = siren(cfg, 3)
        self.color = siren(cfg, 4)
        self.support = siren(cfg, 1)
        self.boundary = siren(cfg, 3, boundary=True)

    def refine(self, z):
        return self.refiner(z)

    def field(self, uv, z):
        q = self.query(fourier(2*uv-1, self.cfg.query_uv_fourier_octaves, smooth=True))
        return self.norm(self.cross(q, z))

    def predict(self, uv, z):
        h = self.field(uv, z)
        b = self.boundary(h)
        return torch.cat((self.xyz(h), self.color(h).sigmoid(), self.support(h),
                          .5*(1+b[..., :2].tanh()), b[..., 2:]), -1)


    def derivatives(self, uv, refined):
        def xyz(q):
            return self.xyz(self.field(q, refined))

        with sdpa_kernel(SDPBackend.MATH):
            return [torch.func.jvp(xyz, (uv,), (axis.expand_as(uv),))[1]
                    for axis in torch.eye(2, device=uv.device)]

    def decode_queries(self, uv, z_tilde, eval_boundary=True, eval_support_only=False,
                       eval_diff=False, chunk_size=None):
        refined = z_tilde
        chunks = uv.split(chunk_size or self.cfg.decode_chunk_size, dim=-2)
        if eval_support_only:
            sdf = [self.support(self.field(q, refined)) for q in chunks]
            return FieldOutputs(support=torch.cat(sdf, -2))
        y = torch.cat([self.predict(q, refined) for q in chunks], -2)
        out = FieldOutputs(xyz=y[..., :3], appearance=y[..., 3:7], support=y[..., 7:8])
        if eval_boundary:
            out.partner_uv, out.open_logit = y[..., 8:10], y[..., 10:]
        if eval_diff:
            pairs = [self.derivatives(q, refined) for q in chunks]
            out.du, out.dv = [torch.cat(v, -2) for v in zip(*pairs)]
            cross = torch.linalg.cross(out.dv, out.du)
            out.tangent_norm = cross.norm(dim=-1, keepdim=True)
            out.normal = nn.functional.normalize(cross, dim=-1)
        return out


class AtlasFieldVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = AtlasFieldEncoder(cfg)
        self.decoder = AtlasFieldDecoder(cfg)

    def encode(self, anchor_inputs, sample_sets):
        return self.encoder(anchor_inputs, sample_sets)

    @staticmethod
    def reparameterize(mean, logvar, sample_posterior=True):
        if sample_posterior:
            return mean + (.5*logvar).exp()*torch.randn_like(mean)
        return mean

    def decode(self, z, uv, eval_boundary=True, eval_support_only=False,
               eval_diff=False, chunk_size=None):
        return self.decoder.decode_queries(uv, self.decoder.refine(z), eval_boundary,
                                           eval_support_only, eval_diff, chunk_size)

    def count_parameters(self):
        def count(module):
            return sum(p.numel() for p in module.parameters())

        ref = count(self.decoder.refiner)
        return dict(total=count(self), encoder=count(self.encoder),
                    refiner=ref, decoder=count(self.decoder)-ref)
