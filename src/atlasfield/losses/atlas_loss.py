import torch
from torch.nn import functional as F
from types import SimpleNamespace


def differential(model, z, u, b, sewn, n, cfg):
    i = torch.randint(len(u.uv), (n,), device=z.device)
    j = sewn[torch.randint(len(sewn), (n,), device=z.device)]
    uv = torch.cat((u.uv[i], b.uv[j], b.partner_uv[j]))
    normal = torch.cat((u.normal[i], b.normal[j], b.partner_normal[j]))

    du, dv = model.derivatives(uv, z)
    tangent = sum(F.smooth_l1_loss(pred[:n], target[i], beta=cfg.tangent_smooth_l1_beta)
                  for pred, target in ((du, u.du), (dv, u.dv)))
    cross = torch.linalg.cross(dv, du)
    valid = cross.norm(dim=-1) > 1e-4
    err = 1 - (F.normalize(cross) * normal).sum(-1)
    weights = torch.where(torch.arange(len(uv), device=z.device) < n,
                          cfg.w_normal, cfg.w_cut_normal)
    return cfg.w_tangent*tangent + (weights*err*valid).sum()/valid.sum().clamp_min(1)


def ramp_scale(step, interval):
    start, end = interval
    return min(1., max(0., (step-start)/max(1, end-start)))


def compute_atlasfield_vae_loss(model, mean, logvar, latent, sets, cfg, step, body_sdf_fn=None):
    """Micro training uses one asset per optimizer step."""
    if len(latent) != 1:
        raise ValueError("Expected one garment per step")
    model = model.decoder
    z = model.refine(latent)[0]
    kl = .5*(mean.square().mean() + logvar.exp().mean() - 1 - logvar.mean())
    kl_scale = ramp_scale(step, cfg.kl_ramp)
    ramp = ramp_scale(step, cfg.diff_ramp)
    data = [SimpleNamespace(**{k: v[0] for k, v in sets[name].items()})
            for name in ("uniform", "curvature", "boundary", "texture", "support")]
    u, c, b, t, o = data
    sewn = torch.where(b.is_open[:, 0] == 0)[0]
    parts = [p.uv for p in data] + [b.partner_uv[sewn]]
    uv = torch.cat(parts)
    pred = torch.cat([model.predict(q, z) for q in uv.split(model.cfg.decode_chunk_size)])
    outputs = pred.split([len(q) for q in parts])
    loss = cfg.w_kl * kl_scale * kl
    l1 = F.l1_loss
    for p, y in zip(data, outputs):
        if p is not t:
            w = cfg.w_support_boundary if p is b or p is o else cfg.w_support_surface
            loss = loss + w*l1(y[:, 7:8], p.support)
        if p is not o:
            loss = loss + cfg.w_rgb*l1(y[:, 3:6], p.appearance[:, :3])
            loss = loss + cfg.w_opacity*l1(y[:, 6:7], p.appearance[:, 3:])
            if p is not t:
                loss = loss + cfg.w_pos*l1(y[:, :3], p.xyz)
    field = loss
    a, partner = outputs[2][sewn], outputs[-1]
    target = b.is_open*(1-cfg.open_label_smoothing) + .5*cfg.open_label_smoothing
    loss = loss + cfg.w_open_bce * F.binary_cross_entropy_with_logits(outputs[2][:, 10:], target)
    for y, q in ((a, b.partner_uv[sewn]), (partner, b.uv[sewn])):
        loss = loss + ramp_scale(step, cfg.partner_uv_ramp)*cfg.w_partner_uv*F.smooth_l1_loss(y[:, 8:10], q, beta=cfg.partner_uv_beta)

    n = min(64, cfg.max_diff_samples_per_set)
    j = sewn[torch.randint(len(sewn), (n,), device=z.device)]
    seg = torch.cat((b.seg_uv_a[j], b.seg_uv_b[j])).reshape(-1, 2)
    left, right = model.xyz(model.field(seg, z)).reshape(2, n, 3, 3)
    cut = cfg.w_paired_pos*l1(a[:, :3], partner[:, :3]) + ramp_scale(step, cfg.cut_seg_pos_ramp)*cfg.w_cut_seg_pos*l1(left, right)
    ref = b.seg_ref_vec[j]
    for side in (left, right):
        vec = side[:, 2] - side[:, 0]
        cut = cut + .5*ramp_scale(step, cfg.cut_seg_dir_ramp)*cfg.w_cut_seg_dir*(1-F.cosine_similarity(vec, ref)).mean()
        cut = cut + .5*ramp_scale(step, cfg.cut_seg_dir_ramp)*cfg.w_cut_anti_collapse*F.relu(.1*ref.norm(dim=-1)-vec.norm(dim=-1)).mean()
    diff = ramp*differential(model, z, u, b, sewn, n, cfg) if ramp else z.new_zeros(())
    collision = z.new_zeros(())
    if cfg.w_collision and body_sdf_fn is not None:
        collision = cfg.w_collision*F.relu(cfg.collision_margin-body_sdf_fn(outputs[0][:, :3])).square().mean()
    return loss + cut + diff + collision, {
        "loss/diff": diff.detach(), "loss/bnd": (loss-field+cut).detach(),
        "loss/collision": collision.detach(),
    }
