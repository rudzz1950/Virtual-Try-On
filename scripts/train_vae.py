"""Run from atlasfield-vto with python scripts/train_vae.py --steps 700."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atlasfield.config import get_preset_config
from atlasfield.data.parametric_garments import generate_garment
from atlasfield.data.sampler import sample_garment_atlas, _sample_support
from atlasfield.utils.hilbert import farthest_point_sampling_5d
from atlasfield.models.vae import AtlasFieldVAE
from atlasfield.losses import compute_atlasfield_vae_loss
from atlasfield.optim import HybridMuonAdamW, ModelEMA


def samples(cfg, seed, device, garment="tshirt"):
    batch = sample_garment_atlas(generate_garment(garment), cfg.sampler, seed)
    u = batch.uniform
    anchors = farthest_point_sampling_5d(u.uv, u.xyz, cfg.vae.num_latents, seed=0)
    sets = {name: {("appearance" if k == "rgba" else k):
                   torch.as_tensor(v, device=device, dtype=torch.float32)[None]
                   for k, v in vars(getattr(batch, name)).items()}
            for name in ("uniform", "curvature", "boundary", "texture", "support")}
    return sets, {k: v[:, anchors] for k, v in sets["uniform"].items()}


@torch.no_grad()
def evaluate(model, train, anchors, data):
    model.eval()
    mean, _ = model.encode(anchors, train)
    z = model.decoder.refine(mean)[0]
    u, b, o = [SimpleNamespace(**{k: v[0] for k, v in data[name].items()})
               for name in ("uniform", "boundary", "support")]
    y, edge, support = [model.decoder.predict(p.uv, z) for p in (u, b, o)]
    sewn = b.is_open[:, 0] == 0
    partner = model.decoder.predict(b.partner_uv[sewn], z)
    metrics = dict(xyz=(y[:, :3]-u.xyz).abs().mean(),
                   rgb=(y[:, 3:6]-u.appearance[:, :3]).abs().mean(),
                   support_acc=((support[:, 7:8]>0)==(o.support>0)).float().mean(),
                   seam=(edge[sewn, :3]-partner[:, :3]).norm(dim=-1).mean(),
                   partner=(edge[sewn, 8:10]-b.partner_uv[sewn]).abs().mean(),
                   open_acc=((edge[:, 10:]>0)==(b.is_open>0)).float().mean())
    model.train()
    return {k: round(v.item(), 5) for k, v in metrics.items()}


@torch.no_grad()
def grid_iou(model, data, anchors, resolution, garment):
    """Compare the predicted support to the known garment panels at UV cell centers."""
    mean, _ = model.encode(anchors, data)
    axis = (torch.arange(resolution, device=mean.device) + .5) / resolution
    uv = torch.cartesian_prod(axis, axis)
    inside = torch.zeros(len(uv), device=mean.device, dtype=torch.bool)
    for panel in generate_garment(garment).panels:
        u0, v0, u1, v1 = panel.uv_box
        u, v = uv.unbind(-1)
        inside |= (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
    predicted = model.decode(mean, uv[None], eval_support_only=True).support.flatten() <= 0
    return ((inside & predicted).sum() / (inside | predicted).sum()).item()


def main(steps, checkpoint, output, garment):
    torch.manual_seed(0)
    cfg = get_preset_config("micro")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AtlasFieldVAE(cfg.vae).to(device)
    print(device, sum(p.numel() for p in model.parameters()), "parameters")
    start = 0
    if checkpoint:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        start = saved["steps"]
    garment = garment or (saved.get("garment", "tshirt") if checkpoint else "tshirt")
    layered = garment == "layered_outfit"
    output = output or Path("micro_layered.pt" if layered else "micro_hybrid.pt")
    data, anchors = samples(cfg, 0, device, garment)
    validation, _ = samples(cfg, 1, device, garment)
    if layered:
        boxes = [p.uv_box for p in generate_garment(garment).panels]
        edges = data["boundary"]["uv"][0].cpu().numpy()
    print(garment, output)
    print(start, evaluate(model, data, anchors, validation))
    if steps == 0:
        print("training samples", evaluate(model, data, anchors, data))
        print("support IoU", grid_iou(model, data, anchors, cfg.sampler.atlas_grid_res, garment))
        return
    opt = HybridMuonAdamW(model, lr=2e-5 if checkpoint else 1e-4)
    ema = ModelEMA(model)
    if checkpoint and "ema" in saved:
        ema.shadow.load_state_dict(saved["ema"])
    for step in range(start+1, start+steps+1):
        if layered:
            # Refresh decoder-only probes so empty UV regions also get supervision.
            probes = _sample_support(cfg.sampler, boxes, edges, np.random.default_rng(step))
            data["support"] = {k: torch.as_tensor(v, device=device)[None]
                               for k, v in vars(probes).items()}
            if step == start + int(.55*steps):
                opt.set_lr(2e-5)
        if step == start + int(.8*steps):
            opt.set_lr(5e-6)
        opt.zero_grad(set_to_none=True)
        mean, logvar = model.encode(anchors, data)
        z = model.reparameterize(mean, logvar)
        loss, _ = compute_atlasfield_vae_loss(model, mean, logvar, z, data, cfg.loss, step)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        ema.update(model)
        if step % 50 == 0 or step in (start+1, start+steps):
            print(step, round(loss.item(), 4), evaluate(model, data, anchors, validation),
                  "peak MiB", torch.cuda.max_memory_allocated()//2**20,
                  "reserved MiB", torch.cuda.max_memory_reserved()//2**20, flush=True)
            if step == start+steps or (layered and step % 200 == 0):
                torch.save(dict(model=model.state_dict(), steps=step, seed=0, garment=garment,
                                ema=ema.shadow.state_dict()), output)
    print("support IoU", grid_iou(model, data, anchors, cfg.sampler.atlas_grid_res, garment))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--checkpoint", type=Path, help="Warm-start weights with a fresh optimizer")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--garment", choices=["tshirt", "layered_outfit"])
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("Use --steps 0 for evaluation or a positive number for training")
    main(args.steps, args.checkpoint, args.output, args.garment)
