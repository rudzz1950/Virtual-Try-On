"""End-to-end Phase 4 pipeline:
  1. Split strictly by garment ID BEFORE rendering views + validate seams/open edges.
  2. Train AtlasField-VAE (micro preset) on the training split ONLY with HybridMuonAdamW + EMA.
  3. Run Gate 2 evaluation on held-out validation garments (including held-out layered_val_01)
     using Phase 3 metric-guided meshing + surface-structure metrics (CD, NC, Cov, FC, FD, PGD).
  4. Freeze EMA checkpoint & estimate per-channel latent normalization strictly on the TRAINING split.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atlasfield.config import get_preset_config
from atlasfield.data.dataset_split import (
    build_randomized_garment_catalog, create_split_and_render_dataset,
    validate_garment_seams_and_open_edges,
)
from atlasfield.data.sampler import sample_garment_atlas
from atlasfield.losses import compute_atlasfield_vae_loss
from atlasfield.metrics.validation import evaluate_atlas
from atlasfield.models import AtlasFieldVAE
from atlasfield.optim import HybridMuonAdamW, ModelEMA
from atlasfield.utils.hilbert import farthest_point_sampling_5d, hilbert_sort_indices


def _batch_to_device(batch, num_anchors: int, device: torch.device):
    def to_t(arr):
        return torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=torch.float32)

    anchor_idx = farthest_point_sampling_5d(batch.uniform.uv, batch.uniform.xyz, num_anchors=num_anchors, seed=0)
    anchor_uv = batch.uniform.uv[anchor_idx]
    anchors = {
        "uv": to_t(anchor_uv),
        "xyz": to_t(batch.uniform.xyz[anchor_idx]),
        "support": to_t(batch.uniform.support[anchor_idx]),
        "appearance": to_t(batch.uniform.rgba[anchor_idx]),
    }
    sets = {}
    for name in ("uniform", "curvature", "texture"):
        s = getattr(batch, name)
        sets[name] = {
            "uv": to_t(s.uv),
            "xyz": to_t(s.xyz),
            "support": to_t(s.support),
            "appearance": to_t(s.rgba),
            "du": to_t(s.du),
            "dv": to_t(s.dv),
            "normal": to_t(s.normal),
        }
    b = batch.boundary
    sets["boundary"] = {
        "uv": to_t(b.uv),
        "xyz": to_t(b.xyz),
        "support": to_t(b.support),
        "appearance": to_t(b.rgba),
        "du": to_t(b.du),
        "dv": to_t(b.dv),
        "normal": to_t(b.normal),
        "partner_uv": to_t(b.partner_uv),
        "partner_xyz": to_t(b.partner_xyz),
        "partner_normal": to_t(b.partner_normal),
        "is_open": to_t(b.is_open),
        "seg_uv_a": to_t(b.seg_uv_a),
        "seg_uv_b": to_t(b.seg_uv_b),
        "seg_ref_vec": to_t(b.seg_ref_vec),
    }
    sets["support"] = {"uv": to_t(batch.support.uv), "support": to_t(batch.support.support)}
    return anchor_uv, anchors, sets


def validate(model, items, cfg, device):
    results = {}
    model.eval()
    for gid, atlas in items:
        try:
            batch = sample_garment_atlas(atlas, cfg.sampler, seed=99)
            _, anchors, sets = _batch_to_device(batch, cfg.vae.num_latents, device)
            result = evaluate_atlas(model, cfg, device, gid, atlas, sets, anchors)
        except Exception as exc:
            result = dict(garment=gid, passed=False, error=repr(exc))
        results[gid] = result
        print(f"[GATE 2 VAL] {gid} | {result}", flush=True)
    return results


def can_freeze(results, expected_ids):
    return (set(results) == set(expected_ids) and all(r["passed"] for r in results.values())
            and any(r["n_ref_components"] > 1 for r in results.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Split dataset, train VAE, run Gate 2, compute train-only latent stats")
    parser.add_argument("--preset", choices=["micro", "garment_base"], default="micro")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-val", type=int, default=20)
    parser.add_argument("--randomized", action="store_true", help="Use randomized 100+/20+ garment catalog with fresh per-step sampling")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", type=Path, help="Start from EMA weights with a fresh optimizer")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "checkpoints")
    args = parser.parse_args()
    if args.steps < 0 or (not args.steps and not args.checkpoint):
        parser.error("Use positive steps or supply a checkpoint for evaluation")
    torch.manual_seed(123)
    start = 0
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["preset"] != args.preset or saved["randomized"] != args.randomized:
            parser.error("Checkpoint preset or dataset differs")
        start = saved["steps"]
        if args.randomized:
            split = json.loads(Path(saved["split_manifest"]).read_text())
            if (split["n_train"], split["n_val"]) != (args.n_train, args.n_val):
                parser.error("Keep the original randomized split sizes")
    ckpt_dir = args.output_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    cfg = get_preset_config(args.preset)
    # Let field & support SDF lock in clean chart silhouettes BEFORE ramping in L_diff
    cfg.loss.diff_ramp = (int(0.35 * args.steps), int(0.70 * args.steps))
    cfg.loss.kl_ramp = (0, max(50, int(0.15 * args.steps)))

    # 1. Garment-level split
    ds_dir = ROOT / "outputs" / "dataset"
    if args.randomized:
        seed = 2026
        catalog, val_ids = build_randomized_garment_catalog(n_train=args.n_train, n_val=args.n_val, seed=seed)
        if args.checkpoint and (split.get("seed", seed) != seed or set(split["val_ids"]) != val_ids):
            parser.error("Checkpoint validation split differs")
        for gid, _, _, atlas in catalog:
            if not validate_garment_seams_and_open_edges(atlas)[0]:
                raise ValueError(f"Invalid UV, seam or open-edge labels for {gid}")
        garment_map = {gid: ("val" if gid in val_ids else "train", atlas) for gid, _, _, atlas in catalog}
        manifest_path = ckpt_dir / "manifest_randomized.json"
        if not any(layered and gid in val_ids for gid, _, layered, _ in catalog) or args.n_train < 5:
            parser.error("Both splits must include a layered garment")
        manifest_path.write_text(
            json.dumps(
                {
                    "split_unit": "garment_id_randomized",
                    "seed": seed,
                    "n_train": args.n_train,
                    "n_val": args.n_val,
                    "train_has_layered": True,
                    "val_has_layered": True,
                    "val_ids": sorted(val_ids),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[DATA] Randomized split: train={args.n_train} | val={args.n_val} (both include layered)")
    else:
        garment_map, manifest_path = create_split_and_render_dataset(ds_dir, view_azims=(0.0, 35.0), render_views=True)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            f"[DATA] Split manifest: {manifest_path} | train={manifest['n_train']} "
            f"(layered={manifest['train_has_layered']}) | val={manifest['n_val']} (layered={manifest['val_has_layered']})"
        )

    train_items = [(gid, atlas) for gid, (sp, atlas) in garment_map.items() if sp == "train"]
    val_items = [(gid, atlas) for gid, (sp, atlas) in garment_map.items() if sp == "val"]

    # 2. Train AtlasFieldVAE on TRAINING split only with warm-up + cosine decay
    model = AtlasFieldVAE(cfg.vae).to(device)
    if args.checkpoint:
        model.load_state_dict(saved["ema_state_dict"])
    opt = HybridMuonAdamW(model, lr=args.lr, muon_weight_decay=1e-2, adamw_weight_decay=1e-2)
    ema = ModelEMA(model, decay=args.ema_decay)

    warmup = max(10, int(0.05 * args.steps))
    min_lr = args.lr * 0.10
    rng = np.random.default_rng(123)
    rng.integers(0, len(train_items), size=start)
    train_cache = None
    if not args.randomized:
        train_cache = []
        for gid, atlas in train_items:
            batch = sample_garment_atlas(atlas, cfg.sampler, seed=42)
            anchor_uv, anchors, sets = _batch_to_device(batch, cfg.vae.num_latents, device)
            train_cache.append((gid, anchor_uv, anchors, sets))

    t0 = time.time()
    for step in range(1, args.steps + 1):
        # Warm-up + cosine LR schedule
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        opt.set_lr(lr_now)

        if args.randomized:
            pick = int(rng.integers(0, len(train_items)))
            gid, atlas = train_items[pick]
            batch = sample_garment_atlas(atlas, cfg.sampler, seed=start+step)
            _, anchors, sets = _batch_to_device(batch, cfg.vae.num_latents, device)
        else:
            gid, _, anchors, sets = train_cache[(step - 1) % len(train_cache)]

        model.train()
        opt.zero_grad(set_to_none=True)
        z_mean, z_logvar = model.encode(anchors, sets)
        z = model.reparameterize(z_mean, z_logvar, sample_posterior=True)
        loss, metrics = compute_atlasfield_vae_loss(model, z_mean, z_logvar, z, sets, cfg.loss, step=start+step)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        ema.update(model)

        if step == 1 or step % 100 == 0 or step == args.steps:
            print(
                f"[TRAIN] step {step:4d}/{args.steps} ({gid:22s}) | lr={lr_now:.2e} | "
                f"total={float(loss.detach()):.4f} | diff={float(metrics['loss/diff']):.4f} | "
                f"bnd={float(metrics['loss/bnd']):.4f} | t={time.time() - t0:.1f}s"
            )

        if step % 200 == 0 or step == args.steps:
            torch.save(dict(preset=args.preset, steps=start+step, randomized=args.randomized,
                            split_manifest=str(manifest_path), ema_state_dict=ema.shadow.state_dict()),
                       ckpt_dir / "vae_ema_candidate.pt")

    results = validate(ema.shadow, val_items, cfg, device)
    (ckpt_dir / "gate2_val.json").write_text(json.dumps(results, indent=2, default=lambda x: x.item()))
    if not can_freeze(results, [gid for gid, _ in val_items]):
        raise SystemExit("Gate 2 failed. No frozen weights or normalization statistics written.")
    if not args.steps:
        return
    ema_path = ckpt_dir / "vae_ema_frozen.pt"
    torch.save(dict(preset=args.preset, steps=start+args.steps, randomized=args.randomized,
                    split_manifest=str(manifest_path), gate2_val=results,
                    ema_state_dict=ema.shadow.state_dict()), ema_path)

    ema.shadow.eval()
    train_latents = []
    stat_items = train_items
    with torch.no_grad():
        for gid, atlas in stat_items:
            batch = sample_garment_atlas(atlas, cfg.sampler, seed=42)
            anchor_uv, anchors, sets = _batch_to_device(batch, cfg.vae.num_latents, device)
            z_mean, _ = ema.shadow.encode(anchors, sets)
            order = hilbert_sort_indices(anchor_uv, grid_res=cfg.flow.hilbert_grid_res)
            z_sorted = z_mean[0, order, :].cpu().numpy()
            train_latents.append(z_sorted)

    stacked = np.concatenate(train_latents, axis=0)
    lat_mean = stacked.mean(axis=0).astype(np.float32)
    lat_std = np.maximum(stacked.std(axis=0), 1e-6).astype(np.float32)
    stats_path = ckpt_dir / "latent_stats_train.npz"
    np.savez(
        stats_path,
        mean=lat_mean,
        std=lat_std,
        split="train_only",
        n_train_garments=len(stat_items),
        train_garment_ids=np.array([x[0] for x in stat_items]),
    )
    print(
        f"[LATENT STATS] Saved train-only Hilbert-ordered normalization -> {stats_path} | "
        f"mean_abs={np.abs(lat_mean).mean():.4f}, std_mean={lat_std.mean():.4f}"
    )


if __name__ == "__main__":
    main()
