"""Train image-conditioned flow using frozen VAE latents and ResNet-18 features."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atlasfield.config import get_preset_config
from atlasfield.data.dataset_split import build_randomized_garment_catalog, render_garment_conditioning_view
from atlasfield.data.mesh_loader import save_garment_obj_with_uv
from atlasfield.data.sampler import sample_garment_atlas
from atlasfield.meshing import atlas_field_to_mesh
from atlasfield.models import AtlasFieldVAE
from atlasfield.models.flow_generator import AtlasFieldFlowGenerator
from atlasfield.models.sampler_ode import heun_ode_sample, rectified_flow_loss
from atlasfield.optim import HybridMuonAdamW, ModelEMA
from atlasfield.utils.hilbert import farthest_point_sampling_5d, hilbert_sort_indices


class PretrainedFrozenVisionEncoder(nn.Module):
    """Real pretrained ResNet-18 spatial token extractor (offline-safe after 45 MB cache).

    Outputs 8x8 = 64 rich semantic patch tokens projected to `embed_dim` + global pooled vector.
    Drop-in swappable with DINOv3 ViT-L/16 on cloud GPUs (`--preset garment_base`).
    """

    def __init__(self, embed_dim: int = 384) -> None:
        super().__init__()
        backbone = torchvision.models.resnet18(weights="DEFAULT")
        # Keep spatial feature map through layer4 (B, 512, 8, 8 for 256x256 input)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, embed_dim))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for p in self.stem.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, img_bchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (img_bchw - self.mean) / self.std
        feat = self.stem(x).flatten(2).transpose(1, 2)  # (B, 64, 512)
        toks = self.proj(feat)                          # (B, 64, embed_dim)
        glb = toks.mean(dim=1)
        return toks, glb


def _encode_garment_to_hilbert_latent(
    vae: AtlasFieldVAE,
    atlas,
    cfg,
    device: torch.device,
    seed: int = 42,
) -> torch.Tensor:
    batch = sample_garment_atlas(atlas, cfg.sampler, seed=seed)

    def to_t(arr):
        return torch.from_numpy(arr).unsqueeze(0).to(device=device, dtype=torch.float32)

    idx = farthest_point_sampling_5d(batch.uniform.uv, batch.uniform.xyz, num_anchors=cfg.vae.num_latents, seed=0)
    a_uv = batch.uniform.uv[idx]
    anchors = {
        "uv": to_t(a_uv),
        "xyz": to_t(batch.uniform.xyz[idx]),
        "support": to_t(batch.uniform.support[idx]),
        "appearance": to_t(batch.uniform.rgba[idx]),
    }
    sets = {
        k: {
            "uv": to_t(getattr(batch, k).uv),
            "xyz": to_t(getattr(batch, k).xyz),
            "support": to_t(getattr(batch, k).support),
            "appearance": to_t(getattr(batch, k).rgba),
        }
        for k in ("uniform", "curvature", "boundary", "texture")
    }
    with torch.no_grad():
        z_mean, _ = vae.encode(anchors, sets)
    order = hilbert_sort_indices(a_uv, grid_res=cfg.flow.hilbert_grid_res)
    return z_mean[0, order, :]


def _bake_gt_atlas(atlas, res: int = 256) -> np.ndarray:
    canvas = np.zeros((res, res, 4), dtype=np.uint8)
    for p in atlas.panels:
        u0, v0, u1, v1 = p.uv_box
        x0, x1 = max(0, int(np.floor(u0 * res))), min(res, int(np.ceil(u1 * res)))
        y0, y1 = max(0, int(np.floor(v0 * res))), min(res, int(np.ceil(v1 * res)))
        if x1 <= x0 or y1 <= y0:
            continue
        ss, tt = np.meshgrid(np.linspace(0, 1, x1 - x0, dtype=np.float32), np.linspace(0, 1, y1 - y0, dtype=np.float32), indexing="xy")
        rgba = np.clip(np.round(p.eval_rgba(ss.ravel(), tt.ravel()) * 255.0), 0, 255).astype(np.uint8)
        canvas[y0:y1, x0:x1] = rgba.reshape(y1 - y0, x1 - x0, 4)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Owned Flow DiT trainer v2 (pretrained vision + cosine LR)")
    parser.add_argument("--preset", choices=["micro", "garment_base"], default="micro")
    parser.add_argument("--n-train", type=int, default=60)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=4.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    cfg = get_preset_config(args.preset)
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    vae_path = ckpt_dir / "vae_ema_frozen.pt"
    stats_path = ckpt_dir / "latent_stats_train.npz"
    if not vae_path.exists() or not stats_path.exists():
        raise FileNotFoundError("Run scripts/train_vae_and_gate2.py first.")

    # 1. Load frozen EMA AtlasField-VAE + train-only latent normalization
    vae = AtlasFieldVAE(cfg.vae).to(device).eval()
    ckpt = torch.load(vae_path, map_location=device, weights_only=False)
    vae.load_state_dict(ckpt["ema_state_dict"])
    for p in vae.parameters():
        p.requires_grad_(False)

    stats = np.load(stats_path)
    lat_mean = torch.from_numpy(stats["mean"]).to(device=device, dtype=torch.float32)
    lat_std = torch.from_numpy(stats["std"]).to(device=device, dtype=torch.float32)
    print(f"[VAE] Loaded frozen {vae_path.name} + train-only {stats_path.name}")

    # 2. Encode training garments + extract REAL pretrained ResNet-18 visual tokens
    catalog, val_ids = build_randomized_garment_catalog(n_train=args.n_train, n_val=6)
    train_items = [(gid, atlas) for gid, _, _, atlas in catalog if gid not in val_ids]
    val_item = next(((gid, atlas) for gid, _, _, atlas in catalog if gid in val_ids and "tshirt" in gid), train_items[0])

    img_enc = PretrainedFrozenVisionEncoder(embed_dim=cfg.flow.image_embed_dim).to(device).eval()
    views_dir = ROOT / "outputs" / "flow_views"
    views_dir.mkdir(parents=True, exist_ok=True)

    lat_list, tok_list, glb_list = [], [], []
    for gid, atlas in train_items:
        z_raw = _encode_garment_to_hilbert_latent(vae, atlas, cfg, device)
        z_norm = (z_raw - lat_mean) / lat_std
        v_path = views_dir / f"{gid}.png"
        if not v_path.exists():
            render_garment_conditioning_view(atlas, v_path, azim=12.0, size_px=256)
        im_np = np.asarray(Image.open(v_path).convert("RGB"), dtype=np.float32) / 255.0
        im_t = torch.from_numpy(im_np).permute(2, 0, 1).unsqueeze(0).to(device)
        toks, glb = img_enc(im_t)
        lat_list.append(z_norm)
        tok_list.append(toks[0].detach())
        glb_list.append(glb[0].detach())

    z_all = torch.stack(lat_list, dim=0)
    tok_all = torch.stack(tok_list, dim=0)
    glb_all = torch.stack(glb_list, dim=0)
    print(f"[CACHE] Encoded {len(train_items)} garments | z={tuple(z_all.shape)} | pretrained_img_toks={tuple(tok_all.shape)}")

    # 3. Train owned two-stream Flow DiT with linear warm-up + cosine LR decay
    flow = AtlasFieldFlowGenerator(cfg.flow, latent_dim=cfg.vae.latent_dim).to(device)
    print(f"[FLOW] AtlasFieldFlowGenerator params={flow.count_parameters()/1e6:.2f}M | steps={args.steps} | lr={args.lr}")
    opt = HybridMuonAdamW(flow, lr=args.lr, muon_weight_decay=1e-3, adamw_weight_decay=1e-3, adamw_betas=(0.9, 0.99))
    ema = ModelEMA(flow, decay=0.995)

    warmup = max(20, int(0.05 * args.steps))
    min_lr = args.lr * 0.05
    rng = np.random.default_rng(7)
    bs = min(args.batch_size, len(train_items))
    t0 = time.time()

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        opt.set_lr(lr_now)

        idx = rng.integers(0, len(train_items), size=bs)
        flow.train()
        opt.zero_grad(set_to_none=True)
        loss, metrics = rectified_flow_loss(
            flow,
            z_all[idx],
            image_tokens=tok_all[idx],
            image_global=glb_all[idx],
            cond_dropout_prob=cfg.flow.cond_dropout_prob,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opt.step()
        ema.update(flow)

        if step == 1 or step % max(1, args.steps // 6) == 0 or step == args.steps:
            print(f"[FLOW TRAIN] step {step:4d}/{args.steps} | lr={lr_now:.2e} | mse={metrics['flow/mse']:.4f} | t={time.time()-t0:.1f}s")

    # 4. Save improved frozen Flow EMA checkpoint (+ vision projection weights!)
    flow_path = ckpt_dir / "flow_ema_frozen.pt"
    torch.save(
        {
            "preset": args.preset,
            "steps": args.steps,
            "n_train": len(train_items),
            "vision_encoder": "resnet18_pretrained",
            "flow_ema_state_dict": ema.shadow.state_dict(),
            "img_enc_proj_state_dict": img_enc.proj.state_dict(),
        },
        flow_path,
    )
    print(f"[FREEZE] Saved improved Flow DiT checkpoint -> {flow_path}")

    # 5. Sample clean held-out garment at 50 Heun ODE steps & decode at 256^2 / 512^2
    val_gid, val_atlas = val_item
    val_view = views_dir / f"{val_gid}.png"
    render_garment_conditioning_view(val_atlas, val_view, azim=12.0, size_px=256)
    val_img = np.asarray(Image.open(val_view).convert("RGB"))
    im_t = torch.from_numpy(val_img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    v_toks, v_glb = img_enc(im_t)

    ema.shadow.eval()
    gen_norm = heun_ode_sample(
        ema.shadow,
        image_tokens=v_toks,
        num_latents=cfg.vae.num_latents,
        latent_dim=cfg.vae.latent_dim,
        image_global=v_glb,
        num_steps=args.sample_steps,
        cfg_scale=args.cfg_scale,
        seed=42,
    )
    gen_z = gen_norm * lat_std + lat_mean
    z_tilde = vae.decoder.refine(gen_z)

    def eval_s(uv_np):
        q = torch.from_numpy(uv_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        return vae.decoder.decode_queries(q, z_tilde, eval_support_only=True, chunk_size=cfg.vae.decode_chunk_size).support[0].cpu().numpy()

    def eval_x(uv_np):
        q = torch.from_numpy(uv_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        return vae.decoder.decode_queries(q, z_tilde, eval_boundary=False, chunk_size=cfg.vae.decode_chunk_size).xyz[0].cpu().numpy()

    def eval_a(uv_np):
        q = torch.from_numpy(uv_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        return vae.decoder.decode_queries(q, z_tilde, eval_boundary=False, chunk_size=cfg.vae.decode_chunk_size).appearance[0].cpu().numpy()

    def eval_b(uv_np):
        q = torch.from_numpy(uv_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        o = vae.decoder.decode_queries(q, z_tilde, eval_boundary=True, chunk_size=cfg.vae.decode_chunk_size)
        return o.partner_uv[0].cpu().numpy(), torch.sigmoid(o.open_logit[0]).cpu().numpy().reshape(-1)

    cfg.mesher.uv_grid_res = 256
    cfg.mesher.texture_res = 512
    res = atlas_field_to_mesh(eval_x, eval_a, eval_s, cfg.mesher, eval_b, min_chart_area_uv=0.008, max_interior_pts_per_chart=140)
    out_obj = ROOT / "outputs" / "generated_from_flow_v2.obj"
    save_garment_obj_with_uv(res.unwelded_mesh, res.uv_per_vertex, out_obj)
    out_atlas = ROOT / "outputs" / "generated_from_flow_atlas_v2.png"
    Image.fromarray(res.atlas_texture).save(out_atlas)

    gt_atlas = _bake_gt_atlas(val_atlas, res=256)
    panels = [
        (val_img, f"1. Input View\n({val_gid})"),
        (gt_atlas, f"2. Target GT Atlas\n({len(val_atlas.panels)} panels)"),
    ]
    panels.append((res.atlas_texture, f"3. Flow ({args.steps} steps)\nResNet-18, {len(res.charts)} charts, {len(res.seam_pairs)} seams"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax, (im, ttl) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(ttl, color="#ffffff", fontsize=10, pad=6)
        ax.axis("off")
    fig.tight_layout()
    cmp_path = ROOT / "outputs" / "flow_training_preview.png"
    fig.savefig(cmp_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(
        f"[GEN V2 OK] charts={len(res.charts)} | seams={len(res.seam_pairs)} | "
        f"verts={len(res.mesh.vertices)} | saved={cmp_path}"
    )


if __name__ == "__main__":
    main()
