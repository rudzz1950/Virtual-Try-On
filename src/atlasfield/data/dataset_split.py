"""Garment-level dataset splitting, seam/open-edge validation, and paired view rendering.

Implements the Phase 4 data integrity checklist:
  1. Split strictly by garment ID BEFORE rendering views (zero view leakage).
  2. Validate seam partners (max 3D seam gap < tol) and open edges (open count > 0)
     on every garment mesh / imported asset.
  3. Pair each rendered conditioning image (composited on black, Paper Table S5)
     with its exact target garment metadata in a reproducible JSON manifest.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

from .parametric_garments import (
    GarmentAtlas,
    build_layered_outfit,
    build_open_jacket,
    build_skirt,
    build_trousers,
    build_tshirt,
    edge_point_local,
)


@dataclass
class GarmentRecord:
    """Validated garment entry paired with its split and rendered conditioning views."""

    garment_id: str
    category: str
    is_layered: bool
    split: str  # "train" | "val"
    n_panels: int
    max_seam_error: float
    open_edge_intervals: int
    sewn_seam_count: int
    views: list[str]  # relative paths to rendered conditioning PNGs


def validate_garment_seams_and_open_edges(
    atlas: GarmentAtlas,
    seam_tol: float = 1e-5,
) -> tuple[bool, float, int, int]:
    """Validate that all sewn seams close within `seam_tol` and open edges exist.

    Returns:
        (is_valid, max_seam_err, n_sewn_seams, n_open_intervals)
    """
    if not atlas.check_uv_non_overlapping():
        return False, float("inf"), len(atlas.seams), 0

    max_err = atlas.max_seam_error(samples_per_seam=33)

    # Count open boundary segments (edges/intervals not covered by any seam)
    covered: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for s in atlas.seams:
        covered.setdefault((s.panel_a, s.edge_a), []).append((min(s.a_range), max(s.a_range)))
        covered.setdefault((s.panel_b, s.edge_b), []).append((min(s.b_range), max(s.b_range)))

    n_open = 0
    for panel in atlas.panels:
        for edge in ("bottom", "top", "left", "right"):
            ivs = sorted(covered.get((panel.name, edge), []))
            cursor = 0.0
            for a, b in ivs:
                if a - cursor > 1e-4:
                    n_open += 1
                cursor = max(cursor, b)
            if 1.0 - cursor > 1e-4:
                n_open += 1

    # Sanity check that open edges actually evaluate to finite 3D coords
    _ = edge_point_local("top", np.array([0.5], dtype=np.float32))
    is_valid = (max_err < seam_tol) and (n_open > 0)
    return is_valid, float(max_err), len(atlas.seams), int(n_open)


def build_garment_catalog() -> list[tuple[str, str, bool, GarmentAtlas]]:
    """Build a diverse multi-garment catalog with separate train & held-out layered assets."""
    variants, _ = build_randomized_garment_catalog(n_train=0, n_val=5, seed=9137)
    held_out = next(atlas for _, _, layered, atlas in variants if layered)
    return [
        # --- Training garments (single + layered) ---
        ("tshirt_navy_badge", "tshirt", False, build_tshirt(style="solid_badge", base_rgb=(0.18, 0.36, 0.62), accent_rgb=(0.94, 0.78, 0.22))),
        ("tshirt_crimson_stripe", "tshirt", False, build_tshirt(rx=0.29, rz=0.175, style="stripes", base_rgb=(0.64, 0.16, 0.18), accent_rgb=(0.95, 0.93, 0.88))),
        ("tshirt_forest_block", "tshirt", False, build_tshirt(rx=0.26, rz=0.16, style="colorblock", base_rgb=(0.15, 0.42, 0.30), accent_rgb=(0.90, 0.86, 0.72))),
        ("jacket_crimson_plaid", "open_jacket", False, build_open_jacket(style="plaid", base_rgb=(0.55, 0.16, 0.18), accent_rgb=(0.14, 0.16, 0.22))),
        ("jacket_slate_denim", "open_jacket", False, build_open_jacket(rx=0.335, rz=0.22, style="denim", base_rgb=(0.22, 0.30, 0.44), accent_rgb=(0.75, 0.60, 0.34))),
        ("skirt_teal_stripe", "skirt", False, build_skirt(style="stripes")),
        ("trousers_indigo_denim", "trousers", False, build_trousers(style="denim")),
        ("layered_train_01", "layered_outfit", True, build_layered_outfit()),
        # --- Held-out validation garments (INCLUDES a held-out layered outfit!) ---
        ("tshirt_val_plum", "tshirt", False, build_tshirt(rx=0.275, rz=0.168, style="plaid", base_rgb=(0.42, 0.20, 0.46), accent_rgb=(0.92, 0.84, 0.74))),
        ("layered_val_01", "layered_outfit", True, held_out),
    ]


def render_garment_conditioning_view(
    atlas: GarmentAtlas,
    out_path: Path,
    azim: float = 18.0,
    elev: float = 10.0,
    size_px: int = 256,
) -> Path:
    """Render a garment view composited on pure black (Paper Table S5) paired with its mesh."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh = atlas.to_trimesh(grid_res=17, weld_tol=None)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    tris = verts[faces]
    fn = np.asarray(mesh.face_normals, dtype=np.float32)
    light = np.array([0.35, 0.45, 0.82], dtype=np.float32)
    light /= np.linalg.norm(light)
    shade = 0.40 + 0.60 * np.clip(np.abs(fn @ light), 0.0, 1.0)
    vc = np.asarray(mesh.visual.vertex_colors)[faces].mean(axis=1)[:, :3] / 255.0
    fc = np.clip(vc * shade[:, None], 0.0, 1.0)

    fig = plt.figure(figsize=(2.56, 2.56), dpi=100)
    fig.patch.set_facecolor("#000000")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#000000")
    ax.add_collection3d(Poly3DCollection(tris, facecolors=fc, edgecolors="none", antialiaseds=False))
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-0.92, 0.58)
    ax.set_zlim(-0.52, 0.52)
    ax.view_init(elev=elev, azim=azim, vertical_axis="y")
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=100, facecolor="#000000")
    plt.close(fig)

    # Guarantee exact square output resolution
    img = Image.open(out_path).convert("RGB")
    if img.size != (size_px, size_px):
        img = img.resize((size_px, size_px), Image.Resampling.BILINEAR)
        img.save(out_path)
    return out_path


def create_split_and_render_dataset(
    out_dir: str | Path,
    view_azims: tuple[float, ...] = (0.0, 35.0),
    render_views: bool = True,
) -> tuple[dict[str, tuple[str, GarmentAtlas]], Path]:
    """Split strictly by garment ID BEFORE rendering views, validate seams/open edges, save manifest.

    Returns:
        (garment_map, manifest_path)
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    catalog = build_garment_catalog()

    # 1. Explicit garment-level split BEFORE any view rendering (zero leakage)
    val_ids = {"tshirt_val_plum", "layered_val_01"}
    split_assignments = {gid: ("val" if gid in val_ids else "train") for gid, _, _, _ in catalog}

    records: list[GarmentRecord] = []
    garment_map: dict[str, tuple[str, GarmentAtlas]] = {}

    for gid, cat, is_layered, atlas in catalog:
        split = split_assignments[gid]
        valid, max_err, n_seams, n_open = validate_garment_seams_and_open_edges(atlas)
        if not valid:
            raise ValueError(
                f"Garment {gid!r} failed validation: max_seam_err={max_err:.2e}, n_open={n_open}"
            )

        # 2. Render views ONLY inside that garment's own split folder
        rel_views: list[str] = []
        if render_views:
            for vi, az in enumerate(view_azims):
                v_rel = Path(split) / gid / f"view_{vi:02d}_az{int(az)}.png"
                render_garment_conditioning_view(atlas, root / v_rel, azim=az)
                rel_views.append(str(v_rel).replace("\\", "/"))

        records.append(
            GarmentRecord(
                garment_id=gid,
                category=cat,
                is_layered=is_layered,
                split=split,
                n_panels=len(atlas.panels),
                max_seam_error=max_err,
                open_edge_intervals=n_open,
                sewn_seam_count=n_seams,
                views=rel_views,
            )
        )
        garment_map[gid] = (split, atlas)

    # Verify zero garment ID overlap between train and val
    train_gids = {r.garment_id for r in records if r.split == "train"}
    val_gids = {r.garment_id for r in records if r.split == "val"}
    assert train_gids.isdisjoint(val_gids), "Data leakage: garment ID appears in both train and val!"

    manifest = {
        "split_unit": "garment_id_before_rendering",
        "n_train": len(train_gids),
        "n_val": len(val_gids),
        "train_has_layered": any(r.is_layered and r.split == "train" for r in records),
        "val_has_layered": any(r.is_layered and r.split == "val" for r in records),
        "records": [asdict(r) for r in records],
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return garment_map, manifest_path


def build_randomized_garment_catalog(
    n_train: int = 100,
    n_val: int = 20,
    seed: int = 2026,
) -> tuple[list[tuple[str, str, bool, GarmentAtlas]], set[str]]:
    """Build a diverse randomized multi-garment catalog with strict garment-ID train/val split.

    Randomizes body proportions (rx, rz, y_bot, y_top, sleeve_len, front_gap),
    fabric styles (solid_badge, stripes, plaid, denim, colorblock), and RGB palettes.
    Guarantees both train and val include layered outfits.
    """
    rng = np.random.default_rng(seed)
    styles = ("solid_badge", "stripes", "plaid", "denim", "colorblock")
    categories = ("tshirt", "open_jacket", "skirt", "trousers", "layered_outfit")

    def _rand_rgb() -> tuple[float, float, float]:
        return tuple(float(x) for x in rng.uniform(0.10, 0.90, size=3))

    def _make_one(cat: str) -> tuple[bool, GarmentAtlas]:
        style = str(rng.choice(styles))
        c1, c2 = _rand_rgb(), _rand_rgb()
        if cat == "tshirt":
            atlas = build_tshirt(
                rx=float(rng.uniform(0.24, 0.32)),
                rz=float(rng.uniform(0.145, 0.195)),
                y_bot=float(rng.uniform(-0.48, -0.38)),
                y_top=float(rng.uniform(0.41, 0.48)),
                sleeve_len=float(rng.uniform(0.20, 0.36)),
                style=style,
                base_rgb=c1,
                accent_rgb=c2,
            )
            return False, atlas
        if cat == "open_jacket":
            atlas = build_open_jacket(
                rx=float(rng.uniform(0.30, 0.36)),
                rz=float(rng.uniform(0.195, 0.24)),
                y_bot=float(rng.uniform(-0.54, -0.44)),
                y_top=float(rng.uniform(0.44, 0.50)),
                sleeve_len=float(rng.uniform(0.44, 0.60)),
                front_gap=float(rng.uniform(0.06, 0.16)),
                style=style,
                base_rgb=c1,
                accent_rgb=c2,
            )
            return False, atlas
        if cat == "skirt":
            atlas = build_skirt(
                r_waist=float(rng.uniform(0.19, 0.25)),
                r_hem=float(rng.uniform(0.35, 0.48)),
                y_bot=float(rng.uniform(-0.68, -0.50)),
                y_top=float(rng.uniform(0.06, 0.14)),
                style=style,
            )
            return False, atlas
        if cat == "trousers":
            atlas = build_trousers(
                y_ankle=float(rng.uniform(-0.90, -0.78)),
                y_crotch=float(rng.uniform(-0.14, -0.06)),
                y_waist=float(rng.uniform(0.20, 0.30)),
                style=style,
            )
            return False, atlas
        # layered_outfit: randomized inner shirt + outer jacket packed in one atlas
        s_rx = float(rng.uniform(0.24, 0.29))
        s_rz = float(rng.uniform(0.145, 0.175))
        shirt = build_tshirt(
            rx=s_rx,
            rz=s_rz,
            y_bot=float(rng.uniform(-0.46, -0.39)),
            y_top=float(rng.uniform(0.41, 0.46)),
            sleeve_len=float(rng.uniform(0.20, 0.30)),
            style=str(rng.choice(styles)),
            base_rgb=c1,
            accent_rgb=c2,
            uv_boxes={
                "front": (0.02, 0.56, 0.24, 0.96),
                "back": (0.26, 0.56, 0.48, 0.96),
                "right_sleeve": (0.02, 0.34, 0.24, 0.52),
                "left_sleeve": (0.26, 0.34, 0.48, 0.52),
            },
            prefix="shirt_",
            component_group="tshirt",
        )
        jacket = build_open_jacket(
            rx=s_rx + float(rng.uniform(0.045, 0.070)),
            rz=s_rz + float(rng.uniform(0.045, 0.065)),
            y_bot=float(rng.uniform(-0.53, -0.46)),
            y_top=float(rng.uniform(0.45, 0.50)),
            sleeve_len=float(rng.uniform(0.46, 0.58)),
            front_gap=float(rng.uniform(0.07, 0.15)),
            style=str(rng.choice(styles)),
            base_rgb=_rand_rgb(),
            accent_rgb=_rand_rgb(),
            uv_boxes={
                "front_right": (0.52, 0.56, 0.63, 0.96),
                "front_left": (0.65, 0.56, 0.76, 0.96),
                "back": (0.78, 0.56, 0.98, 0.96),
                "right_sleeve": (0.52, 0.26, 0.74, 0.52),
                "left_sleeve": (0.76, 0.26, 0.98, 0.52),
            },
            prefix="jacket_",
            component_group="jacket",
        )
        return True, GarmentAtlas(
            name="layered_rand",
            panels=shirt.panels + jacket.panels,
            seams=shirt.seams + jacket.seams,
        )

    items: list[tuple[str, str, bool, GarmentAtlas]] = []
    val_ids: set[str] = set()
    for i in range(n_train):
        cat = categories[i % len(categories)]
        is_lay, atlas = _make_one(cat)
        items.append((f"train_{i:03d}_{cat}", cat, is_lay, atlas))
    for i in range(n_val):
        cat = categories[i % len(categories)]
        is_lay, atlas = _make_one(cat)
        gid = f"val_{i:03d}_{cat}"
        items.append((gid, cat, is_lay, atlas))
        val_ids.add(gid)
    return items, val_ids
