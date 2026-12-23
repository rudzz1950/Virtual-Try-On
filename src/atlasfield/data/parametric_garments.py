"""Procedural parametric multi-panel 3D garments with exact UV sewing atlases.

Addresses Phase 1 of ISSUE-002 (Real-World Clothing Data Gap) by producing
realistic, multi-panel garments with:
  - Non-overlapping 2D UV charts packed in [0, 1]^2
  - Exact analytical 3D positions x(q), tangents (dx/du, dx/dv), and unit normals n(q)
  - Exact ground-truth seam partner correspondences T(q) with ||x(T(q)) - x(q)|| == 0
  - Exact open-boundary definitions (necklines, hems, cuffs, jacket center-front)
  - Diverse procedural fabric textures (stripes, plaid, color-block + chest logo)
  - Multi-layer outfits (e.g., T-shirt + Open Jacket) in one shared atlas with
    separate connected components so AtlasField's non-fusion property is directly testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
import trimesh

EdgeSide = Literal["bottom", "top", "left", "right"]


def edge_point_local(edge: EdgeSide, param: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 1D parameter in [0, 1] along a panel edge to local (s, t) coordinates."""
    p = np.asarray(param, dtype=np.float32)
    zeros = np.zeros_like(p)
    ones = np.ones_like(p)
    if edge == "bottom":
        return p, zeros
    if edge == "top":
        return p, ones
    if edge == "left":
        return zeros, p
    if edge == "right":
        return ones, p
    raise ValueError(f"Unknown edge: {edge!r}")


@dataclass
class SeamSpec:
    """Directed sewing correspondence between intervals on two panel edges.

    For tau in [0, 1]:
      param_a = a_range[0] + tau * (a_range[1] - a_range[0])
      param_b = b_range[0] + tau * (b_range[1] - b_range[0])
    gives identical 3D points on panel_a and panel_b.
    """

    panel_a: str
    edge_a: EdgeSide
    a_range: tuple[float, float]
    panel_b: str
    edge_b: EdgeSide
    b_range: tuple[float, float]


@dataclass
class GarmentPanel:
    """Single 2D sewing-pattern chart mapped smoothly to 3D surface geometry & fabric color."""

    name: str
    component_group: str  # e.g., "tshirt", "jacket", "skirt", "trousers"
    uv_box: tuple[float, float, float, float]  # (u0, v0, u1, v1) in [0, 1]^2
    xyz_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    rgba_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]

    def local_to_atlas_uv(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        u0, v0, u1, v1 = self.uv_box
        u = u0 + np.asarray(s, dtype=np.float32) * (u1 - u0)
        v = v0 + np.asarray(t, dtype=np.float32) * (v1 - v0)
        return np.stack([u, v], axis=-1)

    def eval_xyz(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self.xyz_fn(np.asarray(s, dtype=np.float32), np.asarray(t, dtype=np.float32)).astype(
            np.float32
        )

    def eval_rgba(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        return self.rgba_fn(np.asarray(s, dtype=np.float32), np.asarray(t, dtype=np.float32)).astype(
            np.float32
        )

    def eval_tangents_and_normal(
        self, s: np.ndarray, t: np.ndarray, eps: float = 1e-4
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute atlas-UV tangents dx/du, dx/dv and unit normal via central differences."""
        s_a = np.asarray(s, dtype=np.float32)
        t_a = np.asarray(t, dtype=np.float32)
        u0, v0, u1, v1 = self.uv_box
        du_span = max(u1 - u0, 1e-6)
        dv_span = max(v1 - v0, 1e-6)

        s_lo = np.clip(s_a - eps, 0.0, 1.0)
        s_hi = np.clip(s_a + eps, 0.0, 1.0)
        t_lo = np.clip(t_a - eps, 0.0, 1.0)
        t_hi = np.clip(t_a + eps, 0.0, 1.0)

        dx_ds = (self.eval_xyz(s_hi, t_a) - self.eval_xyz(s_lo, t_a)) / np.maximum(
            s_hi - s_lo, 1e-6
        )[..., None]
        dx_dt = (self.eval_xyz(s_a, t_hi) - self.eval_xyz(s_a, t_lo)) / np.maximum(
            t_hi - t_lo, 1e-6
        )[..., None]

        du = dx_ds / du_span
        dv = dx_dt / dv_span
        cross = np.cross(dv, du)
        norm = np.linalg.norm(cross, axis=-1, keepdims=True)
        normal = cross / np.maximum(norm, 1e-8)
        return du.astype(np.float32), dv.astype(np.float32), normal.astype(np.float32)


@dataclass
class GarmentAtlas:
    """Complete multi-panel garment (or layered outfit) with exact UV charts and seams."""

    name: str
    panels: list[GarmentPanel]
    seams: list[SeamSpec] = field(default_factory=list)

    def panel_by_name(self, name: str) -> GarmentPanel:
        for p in self.panels:
            if p.name == name:
                return p
        raise KeyError(f"Panel {name!r} not found in garment {self.name!r}")

    def check_uv_non_overlapping(self, min_margin: float = 1e-3) -> bool:
        """Verify all panel UV boxes lie strictly inside [0, 1]^2 without overlap."""
        for p in self.panels:
            u0, v0, u1, v1 = p.uv_box
            if not (0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0):
                return False
        for i in range(len(self.panels)):
            a0, b0, a1, b1 = self.panels[i].uv_box
            for j in range(i + 1, len(self.panels)):
                c0, d0, c1, d1 = self.panels[j].uv_box
                sep_u = (a1 + min_margin <= c0) or (c1 + min_margin <= a0)
                sep_v = (b1 + min_margin <= d0) or (d1 + min_margin <= b0)
                if not (sep_u or sep_v):
                    return False
        return True

    def max_seam_error(self, samples_per_seam: int = 65) -> float:
        """Measure maximum 3D gap across all sewn seams (should be ~0)."""
        tau = np.linspace(0.0, 1.0, samples_per_seam, dtype=np.float32)
        worst = 0.0
        for seam in self.seams:
            pa = self.panel_by_name(seam.panel_a)
            pb = self.panel_by_name(seam.panel_b)
            sa, ta = edge_point_local(seam.edge_a, seam.a_range[0] + tau * (seam.a_range[1] - seam.a_range[0]))
            sb, tb = edge_point_local(seam.edge_b, seam.b_range[0] + tau * (seam.b_range[1] - seam.b_range[0]))
            xa = pa.eval_xyz(sa, ta)
            xb = pb.eval_xyz(sb, tb)
            worst = max(worst, float(np.max(np.linalg.norm(xa - xb, axis=-1))))
        return worst

    def to_trimesh(self, grid_res: int = 24, weld_tol: float | None = 1e-4) -> trimesh.Trimesh:
        """Discretize panels into a Trimesh (optionally welding matching 3D seam vertices)."""
        verts_list = []
        faces_list = []
        uvs_list = []
        colors_list = []
        offset = 0

        lin = np.linspace(0.0, 1.0, grid_res, dtype=np.float32)
        rows = lin.copy()
        # All four leg panels must share the row where inseams become rise
        # seams. Skipping that junction leaves a hole in the welded reference.
        if self.name == "trousers" and grid_res > 2:
            for seam in self.seams:
                if seam.edge_a == "left":
                    for t in seam.a_range:
                        if 0 < t < 1:
                            rows[1 + np.argmin(abs(rows[1:-1] - t))] = t
        ss, tt = np.meshgrid(lin, rows, indexing="xy")
        s_flat = ss.ravel()
        t_flat = tt.ravel()

        # Precompute grid triangles
        idx_grid = np.arange(grid_res * grid_res, dtype=np.int64).reshape(grid_res, grid_res)
        f0 = np.stack(
            [idx_grid[:-1, :-1].ravel(), idx_grid[:-1, 1:].ravel(), idx_grid[1:, 1:].ravel()],
            axis=-1,
        )
        f1 = np.stack(
            [idx_grid[:-1, :-1].ravel(), idx_grid[1:, 1:].ravel(), idx_grid[1:, :-1].ravel()],
            axis=-1,
        )
        base_faces = np.concatenate([f0, f1], axis=0)

        for panel in self.panels:
            v = panel.eval_xyz(s_flat, t_flat)
            uv = panel.local_to_atlas_uv(s_flat, t_flat)
            rgba = (np.clip(panel.eval_rgba(s_flat, t_flat), 0.0, 1.0) * 255.0).astype(np.uint8)
            verts_list.append(v)
            uvs_list.append(uv)
            colors_list.append(rgba)
            faces_list.append(base_faces + offset)
            offset += len(v)

        verts = np.concatenate(verts_list, axis=0)
        faces = np.concatenate(faces_list, axis=0)
        colors = np.concatenate(colors_list, axis=0)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors, process=False)
        if weld_tol is not None and weld_tol > 0:
            mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=int(round(-np.log10(weld_tol))))
        return mesh


# ---------------------------------------------------------------------------
# Procedural fabric texture generators (evaluate cleanly in local panel (s, t))
# ---------------------------------------------------------------------------

def _make_fabric_texture(
    style: Literal["stripes", "plaid", "solid_badge", "denim", "colorblock"],
    base_rgb: tuple[float, float, float],
    accent_rgb: tuple[float, float, float],
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    base = np.array(base_rgb, dtype=np.float32)
    accent = np.array(accent_rgb, dtype=np.float32)

    def eval_fn(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        rgb = np.broadcast_to(base, s.shape + (3,)).copy()
        if style == "stripes":
            stripe = (np.sin(2.0 * np.pi * 6.0 * t) > 0.35).astype(np.float32)[..., None]
            rgb = rgb * (1.0 - stripe) + accent * stripe
        elif style == "plaid":
            h_band = (np.sin(2.0 * np.pi * 5.0 * t) > 0.45).astype(np.float32)
            v_band = (np.sin(2.0 * np.pi * 5.0 * s) > 0.45).astype(np.float32)
            mix = np.clip(0.55 * h_band + 0.55 * v_band, 0.0, 1.0)[..., None]
            rgb = rgb * (1.0 - mix) + accent * mix
        elif style == "solid_badge":
            # Crisp chest badge/logo in upper-left region to exercise Texture sampler T
            in_badge = ((np.abs(s - 0.70) < 0.09) & (np.abs(t - 0.72) < 0.09)).astype(np.float32)[
                ..., None
            ]
            rgb = rgb * (1.0 - in_badge) + accent * in_badge
        elif style == "denim":
            twill = 0.06 * np.sin(2.0 * np.pi * 18.0 * (s + t))[..., None]
            rgb = np.clip(rgb + twill, 0.0, 1.0)
        elif style == "colorblock":
            upper = (t > 0.62).astype(np.float32)[..., None]
            rgb = rgb * (1.0 - upper) + accent * upper

        alpha = np.ones(s.shape + (1,), dtype=np.float32)
        return np.concatenate([np.clip(rgb, 0.0, 1.0), alpha], axis=-1)

    return eval_fn


# ---------------------------------------------------------------------------
# Parametric torso/bodice + sleeve surface helpers (guaranteed exact seams)
# ---------------------------------------------------------------------------

def _torso_surface(
    phi: np.ndarray,
    t: np.ndarray,
    rx_base: float,
    rz_base: float,
    y_bot: float,
    y_top: float,
    ripple_amp: float = 0.008,
) -> np.ndarray:
    """Smooth human-like torso shell. Identical at phi=-pi/2 and phi=3*pi/2."""
    y = y_bot + t * (y_top - y_bot)
    # Waist taper around t=0.35, chest expansion around t=0.72, slight shoulder taper near t=1
    waist = -0.10 * np.exp(-((t - 0.35) / 0.22) ** 2)
    chest = 0.08 * np.exp(-((t - 0.72) / 0.20) ** 2)
    shoulder_round = -0.06 * np.maximum((t - 0.85) / 0.15, 0.0) ** 2
    scale = 1.0 + waist + chest + shoulder_round

    # Natural drape ripples fading near hem and seams (zero at phi = +-pi/2 so seams are exact)
    ripple = ripple_amp * np.sin(3.0 * np.pi * t) * (np.cos(phi) ** 2) * (1.0 - t)

    rx = rx_base * scale + ripple
    rz = rz_base * scale + ripple
    x = rx * np.sin(phi)
    z = rz * np.cos(phi)
    return np.stack([x, y, z], axis=-1)


def _make_sleeve_fn(
    side_sign: float,  # -1.0 for right arm (x < 0), +1.0 for left arm (x > 0)
    armhole_t0: float,
    sleeve_len: float,
    cuff_radius: float,
    torso_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Sleeve panel (s, t) in [0, 1]^2 whose t=0 edge matches front+back bodice armholes exactly!

    - s in [0, 0.5]: traces Front armhole from t_bodice=armhole_t0 -> 1.0
    - s in [0.5, 1.0]: traces Back armhole from t_bodice=1.0 -> armhole_t0
    - s=0 and s=1 both trace the identical underarm seam curve (exact self-seam!)
    - t=1 is the open sleeve cuff angled outward & slightly downward.
    """
    phi_side = side_sign * (0.5 * np.pi)

    def armhole_curve(s: np.ndarray) -> np.ndarray:
        # s in [0, 0.5] -> front side of armhole; s in [0.5, 1.0] -> back side
        # Add subtle oval offset in z along armhole? No: keep exact match to bodice side edge!
        # Bodice side edge has phi = phi_side (sin = side_sign, cos = 0), so both front & back
        # meet along the exact armhole curve. To give sleeves real 3D front/back thickness while
        # staying 100% stitched to front & back bodices, we make the bodice edge curve open gently
        # into an oval via phi_armhole_offset inside bodice_panel_fn too!
        t_bod = np.where(
            s <= 0.5,
            armhole_t0 + (2.0 * s) * (1.0 - armhole_t0),
            1.0 - (2.0 * (s - 0.5)) * (1.0 - armhole_t0),
        )
        # Front half bows +z slightly, back half bows -z slightly (0 at s=0, 0.5, 1.0)
        oval_z = 0.065 * np.sin(2.0 * np.pi * s)
        base = torso_fn(np.full_like(s, phi_side), t_bod)
        base = base.copy()
        base[..., 2] = base[..., 2] + oval_z
        return base

    # Compute armhole center at top/underarm midpoint
    p_under = armhole_curve(np.array([0.0], dtype=np.float32))[0]
    p_shldr = armhole_curve(np.array([0.5], dtype=np.float32))[0]
    arm_origin = 0.5 * (p_under + p_shldr)
    arm_dir = np.array([side_sign * 0.88, -0.475, 0.0], dtype=np.float32)
    arm_dir /= np.linalg.norm(arm_dir)
    # Orthonormal basis around arm axis: u_vec = front (+z), v_vec = upward (+y, toward shoulder)
    u_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    v_vec = np.cross(arm_dir, u_vec)
    if v_vec[1] < 0.0:
        v_vec = -v_vec
    v_vec /= np.linalg.norm(v_vec)

    def sleeve_fn(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        p0 = armhole_curve(s)  # exact armhole boundary at t=0
        # Cuff circle at t=1: angle theta=0 at underarm (-v_vec), pi at shoulder (+v_vec), pi/2 front (+u_vec)
        theta = 2.0 * np.pi * s
        cuff_center = arm_origin + sleeve_len * arm_dir
        p1 = (
            cuff_center[None, :]
            + cuff_radius * (np.sin(theta)[..., None] * u_vec[None, :] - np.cos(theta)[..., None] * v_vec[None, :])
        )
        # Smooth interpolation preserves exact p0 at t=0 and exact s=0 == s=1 seam for all t!
        return (1.0 - t[..., None]) * p0 + t[..., None] * p1

    return sleeve_fn


def _make_bodice_with_armholes(
    is_front: bool,
    armhole_t0: float,
    torso_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    s_min: float = 0.0,
    s_max: float = 1.0,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Front or back bodice panel whose upper side edges match the exact 3D armhole oval."""
    z_sign = 1.0 if is_front else -1.0

    def bodice_fn(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        s_full = s_min + s * (s_max - s_min)
        if is_front:
            # s_full=0 -> right (-pi/2), s_full=1 -> left (+pi/2)
            phi = -0.5 * np.pi + s_full * np.pi
        else:
            # s_full=0 -> left (+pi/2), s_full=1 -> right (3*pi/2)
            phi = 0.5 * np.pi + s_full * np.pi
        p = torso_fn(phi, t).copy()

        # Pinch front & back together onto the z=0 shoulder ridge along top straps
        # (s_full in [0, 0.32] and [0.68, 1.0] at t=1) while keeping center neck open.
        t_sh = np.clip((t - 0.72) / 0.28, 0.0, 1.0) ** 2
        neck_u = np.clip((s_full - 0.32) / 0.36, 0.0, 1.0)
        neck_open = np.sin(np.pi * neck_u)
        shoulder_pinch = t_sh * (1.0 - neck_open)
        p[..., 2] = p[..., 2] * (1.0 - shoulder_pinch)
        # Gentle realistic neckline dip in the open neck region
        neck_dip = (0.045 if is_front else 0.015) * neck_open * t_sh
        p[..., 1] = p[..., 1] - neck_dip

        # Blend armhole oval offset at side edges (s_full=0 or 1) for t >= armhole_t0
        arm_u = np.clip((t - armhole_t0) / max(1.0 - armhole_t0, 1e-6), 0.0, 1.0)
        edge_weight = np.exp(-((np.minimum(s_full, 1.0 - s_full)) / 0.14) ** 2)
        oval_z = z_sign * 0.065 * np.sin(np.pi * arm_u) * edge_weight
        p[..., 2] = p[..., 2] + oval_z
        return p

    return bodice_fn


# ---------------------------------------------------------------------------
# Garment Builders
# ---------------------------------------------------------------------------

def build_tshirt(
    rx: float = 0.28,
    rz: float = 0.17,
    y_bot: float = -0.45,
    y_top: float = 0.45,
    sleeve_len: float = 0.28,
    style: Literal["stripes", "plaid", "solid_badge", "denim", "colorblock"] = "solid_badge",
    base_rgb: tuple[float, float, float] = (0.18, 0.36, 0.62),
    accent_rgb: tuple[float, float, float] = (0.94, 0.78, 0.22),
    uv_boxes: dict[str, tuple[float, float, float, float]] | None = None,
    prefix: str = "",
    component_group: str = "tshirt",
) -> GarmentAtlas:
    """Build a 4-panel T-shirt with exact side, shoulder, armhole, and underarm seams."""
    armhole_t0 = 0.50
    torso_fn = lambda phi, t: _torso_surface(phi, t, rx, rz, y_bot, y_top)

    boxes = uv_boxes or {
        "front": (0.04, 0.42, 0.46, 0.94),
        "back": (0.54, 0.42, 0.96, 0.94),
        "right_sleeve": (0.04, 0.04, 0.46, 0.34),
        "left_sleeve": (0.54, 0.04, 0.96, 0.34),
    }

    tex_front = _make_fabric_texture(style, base_rgb, accent_rgb)
    tex_plain = _make_fabric_texture("stripes" if style == "stripes" else "plaid" if style == "plaid" else "denim", base_rgb, accent_rgb)

    p_front = GarmentPanel(
        name=f"{prefix}front_bodice",
        component_group=component_group,
        uv_box=boxes["front"],
        xyz_fn=_make_bodice_with_armholes(True, armhole_t0, torso_fn),
        rgba_fn=tex_front,
    )
    p_back = GarmentPanel(
        name=f"{prefix}back_bodice",
        component_group=component_group,
        uv_box=boxes["back"],
        xyz_fn=_make_bodice_with_armholes(False, armhole_t0, torso_fn),
        rgba_fn=tex_plain,
    )
    p_rsleeve = GarmentPanel(
        name=f"{prefix}right_sleeve",
        component_group=component_group,
        uv_box=boxes["right_sleeve"],
        xyz_fn=_make_sleeve_fn(-1.0, armhole_t0, sleeve_len, 0.095, torso_fn),
        rgba_fn=tex_plain,
    )
    p_lsleeve = GarmentPanel(
        name=f"{prefix}left_sleeve",
        component_group=component_group,
        uv_box=boxes["left_sleeve"],
        xyz_fn=_make_sleeve_fn(+1.0, armhole_t0, sleeve_len, 0.095, torso_fn),
        rgba_fn=tex_plain,
    )

    seams = [
        # Side seams (hem -> underarm)
        SeamSpec(p_front.name, "left", (0.0, armhole_t0), p_back.name, "right", (0.0, armhole_t0)),
        SeamSpec(p_front.name, "right", (0.0, armhole_t0), p_back.name, "left", (0.0, armhole_t0)),
        # Shoulder seams (leaving [0.32, 0.68] open as neckline!)
        SeamSpec(p_front.name, "top", (0.0, 0.32), p_back.name, "top", (1.0, 0.68)),
        SeamSpec(p_front.name, "top", (0.68, 1.0), p_back.name, "top", (0.32, 0.0)),
        # Right sleeve armhole seam (front half + back half) & underarm self-seam
        SeamSpec(p_rsleeve.name, "bottom", (0.0, 0.5), p_front.name, "left", (armhole_t0, 1.0)),
        SeamSpec(p_rsleeve.name, "bottom", (0.5, 1.0), p_back.name, "right", (1.0, armhole_t0)),
        SeamSpec(p_rsleeve.name, "left", (0.0, 1.0), p_rsleeve.name, "right", (0.0, 1.0)),
        # Left sleeve armhole seam (front half + back half) & underarm self-seam
        SeamSpec(p_lsleeve.name, "bottom", (0.0, 0.5), p_front.name, "right", (armhole_t0, 1.0)),
        SeamSpec(p_lsleeve.name, "bottom", (0.5, 1.0), p_back.name, "left", (1.0, armhole_t0)),
        SeamSpec(p_lsleeve.name, "left", (0.0, 1.0), p_lsleeve.name, "right", (0.0, 1.0)),
    ]
    return GarmentAtlas(name=f"{prefix}tshirt", panels=[p_front, p_back, p_rsleeve, p_lsleeve], seams=seams)


def build_open_jacket(
    rx: float = 0.325,
    rz: float = 0.215,
    y_bot: float = -0.50,
    y_top: float = 0.47,
    sleeve_len: float = 0.54,
    front_gap: float = 0.10,
    style: Literal["stripes", "plaid", "solid_badge", "denim", "colorblock"] = "plaid",
    base_rgb: tuple[float, float, float] = (0.55, 0.16, 0.18),
    accent_rgb: tuple[float, float, float] = (0.14, 0.16, 0.22),
    uv_boxes: dict[str, tuple[float, float, float, float]] | None = None,
    prefix: str = "",
    component_group: str = "jacket",
) -> GarmentAtlas:
    """Build a 5-panel Open Jacket with open center-front panels, cuffs, neckline, and hem."""
    armhole_t0 = 0.50
    torso_fn = lambda phi, t: _torso_surface(phi, t, rx, rz, y_bot, y_top, ripple_amp=0.005)
    split_lo = 0.5 - 0.5 * front_gap  # 0.45
    split_hi = 0.5 + 0.5 * front_gap  # 0.55

    boxes = uv_boxes or {
        "front_right": (0.03, 0.44, 0.23, 0.95),
        "front_left": (0.26, 0.44, 0.46, 0.95),
        "back": (0.54, 0.44, 0.96, 0.95),
        "right_sleeve": (0.03, 0.04, 0.46, 0.36),
        "left_sleeve": (0.54, 0.04, 0.96, 0.36),
    }

    tex = _make_fabric_texture(style, base_rgb, accent_rgb)
    p_fr = GarmentPanel(
        name=f"{prefix}front_right",
        component_group=component_group,
        uv_box=boxes["front_right"],
        xyz_fn=_make_bodice_with_armholes(True, armhole_t0, torso_fn, s_min=0.0, s_max=split_lo),
        rgba_fn=tex,
    )
    p_fl = GarmentPanel(
        name=f"{prefix}front_left",
        component_group=component_group,
        uv_box=boxes["front_left"],
        xyz_fn=_make_bodice_with_armholes(True, armhole_t0, torso_fn, s_min=split_hi, s_max=1.0),
        rgba_fn=tex,
    )
    p_back = GarmentPanel(
        name=f"{prefix}back_bodice",
        component_group=component_group,
        uv_box=boxes["back"],
        xyz_fn=_make_bodice_with_armholes(False, armhole_t0, torso_fn),
        rgba_fn=tex,
    )
    p_rs = GarmentPanel(
        name=f"{prefix}right_sleeve",
        component_group=component_group,
        uv_box=boxes["right_sleeve"],
        xyz_fn=_make_sleeve_fn(-1.0, armhole_t0, sleeve_len, 0.105, torso_fn),
        rgba_fn=tex,
    )
    p_ls = GarmentPanel(
        name=f"{prefix}left_sleeve",
        component_group=component_group,
        uv_box=boxes["left_sleeve"],
        xyz_fn=_make_sleeve_fn(+1.0, armhole_t0, sleeve_len, 0.105, torso_fn),
        rgba_fn=tex,
    )

    # Map shoulder width 0.32 in full bodice coordinates to local front_right / front_left coords
    sh_fr_end = 0.32 / split_lo
    sh_fl_start = (0.68 - split_hi) / (1.0 - split_hi)

    seams = [
        # Side seams
        SeamSpec(p_fr.name, "left", (0.0, armhole_t0), p_back.name, "right", (0.0, armhole_t0)),
        SeamSpec(p_fl.name, "right", (0.0, armhole_t0), p_back.name, "left", (0.0, armhole_t0)),
        # Shoulder seams
        SeamSpec(p_fr.name, "top", (0.0, sh_fr_end), p_back.name, "top", (1.0, 0.68)),
        SeamSpec(p_fl.name, "top", (sh_fl_start, 1.0), p_back.name, "top", (0.32, 0.0)),
        # Sleeves
        SeamSpec(p_rs.name, "bottom", (0.0, 0.5), p_fr.name, "left", (armhole_t0, 1.0)),
        SeamSpec(p_rs.name, "bottom", (0.5, 1.0), p_back.name, "right", (1.0, armhole_t0)),
        SeamSpec(p_rs.name, "left", (0.0, 1.0), p_rs.name, "right", (0.0, 1.0)),
        SeamSpec(p_ls.name, "bottom", (0.0, 0.5), p_fl.name, "right", (armhole_t0, 1.0)),
        SeamSpec(p_ls.name, "bottom", (0.5, 1.0), p_back.name, "left", (1.0, armhole_t0)),
        SeamSpec(p_ls.name, "left", (0.0, 1.0), p_ls.name, "right", (0.0, 1.0)),
    ]
    return GarmentAtlas(
        name=f"{prefix}open_jacket", panels=[p_fr, p_fl, p_back, p_rs, p_ls], seams=seams
    )


def build_skirt(
    r_waist: float = 0.22,
    r_hem: float = 0.42,
    y_bot: float = -0.60,
    y_top: float = 0.10,
    style: Literal["stripes", "plaid", "solid_badge", "denim", "colorblock"] = "stripes",
) -> GarmentAtlas:
    """Build a 2-panel flared pleated skirt with sewn side seams and open waist/hem."""
    tex = _make_fabric_texture(style, (0.16, 0.42, 0.38), (0.92, 0.88, 0.76))

    def skirt_surf(is_front: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        def fn(s: np.ndarray, t: np.ndarray) -> np.ndarray:
            phi = (-0.5 * np.pi + s * np.pi) if is_front else (0.5 * np.pi + s * np.pi)
            y = y_bot + t * (y_top - y_bot)
            r_base = r_hem + (r_waist - r_hem) * (t ** 0.85)
            pleat = 0.022 * (1.0 - t) * np.sin(8.0 * phi) * (np.cos(phi) ** 2)
            r = r_base + pleat
            return np.stack([r * np.sin(phi), y, 0.82 * r * np.cos(phi)], axis=-1)

        return fn

    p_f = GarmentPanel("front_skirt", "skirt", (0.05, 0.12, 0.46, 0.88), skirt_surf(True), tex)
    p_b = GarmentPanel("back_skirt", "skirt", (0.54, 0.12, 0.95, 0.88), skirt_surf(False), tex)
    seams = [
        SeamSpec("front_skirt", "left", (0.0, 1.0), "back_skirt", "right", (0.0, 1.0)),
        SeamSpec("front_skirt", "right", (0.0, 1.0), "back_skirt", "left", (0.0, 1.0)),
    ]
    return GarmentAtlas(name="skirt", panels=[p_f, p_b], seams=seams)


def build_trousers(
    y_ankle: float = -0.80,
    y_crotch: float = -0.05,
    y_waist: float = 0.20,
    style: Literal["stripes", "plaid", "solid_badge", "denim", "colorblock"] = "denim",
) -> GarmentAtlas:
    """Build 4-panel trousers with exact outseams, inseams, and front/back crotch rise seams."""
    tex = _make_fabric_texture(style, (0.18, 0.25, 0.42), (0.78, 0.62, 0.34))
    t_crotch = (y_crotch - y_ankle) / (y_waist - y_ankle)

    def leg_surf(side_sign: float, is_front: bool) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        # s=0 -> inner edge (inseam below crotch, center rise above crotch)
        # s=1 -> outer edge (outseam)
        z_dir = 1.0 if is_front else -1.0

        def fn(s: np.ndarray, t: np.ndarray) -> np.ndarray:
            y = y_ankle + t * (y_waist - y_ankle)
            r_leg = 0.095 + 0.045 * t
            # Inner leg boundary x_in(t): open leg gap below crotch, identically 0 along rise (t >= t_crotch)
            below_frac = np.clip((t_crotch - t) / max(t_crotch, 1e-6), 0.0, 1.0)
            x_in = 0.055 * (below_frac ** 1.3)
            # Outer leg boundary x_out(t): tapers gently from ankle to hip
            x_out = x_in + 2.0 * r_leg

            theta = np.pi * s  # 0 at inner edge (inseam/rise), pi at outer edge (outseam)
            cx = 0.5 * (x_in + x_out)
            rx = 0.5 * (x_out - x_in)
            x = side_sign * (cx - rx * np.cos(theta))

            # Depth z: zero at inseam (t <= t_crotch, s=0) and outseam (s=1),
            # smoothly opens out along front/back center rise (t > t_crotch, s=0) so left & right rise meet!
            above_frac = np.clip((t - t_crotch) / max(1.0 - t_crotch, 1e-6), 0.0, 1.0)
            # Vanishes identically at s=1 (outseam) and equals 1 at s=0 (center rise).
            profile = (1.0 - s) ** 3
            rise_z = 0.135 * np.sin(0.5 * np.pi * above_frac) * profile
            z = z_dir * (r_leg * np.sin(theta) + rise_z)
            return np.stack([x, y, z], axis=-1)

        return fn

    p_fl = GarmentPanel("front_left_leg", "trousers", (0.04, 0.52, 0.46, 0.96), leg_surf(+1.0, True), tex)
    p_bl = GarmentPanel("back_left_leg", "trousers", (0.54, 0.52, 0.96, 0.96), leg_surf(+1.0, False), tex)
    p_fr = GarmentPanel("front_right_leg", "trousers", (0.04, 0.04, 0.46, 0.48), leg_surf(-1.0, True), tex)
    p_br = GarmentPanel("back_right_leg", "trousers", (0.54, 0.04, 0.96, 0.48), leg_surf(-1.0, False), tex)

    seams = [
        # Outseams (full length)
        SeamSpec("front_left_leg", "right", (0.0, 1.0), "back_left_leg", "right", (0.0, 1.0)),
        SeamSpec("front_right_leg", "right", (0.0, 1.0), "back_right_leg", "right", (0.0, 1.0)),
        # Inseams (ankle -> crotch)
        SeamSpec("front_left_leg", "left", (0.0, t_crotch), "back_left_leg", "left", (0.0, t_crotch)),
        SeamSpec("front_right_leg", "left", (0.0, t_crotch), "back_right_leg", "left", (0.0, t_crotch)),
        # Front & back center rise seams (crotch -> waist)
        SeamSpec("front_left_leg", "left", (t_crotch, 1.0), "front_right_leg", "left", (t_crotch, 1.0)),
        SeamSpec("back_left_leg", "left", (t_crotch, 1.0), "back_right_leg", "left", (t_crotch, 1.0)),
    ]
    return GarmentAtlas(name="trousers", panels=[p_fl, p_bl, p_fr, p_br], seams=seams)


def build_layered_outfit() -> GarmentAtlas:
    """Two-layer outfit (T-shirt under an Open Jacket) packed into ONE shared UV atlas.

    Contains 9 completely non-overlapping UV charts forming 2 separate 3D connected
    components (~2.5 cm apart) to directly test AtlasField's non-fusion guarantee (FC < 1%).
    """
    shirt_boxes = {
        "front": (0.02, 0.56, 0.24, 0.96),
        "back": (0.26, 0.56, 0.48, 0.96),
        "right_sleeve": (0.02, 0.34, 0.24, 0.52),
        "left_sleeve": (0.26, 0.34, 0.48, 0.52),
    }
    jacket_boxes = {
        "front_right": (0.52, 0.56, 0.63, 0.96),
        "front_left": (0.65, 0.56, 0.76, 0.96),
        "back": (0.78, 0.56, 0.98, 0.96),
        "right_sleeve": (0.52, 0.26, 0.74, 0.52),
        "left_sleeve": (0.76, 0.26, 0.98, 0.52),
    }
    shirt = build_tshirt(
        rx=0.27,
        rz=0.165,
        y_bot=-0.43,
        y_top=0.44,
        sleeve_len=0.25,
        style="solid_badge",
        uv_boxes=shirt_boxes,
        prefix="shirt_",
        component_group="tshirt",
    )
    jacket = build_open_jacket(
        rx=0.33,
        rz=0.22,
        y_bot=-0.50,
        y_top=0.47,
        sleeve_len=0.52,
        style="plaid",
        uv_boxes=jacket_boxes,
        prefix="jacket_",
        component_group="jacket",
    )
    return GarmentAtlas(
        name="layered_tshirt_and_jacket",
        panels=shirt.panels + jacket.panels,
        seams=shirt.seams + jacket.seams,
    )


def build_long_sleeve() -> GarmentAtlas:
    atlas = build_tshirt(sleeve_len=0.60)
    atlas.name = "long_sleeve"
    return atlas


def generate_garment(
    kind: Literal["tshirt", "long_sleeve", "open_jacket", "skirt", "trousers", "layered_outfit"] = "tshirt",
) -> GarmentAtlas:
    """Factory helper to generate any supported parametric garment atlas."""
    builders = {
        "tshirt": build_tshirt,
        "long_sleeve": build_long_sleeve,
        "open_jacket": build_open_jacket,
        "skirt": build_skirt,
        "trousers": build_trousers,
        "layered_outfit": build_layered_outfit,
    }
    if kind not in builders:
        raise ValueError(f"Unknown garment kind: {kind!r}. Choose from {list(builders)}")
    return builders[kind]()
