"""Render engineering 3-views + isometric overview (v7_assembly_views.png)
and print-bed orientation cards (v7_printable_parts_sheet.png) from verified V7 STLs.
Uses a fast software Z-buffer with normal-discontinuity crease edges for CAD clarity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent
STL_DIR = OUT_DIR / "v7_pla_stl"

FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
if not Path(FONT_BOLD).exists():
    FONT_BOLD = FONT_PATH


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)


def look_at_basis(eye: Sequence[float], target: Sequence[float], up_hint: Sequence[float]) -> np.ndarray:
    """Return 3x3 rotation matrix R where rows are right, up_ortho, and forward (away from eye)."""
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u0 = np.asarray(up_hint, dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, u0)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.vstack([right, up, fwd])


class OrthoScene:
    def __init__(self) -> None:
        self.items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int], bool]] = []

    def add_mesh(
        self,
        mesh: trimesh.Trimesh,
        color: Tuple[int, int, int],
        cull_back: bool = True,
    ) -> None:
        tris = mesh.triangles.astype(np.float64)
        v10 = tris[:, 1] - tris[:, 0]
        v20 = tris[:, 2] - tris[:, 0]
        norms = np.cross(v10, v20)
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        lens[lens == 0] = 1.0
        norms /= lens
        self.items.append((tris, norms, np.array(color, dtype=np.float64), color, cull_back))

    def render(
        self,
        basis: np.ndarray,
        origin_world: np.ndarray,
        width: int,
        height: int,
        world_bounds: Tuple[float, float, float, float] | None = None,
        margin_px: int = 24,
        bg_rgb: Tuple[int, int, int] = (249, 250, 247),
        edge_darken: bool = True,
    ) -> Tuple[Image.Image, dict]:
        """Rasterize all meshes cleanly via Z-buffer + depth/normal silhouette creases."""
        # Transform all vertices to camera basis (u=right, v=up, d=forward into screen)
        right, up, fwd = basis[0], basis[1], basis[2]
        view_dir_to_eye = -fwd
        l1 = (right * -0.45 + up * 0.72 + view_dir_to_eye * 0.53)
        l1 /= np.linalg.norm(l1)
        l2 = (right * 0.55 + up * -0.30 + view_dir_to_eye * 0.78)
        l2 /= np.linalg.norm(l2)

        proj_batches = []
        umin, umax, vmin, vmax = 1e9, -1e9, 1e9, -1e9
        for tris, norms, col_f, _, cull_back in self.items:
            if cull_back:
                keep = (norms @ view_dir_to_eye) > -1e-4
                tris_k = tris[keep]
                norms_k = norms[keep]
            else:
                tris_k = tris
                norms_k = norms
            if len(tris_k) == 0:
                continue
            rel = tris_k - origin_world
            u = rel[..., 0] * right[0] + rel[..., 1] * right[1] + rel[..., 2] * right[2]
            v = rel[..., 0] * up[0] + rel[..., 1] * up[1] + rel[..., 2] * up[2]
            d = rel[..., 0] * fwd[0] + rel[..., 1] * fwd[1] + rel[..., 2] * fwd[2]
            umin = min(umin, float(u.min()))
            umax = max(umax, float(u.max()))
            vmin = min(vmin, float(v.min()))
            vmax = max(vmax, float(v.max()))

            # Lambertian + hemisphere + specular highlight
            ndotl1 = np.maximum(0.0, np.abs(norms_k @ l1) if not cull_back else (norms_k @ l1))
            ndotl2 = np.maximum(0.0, np.abs(norms_k @ l2) if not cull_back else (norms_k @ l2))
            shade = np.clip(0.38 + 0.52 * ndotl1 + 0.20 * ndotl2, 0.28, 1.06)
            colors = np.clip(col_f[None, :] * shade[:, None], 0, 255).astype(np.uint8)
            proj_batches.append((u, v, d, colors, norms_k))

        if world_bounds is not None:
            umin, umax, vmin, vmax = world_bounds

        span_u = max(1e-3, umax - umin)
        span_v = max(1e-3, vmax - vmin)
        scale = min((width - 2 * margin_px) / span_u, (height - 2 * margin_px) / span_v)
        cx_u = 0.5 * (umin + umax)
        cy_v = 0.5 * (vmin + vmax)

        def to_px(uu: np.ndarray, vv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            px = (width * 0.5) + (uu - cx_u) * scale
            py = (height * 0.5) - (vv - cy_v) * scale
            return px, py

        zbuf = np.full((height, width), np.inf, dtype=np.float32)
        cbuf = np.empty((height, width, 3), dtype=np.uint8)
        cbuf[:, :] = bg_rgb
        nbuf = np.zeros((height, width, 3), dtype=np.float32)
        idbuf = np.zeros((height, width), dtype=np.uint8)

        for b_idx, (u, v, d, colors, norms_k) in enumerate(proj_batches, start=1):
            px, py = to_px(u, v)
            x0 = px[:, 0]
            y0 = py[:, 0]
            x1 = px[:, 1]
            y1 = py[:, 1]
            x2 = px[:, 2]
            y2 = py[:, 2]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            valid = np.abs(area) > 1e-3
            ixmin = np.maximum(0, np.floor(np.minimum(x0, np.minimum(x1, x2))).astype(np.int32))
            ixmax = np.minimum(width - 1, np.ceil(np.maximum(x0, np.maximum(x1, x2))).astype(np.int32))
            iymin = np.maximum(0, np.floor(np.minimum(y0, np.minimum(y1, y2))).astype(np.int32))
            iymax = np.minimum(height - 1, np.ceil(np.maximum(y0, np.maximum(y1, y2))).astype(np.int32))
            valid &= (ixmax >= ixmin) & (iymax >= iymin)
            idxs = np.nonzero(valid)[0]
            for ti in idxs:
                ax, ay, az = x0[ti], y0[ti], d[ti, 0]
                bx, by, bz = x1[ti], y1[ti], d[ti, 1]
                cx, cy, cz = x2[ti], y2[ti], d[ti, 2]
                den = area[ti]
                xs = np.arange(ixmin[ti], ixmax[ti] + 1, dtype=np.float64) + 0.5
                ys = np.arange(iymin[ti], iymax[ti] + 1, dtype=np.float64) + 0.5
                gx, gy = np.meshgrid(xs, ys)
                w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) / den
                w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) / den
                w2 = 1.0 - w0 - w1
                # Slight edge tolerance fixes hairline seams along internal triangulation diagonals
                mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not np.any(mask):
                    continue
                zz = (w0 * az + w1 * bz + w2 * cz).astype(np.float32)
                sub_z = zbuf[iymin[ti] : iymax[ti] + 1, ixmin[ti] : ixmax[ti] + 1]
                hit = mask & (zz < sub_z)
                if not np.any(hit):
                    continue
                sub_z[hit] = zz[hit]
                sub_c = cbuf[iymin[ti] : iymax[ti] + 1, ixmin[ti] : ixmax[ti] + 1]
                sub_c[hit] = colors[ti]
                sub_n = nbuf[iymin[ti] : iymax[ti] + 1, ixmin[ti] : ixmax[ti] + 1]
                sub_n[hit] = norms_k[ti]
                sub_id = idbuf[iymin[ti] : iymax[ti] + 1, ixmin[ti] : ixmax[ti] + 1]
                sub_id[hit] = b_idx

        if edge_darken:
            fg = idbuf > 0
            # Detect object boundaries, significant depth jumps, or >28 deg normal creases
            diff_id = np.zeros_like(fg)
            diff_id[:, 1:] |= idbuf[:, 1:] != idbuf[:, :-1]
            diff_id[1:, :] |= idbuf[1:, :] != idbuf[:-1, :]
            ndot_x = np.sum(nbuf[:, 1:] * nbuf[:, :-1], axis=2)
            ndot_y = np.sum(nbuf[1:, :] * nbuf[:-1, :], axis=2)
            crease = np.zeros_like(fg)
            crease[:, 1:] |= fg[:, 1:] & fg[:, :-1] & (ndot_x < 0.86)
            crease[1:, :] |= fg[1:, :] & fg[:-1, :] & (ndot_y < 0.86)
            edge = diff_id | crease
            cbuf[edge] = (cbuf[edge].astype(np.float32) * 0.42).astype(np.uint8)

        meta = {
            "scale": scale,
            "cx_u": cx_u,
            "cy_v": cy_v,
            "width": width,
            "height": height,
            "basis": basis,
            "origin": origin_world,
        }
        return Image.fromarray(cbuf), meta


def world_to_px(meta: dict, p_world: Sequence[float]) -> Tuple[float, float]:
    r = np.asarray(p_world, dtype=np.float64) - meta["origin"]
    basis = meta["basis"]
    u = float(np.dot(r, basis[0]))
    v = float(np.dot(r, basis[1]))
    px = (meta["width"] * 0.5) + (u - meta["cx_u"]) * meta["scale"]
    py = (meta["height"] * 0.5) - (v - meta["cy_v"]) * meta["scale"]
    return px, py


def build_hardware_meshes() -> List[Tuple[str, trimesh.Trimesh, Tuple[int, int, int]]]:
    """Create accurate hardware reference envelopes matching MARS-6500 + Nikon 70-200E + EAFN + Gears."""
    hw = []

    def add_box(name, size, center, color):
        m = trimesh.creation.box(extents=size)
        m.apply_translation(center)
        hw.append((name, m, color))

    def add_cyl_z(name, r, length, x, y, zc, color, seg=48):
        m = trimesh.creation.cylinder(radius=r, height=length, sections=seg)
        m.apply_translation((x, y, zc))
        hw.append((name, m, color))

    # Breadboard (reference top slab at Y in [-112, -100])
    add_box("breadboard", (300.0, 12.0, 360.0), (0.0, -106.0, 30.0), (195, 202, 195))

    # MARS-6500-18GTM-TF camera body + blue band + nose + rear heatsink fins
    add_box("cam_front", (85.0, 85.0, 26.0), (0.0, 0.0, -43.1), (46, 52, 50))
    add_box("cam_blue", (85.2, 85.2, 26.0), (0.0, 0.0, -69.1), (36, 98, 138))
    add_box("cam_rear", (85.0, 85.0, 30.5), (0.0, 0.0, -97.35), (46, 52, 50))
    add_box("cam_tec", (80.0, 80.0, 28.6), (0.0, 0.0, -126.9), (90, 96, 102))
    add_cyl_z("cam_nose", 30.5, 30.1, 0.0, 0.0, -15.05, (55, 62, 60))

    # Nikon 70-200mm f/2.8E FL profile segments along +Z
    segs = [
        (0.0, 11.0, 30.5, (50, 54, 52)),
        (11.0, 22.0, 37.5, (48, 52, 50)),
        (22.0, 38.0, 41.6, (62, 66, 64)),     # collar sleeve
        (38.0, 79.5, 40.2, (50, 54, 52)),     # switch / distance window barrel
        (79.5, 107.5, 43.25, (32, 36, 34)),   # focus ring Ø86.5
        (107.5, 136.5, 41.2, (48, 52, 50)),   # mid barrel AF-L
        (136.5, 170.5, 43.7, (32, 36, 34)),   # zoom ring Ø87.4
        (170.5, 187.0, 43.7, (46, 50, 48)),   # front bumper
        (187.0, 202.5, 44.25, (58, 62, 60)),  # front lip
    ]
    for idx, (z0, z1, r, col) in enumerate(segs):
        add_cyl_z(f"lens_{idx}", r, z1 - z0, 0.0, 0.0, 0.5 * (z0 + z1), col)

    # Stock Nikon tripod foot stalk + flat base (base face Y = -77.5, holes at Z=15 & 45)
    add_box("foot_stalk", (30.0, 34.0, 22.0), (0.0, -56.0, 30.0), (58, 62, 60))
    add_box("foot_pad", (25.0, 8.0, 52.0), (0.0, -73.5, 30.0), (68, 72, 70))

    # Tilta TA-FGR-8587 rings (8 mm wide, Ø95.6 mm gear tip OD)
    add_cyl_z("tilta_focus", 47.6, 8.0, 0.0, 0.0, 93.5, (86, 128, 120))
    add_cyl_z("tilta_zoom", 47.8, 8.0, 0.0, 0.0, 153.5, (86, 128, 120))

    # 50T MISUMI gears (OD 41.6 mm -> r=20.8, 5 mm face + 9 mm hub) + Ø6x60 shafts + Ø6x2.5 magnets + EAFN bodies + AS5048A PCB
    for sign, gz in ((-1.0, 93.5), (1.0, 153.5)):
        sx = sign * 67.2
        add_cyl_z("pinion", 20.8, 5.0, sx, 0.0, gz, (208, 178, 92))
        add_cyl_z("hub", 15.0, 9.0, sx, 0.0, gz - 7.0, (192, 165, 86))
        add_cyl_z("shaft", 3.0, 60.0, sx, 0.0, gz - 26.0, (175, 182, 190), seg=24)
        add_cyl_z("collar_8mm", 6.0, 8.0, sx, 0.0, gz - 39.5, (75, 92, 108), seg=24)
        add_cyl_z("magnet", 3.0, 2.5, sx, 0.0, gz + 5.25, (64, 156, 224), seg=24)
        # EAFN red box: z in [gz-131.5, gz-72.0], x in [sx +/- ...], centered radially at sx + sign*11.5
        add_box("eafn", (52.0, 41.0, 59.5), (sx + sign * 11.5, 0.0, gz - 101.75), (206, 56, 62))
        # Encoder PCB above C5
        add_box("enc_pcb", (24.0, 24.0, 1.6), (sx, 0.0, gz + 11.3), (38, 138, 96))

    # 3.0 mm EVA foam pad resting on top of solid C4 pedestal (Y = -45.5 .. -42.5)
    add_box("c4_eva_pad", (70.0, 3.0, 32.0), (0.0, -44.0, -65.0), (54, 62, 66))

    return hw


def draw_dim_line(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    label: str,
    fnt: ImageFont.FreeTypeFont,
    color=(20, 48, 92),
    text_offset=(0, -14),
    bg=(249, 250, 247),
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    draw.line([(x1, y1), (x2, y2)], fill=color, width=2)
    dx, dy = x2 - x1, y2 - y1
    L = max(1e-6, math.hypot(dx, dy))
    ux, uy = dx / L, dy / L
    vx, vy = -uy, ux
    for (ax, ay, dir_s) in ((x1, y1, 1.0), (x2, y2, -1.0)):
        draw.polygon([
            (ax, ay),
            (ax + dir_s * 9 * ux + 4 * vx, ay + dir_s * 9 * uy + 4 * vy),
            (ax + dir_s * 9 * ux - 4 * vx, ay + dir_s * 9 * uy - 4 * vy),
        ], fill=color)
    mx, my = 0.5 * (x1 + x2) + text_offset[0], 0.5 * (y1 + y2) + text_offset[1]
    bb = draw.textbbox((mx, my), label, font=fnt, anchor="mm")
    pad = 4
    draw.rectangle([bb[0] - pad, bb[1] - 2, bb[2] + pad, bb[3] + 2], fill=bg)
    draw.text((mx, my), label, font=fnt, fill=color, anchor="mm")


def draw_callout(
    draw: ImageDraw.ImageDraw,
    pt: Tuple[float, float],
    tx: Tuple[float, float],
    text: str,
    fnt: ImageFont.FreeTypeFont,
    color=(168, 72, 18),
    bg=(255, 252, 244),
) -> None:
    draw.line([pt, tx], fill=color, width=2)
    draw.ellipse([pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4], fill=color, outline=(255, 255, 255))
    bb = draw.textbbox(tx, text, font=fnt, anchor="mm")
    draw.rounded_rectangle([bb[0] - 7, bb[1] - 4, bb[2] + 7, bb[3] + 4], radius=5, fill=bg, outline=color, width=2)
    draw.text(tx, text, font=fnt, fill=(28, 32, 34), anchor="mm")


def render_assembly_sheet(manifest: list) -> None:
    scene = OrthoScene()
    for _, hm, col in build_hardware_meshes():
        scene.add_mesh(hm, col)

    custom_colors = {
        "C3_": (230, 166, 52),
        "C4_": (212, 146, 44),
        "C1L": (235, 178, 66),
        "C1R": (235, 178, 66),
        "C2L": (244, 152, 42),
        "C2R": (244, 152, 42),
        "C5L": (62, 168, 178),
        "C5R": (62, 168, 178),
    }
    for item in manifest:
        if item.get("is_tool"):
            continue
        base_m = trimesh.load(STL_DIR / item["file"], force="mesh")
        col = custom_colors.get(item["file"][:3], (230, 166, 52))
        gm = base_m.copy()
        gm.apply_transform(np.array(item["xform_4x4"], dtype=np.float64))
        scene.add_mesh(gm, col)

    W, H = 2400, 1760
    sheet = Image.new("RGB", (W, H), (242, 245, 240))
    draw = ImageDraw.Draw(sheet)

    # Header bar
    draw.rectangle([0, 0, W, 86], fill=(32, 44, 38))
    draw.text((36, 28), "Nikon 70-200mm f/2.8E FL + MARS-6500 双 ZWO EAFN + 轴端磁编码器 V7.2 简化版总装三视图（0.4 mm PLA）", font=font(27, True), fill=(246, 249, 244))
    draw.text((36, 62), "实测基准：变焦环 Ø87.4 (Z=136.5~170.5) · 对焦环 Ø86.5 (Z=79.5~107.5) · 原厂脚座 ΔH=35.0 / 孔距 30.0 · 9 个独立打印件（每件×1）", font=font(17), fill=(196, 218, 202))

    # 4 viewport frames
    boxes = {
        "top": (28, 108, 1440, 890),
        "side": (28, 912, 1440, 1720),
        "front": (1462, 108, 2372, 890),
        "iso": (1462, 912, 2372, 1490),
    }
    for key, (x0, y0, x1, y1) in boxes.items():
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(249, 250, 247), outline=(188, 198, 190), width=2)

    origin = np.array([0.0, -30.0, 20.0])

    # 1. Top View (XZ): looking from +Y down onto XZ; +Z right, -X (Focus) UP, +X (Zoom) DOWN
    # right = +Z (0,0,1), up = -X (-1,0,0), fwd = -Y (0,-1,0)
    b_top = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    w_top = boxes["top"][2] - boxes["top"][0] - 8
    h_top = boxes["top"][3] - boxes["top"][1] - 46
    img_top, m_top = scene.render(b_top, origin, w_top, h_top, world_bounds=(-175.0, 195.0, -140.0, 140.0), margin_px=26)
    sheet.paste(img_top, (boxes["top"][0] + 4, boxes["top"][1] + 40))

    # Draw subtle 25 mm grid dots & optical axis on Top View
    d_top = ImageDraw.Draw(sheet)
    ox_t, oy_t = boxes["top"][0] + 4, boxes["top"][1] + 40
    # Optical axis line along Z
    p0 = world_to_px(m_top, (0, 0, -150))
    p1 = world_to_px(m_top, (0, 0, 208))
    d_top.line([(ox_t + p0[0], oy_t + p0[1]), (ox_t + p1[0], oy_t + p1[1])], fill=(210, 88, 60), width=1)
    # 25 mm breadboard M6 holes overlay
    for gx in range(-125, 126, 25):
        for gz in range(-125, 176, 25):
            px, py = world_to_px(m_top, (gx, -100, gz))
            if abs(gx) >= 50 or gz < -90 or gz > 80:
                d_top.ellipse([ox_t + px - 2, oy_t + py - 2, ox_t + px + 2, oy_t + py + 2], outline=(110, 125, 115), width=1)
    # Annotations on Top View
    draw_dim_line(d_top, (ox_t + world_to_px(m_top, (0, 0, 0))[0], oy_t + world_to_px(m_top, (-126, 0, 0))[1]),
                  (ox_t + world_to_px(m_top, (0, 0, 93.5))[0], oy_t + world_to_px(m_top, (-126, 0, 93.5))[1]),
                  "Z_f = 93.5", font(16, True), text_offset=(0, -14))
    draw_dim_line(d_top, (ox_t + world_to_px(m_top, (0, 0, 0))[0], oy_t + world_to_px(m_top, (124, 0, 0))[1]),
                  (ox_t + world_to_px(m_top, (0, 0, 153.5))[0], oy_t + world_to_px(m_top, (124, 0, 153.5))[1]),
                  "Z_z = 153.5 mm", font(16, True), text_offset=(0, 16))
    pz_end = world_to_px(m_top, (-55, 0, -126.9))
    draw_callout(d_top, (ox_t + pz_end[0], oy_t + pz_end[1]), (ox_t + 165, oy_t + 92), "尾部 TEC 散热与接线区\nPLA 打印件净空 23.6 mm", font(15, True), color=(112, 68, 160), bg=(248, 244, 254))
    peaf_l = world_to_px(m_top, (-104, 0, -8))
    draw_callout(d_top, (ox_t + peaf_l[0], oy_t + peaf_l[1]), (ox_t + 475, oy_t + 64), "对焦 EAFN (-X)\n2×M4 直锁 C2L", font(15, True), color=(178, 42, 46))
    pc5_r = world_to_px(m_top, (75, 0, 162))
    draw_callout(d_top, (ox_t + pc5_r[0], oy_t + pc5_r[1]), (ox_t + 1150, oy_t + 632), "C5R 编码器桥盖\n气隙 1.2 mm 对 Ø6×2.5 磁铁", font(15, True), color=(20, 126, 136), bg=(238, 252, 253))
    draw.text((boxes["top"][0] + 18, boxes["top"][1] + 10), "A. 俯视图 Top View（+Z 朝物方 · 上方为 -X 对焦侧 · 下方为 +X 变焦侧）", font=font(18, True), fill=(36, 48, 42))

    # 2. Side View (ZY): +Z right, +Y up, looking from +X toward -X
    b_side = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    w_side = boxes["side"][2] - boxes["side"][0] - 8
    h_side = boxes["side"][3] - boxes["side"][1] - 46
    img_side, m_side = scene.render(b_side, origin, w_side, h_side, world_bounds=(-175.0, 195.0, -90.0, 95.0), margin_px=26)
    sheet.paste(img_side, (boxes["side"][0] + 4, boxes["side"][1] + 40))
    ox_s, oy_s = boxes["side"][0] + 4, boxes["side"][1] + 40
    # Optical axis
    ps0 = world_to_px(m_side, (0, 0, -150))
    ps1 = world_to_px(m_side, (0, 0, 208))
    d_top.line([(ox_s + ps0[0], oy_s + ps0[1]), (ox_s + ps1[0], oy_s + ps1[1])], fill=(210, 88, 60), width=1)
    # Key vertical dims
    draw_dim_line(d_top, (ox_s + world_to_px(m_side, (0, -100, 196))[0], oy_s + world_to_px(m_side, (0, -100, 196))[1]),
                  (ox_s + world_to_px(m_side, (0, 0, 196))[0], oy_s + world_to_px(m_side, (0, 0, 196))[1]),
                  "光轴 H = 100.0", font(16, True), text_offset=(-64, 0))
    # Extension lines guiding to Z = -16.0 clear gap between camera and C3
    for y_ext, z_a, z_b in ((-100.0, -20.0, -10.0), (-77.5, -20.0, 5.0), (-42.5, -30.0, -12.0)):
        ea = world_to_px(m_side, (0, y_ext, z_a))
        eb = world_to_px(m_side, (0, y_ext, z_b))
        d_top.line([(ox_s + ea[0], oy_s + ea[1]), (ox_s + eb[0], oy_s + eb[1])], fill=(150, 158, 152), width=1)
    draw_dim_line(d_top, (ox_s + world_to_px(m_side, (0, -100, -16))[0], oy_s + world_to_px(m_side, (0, -100, -16))[1]),
                  (ox_s + world_to_px(m_side, (0, -77.5, -16))[0], oy_s + world_to_px(m_side, (0, -77.5, -16))[1]),
                  "C3 = 22.5", font(15, True), color=(165, 92, 12), text_offset=(-48, 0))
    draw_dim_line(d_top, (ox_s + world_to_px(m_side, (0, -77.5, -16))[0], oy_s + world_to_px(m_side, (0, -77.5, -16))[1]),
                  (ox_s + world_to_px(m_side, (0, -42.5, -16))[0], oy_s + world_to_px(m_side, (0, -42.5, -16))[1]),
                  "实测 ΔH = 35.0", font(15, True), text_offset=(-58, 0))
    pc4_pt = world_to_px(m_side, (0, -68, -65))
    draw_callout(d_top, (ox_s + pc4_pt[0], oy_s + pc4_pt[1]), (ox_s + 215, oy_s + 575), "C4 一体实心后托 (54.5 mm)\n顶留 3 mm 贴 EVA 泡棉承托", font(15, True), color=(168, 72, 18))
    pc1_pt = world_to_px(m_side, (80, -72, 55))
    draw_callout(d_top, (ox_s + pc1_pt[0], oy_s + pc1_pt[1]), (ox_s + 890, oy_s + 605), "C1R 顶沿 (y=-22.5)\n避让上方 EAFN 2.0 mm", font(15, True), color=(168, 72, 18))
    draw.text((boxes["side"][0] + 18, boxes["side"][1] + 10), "B. 右侧视图 Side View（光轴高 100.0 mm · 相比 V6 降重心 52 mm，抗弯刚度提升 3.5 倍）", font=font(18, True), fill=(36, 48, 42))

    # 3. Front View (XY): looking from +Z toward -Z; -X (Focus) LEFT, +X (Zoom) RIGHT, +Y UP
    b_front = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    w_fr = boxes["front"][2] - boxes["front"][0] - 8
    h_fr = boxes["front"][3] - boxes["front"][1] - 46
    img_fr, m_fr = scene.render(b_front, origin, w_fr, h_fr, world_bounds=(-135.0, 135.0, -90.0, 95.0), margin_px=24)
    sheet.paste(img_fr, (boxes["front"][0] + 4, boxes["front"][1] + 40))
    ox_f, oy_f = boxes["front"][0] + 4, boxes["front"][1] + 40
    draw_dim_line(d_top, (ox_f + world_to_px(m_fr, (0, 56, 0))[0], oy_f + world_to_px(m_fr, (0, 56, 0))[1]),
                  (ox_f + world_to_px(m_fr, (67.2, 56, 0))[0], oy_f + world_to_px(m_fr, (67.2, 56, 0))[1]),
                  "中心距 67.2", font(15, True), text_offset=(0, -14))
    draw_dim_line(d_top, (ox_f + world_to_px(m_fr, (-67.2, 56, 0))[0], oy_f + world_to_px(m_fr, (-67.2, 56, 0))[1]),
                  (ox_f + world_to_px(m_fr, (0, 56, 0))[0], oy_f + world_to_px(m_fr, (0, 56, 0))[1]),
                  "67.2 (±6 滑槽)", font(15, True), text_offset=(0, -14))
    pc5l = world_to_px(m_fr, (-86, 0, 102))
    draw_callout(d_top, (ox_f + pc5l[0], oy_f + pc5l[1]), (ox_f + 165, oy_f + 125), "C5L 桥盖单侧支腿\n让开 50T 齿圈 1.39 mm", font(15, True), color=(20, 126, 136), bg=(238, 252, 253))
    pc3f = world_to_px(m_fr, (-25, -90, 30))
    draw_callout(d_top, (ox_f + pc3f[0], oy_f + pc3f[1]), (ox_f + 195, oy_f + 675), "C3 占用 X=±25 列\n双侧 C1 占 X=±50,±100", font(15, True), color=(168, 72, 18))
    draw.text((boxes["front"][0] + 18, boxes["front"][1] + 10), "C. 正视图 Front View（从镜头前口往相机方向看）", font=font(18, True), fill=(36, 48, 42))

    # 4. Isometric overview + summary spec box
    b_iso = look_at_basis((240.0, 175.0, 290.0), (0.0, -35.0, 35.0), (0.0, 1.0, 0.0))
    w_iso = boxes["iso"][2] - boxes["iso"][0] - 8
    h_iso = boxes["iso"][3] - boxes["iso"][1] - 46
    img_iso, _ = scene.render(b_iso, origin, w_iso, h_iso, margin_px=20)
    sheet.paste(img_iso, (boxes["iso"][0] + 4, boxes["iso"][1] + 40))
    draw.text((boxes["iso"][0] + 18, boxes["iso"][1] + 10), "D. 等轴测整机装配预览", font=font(18, True), fill=(36, 48, 42))

    # Spec summary card bottom-right
    sx0, sy0, sx1, sy1 = 1462, 1508, 2372, 1720
    draw.rounded_rectangle([sx0, sy0, sx1, sy1], radius=10, fill=(247, 250, 245), outline=(140, 160, 146), width=2)
    draw.text((sx0 + 18, sy0 + 14), "V7.2 高杠杆简化要点（按普通 0.4 mm PLA 实机公差收敛）", font=font(17, True), fill=(32, 48, 38))
    bullets = [
        "1. C3 螺孔对齐 30.0 mm 原厂脚座，6.8 mm 宽 M6 槽 + Ø17.0 垫圈槽覆盖 25 mm 网格任意相位",
        "2. C4 简化为 54.5 mm 一体实心底座（零螺柱/零滚花轮），顶面低 3.0 mm 贴 2~3 mm EVA 泡棉承托",
        "3. C1/C2 取消侧顶丝，仅留 4 颗 M5×35 + 8 片 Ø12 平垫锁紧；C2 用 Ø19.30 孔 + 43° 自承挡肩",
        "4. C5 改两层直通孔免沉孔桥接，M3×40 直锁 C2 侧面 6.2×10.4 mm 敞口手指窗，AS5048A 绝对读角",
    ]
    for i, btxt in enumerate(bullets):
        draw.text((sx0 + 18, sy0 + 48 + i * 38), btxt, font=font(15), fill=(46, 56, 50))

    out_path = OUT_DIR / "v7_assembly_views.png"
    sheet.save(out_path)
    print(f"Saved {out_path} ({sheet.size})")


def render_printable_parts_sheet(manifest: list) -> None:
    W, H = 2400, 1560
    sheet = Image.new("RGB", (W, H), (242, 245, 240))
    draw = ImageDraw.Draw(sheet)

    draw.rectangle([0, 0, W, 86], fill=(32, 44, 38))
    draw.text((36, 28), "V7.2 简化免支撑 PLA 可打印零件排版图（9 个文件 · 每件各打 1 个 · 0.4 mm 喷头）", font=font(27, True), fill=(246, 249, 244))
    draw.text((36, 62), "注：灰色网格为热床 Z_bed = 0；C4 / C2L / C2R / C5L / C5R / T1 均无水平桥接且零封闭窄螺母槽，全程仅需 L 型内六角", font=font(17), fill=(196, 218, 202))

    # 5 card slots (3 top row, 2 bottom row)
    cards = [
        {
            "rect": (30, 108, 790, 740),
            "title": "1. C3 镜头脚座垫高块 (×1)",
            "stl": ["C3_nikon_foot_riser_22p5mm.stl"],
            "offsets": [(0, 0, 0)],
            "colors": [(232, 168, 56)],
            "eye": (110, -110, 95),
            "note": "平放打印 · 76 × 80 × 22.5 mm\nØ17.0 大垫圈沉槽 + 6.8 mm 宽滑槽 · 底部 Ø7.0 双 1/4 孔\n已按普通 0.4 mm 喷头放宽孔径，关闭支撑直接打印",
        },
        {
            "rect": (820, 108, 1580, 740),
            "title": "2. C4 实心后托 (×1) + T1 防转指扳手 (×1)",
            "stl": [
                "C4_rear_camera_cradle.stl",
                "T1_m5_nut_wrench_8mm.stl",
            ],
            "offsets": [(0, -24, 0), (0, 38, 0)],
            "colors": [(212, 146, 44), (84, 184, 128)],
            "eye": (150, -150, 132),
            "bed": (175.0, 145.0, 0.8),
            "note": "C4(124×48×54.5) 一体实心，零桥接、零螺柱、零滚花轮\n顶面比相机底低 3.0 mm，锁板后直接贴 2~3 mm EVA 泡棉即可\n绿件 T1 为 8.50 mm 加宽 M5 防转指扳手（带底面防象脚倒角）",
        },
        {
            "rect": (1610, 108, 2370, 740),
            "title": "3. C1L / C1R 面包板立架 (左右各 1)",
            "stl": ["C1R_zoom_stand.stl"],
            "offsets": [(80, 58, 0)],  # shift center to ~origin for clean framing
            "colors": [(235, 178, 66)],
            "eye": (-95, 130, 110),
            "note": "前隔板面朝下平放 · 75 × 77.5 × 59 mm\n仅保留 4 条 5.6 mm 宽 M5 滑槽 + 平滑斜向加强筋（无侧顶丝）\n底脚长 59 mm 保全相位 Ø16 垫满承 · 左右严格手性不可互换",
        },
        {
            "rect": (30, 768, 940, 1410),
            "title": "4. C2L / C2R 电机与双 626ZZ 轴承座 (左右各 1)",
            "stl": ["C2R_zoom_motor_bearing_block.stl"],
            "offsets": [(-13, 18, 0)],
            "colors": [(244, 152, 42)],
            "eye": (105, -108, 95),
            "note": "EAFN 贴合面朝下竖印 · 59 × 78.75 × 58 mm（全件 0 水平桥接）\nØ19.30 宽松轴承孔 + 43° 自承挡肩 + 8 mm 限位环原生空间\n侧面 6.2 × 10.4 mm 敞口 M3 螺母手指窗（41° 自承顶，不卡螺母）",
        },
        {
            "rect": (970, 768, 1740, 1410),
            "title": "5. C5L / C5R 轴端磁编码器桥盖 (左右各 1)",
            "stl": ["C5R_zoom_encoder_cap.stl"],
            "offsets": [(-6, 0, 0)],
            "colors": [(62, 168, 178)],
            "eye": (78, -80, 62),
            "note": "传感器面板朝下倒放 · 42.5 × 36 × 24.5 mm（仅两层结构，0 桥接）\n取消深沉孔，改为 Ø3.6 直通孔从正面直拧 M3×40 + Ø7 平垫\n中心 Ø11.0 芯片窗 + 2.9 mm 对角槽 · 支腿让开 50T 齿 1.39 mm",
        },
    ]

    for c in cards:
        x0, y0, x1, y1 = c["rect"]
        draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 250), outline=(182, 194, 185), width=2)
        draw.text((x0 + 20, y0 + 14), c["title"], font=font(20, True), fill=(32, 44, 38))

        sc = OrthoScene()
        # Subtle print bed slab at z_p in [-0.8, 0.0]
        bed_ext = c.get("bed", (160.0, 140.0, 0.8))
        bed = trimesh.creation.box(extents=bed_ext)
        bed.apply_translation((0.0, 0.0, -0.4))
        sc.add_mesh(bed, (226, 232, 224))

        for sname, off, col in zip(c["stl"], c["offsets"], c["colors"]):
            m = trimesh.load(STL_DIR / sname, force="mesh")
            m.apply_translation(off)
            sc.add_mesh(m, col)

        cw, ch = x1 - x0 - 20, y1 - y0 - 170
        basis = look_at_basis(c["eye"], (0.0, 0.0, 18.0), (0.0, 0.0, 1.0))
        img_c, _ = sc.render(basis, np.array([0.0, 0.0, 18.0]), cw, ch, margin_px=16, bg_rgb=(252, 253, 250))
        sheet.paste(img_c, (x0 + 10, y0 + 48))

        draw.line([(x0 + 16, y1 - 118), (x1 - 16, y1 - 118)], fill=(214, 222, 216), width=1)
        draw.text((x0 + 20, y1 - 106), c["note"], font=font(15), fill=(48, 58, 52), spacing=6)

    # Bottom-right slicer & hardware parameters card
    px0, py0, px1, py1 = 1770, 768, 2370, 1410
    draw.rounded_rectangle([px0, py0, px1, py1], radius=12, fill=(246, 250, 244), outline=(112, 142, 122), width=2)
    draw.text((px0 + 22, py0 + 18), "0.4 mm PLA 推荐切片与装配参数", font=font(20, True), fill=(30, 52, 38))
    lines = [
        ("文件数量与尺寸", "共 9 个 STL，每件各打 1 个（最大 124×48×54.5 mm）"),
        ("所需工具", "全套 L 型内六角（含 3/16\" 英制与 2/2.5/3/4/5 mm）"),
        ("层高与线宽", "层高 0.20 mm（第一层 0.20）· 外壁线宽 0.42 mm"),
        ("壁厚与填充", "外壁 6 圈（≈2.5 mm）· 顶底各 5 层 · 45% 立方填充"),
        ("支撑设置", "全程关闭支撑（6/9 零件零桥接，仅 C3/C1 有宽直桥）"),
        ("公差放宽设计", "孔径与滑槽已按 +0.3~1.0 mm 放宽，零封闭窄螺母槽"),
        ("626ZZ 轴承孔", "名义 Ø19.30 mm 宽松配合；若略松缠一圈胶带即稳"),
        ("防蠕变必装件", "所有 M6 与 1/4\"-20 锁紧孔务必加装金属平垫圈"),
        ("轴端磁铁关键点", "必须买 Ø6×2.5 mm「径向充磁」N52 磁铁（不能轴向）"),
    ]
    yy = py0 + 68
    for k, v in lines:
        draw.text((px0 + 22, yy), f"• {k}：", font=font(15, True), fill=(36, 78, 52))
        draw.text((px0 + 22, yy + 22), f"   {v}", font=font(14), fill=(52, 60, 56))
        yy += 58

    # Footer bar
    draw.rounded_rectangle([30, 1432, 2370, 1532], radius=10, fill=(234, 240, 234), outline=(170, 184, 174), width=1)
    draw.text((52, 1450), "分两阶段推进最稳妥：", font=font(17, True), fill=(30, 56, 42))
    draw.text((52, 1482), "阶段 1（今日即可验证）：先只打 C3 + C4 两件（总耗时约 4 小时），锁紧 2 颗 1/4\"-20 与 6 颗 M6×20，在 C4 顶面贴 2~3 mm EVA 泡棉轻贴相机底，先做 5 分钟断电 VR 测试再推进阶段 2。", font=font(15), fill=(48, 56, 52))

    out_path = OUT_DIR / "v7_printable_parts_sheet.png"
    sheet.save(out_path)
    print(f"Saved {out_path} ({sheet.size})")


def main() -> None:
    manifest = json.loads((STL_DIR / "manifest.json").read_text(encoding="utf-8"))
    render_assembly_sheet(manifest)
    render_printable_parts_sheet(manifest)


if __name__ == "__main__":
    main()
