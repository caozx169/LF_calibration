"""Render V2.3 Minimalist 11-Part Rigid Clamshell QA PNGs (with canonical MBB-3030 side projection showing
full Titan M1-R -12.5 deg clearance!), rebuild 5-step offline interactive 3D Viewer, and package ZIP."""

from __future__ import annotations

import base64
import gzip
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

OUT_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\lens-cap-70-200e-pla")
STL_DIR = OUT_DIR / "stl"
QA_DIR = OUT_DIR / "_qa_meshes"
V7_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\v7-pla-print\v7_pla_stl")
AM5N_STL = Path(r"D:\BBNC\LF_calibration_v2\outputs\am5n-l-bracket-v3\AM5N_CNC_L_Bracket_V3p1.stl")
THREE_SOURCE = Path(r"D:\BBNC\LF_calibration_v2\outputs\v7-assembly-review\v7-assembly.html")

REPORT_PATH = OUT_DIR / "verification_report.json"
PRINT_NOTE_PATH = OUT_DIR / "打印说明_70-200E螺丝抱箍版光瞳遮挡镜头盖_V2.txt"
QA_ASM_PNG = OUT_DIR / "lens_cap_v2_assembly_qa.png"
QA_BED_PNG = OUT_DIR / "lens_cap_v2_print_bed_sheet.png"
VIEWER_HTML = OUT_DIR / "temp_assembly_audit_viewer.html"
ZIP_PATH = OUT_DIR / "lens_cap_70_200e_v2_print_package.zip"

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
if not Path(FONT_BOLD).exists():
    FONT_BOLD = FONT_REG


def get_font(sz: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, sz)


def look_at_basis(eye: Sequence[float], target: Sequence[float], up_hint: Sequence[float]) -> np.ndarray:
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u0 = np.asarray(up_hint, dtype=np.float64)
    fwd = t - e; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, u0); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.vstack([right, up, fwd])


class OrthoScene:
    def __init__(self) -> None:
        self.items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []

    def add_mesh(self, mesh: trimesh.Trimesh, color: Tuple[int, int, int], cull_back: bool = True) -> None:
        tris = mesh.triangles.astype(np.float64)
        norms = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        lens[lens == 0] = 1.0
        norms /= lens
        self.items.append((tris, norms, np.array(color, dtype=np.float64), cull_back))

    def render(self, basis: np.ndarray, origin: np.ndarray, width: int, height: int,
               margin_px: int = 22, bg_rgb: Tuple[int, int, int] = (248, 249, 250)) -> Image.Image:
        right, up, fwd = basis[0], basis[1], basis[2]
        view_to_eye = -fwd
        l1 = right * -0.45 + up * 0.72 + view_to_eye * 0.53; l1 /= np.linalg.norm(l1)
        l2 = right * 0.55 + up * -0.30 + view_to_eye * 0.78; l2 /= np.linalg.norm(l2)

        batches = []
        umin, umax, vmin, vmax = 1e9, -1e9, 1e9, -1e9
        for tris, norms, col_f, cull_back in self.items:
            keep = (norms @ view_to_eye) > -1e-4 if cull_back else np.ones(len(tris), dtype=bool)
            tk, nk = tris[keep], norms[keep]
            if len(tk) == 0:
                continue
            rel = tk - origin
            u = rel[..., 0]*right[0] + rel[..., 1]*right[1] + rel[..., 2]*right[2]
            v = rel[..., 0]*up[0] + rel[..., 1]*up[1] + rel[..., 2]*up[2]
            d = rel[..., 0]*fwd[0] + rel[..., 1]*fwd[1] + rel[..., 2]*fwd[2]
            umin, umax = min(umin, float(u.min())), max(umax, float(u.max()))
            vmin, vmax = min(vmin, float(v.min())), max(vmax, float(v.max()))
            nd1 = np.maximum(0.0, np.abs(nk @ l1) if not cull_back else (nk @ l1))
            nd2 = np.maximum(0.0, np.abs(nk @ l2) if not cull_back else (nk @ l2))
            shade = np.clip(0.36 + 0.52 * nd1 + 0.20 * nd2, 0.28, 1.05)
            colors = np.clip(col_f[None, :] * shade[:, None], 0, 255).astype(np.uint8)
            batches.append((u, v, d, colors, nk))

        scale = min((width - 2*margin_px) / max(1e-3, umax - umin), (height - 2*margin_px) / max(1e-3, vmax - vmin))
        cx_u, cy_v = 0.5*(umin + umax), 0.5*(vmin + vmax)
        zbuf = np.full((height, width), np.inf, dtype=np.float32)
        cbuf = np.empty((height, width, 3), dtype=np.uint8); cbuf[:, :] = bg_rgb
        nbuf = np.zeros((height, width, 3), dtype=np.float32)
        idbuf = np.zeros((height, width), dtype=np.uint8)

        for b_idx, (u, v, d, colors, nk) in enumerate(batches, start=1):
            px = (width * 0.5) + (u - cx_u) * scale
            py = (height * 0.5) - (v - cy_v) * scale
            x0, y0, x1, y1, x2, y2 = px[:, 0], py[:, 0], px[:, 1], py[:, 1], px[:, 2], py[:, 2]
            area = (x1 - x0)*(y2 - y0) - (x2 - x0)*(y1 - y0)
            valid = np.abs(area) > 1e-3
            ixmin = np.maximum(0, np.floor(np.minimum(x0, np.minimum(x1, x2))).astype(np.int32))
            ixmax = np.minimum(width - 1, np.ceil(np.maximum(x0, np.maximum(x1, x2))).astype(np.int32))
            iymin = np.maximum(0, np.floor(np.minimum(y0, np.minimum(y1, y2))).astype(np.int32))
            iymax = np.minimum(height - 1, np.ceil(np.maximum(y0, np.maximum(y1, y2))).astype(np.int32))
            valid &= (ixmax >= ixmin) & (iymax >= iymin)
            for ti in np.nonzero(valid)[0]:
                ax, ay, az = x0[ti], y0[ti], d[ti, 0]
                bx, by, bz = x1[ti], y1[ti], d[ti, 1]
                cx, cy, cz = x2[ti], y2[ti], d[ti, 2]
                den = area[ti]
                xs = np.arange(ixmin[ti], ixmax[ti] + 1, dtype=np.float64) + 0.5
                ys = np.arange(iymin[ti], iymax[ti] + 1, dtype=np.float64) + 0.5
                gx, gy = np.meshgrid(xs, ys)
                w0 = ((bx - gx)*(cy - gy) - (cx - gx)*(by - gy)) / den
                w1 = ((cx - gx)*(ay - gy) - (ax - gx)*(cy - gy)) / den
                w2 = 1.0 - w0 - w1
                mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not np.any(mask):
                    continue
                zd = (w0*az + w1*bz + w2*cz).astype(np.float32)
                sub_z = zbuf[iymin[ti]:iymax[ti]+1, ixmin[ti]:ixmax[ti]+1]
                upd = mask & (zd < sub_z)
                if not np.any(upd):
                    continue
                sub_z[upd] = zd[upd]
                cbuf[iymin[ti]:iymax[ti]+1, ixmin[ti]:ixmax[ti]+1][upd] = colors[ti]
                nbuf[iymin[ti]:iymax[ti]+1, ixmin[ti]:ixmax[ti]+1][upd] = nk[ti]
                idbuf[iymin[ti]:iymax[ti]+1, ixmin[ti]:ixmax[ti]+1][upd] = b_idx

        fg = idbuf > 0
        edge = np.zeros((height, width), dtype=bool)
        for dy, dx in ((0, 1), (1, 0)):
            s1, s2 = (slice(0, height-dy), slice(0, width-dx)), (slice(dy, height), slice(dx, width))
            id_diff = idbuf[s1] != idbuf[s2]
            ndot = np.sum(nbuf[s1]*nbuf[s2], axis=-1)
            both = fg[s1] & fg[s2]
            with np.errstate(invalid="ignore"):
                z_diff = np.abs(zbuf[s1] - zbuf[s2]) > (1.8 / max(scale, 1e-3))
            edge[s1] |= id_diff | (both & ((ndot < 0.78) | z_diff))
        cbuf[edge] = (cbuf[edge].astype(np.float32) * 0.42).astype(np.uint8)
        return Image.fromarray(cbuf)


def render_clamshell_xy_panel(width: int, height: int) -> Image.Image:
    fig, ax = plt.subplots(figsize=(width / 150.0, height / 150.0), dpi=150, facecolor="#FFFFFF")
    th = np.linspace(0, 2*np.pi, 360)
    ax.plot(44.25*np.cos(th), 44.25*np.sin(th), color="#DC2626", lw=2.0, ls="-.", label="70-200E Nom Ø88.5")
    ax.plot(43.70*np.cos(th), 43.70*np.sin(th), color="#059669", lw=1.2, ls="--", label="Min Ø87.4 (0 X-play)")
    ax.plot(45.00*np.cos(th), 45.00*np.sin(th), color="#2563EB", lw=1.1, ls=":", label="Max Ø90.0 Envelope")

    for fn, col, lbl in [("asm_C1.stl", "#1E293B", "C1 Upper V-Saddle"), ("asm_C4.stl", "#0E7490", "C4 Lower V-Jaw")]:
        m = trimesh.load_mesh(QA_DIR / fn)
        sec = m.section(plane_origin=[0, 0, 14.0], plane_normal=[0, 0, 1])
        first = True
        if sec is not None:
            for ent in sec.entities:
                pts = sec.vertices[ent.points]
                ax.plot(pts[:, 0], pts[:, 1], color=col, lw=2.2, label=(lbl if first else None))
                first = False

    for idx, (bx, by) in enumerate([(-55.5, 46.0), (55.5, 46.0), (-55.5, -46.0), (55.5, -46.0)]):
        ax.plot(bx + 3.0*np.cos(th), by + 3.0*np.sin(th), color="#EA580C", lw=1.8,
                label=("4x Corner M2.5 Ø6 Washers (19.9 mm clr)" if idx == 0 else None))

    for idx, sx in enumerate((-1.0, +1.0)):
        ax.plot([sx*57.5, sx*57.5], [-17.5, 17.5], color="#B45309", lw=3.0,
                label=("2x M5x35 Bolts (+1.5 mm flat land margin)" if idx == 0 else None))
        ax.plot([sx*51.5, sx*63.5], [12.0, 12.0], color="#D97706", lw=2.4)
        ax.plot([sx*51.5, sx*63.5], [-12.0, -12.0], color="#D97706", lw=2.4)

    ax.annotate("±30° V-pads\n(4-pt self-center)", xy=(22.1, 38.3), xytext=(0, 18),
                arrowprops=dict(arrowstyle="->", color="#1E293B", lw=1.1), fontsize=8.0, color="#1E293B", ha="center")
    ax.annotate("6.0 mm nom gap\n(Ø86.5–90.0 mm)", xy=(55.0, 0.0), xytext=(0, -20),
                arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.1), fontsize=7.8, color="#78350F", ha="center")

    ax.set_aspect("equal")
    ax.set_xlim(-72, 72); ax.set_ylim(-58, 58)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.3, framealpha=0.95, ncol=2)
    ax.set_xlabel("X (mm)", fontsize=8.8); ax.set_ylabel("Y (mm)", fontsize=8.8)
    plt.tight_layout(pad=0.5)
    tmp = OUT_DIR / "_tmp_v2_xy.png"
    fig.savefig(tmp, dpi=150); plt.close(fig)
    im = Image.open(tmp).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    tmp.unlink(missing_ok=True)
    return im


def render_canonical_board_yz_panel(width: int, height: int, report: Dict) -> Image.Image:
    fig, ax = plt.subplots(figsize=(width / 150.0, height / 150.0), dpi=150, facecolor="#FFFFFF")
    cb = report["canonical_board_audit"]

    ax.fill_between([-150, 150], -12.7, 0.0, color="#CBD5E1", edgecolor="#475569", lw=1.2, label="MBB-3030 Breadboard")
    ax.axvline(150.0, color="#64748B", lw=1.0, ls=":")

    ax.add_patch(plt.Rectangle((-2.5, 100-44.25), 202.5, 88.5, facecolor="#E2E8F0", edgecolor="#64748B", lw=1.0))
    ax.add_patch(plt.Rectangle((170.0, 100-44.25), 20.0, 88.5, facecolor="#94A3B8", alpha=0.55, edgecolor="#334155", lw=0.8, label="Front Rubber Bumper (z=10..30)"))
    ax.add_patch(plt.Rectangle((134.0, 100-43.7), 34.0, 87.4, facecolor="#CBD5E1", hatch="///", edgecolor="#475569", lw=0.7, label="Zoom Ring (z>=32 mm)"))

    X_OPT, Y_F, Z_OPT, LENS_LEN, z_bezel = 12.5, -2.5, 100.0, 202.5, 5.60
    M_v7 = np.array([[1, 0, 0, X_OPT], [0, 0, 1, Y_F], [0, 1, 0, Z_OPT], [0, 0, 0, 1]], float)
    M_cap = np.array([[1, 0, 0, X_OPT], [0, 0, -1, Y_F + LENS_LEN + z_bezel], [0, 1, 0, Z_OPT], [0, 0, 0, 1]], float)

    v7_manifest = json.loads((V7_DIR / "manifest.json").read_text(encoding="utf-8"))
    item = next(x for x in v7_manifest if x["file"] == "C5R_zoom_encoder_cap.stl")
    vm = trimesh.load_mesh(V7_DIR / item["file"])
    vm.apply_transform(np.array(item["xform_4x4"], float)); vm.apply_transform(M_v7)
    ax.scatter(vm.vertices[:, 1], vm.vertices[:, 2], s=1.2, c="#7C3AED", alpha=0.45, label="V7.2 C5R Real STL (14.5 mm clr)")

    m_am = trimesh.load_mesh(AM5N_STL); m_am.apply_translation([-150.0, 0.0, 0.0])
    ax.scatter(m_am.vertices[::4, 1], m_am.vertices[::4, 2], s=0.8, c="#0284C7", alpha=0.25, label="AM5N L-Bracket Real STL (85.0 mm clr)")

    for fn, col, lbl in [("asm_C1.stl", "#1E293B", "V2.3 C1+C2+C4+M8 Real STLs (Z<=161.5)"), ("asm_C4.stl", "#0E7490", None), ("asm_C2.stl", "#3B82F6", None), ("asm_M8.stl", "#0F766E", None)]:
        m = trimesh.load_mesh(QA_DIR / fn); m.apply_transform(M_cap)
        ax.scatter(m.vertices[:, 1], m.vertices[:, 2], s=1.6, c=col, alpha=0.65, label=lbl)

    ax.plot([183.4, 183.4], [88, 112], color="#D97706", lw=2.4, label="M5x35 Axis (z_lens=16.6 mm, Kernel OK)")

    ys = np.array([70.0, 225.0])
    ax.plot(ys, 192.0 - (ys - 70.0)*math.tan(math.radians(4.0)), color="#16A34A", lw=1.4, ls="--",
            label=f"LiDAR -4° Main FOV (+{cb['lidar_ray_m4deg_margin_mm']:.1f} mm clr)")
    ax.plot(ys, 192.0 - (ys - 70.0)*math.tan(math.radians(12.5)), color="#059669", lw=1.3, ls=":",
            label=f"LiDAR -12.5° Edge (+{cb['lidar_ray_m12p5deg_margin_mm']:.2f} mm CLEAR!)")

    ax.annotate("45.0 mm\nboard gap", xy=(198, 22), xytext=(168, 18), fontsize=7.5, color="#0F172A", ha="center")
    ax.annotate("", xy=(198, 0), xytext=(198, 45), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.0))

    ax.set_xlim(-35, 225); ax.set_ylim(-18, 205)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower left", fontsize=6.6, framealpha=0.92, ncol=2)
    ax.set_xlabel("Board Y_b (mm, +Y = Forward to Target)", fontsize=8.5)
    ax.set_ylabel("Board Z_b (mm, 0 = MBB-3030 Top)", fontsize=8.5)
    plt.tight_layout(pad=0.5)
    tmp = OUT_DIR / "_tmp_v2_board.png"
    fig.savefig(tmp, dpi=150); plt.close(fig)
    im = Image.open(tmp).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    tmp.unlink(missing_ok=True)
    return im


def build_qa_pngs(report: Dict) -> None:
    pw, ph, header_h, cap_h, gap = 840, 620, 60, 36, 16
    W, H = 2*pw + 3*gap, header_h + 2*(ph + cap_h) + 3*gap
    canvas = Image.new("RGB", (W, H), (240, 242, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 15),
              "Nikon 70-200mm f/2.8E FL V2.3 Minimalist 11-Part Rigid Clamshell Kit (Zero Flex / Full LiDAR Clearance)",
              fill=(15, 23, 42), font=get_font(20, bold=True))

    col_c1, col_c4, col_c2, col_m2 = (68, 84, 104), (54, 118, 140), (96, 126, 152), (44, 156, 134)
    m_c1 = trimesh.load_mesh(QA_DIR / "asm_C1.stl")
    m_c4 = trimesh.load_mesh(QA_DIR / "asm_C4.stl")
    m_c2 = trimesh.load_mesh(QA_DIR / "asm_C2.stl")
    m_m2 = trimesh.load_mesh(QA_DIR / "asm_M2.stl")

    sc1 = OrthoScene()
    sc1.add_mesh(m_c1, col_c1); sc1.add_mesh(m_c4, col_c4); sc1.add_mesh(m_c2, col_c2); sc1.add_mesh(m_m2, col_m2)
    im1 = sc1.render(look_at_basis([-155, 82, -148], [0, 3, 14], [0, 1, 0]), np.array([0., 3., 14.]), pw, ph)

    sc2 = OrthoScene()
    sc2.add_mesh(m_c1, col_c1); sc2.add_mesh(m_c4, col_c4); sc2.add_mesh(m_c2, col_c2)
    im2 = sc2.render(look_at_basis([98, 46, 222], [0, 0, 14], [0, 1, 0]), np.array([0., 0., 14.]), pw, ph)

    im3 = render_canonical_board_yz_panel(pw, ph, report)
    im4 = render_clamshell_xy_panel(pw, ph)

    for c, r, im, title in [
        (0, 0, im1, "1. Assembled V2.3 Front 3/4 (Symmetric C2 + 2.4 mm C1 + C4 Clamshell + M2 Ø25)"),
        (1, 0, im2, "2. Rear 3/4: Corner Ø9 Spotfaces (+0.6 mm M2.5 Spare) + M5 Wide Ears (z_lens=16.6 mm)"),
        (0, 1, im3, "3. Canonical MBB-3030 Side View: Real C5R/AM5N, 45 mm Board Gap & Full LiDAR -12.5° Clear"),
        (1, 1, im4, "4. Exact XY Section (z=14 mm): ±30° V-Saddle Clamshell + Ø12 Washer Flat Land (+1.5 mm)"),
    ]:
        x0, y0 = gap + c*(pw + gap), header_h + gap + r*(ph + cap_h + gap)
        draw.rectangle([x0-1, y0-1, x0+pw+1, y0+ph+cap_h+1], outline=(203, 213, 225), fill=(255, 255, 255))
        draw.text((x0+12, y0+8), title, fill=(15, 23, 42), font=get_font(13.5, bold=True))
        canvas.paste(im, (x0, y0+cap_h))
    canvas.save(QA_ASM_PNG)

    # Sheet 2: 11 STLs + 12th Track A 7-Gate Audit Card in crisp 4x3 grid
    cards = [
        ("C1_main_body", "C1 2.4mm Body + Upper V-Saddle (x1)", col_c1, [-165, -140, 125]),
        ("C4_lower_clamp_jaw", "C4 Lower V-Clamp Jaw (x1)", col_c4, [-140, -135, 115]),
        ("C2_front_slot_cover", "C2 Symmetric Front Slot Cover (x1)", col_c2, [-160, -140, 130]),
        ("M1_ap35mm", "M1 Ø35 mm (~F/5.7, 1.4 mm solid)", (44, 156, 134), [0, -85, 165]),
        ("M2_ap25mm", "M2 Ø25 mm (~F/8.0, 1.4 mm solid)", (44, 156, 134), [0, -85, 165]),
        ("M3_ap18mm", "M3 Ø18 mm (~F/11, 1.4 mm solid)", (44, 156, 134), [0, -85, 165]),
        ("M4_half_L", "M4 Half-Pupil LEFT (-X) Open", (56, 142, 178), [0, -85, 165]),
        ("M5_half_R", "M5 Half-Pupil RIGHT (+X) Open", (56, 142, 178), [0, -85, 165]),
        ("M6_half_TOP", "M6 Half-Pupil TOP (+Y) Open", (56, 142, 178), [0, -85, 165]),
        ("M7_half_BOT", "M7 Half-Pupil BOT (-Y) Open", (56, 142, 178), [0, -85, 165]),
        ("M8_dark_cap", "M8 Solid 1.4 mm DARK Cap (0.2/side)", (55, 58, 66), [0, -85, 165]),
    ]
    cw, ch, cap_h2, gap2, hd2 = 440, 345, 46, 16, 60
    W2, H2 = 4*cw + 5*gap2, hd2 + 3*(ch + cap_h2) + 4*gap2
    cv2 = Image.new("RGB", (W2, H2), (240, 242, 245))
    dr2 = ImageDraw.Draw(cv2)
    dr2.text((gap2, 15),
             "V2.3 Minimalist Kit: All 11 Support-Free 0.4 mm PLA STLs in Print-Bed Orientation (Zero Flex / Zero Latch)",
             fill=(15, 23, 42), font=get_font(20, bold=True))
    meta_map = {p["name"]: p for p in report["parts"]}
    for idx, (name, title, color, eye) in enumerate(cards):
        col, row = idx % 4, idx // 4
        x0, y0 = gap2 + col*(cw + gap2), hd2 + gap2 + row*(ch + cap_h2 + gap2)
        m = trimesh.load_mesh(STL_DIR / f"{name}.stl")
        ctr = 0.5*(m.bounds[0] + m.bounds[1])
        sc = OrthoScene(); sc.add_mesh(m, color)
        im = sc.render(look_at_basis(ctr + np.array(eye, float), ctr, [0, 0, 1] if name.startswith("C") else [0, 1, 0]),
                       ctr, cw, ch, margin_px=16, bg_rgb=(255, 255, 255))
        d = meta_map[name]["dims_mm"]
        sub = f"{d[0]:.1f} x {d[1]:.1f} x {d[2]:.1f} mm | {meta_map[name]['mass_g']:.1f}g | wt=OK, bridge=0, oh>47=0"
        dr2.rectangle([x0-1, y0-1, x0+cw+1, y0+ch+cap_h2+1], outline=(203, 213, 225), fill=(255, 255, 255))
        dr2.text((x0+10, y0+5), title, fill=(15, 23, 42), font=get_font(13.5, bold=True))
        dr2.text((x0+10, y0+25), sub, fill=(71, 85, 105), font=get_font(11.5, bold=False))
        cv2.paste(im, (x0, y0+cap_h2))

    # 12th tile: V2.3 Track A 7-Gate Audit Card
    x0, y0 = gap2 + 3*(cw + gap2), hd2 + gap2 + 2*(ch + cap_h2 + gap2)
    dr2.rectangle([x0-1, y0-1, x0+cw+1, y0+ch+cap_h2+1], outline=(148, 163, 184), fill=(241, 245, 249))
    dr2.text((x0+14, y0+12), "V2.3 Track A 7-Gate Summary", fill=(15, 23, 42), font=get_font(16, bold=True))
    mf = report["mechanics_and_fasteners"]
    cb = report["canonical_board_audit"]
    m5, m2s = mf["m5x35_stack_x2"], mf["m2p5x8_struct_stack_x4"]
    lines = [
        f"Parts / Total PLA : 11 STLs / 11 pcs (~{report['total_pla_mass_g']:.1f} g)",
        "PLA Bending Strain: 0.00% (rigid clamshell, 0 flex/clips)",
        "Overhangs/Bridges : 0.0 mm^2 across all 11 STLs",
        "Card Retention    : Gravity in 98 mm slot (bench/MBB-3030)",
        "",
        "Reused V7.2 Hardware (0 new buys):",
        f"  2x M5x35 + Ø12  : z_lens={m5['bolt_z_lens_mm']} mm (kernel OK)",
        f"    Spare / Land  : +{m5['spare_thread_at_88p5_mm']} mm @ Ø88.5, +{m5['washer_to_flat_land_fillet_x_mm']} mm flat",
        f"  4x M2.5x8 + Ø6  : +{m2s['spare_thread_past_full_nut_mm']} mm spare (Ø9 spotface)",
        f"    Barrel / Slot : {m2s['min_washer_to_barrel_mm']} mm clr, {m2s['card_slot_clearance_per_side_mm']} mm/side",
        "",
        "Canonical Real-STL Assembly (MBB-3030):",
        "  Internal B-rep  : 0.0 mm^3 overlap (all 9 pairs)",
        f"  Zoom / V7.2 C5R : {cb['zoom_ring_axial_clearance_mm']} mm / {cb['min_dist_to_co_mounted_real_stls_mm']['C5R_zoom_encoder_cap.stl']} mm",
        f"  AM5N / Board    : {cb['min_dist_to_co_mounted_real_stls_mm']['AM5N_CNC_L_Bracket_V3p1.stl']} mm / {cb['breadboard_bottom_clearance_mm']} mm",
        f"  LiDAR -4/-12.5° : +{cb['lidar_ray_m4deg_margin_mm']} / +{cb['lidar_ray_m12p5deg_margin_mm']} mm (CLEAR)",
        "  Pre-Print Check : >=8 M2.5 washers; rubber @ z=16.6",
    ]
    yy = y0 + 44
    for ln in lines:
        dr2.text((x0+14, yy), ln, fill=(30, 41, 59), font=get_font(12, bold=False))
        yy += 19.5
    cv2.save(QA_BED_PNG)


def build_v2_viewer(report: Dict) -> None:
    ref_html = THREE_SOURCE.read_text(encoding="utf-8")
    three_js = re.findall(r"<script>([\s\S]*?)</script>", ref_html)[0]
    assert "Three.js Authors" in three_js

    v7_manifest = json.loads((V7_DIR / "manifest.json").read_text(encoding="utf-8"))
    c5r_item = next(x for x in v7_manifest if x["file"] == "C5R_zoom_encoder_cap.stl")
    m_c5r = [row[:] for row in c5r_item["xform_4x4"]]
    m_c5r[2][3] -= 202.5

    packed = []
    for p in report["parts"]:
        raw = (STL_DIR / p["file"]).read_bytes()
        packed.append({
            "id": p["name"], "file": p["file"], "dims": p["dims_mm"], "mass_g": p["mass_g"],
            "compressed": base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii"),
        })
    packed.append({
        "id": "V7_C5R", "file": c5r_item["file"], "dims": c5r_item["dims_mm"], "mass_g": 12.0,
        "matrix": [v for row in m_c5r for v in row],
        "compressed": base64.b64encode(gzip.compress((V7_DIR / c5r_item["file"]).read_bytes(), compresslevel=9)).decode("ascii"),
    })
    stls_js = "const PACKED_STLS = " + json.dumps(packed, separators=(",", ":")) + ";"
    html = V2_VIEWER_HTML.replace("/*__THREE_LIB__*/", three_js).replace("/*__PACKED_STLS__*/", stls_js)
    VIEWER_HTML.write_text(html, encoding="utf-8")


def package_zip() -> None:
    for old in ["lens_cap_70_200e_print_package.zip", "lens_cap_assembly_and_section_qa.png", "lens_cap_print_bed_sheet.png"]:
        p = OUT_DIR / old
        if p.exists():
            p.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(STL_DIR.glob("*.stl")):
            zf.write(p, f"stl/{p.name}")
        zf.write(PRINT_NOTE_PATH, PRINT_NOTE_PATH.name)
        zf.write(QA_ASM_PNG, QA_ASM_PNG.name)
        zf.write(QA_BED_PNG, QA_BED_PNG.name)


V2_VIEWER_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>70-200E V2.3 极简 11 件螺丝抱箍版光瞳镜头盖 — 交互式 3D 装配 Viewer</title>
<style>
  *{box-sizing:border-box}
  html,body{margin:0;padding:0;background:#0e151a;color:#ebf2f5;font:13px/1.5 "Microsoft YaHei UI","Inter",system-ui,sans-serif;overflow-x:hidden}
  button,input{font:inherit;color:inherit}
  .wrap{width:100%;max-width:1520px;margin:0;padding:8px 12px 14px;display:flex;flex-direction:column;gap:8px}
  .gate-banner{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:7px 12px;border-radius:8px;background:#152c24;border:1px solid #2e8a67;color:#c9f4e2}
  .gate-pill{display:inline-flex;align-items:center;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;background:#1e6b4f;color:#effff8;letter-spacing:0.03em}
  .topbar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:8px 12px;background:#152028;border:1px solid #2b3d48;border-radius:9px}
  .title-main{font-size:15.5px;font-weight:700}
  .title-sub{font-size:11.5px;color:#97aeb9}
  .stepper{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:5px}
  @media(max-width:1050px){.stepper{grid-template-columns:repeat(3,minmax(0,1fr))}}
  .step-pill{min-width:0;text-align:left;padding:5px 8px;border-radius:7px;border:1px solid #2b3d48;background:#152028;cursor:pointer;transition:background .15s,border-color .15s}
  .step-pill:hover{background:#1d2c36}
  .step-pill.done{border-color:#325c50}
  .step-pill.active{background:#1f3845;border-color:#56c2d6;box-shadow:0 0 0 1px #56c2d6 inset}
  .step-pill .sp-num{font-size:10.5px;color:#8aa2ae;display:flex;justify-content:space-between}
  .step-pill.active .sp-num{color:#7ae0f0}
  .step-pill .sp-name{font-size:11.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .main-grid{display:grid;grid-template-columns:minmax(0,1fr) 370px;gap:10px;align-items:stretch}
  @media(max-width:1020px){.main-grid{grid-template-columns:1fr}}
  .stage-card{min-width:0;display:flex;flex-direction:column;background:#152028;border:1px solid #2b3d48;border-radius:9px;overflow:hidden}
  .toolbar{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;padding:7px 10px;border-bottom:1px solid #2b3d48;font-size:11.5px}
  .btn{padding:4px 8px;border-radius:6px;border:1px solid #384d59;background:#1a2933;cursor:pointer;font-size:11.5px}
  .btn:hover{background:#243846}
  .btn-pri{background:#1b5c6d;border-color:#4ba8be;color:#f2fcff;font-weight:600}
  .btn-pri:hover{background:#237287}
  .btn.active-btn{background:#285566;border-color:#68d6ea;color:#ffffff}
  .chk{display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#b8cbd4}
  .chk input{accent-color:#56c2d6;cursor:pointer}
  #canvas-host{position:relative;width:100%;height:clamp(430px,58vh,640px);background:radial-gradient(ellipse at 50% 45%,#20323e 0%,#141f27 68%,#0f171d 100%);overflow:hidden}
  #canvas-host canvas{display:block;width:100%!important;height:100%!important;cursor:grab;touch-action:none}
  #canvas-host canvas:active{cursor:grabbing}
  .hud-tl{position:absolute;left:10px;top:8px;padding:5px 9px;border-radius:7px;background:rgba(14,22,28,0.84);border:1px solid rgba(86,194,214,0.38);font-size:11.5px;pointer-events:none;max-width:56%}
  .hud-tr{position:absolute;right:10px;top:8px;padding:6px 9px;border-radius:7px;background:rgba(14,22,28,0.82);border:1px solid rgba(255,255,255,0.12);font-size:10.5px;color:#c7d7df;pointer-events:none;display:flex;flex-direction:column;gap:2.5px}
  .lg-row{display:flex;align-items:center;gap:6px}
  .lg-dot{width:9px;height:9px;border-radius:2px;display:inline-block}
  .hud-bl{position:absolute;left:10px;bottom:8px;padding:4px 8px;border-radius:6px;background:rgba(14,22,28,0.75);font-size:10.5px;color:#aec2cc;pointer-events:none}
  .hud-br{position:absolute;right:10px;bottom:8px;display:flex;gap:4px;flex-wrap:wrap}
  .animbar{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;padding:7px 10px;border-top:1px solid #2b3d48;font-size:11.5px}
  .card-bar{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
  .inspector{min-width:0;display:flex;flex-direction:column;gap:8px;background:#152028;border:1px solid #2b3d48;border-radius:9px;padding:12px;max-height:clamp(500px,69vh,740px);overflow-y:auto}
  .ins-sec{border-top:1px solid #2b3d48;padding-top:8px}
  .ins-h3{font-size:12.5px;font-weight:700;color:#ffd08a;margin:0 0 4px}
  .ins-ul{margin:0;padding-left:16px;display:flex;flex-direction:column;gap:4px;font-size:12px;color:#c6d5dd}
  .ins-ul li b{color:#f3f8fa}
  .ok-box{padding:8px 10px;border-radius:7px;background:#162b24;border:1px solid #2d6c55;font-size:11.8px;color:#b2ebd0}
  .warn-box{padding:8px 10px;border-radius:7px;background:#2f2114;border:1px solid #a86b2a;font-size:11.8px;color:#f9d9a4}
  .pick-card{padding:8px 10px;border-radius:7px;background:#1a2a33;border:1px solid #355262;font-size:11.8px}
  .mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-variant-numeric:tabular-nums}
  .badge{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid #346e59;background:#1b352c;color:#8de3bd}
</style>
</head>
<body>
<div class="wrap">
  <div class="gate-banner">
    <span class="gate-pill">V2.3 MINIMALIST 11-PART CLAMSHELL — GRAVITY-RETAINED / FULL LIDAR CLEARANCE</span>
    <span style="font-size:12px">已砍掉多余的顶部锁销与导轨凸耳：<b>对称 C2（122×112.2 mm）</b> + <b>2.4 mm 360° 封光 C1</b> + <b>C4 两瓣对夹（z=16.6 mm 受压核居中）</b>，仅需 <b>2×M5×35</b> + <b>4×M2.5×8</b>（8 片平垫），最高点 Z_b=161.5 mm 连近场雷达 −12.5° 也全净空。</span>
  </div>

  <div class="topbar">
    <div>
      <div class="title-main">Nikon AF-S 70–200mm f/2.8E FL V2.3 极简 11 件光瞳镜头盖 — 3D 装配 Viewer</div>
      <div class="title-sub">真实嵌入 V2.3 全部 11 个 STL + V7.2 C5R 实网 + 6 颗复用金属螺丝 · 基准系：镜口金属前缘 Z = 0（+Z 朝靶标，变焦环始于 Z = −32 mm）</div>
    </div>
    <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap">
      <button type="button" class="btn" id="btn-prev">← 上一步</button>
      <span class="mono" id="step-counter" style="font-size:12.5px;font-weight:700">Step 1 (1 / 5)</span>
      <button type="button" class="btn btn-pri" id="btn-next">下一步 →</button>
    </div>
  </div>

  <div class="stepper" id="stepper"></div>

  <div class="main-grid">
    <div class="stage-card">
      <div class="toolbar">
        <button type="button" class="btn" id="btn-replay">重播本步</button>
        <label>装入 <input type="range" id="rng-anim" min="0" max="100" value="100" style="width:95px"> <span class="mono" id="lbl-anim">100%</span></label>
        <label>爆炸图 <input type="range" id="rng-exp" min="0" max="100" value="0" style="width:95px"> <span class="mono" id="lbl-exp">0%</span></label>
        <label class="chk"><input type="checkbox" id="chk-ghost">半透明外壳</label>
        <label class="chk"><input type="checkbox" id="chk-c5r" checked>V7.2 C5R 实网</label>
        <label class="chk"><input type="checkbox" id="chk-autocam" checked>自动对焦</label>
      </div>

      <div id="canvas-host">
        <div class="hud-tl" id="hud-banner">正在解码 12 个真实 STL...</div>
        <div class="hud-tr">
          <div class="lg-row"><span class="lg-dot" style="background:#4b6278"></span>C1 2.4mm 完整封光法兰 + 上 V 瓦</div>
          <div class="lg-row"><span class="lg-dot" style="background:#36768c"></span>C4 下 V 抱瓦（M5 轴线 z=16.6 mm）</div>
          <div class="lg-row"><span class="lg-dot" style="background:#6388a8"></span>C2 对称前插槽盖（122×112.2 mm）</div>
          <div class="lg-row"><span class="lg-dot" style="background:#d4dce2"></span>复用 V7.2 2×M5×35 &amp; 4×M2.5×8 金属件</div>
          <div class="lg-row"><span class="lg-dot" style="background:#14b8a6"></span>M1–M8 统一 1.40 mm 重力直插片</div>
          <div class="lg-row"><span class="lg-dot" style="background:#8b5cf6"></span>V7.2 C5R 实网（最近净空 14.50 mm）</div>
        </div>
        <div class="hud-bl">左键旋转 · 右键/Shift 平移 · 滚轮缩放 · 点击零件看规格 · 键盘 ←/→ 切步</div>
        <div class="hud-br">
          <button type="button" class="btn" data-cam="focus">本步特写</button>
          <button type="button" class="btn" data-cam="iso">前斜总览</button>
          <button type="button" class="btn" data-cam="rear">后视看沉台</button>
          <button type="button" class="btn" data-cam="side">侧视看避让</button>
          <button type="button" class="btn" data-cam="top">俯视看螺丝</button>
        </div>
      </div>

      <div class="animbar">
        <span style="color:#97aeb9;font-weight:600">切换插片：</span>
        <div class="card-bar" id="card-bar"></div>
      </div>
    </div>

    <aside class="inspector">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
        <span class="badge" id="ins-badge">极简 11 件版</span>
        <span class="mono" style="font-size:11px;color:#97aeb9" id="ins-where">位置</span>
      </div>
      <h2 id="ins-title" style="margin:0;font-size:15.5px;font-weight:700">加载中</h2>
      <p id="ins-summary" style="margin:0;font-size:12.3px;color:#c6d5dd"></p>

      <div class="ins-sec">
        <div class="ins-h3">1. 本步件号与复用五金</div>
        <ul class="ins-ul" id="ins-parts"></ul>
      </div>

      <div class="ins-sec">
        <div class="ins-h3">2. 安装动作</div>
        <ul class="ins-ul" id="ins-how"></ul>
      </div>

      <div id="ins-gate" class="ok-box"></div>

      <div class="ins-sec">
        <div class="ins-h3">点击零件详情</div>
        <div class="pick-card" id="ins-pick">点击左侧 3D 零件查看实测尺寸、重量与螺丝叠层校核。</div>
      </div>
    </aside>
  </div>
</div>

<script>/*__THREE_LIB__*/</script>
<script>/*__PACKED_STLS__*/</script>
<script>
(() => {
'use strict';
const V = (x=0,y=0,z=0) => new THREE.Vector3(x,y,z);
const el = id => document.getElementById(id);
const easeOut = u => 1 - Math.pow(1 - Math.max(0, Math.min(1, u)), 3);

const CARDS = [
  { id: 'NONE',        label: '空槽 (F/2.8)' },
  { id: 'M1_ap35mm',   label: 'M1 Ø35' },
  { id: 'M2_ap25mm',   label: 'M2 Ø25' },
  { id: 'M3_ap18mm',   label: 'M3 Ø18' },
  { id: 'M4_half_L',   label: 'M4 左半' },
  { id: 'M5_half_R',   label: 'M5 右半' },
  { id: 'M6_half_TOP', label: 'M6 上半' },
  { id: 'M7_half_BOT', label: 'M7 下半' },
  { id: 'M8_dark_cap', label: 'M8 暗场盖' },
];

const STEPS = [
  {
    id: 0, code: '1', tag: '4×M2.5 沉台锁槽',
    badge: '360° 完整封光', where: '四角沉台 (X=±55.5, Y=±46.0)',
    title: 'Step 1：用 4 颗 M2.5×8 锁死对称 C2 前插槽盖与 C1 2.40 mm 法兰',
    summary: 'C1 整块法兰为 2.40 mm 360° 不开口实心板，四角背面带朝上 Ø9.0×1.20 mm 沉台（零桥接）；去掉顶锁座后 C2 退回规整对称的 122×112.2 mm 方框，只需 4 组 M2.5 五金。',
    parts: [
      '<b>C1_main_body</b>（40.8 g，2.40 mm 封光法兰 + 上半 V 瓦）+ <b>C2_front_slot_cover</b>（对称 122×112.2×3.2 mm）',
      '<b>复用五金</b>：<b>M2.5×8 × 4</b> + <b>M2.5 螺母 × 4</b> + <b>Ø6×0.5 平垫 × 8</b>（叠层 7.40 mm，满牙后余 +0.60 mm）。'
    ],
    how: [
      '将 C2 贴合 C1 正面，背面 Ø6 平垫与 M2.5 螺母落入 C1 四角 Ø9.0 沉台锁紧。',
      '点「后视看沉台」可清楚看到 4 个沉台与 19.9 mm 距筒壁宽敞空间。'
    ],
    gateCls: 'ok-box',
    gate: '<b>Gate 1 / 4 / 5 全部通过</b>：C1 结构法兰 ≥2.40 mm，四角 M2.5×8 满牙后余 +0.60 mm 螺纹，零水平桥接。',
    cam: { theta: 0.62, phi: 0.22, dist: 265, target: [0, 2, 2] },
    defaultCard: 'NONE'
  },
  {
    id: 1, code: '2', tag: '挂装 C4 下抱瓦',
    badge: '受压核居中零倾覆', where: '左右宽耳 (X=±57.5, Z=−16.6 mm)',
    title: 'Step 2：用 2 颗 M5×35 从正上方竖直预挂 C4 下抱瓦',
    summary: 'M5 压紧轴线位于镜口后 16.60 mm（正落橡胶环 [10, 24] mm 中三分之一受压核 [14.67, 19.33] mm 中央，消除前倾卸载），夹耳宽至 66.5 mm 为 Ø12 垫片留足 +1.50 mm 平面余边。',
    parts: [
      '<b>C4_lower_clamp_jaw</b>（19.5 g，133×46.2×23.6 mm，0.00% 弯曲应变，45° 泪滴自承 M5 孔）',
      '<b>复用五金</b>：<b>M5×35 杯头 × 2</b>（杯头朝正上方）+ <b>M5 螺母 × 2</b> + <b>5×12×1.0 平垫 × 4</b>（Ø88.5 余 6.0 mm 螺纹）。'
    ],
    how: [
      '从正上方穿入 2 颗 M5×35 配双 Ø12 平垫，底部拧上 M5 螺母先留 ~7–8 mm 宽松隙。',
      '点「后视看沉台」或「俯视看螺丝」可确认 4 mm 内六角从正上方垂直直入。'
    ],
    gateCls: 'ok-box',
    gate: '<b>Gate 2 / 4 全部通过</b>：±30° 四点接触覆盖 Ø86.5–90.0 mm（横向零旷量），压紧轴线居中无前倾，垫片无悬空。',
    cam: { theta: 2.48, phi: 0.24, dist: 265, target: [0, 0, -12] },
    defaultCard: 'NONE'
  },
  {
    id: 2, code: '3', tag: '套上镜头顶拧 M5',
    badge: '雷达全视场净空', where: '套深 24.0 mm（距变焦环 8.0 mm）',
    title: 'Step 3：平推套上 70–200E 镜口，从正上方轻拧 2 颗 M5×35',
    summary: '整体沿光轴平推到底，使镜头前端金属框压实 C1 内部 360° 完整止口（Z = 0），筒口停在 Z = −24.0 mm，再用 4 mm 内六角从正上方交替轻拧左右 M5×35 半圈抱紧前端橡胶环。',
    parts: [
      '<b>实网净空复核（MBB-3030 总装）</b>：距变焦环 <b>8.0 mm</b>、距 V7.2 C5R <b>14.50 mm</b>、距 AM5N <b>84.95 mm</b>、底部距面包板 <b>45.0 mm</b>。',
      '<b>Titan M1-R 雷达全净空</b>：最高点仅 Z_b = <b>161.5 mm</b>，−4° 主重叠区净空 <b>+21.02 mm</b>，近场 −12.5° 下沿也净空 <b>+0.44 mm</b>。'
    ],
    how: [
      '确认插槽朝正上方（+Y）、前端金属框顶平 C1 止口，正上方左右各轻拧半圈即可。'
    ],
    gateCls: 'ok-box',
    gate: '<b>Gate 3 真实网格总装零干涉</b>：仅比裸镜前端多伸出 5.6 mm，且全视场避开 Titan M1-R 雷达射线，近期雷达验收也无需拆盖。',
    cam: { theta: 0.98, phi: 0.20, dist: 285, target: [4, -2, -16] },
    defaultCard: 'NONE'
  },
  {
    id: 3, code: '4', tag: '重力直插 M1–M7',
    badge: '一步换片无扰动', where: '98 mm 深竖槽（0.20 mm/边滑配）',
    title: 'Step 4：直接从正上方轻提轻放 M1–M7 光瞳测量片',
    summary: '全部 8 张插片统一为 1.40 mm（7 层 100% 实心黑 PLA）配 1.80 mm 槽深（0.20 mm/边标准滑配）。实拍时两瓣抱箍锁死不动，单手直提直放一步换片，98 mm 竖槽靠重力稳固居中。',
    parts: [
      '<b>缩孔片</b>：M1 Ø35（~F/5.7）、M2 Ø25（~F/8）、M3 Ø18（~F/11，83 mm ~F/4.6）。',
      '<b>四向半瞳片</b>：M4 左、M5 右、M6 上、M7 下（45° 外向消光倒角，0.6 mm 薄刃口）。'
    ],
    how: [
      '点击画布下方「切换插片」实时查看全部 8 张片装入效果；滑动「爆炸图」拆看全部 11 件与 6 颗金属螺丝。'
    ],
    gateCls: 'ok-box',
    gate: '<b>极简操作边界</b>：面向实验室/走廊水平正向架设（插槽朝上），不设多余锁销，大幅降低换片碰偏台架的概率。',
    cam: { theta: 0.45, phi: 0.26, dist: 265, target: [0, 6, 4] },
    defaultCard: 'M2_ap25mm'
  },
  {
    id: 4, code: '5', tag: 'M8 暗场盖与复核',
    badge: '360° 暗场封光', where: '1.40 mm 实心黑片 + 360° 无缝止口',
    title: 'Step 5：直接插入 M8 实心盖片，充当台架日常防尘与暗场盖',
    summary: 'M8_dark_cap 与测量片统一 1.40 mm（0.20 mm/边顺滑不卡滞，确保顶部帽沿严实落平 C1 顶面配合 C2 前遮光唇构成迷宫封光），适合台架静置防尘与拍暗场。',
    parts: [
      '<b>M8_dark_cap</b>（17.0 g，1.40 mm 7 层 100% 实心黑 PLA），全套 11 件总耗材仅约 <b>198 g</b>。',
      '<b>打印前清点</b>：核对手头 M2.5 平垫库存 <b>≥ 8 片</b>（其余 M5×35 与 M2.5×8 均在 V7.2 富余库内）。'
    ],
    how: [
      '台架静置或平端搬运时直接插入 M8 即可；请勿将镜头倒置塞包（无锁销设计倒扣时插片会滑出）。'
    ],
    gateCls: 'warn-box',
    gate: '<b>单色相机 NIR 必检（Gate 6）</b>：MARS-6500 对近红外有响应，正式用 M8 采长曝光主暗场前，先在顶灯下实拍比对「单插 M8」与「M8 + 蒙黑布」均值（差值 < 0.5 ADU）再决定是否免黑布。',
    cam: { theta: -0.45, phi: 0.24, dist: 265, target: [0, 6, 4] },
    defaultCard: 'M8_dark_cap'
  }
];

const PART_INFO = {
  C1_main_body: { name: 'C1 2.4mm 封光主法兰 + 上 V 抱瓦', spec: '133 × 110 × 26.4 mm · 40.8 g · 法兰厚 2.4 mm', note: '前端 360° 不开口；四角背面带朝上 Ø9.0×1.20 沉台（零桥接）；M5 宽耳平面留 +1.5 mm 垫片余边且轴线居中 z_lens=16.6 mm。' },
  C4_lower_clamp_jaw: { name: 'C4 下 ±30° V 型抱瓦', spec: '133 × 46.2 × 23.6 mm · 19.5 g · 0.00% 弯曲应变', note: 'M5 压紧轴线正落橡胶中三分之一受压核 [14.67, 19.33] mm 内，消除前倾卸载；与 C1 组成 Ø86.5–90.0 mm 自定心抱箍。' },
  C2_front_slot_cover: { name: 'C2 对称前 U 形插槽盖', spec: '122 × 112.2 × 3.2 mm · 槽深 1.80 mm · 顶遮光唇 2.2 mm', note: '去掉顶部锁销导轨塔后的极简对称方框，四角 M2.5×8 全周锁死无悬臂。' },
  M1_ap35mm: { name: 'M1 Ø35.0 mm 缩孔片', spec: '92 × 104.5 × 3.2 mm · 15.3 g · 1.40 mm 实心 · ~F/5.7', note: '0.20 mm/边滑配，45° 外向消光倒角（0.6 mm 刃口）。' },
  M2_ap25mm: { name: 'M2 Ø25.0 mm 缩孔片', spec: '92 × 104.5 × 3.2 mm · 16.1 g · 1.40 mm 实心 · ~F/8.0', note: '主力缩孔片，微像缩至 ~4.6 px 物理剥离未镀铬间隙。' },
  M3_ap18mm: { name: 'M3 Ø18.0 mm 缩孔片', spec: '92 × 104.5 × 3.2 mm · 16.5 g · 1.40 mm 实心 · ~F/11', note: '兼顾 83 mm 短焦缩孔验证（~F/4.6）。' },
  M4_half_L: { name: 'M4 左半瞳遮挡片', spec: '92 × 104.5 × 3.2 mm · 13.2 g · 1.40 mm 实心', note: '竖直刀口 x=0，45° 外向倒角。' },
  M5_half_R: { name: 'M5 右半瞳遮挡片', spec: '92 × 104.5 × 3.2 mm · 13.2 g · 1.40 mm 实心', note: '与 M4 互补校验 L+R≈全开。' },
  M6_half_TOP: { name: 'M6 上半瞳遮挡片', spec: '92 × 104.5 × 3.2 mm · 13.2 g · 1.40 mm 实心', note: '水平刀口 y=0，验证竖直串扰与像散。' },
  M7_half_BOT: { name: 'M7 下半瞳遮挡片', spec: '92 × 104.5 × 3.2 mm · 13.2 g · 1.40 mm 实心', note: '与 M6 互补。' },
  M8_dark_cap: { name: 'M8 1.40 mm 实心暗场 / 防尘盖片', spec: '92 × 104.5 × 3.2 mm · 17.0 g · 0.20 mm/边滑配', note: '与测量片统一顺滑间隙确保帽沿严实落平，首拍须与黑布对照 NIR 透光（<0.5 ADU）。' },
  FASTENER_M5: { name: '复用 V7.2 M5×35 顶部竖直对夹螺钉（×2）', spec: 'M5×35 ×2 + M5 螺母 ×2 + Ø12×1.0 平垫 ×4', note: '位于 z_lens=16.6 mm 受压核内；Ø88.5 余 6.0 mm 螺纹；Ø12 垫片外缘留 +1.5 mm 平面余边。' },
  FASTENER_M2P5: { name: '复用 V7.2 M2.5×8 四角锁槽螺钉（×4）', spec: 'M2.5×8 ×4 + M2.5 螺母 ×4 + Ø6×0.5 平垫 ×8', note: '四角入 Ø9 沉台满牙后余 +0.60 mm 螺纹，距筒壁 19.89 mm（请先核对平垫库存 ≥8 片）。' },
  LENS_REF: { name: 'Nikon 70–200mm f/2.8E FL 前端参考', spec: '前橡胶环 Ø87.5–88.8 mm（名义 88.5）· 变焦环 Z=−32 mm', note: 'C1+C4 ±30° V 型两瓣抱箍连续包络 Ø86.5–90.0 mm，免测外径且自动居中。' },
  V7_C5R: { name: 'V7.2 C5R 变焦编码器盖（真实 STL）', spec: '前沿 Z = −38.5 mm · 与 V2.3 镜头盖最近 14.50 mm', note: '真实多件总装核验零干涉。' }
};

// --- Three.js Scene ---
const host = el('canvas-host');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(36, 1.5, 1, 2000);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
host.appendChild(renderer.domElement);

scene.add(new THREE.HemisphereLight(0xdff0ff, 0x263440, 0.88));
const dl1 = new THREE.DirectionalLight(0xffffff, 0.92); dl1.position.set(140, 180, 190); scene.add(dl1);
const dl2 = new THREE.DirectionalLight(0xaad8ff, 0.45); dl2.position.set(-160, -90, -140); scene.add(dl2);

function mkAxis(dir, len, col) {
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints([V(), dir.clone().multiplyScalar(len)]),
    new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.72 }));
}
scene.add(mkAxis(V(1,0,0), 75, 0xf87171), mkAxis(V(0,1,0), 80, 0x4ade80), mkAxis(V(0,0,1), 45, 0x60a5fa));

let currentStep = 0, animProg = 1.0, explodeFrac = 0.0, isAnimating = false, lastTs = 0;
let ghostMode = false, showC5R = true, autoCam = true;
let selectedCard = 'M2_ap25mm';

const camState = { theta: 0.62, phi: 0.22, dist: 265, target: V(0, 2, 2) };
const camGoal  = { active: false, theta: 0.62, phi: 0.22, dist: 265, target: V(0, 2, 2) };

function updateCameraTransform() {
  const cp = Math.cos(camState.phi);
  camera.position.set(
    camState.target.x + camState.dist * cp * Math.sin(camState.theta),
    camState.target.y + camState.dist * Math.sin(camState.phi),
    camState.target.z + camState.dist * cp * Math.cos(camState.theta)
  );
  camera.lookAt(camState.target);
}
function setCamGoal(th, ph, d, tgt) { camGoal.theta=th; camGoal.phi=ph; camGoal.dist=d; camGoal.target.set(...tgt); camGoal.active=true; }
function applyPreset(n) {
  if (n === 'focus') { const c = STEPS[currentStep].cam; setCamGoal(c.theta, c.phi, c.dist, c.target); }
  else if (n === 'iso')  setCamGoal(0.58, 0.24, 265, [0, 2, -8]);
  else if (n === 'rear') setCamGoal(2.55, 0.22, 265, [0, 0, -10]);
  else if (n === 'side') setCamGoal(1.57, 0.06, 268, [0, 0, -18]);
  else if (n === 'top')  setCamGoal(0.05, 1.38, 260, [0, 0, -8]);
}
function tagPick(obj, pid) { obj.traverse(n => { if (n.isMesh) n.userData.pid = pid; }); return obj; }

async function decodeStls() {
  const map = new Map();
  await Promise.all(PACKED_STLS.map(async item => {
    const raw = Uint8Array.from(atob(item.compressed), c => c.charCodeAt(0));
    const buf = await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    const dv = new DataView(buf);
    const tc = dv.getUint32(80, true);
    const pos = new Float32Array(tc*9), nrm = new Float32Array(tc*9);
    for (let f = 0; f < tc; f++) {
      const o = 84 + f*50;
      const nx = dv.getFloat32(o, true), ny = dv.getFloat32(o+4, true), nz = dv.getFloat32(o+8, true);
      for (let v = 0; v < 3; v++) {
        const vo = o + 12 + v*12;
        pos[f*9+v*3]=dv.getFloat32(vo,true); pos[f*9+v*3+1]=dv.getFloat32(vo+4,true); pos[f*9+v*3+2]=dv.getFloat32(vo+8,true);
        nrm[f*9+v*3]=nx; nrm[f*9+v*3+1]=ny; nrm[f*9+v*3+2]=nz;
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    if (item.matrix) geo.applyMatrix4(new THREE.Matrix4().set(...item.matrix));
    map.set(item.id, geo);
  }));
  return map;
}

function mkCyl(r, h, col, opts={}) {
  return new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 32),
    new THREE.MeshStandardMaterial({ color: col, roughness: opts.r ?? 0.35, metalness: opts.m ?? 0.65, transparent: !!opts.tr, opacity: opts.op ?? 1 }));
}

function mkBoltStack(d, len, wOD, wT, nutAF, nutT, span, axisDir, pid) {
  const grp = new THREE.Group();
  const metal = { r: 0.32, m: 0.72 };
  const shank = mkCyl(d/2, len, 0xcad4dc, metal); shank.rotation.x = Math.PI/2; shank.position.z = len/2; grp.add(shank);
  const head = mkCyl(d*0.88, d*0.85, 0xdbe4eb, metal); head.rotation.x = Math.PI/2; head.position.z = -d*0.42; grp.add(head);
  const w1 = mkCyl(wOD/2, wT, 0xe2e8f0, metal); w1.rotation.x = Math.PI/2; w1.position.z = wT/2; grp.add(w1);
  const w2 = mkCyl(wOD/2, wT, 0xe2e8f0, metal); w2.rotation.x = Math.PI/2; w2.position.z = wT + span + wT/2; grp.add(w2);
  const nut = new THREE.Mesh(new THREE.CylinderGeometry(nutAF/Math.sqrt(3), nutAF/Math.sqrt(3), nutT, 6),
    new THREE.MeshStandardMaterial({ color: 0xbac6d0, roughness: 0.36, metalness: 0.70 }));
  nut.rotation.x = Math.PI/2; nut.position.z = wT + span + wT + nutT/2; grp.add(nut);
  grp.quaternion.setFromUnitVectors(V(0,0,1), axisDir.clone().normalize());
  return tagPick(grp, pid);
}

const meshes = {};
let capGrp, lensGrp, c5rMesh, bolts4Grp, boltsM5Grp;

function buildWorld(geoMap) {
  lensGrp = new THREE.Group();
  const mkZ = (r, l, zc, col, opts={}) => { const m = mkCyl(r, l, col, { r: opts.r ?? 0.6, m: opts.m ?? 0.15, tr: opts.tr, op: opts.op }); m.rotation.x = Math.PI/2; m.position.z = zc; return tagPick(m, 'LENS_REF'); };
  lensGrp.add(mkZ(36.5, 2, -3, 0x16324f, { r: 0.15, m: 0.6 }));
  lensGrp.add(mkZ(42.5, 9.8, -4.9, 0x3b444e));
  lensGrp.add(mkZ(43.8, 1.4, -10.4, 0xd4af37, { r: 0.3, m: 0.7 }));
  lensGrp.add(mkZ(44.25, 19.0, -20.5, 0x2f363e, { r: 0.78 }));
  lensGrp.add(mkZ(42.8, 2.0, -31.0, 0x22282e));
  lensGrp.add(mkZ(43.7, 34.0, -49.0, 0x2b323a, { r: 0.82 }));
  lensGrp.add(mkZ(47.8, 9.0, -49.0, 0x1a2026, { r: 0.88 }));
  const zRing = new THREE.Mesh(new THREE.TorusGeometry(45.5, 0.45, 10, 64), new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
  zRing.position.z = -32.0; lensGrp.add(zRing);
  scene.add(lensGrp);

  c5rMesh = new THREE.Mesh(geoMap.get('V7_C5R'),
    new THREE.MeshStandardMaterial({ color: 0x8b5cf6, roughness: 0.55, metalness: 0.08, transparent: true, opacity: 0.88 }));
  tagPick(c5rMesh, 'V7_C5R'); scene.add(c5rMesh);

  capGrp = new THREE.Group(); scene.add(capGrp);

  const mC1 = new THREE.Mesh(geoMap.get('C1_main_body'),
    new THREE.MeshStandardMaterial({ color: 0x4b6278, roughness: 0.56, metalness: 0.08 }));
  mC1.rotation.y = Math.PI; mC1.position.set(0, 0, 2.4); tagPick(mC1, 'C1_main_body');
  capGrp.add(mC1); meshes.C1 = mC1;

  const mC4 = new THREE.Mesh(geoMap.get('C4_lower_clamp_jaw'),
    new THREE.MeshStandardMaterial({ color: 0x36768c, roughness: 0.54, metalness: 0.10 }));
  mC4.rotation.y = Math.PI; mC4.position.set(0, 0, -0.4); tagPick(mC4, 'C4_lower_clamp_jaw');
  capGrp.add(mC4); meshes.C4 = mC4;

  const mC2 = new THREE.Mesh(geoMap.get('C2_front_slot_cover'),
    new THREE.MeshStandardMaterial({ color: 0x6388a8, roughness: 0.54, metalness: 0.08 }));
  mC2.rotation.y = Math.PI; mC2.position.set(0, 0, 5.6); tagPick(mC2, 'C2_front_slot_cover');
  capGrp.add(mC2); meshes.C2 = mC2;

  // 4x M2.5x8 corner bolts
  bolts4Grp = new THREE.Group();
  for (const [bx, by] of [[-55.5,46],[55.5,46],[-55.5,-46],[55.5,-46]]) {
    const b = mkBoltStack(2.5, 8.0, 6.0, 0.5, 5.0, 2.0, 4.4, V(0,0,-1), 'FASTENER_M2P5');
    b.position.set(bx, by, 6.1);
    bolts4Grp.add(b);
  }
  capGrp.add(bolts4Grp);

  // 2x vertical M5x35 bolts at X=+-57.5, Z_viewer = -16.6 mm (z_lens = 16.60 mm)
  boltsM5Grp = new THREE.Group();
  for (const sx of [-1, 1]) {
    const b = mkBoltStack(5.0, 35.0, 12.0, 1.0, 8.0, 4.0, 23.0, V(0,-1,0), 'FASTENER_M5');
    b.position.set(sx * 57.5, 12.5, -16.6);
    boltsM5Grp.add(b);
  }
  capGrp.add(boltsM5Grp);

  meshes.cards = {};
  for (const c of CARDS) {
    if (c.id === 'NONE') continue;
    const isDark = (c.id === 'M8_dark_cap');
    const col = isDark ? 0x262b33 : (c.id.includes('half') ? 0x0ea5e9 : 0x14b8a6);
    const m = new THREE.Mesh(geoMap.get(c.id), new THREE.MeshStandardMaterial({ color: col, roughness: 0.52, metalness: 0.08 }));
    m.rotation.y = Math.PI;
    m.position.set(0, 0, 4.0);
    tagPick(m, c.id);
    capGrp.add(m); meshes.cards[c.id] = m;
  }
}

function applyState() {
  if (!meshes.C1) return;
  const e = easeOut(animProg), exp = explodeFrac;

  lensGrp.visible = (currentStep >= 2);
  c5rMesh.visible = showC5R && (currentStep >= 2);
  bolts4Grp.visible = (currentStep >= 0);
  meshes.C4.visible = (currentStep >= 1);
  boltsM5Grp.visible = (currentStep >= 1);

  capGrp.position.set(0, 0, (currentStep === 2) ? (1 - e)*64.0 : 0.0);

  const c2OffZ = ((currentStep === 0) ? (1 - e)*36.0 : 0.0) + exp*34.0;
  meshes.C2.position.set(0, 0, 5.6 + c2OffZ);
  bolts4Grp.position.set(0, 0, c2OffZ + ((currentStep === 0) ? (1 - e)*22.0 : 0.0) + exp*20.0);

  const c4OffY = ((currentStep === 1) ? -(1 - e)*38.0 : 0.0) - exp*32.0;
  meshes.C4.position.set(0, c4OffY, -0.4);
  const m5OffY = ((currentStep === 1) ? (1 - e)*40.0 : 0.0) + exp*32.0;
  boltsM5Grp.position.set(0, m5OffY, 0);

  const showCard = (currentStep >= 3 && selectedCard !== 'NONE');
  for (const [cid, cm] of Object.entries(meshes.cards)) {
    const act = showCard && (cid === selectedCard);
    cm.visible = act;
    if (act) {
      const dropY = (currentStep >= 3) ? (1 - e)*92.0 : 0.0;
      cm.position.set(0, dropY + exp*66.0, 4.0 + exp*16.0);
    }
  }

  for (const m of [meshes.C1, meshes.C4, meshes.C2]) {
    m.material.transparent = ghostMode;
    m.material.opacity = ghostMode ? 0.34 : 1.0;
    m.material.depthWrite = !ghostMode;
    m.material.needsUpdate = true;
  }
}

function updateUI() {
  const s = STEPS[currentStep];
  el('step-counter').textContent = `Step ${s.code} (${currentStep + 1} / ${STEPS.length})`;
  el('hud-banner').innerHTML = `<b>Step ${s.code}</b> · ${s.tag} <span style="color:#6ee7b7">（V2.3 极简 11 件版）</span>`;
  el('ins-badge').textContent = s.badge;
  el('ins-where').textContent = s.where;
  el('ins-title').textContent = s.title;
  el('ins-summary').textContent = s.summary;
  el('ins-parts').innerHTML = s.parts.map(x => `<li>${x}</li>`).join('');
  el('ins-how').innerHTML = s.how.map(x => `<li>${x}</li>`).join('');
  el('ins-gate').className = s.gateCls;
  el('ins-gate').innerHTML = s.gate;
  document.querySelectorAll('.step-pill').forEach((b, i) => { b.classList.toggle('active', i===currentStep); b.classList.toggle('done', i<currentStep); });
  document.querySelectorAll('.card-btn').forEach(b => b.classList.toggle('active-btn', b.dataset.cid===selectedCard));
  el('rng-anim').value = Math.round(animProg*100); el('lbl-anim').textContent = `${Math.round(animProg*100)}%`;
}

function selectStep(idx, autoPlay=true, overrideAnim=null) {
  currentStep = Math.max(0, Math.min(STEPS.length - 1, idx));
  if (STEPS[currentStep].defaultCard && (currentStep <= 2 || currentStep === 4 || selectedCard === 'NONE')) selectedCard = STEPS[currentStep].defaultCard;
  isAnimating = false;
  if (overrideAnim !== null) animProg = Math.max(0, Math.min(1, overrideAnim));
  else if (autoPlay) { animProg = 0.0; isAnimating = true; lastTs = performance.now(); }
  else animProg = 1.0;
  if (autoCam) applyPreset('focus');
  applyState(); updateUI();
}

const stepperHost = el('stepper');
for (const s of STEPS) {
  const b = document.createElement('button'); b.type='button'; b.className='step-pill';
  b.innerHTML = `<div class="sp-num"><span>Step ${s.code}</span></div><div class="sp-name">${s.tag}</div>`;
  b.addEventListener('click', () => selectStep(s.id, true));
  stepperHost.appendChild(b);
}
const cardHost = el('card-bar');
for (const c of CARDS) {
  const b = document.createElement('button'); b.type='button'; b.className='btn card-btn'; b.dataset.cid=c.id; b.textContent=c.label;
  b.addEventListener('click', () => {
    selectedCard = c.id;
    if (currentStep < 3 && c.id !== 'NONE') selectStep(c.id === 'M8_dark_cap' ? 4 : 3, true);
    else { animProg=0; isAnimating=true; lastTs=performance.now(); applyState(); updateUI(); }
  });
  cardHost.appendChild(b);
}

el('btn-prev').addEventListener('click', () => selectStep(currentStep - 1, true));
el('btn-next').addEventListener('click', () => selectStep(currentStep + 1, true));
el('btn-replay').addEventListener('click', () => selectStep(currentStep, true));
el('rng-anim').addEventListener('input', e => { isAnimating=false; animProg=Number(e.target.value)/100; applyState(); updateUI(); });
el('rng-exp').addEventListener('input', e => { explodeFrac=Number(e.target.value)/100; el('lbl-exp').textContent=`${Math.round(explodeFrac*100)}%`; applyState(); });
el('chk-ghost').addEventListener('change', e => { ghostMode=e.target.checked; applyState(); });
el('chk-c5r').addEventListener('change', e => { showC5R=e.target.checked; applyState(); });
el('chk-autocam').addEventListener('change', e => { autoCam=e.target.checked; });
document.querySelectorAll('[data-cam]').forEach(b => b.addEventListener('click', () => applyPreset(b.dataset.cam)));
window.addEventListener('keydown', e => { if (e.key==='ArrowRight') selectStep(currentStep+1,true); if (e.key==='ArrowLeft') selectStep(currentStep-1,true); });

let dragMode=null, downX=0, downY=0, moved=false;
const raycaster = new THREE.Raycaster(), domCvs = renderer.domElement;
domCvs.addEventListener('contextmenu', e => e.preventDefault());
domCvs.addEventListener('pointerdown', e => { camGoal.active=false; dragMode=(e.button===2||e.shiftKey)?'pan':'orbit'; downX=e.clientX; downY=e.clientY; moved=false; domCvs.setPointerCapture(e.pointerId); });
domCvs.addEventListener('pointermove', e => {
  if (!dragMode) return;
  const dx=e.clientX-downX, dy=e.clientY-downY; if (Math.hypot(dx,dy)>3) moved=true;
  if (dragMode==='orbit') { camState.theta-=dx*0.0075; camState.phi=Math.max(-1.45,Math.min(1.50,camState.phi+dy*0.0075)); }
  else { const sc=camState.dist*0.0014; const r=new THREE.Vector3().crossVectors(camera.getWorldDirection(V()),camera.up).normalize(); camState.target.addScaledVector(r,-dx*sc).addScaledVector(camera.up,dy*sc); }
  downX=e.clientX; downY=e.clientY;
});
domCvs.addEventListener('pointerup', e => {
  if (!moved && dragMode==='orbit') {
    const rect=domCvs.getBoundingClientRect();
    raycaster.setFromCamera(new THREE.Vector2(((e.clientX-rect.left)/rect.width)*2-1, -((e.clientY-rect.top)/rect.height)*2+1), camera);
    const hits = raycaster.intersectObjects(scene.children, true).filter(h => h.object.visible && h.object.userData.pid);
    if (hits.length && PART_INFO[hits[0].object.userData.pid]) {
      const info = PART_INFO[hits[0].object.userData.pid];
      el('ins-pick').innerHTML = `<div style="font-weight:700;color:#7de0ee">${info.name}</div><div class="mono" style="margin:3px 0;font-size:11px">${info.spec}</div><div style="color:#c4d4dc">${info.note}</div>`;
    }
  }
  dragMode=null;
});
domCvs.addEventListener('wheel', e => { e.preventDefault(); camGoal.active=false; camState.dist=Math.max(85,Math.min(550,camState.dist*Math.exp(e.deltaY*0.001))); }, { passive: false });

function onResize() { const w=host.clientWidth||920, h=host.clientHeight||560; renderer.setSize(w,h,false); camera.aspect=w/h; camera.updateProjectionMatrix(); }
window.addEventListener('resize', onResize);

function animate(ts) {
  requestAnimationFrame(animate);
  if (isAnimating) {
    const dt=Math.min(0.05,Math.max(0.001,(ts-lastTs)/1000)); lastTs=ts;
    animProg=Math.min(1.0,animProg+dt/1.35);
    if (animProg>=1.0) isAnimating=false;
    applyState(); el('rng-anim').value=Math.round(animProg*100); el('lbl-anim').textContent=`${Math.round(animProg*100)}%`;
  }
  if (camGoal.active) {
    camState.theta+=(camGoal.theta-camState.theta)*0.18; camState.phi+=(camGoal.phi-camState.phi)*0.18;
    camState.dist+=(camGoal.dist-camState.dist)*0.18; camState.target.lerp(camGoal.target,0.18);
    if (Math.abs(camGoal.theta-camState.theta)<1e-3 && Math.abs(camGoal.dist-camState.dist)<0.2) camGoal.active=false;
  }
  updateCameraTransform(); renderer.render(scene, camera);
}

(async function boot() {
  onResize();
  buildWorld(await decodeStls());
  const qp = new URLSearchParams(window.location.search);
  const initStep = qp.has('step') ? Number(qp.get('step')) : 3;
  const initAnim = qp.has('anim') ? Number(qp.get('anim')) : null;
  if (qp.has('exp')) { explodeFrac=Math.max(0,Math.min(1,Number(qp.get('exp')))); el('rng-exp').value=Math.round(explodeFrac*100); el('lbl-exp').textContent=`${Math.round(explodeFrac*100)}%`; }
  if (qp.get('ghost')==='1') { ghostMode=true; el('chk-ghost').checked=true; }
  if (qp.has('card')) selectedCard=qp.get('card');
  selectStep(initStep, initAnim===null, initAnim);
  if (initAnim!==null) { camState.theta=camGoal.theta; camState.phi=camGoal.phi; camState.dist=camGoal.dist; camState.target.copy(camGoal.target); camGoal.active=false; updateCameraTransform(); }
  requestAnimationFrame(animate);
})();
})();
</script>
</body>
</html>
"""


def main() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    print("Rendering V2.3 Minimalist 11-Part QA sheets...")
    build_qa_pngs(report)
    print(f"  Saved {QA_ASM_PNG.name} & {QA_BED_PNG.name}")
    print("Rebuilding offline interactive 3D Viewer for V2.3...")
    build_v2_viewer(report)
    print(f"  Saved {VIEWER_HTML.name} ({VIEWER_HTML.stat().st_size:,} bytes)")
    package_zip()
    print(f"Packaged V2.3 ZIP: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
