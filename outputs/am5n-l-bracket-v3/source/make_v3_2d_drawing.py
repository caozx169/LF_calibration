"""Generate formal A3 Landscape CNC 2D Engineering Drawing PDF for AM5N_CNC_L_Bracket_V3p1.

Incorporates ALL GD&T, datum closure, 3-width dovetail inspection definition, hard-anodize
film growth notes, floor-fillet R3.0(+0/-0.5) washer protection, and exact C5R/lens air-envelope
corrections from the independent gpt-6.2-sol (xhigh) review.

Outputs:
  - AM5N_CNC_L_Bracket_V3p1_2D_Drawing.pdf (Vector A3 420x297 mm CNC manufacturing drawing)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
import build_am5n_l_bracket_v3 as cfg

OUT_DIR = cfg.OUT_DIR
PDF_PATH = OUT_DIR / "AM5N_CNC_L_Bracket_V3p1_2D_Drawing.pdf"
REPORT_PATH = cfg.REPORT_PATH

FONT_REG = "MSYaHei"
FONT_BOLD = "MSYaHeiBold"
pdfmetrics.registerFont(TTFont(FONT_REG, r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont(FONT_BOLD, r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))

PAGE_W = 420.0 * mm
PAGE_H = 297.0 * mm


def draw_arrow(c: canvas.Canvas, x0: float, y0: float, x1: float, y1: float, size: float = 2.4 * mm) -> None:
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    w = size * 0.28
    p = c.beginPath()
    p.moveTo(x1, y1)
    p.lineTo(x1 - ux * size + px * w, y1 - uy * size + py * w)
    p.lineTo(x1 - ux * size - px * w, y1 - uy * size - py * w)
    p.close()
    c.drawPath(p, fill=1, stroke=0)


def dim_h(
    c: canvas.Canvas,
    x1: float,
    x2: float,
    y_ref: float,
    y_dim: float,
    text: str,
    font_size: float = 6.8,
    text_offset_y: float = 1.4 * mm,
    boxed: bool = False,
) -> None:
    c.saveState()
    c.setStrokeColor(colors.HexColor("#1e293b"))
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setLineWidth(0.35)
    ext_dir = 1.0 if y_dim >= y_ref else -1.0
    c.line(x1, y_ref + ext_dir * 0.9 * mm, x1, y_dim + ext_dir * 1.6 * mm)
    c.line(x2, y_ref + ext_dir * 0.9 * mm, x2, y_dim + ext_dir * 1.6 * mm)
    c.line(x1, y_dim, x2, y_dim)
    draw_arrow(c, x2, y_dim, x1, y_dim)
    draw_arrow(c, x1, y_dim, x2, y_dim)
    c.setFont(FONT_REG, font_size)
    xm = 0.5 * (x1 + x2)
    if boxed:
        tw = max(8.0 * mm, len(text) * 1.45 * mm + 2.0 * mm)
        c.setFillColor(colors.white)
        c.rect(xm - tw / 2.0, y_dim + text_offset_y - 0.8 * mm, tw, 3.6 * mm, fill=1, stroke=1)
        c.setFillColor(colors.HexColor("#0f172a"))
    c.drawCentredString(xm, y_dim + text_offset_y, text)
    c.restoreState()


def dim_v(
    c: canvas.Canvas,
    y1: float,
    y2: float,
    x_ref: float,
    x_dim: float,
    text: str,
    font_size: float = 6.8,
    rotated: bool = True,
    text_offset: float = 1.5 * mm,
) -> None:
    c.saveState()
    c.setStrokeColor(colors.HexColor("#1e293b"))
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setLineWidth(0.35)
    ext_dir = 1.0 if x_dim >= x_ref else -1.0
    c.line(x_ref + ext_dir * 0.9 * mm, y1, x_dim + ext_dir * 1.6 * mm, y1)
    c.line(x_ref + ext_dir * 0.9 * mm, y2, x_dim + ext_dir * 1.6 * mm, y2)
    c.line(x_dim, y1, x_dim, y2)
    draw_arrow(c, x_dim, y2, x_dim, y1)
    draw_arrow(c, x_dim, y1, x_dim, y2)
    c.setFont(FONT_REG, font_size)
    ym = 0.5 * (y1 + y2)
    if rotated:
        c.saveState()
        c.translate(x_dim - text_offset, ym)
        c.rotate(90)
        c.drawCentredString(0, 0, text)
        c.restoreState()
    else:
        if ext_dir >= 0:
            c.drawString(x_dim + text_offset, ym - 1.0 * mm, text)
        else:
            c.drawRightString(x_dim - text_offset, ym - 1.0 * mm, text)
    c.restoreState()


def draw_leader(
    c: canvas.Canvas,
    tx: float,
    ty: float,
    kx: float,
    ky: float,
    ex: float,
    text: str,
    font_size: float = 6.4,
    color_hex: str = "#0f172a",
    below: bool = False,
) -> None:
    c.saveState()
    c.setStrokeColor(colors.HexColor(color_hex))
    c.setFillColor(colors.HexColor(color_hex))
    c.setLineWidth(0.4)
    c.line(tx, ty, kx, ky)
    c.line(kx, ky, ex, ky)
    draw_arrow(c, kx, ky, tx, ty, size=2.0 * mm)
    c.setFont(FONT_REG, font_size)
    ty_off = -2.5 * mm if below else 0.95 * mm
    if ex >= kx:
        c.drawString(kx + 1.0 * mm, ky + ty_off, text)
    else:
        c.drawRightString(kx - 1.0 * mm, ky + ty_off, text)
    c.restoreState()


def draw_datum_triangle(c: canvas.Canvas, x: float, y: float, dx: float, dy: float, label: str, stem_len: float = 7.0 * mm) -> None:
    c.saveState()
    c.setStrokeColor(colors.HexColor("#b91c1c"))
    c.setFillColor(colors.HexColor("#b91c1c"))
    c.setLineWidth(0.55)
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    p = c.beginPath()
    p.moveTo(x, y)
    p.lineTo(x + ux * 2.2 * mm + px * 1.5 * mm, y + uy * 2.2 * mm + py * 1.5 * mm)
    p.lineTo(x + ux * 2.2 * mm - px * 1.5 * mm, y + uy * 2.2 * mm - py * 1.5 * mm)
    p.close()
    c.drawPath(p, fill=1, stroke=0)
    bx, by = x + ux * stem_len, y + uy * stem_len
    c.line(x + ux * 2.2 * mm, y + uy * 2.2 * mm, bx, by)
    s = 4.3 * mm
    c.setFillColor(colors.white)
    c.rect(bx - s / 2.0, by - s / 2.0, s, s, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#b91c1c"))
    c.setFont(FONT_BOLD, 7.5)
    c.drawCentredString(bx, by - 1.0 * mm, label)
    c.restoreState()


def draw_gdt_icon(c: canvas.Canvas, kind: str, cx: float, cy: float) -> None:
    c.saveState()
    c.setStrokeColor(colors.HexColor("#991b1b"))
    c.setLineWidth(0.55)
    if kind == "FLAT":
        p = c.beginPath()
        p.moveTo(cx - 1.6 * mm, cy - 0.9 * mm)
        p.lineTo(cx + 0.8 * mm, cy - 0.9 * mm)
        p.lineTo(cx + 1.6 * mm, cy + 0.9 * mm)
        p.lineTo(cx - 0.8 * mm, cy + 0.9 * mm)
        p.close()
        c.drawPath(p, fill=0, stroke=1)
    elif kind == "PERP":
        c.line(cx - 1.4 * mm, cy - 1.0 * mm, cx + 1.4 * mm, cy - 1.0 * mm)
        c.line(cx, cy - 1.0 * mm, cx, cy + 1.1 * mm)
    elif kind == "POS":
        r = 1.0 * mm
        c.circle(cx, cy, r, fill=0, stroke=1)
        c.line(cx - 1.5 * mm, cy, cx + 1.5 * mm, cy)
        c.line(cx, cy - 1.5 * mm, cx, cy + 1.5 * mm)
    c.restoreState()


def draw_fcf(c: canvas.Canvas, x: float, y: float, icon_kind: str, text_cells: list[str], h: float = 4.4 * mm) -> None:
    c.saveState()
    c.setStrokeColor(colors.HexColor("#b91c1c"))
    c.setLineWidth(0.5)
    w0 = 5.2 * mm
    c.setFillColor(colors.white)
    c.rect(x, y, w0, h, fill=1, stroke=1)
    draw_gdt_icon(c, icon_kind, x + w0 / 2.0, y + h / 2.0)
    cx = x + w0
    c.setFont(FONT_REG, 6.5)
    for txt in text_cells:
        w = max(4.5 * mm, (len(txt) * 1.5 + 2.2) * mm)
        c.setFillColor(colors.white)
        c.rect(cx, y, w, h, fill=1, stroke=1)
        c.setFillColor(colors.HexColor("#991b1b"))
        c.drawCentredString(cx + w / 2.0, y + 1.2 * mm, txt)
        cx += w
    c.restoreState()


def build_drawing() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    dv = report["dovetail_spec_mm"]
    st = report["system_statics_nominal"]
    c = canvas.Canvas(str(PDF_PATH), pagesize=(PAGE_W, PAGE_H))
    c.setTitle("AM5N_CNC_L_Bracket_V3p1 — 2D Manufacturing Drawing")

    # 1. A3 Border & Header
    margin = 8.0 * mm
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setLineWidth(0.8)
    c.rect(margin, margin, PAGE_W - 2 * margin, PAGE_H - 2 * margin)
    c.setLineWidth(0.3)
    c.rect(margin - 2.5 * mm, margin - 2.5 * mm, PAGE_W - 2 * margin + 5 * mm, PAGE_H - 2 * margin + 5 * mm)

    c.setFont(FONT_BOLD, 10.0)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(margin + 4 * mm, PAGE_H - margin - 6 * mm, "AM5N_CNC_L_Bracket_V3.1 — 90° 侧挂一体 Losmandy 宽轨 L 架（适配 LBTEK MBB-3030）")
    c.setFont(FONT_REG, 7.4)
    c.setFillColor(colors.HexColor("#475569"))
    c.drawRightString(
        PAGE_W - margin - 4 * mm,
        PAGE_H - margin - 6 * mm,
        f"单位: mm  |  同源 STEP: AM5N_CNC_L_Bracket_V3p1.step  |  包络: 78.5 × 272.0 × 100.0  |  理论质量: {report['mass_kg']:.3f} kg (6061-T6)",
    )
    c.setLineWidth(0.5)
    c.line(margin, PAGE_H - margin - 9 * mm, PAGE_W - margin, PAGE_H - margin - 9 * mm)

    z_bs = cfg.Z_RAIL_C - cfg.W_DOVE_SHARP / 2.0
    z_ts = cfg.Z_RAIL_C + cfg.W_DOVE_SHARP / 2.0
    z_bn = cfg.Z_RAIL_C - cfg.W_NECK / 2.0
    z_tn = cfg.Z_RAIL_C + cfg.W_NECK / 2.0
    dx_t = cfg.C_DOVE_TIP
    z_bf = z_bs + dx_t / math.tan(math.radians(cfg.DOVE_ANGLE_DEG))
    z_tf = z_ts - dx_t / math.tan(math.radians(cfg.DOVE_ANGLE_DEG))
    z_bb = z_bf + dx_t
    z_tb = z_tf - dx_t

    # -----------------------------------------------------------------------
    # VIEW 1 (Top-Left): 俯视图 TOP VIEW (XY Plane, Scale = 0.56)
    # -----------------------------------------------------------------------
    s1 = 0.56 * mm
    ox1 = 102.0 * mm
    oy1 = 223.0 * mm

    def pt1(px: float, py: float) -> tuple[float, float]:
        return (ox1 + py * s1, oy1 + px * s1)

    c.setFont(FONT_BOLD, 8.2)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(13 * mm, 274 * mm, "视图 1：俯视图 TOP VIEW（Z 向下看，比例 1 : 1.79；基准 C 为 272.0 两端面导出对称中面）")

    # Centerlines (Datum C = Y=0, Assembly Wall Ref X=0)
    c.saveState()
    c.setStrokeColor(colors.HexColor("#94a3b8"))
    c.setDash([4, 2, 1, 2])
    c.setLineWidth(0.3)
    c.line(*pt1(-31, 0), *pt1(56, 0))
    c.line(*pt1(0, -142), *pt1(0, 142))
    c.restoreState()

    # Dovetail rail outline behind wall
    c.saveState()
    c.setStrokeColor(colors.HexColor("#1e3a8a"))
    c.setFillColor(colors.HexColor("#eff6ff"))
    c.setLineWidth(0.7)
    c.rect(*pt1(cfg.X_DOVE_FACE, -cfg.HALF_L), cfg.L_TOTAL * s1, (cfg.X_WALL_BACK - cfg.X_DOVE_FACE) * s1, fill=1, stroke=1)
    c.setDash([2.5, 2])
    c.setLineWidth(0.35)
    c.line(*pt1(cfg.X_DOVE_NECK, -cfg.HALF_L), *pt1(cfg.X_DOVE_NECK, cfg.HALF_L))
    c.setStrokeColor(colors.HexColor("#64748b"))
    c.rect(*pt1(cfg.X_DOVE_FACE, -cfg.POCKET_L_Y / 2.0), cfg.POCKET_L_Y * s1, cfg.POCKET_DEPTH * s1, fill=0, stroke=1)
    c.restoreState()

    # Vertical wall
    c.saveState()
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setFillColor(colors.HexColor("#dbeafe"))
    c.setLineWidth(0.8)
    c.rect(*pt1(-cfg.T_WALL, -cfg.HALF_L), cfg.L_TOTAL * s1, cfg.T_WALL * s1, fill=1, stroke=1)
    c.restoreState()

    def arc_trace(cx, cy, r, a0, a1, n=8):
        return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]

    R = cfg.R_FOOT_XY
    poly_xy = (
        [(0, -cfg.HALF_L)]
        + arc_trace(cfg.X_WING - R, -(cfg.HALF_L - R), R, -90, 0)
        + arc_trace(cfg.X_WING - R, -(cfg.Y_WING_IN + R), R, 0, 90)
        + arc_trace(cfg.X_BRIDGE + R, -(cfg.Y_WING_IN - R), R, -90, -180)
        + arc_trace(cfg.X_BRIDGE + R, (cfg.Y_WING_IN - R), R, 180, 90)
        + arc_trace(cfg.X_WING - R, (cfg.Y_WING_IN + R), R, -90, 0)
        + arc_trace(cfg.X_WING - R, (cfg.HALF_L - R), R, 0, 90)
        + [(0, cfg.HALF_L)]
    )
    c.saveState()
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.setLineWidth(0.8)
    p = c.beginPath()
    p.moveTo(*pt1(*poly_xy[0]))
    for qx, qy in poly_xy[1:]:
        p.lineTo(*pt1(qx, qy))
    p.close()
    c.drawPath(p, fill=1, stroke=1)

    # End ribs
    c.setFillColor(colors.HexColor("#bfdbfe"))
    c.rect(*pt1(0, -cfg.HALF_L), cfg.T_RIB * s1, cfg.RIB_NOSE_X * s1, fill=1, stroke=1)
    c.rect(*pt1(0, cfg.Y_RIB_IN), cfg.T_RIB * s1, cfg.RIB_NOSE_X * s1, fill=1, stroke=1)
    c.setLineWidth(0.4)
    c.line(*pt1(cfg.RIB_TOP_X, -cfg.HALF_L), *pt1(cfg.RIB_TOP_X, -cfg.Y_RIB_IN))
    c.line(*pt1(cfg.RIB_TOP_X, cfg.Y_RIB_IN), *pt1(cfg.RIB_TOP_X, cfg.HALF_L))
    c.setStrokeColor(colors.HexColor("#64748b"))
    c.setLineWidth(0.3)
    rf = cfg.R_INNER_FLOOR
    c.line(*pt1(rf, -cfg.Y_RIB_IN + rf), *pt1(rf, cfg.Y_RIB_IN - rf))
    c.line(*pt1(rf, -cfg.Y_RIB_IN + rf), *pt1(cfg.RIB_NOSE_X, -cfg.Y_RIB_IN + rf))
    c.line(*pt1(rf, cfg.Y_RIB_IN - rf), *pt1(cfg.RIB_NOSE_X, cfg.Y_RIB_IN - rf))
    c.restoreState()

    # 14x Ø6.8 M6 clearance holes
    for hx, hy in cfg.FOOT_HOLES_XY:
        cx, cy = pt1(hx, hy)
        c.saveState()
        c.setStrokeColor(colors.HexColor("#0f172a"))
        c.setFillColor(colors.white)
        c.setLineWidth(0.55)
        c.circle(cx, cy, (cfg.D_M6_CLEAR / 2.0) * s1, fill=1, stroke=1)
        c.setLineWidth(0.25)
        c.circle(cx, cy, (cfg.D_M6_CLEAR / 2.0 + cfg.C_HOLE_M6) * s1, fill=0, stroke=1)
        c.setStrokeColor(colors.HexColor("#94a3b8"))
        c.line(cx - 1.9 * mm, cy, cx + 1.9 * mm, cy)
        c.line(cx, cy - 1.9 * mm, cx, cy + 1.9 * mm)
        c.restoreState()

    # Section A-A arrows
    c.saveState()
    c.setStrokeColor(colors.HexColor("#dc2626"))
    c.setFillColor(colors.HexColor("#dc2626"))
    c.setLineWidth(0.85)
    ax_top = pt1(53, 0)
    ax_bot = pt1(-30, 0)
    c.line(ax_top[0], ax_top[1], ax_top[0], ax_top[1] - 4.2 * mm)
    c.line(ax_bot[0], ax_bot[1], ax_bot[0], ax_bot[1] + 4.2 * mm)
    draw_arrow(c, ax_top[0], ax_top[1] - 1.8 * mm, ax_top[0] + 5.2 * mm, ax_top[1] - 1.8 * mm)
    draw_arrow(c, ax_bot[0], ax_bot[1] + 1.8 * mm, ax_bot[0] + 5.2 * mm, ax_bot[1] + 1.8 * mm)
    c.setFont(FONT_BOLD, 7.6)
    c.drawString(ax_top[0] + 1.2 * mm, ax_top[1] + 0.5 * mm, "A")
    c.drawString(ax_bot[0] + 5.6 * mm, ax_bot[1] + 0.3 * mm, "A")
    c.restoreState()

    # Datum C triangle attached cleanly to the 272.0 length dimension line (ISO midplane datum!)
    dim_h(c, pt1(0, -cfg.HALF_L)[0], pt1(0, cfg.HALF_L)[0], pt1(cfg.X_WING, 0)[1], oy1 + 76.0 * s1, "272.0 ±0.15 (总长，中面为基准 C)")
    draw_datum_triangle(c, pt1(0, cfg.HALF_L)[0], oy1 + 76.0 * s1, 1, 0, "C", stem_len=7.0 * mm)
    dim_h(c, pt1(0, -cfg.Y_RIB_IN)[0], pt1(0, cfg.Y_RIB_IN)[0], pt1(cfg.X_WING, 0)[1], oy1 + 65.5 * s1, "252.0 (内腔净长，双筋厚各 10.0)")
    dim_h(c, pt1(0, -cfg.Y_WING_IN)[0], pt1(0, cfg.Y_WING_IN)[0], pt1(cfg.X_BRIDGE, 0)[1], oy1 + 37.0 * s1, "146.0 (避让 C1L 收腰)")
    dim_h(c, pt1(0, -112.5)[0], pt1(0, 112.5)[0], pt1(cfg.X_DOVE_FACE, 0)[1], oy1 - 45.0 * s1, "9 × [25.0] = [225.0]（对称于基准 C；25 mm 孔距、首孔距板边 12.5 mm）")
    dim_v(c, pt1(0, 0)[1], pt1(cfg.X_WING, 0)[1], pt1(0, cfg.HALF_L)[0], ox1 + 146.0 * s1, "51.5", rotated=True)
    dim_v(c, pt1(cfg.X_DOVE_FACE, 0)[1], pt1(cfg.X_WING, 0)[1], pt1(0, cfg.HALF_L)[0], ox1 + 159.0 * s1, "78.5", rotated=True)
    dim_v(c, pt1(0, 0)[1], pt1(cfg.X_BRIDGE, 0)[1], pt1(0, -cfg.HALF_L)[0], ox1 - 146.0 * s1, "26.0", rotated=True)
    draw_leader(c, *pt1(37.5, 112.5), ox1 + 128 * s1, oy1 + 57 * s1, ox1 + 190 * s1, "14× Ø6.8 THRU (表处后 ≥Ø6.70), 2×C0.8", font_size=6.3)
    draw_fcf(c, ox1 + 130 * s1, oy1 + 45.5 * s1, "POS", ["Ø0.10", "A", "B", "C"], h=4.4 * mm)
    draw_leader(c, *pt1(cfg.X_WING - 1.5, -cfg.Y_WING_IN - 1.5), ox1 - 80 * s1, oy1 + 47 * s1, ox1 - 122 * s1, "6× R6.0 (底脚内外圆角)", font_size=6.2)
    draw_leader(c, *pt1(rf, 122.0), ox1 + 48 * s1, oy1 + 56 * s1, ox1 + 112 * s1, "立角 R4.0±0.5 / 底根 R3.0(+0/-0.5)", font_size=6.0)

    # -----------------------------------------------------------------------
    # VIEW 2 (Bottom-Left): 背面燕尾视图 REAR VIEW — Datum B (YZ Plane, Scale = 0.56)
    # -----------------------------------------------------------------------
    s2 = 0.56 * mm
    ox2 = 102.0 * mm
    oy2 = 100.0 * mm

    def pt2(py: float, pz: float) -> tuple[float, float]:
        return (ox2 + py * s2, oy2 + pz * s2)

    c.setFont(FONT_BOLD, 8.2)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(13 * mm, 174 * mm, "视图 2：背面燕尾视图 REAR VIEW（沿 +X 看基准面 B，比例 1 : 1.79）")

    c.saveState()
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setFillColor(colors.HexColor("#f1f5f9"))
    c.setLineWidth(0.8)
    c.rect(*pt2(-cfg.HALF_L, 0), cfg.L_TOTAL * s2, cfg.H_WALL * s2, fill=1, stroke=1)
    # Outer max physical width & Datum B flat band
    c.setFillColor(colors.HexColor("#dbeafe"))
    c.setStrokeColor(colors.HexColor("#1e3a8a"))
    c.setLineWidth(0.8)
    c.rect(*pt2(-cfg.HALF_L, z_bf), cfg.L_TOTAL * s2, (z_tf - z_bf) * s2, fill=1, stroke=1)
    c.setLineWidth(0.35)
    c.line(*pt2(-cfg.HALF_L, z_bb), *pt2(cfg.HALF_L, z_bb))
    c.line(*pt2(-cfg.HALF_L, z_tb), *pt2(cfg.HALF_L, z_tb))
    c.setDash([2.5, 2])
    c.setStrokeColor(colors.HexColor("#475569"))
    c.line(*pt2(-cfg.HALF_L, z_bn), *pt2(cfg.HALF_L, z_bn))
    c.line(*pt2(-cfg.HALF_L, z_tn), *pt2(cfg.HALF_L, z_tn))
    c.setDash()
    # Central weight-relief trough (wall 232x36, B-face mouth 233.2x37.2 after C0.6)
    c.setFillColor(colors.HexColor("#e2e8f0"))
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setLineWidth(0.7)
    px0, py0 = pt2(-cfg.POCKET_L_Y / 2.0, cfg.Z_RAIL_C - cfg.POCKET_W_Z / 2.0)
    c.roundRect(px0, py0, cfg.POCKET_L_Y * s2, cfg.POCKET_W_Z * s2, cfg.POCKET_R_YZ * s2, fill=1, stroke=1)
    # Allowed anodize hanging zone
    c.setStrokeColor(colors.HexColor("#059669"))
    c.setDash([3, 2])
    c.setLineWidth(0.55)
    hx0, hy0 = pt2(-62, cfg.Z_RAIL_C - 11)
    c.rect(hx0, hy0, 124 * s2, 22 * s2, fill=0, stroke=1)
    c.setFillColor(colors.HexColor("#047857"))
    c.setFont(FONT_REG, 6.0)
    c.drawCentredString(ox2, oy2 + (cfg.Z_RAIL_C - 1.5) * s2, "内腔 232×36×深10 (B面开口 233.2×37.2, C0.6) · 虚线框允许氧化挂点")
    c.restoreState()

    for sy, sz in cfg.SAFETY_STOP_YZ:
        cx, cy = pt2(sy, sz)
        c.saveState()
        c.setStrokeColor(colors.HexColor("#6d28d9"))
        c.setFillColor(colors.white)
        c.setLineWidth(0.55)
        c.circle(cx, cy, (cfg.D_M4_TAP / 2.0) * s2, fill=1, stroke=1)
        c.setLineWidth(0.35)
        c.arc(cx - 2.2 * s2, cy - 2.2 * s2, cx + 2.2 * s2, cy + 2.2 * s2, 0, 270)
        c.restoreState()

    c.saveState()
    c.setStrokeColor(colors.HexColor("#94a3b8"))
    c.setDash([4, 2, 1, 2])
    c.setLineWidth(0.3)
    c.line(*pt2(0, -6), *pt2(0, 106))
    c.line(*pt2(-142, cfg.Z_RAIL_C), *pt2(142, cfg.Z_RAIL_C))
    c.restoreState()

    dim_h(c, pt2(-cfg.STOP_Y, 0)[0], pt2(cfg.STOP_Y, 0)[0], pt2(0, 0)[1], oy2 - 15.0 * s2, "260.0（4× M4 止挡孔中心距，Ø7头间净距 253 mm）")
    dim_h(c, pt2(-cfg.POCKET_L_Y / 2.0, 0)[0], pt2(cfg.POCKET_L_Y / 2.0, 0)[0], pt2(0, 100)[1], oy2 + 110.0 * s2, "232.0 内腔长（B面开口 233.2）")
    dim_v(c, pt2(0, z_bf)[1], pt2(0, z_tf)[1], pt2(cfg.HALF_L, 0)[0], ox2 + 148.0 * s2, f"实宽 {dv['physical_max_width']:.2f} (理论74.70)", rotated=True)
    dim_v(c, pt2(0, 0)[1], pt2(0, cfg.H_WALL)[1], pt2(cfg.HALF_L, 0)[0], ox2 + 163.0 * s2, "100.0", rotated=True)
    dim_v(c, pt2(0, cfg.Z_RAIL_C - cfg.STOP_Z_OFF)[1], pt2(0, cfg.Z_RAIL_C + cfg.STOP_Z_OFF)[1], pt2(-cfg.HALF_L, 0)[0], ox2 - 146.0 * s2, "55.0 (M4)", rotated=True)
    dim_v(c, pt2(0, cfg.Z_RAIL_C - cfg.POCKET_W_Z / 2.0)[1], pt2(0, cfg.Z_RAIL_C + cfg.POCKET_W_Z / 2.0)[1], pt2(-cfg.HALF_L, 0)[0], ox2 - 158.0 * s2, "36.0 (开口37.2)", rotated=True)
    draw_leader(
        c,
        *pt2(cfg.STOP_Y, cfg.Z_RAIL_C + cfg.STOP_Z_OFF),
        ox2 + 105 * s2,
        oy2 + 115 * s2,
        ox2 + 185 * s2,
        "4× M4×0.7-6H 有效深≥9 (钻Ø3.3深12, C0.5)",
        font_size=6.1,
        color_hex="#6d28d9",
    )

    # -----------------------------------------------------------------------
    # VIEW 3 (Top-Mid-Right): 剖视图 A-A SECTION A-A (XZ Plane, Scale = 0.80)
    # -----------------------------------------------------------------------
    s3 = 0.80 * mm
    ox3 = 254.0 * mm
    oy3 = 179.0 * mm

    def pt3(px: float, pz: float) -> tuple[float, float]:
        return (ox3 + px * s3, oy3 + pz * s3)

    c.setFont(FONT_BOLD, 8.2)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(214 * mm, 274 * mm, "视图 3：剖视图 A–A（Y=0 截面 + 端筋虚影，比例 1 : 1.25）")

    sec_pts = [
        (cfg.X_WALL_BACK, 0),
        (cfg.X_BRIDGE, 0),
        (cfg.X_BRIDGE, cfg.T_FOOT),
        (cfg.R_INNER_FLOOR, cfg.T_FOOT),
        (0, cfg.T_FOOT + cfg.R_INNER_FLOOR),
        (0, cfg.H_WALL),
        (cfg.X_WALL_BACK, cfg.H_WALL),
        (cfg.X_WALL_BACK, z_tn + cfg.R_NECK_WALL),
        (cfg.X_WALL_BACK - cfg.R_NECK_WALL, z_tn),
        (cfg.X_DOVE_NECK, z_tn),
        (cfg.X_DOVE_FACE + dx_t, z_tf),
        (cfg.X_DOVE_FACE, z_tb),
        (cfg.X_DOVE_FACE, cfg.Z_RAIL_C + cfg.POCKET_W_Z / 2.0),
        (cfg.X_DOVE_FACE + cfg.POCKET_DEPTH, cfg.Z_RAIL_C + cfg.POCKET_W_Z / 2.0),
        (cfg.X_DOVE_FACE + cfg.POCKET_DEPTH, cfg.Z_RAIL_C - cfg.POCKET_W_Z / 2.0),
        (cfg.X_DOVE_FACE, cfg.Z_RAIL_C - cfg.POCKET_W_Z / 2.0),
        (cfg.X_DOVE_FACE, z_bb),
        (cfg.X_DOVE_FACE + dx_t, z_bf),
        (cfg.X_DOVE_NECK, z_bn),
        (cfg.X_WALL_BACK - cfg.R_NECK_WALL, z_bn),
        (cfg.X_WALL_BACK, z_bn - cfg.R_NECK_WALL),
    ]
    c.saveState()
    c.setFillColor(colors.HexColor("#dbeafe"))
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setLineWidth(0.85)
    p = c.beginPath()
    p.moveTo(*pt3(*sec_pts[0]))
    for qx, qz in sec_pts[1:]:
        p.lineTo(*pt3(qx, qz))
    p.close()
    c.drawPath(p, fill=1, stroke=1)

    c.setDash([3, 2])
    c.setStrokeColor(colors.HexColor("#2563eb"))
    c.setLineWidth(0.7)
    rib_prof = [(0, cfg.H_WALL), (cfg.RIB_TOP_X, cfg.H_WALL), (cfg.RIB_NOSE_X, cfg.RIB_NOSE_Z), (cfg.RIB_NOSE_X, cfg.T_FOOT), (cfg.X_WING, cfg.T_FOOT), (cfg.X_WING, 0), (cfg.X_BRIDGE, 0)]
    p2 = c.beginPath()
    p2.moveTo(*pt3(*rib_prof[0]))
    for qx, qz in rib_prof[1:]:
        p2.lineTo(*pt3(qx, qz))
    c.drawPath(p2, fill=0, stroke=1)
    c.setDash()

    # M6 bolt axes
    c.setStrokeColor(colors.HexColor("#64748b"))
    c.setDash([4, 2, 1, 2])
    c.setLineWidth(0.35)
    for bx in (12.5, 37.5):
        c.line(*pt3(bx, -6), *pt3(bx, 18))
    c.restoreState()

    # Datum A (Z=0, bearing zone X=0..51.5) & Datum B (X=-27.0) with realistic post-anodize GD&T
    draw_datum_triangle(c, *pt3(16, 0), 0, -1, "A", stem_len=6.2 * mm)
    draw_fcf(c, ox3 + 22 * s3, oy3 - 10.5 * s3, "FLAT", ["0.08"], h=4.2 * mm)

    draw_datum_triangle(c, *pt3(cfg.X_DOVE_FACE, 76), -1, 0, "B", stem_len=6.2 * mm)
    draw_fcf(c, ox3 - 55 * s3, oy3 + 82 * s3, "FLAT", ["0.05"], h=4.2 * mm)
    draw_fcf(c, ox3 - 55 * s3, oy3 + 75.5 * s3, "PERP", ["0.08", "A"], h=4.2 * mm)

    # Boxed Basic Dimensions directly from Datum B (X=-27.0) to H1 (X=12.5 -> 39.50) and H2 (X=37.5 -> 64.50)!
    dim_h(c, pt3(cfg.X_DOVE_FACE, 0)[0], pt3(12.5, 0)[0], pt3(0, 0)[1], oy3 - 18.0 * s3, "39.50", font_size=6.3, boxed=True)
    dim_h(c, pt3(cfg.X_DOVE_FACE, 0)[0], pt3(37.5, 0)[0], pt3(0, 0)[1], oy3 - 26.5 * s3, "64.50", font_size=6.3, boxed=True)
    dim_h(c, pt3(cfg.X_DOVE_FACE, 0)[0], pt3(cfg.X_WALL_BACK, 0)[0], pt3(0, 100)[1], oy3 + 108 * s3, "15.0 (7+8)", font_size=6.3)
    dim_h(c, pt3(cfg.X_WALL_BACK, 0)[0], pt3(0, 0)[0], pt3(0, 100)[1], oy3 + 108 * s3, "12.0", font_size=6.3)
    dim_v(c, pt3(0, 0)[1], pt3(0, cfg.T_FOOT)[1], pt3(cfg.X_WING, 0)[0], ox3 + 58 * s3, "12.0", rotated=True)
    dim_v(c, pt3(0, 0)[1], pt3(0, cfg.H_WALL)[1], pt3(cfg.X_WING, 0)[0], ox3 + 67 * s3, "100.0", rotated=True)
    dim_v(c, pt3(0, 0)[1], pt3(0, cfg.Z_RAIL_C)[1], pt3(cfg.X_DOVE_FACE, 0)[0], ox3 - 37 * s3, "50.0 (轨心)", rotated=True)
    draw_leader(c, *pt3(2.2, 13.0), ox3 + 11 * s3, oy3 + 33 * s3, ox3 + 48 * s3, "底根 R3.0(+0/-0.5) / 立角 R4.0", font_size=6.1)
    draw_leader(c, *pt3(24, 67), ox3 + 27 * s3, oy3 + 82 * s3, ox3 + 64 * s3, "端筋 (10,100)→(44,22) 双R6", font_size=6.1, color_hex="#1d4ed8")

    # -----------------------------------------------------------------------
    # VIEW 4 (Top-Right): 局部放大图 B — 60° Losmandy 燕尾完整验收截面 (Scale 1.95:1)
    # -----------------------------------------------------------------------
    s4 = 1.95 * mm
    ox4 = 382.0 * mm
    oy4 = 179.0 * mm

    def pt4(px: float, pz: float) -> tuple[float, float]:
        return (ox4 + (px - cfg.X_WALL_BACK) * s4, oy4 + (pz - 66.0) * s4)

    c.setFont(FONT_BOLD, 8.2)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(327 * mm, 274 * mm, "局部放大 B：60° 燕尾三宽与有效斜面验收详图（2 : 1）")

    det_pts = [
        (cfg.X_WALL_BACK + 4, 92.5),
        (cfg.X_WALL_BACK, 92.5),
        (cfg.X_WALL_BACK, z_tn + cfg.R_NECK_WALL),
        (cfg.X_WALL_BACK - cfg.R_NECK_WALL, z_tn),
        (cfg.X_DOVE_NECK, z_tn),
        (cfg.X_DOVE_FACE + dx_t, z_tf),
        (cfg.X_DOVE_FACE, z_tb),
        (cfg.X_DOVE_FACE, cfg.Z_RAIL_C + cfg.POCKET_W_Z / 2.0),
        (cfg.X_DOVE_FACE + cfg.POCKET_DEPTH, cfg.Z_RAIL_C + cfg.POCKET_W_Z / 2.0),
        (cfg.X_DOVE_FACE + cfg.POCKET_DEPTH, 66.0),
        (cfg.X_WALL_BACK + 4, 66.0),
    ]
    c.saveState()
    c.setFillColor(colors.HexColor("#dbeafe"))
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setLineWidth(0.9)
    pd = c.beginPath()
    pd.moveTo(*pt4(*det_pts[0]))
    for qx, qz in det_pts[1:]:
        pd.lineTo(*pt4(qx, qz))
    pd.close()
    c.drawPath(pd, fill=1, stroke=1)
    # Theoretical sharp intersection (Datum B x 60 deg flank extension)
    c.setStrokeColor(colors.HexColor("#dc2626"))
    c.setDash([2, 1.5])
    c.setLineWidth(0.45)
    c.line(*pt4(cfg.X_DOVE_FACE, z_tb), *pt4(cfg.X_DOVE_FACE, z_ts))
    c.line(*pt4(cfg.X_DOVE_FACE + dx_t, z_tf), *pt4(cfg.X_DOVE_FACE, z_ts))
    c.circle(*pt4(cfg.X_DOVE_FACE, z_ts), 0.65 * mm, fill=1, stroke=0)
    c.restoreState()

    dim_h(c, pt4(cfg.X_DOVE_FACE, 0)[0], pt4(cfg.X_DOVE_NECK, 0)[0], pt4(0, z_ts)[1], oy4 + (99.0 - 66.0) * s4, "7.00 (名义)", font_size=6.1)
    dim_h(c, pt4(cfg.X_DOVE_NECK, 0)[0], pt4(cfg.X_WALL_BACK, 0)[0], pt4(0, z_ts)[1], oy4 + (99.0 - 66.0) * s4, "8.00 (颈)", font_size=6.1)
    draw_leader(c, *pt4(cfg.X_DOVE_FACE + 3.5, 0.5 * (z_ts + z_tn)), ox4 - 18.5 * s4, oy4 + 29.8 * s4, ox4 - 26 * s4, f"60.0°±0.2° (直斜面X={dv['bevel_straight_x_span']:.2f})", font_size=5.9, color_hex="#b91c1c")
    draw_leader(c, *pt4(cfg.X_DOVE_FACE, z_ts), ox4 - 18.5 * s4, oy4 + 24.2 * s4, ox4 - 26 * s4, "理论交点宽 74.70 ±0.10 (CMM拟合)", font_size=5.9, color_hex="#b91c1c")
    draw_leader(c, *pt4(cfg.X_DOVE_FACE + dx_t, z_tf), ox4 - 18.5 * s4, oy4 + 18.6 * s4, ox4 - 26 * s4, f"实体最大宽 {dv['physical_max_width']:.2f} / B面宽 {dv['datum_b_flat_width']:.2f}", font_size=5.8)
    draw_leader(c, *pt4(cfg.X_DOVE_FACE + 0.2, z_tb + 0.2), ox4 - 18.5 * s4, oy4 + 13.0 * s4, ox4 - 26 * s4, "真 45° 倒钝 0.40×45°", font_size=5.8)
    draw_leader(c, *pt4(cfg.X_DOVE_NECK, z_tn), ox4 - 9.5 * s4, oy4 + 8.5 * s4, ox4 + 3 * s4, f"根R0.8 / 颈宽66.62 (直段X={dv['neck_straight_x_span']:.2f})", font_size=5.8)
    draw_leader(c, *pt4(cfg.X_WALL_BACK - 1.5, z_tn + 1.5), ox4 + 2.5 * s4, oy4 + 22.5 * s4, ox4 + 13 * s4, "壁根 R3.0", font_size=5.9)
    draw_leader(c, *pt4(cfg.X_DOVE_FACE + cfg.POCKET_DEPTH, 68.0), ox4 - 10 * s4, oy4 - 4.0 * s4, ox4 + 12 * s4, "减重槽深 10.0 (底 R3, 槽口 C0.6)", font_size=5.9)

    # -----------------------------------------------------------------------
    # Hole Table & Interface Summary (Mid-Bottom-Right: x in [234..410], y in [80..146])
    # -----------------------------------------------------------------------
    hx_t, hy_t, hw_t, hh_t = 234.0 * mm, 80.0 * mm, 176.0 * mm, 65.0 * mm
    c.saveState()
    c.setStrokeColor(colors.HexColor("#334155"))
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.setLineWidth(0.55)
    c.rect(hx_t, hy_t, hw_t, hh_t, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont(FONT_BOLD, 7.3)
    c.drawString(hx_t + 2.5 * mm, hy_t + hh_t - 5.0 * mm, "孔表 HOLE TABLE & 装机接口核对（基本尺寸均相对基准 A、B、C 定义）")
    c.setFont(FONT_REG, 6.1)
    rows_h = [
        "组别  数量   规格（表处后验收）           距基准B (X)     相对基准C (Y) / Z (mm)",
        "─────────────────────────────────────────────────────────────────────────────────────────",
        "H1    10×   Ø6.8 THRU (≥Ø6.70), 2×C0.8   [39.50] (X=12.5) Y=[±12.5, ±37.5, ±62.5, ±87.5, ±112.5]",
        "H2     4×   Ø6.8 THRU (≥Ø6.70), 2×C0.8   [64.50] (X=37.5) Y=[±87.5, ±112.5]（适配25mm孔距/12.5mm边距）",
        "S1     4×   M4×0.7-6H 有效深≥9 (通止规)   基准B面进入     Y=±130.0, Z=22.5 & 77.5 (底孔Ø3.3深12, C0.5)",
        "",
        "配套紧固件、装机包络与静力核对（已纳 6.2sol xhigh 复核修订）：",
        "• 锁 MBB-3030：14× M6×25 (304 A2-70 干拧 3.5–4.0 N·m，对角渐进) + Ø16×1.5 平垫；用外径 ≤16 mm 直入 5 mm 批头",
        "• 防脱止挡：4× M4×8 不锈钢圆柱头（装机前先按 AM5N 实机鞍座验证止挡面及 DC/USB-C 线束扫掠后锁紧）",
        "• V7.2 摆位（X_opt=+12.5, Y_F=-2.5）：四底座与相机尾(Y=-143.7)在板内，最小净空 18.5 mm；悬空件 C5R 出前沿 11.5 mm、裸镜出 50 mm",
        f"• 整机静力（含 V7.2 STL 实算质心）：总重 {st['total_mass_kg']:.2f} kg | 基准B弯矩 {st['moment_at_datum_b_Nm']:.2f} N·m | +50mm {st['moment_at_datum_b_plus50mm_Nm']:.2f} N·m | Z偏心 {st['z_eccentricity_mm']:+.2f} mm",
    ]
    yc = hy_t + hh_t - 10.2 * mm
    for rline in rows_h:
        c.drawString(hx_t + 2.5 * mm, yc, rline)
        yc -= 4.75 * mm
    c.restoreState()

    # -----------------------------------------------------------------------
    # Technical Requirements Box (Bottom-Left: x in [12..288], y in [11..75])
    # -----------------------------------------------------------------------
    nx0, ny0, nw, nh = 12.0 * mm, 11.0 * mm, 276.0 * mm, 64.0 * mm
    c.saveState()
    c.setStrokeColor(colors.HexColor("#334155"))
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.setLineWidth(0.6)
    c.rect(nx0, ny0, nw, nh, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont(FONT_BOLD, 7.8)
    c.drawString(nx0 + 3 * mm, ny0 + nh - 4.8 * mm, "技术要求与验收规范（Rev V3.1 — 供嘉立创 CNC / 速加网同标准报价与 DFM 评审）：")
    notes = [
        "1. 材料与去应力：6061-T651（优先应力消除厚板）或 6061-T6 铝合金整体加工（毛坯约 85×278×106 mm），附材质证明；建议粗开后松夹去应力再精加工基准 A/B 与燕尾面。",
        "2. 表面处理与膜厚补偿：黑色硬质阳极氧化（Type III，膜厚 25–40 μm）；本图所有公差均为表处后成品验收尺寸。供应商按实控膜厚预留机加余量（参考：燕尾理论宽预加工约 74.64 mm）。",
        "3. 喷砂与挂点限制：基准 A（承压区 X=0..51.5）、基准 B（双条宽轨面带）及 60° 斜面免粗喷砂（或轻度均匀细喷砂保 Ra≤1.6 μm）且严禁挂点/夹伤；挂点仅限减重槽内壁（视图2虚线框）或筋斜面。",
        "4. 螺纹保护与实测：4 处 M4×0.7-6H 盲孔（钻 Ø3.3 深 12，有效全牙深 ≥9 mm）在喷砂及硬氧前必须堵孔，表处后清洗干净，以 M4-6H 通止规 + 有效深度规逐孔检验。",
        "5. 孔组与形位验收（表处后）：14 处 Ø6.8 通孔实测 ≥Ø6.70，位置度 Ø0.10|A|B|C（相对基准 B:[39.50/64.50]、基准 C:[±12.5..±112.5]）；首件须在 LBTEK MBB-3030 上验证 14 颗 M6 徒手起牙。",
        "6. 基准与燕尾验收：基准 A 承压区平面度 0.08；基准 B 双条面带共面度 0.05、对 A 垂直度 0.08；燕尾以 CMM 拟合 B 面与双 60° 斜面验收理论交点宽 74.70±0.10、斜角 60.0°±0.2°、对称度 0.08。",
        "7. 清根与去毛刺：内腔立角 R4.0±0.5，底根严格控制 R3.0(+0/-0.5)（严禁 >R3.0 以免侵占 Ø16 垫圈余量）；未注外锐边倒钝 C0.5–C0.8；功能长度 272.0±0.15，其余未注公差 ISO 2768-mK。",
        "8. 交付与报价拆分：报价请写明燕尾颈台装夹方案（三轴多装夹 / 3+2 / T刀）及是否支持 Type III 硬氧；交付须随件附基准平面度/垂直度、CMM 燕尾宽/角、225.0 孔跨及 M4 通止规检录。",
    ]
    c.setFont(FONT_REG, 6.25)
    y_cur = ny0 + nh - 10.0 * mm
    for line in notes:
        c.drawString(nx0 + 3 * mm, y_cur, line)
        y_cur -= 6.5 * mm
    c.restoreState()

    # -----------------------------------------------------------------------
    # Title Block (Bottom-Right: x in [292..410], y in [11..75])
    # -----------------------------------------------------------------------
    tx0, ty0, tw, th = 292.0 * mm, 11.0 * mm, 118.0 * mm, 64.0 * mm
    c.saveState()
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setFillColor(colors.white)
    c.setLineWidth(0.8)
    c.rect(tx0, ty0, tw, th, fill=1, stroke=1)
    row_ys = [ty0 + th - 14 * mm, ty0 + th - 26.5 * mm, ty0 + th - 39 * mm, ty0 + th - 51.5 * mm]
    c.setLineWidth(0.45)
    for ry in row_ys:
        c.line(tx0, ry, tx0 + tw, ry)
    c.line(tx0 + 59 * mm, ty0, tx0 + 59 * mm, row_ys[0])

    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont(FONT_BOLD, 9.0)
    c.drawCentredString(tx0 + tw / 2.0, ty0 + th - 6.3 * mm, "AM5N 一体宽轨 90° L 架 (V3.1)")
    c.setFont(FONT_REG, 6.9)
    c.drawCentredString(tx0 + tw / 2.0, ty0 + th - 11.3 * mm, "PART NO: AM5N-LB-V3p1-INTEGRAL  |  QTY: 1 PCS")

    cells_tb = [
        ("材料 Material", "6061-T651 / 6061-T6 铝", "表面处理 Finish", "细喷砂 + 黑色硬质阳极 Type III"),
        ("理论质量 Mass", f"{report['mass_kg']:.3f} kg ({report['volume_cm3']:.1f} cm³)", "适配底座 Mount", "LBTEK MBB-3030 (25间距/12.5边)"),
        ("燕尾规格 Rail", "Losmandy 74.70理论 / 60°", "一般公差 Tol", "ISO 2768-mK (功能长 ±0.15)"),
        ("视角 / 图幅", "第一视角  |  A3 (420×297)", "日期 / 版本", "2026-11-29  |  Rev V3.1 (已纳复核)"),
    ]
    for i, (k1, v1, k2, v2) in enumerate(cells_tb):
        yb = row_ys[i] - 12.5 * mm if i < 3 else ty0
        yt = row_ys[i]
        c.setFont(FONT_REG, 5.6)
        c.setFillColor(colors.HexColor("#64748b"))
        c.drawString(tx0 + 2 * mm, yt - 3.4 * mm, k1)
        c.drawString(tx0 + 61 * mm, yt - 3.4 * mm, k2)
        c.setFont(FONT_BOLD, 6.4)
        c.setFillColor(colors.HexColor("#0f172a"))
        c.drawString(tx0 + 2 * mm, yb + 3.0 * mm, v1)
        c.drawString(tx0 + 61 * mm, yb + 3.0 * mm, v2)
    c.restoreState()

    c.showPage()
    c.save()
    print(f"Saved 2D CNC PDF drawing: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_drawing()
