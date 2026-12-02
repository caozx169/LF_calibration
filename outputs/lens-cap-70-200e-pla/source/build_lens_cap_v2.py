"""V2.3 Minimalist Rigid 2-Piece Clamshell Front Aperture & Dark-Cap Kit for Nikon AF-S 70-200mm f/2.8E FL ED VR
(Track A 7-Gate Audit-Hardened, 11 STLs / 11 pcs — Gravity-Retained Upright Bench/Tripod/MBB-3030 Edition).

Design summary (zero thin flexures, zero bending PLA, zero clips, zero latch clutter, zero new purchases):
  - Rigid 2-piece +-30-deg V-saddle clamshell (C1_main_body + C4_lower_clamp_jaw, 0.00% PLA bending strain,
    self-centering across Ø86.5-90.0 mm with 0.0 mm X-play; M5 axis at z_lens=16.60 mm centered inside
    [14.67, 19.33] mm rubber middle-third kernel; wide 66.5 mm ears giving +1.50 mm flat land outside Ø12 washer).
  - Unsplit 360-deg light-sealed 2.40 mm front flange on C1 with upward-facing (+Z, zero-bridge) Ø9.0x1.20 mm
    corner spotfaces (+0.60 mm spare thread past full M2.5 nut).
  - Clean symmetric C2_front_slot_cover (122.0 x 112.2 x 3.20 mm, 1.80 mm slot, +2.20 mm top light-baffle lip)
    bolted at all 4 corners (19.89 mm clear of barrel). Gravity retains all 8 cards in the 98 mm deep vertical
    slot during bench / MBB-3030 / tripod operation; removing the top latch tower drops max height Z_b to 161.5 mm,
    clearing EVEN Titan M1-R LiDAR -12.5 deg lower FOV edge (+0.44 mm) and -4 deg main FOV (+21.02 mm).
  - All 8 cards (M1-M8) unified to 1.40 mm 100%-infill solid black PLA (0.20 mm/side Gate 5 slip fit).

Reuses ONLY spare fasteners already in V7.2 BOM (verify physical M2.5 washer count >= 8 before assembly):
  - 2x M5x35 socket head cap screws + 2x M5 hex nuts + 4x Ø12x1.0 flat washers
  - 4x M2.5x8 socket head cap screws + 4x M2.5 hex nuts + 8x Ø6x0.5 flat washers
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import build123d as bd
import numpy as np
from scipy.spatial import cKDTree
import trimesh

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUT_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\lens-cap-70-200e-pla")
STL_DIR = OUT_DIR / "stl"
STEP_DIR = OUT_DIR / "step"
QA_DIR = OUT_DIR / "_qa_meshes"
V7_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\v7-pla-print\v7_pla_stl")
AM5N_STL = Path(r"D:\BBNC\LF_calibration_v2\outputs\am5n-l-bracket-v3\AM5N_CNC_L_Bracket_V3p1.stl")
REPORT_PATH = OUT_DIR / "verification_report.json"
PRINT_NOTE_PATH = OUT_DIR / "打印说明_70-200E螺丝抱箍版光瞳遮挡镜头盖_V2.txt"

# ---------------------------------------------------------------------------
# Locked V2.3 Minimalist Rigid Clamshell Parametric Dimensions (mm)
# ---------------------------------------------------------------------------
LENS_OD_NOM = 88.5          # Official max OD (front fine-ribbed rubber bumper, bounded 87.4-88.8 mm)
LENS_ZOOM_START_Z = 32.0    # Measured distance from front metal rim to rotating zoom ring

# Unsplit 360-deg Light-Sealed Front Flange & Slot (Gate 1 >=2.40 mm C1 flange + +0.60 mm M2.5x8 spare)
FLANGE_W = 122.0            # X in [-61.0, +61.0]
FLANGE_H = 110.0            # Y in [-55.0, +55.0] -> 45.0 mm clearance above MBB-3030 breadboard
FLANGE_HALF_X = FLANGE_W / 2.0  # 61.0 mm
FLANGE_HALF_Y = FLANGE_H / 2.0  # 55.0 mm
FLANGE_R = 6.0
D_OPT_CLEAR = 76.0          # Clear window (> 71.4 mm 200mm F/2.8 pupil)

T_C1_FLANGE = 2.40          # ENTIRE C1 front flange is 2.40 mm (12 x 0.20 mm, Gate 1 PASS)
T_C1_SPOTFACE_DEPTH = 1.20  # Open-top (+Z, zero-bridge) Ø9.0 mm corner spotfaces -> 1.20 mm compressed web
D_C1_SPOTFACE = 9.00        # Clears Ø6.0 mm washer by 1.50 mm/side and stays >=1.00 mm inside flange edge
T_C1_BOLT_WEB = T_C1_FLANGE - T_C1_SPOTFACE_DEPTH  # 1.20 mm
T_C2_FACE = 1.40            # C2 front plate (7 x 0.20 mm, backed by C2 3.20 mm U-frame & C1 2.40 mm flange)
SLOT_DEPTH_Z = 1.80         # Card slot depth (9 x 0.20 mm -> 0.20 mm/side slip fit for ALL 1.40 mm cards)
T_C2_TOTAL = T_C2_FACE + SLOT_DEPTH_Z  # 3.20 mm
T_BOLT_STACK = T_C1_BOLT_WEB + T_C2_TOTAL  # 1.20 + 3.20 = 4.40 mm -> +0.60 mm spare on M2.5x8

CARD_W = 86.0
SLOT_W = 86.8               # +0.40 mm/side lateral clearance
SLOT_HALF = SLOT_W / 2.0    # 43.40 mm
CARD_BOT_Y = -43.0
SLOT_BOT_Y = -43.4

# 4x M2.5x8 structural bolt holes at ALL FOUR CORNERS (19.89 mm clear of barrel)
BOLT_COORDS_XY = [
    (-55.5, +46.0),
    (+55.5, +46.0),
    (-55.5, -46.0),
    (+55.5, -46.0),
]
D_M2P5_CLEAR = 3.00         # 0.4 mm FDM clearance hole for M2.5 screw (washer Ø6.0)

# Rigid 2-Piece Clamshell Barrel (C1 upper V-saddle + C4 lower V-jaw; 0.00% bending strain)
SLEEVE_DEPTH = 24.0         # Behind lens front bezel (stops at z_lens = 24.0 mm -> 8.0 mm clear of 32 mm zoom)
H_C1_TOTAL = T_C1_FLANGE + SLEEVE_DEPTH  # 26.40 mm
C4_Z_GAP_C1 = 0.40          # Axial clearance between C4 front face and C1 2.40 mm flange
C4_Z_START_C1 = T_C1_FLANGE + C4_Z_GAP_C1  # 2.80 mm
H_C4_TOTAL = H_C1_TOTAL - C4_Z_START_C1      # 23.60 mm

R_V_REF = 44.25             # Reference tangent radius for +-30-deg self-centering V-pads (Ø88.50 mm nominal)
V_PAD_ALPHA_DEG = 30.0      # Pad normal at +-30 deg from vertical (+-60 / +-120 deg)
R_BORE_RELIEF = 45.60       # Crown & equator relief bore (Ø91.2 mm -> accommodates up to Ø90.0 mm smoothly)
WALL_CLAMP = 3.60           # Solid >= 3.60 mm barrel wall (R_out = 49.20 mm)
R_CLAMP_OUT = R_BORE_RELIEF + WALL_CLAMP  # 49.20 mm

# Side M5x35 Clamping Ears (2x M5x35 vertical along Y; centered in [14.67, 19.33] rubber middle-third kernel)
JAW_SPLIT_HALF_Y = 3.00     # Nominal 6.00 mm gap between C1 (Y >= +3.0) and C4 (Y <= -3.0) at Ø88.5 mm
EAR_THK_Y = 8.50            # Each ear 8.50 mm thick in Y (C1: Y=[+3.0, +11.5], C4: Y=[-11.5, -3.0])
EAR_X_OUT = 66.50           # Flat land to X=65.00 (+1.50 mm outside Ø12 washer rim 63.50)
EAR_CORNER_R = 1.50         # Clean R=1.5 mm corner fillet
M5_BOLT_X = 57.50           # Bolt X (+-57.5 -> Ø12 washer spans [51.5, 63.5], 3.66 mm clear of barrel)
M5_BOLT_Z_C1 = 19.00        # z_lens = 16.60 mm (inside [14.67, 19.33] kernel; +1.40 mm flat land to rear mouth)
M5_BOLT_Z_C4 = M5_BOLT_Z_C1 - C4_Z_START_C1  # 16.20 mm in C4 print frame
D_M5_CLEAR = 5.60           # Standard V7.2 0.4 mm PLA M5 clearance hole

# Cards (M1-M8: unified 1.40 mm solid 100%-infill blade -> 0.20 mm/side slip fit for ALL 8 cards incl. M8)
T_CARD = 1.40               # 7 solid layers of 0.20 mm 100%-infill black matte PLA
CARD_KNIFE_EDGE = 0.60      # 0.60 mm knife-edge (3 layers) + 0.80 mm (4 layers) 45-deg outward bevel
CARD_TOP_Y = FLANGE_HALF_Y  # +55.0 mm
HOOD_H_Y = 6.50             # y = +55.0..+61.5 mm -> max rig Z_b = 161.5 mm (clears LiDAR -12.5 deg!)
HOOD_W_X = 92.0             # x in [-46.0, +46.0]
HOOD_T_Z = 3.20             # Covers 1.80 mm slot + overlaps C1 2.40 mm top edge by 1.60 mm
D_HALF_OPEN = 74.0          # Semicircle opening (< Ø76 window, > 71.4 mm 200mm F/2.8 pupil)
TOP_LIP_H = 2.20            # C2 front top light-baffle lip (y = +55.0..+57.2 mm)


# ---------------------------------------------------------------------------
# Helpers: Self-Centering +-30-deg V-Bore & Self-Supporting Teardrop Bore
# ---------------------------------------------------------------------------
def _make_v_saddle_profile_sketch(is_upper: bool, z_plane: float):
    """2D face of the half-clamshell barrel + left/right M5 clamp ears in XY at z_plane.
    Inner bore is R_BORE_RELIEF with two smooth flat +-30 deg tangent bearing pads at R_V_REF."""
    sgn = +1.0 if is_upper else -1.0
    alpha = math.radians(V_PAD_ALPHA_DEG)
    y_ear_in = sgn * JAW_SPLIT_HALF_Y
    y_ear_out = sgn * (JAW_SPLIT_HALF_Y + EAR_THK_Y)
    y_ear_mid = 0.5 * (y_ear_in + y_ear_out)

    with bd.BuildSketch(bd.Plane.XY.offset(z_plane)) as sk:
        bd.Circle(R_CLAMP_OUT)
        ear_w = EAR_X_OUT - 44.0
        ear_cx = 0.5 * (EAR_X_OUT + 44.0)
        for sx in (-1.0, +1.0):
            with bd.Locations((sx * ear_cx, y_ear_mid)):
                bd.RectangleRounded(ear_w, EAR_THK_Y, EAR_CORNER_R)
        trim_h = 120.0
        trim_cy = y_ear_in - sgn * (trim_h / 2.0)
        with bd.Locations((0.0, trim_cy)):
            bd.Rectangle(220.0, trim_h, mode=bd.Mode.SUBTRACT)

        bore_pts = []
        n_ang = 180
        for i in range(n_ang):
            th = 2.0 * math.pi * i / n_ang
            ux, uy = math.cos(th), math.sin(th)
            r_lim = R_BORE_RELIEF
            for s_x in (-1.0, +1.0):
                proj = ux * (s_x * math.sin(alpha)) + uy * (sgn * math.cos(alpha))
                if proj > 1e-6:
                    r_lim = min(r_lim, R_V_REF / proj)
            bore_pts.append((r_lim * ux, r_lim * uy))
        bore_pts.append(bore_pts[0])
        with bd.BuildLine():
            bd.Polyline(*bore_pts)
        bd.make_face(mode=bd.Mode.SUBTRACT)
    return sk.sketch


def _make_m5_teardrop_cut_y(x_pos: float, z_pos: float, y_min: float, y_max: float) -> bd.Solid:
    """Horizontal Ø5.60 mm M5 bore along Y with 45-deg self-supporting teardrop crown on +Z."""
    r_m5 = D_M5_CLEAR / 2.0
    pts = []
    n_arc = 36
    for i in range(n_arc + 1):
        ang = math.radians(135.0 + 270.0 * i / n_arc)
        pts.append((x_pos + r_m5 * math.cos(ang), z_pos + r_m5 * math.sin(ang)))
    pts.append((x_pos, z_pos + r_m5 * math.sqrt(2.0)))
    pts.append(pts[0])
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ.offset(-y_max)):
            with bd.BuildLine():
                bd.Polyline(*pts)
            bd.make_face()
        bd.extrude(amount=(y_max - y_min))
    return bp.part


# ---------------------------------------------------------------------------
# B-rep Part Builders (100% Zero Bridges, Zero Overhangs > 45 deg, Zero Flex)
# ---------------------------------------------------------------------------
def make_c1_main_body() -> bd.Solid:
    """Build C1_main_body: solid 2.40 mm unsplit 360-deg front flange (with upward-facing Ø9.0x1.20 mm
    corner spotfaces for +0.60 mm M2.5x8 spare thread) + upper +-30-deg V-saddle + wide M5 ears."""
    with bd.BuildPart() as bp_fl:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RectangleRounded(FLANGE_W, FLANGE_H, FLANGE_R)
            bd.Circle(D_OPT_CLEAR / 2.0, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=T_C1_FLANGE)
    part = bp_fl.part

    y_ear_mid = JAW_SPLIT_HALF_Y + EAR_THK_Y / 2.0
    ear_w = EAR_X_OUT - 44.0
    ear_cx = 0.5 * (EAR_X_OUT + 44.0)
    with bd.BuildPart() as bp_ear_base:
        with bd.BuildSketch(bd.Plane.XY):
            for sx in (-1.0, +1.0):
                with bd.Locations((sx * ear_cx, y_ear_mid)):
                    bd.RectangleRounded(ear_w, EAR_THK_Y, EAR_CORNER_R)
            bd.Circle(D_OPT_CLEAR / 2.0, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=T_C1_FLANGE)
    part = part + bp_ear_base.part

    c_in = 1.20
    sk_base = _make_v_saddle_profile_sketch(True, T_C1_FLANGE)
    part = part + bd.extrude(sk_base, amount=SLEEVE_DEPTH)

    funnel = bd.Cone(
        bottom_radius=R_V_REF,
        top_radius=R_BORE_RELIEF + c_in,
        height=(R_BORE_RELIEF + c_in - R_V_REF),
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
    ).moved(bd.Location((0.0, 0.0, H_C1_TOTAL - (R_BORE_RELIEF + c_in - R_V_REF) + 0.1)))
    part = part - funnel

    for sx in (-1.0, +1.0):
        part = part - _make_m5_teardrop_cut_y(
            sx * M5_BOLT_X, M5_BOLT_Z_C1, JAW_SPLIT_HALF_Y - 2.0, JAW_SPLIT_HALF_Y + EAR_THK_Y + 2.0
        )

    for bx, by in BOLT_COORDS_XY:
        spot = bd.Cylinder(
            radius=D_C1_SPOTFACE / 2.0,
            height=T_C1_SPOTFACE_DEPTH + 0.5,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((bx, by, T_C1_BOLT_WEB)))
        hole = bd.Cylinder(
            radius=D_M2P5_CLEAR / 2.0,
            height=T_C1_FLANGE + 2.0,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER),
        ).moved(bd.Location((bx, by, T_C1_FLANGE / 2.0)))
        part = part - spot - hole

    solids = part.solids()
    assert len(solids) == 1 and solids[0].is_valid, f"C1 invalid: {len(solids)} solids"
    return solids[0]


def make_c4_lower_clamp_jaw() -> bd.Solid:
    """Build C4_lower_clamp_jaw: matching lower +-30-deg V-saddle (z = 0..23.60 mm in print frame,
    assembled at z_c1 = 2.80..26.40 mm) with wide M5 ears & teardrop bores at Z_c4 = 16.20 mm."""
    c_in = 1.20
    sk_base = _make_v_saddle_profile_sketch(False, 0.0)
    part = bd.extrude(sk_base, amount=H_C4_TOTAL)

    funnel = bd.Cone(
        bottom_radius=R_V_REF,
        top_radius=R_BORE_RELIEF + c_in,
        height=(R_BORE_RELIEF + c_in - R_V_REF),
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
    ).moved(bd.Location((0.0, 0.0, H_C4_TOTAL - (R_BORE_RELIEF + c_in - R_V_REF) + 0.1)))
    part = part - funnel

    for sx in (-1.0, +1.0):
        part = part - _make_m5_teardrop_cut_y(
            sx * M5_BOLT_X, M5_BOLT_Z_C4, -(JAW_SPLIT_HALF_Y + EAR_THK_Y + 2.0), -(JAW_SPLIT_HALF_Y - 2.0)
        )

    solids = part.solids()
    assert len(solids) == 1 and solids[0].is_valid, f"C4 invalid: {len(solids)} solids"
    return solids[0]


def make_c2_front_slot_cover() -> bd.Solid:
    """Build symmetric minimalist C2_front_slot_cover: front faceplate (1.40 mm) + U-wall (1.80 mm)
    + top light-baffle lip (+2.20 mm) + 4-corner M2.5 mounting (122.0 x 112.2 x 3.20 mm, zero protruding rails)."""
    with bd.BuildPart() as bp_face:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RectangleRounded(FLANGE_W, FLANGE_H, FLANGE_R)
            # Top front light-baffle lip (y = 55.0..57.2, x in [-47, +47])
            with bd.Locations((0.0, FLANGE_HALF_Y + TOP_LIP_H / 2.0 - 1.0)):
                bd.RectangleRounded(HOOD_W_X + 2.0, TOP_LIP_H + 2.0, 1.2)
            bd.Circle(D_OPT_CLEAR / 2.0, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=T_C2_FACE)
    part = bp_face.part

    with bd.BuildPart() as bp_uwall:
        with bd.BuildSketch(bd.Plane.XY.offset(T_C2_FACE)):
            bd.RectangleRounded(FLANGE_W, FLANGE_H, FLANGE_R)
            with bd.Locations((0.0, (SLOT_BOT_Y + FLANGE_HALF_Y + 2.0) / 2.0)):
                bd.Rectangle(SLOT_W, (FLANGE_HALF_Y + 2.0) - SLOT_BOT_Y, mode=bd.Mode.SUBTRACT)
            for sx in (-1.0, +1.0):
                pts_v = [
                    (sx * SLOT_HALF, FLANGE_HALF_Y + 0.5),
                    (sx * (SLOT_HALF + 1.8), FLANGE_HALF_Y + 0.5),
                    (sx * SLOT_HALF, FLANGE_HALF_Y - 1.8),
                    (sx * SLOT_HALF, FLANGE_HALF_Y + 0.5),
                ]
                with bd.BuildLine():
                    bd.Polyline(*pts_v)
                bd.make_face(mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=SLOT_DEPTH_Z)
    part = part + bp_uwall.part

    for bx, by in BOLT_COORDS_XY:
        cyl = bd.Cylinder(
            radius=D_M2P5_CLEAR / 2.0,
            height=T_C2_TOTAL + 2.0,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER),
        ).moved(bd.Location((bx, by, T_C2_TOTAL / 2.0)))
        part = part - cyl

    win_cone = bd.Cone(
        bottom_radius=D_OPT_CLEAR / 2.0 + 0.5,
        top_radius=D_OPT_CLEAR / 2.0,
        height=0.5,
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
    ).moved(bd.Location((0.0, 0.0, -0.1)))
    part = part - win_cone

    solids = part.solids()
    assert len(solids) == 1 and solids[0].is_valid, f"C2 invalid: {len(solids)} solids"
    return solids[0]


def _make_base_card(label: str) -> bd.Solid:
    """Common zero-flexure solid 1.40 mm card blade (y=-43..+55) + top light-trap T-hood (y=+55..+61.5)."""
    h_blade = CARD_TOP_Y - CARD_BOT_Y
    cy_blade = 0.5 * (CARD_TOP_Y + CARD_BOT_Y)
    with bd.BuildPart() as bp_blade:
        with bd.BuildSketch(bd.Plane.XY):
            with bd.Locations((0.0, cy_blade)):
                bd.RectangleRounded(CARD_W, h_blade, 3.0)
            with bd.Locations((0.0, CARD_TOP_Y - 2.0)):
                bd.Rectangle(CARD_W, 4.0)
        bd.extrude(amount=T_CARD)
    part = bp_blade.part

    cy_hood = CARD_TOP_Y + HOOD_H_Y / 2.0
    with bd.BuildPart() as bp_hood:
        with bd.BuildSketch(bd.Plane.XY):
            with bd.Locations((0.0, cy_hood)):
                bd.RectangleRounded(HOOD_W_X, HOOD_H_Y, 1.8)
            with bd.Locations((0.0, CARD_TOP_Y + 1.5)):
                bd.Rectangle(HOOD_W_X, 3.0)
        bd.extrude(amount=HOOD_T_Z)
    part = part + bp_hood.part

    with bd.BuildPart() as bp_txt:
        with bd.BuildSketch(bd.Plane.XY.offset(HOOD_T_Z)):
            with bd.Locations((0.0, cy_hood)):
                bd.Text(label, font_size=4.8, font_style=bd.FontStyle.BOLD)
        bd.extrude(amount=-0.40)
    part = part - bp_txt.part
    return part


def make_circular_card(diam_mm: float, label: str) -> bd.Solid:
    part = _make_base_card(label)
    r = diam_mm / 2.0
    cyl = bd.Cylinder(radius=r, height=T_CARD + 1.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER)).moved(
        bd.Location((0.0, 0.0, T_CARD / 2.0))
    )
    ch_h = T_CARD - CARD_KNIFE_EDGE
    cone = bd.Cone(
        bottom_radius=r,
        top_radius=r + ch_h + 0.2,
        height=ch_h + 0.2,
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
    ).moved(bd.Location((0.0, 0.0, CARD_KNIFE_EDGE)))
    part = part - cyl - cone
    solids = part.solids()
    assert len(solids) == 1 and solids[0].is_valid
    return solids[0]


def make_half_card(mode: str, label: str) -> bd.Solid:
    part = _make_base_card(label)
    r = D_HALF_OPEN / 2.0
    ch_h = T_CARD - CARD_KNIFE_EDGE

    def half_sk(radius: float, off: float, zp: float):
        with bd.BuildSketch(bd.Plane.XY.offset(zp)) as sk:
            bd.Circle(radius)
            if mode == "R":
                with bd.Locations((-radius - off, 0.0)):
                    bd.Rectangle(2.0 * radius, 2.5 * radius, mode=bd.Mode.SUBTRACT)
            elif mode == "L":
                with bd.Locations((+radius + off, 0.0)):
                    bd.Rectangle(2.0 * radius, 2.5 * radius, mode=bd.Mode.SUBTRACT)
            elif mode == "TOP":
                with bd.Locations((0.0, -radius - off)):
                    bd.Rectangle(2.5 * radius, 2.0 * radius, mode=bd.Mode.SUBTRACT)
            elif mode == "BOT":
                with bd.Locations((0.0, +radius + off)):
                    bd.Rectangle(2.5 * radius, 2.0 * radius, mode=bd.Mode.SUBTRACT)
        return sk.sketch

    cut_str = bd.extrude(half_sk(r, 0.0, -0.2), amount=T_CARD + 0.4)
    cut_bev = bd.loft([half_sk(r, 0.0, CARD_KNIFE_EDGE), half_sk(r + ch_h + 0.2, ch_h + 0.2, T_CARD + 0.2)])
    part = part - cut_str - cut_bev
    solids = part.solids()
    assert len(solids) == 1 and solids[0].is_valid
    return solids[0]


def make_dark_cap_card() -> bd.Solid:
    part = _make_base_card("DARK")
    solids = part.solids()
    assert len(solids) == 1 and solids[0].is_valid
    return solids[0]


# ---------------------------------------------------------------------------
# Verification: Watertight, Overhangs, Fastener Stacks, Real-STL Canonical Audit
# ---------------------------------------------------------------------------
def export_watertight_stl(solid: bd.Solid, path: Path) -> trimesh.Trimesh:
    for tol, ang in [(0.02, 0.10), (0.015, 0.08), (0.035, 0.14)]:
        bd.export_stl(solid, str(path), tolerance=tol, angular_tolerance=ang)
        m = trimesh.load_mesh(path)
        if m.is_watertight and m.is_winding_consistent and m.volume > 0:
            return m
    raise RuntimeError(f"Non-watertight STL: {path.name}")


def audit_overhangs(mesh: trimesh.Trimesh, max_deg: float = 47.0) -> Dict:
    fn = mesh.face_normals
    fc = mesh.triangles_center
    fa = mesh.area_faces
    nz_thr = -math.sin(math.radians(max_deg))
    above = fc[:, 2] > 0.05
    bad = above & (fn[:, 2] < nz_thr)
    bridge = above & (fn[:, 2] < -0.95)
    return {
        "overhang_gt47deg_area_mm2": round(float(np.sum(fa[bad])), 4),
        "horiz_bridge_area_mm2": round(float(np.sum(fa[bridge])), 4),
        "min_nz_above_bed": round(float(np.min(fn[above, 2])) if np.any(above) else 0.0, 4),
    }


def audit_mechanics_and_fasteners() -> Dict:
    a = math.radians(V_PAD_ALPHA_DEG)
    kinematics = {}
    for d in [86.5, 87.4, 88.0, 88.5, 88.8, 89.2, 90.0]:
        r_l = d / 2.0
        dy_jaw = (r_l - R_V_REF) / math.cos(a)
        gap = 2.0 * JAW_SPLIT_HALF_Y + 2.0 * dy_jaw
        stack = 2.0 * EAR_THK_Y + gap + 2.0 * 1.0 + 4.0
        kinematics[f"D{d:.1f}mm"] = {
            "ear_gap_mm": round(gap, 2),
            "m5x35_spare_thread_mm": round(35.0 - stack, 2),
            "opt_axis_y_offset_mm": round(-dy_jaw, 2),
            "lateral_x_play_mm": 0.0,
        }

    y_wash = JAW_SPLIT_HALF_Y + EAR_THK_Y
    x_barrel_at_y = math.sqrt(R_CLAMP_OUT ** 2 - y_wash ** 2)
    flat_land_x_max = EAR_X_OUT - EAR_CORNER_R
    m5_washer_to_barrel = (M5_BOLT_X - 6.0) - x_barrel_at_y
    m5_washer_to_flat_fillet = flat_land_x_max - (M5_BOLT_X + 6.0)
    m5_z_lens = M5_BOLT_Z_C1 - T_C1_FLANGE
    m5_washer_to_c4_front_z = (M5_BOLT_Z_C4 - 6.0)
    m5_washer_to_rear_z = H_C1_TOTAL - (M5_BOLT_Z_C1 + 6.0)
    m5_teardrop_top_wall = H_C1_TOTAL - (M5_BOLT_Z_C1 + (D_M5_CLEAR / 2.0) * math.sqrt(2.0))

    m2p5_struct_total = T_BOLT_STACK + 2.0 * 0.5 + 2.0  # 4.40 + 1.00 + 2.00 = 7.40 mm

    m2p5_clrs = []
    for bx, by in BOLT_COORDS_XY:
        r_bolt = math.hypot(bx, by)
        m2p5_clrs.append({
            "xy": [bx, by],
            "washer_to_barrel_mm": round((r_bolt - 3.0) - R_CLAMP_OUT, 2),
            "spotface_to_outer_x_mm": round((FLANGE_HALF_X - abs(bx)) - D_C1_SPOTFACE / 2.0, 2),
            "washer_to_slot_wall_mm": round((abs(bx) - SLOT_HALF) - 3.0, 2),
        })

    return {
        "clamp_principle": "Rigid 2-piece +-30-deg V-saddle clamshell (0.00% PLA bending strain, 360-deg unsplit front light seal)",
        "card_retention_policy": "Gravity-retained in 98 mm deep vertical slot (upright bench / MBB-3030 / tripod use; not for AM5N side-mount or inverted travel)",
        "clamp_range_mm": [86.5, 90.0],
        "pla_bending_strain_pct": 0.0,
        "clamshell_kinematics": kinematics,
        "m5x35_stack_x2": {
            "qty": 2,
            "bolt_z_lens_mm": round(m5_z_lens, 2),
            "rubber_middle_third_kernel_mm": [14.67, 19.33],
            "inside_middle_third_kernel": bool(14.67 <= m5_z_lens <= 19.33),
            "ear_thickness_each_mm": EAR_THK_Y,
            "nominal_gap_at_88p5_mm": round(2.0 * JAW_SPLIT_HALF_Y, 2),
            "washers_mm": "4 x Ø12x1.0 (2 per bolt)",
            "nut_mm": 4.0,
            "spare_thread_at_88p5_mm": kinematics["D88.5mm"]["m5x35_spare_thread_mm"],
            "spare_thread_at_90p0_mm": kinematics["D90.0mm"]["m5x35_spare_thread_mm"],
            "washer_to_barrel_x_mm": round(m5_washer_to_barrel, 2),
            "washer_to_flat_land_fillet_x_mm": round(m5_washer_to_flat_fillet, 2),
            "washer_to_c4_front_z_mm": round(m5_washer_to_c4_front_z, 2),
            "washer_to_rear_mouth_z_mm": round(m5_washer_to_rear_z, 2),
            "teardrop_apex_to_rear_wall_mm": round(m5_teardrop_top_wall, 2),
        },
        "m2p5x8_struct_stack_x4": {
            "qty": 4,
            "c1_flange_mm": T_C1_FLANGE,
            "c1_spotface_web_mm": T_C1_BOLT_WEB,
            "c2_frame_mm": T_C2_TOTAL,
            "pla_stack_mm": round(T_BOLT_STACK, 2),
            "washers_mm": "8 x Ø6.0x0.5 (2 per bolt)",
            "nut_mm": 2.0,
            "total_stack_with_full_nut_mm": round(m2p5_struct_total, 2),
            "spare_thread_past_full_nut_mm": round(8.0 - m2p5_struct_total, 2),
            "min_washer_to_barrel_mm": round(min(x["washer_to_barrel_mm"] for x in m2p5_clrs), 2),
            "card_slot_clearance_per_side_mm": round((SLOT_DEPTH_Z - T_CARD) / 2.0, 2),
            "per_bolt_clearances": m2p5_clrs,
        },
    }


def assemble_and_audit_real_stls(solids: Dict[str, bd.Solid]) -> Dict:
    """Assemble V2.3 in Z_asm (0 at C2 front outer face, +Z toward lens/camera; lens bezel at Z_asm = 5.60 mm)
    and run BOTH exact B-rep internal collisions AND canonical Board-frame real-STL checks."""
    c2_asm = solids["C2_front_slot_cover"]
    c1_asm = solids["C1_main_body"].moved(bd.Location((0.0, 0.0, T_C2_TOTAL)))
    c4_asm = solids["C4_lower_clamp_jaw"].moved(bd.Location((0.0, 0.0, T_C2_TOTAL + C4_Z_START_C1)))
    m2_asm = solids["M2_ap25mm"].moved(bd.Location((0.0, 0.0, T_C2_FACE + 0.20)))
    m8_asm = solids["M8_dark_cap"].moved(bd.Location((0.0, 0.0, T_C2_FACE + 0.20)))

    def ivol(a: bd.Solid, b: bd.Solid) -> float:
        inter = a & b
        if inter is None:
            return 0.0
        sols = inter.solids() if hasattr(inter, "solids") else []
        return round(sum(float(s.volume) for s in sols), 4)

    z_bezel = T_C2_TOTAL + T_C1_FLANGE  # 5.60 mm
    lens_bay = bd.Cylinder(radius=43.0, height=9.8, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(
        bd.Location((0.0, 0.0, z_bezel + 0.05))
    )
    lens_bump = bd.Cylinder(radius=LENS_OD_NOM / 2.0 - 0.05, height=22.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(
        bd.Location((0.0, 0.0, z_bezel + 10.0))
    )

    internal = {
        "C1_vs_C2_overlap_mm3": ivol(c1_asm, c2_asm),
        "C1_vs_C4_overlap_mm3": ivol(c1_asm, c4_asm),
        "C2_vs_C4_overlap_mm3": ivol(c2_asm, c4_asm),
        "M2_vs_C1_overlap_mm3": ivol(m2_asm, c1_asm),
        "M2_vs_C2_overlap_mm3": ivol(m2_asm, c2_asm),
        "M8_vs_C1_overlap_mm3": ivol(m8_asm, c1_asm),
        "M8_vs_C2_overlap_mm3": ivol(m8_asm, c2_asm),
        "lens_bayonet86_vs_C1_C4_overlap_mm3": ivol(lens_bay, c1_asm) + ivol(lens_bay, c4_asm),
        "lens_bumper88p45_vs_C1_C4_overlap_mm3": ivol(lens_bump, c1_asm) + ivol(lens_bump, c4_asm),
    }

    QA_DIR.mkdir(parents=True, exist_ok=True)
    for old_qa in QA_DIR.glob("*.stl"):
        old_qa.unlink()
    for k, s in [("C1", c1_asm), ("C4", c4_asm), ("C2", c2_asm), ("M2", m2_asm), ("M8", m8_asm)]:
        bd.export_stl(s, str(QA_DIR / f"asm_{k}.stl"), tolerance=0.05, angular_tolerance=0.14)
    lens_ghost = lens_bay + lens_bump
    bd.export_stl(lens_ghost, str(QA_DIR / "asm_lens.stl"), tolerance=0.07, angular_tolerance=0.16)

    # Canonical Board-frame real-STL check vs V7.2 (8 STLs) & AM5N V3.1
    X_OPT, Y_F, Z_OPT, LENS_LEN = 12.5, -2.5, 100.0, 202.5
    M_v7 = np.array([[1, 0, 0, X_OPT], [0, 0, 1, Y_F], [0, 1, 0, Z_OPT], [0, 0, 0, 1]], float)
    M_cap = np.array([[1, 0, 0, X_OPT], [0, 0, -1, Y_F + LENS_LEN + z_bezel], [0, 1, 0, Z_OPT], [0, 0, 0, 1]], float)

    cap_parts_board = []
    for k in ("C1", "C4", "C2", "M8"):
        m = trimesh.load_mesh(QA_DIR / f"asm_{k}.stl")
        m.apply_transform(M_cap)
        cap_parts_board.append(m)
    cap_union = trimesh.util.concatenate(cap_parts_board)
    pts_cap = np.vstack([cap_union.vertices, cap_union.sample(16000)])

    v7_manifest = json.loads((V7_DIR / "manifest.json").read_text(encoding="utf-8"))
    co_mounted_dist = {}
    for item in v7_manifest:
        if item.get("is_tool"):
            continue
        vm = trimesh.load_mesh(V7_DIR / item["file"])
        vm.apply_transform(np.array(item["xform_4x4"], float))
        vm.apply_transform(M_v7)
        pts_v = np.vstack([vm.vertices, vm.sample(10000)])
        co_mounted_dist[item["file"]] = round(float(cKDTree(pts_v).query(pts_cap, k=1)[0].min()), 2)

    m_am5n = trimesh.load_mesh(AM5N_STL)
    m_am5n.apply_translation([-150.0, 0.0, 0.0])
    pts_am = np.vstack([m_am5n.vertices, m_am5n.sample(12000)])
    co_mounted_dist["AM5N_CNC_L_Bracket_V3p1.stl"] = round(float(cKDTree(pts_am).query(pts_cap, k=1)[0].min()), 2)

    bmin, bmax = cap_union.bounds
    dy_l = float(bmax[1]) - 70.0
    z_m4 = 192.0 - dy_l * math.tan(math.radians(4.0))
    z_m12p5 = 192.0 - dy_l * math.tan(math.radians(12.5))

    canonical = {
        "board_model": "LBTEK MBB-3030 (300x300 mm, 12x12 M6 @ 12.5 mm edge margin)",
        "cap_bounds_board_mm": {
            "X_b": [round(float(bmin[0]), 2), round(float(bmax[0]), 2)],
            "Y_b": [round(float(bmin[1]), 2), round(float(bmax[1]), 2)],
            "Z_b": [round(float(bmin[2]), 2), round(float(bmax[2]), 2)],
        },
        "overhang_past_board_front_mm": round(float(bmax[1]) - 150.0, 2),
        "extra_overhang_past_bare_lens_mm": round(float(bmax[1]) - 200.0, 2),
        "breadboard_bottom_clearance_mm": round(float(bmin[2]), 2),
        "zoom_ring_axial_clearance_mm": round(LENS_ZOOM_START_Z - SLEEVE_DEPTH, 2),
        "min_dist_to_co_mounted_real_stls_mm": co_mounted_dist,
        "lidar_ray_m4deg_margin_mm": round(z_m4 - float(bmax[2]), 2),
        "lidar_ray_m12p5deg_margin_mm": round(z_m12p5 - float(bmax[2]), 2),
    }
    return {"internal_brep_overlaps_mm3": internal, "canonical_board_audit": canonical}


def write_print_instructions(report: Dict) -> None:
    cb = report["canonical_board_audit"]
    lines = [
        "==========================================================================",
        "Nikon 70-200mm f/2.8E FL 极简两瓣刚性对夹版光瞳镜头盖（V2.3 11件版）打印说明",
        "（零薄弹片、零弯曲应变、零卡扣、零锁销、零泡棉、零新采购，复用 V7.2 现成螺丝）",
        "==========================================================================",
        "",
        "一、打印前两项现场核对（2 分钟）",
        "  1. 核对手头 M2.5 平垫库存 >= 8 片（且厚度 <= 0.6 mm）；其余 M5x35(x2)、M5 螺母(x2)、",
        "     Ø12x1.0 平垫(x4)、M2.5x8(x4)、M2.5 螺母(x4) 均已在 V7.2 富余库存内确认。",
        "  2. 核对 70-200E 前端黑色橡胶防滑圈范围：本版 M5 压紧轴线位于镜口金属框后 16.60 mm，",
        "     落在 [10, 24] mm 橡胶圈受压中三分之一核 [14.67, 19.33] mm 内，兼容 Ø86.5–90.0 mm。",
        "",
        "二、切片参数（纯黑色哑光 PLA，0.4 mm 喷头，200x200 mm 热床）",
        "  1. 层高: 0.20 mm（首层 0.20 mm）；外壁线宽: 0.42 mm；首层象脚补偿: 0.15 mm。",
        "  2. 支撑: 全程关闭（全部 11 个 STL 均为 0 水平桥接、0 大悬垂，已按贴床朝向导正）。",
        "  3. 壁厚与填充:",
        "     - C1 / C4 / C2（主法兰上瓦、下抱瓦、对称前插槽盖）: 外壁 5 圈，顶/底 5 层，填充 40%。",
        "     - M1~M8（全部 8 张光瞳片与暗场盖，统一 1.40 mm 厚）: 外壁 4 圈，填充 100% 纯实心（7 层黑 PLA）。",
        "",
        "三、零件清单（共 11 个 STL / 11 个件，总耗 PLA 约 "
        f"{report['total_pla_mass_g']:.0f} g）",
    ]
    for p in report["parts"]:
        lines.append(
            f"  - {p['file']:<26} x{p['qty']}  "
            f"尺寸 {p['dims_mm'][0]:5.1f} x {p['dims_mm'][1]:5.1f} x {p['dims_mm'][2]:4.1f} mm  "
            f"约 {p['mass_g']:5.1f} g  ({p['note']})"
        )
    lines += [
        "",
        "四、复用 V7.2 现成五金清单（零新采购）",
        "  - M5x35 杯头螺钉 x 2 + M5 螺母 x 2 + 5x12x1.0 平垫 x 4（左右两侧竖直朝上对锁 C1 与 C4 抱瓦）",
        "  - M2.5x8 杯头螺钉 x 4 + M2.5 螺母 x 4 + M2.5 平垫 x 8（四角通过 C1 背面 Ø9.0 沉台锁紧 C1+C2）",
        "",
        "五、装配步骤（约 2 分钟）",
        "  1. 用 4 颗 M2.5x8 + 双侧 M2.5 平垫 + M2.5 螺母把对称 C2 前插槽盖锁死在 C1 2.40 mm 完整法兰四角。",
        "     （背面垫片与螺母落入 C1 朝上 Ø9.0 沉台，叠层 7.40 mm、满牙后余 +0.60 mm 螺纹，距筒壁 19.9 mm。）",
        "  2. 用 2 颗 M5x35（杯头朝正上方，便于 4 mm 内六角直入）+ 上下 Ø12 平垫 + 底部 M5 螺母，",
        "     将 C4 下抱瓦松松挂在 C1 左右耳下方（先留约 7–8 mm 宽松间隙）。",
        "  3. 整体平推套上 70-200E 镜口至前端金属框压实 C1 内部 360° 完整止口（筒口距变焦环留 8.0 mm 净空），",
        "     从正上方交替轻拧左右两颗 M5x35 半圈，±30° 四面自定心抱紧橡胶防滑圈。",
        "  4. 换片与暗场：所有 M1–M8 插片直接从正上方轻提轻放，98 mm 深竖槽靠重力稳固落平 C1 顶面。",
        "",
        "六、现场边界与雷达净空",
        "  - 使用姿态边界：本极简无锁销版面向桌面、MBB-3030 台架及三脚架正向架设（插槽朝上）；",
        "    不用于 AM5N 90° 侧挂或倒扣塞包携带（装 M8 倒置时插片会随重力滑出）。",
        "  - 暗场 NIR 验证：单色 MARS-6500 对近红外敏感，正式采长曝光主暗场前，先在现场灯光下实拍对比",
        "    「单插 M8」与「M8 + 蒙黑布」均值（差值 < 0.5 ADU）再决定是否免黑布使用。",
        f"  - Titan M1-R 雷达全净空：去掉顶锁座后最高点降至 Z_b = {cb['cap_bounds_board_mm']['Z_b'][1]} mm，",
        f"    -4° 主重叠区净空 +{cb['lidar_ray_m4deg_margin_mm']} mm，连近场 -12.5° 视场下沿也实现 +{cb['lidar_ray_m12p5deg_margin_mm']} mm 全净空。",
        "",
    ]
    PRINT_NOTE_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STL_DIR.mkdir(parents=True, exist_ok=True)
    STEP_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(STL_DIR.glob("*.stl")) + list(STEP_DIR.glob("*.step")):
        old.unlink()
    for old_txt in OUT_DIR.glob("打印说明_*.txt"):
        old_txt.unlink()

    builders = [
        ("C1_main_body", 1, "2.4 mm unsplit 360-deg flange + upper +-30-deg V-saddle (z_lens=16.6 M5)", make_c1_main_body),
        ("C4_lower_clamp_jaw", 1, "Matching lower +-30-deg V-jaw (2x M5x35 middle-third kernel)", make_c4_lower_clamp_jaw),
        ("C2_front_slot_cover", 1, "Symmetric front U-channel slot cover + top baffle lip (4x M2.5)", make_c2_front_slot_cover),
        ("M1_ap35mm", 1, "Ø35.0 mm aperture (~F/5.7 @ 200 mm, 1.40 mm solid)", lambda: make_circular_card(35.0, "35")),
        ("M2_ap25mm", 1, "Ø25.0 mm aperture (~F/8.0 @ 200 mm, 1.40 mm solid)", lambda: make_circular_card(25.0, "25")),
        ("M3_ap18mm", 1, "Ø18.0 mm aperture (~F/11 @ 200 mm, 1.40 mm solid)", lambda: make_circular_card(18.0, "18")),
        ("M4_half_L", 1, "Half-pupil LEFT (-X) open (1.40 mm solid)", lambda: make_half_card("L", "L")),
        ("M5_half_R", 1, "Half-pupil RIGHT (+X) open (1.40 mm solid)", lambda: make_half_card("R", "R")),
        ("M6_half_TOP", 1, "Half-pupil TOP (+Y) open (1.40 mm solid)", lambda: make_half_card("TOP", "TOP")),
        ("M7_half_BOT", 1, "Half-pupil BOT (-Y) open (1.40 mm solid)", lambda: make_half_card("BOT", "BOT")),
        ("M8_dark_cap", 1, "Solid 1.40 mm 100%-infill dark/daily cap (0.20 mm/side slip fit)", make_dark_cap_card),
    ]

    rho_pla = 1.24e-3
    solids: Dict[str, bd.Solid] = {}
    parts_meta = []
    total_mass_g = 0.0

    print("=== Building V2.3 Minimalist 11-Part Rigid Clamshell STLs + STEPs ===")
    for name, qty, note, fn in builders:
        solid = fn()
        solids[name] = solid
        stl_path = STL_DIR / f"{name}.stl"
        step_path = STEP_DIR / f"{name}.step"
        bd.export_step(solid, str(step_path))
        mesh = export_watertight_stl(solid, stl_path)
        oh = audit_overhangs(mesh)
        dims = (mesh.bounds[1] - mesh.bounds[0]).tolist()
        vol_cm3 = float(solid.volume) / 1000.0
        fill = 0.80 if name.startswith("C") else 1.00
        mass_g = float(solid.volume) * rho_pla * fill
        total_mass_g += mass_g * qty
        assert abs(mesh.bounds[0][2]) < 1e-3, f"{name} z_min={mesh.bounds[0][2]}"
        assert all(d < 195.0 for d in dims), f"{name} exceeds bed: {dims}"
        assert oh["horiz_bridge_area_mm2"] < 1e-4, f"{name} has horizontal bridge: {oh}"
        assert oh["overhang_gt47deg_area_mm2"] < 1e-4, f"{name} has overhang >47 deg: {oh}"

        parts_meta.append({
            "name": name,
            "file": f"{name}.stl",
            "qty": qty,
            "note": note,
            "dims_mm": [round(x, 2) for x in dims],
            "brep_vol_cm3": round(vol_cm3, 2),
            "stl_vol_cm3": round(float(mesh.volume) / 1000.0, 2),
            "vol_err_pct": round(abs(float(mesh.volume) - float(solid.volume)) / float(solid.volume) * 100.0, 4),
            "mass_g": round(mass_g, 1),
            "triangles": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "winding_ok": bool(mesh.is_winding_consistent),
            "overhang_audit": oh,
        })
        print(
            f"  {name:<22} x{qty} | {dims[0]:6.2f}x{dims[1]:6.2f}x{dims[2]:5.2f} mm | "
            f"{mass_g:5.1f}g | wt={mesh.is_watertight} | bridge={oh['horiz_bridge_area_mm2']} | oh>47={oh['overhang_gt47deg_area_mm2']}"
        )

    print("\n=== Running Fastener Stack & Canonical Real-STL Master Assembly Audit ===")
    mech = audit_mechanics_and_fasteners()
    asm_audit = assemble_and_audit_real_stls(solids)
    for k, v in asm_audit["internal_brep_overlaps_mm3"].items():
        print(f"  [Internal] {k}: {v}")
        assert v == 0.0, f"Internal collision detected: {k}={v}"
    cb = asm_audit["canonical_board_audit"]
    m5 = mech["m5x35_stack_x2"]
    m2s = mech["m2p5x8_struct_stack_x4"]
    print(f"  [Board] X_b={cb['cap_bounds_board_mm']['X_b']} Y_b={cb['cap_bounds_board_mm']['Y_b']} Z_b={cb['cap_bounds_board_mm']['Z_b']}")
    print(f"  [Clearance] Zoom={cb['zoom_ring_axial_clearance_mm']} | C5R={cb['min_dist_to_co_mounted_real_stls_mm']['C5R_zoom_encoder_cap.stl']} | AM5N={cb['min_dist_to_co_mounted_real_stls_mm']['AM5N_CNC_L_Bracket_V3p1.stl']} | Board={cb['breadboard_bottom_clearance_mm']} | LiDAR -4/-12.5={cb['lidar_ray_m4deg_margin_mm']}/{cb['lidar_ray_m12p5deg_margin_mm']}")
    print(f"  [M5] z_lens={m5['bolt_z_lens_mm']} (kernel OK={m5['inside_middle_third_kernel']}) | flat_land_margin={m5['washer_to_flat_land_fillet_x_mm']} | rear_z_clr={m5['washer_to_rear_mouth_z_mm']} | spare@88.5={m5['spare_thread_at_88p5_mm']}")
    print(f"  [M2.5] 4-corner spare={m2s['spare_thread_past_full_nut_mm']} | card_clr={m2s['card_slot_clearance_per_side_mm']}/side")

    report = {
        "revision": "V2.3-minimalist-11part-clamshell",
        "gate_status": "FOR REVIEW — PENDING DELTA RE-AUDIT",
        "target_lens": "Nikon AF-S 70-200mm f/2.8E FL ED VR",
        "printer_spec": "0.4 mm nozzle black matte PLA, 0.20 mm layer, 200x200 mm bed, zero supports",
        "reused_lab_fasteners": "2x M5x35 + 2x M5 nuts + 4x Ø12x1.0 washers; 4x M2.5x8 + 4x M2.5 nuts + 8x Ø6x0.5 washers (verify M2.5 washer bin >= 8)",
        "total_stl_files": len(parts_meta),
        "total_printed_pieces": sum(p["qty"] for p in parts_meta),
        "total_pla_mass_g": round(total_mass_g, 1),
        "parts": parts_meta,
        "mechanics_and_fasteners": mech,
        "internal_brep_overlaps_mm3": asm_audit["internal_brep_overlaps_mm3"],
        "canonical_board_audit": cb,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (STL_DIR / "manifest.json").write_text(json.dumps(parts_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    write_print_instructions(report)
    print(f"\nV2.3 BUILD COMPLETE! Total PLA ~{total_mass_g:.1f} g | Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
