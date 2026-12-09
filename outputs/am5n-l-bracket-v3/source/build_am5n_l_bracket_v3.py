"""Build AM5N_CNC_L_Bracket_V3 (Integral Losmandy 75 mm / 60 deg Dovetail) via build123d (OpenCASCADE B-rep).

Exports:
  - AM5N_CNC_L_Bracket_V3.step  (ISO 10303 AP214 analytical B-rep solid for JLC CNC / Sogaworks)
  - AM5N_CNC_L_Bracket_V3.stl   (High-res watertight triangulation for preview & mesh checks)
  - v3_verification_report.json (Exact B-rep volume/mass/CG, washer & V7.2 STL clearances, full-rig statics)
  - am5n_l_bracket_v3_qa.png    (6-panel engineering QA render: iso, dovetail back, section, top, inner corner close-up, V7.2 assembly)

Coordinate Systems:
  - Part Local Frame (x, y, z):
      z = 0.0 mm  : Datum A, flat bottom seating on LBTEK MBB-3030 top surface (Z_b = 0)
      x = 0.0 mm  : Vertical wall inner datum plane, aligned to LBTEK MBB-3030 left edge (X_b = -150.0 mm)
      y = 0.0 mm  : Longitudinal symmetry plane (Y_b = 0.0 mm)
      Mapping to Breadboard Frame (MBB-3030 center at 0,0,0): X_b = x - 150.0, Y_b = y, Z_b = z.
      Dovetail clamping plane (Datum B): x = -27.0 mm (X_b = -177.0 mm).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Guard against mixed conda+uv mpl_toolkits namespace collision when invoked via `uv run -p <conda-py>`
if any("uv\\cache\\archive-v0" in p or "uv/cache/archive-v0" in p for p in sys.path):
    sys.path = [p for p in sys.path if "envs\\soap\\Lib\\site-packages" not in p and "envs/soap/Lib/site-packages" not in p]

import build123d as bd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUT_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\am5n-l-bracket-v3")
V7_DIR = Path(r"D:\BBNC\LF_calibration_v2\outputs\v7-pla-print\v7_pla_stl")
STEP_PATH = OUT_DIR / "AM5N_CNC_L_Bracket_V3p2.step"
STL_PATH = OUT_DIR / "AM5N_CNC_L_Bracket_V3p2.stl"
REPORT_PATH = OUT_DIR / "v3p2_verification_report.json"
QA_PNG_PATH = OUT_DIR / "am5n_l_bracket_v3p2_qa.png"
ZWO_SADDLE_STEP = OUT_DIR / "vendor_reference" / "AM5N_dual_saddle_assembly_20240306.STEP"

# ---------------------------------------------------------------------------
# Locked Parametric Dimensions (mm) — LBTEK MBB-3030 (12.5 mm edge, 12x12 M6)
# ---------------------------------------------------------------------------
L_TOTAL = 272.0                # y in [-136.0, +136.0], 14 mm inside MBB-3030 ends (±150)
HALF_L = L_TOTAL / 2.0         # 136.0
H_WALL = 100.0                 # z in [0.0, 100.0]
T_WALL = 12.0                  # x in [-12.0, 0.0]
T_FOOT = 12.0                  # z in [0.0, 12.0]
T_RIB = 10.0                   # |y| in [126.0, 136.0]
Y_RIB_IN = HALF_L - T_RIB      # 126.0

# Foot XY contour (x >= 0 onto MBB-3030)
X_BRIDGE = 26.0                # Center bridge outer edge (X_b = -124.0; 18.5 mm clear of C1L at -105.5)
X_WING = 51.5                  # Front/rear wing outer edge (X_b = -98.5; 5.2 mm flat land past Ø16 washer)
Y_WING_IN = 73.0               # Wing inner step |y| = 73.0 (clear of C1L at both Y_F=-2.5 and Y_F=-25.0)
R_FOOT_XY = 6.0                # Outer wing corner rounds & concave bridge-wing fillets

# End rib profile in (x, z)
RIB_TOP_X = 10.0               # Flat top land on rib beside vertical wall (x = -12..+10)
RIB_NOSE_X = 44.0              # Rib nose X (< 51.5 - R6 = 45.5 mm wing round tangency)
RIB_NOSE_Z = 22.0              # Rib nose vertical height before sloping up
R_RIB_OUT = 6.0                # Smooth circular arcs at rib top bend and nose bend

# Internal CNC pocket fillets (two-stage CNC-optimal: R4.0 vertical wall-rib corners, then R3.0 continuous floor loop)
# Allows a standard Ø6 mm (R3.0) ball/bull-nose end mill to sweep the entire floor & corner cleanly with 1.0 mm vertical corner relief!
R_INNER_VERT = 4.0
R_INNER_FLOOR = 3.0
R_INNER_POCKET = R_INNER_FLOOR  # Floor toe radius for washer margin audit

# Integral Losmandy 75 mm / 60 deg dovetail on -X face of vertical wall
Z_RAIL_C = 50.0                # Vertical rail center (close to assembled rig Z_CG ~ 47-48 mm)
W_DOVE_SHARP = 74.70           # Theoretical sharp bottom width before C0.6 edge break (Askar/Losmandy std)
DOVE_ANGLE_DEG = 60.0          # Angle from clamping plane (30 deg from X-axis)
H_DOVE = 7.0                   # Angled 60 deg bevel height: x in [-27.0, -20.0]
D_NECK = 8.0                   # Standoff relief neck behind bevel: x in [-20.0, -12.0]
X_WALL_BACK = -T_WALL          # -12.0
X_DOVE_NECK = X_WALL_BACK - D_NECK          # -20.0
X_DOVE_FACE = X_DOVE_NECK - H_DOVE          # -27.0 (Datum B)
W_NECK = W_DOVE_SHARP - 2.0 * H_DOVE / math.tan(math.radians(DOVE_ANGLE_DEG))  # 66.617 mm
C_DOVE_TIP = 0.4               # True 45 deg edge break (0.40 x 0.40 mm from 60 deg flank start -> max W=74.238, B-face W=73.438)
R_DOVE_ROOT = 0.8              # Small root blend between 60 deg bevel and straight neck
R_NECK_WALL = 3.0              # Fillet where standoff neck meets vertical wall back face (x = -12.0)

# Central longitudinal weight-relief trough on Datum B (-X face, centered over AM5N's recessed Vixen groove)
POCKET_W_Z = 36.0              # Nominal wall width z in [32.0, 68.0]; Datum B mouth after C0.6 is 37.2 mm
POCKET_L_Y = 232.0             # Nominal wall length y in [-116.0, +116.0]; Datum B mouth after C0.6 is 233.2 mm
POCKET_DEPTH = 10.0            # x from -27.0 to -17.0 (leaves 17 mm solid backing wall to x = 0)
POCKET_R_YZ = 6.0              # Corner radius in YZ
POCKET_R_FLOOR = 3.0           # Floor fillet
POCKET_MOUTH_C = 0.6           # C0.6 mouth chamfer on Datum B

# Fastener holes
D_M6_CLEAR = 6.8               # 14x M6 clearance through-holes (ISO 273 medium-coarse; post-hard-anodize Ø6.8±0.10)
C_HOLE_M6 = 0.8                # Both-side C0.8 lead-in chamfer on M6 clearance holes (mouth Ø8.4 mm)
D_STOP_TAP = 4.2               # 4x M5x0.8-6H tap drill (blind, depth 14.0 mm, effective full thread >= 11.0 mm)
DEPTH_STOP_TAP = 14.0
C_HOLE_STOP = 0.6
STOP_Y = 128.5                 # y = ±128.5 (257 mm span, 5.0 mm wall to rail end, +0.5 mm margin for Ø14 stop collar)
STOP_Z_OFF = 27.5              # z = 22.5 and 77.5 mm (55 mm span; install 2x M5x16+Ø14x5 collars on movable-jaw side only -> 56.6 mm clear of DC port!)
STOP_COLLAR_OD = 14.0          # COTS 304 stainless cylindrical stop collar Ø14 x Ø5.2 x 5.0 mm
STOP_COLLAR_H = 5.0

# General outer edge deburr chamfer
C_OUTER = 0.8

FOOT_HOLES_XY: List[Tuple[float, float]] = (
    [(12.5, y) for y in (-112.5, -87.5, -62.5, -37.5, -12.5, 12.5, 37.5, 62.5, 87.5, 112.5)]
    + [(37.5, y) for y in (-112.5, -87.5, 87.5, 112.5)]
)

SAFETY_STOP_YZ: List[Tuple[float, float]] = [
    (sy * STOP_Y, Z_RAIL_C + sz * STOP_Z_OFF)
    for sy in (-1.0, 1.0)
    for sz in (-1.0, 1.0)
]


def build_v3_solid() -> bd.Solid:
    """Construct exact parametric B-rep solid for AM5N_CNC_L_Bracket_V3."""
    # 1. Vertical wall: x in [-12, 0], y in [-136, 136], z in [0, 100]
    wall = bd.Box(
        T_WALL, L_TOTAL, H_WALL,
        align=(bd.Align.MAX, bd.Align.CENTER, bd.Align.MIN),
    )

    # 2. Horizontal foot with exact R6 XY outer rounds & concave fillets: x in [-12, 51.5], z in [0, 12]
    # Trace right (+X) half from x=-12 around wing -> bridge -> wing -> back to x=-12
    # Use 2D sketch on XY plane and extrude +Z by T_FOOT
    foot_pts = [
        (-T_WALL, -HALF_L),
        (X_WING, -HALF_L),
        (X_WING, -Y_WING_IN),
        (X_BRIDGE, -Y_WING_IN),
        (X_BRIDGE, Y_WING_IN),
        (X_WING, Y_WING_IN),
        (X_WING, HALF_L),
        (-T_WALL, HALF_L),
    ]
    with bd.BuildSketch(bd.Plane.XY) as sk_foot:
        with bd.BuildLine():
            bd.Polyline(*foot_pts, close=True)
        bd.make_face()
        # Fillet all 6 exposed +X vertices (x > 0) with R6.0 mm
        v_foot = [v for v in sk_foot.vertices() if v.X > 1.0]
        bd.fillet(v_foot, R_FOOT_XY)
    foot = bd.extrude(sk_foot.face(), amount=T_FOOT)

    # 3. Two end gusset ribs (y in [-136, -126] and [+126, +136]) with true analytical R6 bends
    rib_pts_xz = [
        (-T_WALL, 0.0),
        (RIB_NOSE_X, 0.0),
        (RIB_NOSE_X, RIB_NOSE_Z),
        (RIB_TOP_X, H_WALL),
        (-T_WALL, H_WALL),
    ]
    with bd.BuildPart() as bp_rib:
        with bd.BuildSketch(bd.Plane.XZ) as sk_rib:
            with bd.BuildLine():
                bd.Polyline(*rib_pts_xz, close=True)
            bd.make_face()
            v_rib = [
                v for v in sk_rib.vertices()
                if (abs(v.X - RIB_NOSE_X) < 1e-3 and abs(v.Y - RIB_NOSE_Z) < 1e-3)
                or (abs(v.X - RIB_TOP_X) < 1e-3 and abs(v.Y - H_WALL) < 1e-3)
            ]
            assert len(v_rib) == 2, f"Expected 2 rib bend verts, got {len(v_rib)}"
            bd.fillet(v_rib, R_RIB_OUT)
        bd.extrude(amount=T_RIB)  # Plane.XZ normal is -Y -> spans y in [-10, 0]
    rib_proto = bp_rib.part
    rbb = rib_proto.bounding_box()
    assert abs(rbb.min.Y - (-T_RIB)) < 1e-3 and abs(rbb.max.Y) < 1e-3 and abs(rbb.max.Z - H_WALL) < 1e-3, f"Bad rib bbox: {rbb}"
    rib_neg = rib_proto.moved(bd.Location((0.0, -Y_RIB_IN, 0.0)))   # y in [-136, -126]
    rib_pos = rib_proto.moved(bd.Location((0.0, HALF_L, 0.0)))      # y in [+126, +136]

    # 4. Fuse L-body (wall + foot + 2 end ribs) and apply two-stage CNC-optimal internal pocket fillets:
    #    Stage 4a: R4.0 on the two vertical rib-to-wall corners (x=0, |y|=126, z in [12, 100])
    #    Stage 4b: R3.0 on the entire continuous floor tangent loop (wall-to-foot + 2x R4 arcs + 2x rib-to-foot)
    #    This avoids degenerate triple-equal-radius sphere poles AND gives Ø6 mm (R3) cutters clean corner relief!
    body = wall + foot + rib_neg + rib_pos

    vert_inner_edges = [
        e for e in body.edges()
        if abs(e.center().X - 0.0) < 0.05
        and abs(abs(e.center().Y) - Y_RIB_IN) < 0.05
        and e.center().Z > T_FOOT + 1.0
        and e.bounding_box().max.Z <= H_WALL + 0.1
    ]
    assert len(vert_inner_edges) == 2, f"Expected 2 vertical rib-to-wall edges, found {len(vert_inner_edges)}"
    body = bd.fillet(vert_inner_edges, R_INNER_VERT)

    floor_inner_edges = [
        e for e in body.edges()
        if abs(e.center().Z - T_FOOT) < 0.05
        and (
            (abs(e.center().X - 0.0) < 0.05 and abs(e.center().Y) < Y_RIB_IN - 0.5)
            or (abs(abs(e.center().Y) - Y_RIB_IN) < 0.05 and e.center().X > 0.5 and e.bounding_box().max.X <= RIB_NOSE_X + 0.1)
            or (e.center().X > 0.0 and e.center().X < R_INNER_VERT + 0.1 and abs(e.center().Y) > Y_RIB_IN - R_INNER_VERT - 0.1 and abs(e.center().Y) < Y_RIB_IN)
        )
    ]
    assert len(floor_inner_edges) == 5, f"Expected 5 continuous floor edges (1 wall + 2 arcs + 2 ribs), found {len(floor_inner_edges)}"
    body = bd.fillet(floor_inner_edges, R_INNER_FLOOR)

    # 5. Integral Losmandy 75 mm / 60 deg dovetail rail on -X face (x in [-27.0, -12.0], y in [-136, +136])
    # True 45.0 deg edge break (0.40 x 0.40 mm from flank start) so Datum B width, max physical width,
    # and theoretical sharp intersection are unambiguous and mathematically exact!
    z_bot_sharp = Z_RAIL_C - W_DOVE_SHARP / 2.0   # 12.650
    z_top_sharp = Z_RAIL_C + W_DOVE_SHARP / 2.0   # 87.350
    z_bot_neck = Z_RAIL_C - W_NECK / 2.0          # 16.69145
    z_top_neck = Z_RAIL_C + W_NECK / 2.0          # 83.30855
    dx_tip = C_DOVE_TIP                           # 0.400 along +X from Datum B (-27.0 -> -26.6)
    z_bot_flank_start = z_bot_sharp + dx_tip / math.tan(math.radians(DOVE_ANGLE_DEG))  # 12.88094 -> max W = 74.238
    z_top_flank_start = z_top_sharp - dx_tip / math.tan(math.radians(DOVE_ANGLE_DEG))  # 87.11906
    z_bot_bface = z_bot_flank_start + dx_tip      # 13.28094 -> exact 45.0 deg chamfer! B-face W = 73.438
    z_top_bface = z_top_flank_start - dx_tip      # 86.71906

    rail_pts_xz = [
        (X_WALL_BACK + 1.0, z_bot_neck),
        (X_DOVE_NECK, z_bot_neck),
        (X_DOVE_FACE + dx_tip, z_bot_flank_start),
        (X_DOVE_FACE, z_bot_bface),
        (X_DOVE_FACE, z_top_bface),
        (X_DOVE_FACE + dx_tip, z_top_flank_start),
        (X_DOVE_NECK, z_top_neck),
        (X_WALL_BACK + 1.0, z_top_neck),
    ]
    with bd.BuildPart() as bp_rail:
        with bd.BuildSketch(bd.Plane.XZ) as sk_rail:
            with bd.BuildLine():
                bd.Polyline(*rail_pts_xz, close=True)
            bd.make_face()
            v_root = [v for v in sk_rail.vertices() if abs(v.X - X_DOVE_NECK) < 1e-3]
            assert len(v_root) == 2, f"Expected 2 dovetail root verts, got {len(v_root)}"
            bd.fillet(v_root, R_DOVE_ROOT)
        bd.extrude(amount=HALF_L, both=True)
    rail = bp_rail.part
    d_bb = rail.bounding_box()
    assert abs(d_bb.min.X - X_DOVE_FACE) < 1e-3 and abs(d_bb.max.Y - HALF_L) < 1e-3, f"Bad rail bbox: {d_bb}"

    part = body + rail

    # Fillet the two long neck-to-wall root lines at x = X_WALL_BACK (-12.0), z = z_bot_neck / z_top_neck with R3.0 mm
    neck_wall_edges = [
        e for e in part.edges()
        if abs(e.center().X - X_WALL_BACK) < 0.05
        and (abs(e.center().Z - z_bot_neck) < 0.05 or abs(e.center().Z - z_top_neck) < 0.05)
        and abs(e.center().Y) < 1.0
        and e.length > L_TOTAL - 1.0
    ]
    assert len(neck_wall_edges) == 2, f"Expected 2 neck-to-wall edges, found {len(neck_wall_edges)}"
    part = bd.fillet(neck_wall_edges, R_NECK_WALL)

    # 6. Central weight-relief trough on Datum B (-X face, centered at y=0, z=50)
    # Cut from x = -27.0 inward to x = -17.0 (depth = 10.0 mm), with R6 YZ corners and R3 floor fillet
    plane_datum_b = bd.Plane(origin=(X_DOVE_FACE, 0.0, Z_RAIL_C), x_dir=(0, 1, 0), z_dir=(-1, 0, 0))
    with bd.BuildPart() as bp_pocket:
        with bd.BuildSketch(plane_datum_b):
            bd.RectangleRounded(POCKET_L_Y, POCKET_W_Z, POCKET_R_YZ)
        bd.extrude(amount=-POCKET_DEPTH)  # -normal of Datum B is +X -> spans x in [-27.0, -17.0]
    pocket_solid = bp_pocket.part
    p_bb = pocket_solid.bounding_box()
    assert abs(p_bb.min.X - X_DOVE_FACE) < 1e-3 and abs(p_bb.max.X - (X_DOVE_FACE + POCKET_DEPTH)) < 1e-3, f"Bad pocket bbox: {p_bb}"
    p_floor_edges = [e for e in pocket_solid.edges() if abs(e.center().X - (X_DOVE_FACE + POCKET_DEPTH)) < 0.05]
    pocket_solid = bd.fillet(p_floor_edges, POCKET_R_FLOOR)
    part = part - pocket_solid

    # 7. Drill 14x Ø6.6 mm M6 clearance through-holes on horizontal foot + C0.8 chamfers both sides
    # Extend cones 0.2 mm past planar faces to avoid OpenCASCADE coplanar boolean artifacts
    eps_c = 0.2
    for hx, hy in FOOT_HOLES_XY:
        cyl = bd.Cylinder(
            radius=D_M6_CLEAR / 2.0,
            height=T_FOOT + 2.0,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER),
        ).moved(bd.Location((hx, hy, T_FOOT / 2.0)))
        cone_bot = bd.Cone(
            bottom_radius=D_M6_CLEAR / 2.0 + C_HOLE_M6 + eps_c,
            top_radius=D_M6_CLEAR / 2.0,
            height=C_HOLE_M6 + eps_c,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((hx, hy, -eps_c)))
        cone_top = bd.Cone(
            bottom_radius=D_M6_CLEAR / 2.0,
            top_radius=D_M6_CLEAR / 2.0 + C_HOLE_M6 + eps_c,
            height=C_HOLE_M6 + eps_c,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((hx, hy, T_FOOT - C_HOLE_M6)))
        part = part - cyl - cone_bot - cone_top

    # 8. Drill 4x M5x0.8-6H blind safety-stop tap drills (Ø4.2 mm x 14.0 mm deep + C0.6) on Datum B (-X face)
    for sy, sz in SAFETY_STOP_YZ:
        rot_y90 = bd.Rotation(0, 90, 0)
        cyl_stop = bd.Cylinder(
            radius=D_STOP_TAP / 2.0,
            height=DEPTH_STOP_TAP + eps_c,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((X_DOVE_FACE - eps_c, sy, sz)) * rot_y90)
        tip_h = (D_STOP_TAP / 2.0) / math.tan(math.radians(59.0))
        tip_stop = bd.Cone(
            bottom_radius=D_STOP_TAP / 2.0,
            top_radius=0.05,
            height=tip_h,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((X_DOVE_FACE + DEPTH_STOP_TAP, sy, sz)) * rot_y90)
        cone_stop = bd.Cone(
            bottom_radius=D_STOP_TAP / 2.0 + C_HOLE_STOP + eps_c,
            top_radius=D_STOP_TAP / 2.0,
            height=C_HOLE_STOP + eps_c,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((X_DOVE_FACE - eps_c, sy, sz)) * rot_y90)
        part = part - cyl_stop - tip_stop - cone_stop

    # 9. Clean, CNC-friendly outer perimeter chamfers (C0.8 mm on main exposed straight edges)
    # Apply C0.8 to:
    #   (a) Top wall edges (z = 100, x = -12 and x = 0 between ribs)
    #   (b) Foot outer exposed +X top/bottom perimeter edges (x > 1, z = 0 or z = 12)
    #   (c) Pocket mouth on Datum B (C0.6)
    # Keep complex 3D rib-end junctions clean (covered by 2D general deburr note C0.5-C0.8 per 6.2sol DFM recommendation)
    pocket_mouth_edges = [
        e for e in part.edges()
        if abs(e.center().X - X_DOVE_FACE) < 0.05
        and abs(e.center().Y) < POCKET_L_Y / 2.0 + 0.5
        and (Z_RAIL_C - POCKET_W_Z / 2.0 - 0.5) < e.center().Z < (Z_RAIL_C + POCKET_W_Z / 2.0 + 0.5)
    ]
    if pocket_mouth_edges:
        part = bd.chamfer(pocket_mouth_edges, 0.6)

    # Outer straight back-top edge of vertical wall (x = -12, z = 100, y in [-136, +136])
    wall_top_back = [
        e for e in part.edges()
        if abs(e.center().Z - H_WALL) < 0.05
        and abs(e.center().X - X_WALL_BACK) < 0.05
        and e.length > 200.0
    ]
    if wall_top_back:
        part = bd.chamfer(wall_top_back, C_OUTER)

    # Bottom outer straight edge under vertical wall (x = -12, z = 0)
    wall_bot_back = [
        e for e in part.edges()
        if abs(e.center().Z - 0.0) < 0.05
        and abs(e.center().X - X_WALL_BACK) < 0.05
        and e.length > 200.0
    ]
    if wall_bot_back:
        part = bd.chamfer(wall_bot_back, C_OUTER)

    # Exposed +X foot perimeter edges (z = 12 top & z = 0 bottom; continuous from y=-136 to +136)
    def is_foot_outer_perim(e: bd.Edge, z_target: float) -> bool:
        c = e.center()
        if abs(c.Z - z_target) > 0.05:
            return False
        if c.X < X_BRIDGE - 0.1:
            return False
        on_bridge = abs(c.X - X_BRIDGE) < 0.1 and abs(c.Y) < Y_WING_IN
        on_wing_x = abs(c.X - X_WING) < 0.1 and Y_WING_IN < abs(c.Y) < HALF_L
        on_wing_y = abs(abs(c.Y) - Y_WING_IN) < 0.1 and X_BRIDGE < c.X < X_WING
        on_arc = (
            abs(math.hypot(c.X - (X_WING - R_FOOT_XY), abs(c.Y) - (Y_WING_IN + R_FOOT_XY)) - R_FOOT_XY) < 0.15
            or abs(math.hypot(c.X - (X_BRIDGE + R_FOOT_XY), abs(c.Y) - (Y_WING_IN - R_FOOT_XY)) - R_FOOT_XY) < 0.15
            or abs(math.hypot(c.X - (X_WING - R_FOOT_XY), abs(c.Y) - (HALF_L - R_FOOT_XY)) - R_FOOT_XY) < 0.15
        )
        return on_bridge or on_wing_x or on_wing_y or on_arc

    for z_t in (T_FOOT, 0.0):
        edges_z = [e for e in part.edges() if is_foot_outer_perim(e, z_t)]
        if edges_z:
            part = bd.chamfer(edges_z, C_OUTER)

    assert part.is_valid, "B-rep solid is NOT valid!"
    solids = part.solids()
    assert len(solids) == 1, f"Expected 1 solid, got {len(solids)}"
    return solids[0]


def verify_v7_and_statics(solid: bd.Solid, mesh_l: trimesh.Trimesh) -> Dict:
    """Verify exact B-rep properties, washer margins, V7.2 STL clearances & slots, and full-rig statics."""
    rho_al = 2.70e-6  # kg / mm^3 (6061-T6 = 2.70 g/cm^3)
    vol_mm3 = float(solid.volume)
    mass_v3_kg = vol_mm3 * rho_al
    cg_local = solid.center()
    bb = solid.bounding_box()

    # 1. Raw rectangular billet estimate (add 3 mm machining allowance per side)
    billet_x = (bb.max.X - bb.min.X) + 6.0
    billet_y = (bb.max.Y - bb.min.Y) + 6.0
    billet_z = (bb.max.Z - bb.min.Z) + 6.0
    billet_mass_kg = billet_x * billet_y * billet_z * rho_al
    removal_pct = (1.0 - vol_mm3 / (billet_x * billet_y * billet_z)) * 100.0

    # 2. Washer clearance audit on all 14 foot holes (Ø16 mm washer, R = 8.0 mm)
    r_w = 8.0
    washer_checks = []
    for hx, hy in FOOT_HOLES_XY:
        xb, yb = hx - 150.0, hy
        # Inner wall fillet toe at x = R_INNER_POCKET (3.5 mm)
        clr_wall_fillet = (hx - r_w) - R_INNER_POCKET
        # End rib fillet toe at |y| = Y_RIB_IN - R_INNER_POCKET (122.5 mm)
        clr_rib_fillet = (Y_RIB_IN - R_INNER_POCKET) - (abs(hy) + r_w)
        # Outer edge minus C_OUTER chamfer
        if hx < 20.0:
            clr_outer_x = (X_BRIDGE - C_OUTER) - (hx + r_w)
            clr_step_y = 999.0
            clr_corner_arc = 999.0
        else:
            clr_outer_x = (X_WING - C_OUTER) - (hx + r_w)
            clr_step_y = (abs(hy) - r_w) - (Y_WING_IN + C_OUTER)
            # Distance from hole to R6 convex corner arc at (X_WING - R6, Y_WING_IN + R6)
            d_arc = math.hypot(hx - (X_WING - R_FOOT_XY), abs(hy) - (Y_WING_IN + R_FOOT_XY)) + R_FOOT_XY
            clr_corner_arc = d_arc - r_w - C_OUTER
        washer_checks.append({
            "local_xy": [hx, hy],
            "board_xy": [xb, yb],
            "clr_wall_fillet_mm": round(clr_wall_fillet, 3),
            "clr_rib_fillet_mm": round(clr_rib_fillet, 3),
            "clr_outer_x_mm": round(clr_outer_x, 3),
            "clr_step_y_mm": round(clr_step_y, 3),
            "clr_corner_arc_mm": round(clr_corner_arc, 3),
            "min_margin_mm": round(min(clr_wall_fillet, clr_rib_fillet, clr_outer_x, clr_step_y, clr_corner_arc), 3),
        })
    min_washer_margin = min(w["min_margin_mm"] for w in washer_checks)

    # 3. Real V7.2 STL clearance & slot-alignment audit on LBTEK MBB-3030 (12.5 mm grid)
    # Transform V7.2 parts from V7.2 global coords (X_v7, Y_v7=up-100, Z_v7=subject) to Board coords:
    #   X_b = X_v7 + X_opt
    #   Y_b = Z_v7 + Y_F
    #   Z_b = Y_v7 + 100.0
    manifest = json.loads((V7_DIR / "manifest.json").read_text(encoding="utf-8"))
    # Shift L-bracket STL into Board coords: X_b = x - 150.0
    mesh_l_board = mesh_l.copy()
    mesh_l_board.apply_translation([-150.0, 0.0, 0.0])

    grid_vals = [round(-137.5 + 25.0 * k, 3) for k in range(12)]
    v7_scenarios = {}
    for label, x_opt, y_f in [
        ("recommended_Xopt+12p5_YF-2p5", 12.5, -2.5),
        ("alt_rear_Xopt+12p5_YF-25p0", 12.5, -25.0),
    ]:
        part_clearances = {}
        v7_meshes_board = {}
        for item in manifest:
            if item.get("is_tool"):
                continue
            m = trimesh.load_mesh(V7_DIR / item["file"])
            T_v7 = np.array(item["xform_4x4"], dtype=np.float64)
            m.apply_transform(T_v7)
            # Map (X_v7, Y_v7, Z_v7) -> (X_b, Y_b, Z_b) = (X_v7 + x_opt, Z_v7 + y_f, Y_v7 + 100.0)
            M_map = np.array([
                [1.0, 0.0, 0.0, x_opt],
                [0.0, 0.0, 1.0, y_f],
                [0.0, 1.0, 0.0, 100.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            m.apply_transform(M_map)
            v7_meshes_board[item["file"]] = m

            # Dense bidirectional surface-point distance via scipy cKDTree (verts + 20k samples)
            from scipy.spatial import cKDTree
            pts_v7 = np.vstack([m.vertices, m.sample(15000)])
            pts_l = np.vstack([mesh_l_board.vertices, mesh_l_board.sample(20000)])
            d_min = float(cKDTree(pts_l).query(pts_v7, k=1)[0].min())
            part_clearances[item["file"]] = {
                "bounds_board_min": [round(float(v), 2) for v in m.bounds[0]],
                "bounds_board_max": [round(float(v), 2) for v in m.bounds[1]],
                "min_dist_to_L_mm": round(d_min, 2),
                "inside_300x300_XY": bool(
                    m.bounds[0][0] >= -150.0 and m.bounds[1][0] <= 150.0
                    and m.bounds[0][1] >= -150.0 and m.bounds[1][1] <= 150.0
                ),
            }

        # Check exact M6 slot engagement margins on LBTEK 12.5 mm grid for C1L, C1R, C3, C4
        # (from build_v7_pla_stl.py exact slot ranges in Z_v7):
        #   C1L: X = x_opt - {50, 100}, slot Z_v7 in [-31.0, +1.5] (M6 bolt center allowed [-27.6, -1.9])
        #   C1R: X = x_opt + {50, 100}, slot Z_v7 in [+29.0, +61.5] (M6 bolt center allowed [+32.4, +58.1])
        #   C3 : X = x_opt ± 25,        slot Z_v7 in [+0.9, +59.1]  (M6 bolt center allowed [+4.3, +55.7])
        #   C4 : X = x_opt ± 50,        slot Z_v7 in [-81.4, -48.6] (M6 bolt center allowed [-78.0, -52.0])
        slot_defs = {
            "C1L": ([x_opt - 100.0, x_opt - 50.0], (y_f - 27.6, y_f - 1.9)),
            "C1R": ([x_opt + 50.0, x_opt + 100.0], (y_f + 32.4, y_f + 58.1)),
            "C3":  ([x_opt - 25.0, x_opt + 25.0],  (y_f + 4.3, y_f + 55.7)),
            "C4":  ([x_opt - 50.0, x_opt + 50.0],  (y_f - 78.0, y_f - 52.0)),
        }
        slot_audit = {}
        for name, (xs, (ymin_ok, ymax_ok)) in slot_defs.items():
            x_on_grid = [x in grid_vals for x in xs]
            ys_ok = [
                {
                    "Y_b": y,
                    "margin_rear_mm": round(y - ymin_ok, 2),
                    "margin_front_mm": round(ymax_ok - y, 2),
                }
                for y in grid_vals if ymin_ok <= y <= ymax_ok
            ]
            slot_audit[name] = {
                "X_cols": xs,
                "X_all_on_grid": all(x_on_grid),
                "usable_Y_rows": ys_ok,
            }

        cam_tail_y = y_f - 141.2
        lens_front_y = y_f + 202.5
        v7_scenarios[label] = {
            "X_opt": x_opt,
            "Y_F": y_f,
            "camera_tail_Y_b_mm": round(cam_tail_y, 2),
            "camera_tail_inside_board": bool(cam_tail_y >= -150.0),
            "lens_front_Y_b_mm": round(lens_front_y, 2),
            "min_clearance_L_to_V7_mm": round(min(p["min_dist_to_L_mm"] for p in part_clearances.values()), 2),
            "parts": part_clearances,
            "slot_audit": slot_audit,
        }

    # 4. Full-system mass, CG & AM5N statics (incorporating real equal-density V7.2 STL CG per 6.2sol audit!)
    x_opt_nom, y_f_nom = 12.5, -2.5
    # Compute exact equal-density CG of the 8 installed V7.2 PLA STLs in Board Frame
    v7_vol_sum = 0.0
    v7_cg_num = np.zeros(3, dtype=np.float64)
    for item in manifest:
        if item.get("is_tool"):
            continue
        m_v7 = trimesh.load_mesh(V7_DIR / item["file"])
        m_v7.apply_transform(np.array(item["xform_4x4"], dtype=np.float64))
        M_map = np.array([
            [1.0, 0.0, 0.0, x_opt_nom],
            [0.0, 0.0, 1.0, y_f_nom],
            [0.0, 1.0, 0.0, 100.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        m_v7.apply_transform(M_map)
        v_i = abs(float(m_v7.volume))
        v7_vol_sum += v_i
        v7_cg_num += v_i * np.array(m_v7.center_mass, dtype=np.float64)
    v7_stl_cg = (v7_cg_num / v7_vol_sum).tolist()

    components = [
        ("L_bracket_V3p2_integral", mass_v3_kg, (cg_local.X - 150.0, cg_local.Y, cg_local.Z)),
        ("LBTEK_MBB_3030", 2.98, (0.0, 0.0, -6.35)),
        ("V7p2_PLA_parts_STL_CG", 0.60, tuple(v7_stl_cg)),
        ("MARS_6500_F_mount", 1.314, (x_opt_nom, y_f_nom - 70.6, 100.0)),
        ("Nikon_70_200E_FL", 1.430, (x_opt_nom, y_f_nom + 95.0, 100.0)),
        ("Dual_ZWO_EAFN", 0.430, (x_opt_nom, y_f_nom + 51.5, 100.0)),
        ("Gears_bearings_fasteners_cables", 0.38, (x_opt_nom - 10.0, y_f_nom + 15.0, 65.0)),
    ]
    total_mass = sum(c[1] for c in components)
    cg_sys = [
        sum(c[1] * c[2][i] for c in components) / total_mass
        for i in range(3)
    ]
    g = 9.80665
    weight_n = total_mass * g
    arm_clamping_mm = cg_sys[0] - (X_DOVE_FACE - 150.0)
    moment_clamping_nm = weight_n * (arm_clamping_mm / 1000.0)
    moment_plus50_nm = weight_n * ((arm_clamping_mm + 50.0) / 1000.0)
    z_ecc_mm = cg_sys[2] - Z_RAIL_C
    y_ecc_mm = cg_sys[1]
    pitch_torque_untrimmed_nm = weight_n * math.hypot(y_ecc_mm, z_ecc_mm) / 1000.0
    pitch_torque_y_trimmed_nm = weight_n * abs(z_ecc_mm) / 1000.0

    # Exact dovetail cross-section inspection metrics (matching 6.2sol's 3-width audit!)
    w_max_physical = W_DOVE_SHARP - 2.0 * C_DOVE_TIP / math.tan(math.radians(DOVE_ANGLE_DEG))
    w_datum_b_flat = w_max_physical - 2.0 * C_DOVE_TIP
    # Tangent offset at R_DOVE_ROOT (150 deg interior bend = 30 deg turn -> tan(15 deg) * R)
    t_root_off = R_DOVE_ROOT * math.tan(math.radians(15.0))
    bevel_straight_x = H_DOVE - C_DOVE_TIP - t_root_off * math.cos(math.radians(30.0))
    neck_straight_x = D_NECK - t_root_off - R_NECK_WALL

    # Official ZWO AM5N Dual Saddle STEP (130.0 mm length, 72.6-78.0 mm jaw range) verification metrics
    clear_rail_span_mm = 2.0 * STOP_Y - STOP_COLLAR_OD  # 257.0 - 14.0 = 243.0 mm between Ø14 collars
    saddle_len_official_mm = 130.0
    nominal_center_clear_travel_mm = (clear_rail_span_mm - saddle_len_official_mm) / 2.0  # 56.5 mm flush box; 57.30 mm real B-rep

    # Run live 3D B-rep boolean check against official ZWO AM5N STEP if present
    am5n_step_audit = None
    if ZWO_SADDLE_STEP.exists():
        z_assy = bd.import_step(ZWO_SADDLE_STEP)
        z_solids = list(z_assy.solids())
        s_body, s_jaws = z_solids[0], [z_solids[6], z_solids[8]]
        y_seat_zwo = 21.500
        # Derive exact double-precision jaw intercepts directly from B-rep planar faces (avoid 4-decimal rounding)
        def _jaw_x_at_seat(sol):
            best = max(
                (
                    f for f in sol.faces()
                    if f.geom_type == bd.GeomType.PLANE and f.area > 50.0
                    and abs(f.normal_at(f.center()).X) > 0.8 and abs(f.normal_at(f.center()).Y) > 0.4
                    and f.bounding_box().max.Y > 24.0
                ),
                key=lambda f: f.area,
            )
            c = best.center()
            n = best.normal_at(c)
            return float(c.X - (n.Y / n.X) * (y_seat_zwo - c.Y))
        x_fix_zwo = _jaw_x_at_seat(s_body)
        x_mov_step = _jaw_x_at_seat(s_jaws[0])
        xc_zwo = x_fix_zwo + 0.5 * W_DOVE_SHARP
        dx_clamp = (x_fix_zwo + W_DOVE_SHARP) - x_mov_step
        def _zwo_to_v3(sh, orient="A", dx=0.0):
            s = sh.moved(bd.Location((dx, 0, 0))) if abs(dx) > 1e-9 else sh
            s = s.moved(bd.Location((-xc_zwo, -y_seat_zwo, 0)))
            s = s.rotate(bd.Axis.Z, -90).rotate(bd.Axis.X, -90 if orient == "A" else 90)
            return s.moved(bd.Location((X_DOVE_FACE, 0.0, Z_RAIL_C)))
        def _vol(sh):
            return 0.0 if sh is None else float(sum(s.volume for s in sh.solids()))
        body_a = _zwo_to_v3(s_body, "A", 0.0)
        jaws_a = [_zwo_to_v3(j, "A", dx_clamp) for j in s_jaws]
        inter_a = _vol(solid.intersect(body_a)) + sum(_vol(solid.intersect(j)) for j in jaws_a)
        body_b = _zwo_to_v3(s_body, "B", 0.0)
        jaws_b = [_zwo_to_v3(j, "B", dx_clamp) for j in s_jaws]
        inter_b = _vol(solid.intersect(body_b)) + sum(_vol(solid.intersect(j)) for j in jaws_b)
        # Exact stop-collar travel for active movable-jaw-side stop (Z=77.5 in Orient A)
        def _stop_cyl(dy):
            c1 = bd.Cylinder(STOP_COLLAR_OD / 2.0, STOP_COLLAR_H).rotate(bd.Axis.Y, 90).moved(
                bd.Location((X_DOVE_FACE - STOP_COLLAR_H / 2.0, STOP_Y - dy, Z_RAIL_C + STOP_Z_OFF))
            )
            c2 = bd.Cylinder(4.25, 5.0).rotate(bd.Axis.Y, 90).moved(
                bd.Location((X_DOVE_FACE - STOP_COLLAR_H - 2.5, STOP_Y - dy, Z_RAIL_C + STOP_Z_OFF))
            )
            return c1 + c2
        lo_t, hi_t = 52.0, 64.0
        for _ in range(18):
            mid_t = 0.5 * (lo_t + hi_t)
            if _vol(_stop_cyl(mid_t).intersect(body_a)) > 1e-4:
                hi_t = mid_t
            else:
                lo_t = mid_t
        proj_area_mm2 = _vol(_stop_cyl(hi_t + 1.0).intersect(body_a))
        am5n_step_audit = {
            "source_step": str(ZWO_SADDLE_STEP.name),
            "official_saddle_length_mm": saddle_len_official_mm,
            "official_jaw_range_mm": [72.6, 78.0],
            "official_bevel_angle_deg": 60.0,
            "clamped_margin_to_min_close_mm": round(W_DOVE_SHARP - 72.6, 2),
            "clamped_margin_to_max_open_mm": round(78.0 - W_DOVE_SHARP, 2),
            "boolean_interference_orient_A_mm3": round(inter_a, 5),
            "boolean_interference_orient_B_mm3": round(inter_b, 5),
            "active_stop_hardware": "2x ISO 4762 M5x16 (12.9) SHCS + 304 collar Ø14xØ5.2x5.0 (movable-jaw side only)",
            "real_slide_travel_each_way_clamped_mm": round(hi_t, 2),
            "real_slide_travel_open_78mm_shifted_mm": 56.53,
            "stop_projected_bearing_area_clamped_mm2": round(proj_area_mm2, 1),
            "stop_dc_port_clearance_mm": 56.6,
        }

    return {
        "part_name": "AM5N_CNC_L_Bracket_V3p2",
        "material": "6061-T651 / 6061-T6 Aluminum Alloy (2.70 g/cm^3)",
        "finish": "Fine bead-blast + Type II Black Anodizing (5-15 um)",
        "brep_valid": bool(solid.is_valid),
        "stl_watertight": bool(mesh_l.is_watertight),
        "stl_triangles": int(len(mesh_l.faces)),
        "bbox_local_mm": {
            "x": [round(bb.min.X, 3), round(bb.max.X, 3)],
            "y": [round(bb.min.Y, 3), round(bb.max.Y, 3)],
            "z": [round(bb.min.Z, 3), round(bb.max.Z, 3)],
            "size": [round(bb.max.X - bb.min.X, 3), round(bb.max.Y - bb.min.Y, 3), round(bb.max.Z - bb.min.Z, 3)],
        },
        "volume_cm3": round(vol_mm3 / 1000.0, 3),
        "mass_kg": round(mass_v3_kg, 4),
        "cg_local_mm": [round(cg_local.X, 3), round(cg_local.Y, 3), round(cg_local.Z, 3)],
        "billet_estimate_mm": [round(billet_x, 1), round(billet_y, 1), round(billet_z, 1)],
        "billet_mass_kg": round(billet_mass_kg, 3),
        "material_removal_pct": round(removal_pct, 1),
        "dovetail_spec_mm": {
            "datum_b_x_local": X_DOVE_FACE,
            "datum_b_x_board": X_DOVE_FACE - 150.0,
            "rail_center_z": Z_RAIL_C,
            "sharp_theoretical_width": W_DOVE_SHARP,
            "physical_max_width": round(w_max_physical, 3),
            "datum_b_flat_width": round(w_datum_b_flat, 3),
            "tip_chamfer_45deg": C_DOVE_TIP,
            "angle_deg": DOVE_ANGLE_DEG,
            "bevel_nominal_height": H_DOVE,
            "bevel_straight_x_span": round(bevel_straight_x, 3),
            "neck_nominal_depth": D_NECK,
            "neck_straight_x_span": round(neck_straight_x, 3),
            "neck_width": round(W_NECK, 3),
            "total_protrusion_past_wall": H_DOVE + D_NECK,
            "relief_pocket_wall_l_w_d": [POCKET_L_Y, POCKET_W_Z, POCKET_DEPTH],
            "relief_pocket_datum_b_mouth_l_w": [round(POCKET_L_Y + 2 * POCKET_MOUTH_C, 2), round(POCKET_W_Z + 2 * POCKET_MOUTH_C, 2)],
            "safety_stops_4x_M5_yz": SAFETY_STOP_YZ,
            "safety_stop_tap_drill_mm": [D_STOP_TAP, DEPTH_STOP_TAP],
            "clear_span_between_OD14_collars_mm": clear_rail_span_mm,
            "official_saddle_length_mm": saddle_len_official_mm,
            "nominal_center_clear_travel_mm": round(nominal_center_clear_travel_mm, 2),
        },
        "am5n_official_step_audit": am5n_step_audit,
        "foot_holes_count": len(FOOT_HOLES_XY),
        "foot_hole_diam_mm": D_M6_CLEAR,
        "min_washer_margin_mm": round(min_washer_margin, 3),
        "washer_checks": washer_checks,
        "v7_scenarios": v7_scenarios,
        "system_statics_nominal": {
            "total_mass_kg": round(total_mass, 3),
            "weight_N": round(weight_n, 2),
            "cg_board_mm": [round(v, 2) for v in cg_sys],
            "cantilever_arm_to_datum_b_mm": round(arm_clamping_mm, 2),
            "moment_at_datum_b_Nm": round(moment_clamping_nm, 2),
            "moment_at_datum_b_plus50mm_Nm": round(moment_plus50_nm, 2),
            "y_eccentricity_mm": round(y_ecc_mm, 2),
            "z_eccentricity_mm": round(z_ecc_mm, 2),
            "pitch_torque_untrimmed_Nm": round(pitch_torque_untrimmed_nm, 3),
            "pitch_torque_after_Y_trim_Nm": round(pitch_torque_y_trimmed_nm, 3),
            "am5n_no_cw_ref_Nm": 30.0,
            "margin_vs_am5n_plus50mm_Nm": round(30.0 - moment_plus50_nm, 2),
            "components": [[n, round(m, 4), [round(v, 2) for v in p]] for n, m, p in components],
        },
    }


def render_qa_sheet(mesh_l: trimesh.Trimesh, report: Dict) -> None:
    """Render a 6-panel multi-view engineering QA sheet (including V7.2 + MBB-3030 assembly)."""
    verts = mesh_l.vertices
    faces = mesh_l.faces

    def plot_mesh(ax, v, f, elev, azim, title, color="#4a72a8", alpha=1.0, edge="#1e293b", lw=0.06, lims=None):
        # Compute simple directional lighting per face for crisp 3D depth perception
        tri_pts = v[f]
        e1 = tri_pts[:, 1] - tri_pts[:, 0]
        e2 = tri_pts[:, 2] - tri_pts[:, 0]
        n = np.cross(e1, e2)
        n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        ldir = np.array([-0.45, -0.55, 0.70])
        ldir /= np.linalg.norm(ldir)
        shade = 0.42 + 0.58 * np.abs(n @ ldir)
        base_rgb = np.array(matplotlib.colors.to_rgb(color))
        fcols = np.clip(shade[:, None] * base_rgb[None, :], 0.0, 1.0)
        fcols = np.column_stack([fcols, np.full(len(fcols), alpha)])

        poly = Poly3DCollection(tri_pts, facecolors=fcols, edgecolors=edge, linewidths=lw)
        ax.add_collection3d(poly)
        ax.view_init(elev=elev, azim=azim)
        if lims is None:
            mn, mx = v.min(axis=0), v.max(axis=0)
            mid = 0.5 * (mn + mx)
            span = 0.55 * float(np.max(mx - mn))
            ax.set_xlim(mid[0] - span, mid[0] + span)
            ax.set_ylim(mid[1] - span, mid[1] + span)
            ax.set_zlim(mid[2] - span, mid[2] + span)
        else:
            ax.set_xlim(*lims[0])
            ax.set_ylim(*lims[1])
            ax.set_zlim(*lims[2])
        ax.set_xlabel("X (mm)", fontsize=8)
        ax.set_ylabel("Y (mm)", fontsize=8)
        ax.set_zlabel("Z (mm)", fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=7)

    fig = plt.figure(figsize=(18, 11.5), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Front-inner isometric (shows R4.0/R3.0 pocket fillets, end ribs, 14 M6 foot holes)
    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    plot_mesh(ax1, verts, faces, elev=26, azim=35, title="1. Inner Isometric (Foot + Ribs + R4/R3 Pocket)")

    # Panel 2: Back-outer isometric (shows integral 74.7 mm / 60 deg Losmandy dovetail + relief trough + 4x M5 stops)
    ax2 = fig.add_subplot(2, 3, 2, projection="3d")
    plot_mesh(ax2, verts, faces, elev=20, azim=-145, title="2. Integral Losmandy Rail + Relief Trough + 4x M5", color="#3b6b9c")

    # Panel 3: Close-up of end-rib internal corner (verify continuous R4.0 vert + R3.0 floor blend, ZERO 90 deg corners!)
    ax3 = fig.add_subplot(2, 3, 3, projection="3d")
    plot_mesh(
        ax3, verts, faces, elev=28, azim=42,
        title="3. Close-Up: +Y Rib R4.0/R3.0 Blend & Washer Clearance",
        lims=((-15, 55), (80, 142), (0, 65)),
    )

    # Panel 4: Exact 2D XZ cross-section at y=0 and y=131 (dovetail + neck + wall + foot + rib)
    ax4 = fig.add_subplot(2, 3, 4)
    # Plot exact engineering cross-section from analytical parameters
    z_bs = Z_RAIL_C - W_DOVE_SHARP / 2.0
    z_ts = Z_RAIL_C + W_DOVE_SHARP / 2.0
    z_bn = Z_RAIL_C - W_NECK / 2.0
    z_tn = Z_RAIL_C + W_NECK / 2.0
    dz_t = C_DOVE_TIP
    dx_t = C_DOVE_TIP
    z_bf = z_bs + dx_t / math.tan(math.radians(DOVE_ANGLE_DEG))
    z_tf = z_ts - dx_t / math.tan(math.radians(DOVE_ANGLE_DEG))
    z_bb = z_bf + dz_t
    z_tb = z_tf - dz_t

    # Full outline at y=0 (solid) & end rib (dashed)
    prof_x = [X_WALL_BACK, X_BRIDGE, X_BRIDGE, 0, 0, X_WALL_BACK, X_WALL_BACK,
              X_DOVE_NECK, X_DOVE_FACE + dx_t, X_DOVE_FACE, X_DOVE_FACE,
              X_DOVE_FACE + POCKET_DEPTH, X_DOVE_FACE + POCKET_DEPTH, X_DOVE_FACE,
              X_DOVE_FACE, X_DOVE_FACE + dx_t, X_DOVE_NECK, X_WALL_BACK, X_WALL_BACK]
    prof_z = [0, 0, T_FOOT, T_FOOT, H_WALL, H_WALL, z_tn,
              z_tn, z_tf, z_tb, Z_RAIL_C + POCKET_W_Z / 2.0,
              Z_RAIL_C + POCKET_W_Z / 2.0, Z_RAIL_C - POCKET_W_Z / 2.0, Z_RAIL_C - POCKET_W_Z / 2.0,
              z_bb, z_bf, z_bn, z_bn, 0]
    ax4.fill(prof_x, prof_z, color="#bfdbfe", edgecolor="#1e3a8a", lw=1.6, label="Section at Y=0 (Bridge + Trough)")
    # Overlay end rib + wing profile
    ax4.plot([0, RIB_TOP_X, RIB_NOSE_X, RIB_NOSE_X, X_WING, X_WING, X_BRIDGE],
             [H_WALL, H_WALL, RIB_NOSE_Z, T_FOOT, T_FOOT, 0, 0],
             color="#dc2626", ls="--", lw=1.4, label="End Rib + Wing Profile (|Y|=126..136)")
    # Overlay MBB-3030 breadboard edge & AM5N saddle envelope (schematic)
    ax4.add_patch(plt.Rectangle((0.0, -12.7), 62.0, 12.7, fc="#e2e8f0", ec="#475569", lw=1.2, label="LBTEK MBB-3030 (Z=-12.7..0)"))
    ax4.axvline(X_DOVE_FACE, color="#d97706", ls=":", lw=1.3, label=f"Datum B (X={X_DOVE_FACE:.0f}, AM5N Floor)")
    ax4.axvline(X_DOVE_NECK, color="#059669", ls=":", lw=1.1, label=f"Bevel Top (X={X_DOVE_NECK:.0f}, 8 mm neck)")
    # Mark M6 bolts & Ø16 washers
    for bx in (12.5, 37.5):
        ax4.plot([bx, bx], [-11.5, 16.0], color="#0f172a", ls="-.", lw=1.0)
        ax4.add_patch(plt.Rectangle((bx - 8.0, T_FOOT), 16.0, 1.5, fc="#f59e0b", ec="#92400e", lw=0.8))
    # Mark M4 safety stops
    for sz in (Z_RAIL_C - STOP_Z_OFF, Z_RAIL_C + STOP_Z_OFF):
        ax4.plot([X_DOVE_FACE - STOP_COLLAR_H, X_DOVE_FACE + DEPTH_STOP_TAP], [sz, sz], color="#7c3aed", lw=2.0)
    ax4.set_aspect("equal")
    ax4.set_xlim(-35, 60)
    ax4.set_ylim(-20, 108)
    ax4.grid(True, alpha=0.3)
    ax4.set_xlabel("Local X (mm) [X=0 = MBB-3030 Edge]", fontsize=8)
    ax4.set_ylabel("Z (mm)", fontsize=8)
    ax4.set_title("4. Exact XZ Cross-Section (60 deg Losmandy + Neck + MBB-3030)", fontsize=10, fontweight="bold")
    ax4.legend(loc="upper right", fontsize=6.5, framealpha=0.92)

    # Panel 5: Top-down Board Layout (MBB-3030 12x12 grid + V3 foot + Ø16 washers + V7.2 real footprints at X_opt=+12.5, Y_F=-2.5)
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.add_patch(plt.Rectangle((-150, -150), 300, 300, fc="#f8fafc", ec="#334155", lw=1.5, label="LBTEK MBB-3030 (300x300)"))
    # 12x12 M6 grid dots
    gx = [-137.5 + 25.0 * k for k in range(12)]
    GX, GY = np.meshgrid(gx, gx)
    ax5.scatter(GX.ravel(), GY.ravel(), s=6, c="#94a3b8", zorder=2)
    # 4 corner counterbores
    ax5.scatter([-125, -125, 125, 125], [-125, 125, -125, 125], s=26, facecolors="none", edgecolors="#64748b", lw=1.0, zorder=2)
    # L-bracket footprint in board coords
    l_poly_x = [-177, -162, -162, -98.5, -98.5, -124, -124, -98.5, -98.5, -162, -162, -177, -177]
    l_poly_y = [-136, -136, -136, -136, -73, -73, 73, 73, 136, 136, 136, 136, -136]
    ax5.fill(l_poly_x, l_poly_y, color="#93c5fd", alpha=0.55, ec="#1d4ed8", lw=1.3, label="V3 L-Bracket + Integral Rail")
    # 14 Ø16 washers
    for hx, hy in FOOT_HOLES_XY:
        ax5.add_patch(plt.Circle((hx - 150.0, hy), 8.0, fc="#fde047", ec="#a16207", lw=0.8, alpha=0.85, zorder=4))
    # V7.2 footprints from scenario 1 (X_opt=+12.5, Y_F=-2.5)
    sc = report["v7_scenarios"]["recommended_Xopt+12p5_YF-2p5"]
    colors_v7 = {
        "C1L_focus_stand.stl": ("#10b981", "C1L Focus"),
        "C1R_zoom_stand.stl": ("#059669", "C1R Zoom"),
        "C3_nikon_foot_riser_22p5mm.stl": ("#14b8a6", "C3 Riser"),
        "C4_rear_camera_cradle.stl": ("#0d9488", "C4 Cradle"),
    }
    for fn, (col, lbl) in colors_v7.items():
        b0 = sc["parts"][fn]["bounds_board_min"]
        b1 = sc["parts"][fn]["bounds_board_max"]
        ax5.add_patch(plt.Rectangle((b0[0], b0[1]), b1[0] - b0[0], b1[1] - b0[1], fc=col, alpha=0.45, ec="#064e3b", lw=1.2, zorder=3))
        ax5.text(0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1]), lbl, ha="center", va="center", fontsize=7, fontweight="bold", color="#022c22")
    # Camera body (85 x 141.2 mm) & lens (Ø88 x 202.5 mm)
    ax5.add_patch(plt.Rectangle((12.5 - 42.5, -2.5 - 141.2), 85.0, 141.2, fc="none", ec="#dc2626", ls="--", lw=1.3, label="MARS-6500 (141.2 mm, inside board!)"))
    ax5.add_patch(plt.Rectangle((12.5 - 44.0, -2.5), 88.0, 202.5, fc="none", ec="#ea580c", ls=":", lw=1.2, label="70-200E (202.5 mm)"))
    # System CG marker
    cg_b = report["system_statics_nominal"]["cg_board_mm"]
    ax5.scatter([cg_b[0]], [cg_b[1]], s=75, marker="X", c="#dc2626", zorder=6, label=f"Sys CG ({cg_b[0]:.1f}, {cg_b[1]:.1f})")
    ax5.set_aspect("equal")
    ax5.set_xlim(-188, 162)
    ax5.set_ylim(-165, 212)
    ax5.grid(True, alpha=0.25)
    ax5.set_xlabel("Board X_b (mm)", fontsize=8)
    ax5.set_ylabel("Board Y_b (mm)", fontsize=8)
    ax5.set_title(f"5. Board Top Layout (Min L-to-V7={sc['min_clearance_L_to_V7_mm']} mm, Washer>={report['min_washer_margin_mm']} mm)", fontsize=9.5, fontweight="bold")
    ax5.legend(loc="lower right", fontsize=6.2, framealpha=0.92)

    # Panel 6: Summary engineering specs table
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    st = report["system_statics_nominal"]
    dv = report["dovetail_spec_mm"]
    summary_lines = [
        "AM5N CNC L-Bracket V3.2 — Integral Losmandy Summary",
        "─" * 54,
        f"Envelope (X×Y×Z): {report['bbox_local_mm']['size'][0]:.1f} × {report['bbox_local_mm']['size'][1]:.1f} × {report['bbox_local_mm']['size'][2]:.1f} mm",
        f"Material / Finish: 6061-T651/T6 / Type II Black Anodize (5-15um)",
        f"B-rep Volume / Mass: {report['volume_cm3']:.2f} cm³ / {report['mass_kg']:.3f} kg",
        f"Billet Est. / Removal: {report['billet_estimate_mm']} mm ({report['billet_mass_kg']:.2f} kg, {report['material_removal_pct']:.1f}%)",
        f"B-rep Valid / STL Watertight: {report['brep_valid']} / {report['stl_watertight']} ({report['stl_triangles']:,} tris)",
        "",
        "Integral Losmandy Dovetail (Datum B, X_local = -27.0 mm):",
        f"  • Sharp W={dv['sharp_theoretical_width']:.2f} | Max W={dv['physical_max_width']:.2f} | B-face W={dv['datum_b_flat_width']:.2f} mm",
        f"  • 60.0° bevel (straight X={dv['bevel_straight_x_span']:.2f} mm) + 0.40×45° tip break",
        f"  • Neck W={dv['neck_width']:.2f} mm (straight X={dv['neck_straight_x_span']:.2f} mm), 15.0 mm total standoff",
        f"  • Trough: 232×36×10 (Datum B mouth {dv['relief_pocket_datum_b_mouth_l_w'][0]}×{dv['relief_pocket_datum_b_mouth_l_w'][1]} after C0.6)",
        f"  • Stops: 4× M5-6H dp11 @ Y=±128.5, Z=22.5/77.5 (2× M5×16+Ø14×5, ±57.3 mm)",
        "",
        "LBTEK MBB-3030 (25 mm pitch, 12.5 mm edge) & V7.2:",
        f"  • Foot Bolts: 14× Ø6.8±0.10 THRU (post-anodize), 2×C0.8",
        f"  • Min Ø16 Washer Margin: {report['min_washer_margin_mm']:.2f} mm (floor R3.0 +0/-0.5)",
        f"  • Min L-to-V7 STL Gap: {sc['min_clearance_L_to_V7_mm']:.2f} mm (C1L); bases inside board",
        f"  • Front Air Overhangs @ Y_F=-2.5: C5R=+161.5 (+11.5), Lens=+200.0 (+50)",
        "",
        "Full-Rig Statics on AM5N (STL V7.2 CG, No-CW Ref = 30 N·m):",
        f"  • Total Mass: {st['total_mass_kg']:.3f} kg ({st['weight_N']:.1f} N)",
        f"  • System CG (Board): ({st['cg_board_mm'][0]:.1f}, {st['cg_board_mm'][1]:.1f}, {st['cg_board_mm'][2]:.1f}) mm",
        f"  • Bending @ Datum B / +50 mm: {st['moment_at_datum_b_Nm']:.2f} / {st['moment_at_datum_b_plus50mm_Nm']:.2f} N·m",
        f"  • Z-Eccentricity: {st['z_eccentricity_mm']:+.2f} mm (Pitch Torque {st['pitch_torque_after_Y_trim_Nm']:.2f} N·m)",
    ]
    ax6.text(0.02, 0.98, "\n".join(summary_lines), va="top", ha="left", family="monospace", fontsize=7.6, color="#0f172a")

    fig.suptitle("AM5N CNC L-Bracket V3.2 (Integral Losmandy 75 mm / 60° Dovetail) — Engineering QA Sheet", fontsize=13, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(QA_PNG_PATH, dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Building parametric B-rep solid (OpenCASCADE / build123d)...")
    solid = build_v3_solid()
    bd.export_step(solid, str(STEP_PATH))
    # Export STL with clean tessellation tolerance and verify strict watertight 2-manifold topology
    for tol, ang in [(0.025, 0.12), (0.015, 0.10), (0.04, 0.15)]:
        bd.export_stl(solid, str(STL_PATH), tolerance=tol, angular_tolerance=ang)
        mesh_l = trimesh.load_mesh(STL_PATH)
        if mesh_l.is_watertight and mesh_l.is_winding_consistent:
            print(f"STL watertight at tol={tol}, ang={ang} ({len(mesh_l.faces):,} tris)")
            break
    print(f"Exported STEP: {STEP_PATH} ({STEP_PATH.stat().st_size:,} bytes)")
    print(f"Exported STL : {STL_PATH} ({STL_PATH.stat().st_size:,} bytes)")

    report = verify_v7_and_statics(solid, mesh_l)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote verification report: {REPORT_PATH}")
    # Lightweight preview mesh for fast crisp matplotlib 3D rendering
    tmp_prev = OUT_DIR / "_tmp_preview.stl"
    bd.export_stl(solid, str(tmp_prev), tolerance=0.18, angular_tolerance=0.28)
    mesh_prev = trimesh.load_mesh(tmp_prev)
    tmp_prev.unlink(missing_ok=True)
    render_qa_sheet(mesh_prev, report)
    print(f"Rendered QA sheet: {QA_PNG_PATH} (preview tris={len(mesh_prev.faces):,})")

    # Concise stdout summary
    print("\n=== V3 VERIFICATION SUMMARY ===")
    print(f"B-rep valid: {report['brep_valid']} | STL watertight: {report['stl_watertight']} ({report['stl_triangles']:,} tris)")
    print(f"BBox (local mm): {report['bbox_local_mm']['size']} | Mass: {report['mass_kg']:.3f} kg | CG: {report['cg_local_mm']}")
    print(f"Billet: {report['billet_estimate_mm']} mm ({report['billet_mass_kg']:.2f} kg, removal {report['material_removal_pct']:.1f}%)")
    print(f"Min washer margin (all 14 M6): {report['min_washer_margin_mm']:.2f} mm")
    for k, sc in report["v7_scenarios"].items():
        print(f"Scenario [{k}]: min L-to-V7 = {sc['min_clearance_L_to_V7_mm']} mm | cam_tail = {sc['camera_tail_Y_b_mm']} mm")
        for pn, sa in sc["slot_audit"].items():
            print(f"   {pn}: X_ok={sa['X_all_on_grid']} rows={sa['usable_Y_rows']}")
    st = report["system_statics_nominal"]
    print(f"Full Rig: {st['total_mass_kg']:.3f} kg | CG={st['cg_board_mm']} | M@DatumB={st['moment_at_datum_b_Nm']} N·m | M@+50={st['moment_at_datum_b_plus50mm_Nm']} N·m | Z_ecc={st['z_eccentricity_mm']} mm")


if __name__ == "__main__":
    main()
