"""Generate V7 3D-printable (0.4 mm nozzle, support-free PLA) binary STL parts
for the motorized stepless Nikon 70-200mm f/2.8E FL + MARS-6500 zoom rig.

Geometry kernel: exact 2D planar arrangement + hole-free polygonization +
earclip triangulation across horizontal slabs, guaranteeing 100% watertight
2-manifold meshes with consistent outward winding and zero T-junctions.
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple

import numpy as np
from shapely.affinity import scale as shp_scale
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import polygonize, unary_union

OUT_DIR = Path(__file__).resolve().parent.parent / "v7_pla_stl"

# Locked global dimensions (mm); origin (0,0,0) = F-mount flange center, +Z = subject, +Y = up.
H_AXIS = 100.0
Z_FOCUS_GEAR = 93.5
Z_ZOOM_GEAR = 153.5
X_SHAFT_NOMINAL = 67.2
DZ_C2_LEN = 58.0
DZ_C2_REAR_OFF = -72.0  # C2 back (EAFN mounting face) = z_gear - 72.0; front = z_gear - 14.0
DZ_C5_HEIGHT = 24.5


def rounded_rect(cx: float, cy: float, w: float, h: float, r: float = 2.0, q: int = 12) -> Polygon:
    """Create a centered rounded rectangle cleanly via inward-offset buffer."""
    r = min(r, w * 0.49, h * 0.49)
    if r <= 1e-6:
        return box(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
    inner = box(cx - w / 2.0 + r, cy - h / 2.0 + r, cx + w / 2.0 - r, cy + h / 2.0 - r)
    return inner.buffer(r, quad_segs=q, join_style=1)


def slot_x(cx: float, cy: float, length: float, width: float, q: int = 16) -> Polygon:
    """Horizontal stadium slot along X with total length and slot width."""
    half = max(0.0, (length - width) / 2.0)
    return LineString([(cx - half, cy), (cx + half, cy)]).buffer(width / 2.0, quad_segs=q, cap_style=1)


def slot_y(cx: float, cy: float, length: float, width: float, q: int = 16) -> Polygon:
    """Vertical stadium slot along Y (or board Z) with total length and width."""
    half = max(0.0, (length - width) / 2.0)
    return LineString([(cx, cy - half), (cx, cy + half)]).buffer(width / 2.0, quad_segs=q, cap_style=1)


def slot_seg(x0: float, y0: float, x1: float, y1: float, width: float, q: int = 16) -> Polygon:
    """Arbitrary-angle stadium slot from (x0,y0) to (x1,y1)."""
    return LineString([(x0, y0), (x1, y1)]).buffer(width / 2.0, quad_segs=q, cap_style=1)


def hole(cx: float, cy: float, d: float, q: int = 24) -> Polygon:
    """Circular bore with high radial segmentation (96 segments per circle at q=24)."""
    return Point(cx, cy).buffer(d / 2.0, quad_segs=q)


def hex_af(cx: float, cy: float, af: float) -> Polygon:
    """Regular hexagon defined by across-flats distance `af`."""
    r = (af / 2.0) / math.cos(math.pi / 6.0)
    pts = [(cx + r * math.cos(k * math.pi / 3.0), cy + r * math.sin(k * math.pi / 3.0)) for k in range(6)]
    return Polygon(pts)


def earclip_simple(poly: Polygon) -> List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Triangulate a hole-free simple polygon without inserting or dropping Steiner boundary vertices."""
    coords = list(poly.exterior.coords)[:-1]
    if len(coords) < 3:
        return []
    if not Polygon(coords).exterior.is_ccw:
        coords.reverse()

    # Deduplicate consecutive identical points if any
    cleaned = []
    for pt in coords:
        if not cleaned or (abs(pt[0] - cleaned[-1][0]) > 1e-11 or abs(pt[1] - cleaned[-1][1]) > 1e-11):
            cleaned.append((float(pt[0]), float(pt[1])))
    if len(cleaned) > 1 and (
        abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-11 and abs(cleaned[0][1] - cleaned[-1][1]) <= 1e-11
    ):
        cleaned.pop()
    if len(cleaned) < 3:
        return []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def pt_in_tri(p, a, b, c):
        if p == a or p == b or p == c:
            return False
        return cross(a, b, p) >= -1e-10 and cross(b, c, p) >= -1e-10 and cross(c, a, p) >= -1e-10

    idxs = list(range(len(cleaned)))
    tris = []
    guard = 0
    while len(idxs) > 3 and guard < 50000:
        guard += 1
        m = len(idxs)
        progressed = False
        for i in range(m):
            ia, ib, ic = idxs[(i - 1) % m], idxs[i], idxs[(i + 1) % m]
            a, b, c = cleaned[ia], cleaned[ib], cleaned[ic]
            if cross(a, b, c) <= 1e-11:
                continue
            if any(pt_in_tri(cleaned[idxs[j]], a, b, c) for j in range(m) if j not in ((i - 1) % m, i, (i + 1) % m)):
                continue
            tris.append((a, b, c))
            idxs.pop(i)
            progressed = True
            break
        if not progressed:
            # Relax zero-area tolerance slightly only for nearly-collinear sliver recovery
            for i in range(m):
                ia, ib, ic = idxs[(i - 1) % m], idxs[i], idxs[(i + 1) % m]
                a, b, c = cleaned[ia], cleaned[ib], cleaned[ic]
                if cross(a, b, c) > 0 and not any(
                    pt_in_tri(cleaned[idxs[j]], a, b, c) for j in range(m) if j not in ((i - 1) % m, i, (i + 1) % m)
                ):
                    tris.append((a, b, c))
                    idxs.pop(i)
                    progressed = True
                    break
            if not progressed:
                raise RuntimeError(f"Earclip stalled on polygon with {len(idxs)} remaining vertices")
    if len(idxs) == 3:
        a, b, c = cleaned[idxs[0]], cleaned[idxs[1]], cleaned[idxs[2]]
        if cross(a, b, c) < 0:
            tris.append((a, c, b))
        else:
            tris.append((a, b, c))
    return tris


def build_solid_from_slabs(
    slabs: Sequence[Tuple[float, float, object]],
    sloped_ribs: Sequence[Tuple[float, float, float, float, float, float]] = (),
    snap_round: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert contiguous z-slabs [(z0, z1, shapely_geom), ...] plus optional exact flat-sloped
    triangular gusset ribs [(x0, x1, y_attach, y_tip, z_base, z_tip), ...] into a watertight mesh.
    """
    # Validate contiguous intervals
    slabs_clean: List[Tuple[float, float, object]] = []
    for z0, z1, geom in slabs:
        assert z1 > z0 + 1e-7
        if slabs_clean:
            assert abs(slabs_clean[-1][1] - z0) < 1e-6, f"Non-contiguous slab {slabs_clean[-1][1]} vs {z0}"
        g = geom.buffer(0)
        assert g.is_valid, "Invalid slab geometry"
        slabs_clean.append((float(z0), float(z1), g))

    rib_boxes = [box(x0, min(ya, yt), x1, max(ya, yt)) for (x0, x1, ya, yt, _, _) in sloped_ribs]
    boundaries = [g.boundary for _, _, g in slabs_clean] + [rb.boundary for rb in rib_boxes]
    extra_cuts: List[LineString] = []
    cells: List[Polygon] = []
    for _ in range(12):
        lines = unary_union(boundaries + extra_cuts)
        raw_cells = [c for c in polygonize(lines) if c.area > 1e-8]
        holed = [c for c in raw_cells if len(c.interiors) > 0]
        if not holed:
            cells = raw_cells
            break
        for c in holed:
            minx, miny, maxx, maxy = c.bounds
            for ring in c.interiors:
                rp = Polygon(ring).representative_point()
                # Avoid slicing across sloped rib footprints when eliminating holes
                crosses_rib_y = any(min(ya, yt) - 1e-4 <= rp.y <= max(ya, yt) + 1e-4 for (_, _, ya, yt, _, _) in sloped_ribs)
                if crosses_rib_y:
                    extra_cuts.append(LineString([(rp.x, miny - 1.0), (rp.x, maxy + 1.0)]))
                else:
                    extra_cuts.append(LineString([(minx - 1.0, rp.y), (maxx + 1.0, rp.y)]))
    else:
        raise RuntimeError("Could not eliminate holes during planar arrangement")

    # Determine slab membership and triangulate each active cell once
    active_cells = []
    for c in cells:
        pt = c.representative_point()
        occ = [bool(g.contains(pt)) for _, _, g in slabs_clean]
        if any(occ):
            tris2d = earclip_simple(c)
            coords = list(c.exterior.coords)[:-1]
            if not Polygon(coords).exterior.is_ccw:
                coords.reverse()
            active_cells.append((c, occ, tris2d, coords, pt))

    def key_xy(xy: Tuple[float, float]) -> Tuple[float, float]:
        return (round(xy[0], snap_round), round(xy[1], snap_round))

    verts_dict = {}
    verts_list: List[Tuple[float, float, float]] = []

    def v_idx(x: float, y: float, z: float) -> int:
        k = (round(x, snap_round), round(y, snap_round), round(z, snap_round))
        idx = verts_dict.get(k)
        if idx is None:
            idx = len(verts_list)
            verts_dict[k] = idx
            verts_list.append(k)
        return idx

    faces: List[Tuple[int, int, int]] = []
    m = len(slabs_clean)

    # 1. Horizontal caps at z = z0[k] and z = z1[k] via parity transitions (skipping sloped-rib base footprints)
    for _, occ, tris2d, _, pt in active_cells:
        for k in range(m + 1):
            below = occ[k - 1] if k > 0 else False
            above = occ[k] if k < m else False
            if below == above:
                continue
            zk = slabs_clean[k][0] if k < m else slabs_clean[k - 1][1]
            if below and not above:
                # Skip top cap where a sloped rib seamlessly attaches upward from zk
                if any(
                    abs(zk - zb) < 1e-5 and (x0 <= pt.x <= x1) and (min(ya, yt) <= pt.y <= max(ya, yt))
                    for (x0, x1, ya, yt, zb, _) in sloped_ribs
                ):
                    continue
                for a, b, c in tris2d:
                    ia, ib, ic = v_idx(a[0], a[1], zk), v_idx(b[0], b[1], zk), v_idx(c[0], c[1], zk)
                    if ia != ib and ib != ic and ia != ic:
                        faces.append((ia, ib, ic))
            else:
                for a, b, c in tris2d:
                    ia, ib, ic = v_idx(a[0], a[1], zk), v_idx(b[0], b[1], zk), v_idx(c[0], c[1], zk)
                    if ia != ib and ib != ic and ia != ic:
                        faces.append((ia, ic, ib))

    # 2. Vertical side walls for every directed edge (u -> v) on each cell in slab k where opposite cell is empty
    for k in range(m):
        z0, z1, _ = slabs_clean[k]
        edge_set = {}
        for _, occ, _, coords, _ in active_cells:
            if not occ[k]:
                continue
            n = len(coords)
            for i in range(n):
                u = key_xy(coords[i])
                v = key_xy(coords[(i + 1) % n])
                if u == v:
                    continue
                rev = (v, u)
                if rev in edge_set:
                    del edge_set[rev]
                else:
                    edge_set[(u, v)] = (coords[i], coords[(i + 1) % n])
        for u_orig, v_orig in edge_set.values():
            # Skip vertical attachment wall where a sloped rib fuses cleanly into the solid
            if any(
                (z0 >= zb - 1e-5 and z1 <= zt + 1e-5)
                and (abs(u_orig[1] - ya) < 1e-4 and abs(v_orig[1] - ya) < 1e-4)
                and (min(u_orig[0], v_orig[0]) >= x0 - 1e-4 and max(u_orig[0], v_orig[0]) <= x1 + 1e-4)
                for (x0, x1, ya, _, zb, zt) in sloped_ribs
            ):
                continue
            i0 = v_idx(u_orig[0], u_orig[1], z0)
            i1 = v_idx(v_orig[0], v_orig[1], z0)
            i2 = v_idx(v_orig[0], v_orig[1], z1)
            i3 = v_idx(u_orig[0], u_orig[1], z1)
            if i0 != i1 and i1 != i2 and i0 != i2:
                faces.append((i0, i1, i2))
            if i0 != i2 and i2 != i3 and i0 != i3:
                faces.append((i0, i2, i3))

    # 3. Exact flat-sloped triangular gusset prisms matched vertex-for-vertex with every intervening slab Z
    slab_zs = sorted(set([slabs_clean[0][0]] + [z1 for _, z1, _ in slabs_clean]))
    for (x0, x1, y_attach, y_tip, z_base, z_tip) in sloped_ribs:
        zs = [z for z in slab_zs if z_base - 1e-5 <= z <= z_tip + 1e-5]
        assert abs(zs[0] - z_base) < 1e-4 and abs(zs[-1] - z_tip) < 1e-4, f"Rib Z mismatch: {zs} vs {z_base}..{z_tip}"
        above_attach = y_tip > y_attach

        def y_at(z_val: float) -> float:
            t = (z_val - z_base) / (z_tip - z_base)
            return y_tip + (y_attach - y_tip) * t

        for za, zb in zip(zs[:-1], zs[1:]):
            ya, yb = y_at(za), y_at(zb)
            p0 = v_idx(x0, ya, za)
            p1 = v_idx(x1, ya, za)
            p2 = v_idx(x1, yb, zb)
            p3 = v_idx(x0, yb, zb)
            # Slanted hypotenuse face
            if above_attach:
                faces.append((p0, p3, p2))
                faces.append((p0, p2, p1))
            else:
                faces.append((p0, p1, p2))
                faces.append((p0, p2, p3))

            # Left (x = x0, outward -X) & right (x = x1, outward +X) side walls
            la0, la1, lb1, lb0 = v_idx(x0, y_attach, za), v_idx(x0, y_attach, zb), p3, p0
            ra0, ra1, rb1, rb0 = v_idx(x1, y_attach, za), v_idx(x1, y_attach, zb), p2, p1
            if above_attach:
                if la1 != lb1:
                    faces.append((la0, la1, lb1))
                faces.append((la0, lb1, lb0))
                faces.append((ra0, rb0, rb1))
                if ra1 != rb1:
                    faces.append((ra0, rb1, ra1))
            else:
                faces.append((la0, lb0, lb1))
                if la1 != lb1:
                    faces.append((la0, lb1, la1))
                if ra1 != rb1:
                    faces.append((ra0, ra1, rb1))
                faces.append((ra0, rb1, rb0))

    return np.array(verts_list, dtype=np.float64), np.array(faces, dtype=np.int64)


def write_binary_stl(path: Path, verts: np.ndarray, faces: np.ndarray, header_text: str) -> None:
    """Write standard binary STL file with normals computed from exact float32 vertices."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header_text.encode("ascii", errors="replace")[:80].ljust(80, b" ")
    verts32 = verts.astype(np.float32)
    p0 = verts32[faces[:, 0]].astype(np.float64)
    p1 = verts32[faces[:, 1]].astype(np.float64)
    p2 = verts32[faces[:, 2]].astype(np.float64)
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normals = (normals / norms).astype(np.float32)

    rec_dtype = np.dtype([("n", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("v3", "<f4", 3), ("attr", "<u2")])
    buf = np.empty(len(faces), dtype=rec_dtype)
    buf["n"] = normals
    buf["v1"] = verts32[faces[:, 0]]
    buf["v2"] = verts32[faces[:, 1]]
    buf["v3"] = verts32[faces[:, 2]]
    buf["attr"] = 0

    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(faces)))
        f.write(buf.tobytes())


def mirror_slabs_x(slabs: Sequence[Tuple[float, float, object]]) -> List[Tuple[float, float, object]]:
    """Mirror 2D slab geometries across X=0 while preserving clean CCW exterior orientation."""
    return [(z0, z1, shp_scale(g, xfact=-1.0, yfact=1.0, zfact=1.0, origin=(0.0, 0.0)).buffer(0)) for z0, z1, g in slabs]


# ---------------------------------------------------------------------------
# Part Slab Definitions (all in optimal support-free print bed coordinates)
# ---------------------------------------------------------------------------

def make_c3_slabs() -> List[Tuple[float, float, object]]:
    """C3 Nikon stock foot riser: 76.0 x 80.0 x 22.50 mm.
    Print bed: X = global X, Y = global Z - Z_foot, Z = global Y + 100.0 (0..22.5 mm).
    Generous 0.4 mm PLA clearances: M6 slots 6.8 mm, washer trenches 17.0 mm, 1/4"-20 bores 7.0 mm.
    """
    outer = rounded_rect(0.0, 0.0, 76.0, 80.0, r=4.0)
    boss = rounded_rect(0.0, 0.0, 26.0, 48.0, r=3.0)

    # Side M6 breadboard slots (51.4 mm c-c + 6.8 = 58.2 mm -> >=2 bolts/side on any 25 mm Z phase)
    m6_slots = unary_union([slot_y(-25.0, 0.0, 58.2, 6.8), slot_y(25.0, 0.0, 58.2, 6.8)])
    m6_washers = unary_union([slot_y(-25.0, 0.0, 70.4, 17.0), slot_y(25.0, 0.0, 70.4, 17.0)])

    # Bottom counterbore for two 1/4"-20 SHCS + Ø16 washers going UP into Nikon foot (spacing 30.0 mm)
    foot_cbore = unary_union([hole(0.0, -15.0, 17.0), hole(0.0, 15.0, 17.0)])
    foot_bridge1 = unary_union([
        hole(0.0, -15.0, 17.0).intersection(box(-8.5, -15.0 - 3.5, 8.5, -15.0 + 3.5)),
        hole(0.0, 15.0, 17.0).intersection(box(-8.5, 15.0 - 3.5, 8.5, 15.0 + 3.5)),
    ])
    foot_bridge2 = unary_union([box(-3.5, -15.0 - 3.5, 3.5, -15.0 + 3.5), box(-3.5, 15.0 - 3.5, 3.5, 15.0 + 3.5)])
    foot_bores = unary_union([hole(0.0, -15.0, 7.0), hole(0.0, 15.0, 7.0)])

    return [
        (0.0, 11.2, outer.difference(m6_slots).difference(foot_cbore)),
        (11.2, 11.6, outer.difference(m6_slots).difference(foot_bridge1)),
        (11.6, 12.0, outer.difference(m6_washers).difference(foot_bridge2)),
        (12.0, 19.5, outer.difference(m6_washers).difference(foot_bores)),
        (19.5, 22.5, boss.difference(foot_bores)),
    ]


def make_c4_slabs() -> List[Tuple[float, float, object]]:
    """C4 camera rear solid pedestal: 124.0 x 48.0 x 54.5 mm (ZERO overhangs, ZERO bridges, ZERO nuts).
    Print bed: X = global X, Y = global Z - Z_c4, Z = global Y + 100.0 (0..54.5 mm).
    Flat top sits at Y = -45.5 mm (exact 3.0 mm gap under nominal -42.5 mm camera belly);
    stick 2~3 mm self-adhesive EVA foam strip onto top face for gentle stress-free contact.
    """
    base = rounded_rect(0.0, 0.0, 124.0, 48.0, r=4.0)
    tower = rounded_rect(0.0, 0.0, 72.0, 34.0, r=4.0)

    # 26.0 mm c-c travel (32.8 - 6.8 = 26.0 > 25.0 mm breadboard pitch); washer trench 43.0 x 17.0 mm
    m6_slots = unary_union([slot_y(-50.0, 0.0, 32.8, 6.8), slot_y(50.0, 0.0, 32.8, 6.8)])
    m6_washers = unary_union([slot_y(-50.0, 0.0, 43.0, 17.0), slot_y(50.0, 0.0, 43.0, 17.0)])

    return [
        (0.0, 11.0, base.difference(m6_slots)),
        (11.0, 15.0, base.difference(m6_washers)),
        (15.0, 54.5, tower),
    ]


def make_t1_slabs() -> List[Tuple[float, float, object]]:
    """T1 dual-end 8 mm M5 nut-keeper finger wrench: 68.0 x 16.4 x 5.0 mm (support-free tool).
    Generous 8.50 mm AF (+0.50 mm over M5 nut, <9.24 mm corners) with bottom elephant's-foot chamfer
    (0.0..0.6 mm stepped 8.90 -> 8.70 -> 8.50) and wide 5.80 mm side slip opening.
    """
    body = unary_union([hole(-25.8, 0.0, 16.4, q=24), hole(25.8, 0.0, 16.4, q=24), box(-25.8, -5.5, 25.8, 5.5)]).buffer(0)
    side_open = box(25.8, -2.90, 35.0, 2.90)

    def cut_af(af: float) -> Polygon:
        return body.difference(unary_union([hex_af(-25.8, 0.0, af), hex_af(25.8, 0.0, af), side_open]))

    return [
        (0.0, 0.3, cut_af(8.90)),
        (0.3, 0.6, cut_af(8.70)),
        (0.6, 5.0, cut_af(8.50)),
    ]


def mirror_ribs_x(
    ribs: Sequence[Tuple[float, float, float, float, float, float]],
) -> List[Tuple[float, float, float, float, float, float]]:
    """Mirror sloped gusset ribs across X=0 while preserving x0 < x1."""
    return [(-x1, -x0, ya, yt, zb, zt) for (x0, x1, ya, yt, zb, zt) in ribs]


def make_c1r_slabs() -> Tuple[List[Tuple[float, float, object]], List[Tuple[float, float, float, float, float, float]]]:
    """C1R zoom side breadboard stand: 75.0 x 77.5 x 59.0 mm.
    Print bed coordinates match Global X (+43..+118) and Global Y (-100..-22.5);
    print Z runs backward (-global Z) from C2 back face (z_p=0) to z_p=59.0 mm.
    Simplified: ONLY 4 clean M5 horizontal slots (5.6 mm) + 2 TRUE flat diagonal triangular gussets.
    """
    full_wall = Polygon([
        (43.0, -100.0),
        (118.0, -100.0),
        (118.0, -22.5),
        (45.2, -22.5),
        (45.2, -59.0),
        (43.0, -86.0),
    ]).buffer(1.2, join_style=1).buffer(-1.2, join_style=1)

    # 4 horizontal M5 slots (X_shaft in [62, 74] => 12.0 mm c-c travel, 5.6 mm width = +0.60 mm)
    m5_slots = unary_union([
        slot_x(58.0, -29.5, 17.6, 5.6),
        slot_x(58.0, -51.0, 17.6, 5.6),
        slot_x(96.0, -29.5, 17.6, 5.6),
        slot_x(96.0, -51.0, 17.6, 5.6),
    ])

    base_slab = box(43.0, -100.0, 118.0, -88.0)
    m6_mask = unary_union([box(50.0 - 3.4, -101.0, 50.0 + 3.4, -87.0), box(100.0 - 3.4, -101.0, 100.0 + 3.4, -87.0)])

    slabs: List[Tuple[float, float, object]] = [
        (0.0, 12.0, full_wall.difference(m5_slots)),
        (12.0, 20.0, base_slab),
        (20.0, 52.5, base_slab.difference(m6_mask)),
        (52.5, 59.0, base_slab),
    ]
    # Two exact flat-sloped triangular ribs (35.6 deg slope, ZERO stairs, ZERO overhangs)
    ribs = [
        (60.5, 68.5, -88.0, -59.0, 12.0, 52.5),
        (79.5, 87.5, -88.0, -59.0, 12.0, 52.5),
    ]
    return slabs, ribs


def make_c2r_slabs() -> Tuple[List[Tuple[float, float, object]], List[Tuple[float, float, float, float, float, float]]]:
    """C2R zoom motor + double 626ZZ bearing block (59.0 x 78.75 x 58.0 mm).
    Local coords: (0,0) = shaft center, +x outward (+X), +y up (+Y), z_p = 0..58 (+Z).
    ZERO horizontal bridges & ZERO >43 deg overhangs:
    - Generous Ø19.30 mm 626ZZ bores + 42.8 deg self-supporting chamfer shoulder (44.0..46.0)
    - Wide open-sided 6.20 x 10.4 mm M3 nut finger windows (40.0..50.4) with 41.2 deg self-supporting roof
    - Two TRUE flat diagonal triangular gussets, ONLY 4 clean M5 mounting holes.
    """
    flange_c1 = rounded_rect(9.5, -39.0, 53.0, 38.5, r=3.0)        # x in [-17.0, +36.0], y in [-58.25, -19.75]
    upper_blk = rounded_rect(7.25, 0.0, 42.5, 40.0, r=2.0)         # x in [-14.0, +28.5], y in [-20.0, +20.0]
    motor_ear = rounded_rect(29.0, 0.0, 26.0, 41.0, r=3.0)         # x in [+16.0, +42.0], y in [-20.5, +20.5]

    c1_m5_holes = unary_union([
        hole(-10.0, -29.5, 5.6),
        hole(-10.0, -51.0, 5.6),
        hole(28.0, -29.5, 5.6),
        hole(28.0, -51.0, 5.6),
    ])
    eaf_m4_holes = unary_union([hole(33.5, -9.0, 4.7), hole(33.5, 9.0, 4.7)])
    c5_m3_holes = unary_union([hole(23.6, -13.0, 3.6), hole(23.6, 13.0, 3.6)])

    def m3_side_windows(hw_y: float) -> Polygon:
        return unary_union([
            box(19.8, 13.0 - hw_y, 29.5, 13.0 + hw_y),
            box(19.8, -13.0 - hw_y, 29.5, -13.0 + hw_y),
        ])

    bore_coupler = hole(0.0, 0.0, 21.0, q=28)
    wrench_slot = box(-6.0, 0.0, 6.0, 22.0)
    bore_626 = hole(0.0, 0.0, 19.30, q=48)
    bore_mid = hole(0.0, 0.0, 15.60, q=28)

    p_0_4 = unary_union([flange_c1, upper_blk, motor_ear]).difference(
        unary_union([bore_coupler, wrench_slot, eaf_m4_holes, c1_m5_holes, c5_m3_holes])
    )
    p_4_12 = unary_union([flange_c1, upper_blk]).difference(
        unary_union([bore_coupler, wrench_slot, c1_m5_holes, c5_m3_holes])
    )

    slabs: List[Tuple[float, float, object]] = [
        (0.0, 4.0, p_0_4),
        (4.0, 12.0, p_4_12),
    ]

    # z_p = 12.0..35.6: clean upper_blk with 0.40 mm wrench-slot taper (26.0..29.6); flat ribs attach 12.0..34.0
    z_pts = [12.0, 26.0] + [round(26.0 + 0.4 * k, 4) for k in range(1, 10)] + [34.0, 35.6]
    for za, zb in zip(z_pts[:-1], z_pts[1:]):
        zc = 0.5 * (za + zb)
        if zc < 26.0:
            hw = 6.0
        elif zc < 29.6:
            hw = max(2.5, 6.0 - (zc - 26.0))
        else:
            hw = 2.5
        cut = unary_union([bore_coupler, box(-hw, 0.0, hw, 22.0), c5_m3_holes])
        slabs.append((za, zb, upper_blk.difference(cut)))

    # z_p = 35.6..38.0: 0.4 mm slices closing wrench slot <=45 deg & tapering bore Ø21.0 -> Ø19.30 (~19.5 deg)
    bore_diams = (20.72, 20.43, 20.15, 19.87, 19.58, 19.30)
    for k, bd in enumerate(bore_diams):
        za = round(35.6 + 0.4 * k, 4)
        zb = round(35.6 + 0.4 * (k + 1), 4)
        zc = 0.5 * (za + zb)
        hw = max(0.0, 2.5 - (zc - 35.5))
        bhole = hole(0.0, 0.0, bd, q=36)
        cut = unary_union([bhole, box(-hw, 0.0, hw, 22.0)]) if hw > 0.35 else bhole
        slabs.append((za, zb, upper_blk.difference(unary_union([cut, c5_m3_holes]))))

    # Rear 626ZZ seat (38.0..44.0): M3 side finger windows open at z_p = 40.0 (10.4 mm tall)
    win_full = m3_side_windows(3.10)
    slabs.append((38.0, 40.0, upper_blk.difference(unary_union([bore_626, c5_m3_holes]))))
    slabs.append((40.0, 44.0, upper_blk.difference(unary_union([bore_626, c5_m3_holes, win_full]))))

    # 42.8 deg self-supporting bearing retaining chamfer (44.0..46.0: Ø19.30 -> Ø15.60, ZERO horizontal bridge)
    for k, cd in enumerate((18.56, 17.82, 17.08, 16.34, 15.60)):
        za = round(44.0 + 0.4 * k, 4)
        zb = round(44.0 + 0.4 * (k + 1), 4)
        slabs.append((za, zb, upper_blk.difference(unary_union([hole(0.0, 0.0, cd, q=36), c5_m3_holes, win_full]))))

    # Center separator (46.0..50.4) with open M3 finger windows
    slabs.append((46.0, 50.4, upper_blk.difference(unary_union([bore_mid, c5_m3_holes, win_full]))))

    # 41.2 deg self-supporting M3 window roof (50.4..53.6, zero bridge) + front 626ZZ seat starting at 52.0
    roof_hws = (2.75, 2.40, 2.05, 1.70, 1.36, 1.02, 0.68, 0.34)
    for k, rhw in enumerate(roof_hws):
        za = round(50.4 + 0.4 * k, 4)
        zb = round(50.4 + 0.4 * (k + 1), 4)
        b_cur = bore_mid if za < 52.0 - 1e-6 else bore_626
        slabs.append((za, zb, upper_blk.difference(unary_union([b_cur, c5_m3_holes, m3_side_windows(rhw)]))))

    # Remaining front 626ZZ seat (53.6..58.0, closed outer M3 wall)
    slabs.append((53.6, 58.0, upper_blk.difference(unary_union([bore_626, c5_m3_holes]))))

    # Two exact flat-sloped triangular gussets beneath upper_blk (ZERO stairs, ZERO overhangs)
    ribs = [
        (-1.5, 4.5, -20.0, -58.25, 12.0, 34.0),
        (12.5, 18.5, -20.0, -58.25, 12.0, 34.0),
    ]
    return slabs, ribs


def make_c5r_slabs() -> List[Tuple[float, float, object]]:
    """C5R encoder cap: 42.5 x 36.0 x 24.5 mm, printed upside down (front face at z_p=0, leg rises to z_p=24.5).
    Simplified to 2 slabs (ZERO bridges, ZERO overhangs, ZERO deep counterbores):
    straight Ø3.6 M3 through-holes take M3x40 + 3x7x0.5 washers openly on the flat front face.
    """
    faceplate = rounded_rect(7.25, 0.0, 42.5, 36.0, r=3.0)  # x in [-14.0, +28.5], y in [-18.0, +18.0]
    m3_holes = unary_union([hole(23.6, -13.0, 3.6), hole(23.6, 13.0, 3.6)])
    sensor_window = hole(0.0, 0.0, 11.0, q=28)

    # Four diagonal M2/M2.5 slots (2.9 mm wide) fitting square 12x12 to 24x24 mm AS5048A / MT6835 boards
    diag_slots = []
    for ang_deg in (45.0, 135.0, 225.0, 315.0):
        c, s = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
        diag_slots.append(slot_seg(8.48 * c, 8.48 * s, 17.5 * c, 17.5 * s, 2.9))

    plate_cut = faceplate.difference(unary_union([sensor_window, m3_holes] + diag_slots))

    # Outer leg (x in [+18.0, +28.5], y in [-18.0, +18.0]) minus gear clearance circle Ø44.4 mm
    leg_raw = faceplate.intersection(box(18.0, -19.0, 29.0, 19.0))
    gear_clear = hole(0.0, 0.0, 44.4, q=32)
    leg_base = leg_raw.difference(gear_clear)

    return [
        (0.0, 2.8, plate_cut),
        (2.8, DZ_C5_HEIGHT, leg_base.difference(m3_holes)),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any stale STL in output folder first
    for old in OUT_DIR.glob("*.stl"):
        old.unlink()

    c1r_slabs, c1r_ribs = make_c1r_slabs()
    c1_zoom_pos_x = (mirror_slabs_x(c1r_slabs), mirror_ribs_x(c1r_ribs))
    c1_focus_neg_x = (c1r_slabs, c1r_ribs)
    c2r_slabs, c2r_ribs = make_c2r_slabs()
    c2l_pair = (mirror_slabs_x(c2r_slabs), mirror_ribs_x(c2r_ribs))
    c2r_pair = (c2r_slabs, c2r_ribs)
    c5r_slabs = make_c5r_slabs()
    c5l_slabs = mirror_slabs_x(c5r_slabs)
    c3_slabs = make_c3_slabs()
    c4_slabs = make_c4_slabs()
    t1_slabs = make_t1_slabs()

    # Store exact det=+1 rigid transform rows (row-major 4x4) from print-bed coords to global assembly coords
    def mat_rx(deg: float, tx: float, ty: float, tz: float):
        a = math.radians(deg)
        c, s = round(math.cos(a), 12), round(math.sin(a), 12)
        return [[1, 0, 0, tx], [0, c, -s, ty], [0, s, c, tz], [0, 0, 0, 1]]

    def mat_ry(deg: float, tx: float, ty: float, tz: float):
        a = math.radians(deg)
        c, s = round(math.cos(a), 12), round(math.sin(a), 12)
        return [[c, 0, s, tx], [0, 1, 0, ty], [-s, 0, c, tz], [0, 0, 0, 1]]

    specs = [
        ("C3_nikon_foot_riser_22p5mm.stl", (c3_slabs, ()), 1, "Nikon stock foot riser 22.5 mm", mat_rx(-90, 0.0, -H_AXIS, 30.0), False),
        ("C4_rear_camera_cradle.stl", (c4_slabs, ()), 1, "Camera rear solid pedestal 54.5 mm (+3 mm EVA)", mat_rx(-90, 0.0, -H_AXIS, -65.0), False),
        ("C1L_focus_stand.stl", c1_focus_neg_x, 1, "Focus side breadboard stand (-X)", mat_ry(180, 0.0, 0.0, Z_FOCUS_GEAR + DZ_C2_REAR_OFF), False),
        ("C1R_zoom_stand.stl", c1_zoom_pos_x, 1, "Zoom side breadboard stand (+X)", mat_ry(180, 0.0, 0.0, Z_ZOOM_GEAR + DZ_C2_REAR_OFF), False),
        ("C2L_focus_motor_bearing_block.stl", c2l_pair, 1, "Focus EAFN + 2x626ZZ block (-X)", mat_rx(0, -X_SHAFT_NOMINAL, 0.0, Z_FOCUS_GEAR + DZ_C2_REAR_OFF), False),
        ("C2R_zoom_motor_bearing_block.stl", c2r_pair, 1, "Zoom EAFN + 2x626ZZ block (+X)", mat_rx(0, X_SHAFT_NOMINAL, 0.0, Z_ZOOM_GEAR + DZ_C2_REAR_OFF), False),
        ("C5L_focus_encoder_cap.stl", (c5l_slabs, ()), 1, "Focus encoder cap (-X, flip onto C2)", mat_rx(180, -X_SHAFT_NOMINAL, 0.0, Z_FOCUS_GEAR - 14.0 + DZ_C5_HEIGHT), False),
        ("C5R_zoom_encoder_cap.stl", (c5r_slabs, ()), 1, "Zoom encoder cap (+X, flip onto C2)", mat_rx(180, X_SHAFT_NOMINAL, 0.0, Z_ZOOM_GEAR - 14.0 + DZ_C5_HEIGHT), False),
        ("T1_m5_nut_wrench_8mm.stl", (t1_slabs, ()), 1, "Dual-end 8.5 mm M5 nut holder finger wrench", mat_rx(0, 0.0, 0.0, 0.0), True),
    ]

    manifest = []
    for fname, (slabs, ribs), qty, desc, xform, is_tool in specs:
        verts, faces = build_solid_from_slabs(slabs, sloped_ribs=ribs)
        out_path = OUT_DIR / fname
        write_binary_stl(out_path, verts, faces, f"V7p2_PLA_{fname}")
        vmin = verts.min(axis=0).tolist()
        vmax = verts.max(axis=0).tolist()
        dims = (verts.max(axis=0) - verts.min(axis=0)).tolist()
        print(f"Built {fname}: verts={len(verts)} tris={len(faces)} dims={[round(d, 2) for d in dims]}")
        manifest.append({
            "file": fname,
            "qty": qty,
            "desc": desc,
            "verts": len(verts),
            "tris": len(faces),
            "bounds_min": vmin,
            "bounds_max": vmax,
            "dims_mm": dims,
            "xform_4x4": xform,
            "is_tool": is_tool,
        })

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(manifest)} STL files to {OUT_DIR}")


if __name__ == "__main__":
    main()
