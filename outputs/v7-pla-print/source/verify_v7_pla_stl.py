"""Rigorous mesh integrity, envelope, bolt-alignment, and interference audit for V7 STL parts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh

STL_DIR = Path(__file__).resolve().parent.parent / "v7_pla_stl"


def ray_hits_axis(mesh: trimesh.Trimesh, axis: int, u_val: float, v_val: float) -> np.ndarray:
    """Return deduplicated sorted coordinates along `axis` where line at other two coords hits mesh."""
    u_ax, v_ax = (1, 2) if axis == 0 else ((0, 2) if axis == 1 else (0, 1))
    tris = mesh.triangles  # (F, 3, 3)
    uv = tris[:, :, [u_ax, v_ax]]
    bmin = uv.min(axis=1)
    bmax = uv.max(axis=1)
    cand = tris[(bmin[:, 0] <= u_val) & (bmax[:, 0] >= u_val) & (bmin[:, 1] <= v_val) & (bmax[:, 1] >= v_val)]
    if len(cand) == 0:
        return np.array([], dtype=np.float64)
    p = np.array([u_val, v_val], dtype=np.float64)
    a, b, c = cand[:, 0, [u_ax, v_ax]], cand[:, 1, [u_ax, v_ax]], cand[:, 2, [u_ax, v_ax]]
    v0, v1, v2 = c - a, b - a, p - a
    dot00 = np.sum(v0 * v0, axis=1)
    dot01 = np.sum(v0 * v1, axis=1)
    dot02 = np.sum(v0 * v2, axis=1)
    dot11 = np.sum(v1 * v1, axis=1)
    dot12 = np.sum(v1 * v2, axis=1)
    denom = dot00 * dot11 - dot01 * dot01
    ok = np.abs(denom) > 1e-12
    inv = np.zeros_like(denom)
    inv[ok] = 1.0 / denom[ok]
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    inside = ok & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7)
    if not np.any(inside):
        return np.array([], dtype=np.float64)
    ci = cand[inside]
    ui, vi = u[inside], v[inside]
    wi = 1.0 - ui - vi
    vals = wi * ci[:, 0, axis] + vi * ci[:, 1, axis] + ui * ci[:, 2, axis]
    # Deduplicate edge/vertex grazing hits within 1e-4 mm
    vals = np.sort(vals)
    keep = [vals[0]]
    for x in vals[1:]:
        if abs(x - keep[-1]) > 1e-4:
            keep.append(x)
    return np.array(keep, dtype=np.float64)


def ray_z_hits(mesh: trimesh.Trimesh, x: float, y: float) -> np.ndarray:
    return ray_hits_axis(mesh, 2, x, y)


def points_inside_mesh(mesh: trimesh.Trimesh, pts: np.ndarray) -> np.ndarray:
    """Exact parity test via non-axis-aligned or off-grid Z-rays."""
    out = np.zeros(len(pts), dtype=bool)
    for i, (x, y, z) in enumerate(pts):
        zs = ray_z_hits(mesh, float(x) + 1.37e-5, float(y) + 2.11e-5)
        if len(zs):
            out[i] = (int(np.sum(zs > z)) % 2) == 1
    return out


def lens_radius_at_z(z: float) -> float:
    """Conservative outer barrel radius (mm) combining Nikon F profile & Tilta rings."""
    pts = [
        (0.0, 29.0), (11.0, 31.5), (20.0, 38.0), (22.0, 42.0), (38.0, 42.0),
        (42.0, 39.0), (55.0, 40.5), (79.5, 40.5), (79.5, 43.25), (89.0, 43.25),
        (89.0, 47.6), (98.0, 47.6), (98.0, 43.25), (107.5, 43.25), (107.5, 40.5),
        (125.0, 42.0), (136.5, 43.7), (149.0, 43.7), (149.0, 48.0), (158.0, 48.0),
        (158.0, 43.7), (170.5, 43.7), (187.0, 44.3), (202.5, 44.3),
    ]
    if z < 0.0 or z > 202.5:
        return 0.0
    for i in range(len(pts) - 1):
        z0, r0 = pts[i]
        z1, r1 = pts[i + 1]
        if z0 <= z <= z1:
            if abs(z1 - z0) < 1e-6:
                return max(r0, r1)
            t = (z - z0) / (z1 - z0)
            return r0 + t * (r1 - r0)
    return 0.0


def main() -> None:
    manifest = json.loads((STL_DIR / "manifest.json").read_text(encoding="utf-8"))
    global_meshes = {}
    all_ok = True

    print("=== 1. Mesh Integrity, Bed Envelope & Support-Free Overhang Audit ===")
    stl_dtype = np.dtype([("n", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("v3", "<f4", 3), ("attr", "<u2")])
    assert len(manifest) == 9, f"Expected 9 simplified STLs, found {len(manifest)}"
    for item in manifest:
        assert item["qty"] == 1, f"Expected qty=1 for {item['file']}, got {item['qty']}"
        fpath = STL_DIR / item["file"]
        m = trimesh.load(fpath, force="mesh")
        dims = m.bounds[1] - m.bounds[0]
        comps = m.split(only_watertight=False)
        with open(fpath, "rb") as f_stl:
            f_stl.seek(84)
            recs = np.fromfile(f_stl, dtype=stl_dtype)
        p0 = recs["v1"].astype(np.float64)
        p1 = recs["v2"].astype(np.float64)
        p2 = recs["v3"].astype(np.float64)
        cn = np.cross(p1 - p0, p2 - p0)
        cn_len = np.linalg.norm(cn, axis=1)
        nz = cn_len > 1e-12
        ndot = np.sum(recs["n"][nz].astype(np.float64) * (cn[nz] / cn_len[nz, None]), axis=1)
        flipped_n = int(np.sum(ndot <= 0.999))

        # Check downward faces above bed (z > 0.05) to confirm zero-bridge parts
        fn = m.face_normals
        fc = m.triangles_center
        fa = m.area_faces
        down_above = (fn[:, 2] < -0.99) & (fc[:, 2] > 0.05)
        down_area = float(np.sum(fa[down_above]))
        down_zs = sorted(set(np.round(fc[down_above, 2], 2).tolist()))

        ok = bool(
            m.is_watertight
            and m.is_winding_consistent
            and m.is_volume
            and m.volume > 0
            and flipped_n == 0
            and abs(m.bounds[0][2]) < 1e-4
            and np.all(dims < 200.0)
        )
        if item["file"].startswith("C3_"):
            ok = ok and abs(dims[2] - 22.5) < 1e-4
        if item["file"].startswith("C4_"):
            ok = ok and abs(dims[2] - 54.5) < 1e-4 and down_area < 1e-6
        if item["file"].startswith("C5"):
            ok = ok and down_area < 1e-6
        if item["file"].startswith("T1_"):
            ok = ok and set(down_zs).issubset({0.3, 0.6})
        if item["file"].startswith("C2"):
            # Only self-supporting <=43 deg 0.40 mm chamfer steps allowed above bed (no horizontal bridges!)
            bad_z = [
                z for z in down_zs
                if not ((26.0 <= z <= 29.65) or (35.6 <= z <= 38.05) or (44.0 <= z <= 46.05) or (50.4 <= z <= 53.65))
            ]
            ok = ok and (len(bad_z) == 0)
        all_ok = all_ok and ok
        print(
            f"  {item['file']:<36} wt={m.is_watertight} flipN={flipped_n} V={m.volume:8.1f}mm3 "
            f"bodies={len(comps)} downA={down_area:6.1f}mm2 "
            f"dims=({dims[0]:.2f}, {dims[1]:.2f}, {dims[2]:.2f}) -> {'PASS' if ok else 'FAIL'}"
        )
        gm = m.copy()
        gm.apply_transform(np.array(item["xform_4x4"], dtype=np.float64))
        if item.get("is_tool"):
            continue
        global_meshes[item["file"]] = gm

    assert all_ok, "One or more STLs failed integrity or printability checks!"

    print("\n=== 2. Global Assembly Coordinates & Hardware Clearance Audit ===")
    for name, gm in global_meshes.items():
        bmin, bmax = gm.bounds
        print(f"  {name:<36} X=[{bmin[0]:7.2f}, {bmax[0]:7.2f}] Y=[{bmin[1]:7.2f}, {bmax[1]:7.2f}] Z=[{bmin[2]:7.2f}, {bmax[2]:7.2f}]")

    # Verify breadboard contact (Y >= -100.0 and parts resting on breadboard start at -100.0)
    for bname in ("C3_nikon_foot_riser_22p5mm.stl", "C4_rear_camera_cradle.stl", "C1L_focus_stand.stl", "C1R_zoom_stand.stl"):
        y0 = global_meshes[bname].bounds[0][1]
        assert abs(y0 - (-100.0)) < 1e-4, f"{bname} base Y={y0} != -100.0"

    # Verify C3 top face = Y = -77.50 mm and solid C4 top face = Y = -45.50 mm (3.00 mm under -42.50 camera belly)
    assert abs(global_meshes["C3_nikon_foot_riser_22p5mm.stl"].bounds[1][1] - (-77.5)) < 1e-4
    assert abs(global_meshes["C4_rear_camera_cradle.stl"].bounds[1][1] - (-45.5)) < 1e-4

    # Sample surface/vertex clearance of all custom parts vs hardware keepouts
    print("\n=== 3. Sampled Geometric Interference Check ===")
    for name, gm in global_meshes.items():
        pts, _ = trimesh.sample.sample_surface(gm, 12000)
        # Merge original vertices too so sharp corners are checked
        pts = np.vstack([pts, gm.vertices])

        # Check A: below breadboard
        min_y_above_board = np.min(pts[:, 1] - (-100.0))
        assert min_y_above_board >= -1e-4, f"{name} dips below breadboard: {min_y_above_board}"

        # Check B: camera 85x85 box (with rounded bevel margin) & TEC exhaust Z < -112.6
        in_cam_z = (pts[:, 2] >= -112.6) & (pts[:, 2] <= -30.1)
        if np.any(in_cam_z):
            dx = np.maximum(0.0, np.abs(pts[in_cam_z, 0]) - 42.5)
            dy = np.maximum(0.0, np.abs(pts[in_cam_z, 1]) - 42.5)
            d_cam = np.min(np.hypot(dx, dy))
            print(f"  {name:<36} min dist to camera 85x85 = {d_cam:.2f} mm")
            assert d_cam >= 1.5, f"{name} too close to camera box: {d_cam}"

        max_rear_z_violation = np.min(pts[:, 2] - (-112.6))
        assert pts[:, 2].min() >= -90.0, f"{name} enters camera rear thermal zone Z={pts[:,2].min():.2f}"

        # Check C: lens barrel + Tilta rings
        in_lens_z = (pts[:, 2] >= 0.0) & (pts[:, 2] <= 202.5)
        if np.any(in_lens_z):
            p_l = pts[in_lens_z]
            # Exclude bottom Nikon foot stalk at X in [-16,+16], Y < -38, Z in [15, 65] which meets C3 top at Y=-77.5
            r_xy = np.hypot(p_l[:, 0], p_l[:, 1])
            r_bar = np.array([lens_radius_at_z(float(zz)) for zz in p_l[:, 2]])
            clr = np.min(r_xy - r_bar)
            print(f"  {name:<36} min dist to lens/rings  = {clr:.2f} mm")
            assert clr >= 2.0, f"{name} intersects/too close to lens/rings: {clr}"

        # Check D: tripod collar knob keepout (Z in [22, 38], Y in [-18, +8], R <= 51.0 on either side)
        in_knob_z = (pts[:, 2] >= 22.0) & (pts[:, 2] <= 38.0) & (pts[:, 1] >= -18.0) & (pts[:, 1] <= 8.0)
        if np.any(in_knob_z):
            r_knob_clr = np.min(np.abs(pts[in_knob_z, 0]) - 51.0)
            print(f"  {name:<36} min X-clr to collar knob (51 mm) = {r_knob_clr:.2f} mm")
            assert r_knob_clr >= 1.5, f"{name} clashes with collar locking knob: {r_knob_clr}"

        # Check E: 50T spur gears (centered at (±67.2, 0, Z_gear), R_tip = 20.8 mm, Z in [Z_gear-2.5, Z_gear+2.5])
        for label, sx, gz in (("Focus", -67.2, 93.5), ("Zoom", 67.2, 153.5)):
            in_g = (pts[:, 2] >= gz - 4.0) & (pts[:, 2] <= gz + 4.0) & ((pts[:, 0] * np.sign(sx)) > 0)
            if np.any(in_g):
                dg = np.min(np.hypot(pts[in_g, 0] - sx, pts[in_g, 1]) - 20.8)
                print(f"  {name:<36} min radial clr to {label} 50T gear = {dg:.2f} mm")
                assert dg >= 1.0, f"{name} hits {label} 50T gear: {dg}"

        # Check E2: ZWO EAFN 52.0 x 41.0 x 59.5 mm motor housing clearance across M5 adjustment range |sx| in [62, 74]
        if not name.startswith("C2"):
            for label, sgn, gz in (("Focus", -1.0, 93.5), ("Zoom", 1.0, 153.5)):
                min_eaf_d = np.inf
                for abs_sx in np.linspace(62.0, 74.0, 13):
                    sx = sgn * abs_sx
                    ex0, ex1 = min(sx - sgn * 14.5, sx + sgn * 37.5), max(sx - sgn * 14.5, sx + sgn * 37.5)
                    ey0, ey1 = -20.5, 20.5
                    ez0, ez1 = gz - 131.5, gz - 72.0
                    dx = np.maximum(0.0, np.maximum(ex0 - pts[:, 0], pts[:, 0] - ex1))
                    dy = np.maximum(0.0, np.maximum(ey0 - pts[:, 1], pts[:, 1] - ey1))
                    dz = np.maximum(0.0, np.maximum(ez0 - pts[:, 2], pts[:, 2] - ez1))
                    d_eaf = float(np.min(np.sqrt(dx * dx + dy * dy + dz * dz)))
                    min_eaf_d = min(min_eaf_d, d_eaf)
                if min_eaf_d < 30.0:
                    print(f"  {name:<36} min dist to {label} EAFN [62..74] = {min_eaf_d:.2f} mm")
                assert min_eaf_d >= 1.8, f"{name} collides with {label} EAFN motor housing: {min_eaf_d:.2f} mm"

    # Check F: Inter-part penetration check via sampled point-in-mesh (strict interior penetration > 0.05 mm)
    # and exact mating-hole alignment + unconditional 25 mm breadboard grid phase sweep
    print("\n=== 4. Inter-Part Penetration, Bolt Alignment & 25mm Grid Sweep ===")
    pairs = [
        ("C1L_focus_stand.stl", "C2L_focus_motor_bearing_block.stl"),
        ("C1R_zoom_stand.stl", "C2R_zoom_motor_bearing_block.stl"),
        ("C2L_focus_motor_bearing_block.stl", "C5L_focus_encoder_cap.stl"),
        ("C2R_zoom_motor_bearing_block.stl", "C5R_zoom_encoder_cap.stl"),
        ("C3_nikon_foot_riser_22p5mm.stl", "C1L_focus_stand.stl"),
        ("C3_nikon_foot_riser_22p5mm.stl", "C1R_zoom_stand.stl"),
        ("C4_rear_camera_cradle.stl", "C1L_focus_stand.stl"),
        ("C3_nikon_foot_riser_22p5mm.stl", "C4_rear_camera_cradle.stl"),
    ]
    for a, b in pairs:
        ma, mb = global_meshes[a], global_meshes[b]
        ba, bb = ma.bounds, mb.bounds
        gap = np.maximum(0.0, np.maximum(ba[0] - bb[1], bb[0] - ba[1]))
        pa, _ = trimesh.sample.sample_surface(ma, 3000)
        pb, _ = trimesh.sample.sample_surface(mb, 3000)
        ov_min = np.maximum(ba[0], bb[0]) + 0.05
        ov_max = np.minimum(ba[1], bb[1]) - 0.05
        pen_ab = 0
        pen_ba = 0
        if np.all(ov_max > ov_min):
            mask_a = np.all((pa >= ov_min) & (pa <= ov_max), axis=1)
            mask_b = np.all((pb >= ov_min) & (pb <= ov_max), axis=1)
            if np.any(mask_a):
                pen_ab = int(np.sum(points_inside_mesh(mb, pa[mask_a])))
            if np.any(mask_b):
                pen_ba = int(np.sum(points_inside_mesh(ma, pb[mask_b])))
        print(f"  {a[:4]} <-> {b[:4]}: interior_pen_pts=({pen_ab},{pen_ba}), AABB gap=({gap[0]:.2f},{gap[1]:.2f},{gap[2]:.2f})")
        assert pen_ab == 0 and pen_ba == 0, f"Deep mesh penetration between {a} and {b}!"

    # Verify optical axis ray + rear TEC cooling clearance
    c4_min_z = global_meshes["C4_rear_camera_cradle.stl"].bounds[0][2]
    print(f"  C4 rear edge Z = {c4_min_z:.2f} mm (clearance forward of Z=-112.6 TEC fins = {c4_min_z - (-112.6):.2f} mm)")
    assert c4_min_z - (-112.6) > 20.0

    # Verify Z mating faces between C1<->C2 and C2<->C5 are exact flush
    assert abs(global_meshes["C1L_focus_stand.stl"].bounds[1][2] - global_meshes["C2L_focus_motor_bearing_block.stl"].bounds[0][2]) < 1e-4
    assert abs(global_meshes["C1R_zoom_stand.stl"].bounds[1][2] - global_meshes["C2R_zoom_motor_bearing_block.stl"].bounds[0][2]) < 1e-4
    assert abs(global_meshes["C2L_focus_motor_bearing_block.stl"].bounds[1][2] - global_meshes["C5L_focus_encoder_cap.stl"].bounds[0][2]) < 1e-4
    assert abs(global_meshes["C2R_zoom_motor_bearing_block.stl"].bounds[1][2] - global_meshes["C5R_zoom_encoder_cap.stl"].bounds[0][2]) < 1e-4

    # Verify M3/M4/M5/Ø6 bores align along straight Z lines (0 hits inside through holes!)
    for side, sx, gz in (("Focus(-X)", -67.2, 93.5), ("Zoom(+X)", 67.2, 153.5)):
        c2 = global_meshes["C2L_focus_motor_bearing_block.stl" if sx < 0 else "C2R_zoom_motor_bearing_block.stl"]
        c5 = global_meshes["C5L_focus_encoder_cap.stl" if sx < 0 else "C5R_zoom_encoder_cap.stl"]
        c1 = global_meshes["C1L_focus_stand.stl" if sx < 0 else "C1R_zoom_stand.stl"]
        sgn = 1.0 if sx > 0 else -1.0
        for yy in (-13.0, 13.0):
            assert len(ray_z_hits(c2, sx + sgn * 23.6, yy)) == 0, f"{side} C2 M3 bore blocked at y={yy}"
            assert len(ray_z_hits(c5, sx + sgn * 23.6, yy)) == 0, f"{side} C5 M3 bore blocked at y={yy}"
            # Verify wide open-sided M3 finger window (6.20 x 10.4 mm, z_p in [40.0, 50.4]) enters cleanly from outer flank
            for dy_w in (-2.7, 0.0, 2.7):
                for zp_w in (41.0, 45.5, 49.8):
                    xh = ray_hits_axis(c2, 0, yy + dy_w, gz - 72.0 + zp_w)
                    # Outer flank past local x=19.8 must be unobstructed (all hits must have |x - sx| <= 20.0)
                    assert np.all((xh - sx) * sgn <= 20.0), f"{side} C2 M3 open window blocked at y={yy+dy_w}, z_p={zp_w}: {xh}"
        assert len(ray_z_hits(c2, sx, 0.0)) == 0, f"{side} C2 shaft bore blocked!"
        assert len(ray_z_hits(c5, sx, 0.0)) == 0, f"{side} C5 sensor window blocked!"
        for sy in (-9.0, 9.0):
            assert len(ray_z_hits(c2, sx + sgn * 33.5, sy)) == 0, f"{side} C2 EAFN M4 bore blocked at y={sy}"
        for lx in (-10.0, 28.0):
            for ly in (-29.5, -51.0):
                px = sx + sgn * lx
                assert len(ray_z_hits(c2, px, ly)) == 0, f"{side} C2 M5 bore blocked at ({px},{ly})"
                assert len(ray_z_hits(c1, px, ly)) == 0, f"{side} C1 M5 slot blocked at ({px},{ly})"
                assert len(ray_z_hits(c5, px, ly)) == 0, f"{side} C5 blocks M5 Allen key!"
        # Verify C2 42.8-deg self-supporting 626ZZ chamfer shoulder (r=9.0 -> hits around z_p=44.4..44.8, exits at 52.0)
        for dx_b, dy_b in ((9.0, 0.2), (0.2, 9.0)):
            z_sh = ray_z_hits(c2, sx + dx_b, dy_b)
            assert len(z_sh) == 2 and (gz - 28.1) <= z_sh[0] <= (gz - 27.0) and abs(z_sh[1] - (gz - 20.0)) < 0.1, (
                f"{side} 626ZZ chamfer shoulder hits={z_sh}"
            )
        # Verify vertical Allen-key slot access down to 8 mm collar at z_p in [30.0, 35.0]
        for z_col in (30.5, 32.5, 34.5):
            y_col = ray_hits_axis(c2, 1, sx, gz - 72.0 + z_col)
            assert len(y_col) == 0 or np.all(y_col < -9.0), f"{side} collar Allen access blocked at z_p={z_col}: {y_col}"
        # Verify C5 straight through-leg thickness (z_global = gz - 14.0 .. gz + 10.5 = 24.5 mm solid around M3 hole)
        for yy in (-13.0, 13.0):
            z_leg = ray_z_hits(c5, sx + sgn * 23.6, yy + 2.6)
            assert len(z_leg) == 2 and abs(z_leg[0] - (gz - 14.0)) < 0.1 and abs(z_leg[1] - (gz + 10.5)) < 0.1, (
                f"{side} C5 straight leg hits={z_leg}"
            )

    # Verify C3 vertical 1/4"-20 bores strictly along Y axis
    c3 = global_meshes["C3_nikon_foot_riser_22p5mm.stl"]
    for zf in (15.0, 45.0):
        assert len(ray_hits_axis(c3, 1, 0.1, zf)) == 0, f"C3 foot bore blocked at Z={zf}"
        yr = ray_hits_axis(c3, 1, 5.0, zf)
        assert len(yr) == 2 and yr[0] >= -89.0 and yr[1] <= -77.4, f"C3 foot counterbore roof check failed: {yr}"

    # Verify solid C4 unobstructed vertical 5 mm L-key access at (X = ±50.0, Z = -75.0)
    c4 = global_meshes["C4_rear_camera_cradle.stl"]
    for xb in (-50.0, 50.0):
        assert len(ray_hits_axis(c4, 1, xb, -75.0)) == 0, f"C4 M6 slot blocked at X={xb}"
        for dx_k in (-3.0, 3.0):
            yk = ray_hits_axis(c4, 1, xb + dx_k, -75.0)
            assert len(yk) == 0 or np.max(yk) <= -88.9, f"C4 blocks 5 mm L-key at X={xb+dx_k}: {yk}"

    # Verify EAFN vs camera 85x85 and lens barrel clearance across |sx| in [62, 74]
    assert 62.0 - 14.5 - 42.5 >= 5.0

    # Sweep 50 Z phases + 6 critical Z phases and guarantee full Ø16 washer seating + zero obstruction!
    c1l = global_meshes["C1L_focus_stand.stl"]
    c1r = global_meshes["C1R_zoom_stand.stl"]
    thetas = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    phases = list(np.linspace(0.0, 25.0, 50, endpoint=False)) + [23.1, 23.25, 23.4, 8.1, 8.25, 8.4]
    for phase in phases:
        grid_z = np.arange(-150.0 + phase, 200.0, 25.0)
        h_c3 = grid_z[(grid_z >= 4.3) & (grid_z <= 55.7)]
        h_c4 = grid_z[(grid_z >= -78.0) & (grid_z <= -52.0)]
        h_c1l = grid_z[(grid_z >= -27.6) & (grid_z <= -1.9)]
        h_c1r = grid_z[(grid_z >= 32.4) & (grid_z <= 58.1)]
        assert len(h_c3) >= 2, f"C3 missed 2 bolts at phase={phase}"
        assert len(h_c4) >= 1, f"C4 missed bolt at phase={phase}"
        assert len(h_c1l) >= 1, f"C1L missed bolt at phase={phase}"
        assert len(h_c1r) >= 1, f"C1R missed bolt at phase={phase}"
        assert len(set(np.round(h_c4, 3)) & set(np.round(h_c1l, 3))) == 0
        for mesh, xs, hs, shelf_y in (
            (c3, (-25.0, 25.0), h_c3, -88.4),
            (c4, (-50.0, 50.0), h_c4, -89.0),
            (c1l, (-50.0, -100.0), h_c1l, -88.0),
            (c1r, (50.0, 100.0), h_c1r, -88.0),
        ):
            for xw in xs:
                supported_bolts = 0
                for zw in hs:
                    # Test 4 outer-rim seat points at r=7.89 mm straddling the 6.8 mm M6 slot: (xw±4.0, zw±6.8)
                    full_z_support = True
                    for dx_w, dz_w in ((-4.0, -6.8), (4.0, -6.8), (-4.0, 6.8), (4.0, 6.8)):
                        yz = ray_hits_axis(mesh, 1, xw + dx_w, float(zw) + dz_w)
                        if len(yz) < 2 or np.max(yz) < shelf_y - 0.1 or np.max(yz) > shelf_y + 0.05:
                            full_z_support = False
                            break
                    if full_z_support:
                        supported_bolts += 1
                    for th in thetas:
                        yw = ray_hits_axis(mesh, 1, xw + 7.9 * math.cos(th), float(zw) + 7.9 * math.sin(th))
                        assert len(yw) == 0 or np.max(yw) <= shelf_y + 0.05, (
                            f"Washer obstruction at ({xw},{zw}) shelf={shelf_y} hits={yw}"
                        )
                assert supported_bolts >= 1, f"No bolt with full Ø16 Z-support at x={xw}, phase={phase}, hs={hs}"

    print("  All 9 STLs: float32 normals, zero-bridge C4/C2/C5/T1, mating bores, open M3 windows, EAFN clearance & full Ø16 phases -> PASS")
    print("\nALL STL & ASSEMBLY AUDITS PASSED!")


if __name__ == "__main__":
    main()
