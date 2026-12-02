"""Pixel-domain residual of one fixed operator (the 2026-11-29 remap2d parametric fit): where it sits in the
band and how it moves between views.

Usage: python probe_floor.py <run dir containing diagnose_scan30m_circ.json>
"""
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, "scripts/tools")
import calibrate_13x13_degradation_operator as op

core = op.core
torch.set_num_threads(10)
O = pathlib.Path(sys.argv[1])
cache = pathlib.Path("runs/20261129_raw_domain_mle_100m/raw_roi_cache")
calib = json.loads(open("runs/20261129_raw_domain_mle_100m/calibration_30m_raw_and_2d.json").read())
meta, masters, geom = op.load_cache(cache)
tc, tb = calib["target_crosshair_30m"], calib["target_border_30m"]
cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": tc["dx_s17_px"], "dy": tc["dy_s17_px"]}
ref = calib["models"]["R2D_P1_gap_sa"]
p = ref["params"]
crn = core.GPUCommonRandomRays(1_000_000, geom.pix_um, torch.device("cpu"), seed=42)
tr = core.trace_rays_gpu(crn, core.OpticalParams(**p))
J = json.load(open(O / "diagnose_scan30m_circ.json"))
gfile = O / "gauge_reference.json"
if gfile.exists():
    ref_scale = json.load(open(gfile))["fits"]["evenodd_fixed_r2d_p1_gap_sa"]["reference"]["p_norm_scale"]
    print(f"unit of the disparities below: pupil scale of the diagnose ray set (core.trace_rays_gpu, 1e6 rays, seed 42) = {tr['p_norm_scale']:.5f}; "
          f"reference scale of the same optics (9.6e7 rays) = {ref_scale:.5f}; multiply D by {tr['p_norm_scale'] / ref_scale:.4f} for the reference unit")
Dhat = {r["id"]: r["D_hat"] for r in J["candidates"]["R2D_P1_gap_sa"]["stations"]}
sts = {s["id"]: s for s in meta["stations"] if s["dataset"] == "scan30m_200mm"}
res = {}
for sid in ["s17_core_f32570", "s04_ref_pos_f32344", "s16_core_f32555"]:
    st = op.pack_station(sts[sid], cache, meta, masters, geom, cross, 0.3726)
    E = op.render_views(tr, st, Dhat[sid], p["sigma_edge_px"], ref["h_border_fit_30m"], tb["alpha_border_w_over_rin"], None)
    ph = op.photometric_fit(st, E, ("circ",))
    pk = st["packs"]["circ"]
    rel = ph["rel"].numpy()
    s = pk["s"]
    inner = st["ring"][pk["vk"]] <= 4.5
    zones = {"bright s<-4": s < -4, "edge |s|<=3": np.abs(s) <= 3, "dark s>4": s > 4}
    tot = float(np.sum(rel[inner] ** 2))
    print(sid, "D", Dhat[sid], "a", round(ph["a"], 4), "b", round(ph["b"], 4),
          "| rel rms by zone", {k: round(float(np.sqrt(np.mean(rel[m & inner] ** 2))), 4) for k, m in zones.items()},
          "| share of the squared residual of the whole band", {k: round(float(np.sum(rel[m & inner] ** 2)) / tot, 3) for k, m in zones.items()})
    nv = len(st["views"])
    R = np.full((nv, st["h_ml"], st["w_ml"]), np.nan, np.float32)
    R[pk["vk"], pk["ly"].numpy(), pk["lx"].numpy()] = rel
    S = np.full((st["h_ml"], st["w_ml"]), np.nan, np.float32)
    S[pk["ly"].numpy(), pk["lx"].numpy()] = s
    res[sid] = (R, S, st)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return round(float(np.corrcoef(a[m], b[m])[0, 1]), 3), int(m.sum())


def vidx(st, dv, du):
    return int(np.nonzero((st["views"][:, 0] == dv) & (st["views"][:, 1] == du))[0][0])


R17, S17, st17 = res["s17_core_f32570"]
R04, S04, st04 = res["s04_ref_pos_f32344"]
bright17 = S17 < -4
a = np.where(bright17, R17[vidx(st17, 0, 0)], np.nan)
for dv, du in [(0, 1), (0, 4), (4, 0), (-3, -3)]:
    print(f"s17 (D~{Dhat['s17_core_f32570']:+.2f}) bright zone: centre view vs view ({dv},{du}), same pixel: corr, n =", corr(a, np.where(bright17, R17[vidx(st17, dv, du)], np.nan)))
b0 = np.where(S04 < -4, R04[vidx(st04, 0, 0)], np.nan)
D04 = Dhat["s04_ref_pos_f32344"]
for dv, du in [(0, 2), (0, 4), (0, -4), (4, 0)]:
    v = R04[vidx(st04, dv, du)]
    out = []
    for sh in range(-4, 5):
        vs = np.roll(v, shift=(sh if dv else 0, sh if du else 0), axis=(0, 1))
        out.append(corr(b0, np.where(S04 < -4, vs, np.nan))[0])
    print(f"s04 (D={D04:+.2f}) bright zone: centre view vs view ({dv},{du}) rolled by -4..+4 px along its baseline: {out}; shift expected from parallax {(dv or du) * D04:+.2f} px")
