"""Calibrate and check the 13x13 un-chromed-MLA degradation operator used for network training.

The operator is the joint spatial-pupil kernel K_q(b, p) of every decoded view q: how much of the light
in a view pixel passed the MLA plane at offset b and came from pupil position p. A scene at disparity D
sees the sheared projection h_q(x; D) = sum_{b,p} K_q(b, p) delta(x - b + p D).

This script works in the domain the network sees: cv2.remap INTER_LINEAR decoded views divided by the
decoded white view. It reuses, without modifying them,
  - raw_domain_mle_core.py: CRN ray tracer, remap2d PSF builder, 2D target renderer, PG photometric solver
  - the RAW ROI cache written by extract_100m_raw_roi_cache.py (runs/20261129_raw_domain_mle_100m/raw_roi_cache)

Subcommand `diagnose`: image-domain residual of fixed operator candidates on the 30.60 m focus scan
(31 unique focus steps + 3 repeats). Every candidate gets the same freedoms: one disparity D per station,
one amplitude a and one offset b per station; target nuisance (edge sigma, inner-border height) is shared.

Measured quantities written to JSON / NPZ (names state what is measured, not a cause):
  rel_rmse_*        rms of (y - mu) / (a W): residual relative to the fitted target contrast
  chi2_red          mean squared residual in Poisson-Gaussian sigma units
  prof_meas/prof_model  mean flat-fielded, contrast-normalised edge profile vs signed distance s to the
                    circle contour, binned by q_par = round(q . n) (view offset projected on the edge normal)

Usage:
    C:\\Users\\Admin\\.conda\\envs\\soap\\python.exe scripts/tools/calibrate_13x13_degradation_operator.py diagnose ^
        --cache-dir runs/20261129_raw_domain_mle_100m/raw_roi_cache ^
        --calib-json runs/20261129_raw_domain_mle_100m/calibration_30m_raw_and_2d.json ^
        --out-dir runs/20261129_degradation_operator
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import raw_domain_mle_core as core  # noqa: E402

S_BAND_PX = 7.5
S_BIN_PX = 0.5
N_S_BINS = int(round(2 * S_BAND_PX / S_BIN_PX))
QPAR_VALUES = np.arange(-6, 7)


# ----------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------
def load_cache(cache_dir: pathlib.Path) -> tuple[dict, dict, core.LatticeGeometry]:
    meta = json.loads((cache_dir / "raw_roi_meta.json").read_text(encoding="utf-8"))
    mz = np.load(cache_dir / meta["masters_file"])
    masters = {k: mz[k] for k in mz.files}
    geom = core.LatticeGeometry(masters["mla_centers_ideal"])
    return meta, masters, geom


def _cross_signed_distance(dx: np.ndarray, dy: np.ndarray, rin: float, cross: dict) -> np.ndarray:
    ang = float(cross["angle_rad"])
    ca, sa = math.cos(ang), math.sin(ang)
    uc = (dx - float(cross["dx"])) * ca + (dy - float(cross["dy"])) * sa
    vc = -(dx - float(cross["dx"])) * sa + (dy - float(cross["dy"])) * ca
    hw = float(cross["half_w_ratio"]) * rin
    hl = float(cross["half_len_ratio"]) * rin
    qu_v, qv_v = np.abs(uc) - hw, np.abs(vc) - hl
    sd_v = np.hypot(np.maximum(qu_v, 0.0), np.maximum(qv_v, 0.0)) + np.minimum(np.maximum(qu_v, qv_v), 0.0)
    qu_h, qv_h = np.abs(uc) - hl, np.abs(vc) - hw
    sd_h = np.hypot(np.maximum(qu_h, 0.0), np.maximum(qv_h, 0.0)) + np.minimum(np.maximum(qu_h, qv_h), 0.0)
    return np.minimum(sd_v, sd_h)


def pack_station(
    st: dict,
    cache_dir: pathlib.Path,
    meta: dict,
    masters: dict,
    geom: core.LatticeGeometry,
    cross: dict,
    gain_single: float,
    max_r_view: float = 6.05,
) -> dict:
    """Decode one station into remap2d views and collect the pixels of the circle-edge annulus and cross band."""
    my0, _, mx0, _ = [int(v) for v in masters["master_box_yx"].tolist()]
    npz = np.load(cache_dir / st["rel_file"])
    if "raw_mean" in npz.files:
        raw = npz["raw_mean"].astype(np.float32)
        sat = npz["sat_mask"] > 0
    elif "raw_frames" in npz.files:
        fr = npz["raw_frames"].astype(np.float32)
        raw = fr.mean(axis=0)
        sat = (fr >= 4090.0).any(axis=0)
    else:
        raw = npz["raw_frame"].astype(np.float32)
        sat = raw >= 4090.0
    nf = int(st.get("n_frames", 1))
    exp = float(st.get("exp_ms", 20.0))
    if "raw_frame" in npz.files:
        nf = 1
    dkey = "dark50" if abs(exp - 50.0) < 1.0 else "dark20"
    ry0, ry1, rx0, rx1 = [int(v) for v in st["raw_box_yx"]]
    mly0, mly1, mlx0, mlx1 = [int(v) for v in st["ml_box_yx"]]
    sl = (slice(ry0 - my0, ry1 - my0), slice(rx0 - mx0, rx1 - mx0))
    dm = masters[f"{dkey}_mean"][sl] + float(meta["dark_bl_offset_adu"])
    ds = masters[f"{dkey}_std"][sl]
    wm = masters["white_200mm"][sl]
    raw_sub = raw - dm
    dvar = (ds * ds) / float(nf)
    h_ml, w_ml = mly1 - mly0, mlx1 - mlx0
    cxl, cyl, rin = float(st["cx"]) - mlx0, float(st["cy"]) - mly0, float(st["r_in"])

    sx = np.ascontiguousarray(geom.cx_up[mly0:mly1, mlx0:mlx1] - rx0, dtype=np.float32)
    sy = np.ascontiguousarray(geom.cy_up[mly0:mly1, mlx0:mlx1] - ry0, dtype=np.float32)
    c_ff = cv2.remap(raw_sub, sx, sy, cv2.INTER_LINEAR) / np.maximum(cv2.remap(wm, sx, sy, cv2.INTER_LINEAR), 10.0)
    cf5, cinfo = core.fit_center_contour_no_bspline(c_ff, cxl, cyl, rin)

    dec = geom.decode_remap2d_views(raw_sub, wm, dvar, sat.astype(np.float32), st["raw_box_yx"], st["ml_box_yx"], max_r_view=max_r_view)
    views = np.array(dec["views"], dtype=np.int64)  # (nv, 2) = (dv, du)

    yy, xx = np.mgrid[0:h_ml, 0:w_ml].astype(np.float32)
    dx, dy = xx - cxl, yy - cyl
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    a0, a1, b1, a2, b2 = cf5
    r_c = rin + a0 + a1 * np.cos(th) + b1 * np.sin(th) + a2 * np.cos(2 * th) + b2 * np.sin(2 * th)
    s_map = rr - r_c
    ang_mod = np.abs(((th * 180.0 / np.pi) + 45.0) % 90.0 - 45.0)
    m_circ = (ang_mod >= 14.0) & (np.abs(s_map) <= S_BAND_PX)  # band on the contour-corrected distance, no clamping into end bins
    sd_cross = _cross_signed_distance(dx, dy, rin, cross)
    m_cross = (rr <= 0.83 * rin) & (np.abs(sd_cross) <= S_BAND_PX)

    ok_v = (~dec["sat"]) & (dec["wv"] > 10.0)
    packs = {}
    for name, m_sp in (("circ", m_circ), ("cross", m_cross)):
        m_full = m_sp[None] & ok_v
        vk, ly, lx = np.nonzero(m_full)
        packs[name] = {
            "y": torch.from_numpy(dec["rv"][m_full].astype(np.float32)),
            "W": torch.from_numpy(dec["wv"][m_full].astype(np.float32)),
            "vr": torch.from_numpy(dec["dvar"][m_full].astype(np.float32)),
            "iv": torch.from_numpy(views[vk, 0] + 6),
            "iu": torch.from_numpy(views[vk, 1] + 6),
            "ly": torch.from_numpy(ly.astype(np.int64)),
            "lx": torch.from_numpy(lx.astype(np.int64)),
            "vk": vk.astype(np.int64),
            "n_pix": int(m_full.sum()),
        }
    # Edge-normal bookkeeping for the circle annulus
    pc = packs["circ"]
    ly_n, lx_n = pc["ly"].numpy(), pc["lx"].numpy()
    nx, ny = np.cos(th[ly_n, lx_n]), np.sin(th[ly_n, lx_n])
    dv_p, du_p = views[pc["vk"], 0], views[pc["vk"], 1]
    pc["s"] = s_map[ly_n, lx_n].astype(np.float32)
    pc["q_par"] = (du_p * nx + dv_p * ny).astype(np.float32)
    pc["q_perp"] = (-du_p * ny + dv_p * nx).astype(np.float32)
    pcx = packs["cross"]
    pcx["s"] = sd_cross[pcx["ly"].numpy(), pcx["lx"].numpy()].astype(np.float32)

    return {
        "id": st["id"],
        "dataset": st["dataset"],
        "focus_pos": int(st["focus_pos"]),
        "z_m": float(st.get("z_apd2", float("nan"))),
        "h_ml": h_ml,
        "w_ml": w_ml,
        "pad_h": core.next_fast_fft_size(h_ml * core.OS + core.K_SIZE),
        "pad_w": core.next_fast_fft_size(w_ml * core.OS + core.K_SIZE),
        "cxl": cxl,
        "cyl": cyl,
        "rin": rin,
        "contour_fourier": cf5,
        "contour_rms_px": cinfo.get("contour_rms_px"),
        "gain_eff": gain_single / float(nf),
        "views": views,
        "ring": np.hypot(views[:, 0], views[:, 1]),
        "packs": packs,
        "est_ref": st.get("est_ref", {}),
        "n_sat_raw": int(sat.sum()),
        "n_sat_target": int(((rr <= rin)[None] & dec["sat"]).sum()),  # saturated decoded pixels (any view) on the bright disc; the band outside it can reach past the black ring
        "raw_max": float(raw.max()),
    }


# ----------------------------------------------------------------------------------------------------
# Forward model and photometric solve
# ----------------------------------------------------------------------------------------------------
def render_views(tr: dict, st: dict, D: float, sigma_edge: float, h_border: float, alpha_border: float, cross: dict | None) -> torch.Tensor:
    """Model views E(13, 13, h_ml, w_ml) in [0, 1] target-contrast units for one station at disparity D."""
    dev = tr["s_px"].device
    K = core.build_2d_psf_grid_gpu(tr, float(D), mode="remap2d")
    K_fft = core.psf_to_fft_gpu(K, st["pad_h"], st["pad_w"])
    ab = alpha_border if abs(h_border) > 1e-8 else 0.0
    T_s, T_b = core.render_2d_target_gpu(
        st["h_ml"], st["w_ml"], st["cxl"], st["cyl"], st["rin"], sigma_edge,
        alpha_border=ab, contour_fourier=st["contour_fourier"], cross_spec=cross, device=dev,
    )
    T = T_s if T_b is None else (T_s + float(h_border) * T_b)
    return core.convolve_target_with_psf_fft_gpu(T, K_fft, st["h_ml"], st["w_ml"], st["pad_h"], st["pad_w"])


def gather(E: torch.Tensor, pack: dict) -> torch.Tensor:
    return E[pack["iv"], pack["iu"], pack["ly"], pack["lx"]]


def photometric_fit(st: dict, E: torch.Tensor, regions: tuple[str, ...]) -> dict:
    """Shared (a, b) over the chosen regions by PG-weighted least squares; per-region residual statistics."""
    y = torch.cat([st["packs"][r]["y"] for r in regions])
    W = torch.cat([st["packs"][r]["W"] for r in regions])
    vr = torch.cat([st["packs"][r]["vr"] for r in regions])
    Ep = torch.cat([gather(E, st["packs"][r]) for r in regions])
    loss, info = core.solve_pg_varproj_gpu(y, W, vr, Ep, gain_eff=st["gain_eff"], loss_mode="pg_nll", n_irls=1)
    a, b = float(info["a"]), float(info["b"])
    mu = W * (a * Ep + b)
    rel = (y - mu) / (a * W)
    # the shared solver renamed this key on 2026-11-29 (chi2_red -> mean_std_resid_sq); accept both
    chi2 = info.get("chi2_red", info.get("mean_std_resid_sq"))
    out = {"loss": float(loss), "a": a, "b": b, "chi2_red": float(chi2), "rmse_adu": float(info["rmse_adu"]), "rel": rel, "Ep": Ep, "ff_norm": (y / W - b) / a}
    return out


def fit_station_D(tr: dict, st: dict, D0: float, half_range: float, nuis: dict, regions: tuple[str, ...], xatol: float = 2e-3) -> tuple[float, int]:
    n_eval = [0]

    def _obj(D: float) -> float:
        n_eval[0] += 1
        E = render_views(tr, st, D, nuis["sigma_edge"], nuis["h_border"], nuis["alpha_border"], nuis["cross"])
        return photometric_fit(st, E, regions)["loss"]

    res = minimize_scalar(_obj, bounds=(D0 - half_range, D0 + half_range), method="bounded", options={"xatol": xatol, "maxiter": 30})
    return float(res.x), n_eval[0]


def station_statistics(st: dict, E: torch.Tensor, regions: tuple[str, ...]) -> dict:
    """Residual statistics of one station for a rendered model E."""
    ph = photometric_fit(st, E, regions)
    rel = ph["rel"].numpy()
    ffn = ph["ff_norm"].numpy()
    Ep = ph["Ep"].numpy()
    out = {"a": ph["a"], "b": ph["b"], "chi2_red": ph["chi2_red"], "rmse_adu": ph["rmse_adu"]}
    off = 0
    nv = len(st["views"])
    for r in regions:
        pk = st["packs"][r]
        n = pk["n_pix"]
        rr, fr, er = rel[off:off + n], ffn[off:off + n], Ep[off:off + n]
        off += n
        ring = st["ring"][pk["vk"]]
        s_abs = np.abs(pk["s"])
        out[f"{r}_rel_rmse_r0_4p5"] = float(np.sqrt(np.mean(rr[ring <= 4.5] ** 2)))
        out[f"{r}_rel_rmse_r0_2p5"] = float(np.sqrt(np.mean(rr[ring <= 2.5] ** 2)))
        out[f"{r}_rel_rmse_r4p5_6"] = float(np.sqrt(np.mean(rr[ring > 4.5] ** 2)))
        core_m = (ring <= 4.5) & (s_abs <= 3.0)
        out[f"{r}_rel_rmse_r0_4p5_s3"] = float(np.sqrt(np.mean(rr[core_m] ** 2)))
        ssq = np.bincount(pk["vk"], weights=rr * rr, minlength=nv)
        cnt = np.bincount(pk["vk"], minlength=nv)
        out[f"{r}_rel_rmse_per_view"] = np.sqrt(ssq / np.maximum(cnt, 1)).astype(np.float32)
        if r == "circ":
            sb = np.clip(((pk["s"] + S_BAND_PX) / S_BIN_PX).astype(np.int64), 0, N_S_BINS - 1)
            qb = np.clip(np.rint(pk["q_par"]).astype(np.int64) + 6, 0, 12)
            sel = (ring <= 6.05) & (np.abs(pk["q_perp"]) <= 2.5)
            flat = qb[sel] * N_S_BINS + sb[sel]
            c = np.bincount(flat, minlength=13 * N_S_BINS).astype(np.float64)
            pm = np.bincount(flat, weights=fr[sel], minlength=13 * N_S_BINS) / np.maximum(c, 1)
            pe = np.bincount(flat, weights=er[sel], minlength=13 * N_S_BINS) / np.maximum(c, 1)
            out["prof_meas"] = pm.reshape(13, N_S_BINS).astype(np.float32)
            out["prof_model"] = pe.reshape(13, N_S_BINS).astype(np.float32)
            out["prof_count"] = c.reshape(13, N_S_BINS).astype(np.int32)
    return out


# ----------------------------------------------------------------------------------------------------
# Candidates
# ----------------------------------------------------------------------------------------------------
def candidate_table(calib: dict) -> dict[str, dict]:
    pix = float(calib["lattice_geometry"]["pix_um"])
    n_match = core.F_DESIGN_UM / (2.0 * 6.5 * pix)
    cands = {
        "nogap_matched": {"params": dict(g_um=core.F_DESIGN_UM, N_img=n_match, t_gap=0.0, blur_px=0.0, c_sa=0.0), "half_range": 0.30,
                            "note": "chrome, g=f, F-number matched (r_img=6.5 px), no sensor blur: every view is a shifted copy"},
        "bank_T1_nominal": {"params": dict(g_um=140.0, N_img=3.0, t_gap=1.0, blur_px=1.2, c_sa=0.0), "half_range": 0.30,
                            "note": "centre preset of the 2026-11-27 training kernel bank (from the 10/22 white-field family)"},
    }
    for key in ("R2D_P_chrome", "R2D_P0_gap", "R2D_P1_gap_sa"):
        if key in calib["models"]:
            p = calib["models"][key]["params"]
            cands[key] = {
                "params": dict(g_um=p["g_um"], N_img=p["N_img"], t_gap=p["t_gap"], rim_width_um=p["rim_width_um"], rim_power_frac=p["rim_power_frac"], blur_px=p["blur_px"], c_sa=p["c_sa"]),
                "sigma_edge": float(p["sigma_edge_px"]),
                "h_border": float(calib["models"][key]["h_border_fit_30m"]),
                "D_init": {int(f): float(d) for f, d in zip(calib["focus_steps_u31"], calib["models"][key]["D_opt_31"])},
                "half_range": 0.10,
                "note": "2026-11-29 remap2d-domain parametric fit on the same 31 focus steps (calibration_30m_raw_and_2d.json)",
            }
    return cands


def sha256_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_diagnose(args: argparse.Namespace) -> None:
    torch.set_num_threads(int(args.threads))
    dev = torch.device("cpu")
    cache_dir = pathlib.Path(args.cache_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(pathlib.Path(args.calib_json).read_text(encoding="utf-8"))
    meta, masters, geom = load_cache(cache_dir)
    gain_single = float(calib["noise_model"]["gain_single_adu_per_e"])
    tb, tc = calib["target_border_30m"], calib["target_crosshair_30m"]
    alpha_border = float(tb["alpha_border_w_over_rin"])
    cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": tc["dx_s17_px"], "dy": tc["dy_s17_px"]}

    st_all = [s for s in meta["stations"] if s["dataset"] == "scan30m_200mm"]
    st_all = sorted(st_all, key=lambda s: (not s.get("is_unique_31", False), int(s["focus_pos"])))
    if args.stations:
        keep = set(args.stations.split(","))
        st_all = [s for s in st_all if s["id"] in keep or str(s["focus_pos"]) in keep]
    t0 = time.time()
    packed = [pack_station(s, cache_dir, meta, masters, geom, cross, gain_single) for s in st_all]
    is_u31 = np.array([bool(s.get("is_unique_31", False)) for s in st_all])
    print(f"packed {len(packed)} stations in {time.time() - t0:.1f}s; circ pix/station ~{packed[0]['packs']['circ']['n_pix']}, cross ~{packed[0]['packs']['cross']['n_pix']}", flush=True)

    cands = candidate_table(calib)
    if args.candidates:
        cands = {k: v for k, v in cands.items() if k in set(args.candidates.split(","))}
    ref = calib["models"]["R2D_P1_gap_sa"]
    d_ref_by_step = {int(f): float(d) for f, d in zip(calib["focus_steps_u31"], ref["D_opt_31"])}
    regions = tuple(args.regions.split(","))
    crn = core.GPUCommonRandomRays(int(args.n_rays), geom.pix_um, dev, seed=42)

    summary = {
        "source": "scan30m_200mm, remap2d decode, flat-fielded; stations: 31 unique focus steps + repeats",
        "core_sha256": sha256_of(pathlib.Path(core.__file__)),
        "calib_json_sha256": sha256_of(pathlib.Path(args.calib_json)),
        "n_rays": int(args.n_rays),
        "regions_in_fit": list(regions),
        "station_ids": [p["id"] for p in packed],
        "focus_pos": [p["focus_pos"] for p in packed],
        "is_unique_31": is_u31.tolist(),
        "candidates": {},
    }
    arrays = {"views": packed[0]["views"], "s_bin_centres": (np.arange(N_S_BINS) + 0.5) * S_BIN_PX - S_BAND_PX, "qpar_values": QPAR_VALUES}

    for name, cd in cands.items():
        t1 = time.time()
        pr = core.OpticalParams(sigma_edge_px=float(cd.get("sigma_edge", ref["params"]["sigma_edge_px"])), **cd["params"])
        nuis = {"sigma_edge": pr.sigma_edge_px, "h_border": float(cd.get("h_border", ref["h_border_fit_30m"])), "alpha_border": alpha_border, "cross": cross if "cross" in regions else None}
        tr = core.trace_rays_gpu(crn, pr)
        rows, per_view, prof_m, prof_e, prof_c = [], [], [], [], []
        for st in packed:
            D0 = cd.get("D_init", d_ref_by_step).get(st["focus_pos"], d_ref_by_step.get(st["focus_pos"], 0.0))
            D_hat, n_ev = fit_station_D(tr, st, D0, float(cd["half_range"]), nuis, regions)
            E = render_views(tr, st, D_hat, nuis["sigma_edge"], nuis["h_border"], nuis["alpha_border"], nuis["cross"])
            stt = station_statistics(st, E, regions)
            at_bound = abs(abs(D_hat - D0) - float(cd["half_range"])) < 5e-3
            rows.append({"id": st["id"], "focus_pos": st["focus_pos"], "D_hat": round(D_hat, 5), "D_init": round(float(D0), 5), "D_at_bound": bool(at_bound), "n_eval": n_ev,
                         **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in stt.items() if not isinstance(v, np.ndarray)}})
            per_view.append(np.stack([stt[f"{r}_rel_rmse_per_view"] for r in regions]))
            if "prof_meas" in stt:
                prof_m.append(stt["prof_meas"]); prof_e.append(stt["prof_model"]); prof_c.append(stt["prof_count"])
            print(f"  [{name}] {st['id']:24s} D={D_hat:+.4f} (init {D0:+.4f}) chi2={stt['chi2_red']:7.2f} circ_rel_rmse(r<=4.5)={stt.get('circ_rel_rmse_r0_4p5', float('nan')):.4f}", flush=True)
        keys = [k for k in rows[0] if k.endswith(("_r0_4p5", "_r0_2p5", "_r4p5_6", "_s3")) or k in ("chi2_red", "rmse_adu")]

        def _agg(mask: np.ndarray) -> dict:
            return {k: round(float(np.sqrt(np.mean([r[k] ** 2 for r, m in zip(rows, mask) if m]))) if "rel_rmse" in k else float(np.mean([r[k] for r, m in zip(rows, mask) if m])), 5) for k in keys}

        summary["candidates"][name] = {
            "note": cd["note"],
            "optics": cd["params"],
            "sigma_edge_px": nuis["sigma_edge"],
            "h_border": nuis["h_border"],
            "r_img_px": round(float(tr["r_img_px"]), 4),
            "p_norm_scale": round(float(tr["p_norm_scale"]), 5),
            "n_D_at_bound": int(sum(r["D_at_bound"] for r in rows)),
            "unique31": _agg(is_u31),
            "repeats": _agg(~is_u31) if (~is_u31).any() else None,
            "stations": rows,
            "elapsed_s": round(time.time() - t1, 1),
        }
        arrays[f"{name}__rel_rmse_per_view"] = np.stack(per_view)
        if prof_m:
            arrays[f"{name}__prof_meas"] = np.stack(prof_m)
            arrays[f"{name}__prof_model"] = np.stack(prof_e)
            arrays[f"{name}__prof_count"] = np.stack(prof_c)
        print(f"[{name}] unique31: {summary['candidates'][name]['unique31']} ({time.time() - t1:.0f}s)", flush=True)
        (out_dir / f"diagnose_{args.tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        np.savez_compressed(out_dir / f"diagnose_{args.tag}.npz", **arrays)


# ----------------------------------------------------------------------------------------------------
# Semi-parametric fit in the azimuthally binned profile domain
# ----------------------------------------------------------------------------------------------------
# The bright disc of the 2026-11-27 target is not uniform: the flat-fielded residual of any fixed operator
# has an ~8 % rms low-frequency pattern on the bright side that moves with q*D across views (scene content,
# measured in probe_floor.py). Pixel-level loss is dominated by it, so the operator is fitted on profiles
# averaged over azimuth, with a free-form radial target profile and one gain per view.
FIT_S_BIN_PX = 0.25
FIT_N_S = int(round(2 * S_BAND_PX / FIT_S_BIN_PX))
RING_EDGES = (2.5, 4.5)       # ring classes: |q| <= 2.5, 2.5 < |q| <= 4.5, |q| > 4.5
PERP_EDGES = (1.5, 3.5)       # |q_perp| classes
N_BIN_CLASSES = 3 * 3 * 13
KNOT_STEP_PX = 0.5
KNOT_MIN_PX = -9.0
MIN_BIN_COUNT = 30

EXT_PARAM_SPECS = {
    # name: (init, lo, hi)
    "g_um": (145.1, 110.0, 175.0),
    "N_img": (3.24, 2.5, 4.2),
    "a_r_um": (19.8, 18.6, 20.8),
    "t_gap": (1.0, 0.0, 1.6),
    "blur_px": (1.0, 0.2, 2.2),
    "blur_gap_px": (1.0, 0.2, 6.0),
    "rim_width_um": (0.0, 0.0, 6.0),
    "rim_power_frac": (0.5, 0.0, 1.0),
    "apod2": (0.0, -0.9, 0.9),
    "c_sa": (-0.06, -0.45, 0.45),
    "tail_frac": (0.0, 0.0, 0.5),
    "tail_sigma_px": (3.0, 1.5, 7.0),
    "sigma_edge": (0.10, 0.03, 1.2),
    "kf_e3": (2.487, 1.5, 4.0),
    "f0": (32589.7, 32480.0, 32720.0),
    "kf2": (-0.026, -0.25, 0.25),
}
MODEL_FREE = {
    "fixed_optics": ["sigma_edge", "kf_e3", "f0", "kf2"],
    "P1": ["g_um", "N_img", "blur_px", "c_sa", "sigma_edge", "kf_e3", "f0", "kf2"],
    "P1_gap": ["g_um", "N_img", "blur_px", "c_sa", "sigma_edge", "kf_e3", "f0", "kf2", "t_gap", "a_r_um"],
    "P1_gapblur": ["g_um", "N_img", "blur_px", "c_sa", "sigma_edge", "kf_e3", "f0", "kf2", "t_gap", "a_r_um", "blur_gap_px"],
    "P1_full": ["g_um", "N_img", "blur_px", "c_sa", "sigma_edge", "kf_e3", "f0", "kf2", "t_gap", "a_r_um", "blur_gap_px", "apod2", "tail_frac", "tail_sigma_px"],
    "P1_full_rim": ["g_um", "N_img", "blur_px", "c_sa", "sigma_edge", "kf_e3", "f0", "kf2", "t_gap", "a_r_um", "blur_gap_px", "apod2", "tail_frac", "tail_sigma_px", "rim_width_um", "rim_power_frac"],
}


def trace_rays_ext(crn: core.GPUCommonRandomRays, P: dict) -> dict:
    """Ray trace with the same conventions as core.trace_rays_gpu plus: free lens radius, separate blur for
    gap rays, quadratic pupil apodisation, and a wide second blur component carried by every 4th ray."""
    g = float(P["g_um"])
    th = 1.0 / (2.0 * float(P["N_img"]))
    a_r = float(P.get("a_r_um", core.A_R_UM))
    in_lens = crn.rad_c <= a_r
    power = torch.zeros(crn.n_rays, dtype=torch.float32, device=crn.device)
    rim_w = float(P.get("rim_width_um", 0.0))
    if rim_w > 1e-4:
        r_inner = max(0.0, a_r - rim_w)
        in_core = crn.rad_c <= r_inner
        in_rim = in_lens & (~in_core)
        power[in_core] = 1.0
        frac = (crn.rad_c[in_rim] - r_inner) / max(rim_w, 1e-6)
        power[in_rim] = 1.0 - (1.0 - float(P.get("rim_power_frac", 1.0))) * frac
    else:
        power[in_lens] = 1.0

    w = torch.where(in_lens, torch.ones_like(power), torch.full_like(power, float(P.get("t_gap", 1.0))))
    apod2 = float(P.get("apod2", 0.0))
    if abs(apod2) > 1e-9:
        w = w * torch.clamp(1.0 + apod2 * (crn.rho_r2 - 0.5), min=0.0)

    blur_lens = float(P["blur_px"])
    blur_gap = float(P.get("blur_gap_px", blur_lens))
    sig = torch.where(in_lens, torch.full_like(power, blur_lens), torch.full_like(power, blur_gap))
    tail_frac = float(P.get("tail_frac", 0.0))
    is_tail = torch.zeros(crn.n_rays, dtype=torch.bool, device=crn.device)
    if tail_frac > 1e-9:
        idx = torch.arange(crn.n_rays, device=crn.device)
        is_tail = (idx % 4) == 0
        sig = torch.where(is_tail, torch.full_like(sig, float(P.get("tail_sigma_px", 3.0))), sig)
        w = w * torch.where(is_tail, torch.full_like(w, 4.0 * tail_frac), torch.full_like(w, (1.0 - tail_frac) * 4.0 / 3.0))

    theta = -th * crn.rho
    s_um = crn.c_um + crn.dx_c * (1.0 - power[:, None] * (g / core.F_DESIGN_UM)) + g * theta
    s_um = s_um + (sig[:, None] * crn.pix_um) * crn.z_blur
    s_px = s_um / crn.pix_um

    keep = (torch.abs(s_px[:, 0]) < 8.6) & (torch.abs(s_px[:, 1]) < 8.6) & (w > 0.0)
    s_k, b_k, rho_k, r2_k, w_k = s_px[keep], crn.b_view[keep], crn.rho[keep], crn.rho_r2[keep], w[keep]
    is_core = in_lens[keep] & crn.in_center_cell[keep]
    r_img_px = g / (2.0 * float(P["N_img"]) * crn.pix_um)
    p_raw = -r_img_px * rho_k
    # Gauge: p is scaled so that lens light of the centre cell has mean p = 1 in the views one step off axis.
    # core.trace_rays_gpu takes the single +u view; the four axis views are equal by symmetry and using all
    # of them halves the Monte Carlo noise of this scale (single view: 1.011 with 6e5 rays, 0.994 with 4e6
    # rays for the same optics, 2026-11-29 review).
    bs = core._bspline2_torch
    num = torch.zeros((), dtype=torch.float64, device=crn.device)
    den = torch.zeros((), dtype=torch.float64, device=crn.device)
    for ax, sgn in ((0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)):
        kq = bs(s_k[:, ax] - sgn) * bs(s_k[:, 1 - ax]) * w_k
        mq = is_core & (kq > 0.0)
        num = num + sgn * torch.sum((kq[mq] * p_raw[mq, ax]).double())
        den = den + torch.sum(kq[mq].double())
    core_p1 = float((num / den).item()) if float(den.item()) > 0.0 else 1.0
    p_norm_scale = 1.0 / max(abs(core_p1), 1e-6)
    p_k = p_raw * p_norm_scale
    # c_sa multiplies p, so its value belongs to the scale of the ray set it was fitted with. A fit traced
    # with another ray set passes that scale as "p_scale_of_fit" (see fit_params) and the fitted offset
    # c_sa * p stays the same; inside a fit the key is absent.
    c_sa = float(P.get("c_sa", 0.0))
    if "p_scale_of_fit" in P:
        c_sa = c_sa * float(P["p_scale_of_fit"]) / p_norm_scale
    dx0_k = -b_k + (c_sa * (r2_k - 0.5))[:, None] * p_k
    gap_flux = float((w_k[~in_lens[keep]]).sum() / w_k.sum())
    ray_class = torch.where(is_tail[keep], 3, torch.where(~in_lens[keep], 2, torch.where(crn.in_center_cell[keep], 0, 1)))
    return {"s_px": s_k, "dx0": dx0_k, "p_view": p_k, "w": w_k, "r_img_px": r_img_px, "p_norm_scale": p_norm_scale, "gap_flux_frac": gap_flux, "ray_class": ray_class,
            "pure_shift": bool(P.get("pure_shift", 0)), "c_sa_effective": c_sa}


def fit_params(fit: dict, crn: "core.GPUCommonRandomRays | None" = None) -> dict:
    """Parameters of a fit JSON for tracing with a ray set other than the one the fit used.

    The pupil-coordinate scale s is a Monte Carlo estimate and differs between ray sets. The forward model
    stays the same when the disparity (hence kf_e3 and kf2 of the focus-to-disparity map) and c_sa are
    multiplied by s_fit / s_new; f0 does not change. c_sa is converted inside trace_rays_ext through
    "p_scale_of_fit". The map is converted here when `crn` (the new ray set) is given: needed wherever the
    map fixes the disparity; not needed where the disparity is re-estimated per station.
    """
    P = dict(fit["params"])
    scale = fit.get("derived", {}).get("p_norm_scale")
    if scale is not None and not bool(P.get("pure_shift", 0)):
        P["p_scale_of_fit"] = float(scale)
        if crn is not None:
            k = float(scale) / float(trace_rays_ext(crn, P)["p_norm_scale"])
            P["kf_e3"] = float(P["kf_e3"]) * k
            P["kf2"] = float(P["kf2"]) * k
    return P


def radial_knots() -> np.ndarray:
    return np.arange(KNOT_MIN_PX, 0.0 + 1e-6, KNOT_STEP_PX)


def prepare_fit_station(st: dict, cross: dict) -> None:
    """Add target basis FFTs (free-form radial profile x cross mask), bin indices and weights to a packed station."""
    h, w, osf = st["h_ml"], st["w_ml"], core.OS
    H, W_ = h * osf, w * osf
    ys = torch.arange(H, dtype=torch.float32) / float(osf)
    xs = torch.arange(W_, dtype=torch.float32) / float(osf)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dx, dy = xx - st["cxl"], yy - st["cyl"]
    rr, th = torch.hypot(dx, dy), torch.atan2(dy, dx)
    a0, a1, b1, a2, b2 = [float(v) for v in st["contour_fourier"]]
    d = rr - (st["rin"] + a0 + a1 * torch.cos(th) + b1 * torch.sin(th) + a2 * torch.cos(2 * th) + b2 * torch.sin(2 * th))
    sd = torch.from_numpy(_cross_signed_distance(dx.numpy(), dy.numpy(), st["rin"], cross))
    m_cross = torch.clamp(sd / (1.0 / osf) + 0.5, 0.0, 1.0)  # 0 inside the black cross, 1 outside, 1-sample ramp

    knots = radial_knots()
    basis = []
    # basis 0: interior plateau (1 for d <= knot0, linear to 0 at knot1); last basis is cut hard at d = 0
    for k, sk in enumerate(knots):
        t = (d - float(sk)) / KNOT_STEP_PX
        hat = torch.clamp(1.0 - torch.abs(t), min=0.0)
        if k == 0:
            hat = torch.where(d <= float(sk), torch.ones_like(hat), hat)
        # hard edge at d = 0 with sub-sample area coverage, applied to every basis function so that the fitted
        # profile and the frozen one (target_fft_from_profile) are built the same way
        basis.append(hat * torch.clamp(0.5 - d * osf, 0.0, 1.0) * m_cross)
    B = torch.stack(basis)  # (nb, H, W)
    pad_b, pad_r = st["pad_h"] - H, st["pad_w"] - W_
    dev = st.get("device", torch.device("cpu"))
    st["basis_fft"] = torch.fft.rfft2(torch.nn.functional.pad(B.to(dev), (0, pad_r, 0, pad_b)))
    del B, basis
    fy = torch.fft.fftfreq(st["pad_h"], device=dev)[:, None]
    fx = torch.fft.rfftfreq(st["pad_w"], device=dev)[None, :]
    st["f2_os"] = (fx * fx + fy * fy) * float(osf * osf)  # squared spatial frequency in cycles per view px

    for name in ("circ", "cross"):
        pk = st["packs"][name]
        ring = st["ring"][pk["vk"]]
        ring_cls = np.digitize(ring, RING_EDGES)
        if name == "circ":
            s_use, q_par, q_perp = pk["s"], pk["q_par"], pk["q_perp"]
        else:
            # cross: normal points from bright (outside bar) into the black bar; s' = -sd so that s' < 0 is bright
            ly, lx = pk["ly"].numpy(), pk["lx"].numpy()
            yy_ml, xx_ml = np.mgrid[0:h, 0:w].astype(np.float32)
            sd_ml = _cross_signed_distance(xx_ml - st["cxl"], yy_ml - st["cyl"], st["rin"], cross)
            gy, gx = np.gradient(sd_ml)
            nrm = np.maximum(np.hypot(gx, gy), 1e-6)
            nx, ny = (-gx / nrm)[ly, lx], (-gy / nrm)[ly, lx]
            dv_p, du_p = st["views"][pk["vk"], 0], st["views"][pk["vk"], 1]
            s_use = -sd_ml[ly, lx]
            q_par = du_p * nx + dv_p * ny
            q_perp = -du_p * ny + dv_p * nx
            pk["s_fit"] = s_use.astype(np.float32)
        perp_cls = np.digitize(np.abs(q_perp), PERP_EDGES)
        par_idx = np.clip(np.rint(q_par).astype(np.int64) + 6, 0, 12)
        s_idx = np.clip(((s_use + S_BAND_PX) / FIT_S_BIN_PX).astype(np.int64), 0, FIT_N_S - 1)
        flat = ((ring_cls * 3 + perp_cls) * 13 + par_idx) * FIT_N_S + s_idx
        pk["bin"] = flat.astype(np.int64)
        pk["bin_count"] = np.bincount(flat, minlength=N_BIN_CLASSES * FIT_N_S).astype(np.float64)
        pk["bin_pixel_fraction_used"] = float(pk["bin_count"][pk["bin_count"] >= MIN_BIN_COUNT].sum() / max(pk["bin_count"].sum(), 1.0))
        pk["ff"] = (pk["y"] / pk["W"]).numpy().astype(np.float64)
        var = np.maximum(pk["vr"].numpy() + st["gain_eff"] * np.maximum(pk["y"].numpy(), 0.0), 1.0)
        pk["wt_ff"] = (pk["W"].numpy().astype(np.float64) ** 2) / var  # inverse variance of y / W
    for name in ("circ", "cross"):
        for k in ("iv", "iu", "ly", "lx"):
            st["packs"][name][k] = st["packs"][name][k].to(dev)


def pure_shift_kernels(D: float, device: torch.device) -> torch.Tensor:
    """Baseline without any optics model: view q is an unblurred copy shifted by q * D (one pupil node p = q, b = 0)."""
    k, r, osf = core.K_SIZE, core.K_RAD, core.OS
    K = torch.zeros((13, 13, k, k), dtype=torch.float32, device=device)
    for iv in range(13):
        for iu in range(13):
            x = -(iu - 6) * float(D) * osf + r
            y = -(iv - 6) * float(D) * osf + r
            ix, iy = int(math.floor(x)), int(math.floor(y))
            fx, fy = x - ix, y - iy
            K[iv, iu, iy, ix] += (1 - fy) * (1 - fx)
            K[iv, iu, iy, ix + 1] += (1 - fy) * fx
            K[iv, iu, iy + 1, ix] += fy * (1 - fx)
            K[iv, iu, iy + 1, ix + 1] += fy * fx
    return K


def kernel_grid(tr: dict, D: float) -> torch.Tensor:
    """(13, 13, k, k) spatial kernels of all views at disparity D."""
    if tr.get("pure_shift"):
        return pure_shift_kernels(D, tr["s_px"].device)
    return core.build_2d_psf_grid_gpu(tr, float(D), mode="remap2d")


def station_kernel_fft(tr: dict, st: dict, D: float) -> torch.Tensor:
    return core.psf_to_fft_gpu(kernel_grid(tr, D), st["pad_h"], st["pad_w"])


def conv_target(st: dict, T_fft: torch.Tensor, K_fft: torch.Tensor, sigma_edge: float) -> torch.Tensor:
    """(13, 13, h_ml, w_ml) model views for a target spectrum T_fft(pad_h, pad_w//2+1)."""
    G = torch.exp(-2.0 * (math.pi ** 2) * (float(sigma_edge) ** 2) * st["f2_os"])
    conv = torch.fft.irfft2((T_fft * G)[None, None] * K_fft, s=(st["pad_h"], st["pad_w"]))
    osf = core.OS
    return conv[:, :, : st["h_ml"] * osf : osf, : st["w_ml"] * osf : osf]


def perview_photometric(pk: dict, Ep: np.ndarray, nv: int) -> tuple[np.ndarray, float]:
    """LS of y/W = a_q * E + b with one gain per view and one shared offset, every pixel weighted equally.

    Equal weights match the profile objective (bins weighted by pixel count). Inverse-variance weights were
    used at first; with them repeated target-profile updates raised the profile cost (2026-11-29 check).
    """
    ff, vk = pk["ff"], pk["vk"]
    A = np.bincount(vk, weights=Ep * Ep, minlength=nv)
    Bq = np.bincount(vk, weights=Ep, minlength=nv)
    C = np.bincount(vk, weights=Ep * ff, minlength=nv)
    Dz, Ey = float(len(ff)), float(ff.sum())
    ok = A > 1e-9
    b = (Ey - float(np.sum(C[ok] * Bq[ok] / A[ok]))) / max(Dz - float(np.sum(Bq[ok] ** 2 / A[ok])), 1e-12)
    a = np.where(ok, (C - b * Bq) / np.maximum(A, 1e-9), 1.0)
    return np.maximum(a, 1e-3), float(b)


def binned_means(pk: dict, vals: np.ndarray) -> np.ndarray:
    return np.bincount(pk["bin"], weights=vals, minlength=N_BIN_CLASSES * FIT_N_S) / np.maximum(pk["bin_count"], 1.0)


def dmap(P: dict, focus_pos: float) -> float:
    df = float(P["f0"]) - float(focus_pos)
    return float(P["kf_e3"]) * 1e-3 * df + float(P["kf2"]) * ((df / 400.0) ** 2)


class ProfileFitter:
    """Operator + target fit on azimuthally binned profiles of the circle-edge annulus."""

    def __init__(self, stations: list[dict], crn: core.GPUCommonRandomRays, cross: dict, h_border0: float, alpha_border: float):
        self.stations = stations
        self.crn = crn
        self.knots = radial_knots()
        self.nb = len(self.knots)
        # initial radial profile: 1 inside, box border of height h_border0 over the last alpha*r_in px
        wb = alpha_border * float(np.mean([s["rin"] for s in stations]))
        self.coef = np.where(self.knots >= -wb, 1.0 + h_border0, 1.0).astype(np.float64)
        for st in stations:
            prepare_fit_station(st, cross)
        self.n_eval = 0
        # optional zeroth-order constraint: flux per decoded view in the white field (set by run_fit)
        self.white_target: np.ndarray | None = None
        self.white_mask: np.ndarray | None = None
        self.white_weight = 0.0
        self.crn_white: core.GPUCommonRandomRays | None = None
        # knots at or inside this distance are tied to the interior plateau (= 1). The default ties only the
        # first knot; -7.5 ties every knot outside the fitted band, which fixes the profile/gain scale inside it.
        self.anchor_knot_px = -S_BAND_PX

    def white_model(self, tr: dict, P: dict | None = None) -> np.ndarray:
        """Model flux per decoded view for a uniform scene (13 x 13, [dv+6, du+6]), relative to the mean of
        the central 3 x 3 views.

        The centre view alone is a poor reference: after the D4 symmetrisation it is the only view with a
        single Monte Carlo estimate, and with 6e5 rays its flux carries about 5 % noise (2026-11-29 check:
        the same optics gave a 6.6 % or a 0.9 % white mismatch depending on the seed). A separate, larger
        ray set `crn_white` is used when it is present.
        """
        if self.crn_white is not None and P is not None:
            tr = trace_rays_ext(self.crn_white, P)
        if tr.get("pure_shift"):
            return np.ones((13, 13))
        _, ws = core.build_2d_psf_grid_gpu(tr, 0.0, mode="remap2d", return_white_sim=True)
        g = ws.cpu().numpy().astype(np.float64)
        return g / g[5:8, 5:8].mean()

    # ---- forward for one station ----
    def station_model(self, tr: dict, P: dict, st: dict, D: float | None = None, coef: np.ndarray | None = None):
        Dv = dmap(P, st["focus_pos"]) if D is None else float(D)
        K_fft = station_kernel_fft(tr, st, Dv)
        c = self.coef if coef is None else coef
        bf = st["basis_fft"]
        T_fft = torch.einsum("k,khw->hw", torch.from_numpy(c.astype(np.float32)).to(device=bf.device, dtype=bf.dtype), bf)
        return conv_target(st, T_fft, K_fft, P["sigma_edge"]), Dv

    def station_residual(self, tr: dict, P: dict, st: dict, region: str = "circ", D: float | None = None, photometry: tuple | None = None) -> dict:
        E, Dv = self.station_model(tr, P, st, D=D)
        pk = st["packs"][region]
        Ep = gather(E, pk).cpu().numpy().astype(np.float64)
        del E
        a_q, b = perview_photometric(pk, Ep, len(st["views"])) if photometry is None else photometry
        meas = (pk["ff"] - b) / a_q[pk["vk"]]
        bm, be = binned_means(pk, meas), binned_means(pk, Ep)
        ok = pk["bin_count"] >= MIN_BIN_COUNT
        return {"D": Dv, "a_q": a_q, "b": b, "bin_meas": bm, "bin_model": be, "bin_ok": ok, "pix_rel": meas - Ep}

    def residual_vector(self, P: dict, stations: list[dict] | None = None) -> np.ndarray:
        self.n_eval += 1
        tr = trace_rays_ext(self.crn, P)
        out = []
        for st in (self.stations if stations is None else stations):
            r = self.station_residual(tr, P, st)
            cnt = st["packs"]["circ"]["bin_count"]
            wgt = np.sqrt(cnt / max(cnt[r["bin_ok"]].sum(), 1.0))
            out.append((wgt * (r["bin_meas"] - r["bin_model"]))[r["bin_ok"]])
        if self.white_weight > 0.0 and self.white_target is not None:
            # relative flux error model / measured - 1 (the quantity the report tabulates), scaled so that an rms
            # of x counts like a profile rms of white_weight * x on every station
            m = self.white_mask
            dw = (self.white_model(tr, P) / self.white_target - 1.0)[m]
            out.append(self.white_weight * math.sqrt(len(out) / max(int(m.sum()), 1)) * dw)
        return np.concatenate(out)

    def update_target_profile(self, P: dict, stations: list[dict], n_inner: int = 2, ridge: float = 0.03) -> None:
        """Linear LS for the radial profile coefficients (interior plateau fixed to 1) with the kernel held fixed."""
        tr = trace_rays_ext(self.crn, P)
        resp, binned = [], []
        for st in stations:
            K_fft = station_kernel_fft(tr, st, dmap(P, st["focus_pos"]))
            pk = st["packs"]["circ"]
            R = torch.empty((self.nb, pk["n_pix"]), dtype=torch.float32, device=K_fft.device)  # (nb, n_pix)
            Pb = np.empty((self.nb, N_BIN_CLASSES * FIT_N_S))
            for k in range(self.nb):
                R[k] = gather(conv_target(st, st["basis_fft"][k], K_fft, P["sigma_edge"]), pk)
                Pb[k] = binned_means(pk, R[k].cpu().numpy().astype(np.float64))
            del K_fft
            resp.append(R)
            binned.append(Pb)
        n_tie = int(np.sum(self.knots < self.anchor_knot_px - 1e-9))  # knots further inside than the band edge
        self.coef[:n_tie] = self.coef[n_tie]
        in_ref = (self.knots >= self.anchor_knot_px - 1e-9) & (self.knots <= self.anchor_knot_px + 1.5 + 1e-9)
        self.coef = self.coef / self.coef[in_ref].mean()
        for _ in range(n_inner):
            AtA = np.zeros((self.nb - n_tie, self.nb - n_tie))
            Atb = np.zeros(self.nb - n_tie)
            for st, R, Pb in zip(stations, resp, binned):
                pk = st["packs"]["circ"]
                Ep = (torch.from_numpy(self.coef.astype(np.float32)).to(R.device) @ R).cpu().numpy().astype(np.float64)
                a_q, b = perview_photometric(pk, Ep, len(st["views"]))
                meas = (pk["ff"] - b) / a_q[pk["vk"]]
                cnt = pk["bin_count"]
                ok = cnt >= MIN_BIN_COUNT
                wgt = (cnt / max(cnt[ok].sum(), 1.0))[ok]
                Pk = Pb[:, ok]  # (nb, n_ok)
                rhs = binned_means(pk, meas)[ok]
                A = np.vstack([Pk[: n_tie + 1].sum(axis=0), Pk[n_tie + 1 :]])
                AtA += (A * wgt) @ A.T
                Atb += (A * wgt) @ rhs
            # second-difference smoothness prior keeps the profile from fitting bin noise
            D2 = np.diff(np.eye(self.nb - n_tie), n=2, axis=0)
            sol = np.clip(np.linalg.solve(AtA + ridge * np.trace(AtA) / (self.nb - n_tie) * (D2.T @ D2), Atb), 0.0, 5.0)
            coef = np.concatenate([np.full(n_tie, sol[0]), sol])
            # gauge: mean level over the innermost 1.5 px of the fitted band is 1; the per-view gains absorb it
            self.coef = coef / coef[in_ref].mean()
        del resp, binned

    # ---- reporting ----
    def evaluate(self, P: dict, stations: list[dict], free_D: bool = False, regions: tuple[str, ...] = ("circ", "cross")) -> dict:
        tr = trace_rays_ext(self.crn, P)
        rows = []
        for st in stations:
            D_use = None
            if free_D:
                D0 = dmap(P, st["focus_pos"])

                def _obj(Dc: float) -> float:
                    r = self.station_residual(tr, P, st, D=Dc)
                    cnt = st["packs"]["circ"]["bin_count"]
                    ok = r["bin_ok"]
                    return float(np.sum(cnt[ok] * (r["bin_meas"][ok] - r["bin_model"][ok]) ** 2) / cnt[ok].sum())

                D_use = float(minimize_scalar(_obj, bounds=(D0 - 0.12, D0 + 0.12), method="bounded", options={"xatol": 1e-3, "maxiter": 25}).x)
            row = {"id": st["id"], "focus_pos": st["focus_pos"]}
            for reg in regions:
                r = self.station_residual(tr, P, st, region=reg, D=D_use)
                pk = st["packs"][reg]
                cnt, ok = pk["bin_count"], r["bin_ok"]
                d2 = (r["bin_meas"] - r["bin_model"]) ** 2
                cls = np.arange(N_BIN_CLASSES * FIT_N_S) // FIT_N_S
                ring_cls = cls // 39
                row["D"] = round(r["D"], 5)
                for rc, nm in ((0, "r0_2p5"), (1, "r2p5_4p5"), (2, "r4p5_6")):
                    m = ok & (ring_cls == rc)
                    row[f"{reg}_prof_rms_{nm}"] = float(np.sqrt(np.sum(cnt[m] * d2[m]) / max(cnt[m].sum(), 1.0)))
                m = ok & (ring_cls <= 1)
                row[f"{reg}_prof_rms_r0_4p5"] = float(np.sqrt(np.sum(cnt[m] * d2[m]) / max(cnt[m].sum(), 1.0)))
                row[f"{reg}_prof_maxabs_r0_4p5"] = float(np.max(np.sqrt(d2[m]))) if m.any() else float("nan")
                ring_px = st["ring"][pk["vk"]]
                row[f"{reg}_pix_rel_rmse_r0_4p5"] = float(np.sqrt(np.mean(r["pix_rel"][ring_px <= 4.5] ** 2)))
                row[f"{reg}_bin_pixel_fraction_used"] = round(pk["bin_pixel_fraction_used"], 4)
                if reg == "circ":
                    phot_circ = (r["a_q"], r["b"])
                    row["b"] = round(r["b"], 5)
                    gq = r["a_q"] / np.median(r["a_q"][st["ring"] <= 1.5])
                    row["gain_rel_by_ring"] = [round(float(np.median(gq[(st["ring"] > lo) & (st["ring"] <= hi)])), 4) for lo, hi in ((-1, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.1))]
                    row["gain_rel_std_r0_4p5"] = round(float(np.std(gq[st["ring"] <= 4.5])), 4)
            if "circ" in regions and "cross" in regions:
                # the cross scored with the gains and offset fitted on the circle (no photometric refit on the cross)
                r2 = self.station_residual(tr, P, st, region="cross", D=D_use, photometry=phot_circ)
                pk2 = st["packs"]["cross"]
                m2 = r2["bin_ok"] & ((np.arange(N_BIN_CLASSES * FIT_N_S) // FIT_N_S) // 39 <= 1)
                d22 = (r2["bin_meas"] - r2["bin_model"]) ** 2
                row["cross_prof_rms_circ_photometry_r0_4p5"] = float(np.sqrt(np.sum(pk2["bin_count"][m2] * d22[m2]) / max(pk2["bin_count"][m2].sum(), 1.0)))
            rows.append(row)
        keys = [k for k in rows[0] if "_rms_" in k or "_rmse_" in k]
        agg = {k: round(float(np.sqrt(np.mean([r[k] ** 2 for r in rows]))), 5) for k in keys}
        agg["circ_prof_maxabs_r0_4p5"] = round(float(np.max([r["circ_prof_maxabs_r0_4p5"] for r in rows])), 5)
        return {"aggregate": agg, "stations": rows}


def make_synthetic_stations(fitter: "ProfileFitter", truth: dict, seed: int, pix_um: float, texture_rms: float = 0.08, texture_corr_px: float = 4.0,
                            gain_ring_drop: float = 0.06, gen_rays: int = 2_400_000) -> dict:
    """Replace the measured pixels of every station by a simulation with known operator and nuisances.

    Scene: radial profile of `truth` times (1 + smooth random texture); one texture field in target
    coordinates shared by all stations. Views get a gain that falls with |q| plus 1 % scatter; independent
    Poisson-Gaussian noise per decoded pixel from each station's own white and dark statistics (the noise
    correlation that the remap introduces between views is not simulated). The simulation uses its own ray
    set (seed 99, `gen_rays` rays), not the one of the fit. It still shares the forward model form, the
    spatial grid, the target basis and the measured geometry with the fit, so it tests the fitting procedure
    and the effect of the nuisances, not the model form.
    """
    rng = np.random.default_rng(seed)
    P = truth["params"]
    coef = np.array(truth["target_profile_coef"], dtype=np.float64)
    dev = fitter.crn.device
    tr = trace_rays_ext(core.GPUCommonRandomRays(int(gen_rays), pix_um, dev, seed=99), P)
    osf = core.OS
    n_g = 1024
    g = np.random.default_rng(seed + 1).standard_normal((n_g, n_g))
    fy, fx = np.fft.fftfreq(n_g)[:, None], np.fft.rfftfreq(n_g)[None, :]
    G = np.fft.irfft2(np.fft.rfft2(g) * np.exp(-2.0 * (math.pi ** 2) * ((texture_corr_px * osf) ** 2) * (fx * fx + fy * fy)), s=(n_g, n_g))
    G = (G / G.std() * texture_rms).astype(np.float32)
    info = {"texture_rms": texture_rms, "texture_corr_px": texture_corr_px, "seed": seed, "gen_rays": int(gen_rays), "gen_ray_seed": 99}
    for st in fitter.stations:
        H, W_ = st["h_ml"] * osf, st["w_ml"] * osf
        bf = st["basis_fft"]
        T_fft = torch.einsum("k,khw->hw", torch.from_numpy(coef.astype(np.float32)).to(device=bf.device, dtype=bf.dtype), bf)
        T = torch.fft.irfft2(T_fft, s=(st["pad_h"], st["pad_w"]))[:H, :W_]
        iy = (np.arange(H) - int(round(st["cyl"] * osf)) + n_g // 2) % n_g
        ix = (np.arange(W_) - int(round(st["cxl"] * osf)) + n_g // 2) % n_g
        m = torch.from_numpy(G[np.ix_(iy, ix)]).to(bf.device)
        Tt = T * (1.0 + m)
        Tt_fft = torch.fft.rfft2(torch.nn.functional.pad(Tt, (0, st["pad_w"] - W_, 0, st["pad_h"] - H)))
        E = conv_target(st, Tt_fft, station_kernel_fft(tr, st, dmap(P, st["focus_pos"])), P["sigma_edge"])
        nv = len(st["views"])
        gq = (1.0 - gain_ring_drop * np.clip((st["ring"] - 3.5) / 2.5, 0.0, 1.0)) * (1.0 + 0.01 * rng.standard_normal(nv))
        a_true, b_true = 0.44, 0.028
        for reg in ("circ", "cross"):
            pk = st["packs"][reg]
            Ep = gather(E, pk).cpu().numpy().astype(np.float64)
            Wn = pk["W"].numpy().astype(np.float64)
            mu = Wn * (a_true * gq[pk["vk"]] * Ep + b_true)
            var = np.maximum(pk["vr"].numpy() + st["gain_eff"] * np.maximum(mu, 0.0), 1e-6)
            y = mu + np.sqrt(var) * rng.standard_normal(mu.shape)
            pk["y"] = torch.from_numpy(y.astype(np.float32))
            pk["ff"] = y / Wn
            pk["wt_ff"] = (Wn ** 2) / np.maximum(pk["vr"].numpy() + st["gain_eff"] * np.maximum(y, 0.0), 1.0)
    return info


def run_fit(args: argparse.Namespace) -> None:
    from scipy.optimize import least_squares

    torch.set_num_threads(int(args.threads))
    dev = torch.device(args.device)
    cache_dir, out_dir = pathlib.Path(args.cache_dir), pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(pathlib.Path(args.calib_json).read_text(encoding="utf-8"))
    meta, masters, geom = load_cache(cache_dir)
    gain_single = float(calib["noise_model"]["gain_single_adu_per_e"])
    tb, tc = calib["target_border_30m"], calib["target_crosshair_30m"]
    cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": tc["dx_s17_px"], "dy": tc["dy_s17_px"]}
    st_all = sorted([s for s in meta["stations"] if s["dataset"] == "scan30m_200mm"], key=lambda s: (not s.get("is_unique_31", False), int(s["focus_pos"])))
    t0 = time.time()
    packed = [pack_station(s, cache_dir, meta, masters, geom, cross, gain_single) for s in st_all]
    for pst in packed:
        pst["device"] = dev
    is_u31 = [bool(s.get("is_unique_31", False)) for s in st_all]
    u31 = [p for p, u in zip(packed, is_u31) if u]
    rep = [p for p, u in zip(packed, is_u31) if not u]
    if args.split == "even_odd":
        train, test = u31[0::2], u31[1::2]
    elif args.split == "all":
        train, test = u31, []
    else:
        raise ValueError(args.split)
    crn = core.GPUCommonRandomRays(int(args.n_rays), geom.pix_um, dev, seed=42)
    fitter = ProfileFitter(packed, crn, cross, float(calib["models"]["R2D_P1_gap_sa"]["h_border_fit_30m"]), float(tb["alpha_border_w_over_rin"]))
    print(f"prepared {len(packed)} stations ({len(train)} train / {len(test)} test / {len(rep)} repeats) in {time.time() - t0:.0f}s", flush=True)

    # measured flux per decoded view of the white master over the ROI of the sharpest focus step
    st_w = min([s for s in st_all if s.get("is_unique_31", False)], key=lambda s: abs(int(s["focus_pos"]) - 32570))
    my0, _, mx0, _ = [int(v) for v in masters["master_box_yx"].tolist()]
    ry0, ry1, rx0, rx1 = [int(v) for v in st_w["raw_box_yx"]]
    wm = masters["white_200mm"][ry0 - my0 : ry1 - my0, rx0 - mx0 : rx1 - mx0]
    decw = geom.decode_remap2d_views(wm, wm, np.zeros_like(wm), np.zeros_like(wm), st_w["raw_box_yx"], st_w["ml_box_yx"], max_r_view=6.05)
    vw = np.array(decw["views"])
    wmean = decw["wv"].mean(axis=(1, 2))
    white_grid = np.full((13, 13), np.nan)
    white_grid[vw[:, 0] + 6, vw[:, 1] + 6] = wmean
    white_grid = white_grid / white_grid[5:8, 5:8].mean()  # same reference as the model: mean of the central 3 x 3 views
    fitter.crn_white = core.GPUCommonRandomRays(int(args.white_rays), geom.pix_um, dev, seed=123)
    ring_grid = np.hypot(*np.mgrid[-6:7, -6:7])
    fitter.white_target = np.nan_to_num(white_grid, nan=1.0)
    fitter.white_mask = np.isfinite(white_grid) & (ring_grid <= float(args.white_max_ring))
    fitter.white_weight = float(args.white_weight)
    fitter.anchor_knot_px = float(args.profile_anchor_px)

    def white_report(Pq: dict) -> dict:
        g = fitter.white_model({}, Pq)
        outw = {}
        for lo, hi in ((0.0, 3.5), (3.5, 4.5), (4.5, 6.05)):
            mm = np.isfinite(white_grid) & ((ring_grid >= lo) if lo == 0.0 else (ring_grid > lo)) & (ring_grid <= hi)  # first ring includes the centre view
            outw[f"white_model_over_meas_minus1_rms_r{lo:g}_{hi:g}"] = round(float(np.sqrt(np.mean((g[mm] / white_grid[mm] - 1.0) ** 2))), 4)
            outw[f"white_meas_mean_r{lo:g}_{hi:g}"] = round(float(np.mean(white_grid[mm])), 4)
            outw[f"white_model_mean_r{lo:g}_{hi:g}"] = round(float(np.mean(g[mm])), 4)
        return outw

    synth_info = None
    if args.synthetic_from:
        truth = json.loads(pathlib.Path(args.synthetic_from).read_text(encoding="utf-8"))
        synth_info = make_synthetic_stations(fitter, truth, int(args.synthetic_seed), geom.pix_um)
        synth_info["truth_params"] = truth["params"]
        synth_info["truth_profile_coef"] = truth["target_profile_coef"]
        # residual of the generating operator and target themselves on the held-out stations (nothing refitted
        # except each station's disparity, gains and offset): the level of this metric when the model is right
        coef_keep = fitter.coef.copy()
        fitter.coef = np.array(truth["target_profile_coef"], dtype=np.float64)
        if test:
            synth_info["eval_test_at_truth"] = fitter.evaluate(truth["params"], test, free_D=True)
        fitter.coef = coef_keep
        print(f"measured pixels replaced by a simulation from {args.synthetic_from}", flush=True)

    free = MODEL_FREE[args.model]
    P = {k: v[0] for k, v in EXT_PARAM_SPECS.items()}
    ref = calib["models"]["R2D_P1_gap_sa"]
    P.update(g_um=ref["params"]["g_um"], N_img=ref["params"]["N_img"], blur_px=ref["params"]["blur_px"], blur_gap_px=ref["params"]["blur_px"], c_sa=ref["params"]["c_sa"],
             sigma_edge=ref["params"]["sigma_edge_px"], kf_e3=ref["motor_map_30m"]["k_f_per_step"] * 1e3, f0=ref["motor_map_30m"]["f0_step"], kf2=ref["motor_map_30m"]["k_f2_quad400"])
    if args.init_json:
        P.update(json.loads(pathlib.Path(args.init_json).read_text(encoding="utf-8"))["params"])
        coef0 = json.loads(pathlib.Path(args.init_json).read_text(encoding="utf-8")).get("target_profile_coef")
        if coef0 is not None:
            fitter.coef = np.array(coef0, dtype=np.float64)
    for kv in [t for t in args.set.split(",") if t]:
        k, v = kv.split("=")
        P[k] = float(v)
    if "tail_frac" in free and P["tail_frac"] <= 0.0:
        P["tail_frac"] = 0.03
    if "rim_width_um" in free and P["rim_width_um"] <= 0.0:
        P["rim_width_um"] = 1.0
    lo = np.array([EXT_PARAM_SPECS[k][1] for k in free])
    hi = np.array([EXT_PARAM_SPECS[k][2] for k in free])
    scale = hi - lo

    def to_P(x: np.ndarray) -> dict:
        Q = dict(P)
        for k, v in zip(free, lo + np.clip(x, 0.0, 1.0) * scale):
            Q[k] = float(v)
        if "blur_gap_px" not in free:
            Q["blur_gap_px"] = Q["blur_px"]
        return Q

    log = []
    report = {"model": args.model, "free_params": free, "split": args.split, "n_rays": int(args.n_rays), "train_ids": [s["id"] for s in train], "test_ids": [s["id"] for s in test],
              "core_sha256": sha256_of(pathlib.Path(core.__file__)), "knots_px": fitter.knots.tolist(), "synthetic": synth_info, "profile_anchor_px": float(args.profile_anchor_px)}
    ev0 = fitter.evaluate(to_P((np.array([P[k] for k in free]) - lo) / scale), train, regions=("circ",))
    print(f"[start] train {ev0['aggregate']}", flush=True)
    for it in range(int(args.outer)):
        t1 = time.time()
        fitter.update_target_profile(to_P((np.array([P[k] for k in free]) - lo) / scale), train)
        x0 = np.clip((np.array([P[k] for k in free]) - lo) / scale, 1e-4, 1 - 1e-4)
        res = least_squares(lambda x: fitter.residual_vector(to_P(x), train), x0, bounds=(0.0, 1.0), method="trf", diff_step=float(args.diff_step), max_nfev=int(args.max_nfev), xtol=1e-5, ftol=1e-6, verbose=0)
        P = to_P(res.x)
        ev = fitter.evaluate(P, train, regions=("circ",))
        log.append({"outer": it, "cost": float(res.cost), "nfev": int(res.nfev), "status": int(res.status), "optimality": float(res.optimality), "message": str(res.message), "train": ev["aggregate"], "params": {k: round(P[k], 5) for k in free}, "elapsed_s": round(time.time() - t1, 1)})
        print(f"[outer {it}] cost={res.cost:.6e} nfev={res.nfev} train_prof_rms(r<=4.5)={ev['aggregate']['circ_prof_rms_r0_4p5']:.5f} "
              + " ".join(f"{k}={P[k]:.4g}" for k in free) + f" ({time.time() - t1:.0f}s)", flush=True)
        report.update({"log": log, "params": P, "target_profile_coef": fitter.coef.tolist()})
        (out_dir / f"fit_{args.tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    fitter.update_target_profile(P, train)
    report["target_profile_coef"] = fitter.coef.tolist()
    tr = trace_rays_ext(crn, P)
    report["derived"] = {"r_img_px": round(tr["r_img_px"], 4), "p_norm_scale": round(tr["p_norm_scale"], 5), "gap_flux_frac": round(tr["gap_flux_frac"], 4), "g_over_f": round(P["g_um"] / core.F_DESIGN_UM, 4)}
    report["white_check"] = {"white_weight_in_fit": float(args.white_weight), "white_max_ring_in_fit": float(args.white_max_ring), **white_report(P)}
    print(f"[white] {report['white_check']}", flush=True)
    for nm, sts in (("train", train), ("test", test), ("repeats", rep)):
        if sts:
            report[f"eval_{nm}_mapD"] = fitter.evaluate(P, sts)
            report[f"eval_{nm}_freeD"] = fitter.evaluate(P, sts, free_D=True)
            print(f"[{nm}] mapD {report[f'eval_{nm}_mapD']['aggregate']}\n[{nm}] freeD {report[f'eval_{nm}_freeD']['aggregate']}", flush=True)
    if dev.type == "cuda":
        report["cuda_max_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        print(f"cuda max memory allocated {report['cuda_max_memory_gb']} GB", flush=True)
    (out_dir / f"fit_{args.tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------
# Training-bank representation: pupil-node pinhole views + one k x k convolution per output view
# ----------------------------------------------------------------------------------------------------
def load_bank_module(path: pathlib.Path):
    """Import a snapshot of LFdisp src/utils/mla13_optics.py (kernel-bank format owner) by file path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("mla13_optics_snapshot", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mla13_optics_snapshot"] = mod
    spec.loader.exec_module(mod)
    return mod


def compile_bank_from_rays(bank_mod, tr: dict, target_views_dvdu: list[tuple[float, float]], k_spatial: int = 7, p_fine: float | None = None, p_max: float = 8.0, supersample: int = 1, prune: bool = True) -> dict:
    """Project traced rays onto the bank's two-tier pupil lattice and integer-pixel spatial kernel.

    Ray arrays here are (u, v) = (x, y) ordered; the bank module uses (y, x), so columns are swapped.
    Spherical aberration enters only through the spatial offset, b' = -dx0; the continuous formula is exact,
    the projection onto pupil nodes and spatial pixels is not. Rays are used as traced (no D4 averaging as in
    the fine kernel), so the ray count sets the Monte Carlo noise of the kernels.
    Also returns the per-view quantities the LFdisp presets carry as metadata (white_rel, core_frac,
    kappa_centroid). Each view's kernel is normalised to unit sum, so the bank does not carry the per-view
    white flux; white_rel is metadata only.
    """
    s_yx = tr["s_px"].cpu().numpy()[:, ::-1].astype(np.float64)
    # supersample > 1: spatial kernel on a 1/supersample view-px grid, applied with stride to views rendered at that resolution
    b_yx = (-tr["dx0"].cpu().numpy())[:, ::-1].astype(np.float64) * float(supersample)
    k_spatial = (k_spatial - 1) * int(supersample) + 1
    p_yx = tr["p_view"].cpu().numpy()[:, ::-1].astype(np.float64)
    w = tr["w"].cpu().numpy().astype(np.float64)
    cls = tr["ray_class"].cpu().numpy()
    if p_fine is None:
        max_q = max(math.hypot(float(a), float(b)) for a, b in target_views_dvdu)
        p_fine = max(3.5, min(6.0, round(max_q + 1.5, 2)))
    grid = bank_mod.build_two_tier_pupil_grid(target_views_dvdu, p_fine=float(p_fine), p_max=p_max)
    nodes = grid["nodes"].astype(np.float64)  # prune=False keeps every node so that presets can share one node list
    V, M = len(target_views_dvdu), len(nodes)
    K = np.zeros((V, M, k_spatial, k_spatial), dtype=np.float64)
    white, core_frac, kappa = np.zeros(V), np.zeros(V), np.ones(V)
    for vi, (qy, qx) in enumerate(target_views_dvdu):
        kv = bank_mod._bspline2(s_yx[:, 0] - qy) * bank_mod._bspline2(s_yx[:, 1] - qx) * w
        sel = kv > 0.0
        wv, bv, pv = kv[sel], b_yx[sel], p_yx[sel]
        tot = float(wv.sum())
        white[vi] = tot
        core_frac[vi] = float(wv[cls[sel] == 0].sum() / max(tot, 1e-12))
        q2 = qy * qy + qx * qx
        if q2 > 1e-6:
            mp = (wv[:, None] * pv).sum(axis=0) / max(tot, 1e-12)
            kappa[vi] = float((mp[0] * qy + mp[1] * qx) / q2)
        m_f = np.hypot(pv[:, 0], pv[:, 1]) <= float(p_fine)
        bank_mod._splat_on_lattice(K[vi], pv[m_f], bv[m_f], wv[m_f], grid["fine_map"], 1.0, grid["nf"], k_spatial, nodes)
        bank_mod._splat_on_lattice(K[vi], pv[~m_f], bv[~m_f], wv[~m_f], grid["coarse_map"], 2.0, grid["nc"], k_spatial, nodes)
        K[vi] /= max(K[vi].sum(), 1e-12)
    c_idx = next((i for i, (qy, qx) in enumerate(target_views_dvdu) if abs(qy) < 1e-6 and abs(qx) < 1e-6), 0)
    used = (np.abs(K).sum(axis=(0, 2, 3)) > 1e-9) if prune else np.ones(M, dtype=bool)
    return {"nodes_yx": nodes[used].astype(np.float32), "kernels": K[:, used].astype(np.float32), "target_views": np.array(target_views_dvdu, dtype=np.float32), "p_fine": float(p_fine), "supersample": int(supersample),
            "white_rel": (white / max(white[c_idx], 1e-12)).tolist(), "core_frac": core_frac.tolist(), "kappa_centroid": kappa.tolist()}


def bank_render_station(st: dict, coef: np.ndarray, sigma_edge: float, nodes_yx: np.ndarray, K_vm: np.ndarray, target_views: np.ndarray, D: float, supersample: int = 1, sampling: str = "area") -> torch.Tensor:
    """Emulate the training path on one station: pinhole views at the pupil nodes, then one convolution per
    output view. Returns E(13, 13, h, w) filled at the bank's target views only.

    This is an emulation, not the LFdisp renderer. `sampling` is how a rendered pinhole view samples the
    scene: "area" integrates over one (super-sampled) pixel, "point" takes the value at the pixel centre.
    Differences from the LFdisp entry point (apply_to_pupil_views): no input clipping, no gamma round trip,
    zero padding instead of replicate padding, no gain jitter.
    """
    osf = core.OS
    if osf % int(supersample) != 0:
        raise ValueError(f"supersample {supersample} does not divide the oversampling {osf}")
    bf = st["basis_fft"]
    dev = bf.device
    T_fft = torch.einsum("k,khw->hw", torch.from_numpy(coef.astype(np.float32)).to(device=dev, dtype=bf.dtype), bf)
    fy = torch.fft.fftfreq(st["pad_h"], device=dev)[:, None]
    fx = torch.fft.rfftfreq(st["pad_w"], device=dev)[None, :]
    G = torch.exp(-2.0 * (math.pi ** 2) * (float(sigma_edge) ** 2) * st["f2_os"])
    if sampling == "area":
        box = torch.sinc(fx * osf / supersample) * torch.sinc(fy * osf / supersample)
    elif sampling == "point":
        box = 1.0
    else:
        raise ValueError(sampling)
    nodes = torch.from_numpy(nodes_yx.astype(np.float32)).to(dev)
    # L_m(x) = T(x + p_m * D): phase ramp exp(+2 pi i f * shift), shift in oversampled samples
    ph = torch.exp(2j * math.pi * (fx[None] * (nodes[:, 1] * float(D) * osf)[:, None, None] + fy[None] * (nodes[:, 0] * float(D) * osf)[:, None, None]))
    L = torch.fft.irfft2((T_fft * G * box)[None] * ph, s=(st["pad_h"], st["pad_w"]))
    step = osf // supersample
    L = L[:, : st["h_ml"] * osf : step, : st["w_ml"] * osf : step]
    Kt = torch.from_numpy(K_vm).to(dev)
    out = torch.nn.functional.conv2d(L[None].contiguous(), Kt, padding=Kt.shape[-1] // 2, stride=supersample)[0]
    del L
    E = torch.zeros((13, 13, st["h_ml"], st["w_ml"]), dtype=torch.float32, device=dev)
    for vi, (dv, du) in enumerate(target_views):
        E[int(round(dv)) + 6, int(round(du)) + 6] = out[vi, : st["h_ml"], : st["w_ml"]]
    return E


def sub_pack(st: dict, region: str, view_keep: np.ndarray) -> dict:
    """Restrict a region pack to a subset of views (boolean over the station's view list)."""
    pk = st["packs"][region]
    m = view_keep[pk["vk"]]
    # few views: collapse ring and q_perp classes, keep (q_par, s) bins
    out = {"vk": pk["vk"][m], "bin": pk["bin"][m] % (13 * FIT_N_S), "ff": pk["ff"][m], "wt_ff": pk["wt_ff"][m]}
    for k in ("iv", "iu", "ly", "lx"):
        out[k] = pk[k][torch.from_numpy(m).to(pk[k].device)]
    out["bin_count"] = np.bincount(out["bin"], minlength=N_BIN_CLASSES * FIT_N_S).astype(np.float64)
    return out


def profile_stats(pk: dict, E: torch.Tensor, nv: int, ring: np.ndarray, min_count: int = 30) -> dict:
    Ep = gather(E, pk).cpu().numpy().astype(np.float64)
    a_q, b = perview_photometric(pk, Ep, nv)
    meas = (pk["ff"] - b) / a_q[pk["vk"]]
    bm, be = binned_means(pk, meas), binned_means(pk, Ep)
    cnt = pk["bin_count"]
    ok = cnt >= min_count
    d2 = (bm - be) ** 2
    rms = float(np.sqrt(np.sum(cnt[ok] * d2[ok]) / max(cnt[ok].sum(), 1.0)))
    return {"prof_rms": rms, "prof_maxabs": float(np.sqrt(d2[ok]).max()) if ok.any() else float("nan"), "pix_rel_rmse": float(np.sqrt(np.mean((meas - Ep) ** 2))), "bin_meas": bm, "bin_model": be, "bin_ok": ok}


def run_bank_eval(args: argparse.Namespace) -> None:
    """Profile-domain comparison, on the views a training bank outputs, of (a) the fine operator of a fit,
    (b) that operator projected onto the bank representation (view-resolution or super-sampled, area or
    point sampled pinhole views), (c) presets of a kernel-bank file replayed as they are.

    Two numbers per candidate: prof_rms against the measured profiles (each candidate gets its own disparity
    and photometry per station), and pred_profile_diff_vs_fine_rms, the rms difference between the candidate's
    and the fine operator's predicted binned profiles at the same disparity with no refit of anything.
    """
    torch.set_num_threads(int(args.threads))
    dev = torch.device(args.device)
    cache_dir, out_dir = pathlib.Path(args.cache_dir), pathlib.Path(args.out_dir)
    calib = json.loads(pathlib.Path(args.calib_json).read_text(encoding="utf-8"))
    fit = json.loads(pathlib.Path(args.fit_json).read_text(encoding="utf-8"))
    meta, masters, geom = load_cache(cache_dir)
    tc, tb = calib["target_crosshair_30m"], calib["target_border_30m"]
    cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": tc["dx_s17_px"], "dy": tc["dy_s17_px"]}
    st_all = sorted([s for s in meta["stations"] if s["dataset"] == "scan30m_200mm" and s.get("is_unique_31", False)], key=lambda s: int(s["focus_pos"]))
    st_all = st_all[int(args.station_offset) :: int(args.station_stride)]
    packed = [pack_station(s, cache_dir, meta, masters, geom, cross, float(calib["noise_model"]["gain_single_adu_per_e"])) for s in st_all]
    for pst in packed:
        pst["device"] = dev
    crn = core.GPUCommonRandomRays(int(args.n_rays), geom.pix_um, dev, seed=42)
    fitter = ProfileFitter(packed, crn, cross, 0.18, float(tb["alpha_border_w_over_rin"]))
    fitter.coef = np.array(fit["target_profile_coef"], dtype=np.float64)
    P = fit_params(fit)
    tr = trace_rays_ext(crn, P)
    bank_mod = load_bank_module(pathlib.Path(args.bank_module))
    old = bank_mod.MLA13KernelBank.load(args.bank_file)
    tviews = [(float(a), float(b)) for a, b in old.target_viewspos]
    nv = len(packed[0]["views"])
    keep = np.zeros(nv, dtype=bool)
    for dv, du in tviews:
        keep |= (packed[0]["views"][:, 0] == int(round(dv))) & (packed[0]["views"][:, 1] == int(round(du)))
    new_bank = compile_bank_from_rays(bank_mod, tr, tviews, k_spatial=int(args.k_spatial))
    cands: dict[str, dict] = {"fine_operator": {"kind": "fine"},
                              "fit_projected_to_bank": {"kind": "bank", "nodes": new_bank["nodes_yx"], "K": new_bank["kernels"]},
                              "fit_projected_to_bank_point_sampled": {"kind": "bank", "nodes": new_bank["nodes_yx"], "K": new_bank["kernels"], "sampling": "point"}}
    for ss in [int(v) for v in args.supersample.split(",") if v]:
        nb_ss = compile_bank_from_rays(bank_mod, tr, tviews, k_spatial=int(args.k_spatial), supersample=ss)
        cands[f"fit_projected_to_bank_ss{ss}"] = {"kind": "bank", "nodes": nb_ss["nodes_yx"], "K": nb_ss["kernels"], "ss": ss}
    presets = range(old.num_presets) if args.presets == "all" else [int(v) for v in args.presets.split(",") if v]
    for pi in presets:
        cands[f"bank_file[{pi}] {old.preset_names[pi]}"] = {"kind": "bank", "nodes": old.pupil_nodes_np, "K": old.kernels_np[pi]}
    out = {"bank_file": str(args.bank_file), "bank_file_sha256": sha256_of(pathlib.Path(args.bank_file)), "bank_views": tviews, "fit_json": str(args.fit_json),
           "fit_trained_on": fit.get("split"), "station_ids": [p["id"] for p in packed], "n_pupil_nodes_file": int(old.num_pupil_nodes),
           "n_pupil_nodes_new": int(len(new_bank["nodes_yx"])), "n_rays": int(args.n_rays), "min_bin_count": 30, "candidates": {}}
    fine_ref: dict[str, tuple] = {}
    for name, cd in cands.items():
        t1 = time.time()
        rows = []
        for st in packed:
            spk = {reg: sub_pack(st, reg, keep) for reg in ("circ", "cross")}
            D0 = dmap(P, st["focus_pos"])

            def _render(Dc: float) -> torch.Tensor:
                if cd["kind"] == "fine":
                    return fitter.station_model(tr, P, st, D=Dc)[0]
                return bank_render_station(st, fitter.coef, P["sigma_edge"], cd["nodes"], cd["K"], np.array(tviews), Dc, supersample=int(cd.get("ss", 1)), sampling=cd.get("sampling", "area"))

            res = minimize_scalar(lambda Dc: profile_stats(spk["circ"], _render(Dc), nv, st["ring"])["prof_rms"], bounds=(D0 - 0.3, D0 + 0.3), method="bounded", options={"xatol": 1.5e-3, "maxiter": 25})
            E = _render(float(res.x))
            row = {"id": st["id"], "D_map": round(D0, 5), "D_hat": round(float(res.x), 5)}
            for reg in ("circ", "cross"):
                ps = profile_stats(spk[reg], E, nv, st["ring"])
                row.update({f"{reg}_prof_rms": ps["prof_rms"], f"{reg}_prof_maxabs": ps["prof_maxabs"], f"{reg}_pix_rel_rmse": ps["pix_rel_rmse"]})
            cnt = spk["circ"]["bin_count"]
            okb = cnt >= 30
            if cd["kind"] == "fine":
                fine_ref[st["id"]] = (float(res.x), binned_means(spk["circ"], gather(E, spk["circ"]).cpu().numpy().astype(np.float64)))
                row["pred_profile_diff_vs_fine_rms"] = 0.0
            else:
                D_f, bins_f = fine_ref[st["id"]]
                bins_c = binned_means(spk["circ"], gather(_render(D_f), spk["circ"]).cpu().numpy().astype(np.float64))
                row["pred_profile_diff_vs_fine_rms"] = float(np.sqrt(np.sum(cnt[okb] * (bins_c[okb] - bins_f[okb]) ** 2) / max(cnt[okb].sum(), 1.0)))
            rows.append(row)
        agg = {k: float(np.sqrt(np.mean([r[k] ** 2 for r in rows]))) for k in rows[0] if k.endswith(("_rms", "_rmse"))}
        agg["circ_prof_maxabs"] = float(max(r["circ_prof_maxabs"] for r in rows))
        out["candidates"][name] = {"aggregate": agg, "stations": rows}
        print(f"[{name}] " + " ".join(f"{k}={v:.5f}" for k, v in agg.items()) + f" ({time.time() - t1:.0f}s)", flush=True)
        (out_dir / f"bank_eval_{args.tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------
# Frozen-operator check on stations that took no part in the fit (other distances, other focus positions)
# ----------------------------------------------------------------------------------------------------
D_GRID_STEP = 0.02
# Frozen station exclusions of the 2026-11-27 three-focus analysis (visual rejects and LiDAR mis-returns),
# copied from archive/scripts_202611_13x13_mle_precursors/eval_100m_forward_mle.py (EXCL_32220 / EXCL_32560)
# so that the sample denominators agree.
VAL_EXCLUDE = {
    "focus_32220": {"pos_001", "pos_002", "pos_004", "pos_007", "pos_008", "pos_012", "pos_013", "pos_016", "pos_023"},
    "focus_32560": {"pos_011", "pos_016"},
}


def prepare_val_station(st: dict, cross: dict, s_lo: float, s_hi: float, ring_w: float, max_ring: float = 4.5) -> None:
    h, w, osf = st["h_ml"], st["w_ml"], core.OS
    ys = torch.arange(h * osf, dtype=torch.float32) / float(osf)
    xs = torch.arange(w * osf, dtype=torch.float32) / float(osf)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dx, dy = xx - st["cxl"], yy - st["cyl"]
    th = torch.atan2(dy, dx)
    a0, a1, b1, a2, b2 = [float(v) for v in st["contour_fourier"]]
    st["d_os"] = (torch.hypot(dx, dy) - (st["rin"] + a0 + a1 * torch.cos(th) + b1 * torch.sin(th) + a2 * torch.cos(2 * th) + b2 * torch.sin(2 * th))).numpy()
    sd = _cross_signed_distance(dx.numpy(), dy.numpy(), st["rin"], cross)
    st["m_cross_os"] = np.clip(sd * osf + 0.5, 0.0, 1.0).astype(np.float32)
    dev = st.get("device", torch.device("cpu"))
    fy = torch.fft.fftfreq(st["pad_h"], device=dev)[:, None]
    fx = torch.fft.rfftfreq(st["pad_w"], device=dev)[None, :]
    st["f2_os"] = (fx * fx + fy * fy) * float(osf * osf)
    # unit-brightness field outside the black ring (the corridor behind the target board is not black)
    T_out = torch.from_numpy(np.clip((st["d_os"] - float(ring_w)) * osf + 0.5, 0.0, 1.0).astype(np.float32)).to(dev)
    st["T_out_fft"] = torch.fft.rfft2(torch.nn.functional.pad(T_out, (0, st["pad_w"] - T_out.shape[1], 0, st["pad_h"] - T_out.shape[0])))
    pk = st["packs"]["circ"]
    ring = st["ring"][pk["vk"]]
    m = (pk["s"] >= s_lo) & (pk["s"] <= s_hi) & (ring <= max_ring)
    mt = torch.from_numpy(m)
    par_idx = np.clip(np.rint(pk["q_par"][m]).astype(np.int64) + 6, 0, 12)
    s_idx = np.clip(((pk["s"][m] + S_BAND_PX) / FIT_S_BIN_PX).astype(np.int64), 0, FIT_N_S - 1)
    y, W_ = pk["y"][mt].numpy().astype(np.float64), pk["W"][mt].numpy().astype(np.float64)
    var = np.maximum(pk["vr"][mt].numpy() + st["gain_eff"] * np.maximum(y, 0.0), 1.0)
    vp = {"vk": pk["vk"][m], "bin": par_idx * FIT_N_S + s_idx, "ff": y / W_, "wt_ff": W_ * W_ / var, "n_pix": int(m.sum())}
    for k in ("iv", "iu", "ly", "lx"):
        vp[k] = pk[k][mt].to(dev)
    vp["bin_count"] = np.bincount(vp["bin"], minlength=N_BIN_CLASSES * FIT_N_S).astype(np.float64)
    st["val_pack"] = vp


def mask_val_pack(vp: dict, keep: np.ndarray) -> dict:
    out = {k: vp[k][keep] for k in ("vk", "bin", "ff", "wt_ff")}
    kt = torch.from_numpy(keep)
    for k in ("iv", "iu", "ly", "lx"):
        out[k] = vp[k][kt.to(vp[k].device)]
    out["n_pix"] = int(keep.sum())
    out["bin_count"] = np.bincount(out["bin"], minlength=N_BIN_CLASSES * FIT_N_S).astype(np.float64)
    return out


def target_fft_from_profile(st: dict, coef: np.ndarray, knots: np.ndarray, scale: float) -> torch.Tensor:
    """Target spectrum for a radial profile given at `knots` (px at the reference radius), stretched by `scale`."""
    osf = core.OS
    d = st["d_os"]
    T = np.interp(d / float(scale), knots, coef, left=float(coef[0]), right=float(coef[-1]))
    T = T * np.clip(0.5 - d * osf, 0.0, 1.0) * st["m_cross_os"]
    Tt = torch.from_numpy(T.astype(np.float32)).to(st.get("device", torch.device("cpu")))
    return torch.fft.rfft2(torch.nn.functional.pad(Tt, (0, st["pad_w"] - Tt.shape[1], 0, st["pad_h"] - Tt.shape[0])))


def leave_one_group_out_z_rms(z: np.ndarray, d: np.ndarray, tol_m: float = 0.6) -> tuple[float, int]:
    """Range error of a line D = A / Z + C fitted without the stations of one stop (LiDAR distances within
    tol_m of each other), predicted for that stop; rms over all stations, and the number of stops."""
    order = np.argsort(z)
    groups: list[list[int]] = []
    for i in order:
        if groups and z[i] - z[groups[-1][-1]] < tol_m:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    err = np.full(len(z), np.nan)
    for g in groups:
        m = np.ones(len(z), dtype=bool)
        m[g] = False
        if int(m.sum()) < 3:
            continue
        A, C = np.polyfit(1.0 / z[m], d[m], 1)
        den = d[g] - C
        with np.errstate(divide="ignore", invalid="ignore"):
            err[g] = np.where(np.abs(den) > 1e-9, A / den - z[g], np.nan)
    return float(np.sqrt(np.nanmean(err ** 2))), len(groups)


def run_validate(args: argparse.Namespace) -> None:
    """Frozen operator and frozen target profile on stations that took no part in the fit.

    Free per station: one disparity, one gain per view, one offset. Station selection: the frozen exclusion
    lists, and saturation. `--saturation strict` requires edge_sat = disc_sat = 0 where the metadata records them
    (both are percentages), otherwise zero saturated decoded pixels on the bright disc; `loose` reproduces the first
    version of this check (edge_sat = 0, disc_sat <= --max-disc-sat percent).

    Outer field: a unit-brightness field outside the black ring is rendered with the candidate's kernel. The
    disparity search and `prof_rms` use the pixels where that response is at most --outer-field-max at the
    disparity of the first search pass (each candidate has its own pixel set). The response is evaluated again
    at the final refined disparity (`n_pix_outer_field_ok_at_final_D`), and `prof_rms_common_pixels` scores
    every candidate, at its own final disparity and with its photometry re-solved, on the intersection of
    those final masks, i.e. on the same pixels. Scores are computed at the final refined disparity.
    """
    torch.set_num_threads(int(args.threads))
    dev = torch.device(args.device)
    cache_dir, out_dir = pathlib.Path(args.cache_dir), pathlib.Path(args.out_dir)
    calib = json.loads(pathlib.Path(args.calib_json).read_text(encoding="utf-8"))
    meta, masters, geom = load_cache(cache_dir)
    tc = calib["target_crosshair_30m"]
    cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": 0.0, "dy": 0.0}
    r_ref = float(calib["target_border_30m"]["r_in_s17_px"])
    gain_single = float(calib["noise_model"]["gain_single_adu_per_e"])
    fits = {}
    for item in args.fit_jsons.split(","):
        name, path = item.split("=")
        fits[name] = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    crn = core.GPUCommonRandomRays(int(args.n_rays), geom.pix_um, dev, seed=42)
    traced = {n: trace_rays_ext(crn, fit_params(f)) for n, f in fits.items()}
    kcache: dict[str, dict[int, torch.Tensor]] = {n: {} for n in fits}
    out = {"fit_jsons": {n: p for n, p in (it.split("=") for it in args.fit_jsons.split(","))}, "r_ref_px": r_ref, "saturation": args.saturation, "max_disc_sat_percent": float(args.max_disc_sat),
           "outer_field_max": float(args.outer_field_max), "min_bin_count": int(args.min_count), "n_rays": int(args.n_rays), "datasets": {}}
    for ds in args.datasets.split(","):
        pool = [s for s in meta["stations"] if s["dataset"] == ds and s.get("is_clean", True) and float(s["z_apd2"]) >= float(args.z_min) and s["id"] not in VAL_EXCLUDE.get(ds, set())]
        rows = {n: [] for n in fits}
        dropped = []
        t1 = time.time()
        for s in pool:
            st = pack_station(s, cache_dir, meta, masters, geom, {**cross, "dx": 0.0, "dy": 0.0}, gain_single)
            e_sat, d_sat = float(s.get("edge_sat", 0.0)), float(s.get("disc_sat", 0.0))
            if args.saturation == "strict":
                # stations with frozen saturation records (edge_sat, disc_sat) are judged by those; the others by the
                # count of saturated decoded pixels on the disc. Saturated pixels are never scored in either case.
                has_flags = ("edge_sat" in s) and ("disc_sat" in s)
                ok_sat = (e_sat <= 0.0 and d_sat <= 0.0) if has_flags else (st["n_sat_target"] == 0)
            else:
                ok_sat = e_sat <= 0.0 and d_sat <= float(args.max_disc_sat)
            if not ok_sat:
                dropped.append({"id": s["id"], "z_m": float(s["z_apd2"]), "n_sat_raw_roi": st["n_sat_raw"], "n_sat_target": st["n_sat_target"], "edge_sat_percent": e_sat, "disc_sat_percent": d_sat})
                continue
            st["device"] = dev
            ring_w = float(s.get("r_out_est", st["rin"] * 1.37)) - st["rin"]
            s_lo, s_hi = -min(S_BAND_PX, 0.20 * st["rin"]), min(S_BAND_PX, 0.5 * ring_w)
            prepare_val_station(st, cross, s_lo, s_hi, ring_w)
            vp0 = st["val_pack"]
            nv = len(st["views"])
            er = s.get("est_ref", {})
            D0 = next((float(er[k]) for k in ("aa0_81", "EP_disk5_81v", "EP_disk4_49v", "IndepCtr_mean") if er.get(k) is not None), 0.0)
            scale = st["rin"] / r_ref
            finals: dict[str, tuple[torch.Tensor, np.ndarray]] = {}
            for n, f in fits.items():
                P = f["params"]
                T_fft = target_fft_from_profile(st, np.array(f["target_profile_coef"]), np.array(f["knots_px"]), scale)

                def _kernel(gi: int) -> torch.Tensor:
                    # kernels depend on D only: cache them on a 0.02 px/step grid and reuse across stations
                    if gi not in kcache[n]:
                        kcache[n][gi] = kernel_grid(traced[n], gi * D_GRID_STEP)
                    return core.psf_to_fft_gpu(kcache[n][gi], st["pad_h"], st["pad_w"])

                def _search(vp: dict, g0: int) -> tuple[int, dict[int, float]]:
                    val = {g: profile_stats(vp, conv_target(st, T_fft, _kernel(g), P["sigma_edge"]), nv, st["ring"], min_count=int(args.min_count))["prof_rms"] for g in [g0 + k for k in (-15, -10, -5, 0, 5, 10, 15)]}
                    gb = min(val, key=val.get)
                    for g in range(gb - 5, gb + 6):
                        if g not in val:
                            val[g] = profile_stats(vp, conv_target(st, T_fft, _kernel(g), P["sigma_edge"]), nv, st["ring"], min_count=int(args.min_count))["prof_rms"]
                    gm = min(val, key=val.get)
                    for g in (gm - 1, gm + 1):
                        if g not in val:
                            val[g] = profile_stats(vp, conv_target(st, T_fft, _kernel(g), P["sigma_edge"]), nv, st["ring"], min_count=int(args.min_count))["prof_rms"]
                    return gm, val

                gm, _ = _search(vp0, int(round(D0 / D_GRID_STEP)))
                # drop the pixels that the field outside the black ring reaches at this disparity
                E_out = gather(conv_target(st, st["T_out_fft"], _kernel(gm), P["sigma_edge"]), vp0).cpu().numpy()
                keep = E_out <= float(args.outer_field_max)
                vp = mask_val_pack(vp0, keep)
                gm, val = _search(vp, gm)
                y0, y1, y2 = val[gm - 1] ** 2, val[gm] ** 2, val[gm + 1] ** 2
                den = y0 - 2.0 * y1 + y2
                D_hat = (gm + (float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if den > 1e-15 else 0.0)) * D_GRID_STEP
                K_fin = core.psf_to_fft_gpu(kernel_grid(traced[n], D_hat), st["pad_h"], st["pad_w"])
                E_fin = conv_target(st, T_fft, K_fin, P["sigma_edge"])
                ps = profile_stats(vp, E_fin, nv, st["ring"], min_count=int(args.min_count))
                keep_fin = gather(conv_target(st, st["T_out_fft"], K_fin, P["sigma_edge"]), vp0).cpu().numpy() <= float(args.outer_field_max)
                finals[n] = (E_fin, keep_fin)
                rows[n].append({"id": s["id"], "z_m": float(s["z_apd2"]), "leg": s.get("leg"), "rin_px": round(st["rin"], 2), "exp_ms": float(s["exp_ms"]), "raw_max": st["raw_max"], "n_sat_target": st["n_sat_target"],
                                "n_pix_band": vp0["n_pix"], "n_pix_scored": vp["n_pix"], "n_pix_outer_field_ok_at_final_D": int(keep_fin.sum()), "s_range": [round(s_lo, 2), round(s_hi, 2)], "ring_width_px": round(ring_w, 2),
                                "D_ref_est": round(D0, 5), "D_hat": round(D_hat, 5), "prof_rms": ps["prof_rms"], "prof_maxabs": ps["prof_maxabs"], "pix_rel_rmse": ps["pix_rel_rmse"]})
            # the same pixels for every candidate: intersection of the masks at the final disparities
            vpc = mask_val_pack(vp0, np.logical_and.reduce([k for _, k in finals.values()]))
            for n in fits:
                pc = profile_stats(vpc, finals[n][0], nv, st["ring"], min_count=int(args.min_count))
                rows[n][-1].update({"n_pix_common": vpc["n_pix"], "prof_rms_common_pixels": pc["prof_rms"], "prof_maxabs_common_pixels": pc["prof_maxabs"]})
            finals.clear()
        dsum = {}
        for n in fits:
            if len(rows[n]) < 4:
                continue
            z = np.array([r["z_m"] for r in rows[n]])
            d = np.array([r["D_hat"] for r in rows[n]])
            A, C = np.polyfit(1.0 / z, d, 1)
            res_d = d - (A / z + C)
            lodo, n_groups = leave_one_group_out_z_rms(z, d)
            dsum[n] = {"n": int(len(z)), "prof_rms": float(np.sqrt(np.mean([r["prof_rms"] ** 2 for r in rows[n]]))), "prof_maxabs_median": float(np.median([r["prof_maxabs"] for r in rows[n]])),
                       "scored_pixel_fraction_mean": float(np.mean([r["n_pix_scored"] / max(r["n_pix_band"], 1) for r in rows[n]])),
                       "prof_rms_common_pixels": float(np.sqrt(np.mean([r["prof_rms_common_pixels"] ** 2 for r in rows[n]]))),
                       "common_pixel_fraction_mean": float(np.mean([r["n_pix_common"] / max(r["n_pix_band"], 1) for r in rows[n]])),
                       "outer_field_ok_at_final_D_fraction_mean": float(np.mean([r["n_pix_outer_field_ok_at_final_D"] / max(r["n_pix_band"], 1) for r in rows[n]])),
                       "A_px_m": float(A), "C_px": float(C), "D_linear_rms_px": float(np.sqrt(np.mean(res_d ** 2))),
                       "same_fit_line_z_rms_m": float(np.sqrt(np.mean((res_d * z ** 2 / A) ** 2))), "leave_one_stop_out_z_rms_m": lodo, "n_stops": n_groups}
            print(f"[{ds}] {n}: " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in dsum[n].items()), flush=True)
        zs = [r["z_m"] for r in next(iter(rows.values()))]
        out["datasets"][ds] = {"n_pool_after_exclusions": len(pool), "n_stations": len(zs), "z_range_m": [min(zs), max(zs)] if zs else None,
                               "rin_range_px": [min(r["rin_px"] for r in next(iter(rows.values()))), max(r["rin_px"] for r in next(iter(rows.values())))] if zs else None,
                               "dropped_for_saturation": dropped, "summary": dsum, "stations": rows, "elapsed_s": round(time.time() - t1, 1)}
        (out_dir / f"validate_{args.tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------
# Export: calibrated operator and a randomisation family in the training kernel-bank file format
# ----------------------------------------------------------------------------------------------------
JITTER_HALF_RANGE = {
    # half-widths of the uniform randomisation around the calibrated value; the report lists the spread
    # between model variants and splits that these are set from
    "g_um": 3.0, "N_img": 0.08, "t_gap": 0.15, "blur_px": 0.10, "blur_gap_px": 0.30, "apod2": 0.10, "tail_frac": 0.03, "tail_sigma_px": 0.5, "c_sa": 0.02, "a_r_um": 0.15,
}


def run_export(args: argparse.Namespace) -> None:
    """Write kernel-bank files in the LFdisp MLA13KernelBank format.

    Every fit JSON is one centre; `--n-jitter` presets are drawn uniformly around each centre with the
    half-widths in JITTER_HALF_RANGE (only parameters that were free in that fit, plus g, N_img, blur, c_sa).
    `--supersample 1,2` also writes kernels on a 1/2 view-px spatial grid (13 x 13) for a rendering path that
    renders the pupil views at twice the view resolution and convolves with stride 2; the LFdisp entry point
    at commit beafc57 has no such path, so those files need a code change there before use.
    """
    torch.set_num_threads(int(args.threads))
    meta, masters, geom = load_cache(pathlib.Path(args.cache_dir))
    bank_mod = load_bank_module(pathlib.Path(args.bank_module))
    crn = core.GPUCommonRandomRays(int(args.n_rays), geom.pix_um, torch.device(args.device), seed=42)
    rng = np.random.default_rng(int(args.seed))
    presets = []
    fit_paths = [t for t in args.fit_json.split(",") if t]
    for fp in fit_paths:
        fit = json.loads(pathlib.Path(fp).read_text(encoding="utf-8"))
        P0 = fit_params(fit)
        free = set(fit.get("free_params", []))
        mname = fit.get("model", "fit") + ("_w" if float(fit.get("white_check", {}).get("white_weight_in_fit", 0.0)) > 0.0 else "")
        presets.append((f"{mname}_centre", P0))
        for i in range(int(args.n_jitter)):
            Q = dict(P0)
            for k, hw in JITTER_HALF_RANGE.items():
                if k in Q and (k in free or k in ("g_um", "N_img", "blur_px", "c_sa")):
                    lo, hi = EXT_PARAM_SPECS[k][1], EXT_PARAM_SPECS[k][2]
                    Q[k] = float(np.clip(Q[k] + rng.uniform(-hw, hw) * float(args.jitter_scale), lo, hi))
            if "blur_gap_px" not in free:
                Q["blur_gap_px"] = Q["blur_px"]
            presets.append((f"{mname}_jitter_{i:02d}", Q))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layouts = []
    for ref_file in args.layout_from.split(","):
        ref = bank_mod.MLA13KernelBank.load(ref_file)
        layouts.append([(float(a), float(b)) for a, b in ref.target_viewspos])
    ss_list = [int(v) for v in args.supersample.split(",") if v]
    acc = {(li, ss): {"K": [], "meta": [], "nodes": None} for li in range(len(layouts)) for ss in ss_list}
    for name, Q in presets:
        tr = trace_rays_ext(crn, Q)
        for li, tviews in enumerate(layouts):
            for ss in ss_list:
                cb = compile_bank_from_rays(bank_mod, tr, tviews, k_spatial=int(args.k_spatial), supersample=ss, prune=False)
                a = acc[(li, ss)]
                a["nodes"] = cb["nodes_yx"]
                a["K"].append(cb["kernels"])
                a["meta"].append({"name": name, "params": {k: Q[k] for k in EXT_PARAM_SPECS if k in Q and k not in ("kf_e3", "f0", "kf2", "sigma_edge")},
                                  "white_rel": cb["white_rel"], "core_frac": cb["core_frac"], "kappa_centroid": cb["kappa_centroid"],
                                  "r_img_px": tr["r_img_px"], "core_p1_raw": 1.0 / tr["p_norm_scale"], "p_norm_scale": tr["p_norm_scale"], "c_sa_effective": tr["c_sa_effective"],
                                  "gap_flux_frac": tr["gap_flux_frac"], "spatial_supersample": ss})
        print(f"compiled {name}", flush=True)
    files = []
    for (li, ss), a in acc.items():
        tviews = layouts[li]
        K = np.stack(a["K"])
        used = np.abs(K).sum(axis=(0, 1, 3, 4)) > 1e-9
        bank = bank_mod.MLA13KernelBank(target_viewspos=tviews, pupil_nodes=a["nodes"][used], kernels=K[:, :, used], preset_names=[n for n, _ in presets],
                                        gain_jitter_stds=np.full(len(presets), float(args.gain_jitter_std), dtype=np.float32), metadata=a["meta"])
        out_path = out_dir / (f"bank_{len(tviews)}v_cal30m_{args.tag}" + ("" if ss == 1 else f"_ss{ss}") + ".pt")
        bank.save(out_path)
        files.append({"file": out_path.name, "views": len(tviews), "spatial_supersample": ss, "presets": len(presets), "pupil_nodes": int(used.sum()), "kernel_size": int(K.shape[-1]), "sha256": sha256_of(out_path)})
        print(f"saved {out_path}: presets={len(presets)} views={len(tviews)} pupil_nodes={int(used.sum())} k={K.shape[-1]} sha256={files[-1]['sha256'][:16]}", flush=True)
    keys = sorted({k for _, q in presets for k in JITTER_HALF_RANGE if k in q})
    spec = {"fit_json": fit_paths, "fit_json_sha256": [sha256_of(pathlib.Path(fp)) for fp in fit_paths], "files": files, "presets": [{"name": n, "params": q} for n, q in presets],
            "jitter_half_range": JITTER_HALF_RANGE, "jitter_scale": float(args.jitter_scale), "seed": int(args.seed), "n_rays": int(args.n_rays),
            "actual_param_range_over_presets": {k: [float(min(q[k] for _, q in presets)), float(max(q[k] for _, q in presets))] for k in keys},
            "script_sha256": sha256_of(pathlib.Path(__file__)), "bank_module_sha256": sha256_of(pathlib.Path(args.bank_module))}
    (out_dir / f"bank_cal30m_{args.tag}_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------
# Describe a fitted operator: per-view composition and first moments of the joint spatial-pupil kernel
# ----------------------------------------------------------------------------------------------------
RAY_CLASS_NAMES = ("lens_centre_cell", "lens_neighbour_cell", "outside_lens_aperture", "wide_blur_component")


def run_describe(args: argparse.Namespace) -> None:
    """Per-view composition and first moments of the operator of a fit, averaged over the four axis directions
    (+u, -u, +v, -v; signs folded so that the view direction is positive)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = json.loads(pathlib.Path(args.fit_json).read_text(encoding="utf-8"))
    P = fit_params(fit)
    meta, masters, geom = load_cache(pathlib.Path(args.cache_dir))
    crn = core.GPUCommonRandomRays(int(args.n_rays), geom.pix_um, torch.device("cpu"), seed=42)
    tr = trace_rays_ext(crn, P)
    s_px, b = tr["s_px"].numpy().astype(np.float64), (-tr["dx0"].numpy()).astype(np.float64)
    pv, w, cls = tr["p_view"].numpy().astype(np.float64), tr["w"].numpy().astype(np.float64), tr["ray_class"].numpy()

    def bsp(t: np.ndarray) -> np.ndarray:
        return core._bspline2_torch(torch.from_numpy(t)).numpy()

    rows = []
    hists = {}
    for u in range(0, 7):
        acc = {"tot": 0.0, "p": 0.0, "b": 0.0, **{f"f{c}": 0.0 for c in range(4)}, **{f"p{c}": 0.0 for c in range(4)}, **{f"b{c}": 0.0 for c in range(4)}, "nl_f": 0.0, "nl_p": 0.0}
        for ax, sgn in (((0, 1.0),) if u == 0 else ((0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0))):
            kv = bsp(s_px[:, ax] - sgn * u) * bsp(s_px[:, 1 - ax]) * w
            p_par, b_par = sgn * pv[:, ax], sgn * b[:, ax]
            acc["tot"] += kv.sum()
            acc["p"] += (kv * p_par).sum()
            acc["b"] += (kv * b_par).sum()
            for c in range(4):
                m = cls == c
                acc[f"f{c}"] += kv[m].sum()
                acc[f"p{c}"] += (kv[m] * p_par[m]).sum()
                acc[f"b{c}"] += (kv[m] * b_par[m]).sum()
            nl = cls != 0
            acc["nl_f"] += kv[nl].sum()
            acc["nl_p"] += (kv[nl] * p_par[nl]).sum()
            if u in (0, 2, 4) and ax == 0 and sgn > 0:
                hists[u] = np.histogram2d(pv[:, 0], b[:, 0], bins=[np.linspace(-9, 9, 73), np.linspace(-1.75, 1.75, 57)], weights=kv)[0] / kv.sum()
        row = {"u": u, "flux": float(acc["tot"] / (1 if u == 0 else 4))}
        for c, cn in enumerate(RAY_CLASS_NAMES):
            row[f"{cn}_flux_frac"] = round(float(acc[f"f{c}"] / acc["tot"]), 4)
            row[f"{cn}_mean_p_u"] = round(float(acc[f"p{c}"] / max(acc[f"f{c}"], 1e-12)), 4)
            row[f"{cn}_mean_b_u"] = round(float(acc[f"b{c}"] / max(acc[f"f{c}"], 1e-12)), 4)
        row["all_mean_p_u"] = round(float(acc["p"] / acc["tot"]), 4)
        row["all_mean_b_u"] = round(float(acc["b"] / acc["tot"]), 4)
        row["all_mean_p_over_u"] = round(row["all_mean_p_u"] / u, 4) if u else None
        row["not_lens_centre_flux_frac"] = round(float(acc["nl_f"] / acc["tot"]), 4)
        row["not_lens_centre_mean_p_u"] = round(float(acc["nl_p"] / max(acc["nl_f"], 1e-12)), 4)
        rows.append(row)
    f0 = rows[0]["flux"]
    for r in rows:
        r["white_rel"] = round(r.pop("flux") / f0, 4)
    out = {"fit_json": str(args.fit_json), "params": P, "n_rays": int(args.n_rays), "r_img_px": tr["r_img_px"], "p_norm_scale": tr["p_norm_scale"], "pupil_radius_in_view_steps": tr["r_img_px"] * tr["p_norm_scale"],
           "note": "p in view steps (lens light of the centre cell has mean p = 1 one step off axis); b in lenslets; a scene feature at disparity D appears at b - p*D; values are averages over the four axis directions",
           "views_along_axis": rows}
    out_dir = pathlib.Path(args.out_dir)
    (out_dir / f"describe_{args.tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for a, u in zip(ax, (0, 2, 4)):
        a.imshow(np.sqrt(hists[u]).T, origin="lower", extent=[-9, 9, -1.75, 1.75], aspect="auto", cmap="magma")
        a.plot([u], [0], "c+", ms=10)
        a.set_title(f"view u = {u}", fontsize=9)
        a.set_xlabel("pupil coordinate p (view steps)", fontsize=8)
        a.tick_params(labelsize=7)
    ax[0].set_ylabel("spatial offset b (lenslets)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"describe_{args.tag}.png", dpi=120)
    for r in rows:
        print({k: r[k] for k in ("u", "white_rel", "lens_centre_cell_flux_frac", "lens_centre_cell_mean_p_u", "not_lens_centre_flux_frac", "not_lens_centre_mean_p_u", "all_mean_p_over_u")}, flush=True)


def reference_gauge(P: dict, pix_um: float, device: torch.device, n_chunks: int = 10, chunk: int = 9_600_000, seed0: int = 1000) -> dict:
    """Pupil-coordinate scale of trace_rays_ext from n_chunks independent ray sets.

    The scale is a Monte Carlo estimate (mean p of centre-cell lens light in the four views one step off
    axis). With the 6e5 rays of a fit it scatters by a few percent between seeds; every disparity fitted with
    that ray set carries the inverse of the factor. Returns the mean over the chunks and its standard error."""
    if bool(P.get("pure_shift", 0)):
        return {"p_norm_scale": 1.0, "p_norm_scale_rel_se": 0.0, "n_rays_total": 0, "chunk_values": []}
    vals = []
    for i in range(int(n_chunks)):
        crn = core.GPUCommonRandomRays(int(chunk), pix_um, device, seed=int(seed0) + i)
        vals.append(1.0 / trace_rays_ext(crn, P)["p_norm_scale"])
        del crn
        if device.type == "cuda":
            torch.cuda.empty_cache()
    v = np.array(vals, dtype=np.float64)
    m = float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
    return {"p_norm_scale": 1.0 / m, "p_norm_scale_rel_se": se / m, "n_rays_total": int(n_chunks) * int(chunk), "chunk_values": [round(1.0 / x, 5) for x in vals]}


def run_gauge(args: argparse.Namespace) -> None:
    """Reference pupil-coordinate scale of each fit and the scale in the ray sets used by fit, validate,
    bank-eval, describe and export-bank. D_scale_to_reference[ray set] = scale(ray set) / scale(reference):
    multiply a disparity (or kf_e3, kf2, c_sa, A, C) obtained with that ray set by it to express it in the
    reference scale."""
    torch.set_num_threads(int(args.threads))
    dev = torch.device(args.device)
    meta, masters, geom = load_cache(pathlib.Path(args.cache_dir))
    ray_sets = {}
    for item in args.ray_sets.split(","):
        name, n, seed = item.split(":")
        ray_sets[name] = (int(n), int(seed))
    out = {"reference_n_chunks": int(args.n_chunks), "reference_chunk_rays": int(args.chunk), "ray_sets": {k: {"n_rays": v[0], "seed": v[1]} for k, v in ray_sets.items()}, "fits": {}}
    crns = {}
    for item in args.fit_jsons.split(","):
        name, path = item.split("=")
        fit = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        P = fit["params"]
        ref = reference_gauge(P, geom.pix_um, dev, int(args.n_chunks), int(args.chunk))
        row = {"fit_json": path, "reference": ref, "p_norm_scale_by_ray_set": {}, "D_scale_to_reference": {}}
        for rs, (n, seed) in ray_sets.items():
            n_eff = int(fit.get("n_rays", n)) if rs == "fit" else n
            if bool(P.get("pure_shift", 0)):
                s = 1.0
            else:
                key = (n_eff, seed)
                if key not in crns:
                    crns = {key: core.GPUCommonRandomRays(n_eff, geom.pix_um, dev, seed=seed)}
                s = float(trace_rays_ext(crns[key], P)["p_norm_scale"])
            row["p_norm_scale_by_ray_set"][rs] = round(s, 5)
            row["D_scale_to_reference"][rs] = round(s / ref["p_norm_scale"], 5)
        k = row["D_scale_to_reference"]["fit"]
        row["fit_values_in_reference_scale"] = {"kf_e3": round(float(P["kf_e3"]) * k, 4), "kf2": round(float(P["kf2"]) * k, 5), "c_sa": round(float(P.get("c_sa", 0.0)) * k, 5)}
        out["fits"][name] = row
        print(name, "reference", round(ref["p_norm_scale"], 5), "rel se", round(ref["p_norm_scale_rel_se"], 5), row["D_scale_to_reference"], flush=True)
    out_dir = pathlib.Path(args.out_dir)
    (out_dir / "gauge_reference.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ga = sub.add_parser("gauge")
    ga.add_argument("--cache-dir", required=True)
    ga.add_argument("--fit-jsons", required=True, help="name=path,name=path")
    ga.add_argument("--out-dir", required=True)
    ga.add_argument("--ray-sets", default="fit:600000:42,validate:1000000:42,bank_eval:1500000:42,describe:8000000:42,export:12000000:42", help="name:n_rays:seed; for the name 'fit' the ray count is read from each fit JSON")
    ga.add_argument("--n-chunks", type=int, default=10)
    ga.add_argument("--chunk", type=int, default=9_600_000)
    ga.add_argument("--threads", type=int, default=6)
    ga.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    de = sub.add_parser("describe")
    de.add_argument("--cache-dir", required=True)
    de.add_argument("--fit-json", required=True)
    de.add_argument("--out-dir", required=True)
    de.add_argument("--tag", required=True)
    de.add_argument("--n-rays", type=int, default=8_000_000)
    ex = sub.add_parser("export-bank")
    ex.add_argument("--cache-dir", required=True)
    ex.add_argument("--fit-json", required=True)
    ex.add_argument("--bank-module", required=True)
    ex.add_argument("--layout-from", required=True, help="comma separated existing bank files whose view layout (order included) is reused")
    ex.add_argument("--out-dir", required=True)
    ex.add_argument("--tag", required=True)
    ex.add_argument("--n-jitter", type=int, default=5, help="jittered presets per fit JSON")
    ex.add_argument("--jitter-scale", type=float, default=1.0)
    ex.add_argument("--gain-jitter-std", type=float, default=0.02)
    ex.add_argument("--k-spatial", type=int, default=7)
    ex.add_argument("--n-rays", type=int, default=12_000_000)
    ex.add_argument("--supersample", default="1,2")
    ex.add_argument("--seed", type=int, default=20261129)
    ex.add_argument("--threads", type=int, default=6)
    ex.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    va = sub.add_parser("validate")
    va.add_argument("--cache-dir", required=True)
    va.add_argument("--calib-json", required=True)
    va.add_argument("--out-dir", required=True)
    va.add_argument("--fit-jsons", required=True, help="name=path,name=path")
    va.add_argument("--datasets", default="focus_32344,focus_32220,focus_32560")
    va.add_argument("--tag", required=True)
    va.add_argument("--saturation", default="strict", choices=["strict", "loose"])
    va.add_argument("--max-disc-sat", type=float, default=0.02, help="percent; used only with --saturation loose")
    va.add_argument("--outer-field-max", type=float, default=0.01)
    va.add_argument("--z-min", type=float, default=15.0)
    va.add_argument("--min-count", type=int, default=30)
    va.add_argument("--n-rays", type=int, default=1_000_000)
    va.add_argument("--threads", type=int, default=6)
    va.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    be = sub.add_parser("bank-eval")
    be.add_argument("--cache-dir", required=True)
    be.add_argument("--calib-json", required=True)
    be.add_argument("--out-dir", required=True)
    be.add_argument("--fit-json", required=True)
    be.add_argument("--bank-file", required=True)
    be.add_argument("--bank-module", required=True)
    be.add_argument("--tag", required=True)
    be.add_argument("--presets", default="0")
    be.add_argument("--station-stride", type=int, default=2)
    be.add_argument("--station-offset", type=int, default=1, help="1 with stride 2 = the odd focus steps held out by --split even_odd")
    be.add_argument("--k-spatial", type=int, default=7)
    be.add_argument("--supersample", default="2,4")
    be.add_argument("--n-rays", type=int, default=1_500_000)
    be.add_argument("--threads", type=int, default=8)
    be.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    f = sub.add_parser("fit")
    f.add_argument("--cache-dir", required=True)
    f.add_argument("--calib-json", required=True)
    f.add_argument("--out-dir", required=True)
    f.add_argument("--tag", required=True)
    f.add_argument("--model", default="P1", choices=sorted(MODEL_FREE))
    f.add_argument("--split", default="even_odd", choices=["even_odd", "all"])
    f.add_argument("--n-rays", type=int, default=600_000)
    f.add_argument("--threads", type=int, default=12)
    f.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    f.add_argument("--outer", type=int, default=3)
    f.add_argument("--max-nfev", type=int, default=12)
    f.add_argument("--diff-step", type=float, default=0.01)
    f.add_argument("--init-json", default="")
    f.add_argument("--white-weight", type=float, default=0.0, help="weight of the white-field flux-per-view constraint (0 = report only)")
    f.add_argument("--white-max-ring", type=float, default=3.5)
    f.add_argument("--white-rays", type=int, default=6_000_000, help="size of the separate ray set used for the white-field flux per view")
    f.add_argument("--profile-anchor-px", type=float, default=-S_BAND_PX, help="target-profile knots further inside than this are tied to the knot at this distance (edge of the fitted band)")
    f.add_argument("--synthetic-from", default="", help="fit JSON whose operator and target profile generate simulated pixels in place of the measured ones")
    f.add_argument("--synthetic-seed", type=int, default=7)
    f.add_argument("--set", default="", help="comma separated name=value overrides of fixed parameters")
    d = sub.add_parser("diagnose")
    d.add_argument("--cache-dir", required=True)
    d.add_argument("--calib-json", required=True)
    d.add_argument("--out-dir", required=True)
    d.add_argument("--tag", default="scan30m")
    d.add_argument("--n-rays", type=int, default=1_000_000)
    d.add_argument("--threads", type=int, default=12)
    d.add_argument("--regions", default="circ,cross")
    d.add_argument("--stations", default="")
    d.add_argument("--candidates", default="")
    args = ap.parse_args()
    if args.cmd == "diagnose":
        run_diagnose(args)
    elif args.cmd == "fit":
        run_fit(args)
    elif args.cmd == "bank-eval":
        run_bank_eval(args)
    elif args.cmd == "validate":
        run_validate(args)
    elif args.cmd == "export-bank":
        run_export(args)
    elif args.cmd == "describe":
        run_describe(args)
    elif args.cmd == "gauge":
        run_gauge(args)


if __name__ == "__main__":
    main()
