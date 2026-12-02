"""Targeted supplement for 2026-11-29 RAW vs 2D MLE evaluation (runs entirely on P16Gen2 GPU).

Computes four surgical additions without altering the frozen 30.60 m calibration or main checkpoints:
  1. `fulltarget_fhb` (circle + crosshair + per-station free h_border) for RAW (r5, r6, all) and R2D (r5),
     plus 5x1f single-frame burst stats for `RAW_P1_gap_sa_pg_fhb`, `RAW_P1_fulltarget_all`,
     `RAW_P1_fulltarget_fhb_r5/r6/all`, and `R2D_P1_fulltarget_fhb_r5`.
  2. Single-frame pose-jitter control: `RAW_P1_fulltarget_r6` and `RAW_P1_fulltarget_all` on 32220 5x1f
     with center-view pose frozen from the 5-frame mean (isolates pure optical shot/read noise vs 1-frame pose jitter).
  3. Near-range `OS=2` vs `OS=4` consistency check on `32344 pos_002` (15.7 m) and `pos_015` (34.4 m).
  4. Unamortized single-station GPU latency benchmark on `32220 pos_018` (`R2D r5`, `RAW r5/r6/all`, `RAW fulltarget_r6`).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR.parents[1] / "scripts" / "tools"
for _p in (str(SCRIPT_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import eval_100m_forward_mle as ev1d
import eval_100m_raw_vs_2d_mle as ev2d
import raw_domain_mle_core as core


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ev100-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--vram-fraction", type=float, default=0.55)
    ap.add_argument("--chunk-ch", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device=0)

    work_dir = pathlib.Path(args.work_dir)
    cache_dir = pathlib.Path(args.cache_dir)
    ev100_dir = pathlib.Path(args.ev100_dir)

    cal30 = json.loads((work_dir / "calibration_30m_raw_and_2d.json").read_text(encoding="utf-8"))
    meta = json.loads((cache_dir / "raw_roi_meta.json").read_text(encoding="utf-8"))
    masters = np.load(cache_dir / meta["masters_file"])
    geom = core.LatticeGeometry(masters["mla_centers_ideal"])
    bl_offset = float(meta["dark_bl_offset_adu"])
    gain_single = float(cal30["noise_model"]["gain_single_adu_per_e"])
    alpha_border = float(cal30["target_border_30m"]["alpha_border_w_over_rin"])
    cross_ratios = (
        float(cal30["target_crosshair_30m"]["half_w_ratio"]),
        float(cal30["target_crosshair_30m"]["half_len_ratio"]),
    )
    st_meta_map = {(s["dataset"], s["pos"]): s for s in meta["stations"]}

    d344_full = json.loads((ev100_dir / "full_eval_4f_20261127.json").read_text(encoding="utf-8"))
    d344_aa = json.loads((ev100_dir / "aa_ablation_4f_20261127.json").read_text(encoding="utf-8"))
    d322_eval = json.loads((ev100_dir / "focus_32220_eval.json").read_text(encoding="utf-8"))
    d356_eval = json.loads((ev100_dir / "focus_32560_eval.json").read_text(encoding="utf-8"))

    pos_344_full45 = [r["pos"] for r in d344_full["records"] if r["is_clean"]]
    pos_344_sat27 = [ar["pos"] for ar in d344_aa if ar["z"] >= 89.5]
    pos_344_needed = sorted(set(pos_344_full45) | set(pos_344_sat27))
    pos_322_vis = [r["pos"] for r in d322_eval["records"] if r["pos"] not in ev1d.EXCL_32220 and r["est"].get("aa0_81") is not None]
    pos_322_auto = [r["pos"] for r in d322_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_322_needed = sorted(set(pos_322_vis) | set(pos_322_auto))
    pos_356_vis = [r["pos"] for r in d356_eval["records"] if r["pos"] not in ev1d.EXCL_32560 and r["est"].get("aa0_81") is not None]
    pos_356_auto = [r["pos"] for r in d356_eval["records"] if not r["auto_flags"] and r["est"].get("aa0_81") is not None]
    pos_356_needed = sorted(set(pos_356_vis) | set(pos_356_auto))

    all_station_list = (
        [("focus_32344", p) for p in pos_344_needed]
        + [("focus_32220", p) for p in pos_322_needed]
        + [("focus_32560", p) for p in pos_356_needed]
    )

    print(f"[supp] Preparing {len(all_station_list)} main stations + 145 single frames on {torch.cuda.get_device_name(0)}...", flush=True)
    prepared_main = {}
    station_hdr = {"focus_32344": {}, "focus_32220": {}, "focus_32560": {}}
    for ds_name, pos in all_station_list:
        st_m = st_meta_map[(ds_name, pos)]
        npz = np.load(cache_dir / st_m["rel_file"])
        if "raw_frames" in npz:
            frames = npz["raw_frames"]
            raw_img = frames.mean(axis=0, dtype=np.float32)
            sat_m = (frames >= 4095).any(axis=0)
            nf = int(frames.shape[0])
        else:
            rf = npz["raw_frame"]
            raw_img = rf.astype(np.float32)
            sat_m = rf >= 4095
            nf = 1
        st_d = ev2d._prepare_station_data(st_m, raw_img, sat_m, nf, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=True)
        prepared_main[(ds_name, pos)] = st_d
        station_hdr[ds_name][pos] = {"pos": pos, "z": st_d["z"], "u": st_d["u"], "v": st_d["v"]}

    prepared_pf = {}
    prepared_pf_fixedpose = {}
    for ds_name, plist in [("focus_32220", pos_322_vis), ("focus_32560", pos_356_vis)]:
        for pos in plist:
            st_m = st_meta_map[(ds_name, pos)]
            frames = np.load(cache_dir / st_m["rel_file"])["raw_frames"]
            ref_main = prepared_main[(ds_name, pos)]
            for fk in range(5):
                fr_k = frames[fk]
                sdk = ev2d._prepare_station_data(st_m, fr_k.astype(np.float32), fr_k >= 4095, 1, masters, geom, bl_offset, gain_single, cross_ratios, need_remap2d=True)
                prepared_pf[(ds_name, pos, fk)] = sdk
                if ds_name == "focus_32220":
                    sdk_fp = dict(sdk)
                    sdk_fp["contour_fourier"] = ref_main["contour_fourier"]
                    sdk_fp["cross_pose"] = ref_main["cross_pose"]
                    prepared_pf_fixedpose[(ds_name, pos, fk)] = sdk_fp

    crn_hi = core.GPUCommonRandomRays(4_000_000, geom.pix_um, dev, seed=1234)
    kr2 = int(round(core.K_HALF_VPX * 2))

    def _build_banks(mname: str):
        minfo = cal30["models"][mname]
        pr = core.OpticalParams(**minfo["params"])
        psf_mode = "raw" if minfo["domain"] == "raw" else "remap2d"
        tr_hi = core.trace_rays_gpu(crn_hi, pr)
        k4 = torch.stack([core.build_2d_psf_grid_gpu(tr_hi, float(Dv), mode=psf_mode, k_rad=core.K_RAD, os_factor=4).reshape(-1, 2*core.K_RAD+1, 2*core.K_RAD+1).to(torch.float16).cpu() for Dv in ev2d.D_DENSE_GRID], dim=0)
        k2 = torch.stack([core.build_2d_psf_grid_gpu(tr_hi, float(Dv), mode=psf_mode, k_rad=kr2, os_factor=2).reshape(-1, 2*kr2+1, 2*kr2+1).to(torch.float16).cpu() for Dv in ev2d.D_DENSE_GRID], dim=0)
        del tr_hi
        torch.cuda.empty_cache()
        return minfo, k4, k2

    supp_main = {"focus_32344": {}, "focus_32220": {}, "focus_32560": {}}
    for ds_name, pos in all_station_list:
        supp_main[ds_name][pos] = {}
    supp_pf = {"focus_32220": {}, "focus_32560": {}}
    supp_pf_fixedpose = {"focus_32220": {}}

    # 1. R2D_P1_fulltarget_fhb_r5
    t1 = time.time()
    minfo_2d, K4_2d, K2_2d = _build_banks("R2D_P1_gap_sa")
    sp_r2d = [{"key": "R2D_P1_fulltarget_fhb_r5", "model": "R2D_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": 5.05, "free_hb": True, "wall_mode": "cwall_frozen", "tau_wall": 0.02}]
    for ds_name, pos in all_station_list:
        supp_main[ds_name][pos].update(ev2d.invert_station_model_region(prepared_main[(ds_name, pos)], minfo_2d, K4_2d, K2_2d, sp_r2d, alpha_border, dev, chunk_ch=args.chunk_ch))
    for ds_name, plist in [("focus_32220", pos_322_vis), ("focus_32560", pos_356_vis)]:
        supp_pf[ds_name]["R2D_P1_fulltarget_fhb_r5"] = {p: [None]*5 for p in plist}
    for (ds_name, pos, fk), sdk in prepared_pf.items():
        o = ev2d.invert_station_model_region(sdk, minfo_2d, K4_2d, None, sp_r2d, alpha_border, dev, chunk_ch=args.chunk_ch)
        supp_pf[ds_name]["R2D_P1_fulltarget_fhb_r5"][pos][fk] = o["R2D_P1_fulltarget_fhb_r5"]["D_hat"]
    # Latency bench for R2D on 32220 pos_018
    st18 = prepared_main[("focus_32220", "pos_018")]
    sp_lat_2d = [{"key": "R2D_circ_r5", "model": "R2D_P1_gap_sa", "region": "circ", "loss_mode": "pg_nll", "max_r": 5.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02}]
    torch.cuda.synchronize(); _ = ev2d.invert_station_model_region(st18, minfo_2d, K4_2d, K2_2d, sp_lat_2d, alpha_border, dev, chunk_ch=args.chunk_ch)
    torch.cuda.synchronize(); tl0 = time.time()
    for _ in range(3):
        o_l2 = ev2d.invert_station_model_region(st18, minfo_2d, K4_2d, K2_2d, sp_lat_2d, alpha_border, dev, chunk_ch=args.chunk_ch)
    torch.cuda.synchronize(); lat_r2d_ms = (time.time() - tl0) * 1000.0 / 3.0
    del K4_2d, K2_2d
    torch.cuda.empty_cache()
    print(f"[supp] R2D_P1_fulltarget_fhb_r5 done in {time.time()-t1:.1f}s (pos_018 lat={lat_r2d_ms:.1f}ms)", flush=True)

    # 2. RAW_P1_gap_sa: fulltarget_fhb (r5, r6, all) + 5x1f + fixedpose + OS=2 vs OS=4 + latency
    t2 = time.time()
    minfo_raw, K4_raw, K2_raw = _build_banks("RAW_P1_gap_sa")
    sp_raw_full_fhb = [
        {"key": "RAW_P1_fulltarget_fhb_r5",  "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": 5.05, "free_hb": True, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
        {"key": "RAW_P1_fulltarget_fhb_r6",  "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": 6.05, "free_hb": True, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
        {"key": "RAW_P1_fulltarget_fhb_all", "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": None, "free_hb": True, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    ]
    for ds_name, pos in all_station_list:
        supp_main[ds_name][pos].update(ev2d.invert_station_model_region(prepared_main[(ds_name, pos)], minfo_raw, K4_raw, K2_raw, sp_raw_full_fhb, alpha_border, dev, chunk_ch=args.chunk_ch))

    sp_raw_pf_full = sp_raw_full_fhb + [
        {"key": "RAW_P1_fulltarget_all", "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": None, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    ]
    sp_raw_pf_circ = [
        {"key": "RAW_P1_gap_sa_pg_fhb", "model": "RAW_P1_gap_sa", "region": "circ", "loss_mode": "pg_nll", "max_r": 5.05, "free_hb": True, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    ]
    for ds_name, plist in [("focus_32220", pos_322_vis), ("focus_32560", pos_356_vis)]:
        for sp in sp_raw_pf_full + sp_raw_pf_circ:
            supp_pf[ds_name][sp["key"]] = {p: [None]*5 for p in plist}
    for (ds_name, pos, fk), sdk in prepared_pf.items():
        of = ev2d.invert_station_model_region(sdk, minfo_raw, K4_raw, None, sp_raw_pf_full, alpha_border, dev, chunk_ch=args.chunk_ch)
        oc = ev2d.invert_station_model_region(sdk, minfo_raw, K4_raw, None, sp_raw_pf_circ, alpha_border, dev, chunk_ch=args.chunk_ch)
        for k, v in {**of, **oc}.items():
            supp_pf[ds_name][k][pos][fk] = v["D_hat"]

    # Fixed-pose 5x1f control on 32220_vis
    sp_fp = [
        {"key": "RAW_P1_fulltarget_r6_fixedpose",  "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": 6.05, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
        {"key": "RAW_P1_fulltarget_all_fixedpose", "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": None, "free_hb": False, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
        {"key": "RAW_P1_fulltarget_fhb_all_fixedpose", "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": None, "free_hb": True, "wall_mode": "cwall_frozen", "tau_wall": 0.02},
    ]
    for sp in sp_fp:
        supp_pf_fixedpose["focus_32220"][sp["key"]] = {p: [None]*5 for p in pos_322_vis}
    for (ds_name, pos, fk), sdk_fp in prepared_pf_fixedpose.items():
        ofp = ev2d.invert_station_model_region(sdk_fp, minfo_raw, K4_raw, None, sp_fp, alpha_border, dev, chunk_ch=args.chunk_ch)
        for k, v in ofp.items():
            supp_pf_fixedpose[ds_name][k][pos][fk] = v["D_hat"]
    print(f"[supp] RAW fulltarget_fhb + 5x1f + fixedpose done in {time.time()-t2:.1f}s", flush=True)

    # 3. Near-range OS=2 vs OS=4 check on 32344 pos_002 (15.7 m) and pos_015 (34.4 m)
    os_check = {}
    for pos_c in ("pos_002", "pos_015"):
        if ("focus_32344", pos_c) not in prepared_main:
            continue
        base_st = prepared_main[("focus_32344", pos_c)]
        sp_c = [
            {"key": "RAW_P1_gap_sa_pg_r5", "model": "RAW_P1_gap_sa", "region": "circ", "loss_mode": "pg_nll", "max_r": 5.05, "free_hb": False, "wall_mode": "none"},
        ]
        sp_f = [
            {"key": "RAW_P1_fulltarget_r5", "model": "RAW_P1_gap_sa", "region": "full", "loss_mode": "pg_nll", "max_r": 5.05, "free_hb": False, "wall_mode": "none"},
        ]
        res_pair = {"z": base_st["z"], "h_ml": base_st["h_ml"], "w_ml": base_st["w_ml"]}
        for os_test in (2, 4):
            st_t = dict(base_st)
            st_t["os_use"] = os_test
            st_t["k_rad_use"] = int(round(core.K_HALF_VPX * os_test))
            ks = 2 * st_t["k_rad_use"] + 1
            st_t["pad_h"] = core.next_fast_fft_size(st_t["h_ml"] * os_test + ks)
            st_t["pad_w"] = core.next_fast_fft_size(st_t["w_ml"] * os_test + ks)
            oc = ev2d.invert_station_model_region(st_t, minfo_raw, K4_raw, K2_raw, sp_c, alpha_border, dev, chunk_ch=24, max_kfft_elems=10_000_000)
            of = ev2d.invert_station_model_region(st_t, minfo_raw, K4_raw, K2_raw, sp_f, alpha_border, dev, chunk_ch=24, max_kfft_elems=10_000_000)
            res_pair[f"os{os_test}_circ_D"] = oc["RAW_P1_gap_sa_pg_r5"]["D_hat"]
            res_pair[f"os{os_test}_full_D"] = of["RAW_P1_fulltarget_r5"]["D_hat"]
        res_pair["diff_circ_os4_minus_os2"] = round(res_pair["os4_circ_D"] - res_pair["os2_circ_D"], 6)
        res_pair["diff_full_os4_minus_os2"] = round(res_pair["os4_full_D"] - res_pair["os2_full_D"], 6)
        os_check[pos_c] = res_pair
        print(f"[supp] OS=2 vs OS=4 {pos_c} (Z={base_st['z']:.2f}m): circ diff={res_pair['diff_circ_os4_minus_os2']:+.6f}, full diff={res_pair['diff_full_os4_minus_os2']:+.6f}", flush=True)

    # 4. Unamortized single-station GPU latency benchmark on 32220 pos_018
    lat_bench = {"gpu": torch.cuda.get_device_name(0), "station": "32220 pos_018", "R2D_circ_r5_ms": round(lat_r2d_ms, 1)}
    for lbl, reg, mr, fhb in [
        ("RAW_circ_r5_ms", "circ", 5.05, False),
        ("RAW_circ_r6_ms", "circ", 6.05, False),
        ("RAW_circ_all_ms", "circ", None, False),
        ("RAW_full_r5_ms", "full", 5.05, False),
        ("RAW_full_r6_ms", "full", 6.05, False),
        ("RAW_full_fhb_all_ms", "full", None, True),
    ]:
        sp_b = [{"key": lbl, "model": "RAW_P1_gap_sa", "region": reg, "loss_mode": "pg_nll", "max_r": mr, "free_hb": fhb, "wall_mode": "cwall_frozen", "tau_wall": 0.02}]
        torch.cuda.synchronize(); _ = ev2d.invert_station_model_region(st18, minfo_raw, K4_raw, K2_raw, sp_b, alpha_border, dev, chunk_ch=args.chunk_ch)
        torch.cuda.synchronize(); tb0 = time.time()
        for _ in range(3):
            ob = ev2d.invert_station_model_region(st18, minfo_raw, K4_raw, K2_raw, sp_b, alpha_border, dev, chunk_ch=args.chunk_ch)
        torch.cuda.synchronize()
        lat_bench[lbl] = {"ms": round((time.time() - tb0) * 1000.0 / 3.0, 1), "n_pix": ob[lbl]["n_pix"]}
    print(f"[supp] Latency benchmark: {lat_bench}", flush=True)

    out_payload = {
        "station_hdr": station_hdr,
        "supp_main": supp_main,
        "supp_pf": supp_pf,
        "supp_pf_fixedpose": supp_pf_fixedpose,
        "os2_vs_os4_check": os_check,
        "latency_benchmark": lat_bench,
        "elapsed_s": round(time.time() - t0, 1),
    }
    pathlib.Path(args.out_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[supp] DONE saved {args.out_json} in {out_payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
