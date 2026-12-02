"""Test MLA overlap / N_img / s_lim confounders vs main-lens spherical aberration across 4 zooms."""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np

sys.path.insert(0, r"C:\Users\Admin\.gemini\antigravity\brain\869a27d5-d89f-4e77-b353-f61baad13df1\scratch")
from audit_73_and_t1 import MLA13OpticalParams, sample_mla13_rays, _bspline2

BASE = pathlib.Path(r"D:\BBNC\LF_calibration_v2\runs\20261127_focus_zoom_scan_30m")


def main() -> None:
    d200 = json.loads((BASE / "analysis_focus_scan_200mm.json").read_text(encoding="utf-8"))
    dz = json.loads((BASE / "analysis_zoom_scan.json").read_text(encoding="utf-8"))

    by_f = {}
    for r in d200["results"]:
        if r["folder"] in ("s27_core_f32720", "s28_anchor_2_f32465"):
            continue
        by_f.setdefault(int(r["rec"]["focus_pos"]), []).append(r)
    s200 = []
    for fp in sorted(by_f):
        c = by_f[fp]
        na = [x for x in c if "anchor_" not in x["rec"]["tag"] and "rep_" not in x["rec"]["tag"]]
        s200.append(na[0] if na else c[0])

    z_sets = {
        35150: s200,
        35938: [r for r in dz["results"] if int(r["rec"]["zoom_target"]) == 35938],
        36725: [r for r in dz["results"] if int(r["rec"]["zoom_target"]) == 36725 and "anc_" not in r["rec"]["tag"]],
        37906: [r for r in dz["results"] if int(r["rec"]["zoom_target"]) == 37906 and r["folder"] != "z25_z37906_f32810"],
    }

    print("=== REAL DATA: s_lim, ring s0_peak (all/H/V) & s0_cent across 4 zooms ===")
    for zs, rows in z_sets.items():
        rows = sorted(rows, key=lambda x: int(x["rec"]["focus_pos"]))
        fs = np.array([int(r["rec"]["focus_pos"]) for r in rows], dtype=float)
        da = np.array([r["est"]["aa0_81"] for r in rows], dtype=float)
        dc = np.array([r["est"]["D_esf_cent_r1_4"] for r in rows], dtype=float)
        m_neg = da <= 0.03
        sl_neg = float(np.polyfit(fs[m_neg], da[m_neg], 1)[0])
        sl_esf = float(np.polyfit(fs, dc, 1)[0])
        slim = rows[0]["s_lim_px"]
        print(f"\nz={zs} (n={len(rows)}, s_lim={slim}, sl_neg={sl_neg*1e3:.3f}e-3, sl_esf={sl_esf*1e3:.3f}e-3):")
        for key in ("D_peak_med", "D_peak_horiz", "D_peak_vert", "D_esf_cent_med"):
            out = []
            s1 = None
            for rb in range(1, 7):
                v = np.array([next(x[key] for x in r["ring_summary"] if x["ring_r"] == rb) for r in rows], dtype=float)
                s0 = float(np.interp(0.0, v[::-1], fs[::-1]))
                if rb == 1:
                    s1 = s0
                dd = (s0 - s1) * (-sl_neg)
                out.append(f"r{rb}:{s0:7.1f}({dd:+.3f})")
            print(f"  {key:15s}: " + "  ".join(out))

    print("\n=== T1 SIMULATION: Does varying N_img (pupil fill) or g flip du=1..6 zero-crossing sign? ===")
    s_grid = np.arange(-8.0, 8.001, 0.05)
    edges = np.arange(-8.025, 8.05, 0.05)
    tk = np.arange(-28, 29) * 0.05
    gk = np.exp(-0.5 * (tk / 0.35) ** 2)
    gk /= gk.sum()
    D_grid = np.linspace(-0.15, 0.15, 61)
    for g_um, N_img, blur in [
        (140.0, 3.1, 1.2),
        (140.0, 2.8, 1.2),
        (140.0, 2.5, 1.2),
        (125.0, 2.8, 1.0),
        (150.0, 2.7, 1.2),
    ]:
        rays = sample_mla13_rays(MLA13OpticalParams(g_um=g_um, N_img=N_img, t_gap=1.0, blur_px=blur), n_rays=1_500_000, seed=7)
        s_px, b, p, w = rays["s_px"], rays["b_view"], rays["p_view"], rays["w"]
        z_pks = []
        w_rels = []
        kv0 = _bspline2(s_px[:, 0]) * _bspline2(s_px[:, 1]) * w
        w0 = float(kv0.sum())
        for du in range(1, 7):
            kv = _bspline2(s_px[:, 0]) * _bspline2(s_px[:, 1] - du) * w
            w_rels.append(float(kv.sum()) / w0)
            sel = kv > 0
            wv, bv, pv = kv[sel], b[sel, 1], p[sel, 1]
            dp = []
            for D in D_grid:
                hist, _ = np.histogram(bv - D * pv, bins=edges, weights=wv)
                lsf = np.convolve(hist / max(hist.sum() * 0.05, 1e-12), gk, mode="same")
                kp = int(np.argmax(lsf))
                y0, y1, y2 = lsf[max(0, kp - 1)], lsf[kp], lsf[min(len(lsf) - 1, kp + 1)]
                den = y0 - 2 * y1 + y2
                dl = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)) if abs(den) > 1e-12 else 0.0
                dp.append(-(s_grid[kp] + dl * 0.05) / du)
            z_pks.append(float(np.interp(0.0, np.array(dp), D_grid)))
        dd_sim = [-(z - z_pks[0]) for z in z_pks]
        r_img = rays["r_img_px"]
        print(
            f"  g={g_um:5.1f} N={N_img:.1f} r_img={r_img:.2f}px | "
            f"wrel(r4,5,6)={w_rels[3]:.2f},{w_rels[4]:.2f},{w_rels[5]:.2f} | "
            f"equiv dD vs r1: " + " ".join(f"r{i+1}:{v:+.3f}" for i, v in enumerate(dd_sim))
        )


if __name__ == "__main__":
    main()
