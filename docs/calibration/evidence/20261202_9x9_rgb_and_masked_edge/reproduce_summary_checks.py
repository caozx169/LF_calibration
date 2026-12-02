"""Standalone verification and summary check script for:
  docs/calibration/evidence/20261202_9x9_rgb_and_masked_edge/

Default mode (no raw caches required):
  - Verifies SHA-256 checksums and byte sizes of all files in MANIFEST.json.
  - Prints the unified RGB photometry, masked-edge (Track A card-balanced & Track B 2^19 QMC),
    and cross-lens (10/10 frame) summary tables from the archived strict JSONs.

Optional `--recompute-from-cache` mode (requires local runs/ RGB lossless cache):
  - Independently recomputes RGB M3 corners & M4 +2 ratios from expA_rgb_white_lossless.npz,
    asserting agreement with rgb_white_photometry_and_fits.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

EV_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = EV_DIR.parents[3]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> int:
    manifest = json.loads((EV_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    errors = 0
    listed = set()
    for entry in manifest["files"]:
        rel = entry["file"]
        listed.add(rel)
        p = EV_DIR / rel
        if not p.is_file():
            print(f"[MISSING] {rel}")
            errors += 1
            continue
        sz = p.stat().st_size
        hs = sha256_file(p)
        if sz != entry["bytes"] or hs != entry["sha256"]:
            print(f"[MISMATCH] {rel}: size={sz} (exp {entry['bytes']}), sha256={hs[:12]} (exp {entry['sha256'][:12]})")
            errors += 1
    actual = {p.relative_to(EV_DIR).as_posix() for p in EV_DIR.rglob("*") if p.is_file() and p.name != "MANIFEST.json"}
    unlisted = sorted(actual - listed)
    for rel in unlisted:
        print(f"[UNLISTED] {rel}")
        errors += 1
    print(f"MANIFEST check: {len(manifest['files'])} listed, {errors} error(s)")
    return errors


def print_archived_summaries() -> None:
    rgb = json.loads((EV_DIR / "rgb_white_photometry_and_fits.json").read_text(encoding="utf-8"))
    edge = json.loads((EV_DIR / "masked_edge_blind_lsf_evaluation.json").read_text(encoding="utf-8"))
    tb_qmc = json.loads((EV_DIR / "track_b_astra_model_order_qmc.json").read_text(encoding="utf-8"))
    xlens = json.loads((EV_DIR / "cross_lens_asymmetry_and_axial_check.json").read_text(encoding="utf-8"))

    print("\n=== 1. RGB White-Field Summary (Shared Green M3 Grid, Bilinear) ===")
    for col in ("BLUE", "GREEN", "RED"):
        d = rgb["bilinear_shared_grid"][col]
        print(
            f"  {col:5s}: M3 crn/ctr={d['m3_crn_over_own_ctr'][0]*100:.3f}% (+/-{d['m3_crn_over_own_ctr'][1]*100:.3f}%) | "
            f"M4 +2/lit={d['m4_d2_over_lit'][0]*100:.2f}% (+/-{d['m4_d2_over_lit'][1]*100:.2f}%)"
        )

    print("\n=== 2. Frozen-Model Masked-Edge Summary ===")
    s040 = edge["matched_smoothing_sensitivity"]["sigma_0.40_vpx"]
    print(f"  Track A sigma=0.40 vpx polarity half-diff diagnostic: {s040['polarity_half_diff_rms_diagnostic']:.5f}")
    map_tb = {
        "S2A_2tail": "S2_chrome_2tail_A",
        "S2B_2tail": "S2_chrome_2tail_B",
        "S2d_2tail": "S2d_chrome_2tail_diffbound",
        "S3B_rim0p48": "S3_chrome_1tail_rim_B",
        "S4_moffat": "S4_chrome_moffat",
        "S3A_rim2p57": "S3_chrome_1tail_rim_A",
    }
    for mk, tbk in map_tb.items():
        m40 = s040["models"][mk]
        q = tb_qmc[tbk]
        print(
            f"  {mk:12s}: TrackA_s040={m40['card_balanced_mean_lsf_rmse']:.5f} ({m40['rel_diff_vs_best_pct']:+5.1f}%) "
            f"| TrackB_2p19 ESF={q['score_pp']:.3f} pp, LSF={q['lsf_rmse']:.5f}"
        )

    print("\n=== 3. Cross-Lens Recentered Symmetry (CFR24070002, Native Orientation) ===")
    for col, d in xlens["nikon_70_200_20261202_m3_ap18mm"].items():
        print(
            f"  Nikon M3 {col:5s} (15f): u+-1={d['u_pm1_over_ctr']} r40/32={d['d4_r40_over_r32']:.3f} "
            f"R/L@3={d['right_over_left_at_du3']:.3f} B/T@3={d['bottom_over_top_at_dv3']:.3f}"
        )
    for stop, d in xlens["macro_105mm_20261015_all10frames"].items():
        print(
            f"  105mm {stop:4s}   (10f, full z={d['mono8_raw_zero_frac']*100:.3f}%): u+-1={d['u_pm1_over_ctr']} "
            f"r40/32={d['d4_r40_over_r32']:.3f} R/L@3={d['right_over_left_at_du3']:.3f} B/T@3={d['bottom_over_top_at_dv3']:.3f}"
        )


def recompute_from_local_cache() -> int:
    import cv2
    import numpy as np

    npz_path = REPO_ROOT / "runs" / "20261202_expAB_9x9_analysis" / "cache" / "expA_rgb_white_lossless.npz"
    if not npz_path.is_file():
        print(f"[SKIP] Local cache not found: {npz_path}")
        return 0
    rgb_json = json.loads((EV_DIR / "rgb_white_photometry_and_fits.json").read_text(encoding="utf-8"))
    na = np.load(npz_path)
    lat = rgb_json["lattices_m3_per_color"]["GREEN"]
    gy, gx = np.mgrid[-50:50, -50:50].astype(np.float32)
    cy = (lat["cy_coef"][0] + lat["cy_coef"][1] * gy + lat["cy_coef"][2] * gx).ravel()
    cx = (lat["cx_coef"][0] + lat["cx_coef"][1] * gy + lat["cx_coef"][2] * gx).ravel()

    errs = 0
    print("\n=== Cache Recomputation Check (RGB M3 Corners & M4 +2) ===")
    for col in ("BLUE", "GREEN", "RED"):
        im_m3 = na[f"net_{col}_M3_ap18mm"].astype(np.float32)
        im_m4 = na[f"net_{col}_M4_half_L"].astype(np.float32)
        ctr = float(cv2.remap(im_m3, cx.reshape(1, -1), cy.reshape(1, -1), cv2.INTER_LINEAR).mean())
        crn = float(
            np.mean([
                cv2.remap(im_m3, (cx + du).reshape(1, -1), (cy + dv).reshape(1, -1), cv2.INTER_LINEAR).mean()
                for dv in (-4, 4) for du in (-4, 4)
            ])
        )
        m3_ratio = crn / ctr
        m4_lit = float(cv2.remap(im_m4, (cx - 2).reshape(1, -1), cy.reshape(1, -1), cv2.INTER_LINEAR).mean())
        m4_p2 = float(cv2.remap(im_m4, (cx + 2).reshape(1, -1), cy.reshape(1, -1), cv2.INTER_LINEAR).mean())
        m4_ratio = m4_p2 / m4_lit
        ref_m3 = rgb_json["bilinear_shared_grid"][col]["m3_crn_over_own_ctr"][0]
        ref_m4 = rgb_json["bilinear_shared_grid"][col]["m4_d2_over_lit"][0]
        dm3 = abs(m3_ratio - ref_m3)
        dm4 = abs(m4_ratio - ref_m4)
        print(f"  {col:5s}: M3 crn/ctr={m3_ratio*100:.4f}% (diff={dm3:.2e}) | M4 +2/lit={m4_ratio*100:.4f}% (diff={dm4:.2e})")
        if dm3 > 1e-5 or dm4 > 2e-5:
            errs += 1
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify archived 2026-12-02 9x9 evidence bundle.")
    ap.add_argument("--recompute-from-cache", action="store_true", help="Recompute RGB checks from local runs/ lossless cache.")
    args = ap.parse_args()

    errs = verify_manifest()
    print_archived_summaries()
    if args.recompute_from_cache:
        errs += recompute_from_local_cache()
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
