"""E40 component probe: keep algebraic-circle estimator, change only halo.

Uses the production fit exactly for baseline and the same threshold/weighted
least squares after halo filtering for treatment. No grid or production writes.
This isolates filtering boundary from the full E40 arc/symmetry replacement.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_contracts import load_config, raw_asset_paths
from mla_local_refine_e40 import circle_old, read_image, render_integrated, selected_exposures, sample_grid
from algorithms.raw_calib.mla_calibration import fit_circle_algebraic

ROOT = REPO / "tmp/calibration/20261010_mla_refinement_e40/components"
SOURCES = ("20251222", "20260319", "20260524", "20260526", "20260526_2")
SHIFTS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


def stats(values):
    a = np.asarray(values, float)
    return dict(n=len(a), median=float(np.median(a)), rms=float(np.sqrt(np.mean(a ** 2))),
                p95=float(np.percentile(a, 95)), maximum=float(np.max(a))) if len(a) else dict(n=0)


def algebraic_gradient(gradient):
    maximum = gradient.max()
    if maximum < 1e-5:
        return np.full(2, np.nan), False
    mask = gradient > maximum * .2
    yy, xx = np.mgrid[:gradient.shape[0], :gradient.shape[1]]
    x, y, weight = xx[mask].astype(float), yy[mask].astype(float), gradient[mask].astype(float)
    if len(x) < 5:
        return np.full(2, np.nan), False
    design = np.c_[2 * x, 2 * y, np.ones(len(x))] * np.sqrt(weight)[:, None]
    target = (x * x + y * y) * np.sqrt(weight)
    fit = np.linalg.lstsq(design, target, rcond=None)[0]
    return fit[:2], bool(fit[2] + np.sum(fit[:2] ** 2) > 0)


def circle_halo_only(image, seed, shift=(0, 0), halo=10):
    integer = np.rint(seed).astype(int) + np.asarray(shift, int)
    x, y = integer
    h, w = image.shape
    if x - halo < 0 or y - halo < 0 or x + halo >= w or y + halo >= h:
        return np.full(2, np.nan), False
    patch = np.asarray(image[y-halo:y+halo+1, x-halo:x+halo+1], np.float32)
    if not np.isfinite(patch).all():
        return np.full(2, np.nan), False
    smooth = cv2.GaussianBlur(patch, (3, 3), .8)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    a, b = halo - 5, halo + 6
    gradient = np.sqrt(gx ** 2 + gy ** 2)[a:b, a:b]
    center, ok = algebraic_gradient(gradient)
    xy = integer - 5 + center
    return xy, bool(ok and np.isfinite(xy).all() and np.linalg.norm(xy-seed) < 2)


def fit_both(image, seeds, shift=(0, 0), qualify=False):
    xy = []; valid = []
    for seed in seeds:
        x, y = np.rint(seed).astype(int)
        patch = np.asarray(image[y-5:y+6, x-5:x+6])
        eligible = not qualify or (patch.shape == (11, 11) and np.isfinite(patch).all()
                                  and np.ptp(patch) > 2 and patch.max() > 10 and patch.max() < 250)
        estimates = [circle_old(image, seed, shift), circle_halo_only(image, seed, shift)]
        xy.append([r[0] for r in estimates]); valid.append([r[1] and eligible for r in estimates])
    return np.asarray(xy).transpose(1, 0, 2), np.asarray(valid).T


def main():
    cv2.setNumThreads(2)
    ROOT.mkdir(parents=True, exist_ok=True)
    synthetic = []
    for scenario in ("disk", "gradient", "cat_eye"):
        error = [[], []]; nominal = [[], []]; changes = [[], []]; valid_counts = np.zeros(2, int); common_count = 0
        for px, py in itertools.product(np.linspace(-.45, .45, 9), repeat=2):
            image, truth, _, _ = render_integrated((px, py), scenario)
            seed = truth + [.2, -.16]
            estimates = [fit_both(image, [seed], shift) for shift in SHIFTS]
            centers = np.stack([r[0][:, 0] for r in estimates], axis=1)
            valid = np.stack([r[1][:, 0] for r in estimates], axis=1)
            valid_counts += valid.sum(1)
            common = valid.all(0); common_count += int(common.sum())
            for method in range(2):
                error[method].extend(np.linalg.norm(centers[method, common]-truth, axis=1))
                if common[0]:
                    nominal[method].append(np.linalg.norm(centers[method, 0]-truth))
                    changes[method].extend(np.linalg.norm(centers[method, 1:][common[1:]]-centers[method, 0], axis=1))
        synthetic.append(dict(scenario=scenario, requested=405, valid_by_method=valid_counts.tolist(), common=common_count,
                              old_error=stats(error[0]), halo_only_error=stats(error[1]),
                              old_nominal=stats(nominal[0]), halo_only_nominal=stats(nominal[1]),
                              old_window_change=stats(changes[0]), halo_only_window_change=stats(changes[1])))
    print("synthetic finished", flush=True)
    white = []
    for dataset in SOURCES:
        assets = raw_asset_paths(load_config("configs.dataset_" + dataset))
        ideal = np.load(assets["mla_centers_ideal"])
        seeds, rc = sample_grid(ideal, nr=11, nc=15)
        slope = read_image(assets["slope_map"])
        estimates = [fit_both(slope, seeds, shift) for shift in SHIFTS]
        centers = np.stack([r[0] for r in estimates], axis=1)
        valid = np.stack([r[1] for r in estimates], axis=1)
        common = np.all(valid, axis=(0, 1))
        window = {name: stats(np.linalg.norm(centers[m, 1:][:, common]-centers[m, 0, common][None], axis=-1).reshape(-1))
                  for m, name in enumerate(("old", "halo_only"))}
        exposures = selected_exposures(dataset)
        ex = [fit_both(read_image(r["path"]), seeds, qualify=True) for r in exposures]
        ex_centers = np.stack([r[0] for r in ex], axis=1)
        ex_valid = np.stack([r[1] for r in ex], axis=1)
        shared = np.all(ex_valid, axis=(0, 1))
        pairs = []
        for i, j in itertools.combinations(range(len(exposures)), 2):
            pairs.append(dict(labels=[exposures[i]["label"], exposures[j]["label"]], common_points=int(shared.sum()),
                              old=stats(np.linalg.norm(ex_centers[0, i, shared]-ex_centers[0, j, shared], axis=-1)),
                              halo_only=stats(np.linalg.norm(ex_centers[1, i, shared]-ex_centers[1, j, shared], axis=-1))))
        row = dict(dataset=dataset, requested_cells=len(seeds), shifts=SHIFTS, common_window_cells=int(common.sum()),
                   window_valid_counts=valid.sum(2).tolist(), window_change=window,
                   exposures=exposures, common_all_exposure_cells=int(shared.sum()), exposure_valid_counts=ex_valid.sum(2).tolist(), exposure_pairs=pairs)
        white.append(row)
        print(dataset, "window", {k: round(v.get("p95", 0), 4) for k, v in window.items()}, flush=True)
    result = dict(protocol="only move Gaussian3x3(.8)+Sobel out of11x11 crop into21x21 halo; same11x11 edge mask/threshold0.2/weighted algebraic circle, same fixedideal seeds; no radial arcs, symmetry fallback or grid fit",
                  methods=["production_circle_proxy", "halo_only_same_algebraic_circle"], synthetic=synthetic, white=white,
                  production_assets_modified=False, scene_depth_not_evaluated=True,
                  boundary="image proxy component probe, not productionNCC/global lattice or ray-center certification; all method/exposure/window qualification failures retained")
    (ROOT / "halo_only_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    validate_components(synthetic)


def validate_components(synthetic):
    # Independent production-fit and full-image-filter anchors. These verify
    # the component comparison, not an assertion that the halo is beneficial.
    rng = np.random.default_rng(401)
    baseline_diff = 0.; full_image_diff = 0.
    for _ in range(30):
        image = rng.uniform(0, 255, (39, 39)).astype(np.float32)
        smooth = cv2.GaussianBlur(image, (3, 3), .8)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0); gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        gradient = np.sqrt(gx ** 2 + gy ** 2)
        fit, ok = algebraic_gradient(gradient[14:25, 14:25])
        expected = np.array([14, 14]) + fit
        actual, valid = circle_halo_only(image, [19, 19])
        if ok and valid:
            full_image_diff = max(full_image_diff, float(np.max(abs(actual-expected))))
        patch = image[14:25, 14:25]
        a, b, _, old_valid = fit_circle_algebraic(patch)
        small = cv2.GaussianBlur(patch, (3, 3), .8)
        sx = cv2.Sobel(small, cv2.CV_32F, 1, 0); sy = cv2.Sobel(small, cv2.CV_32F, 0, 1)
        got, got_valid = algebraic_gradient(np.sqrt(sx ** 2 + sy ** 2))
        if got_valid != old_valid:
            raise AssertionError("Algebraic-circle validity changed")
        if old_valid:
            baseline_diff = max(baseline_diff, float(np.max(abs(got-[a, b]))))
    old = json.loads((ROOT.parent / "local/v2/synthetic/synthetic_summary.json").read_text(encoding="utf-8"))["scenarios"]
    synthetic_baseline_difference = max(abs(r["old_nominal"]["rms"]-p["old_nominal_window_error"]["rms"]) for r, p in zip(synthetic, old))
    checks = dict(production_algebraic_fit_center_max_difference_px=baseline_diff,
                  halo_vs_full_image_filter_center_max_difference_px=full_image_diff,
                  old_synthetic_default_RMS_vs_E40_max_difference_px=synthetic_baseline_difference)
    # OpenCV float32 convolution can round differently for full-image versus
    # patch widths. A raw-pixel tolerance below one float32 ulp at this origin
    # is explicit; production-fit and archived-score replay stay exact.
    checks["halo_full_filter_tolerance_px"] = 1e-6
    checks["passed"] = baseline_diff == 0 and full_image_diff <= 1e-6 and synthetic_baseline_difference == 0
    (ROOT / "halo_only_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    if not checks["passed"]:
        raise AssertionError(checks)
    print("component anchors", checks, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        if "--anchors-only" in sys.argv:
            saved = json.loads((ROOT / "halo_only_summary.json").read_text(encoding="utf-8"))
            validate_components(saved["synthetic"])
        else:
            main()
