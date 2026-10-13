# -*- coding: utf-8 -*-
"""0526_2 sub-pixel corner-motion direction check, BATCHED (E18 work-3 stage B).

Semantically identical to ncc_checker_subpixel.py (1222): cubic order=3 sub-pixel
patches, H+/H0/H- hypotheses, eps = max P99 |ncc+ - ncc-| over no-motion null runs,
win/loss/tie with ties reported never counted as failures; synthetic known x-shifts
through the identical production warp path; real-field phase with the actual fitted
0526_2 fold fields.

Difference: the per-corner judges are batched into one map_coordinates call per
page-group (the original loops scipy per point at ~110 ms/judge and timed out).
Anchor: batched NCC values are verified equal to the original per-point judge on a
random subset before use.

Sign evidence comes ONLY from this check (known displacements + actual warp mapping
+ sub-pixel position measurement), never from downstream accuracy.

Output: ncc_checker_subpixel_0526_2.json next to this script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage
import tifffile as tif
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tmp" / "calibration" / "20261004_pointboard_independent"))
sys.path.insert(0, str(REPO / "scripts" / "calibration_validation"))
from ncc_checker_subpixel import Stack64, judge  # noqa: E402  (original, for the anchor)
from warp_stacks_0526_2 import build_shifts, warp_stack  # noqa: E402

R = 7
NULL_HYP = [0.1, 0.2, 0.4, 0.8, 1.5]
SYN_SHIFTS = [0.0, 0.1, -0.1, 0.2, -0.2, 0.4, -0.4, 0.8, 1.5]
PILOT = "00019"  # mid-depth pilot frame


def batch_patches(page64: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    """(N,2R+1,2R+1) patches at exact sub-pixel (xs, ys), cubic order=3, same
    sampling convention as ncc_checker_subpixel.sample_patch; invalid (border)
    entries get all-NaN patches."""
    h, w = page64.shape
    ok = (xs - R - 1 >= 0) & (ys - R - 1 >= 0) & (xs + R + 1 <= w - 1) & (ys + R + 1 <= h - 1)
    offs = np.arange(-R, R + 1)
    n = len(xs)
    gx = np.broadcast_to(xs[:, None, None] + offs[None, None, :], (n, 2 * R + 1, 2 * R + 1))
    gy = np.broadcast_to(ys[:, None, None] + offs[None, :, None], (n, 2 * R + 1, 2 * R + 1))
    coords = np.stack([gy.ravel(), gx.ravel()])
    vals = scipy.ndimage.map_coordinates(page64, coords, order=3, mode="nearest")
    patches = vals.reshape(n, 2 * R + 1, 2 * R + 1)
    patches[~ok] = np.nan
    return patches, ok


def batch_ncc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """NCC per row pair of flattened patches; NaN where either patch invalid or
    degenerate (matches patch_ncc returning 0.0 only when d>0 fails -- here NaN,
    filtered upstream by the border mask)."""
    af = a.reshape(a.shape[0], -1).astype(np.float64)
    bf = b.reshape(b.shape[0], -1).astype(np.float64)
    af = af - af.mean(1, keepdims=True)
    bf = bf - bf.mean(1, keepdims=True)
    d = np.sqrt((af ** 2).sum(1) * (bf ** 2).sum(1))
    num = (af * bf).sum(1)
    out = np.where(d > 0, num / np.where(d > 0, d, 1.0), 0.0)
    out[~np.isfinite(a.reshape(a.shape[0], -1)).all(1)] = np.nan
    out[~np.isfinite(b.reshape(b.shape[0], -1)).all(1)] = np.nan
    return out


def batch_judge(orig64, warp64, page_of, vids, xs, ys, dxs, dys, eps):
    """Vectorized judge over corner/view pairs grouped by page. Returns per-item
    verdict/ncp/nc0/ncm (None-equivalent rows dropped)."""
    res = []
    for v in np.unique(vids):
        sel = vids == v
        page = page_of[v]
        op = orig64.page(page)
        wp = warp64.page(page)
        x, y = xs[sel], ys[sel]
        dx, dy = dxs[sel], dys[sel]
        p0, ok0 = batch_patches(op, x, y)
        pp, okp = batch_patches(wp, x + dx, y + dy)
        pz, okz = batch_patches(wp, x, y)
        pm, okm = batch_patches(wp, x - dx, y - dy)
        ok = ok0 & okp & okz & okm
        ncp = batch_ncc(p0, pp)
        nc0 = batch_ncc(p0, pz)
        ncm = batch_ncc(p0, pm)
        sub_idx = np.where(sel)[0]
        for j in np.where(ok)[0]:
            i = sub_idx[j]  # global item index; ncp/nc0/ncm are subset-positioned
            diff = ncp[j] - ncm[j]
            verdict = "tie" if abs(diff) <= eps else ("win" if diff > 0 else "loss")
            res.append((verdict, float(ncp[j]), float(nc0[j]), float(ncm[j]),
                        int(v), float(dxs[i]), float(dys[i])))
    return res


def tally(res):
    n = {"win": 0, "loss": 0, "tie": 0}
    for r_ in res:
        n[r_[0]] += 1
    tot = sum(n.values())
    return dict(**n, total=tot,
                win_frac=round(n["win"] / tot, 4) if tot else None,
                loss_frac=round(n["loss"] / tot, 4) if tot else None,
                tie_frac=round(n["tie"] / tot, 4) if tot else None,
                ncc_plus_mean=round(float(np.mean([r_[1] for r_ in res])), 5) if res else None,
                ncc_zero_mean=round(float(np.mean([r_[2] for r_ in res])), 5) if res else None,
                ncc_minus_mean=round(float(np.mean([r_[3] for r_ in res])), 5) if res else None)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    fields = np.load(HERE / "fields.npz")
    uv = manifest["uv_offsets_vu"]
    page_of = [manifest["source81"].index([int(dv), int(du)]) for dv, du in uv]
    center_local = uv.index([0.0, 0.0])
    fold = int(manifest["fold_of"][PILOT])

    pts = np.asarray(manifest["pilot_corners"][PILOT]["pts_vu"])  # (88,2,37) 1-based
    src = Path(manifest["stack_dir_local"])
    orig = tif.imread(src / f"{PILOT}.tif")

    vids_l, xs_l, ys_l = [], [], []
    for v in range(37):
        dv, du = uv[v]
        if dv == 0 and du == 0:
            continue
        for i in range(88):
            x, y = pts[i, 0, v] - 1.0, pts[i, 1, v] - 1.0
            if np.isfinite([x, y]).all():
                vids_l.append(v)
                xs_l.append(x)
                ys_l.append(y)
    vids = np.asarray(vids_l)
    xs = np.asarray(xs_l)
    ys = np.asarray(ys_l)
    print(f"frame {PILOT} (fold {fold}): {len(xs)} non-center corner/view pairs; "
          f"device={device}", flush=True)
    orig64 = Stack64(orig)

    # ---------------- anchor: batched == original per-point judge ----------------
    rng = np.random.default_rng(0)
    n_anchor = 40
    ai = rng.choice(len(xs), n_anchor, replace=False)
    max_diff = 0.0
    for i in ai:
        v, x, y = int(vids[i]), float(xs[i]), float(ys[i])
        r_orig = judge(orig64.page(page_of[v]), orig64.page(page_of[v]), x, y, 0.1, 0.0, 0.0)
        p0, _ = batch_patches(orig64.page(page_of[v]), np.array([x]), np.array([y]))
        pp, _ = batch_patches(orig64.page(page_of[v]), np.array([x + 0.1]), np.array([y]))
        pm, _ = batch_patches(orig64.page(page_of[v]), np.array([x - 0.1]), np.array([y]))
        ncp = batch_ncc(p0, pp)[0]
        ncm = batch_ncc(p0, pm)[0]
        max_diff = max(max_diff, abs(ncp - r_orig[1]), abs(ncm - r_orig[3]))
    print(f"anchor batched vs original judge: max|NCC diff| = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-9, "batched judge does not reproduce the original"

    zeros = np.zeros(len(xs))
    # ---------------- null runs -> eps ----------------
    nulls = {}
    for s in NULL_HYP:
        res = batch_judge(orig64, orig64, page_of, vids, xs, ys,
                          np.full(len(xs), s), zeros, 0.0)
        nulls[f"|d|={s}"] = [abs(r_[1] - r_[3]) for r_ in res]
    eps = float(max(np.percentile(v, 99) for v in nulls.values()))
    print(f"eps = {eps:.3e}", flush=True)

    report = {"design": ("batched sub-pixel cubic patch sampling (anchored to the original "
                         "per-point judge, max|NCC diff| < 1e-9); win/loss/tie with empirical "
                         "eps from no-motion null runs (P99); ties never counted as failures"),
              "dataset": "20260526_2", "frame": PILOT, "fold": fold, "eps": eps,
              "anchor_batched_vs_original_max_abs_ncc_diff": max_diff,
              "null_groups": {k: dict(n=len(v), p99_abs_diff=float(np.percentile(v, 99)))
                              for k, v in nulls.items()},
              "synthetic": {}, "real_field": {}}

    # ---------------- synthetic known shifts through the production warp ----------------
    for s in SYN_SHIFTS:
        field = np.zeros((4, 3, 37, 2), dtype=np.float64)
        field[:, :, :, 0] = s
        field[:, :, center_local, :] = 0.0
        warped = warp_stack(orig, build_shifts(field, device), page_of, device)
        w64 = Stack64(warped)
        res = batch_judge(orig64, w64, page_of, vids, xs, ys,
                          np.full(len(xs), s), zeros, eps)
        if s != 0.0:
            # H+ sits at xy+(s,0), i.e. ALWAYS the true content location, for either
            # sign of s; correct resolution therefore means diff > eps.
            res = [("tie" if r_[0] == "tie" else ("win" if r_[1] - r_[3] > 0 else "loss"),
                    *r_[1:]) for r_ in res]
        report["synthetic"][f"shift_x={s:+.2f}px"] = tally(res)
        print(f"synthetic shift_x={s:+.2f}px: {report['synthetic'][f'shift_x={s:+.2f}px']}",
              flush=True)

    # ---------------- real fitted field (both reference branches) ----------------
    for branch, key in (("field_pnp", "F_pnp"), ("field_sl", "F_sl")):
        sh = build_shifts(fields[key][fold], device).cpu().numpy()  # (H,W,37,2)
        warped = warp_stack(orig, torch.from_numpy(sh).to(device), page_of, device)
        w64 = Stack64(warped)
        dxs = np.zeros(len(xs))
        dys = np.zeros(len(xs))
        for v in np.unique(vids):
            sel = vids == v
            dxs[sel] = scipy.ndimage.map_coordinates(sh[:, :, v, 0],
                                                     [ys[sel], xs[sel]], order=1)
            dys[sel] = scipy.ndimage.map_coordinates(sh[:, :, v, 1],
                                                     [ys[sel], xs[sel]], order=1)
        keep = (np.abs(dxs) + np.abs(dys)) >= 0.02
        res = batch_judge(orig64, w64, page_of, vids[keep], xs[keep], ys[keep],
                          dxs[keep], dys[keep], eps)
        mags = np.hypot(np.array([r_[5] for r_ in res]), np.array([r_[6] for r_ in res]))
        entry = {"all": tally(res), "by_mag_bin": {}}
        for lo, hi in ((0.02, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0), (1.0, 3.0)):
            sel = [r_ for r_, m_ in zip(res, mags) if lo <= m_ < hi]
            if sel:
                entry["by_mag_bin"][f"[{lo},{hi})px"] = tally(sel)
        report["real_field"][branch] = entry
        print(f"real {branch}: {entry['all']}", flush=True)
        for b, t in entry["by_mag_bin"].items():
            print(f"    {b}: {t}", flush=True)

    with open(HERE / "ncc_checker_subpixel_0526_2.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("wrote", HERE / "ncc_checker_subpixel_0526_2.json", flush=True)


if __name__ == "__main__":
    main()
