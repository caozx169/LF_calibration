# -*- coding: utf-8 -*-
"""E18 work-3 stage B: local warp driver for dataset 20260526_2 (CUDA on this machine).

Applies the in-fold image-domain fields (built by image_domain_field_stacks_0526_2.py)
to the 25 roster stacks, following pipelines/run_apply_fieldoffset.py warp semantics
exactly (same code as the E12 driver warp_stacks_remote.py):
  shifts (4,3,37,2) -> permute(1,0,2,3) -> bilinear upsample to (H,W)
  align_corners=False -> corrected(y,x) = input(y - shift_y, x - shift_x),
  grid_sample bicubic/border align_corners=True, uint8 roundtrip.

Strict same-field protocol (as E12 strict recheck): for each branch b in
(field_pnp, field_sl) and each eval fold f, ALL 25 frames are warped with F_b[f]:
frames of fold f go to the test-side group dir 05262_cb25_<b>, frames of other
folds go to the strict-train dir 05262_cb25tr_f<f>_<b>. The zero group is
fold-independent (25 warps) and validates the identity-resampling path only.

--pilot: process only manifest pilot_frames for the field groups + all zero frames,
and run checks: zero identity (uint8 roundtrip), center page unchanged, corner-motion
direction (NCC majority vote). Writes warp_check_report.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile as tif
import torch
import torch.nn.functional as Ft

BASE = Path('runs/calibration/20261005_0526_2_image_field')
SRC_DIR = Path("D:/BBNC/Dataset/20260526_2/checker_remap")
H, W = 768, 1024


def normalize_stack(stack: np.ndarray) -> np.ndarray:
    out = stack.astype(np.float32)
    if np.nanmax(out) > 2.0:
        out /= float(np.iinfo(stack.dtype).max)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def build_shifts(field: np.ndarray, device) -> torch.Tensor:
    """field (4,3,37,2) -> (H,W,37,2), exactly the production upsample."""
    shifts = torch.from_numpy(field).permute(1, 0, 2, 3).float()
    shifts = Ft.interpolate(shifts.permute(2, 3, 0, 1), size=(H, W),
                            mode="bilinear", align_corners=False).permute(2, 3, 0, 1)
    return shifts.to(device)


def warp_stack(stack: np.ndarray, shifts_hwv2: torch.Tensor, page_of: list[int],
               device) -> np.ndarray:
    img = torch.from_numpy(normalize_stack(stack)).to(device)
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device),
                            indexing="ij")
    for v in range(shifts_hwv2.shape[2]):
        page = page_of[v]
        sx = shifts_hwv2[:, :, v, 0]
        sy = shifts_hwv2[:, :, v, 1]
        wx = (xx - sx).clamp(0, W - 1)
        wy = (yy - sy).clamp(0, H - 1)
        grid = torch.stack((2.0 * wx / (W - 1) - 1.0, 2.0 * wy / (H - 1) - 1.0),
                           dim=-1).unsqueeze(0)
        warped = Ft.grid_sample(img[page:page + 1][None], grid, mode="bicubic",
                                padding_mode="border", align_corners=True)
        img[page:page + 1] = warped[0, 0].clamp(0, 1)
    out = np.rint(img.cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def patch_ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def crop_patch(img: np.ndarray, x0: float, y0: float, r: int = 7):
    xi, yi = int(round(x0)), int(round(y0))
    if xi - r < 0 or yi - r < 0 or xi + r + 1 > img.shape[1] or yi + r + 1 > img.shape[0]:
        return None
    return img[yi - r:yi + r + 1, xi - r:xi + r + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--strict-train", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
    fields = np.load(BASE / "fields.npz")
    F = {"zero": fields["F_zero"], "field_pnp": fields["F_pnp"], "field_sl": fields["F_sl"]}
    uv = manifest["uv_offsets_vu"]
    page_of = [manifest["source81"].index([int(dv), int(du)]) for dv, du in uv]
    center_page = manifest["source81"].index([0, 0])
    frames = manifest["frames"]
    fold_of = manifest["fold_of"]
    out_root = BASE / "stacks_local"

    ups = {}
    for g in manifest["groups"]:
        for fold in range(5):
            ups[(g, fold)] = build_shifts(F[g][fold], device)

    if args.strict_train:
        written = {}
        for b in ("field_pnp", "field_sl"):
            # test side: each frame warped with its OWN fold's field (once)
            tdir = out_root / f"05262_cb25_{b}" / "checkerboard"
            tdir.mkdir(parents=True, exist_ok=True)
            for fid in frames:
                stack = tif.imread(SRC_DIR / f"{fid}.tif")
                assert stack.shape == (81, H, W), (fid, stack.shape)
                warped = warp_stack(stack, ups[(b, fold_of[fid])], page_of, device)
                tif.imwrite(tdir / f"{fid}.tif", warped)
            written[f"test_{b}"] = len(frames)
            print(f"test side {b}: {len(frames)} frames written", flush=True)
            # strict train side: for eval fold f, train frames (fold != f) with F_b[f]
            for fold in range(5):
                train = [fid for fid in frames if fold_of[fid] != fold]
                gdir = out_root / f"05262_cb25tr_f{fold}_{b}" / "checkerboard"
                gdir.mkdir(parents=True, exist_ok=True)
                for fid in train:
                    stack = tif.imread(SRC_DIR / f"{fid}.tif")
                    warped = warp_stack(stack, ups[(b, fold)], page_of, device)
                    tif.imwrite(gdir / f"{fid}.tif", warped)
                written[f"f{fold}_{b}"] = len(train)
                print(f"strict-train f{fold}_{b}: {len(train)} frames written", flush=True)
        (BASE / "warp_strict_train_report.json").write_text(
            json.dumps(written, indent=1), encoding="utf-8")
        print("wrote warp_strict_train_report.json", flush=True)
        return

    # zero group (fold-independent identity path) + optional pilot field groups
    report = {"zero_identity_max_absdiff": {}, "center_page_max_absdiff": {},
              "corner_direction": {}, "groups_written": {}}
    groups = ["zero"] + (["field_pnp", "field_sl"] if args.pilot else [])
    for g in groups:
        gdir = out_root / f"05262_cb25_{g}" / "checkerboard"
        gdir.mkdir(parents=True, exist_ok=True)
        use_frames = frames if g == "zero" else manifest["pilot_frames"]
        for fid in use_frames:
            src = SRC_DIR / f"{fid}.tif"
            stack = tif.imread(src)
            assert stack.shape == (81, H, W), (fid, stack.shape)
            warped = warp_stack(stack, ups[(g, fold_of[fid])], page_of, device)
            tif.imwrite(gdir / f"{fid}.tif", warped)
            if args.pilot:
                if g == "zero":
                    report["zero_identity_max_absdiff"][fid] = int(
                        np.abs(warped.astype(int) - stack.astype(int)).max())
                else:
                    report["center_page_max_absdiff"][f"{g}|{fid}"] = int(
                        np.abs(warped[center_page].astype(int) - stack[center_page].astype(int)).max())
            print(f"{g}/{fid} written", flush=True)
        report["groups_written"][g] = len(use_frames)

    if args.pilot:
        for g in ("field_pnp", "field_sl"):
            wins, ties, total, mags = 0, 0, 0, []
            for fid in manifest["pilot_frames"]:
                fid_data = manifest["pilot_corners"].get(fid)
                if fid_data is None:
                    continue
                pts = np.asarray(fid_data["pts_vu"])  # (88,2,37) MATLAB 1-based (x,y)
                orig = tif.imread(SRC_DIR / f"{fid}.tif")
                warped = tif.imread(out_root / f"05262_cb25_{g}" / "checkerboard" / f"{fid}.tif")
                sh = ups[(g, fold_of[fid])].cpu().numpy()
                for v in range(37):
                    dv, du = uv[v]
                    if dv == 0 and du == 0:
                        continue
                    page = page_of[v]
                    for i in range(88):
                        x, y = pts[i, 0, v] - 1.0, pts[i, 1, v] - 1.0
                        if not np.isfinite([x, y]).all():
                            continue
                        xi, yi = min(max(int(round(x)), 8), W - 9), min(max(int(round(y)), 8), H - 9)
                        sx, sy = float(sh[yi, xi, v, 0]), float(sh[yi, xi, v, 1])
                        if abs(sx) + abs(sy) < 0.02:
                            continue
                        p0 = crop_patch(orig[page], x, y)
                        p_plus = crop_patch(warped[page], x + sx, y + sy)
                        p_minus = crop_patch(warped[page], x - sx, y - sy)
                        if p0 is None or p_plus is None or p_minus is None:
                            continue
                        ncp, ncm = patch_ncc(p0, p_plus), patch_ncc(p0, p_minus)
                        wins += int(ncp > ncm)
                        ties += int(ncp == ncm)
                        total += 1
                        mags.append(float(np.hypot(sx, sy)))
            report["corner_direction"][g] = dict(
                wins=wins, ties=ties, total=total,
                win_frac=(wins / total if total else None),
                shift_mag_median=float(np.median(mags)) if mags else None)
            print(f"direction check {g}: {wins}/{total} wins, {ties} ties", flush=True)

    (BASE / "warp_check_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote warp_check_report.json", flush=True)


if __name__ == "__main__":
    main()
