"""Edge-based linearity: use ALL detected edges as independent measurements."""

from pathlib import Path
import numpy as np
import tifffile as tif
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def subpixel_edge(profile, approx_x, half_win=8):
    grad = np.diff(profile.astype(np.float64))
    x_lo = max(1, approx_x - half_win)
    x_hi = min(len(grad) - 1, approx_x + half_win)
    seg = np.abs(grad[x_lo:x_hi])
    if len(seg) == 0:
        return float('nan')
    peak = np.argmax(seg) + x_lo
    if 0 < peak < len(grad) - 1:
        a, b, c = (float(np.abs(grad[peak+d])) for d in [-1, 0, 1])
        denom = a - 2*b + c
        if abs(denom) > 1e-12:
            return peak + 0.5 + np.clip(0.5*(a-c)/denom, -0.5, 0.5)
    return peak + 0.5


def find_all_edges(profile, x_lo, x_hi, min_contrast=10, min_spacing=5):
    """Find all strong vertical edges in [x_lo, x_hi]."""
    grad = np.diff(profile.astype(np.float64))
    abs_g = np.abs(grad)
    edges = []
    for i in range(max(2, x_lo), min(len(abs_g)-2, x_hi)):
        if (abs_g[i] > abs_g[i-1] and abs_g[i] > abs_g[i+1]
                and abs_g[i] > min_contrast):
            # check spacing from previous edges
            if not edges or (i - edges[-1]) >= min_spacing:
                edges.append(i)
    return edges


def main():
    remap_dir = Path(r"D:\BBNC\Dataset\20260524\checker_remap")
    mat = loadmat(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")
    uv_off = mat["uv_offsets"]
    nv = len(uv_off)
    ci = int(np.where((uv_off[:,0]==0) & (uv_off[:,1]==0))[0][0])
    NNUM = 9
    def vm(li): return (4+int(uv_off[li,0]))*NNUM+(4+int(uv_off[li,1]))
    pupil_r = np.sqrt(uv_off[:,0].astype(float)**2 + uv_off[:,1].astype(float)**2)

    img_files = sorted(f for f in remap_dir.glob("*.tif") if f.stem.isdigit())
    print(f"Found {len(img_files)} images")

    # search regions
    regions = [
        ("Center",       200, 200, 420),
        ("Bottom-Left",  320,  10, 200),
        ("Top-Right",     60, 350, 590),
        ("Top-Left",      60,  10, 200),
        ("Bottom-Right", 320, 350, 590),
    ]
    avg_half = 10

    # Collect: for each region, list of (z, dx_per_view) measurements
    all_measurements = {r[0]: [] for r in regions}

    for fi, fpath in enumerate(img_files):
        zproj_path = fpath.parent / f"{fpath.stem}_z_proj.tif"
        if not zproj_path.exists():
            continue
        zmap = tif.imread(str(zproj_path))
        z_val = float(zmap[200, 300])
        if z_val <= 0 or not np.isfinite(z_val):
            continue

        stack = tif.imread(str(fpath))

        for rname, test_y, x_lo_s, x_hi_s in regions:
            y_lo = max(0, test_y - avg_half)
            y_hi = min(stack.shape[1], test_y + avg_half)

            # find all edges in center view
            cv_band = np.mean(stack[vm(ci)][y_lo:y_hi, :].astype(float), axis=0)
            edge_xs = find_all_edges(cv_band, x_lo_s, x_hi_s,
                                     min_contrast=8, min_spacing=8)

            for ex in edge_xs:
                # sub-pixel in center view
                c_pos = subpixel_edge(cv_band, ex, half_win=6)
                if np.isnan(c_pos):
                    continue

                # sub-pixel in all views
                dx = np.full(nv, np.nan)
                for li in range(nv):
                    band = np.mean(stack[vm(li)][y_lo:y_hi, :].astype(float), axis=0)
                    v_pos = subpixel_edge(band, ex, half_win=8)
                    dx[li] = v_pos - c_pos

                all_measurements[rname].append((z_val, dx))

        if (fi+1) % 5 == 0:
            print(f"  {fi+1}/{len(img_files)} (z={z_val:.0f}mm)")

    # --- Analyze ---
    print(f"\n{'Region':>14} {'N_meas':>7} {'median_R2':>10} {'mean_R2':>10} "
          f"{'min_R2':>10} {'RMS_resid':>10} {'rel%':>7}")
    print("-" * 78)

    fig, axes = plt.subplots(len(regions), 2, figsize=(14, 4*len(regions)), dpi=150)

    for ri, (rname, *_) in enumerate(regions):
        meas = all_measurements[rname]
        if len(meas) < 10:
            print(f"{rname:>14}: only {len(meas)} measurements")
            continue

        z_arr = np.array([m[0] for m in meas])
        dx_arr = np.array([m[1] for m in meas])  # (n_meas, nv)
        inv_z = 1.0 / z_arr

        print(f"  {rname}: {len(meas)} edge measurements across {len(np.unique(np.round(z_arr)))}"
              f" unique depths")

        r2s, rmss, rels = [], [], []
        for v in range(nv):
            if v == ci: continue
            dxv = dx_arr[:, v]
            ok = np.isfinite(dxv)
            if np.sum(ok) < 10: continue
            c = np.polyfit(inv_z[ok], dxv[ok], 1)
            res = dxv[ok] - np.polyval(c, inv_z[ok])
            ss_r = np.sum(res**2)
            ss_t = np.sum((dxv[ok]-np.mean(dxv[ok]))**2)
            r2 = 1-ss_r/ss_t if ss_t > 1e-12 else 0
            rms = np.sqrt(np.mean(res**2))
            rng = np.ptp(dxv[ok])
            r2s.append(r2); rmss.append(rms)
            rels.append(rms/rng*100 if rng>0.01 else 0)

        if r2s:
            print(f"{rname:>14} {len(meas):7d} {np.median(r2s):10.5f} "
                  f"{np.mean(r2s):10.5f} {np.min(r2s):10.5f} "
                  f"{np.mean(rmss):10.4f} {np.mean(rels):7.2f}")

        # scatter
        ax = axes[ri, 0]
        for v in range(nv):
            if v == ci: continue
            dxv = dx_arr[:, v]
            color = plt.cm.plasma(pupil_r[v]/pupil_r.max())
            ax.scatter(1000*inv_z, dxv, s=4, color=color, alpha=0.3, edgecolors='none')
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("1000/z (1/m)"); ax.set_ylabel("edge dx (px)")
        ax.set_title(f"{rname} ({len(meas)} edges)")

        # R² hist
        ax = axes[ri, 1]
        if r2s:
            ax.hist(r2s, bins=30, edgecolor='black', alpha=0.7)
            ax.axvline(np.median(r2s), color='red', lw=2,
                       label=f'med={np.median(r2s):.4f}')
            ax.legend()
        ax.set_xlabel("R²"); ax.set_title(f"{rname}: R²")
        ax.grid(True, alpha=0.25)

    fig.suptitle("Edge-based linearity (all edges, per-image detection)",
                 fontsize=14, y=0.998)
    fig.tight_layout()
    out = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets") / "edge_linearity_verification.png"
    fig.savefig(out, dpi=200)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
