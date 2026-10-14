"""Quantitative verification: fit dx_v = slope * (1/z) + intercept per view,
then examine residuals for systematic z-dependence.

Uses all individual center-region corner points (not averaged) for maximum
statistical power.  Outputs:
  1. Summary scatter: residuals vs 1/z for all 37 views
  2. Per-view statistics: RMS residual, quadratic trend amplitude
  3. Residual vs 1/z after sliding-window averaging (clean trend view)
"""

from pathlib import Path
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    mat_path = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")
    mat = loadmat(str(mat_path))

    impts2d = mat["impts2d_valid"]
    depths  = mat["depths_valid"].reshape(-1)
    uv_off  = mat["uv_offsets"]

    _, _, num_views = impts2d.shape
    center_idx = int(np.where((uv_off[:, 0] == 0) & (uv_off[:, 1] == 0))[0][0])

    # ---- select center-region points ----
    cx, cy, box_half = 302.6, 195.6, 60.0
    xc = impts2d[:, 0, center_idx]
    yc = impts2d[:, 1, center_idx]
    mask = ((xc >= cx - box_half) & (xc <= cx + box_half) &
            (yc >= cy - box_half) & (yc <= cy + box_half) &
            np.all(np.isfinite(impts2d), axis=(1, 2)))
    pts = np.where(mask)[0]
    print(f"Center region: {len(pts)} points")

    z = depths[pts]
    inv_z = 1.0 / z  # 1/mm

    pupil_r = np.sqrt(uv_off[:, 0].astype(float)**2 +
                      uv_off[:, 1].astype(float)**2)

    out_dir = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets")

    # ---- per-view linear fit and residuals ----
    fit_results = []  # (slope, intercept, rms_resid, quad_amp, r2)
    all_resid_dx = np.zeros((len(pts), num_views))
    all_resid_dy = np.zeros((len(pts), num_views))

    for v in range(num_views):
        # dx, dy relative to center view
        dx = impts2d[pts, 0, v] - impts2d[pts, 0, center_idx]
        dy = impts2d[pts, 1, v] - impts2d[pts, 1, center_idx]

        # linear fit: dx = a * (1/z) + b
        coef_x = np.polyfit(inv_z, dx, 1)
        fit_x = np.polyval(coef_x, inv_z)
        resid_x = dx - fit_x

        coef_y = np.polyfit(inv_z, dy, 1)
        fit_y = np.polyval(coef_y, inv_z)
        resid_y = dy - fit_y

        all_resid_dx[:, v] = resid_x
        all_resid_dy[:, v] = resid_y

        # quadratic fit to residuals to quantify systematic trend
        quad_x = np.polyfit(inv_z, resid_x, 2)
        quad_y = np.polyfit(inv_z, resid_y, 2)

        rms_x = np.sqrt(np.mean(resid_x**2))
        rms_y = np.sqrt(np.mean(resid_y**2))

        # R^2 of the linear fit
        ss_res = np.sum(resid_x**2)
        ss_tot = np.sum((dx - np.mean(dx))**2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

        # quadratic trend amplitude over the data range
        inv_z_range = inv_z.max() - inv_z.min()
        quad_amp_x = abs(quad_x[0]) * (inv_z_range / 2)**2

        fit_results.append({
            "v": v, "u_off": int(uv_off[v, 1]), "v_off": int(uv_off[v, 0]),
            "slope_x": coef_x[0], "intercept_x": coef_x[1],
            "rms_x": rms_x, "rms_y": rms_y,
            "r2": r2, "quad_amp_x": quad_amp_x,
            "pupil_r": pupil_r[v],
        })

    # ---- print summary table ----
    print(f"\n{'View':>4} {'u_off':>5} {'v_off':>5} {'pupil_r':>7} "
          f"{'RMS_dx':>8} {'RMS_dy':>8} {'R2':>8} {'QuadAmp':>8}")
    print("-" * 65)
    for r in sorted(fit_results, key=lambda x: x["pupil_r"]):
        print(f"{r['v']:4d} {r['u_off']:5d} {r['v_off']:5d} {r['pupil_r']:7.2f} "
              f"{r['rms_x']:8.4f} {r['rms_y']:8.4f} {r['r2']:8.5f} {r['quad_amp_x']:8.4f}")

    # ======== FIGURE 1: Individual residuals vs 1/z ========
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    for v in range(num_views):
        color = plt.cm.plasma(pupil_r[v] / pupil_r.max())
        axes1[0].scatter(inv_z * 1000, all_resid_dx[:, v],
                         s=3, color=color, alpha=0.3, edgecolors="none")
        axes1[1].scatter(inv_z * 1000, all_resid_dy[:, v],
                         s=3, color=color, alpha=0.3, edgecolors="none")

    for ax, label in zip(axes1, ["dx residual (px)", "dy residual (px)"]):
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("1000 / z  (1/m)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.2)
        ax.set_ylim(-0.4, 0.4)

    fig1.suptitle("Per-point residuals after linear fit  (all 37 views, "
                  f"{len(pts)} pts each)\nColor = pupil radius", fontsize=12)
    fig1.tight_layout()
    fig1.savefig(out_dir / "center_residuals_individual.png", dpi=200)
    print("\nSaved individual residuals plot")
    plt.close(fig1)

    # ======== FIGURE 2: Sliding-window averaged residuals ========
    # This strips out corner-detection noise and shows pure systematic trend
    order = np.argsort(z)
    z_sorted = z[order]

    num_bins = 60
    bin_centers = np.linspace(z_sorted[5], z_sorted[-5], num_bins)
    half_w = 20.0  # mm

    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    for v in range(num_views):
        avg_inv_z = []
        avg_resid_x = []
        avg_resid_y = []

        for zc in bin_centers:
            sel = (z >= zc - half_w) & (z <= zc + half_w)
            if np.sum(sel) < 3:
                continue
            avg_inv_z.append(1000.0 / np.mean(z[sel]))
            avg_resid_x.append(np.mean(all_resid_dx[sel, v]))
            avg_resid_y.append(np.mean(all_resid_dy[sel, v]))

        color = plt.cm.plasma(pupil_r[v] / pupil_r.max())
        axes2[0].plot(avg_inv_z, avg_resid_x, color=color, alpha=0.6,
                      linewidth=1.0)
        axes2[1].plot(avg_inv_z, avg_resid_y, color=color, alpha=0.6,
                      linewidth=1.0)

    for ax, label in zip(axes2, ["dx residual (px)", "dy residual (px)"]):
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xlabel("1000 / z  (1/m)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.2)
        ax.set_ylim(-0.15, 0.15)

    fig2.suptitle("Sliding-window averaged residuals (center FOV)\n"
                  "If offset is z-independent, these should be flat at 0. "
                  "Color = pupil radius.", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(out_dir / "center_residuals_averaged.png", dpi=200)
    print("Saved averaged residuals plot")
    plt.close(fig2)

    # ======== FIGURE 3: RMS residual and QuadAmp vs pupil radius ========
    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    pr = np.array([r["pupil_r"] for r in fit_results])
    rms_x = np.array([r["rms_x"] for r in fit_results])
    rms_y = np.array([r["rms_y"] for r in fit_results])
    qa = np.array([r["quad_amp_x"] for r in fit_results])

    axes3[0].scatter(pr, rms_x, s=30, label="dx", alpha=0.8)
    axes3[0].scatter(pr, rms_y, s=30, label="dy", marker="^", alpha=0.8)
    axes3[0].set_xlabel("Pupil radius (view offset)")
    axes3[0].set_ylabel("RMS residual (px)")
    axes3[0].set_title("Per-view RMS residual vs pupil radius")
    axes3[0].legend()
    axes3[0].grid(True, alpha=0.2)

    axes3[1].scatter(pr, qa, s=30, alpha=0.8)
    axes3[1].set_xlabel("Pupil radius (view offset)")
    axes3[1].set_ylabel("Quadratic trend amplitude (px)")
    axes3[1].set_title("Systematic nonlinearity vs pupil radius")
    axes3[1].grid(True, alpha=0.2)

    fig3.suptitle("Does residual structure depend on pupil position?", fontsize=12)
    fig3.tight_layout()
    fig3.savefig(out_dir / "center_residual_vs_pupil.png", dpi=200)
    print("Saved pupil-radius plot")
    plt.close(fig3)


if __name__ == "__main__":
    main()
