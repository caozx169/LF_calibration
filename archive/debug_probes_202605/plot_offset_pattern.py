"""Aberration offset pattern on pupil grid for 4 corner FOV regions."""

from pathlib import Path
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_offset(impts2d, depths, pts, ci, pu, pv, nv):
    """Compute per-view aberration offset via affine-fit residual."""
    z = depths[pts]
    bin_centers = np.linspace(z.min() + 15, z.max() - 15, 50)
    hw = 25.0
    resid_dx = np.zeros(nv); resid_dy = np.zeros(nv); count = 0
    for zc in bin_centers:
        sel = pts[(z >= zc-hw) & (z <= zc+hw)]
        if len(sel) < 3:
            continue
        px = impts2d[sel, 0, :]; py = impts2d[sel, 1, :]
        dx = np.mean(px - px[:, ci:ci+1], axis=0)
        dy = np.mean(py - py[:, ci:ci+1], axis=0)
        A = np.column_stack([pu, pv])
        cx_, _, _, _ = np.linalg.lstsq(A, dx, rcond=None)
        cy_, _, _, _ = np.linalg.lstsq(A, dy, rcond=None)
        resid_dx += (dx - A @ cx_)
        resid_dy += (dy - A @ cy_)
        count += 1
    if count == 0:
        return None, None, 0
    return resid_dx / count, resid_dy / count, count


def main():
    mat_path = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")
    mat = loadmat(str(mat_path))
    impts2d = mat["impts2d_valid"]
    depths  = mat["depths_valid"].reshape(-1)
    uv_off  = mat["uv_offsets"]

    _, _, nv = impts2d.shape
    ci = int(np.where((uv_off[:, 0] == 0) & (uv_off[:, 1] == 0))[0][0])
    pu = uv_off[:, 1].astype(float)
    pv = uv_off[:, 0].astype(float)

    regions = [
        ("Top-Left",      83.3,  65.7),
        ("Top-Right",    514.0,  60.2),
        ("Bottom-Left",  101.4, 336.1),
        ("Bottom-Right", 521.4, 336.7),
    ]
    box_half = 100.0  # larger box for more points at corners

    xc_all = impts2d[:, 0, ci]
    yc_all = impts2d[:, 1, ci]

    fig, axes = plt.subplots(4, 3, figsize=(18, 22), dpi=150)

    for ri, (rname, rx, ry) in enumerate(regions):
        mask = ((xc_all >= rx - box_half) & (xc_all <= rx + box_half) &
                (yc_all >= ry - box_half) & (yc_all <= ry + box_half) &
                np.all(np.isfinite(impts2d), axis=(1, 2)))
        pts = np.where(mask)[0]
        print(f"{rname}: {len(pts)} points (box_half={box_half})")

        off_dx, off_dy, cnt = compute_offset(impts2d, depths, pts, ci, pu, pv, nv)
        if off_dx is None:
            for c in range(3):
                axes[ri, c].set_title(f"{rname}\n(no data)")
            continue

        rms_dx = np.sqrt(np.mean(off_dx**2))
        rms_dy = np.sqrt(np.mean(off_dy**2))
        mag = np.sqrt(off_dx**2 + off_dy**2)
        print(f"  RMS offset: dx={rms_dx:.4f}, dy={rms_dy:.4f}, max|off|={mag.max():.4f}")

        # determine color scale from data
        vmax = max(np.max(np.abs(off_dx)), np.max(np.abs(off_dy)), 0.05)

        # Panel 1: quiver
        ax = axes[ri, 0]
        scale = min(15, 1.0 / max(mag.max(), 0.01))  # auto-scale arrows
        for v in range(nv):
            ax.plot(pu[v], pv[v], 'o', color='lightgrey', markersize=8, zorder=1)
            ax.annotate('', xy=(pu[v] + off_dx[v]*scale, pv[v] + off_dy[v]*scale),
                        xytext=(pu[v], pv[v]),
                        arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                        zorder=2)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_ylabel(rname, fontsize=12, fontweight='bold')
        ax.set_title(f'Offset arrows ({scale:.0f}x)\nn={len(pts)}, bins={cnt}')

        # Panel 2: offset_dx heatmap
        ax = axes[ri, 1]
        sc = ax.scatter(pu, pv, c=off_dx, cmap='RdBu_r', s=180,
                        edgecolors='black', linewidths=0.5, vmin=-vmax, vmax=vmax)
        fig.colorbar(sc, ax=ax, label='px', shrink=0.8)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_title(f'offset_dx  RMS={rms_dx:.4f}')

        # Panel 3: offset_dy heatmap
        ax = axes[ri, 2]
        sc = ax.scatter(pu, pv, c=off_dy, cmap='RdBu_r', s=180,
                        edgecolors='black', linewidths=0.5, vmin=-vmax, vmax=vmax)
        fig.colorbar(sc, ax=ax, label='px', shrink=0.8)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_title(f'offset_dy  RMS={rms_dy:.4f}')

    fig.suptitle('Aberration Offset Patterns at 4 Corner FOV Regions\n'
                 f'(box_half={box_half} px)', fontsize=15, y=0.995)
    fig.tight_layout()

    out = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets") / "corner_offset_pupil_patterns.png"
    fig.savefig(out, dpi=200)
    print(f"\nSaved -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
