"""dx and dy vs 1/z scatter + linear fits for 4 corners, depth-averaged."""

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

    _, _, nv = impts2d.shape
    ci = int(np.where((uv_off[:, 0] == 0) & (uv_off[:, 1] == 0))[0][0])

    regions = [
        ("Top-Left",      83.3,  65.7),
        ("Top-Right",    514.0,  60.2),
        ("Bottom-Left",  101.4, 336.1),
        ("Bottom-Right", 521.4, 336.7),
    ]
    box_half = 100.0
    xc_all = impts2d[:, 0, ci]
    yc_all = impts2d[:, 1, ci]

    fig, axes = plt.subplots(4, 2, figsize=(14, 20), dpi=150)

    for ri, (rname, rx, ry) in enumerate(regions):
        mask = ((xc_all >= rx - box_half) & (xc_all <= rx + box_half) &
                (yc_all >= ry - box_half) & (yc_all <= ry + box_half) &
                np.all(np.isfinite(impts2d), axis=(1, 2)))
        pts = np.where(mask)[0]
        z = depths[pts]
        inv_z = 1000.0 / z  # 1/m scale

        print(f"{rname}: {len(pts)} pts")

        for col, (comp, comp_label) in enumerate([(0, "dx"), (1, "dy")]):
            ax = axes[ri, col]

            for v in range(nv):
                dval = impts2d[pts, comp, v] - impts2d[pts, comp, ci]
                coef = np.polyfit(inv_z, dval, 1)
                fit_line = np.polyval(coef, np.sort(inv_z))

                # color by pupil coordinate
                if comp == 0:
                    pval = uv_off[v, 1]  # u for dx
                else:
                    pval = uv_off[v, 0]  # v for dy
                color = plt.cm.jet((pval + 3) / 6.0)

                ax.scatter(inv_z, dval, s=3, color=color, alpha=0.3, edgecolors="none")
                ax.plot(np.sort(inv_z), fit_line, color=color, alpha=0.5,
                        linewidth=1.0, linestyle="--")

            ax.grid(True, alpha=0.25)
            ax.set_xlabel("1000 / z  (1/m)")
            ax.set_ylabel(f"{comp_label} (px)")
            ax.set_title(f"{rname} — {comp_label} vs 1/z  (n={len(pts)})")

    fig.suptitle("Disparity vs 1/z at 4 corner FOV regions\n"
                 "Good linearity = constant offset model works",
                 fontsize=14, y=0.998)
    fig.tight_layout()

    out = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets") / "corner_disparity_vs_inv_z.png"
    fig.savefig(out, dpi=200)
    print(f"\nSaved -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
