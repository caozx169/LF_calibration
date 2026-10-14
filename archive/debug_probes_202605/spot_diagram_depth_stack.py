"""Spot diagram depth stacks for 4 corner FOV regions, one TIF each."""

import io
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_spot_tif(impts2d, depths, uv_off, ci, nv, pts, conns, pupil_r,
                  region_name, out_path):
    z = depths[pts]
    d_min, d_max = z.min(), z.max()
    depth_centers = np.linspace(d_min + 10, d_max - 10, 40)
    hw = 25.0

    frame_list = []
    for zc in depth_centers:
        sel = pts[(depths[pts] >= zc - hw) & (depths[pts] <= zc + hw)]
        if len(sel) < 3:
            continue
        px = impts2d[sel, 0, :]
        py = impts2d[sel, 1, :]
        dx = np.mean(px - px[:, ci:ci+1], axis=0)
        dy = np.mean(py - py[:, ci:ci+1], axis=0)
        frame_list.append((float(np.mean(depths[sel])), dx, dy, len(sel)))

    if not frame_list:
        print(f"  {region_name}: no frames!")
        return

    lim = max(np.max(np.abs(np.concatenate([f[1] for f in frame_list]))),
              np.max(np.abs(np.concatenate([f[2] for f in frame_list])))) * 1.15

    frames = []
    for fi, (avg_z, dx, dy, cnt) in enumerate(frame_list):
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        for a, b in conns:
            ax.plot([dx[a], dx[b]], [dy[a], dy[b]],
                    color="grey", alpha=0.4, linewidth=0.8, zorder=1)
        ax.scatter(dx, dy, c=pupil_r, cmap="plasma", s=35, zorder=2,
                   edgecolors="black", linewidths=0.5, vmin=0, vmax=pupil_r.max())
        ax.scatter(dx[ci], dy[ci], s=120, color="yellow", marker="*",
                   zorder=3, edgecolors="black")
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal"); ax.grid(True, alpha=0.25)
        ax.set_xlabel("dx (px)"); ax.set_ylabel("dy (px)")
        ax.set_title(f"{region_name} — z={avg_z:.0f}mm  n={cnt}  "
                     f"[{fi+1}/{len(frame_list)}]")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        buf.seek(0)
        frames.append(np.array(Image.open(buf)))

    pil = [Image.fromarray(f) for f in frames]
    pil[0].save(out_path, save_all=True, append_images=pil[1:],
                compression="tiff_deflate")
    print(f"  {region_name}: {len(pil)} frames -> {out_path}")


def main():
    mat_path = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")
    mat = loadmat(str(mat_path))
    impts2d = mat["impts2d_valid"]
    depths  = mat["depths_valid"].reshape(-1)
    uv_off  = mat["uv_offsets"]

    _, _, nv = impts2d.shape
    ci = int(np.where((uv_off[:, 0] == 0) & (uv_off[:, 1] == 0))[0][0])

    conns = []
    for i in range(nv):
        for j in range(i+1, nv):
            du = abs(int(uv_off[i,1]) - int(uv_off[j,1]))
            dv = abs(int(uv_off[i,0]) - int(uv_off[j,0]))
            if (du==1 and dv==0) or (du==0 and dv==1):
                conns.append((i,j))

    pupil_r = np.sqrt(uv_off[:,0].astype(float)**2 + uv_off[:,1].astype(float)**2)

    regions = [
        ("TopLeft",      83.3,  65.7),
        ("TopRight",    514.0,  60.2),
        ("BottomLeft",  101.4, 336.1),
        ("BottomRight", 521.4, 336.7),
    ]
    box_half = 100.0
    out_dir = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets")

    xc = impts2d[:, 0, ci]
    yc = impts2d[:, 1, ci]

    for rname, rx, ry in regions:
        mask = ((xc >= rx - box_half) & (xc <= rx + box_half) &
                (yc >= ry - box_half) & (yc <= ry + box_half) &
                np.all(np.isfinite(impts2d), axis=(1, 2)))
        pts = np.where(mask)[0]
        pts = pts[np.argsort(depths[pts])]
        print(f"{rname}: {len(pts)} points, depth {depths[pts[0]]:.0f}~{depths[pts[-1]]:.0f}")
        make_spot_tif(impts2d, depths, uv_off, ci, nv, pts, conns, pupil_r,
                      rname, out_dir / f"spot_diagram_{rname}_depth.tif")


if __name__ == "__main__":
    main()
