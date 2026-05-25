"""Render depth-averaged Spot Diagrams per FOV region as a multi-page TIF stack.

Each page = one depth level.  Within each page the 5 FOV regions are tiled
side-by-side so you can scrub depth in ImageJ while comparing across the field.
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    mat_path = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")
    mat = loadmat(str(mat_path))

    impts2d = mat["impts2d_valid"]            # (N, 2, V)
    depths  = mat["depths_valid"].reshape(-1)  # (N,)
    uv_off  = mat["uv_offsets"]                # (V, 2)

    num_pts, _, num_views = impts2d.shape
    center_idx = int(np.where((uv_off[:, 0] == 0) & (uv_off[:, 1] == 0))[0][0])

    # ---- cluster depths into stacks ----
    order = np.argsort(depths)
    stacks, cur = [], [order[0]]
    for i in range(1, len(order)):
        if depths[order[i]] - depths[cur[-1]] < 5.0:
            cur.append(order[i])
        else:
            stacks.append(cur)
            cur = [order[i]]
    stacks.append(cur)
    print(f"{len(stacks)} depth stacks detected")

    # ---- FOV regions ----
    regions = [
        ("Top-Left",     83.3, 65.7),
        ("Center",      302.6, 195.6),
        ("Top-Right",   514.0, 60.2),
        ("Bottom-Left", 101.4, 336.1),
        ("Bottom-Right",521.4, 336.7),
    ]
    box_half = 50.0

    # ---- view connectivity for grid lines ----
    conns = []
    for i in range(num_views):
        for j in range(i + 1, num_views):
            du = abs(int(uv_off[i, 1]) - int(uv_off[j, 1]))
            dv = abs(int(uv_off[i, 0]) - int(uv_off[j, 0]))
            if (du == 1 and dv == 0) or (du == 0 and dv == 1):
                conns.append((i, j))

    # ---- compute averaged (dx, dy) per region per stack ----
    # result[region_idx][stack_idx] = (avg_depth, avg_dx, avg_dy, count)
    result = {ri: [] for ri in range(len(regions))}

    for stack in stacks:
        pts = np.array(stack)
        xc = impts2d[pts, 0, center_idx]
        yc = impts2d[pts, 1, center_idx]

        for ri, (_, rx, ry) in enumerate(regions):
            mask = ((xc >= rx - box_half) & (xc <= rx + box_half) &
                    (yc >= ry - box_half) & (yc <= ry + box_half))
            sel = pts[mask]
            valid = np.all(np.isfinite(impts2d[sel]), axis=(1, 2))
            sel = sel[valid]
            if len(sel) == 0:
                result[ri].append(None)
                continue
            px = impts2d[sel, 0, :]
            py = impts2d[sel, 1, :]
            dx = px - px[:, center_idx:center_idx+1]
            dy = py - py[:, center_idx:center_idx+1]
            result[ri].append((
                float(np.mean(depths[sel])),
                np.mean(dx, axis=0),
                np.mean(dy, axis=0),
                len(sel),
            ))

    # ---- determine a common axis range across all data ----
    all_dx, all_dy = [], []
    for ri in result:
        for entry in result[ri]:
            if entry is not None:
                all_dx.append(entry[1])
                all_dy.append(entry[2])
    lim = max(np.max(np.abs(np.concatenate(all_dx))),
              np.max(np.abs(np.concatenate(all_dy)))) * 1.15

    pupil_r = np.sqrt(uv_off[:, 0].astype(float)**2 + uv_off[:, 1].astype(float)**2)

    # ---- render frames ----
    frames = []
    for si in range(len(stacks)):
        fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), dpi=120)

        # get depth label from any non-None entry
        depth_label = "?"
        for ri in range(len(regions)):
            e = result[ri][si]
            if e is not None:
                depth_label = f"{e[0]:.1f}"
                break

        for ri, (rname, _, _) in enumerate(regions):
            ax = axes[ri]
            entry = result[ri][si]
            if entry is None:
                ax.set_title(f"{rname}\n(no data)")
                ax.set_xlim(-lim, lim)
                ax.set_ylim(-lim, lim)
                ax.set_aspect("equal")
                ax.grid(True, alpha=0.25)
                continue

            avg_z, dx, dy, cnt = entry

            # grid lines
            for a, b in conns:
                ax.plot([dx[a], dx[b]], [dy[a], dy[b]],
                        color="grey", alpha=0.4, linewidth=0.8, zorder=1)

            # scatter colored by pupil radius
            ax.scatter(dx, dy, c=pupil_r, cmap="plasma", s=20, zorder=2,
                       edgecolors="black", linewidths=0.4, vmin=0, vmax=pupil_r.max())

            # center star
            ax.scatter(dx[center_idx], dy[center_idx], s=90, color="yellow",
                       marker="*", zorder=3, edgecolors="black", linewidths=0.5)

            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.25)
            ax.set_title(f"{rname}\nn={cnt}", fontsize=9)
            if ri == 0:
                ax.set_ylabel("dy (px)")
            ax.set_xlabel("dx (px)")

        fig.suptitle(f"Depth = {depth_label} mm   [Stack {si+1}/{len(stacks)}]",
                     fontsize=13, y=0.98)
        fig.tight_layout()

        # render to numpy via in-memory PNG
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        buf.seek(0)
        frame = np.array(Image.open(buf))
        frames.append(frame)

    # ---- save as multi-page TIF ----
    out_dir = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets")
    out_path = out_dir / "spot_diagram_depth_stack.tif"

    pil_frames = [Image.fromarray(f) for f in frames]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        compression="tiff_deflate",
    )
    print(f"Saved {len(pil_frames)}-page TIF to {out_path}")


if __name__ == "__main__":
    main()
