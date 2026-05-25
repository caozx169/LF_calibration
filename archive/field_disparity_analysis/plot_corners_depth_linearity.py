import os
import sys
from pathlib import Path
from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt

def main():
    mat_path = Path(r"D:\BBNC\Dataset\20260524\field_calib_assets\field_calibration.mat")
    if not mat_path.exists():
        print(f"Error: {mat_path} does not exist.")
        return

    mat = loadmat(str(mat_path))

    # Extract variables
    impts2d_valid = mat["impts2d_valid"]         # (numPoints, 2, numViews)
    depths_valid = mat["depths_valid"].reshape(-1) # (numPoints,)
    uv_offsets = mat["uv_offsets"]               # (numViews, 2)

    num_points, _, num_views = impts2d_valid.shape
    print(f"Loaded {num_points} points and {num_views} views.")

    center_idx = np.where((uv_offsets[:, 0] == 0) & (uv_offsets[:, 1] == 0))[0][0]

    # 1. Cluster depths into stacks
    sorted_indices = np.argsort(depths_valid)
    sorted_depths = depths_valid[sorted_indices]

    stack_groups = []
    current_group = [sorted_indices[0]]

    for idx in range(1, len(sorted_depths)):
        pt_idx = sorted_indices[idx]
        if sorted_depths[idx] - depths_valid[current_group[-1]] < 5.0:
            current_group.append(pt_idx)
        else:
            stack_groups.append(current_group)
            current_group = [pt_idx]
    stack_groups.append(current_group)

    print(f"Detected {len(stack_groups)} discrete depth stacks.")

    # Define the 5 target regions (x, y)
    regions = {
        "Top-Left": (83.3, 65.7),
        "Center": (302.6, 195.6),
        "Top-Right": (514.0, 60.2),
        "Bottom-Left": (101.4, 336.1),
        "Bottom-Right": (521.4, 336.7),
    }

    # Half-width of the spatial averaging box in pixels
    box_half = 50.0

    # For each region, we will collect its stack data
    region_data = {r_name: [] for r_name in regions}

    for g_idx, group in enumerate(stack_groups):
        group_points = np.array(group)

        # Coordinates in center view
        x_c = impts2d_valid[group_points, 0, center_idx]
        y_c = impts2d_valid[group_points, 1, center_idx]

        for r_name, (rx, ry) in regions.items():
            # Filter points in the box for this region
            box_mask = (x_c >= rx - box_half) & (x_c <= rx + box_half) & \
                       (y_c >= ry - box_half) & (y_c <= ry + box_half)
            r_points = group_points[box_mask]

            # Ensure points are fully valid in all views (no NaNs)
            fully_valid_mask = np.all(np.isfinite(impts2d_valid[r_points]), axis=(1, 2))
            r_points = r_points[fully_valid_mask]

            if len(r_points) == 0:
                continue

            avg_depth = np.mean(depths_valid[r_points])

            # Average displacements dx, dy over all points in this region for this stack
            px = impts2d_valid[r_points, 0, :]
            py = impts2d_valid[r_points, 1, :]

            dx = px - px[:, center_idx:center_idx+1]
            dy = py - py[:, center_idx:center_idx+1]

            avg_dx = np.mean(dx, axis=0)
            avg_dy = np.mean(dy, axis=0)

            region_data[r_name].append({
                "depth": avg_depth,
                "dx": avg_dx,
                "dy": avg_dy,
                "count": len(r_points)
            })

    # Sort each region's data by depth
    for r_name in regions:
        region_data[r_name].sort(key=lambda s: s["depth"])
        print(f"Region {r_name}: collected {len(region_data[r_name])} valid stacks.")

    artifacts_dir = Path(r"C:\Users\Admin\.gemini\antigravity\artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 2. Plot dx linearity for all 5 regions
    fig_dx, axes_dx = plt.subplots(1, 5, figsize=(22, 5), dpi=150)
    region_plot_order = ["Top-Left", "Center", "Top-Right", "Bottom-Left", "Bottom-Right"]

    for ax_idx, r_name in enumerate(region_plot_order):
        ax = axes_dx[ax_idx]
        data = region_data[r_name]
        if len(data) == 0:
            ax.set_title(f"{r_name}\n(No Data)")
            continue

        inv_depths = np.array([1000.0 / s["depth"] for s in data])

        for v in range(num_views):
            dx_vals = np.array([s["dx"][v] for s in data])
            # Linear fit
            coef = np.polyfit(inv_depths, dx_vals, 1)
            fit_vals = np.polyval(coef, inv_depths)

            u_val = uv_offsets[v, 1]
            color = plt.cm.jet((u_val + 3) / 6.0)

            ax.scatter(inv_depths, dx_vals, s=15, color=color, alpha=0.8, edgecolors="none")
            ax.plot(inv_depths, fit_vals, color=color, alpha=0.3, linestyle="--")

        ax.grid(True, alpha=0.25)
        ax.set_title(f"{r_name}\nAvg count: {np.mean([s['count'] for s in data]):.1f}")
        ax.set_xlabel("1000 / z (mm^-1)")
        if ax_idx == 0:
            ax.set_ylabel("dx (pixels)")

    fig_dx.suptitle("Horizontal Disparity dx vs 1000/z Across the Entire FOV\nColors represent pupil offset u", fontsize=15, y=0.98)
    fig_dx.tight_layout()
    fig_dx.savefig(artifacts_dir / "corners_dx_linearity_vs_reciprocal_depth.png", dpi=200)
    print("Saved dx linearity figure.")
    plt.close(fig_dx)

    # 3. Plot dy linearity for all 5 regions
    fig_dy, axes_dy = plt.subplots(1, 5, figsize=(22, 5), dpi=150)

    for ax_idx, r_name in enumerate(region_plot_order):
        ax = axes_dy[ax_idx]
        data = region_data[r_name]
        if len(data) == 0:
            ax.set_title(f"{r_name}\n(No Data)")
            continue

        inv_depths = np.array([1000.0 / s["depth"] for s in data])

        for v in range(num_views):
            dy_vals = np.array([s["dy"][v] for s in data])
            # Linear fit
            coef = np.polyfit(inv_depths, dy_vals, 1)
            fit_vals = np.polyval(coef, inv_depths)

            v_val = uv_offsets[v, 0]
            color = plt.cm.jet((v_val + 3) / 6.0)

            ax.scatter(inv_depths, dy_vals, s=15, color=color, alpha=0.8, edgecolors="none")
            ax.plot(inv_depths, fit_vals, color=color, alpha=0.3, linestyle="--")

        ax.grid(True, alpha=0.25)
        ax.set_title(f"{r_name}\nAvg count: {np.mean([s['count'] for s in data]):.1f}")
        ax.set_xlabel("1000 / z (mm^-1)")
        if ax_idx == 0:
            ax.set_ylabel("dy (pixels)")

    fig_dy.suptitle("Vertical Disparity dy vs 1000/z Across the Entire FOV\nColors represent pupil offset v", fontsize=15, y=0.98)
    fig_dy.tight_layout()
    fig_dy.savefig(artifacts_dir / "corners_dy_linearity_vs_reciprocal_depth.png", dpi=200)
    print("Saved dy linearity figure.")
    plt.close(fig_dy)

if __name__ == "__main__":
    main()
