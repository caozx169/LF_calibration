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

    # Define 5 regions
    regions = {
        "Top-Left": (83.3, 65.7),
        "Center": (302.6, 195.6),
        "Top-Right": (514.0, 60.2),
        "Bottom-Left": (101.4, 336.1),
        "Bottom-Right": (521.4, 336.7),
    }

    box_half = 50.0
    region_data = {r_name: [] for r_name in regions}

    for g_idx, group in enumerate(stack_groups):
        group_points = np.array(group)
        x_c = impts2d_valid[group_points, 0, center_idx]
        y_c = impts2d_valid[group_points, 1, center_idx]

        for r_name, (rx, ry) in regions.items():
            box_mask = (x_c >= rx - box_half) & (x_c <= rx + box_half) & \
                       (y_c >= ry - box_half) & (y_c <= ry + box_half)
            r_points = group_points[box_mask]

            fully_valid_mask = np.all(np.isfinite(impts2d_valid[r_points]), axis=(1, 2))
            r_points = r_points[fully_valid_mask]

            if len(r_points) == 0:
                continue

            avg_depth = np.mean(depths_valid[r_points])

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

    for r_name in regions:
        region_data[r_name].sort(key=lambda s: s["depth"])

    # Calculate and plot the residual of the linear fit
    fig, axes = plt.subplots(1, 5, figsize=(22, 5), dpi=150)
    region_plot_order = ["Top-Left", "Center", "Top-Right", "Bottom-Left", "Bottom-Right"]

    print("\n--- Linear Fit Residual RMS (pixels) ---")

    for ax_idx, r_name in enumerate(region_plot_order):
        ax = axes[ax_idx]
        data = region_data[r_name]
        if len(data) == 0:
            continue

        inv_depths = np.array([1000.0 / s["depth"] for s in data])

        all_residuals = []

        for v in range(num_views):
            dx_vals = np.array([s["dx"][v] for s in data])
            # Linear fit
            coef = np.polyfit(inv_depths, dx_vals, 1)
            fit_vals = np.polyval(coef, inv_depths)

            # Compute residual
            residual = dx_vals - fit_vals
            all_residuals.append(residual)

            u_val = uv_offsets[v, 1]
            color = plt.cm.jet((u_val + 3) / 6.0)

            ax.plot(inv_depths, residual, marker="o", markersize=4, color=color, alpha=0.7, linestyle="-")

        all_residuals = np.array(all_residuals)
        rms = np.sqrt(np.mean(all_residuals ** 2))
        max_res = np.max(np.abs(all_residuals))
        print(f"Region {r_name:12s} | RMS Residual: {rms:.4f} px | Max Residual: {max_res:.4f} px")

        ax.grid(True, alpha=0.25)
        ax.axhline(0, color="black", linestyle="--", alpha=0.5)
        ax.set_ylim(-0.06, 0.06)  # Zoom in on sub-pixel scale!
        ax.set_title(f"{r_name}\nRMS: {rms:.4f} px")
        ax.set_xlabel("1000 / z (mm^-1)")
        if ax_idx == 0:
            ax.set_ylabel("dx Residual (pixels)")

    fig.suptitle("Linear Fit Residuals (dx - (a/z + b)) Zoomed-in to Sub-pixel Scale\nColors represent pupil offset u", fontsize=15, y=0.98)
    fig.tight_layout()

    artifacts_dir = Path(r"C:\Users\Admin\.gemini\antigravity\artifacts")
    fig.savefig(artifacts_dir / "linearity_residuals.png", dpi=200)
    print("Saved residuals figure.")
    plt.close(fig)

if __name__ == "__main__":
    main()
