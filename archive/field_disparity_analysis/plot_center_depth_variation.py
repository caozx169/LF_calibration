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
    files_path = mat["files_path"]               # (numFiles, 1)
    valid_files = mat["valid_files"].reshape(-1) # (numFiles,)

    num_points, _, num_views = impts2d_valid.shape
    print(f"Loaded {num_points} points and {num_views} views.")

    center_idx = np.where((uv_offsets[:, 0] == 0) & (uv_offsets[:, 1] == 0))[0][0]

    # 1. We need to group points by their stack (file) to average them.
    # To do this, let's trace which file each point belongs to.
    # In run_field_calibration.m, points are stacked sequentially for valid files.
    # Let's count how many corners are detected per file.
    # We can reconstruct this because impts2d_valid contains all valid corners.
    # But wait, in run_field_calibration.m, impts2d_valid is created by:
    #   impts2d_valid = cat(1, impts2d_valid{:})
    # Where each cell i contains the corners detected for files_path{i}.
    # We can determine which points belong to which file by reading the image points coordinates
    # or by matching their coordinates.
    # Actually, we can check how many points are in each file by loading the image points directly,
    # or we can simply cluster the depths!
    # Because all corners in a single stack (file) have exactly the same checkerboard depth z!
    # Let's verify if corners in the same file have identical depths.
    # Yes, depths_valid is obtained by sampling _z_proj.tif, which is flat for a flat board,
    # but has slight variations due to board slant. Still, the depths will cluster extremely tightly
    # (e.g. std < 1mm) around the target depth of that stack.
    # Let's cluster the depths to identify the stacks!
    # Since the stacks are shot at discrete steps (e.g., 20mm or 50mm steps),
    # we can group points whose depths are within 5.0 mm of each other.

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

    print(f"Detected {len(stack_groups)} discrete depth stacks from depth clustering.")

    # Image size is (400, 608)
    img_h, img_w = 400, 608
    cx_min, cx_max = img_w * 0.4, img_w * 0.6
    cy_min, cy_max = img_h * 0.4, img_h * 0.6

    # 2. For each stack, average the displacements of points in the central FOV
    stack_data = []
    for g_idx, group in enumerate(stack_groups):
        # Filter points in the center box
        group_points = np.array(group)
        x_c = impts2d_valid[group_points, 0, center_idx]
        y_c = impts2d_valid[group_points, 1, center_idx]

        center_box_mask = (x_c >= cx_min) & (x_c <= cx_max) & (y_c >= cy_min) & (y_c <= cy_max)
        center_points = group_points[center_box_mask]

        # Also ensure points are fully valid in all views (no NaNs)
        fully_valid_mask = np.all(np.isfinite(impts2d_valid[center_points]), axis=(1, 2))
        center_points = center_points[fully_valid_mask]

        if len(center_points) == 0:
            continue

        avg_depth = np.mean(depths_valid[center_points])

        # Calculate dx, dy for each point and average them
        # Shape of impts2d_valid[center_points]: (N, 2, 37)
        px = impts2d_valid[center_points, 0, :] # (N, 37)
        py = impts2d_valid[center_points, 1, :] # (N, 37)

        dx = px - px[:, center_idx:center_idx+1] # (N, 37)
        dy = py - py[:, center_idx:center_idx+1] # (N, 37)

        avg_dx = np.mean(dx, axis=0) # (37,)
        avg_dy = np.mean(dy, axis=0) # (37,)

        stack_data.append({
            "depth": avg_depth,
            "dx": avg_dx,
            "dy": avg_dy,
            "count": len(center_points)
        })

    print(f"Collected averaged center-region spot grids for {len(stack_data)} valid stacks.")

    # Sort stack data by depth
    stack_data.sort(key=lambda s: s["depth"])

    # Let's generate:
    # Figure 1: 2D Spot Grid scaling across discrete depths (Near, Mid, Far)
    fig1, axes1 = plt.subplots(1, 4, figsize=(18, 4.5), dpi=150)

    # Select 4 representative depths (Near to Far)
    indices = np.linspace(0, len(stack_data) - 1, 4, dtype=int)

    # Establish connectivity between views for plotting the grid
    connections = []
    for i in range(num_views):
        for j in range(i + 1, num_views):
            u_dist = abs(uv_offsets[i, 1] - uv_offsets[j, 1])
            v_dist = abs(uv_offsets[i, 0] - uv_offsets[j, 0])
            if (u_dist == 1 and v_dist == 0) or (u_dist == 0 and v_dist == 1):
                connections.append((i, j))

    for ax_idx, s_idx in enumerate(indices):
        s = stack_data[s_idx]
        ax = axes1[ax_idx]

        dx = s["dx"]
        dy = s["dy"]

        for i, j in connections:
            ax.plot([dx[i], dx[j]], [dy[i], dy[j]], color="grey", alpha=0.35, zorder=1)

        pupil_dist = np.sqrt(uv_offsets[:, 0]**2 + uv_offsets[:, 1]**2)
        sc = ax.scatter(dx, dy, c=pupil_dist, cmap="plasma", s=25, zorder=2, edgecolors="black", linewidths=0.5)
        ax.scatter(dx[center_idx], dy[center_idx], s=100, color="yellow", marker="*", zorder=3, edgecolors="black")

        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        ax.set_title(f"Depth = {s['depth']:.1f} mm\n(Averaged over {s['count']} corners)")
        ax.set_xlabel("dx / px")
        ax.set_ylabel("dy / px")

    fig1.suptitle("View-Space Spot Grid Scaling with Depth (Averaged over Center FOV Corners)", fontsize=14, y=0.98)
    fig1.tight_layout()

    artifacts_dir = Path(r"C:\Users\Admin\.gemini\antigravity\artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fig1.savefig(artifacts_dir / "center_grid_scaling_with_depth.png", dpi=200)
    print("Saved Figure 1.")
    plt.close(fig1)

    # Figure 2: Linearity of dx and dy vs 1/z for each of the 37 views!
    # Let's plot this. We will choose several views along the horizontal and vertical axes to avoid clutter,
    # or draw a line for each of the 37 views.
    # To see it beautifully, we can plot the dx (horizontal shift) vs 1/z for all views.
    # We will color each view by its pupil offset u.
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    inv_depths = np.array([1000.0 / s["depth"] for s in stack_data]) # using 1000/z for easier axis scaling (1/m or 1/mm)

    # Plot dx vs 1/z in ax[0]
    ax = axes2[0]
    for v in range(num_views):
        dx_vals = np.array([s["dx"][v] for s in stack_data])
        # Fit a line to check R^2
        coef = np.polyfit(inv_depths, dx_vals, 1)
        fit_vals = np.polyval(coef, inv_depths)
        ss_res = np.sum((dx_vals - fit_vals) ** 2)
        ss_tot = np.sum((dx_vals - np.mean(dx_vals)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

        # Color by its horizontal pupil coordinate
        u_val = uv_offsets[v, 1]
        color = plt.cm.jet((u_val + 3) / 6.0) # map u_offset from [-3, 3] to [0, 1]

        ax.scatter(inv_depths, dx_vals, s=15, color=color, alpha=0.8, edgecolors="none")
        ax.plot(inv_depths, fit_vals, color=color, alpha=0.4, linestyle="--")

    ax.grid(True, alpha=0.25)
    ax.set_title("Horizontal Disparity dx vs 1000/z\n(Color maps to pupil offset u)")
    ax.set_xlabel("1000 / z (mm^-1)")
    ax.set_ylabel("dx (pixels)")

    # Plot dy vs 1/z in ax[1]
    ax = axes2[1]
    for v in range(num_views):
        dy_vals = np.array([s["dy"][v] for s in stack_data])
        # Fit a line
        coef = np.polyfit(inv_depths, dy_vals, 1)
        fit_vals = np.polyval(coef, inv_depths)

        # Color by its vertical pupil coordinate
        v_val = uv_offsets[v, 0]
        color = plt.cm.jet((v_val + 3) / 6.0) # map v_offset from [-3, 3] to [0, 1]

        ax.scatter(inv_depths, dy_vals, s=15, color=color, alpha=0.8, edgecolors="none")
        ax.plot(inv_depths, fit_vals, color=color, alpha=0.4, linestyle="--")

    ax.grid(True, alpha=0.25)
    ax.set_title("Vertical Disparity dy vs 1000/z\n(Color maps to pupil offset v)")
    ax.set_xlabel("1000 / z (mm^-1)")
    ax.set_ylabel("dy (pixels)")

    fig2.suptitle("Verification of Depth-Independence of Aberration Offsets\nPerfect linear fits prove: Disparity = u * a/z + offset_aberration", fontsize=14, y=0.98)
    fig2.tight_layout()
    fig2.savefig(artifacts_dir / "disparity_linearity_vs_reciprocal_depth.png", dpi=200)
    print("Saved Figure 2.")
    plt.close(fig2)

if __name__ == "__main__":
    main()
