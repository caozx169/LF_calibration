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
    impts2d_valid = mat["impts2d_valid"] # (numPoints, 2, numViews)
    uv_offsets = mat["uv_offsets"]       # (numViews, 2)

    num_points, _, num_views = impts2d_valid.shape
    print(f"Loaded {num_points} points and {num_views} views.")

    # Find center view index (where uv_offset is [0, 0])
    center_idx = np.where((uv_offsets[:, 0] == 0) & (uv_offsets[:, 1] == 0))[0][0]
    print(f"Center view index: {center_idx}")

    # Get center view coordinates of all points
    x_c = impts2d_valid[:, 0, center_idx]
    y_c = impts2d_valid[:, 1, center_idx]

    # Image size is (400, 608). Let's define the target coordinates
    img_h, img_w = 400, 608
    targets = {
        "Center": (img_w / 2, img_h / 2),
        "Top-Left": (img_w * 0.15, img_h * 0.15),
        "Top-Right": (img_w * 0.85, img_h * 0.15),
        "Bottom-Left": (img_w * 0.15, img_h * 0.85),
        "Bottom-Right": (img_w * 0.85, img_h * 0.85),
    }

    # Find the closest point for each target
    selected_indices = {}
    for name, (tx, ty) in targets.items():
        dists = (x_c - tx) ** 2 + (y_c - ty) ** 2
        # Ensure we only pick points that are valid (not NaN) in all views
        valid_mask = np.all(np.isfinite(impts2d_valid), axis=(1, 2))
        dists[~valid_mask] = np.inf
        idx = np.argmin(dists)
        selected_indices[name] = idx
        print(f"Selected {name} corner at index {idx} with center-view coord ({x_c[idx]:.1f}, {y_c[idx]:.1f})")

    # Set up matplotlib figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=150)
    axes_flat = axes.flatten()

    # We have 5 targets, so we use subplots 0, 1, 3, 4, 5
    subplot_mapping = {
        "Top-Left": 0,
        "Center": 1,
        "Top-Right": 2,
        "Bottom-Left": 3,
        None: 4, # We will use this to draw a schema of FOV
        "Bottom-Right": 5,
    }

    # Let's draw the FOV schema in subplot 4
    ax_schema = axes_flat[4]
    ax_schema.set_xlim(0, img_w)
    ax_schema.set_ylim(img_h, 0) # Invert y-axis for image coordinates
    ax_schema.set_aspect("equal")
    ax_schema.set_title("Field of View Layout")
    ax_schema.grid(True, alpha=0.3)

    # Plot all valid corners as tiny grey dots
    ax_schema.scatter(x_c, y_c, s=1, color="lightgrey", alpha=0.5)

    colors = {
        "Center": "red",
        "Top-Left": "blue",
        "Top-Right": "green",
        "Bottom-Left": "orange",
        "Bottom-Right": "purple",
    }

    # Plot selected targets on the schema
    for name, idx in selected_indices.items():
        ax_schema.scatter(x_c[idx], y_c[idx], s=50, color=colors[name], marker="o", edgecolors="black", label=name)
    ax_schema.legend(loc="lower center", fontsize=8, ncol=2)

    # Establish connectivity between views for plotting the grid
    # Two views are connected if their L1 distance in uv_offsets space is exactly 1
    connections = []
    for i in range(num_views):
        for j in range(i + 1, num_views):
            u_dist = abs(uv_offsets[i, 1] - uv_offsets[j, 1])
            v_dist = abs(uv_offsets[i, 0] - uv_offsets[j, 0])
            if (u_dist == 1 and v_dist == 0) or (u_dist == 0 and v_dist == 1):
                connections.append((i, j))

    # Now plot each target's view-space spot diagram
    for name, idx in selected_indices.items():
        ax_idx = subplot_mapping[name]
        ax = axes_flat[ax_idx]

        # Get coordinates for this point across all views
        # Shape: (2, numViews)
        pt_coords = impts2d_valid[idx]
        px = pt_coords[0]
        py = pt_coords[1]

        # Compute relative coordinate shifts from center view
        dx = px - px[center_idx]
        dy = py - py[center_idx]

        # Draw the connectivity grid lines
        for i, j in connections:
            ax.plot([dx[i], dx[j]], [dy[i], dy[j]], color="grey", alpha=0.35, zorder=1)

        # Draw scatter dots for all views, colored by their radial distance in pupil space
        # We can color them using their u, v pupil coordinates
        pupil_dist = np.sqrt(uv_offsets[:, 0]**2 + uv_offsets[:, 1]**2)
        sc = ax.scatter(dx, dy, c=pupil_dist, cmap="plasma", s=25, zorder=2, edgecolors="black", linewidths=0.5)

        # Highlight the center view [0,0] as a star
        ax.scatter(dx[center_idx], dy[center_idx], s=120, color="yellow", marker="*", zorder=3, edgecolors="black")

        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_title(f"{name}\nCenter view: ({x_c[idx]:.1f}, {y_c[idx]:.1f})")
        ax.set_xlabel("dx / px")
        ax.set_ylabel("dy / px")

        # Add colorbar to show pupil radius
        if ax_idx == 2:
            fig.colorbar(sc, ax=ax, label="Pupil radius offset")

    fig.suptitle("0524 Dataset: View-Space Spot Diagrams (Ray Aberration footprints)\nYellow star is the center view [0,0]", fontsize=14, y=0.98)
    fig.tight_layout()

    # Save the output image in the artifacts folder
    artifacts_dir = Path(r"C:\Users\Admin\.gemini\antigravity\artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifacts_dir / "spot_diagram.png"
    fig.savefig(out_path, dpi=200)
    print(f"Saved spot diagram figure to {out_path}")
    plt.close(fig)

if __name__ == "__main__":
    main()
