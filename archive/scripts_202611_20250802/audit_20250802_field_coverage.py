"""Count spatial support of existing 50 mm checker corners; no field fit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'docs/calibration/evidence/20261113_20250802_disp2depth/observations.npz'
OUT = ROOT / 'docs/calibration/evidence/20261113_20250802_field_coverage'
SETS = {'pose1': [1], 'pose2': [2], 'pose3': [3], 'pose6': [6],
        'pose1+2': [1, 2], 'pose3+6': [3, 6]}


def block_support(keys, xy, depth, nx, ny):
    bx = np.clip(np.floor(xy[..., 0] / 1035 * nx).astype(int), 0, nx - 1)
    by = np.clip(np.floor(xy[..., 1] / 775 * ny).astype(int), 0, ny - 1)
    points = np.zeros((ny, nx), dtype=int)
    frames = np.zeros_like(points)
    spans = np.zeros((ny, nx))
    records = []
    for y in range(ny):
        for x in range(nx):
            mask = (by == y) & (bx == x)
            selected_frames = np.any(mask, axis=1)
            z = depth[mask]
            points[y, x] = int(mask.sum())
            frames[y, x] = int(selected_frames.sum())
            spans[y, x] = float(np.ptp(z)) if len(z) else 0.
            frame_medians = [float(np.median(depth[i, mask[i]]))
                             for i in np.flatnonzero(selected_frames)]
            records.append(dict(y_zero_based=y, x_zero_based=x,
                corners=int(points[y, x]), frames=int(frames[y, x]),
                frame_keys=keys[selected_frames].tolist(),
                PnP_Z_range_mm=[float(z.min()), float(z.max())] if len(z) else None,
                PnP_Z_span_mm=float(spans[y, x]),
                frame_median_Z_span_mm=float(np.ptp(frame_medians)) if frame_medians else 0.))
    # These are descriptive screens, not a calibration-accuracy guarantee.
    screen = (points >= 20) & (frames >= 3) & (spans >= 300)
    assert points.sum() == len(keys) * 88
    return dict(grid_xy=[nx, ny], total_blocks=nx * ny,
        occupied_blocks=int((points > 0).sum()),
        blocks_with_at_least_3_frames=int((frames >= 3).sum()),
        descriptive_screen_blocks=int(screen.sum()),
        corners_yx=points.tolist(), independent_frames_yx=frames.tolist(),
        PnP_Z_span_mm_yx=spans.tolist(), blocks=records)


def plots(result):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for row, name in enumerate(('pose1+2', 'pose3+6')):
        for col, grid in enumerate(('4x3', '7x5')):
            data = result['sets'][name]['complete_nine_views']['grids'][grid]
            counts = np.asarray(data['independent_frames_yx'])
            ax = axes[row, col]
            colors = np.ma.masked_where(counts == 0, counts)
            cmap = plt.get_cmap('YlGnBu').copy()
            cmap.set_bad('#ead9d9')
            ax.imshow(colors, cmap=cmap, vmin=0, vmax=31, aspect='auto')
            points = np.asarray(data['corners_yx'])
            for y, x in np.ndindex(counts.shape):
                label = f'{counts[y,x]} frames\n{points[y,x]} corners' if col == 0 else str(counts[y, x])
                ax.text(x, y, label, ha='center', va='center', fontsize=10,
                        color='white' if counts[y, x] > 16 else '#222222')
            ax.set(title=f'{name}, {grid}: {data["occupied_blocks"]}/{data["total_blocks"]} occupied',
                   xlabel='Canonical image x block (left to right)',
                   ylabel='Canonical image y block (top to bottom)',
                   xticks=np.arange(counts.shape[1]), yticks=np.arange(counts.shape[0]))
            ax.set_xticks(np.arange(-.5, counts.shape[1], 1), minor=True)
            ax.set_yticks(np.arange(-.5, counts.shape[0], 1), minor=True)
            ax.grid(which='minor', color='white', linewidth=2)
            ax.tick_params(which='minor', bottom=False, left=False)
    fig.suptitle('50mm checkerboard field support\nOnly complete 9-view frames; uniform spatial blocks, not field control nodes')
    fig.savefig(OUT / 'merged_spatial_support.png', dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(INPUT) as obs:
        keys = obs['keys']
        xy = obs['centers_canonical_zero_based']
        depth = obs['PnP_Z_mm']
        complete = np.isfinite(obs['corners_source_zero_based']).all(axis=(1, 2, 3))
    assert xy.shape == (56, 88, 2) and depth.shape == (56, 88)
    assert np.isfinite(xy).all() and np.isfinite(depth).all()
    groups = np.array([int(str(k).split('/')[0].removeprefix('checkboard_pose')) for k in keys])
    result = dict(input=str(INPUT), input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        image_size_hw=[775, 1035], coordinates='Canonical zero-based central corners, same image reflection as K/PnP; equal-width spatial bins [0,W),[0,H).',
        complete_view_rule='All 9 selected source pages have all 88 finite aligned corners; conservative availability for a common 8-side-view field.',
        descriptive_screen='At least20 unique corner locations,3 distinct frames,and300mm per-corner PnP Z span; a diagnostic only,not an accuracy guarantee.',
        limitation='Occupied blocks do not mean complete pixel coverage or supported bilinear control nodes. These data cover the 9 selected cross views, not all81 angular views.',
        sets={})
    for name, ids in SETS.items():
        selection = np.isin(groups, ids)
        row = dict(groups=ids)
        for mode, mask in [('center_only', selection), ('complete_nine_views', selection & complete)]:
            row[mode] = dict(frames=int(mask.sum()), corners=int(mask.sum()) * 88,
                corners_xy_range=[xy[mask].reshape(-1, 2).min(0).tolist(), xy[mask].reshape(-1, 2).max(0).tolist()],
                grids={f'{nx}x{ny}': block_support(keys[mask], xy[mask], depth[mask], nx, ny)
                       for nx, ny in [(3, 3), (4, 3), (7, 5)]})
        result['sets'][name] = row
        merged = row['complete_nine_views']['grids']['4x3']
        print(name, row['complete_nine_views']['frames'], 'frames;',
              merged['occupied_blocks'], '/12 occupied;', merged['blocks_with_at_least_3_frames'], '/12 with3+frames')
    (OUT / 'coverage.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    plots(result)


if __name__ == '__main__':
    main()
