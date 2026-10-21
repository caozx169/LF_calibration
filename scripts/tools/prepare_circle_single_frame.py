"""Prepare one new Mono8 capture using the fixed 1019 camera calibration."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from analyze_20261019_circle_disparity import build_sampling_maps, extract_views, read_mono8
from circle_target_subpixel import measure_disk
from probe_circle_v5 import crop_origin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True, help='Existing validated_inner_disk directory')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    raw = read_mono8(args.raw)
    centers = np.load(args.base/'mla_centers_ideal.npy')
    assert centers.shape == (537, 717, 2)
    mx, my, *_ = build_sampling_maps(centers)
    views = extract_views(raw, mx, my)
    disk = measure_disk(views[4])
    if not disk['valid']:
        raise ValueError(f"Target detection failed: coverage={disk['coverage']}, edge RMS={disk['edge_rms']}")
    white = np.load(args.base.parent/'white_mean.npy')
    assert white.shape == raw.shape
    white_views = extract_views(white, mx, my)
    scale = float(np.percentile(white_views[white_views > 0], 99.95))
    gain = np.clip(white_views/(scale+1e-6), 0, 1)
    gain = np.maximum(gain, .8*gain[4:5])
    gain = np.maximum(gain, 1e-6)
    normalized = np.clip(views/gain/320, 0, 1)
    x0, y0 = crop_origin(disk['cx'], disk['cy'], *views.shape[1:])
    stack = np.ascontiguousarray(normalized[:, y0:y0+512, x0:x0+512], dtype=np.float32)
    assert stack.shape == (9, 512, 512) and np.isfinite(stack).all()
    circle = [disk['cx']-x0, disk['cy']-y0, disk['radius']]
    np.save(args.out/'views_white320_cross9.npy', stack)
    np.save(args.out/'center_raw_subview.npy', views[4])
    preview = cv2.cvtColor(np.rint(normalized[4]*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    center = (int(round(disk['cx'])), int(round(disk['cy'])))
    cv2.circle(preview, center, int(round(disk['radius'])), (0, 200, 255), 1)
    cv2.circle(preview, center, int(round(.6*disk['radius'])), (0, 255, 0), 1)
    cv2.rectangle(preview, (x0, y0), (x0+511, y0+511), (255, 160, 0), 1)
    assert cv2.imwrite(str(args.out/'target_detection.png'), preview)
    assert cv2.imwrite(str(args.out/'center_view.png'), np.rint(normalized[4]*255).astype(np.uint8))
    result = dict(source=str(args.raw.resolve()), calibration_base=str(args.base.resolve()),
        raw_shape=list(raw.shape), raw_dtype=str(raw.dtype), raw_mean=float(raw.mean()),
        raw_saturated_fraction=float(np.mean(raw==255)), angular_grid=13, angular_stride=1,
        white_scale=scale, preprocessing='Fixed white P99.95; floor=0.8*center; /320; native pixels; no resize',
        circle_full_xy_radius=[disk['cx'],disk['cy'],disk['radius']], circle_crop_xy_radius=circle,
        circle_edge_coverage=disk['coverage'], circle_edge_rms_px=disk['edge_rms'],
        circle_contrast_dn=disk['contrast'], crop_xy=[x0,y0], input_min=float(stack.min()),
        input_max=float(stack.max()), views_file=str(args.out/'views_white320_cross9.npy'))
    (args.out/'preprocessing.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
