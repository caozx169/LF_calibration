"""Evaluate a new field-position group with fixed deployed calibrations."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', type=Path, required=True)
    parser.add_argument('--reference-m', type=float, required=True)
    parser.add_argument('--reference-source', required=True)
    parser.add_argument('--bundle', type=Path, default=Path('D:/20261020_analysis/calibration_bundle'))
    parser.add_argument('--runtime', type=Path, help='Directory containing the deployed TargetMeter and its helpers')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.runtime is not None:
        sys.path.insert(0, str(args.runtime))
    from measure_20261020_target import TargetMeter, read_mono8, extract_views
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    model = TargetMeter(args.bundle / 'model_mean4_x_oldwhite.json')
    circle = TargetMeter(args.bundle / 'circle_lookup_newwhite.json')
    plain = json.loads((args.bundle / 'model_mean4_plain_oldwhite.json').read_text(encoding='utf-8'))
    rows = []
    for path in sorted(args.group.glob('*.raw')):
        raw = read_mono8(path)
        result = model.measure(raw, path)
        cx, cy, radius = result['target_full_xy_radius']
        views = extract_views(raw, model.mx, model.my)
        yy, xx = np.indices(views.shape[1:])
        mask = (xx-cx)**2 + (yy-cy)**2 <= (.6*radius)**2
        row = dict(model=result,
                   reference_m=args.reference_m,
                   error_m=result['depth_m']-args.reference_m,
                   model_plain_depth_m=plain['A']/(result['disparity']-plain['C']),
                   center_inner_roi_saturated_fraction=float(np.mean(views[4][mask] >= 254.5)))
        try:
            row['circle'] = circle.measure(raw, path)
            row['circle_error_m'] = row['circle']['depth_m']-args.reference_m
        except (ValueError, AssertionError) as exc:
            row['circle'] = dict(valid=False, reason=str(exc) or type(exc).__name__)
        preview = cv2.flip(model.preview(raw, (cx, cy, radius)), 0)
        if not cv2.imwrite(str(args.output / (path.stem+'.jpg')), preview):
            raise RuntimeError('Could not write preview')
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if not rows:
        raise ValueError('No RAW files found')
    depths = np.array([r['model']['depth_m'] for r in rows])
    errors = depths-args.reference_m
    report = dict(protocol='Fixed existing profiles; no fitting or model updates. Reference only enters error computation.',
                  reference_source=args.reference_source,
                  camera_or_target_motion='Not yet confirmed',
                  group=str(args.group), count=len(rows),
                  training_field_box_xy=model.cal['training_field_box_xy'],
                  mean_depth_m=float(depths.mean()), mean_error_m=float(errors.mean()),
                  max_absolute_error_m=float(np.abs(errors).max()),
                  depth_std_m=float(depths.std(ddof=1)) if len(depths)>1 else None,
                  frames=rows)
    (args.output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='frames'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
