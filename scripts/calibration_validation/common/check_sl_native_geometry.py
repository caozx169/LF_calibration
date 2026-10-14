"""Read cached SL observations only; no LF pose, metric board fit or model."""

from configs.contracts import resolve_runtime_path

from configs.contracts import RUNS_ROOT
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.io import loadmat


def stats(values):
    x = np.asarray(values).ravel()
    x = x[np.isfinite(x)]
    if not len(x):
        return {'n': 0}
    return {'n': int(len(x)), 'median': float(np.median(x)),
            'mean': float(x.mean()), 'p05': float(np.percentile(x, 5)),
            'p95': float(np.percentile(x, 95)), 'min': float(x.min()), 'max': float(x.max())}


def eligible(row):
    return row.get('detected',False) and row.get('output_npz') and row.get('measurement_status') not in ['detector_false_positive','non_checkerboard_target','unmatched_partial_grid']


def refresh_aggregates(output):
    path = output/'summary.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    report['method'] = 'Actual detector and rectangular grid are recorded per sample (MATLAB auto-grid or fixed-pattern OpenCV SB). Direct bilinear native cached XYZ with four valid support pixels; no metric board-scale adjustment.'
    report['detected_count'] = sum(bool(s.get('detected')) for s in report['samples'])
    report['measurement_eligible_count'] = sum(bool(eligible(s)) for s in report['samples'])
    report['aggregation_rule'] = 'detected true AND not false-positive/non-checkerboard/unmatched partial; original NPZ retained but excluded'
    groups = {}
    all_lengths = []
    for name in sorted({s['key'].split('/')[0] for s in report['samples']}):
        rows = [s for s in report['samples'] if s['key'].startswith(name+'/')]
        lengths, residuals = [], []
        for row in rows:
            if eligible(row):
                with np.load(resolve_runtime_path(row['output_npz'])) as z:
                    lengths.extend(z['adjacent_lengths'])
                    residuals.extend(np.abs(z['plane_signed_residual']))
        all_lengths.extend(lengths)
        groups[name] = {'samples':len(rows),'detected':sum(bool(s.get('detected')) for s in rows),
                        'measurement_eligible':sum(bool(eligible(s)) for s in rows),
                        'adjacent_length_mm':stats(lengths),'plane_abs_residual_mm':stats(residuals)}
    report['by_set'] = groups
    report['aggregate_adjacent_length'] = stats(all_lengths)
    report.pop('aggregate_warning',None)
    path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    endpoint_summary(output)
    return report


def endpoint_summary(output):
    """Aggregate saved observations only; never fit a nominal board scale."""
    result = {'units': 'mm (SL cache convention)',
              'scope': 'Inner-corner endpoints span nc-1 horizontal / nr-1 vertical intervals; not physical outer board size; legacy per_10/per_7 keys mean per actual interval count',
              'groups': {}}
    for name in sorted({p.name.split('__')[0] for p in output.glob('*.npz')}):
        values = {k: [] for k in ['adjacent_lengths', 'horizontal_steps', 'vertical_steps',
                                 'row_endpoint_distances', 'col_endpoint_distances',
                                 'row_endpoint_per_10', 'col_endpoint_per_7']}
        manifest = json.loads((output/'summary.json').read_text(encoding='utf-8'))
        files = [Path(resolve_runtime_path(s['output_npz'])) for s in manifest['samples'] if s['key'].startswith(name+'/')
                 and eligible(s)]
        for path in files:
            with np.load(path) as data:
                for k in ['adjacent_lengths', 'row_endpoint_distances', 'col_endpoint_distances']:
                    values[k].extend(data[k])
                nr, nc = data['pattern_rc'] if 'pattern_rc' in data else (8, 11)
                nh = int(nr*(nc-1))
                values['horizontal_steps'].extend(data['adjacent_lengths'][:nh])
                values['vertical_steps'].extend(data['adjacent_lengths'][nh:])
                values['row_endpoint_per_10'].extend(data['row_endpoint_distances'] / (nc-1))
                values['col_endpoint_per_7'].extend(data['col_endpoint_distances'] / (nr-1))
        result['groups'][name] = {'samples': len(files), **{k: stats(v) for k, v in values.items()}}
    (output/'endpoint_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    return result


def measure(gray_path, output, pattern=(11, 8), matlab_first=False, require_pattern=False):
    prefix = gray_path.with_suffix('')
    row = {'key': gray_path.parent.name + '/' + gray_path.stem,
           'gray_path': str(gray_path), 'xyz_paths': [str(prefix) + '_' + c + '.tif' for c in 'xyz']}
    gray = cv2.imread(str(gray_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError('Cannot read grayscale')
    nc, nr = pattern
    ok, corners = (False, None) if matlab_first else cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    row['detector'] = 'opencv_SB'
    detection_ids = np.arange(nr*nc)
    fallback = output / (gray_path.parent.name + '__' + gray_path.stem + '_matlab.mat')
    if not ok and fallback.exists():
        mat = loadmat(fallback)
        pts = mat['points']
        br = mat['boardSize'].ravel().astype(int)-1
        if len(br)==2 and np.all(br>=2) and pts.shape == (int(np.prod(br)), 2):
            nr, nc = map(int, br)
            # MATLAB generateCheckerboardPoints([9,12]) has y fast (8), x slow (11).
            detection_ids = np.arange(nr*nc).reshape(nc, nr).T.ravel()
            corners = (pts[detection_ids]-1)[:, None, :]
            ok = True
            row['detector'] = 'MATLAB detectCheckerboardPoints fallback, MinCornerMetric=0.1'
            row['original_detector_order'] = f'MATLAB y-fast{nr} x-slow{nc}; 1-based xy converted to zero-based'
    row['detected'] = bool(ok)
    if ok and require_pattern and (nc,nr)!=pattern:
        row.update(detected=False, measurement_status='unmatched_partial_grid',
                   detected_pattern_rc=[nr,nc], failure='Auto grid does not match known pattern; origin unknown; original MATLAB coordinates retained')
        return row
    if not ok:
        row['failure'] = 'SL corner detection unavailable/failed; not a depth-quality exclusion'
        return row
    xy = corners[:, 0].astype(np.float64)
    xyz = np.stack([tifffile.imread(p) for p in row['xyz_paths']], axis=-1)
    if xyz.shape[:2] != gray.shape:
        raise ValueError(f'SL gray/XYZ pixel domains differ: {gray.shape} vs {xyz.shape[:2]}')
    h, w = xyz.shape[:2]
    # Cache keeps x/y and z=1500-native_z. Native all-zero XYZ becomes (0,0,1500).
    valid_map = np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0)
    native_zero = (xyz[..., 0] == 0) & (xyz[..., 1] == 0) & (xyz[..., 2] == 1500)
    cache_zero = (xyz == 0).all(-1)
    valid_map &= ~native_zero & ~cache_zero
    n = nr*nc
    observed = np.full((n, 3), np.nan)
    valid = np.zeros(n, bool)
    local_invalid_fraction = np.full(n, np.nan)
    local_z_span = np.full(n, np.nan)
    for i, (x, y) in enumerate(xy):
        if not np.isfinite([x,y]).all():
            continue
        xi, yi = int(np.floor(x)), int(np.floor(y))
        if not (0 <= xi < w-1 and 0 <= yi < h-1):
            continue
        patch = xyz[max(0, yi-2):min(h, yi+3), max(0, xi-2):min(w, xi+3)]
        pm = valid_map[max(0, yi-2):min(h, yi+3), max(0, xi-2):min(w, xi+3)]
        local_invalid_fraction[i] = 1-pm.mean()
        if pm.any():
            local_z_span[i] = np.ptp(patch[..., 2][pm])
        if not valid_map[yi:yi+2, xi:xi+2].all():
            continue
        dx, dy = x-xi, y-yi
        weights = np.array([[(1-dx)*(1-dy), dx*(1-dy)], [(1-dx)*dy, dx*dy]])
        observed[i] = np.sum(xyz[yi:yi+2, xi:xi+2] * weights[..., None], axis=(0, 1))
        valid[i] = True
    ids = np.arange(n).reshape(nr, nc)
    pairs_h = np.stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()], axis=-1)
    pairs_v = np.stack([ids[:-1].ravel(), ids[1:].ravel()], axis=-1)
    pairs = np.concatenate([pairs_h, pairs_v])
    lengths = np.linalg.norm(observed[pairs[:, 1]]-observed[pairs[:, 0]], axis=1)
    row_widths = np.linalg.norm(observed[ids[:, -1]]-observed[ids[:, 0]], axis=1)
    col_heights = np.linalg.norm(observed[ids[-1]]-observed[ids[0]], axis=1)
    plane_signed = np.full(n, np.nan)
    center = normal = np.full(3, np.nan)
    if valid.sum() >= 3:
        center = observed[valid].mean(0)
        _, _, vh = np.linalg.svd(observed[valid]-center, full_matrices=False)
        normal = vh[-1]
        plane_signed[valid] = (observed[valid]-center) @ normal
    # A flag is descriptive invalid support, not an invented acceptance threshold.
    output.mkdir(parents=True, exist_ok=True)
    npz = output / (gray_path.parent.name + '__' + gray_path.stem + '.npz')
    np.savez_compressed(npz, key=row['key'], pixel_xy=xy, corner_id=np.arange(n), pattern_rc=[nr,nc],
                        original_detector_index=detection_ids,
                        row_col=np.stack(np.unravel_index(np.arange(n), (nr, nc)), axis=-1),
                        xyz_cache_observed=observed, valid_bilinear_support=valid,
                        local_invalid_fraction_5x5=local_invalid_fraction,
                        local_z_span_5x5=local_z_span, adjacency=pairs,
                        adjacent_lengths=lengths, row_endpoint_distances=row_widths,
                        col_endpoint_distances=col_heights, plane_center=center,
                        plane_normal=normal, plane_signed_residual=plane_signed)
    row.update(corners=n, pattern_rc=[nr,nc], valid_corners=int(valid.sum()), output_npz=str(npz),
               measurement_status='fixed_pattern_detected' if row['detector']=='opencv_SB' else 'auto_pattern_requires_image_QA',
               pixel_domain='native SL grayscale/depth-cache, zero-based x,y',
               saved_order=f'row-major {nr} rows x {nc} columns; x-column varies fastest',
               orientation='per-detector board orientation; NOT matched to LF; 180-degree ambiguity unresolved',
               invalid_support_corners=int((~valid).sum()),
               corners_near_invalid_depth=int(np.sum(local_invalid_fraction > 0)),
               corner_z=stats(observed[:, 2]), adjacent_length=stats(lengths),
               horizontal_length=stats(lengths[:len(pairs_h)]), vertical_length=stats(lengths[len(pairs_h):]),
               inner_grid_width_10_intervals=stats(row_widths), inner_grid_height_7_intervals=stats(col_heights),
               inner_grid_width=stats(row_widths), inner_grid_height=stats(col_heights),
               horizontal_intervals=nc-1, vertical_intervals=nr-1,
               local_z_span_5x5=stats(local_z_span), plane_absolute_residual=stats(np.abs(plane_signed)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-root', type=Path, default=Path('D:/BBNC/Dataset/20251222/depth_cache'))
    ap.add_argument('--output', type=Path, default=RUNS_ROOT / 'calibration/20260930_reference_checks/sl_native')
    ap.add_argument('--sets', nargs='+', default=['checkerboard','checkerboard2'])
    ap.add_argument('--pattern', nargs=2, type=int, default=[11,8])
    ap.add_argument('--matlab-first', action='store_true', help='Use saved auto-pattern MATLAB detections; missing detections remain failures')
    ap.add_argument('--require-pattern', action='store_true', help='Reject unknown-origin smaller auto grids for known boards')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    qa_path = args.output/'qa_annotations.json'
    qa = json.loads(qa_path.read_text(encoding='utf-8')) if qa_path.exists() else {}
    cv2.setNumThreads(2)
    paths = [p for name in args.sets for p in sorted((args.cache_root/name).glob('*.png'))]
    report = {'method': 'Actual detector/grid recorded per sample; MATLAB auto-grid or fixed-pattern OpenCV SB; direct bilinear cached XYZ, all four support pixels valid, no board-scale fit',
              'plane_method': 'Unweighted SVD plane of directly observed valid corners, descriptive only; does not change coordinates',
              'coordinates': 'cache x,y,z=1500-nativeZ; reflection and translation preserve Euclidean distance, as would Y flip',
              'units': 'SL SDK/cache metric convention treated as mm; no external length standard independently verified',
              'cache_provenance': 'process_mpdat applies SDK RemoveBurrps before float XYZ; therefore cached SL observations are already SDK filtered',
              'invalid_rule': 'nonfinite, z<=0, cache XYZ=(0,0,0), or native XYZ=0 represented as cache (0,0,1500); zero x/y separately is not invalid',
              'mixed_edge_limit': '5x5 invalid fraction and z span recorded; no arbitrary depth-jump threshold or blanket edge rejection; valid but mixed corners may remain',
              'pattern': list(args.pattern), 'auto_pattern_from_matlab': args.matlab_first,
              'nominal_spacing_not_used': True,
              'attempted': len(paths), 'samples': []}
    for p in paths:
        try:
            row = measure(p, args.output, tuple(args.pattern), args.matlab_first, args.require_pattern)
        except Exception as e:
            row = {'key': p.parent.name+'/'+p.stem, 'gray_path': str(p), 'detected': False, 'failure': repr(e)}
        if row['key'] in qa:
            row.update(qa[row['key']])
        report['samples'].append(row)
        (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(row['key'], row.get('valid_corners', row.get('failure')), flush=True)
    report['detected_count'] = sum(s['detected'] for s in report['samples'])
    vals = []
    for s in report['samples']:
        if eligible(s):
            with np.load(resolve_runtime_path(s['output_npz'])) as d:
                vals.extend(d['adjacent_lengths'])
    report['aggregate_adjacent_length'] = stats(vals)
    report['by_set'] = {}
    for name in args.sets:
        rows = [s for s in report['samples'] if s['key'].startswith(name+'/')]
        lengths, residuals = [], []
        for row in rows:
            if not eligible(row):
                continue
            with np.load(resolve_runtime_path(row['output_npz'])) as data:
                lengths.extend(data['adjacent_lengths'])
                residuals.extend(np.abs(data['plane_signed_residual']))
        report['by_set'][name] = {
            'samples': len(rows), 'detected': sum(s['detected'] for s in rows),
            'matlab_fallback': sum(s.get('detector', '').startswith('MATLAB') for s in rows),
            'adjacent_length_mm': stats(lengths), 'plane_abs_residual_mm': stats(residuals),
            'invalid_support_corners': sum(s.get('invalid_support_corners', 0) for s in rows),
            'near_invalid_corners': sum(s.get('corners_near_invalid_depth', 0) for s in rows)}
    (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    report = refresh_aggregates(args.output)
    print(json.dumps({k:v for k,v in report.items() if k!='samples'}), flush=True)


if __name__ == '__main__':
    main()
