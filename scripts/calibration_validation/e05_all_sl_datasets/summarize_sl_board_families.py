"""Compare native SL board dimensions and residuals without claiming metrology.

Frame statistics are kept separate from pooled adjacent-edge statistics.
An affine grid fit is descriptive only: it never modifies observed XYZ.
"""

from configs.contracts import resolve_runtime_path
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.calibration_validation.common.validate_pnp_sl_reference import dump
from scripts.calibration_validation.common.check_sl_native_geometry import eligible


def distribution(v):
    x = np.asarray(v, float)
    x = x[np.isfinite(x)]
    if not len(x): return dict(n=0)
    return dict(n=len(x), median=float(np.median(x)), p05=float(np.percentile(x,5)),
                p95=float(np.percentile(x,95)), min=float(x.min()), max=float(x.max()))


def summarize(root, output):
    rows, groups, failures = [], [], []
    for summary_path in sorted(root.glob('*/sl_native/summary.json')):
        dataset = summary_path.parent.parent.name
        s = json.loads(summary_path.read_text(encoding='utf8'))
        group_keys = set()
        for sample in s['samples']:
            setname = sample['key'].split('/')[0]
            group_keys.add(setname)
            if not eligible(sample):
                failures.append(dict(dataset=dataset, key=sample['key'], reason=sample.get('failure','not measured')))
                continue
            with np.load(resolve_runtime_path(sample['output_npz'])) as z:
                xyz, rc = z['xyz_cache_observed'], z['row_col']
                mask = z['valid_bilinear_support'] & np.isfinite(xyz).all(1)
                if mask.sum()<6:
                    failures.append(dict(dataset=dataset, key=sample['key'], reason='fewer than 6 valid measured corners'))
                    continue
                nr,nc = np.max(rc,axis=0)+1
                edges = z['adjacent_lengths']; endpoints = np.r_[z['row_endpoint_distances']/(nc-1),z['col_endpoint_distances']/(nr-1)]
                # Affine lattice permits separate H/V pitches and nonorthogonality;
                # these are all reported, not hidden inside a shape score.
                design = np.c_[np.ones(mask.sum()),rc[mask,1],rc[mask,0]]
                coef = np.linalg.lstsq(design, xyz[mask], rcond=None)[0]
                residual = xyz[mask]-design@coef
                hx,vy = coef[1],coef[2]
                h,v = np.linalg.norm(hx),np.linalg.norm(vy)
                angle = np.degrees(np.arccos(np.clip(hx@vy/(h*v),-1,1)))
                center=xyz[mask].mean(0);_,_,vt=np.linalg.svd(xyz[mask]-center,full_matrices=False)
                planar=(xyz[mask]-center)@vt[-1]
                rows.append(dict(dataset=dataset,set=setname,key=sample['key'],detector=sample.get('detector'),
                                 grid_rows=int(nr),grid_columns=int(nc),detected_corner_slots=len(xyz),valid_corners=int(mask.sum()),
                                 median_adjacent_mm=float(np.nanmedian(edges)),median_endpoint_pitch_mm=float(np.nanmedian(endpoints)),
                                 adjacent_p95_minus_p05_mm=float(np.nanpercentile(edges,95)-np.nanpercentile(edges,5)),
                                 affine_pitch_h_mm=float(h),affine_pitch_v_mm=float(v),
                                 affine_hv_ratio=float(h/v),affine_grid_angle_deg=float(angle),
                                 affine_grid_residual_rms_mm=float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))),
                                 plane_rms_mm=float(np.sqrt(np.mean(planar**2))),plane_p95_abs_mm=float(np.percentile(abs(planar),95)),
                                 reference_mean_z_mm=float(center[2]),tilt_from_reference_z_deg=float(np.degrees(np.arccos(abs(vt[-1,2])))),
                                 near_invalid_fraction=float(np.mean(z['local_invalid_fraction_5x5'][mask])),
                                 source_gray=sample['gray_path'],source_npz=sample['output_npz']))
        for setname in sorted(group_keys):
            rr=[r for r in rows if r['dataset']==dataset and r['set']==setname]
            ss=[r for r in s['samples'] if r['key'].split('/')[0]==setname]
            if not rr:
                groups.append(dict(dataset=dataset,set=setname,attempted=len(ss),measured=0));continue
            metrics={k:distribution([r[k] for r in rr]) for k in [
                'median_adjacent_mm','median_endpoint_pitch_mm','affine_pitch_h_mm','affine_pitch_v_mm',
                'affine_hv_ratio','affine_grid_angle_deg','affine_grid_residual_rms_mm','plane_rms_mm',
                'reference_mean_z_mm','tilt_from_reference_z_deg','near_invalid_fraction']}
            groups.append(dict(dataset=dataset,set=setname,attempted=len(ss),measured=len(rr),
                               grid_shapes=sorted({f"{r['grid_columns']}x{r['grid_rows']}" for r in rr}),
                               metrics=metrics,source_summary=str(summary_path)))
    output.mkdir(parents=True,exist_ok=True)
    report=dict(method='Native cached XYZ; frame-equal descriptive distributions. No LF extrinsics or model. Affine grid residual removes global pitch/shear but separately reports H/V pitches and angle; no XYZ correction applied.',
                limits='Measurement spread combines board shape/printing, SL measurement, corner localization, depth filtering and coverage. Not board manufacturing accuracy or calibrated SL absolute accuracy. Source duplicates must be interpreted via source inventory.',
                groups=groups,failures=failures,measured_frames=len(rows))
    dump(output/'board_summary.json',report);dump(output/'board_per_frame.json',rows)
    if rows:
        with (output/'board_per_frame.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps([dict(dataset=g['dataset'],set=g['set'],attempted=g['attempted'],measured=g['measured'],
                            pitch=g.get('metrics',{}).get('median_endpoint_pitch_mm',{}).get('median')) for g in groups]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();summarize(a.root,a.output)
