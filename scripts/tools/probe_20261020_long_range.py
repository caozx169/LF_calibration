"""Inspect and evaluate groups 26-45 without modifying deployed inference assets."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def locate(view, original_detector, measure_disk):
    try:
        result = original_detector(view)
        return result, 'existing_detector'
    except ValueError:
        pass
    lo, hi = np.percentile(view, [5, 95])
    scaled = np.clip((view-lo)/max(hi-lo, 1e-6)*255, 0, 255).astype(np.uint8)
    circles = cv2.HoughCircles(cv2.GaussianBlur(scaled, (5, 5), 1), cv2.HOUGH_GRADIENT,
                              1, 25, param1=80, param2=28, minRadius=20, maxRadius=110)
    valid = []
    if circles is not None:
        for cx, cy, radius in circles[0][:20]:
            for r in [radius, .75*radius]:
                if min(cx-r, cy-r, view.shape[1]-1-cx-r, view.shape[0]-1-cy-r) < 7:
                    continue
                try:
                    result = measure_disk(view, [cx, cy, r])
                    if result['valid']:
                        valid.append(result)
                except ValueError:
                    pass
    if not valid:
        raise ValueError('No valid target with original or smaller-radius detector')
    return min(valid, key=lambda x:x['edge_rms']), 'smaller_radius_detector'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['inspect', 'infer'], required=True)
    parser.add_argument('--root', type=Path, default=Path('D:/20261020'))
    parser.add_argument('--output', type=Path, default=Path('D:/20261020_analysis/long_range_26_45'))
    parser.add_argument('--runtime', type=Path, default=Path('D:/20261020_viewer'))
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime))
    from measure_20261020_target import TargetMeter, read_mono8, extract_views
    from analyze_20261020_recalibration import locate_anywhere
    from circle_target_subpixel import measure_disk
    from analyze_20261019_circle_disparity import VIEW_OFFSETS
    from scipy.interpolate import PchipInterpolator
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    condition_path=args.output/'capture_conditions.json'
    conditions=json.loads(condition_path.read_text(encoding='utf-8')) if condition_path.exists() else None
    bundle = Path('D:/20261020_analysis/calibration_bundle')
    model = TargetMeter(bundle/'model_mean4_x_oldwhite.json')
    circle = TargetMeter(bundle/'circle_lookup_newwhite.json')
    plain = json.loads((bundle/'model_mean4_plain_oldwhite.json').read_text(encoding='utf-8'))
    direct = {26:26.776, 29:29.726, 32:32.128, 35:38.114, 38:44.148, 41:47.338}
    anchors = {p:max(k for k in [26,29,32,35,38,41,43] if k<=p) for p in range(26,46)}
    reference = dict(direct)
    reference[43] = 47.338+18*.6
    if args.stage == 'inspect':
        rows=[]; panels=[]
        for group in range(26,46):
            path=sorted((args.root/f'{group:02d}').glob('*.raw'))[0]
            raw=read_mono8(path)
            views=extract_views(raw,model.mx,model.my)
            row=dict(group=group,raw=str(path),nominal_anchor_m=reference[anchors[group]])
            try:
                target,detector=locate(views[4],locate_anywhere,measure_disk)
                seed=[target[k] for k in ['cx','cy','radius']]
                row.update(target=seed,detector=detector,edge_rms=target['edge_rms'],coverage=target['coverage'])
            except ValueError as exc:
                seed=None;row['error']=str(exc)
            preview=cv2.flip(model.preview(raw,seed),0)
            cv2.imwrite(str(args.output/f'group{group:02d}_preview.png'),preview)
            panel=cv2.resize(preview,(430,322))
            panel=cv2.copyMakeBorder(panel,30,0,0,0,cv2.BORDER_CONSTANT,value=(245,245,245))
            title=f'{group:02d}  anchor ~{reference[anchors[group]]:.2f} m'
            cv2.putText(panel,title,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA)
            panels.append(panel);rows.append(row)
        sheet=np.vstack([np.hstack(panels[i:i+4]) for i in range(0,20,4)])
        cv2.imwrite(str(args.output/'contact_sheet.jpg'),sheet)
        save(args.output/'inspection.json',rows)
        print(json.dumps(rows,indent=2),flush=True)
        return
    inspected={r['group']:r for r in json.loads((args.output/'inspection.json').read_text(encoding='utf-8'))}
    model.load_model()
    offsets=np.asarray(VIEW_OFFSETS)[:,::-1]
    lookup=PchipInterpolator(circle.cal['disparity_knots'],circle.cal['inverse_distance_knots'],extrapolate=False)
    rows=[]
    for group in range(26,46):
        for repeat,path in enumerate(sorted((args.root/f'{group:02d}').glob('*.raw')),1):
            anchor=anchors[group]
            row=dict(group=group,repeat=repeat,raw=str(path),anchor_group=anchor,
                     reference_m=reference[anchor],
                     reference_kind='laser_direct' if group in direct else ('tile_estimate' if group==43 else 'field_shift_reference_pending'),
                     reference_note='Shift groups retain anchor as a provisional comparator until motion geometry is confirmed.')
            if conditions and row['reference_kind']=='field_shift_reference_pending':
                row['reference_kind']=conditions['field_reference_kind']
                row['reference_note']=conditions['field_reference_note']
            try:
                raw=read_mono8(path);views=extract_views(raw,model.mx,model.my)
                if 'target' not in inspected[group]:raise ValueError('First-frame target was not detected; inspect before inference')
                target=measure_disk(views[4],inspected[group]['target'])
                if not target['valid']:raise ValueError('Target edge validation failed')
                cx,cy,rad=[target[k] for k in ['cx','cy','radius']]
                row.update(target_full_xy_radius=[cx,cy,rad],edge_rms=target['edge_rms'],edge_coverage=target['coverage'])
                d,z=model._model_measure(views,cx,cy,rad)
                zp=float(plain['A']/(d-plain['C']))
                yy,xx=np.indices(views.shape[1:]);mask=(xx-cx)**2+(yy-cy)**2<(.6*rad)**2
                row.update(model_disparity=d,model_x_depth_m=z,model_plain_depth_m=zp,
                           model_x_error_m=z-row['reference_m'],model_plain_error_m=zp-row['reference_m'],
                           center_roi_sat_fraction=float(np.mean(views[4][mask]>=254.5)),
                           center_roi_mean_dn=float(np.mean(views[4][mask])))
                # Export quantitative decoded cross9 values, not display-normalized images.
                if repeat==1:
                    np.save(args.output/f'group{group:02d}_cross9_sensor_dn.npy',views)
                cv=extract_views(raw,circle.mx,circle.my)
                detected=[measure_disk(v,[cx,cy,rad]) for v in cv]
                row['circle_all_views_valid']=all(t['valid'] for t in detected)
                row['circle_edge_rms_max']=float(max(t['edge_rms'] for t in detected))
                if row['circle_all_views_valid']:
                    xy=np.array([[t['cx'],t['cy']] for t in detected])
                    cd=-float(np.sum((xy-xy[4])*offsets)/np.sum(offsets**2))
                    row['circle_disparity']=cd
                    inv=float(lookup(cd))
                    row['circle_lookup_depth_m']=float(1/inv) if np.isfinite(inv) and inv>0 else None
                    row['circle_lookup_note']='No extrapolation beyond original calibration knots'
            except (ValueError,AssertionError) as exc:
                row['processing_error']=str(exc) or type(exc).__name__
            rows.append(row)
            save(args.output/'frames.json',rows)
        group_rows=[r for r in rows if r['group']==group]
        success=[r for r in group_rows if 'model_disparity' in r]
        print(json.dumps(dict(group=group,n=len(group_rows),model_valid=len(success),
                              reference_m=reference[anchor],
                              mean_model_x_m=float(np.mean([r['model_x_depth_m'] for r in success])) if success else None,
                              mean_model_plain_m=float(np.mean([r['model_plain_depth_m'] for r in success])) if success else None,
                              errors=[r.get('processing_error') for r in group_rows if 'processing_error' in r])),flush=True)
    save(args.output/'protocol.json',dict(groups=[26,45],frame_count=len(rows),
         model_profile=model.cal,circle_profile=circle.cal,
         capture_conditions=conditions,
         protocol='Frozen existing weights and calibration. Target seeds reviewed from image-only inspection. No laser data enters model inference or target localization. Field motion evidence is recorded in capture_conditions when supplied; shared anchors are not independent laser readings at each lateral position. Tile references approximate.'))


if __name__ == '__main__':main()
