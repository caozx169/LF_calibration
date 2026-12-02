"""Bounded exposure experiment with automatic camera-setting and Viewer restoration."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import urllib.request

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

from lf_common.camera import load_gxipy, restore_settings, snapshot_settings  # noqa: E402
from lf_common.io import write_json_atomic  # noqa: E402


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    write_json_atomic(path, value, allow_nan=False, indent=2)


def api(path, post=False):
    request=urllib.request.Request('http://127.0.0.1:8765'+path,data=b'{}' if post else None,
                                   headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=15) as response:
        return json.load(response)


def capture(args):
    state=api('/api/status')
    if state['busy']:
        raise RuntimeError('Viewer is measuring; wait for its current measurement to finish')
    if not state['camera']['fresh'] or state['camera']['replay']:
        raise RuntimeError('Expected a live, streaming camera in Viewer')
    folder=args.output/('exposure_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    folder.mkdir(parents=True,exist_ok=False)
    manifest=dict(status='capturing',started_at_utc=utc(),serial=args.serial,reference_m=args.reference_m,
                  reference_source='User confirmed the current laser reading and unchanged camera/target before this sequence',
                  protocol='Two reversed blocks, 200/100/50 then 50/100/200 ms, five saved frames per block',
                  block_exposures_ms=[200,100,50,50,100,200],frames_per_level=10,
                  original_viewer_camera=state['camera'],frames=[],blocks=[],settings_restored=False,viewer_restored=False)
    camera=None;streaming=False;disconnected=False;original={}
    try:
        api('/api/camera/disconnect',True);disconnected=True
        gx=load_gxipy()
        manager=gx.DeviceManager();_,devices=manager.update_all_device_list(2000)
        manifest['enumerated_devices']=devices
        camera=manager.open_device_by_sn(args.serial)
        names=['DeviceModelName','DeviceSerialNumber','Width','Height','OffsetX','OffsetY','PixelFormat',
               'ExposureTime','ExposureAuto','Gain','GainAuto','TriggerMode','AcquisitionMode']
        original=snapshot_settings(camera,names)
        manifest['original_settings']=original
        if (original['Height'],original['Width'])!=(7000,9344):
            raise RuntimeError(f"Expected 9344x7000, got {original['Width']}x{original['Height']}")
        if original['PixelFormat'][1]!='Mono8':
            raise RuntimeError(f"Expected Mono8, got {original['PixelFormat']!r}")
        if original['ExposureAuto'][1]!='Off' or original['GainAuto'][1]!='Off':
            raise RuntimeError('ExposureAuto and GainAuto must be Off')
        if original['TriggerMode'][1]!='Off' or original['AcquisitionMode'][1]!='Continuous':
            raise RuntimeError('Expected TriggerMode Off and AcquisitionMode Continuous')
        write(folder/'manifest.json',manifest)

        def complete_frame():
            attempts=[]
            for _ in range(6):
                image=camera.data_stream[0].get_image(timeout=5000)
                status=None if image is None else image.get_status();attempts.append(status)
                if image is not None and status==0:
                    return image,attempts
            raise RuntimeError(f'No complete frame: {attempts}')

        for block,exposure_ms in enumerate(manifest['block_exposures_ms'],1):
            if streaming:
                camera.stream_off();streaming=False
            camera.ExposureTime.set(exposure_ms*1000)
            actual=float(camera.ExposureTime.get())
            if abs(actual-exposure_ms*1000)>1:
                raise RuntimeError(f'Unexpected exposure readback {actual}')
            camera.stream_on();streaming=True
            camera.data_stream[0].flush_queue()
            discarded=[]
            for _ in range(2):
                image,attempts=complete_frame();discarded.append(dict(frame_id=image.get_frame_id(),attempts=attempts))
            subfolder=folder/f'block_{block:02d}_{exposure_ms}ms';subfolder.mkdir()
            manifest['blocks'].append(dict(block=block,actual_exposure_us=actual,discarded_after_change=discarded))
            for repeat in range(1,6):
                image,attempts=complete_frame();raw=image.get_numpy_array().copy()
                if raw.shape!=(7000,9344) or raw.dtype!=np.uint8:
                    raise RuntimeError(f'Unexpected frame shape/dtype: {raw.shape} {raw.dtype}')
                path=subfolder/f'frame_{repeat:02d}.raw';raw.tofile(path)
                if path.stat().st_size!=65408000:
                    raise RuntimeError(f'Incomplete RAW write: {path}')
                row=dict(block=block,repeat=repeat,exposure_us=float(camera.ExposureTime.get()),
                         gain_db=float(camera.Gain.get()),captured_at_utc=utc(),frame_id=image.get_frame_id(),
                         camera_timestamp=int(image.get_timestamp()),attempts=attempts,raw=str(path),
                         raw_mean_dn=float(raw.mean()),raw_saturated_fraction=float(np.mean(raw==255)))
                manifest['frames'].append(row)
            write(folder/'manifest.json',manifest)
            print('BLOCK_COMPLETE',block,exposure_ms,'ms','saved',len(manifest['frames']),flush=True)
        manifest['status']='complete'
    except Exception as exc:
        manifest.update(status='failed',error=str(exc))
        raise
    finally:
        try:
            if camera is not None:
                try:
                    if streaming:camera.stream_off()
                    if original:
                        restore_settings(camera,{'ExposureTime':original['ExposureTime']},['ExposureTime'],verify=True)
                        restored=snapshot_settings(camera,list(original.keys()))
                        manifest['restored_settings']=restored
                        if restored!=original:raise RuntimeError('Camera settings did not restore exactly')
                        manifest['settings_restored']=True
                finally:
                    camera.close_device()
        except Exception as exc:
            manifest.update(status='failed',restoration_error=str(exc))
        finally:
            if disconnected:
                try:
                    api('/api/camera/connect',True)
                    deadline=time.monotonic()+15
                    while time.monotonic()<deadline:
                        state=api('/api/status')
                        if state['camera']['fresh']:
                            manifest['viewer_restored']=True
                            manifest['viewer_camera_after']=state['camera']
                            break
                        time.sleep(.3)
                    if not manifest['viewer_restored']:
                        raise RuntimeError('Viewer has not resumed fresh frames')
                except Exception as exc:
                    manifest.update(status='failed',viewer_restoration_error=str(exc))
            manifest['ended_at_utc']=utc()
            write(folder/'manifest.json',manifest)
    if not manifest['settings_restored'] or not manifest['viewer_restored']:
        raise RuntimeError(f'Restoration failed; inspect {folder}/manifest.json')
    if len(manifest['frames'])!=30:
        raise RuntimeError(f"Expected 30 frames, got {len(manifest['frames'])}")
    print('CAPTURE_COMPLETE',str(folder),flush=True)


def analyze(args):
    _viewer_root = Path(args.viewer_root)
    if (_viewer_root / 'measure_20261020_target.py').is_file():
        sys.path.insert(0, str(_viewer_root))
    else:
        _circle_archive = _HERE.parent.parent / 'archive' / 'scripts_202610_circle_v5'
        if _circle_archive.is_dir() and str(_circle_archive) not in sys.path:
            sys.path.insert(0, str(_circle_archive))
        sys.path.insert(0, str(_viewer_root))
    from measure_20261020_target import TargetMeter,read_mono8,extract_views,locate_anywhere
    from scipy.interpolate import PchipInterpolator
    cv2.setNumThreads(2)
    folder=args.run;manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    model=TargetMeter(args.calibration/'model_mean4_x_oldwhite.json')
    circle=TargetMeter(args.calibration/'circle_lookup_newwhite.json')
    model.load_model()
    anchor=next(r for r in manifest['frames'] if r['exposure_us']==100000)
    anchor_raw=read_mono8(Path(anchor['raw']))
    anchor_views=extract_views(anchor_raw,model.mx,model.my)
    target=locate_anywhere(anchor_views[4]);seed=[target[k] for k in ['cx','cy','radius']]
    yy,xx=np.indices(model.mx[4].shape)
    mask=(xx-seed[0])**2+(yy-seed[1])**2<(.6*seed[2])**2
    records=[]
    for index,frame in enumerate(manifest['frames']):
        raw=read_mono8(Path(frame['raw']));row=dict(frame)
        views=extract_views(raw,model.mx,model.my);values=views[4][mask]
        row.update(fixed_roi_at255=float(np.mean(values==255)),fixed_roi_p10_p50_p90=np.percentile(values,[10,50,90]).tolist())
        try:
            d,z=model._model_measure(views,*seed)
            row.update(fixed_roi_disparity=d,fixed_roi_depth_m=z,fixed_roi_error_m=z-manifest['reference_m'])
        except Exception as exc:row['fixed_roi_error']=str(exc)
        try:
            r=model.measure(raw,frame['raw'])
            row.update(model=r,model_error_m=r['depth_m']-manifest['reference_m'])
        except Exception as exc:row['model_error']=str(exc)
        try:
            r=circle.measure(raw,frame['raw'])
            row.update(circle=r,circle_error_m=r['depth_m']-manifest['reference_m'])
        except Exception as exc:row['circle_error']=str(exc)
        if frame['repeat']==1:
            cv2.imwrite(str(folder/f"preview_block_{frame['block']:02d}.jpg"),cv2.flip(model.preview(raw,seed),0))
        records.append(row)
        write(folder/'analysis_frames.json',dict(reference_m=manifest['reference_m'],fixed_roi_seed=seed,anchor=anchor,records=records,
                  note='Fixed ROI is a diagnostic control from a 100 ms frame. Normal deployed detection is evaluated separately. Both use unchanged calibration.'))
        if frame['repeat']==5:
            print('ANALYZED',index+1,'of',len(manifest['frames']),flush=True)
    print('ANALYSIS_COMPLETE',str(folder),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['capture','analyze'])
    parser.add_argument('--output',type=Path,default=Path('D:/20261020_exposure_sweep'))
    parser.add_argument('--serial',default='CFR24070004')
    parser.add_argument('--reference-m',type=float)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--viewer-root',type=Path,default=Path('D:/20261020_viewer'))
    parser.add_argument('--calibration',type=Path,default=Path('D:/20261020_analysis/calibration_bundle'))
    args=parser.parse_args()
    if args.stage=='capture':
        if args.reference_m is None or args.reference_m<=0:parser.error('A confirmed positive reference distance is required')
        capture(args)
    else:
        if args.run is None:parser.error('--run is required for analysis')
        analyze(args)
