"""Save one complete Mono8 frame while retaining the current camera settings."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--reference-m', type=float, required=True)
    parser.add_argument('--exposure-us', type=float, help='Temporary exposure for this capture; restored afterwards')
    args = parser.parse_args()
    gx = load_gxipy()
    manager = gx.DeviceManager()
    count, devices = manager.update_all_device_list(2500)
    matches = [d for d in devices if d['sn'] == args.serial]
    if len(matches) != 1:
        raise RuntimeError(f'Expected serial {args.serial}; enumerated {devices}')
    device = matches[0]
    camera = manager.open_device_by_index(device['index'])
    streaming = False
    original_exposure = camera.ExposureTime.get()
    try:
        names = ['DeviceModelName','DeviceSerialNumber','Width','Height','OffsetX','OffsetY',
                 'PixelFormat','ExposureTime','ExposureAuto','Gain','GainAuto','TriggerMode',
                 'TriggerSource','AcquisitionMode','AcquisitionFrameRate','GevSCPSPacketSize']
        if args.exposure_us is not None:
            if args.exposure_us <= 0 or camera.ExposureAuto.get()[1] != 'Off':
                raise RuntimeError('Temporary exposure requires positive exposure_us and ExposureAuto==Off')
            camera.ExposureTime.set(args.exposure_us)
        settings = snapshot_settings(camera, names)
        if (settings['Height'],settings['Width']) != (7000,9344):
            raise RuntimeError(f"Expected 9344x7000, got {settings['Width']}x{settings['Height']}")
        if settings['PixelFormat'][1] != 'Mono8':
            raise RuntimeError(f"Expected Mono8, got {settings['PixelFormat']!r}")
        if settings['TriggerMode'][1] != 'Off' or settings['AcquisitionMode'][1] != 'Continuous':
            raise RuntimeError('Expected TriggerMode Off and AcquisitionMode Continuous')
        camera.stream_on()
        streaming = True
        attempts = []
        for attempt in range(3):
            image = camera.data_stream[0].get_image(timeout=5000)
            status = None if image is None else image.get_status()
            attempts.append(dict(attempt=attempt+1,status=status))
            if image is not None and status == 0:
                raw = image.get_numpy_array().copy()
                captured = datetime.now(timezone.utc)
                frame_id = image.get_frame_id()
                break
        else:
            raise RuntimeError(f'No complete frame: {attempts}')
    finally:
        try:
            if streaming:
                camera.stream_off()
            if args.exposure_us is not None:
                restore_settings(camera, {'ExposureTime': original_exposure}, ['ExposureTime'], verify=False)
            restored_exposure = camera.ExposureTime.get()
        finally:
            camera.close_device()
    if raw.shape != (7000,9344) or raw.dtype != np.uint8:
        raise RuntimeError(f'Unexpected frame shape/dtype: {raw.shape} {raw.dtype}')
    out = args.out_root/('capture_'+captured.strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    raw.tofile(out/'frame.raw')
    result = dict(captured_at_utc=captured.isoformat(),camera=device,settings=settings,
                  frame_id=frame_id,attempts=attempts,shape=list(raw.shape),dtype=str(raw.dtype),
                  mean_dn=float(raw.mean()),min_dn=int(raw.min()),max_dn=int(raw.max()),
                  saturated_fraction=float(np.mean(raw==255)),reference_distance_m=args.reference_m,
                  reference_source='User-provided laser reading; not an electronic instrument readout',
                  exposure_before_us=original_exposure,exposure_restored_us=restored_exposure,
                  directory=str(out),raw_file=str(out/'frame.raw'),camera_released=True)
    write_json_atomic(out/'capture.json', result, allow_nan=False, indent=2)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
