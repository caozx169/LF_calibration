"""Save one complete Mono8 frame while retaining the current camera settings."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import types

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--reference-m', type=float, required=True)
    parser.add_argument('--exposure-us', type=float, help='Temporary exposure for this capture; restored afterwards')
    args = parser.parse_args()
    sdk = Path('C:/Program Files/Daheng Imaging/GalaxySDK')
    dll_handles = []
    for path in sdk.rglob('GxIAPI.dll'):
        if 'win64' in str(path).lower():
            dll_handles.append(os.add_dll_directory(str(path.parent)))
            os.environ['PATH'] = str(path.parent)+';'+os.environ['PATH']
    sys.path.insert(0, str(sdk/'Development/Samples/Python'))
    if 'numpy.compat' not in sys.modules:
        compat = types.ModuleType('numpy.compat')
        compat.long = int
        sys.modules['numpy.compat'] = compat
        np.compat = compat
    import gxipy as gx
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
            assert args.exposure_us > 0 and camera.ExposureAuto.get()[1] == 'Off'
            camera.ExposureTime.set(args.exposure_us)
        settings = {name: getattr(camera,name).get() for name in names}
        assert (settings['Height'],settings['Width']) == (7000,9344)
        assert settings['PixelFormat'][1] == 'Mono8'
        assert settings['TriggerMode'][1] == 'Off'
        assert settings['AcquisitionMode'][1] == 'Continuous'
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
                camera.ExposureTime.set(original_exposure)
            restored_exposure = camera.ExposureTime.get()
        finally:
            camera.close_device()
    assert raw.shape == (7000,9344) and raw.dtype == np.uint8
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
    (out/'capture.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
