"""Record a laser reference, capture a fresh RAW, and independently measure the target.

Migrated onto ``lf_common.camera`` / ``lf_common.io`` / ``lf_common.viewer``;
intentionally adds strict ``restore_settings`` verification on camera shutdown.
"""
import argparse
from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import sys
import threading
import time
import traceback

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import uvicorn

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    _CIRCLE_ARCHIVE = _REPO / "archive" / "scripts_202610_circle_v5"
    if _CIRCLE_ARCHIVE.is_dir() and str(_CIRCLE_ARCHIVE) not in sys.path:
        sys.path.insert(0, str(_CIRCLE_ARCHIVE))

from lf_common.camera import load_gxipy, restore_settings, snapshot_settings  # noqa: E402
from lf_common.io import write_json_atomic  # noqa: E402
from lf_common.viewer import encode_jpg  # noqa: E402
from measure_20261020_target import TargetMeter, read_mono8  # noqa: E402

APP_ID = 'circle-depth-viewer-20261020'


def save_json(path, data):
    write_json_atomic(path, data, allow_nan=False, indent=2)


def jpeg(image):
    return encode_jpg(image, quality=90)


class Camera:
    def __init__(self, meter, serial, replay=None, exposure_us=100000, gain_db=0):
        self.meter, self.serial, self.replay = meter, serial, replay
        self.exposure_us, self.gain_db = exposure_us, gain_db
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.thread = None
        self.raw = None
        self.jpg = None
        self.timestamp = 0.0
        self.sequence = 0
        self.state = 'disconnected'
        self.error = ''
        self.settings = {}

    def start(self):
        with self.condition:
            if self.thread and self.thread.is_alive():
                return
            self.stop_event.clear()
            self.state, self.error = 'connecting', ''
            self.thread = threading.Thread(target=self._run, daemon=True, name='camera')
            self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=6)

    def _publish(self, raw, frame_id):
        encoded = jpeg(self.meter.preview(raw))
        with self.condition:
            self.raw, self.jpg = raw, encoded
            self.sequence += 1
            self.timestamp = time.time()
            self.frame_id = frame_id
            self.state = 'streaming'
            self.condition.notify_all()

    def _run(self):
        camera = None
        streaming = False
        orig_settings = {}
        try:
            if self.replay:
                raw = read_mono8(self.replay)
                self.settings = {'mode': 'OFFLINE_REPLAY', 'source': str(self.replay)}
                while not self.stop_event.is_set():
                    self._publish(raw, self.sequence + 1)
                    self.stop_event.wait(.4)
                return
            gx = load_gxipy()
            manager = gx.DeviceManager()
            _, devices = manager.update_all_device_list(2000)
            if not any(d['sn'] == self.serial for d in devices):
                raise RuntimeError(f'Camera {self.serial} not found')
            camera = manager.open_device_by_sn(self.serial)
            names = ['DeviceModelName', 'DeviceSerialNumber', 'Width', 'Height', 'PixelFormat',
                     'ExposureTime', 'Gain', 'ExposureAuto', 'GainAuto', 'TriggerMode', 'AcquisitionMode']
            self.settings = snapshot_settings(camera, names)
            if (self.settings['Height'], self.settings['Width']) != (7000, 9344):
                raise RuntimeError('Camera must use full 9344x7000 resolution')
            if self.settings['PixelFormat'][1] != 'Mono8':
                raise RuntimeError('Camera pixel format must be Mono8')
            if self.settings['TriggerMode'][1] != 'Off' or self.settings['AcquisitionMode'][1] != 'Continuous':
                raise RuntimeError('Camera must use continuous acquisition with TriggerMode Off')
            orig_settings = snapshot_settings(camera, ['ExposureAuto', 'GainAuto', 'ExposureTime', 'Gain'])
            camera.ExposureAuto.set(0)
            camera.GainAuto.set(0)
            camera.ExposureTime.set(self.exposure_us)
            camera.Gain.set(self.gain_db)
            self.settings = snapshot_settings(camera, names)
            if abs(self.settings['ExposureTime']-self.exposure_us)>1 or abs(self.settings['Gain']-self.gain_db)>.01:
                raise RuntimeError('Camera exposure/gain readback differs from the requested settings')
            camera.stream_on()
            streaming = True
            while not self.stop_event.is_set():
                image = camera.data_stream[0].get_image(timeout=1000)
                if image is not None and image.get_status() == 0:
                    self._publish(image.get_numpy_array().copy(), image.get_frame_id())
        except Exception as exc:
            traceback.print_exc()
            with self.condition:
                self.error = str(exc)
                self.state = 'error'
        finally:
            if camera:
                try:
                    if streaming:
                        camera.stream_off()
                    if orig_settings:
                        restore_settings(
                            camera,
                            orig_settings,
                            ['ExposureTime', 'Gain', 'ExposureAuto', 'GainAuto'],
                            verify=True,
                        )
                except Exception as exc:
                    with self.condition:
                        self.error = self.error or f'Settings restore failed: {exc}'
                finally:
                    camera.close_device()
            with self.condition:
                if self.state != 'error':
                    self.state = 'disconnected'
                self.raw = None
                self.condition.notify_all()

    def fresh_frame(self):
        deadline = time.monotonic() + 10
        with self.condition:
            sequence = self.sequence
            while self.sequence <= sequence or self.raw is None:
                if self.state in ('error', 'disconnected'):
                    raise RuntimeError(self.error or 'Camera disconnected')
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('No fresh complete frame within 10 seconds')
                self.condition.wait(remaining)
            return self.raw, dict(frame_id=self.frame_id, captured_at_utc=datetime.fromtimestamp(
                self.timestamp, timezone.utc).isoformat(), camera_settings=self.settings)

    def status(self):
        with self.condition:
            age = time.time() - self.timestamp if self.timestamp else None
            return dict(state=self.state, error=self.error, frame_age_s=age, sequence=self.sequence,
                        fresh=self.state == 'streaming' and age is not None and age < 3,
                        settings=self.settings, replay=bool(self.replay))


class Viewer:
    def __init__(self, args):
        self.args = args
        self.lock = threading.RLock()
        self.meter = TargetMeter(args.calibration, args.repo)
        self.camera = Camera(self.meter, args.serial, args.replay_raw, args.exposure_ms*1000, args.gain_db)
        args.output.mkdir(parents=True, exist_ok=True)
        self.records = {}
        for path in sorted(args.output.glob('*/measurement.json')):
            record = json.loads(path.read_text(encoding='utf-8'))
            self.records[record['id']] = record
        self.latest_id = next(reversed(self.records), None)
        self.busy = False
        self.stage = '正在加载模型'
        self.model_ready = False
        self.error = ''
        self.server = None

    def start(self):
        self.camera.start()
        threading.Thread(target=self._load, daemon=True, name='model-load').start()

    def _load(self):
        try:
            self.meter.load_model()
            with self.lock:
                self.model_ready = True
                self.stage = '就绪'
        except Exception as exc:
            traceback.print_exc()
            with self.lock:
                self.error = str(exc)
                self.stage = '模型加载失败'

    def status(self):
        with self.lock:
            return dict(app_id=APP_ID, model_ready=self.model_ready, busy=self.busy, stage=self.stage,
                        error=self.error, camera=self.camera.status(), latest_id=self.latest_id,
                        reference_before_capture=True,
                        records=[{k:v for k,v in record.items() if k!='calibration_snapshot'}
                                 for record in list(reversed(list(self.records.values())))[:20]], output=str(self.args.output))

    def capture(self, laser_m):
        if not math.isfinite(laser_m) or not 0 < laser_m < 1000:
            raise HTTPException(422, '请先填写有效的激光距离（米）')
        with self.lock:
            if self.busy:
                raise HTTPException(409, '正在处理上一张照片')
            if not self.model_ready:
                raise HTTPException(409, '模型尚未就绪')
            if not self.camera.status()['fresh']:
                raise HTTPException(409, '没有实时画面，请连接相机')
            self.busy, self.error, self.stage = True, '', '等待新帧'
            identifier = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            self.latest_id = identifier
            reference = dict(laser_m=laser_m, reference_source='User-entered laser reading before capture',
                             reference_saved_at_utc=datetime.now(timezone.utc).isoformat())
            self.records[identifier] = dict(id=identifier, status='capturing', **reference)
            threading.Thread(target=self._capture, args=(identifier,reference), daemon=True, name='measurement').start()
            return {'id': identifier}

    def _write(self, record):
        save_json(self.args.output/record['id']/'measurement.json', record)
        self.records[record['id']] = record

    def _capture(self, identifier, reference):
        folder = self.args.output/identifier
        folder.mkdir(exist_ok=False)
        record = dict(id=identifier, status='capturing', replay=bool(self.args.replay_raw), **reference)
        start = time.perf_counter()
        try:
            raw, metadata = self.camera.fresh_frame()
            record.update(metadata)
            raw.tofile(folder/'frame.raw')
            (folder/'preview.jpg').write_bytes(jpeg(self.meter.preview(raw)))
            with self.lock:
                self.stage = '识别圆靶'
                self._write(record)

            def on_detect(target):
                (folder/'roi.jpg').write_bytes(jpeg(self.meter.preview(raw, target)))
                with self.lock:
                    record.update(status='inferring', target_full_xy_radius=target,
                                  roi_radius_px=.6*target[2])
                    self.stage = '正在推理深度'
                    self._write(record)

            prediction = self.meter.measure(raw, folder/'frame.raw', on_detect=on_detect)
            record.update(prediction, status='complete', elapsed_s=time.perf_counter()-start,
                          calibration_snapshot=self.meter.cal)
            error = record['depth_m']-record['laser_m']
            record.update(error_m=error, absolute_error_m=abs(error),
                          relative_error_percent=100*abs(error)/record['laser_m'], pass_02m=abs(error)<=.2)
            with self.lock:
                self._write(record)
                (self.args.output/'measurements.csv').write_text(self.csv(), encoding='utf-8-sig')
                self.stage = '测量完成'
        except Exception as exc:
            traceback.print_exc()
            record.update(status='failed', error=str(exc))
            with self.lock:
                self._write(record)
                self.error, self.stage = str(exc), '本次测量失败，原图已保留（若已采集）'
        finally:
            with self.lock:
                self.busy = False

    def laser(self, identifier, distance):
        if not math.isfinite(distance) or not 0 < distance < 1000:
            raise HTTPException(422, '请输入有效的激光距离（米）')
        with self.lock:
            record = dict(self.records.get(identifier, {}))
            if record.get('status') != 'complete':
                raise HTTPException(409, '这张照片尚无有效推理结果')
            error = record['depth_m']-distance
            record.update(laser_m=distance, error_m=error, absolute_error_m=abs(error),
                          relative_error_percent=100*abs(error)/distance, pass_02m=abs(error)<=.2,
                          reference_source='User-entered laser reading', reference_saved_at_utc=datetime.now(timezone.utc).isoformat())
            self._write(record)
            (self.args.output/'measurements.csv').write_text(self.csv(), encoding='utf-8-sig')
            return record

    def csv(self):
        with self.lock:
            columns=['id','captured_at_utc','depth_m','laser_m','error_m','absolute_error_m','relative_error_percent',
                     'pass_02m','target_x_px','target_y_px','within_training_field_box','replay','raw']
            output=io.StringIO(newline='');writer=csv.DictWriter(output,fieldnames=columns)
            writer.writeheader()
            for record in self.records.values():
                if record.get('status') != 'complete':continue
                row={key:record.get(key,'') for key in columns}
                row.update(target_x_px=record['target_full_xy_radius'][0],target_y_px=record['target_full_xy_radius'][1])
                writer.writerow(row)
            return output.getvalue()


class LaserReading(BaseModel):
    laser_m: float = Field(gt=0, lt=1000)


def create_app(viewer):
    @asynccontextmanager
    async def lifespan(app):
        viewer.start()
        yield
        viewer.camera.stop()

    app=FastAPI(lifespan=lifespan)

    @app.middleware('http')
    async def local_mutations(request: Request, call_next):
        origin=request.headers.get('origin')
        if request.method=='POST' and origin and origin!=str(request.base_url).rstrip('/'):
            return Response('Cross-origin request rejected',status_code=403)
        response=await call_next(request)
        response.headers['Cache-Control']='no-store'
        return response

    @app.get('/')
    def index():return FileResponse(Path(__file__).with_name('circle_depth_viewer.html'))

    @app.get('/api/status')
    def status():return viewer.status()

    @app.get('/preview.jpg')
    def preview():
        with viewer.camera.condition:
            if viewer.camera.jpg is None:raise HTTPException(404,'No frame yet')
            return Response(viewer.camera.jpg,media_type='image/jpeg')

    @app.post('/api/camera/{action}')
    def camera(action: str):
        with viewer.lock:
            if viewer.busy:raise HTTPException(409,'请等待当前测量完成')
            if action=='connect':viewer.camera.start()
            elif action=='disconnect':viewer.camera.stop()
            else:raise HTTPException(404)
        return viewer.camera.status()

    @app.post('/api/capture')
    def capture(reading: LaserReading | None = None):
        if reading is None:raise HTTPException(422,'请刷新页面，并先填写激光读数')
        return viewer.capture(reading.laser_m)

    @app.post('/api/measurements/{identifier}/laser')
    def laser(identifier: str, reading: LaserReading):return viewer.laser(identifier,reading.laser_m)

    @app.get('/measurement/{identifier}.jpg')
    def measurement_image(identifier: str):
        if identifier not in viewer.records:raise HTTPException(404)
        folder=viewer.args.output/identifier
        path=folder/'roi.jpg'
        if not path.exists():path=folder/'preview.jpg'
        if not path.exists():raise HTTPException(404)
        return FileResponse(path)

    @app.get('/measurements.csv')
    def download():return Response('\ufeff'+viewer.csv(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=measurements.csv'})

    @app.post('/api/shutdown')
    def shutdown():
        with viewer.lock:
            if viewer.busy:raise HTTPException(409,'请等待当前测量完成')
        viewer.camera.stop()
        if viewer.server:viewer.server.should_exit=True
        return {'stopped':True}

    return app


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--calibration',type=Path,default=Path('D:/20261020_analysis/calibration_bundle/model_mean4_x_oldwhite.json'))
    parser.add_argument('--repo',type=Path,default=Path('D:/LFdisp_repro_20260924/bundle'))
    parser.add_argument('--output',type=Path,default=Path('D:/20261020_viewer/captures'))
    parser.add_argument('--serial',default='CFR24070004')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--exposure-ms',type=float,default=100)
    parser.add_argument('--gain-db',type=float,default=0)
    parser.add_argument('--replay-raw',type=Path,help='Explicit offline replay for verification; marked in all records')
    args=parser.parse_args();cv2.setNumThreads(2)
    if not 0 < args.exposure_ms <= 1000:parser.error('--exposure-ms must be in (0, 1000]')
    viewer=Viewer(args)
    viewer.server=uvicorn.Server(uvicorn.Config(create_app(viewer),host='127.0.0.1',port=args.port,log_level='warning'))
    viewer.server.run()


if __name__=='__main__':main()
