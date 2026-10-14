"""ID-constrained P16 ChArUco SL spacing; native XYZ only, no metric fit."""
from pathlib import Path
import csv,json,argparse
import cv2
import numpy as np

BASE=Path('D:\\BBNC\\LF_calibration_v2\\runs\\calibration\\20260930_all_sl')
_ap=argparse.ArgumentParser(description=__doc__);_ap.add_argument('--source',type=Path,default=BASE/'p16_20260924_230215');_ap.add_argument('--output',type=Path,default=BASE/'P16_20260924_charuco_native');_args=_ap.parse_args()
SRC=_args.source
OUT=_args.output
OUT.mkdir(exist_ok=True)
cfg=json.loads((SRC/'capture.json').read_text())['board_config']
gray=cv2.imread(str(SRC/'sl_gray.png'),cv2.IMREAD_GRAYSCALE)
frame=np.load(SRC/'sl_frame.npy')
native=frame[:,:,4:7]
valid=((frame[:,:,1].astype(np.uint32)&7)==0)&np.isfinite(native).all(2)&np.any(native!=0,2)
dictionary=cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,cfg['dictionary']))
board=cv2.aruco.CharucoBoard((cfg['squares_x'],cfg['squares_y']),cfg['square_length_mm'],cfg['marker_length_mm'],dictionary)
mc,mi,rejected=cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
# OpenCV 4.11 exposes marker-based corner interpolation through detectBoard;
# its local docstring specifies local homographies when camera K is absent.
cc,ids,mc,mi=cv2.aruco.CharucoDetector(board).detectBoard(gray,markerCorners=mc,markerIds=mi)
if cc is None or ids is None:raise RuntimeError('No ChArUco corners')
objects=board.getChessboardCorners()
corners=[];byid={}
for ident,xy in zip(ids.ravel(),cc.reshape(-1,2)):
    x,y=map(float,xy);ix,iy=int(np.floor(x)),int(np.floor(y));h,w=gray.shape
    ok=0<=ix<w-1 and 0<=iy<h-1
    if ok:ok=bool(valid[iy:iy+2,ix:ix+2].all())
    xyz=np.full(3,np.nan)
    frac=None
    if 0<=ix<w and 0<=iy<h:
        frac=float(1-valid[max(0,iy-2):min(h,iy+3),max(0,ix-2):min(w,ix+3)].mean())
    if ok:
        dx,dy=x-ix,y-iy
        ww=np.array([[(1-dx)*(1-dy),dx*(1-dy)],[(1-dx)*dy,dx*dy]])
        xyz=(native[iy:iy+2,ix:ix+2]*ww[:,:,None]).sum((0,1))
        byid[int(ident)]=xyz
    corners.append(dict(id=int(ident),image_x=x,image_y=y,valid_xyz=ok,native_x=float(xyz[0]) if ok else None,native_y=float(xyz[1]) if ok else None,native_z=float(xyz[2]) if ok else None,invalid_fraction_5x5=frac))
edges=[]
square=float(cfg['square_length_mm'])
for a in sorted(byid):
    for b in sorted(byid):
        if b<=a:continue
        delta=objects[b]-objects[a]
        if not np.isclose(np.linalg.norm(delta),square,atol=1e-5):continue
        axis='horizontal' if abs(delta[0])>abs(delta[1]) else 'vertical'
        edges.append(dict(a=a,b=b,axis=axis,length_mm=float(np.linalg.norm(byid[b]-byid[a])),nominal_mm=square))
def stat(a):
    x=np.asarray(a,dtype=float)
    return {'n':len(x),'median':float(np.median(x)),'mean':float(x.mean()),'p05':float(np.percentile(x,5)),'p95':float(np.percentile(x,95)),'min':float(x.min()),'max':float(x.max())} if len(x) else {'n':0}
endpoints=[]
for direction,axis in [('horizontal',1),('vertical',0)]:
    for coord in sorted(set(float(objects[i,axis]) for i in byid)):
        sub=[i for i in byid if objects[i,axis]==coord]
        sub.sort(key=lambda i:objects[i,1-axis])
        if len(sub)<2:continue
        a,b=sub[0],sub[-1];steps=float(np.linalg.norm(objects[b]-objects[a])/square)
        length=float(np.linalg.norm(byid[b]-byid[a]))
        endpoints.append(dict(a=a,b=b,axis=direction,intervals=steps,distance_mm=length,per_interval_mm=length/steps))
summary={'dataset':'P16_20260924_230215','scene_count':1,'board':cfg,
 'method':'OpenCV4.11 ArucoDetector.detectMarkers + CharucoDetector.detectBoard marker-based corner interpolation without camera K (legacy interpolateCornersCharuco binding absent); IDs bind to nominal board.getChessboardCorners(); adjacent physical IDs only. Direct bilinear native SDK XYZ at detected pixels; no plane/scale/rigid fit in length measurement.',
 'source_gray':str(SRC/'sl_gray.png'),'source_native_frame':str(SRC/'sl_frame.npy'),
 'xyz_convention':'raw SDK channels4:7, mm by capture metadata; NOT 1500-Z display/cache transform',
 'invalid_rule':'SDK status channel1 low3bits !=0, nonfinite XYZ or allzero XYZ invalid; all four bilinear pixels must be valid',
 'marker_count':int(len(mi)) if mi is not None else 0,'detected_corner_count':int(len(ids)),'valid_xyz_corners':len(byid),
 'adjacent':stat([e['length_mm'] for e in edges]),'horizontal':stat([e['length_mm'] for e in edges if e['axis']=='horizontal']),
 'vertical':stat([e['length_mm'] for e in edges if e['axis']=='vertical']),
 'long_span_per_interval':stat([e['per_interval_mm'] for e in endpoints]),
 'boundaries':['Only one static scene, gray acquired before XYZ; no synchronization or independent-pose proof.',
 '15mm is saved board metadata, not certified manufactured length.',
 'No LF model, no T, no A/Z+C used; does not validate cross-camera extrinsic.',
 'Ordinary checkerboard is a separate board and separate detector result; not merged with these IDs.']}
for name,rows in [('corners',corners),('adjacent_edges',edges),('endpoints',endpoints)]:
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []);wr.writeheader();wr.writerows(rows)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
cv2.aruco.drawDetectedCornersCharuco(overlay,cc,ids)
cv2.imwrite(str(OUT/'detected_charuco.png'),overlay)
print(json.dumps(summary,ensure_ascii=False),flush=True)
