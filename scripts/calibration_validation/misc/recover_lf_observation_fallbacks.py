"""Recover missed file-bound corners with fixed saved grid, without fitting.

The detector only sees LF image intensities and saved LF board topology.
No SL coordinates, residuals, depth, or physical spacing select detections.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile


ROOT = Path(__file__).resolve().parents[3]
OUT = RUNS_ROOT / 'calibration/20260930_all_sl'


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def write_numeric_exports(data):
    """Write the merged observations, including SB additions, as numeric arrays."""
    for d in data['datasets']:
        world = np.asarray(d['camera']['worldPointsXY'], np.float64)
        poses = d['poses']
        target = OUT / ('camera_observations_final_' + d['dataset'] + '.npz')
        np.savez_compressed(
            target,
            image_points_matlab_xy_PNx2=np.asarray([p['imagePointsMatlabXY'] for p in poses], np.float64),
            detected_mask_PN=np.asarray([p['detectedKeypoints'] for p in poses], bool),
            world_points_board_xyz_mm=np.c_[world, np.zeros(len(world))],
            source_files=np.asarray([p['sourceFile'] for p in poses]),
            sl_keys=np.asarray([p['slKey'] for p in poses]),
            image_size_hw=np.asarray(d['camera']['imageSizeHW']),
            stored_K_matlab=np.asarray(d['camera']['K']),
            stored_radial_distortion=np.asarray(d['camera']['radialDistortion']),
            stored_tangential_distortion=np.asarray(d['camera']['tangentialDistortion']),
        )
        d['numericNPZ'] = str(target)
        d['numericNPZScope'] = 'Final merged file-bound observations; arrays P,N,2 and P,N in current JSON pose order'
        d['numericMatScope'] = 'MATLAB export snapshot before optional OpenCV SB additions; final observations are JSON/numericNPZ'


def main():
    cv2.setNumThreads(4)
    path = OUT / 'camera_observations.json'
    data = json.loads(path.read_text(encoding='utf8'))
    audit = dict(method='OpenCV findChessboardCornersSB; normalize finite 1st/99th image percentiles to uint8; fixed saved WorldPoints grid',
                 coordinate_conversion='OpenCV 0-based row-major -> MATLAB 1-based x-major/y-fast: transpose grid then +1',
                 no_sl_coordinates_used=True, records=[])
    for d in data['datasets']:
        world = np.asarray(d['camera']['worldPointsXY'], float)
        nx, ny = len(np.unique(world[:, 0])), len(np.unique(world[:, 1]))
        primary = d.get('primarySourceSet', 'checkerboard')
        existing = {p['sourceFile'] for p in d['poses']}
        candidates = [p for p in d.get('sourceAudit', [])
                      if p.get('sourceSet') == primary and p['sourceFile'] not in existing
                      and not Path(p['sourceFile']).stem.endswith('_warp')]
        if d['dataset'] == '20250820':
            # Four original nine-view files were stored one level above chosenviews.
            for p in sorted((Path(d['root'])/'lf/checkboard').glob('*.tif')):
                if '_' in p.stem or str(p) in existing:
                    continue
                q = copy.deepcopy(d['poses'][0])
                q.update(sourceFile=str(p), slKey='checkboard/'+p.stem,
                         centerPage1Based=5, sourceStackPages=9, sourceSet='checkboard')
                q['cachePaths'] = [str(Path(d['root'])/'raw/depth/checkboard'/(p.stem+s))
                                   for s in ['.png', '_x.tif', '_y.tif', '_z.tif']]
                candidates.append(q)
        for p in candidates:
            source = Path(p['sourceFile'])
            page = int(p.get('centerPage1Based', 41))
            a = tifffile.imread(source, key=page-1).astype(np.float32)
            finite = np.isfinite(a)
            lo, hi = np.percentile(a[finite], [1, 99])
            u8 = np.uint8(np.nan_to_num(np.clip((a-lo)/max(hi-lo, 1e-12), 0, 1))*255)
            ok, corners = cv2.findChessboardCornersSB(
                u8, (nx, ny), cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
            row = dict(dataset=d['dataset'], sourceFile=str(source), page1Based=page,
                       slKey=p['slKey'], patternInternalXY=[nx, ny], detected=bool(ok),
                       imagePercentileRange=[float(lo), float(hi)])
            if ok:
                xy = corners[:, 0, :].reshape(ny, nx, 2).transpose(1, 0, 2).reshape(-1, 2)+1
                assert xy.shape == (len(world), 2) and np.isfinite(xy).all()
                pose = dict(p)
                pose.update(poseIndex1Based=len(d['poses'])+1,
                            sourceMappingStatus='verified_direct_opencv_sb_corner_detection',
                            detector='OpenCV findChessboardCornersSB fixed saved LF grid',
                            imagePointsMatlabXY=xy.astype(float).tolist(),
                            detectedKeypoints=[True]*len(world), finitePointCount=len(world),
                            worldCornerIndices1Based=list(range(1, len(world)+1)),
                            nominalSquareSizeMm=d['nominalSquareSizeMm'], hasIndependentNominalSquare=True,
                            worldPointSource=d['worldPointSource'],
                            geometryUsageStatus='primary_set_nominal_from_historical_saved_world_points_or_config',
                            actualImageSizeHW=list(a.shape))
                pose.pop('savedObservationMatch', None)
                pose.pop('savedPoseIndex1Based', None)
                d['poses'].append(pose)
                row['imagePointsMatlabXY'] = pose['imagePointsMatlabXY']
                row['restoredPoseIndex1Based'] = pose['poseIndex1Based']
            audit['records'].append(row)
            print(d['dataset'], p['slKey'], 'SB', bool(ok), flush=True)
        # Warped sidecars are not independent original observations, even if
        # their center view happens to equal the unwarped center.
        warped = [p for p in d['poses'] if Path(p['sourceFile']).stem.endswith('_warp')]
        if warped:
            d['excludedWarpedSidecars'] = warped
            d['poses'] = [p for p in d['poses'] if not Path(p['sourceFile']).stem.endswith('_warp')]
        for i, p in enumerate(d['poses'], 1):
            p['poseIndex1Based'] = i
        d['verifiedPoseFileCount'] = len(d['poses'])
        d['pairedVerifiedPoseCount'] = sum(p.get('cacheComplete', False) for p in d['poses'])
        if d['poses']:
            p = d['poses'][0]
            d['stage']['rootpath'] = str(Path(p['sourceFile']).parent)
            d['stage']['centerViewStackIndex'] = p['centerPage1Based']
            d['stage']['depthCacheRoot'] = str(Path(p['cachePaths'][0]).parent)
    data['opencvCornerRecoveryAudit'] = str(OUT/'camera_observations_opencv_recovery.json')
    write_numeric_exports(data)
    dump(OUT/'camera_observations_opencv_recovery.json', audit)
    dump(path, data)
    print('Added', sum(r['detected'] for r in audit['records']), 'observations from', len(audit['records']), 'files', flush=True)


if __name__ == '__main__':
    main()
