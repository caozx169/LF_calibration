"""Create bounded native-pixel model inputs from the already audited 1029 subset."""
from pathlib import Path
import json
import numpy as np
import tifffile
from probe_circle_v5 import crop_origin

root=Path('runs/20261019_circle_disparity')
out=root/'v5_model_probe/historical_inputs';out.mkdir(parents=True,exist_ok=True)
rows=json.loads((root/'diagnosis/historical_20251029_observers.json').read_text())
manifest=dict(source_analysis=str(root/'diagnosis/historical_20251029_observers.json'),requested=29,
              exclusions=[dict(point=r['point'],reason=r['error']) for r in rows if 'error' in r],rows=[])
for row in rows:
    if 'error' in row:continue
    views=tifffile.imread(row['stack']);assert views.shape==(9,537,717)
    cx,cy=row['fits'][4]['ellipse_xy'];r=row['fits'][4]['radius']
    x0,y0=crop_origin(cx,cy,*views.shape[1:]);crop=views[:,y0:y0+512,x0:x0+512]
    assert crop.shape==(9,512,512) and np.isfinite(crop).all() and crop.min()>=0 and crop.max()<=1
    name=f'{row["point"]:02d}.npz';np.savez_compressed(out/name,views=crop)
    manifest['rows'].append(dict(point=row['point'],source=row['stack'],input=name,crop_xy=[x0,y0],
        circle_crop_xy_radius=[cx-x0,cy-y0,r],Z_reference=row['Z_reference'],
        reference_coverage=row['reference_coverage'],normalization='Preserve archived [0,1] intensity; no resize or new geometry correction'))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Prepared',len(manifest['rows']),'inputs; bytes',sum(x.stat().st_size for x in out.glob('*.npz')))
