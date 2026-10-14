"""E32: held-out forward D(Z) error versus inverse-domain validity.

Reuses E25 fits/tracks, does not fit extra parameters or read source images.
Forward polynomial predictions stay defined when a quadratic inverse is not
single-valued; those points must not disappear from the model assessment.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import scripts.calibration_validation.common.historical_corner_expansion as H
from scripts.calibration_validation.common.validate_pnp_sl_reference import dump

ROOT=Path(__file__).resolve().parents[3]
OUT=RUNS_ROOT / 'calibration/20261009_historical_forward_curve_check'
CONFLICTS={'20241025','20241126','20250414','legacy_tmp'}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tracks=json.loads((H.DEFAULT_OUT/'tracking_manifest.json').read_text(encoding='utf-8'))
    inv=json.loads((H.DEFAULT_OUT/'inventory.json').read_text(encoding='utf-8'))
    path_of={(t['dataset'],t['key']):t['cache'] for t in tracks if 'error' not in t}
    rows=[]
    for scheme,base in [('interleaved5',H.DEFAULT_OUT),('depth3',H.DEFAULT_OUT/'depth_holdout')]:
        H.REFERENCE_SCHEME=scheme
        for fitpath in sorted(base.glob('*/fits.json')):
            ds=fitpath.parent.name
            fits=json.loads(fitpath.read_text(encoding='utf-8'))
            refs,fold_of,sanity=H.get_references(ds)
            for entry in [e for e in inv if e['dataset']==ds]:
                key=entry['key']
                if key not in fold_of:
                    candidates=[k for k in fold_of if Path(k).stem==Path(entry['source_file']).stem]
                    if len(candidates)!=1:continue
                    key=candidates[0]
                path=path_of.get((ds,entry['key']))
                if path is None:continue
                with np.load(path) as z:
                    pts=z['tracked'].astype(float)
                dd=H.disparity(pts)
                fold=fold_of[key]
                rr=refs[(fold,key)]
                for radius in (2,3):
                    cols=np.flatnonzero((np.abs(H.OFFSETS).max(1)<=radius)&(np.abs(H.OFFSETS).sum(1)>0))
                    obs_ok=np.isfinite(dd[:,cols]).sum(1)>=math.ceil(len(cols)*.75)
                    counts=np.isfinite(dd[:,cols]).sum(1)
                    dm=np.divide(np.nansum(dd[:,cols],1),counts,out=np.full(len(dd),np.nan),where=counts>0)
                    protocol=f'LK_cross{len(cols)+1}'
                    for refname in ('pnp','sl'):
                        truth=rr[refname+'_z'].copy()
                        if refname=='sl':truth[~rr['valid_mask']]=np.nan
                        mask=obs_ok&np.isfinite(dm)&np.isfinite(truth)&(truth>0)
                        fc=fits[f'{protocol}|{refname}|fold{fold}']
                        raw,quad=fc['raw'],fc['quadratic']
                        w=1000/truth[mask]
                        d0=raw['p']*w+raw['c']
                        dq=quad['p']*w+quad['q']*w*w+quad['c']
                        z0=H.invert(dm,raw);zq=H.invert(dm,quad)
                        e0=dm[mask]-d0;eq=dm[mask]-dq
                        nr=np.isfinite(z0)&mask;nq=np.isfinite(zq)&mask
                        rows.append(dict(dataset=ds,scheme=scheme,protocol=protocol,reference=refname,key=key,fold=fold,
                                         diagnostic=ds in CONFLICTS,n_forward=int(mask.sum()),
                                         raw_D_mae=float(np.mean(abs(e0))),quadratic_D_mae=float(np.mean(abs(eq))),
                                         raw_D_bias=float(np.mean(e0)),quadratic_D_bias=float(np.mean(eq)),
                                         raw_inverse_valid=int(nr.sum()),quadratic_inverse_valid=int(nq.sum()),
                                         quadratic_monotone_train=quad['quadratic_monotone_train'],
                                         train_raw_rms=raw['train_rms'],train_quadratic_rms=quad['train_rms']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'per_frame.csv',index=False)
    summary=[]
    for keys,g in df.groupby(['dataset','scheme','protocol','reference']):
        delta=g.quadratic_D_mae-g.raw_D_mae
        summary.append(dict(zip(['dataset','scheme','protocol','reference'],keys))|dict(
            diagnostic=keys[0] in CONFLICTS,n_frames=len(g),n_forward=int(g.n_forward.sum()),
            raw_D_mae=float(g.raw_D_mae.mean()),quadratic_D_mae=float(g.quadratic_D_mae.mean()),
            mean_delta=float(delta.mean()),median_delta=float(delta.median()),wins=int((delta<0).sum()),
            wilcoxon=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.,
            raw_inverse_valid_fraction=float(g.raw_inverse_valid.sum()/g.n_forward.sum()),
            quadratic_inverse_valid_fraction=float(g.quadratic_inverse_valid.sum()/g.n_forward.sum()),
            nonmonotone_fold_count=int(g.loc[~g.quadratic_monotone_train,'fold'].nunique())))
    sf=pd.DataFrame(summary);sf.to_csv(OUT/'forward_curve_summary.csv',index=False)
    primary=sf[(sf.protocol=='LK_cross13')&(sf.reference=='pnp')&(~sf.diagnostic)]
    primary.to_csv(OUT/'primary.csv',index=False)
    dump(OUT/'summary.json',dict(
        protocol='No new fits; existing E25 outer-training curves and corresponding outer-fold references. Both curves evaluated forward on exactly the same observed points, including points where the quadratic inverse is undefined.',
        results=summary,
        primary=primary.to_dict('records'),
        limits=['Forward D residual and inverse Z error measure different behavior; neither reference is absolute ground truth.',
                'High-degree curves can fit reference/observer biases, not necessarily optical physics.',
                'Invalid inverses must be reported along with conditional accuracy.',
                'Frame-level exploratory p values are not adjusted family-selection decisions.']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
    labels=sorted(primary.dataset.unique())
    for scheme,style in [('interleaved5','o-'),('depth3','s--')]:
        a=primary[primary.scheme==scheme].set_index('dataset').reindex(labels)
        axs[0].plot(range(len(labels)),a.quadratic_D_mae/a.raw_D_mae,style,label=scheme)
        axs[1].plot(range(len(labels)),a.quadratic_inverse_valid_fraction,style,label=scheme)
    axs[0].axhline(1,color='gray',lw=.7);axs[0].set(ylabel='quadratic/raw forward D MAE ratio')
    axs[1].set(ylabel='quadratic inverse valid fraction',ylim=(-.02,1.02))
    axs[0].legend();axs[1].set_xticks(range(len(labels)),labels,rotation=65,ha='right',fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'forward_inverse.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
