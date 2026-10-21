"""Summarize frozen White observations without selecting geometry candidates."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from algorithms.raw_calib.mla_grid_components import fit_indexed_affine
from scripts.calibration_validation.e48_aperture_centers.white_centers import ROOT,STOPS,METHODS
from scripts.calibration_validation.common.mla_local_refine_e40 import dump,csvwrite,q


def main():
    root=ROOT;out=root/'white';rows=[];phase_rows=[]
    summaries={}
    for n in STOPS:
        label=f'F{n:g}';folder=out/label
        summaries[label]=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        with np.load(folder/'mean_observations.npz') as src:
            rc=src['cell_rc'];xy=src['xy'];valid=src['valid'];seeds=src['seeds_xy']
        repeated=[];flags=[];coarse=[]
        for p in sorted(folder.glob('repeat_*.npz')):
            with np.load(p) as a:
                repeated.append(a['xy']);flags.append(a['valid']);repeat_rc=a['cell_rc'];coarse.append(a['coarse_xy'])
        repeated=np.stack(repeated);flags=np.stack(flags);coarse=np.stack(coarse)
        pairs=flags[:,0].all(0)&flags[:,2].all(0)
        common_all3=flags.all(axis=(0,1))
        for m,name in enumerate(METHODS):
            base=next(r for r in summaries[label]['methods'] if r['method']==name)
            good=flags[:,m].all(0)
            predictions=[]
            if good.sum()>=20:
                for points in repeated[:,m]:
                    coeff=fit_indexed_affine(repeat_rc,points,good)
                    predictions.append(np.c_[np.ones(len(rc)),rc[:,1],rc[:,0]]@coeff)
            predictions=np.array(predictions)
            global_rms=float(np.sqrt(np.mean(np.sum((predictions-predictions.mean(0))**2,axis=-1)))) if len(predictions) else None
            paired=repeated[:,m,pairs];within=paired-paired.mean(0) if pairs.any() else np.zeros((0,2))
            all3=repeated[:,m,common_all3];all3within=all3-all3.mean(0) if common_all3.any() else np.zeros((0,2))
            rows.append(dict(stop=label,method=name,valid_mean=base['valid_mean_cells'],requested_mean=base['requested_mean_cells'],
                             all10_valid_repeat_cells=base['repeat_all10_valid_cells'],requested_repeat=base['requested_repeat_cells'],
                             local_repeat_rms_px=base['repeat_vector_rms_px'],affine_grid_repeat_rms_px=global_rms,
                             paired_prod_pupil_cells=int(pairs.sum()),paired_prod_pupil_repeat_rms_px=float(np.sqrt(np.mean(np.sum(within**2,axis=-1)))) if pairs.any() else None,
                             common_all3_cells=int(common_all3.sum()),common_all3_repeat_rms_px=float(np.sqrt(np.mean(np.sum(all3within**2,axis=-1)))) if common_all3.any() else None,
                             spatial_heldout_affine_image_center_rms_px=base['spatial_heldout_affine_residual_norm_px']['rms'],
                             fit_bounds=base['mean_fit_bounds']))
            mask=valid[m]
            if mask.sum()<30:continue
            target=xy[m]-seeds
            fov=seeds/[9344,7000]-.5
            base_design=np.c_[np.ones(len(rc)),fov]
            harmonic=np.c_[base_design,np.sin(2*np.pi*seeds),np.cos(2*np.pi*seeds),np.sin(4*np.pi*seeds),np.cos(4*np.pi*seeds)]
            fov2=np.c_[base_design,fov**2,fov[:,0]*fov[:,1]]
            error={}
            for typ,design in [('affine',base_design),('quadratic_field',fov2),('pixel_phase',harmonic)]:
                residual=np.full_like(target,np.nan)
                for fold in range(5):
                    test=(rc[:,0]+2*rc[:,1])%5==fold
                    train=mask&~test
                    fit=np.linalg.lstsq(design[train],target[train],rcond=None)[0]
                    residual[test]=target[test]-design[test]@fit
                error[typ]=float(np.mean(np.sum(residual[mask]**2,axis=-1)))
            phase_rows.append(dict(stop=label,method=name,valid_cells=int(mask.sum()),
                                   heldout_affine_mse_px2=error['affine'],
                                   quadratic_field_fraction_MSE_reduction=1-error['quadratic_field']/error['affine'],
                                   pixel_phase_fraction_MSE_reduction=1-error['pixel_phase']/error['affine'],
                                   scope='Phase/FOV covary; predictive diagnostics, not causal attribution.'))
        varying=np.isfinite(coarse).all((0,2))&(np.max(np.nan_to_num(coarse),axis=0)!=np.min(np.nan_to_num(coarse),axis=0)).any(1)
        dump(folder/'repeat_coarse_stability.json',dict(requested_cells=len(repeat_rc),coarse_changed_cells=int(varying.sum()),
             changed_cells_rc=repeat_rc[varying],meaning='Integer NCC peak selected different pixels across ten equal-setting frames.'))
    csvwrite(out/'repeat_and_grid_comparison.csv',rows);csvwrite(out/'phase_predictability.csv',phase_rows)
    dump(out/'white_study_summary.json',dict(rows=rows,phase_predictability=phase_rows,
         candidate_summary=json.loads((out/'candidate_summary.json').read_text()),
         limits=['Repeat RMS uses only cells valid in all ten frames; valid/failed counts remain visible.',
                 'Affine-grid repeatability pools centers and is not absolute physical-center accuracy.',
                 'Spatial residuals compare to each observer image centers, not independent ground truth.']))
    fig,axs=plt.subplots(1,3,figsize=(15,4.8),constrained_layout=True)
    colors=['#dc2626','#2563eb','#15803d']
    for name,color in zip(METHODS,colors):
        selected=[r for r in rows if r['method']==name]
        for ax,key,title in zip(axs,['local_repeat_rms_px','affine_grid_repeat_rms_px','spatial_heldout_affine_image_center_rms_px'],
                                ['Per-cell repeatability','Fitted global-grid repeatability','Spatial held-out image-center residual']):
            x=[float(r['stop'][1:]) for r in selected if r[key] is not None]
            y=[r[key] for r in selected if r[key] is not None]
            ax.plot(x,y,'o-',label=name,color=color)
            ax.set(xlabel='F-number',ylabel='Vector RMS / sensor px',title=title,yscale='log')
            ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Successful-cell supports vary by observer; common-cell comparisons are reported separately',fontsize=11)
    fig.savefig(out/'white_comparison.png',dpi=155);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for ax,label in zip(axs,['F2.8','F4','F5.6']):
        with np.load(out/label/'mean_observations.npz') as a:
            seed=a['seeds_xy'];xy=a['xy'];valid=a['valid']
        for m,name,color in zip(range(3),METHODS,colors):
            good=valid[m];delta=xy[m,good]-seed[good]
            ax.scatter(delta[:,0],delta[:,1],s=5,alpha=.3,label=name,color=color)
        ax.set(title=label,xlabel='Local center minus saved ideal: x / px',ylabel='y / px');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(out/'center_residuals.png',dpi=145);plt.close(fig)


if __name__=='__main__':main()
