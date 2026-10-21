"""Publish compact research tables/plots from completed, validated E48 runs."""
from pathlib import Path
import json
import csv

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from scripts.calibration_validation.e48_aperture_centers.white_centers import ROOT,NAMES
from scripts.calibration_validation.e48_aperture_centers.summarize_geometry import bootstrap
from scripts.calibration_validation.common.mla_local_refine_e40 import dump,csvwrite


LABELS={'ideal_current':'Current ideal','F28_circle_affine':'F2.8 circle / affine',
        'F4_circle_affine':'F4 circle / affine','F4_pupil_affine':'F4 pupil / affine',
        'F56_pupil_affine':'F5.6 pupil / affine','F4_pupil_local':'F4 pupil / local'}


def main():
    out=ROOT/'synthesis';out.mkdir(exist_ok=True)
    validation=json.loads((ROOT/'geometry_summary/validation.json').read_text())
    intrinsic_validation=json.loads((ROOT/'eval/intrinsic/validation.json').read_text())
    assert validation['status']==intrinsic_validation['status']=='passed'
    primary=[];own=[]
    for protocol,path in [('index5',ROOT/'eval/20251222/summary.json'),('depth3',ROOT/'depth3/20251222/summary.json')]:
        data=json.loads(path.read_text())
        for r in data['results']:
            if r['support']=='all_candidates_common':primary.append(dict(protocol=protocol,**r))
            if r['support']=='own_support':own.append(dict(protocol=protocol,**r))
    csvwrite(out/'primary_all_common.csv',primary)
    csvwrite(out/'own_support.csv',own)
    kt=json.loads((ROOT/'eval/intrinsic/20251222/per_frame.json').read_text())
    rng=np.random.default_rng(20261015);ktpairs=[]
    for name in NAMES[1:]:
        for metric in ['z_mae_mm','pnp_reprojection_rms_px','sl_to_lf_reprojection_rms_px']:
            selected=[r for r in kt if r['calibration_condition']=='trainfold_refit' and r['protocol']=='common_support']
            base={r['key']:r[metric] for r in selected if r['variant']==NAMES[0] and r.get(metric) is not None}
            cand={r['key']:r[metric] for r in selected if r['variant']==name and r.get(metric) is not None}
            keys=sorted(set(base)&set(cand));assert len(keys)==43
            b=bootstrap([base[k] for k in keys],[cand[k] for k in keys],rng)
            ktpairs.append(dict(variant=name,metric=metric,**b,
                                boundary='Separate train-fold reference-chain consistency; does not measure disparity-derived depth accuracy.'))
    dump(out/'intrinsic_paired.json',dict(rows=ktpairs,selection='No candidate selected; all five reported',
         interval_scope='Frame paired bootstrap, 5000 draws; conditional on shared trained models and reference chain.'))
    csvwrite(out/'intrinsic_paired.csv',ktpairs)
    boot=json.loads((ROOT/'geometry_summary/paired_bootstrap.json').read_text())
    pairs=[r for r in boot['results'] if r['support']=='pairwise_baseline_common' and r['metric']=='mae_mm' and r['state']=='field']
    all_common_pairs=[r for r in boot['results'] if r['support']=='all_candidates_common' and r['metric']=='mae_mm' and r['state']=='field']
    own_pairs=[{k:v for k,v in r.items() if k!='paired_frame_keys'} for r in boot['results']
               if r['support']=='own_support' and r['metric']=='mae_mm' and r['state']=='field']
    unresolved_99=[{k:r[k] for k in ['protocol','set_type','variant','relative_improvement_ci95','relative_improvement_ci99']}
                   for r in all_common_pairs if r['relative_improvement_ci99'][1]>=.02]
    widths=[]
    for protocol,kind in [('index5','checker'),('index5','real'),('depth3','checker')]:
        for name in NAMES[1:]:
            r=next(r for r in pairs if r['protocol']==protocol and r['set_type']==kind and r['variant']==name)
            widths.append(dict(protocol=protocol,set_type=kind,variant=name,delta_mm=r['candidate_minus_baseline'],
                               delta_ci95_mm=r['candidate_minus_baseline_ci95'],relative_improvement_ci99=r['relative_improvement_ci99']))
    dump(out/'decision_summary.json',dict(
        recommendation='Retain current deployed ideal; stopped White improves center repeatability but no tested grid gives a consistent calibrated-depth upgrade.',
        primary_all_common=primary,field_pairwise=widths,own_support=own,own_support_field_pairs=own_pairs,
        every_field_MAE_pairwise_99pct_pointwise_upper_improvement_below_2pct=all(r['relative_improvement_ci99'][1]<.02 for r in pairs),
        every_field_MAE_all_common_95pct_pointwise_upper_improvement_below_2pct=all(r['relative_improvement_ci95'][1]<.02 for r in all_common_pairs),
        all_common_2pct_improvement_unresolved_at_99pct=unresolved_99,
        intrinsic_pairs=ktpairs,
        practical_margin_note='Predeclared research-resolution margin, not application accuracy tolerance or physical-optimality proof.',
        support_note='Own-support frame differences compare changing physical point sets. Pairwise and all-candidate-common comparisons hold physical points fixed.',
        statistical_note='Frame bootstrap is conditional on shared fitted models and references, without model refitting or multiple-comparison adjustment.',
        protocol_note='Current saved-grid image baseline exactly replayed. Experimental A/C (b=0) and bilinear 3x4 field refitted per candidate, not exact MATLAB production optimizer parity.',
        new_white_note='Cross-session grid transfer evaluated on historical source-bound RAW; no new 65MP checkerboard batch was supplied.',
        validation=validation['status'],intrinsic_validation=intrinsic_validation['status']))
    fig,axs=plt.subplots(1,3,figsize=(15,5.5),constrained_layout=True)
    for ax,(protocol,kind,title) in zip(axs,[('index5','checker','Checker: interleaved held-out frames'),
                                           ('index5','real','Real scenes: never used to fit'),
                                           ('depth3','checker','Checker: held-out distance groups')]):
        chosen=[r for r in widths if r['protocol']==protocol and r['set_type']==kind]
        for i,r in enumerate(chosen):
            low,high=r['delta_ci95_mm'];value=r['delta_mm']
            ax.errorbar(value,i,xerr=[[value-low],[high-value]],fmt='o',color='#2563eb',capsize=4)
        ax.axvline(0,color='black',lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set(yticks=range(5),yticklabels=[LABELS[r['variant']] for r in chosen],
               xlabel='Candidate minus current MAE / mm\nnegative is better; paired frame 95% interval',title=title)
        ax.grid(axis='x',alpha=.2)
    fig.suptitle('White localization gains do not produce a consistent calibrated-depth gain')
    fig.savefig(out/'depth_differences.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5.5),constrained_layout=True)
    for ax,metric,title,units in [(axs[0],'z_mae_mm','Reference-chain Z MAE','mm'),(axs[1],'sl_to_lf_reprojection_rms_px','SL-to-LF reprojection','px')]:
        selected=[r for r in ktpairs if r['metric']==metric]
        for i,r in enumerate(selected):
            lo,hi=r['candidate_minus_baseline_ci95'];v=r['candidate_minus_baseline']
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=4,color='#15803d')
        ax.axvline(0,color='black',lw=1)
        ax.set(yticks=range(5),yticklabels=[LABELS[r['variant']] for r in selected],xlabel=f'Candidate minus current / {units}; 95% frame interval',title=title)
        ax.grid(axis='x',alpha=.2)
    fig.suptitle('Separate K/T refit: useful consistency signals, distinct from disparity depth')
    fig.savefig(out/'reference_chain_differences.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
