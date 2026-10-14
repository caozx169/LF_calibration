"""E42 White-image x integer-circle-window counterfactual crossover.

Reads frozen E41 three-exposure observations and original averaged White TIFFs.
Writes research diagnostics only. No scene scores, depth, or grid refitting.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import tifffile

REPO=Path(__file__).resolve().parents[3]
from algorithms.raw_calib.mla_calibration import fit_circle_algebraic
from algorithms.raw_calib.mla_grid_components import ncc_map

SOURCE=RUNS_ROOT / 'calibration/20261010_mla_components_e41/exposure/v2_nms9'
OUT=RUNS_ROOT / 'calibration/20261010_mla_phase_e42/crossover'
DATASETS=['20251222','20260319','20260524','20260526','20260526_2']
PAIRS=[(0,1),(1,2)]
PROTOCOL=dict(
    source='E41 v2_nms9 frozen4941row/col identities, three original averaged White exposure TIFFs per source',
    pairs='two predeclared adjacent-label pairs:0->1 and1->2; no error-based pair selection',
    selected='all cells with both actual coarse positions finite and changed; unchanged controls300 evenly spaced sorted(row,col)ranks among both-coarse cells',
    counterfactual='Cij=production circle11(image_i, actual coarse/window_j); all four in original rawXY0 native pixels',
    qualification='original both observations valid AND all four windows finite,contrast>2,peak>10,<250DN,production fit success,refined center<4rawpx from fixed savedideal seed',
    missing='all requested4941,missing coarse,original qualification and four-window losses retained; unqualified fits diagnostic only',
    decomposition='diagonal=C11-C00; I0=C10-C00; W0=C01-C00; interaction=C11-C10-C01+C00; diagonal=I0+W0+interaction',
    symmetric='Ibar=.5[(C10-C00)+(C11-C01)];Wbar=.5[(C01-C00)+(C11-C10)];diagonal=Ibar+Wbar',
    support='same four-window cell mask for every effect; original all3-valid bridge also reported',
    regions='fixed grid normalized row/col thirds:TL/TC/TR/ML/MC/MR/BL/BC/BR; source/lens states remain separate',
    statistics='descriptive within-cell vector effects, pair-level summaries; two pairs share exposures and cells, not independent temporal repeats',
    units='native raw sensor pixel vectors; exposure labels and raw DN retained, no additional flatfield or intensity normalization',
    caveat='image-defined circle centers are not optical-ray truth; changing exposure-level averaged images is not temporal noise sampling',
)


def dump(path,value):
    def encode(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
        if isinstance(x,Path):return str(x.resolve())
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,default=encode,allow_nan=False),encoding='utf8')


def q(x):
    x=np.asarray(x,float).ravel();x=x[np.isfinite(x)]
    if not len(x):return dict(n=0)
    return dict(n=len(x),mean=float(np.mean(x)),median=float(np.median(x)),p05=float(np.quantile(x,.05)),
        p95=float(np.quantile(x,.95)),rms=float(np.sqrt(np.mean(x*x))),max=float(np.max(x)))


def vector_stats(v):
    v=np.asarray(v,float)
    v=v[np.isfinite(v).all(1)]
    return dict(norm_raw_px=q(np.linalg.norm(v,axis=1)),mean_xy_raw_px=np.mean(v,axis=0).tolist() if len(v) else None,
        x_raw_px=q(v[:,0]),y_raw_px=q(v[:,1]))


def read_image(path):
    try:return tifffile.memmap(path,mode='r')
    except ValueError:return tifffile.imread(path)


def fit_window(image,coarse,seed):
    x,y=np.asarray(coarse,int);h,w=image.shape
    result=dict(center=np.full(2,np.nan),radius=np.nan,numerical=False,qualified=False,reason='window_boundary',
        peak=np.nan,floor=np.nan,mean=np.nan,contrast=np.nan,saturated_fraction=np.nan)
    if x<5 or y<5 or x+5>=w or y+5>=h:return result
    patch=np.asarray(image[y-5:y+6,x-5:x+6],np.float32)
    if not np.isfinite(patch).all():result['reason']='nonfinite_patch';return result
    peak=float(patch.max());floor=float(patch.min())
    result.update(peak=peak,floor=floor,mean=float(patch.mean()),contrast=peak-floor,
        saturated_fraction=float(np.mean(patch>=250)))
    cx,cy,radius,success=fit_circle_algebraic(patch)
    center=np.array([x-5+cx,y-5+cy])
    numerical=bool(success and np.isfinite(center).all())
    result.update(center=center if numerical else np.full(2,np.nan),radius=float(radius) if numerical else np.nan,numerical=numerical)
    if peak-floor<=2:reason='low_contrast'
    elif peak<=10:reason='low_response'
    elif peak>=250:reason='saturation'
    elif not numerical:reason='production_circle_failure'
    elif np.linalg.norm(center-seed)>=4:reason='refined_center_outside_identity'
    else:reason='valid'
    result.update(qualified=reason=='valid',reason=reason)
    return result


def effects(centers):
    c00,c01,c10,c11=centers[:,0],centers[:,1],centers[:,2],centers[:,3]
    i0=c10-c00;i1=c11-c01;w0=c01-c00;w1=c11-c10
    interaction=c11-c10-c01+c00;diagonal=c11-c00
    return dict(diagonal=diagonal,image_at_window0=i0,image_at_window1=i1,
        window_on_image0=w0,window_on_image1=w1,interaction=interaction,
        image_symmetric=.5*(i0+i1),window_symmetric=.5*(w0+w1))


def region_ids(rc):
    lo=rc.min(0);hi=rc.max(0)
    normalized=(rc-lo)/np.maximum(hi-lo,1)
    bands=np.minimum((normalized*3).astype(int),2)
    names=np.array([['TL','TC','TR'],['ML','MC','MR'],['BL','BC','BR']])
    return names[bands[:,0],bands[:,1]],normalized


def aggregate_group(ef,mask):
    result=dict(cells=int(mask.sum()),effects={key:vector_stats(v[mask]) for key,v in ef.items()})
    if not mask.any():return result
    d=ef['diagonal'][mask];i=ef['image_symmetric'][mask];w=ef['window_symmetric'][mask]
    denominator=float(np.sum(d*d))
    result.update(window_norm_larger_than_image_count=int(np.sum(np.linalg.norm(w,axis=1)>np.linalg.norm(i,axis=1))),
        window_projection_on_diagonal=float(np.sum(w*d)/denominator) if denominator>0 else None,
        image_projection_on_diagonal=float(np.sum(i*d)/denominator) if denominator>0 else None,
        projection_boundary='signed algebraic projections, may lie outside0..1; not independent physical variance shares')
    return result


def csv_rows(dataset,pair_labels,indices,rc,groups,original_valid,all3,centers,windows,formal,ef,coarse,regions):
    rows=[]
    for k,j in enumerate(indices):
        row=dict(dataset=dataset,pair=f'{pair_labels[0]:g}->{pair_labels[1]:g}',cell_index=int(j),row=int(rc[j,0]),col=int(rc[j,1]),
            region=str(regions[j]),coarse_changed=groups[k]=='changed',original_both_valid=bool(original_valid[k]),
            original_all3_valid=bool(all3[j]),four_window_formal=bool(formal[k]),
            coarse0_x=int(coarse[k,0,0]),coarse0_y=int(coarse[k,0,1]),coarse1_x=int(coarse[k,1,0]),coarse1_y=int(coarse[k,1,1]))
        for z,label in enumerate(['00','01','10','11']):
            row[f'c{label}_x']=float(centers[k,z,0]);row[f'c{label}_y']=float(centers[k,z,1])
            for key in ['qualified','reason','peak','floor','mean','contrast','saturated_fraction']:
                row[f'c{label}_{key}']=windows[k][z][key]
        for name,value in ef.items():
            row[name+'_x']=float(value[k,0]);row[name+'_y']=float(value[k,1]);row[name+'_norm']=float(np.linalg.norm(value[k]))
        row['mean_DN_ratio_image1_over_image0_fixedwindow0']=float(windows[k][2]['mean']/windows[k][0]['mean']) if windows[k][0]['mean']>0 else np.nan
        rows.append(row)
    return rows


def run_dataset(dataset):
    begun=time.perf_counter();folder=SOURCE/dataset
    metadata=json.loads((folder/'metadata.json').read_text())
    a=np.load(folder/'observations.npz');rc=a['cell_rc'];seed=a['seeds_xy'];savedxy=a['xy'];coarse=a['coarse_xy'];valid=a['valid']
    labels=a['exposure_labels'];regions,normalized=region_ids(rc)
    paths=[r['path'] for r in metadata['source_white_exposures']]
    if not np.array_equal(labels,[r['label'] for r in metadata['source_white_exposures']]):raise AssertionError('exposure source/index mismatch')
    images=[read_image(path) for path in paths]
    # Re-evaluate only the already selected actual coarse positions; no new
    # detector settings, searches, or candidates. This identifies how strongly
    # the two positions competed in each original full-image NCC map.
    ncc_values=np.full((3,3,len(rc)),np.nan)
    ncc_anchor=[]
    for image_index,image in enumerate(images):
        corr=ncc_map(image)
        for coarse_index in range(3):
            has=np.isfinite(coarse[coarse_index]).all(1)
            integer=coarse[coarse_index,has].astype(int)-4
            ncc_values[image_index,coarse_index,has]=corr[integer[:,1],integer[:,0]]
        has=np.isfinite(coarse[image_index]).all(1)
        ncc_anchor.append(float(np.nanmax(abs(ncc_values[image_index,image_index,has]-a['ncc'][image_index,has]))))
        del corr
    if max(ncc_anchor)!=0:raise AssertionError('original full-image NCC values changed')
    all3=valid.all(0);reports=[];allrows=[];examples=[]
    for i,j in PAIRS:
        finite0=np.isfinite(coarse[i]).all(1);finite1=np.isfinite(coarse[j]).all(1);both=finite0&finite1
        changed=both&np.any(coarse[i]!=coarse[j],axis=1);same=both&~changed
        changed_indices=np.flatnonzero(changed)
        same_indices=np.flatnonzero(same)
        ranks=np.unique(np.rint(np.linspace(0,len(same_indices)-1,min(300,len(same_indices)))).astype(int))
        controls=same_indices[ranks]
        indices=np.r_[changed_indices,controls]
        groups=np.r_[np.full(len(changed_indices),'changed'),np.full(len(controls),'unchanged')]
        original_both=valid[i,indices]&valid[j,indices]
        fourcoarse=np.stack([coarse[i,indices],coarse[j,indices]],1)
        centers=np.full((len(indices),4,2),np.nan);qualified=np.zeros((len(indices),4),bool);numerical=np.zeros_like(qualified)
        windows=[];anchor=[];source_qualification_mismatch=[]
        for k,idx in enumerate(indices):
            results=[]
            for z,(im,windowindex) in enumerate([(i,i),(i,j),(j,i),(j,j)]):
                result=fit_window(images[im],coarse[windowindex,idx],seed[idx])
                centers[k,z]=result['center'];qualified[k,z]=result['qualified'];numerical[k,z]=result['numerical'];results.append(result)
            windows.append(results)
            for z,source in [(0,i),(3,j)]:
                if valid[source,idx]:
                    anchor.append(float(np.max(abs(centers[k,z]-savedxy[source,idx]))))
                source_qualification_mismatch.append(bool(qualified[k,z]!=valid[source,idx]))
        formal=original_both&qualified.all(1)
        numeric=numerical.all(1)
        ef=effects(centers)
        identity=ef['diagonal']-ef['image_at_window0']-ef['window_on_image0']-ef['interaction']
        symmetric=ef['diagonal']-ef['image_symmetric']-ef['window_symmetric']
        max_identity=float(np.max(abs(identity[numeric]))) if numeric.any() else 0
        max_symmetric=float(np.max(abs(symmetric[numeric]))) if numeric.any() else 0
        if max(anchor,default=0)!=0 or any(source_qualification_mismatch):raise AssertionError('original observation/qualification replay mismatch')
        if max_identity>2e-12 or max_symmetric>2e-12:raise AssertionError('crossover additive identity mismatch')
        groupstats={};regionstats=[]
        margin0=ncc_values[i,i,indices]-ncc_values[i,j,indices]
        margin1=ncc_values[j,j,indices]-ncc_values[j,i,indices]
        for label in ['changed','unchanged']:
            selected=groups==label
            groupstats[label]=dict(selected=int(selected.sum()),original_both_valid=int(np.sum(selected&original_both)),
                all_four_numerical=int(np.sum(selected&numeric)),formal=aggregate_group(ef,selected&formal),
                original_all3_bridge=aggregate_group(ef,selected&formal&all3[indices]),
                all_numerical_diagnostic=aggregate_group(ef,selected&numeric),
                lost_original_qualification=int(np.sum(selected&~original_both)),
                lost_crosswindow_qualification=int(np.sum(selected&original_both&~qualified.all(1))),
                ncc_actual_peak_advantage_image0=q(margin0[selected&formal]),
                ncc_actual_peak_advantage_image1=q(margin1[selected&formal]),
                both_ncc_advantages_nonnegative_count=int(np.sum(selected&formal&(margin0>=-1e-7)&(margin1>=-1e-7))))
            for region in ['TL','TC','TR','ML','MC','MR','BL','BC','BR']:
                rmask=selected&formal&(regions[indices]==region)
                regionstats.append(dict(group=label,region=region,**aggregate_group(ef,rmask)))
        report=dict(dataset=dataset,pair_indices=[i,j],labels=[float(labels[i]),float(labels[j])],source_paths=[paths[i],paths[j]],
            raw_shape=list(images[i].shape),requested=len(rc),both_actual_coarse=int(both.sum()),missing_actual_coarse=int((~both).sum()),
            changed_actual_coarse=int(changed.sum()),unchanged_actual_coarse=int(same.sum()),
            original_pair_common=int(np.sum(valid[i]&valid[j])),original_all3_common=int(all3.sum()),
            selected_total=len(indices),four_window_formal=int(formal.sum()),
            four_window_reasons={label:dict(Counter([w[z]['reason'] for w in windows])) for z,label in enumerate(['00','01','10','11'])},
            groups=groupstats,regions=regionstats,anchors=dict(source_valid_replayed=len(anchor),source_max_abs_difference_raw_px=max(anchor,default=0),
                source_qualification_mismatch=sum(source_qualification_mismatch),source_NCC_max_abs_difference=max(ncc_anchor),
                additive_identity_max_abs_raw_px=max_identity,symmetric_identity_max_abs_raw_px=max_symmetric))
        pairid=f'{dataset}_{i}_{j}'
        np.savez_compressed(OUT/(pairid+'_crossover.npz'),cell_indices=indices,cell_row_col=rc[indices],groups=groups,
            centers_c00_c01_c10_c11=centers,qualified=qualified,numerical=numerical,formal=formal,
            original_pair_valid=original_both,original_all3_valid=all3[indices],coarse_0_1_xy=fourcoarse,
            ncc_actual_advantage_image0=margin0,ncc_actual_advantage_image1=margin1,**ef)
        records=csv_rows(dataset,labels[[i,j]],indices,rc,groups,original_both,all3,centers,windows,formal,ef,fourcoarse,regions)
        for k,record in enumerate(records):
            record['ncc_actual_peak_advantage_image0']=float(margin0[k]);record['ncc_actual_peak_advantage_image1']=float(margin1[k])
        allrows.extend(records)
        reports.append(report)
        # First formal changed identity by fixed row/col order, never maximal
        # error selection. One real-image example per source uses first pair.
        choice=np.flatnonzero((groups=='changed')&formal)
        if len(choice) and i==0:
            k=int(choice[0]);idx=int(indices[k]);origin=np.rint(fourcoarse[k].mean(0)).astype(int)
            x,y=origin;crop=np.stack([np.asarray(images[e][y-16:y+17,x-16:x+17],np.float32) for e in [i,j]])
            example=dict(dataset=dataset,pair_indices=[i,j],labels=labels[[i,j]],cell_index=idx,cell_row_col=rc[idx],
                raw_top_left_xy=origin-16,crops=crop,coarse_xy=fourcoarse[k],centers=centers[k],seed_xy=seed[idx],
                selection='first formal changed cell in row/col order of predefined first adjacent pair')
            np.savez_compressed(OUT/f'{dataset}_actual_changed_example.npz',**example)
            examples.append(example)
        print(json.dumps(dict(dataset=dataset,pair=[float(labels[i]),float(labels[j])],changed=int(changed.sum()),
            formal_changed=groupstats['changed']['formal']['cells'],formal_control=groupstats['unchanged']['formal']['cells'],
            delta_rms=groupstats['changed']['formal']['effects']['diagonal']['norm_raw_px'].get('rms'),
            image_rms=groupstats['changed']['formal']['effects']['image_symmetric']['norm_raw_px'].get('rms'),
            window_rms=groupstats['changed']['formal']['effects']['window_symmetric']['norm_raw_px'].get('rms'),
            interaction_rms=groupstats['changed']['formal']['effects']['interaction']['norm_raw_px'].get('rms'))),flush=True)
    result=dict(dataset=dataset,protocol=PROTOCOL,raw_shape=list(images[0].shape),source_exposures=metadata['source_white_exposures'],
        pairs=reports,seconds=time.perf_counter()-begun)
    dump(OUT/f'{dataset}_summary.json',result)
    return result,allrows,examples


def synthetic():
    yy,xx=np.indices((65,65),dtype=float);truth=np.array([32.31,32.17])
    # Periodic neighbors deliberately retained; there is one declared target.
    dx=(xx-truth[0]+4.5)%9-4.5;dy=(yy-truth[1]+4.5)%9-4.5
    base=(12+80/(1+np.exp((np.sqrt(dx*dx+dy*dy)-3.75)/.45))).astype(np.float32)
    coarse=[np.array([32,32]),np.array([33,32])];seed=truth
    rows=[]
    for name,im1 in [('positive_affine_DN',base*2+7),('clipped_positive_affine_DN',np.minimum(base*4+7,255))]:
        values=[]
        for image,window in [(base,coarse[0]),(base,coarse[1]),(im1,coarse[0]),(im1,coarse[1])]:
            values.append(fit_window(image,window,seed))
        centers=np.array([v['center'] for v in values])[None]
        ef=effects(centers)
        rows.append(dict(name=name,centers=centers[0],effects={k:v[0] for k,v in ef.items()},
            qualified=[v['qualified'] for v in values],reasons=[v['reason'] for v in values]))
    return dict(cases=rows,meaning='controlled known window shift and DN-scale/saturation perturbation; no optical truth inference from real images')


def plots(examples,reports):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(len(examples),2,figsize=(9,3*len(examples)),squeeze=False)
    for row,example in enumerate(examples):
        left,top=example['raw_top_left_xy'];colors=['#e3402f','#258ee5']
        maximum=min(250,float(np.max(example['crops'])))
        for imageidx in range(2):
            ax=axes[row,imageidx]
            ax.imshow(example['crops'][imageidx],cmap='gray',vmin=0,vmax=maximum,
                extent=[left-.5,left+32.5,top+32.5,top-.5],interpolation='nearest')
            for windowidx in range(2):
                cx,cy=example['coarse_xy'][windowidx]
                ax.add_patch(Rectangle((cx-5.5,cy-5.5),11,11,fill=False,edgecolor=colors[windowidx],lw=1.4,ls='-' if windowidx==0 else '--'))
                point=example['centers'][imageidx*2+windowidx]
                ax.plot(*point,'+',color=colors[windowidx],ms=9,mew=1.5)
            ax.plot(*example['seed_xy'],'x',color='#ffe84a',ms=6)
            ax.set_title(f"{example['dataset']} row/col {example['cell_row_col'].tolist()}\nimage label {example['labels'][imageidx]:g}, original DN")
            ax.ticklabel_format(useOffset=False);ax.set_xlabel('native raw X');ax.set_ylabel('native raw Y')
    fig.suptitle('Actual changed-coarse microimages with neighbors; red=window0, blue=window1, yellow=fixed identity seed',fontsize=10)
    fig.tight_layout(rect=(0,0,1,.975));fig.savefig(OUT/'actual_changed_microimages.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    labels=[];rows=[]
    for report in reports:
        for pair in report['pairs']:
            labels.append(report['dataset'].replace('2026','').replace('2025','')+' '+str(pair['pair_indices'][0]))
            rows.append(pair['groups']['changed']['formal'])
    for j,(key,label,color) in enumerate([('diagonal','observed diagonal','#454b54'),('window_symmetric','window effect','#b34b32'),
                                          ('image_symmetric','image effect','#2c78ae'),('interaction','interaction','#8f67ad')]):
        values=[r['effects'][key]['norm_raw_px'].get('rms',np.nan) for r in rows]
        axes[0].plot(range(len(rows)),values,'o-',label=label,color=color)
    axes[0].set_ylabel('RMS norm in native raw px');axes[0].set_title('Changed coarse, identical four-window qualified support')
    axes[0].legend(fontsize=8)
    for key,label,color in [('window_projection_on_diagonal','signed window projection','#b34b32'),('image_projection_on_diagonal','signed image projection','#2c78ae')]:
        axes[1].plot(range(len(rows)),[r.get(key,np.nan) for r in rows],'o-',label=label,color=color)
    axes[1].axhline(1,color='gray',ls='--');axes[1].axhline(0,color='gray',ls=':')
    axes[1].set_ylabel('algebraic projection; not variance contribution');axes[1].set_title('Symmetric effects sum exactly to observed diagonal');axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xticks(range(len(labels)),labels,rotation=45,ha='right');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'crossover_effects.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    reports=[];rows=[];examples=[]
    dump(OUT/'synthetic_control.json',synthetic())
    for dataset in DATASETS:
        result,records,figures=run_dataset(dataset);reports.append(result);rows.extend(records);examples.extend(figures)
    with (OUT/'per_cell_crossover.csv').open('w',newline='',encoding='utf8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    pairrows=[];regionrows=[]
    for report in reports:
        for pair in report['pairs']:
            for group,values in pair['groups'].items():
                item=dict(dataset=report['dataset'],exposure0=pair['labels'][0],exposure1=pair['labels'][1],group=group,
                    selected=values['selected'],formal=values['formal']['cells'],original_both_valid=values['original_both_valid'],
                    lost_crosswindow_qualification=values['lost_crosswindow_qualification'])
                for key,value in values['formal']['effects'].items():item[key+'_rms_raw_px']=value['norm_raw_px'].get('rms')
                item['window_projection_on_diagonal']=values['formal'].get('window_projection_on_diagonal')
                item['image_projection_on_diagonal']=values['formal'].get('image_projection_on_diagonal')
                item['all3_bridge_cells']=values['original_all3_bridge']['cells']
                for key in ['diagonal','image_symmetric','window_symmetric']:
                    item['all3_bridge_'+key+'_rms_raw_px']=values['original_all3_bridge']['effects'][key]['norm_raw_px'].get('rms')
                item['ncc_margin_image0_median']=values['ncc_actual_peak_advantage_image0'].get('median')
                item['ncc_margin_image1_median']=values['ncc_actual_peak_advantage_image1'].get('median')
                pairrows.append(item)
            for values in pair['regions']:
                item=dict(dataset=report['dataset'],exposure0=pair['labels'][0],exposure1=pair['labels'][1],
                    group=values['group'],region=values['region'],cells=values['cells'])
                for key,value in values['effects'].items():item[key+'_rms_raw_px']=value['norm_raw_px'].get('rms')
                regionrows.append(item)
    with (OUT/'per_pair_summary.csv').open('w',newline='',encoding='utf8') as file:
        writer=csv.DictWriter(file,fieldnames=list(pairrows[0]));writer.writeheader();writer.writerows(pairrows)
    with (OUT/'per_region_summary.csv').open('w',newline='',encoding='utf8') as file:
        writer=csv.DictWriter(file,fieldnames=list(regionrows[0]));writer.writeheader();writer.writerows(regionrows)
    summary=dict(protocol=PROTOCOL,datasets=reports,counts=dict(datasets=len(reports),pairs=sum(len(r['pairs']) for r in reports),
        selected_cell_pair_rows=len(rows),actual_image_examples=len(examples),
        requested_cell_pair_roster=sum(p['requested'] for r in reports for p in r['pairs']),
        selected_changed=sum(p['groups']['changed']['selected'] for r in reports for p in r['pairs']),
        formal_changed=sum(p['groups']['changed']['formal']['cells'] for r in reports for p in r['pairs']),
        selected_unchanged_controls=sum(p['groups']['unchanged']['selected'] for r in reports for p in r['pairs']),
        formal_unchanged_controls=sum(p['groups']['unchanged']['formal']['cells'] for r in reports for p in r['pairs']),
        source_valid_observation_replays=sum(p['anchors']['source_valid_replayed'] for r in reports for p in r['pairs'])),seconds=time.perf_counter()-start)
    dump(OUT/'summary.json',summary)
    dump(OUT/'validation.json',dict(counts=summary['counts'],
        pair_anchors=[dict(dataset=r['dataset'],labels=p['labels'],**p['anchors']) for r in reports for p in r['pairs']],
        no_test_scene_scores_read=True,no_original_or_frozen_grid_writes=True,
        cells_and_pairs_are_clustered_not_temporal_independent_repeats=True))
    plots(examples,reports)
    print(json.dumps(dict(completed=True,counts=summary['counts'],seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__':main()
