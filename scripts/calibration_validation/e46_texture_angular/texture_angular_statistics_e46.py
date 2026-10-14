"""E46 saved-result paired statistics and same-mask point effect sizes.

Only stdlib, NumPy and SciPy are imported. No runner, Torch, image decoding,
optimization, detection, RAW or GPU work. Run once after the producer reports
all five CPU datasets and final paired tables complete.
"""
from __future__ import annotations

from configs.contracts import RUNS_ROOT

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO=Path(__file__).resolve().parents[3]
ROOT=RUNS_ROOT / 'calibration/20261011_texture_angular_e46/texture_cpu'
DATASETS=('20251031','20251222','20260524','20260526','20260526_2')
CONTRASTS=(('free_corner','linear_corner'),('free_geometry','linear_geometry'),
    ('free_joint5','linear_joint5'),('free_joint005','linear_joint005'),
    ('free_geometry','free_joint5'),('free_geometry','free_joint005'),
    ('linear_geometry','linear_joint5'),('linear_geometry','linear_joint005'))
FOCUS=(('free_geometry','free_joint005'),('linear_geometry','linear_joint005'),
    ('free_geometry','linear_geometry'),('free_joint005','linear_joint005'))
GEOMETRY_METRICS=('mae_mm','forward_component_rms_px_per_step','transverse_rms_px_per_step','median_view_MAD_px_per_step')
PHOTO_METRICS=('affine_l1','raw_l1','ncc','query_coverage')
HIGHER_BETTER={'ncc','query_coverage'}
WEIGHT_PROTOCOL=dict(G=dict(geometry_weight=5.,photo_weight=0.),J5=dict(geometry_weight=5.,photo_weight=1.),
    J005=dict(geometry_weight=.05,photo_weight=1.),field_regularization=1e-4,
    boundary='J.05 minus G compares joint weight schemes; it changes geometry and photo weights and is not a photo-only causal contrast. J5 minus G is the matched geometry-weight control.')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(clean(v),ensure_ascii=False) if isinstance(v,(list,tuple,dict,np.ndarray)) else v for k,v in row.items()})


def number(value):
    if value in ('',None):return None
    value=float(value);return value if math.isfinite(value) else None


def distribution(values):
    values=np.asarray(values,float)
    if not len(values):return dict(n=0,mean=None,median=None,std=None,q05=None,q25=None,q75=None,q95=None,min=None,max=None)
    q=np.quantile(values,[.05,.25,.5,.75,.95])
    return dict(n=len(values),mean=float(np.mean(values)),median=float(q[2]),
        std=float(np.std(values,ddof=1)) if len(values)>1 else 0.,q05=float(q[0]),q25=float(q[1]),q75=float(q[3]),q95=float(q[4]),
        min=float(values.min()),max=float(values.max()))


def paired_statistics(delta,metric):
    delta=np.asarray(delta,float)
    if not np.isfinite(delta).all():raise ValueError('Nonfinite paired frame delta')
    wins=delta>0 if metric in HIGHER_BETTER else delta<0
    p=float(wilcoxon(delta).pvalue) if len(delta) and np.any(delta) else (1. if len(delta) else None)
    result=dict(frames=len(delta),wins=int(wins.sum()),ties=int((delta==0).sum()),
        losses=int(len(delta)-wins.sum()-(delta==0).sum()),
        mean_delta=float(np.mean(delta)) if len(delta) else None,median_delta=float(np.median(delta)) if len(delta) else None,
        nominal_frame_Wilcoxon_p=p,delta_direction='target minus source',
        improvement_direction='positive' if metric in HIGHER_BETTER else 'negative')
    result.update({'delta_'+k:v for k,v in distribution(delta).items() if k not in ['n','mean','median']})
    return result


def unique_index(rows,fields,label):
    index={};duplicates=[]
    for row in rows:
        key=tuple(row[k] for k in fields)
        if key in index:duplicates.append(key)
        index[key]=row
    if duplicates:raise ValueError(f'{label}: duplicate source identities: {duplicates[:6]}')
    return index


def frame_pairs(dataset,rows,photo_rows):
    geometry=unique_index(rows,('set_type','key','method','support'),'geometry')
    photometry=unique_index(photo_rows,('set_type','key','method'),'photo')
    aggregates=[];photo_aggregates=[];frames=[]
    for kind in ('checker','real'):
        for source,target in CONTRASTS:
            for isphoto,metrics,index in [(False,GEOMETRY_METRICS,geometry),(True,PHOTO_METRICS,photometry)]:
                base={key[1]:row for key,row in index.items() if key[0]==kind and key[2]==source and (isphoto or key[3]=='all_methods_common')}
                new={key[1]:row for key,row in index.items() if key[0]==kind and key[2]==target and (isphoto or key[3]=='all_methods_common')}
                common=sorted(set(base)&set(new))
                for metric in metrics:
                    delta=[];keys=[]
                    for key in common:
                        a,b=number(base[key][metric]),number(new[key][metric])
                        if a is None or b is None:continue
                        if int(base[key]['fold'])!=int(new[key]['fold']):raise ValueError('Paired source frame has different fold assignments')
                        d=b-a;delta.append(d);keys.append(key)
                        frames.append(dict(dataset=dataset,set_type=kind,key=key,fold=int(base[key]['fold']),
                            domain='photo' if isphoto else 'geometry',source=source,target=target,metric=metric,
                            source_value=a,target_value=b,delta_target_minus_source=d,
                            improvement=d>0 if metric in HIGHER_BETTER else d<0))
                    aggregate=dict(dataset=dataset,set_type=kind,source=source,target=target,metric=metric,
                        requested_source_frames=len(base),requested_target_frames=len(new),joined_source_frames=len(common),
                        missing_source_keys=sorted(set(new)-set(base)),missing_target_keys=sorted(set(base)-set(new)),
                        invalid_metric_keys=sorted(set(common)-set(keys)),**paired_statistics(delta,metric))
                    (photo_aggregates if isphoto else aggregates).append(aggregate)
    return aggregates,photo_aggregates,frames,geometry


def compare_table(reference_path,recomputed):
    fields=('dataset','set_type','source','target','metric')
    reference=unique_index(read_csv(reference_path),fields,str(reference_path));current=unique_index(recomputed,fields,'recomputed')
    missing=sorted(set(reference)-set(current));extra=sorted(set(current)-set(reference))
    maxima={k:0. for k in ['mean_delta','median_delta','nominal_frame_Wilcoxon_p']};count_errors=0;value_errors=0
    differences=[]
    for key in sorted(set(reference)&set(current)):
        a,b=reference[key],current[key];local={}
        for k in ['frames','wins','ties']:
            error=int(a[k])!=int(b[k]);count_errors+=int(error)
            if error:local[k]=dict(reference=int(a[k]),recomputed=int(b[k]))
        for k in maxima:
            av,bv=number(a[k]),number(b[k])
            if (av is None)!=(bv is None):value_errors+=1;local[k]=dict(reference=av,recomputed=bv)
            elif av is not None:
                difference=abs(av-bv);maxima[k]=max(maxima[k],difference)
                if difference!=0:local[k]=dict(reference=av,recomputed=bv,absolute_difference=difference)
        if local:differences.append(dict(zip(fields,key),differences=local))
    result=dict(path=str(reference_path),status='passed' if not missing and not extra and not count_errors and not value_errors and max(maxima.values())==0 else 'failed',
        reference_rows=len(reference),recomputed_rows=len(current),matched_rows=len(set(reference)&set(current)),
        missing_identities=missing,extra_identities=extra,count_mismatches=count_errors,missing_value_mismatches=value_errors,
        maximum_absolute_differences=maxima,difference_rows=differences)
    return result


def point_effects(dataset,root,out,geometry):
    frame_rows=[];pooled={};errors=0;max_metric_error=0.;missing=[];source_counts=Counter();keys=set()
    for kind,key,method,support in geometry:
        if support=='all_methods_common':keys.add((kind,key))
    for kind,key in sorted(keys):
        path=root/dataset/'details'/key.rsplit('/',1)[0]/(key.rsplit('/',1)[1]+'.npz')
        if not path.exists():missing.append(str(path));continue
        with np.load(path,allow_pickle=False) as src:
            names=src['methods'].astype(str).tolist();z=src['reference_Z_mm'];pred=src['predicted_depth_mm']
            eligible=src['eligible_mask'];inverse=src['inverse_valid'];common=src['all_positive_inverse_mask'];physical=src['physical_index'];fold=int(src['fold'])
        expected_inverse=np.isfinite(pred)&(pred>0);expected_common=eligible&expected_inverse.all(0)
        errors+=int(not np.array_equal(inverse,expected_inverse) or not np.array_equal(common,expected_common))
        errors+=int(np.any(common&(~np.isfinite(z)|(z<=0))) or len(set(physical.tolist()))!=len(physical))
        delta_predictions=[];delta_errors=[];source_predictions=[];target_predictions=[]
        for source,target in FOCUS:
            si,ti=names.index(source),names.index(target);a,b=pred[si,common],pred[ti,common];reference=z[common]
            base=geometry[kind,key,source,'all_methods_common'];new=geometry[kind,key,target,'all_methods_common']
            errors+=int(int(base['fold'])!=fold or int(new['fold'])!=fold or int(base['n_depth_points'])!=int(common.sum()) or int(new['n_depth_points'])!=int(common.sum()))
            ae=np.abs(a-reference);be=np.abs(b-reference);dz=b-a;de=be-ae
            if len(a):
                source_mae=float(ae.mean());target_mae=float(be.mean());delta_mae=target_mae-source_mae
                max_metric_error=max(max_metric_error,abs(source_mae-float(base['mae_mm'])),abs(target_mae-float(new['mae_mm'])))
            else:source_mae=target_mae=delta_mae=None
            row=dict(dataset=dataset,set_type=kind,key=key,fold=fold,source=source,target=target,requested_points=len(z),
                same_all_methods_common_points=int(common.sum()),source_mae_mm=source_mae,target_mae_mm=target_mae,delta_mae_mm=delta_mae,
                median_abs_prediction_difference_mm=float(np.median(abs(dz))) if len(dz) else None,
                mean_abs_prediction_difference_mm=float(np.mean(abs(dz))) if len(dz) else None,
                p95_abs_prediction_difference_mm=float(np.percentile(abs(dz),95)) if len(dz) else None,
                maximum_abs_prediction_difference_mm=float(np.max(abs(dz))) if len(dz) else None,
                median_signed_prediction_difference_mm=float(np.median(dz)) if len(dz) else None,
                median_signed_absolute_error_change_mm=float(np.median(de)) if len(de) else None,
                median_abs_absolute_error_change_mm=float(np.median(abs(de))) if len(de) else None,
                maximum_source_positive_prediction_mm=float(np.max(a)) if len(a) else None,
                maximum_target_positive_prediction_mm=float(np.max(b)) if len(b) else None)
            frame_rows.append(row);identity=(kind,source,target)
            slot=pooled.setdefault(identity,dict(dz=[],de=[],frame_deltas=[],frame_medians=[],points=0,zero_point_keys=[]))
            slot['dz'].append(dz);slot['de'].append(de);slot['points']+=len(dz)
            if delta_mae is not None:slot['frame_deltas'].append(delta_mae);slot['frame_medians'].append(row['median_abs_prediction_difference_mm'])
            else:slot['zero_point_keys'].append(key)
            source_predictions.append(pred[si]);target_predictions.append(pred[ti]);delta_predictions.append(pred[ti]-pred[si])
            delta_errors.append(abs(pred[ti]-z)-abs(pred[si]-z))
        destination=out/'points'/dataset/key.rsplit('/',1)[0]/(key.rsplit('/',1)[1]+'.npz')
        destination.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(destination,physical_index=physical,reference_Z_mm=z,same_common_mask=common,eligible_mask=eligible,
            sources=np.asarray([a for a,b in FOCUS]),targets=np.asarray([b for a,b in FOCUS]),
            source_predictions_mm=np.stack(source_predictions),target_predictions_mm=np.stack(target_predictions),
            delta_predictions_target_minus_source_mm=np.stack(delta_predictions),
            delta_absolute_error_target_minus_source_mm=np.stack(delta_errors),fold=np.array(fold))
        source_counts[kind]+=1
    summaries=[]
    for (kind,source,target),slot in sorted(pooled.items()):
        dz=np.concatenate(slot['dz']);de=np.concatenate(slot['de']);fd=np.asarray(slot['frame_deltas'])
        summaries.append(dict(dataset=dataset,set_type=kind,source=source,target=target,source_frames=source_counts[kind],
            scored_source_frames=len(fd),point_count=slot['points'],zero_common_point_keys=slot['zero_point_keys'],
            pooled_point_median_abs_prediction_difference_mm=float(np.median(abs(dz))) if len(dz) else None,
            frame_equal_median_of_point_median_abs_prediction_difference_mm=float(np.median(slot['frame_medians'])) if len(fd) else None,
            pooled_point_median_signed_prediction_difference_mm=float(np.median(dz)) if len(dz) else None,
            pooled_point_median_abs_absolute_error_change_mm=float(np.median(abs(de))) if len(de) else None,
            pooled_point_median_signed_absolute_error_change_mm=float(np.median(de)) if len(de) else None,
            frame_delta_mae_distribution_mm=distribution(fd),
            effect_size_scope='Point medians descriptive only; inference uses paired source frames, never points as independent samples'))
    validation=dict(dataset=dataset,detail_source_frames=dict(source_counts),missing_point_packets=missing,
        point_mask_inverse_identity_or_fold_errors=errors,maximum_point_to_frame_MAE_difference_mm=max_metric_error,
        status='passed' if not missing and not errors and max_metric_error==0 else 'failed')
    return summaries,frame_rows,validation


def report(summary,out):
    tables=summary['point_effects'];aliases=['free joint.05','linear joint.05','free→linear geom','free→linear joint.05']
    gc=summary['paired_geometry_comparison'];pc=summary['paired_photo_comparison']
    stats={(r['dataset'],r['set_type'],r['source'],r['target']):r for r in summary['paired_geometry'] if r['metric']=='mae_mm'}
    lines=['# E46：配对统计复核与同点效应量','',
        f"**复核状态：{summary['status']}。** 仅读取最终CPU CSV/NPZ；未导入runner/Torch、未优化、检测、读取RAW或运行GPU。",'',
        '所有差值均为 target−source。几何误差与光度L1负值改善；NCC、query coverage 正值改善。每个源帧只配对一次，缺值和共同点损失保留。Wilcoxon为未校正探索性双侧检验，点数不是实验样本数。','',
        f"几何 paired.csv 复核 {gc['matched_rows']} 行；photo paired_photo.csv 复核 {pc['matched_rows']} 行。mean/median/p 最大绝对差分别为 {max(gc['maximum_absolute_differences'].values()):.6g} / {max(pc['maximum_absolute_differences'].values()):.6g}；frames/wins/ties 计数错误分别 {gc['count_mismatches']} / {pc['count_mismatches']}。缺身份/缺值也独立登记在summary.json。",'',
        '**方法边界：G=geometry5/photo0，J5=geometry5/photo1，J.05=geometry0.05/photo1；field regularization 均固定 1e−4。J.05−G 是联合权重方案对比，同时改变几何与光度权重，不是仅开关 photo 的因果估计。J5−G 是几何权重更匹配的控制。**','',
        '## 重点四对：帧均ΔMAE / 同点预测差','',
        '前两列分别为 free_geometry→free_joint005、linear_geometry→linear_joint005；后两列为 free_geometry→linear_geometry、free_joint005→linear_joint005。每格为 **帧均ΔMAE(mm) / pooled同点|Δ预测Z|中位(mm)**。第二个量只是同一mask上的点级效应量，不以点计算显著性；frame-equal版本和逐帧分布保存在CSV/JSON。总体MAE接近不推出逐点预测相同。','']
    for kind,label in [('checker','棋盘'),('real','普通/混合场景')]:
        lines.extend([f'### {label}','', '| 批次 | '+' | '.join(aliases)+' |','|---|'+'---:|'*4])
        for dataset in summary['datasets']:
            cells=[]
            for source,target in FOCUS:
                item=next(r for r in tables if (r['dataset'],r['set_type'],r['source'],r['target'])==(dataset,kind,source,target))
                d=item['frame_delta_mae_distribution_mm']['mean'];m=item['pooled_point_median_abs_prediction_difference_mm']
                cells.append(f'{d:+.3f} / {m:.3f}' if d is not None and m is not None else '无共同点')
            lines.append('| '+dataset[4:]+' | '+' | '.join(cells)+' |')
        lines.append('')
    lines.extend(['## 四对帧级胜负与探索性 p','',
        '列顺序同上；每格为 **改善帧/配对源帧；未校正双侧 Wilcoxon p**。未拒绝差异不能用作等效性检验。',''])
    for kind,label in [('checker','棋盘'),('real','普通/混合场景')]:
        lines.extend([f'### {label}','', '| 批次 | '+' | '.join(aliases)+' |','|---|'+'---:|'*4])
        for dataset in summary['datasets']:
            cells=[]
            for source,target in FOCUS:
                row=stats[dataset,kind,source,target]
                cells.append(f"{row['wins']}/{row['frames']}; {row['nominal_frame_Wilcoxon_p']:.3g}")
            lines.append('| '+dataset[4:]+' | '+' | '.join(cells)+' |')
        lines.append('')
    lines.extend(['## 匹配几何权重的控制：free J5−G','',
        '普通/混合场景结果如下；其量级与前述 J.05 联合方案分开解释。小 p 也不放大微小的工程效应。','',
        '| 批次 | ΔMAE（mm） | 改善帧/源帧 | p |','|---|---:|---:|---:|'])
    for dataset in summary['datasets']:
        row=stats[dataset,'real','free_geometry','free_joint5']
        lines.append(f"| {dataset[4:]} | {row['mean_delta']:+.5f} | {row['wins']}/{row['frames']} | {row['nominal_frame_Wilcoxon_p']:.3g} |")
    small=next(r for r in tables if (r['dataset'],r['set_type'],r['source'],r['target'])==('20260526_2','checker','free_geometry','free_joint005'))
    tail=next(r for r in tables if (r['dataset'],r['set_type'],r['source'],r['target'])==('20260524','checker','free_geometry','free_joint005'))
    comp=stats['20260526','real','free_geometry','linear_geometry'];joint=stats['20260526','real','free_joint005','linear_joint005']
    joint_effect=next(r for r in tables if (r['dataset'],r['set_type'],r['source'],r['target'])==('20260526','real','free_joint005','linear_joint005'))
    lines.extend(['','## 均值、逐点变化与尾部的区别','',
        f"0526_2 棋盘 free J.05−G 帧均ΔMAE仅 {small['frame_delta_mae_distribution_mm']['mean']:+.5f}mm，但同点预测|ΔZ|中位 {small['pooled_point_median_abs_prediction_difference_mm']:.3f}mm；均值接近有改善/退化抵消，不是预测逐点相同。",
        f"0524 棋盘该方案帧均ΔMAE {tail['frame_delta_mae_distribution_mm']['mean']:+.3f}mm，帧级差值中位 {tail['frame_delta_mae_distribution_mm']['median']:+.3f}mm、q95 {tail['frame_delta_mae_distribution_mm']['q95']:+.3f}mm；均值受退化尾部影响，完整分布保留。",
        f"0526 普通/混合场景 free→linear geometry 的ΔMAE {comp['mean_delta']:+.3f}mm、{comp['wins']}/{comp['frames']}帧改善、p={comp['nominal_frame_Wilcoxon_p']:.3g}；对应 joint.05 的ΔMAE {joint['mean_delta']:+.3f}mm、p={joint['nominal_frame_Wilcoxon_p']:.3g}，但预测|ΔZ|中位仍 {joint_effect['pooled_point_median_abs_prediction_difference_mm']:.3f}mm。两个联合结果的总体接近不构成逐点或物理机制等价证明。"])
    lines.extend(['## 支持与解释边界','',
        '深度逐点比较严格使用保存的all-methods共同eligible正inverse mask，并独立从预测重建该mask；没有按差值裁点或截断巨大正Z。各源帧physical index、完整mask、四对source/target预测和误差变化另存points/，保留请求分母。',
        '光度只核对已有帧级CSV的源帧join、差值、胜帧和p；没有重新采样图像或宣称已独立验证逐像素mask。query_coverage也作为较大更好的指标复核。',
        '这里的场景帧在E46由各自测试折评分，源帧身份/折号都参与检查；没有把点或重复方法行当独立样本。差值/预测差均限既有MAT/LK观察器、SL参考与本轮权重，不与E45编码观察器分数跨表排名。',
        '已有均值或小p并不定位物理中心/像差，也不自动构成工程收益。所有方向均保留，未按测试最优拼接方法。','',
        '产物：summary.json、paired_geometry_recomputed.csv、paired_photo_recomputed.csv、paired_source_frame.csv、point_effects.csv、point_effects_per_frame.csv、points/。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(args):
    if 'torch' in sys.modules:raise RuntimeError('Torch must not be imported for this bounded saved-result audit')
    if not (args.root/'paired.csv').exists() or not (args.root/'paired_photo.csv').exists():raise FileNotFoundError('Wait for producer completion and final paired tables; no partial run')
    geometry=[];photo=[];frames=[];effects=[];point_frames=[];point_validation=[];counts=[]
    for dataset in args.datasets:
        rows=read_csv(args.root/dataset/'per_frame.csv');ph=read_csv(args.root/dataset/'photo_per_frame.csv')
        gg,pp,ff,index=frame_pairs(dataset,rows,ph);geometry.extend(gg);photo.extend(pp);frames.extend(ff)
        ee,ef,validation=point_effects(dataset,args.root,args.out,index);effects.extend(ee);point_frames.extend(ef);point_validation.append(validation)
        counts.append(dict(dataset=dataset,geometry_rows=len(rows),photo_rows=len(ph),
            source_frames=len({(r['set_type'],r['key']) for r in rows}),checker_source_frames=len({r['key'] for r in rows if r['set_type']=='checker'}),
            scene_source_frames=len({r['key'] for r in rows if r['set_type']=='real'})))
        print('E46statistics',dataset,'source frames',counts[-1]['source_frames'],'point audit',validation['status'],flush=True)
    geo_compare=compare_table(args.root/'paired.csv',geometry);photo_compare=compare_table(args.root/'paired_photo.csv',photo)
    status='passed' if geo_compare['status']=='passed' and photo_compare['status']=='passed' and all(r['status']=='passed' for r in point_validation) else 'failed'
    summary=dict(status=status,datasets=args.datasets,counts=counts,paired_geometry_comparison=geo_compare,paired_photo_comparison=photo_compare,
        paired_geometry=geometry,paired_photo=photo,point_validation=point_validation,point_effects=effects,
        method_weight_protocol=WEIGHT_PROTOCOL,
        torch_imported='torch' in sys.modules,no_refit_no_detection_no_RAW_no_GPU=True,
        inference='Source-frame paired inference only; point effects descriptive; no equivalence claim from similar means or nonsignificant tests')
    dump(args.out/'summary.json',summary);write_csv(args.out/'paired_geometry_recomputed.csv',geometry);write_csv(args.out/'paired_photo_recomputed.csv',photo)
    write_csv(args.out/'paired_source_frame.csv',frames);write_csv(args.out/'point_effects.csv',effects);write_csv(args.out/'point_effects_per_frame.csv',point_frames)
    report(summary,args.out);print(json.dumps(clean(dict(status=status,geometry=geo_compare,photo=photo_compare,point_validation=point_validation)),ensure_ascii=False),flush=True)


def selfcheck(out):
    delta=np.tile([-2.,0.,1.],4);low=paired_statistics(delta,'mae_mm')
    positive=np.tile([.2,.4,0.],4);high=paired_statistics(positive,'ncc')
    if low['wins']!=4 or high['wins']!=8 or low['mean_delta']!=-1/3 or low['ties']!=4:raise AssertionError('Direction/tie/mean anchor failed')
    high_only=paired_statistics(positive,'query_coverage')
    if high_only['wins']!=8:raise AssertionError('Coverage win direction failed')
    # Opposing point changes can cancel frame MAE while predictions differ.
    z=np.array([100.,100.]);a=np.array([90.,110.]);b=np.array([110.,90.])
    if np.mean(abs(b-z))-np.mean(abs(a-z))!=0 or np.median(abs(b-a))!=20:raise AssertionError('Point effect vs mean-error anchor failed')
    result=dict(status='passed',mean_delta_target_minus_source=low['mean_delta'],error_wins=low['wins'],ncc_wins=high['wins'],coverage_wins=high_only['wins'],
        cancelled_delta_MAE_mm=0.,median_absolute_prediction_difference_mm=20.,torch_imported='torch' in sys.modules,
        no_dataset_results_read=True)
    dump(out/'selfcheck.json',result);print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path)
    p.add_argument('--datasets',nargs='+',default=list(DATASETS));p.add_argument('--selfcheck',action='store_true');p.add_argument('--report-only',action='store_true');args=p.parse_args()
    args.out=args.out or args.root/'statistics';args.out.mkdir(parents=True,exist_ok=True)
    if args.selfcheck:selfcheck(args.out)
    elif args.report_only:
        summary=json.loads((args.out/'summary.json').read_text(encoding='utf-8'));summary['method_weight_protocol']=WEIGHT_PROTOCOL
        dump(args.out/'summary.json',summary);report(summary,args.out)
    else:run(args)


if __name__=='__main__':main()
