"""Build reviewable dataset tables from explicit finished SL/extrinsic outputs."""

from configs.contracts import resolve_runtime_path
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.calibration_validation.common.validate_pnp_sl_reference import dump


def _resolve_report_path(output: Path, report: Path | None = None) -> str:
    if report is not None:
        return str(report.resolve())
    if output.parent.name == "evidence":
        return str((output.parent.parent / "experiments" / f"{output.name}.md").resolve())
    return str(output.with_suffix(".md").resolve())


def register_coverage(path, output, records, boards, report=None):
    report_path = _resolve_report_path(output, report)
    matrix=json.loads(path.read_text(encoding='utf8'))
    full={'legacy-2024','psf-0317','paired-0820','paired-0903','1031-noscan','1222','0319','0524','0526','0526-2'}
    native_only={'h-sl-september','1031-scan','p16-0924'}
    for family in matrix['families']:
        fid=family['id']
        keys=[]
        if fid in full: keys=['kd','independent_pnp','native_reference','lf_reference_transform']
        elif fid in native_only:keys=['native_reference']
        elif fid=='0604':keys=['native_reference','lf_reference_transform']
        for key in keys:
            cell=family['checks'][key];cell['status']='E'
            evidence='E04' if key=='native_reference' else 'E05'
            cell['evidence_ids']=list(dict.fromkeys(cell.get('evidence_ids',[])+[evidence]))
            cell['qualification']='Only the dataset/subset/protocol explicitly listed in the all-SL experiment index. E means executed, not passed. Nominal conflicts and stored-K-only diagnostics remain separate; no family-wide metrology claim.'
        if keys:
            family['evidence_ids']=list(dict.fromkeys(family.get('evidence_ids',[])+['E04']+(['E05'] if fid in full or fid=='0604' else [])))
            family['latest_experiment_index']=str((output/'extrinsic_summary.json').resolve())
            family['latest_native_index']=str((output/'board_summary.json').resolve())
            family['next_offline_step']='Use E04/E05 for executed subsets. Resolve nominal scale/source pairing and unexplained residuals before model2x2; other subsets remain subject to original source limitations.'
    matrix['current_experiment_evidence']=[e for e in matrix['current_experiment_evidence'] if e['id'] not in ['E04','E05']]
    matrix['current_experiment_evidence'] += [
        dict(id='E04',status='executed',families=sorted(full|native_only|{'0604'}),
             report=report_path,summary=str((output/'board_summary.json').resolve()),
             result=dict(native_output_groups=len({g['dataset'] for g in boards['groups']}),native_sets=len(boards['groups']),candidate_records=sum(g['attempted'] for g in boards['groups']),measured_records=boards['measured_frames']),
             limits='Counts include duplicate retained observations and processing variants; board dimensions/planarity observation not manufacturing accuracy. P16 ChArUco measured separately.'),
        dict(id='E05',status='executed',families=sorted(full|{'0604'}),
             report=report_path,summary=str((output/'extrinsic_summary.json').resolve()),
             datasets=[dict(dataset=r['dataset'],frames=r.get('frames'),protocol=r.get('protocol'),nominal_conflict=r.get('gross_nominal_conflict')) for r in records],
             result=dict(executable_entries=sum(r['status']=='complete' for r in records),date_batches=sum(r['status']=='complete' and not r.get('observation_variant_of') for r in records),paired_records_including_variants=sum(r.get('frames',0) for r in records),train_K_and_T_entries=sum(r.get('protocol')=='train_radial2' for r in records),stored_K_only_entries=sum(r.get('protocol')=='storedKD_diagnostic' for r in records),gross_nominal_conflicts=[r['dataset'] for r in records if r.get('gross_nominal_conflict')]),
             limits='Reference agreement, not absolute accuracy. Stored-K-only diagnostics and all nominal-conflict entries excluded from normal complete-holdout comparison. Explicit parameter variants are not additional independent captures. New detections mean 1222 is a different observation version from E01/E03.')]
    matrix['authority']['latest_dataset_experiment_index']=str((output/'extrinsic_summary.json').resolve())
    dump(path,matrix)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--status',type=Path,required=True)
    p.add_argument('--register-coverage',type=Path)
    p.add_argument('--report',type=Path,default=None)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    boards=json.loads((args.root/'aggregate/board_summary.json').read_text())
    frame_rows=json.loads((args.root/'aggregate/board_per_frame.json').read_text())
    common=dict(selection='Exploratory descriptive subgroup: primary checkerboard; cache Z1600..2200mm, tilt<=15deg. Same numeric window, not matched images or causal manufacturing accuracy test.',groups=[])
    for dataset in ['20251031','20251222']:
        rr=[r for r in frame_rows if r['dataset']==dataset and r['set']=='checkerboard'
            and 1600<=r['reference_mean_z_mm']<=2200 and r['tilt_from_reference_z_deg']<=15]
        if rr:
            common['groups'].append(dict(dataset=dataset,frames=len(rr),keys=[r['key'] for r in rr],
                plane_rms_median_mm=float(np.median([r['plane_rms_mm'] for r in rr])),
                plane_rms_p05_p95_mm=np.percentile([r['plane_rms_mm'] for r in rr],[5,95]),
                endpoint_pitch_median_mm=float(np.median([r['median_endpoint_pitch_mm'] for r in rr]))))
    dump(args.output/'paper_hardboard_common_window.json',common)
    frame_lookup={(r['dataset'],r['key']):r for r in frame_rows}
    statuses=json.loads(args.status.read_text())
    observations=json.loads((args.root/'camera_observations.json').read_text())
    entries={d['dataset']:d for d in observations['datasets']}
    table=[];records=[]
    for status in statuses:
        dataset=status['dataset'];out=Path(resolve_runtime_path(status['output']));summary=out/'summary.json'
        if not status['status'].startswith('complete') or not summary.exists():
            records.append(dict(dataset=dataset,status=status['status'],reason=status.get('reason'),details=status))
            continue
        s=json.loads(summary.read_text());m=json.loads((out/'models.json').read_text())
        mode='train_radial2' if any(r['kd_mode']=='train_radial2' for r in s['results']) else 'storedKD_diagnostic'
        base_scheme=s['diagnostics'].get('base_scheme','interleaved5')
        rr={r['objective']:r for r in s['results'] if r['kd_mode']==mode and r['scheme']==base_scheme}
        keys=sorted({key for mm in m if mm['kd_mode']==mode for key in mm['test_keys']})
        measured_pitch=[frame_lookup[(dataset,key)]['median_endpoint_pitch_mm'] for key in keys if (dataset,key) in frame_lookup]
        wp=np.asarray(entries[dataset]['camera']['worldPointsXY'],float)
        steps=np.r_[np.diff(np.unique(wp[:,0])),np.diff(np.unique(wp[:,1]))]
        nominal=float(np.median(steps))
        observed=float(np.median(measured_pitch)) if measured_pitch else None
        ratio=observed/nominal if observed else None
        conflict=ratio is not None and abs(ratio-1)>.05
        record=dict(dataset=dataset,status='complete',protocol=mode,fold_scheme=base_scheme,
                    observation_variant_of=status.get('observation_variant_of'),
                    frames=len(keys),nominal_from_saved_world_mm=nominal,SL_endpoint_pitch_median_mm=observed,
                    gross_nominal_conflict=conflict,conflict_flag_definition='SL measured median differs >5% from historical nominal; screening flag, not automatic correction or metrology verdict',
                    pixel=rr['pixel'],rigid3d=rr['rigid3d'],all_results=s['results'],
                    diagnostics=s['diagnostics'],source=str(out),excluded=s.get('excluded',[]))
        records.append(record)
        detail=args.output/'extrinsics'/dataset;detail.mkdir(parents=True,exist_ok=True)
        for name in ['summary.json','models.json','per_frame.csv','input_selection.json']:
            if (out/name).exists():shutil.copy2(out/name,detail/name)
        label='尺度冲突诊断' if conflict else ('固定K诊断' if mode=='storedKD_diagnostic' else 'K/T整帧留出')
        if status.get('observation_variant_of'): label+='；'+status['observation_variant_of']+'观测的参数分支，不计新增独立数据'
        table.append(f"| {dataset} | {len(keys)} | {nominal:g} / {observed:.3f} | {rr['pixel']['z_mae_frame_equal_mm']:.3f} / {rr['rigid3d']['z_mae_frame_equal_mm']:.3f} | {rr['pixel']['pixel_rms_frame_median']:.3f} / {rr['rigid3d']['pixel_rms_frame_median']:.3f} | {label}；[逐折/逐帧](extrinsics/{dataset}/summary.json) |")
    dump(args.output/'extrinsic_summary.json',records)
    lines=['# 全批次外参目标对照','',
           '表中成对数值顺序均为 **像素目标 / 三维目标**。Z为PnP与SL的轴向差异MAE，不是模型误差或绝对精度。名义来自历史WorldPoints，SL格距取实际参与配对帧的长跨距折算值；不能用后者自动修正前者。','',
           '| 数据集 | 配对帧 | 历史名义 / SL测得格距 mm | Z MAE mm | SL→LF像素RMS中位 px | 口径/证据 |',
           '|---|---:|---:|---:|---:|---|',*table,'','## 未完成完整比较的条目','']
    for r in records:
        if r['status']!='complete':lines.append(f"- {r['dataset']}: {r['status']}；{r.get('reason') or r['details'].get('paired_frames','')}。")
    (args.output/'extrinsic_table.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    native=['# SL原生尺寸与形状观测','',
            '尺寸列为每帧统计量再跨帧取中位数；P05/P95为帧间范围，不是制造公差。平面与网格残差混合板形状、SL噪声、遮挡和角点取样，不能直接命名为板精度。解码副本和不同处理版本单列，不把记录数当独立采集数。','',
            '| 数据集 / 集合 | 可测 / 候选 | 长跨距折算单格中位 [帧P05,P95] mm | 平面RMS中位 mm | 仿射格点残差RMS中位 mm | 缓存Z中位 mm / 倾角中位 ° |',
            '|---|---:|---:|---:|---:|---:|']
    for g in boards['groups']:
        if not g['measured']:
            native.append(f"| {g['dataset']} / {g['set']} | 0 / {g['attempted']} | — | — | — | — |");continue
        x=g['metrics'];pitch=x['median_endpoint_pitch_mm']
        native.append(f"| {g['dataset']} / {g['set']} | {g['measured']} / {g['attempted']} | {pitch['median']:.4f} [{pitch['p05']:.4f}, {pitch['p95']:.4f}] | {x['plane_rms_mm']['median']:.4f} | {x['affine_grid_residual_rms_mm']['median']:.4f} | {x['reference_mean_z_mm']['median']:.0f} / {x['tilt_from_reference_z_deg']['median']:.1f} |")
    (args.output/'board_table.md').write_text('\n'.join(native)+'\n',encoding='utf8')
    for name in ['board_summary.json','board_per_frame.csv']:
        shutil.copy2(args.root/'aggregate'/name,args.output/name)
    valid=[r for r in records if r['status']=='complete' and r['protocol']=='train_radial2' and not r['gross_nominal_conflict']]
    valid.sort(key=lambda r:r['dataset'])
    fig,ax=plt.subplots(1,2,figsize=(12,max(6,.31*len(valid))),constrained_layout=True,sharey=True)
    yy=np.arange(len(valid))
    for a,key,title in zip(ax,['z_mae_frame_equal_mm','pixel_rms_frame_median'],['PnP-SL Z MAE ratio','SL-to-LF pixel RMS median ratio']):
        ratio=[r['rigid3d'][key]/r['pixel'][key] for r in valid]
        a.barh(yy,ratio,color=['#2874A6' if x<1 else '#B35B32' for x in ratio],height=.65)
        a.axvline(1,color='gray',ls='--',lw=1)
        a.set(xlabel='3D objective / pixel objective (below 1 = smaller error)',title=title)
        a.grid(axis='x',alpha=.2)
    ax[0].set_yticks(yy,[r['dataset'] for r in valid]);ax[0].invert_yaxis()
    fig.suptitle('Frame holdout; nominal conflicts and stored-K-only diagnostics excluded')
    fig.savefig(args.output/'extrinsic_comparison.png',dpi=170);plt.close(fig)
    if args.register_coverage:register_coverage(args.register_coverage,args.output,records,boards,report=args.report)
    print(json.dumps(dict(native_measured_records=boards['measured_frames'],native_groups=len(boards['groups']),
                          compared=sum(r['status']=='complete' for r in records),
                          full_holdout_without_gross_scale_conflict=len(valid),
                          gross_nominal_conflicts=[r['dataset'] for r in records if r.get('gross_nominal_conflict')]),ensure_ascii=False))


if __name__=='__main__':main()
