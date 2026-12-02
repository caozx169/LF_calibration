"""Package the all-21-point candidate and its matched scalar calibration."""
from pathlib import Path
import argparse,csv,json,shutil
import numpy as np
from scipy.io import savemat,loadmat


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--candidate',type=Path,required=True)
    ap.add_argument('--phase-results',type=Path);ap.add_argument('--lodo-phase-results',type=Path);args=ap.parse_args()
    root=args.candidate;data=json.loads((root/'results.json').read_text());run=data['runs'][0]
    assert data['arguments']['stride']==1 and data['arguments']['roi']==.6
    assert data['arguments']['module'] in ['decoder','full'] and data['arguments'].get('target','laser_linear')=='laser_linear'
    assert run['fold']==-1 and len(run['training_frame_visits'])==105 and min(run['training_frame_visits'].values())>0
    record=run['checkpoints'][-1];assert len(record['train_points'])==21 and not record['heldout_points']
    a,c=record['coefficients'];points=sorted(record['evaluation'],key=lambda r:r['point'])
    trainable_modules=['cnet','update_block','feat_compress','mask_enhanced']
    frozen_modules=['encoder','vit']
    if data['arguments']['module']=='full':trainable_modules.insert(0,'encoder');frozen_modules=['vit']
    zmin=min(r['Z_m'] for r in points);zmax=max(r['Z_m'] for r in points)
    calibration=dict(version=1,model='V5View81PB',checkpoint='last.ckpt',config='hparams.yaml',
        base_checkpoint=data['source_checkpoint'],angular_grid=13,angular_stride=1,
        view_offsets_vu=[[-2,0],[-1,0],[0,-2],[0,-1],[0,0],[0,1],[0,2],[1,0],[2,0]],
        disparity_units='native sub-aperture pixels per sensor angular step',
        preprocessing='This camera white-derived MLA centers; white P99.95; gain floor 0.8*center; /320; native 512x512 translated crop; no resize',
        statistic='Per-frame mean model disparity within 0.6 times inner circle radius; calibration uses median of five frame means at each distance',
        A=a,B=0.,C=c,forward='D=A/Z+C',inverse='Z=A/(D-C)',
        intended_depth_range_m=[19.5,20.5],calibration_depth_range_m=[zmin,zmax],
        valid_disparity_range=[a/zmax+c,a/zmin+c],calibration_points=list(range(1,22)),
        training_frames=105,source='20261019 all 21 distance groups, all five frames per distance',
        capture_configuration='Current 20261019 camera and white calibration; numeric focus position was not recorded',
        training=dict(steps=data['arguments']['steps'],accumulate=data['arguments']['accumulate'],
                      trainable_modules=trainable_modules,frozen_modules=frozen_modules,
                      photometric_augmentation=data['arguments'].get('augment',False),
                      spatial_augmentation=data['arguments'].get('spatial_augment',False),
                      minimum_frame_visits=min(run['training_frame_visits'].values())),
        fit_metrics_training_only=record['train_metrics'],
        status='Offline candidate; fitted on all source frames. Grouped validation is separate; no new 19.5-20.5m blind captures yet.',
        calibration_points_detail=[dict(point=r['point'],Z_m=r['Z_m'],D=r['D_after']) for r in points])
    (root/'calibration_21pt.json').write_text(json.dumps(calibration,indent=2,allow_nan=False),encoding='utf-8')
    savemat(root/'coef_21pt.mat',dict(coef=np.array([[a,c]]),coef_layout='[A,C]',inverse_formula='Z=A/(D-C)',A=a,B=0.,C=c,angular_grid=13,angular_stride=1,
                                  calibration_points=np.arange(1,22)[None],depth_range_m=np.array([[zmin,zmax]])))
    assert np.array_equal(loadmat(root/'coef_21pt.mat')['coef'],np.array([[a,c]]))
    with (root/'points_21pt.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['point','laser_m','D','predicted_m','error_m','repeat_D_std'])
        writer.writeheader()
        for r in points:
            p=r['point'];d=r['D_after'];zz=a/(d-c)
            writer.writerow(dict(point=p,laser_m=r['Z_m'],D=d,predicted_m=zz,error_m=zz-r['Z_m'],
                repeat_D_std=np.std([s['D'] for s in record['predictions'] if s['point']==p],ddof=1)))
    depths={r['point']:r['Z_m'] for r in points}
    with (root/'frames_105.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['point','repeat','laser_m','D','predicted_m','error_m','training_visits'])
        writer.writeheader()
        for r in record['predictions']:
            p=r['point'];zz=a/(r['D']-c)
            writer.writerow(dict(point=p,repeat=r['repeat'],laser_m=depths[p],D=r['D'],predicted_m=zz,error_m=zz-depths[p],
                training_visits=run['training_frame_visits'][f"{p:02d}_{r['repeat']:02d}"]))
    text=f'''# 1019：21 点全量微调候选

`last.ckpt` 是从此前部署的 **V5View81PB** 微调得到的完整检查点。全部 21 个距离、105 帧都实际进入训练；原检查点未修改。

- 使用当前相机的 **13×13 MLA**，从中提取间隔 1 的 cross9；不是另一台 9×9 相机。
- 原生 512×512 子视角裁剪、不缩放；白图校正 `/320`，与本次基线一致。
- 测量值取圆靶内半径 0.6 区域的平均视差。21 点标定使用每点 5 帧平均视差的中位数。
- 冻结模块：{', '.join(frozen_modules)}；训练模块：{', '.join(trainable_modules)}，{data['trainable_parameters']:,} 个参数。
- 训练空间增强：{data['arguments'].get('spatial_augment',False)}；若启用，各视角同步缩放0.88–1.12倍并平移，监督视差按缩放倍数换算；推理仍使用原生裁剪。
- 训练 {data['arguments']['steps']} 次参数更新、每次累积 {data['arguments']['accumulate']} 帧；每个原始帧至少使用 {min(run['training_frame_visits'].values())} 次。

单次推理（native）的全 21 点关系：`D = {a:.12g}/Z + ({c:.12g})`，即 `Z = {a:.12g}/(D - ({c:.12g}))`，Z 单位 m。
`calibration_21pt.json` 和 `coef_21pt.mat` 保存同一组参数，必须与此检查点及上述预处理、统计区域配套使用。

单次推理的 21 点拟合 RMSE 为 {record['train_metrics']['rmse_m']:.4f} m，最大误差 {record['train_metrics']['max_abs_m']:.4f} m。**这两项是训练/标定残差，不是独立验收精度。**
整组留出结果见父目录的实验报告。当前仅覆盖同一圆靶的区域平均深度；没有把全图各像素或其他物体视为已验收。

加载时沿用原 V5 runtime，指定本目录 `last.ckpt`、`hparams.yaml`，并把 `da_ckpt_dir` 指向原部署包的 `assets/models/lfdisp_v5_20260526_2/da_ckpts`。
P16 实际加载与 105 帧回放结果保存为 `p16_runtime_verification.json`。

标定数据范围为 {zmin:.3f}–{zmax:.3f} m，用户计划工作区间为 19.5–20.5 m。转换时不裁剪数值来掩盖误差；超范围应另行标记。
'''
    (root/'README.md').write_text(text,encoding='utf-8')
    if args.phase_results:
        phase=json.loads(args.phase_results.read_text())
        final_phase=next(r for r in phase['runs'] if r['group']=='final')
        expected={(r['point'],r['repeat']):r['D'] for r in record['predictions']}
        assert len(final_phase['predictions'])==105
        assert max(abs(r['native']-expected[(r['point'],r['repeat'])]) for r in final_phase['predictions'])<2e-5
        additions=['','## 平移平均精度模式','','同一份检查点提供以下匹配的推理与标定配置。各视角同步平移，不增加相机的角度基线；先平均视差，再转为深度。',
                   '','| 模式 | 模型估计数量 | 三折点级RMSE / m | 20.041m五帧最大误差 / m |','|---|---:|---:|---:|']
        lodo=json.loads(args.lodo_phase_results.read_text()) if args.lodo_phase_results else None
        for mode,count in [('mean4',4),('mean16',16)]:
            ev=final_phase['evaluations'][mode][0]
            assert ev['fold']==-1 and len(ev['train_points'])==21 and not ev['heldout_points']
            aa,cc=ev['A'],ev['C'];cal=dict(calibration)
            offsets=[list(v) for v in phase['offsets_xy'] if count==16 or v[0]==v[1]]
            assert len(offsets)==count
            detail=[]
            for p in range(1,22):
                selected=[r for r in final_phase['predictions'] if r['point']==p]
                detail.append(dict(point=p,Z_m=selected[0]['Z_m'],D=float(np.median([r[mode] for r in selected]))))
            cal.update(mode=mode,A=aa,C=cc,inference_phase_offsets_xy=offsets,phase_count=count,
                padding='Reflect padding, then integer translated 512 crops; ROI moves with the image',
                statistic=f'Mean of {count} fixed translated ROI disparity means per frame; median of five frame estimates per calibration distance',
                valid_disparity_range=[aa/zmax+cc,aa/zmin+cc],calibration_points_detail=detail,
                fit_metrics_training_only=phase['comparison']['final'][mode]['point_metrics'],
                validation={'threefold':phase['comparison']['adapted'][mode]})
            if lodo:cal['validation']['lodo']=lodo['comparison']['adapted'][mode]
            (root/f'calibration_21pt_phase{count}.json').write_text(json.dumps(cal,indent=2,allow_nan=False),encoding='utf-8')
            with (root/f'points_21pt_phase{count}.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=['point','laser_m','D','predicted_m','error_m']);writer.writeheader()
                for p in detail:
                    zz=aa/(p['D']-cc);writer.writerow(dict(point=p['point'],laser_m=p['Z_m'],D=p['D'],predicted_m=zz,error_m=zz-p['Z_m']))
            with (root/f'frames_105_phase{count}.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=['point','repeat','laser_m','D','predicted_m','error_m']);writer.writeheader()
                for p in final_phase['predictions']:
                    zz=aa/(p[mode]-cc);writer.writerow(dict(point=p['point'],repeat=p['repeat'],laser_m=p['Z_m'],D=p[mode],predicted_m=zz,error_m=zz-p['Z_m']))
            savemat(root/f'coef_21pt_phase{count}.mat',dict(coef=np.array([[aa,cc]]),coef_layout='[A,C]',inverse_formula='Z=A/(D-C)',
                A=aa,B=0.,C=cc,angular_grid=13,angular_stride=1,phase_offsets_xy=np.array(offsets),phase_count=count))
            assert np.array_equal(loadmat(root/f'coef_21pt_phase{count}.mat')['coef'],np.array([[aa,cc]]))
            val=phase['comparison']['adapted'][mode]
            additions.append(f"| {mode} | {count} | {val['point_metrics']['rmse_m']:.4f} | {val['point04_frame_metrics']['max_abs_m']:.4f} |")
        additions += ['','默认推荐 `mean4` 与 `calibration_21pt_phase4.json`。完整21次逐点留出中，它的RMSE为0.105m、20.041m五帧最大误差为0.031m；16位置版为0.108m和0.104m，保留为备选。',
                      '这些平均操作是同一帧的多个网络采样位置，不是新增独立实拍样本。空间位置稳定性见父目录报告。',
                      '', '`measure_circle_v5_candidate.py` 按 `--mode native/mean4/mean16` 自动读取本目录对应参数。输入必须是本相机已经按白图/320归一化的float32 cross9 `[9,512,512]`，`--circle cx cy radius` 使用裁剪坐标中的内圆。',
                      '', '例如：`python measure_circle_v5_candidate.py --repo <原部署包> --candidate <本目录> --views <归一化子视角.npy> --circle <cx> <cy> <radius> --mode mean4`。',
                      '', '该工具报告测量值和是否位于工作范围；不裁剪深度，也不会把工作范围标记当作精度认证。','']
        with (root/'README.md').open('a',encoding='utf-8') as f:f.write('\n'.join(additions))
        for name in ['measure_circle_v5_candidate.py','probe_circle_phase_average.py']:
            shutil.copy2(Path(__file__).with_name(name),root/name)
    print('EXPORTED',a,c,'training RMSE',record['train_metrics']['rmse_m'])


if __name__=='__main__':main()
