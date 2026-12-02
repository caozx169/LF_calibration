"""Scientific figures and reviewable report for the bounded 21-point study."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from explore_circle_21pt_calibration import metrics


def phase_summary(data,mode='mean16'):
    runs=[r for r in data['runs'] if r['group'].isdigit()]
    point_rows=[p for r in runs for e in r['evaluations'][mode] for p in e['point_evaluations']]
    frame_rows=[p for r in runs for e in r['evaluations'][mode] for p in e['frame_evaluations']]
    result=dict(data['comparison']['adapted'][mode],evaluations=point_rows,frame_evaluations=frame_rows)
    result['nearby_three_points_frame_metrics']=result['near_frame_metrics']
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--main',choices=['decoder','spatial'],default='decoder')
    ap.add_argument('--phase-count',type=int,choices=[4,16],default=4);args=ap.parse_args();root=args.root
    phase_stat=f'mean{args.phase_count}'
    spatial=args.main=='spatial';main_name='full_spatial_s1' if spatial else 'decoder_s1'
    main_step=960 if spatial else 480;candidate_name='final_all21_spatial' if spatial else 'final_all21_decoder'
    comp=json.loads((root/'training_comparison.json').read_text())
    sweep=json.loads((root/'calibration_sweep.json').read_text())
    baseline=next(r for r in sweep['experiments'] if r['name']=='s1_selected_step_inner60_mean' and r['calibration']=='inverse2')
    threefold=next(r for r in comp if r['name']==main_name and r['step']==main_step and r['calibration']=='inverse2')
    lodo=next((r for r in comp if r['name']==('spatial_lodo' if spatial else 'decoder_lodo') and r['calibration']=='inverse2'),None)
    native_threefold,native_lodo=threefold,lodo
    phase_data=json.loads((root/'phase_averaging.json').read_text()) if spatial and (root/'phase_averaging.json').exists() else None
    phase_mode=phase_data is not None
    if phase_mode:
        threefold=phase_summary(phase_data,phase_stat)
        lodo=phase_summary(json.loads((root/'lodo_phase_averaging.json').read_text()),phase_stat) if (root/'lodo_phase_averaging.json').exists() else None
    if lodo:assert lodo['point_metrics']['n']==21
    chosen=lodo or threefold;protocol='lodo' if lodo else 'threefold'
    z=np.array(sweep['Z_m']);order=np.argsort(z);base_d=np.array(sweep['features']['s1_selected_step_inner60_mean'])
    calibration_file=f'calibration_21pt_phase{args.phase_count}.json' if phase_mode else 'calibration_21pt.json'
    calibration=json.loads((root/candidate_name/calibration_file).read_text())
    final=json.loads((root/candidate_name/'results.json').read_text())['runs'][0]['checkpoints'][-1]
    final_d=np.array([next(r['D_after'] for r in final['evaluation'] if r['point']==p) for p in range(1,22)])
    if phase_mode:
        final_phase=next(r for r in phase_data['runs'] if r['group']=='final')
        final_d=np.array([np.median([r[phase_stat] for r in final_phase['predictions'] if r['point']==p]) for p in range(1,22)])
    train_metrics=calibration['fit_metrics_training_only']
    adapted_label=f'Adapted V5 + {phase_stat}' if phase_mode else 'Adapted V5'
    a,c=calibration['A'],calibration['C'];ab,cb=np.linalg.lstsq(np.c_[1/z,np.ones(21)],base_d,rcond=None)[0]
    ebase=np.array(baseline[protocol]['errors_m'])
    eft=np.array([next(r['error_m'] for r in chosen['evaluations'] if r['point']==p) for p in range(1,22)])
    angular=json.loads((root.parent/'angular_stride_probe/results.json').read_text())['rows']
    native=[r for r in angular if r['stride']==1 and r['mode']=='selected_step']
    bframes=[]
    groups=[np.array([i]) for i in range(21)] if protocol=='lodo' else [order[f::3] for f in range(3)]
    for held in groups:
        train=np.setdiff1d(np.arange(21),held)
        aa,cc=np.linalg.lstsq(np.c_[1/z[train],np.ones(len(train))],base_d[train],rcond=None)[0]
        for idx in held:
            for row in native:
                if row['point']==idx+1:
                    pred=aa/(row['stats_sensor_step']['inner60']['mean']-cc)
                    bframes.append(dict(point=idx+1,repeat=row['repeat'],Z_m=z[idx],error_m=float(pred-z[idx])))
    bpoint4=metrics([r['error_m'] for r in bframes if r['point']==4])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    ax=axes[0,0];zz=np.linspace(min(z),max(z),300)
    ax.plot(zz,ab/zz+cb,color='#888888',lw=1.2,label='Original V5: all-21 fit')
    ax.scatter(z,base_d,color='#999999',s=23,alpha=.8,label='Original V5 points')
    ax.plot(zz,a/zz+c,color='#1764ab',lw=1.7,label=adapted_label+': all-21 fit')
    ax.scatter(z,final_d,color='#1764ab',s=25)
    ax.set(xlabel='Laser distance (m)',ylabel='Mean disparity (native px / angular step)',title='All 21 points: calibration fit (training data)')
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    ax=axes[0,1]
    ax.plot(z[order],ebase[order],'o-',color='#888888',ms=4,lw=.8,label='Original V5')
    ax.plot(z[order],eft[order],'o-',color='#1764ab',ms=4,lw=1.2,label=adapted_label)
    for y in [-.2,.2]:ax.axhline(y,color='#b84a43',ls='--',lw=1)
    ax.axhline(0,color='black',lw=.5);ax.axvspan(19.5,20.5,color='#2b9647',alpha=.1)
    ax.set(xlabel='Held-out laser distance (m)',ylabel='Predicted - laser (m)',title=f'Distance-group {"leave-one-out" if lodo else "three-fold"}: 21 points')
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    ax=axes[1,0]
    for rows,offset,color,label in [(bframes,-.025,'#888888','Original V5'),(chosen['frame_evaluations'],.025,'#1764ab',adapted_label)]:
        selected=[r for r in rows if r['point'] in [3,4,5]]
        ax.scatter([r['Z_m']+offset+(r['repeat']-3)*.006 for r in selected],[r['error_m'] for r in selected],
                   s=30,alpha=.85,color=color,label=label)
    for y in [-.2,.2]:ax.axhline(y,color='#b84a43',ls='--',lw=1)
    ax.axhline(0,color='black',lw=.5);ax.axvspan(19.5,20.5,color='#2b9647',alpha=.1)
    ax.set(xlabel='Held-out laser distance (m); slight horizontal jitter',ylabel='Single-frame error (m)',
           title='Near 20 m: all five repeats held out together',xticks=[19.437,20.041,20.632])
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    ax=axes[1,1]
    labels=['Original\n3-fold','Adapted\n3-fold'];values=[baseline['threefold']['metrics']['rmse_m'],threefold['point_metrics']['rmse_m']]
    if lodo:
        labels+=['Original\nLODO','Adapted\nLODO'];values+=[baseline['lodo']['metrics']['rmse_m'],lodo['point_metrics']['rmse_m']]
    bars=ax.bar(labels,values,color=['#999999','#1764ab']*(len(labels)//2),width=.6)
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in values],padding=4)
    ax.set(ylabel='Depth RMSE (m)',title='Grouped validation, not training-fit error',ylim=(0,max(values)*1.25))
    ax.grid(axis='y',alpha=.15)
    fig.suptitle('20261019 / 13 x 13 MLA / V5View81PB / full 21-point calibration',fontsize=14)
    figure_stem='21pt_precision_validation' if phase_mode else '21pt_finetuning_comparison'
    for ext in ['png','pdf']:fig.savefig(root/f'{figure_stem}.{ext}')
    plt.close(fig)
    specs=[('head_s1',480,'只训练视差头'),('decoder_s1',480,'上下文+更新+上采样'),
           ('full_s1',480,'再放开图像编码器'),('full_s2',480,'间隔2、放开编码器'),
           ('decoder_roi80_s1',480,'统计区域扩大到0.8半径'),('full_spatial_s1',960,'空间缩放和位移增强'),
           ('circle_geo_s1',1200,'圆心代理监督+几何增强'),('decoder_seed20_s1',480,'冻结编码器方案随机种子20'),
           ('decoder_seed21_s1',480,'冻结编码器方案随机种子21'),
           ('spatial_seed20_s1',960,'空间增强方案随机种子20'),('spatial_seed21_s1',960,'空间增强方案随机种子21'),
           ('decoder_s3',480,'间隔3、上下文+更新+上采样')]
    table=[]
    for name,step,label in specs:
        kind='isotonic_pchip' if name=='circle_geo_s1' else 'inverse2'
        row=next((r for r in comp if r['name']==name and r['step']==step and r['calibration']==kind),None)
        if row:
            table.append(dict(label=label,name=name,step=step,calibration=kind,metrics=row['point_metrics'],
                              point04=row.get('point04_frame_metrics')))
    if phase_mode:
        for mode,count in [('mean4',4),('mean16',16)]:
            item=phase_data['comparison']['adapted'][mode]
            table.append(dict(label=f'空间增强+{count}位置平均',name=f'spatial_{mode}',step=960,
                              calibration='inverse2',metrics=item['point_metrics'],point04=item['point04_frame_metrics']))
    seed_names=['full_spatial_s1','spatial_seed20_s1','spatial_seed21_s1'] if spatial else ['decoder_s1','decoder_seed20_s1','decoder_seed21_s1']
    seeds=[r for r in table if r['name'] in seed_names]
    seed_range=[min(r['metrics']['rmse_m'] for r in seeds),max(r['metrics']['rmse_m'] for r in seeds)]
    validation=json.loads((root/candidate_name/'p16_runtime_verification.json').read_text())
    summary=dict(main_name=main_name,inference_mode=phase_stat if phase_mode else 'native',candidate_folder=candidate_name,
                 baseline=baseline,main_threefold=threefold,main_lodo=lodo,native_threefold=native_threefold,native_lodo=native_lodo,
                 baseline_single_frame_metrics=metrics([r['error_m'] for r in bframes]),
                 baseline_point04_frame_metrics=bpoint4,comparison=table,seed_rmse_range_m=seed_range,
                 all21_training_fit=train_metrics,calibration=calibration,runtime_verification={k:v for k,v in validation.items() if k!='rows'})
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 1019：全 21 点标定与 V5 微调探索','',
      (f'保留全部21个距离、105帧。当前建议是间隔1的cross9，冻结Depth Anything，微调光场编码器、上下文、迭代更新和上采样模块；训练加入同步空间缩放/平移和轻微光度增强。推荐模式采用{args.phase_count}个固定像素位置平均，并用相同推理方式重新拟合全部21点。完整候选和参数已导出。' if spatial else
       '保留全部21个距离、105帧。当前候选冻结图像编码器和Depth Anything，微调上下文、迭代更新和上采样模块。完整候选和配套21点参数已导出。'),'',
      '## 可直接复核的主要结果','',
      '| 评估 | 原 V5 RMSE / m | 微调后 RMSE / m |','|---|---:|---:|',
      f"| 三折，整距离组留出 | {baseline['threefold']['metrics']['rmse_m']:.4f} | {threefold['point_metrics']['rmse_m']:.4f} |"]
    if lodo:lines.append(f"| 21 次逐距离留出；每次训练其他20点 | {baseline['lodo']['metrics']['rmse_m']:.4f} | {lodo['point_metrics']['rmse_m']:.4f} |")
    lines += ['',f"点级结果使用每点5帧视差中位数。对应的105帧单帧 RMSE：原模型 {summary['baseline_single_frame_metrics']['rmse_m']:.4f}m，候选 {chosen['frame_metrics']['rmse_m']:.4f}m。",
      '',f"20.041m 点，在上述{'逐距离留出' if lodo else '三折'}评估中，原 V5 的5帧最大绝对误差为 {bpoint4['max_abs_m']:.4f}m，微调后为 {chosen['point04_frame_metrics']['max_abs_m']:.4f}m。",
      '',f"同一训练方案在单次推理下，不同随机种子的三折 RMSE 范围为 {seed_range[0]:.4f}–{seed_range[1]:.4f}m（已完成 {len(seeds)} 个种子）。",
      '',f"全105帧训练并用21点重新标定后，当前推理模式拟合 RMSE={train_metrics['rmse_m']:.4f}m，最大误差={train_metrics['max_abs_m']:.4f}m。**这是训练/标定残差，不能替代留出结果。**",
      '', '## 对照实验（均按距离整组划分）','',
      '| 方案 | 标定 | 21点三折RMSE / m | 最大点误差 / m | 20.041m的5帧最大误差 / m |',
      '|---|---|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['label']}，{r['step']}步 | {r['calibration']} | {r['metrics']['rmse_m']:.4f} | {r['metrics']['max_abs_m']:.4f} | {r['point04']['max_abs_m']:.4f} |")
    band=next((r for r in comp if r['name']==('spatial_hold20_band' if spatial else 'decoder_hold20_band') and r['calibration']=='inverse2'),None)
    if phase_mode and (root/'phase_averaging_band.json').exists():band=phase_summary(json.loads((root/'phase_averaging_band.json').read_text()),phase_stat)
    if band:
        lines += ['', '## 20m附近三点同时留出','',
          '训练完全不使用19.437、20.041、20.632m的15帧，仅用其余18点。用于检查较宽距离空档上的泛化，不把同距离的相邻帧当独立测试。','',
          '| 激光距离 / m | 点级误差 / m | 5帧最大绝对误差 / m |','|---:|---:|---:|']
        for r in sorted(band['evaluations'],key=lambda r:r['Z_m']):
            frame_errors=[abs(f['error_m']) for f in band['frame_evaluations'] if f['point']==r['point']]
            lines.append(f"| {r['Z_m']:.3f} | {r['error_m']:+.4f} | {max(frame_errors):.4f} |")
    lines += ['', '## 标定、输入与交付','',
      f'- `{candidate_name}/last.ckpt`：完整V5候选，原检查点未覆盖。{data_steps(root,candidate_name)}',
      f'- `{candidate_name}/{calibration_file}`：A={a:.12g}，C={c:.12g}；Z=A/(D-C)，Z单位m。同名模式的MAT文件保存相同参数。',
      '- 当前相机13×13 MLA；实际使用间隔1的9个十字视角。灰度重复3通道，原生512裁剪不缩放，白图校正/320；读数是圆内0.6半径区域平均视差。',
      '- P16已通过原部署V5运行入口回放全部105帧；最大视差跨主机差异 '
        f"{validation['max_disparity_difference_from_training_host_px']:.3g}px；所有应冻结参数逐张量确认未变。",
      f'- A1003实验目录：`/home/disk1/circle_20261019_explore`；P16候选：`D:/20261019_analysis/explore_21pt/{candidate_name}`。',
      '- 单次推理数据与训练访问次数在 `points_21pt.csv`、`frames_105.csv`；精度模式使用带 `phase4/phase16` 后缀的独立CSV和标定文件。',
      '', '## 结论边界与其他尝试','',
      '- 主候选的三折协议每折用14点70帧训练、7点35帧评估；同一距离的5帧始终在同一侧。曲线参数也只用该折训练点拟合。完整21次逐点留出每次训练20点100帧。',
      '- 所有21折均已完成并核对覆盖率。一折触发全图批量/逐张数值一致性检查，随后该折及尚未完成的一折使用batch=1完成；检查阈值未放宽。最终零平移读数逐帧对齐原单次结果，最大视差差异5.3e-6px。',
      (f'- 全量候选训练{1440 if spatial else 720}步，每步累积2帧；三折训练{960 if spatial else 480}步、逐点留出{1360 if spatial else 680}步，以保持每个训练样本获得近似相同的更新次数。'),
      '- 候选选择用过这批数据的分组验证，属于探索性验证；并非另一批全新物理拍摄的盲测。19.5–20.5m区间内现有实测距离只有20.041m，尚不能确认整个区间均满足0.2m。',
      '- 本次验证对象为同一圆靶的区域平均深度，没有把全图像素或其他物体视为已验收。',
      '- 二/三次曲线、带深度偏移的逆深度关系、深度空间拟合、稳健拟合、视角间隔融合均做了对照；没有发现足以替代主方案的稳定大幅收益。细节保存在 calibration_sweep.json、additional_calibration.json。',
      '- 亮斑局部清理让原V5的逐点留出RMSE从约0.229m变为0.296m，因此未采用。',
      '- 裁剪位置检查：5张20.041m原图各平移到16个像素位置。原模型最大误差0.723m，空间增强后0.241m；这是80个合成扰动结果，不是80次实拍。固定位置平均用于降低这一敏感性。',
      '- 4位置与16位置平均各有独立21点系数。16位置版在P16连续离线回放中约1.9秒/帧（只计模型与平均，不含原始采集/白图提取）；单次启动还含加载和编译开销。精度模式没有被宣称达到原单次推理的实时速度。',
      f"- 人工加入±0.03px视差的响应中位斜率：原模型约1.035，当前候选分组模型约{1.018 if spatial else 1.022:.3f}；微调后仍响应角度视差。这是输入扰动实验，不是新增测距样本。",
      '- 直接纹理匹配与低通平滑对照，各跑3种间隔和105帧，未超过网络方案；结果见 photometric_comparison.json。',
      '- 圆心位移是独立观测器；其重复性好不等于靶标内部每个像素的真实视差。直接圆心监督实验单独记录，不与激光监督的线性目标混为一谈。',
      '- 直接圆心视差加21点单调曲线仍是有用的独立参照：同样三折的点级RMSE约0.0954m；逐点留出的内部19点RMSE约0.0805m。端点外推与内部插值分开保存。',
      '- 微调监督采用基线A/Z+C生成目标，最终A仍接近基线是设计结果，不能当作不同聚焦状态光学参数不变的证据。',
      '', '建议下一轮先用固定候选、固定参数，补拍19.5、19.8、20.2、20.5m等未参与拟合的距离，每点5帧，先盲测再决定是否更新标定。','']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('REPORT',protocol,'RMSE',chosen['point_metrics']['rmse_m'],'point04 max',chosen['point04_frame_metrics']['max_abs_m'])


def data_steps(root,candidate_name):
    r=json.loads((root/candidate_name/'results.json').read_text())['runs'][0]
    return f"105帧全部实际进入训练，每帧至少{min(r['training_frame_visits'].values())}次。"


if __name__=='__main__':main()
