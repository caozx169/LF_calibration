"""Summarize a completed, fixed-scene exposure experiment without recalibration."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def statistics(rows, key, reference):
    values=np.array([r[key] for r in rows if key in r],float)
    if len(values)==0:return dict(valid=0,total=len(rows))
    return dict(valid=len(values),total=len(rows),mean_depth_m=float(reference+values.mean()),
                median_depth_m=float(reference+np.median(values)),mean_error_m=float(values.mean()),
                std_m=float(values.std(ddof=1)) if len(values)>1 else None,
                rmse_m=float(np.sqrt(np.mean(values**2))),max_abs_error_m=float(abs(values).max()),
                within_02_count=int(np.sum(abs(values)<=.2)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    folder=args.run;manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    analysis=json.loads((folder/'analysis_frames.json').read_text(encoding='utf-8'))
    records=analysis['records'];reference=analysis['reference_m']
    assert manifest['status']=='complete' and manifest['settings_restored'] and manifest['viewer_restored']
    assert len(records)==len(manifest['frames'])==30
    methods={'model_error_m':'V5 automatic ROI','fixed_roi_error_m':'V5 fixed ROI','circle_error_m':'Circle lookup'}
    levels=[]
    for ms in [50,100,200]:
        rows=[r for r in records if r['exposure_us']==ms*1000];assert len(rows)==10
        levels.append(dict(exposure_ms=ms,count=len(rows),
            saturation_mean_fraction=float(np.mean([r['fixed_roi_at255'] for r in rows])),
            roi_median_dn=float(np.median([r['fixed_roi_p10_p50_p90'][1] for r in rows])),
            methods={key:statistics(rows,key,reference) for key in methods}))
    blocks=[]
    for block in range(1,7):
        rows=[r for r in records if r['block']==block]
        blocks.append(dict(block=block,exposure_ms=rows[0]['exposure_us']/1000,
                           methods={key:statistics(rows,key,reference) for key in methods}))
    seed=np.array(analysis['fixed_roi_seed']);centers=np.array([r['model']['target_full_xy_radius'] for r in records if 'model' in r])
    result=dict(reference_m=reference,levels=levels,blocks=blocks,
                model_roi_center_radius_span_px=np.ptp(centers,axis=0).tolist(),
                fixed_vs_auto_max_abs_difference_m=max(abs(r['model_error_m']-r['fixed_roi_error_m']) for r in records if 'model_error_m' in r and 'fixed_roi_error_m' in r),
                settings_restored=manifest['settings_restored'],viewer_restored=manifest['viewer_restored'],
                source_manifest=str(folder/'manifest.json'),source_analysis=str(folder/'analysis_frames.json'))
    (folder/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    colors=['#2563d8','#7c3aed','#d97706'];xs=np.arange(3)
    for j,(key,label) in enumerate(methods.items()):
        stats=[r['methods'][key] for r in levels];valid=[i for i,r in enumerate(stats) if r['valid']]
        axes[0,0].errorbar(xs[valid]+(j-1)*.08,[stats[i]['mean_depth_m'] for i in valid],
            yerr=[stats[i]['std_m'] for i in valid],fmt='o-',capsize=4,label=label,color=colors[j])
    axes[0,0].axhline(reference,c='#475569',ls='--',label=f'Laser {reference:.3f} m')
    axes[0,0].set_xticks(xs,['50','100','200']);axes[0,0].set(xlabel='Exposure (ms)',ylabel='Mean depth +/- sample std (m)',title='Same target, fixed model and calibration')
    axes[0,0].legend(fontsize=8)
    axes[0,1].bar(xs,[r['saturation_mean_fraction']*100 for r in levels],color='#64748b')
    axes[0,1].set_xticks(xs,['50','100','200']);axes[0,1].set(xlabel='Exposure (ms)',ylabel='Fixed target ROI at 255 DN (%)',title='Center-view clipping')
    for key,label,color in [('model_error_m','V5 automatic ROI',colors[0]),('circle_error_m','Circle lookup',colors[2])]:
        rr=[(i+1,r[key]) for i,r in enumerate(records) if key in r]
        axes[1,0].plot([i for i,e in rr],[100*e for i,e in rr],'o-',ms=3,label=label,color=color)
    axes[1,0].axhspan(-20,20,color='#dcfce7',alpha=.5,zorder=0)
    for i in range(1,6):axes[1,0].axvline(5*i+.5,c='#cbd5e1',lw=.7)
    axes[1,0].axhline(0,c='#475569',lw=.7)
    axes[1,0].set(xlabel='Saved frame order (5 frames per block)',ylabel='Depth error (cm)',
                 title='Block exposures: 200 / 100 / 50 / 50 / 100 / 200 ms')
    axes[1,0].legend(fontsize=8)
    for k,label in enumerate(['Center x','Center y','Radius']):
        rr=[(i+1,r['model']['target_full_xy_radius'][k]-seed[k]) for i,r in enumerate(records) if 'model' in r]
        axes[1,1].plot([i for i,e in rr],[e for i,e in rr],'.-',label=label)
    axes[1,1].axhline(0,c='#475569',lw=.7)
    axes[1,1].set(xlabel='Saved frame order',ylabel='Difference from fixed 100 ms anchor (px)',title='Automatic target localization changes')
    axes[1,1].legend(fontsize=8)
    fig.savefig(folder/'exposure_comparison.png',dpi=170);fig.savefig(folder/'exposure_comparison.pdf')
    lines=['# 固定靶标曝光序列',f'用户确认参考距离 **{reference:.3f} m**。50、100、200 ms各10张，合计30张完整9344×7000 Mono8 RAW；增益保持0 dB。',
           '按200/100/50、50/100/200 ms两轮反向顺序采集，每个块5张。每次切换曝光停流、清队列并丢弃两张完整帧后开始保存。',
           '**相机原设置已经完整恢复，Viewer实时预览已恢复。** 本轮没有更改模型、白图或距离系数。','',
           '| 曝光 | ROI饱和比例 | 网络平均深度 | 网络平均误差 | 网络标准差 | 网络最大绝对误差 | 圆心平均深度 | 圆心最大绝对误差 | 圆心有效数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for level in levels:
        m=level['methods']['model_error_m'];c=level['methods']['circle_error_m']
        cv=lambda k:f"{c[k]:.3f} m" if k in c else '无有效结果'
        lines.append(f"| {level['exposure_ms']} ms | {100*level['saturation_mean_fraction']:.1f}% | {m['mean_depth_m']:.3f} m | {100*m['mean_error_m']:+.1f} cm | {100*m['std_m']:.1f} cm | {100*m['max_abs_error_m']:.1f} cm | {cv('mean_depth_m')} | {cv('max_abs_error_m')} | {c['valid']}/{c['total']} |")
    lines+=['','网络标准差为每档10张的样本标准差，平均误差是固定参数对照结果，不是重新标定后的拟合残差。圆心只统计有效检测，失败数量另列；没有为通过测试剔除异常值。',
            f"固定ROI来自首张100 ms图，作为诊断对照。固定ROI与自动ROI网络测距的最大差别为 **{100*result['fixed_vs_auto_max_abs_difference_m']:.3f} cm**。",
            f"自动ROI在30帧中的圆心x/y和半径跨度依次为 {', '.join(f'{v:.4f}' for v in result['model_roi_center_radius_span_px'])} px。",
            '', '影像复核发现背景有人员经过，整幅场景并非静止。200 ms前后两块网络平均误差约+4.1 cm和+29.3 cm；圆心法前后都约-25.6 cm。因此曝光与背景/时间变化存在混杂，不能把网络差异全部归因于曝光。前后块差异保存在summary.json。',
            '50/100 ms这组无ROI饱和，网络和圆心各10张均在0.2 m以内；200 ms饱和约60.7%，网络5/10、圆心0/10在0.2 m以内。100 ms是本组值得优先验证的候选曝光，尚不代表所有位置与照明条件均已验证。',
            '', '原始RAW保存在P16对应实验目录；manifest.json逐帧记录曝光、增益、相机时间戳、主机UTC、frame ID及取帧状态。analysis_frames.json保留逐帧模型、圆心和固定ROI结果。',
            '', '![曝光对比](exposure_comparison.png)', '', '![各块首帧：可见背景人员变化](exposure_previews.jpg)']
    background_path=folder/'background_swap_diagnostic.json'
    if background_path.exists():
        background=json.loads(background_path.read_text(encoding='utf-8'))
        names={'first_original':'前块原图','last_original':'后块原图','first_target_last_background':'前块中心区域＋后块外围背景','last_target_first_background':'后块中心区域＋前块外围背景'}
        lines+=['','## 额外的合成背景扰动诊断',
                '保留半径为圆靶内圆1.6倍的中心区域，只替换外围图像，九个视角使用相同区域划分。这是合成输入敏感性检查，不是新增物理测距样本；拼接边界也可能引入影响。',
                '| 输入 | 网络深度 |', '|---|---:|']
        for r in background['cases']:lines.append(f"| {names[r['case']]} | {r['depth_m']:.5f} m |")
        lines+=['','替换外围背景引起约12.6–16.0 cm的网络深度变化，支持网络对目标之外图像内容敏感。这说明训练与评估需要加入背景变化和遮挡扰动；尚不能把实拍中的全部跳变唯一归因于人员经过。']
    (folder/'REPORT.md').write_text('\n\n'.join(lines[:4])+'\n\n'+'\n'.join(lines[4:])+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
