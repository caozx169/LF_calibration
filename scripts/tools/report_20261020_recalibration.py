"""Export paired calibrations and a concise report of the fixed 21/3 split."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import savemat


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def metrics(e):
    e=np.array(e)
    return dict(n=len(e),rmse_m=float(np.sqrt(np.mean(e*e))),max_abs_m=float(max(abs(e))),within_02_fraction=float(np.mean(abs(e)<=.2)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args();root=args.root
    results=read(root/'calibration_results.json')['results'];labels=read(root/'labels.json')
    bundle=root/'calibration_bundle';bundle.mkdir(exist_ok=True)
    network='old/adapted/mean4/inverse2_x';circle='new/circle/circle_pchip'
    old_cal=read(root.parent/'20261019_circle_disparity/explore_21pt/final_all21_spatial/calibration_21pt_phase4.json')
    matrix={}
    for asset in ['old','new']:
        rows=read(root/asset/'adapted_predictions.json')['rows']
        errs=[old_cal['A']/(r['mean4']-old_cal['C'])-r['Z_m'] for r in rows if r['point']>=22]
        matrix[f'{asset}_white_old_range']=metrics(errs)
        for kind in ['inverse2','inverse2_x']:
            matrix[f'{asset}_white_new_range_{kind}']=results[f'{asset}/adapted/mean4/{kind}']['test_frame_metrics']
    base=dict(model='V5View81PB',angular_grid=13,angular_stride=1,view_offsets_dv_du=[[-2,0],[-1,0],[0,-2],[0,-1],[0,0],[0,1],[0,2],[1,0],[2,0]],
        view_shape_hw=[537,717],calibration_points=list(range(1,22)),test_points=[22,23,24],repeats=3,
        labels=labels,network_retrained_on_20261020=False,
        scope='Same target, current optical setup and sampled field positions; 22-24 were not used to fit coefficients. Variants were compared on this test set; a later new capture should confirm the selected profile.')
    for asset in ['old','new']:
        centers='D:/20261019_analysis/validated_inner_disk/mla_centers_ideal.npy' if asset=='old' else 'D:/20261020_analysis/white/centers_ideal_yx.npy'
        white='D:/20261019_analysis/white_mean.npy' if asset=='old' else 'D:/20261020_analysis/white/white_mean.npy'
        for kind,suffix in [('inverse2','plain'),('inverse2_x','x')]:
            result=results[f'{asset}/adapted/mean4/{kind}'];coeff=result['fit']['coefficients']
            obj=dict(base,method='model_mean4_'+suffix,asset_set=asset,centers_file=centers,white_file=white,
                checkpoint='D:/20261019_analysis/explore_21pt/final_all21_spatial/last.ckpt',
                config='D:/20261019_analysis/explore_21pt/final_all21_spatial/hparams.yaml',
                inference_offsets_xy=[[0,0],[1,1],[2,2],[3,3]],normalization='white P99.95, floor=0.8*center, /320',roi_radius_fraction=.6,
                A=coeff[0],C=coeff[1],Bx=coeff[2] if len(coeff)>2 else 0.,
                forward='D=A/Z+C+Bx*(cx_full_native/716-0.5)',inverse='Z=A/(D-C-Bx*(cx_full_native/716-0.5))',
                position_units='Full native center-view pixels, not the 512x512 crop coordinates',
                training_field_box_xy=result['field_limits_training_xy'],training_lodo_metrics=result['training_lodo_metrics'],
                test_frame_metrics=result['test_frame_metrics'],test_points_results=result['points'][21:])
            save(bundle/f'model_mean4_{suffix}_{asset}white.json',obj)
            savemat(bundle/f'coef_model_mean4_{suffix}_{asset}white.mat',dict(coef_A_C_Bx=np.array([obj['A'],obj['C'],obj['Bx']]),
                   normalization_width_minus_1=716,formula=obj['inverse']))
        result=results[f'{asset}/circle/circle_pchip']
        obj=dict(base,method='circle_pchip',asset_set=asset,centers_file=centers,
            disparity_knots=result['fit']['disparity_knots'],inverse_distance_knots=result['fit']['inverse_distance_knots'],
            inverse='Z=1/PCHIP(D_knots, inverse_Z_knots)(D)',extrapolation_allowed=False,
            training_field_box_xy=result['field_limits_training_xy'],test_frame_metrics=result['test_frame_metrics'],test_points_results=result['points'][21:])
        save(bundle/f'circle_lookup_{asset}white.json',obj)
    script_root=Path(__file__).resolve().parent
    for name in ['measure_20261020_target.py','analyze_20261020_recalibration.py','analyze_20261019_circle_disparity.py',
                 'circle_target_subpixel.py','probe_circle_v5.py','probe_circle_phase_average.py']:
        shutil.copy2(script_root/name,bundle/name)
    pos=results[network]['points'];train=pos[:21];xy=np.array([r['xy_normalized'] for r in train]);z=np.array([r['Z_m'] for r in train])
    corr=float(np.corrcoef(1/z,xy[:,1])[0,1])
    sensitivity={key:results[network+key]['test_frame_metrics'] for key in ['_exclude19','_original19']}
    summary=dict(recommended_network_profile='model_mean4_x_oldwhite.json',recommended_target_observer='circle_lookup_newwhite.json',
        network=results[network],circle=results[circle],matrix=matrix,labels=labels,label19_sensitivity=sensitivity,
        vertical_position_inverse_distance_correlation=corr,
        selection_reason='Retain the extraction paired with the existing checkpoint; add horizontal position only. Vertical position is almost collinear with inverse distance, so the xy term is not treated as an independently identified optical correction.',
        no_new_network_training=True)
    save(root/'summary.json',summary)

    fig,axes=plt.subplots(2,2,figsize=(12,8.4),constrained_layout=True)
    methods=[('old/adapted/mean4/inverse2','Model: new range only','#999999'),
             (network,'Model: new range + horizontal position','#1764ab'),(circle,'Circle + new lookup','#2d8b57')]
    for index,(key,label,color) in enumerate(methods):
        rows=[r for r in results[key]['frames'] if r['point']>=22]
        axes[0,0].scatter([r['Z_m']+(index-1)*.025+(r['repeat']-2)*.005 for r in rows],
                          [r['error_m'] for r in rows],s=35,label=label,color=color)
    for yy in [-.2,.2]:axes[0,0].axhline(yy,color='#b43a34',ls='--',lw=1)
    axes[0,0].axhline(0,color='black',lw=.5);axes[0,0].set(title='22-24 test: all nine single frames',xlabel='Laser distance (m); slight jitter',ylabel='Prediction - laser (m)')
    axes[0,0].legend(fontsize=7)
    xyp=np.array([r['xy_normalized'] for r in pos])*[716,536]
    sc=axes[0,1].scatter(xyp[:21,0],xyp[:21,1],c=z,cmap='viridis',s=40)
    axes[0,1].scatter(xyp[21:,0],xyp[21:,1],marker='X',color='#c43e36',s=75,label='Test 22-24')
    for i,p in enumerate(pos):axes[0,1].annotate(str(p['point']),xyp[i],xytext=(3,3),textcoords='offset points',fontsize=7)
    axes[0,1].invert_yaxis();axes[0,1].set(title='Observed target positions',xlabel='Native view x (px)',ylabel='Native view y (px)')
    axes[0,1].legend(fontsize=8);fig.colorbar(sc,ax=axes[0,1],label='Calibration distance (m)')
    keys=list(matrix);maxes=[matrix[k]['max_abs_m'] for k in keys]
    axes[1,0].barh(range(len(keys)),maxes,color=['#888888','#6788aa','#1764ab']*2)
    axes[1,0].set_yticks(range(len(keys)),['Old white / old curve','Old white / new curve','Old white / new curve + x',
        'New white / old curve','New white / new curve','New white / new curve + x'],fontsize=8)
    axes[1,0].axvline(.2,color='#b43a34',ls='--');axes[1,0].set(xlabel='Maximum absolute test-frame error (m)',title='Same fixed checkpoint: asset comparison')
    for i,value in enumerate(maxes):axes[1,0].text(value+.008,i,f'{value:.3f}',va='center',fontsize=8)
    order=np.argsort(z)
    for key,label,color in [methods[0],methods[1]]:
        errors={r['point']:r['error_m'] for r in results[key]['training_lodo']}
        axes[1,1].plot(z[order],[errors[int(i+1)] for i in order],'o-',ms=3,lw=1,label=label,color=color)
    axes[1,1].axhline(0,color='black',lw=.5);axes[1,1].set(title='Calibration groups: leave one group out',xlabel='Laser distance (m)',ylabel='Held-out group error (m)')
    axes[1,1].legend(fontsize=7)
    for ax in axes.ravel():ax.grid(alpha=.15)
    fig.savefig(root/'calibration_test_comparison.png',dpi=180);fig.savefig(root/'calibration_test_comparison.pdf');plt.close(fig)

    net,geo=results[network],results[circle];c=net['fit']['coefficients']
    lines=['# 20261020：21组标定、3组独立于拟合的测试','',
        '**本轮不需要重新训练网络。** 沿用已有微调 V5 + mean4，使用01–21重拟合距离及横向位置系数，22–24的9张测试图全部达到0.2 m要求。',
        f"模型最大单帧误差 **{net['test_frame_metrics']['max_abs_m']:.4f} m**，RMSE **{net['test_frame_metrics']['rmse_m']:.4f} m**；圆心曲线最大误差 **{geo['test_frame_metrics']['max_abs_m']:.4f} m**。",'',
        '| 组 | 激光 / m | 模型组级测距 / m | 模型偏差 / m | 圆心曲线 / m | 圆心偏差 / m |',
        '|---|---:|---:|---:|---:|---:|']
    for n,g in zip(net['points'][21:],geo['points'][21:]):
        lines.append(f"| {n['point']} | {n['Z_m']:.3f} | {n['prediction_m']:.3f} | {n['error_m']:+.3f} | {g['prediction_m']:.3f} | {g['error_m']:+.3f} |")
    lines+=['','组级测距由三帧视差与位置分别取中位数后换算；最大误差及RMSE仍按9张单帧逐张计算。','', '## 配套参数','',
        '网络主方案沿用旧白图提取和原微调 checkpoint，加载新的 `model_mean4_x_oldwhite.json`。新白图分支及无位置项分支一并保留作对照，不能混用配套系数。',
        f'`D = {c[0]:.12f}/Z + ({c[1]:.12f}) + ({c[2]:.12f})*(cx_full/716 - 0.5)`。',
        '`cx_full` 是完整717像素宽中心子视角中的圆心横坐标，不能使用512裁剪图中的坐标。视差先按四个固定平移位置平均，再换算距离。',
        '该系数用于圆靶ROI平均视差的目标级测距；本次没有验证全图逐像素深度精度。',
        '圆心主方案使用新白图资产与 `circle_lookup_newwhite.json`，曲线为对逆距离做单调 PCHIP，禁止范围外外推。', '',
        '## 是否需要新白图或新训练','',
        '| 白图 | 距离关系 | 横向位置项 | 9张最大误差 / m |', '|---|---|---|---:|']
    for asset in ['old','new']:
        lines.append(f"| {asset} | 原曲线 | 无 | {matrix[f'{asset}_white_old_range']['max_abs_m']:.4f} |")
        for kind in ['inverse2','inverse2_x']:
            lines.append(f"| {asset} | 01–21新拟合 | {'有' if kind.endswith('_x') else '无'} | {matrix[f'{asset}_white_new_range_{kind}']['max_abs_m']:.4f} |")
    lines+=['','旧白图配新距离关系已能通过这9张测试；单换新白图而沿用旧距离关系仍不通过。主要收益来自重新标定距离关系，横向位置项进一步降低误差。本轮没有进行任何权重更新。', '',
        '## 标签与适用范围','',
        '- 01原标22.501 m，用户确认是移动前约20.114 m；16由15.541更正为25.541 m。',
        '- 19由27.737暂改27.337 m，用户记不清原读数，因此标记为待核实；保留原标签文件及更正记录。',
        f"- 19使用原标签或不参加拟合时，推荐模型的最大测试误差分别为 {sensitivity['_original19']['max_abs_m']:.4f} m、{sensitivity['_exclude19']['max_abs_m']:.4f} m，仍全部小于0.2 m。",
        '- 每组3帧；所有系数只用01–21拟合。22–24参与本轮候选方案比较，但没有进入系数拟合或网络训练。确定方案后仍建议新拍一组作最终现场确认。',
        '- 01与05是近乎相同的距离，因此内部验证称为留一采集组，不等于所有距离都彼此独立。',
        f'- 纵向位置与逆距离相关系数为 {corr:.6f}，故不把xy拟合解释为独立的二维光学校正；主方案只加横向项。',
        f"- 模型训练中心位置覆盖 x≈{xy[:,0].min()*716:.1f}–{xy[:,0].max()*716:.1f} px、y≈{xy[:,1].min()*536:.1f}–{xy[:,1].max()*536:.1f} px。测试中心约x=325–331、y=266–268 px，不代表全视场精度。",
        '- 三组测试实际距离为19.518、20.139、20.725 m；20.725 m略超计划的19.5–20.5 m工作范围。',
        '', '[参数与运行入口](calibration_bundle/README.md) · [完整数值](calibration_results.json) · [标签更正](labels.json)', '',
        '![对照结果](calibration_test_comparison.png)','', '![全部靶标定位](new/target_positions_contact.jpg)','']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    (bundle/'README.md').write_text('''# 1020标定参数包

网络推荐：`model_mean4_x_oldwhite.json`。圆心推荐：`circle_lookup_newwhite.json`。
当前包引用P16上已有的白图与checkpoint路径；不复制或覆盖权重。
原始RAW输入为9344×7000 Mono8。程序自动检测圆靶位置，无需输入参考深度。

```powershell
C:/Users/Thinkpad/miniconda3/envs/LFDips_0326/python.exe D:/20261020_analysis/calibration_bundle/measure_20261020_target.py --raw <RAW路径> --calibration D:/20261020_analysis/calibration_bundle/model_mean4_x_oldwhite.json --output <结果JSON路径>
```

把calibration参数换为同目录的circle_lookup_newwhite.json即可运行圆心法。
JSON保存A、C、Bx和明确公式；MAT变量名为coef_A_C_Bx，不能当作旧两参数coef.mat直接替换。
空间项必须使用完整子视角坐标，程序已自动处理。范围标记只说明覆盖情况，不保证单帧精度。
完整测试与标签不确定性见上一级REPORT.md。镜头、相机或测距基准改变后需要重新核验。
''',encoding='utf-8')
    print(json.dumps(dict(matrix=matrix,recommended_coefficients=c,label19_sensitivity=sensitivity),indent=2))


if __name__=='__main__':main()
