"""Fit signed circle disparity against laser range, with distance-group holdout."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator


def fit_model(z, d, model):
    a, c = np.linalg.lstsq(np.c_[1/z, np.ones(len(z))], d, rcond=None)[0]
    if model == 'inverse2':
        return np.array([a, 0., c])
    # A shifted inverse curve is an empirical alternative, not a measured
    # optical origin. Fixed search domain stays nonsingular over 15--30 m.
    fit = least_squares(lambda p: (p[0]/(z+p[1])+p[2]-d)/.1,
                        [a, 0., c], bounds=([-1000.,-14.,-10.],[1000.,100.,10.]),
                        max_nfev=2000, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def forward(z, p):
    return p[0]/(z+p[1])+p[2]


def inverse(d, p):
    return p[0]/(d-p[2])-p[1]


def metrics(error):
    return dict(mae_m=float(np.mean(abs(error))), rmse_m=float(np.sqrt(np.mean(error**2))),
                max_abs_m=float(np.max(abs(error))), bias_m=float(np.mean(error)))


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(run):
    source=json.loads((run/'circle_disparity_fit.json').read_text(encoding='utf-8'))
    white=json.loads((run/'white_centers_summary.json').read_text(encoding='utf-8'))
    z=np.array(source['distances_m']); d=np.array(source['point_disparity'])
    det=np.load(run/'circle_detections.npy'); ds=np.load(run/'disparity_per_frame.npy')
    xy=np.load(run/'median_circle_xy.npy'); shifts=np.load(run/'median_disparity_xy.npy')
    assert det.shape==(21,5,9,6) and np.all(det[...,5]==1) and np.isfinite(det).all()
    assert ds.shape==(21,5) and len(source['source_frames'])==105
    models={}
    for model in ['inverse2','shifted_inverse3']:
        p=fit_model(z,d,model)
        pred=inverse(d,p)
        cvpred=[];cvframes=[]
        for i in range(len(z)):
            train=np.arange(len(z))!=i
            pcv=fit_model(z[train],d[train],model)
            cvpred.append(float(inverse(d[i],pcv)))
            cvframes.append(inverse(ds[i],pcv))
        cvpred=np.asarray(cvpred); cvframes=np.array(cvframes)
        error=d-forward(z,p)
        models[model]=dict(A_px_m_per_step=float(p[0]),B_m=float(p[1]),C_px_per_step=float(p[2]),
            forward_formula='D = A / (Z_m + B) + C',inverse_formula='Z_m = A / (D - C) - B',
            disparity_rmse_px_per_step=float(np.sqrt(np.mean(error**2))),
            disparity_r2=float(1-np.sum(error**2)/np.sum((d-d.mean())**2)),
            in_sample_depth=metrics(pred-z),leave_one_distance_out=metrics(cvpred-z),
            heldout_single_frame_depth=metrics(cvframes-z[:,None]),
            train_prediction_m=pred.tolist(),lodo_prediction_m=cvpred.tolist())
    m2=models['inverse2']['leave_one_distance_out']['rmse_m']
    m3=models['shifted_inverse3']['leave_one_distance_out']['rmse_m']
    chosen='shifted_inverse3' if m3 < .9*m2 else 'inverse2'
    final=models[chosen];trainpred=np.array(final['train_prediction_m']);cvpred=np.array(final['lodo_prediction_m'])
    sort_d=np.argsort(d)
    if not np.all(np.diff(z[sort_d]) < 0):
        raise ValueError('Measured disparity-depth mapping is not strictly monotonic')
    lookup=PchipInterpolator(d[sort_d],z[sort_d],extrapolate=False)
    loo_lookup=[]
    for i in range(21):
        train=np.arange(21)!=i
        order=np.argsort(d[train])
        loo=PchipInterpolator(d[train][order],z[train][order],extrapolate=True)
        loo_lookup.append(float(loo(d[i])))
    loo_lookup=np.array(loo_lookup)
    interior=(z>z.min())&(z<z.max())
    lookup_error=loo_lookup-z
    lookup_summary=dict(method='monotone PCHIP: Z_m as a function of signed D',
        disparity_knots_px_per_step=d[sort_d].tolist(),depth_knots_m=z[sort_d].tolist(),
        coefficients_descending_power=lookup.c.tolist(),
        coefficient_formula='on [x_i,x_(i+1)], t=D-x_i, Z=c[0,i]*t^3+c[1,i]*t^2+c[2,i]*t+c[3,i]',
        extrapolation_allowed=False,interior_holdout_count=int(interior.sum()),
        leave_one_interior_distance_out=metrics(lookup_error[interior]),
        endpoint_extrapolation_diagnostic=metrics(lookup_error[~interior]),
        lodo_predictions_m=loo_lookup.tolist(),
        training_error_is_interpolation_by_definition=True)
    write_csv(run/'calibration_lookup.csv',[dict(D_px_per_step=float(d[i]),laser_m=float(z[i]),point=f'{i+1:02d}') for i in sort_d])
    repeat=np.std(ds,axis=1,ddof=1)
    rows=[]
    for i in range(21):
        rows.append(dict(point=f'{i+1:02d}',laser_m=float(z[i]),D_px_per_step=float(d[i]),
                         repeat_std_px_per_step=float(repeat[i]),cx_px=float(xy[i,4,0]),cy_px=float(xy[i,4,1]),
                         inner_radius_px=float(np.median(det[i,:,4,2])),
                         edge_rms_median_px=float(np.median(det[i,...,4])),
                         in_sample_depth_m=float(trainpred[i]),in_sample_error_m=float(trainpred[i]-z[i]),
                         lodo_depth_m=float(cvpred[i]),lodo_error_m=float(cvpred[i]-z[i]),
                         lookup_lodo_m=float(loo_lookup[i]),lookup_lodo_error_m=float(lookup_error[i]),
                         lookup_lodo_scope='interpolation' if interior[i] else 'endpoint extrapolation diagnostic'))
    write_csv(run/'point_summary.csv',rows)
    vrows=[]
    for view, fits in source['fits'].items():
        for component, fit in fits.items():
            vrows.append(dict(view=view,component=component,**fit))
    write_csv(run/'fit_summary.csv',vrows)
    result=dict(chosen_model='monotone_pchip',best_parametric_baseline=chosen,
                selection_rule='Signed measurements are monotonic; parametric curves have systematic error; use measured-range monotone interpolation. Baseline selected by group-LODO.',
                monotone_lookup=lookup_summary,
                distance_range_m=[float(z.min()),float(z.max())],scalar_definition=source['scalar_disparity_definition'],
                models=models,points=21,frames=105,accepted_circles=int(np.sum(det[...,5])),requested_circles=945,
                edge_coverage_min=float(det[...,3].min()),edge_rms_median_px=float(np.median(det[...,4])),
                edge_rms_max_px=float(det[...,4].max()),repeat_D_std_median_px=float(np.median(repeat)),
                repeat_D_std_max_px=float(repeat.max()),
                validation_scope='21 distance groups from one capture session; each LODO fit excludes all 5 frames at the evaluation distance',
                reference_scope='Recorded laser range in metres; sensor-axis range origin and laser ray geometry not independently surveyed',
                spatial_scope='Single circle target location per distance; centre cross9 offsets +/-1,+/-2 of a 13x13 MLA; no full-field depth qualification',
                calibration_scope='White-derived affine MLA response grid; temporal repeatability is distinct from field residual and optical-axis accuracy')
    (run/'depth_model.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

    order=np.argsort(z);smoothz=np.linspace(z.min(),z.max(),300)
    fig,ax=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    ax[0,0].errorbar(z,d,yerr=repeat,fmt='o',ms=4,capsize=2,label='21 points, median of 5 frames')
    smoothd=np.linspace(d.min(),d.max(),300)
    ax[0,0].plot(lookup(smoothd),smoothd,color='tab:blue',lw=1.5,label='Monotone empirical calibration')
    for name,r in models.items():
        p=[r['A_px_m_per_step'],r['B_m'],r['C_px_per_step']]
        ax[0,0].plot(smoothz,forward(smoothz,p),label=f'{name}: R2={r["disparity_r2"]:.4f}')
    ax[0,0].set(xlabel='Laser range (m)',ylabel='Signed D (view px / angular step)',title='Circle-centre disparity versus laser range')
    ax[0,0].legend(fontsize=8)
    uv=np.array(source['view_offsets_dv_du'])[:,::-1]
    for i,name in enumerate(source['view_names']):
        if i==4:continue
        per=-np.sum(shifts[:,i]*uv[i],axis=1)/np.sum(uv[i]**2)
        ax[0,1].plot(z[order],per[order],'.-',lw=.8,ms=4,label=name)
    ax[0,1].set(xlabel='Laser range (m)',ylabel='Signed D per angular step',title='Eight side views, measured independently')
    ax[0,1].legend(ncol=2,fontsize=8)
    ax[1,0].axhline(0,color='k',lw=.7)
    for name,r in models.items():
        ax[1,0].plot(z[order],(np.array(r['lodo_prediction_m'])-z)[order],'o-',ms=4,lw=.9,
                     label=f'{name}: RMSE={r["leave_one_distance_out"]["rmse_m"]:.3f} m')
    ax[1,0].set(xlabel='Held-out laser range (m)',ylabel='Predicted - laser range (m)',title='Leave one entire distance group out')
    insideorder=np.flatnonzero(interior)[np.argsort(z[interior])]
    ax[1,0].plot(z[insideorder],lookup_error[insideorder],'s-',color='tab:green',lw=1,ms=4,
                 label=f'PCHIP, interior19: RMSE={lookup_summary["leave_one_interior_distance_out"]["rmse_m"]:.3f} m')
    ax[1,0].plot(z[~interior],lookup_error[~interior],'x',color='tab:green',ms=7)
    ax[1,0].legend(fontsize=8)
    ax[1,1].plot(z[order],np.median(det[:,:,4,2],axis=1)[order],'o-',color='tab:green',ms=4)
    ax[1,1].set(xlabel='Laser range (m)',ylabel='Inner-disk radius (view px)',title='Same circle boundary at every distance')
    for a in ax.ravel():a.grid(alpha=.2)
    fig.suptitle('20261019 | 13 x 13 MLA | 537 x 717 view pixels | 105 frames',fontsize=13)
    fig.savefig(run/'disparity_depth_fit.png',dpi=170);plt.close(fig)

    panels=[]
    for i in range(21):
        im=cv2.imread(str(run/'qc'/f'{i+1:02d}_cross9.png'))
        if im is None: raise FileNotFoundError(f'QC image missing: {i+1}')
        panel=cv2.resize(im[250:500,250:500],(210,210))
        cv2.rectangle(panel,(0,0),(210,24),(0,0,0),-1)
        cv2.putText(panel,f'{i+1:02d}  {z[i]:.3f} m',(5,17),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
        panels.append(panel)
    contact=cv2.vconcat([cv2.hconcat(panels[i:i+7]) for i in (0,7,14)])
    cv2.imwrite(str(run/'circle_detection_contact.png'),contact)

    a,b,c=final['A_px_m_per_step'],final['B_m'],final['C_px_per_step']
    lines=['# 20261019：13×13 MLA 圆心视差—激光距离标定','',
           '原始数据：P16Gen2 `D:\\20261019`；完整浮点子视角：P16Gen2 `D:\\20261019_analysis\\validated_inner_disk\\views_cross9`。','',
           '## 白图与子视角','',
           f'- 5 帧 9344×7000 Mono8 白图独立估计本相机阵列；13×13 与另一台 9×9 相机分开。',
           f'- `mla_centers_ideal.npy`：537×717×2，坐标为零起点 `[y,x]`；横/纵周期 {white["pitch_column_px"]:.6f} / {white["pitch_row_px"]:.6f} 原生像素。',
           f'- 全局仿射相位阵列的视场残差 RMS {white["phase_residual_rms_px"]:.3f} px、P95 {white["phase_residual_p95_px"]:.3f} px。五帧全局拟合重复性 P95 最大 {max(x["delta_norm_p95_px"] for x in white["white_center_repeatability_px"]):.6f} px；两者不代表同一精度。',
           '- 提取中心十字 9 视角：dv,du = (-2,0),(-1,0),(0,-2),(0,-1),(0,0),(0,1),(0,2),(1,0),(2,0)。13×13 表示微透镜采样周期，本次深度拟合使用这 9 个视角。',
           '- 每个原始帧保存一个 float32 `[9,537,717]` NPY，单位 DN；双线性原生方向采样，无旧相机中心、模型、深度驱动的几何修正或历史距离偏置。','',
           '## 圆心测量','',
           f'- 21 点×5 帧×9 视角 = {result["accepted_circles"]}/945 个合格测量；最小圆周覆盖率 {result["edge_coverage_min"]:.1%}。',
           '- 统一测量内灰盘与黑环之间的亮到暗边。Hough 只作初值；各视角在原始浮点灰度上独立进行亚像素径向边缘定位及稳健圆拟合。检测阶段不使用激光距离。',
           f'- 圆边拟合残差中位 {result["edge_rms_median_px"]:.4f} px、最大 {result["edge_rms_max_px"]:.4f} px。每点视差重复标准差中位 {result["repeat_D_std_median_px"]:.6f} px/step、最大 {result["repeat_D_std_max_px"]:.6f}。',
           '- 位移 `dx,dy = side_circle_xy - center_circle_xy`；汇总带符号视差 `D = -Σ(du·dx + dv·dy)/Σ(du²+dv²)`，分母为 20。禁止取模长再直接套用逆深度直线。','',
           '## 深度变换','',
           '实际使用 `calibration_lookup.csv` / `depth_model.json` 的保单调 PCHIP：输入带符号 D，输出激光记录距离（m）。21 点取各自 5 帧中位视差作为节点，仅在实测范围内使用，禁止外推。节点处零残差是插值的定义，不作为精度指标。',
           f'19 个内部距离点分别整组留出后，查表插值 MAE {lookup_summary["leave_one_interior_distance_out"]["mae_m"]:.4f} m、RMSE {lookup_summary["leave_one_interior_distance_out"]["rmse_m"]:.4f} m、最大误差 {lookup_summary["leave_one_interior_distance_out"]["max_abs_m"]:.4f} m。',
           f'两个端点留出时属于外推，单列诊断误差 {lookup_error[~interior].tolist()} m，不计入上述内部插值指标。',
           f'简单参数模型对照：`{chosen}`。每个距离点以 5 帧视差中位数拟合，21 点等权。',
           f'`D = {a:.10g} / (Z_m + ({b:.10g})) + ({c:.10g})`',
           f'`Z_m = {a:.10g} / (D - ({c:.10g})) - ({b:.10g})`','',
           '| 模型 | 视差 R² | 拟合深度 RMSE / m | 留一距离 MAE / m | 留一距离 RMSE / m | 最大误差 / m |',
           '|---|---:|---:|---:|---:|---:|']
    for name,r in models.items():
        m=r['leave_one_distance_out'];lines.append(f'| {name} | {r["disparity_r2"]:.6f} | {r["in_sample_depth"]["rmse_m"]:.4f} | {m["mae_m"]:.4f} | {m["rmse_m"]:.4f} | {m["max_abs_m"]:.4f} |')
    lines+=['','每次留出某个距离点的全部 5 帧，剩余 20 个点重新拟合。以上是同一采集会话内的交叉验证，不是独立验收精度。支持范围为 15.817–27.849 m；该单靶标序列不代表全视场标定。激光记录距离与相机光轴 Z 的原点/方向关系尚未另行测量。','',
            '## 文件','',
            '- `depth_model.json`：两个模型、最终参数、逐点拟合/留点预测及指标。',
            '- `calibration_lookup.csv`：保单调插值节点；JSON 同时保存逐段三次多项式系数。',
            '- `point_summary.csv`：21 点视差、重复性、半径、距离与误差。',
            '- `circle_detections.csv/.npy`：945 个圆心、圆周覆盖率、残差与有效标志。',
            '- `disparity_depth_fit.png`、`circle_detection_contact.png`、`qc/`：曲线和圆边可视化。',
            '- `source_manifest.json`：21 点激光记录与 105 个 RAW/BMP 的逐帧对应。',
            '- `verification.json`：合成平移、采样坐标、双线性采样和全量有效性检查。','',
            '复现：在 P16Gen2 的 LFDisp1122 环境运行 analyze_20261019_circle_disparity.py 的 scene 阶段，再在本地 soap 环境运行 summarize_20261019_circle_disparity.py --run <本目录>。原始源目录保持只读。']
    (run/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (run/'source_manifest.json').write_text(json.dumps(dict(distances_m=source['distances_m'],frames=source['source_frames']),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['models','monotone_lookup']},ensure_ascii=False,indent=2))
    print('PCHIP interior holdout:',lookup_summary['leave_one_interior_distance_out'])
    print(json.dumps({k:{q:v for q,v in val.items() if not q.endswith('_m') or q in ['B_m']} for k,val in models.items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    summarize(parser.parse_args().run)
