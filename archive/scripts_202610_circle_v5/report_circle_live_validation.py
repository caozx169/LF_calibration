"""Summarize a new capture against frozen model and circle calibrations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--calibration-root', type=Path, required=True)
    args = parser.parse_args()
    out, root = args.capture, args.calibration_root
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    capture = read(out/'capture.json')
    prep = read(out/'preprocessing.json')
    reference = capture['reference_distance_m']
    values = {name: read(out/file) for name,file in [
        ('adapted_mean4','measurement_mean4.json'),('circle','measurement_circle.json'),
        ('original_v5','measurement_original_v5.json'),('circle_100ms','measurement_circle_100ms.json')]}
    for row in values.values():
        row['error_m'] = row['depth_m']-reference
        row['within_0p2m'] = abs(row['error_m']) <= .2
    model_cal = read(root/'explore_21pt/final_all21_spatial/calibration_21pt_phase4.json')
    circle_cal = read(root/'validated_inner_disk/depth_model.json')['monotone_lookup']
    circle_d = np.array(circle_cal['disparity_knots_px_per_step'])
    circle_z = np.array(circle_cal['depth_knots_m'])
    lookup = PchipInterpolator(circle_d,circle_z,extrapolate=False)
    expected_circle = brentq(lambda d: lookup(d)-reference,float(min(circle_d)),float(max(circle_d)))
    expected_model = model_cal['A']/reference+model_cal['C']
    summary = dict(reference_m=reference,reference_source='User-confirmed laser reading on target',
        capture=capture,preprocessing=prep,results=values,
        expected_disparity_at_reference=dict(adapted_mean4=expected_model,circle=float(expected_circle)),
        disparity_residual_px=dict(adapted_mean4=values['adapted_mean4']['disparity']-expected_model,
                                  circle=values['circle']['disparity']-expected_circle),
        exposure_circle_depth_difference_m=abs(values['circle']['depth_m']-values['circle_100ms']['depth_m']),
        user_setup_context='Moved from room to corridor; camera/lens and laser meter placed separately on a table; user reports no intentional focus/zoom adjustment.',
        status='Existing calibration fails this new capture at the provided reference; cause not identified.',
        interpretation='Model and circle agree on the range error. This is evidence of a shared calibration/reference/setup mismatch, not proof of a specific vibration mechanism.',
        network=dict(successful_path='SSH via campus Ubuntu to <redacted-host-ip>; host key matched',
            tailscale='Control endpoint IPv4 HTTP 200; service restart and bounded up retry did not reach Running'),
        capture_selection='1.5 ms initial capture was too dark; 100 ms capture used for exposure diagnosis; 40 ms primary frame selected from target brightness before depth inference.',
        calibration_updated=False,checkpoint_updated=False)
    assert (out/'frame.raw').stat().st_size == 7000*9344
    assert abs(values['adapted_mean4']['depth_m']-model_cal['A']/(values['adapted_mean4']['disparity']-model_cal['C'])) < 1e-10
    assert abs(values['circle']['depth_m']-lookup(values['circle']['disparity'])) < 1e-10
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')

    phases = read(root/'explore_21pt/phase_averaging.json')
    final = next(r for r in phases['runs'] if r['group']=='final')['predictions']
    z = np.array([next(r['Z_m'] for r in final if r['point']==p) for p in range(1,22)])
    d = np.array([np.median([r['mean4'] for r in final if r['point']==p]) for p in range(1,22)])
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    zz = np.linspace(18.8,21.4,400)
    axes[0].plot(zz,model_cal['A']/zz+model_cal['C'],color='#1764ab',label='Existing calibration')
    axes[0].scatter(z,d,color='#777777',s=30,label='Previous 21-point data')
    dd = np.linspace(min(circle_d),max(circle_d),1600)
    axes[1].plot(lookup(dd),dd,color='#1764ab',label='Existing circle lookup')
    axes[1].scatter(circle_z,circle_d,color='#777777',s=30,label='Previous 21-point data')
    for ax,key,title in zip(axes,['adapted_mean4','circle'],['Fine-tuned V5 + mean4','Circle centers: independent observer']):
        row = values[key]
        ax.scatter([reference],[row['disparity']],color='#c33f35',marker='X',s=90,label='New 40 ms capture',zorder=5)
        ax.plot([row['depth_m'],reference],[row['disparity']]*2,color='#c33f35',ls='--',lw=1)
        ax.scatter([row['depth_m']],[row['disparity']],facecolor='white',edgecolor='#c33f35',s=42,zorder=5)
        ax.annotate(f"Estimated {row['depth_m']:.3f} m\nReference {reference:.3f} m",(reference,row['disparity']),
                    xytext=(8,10),textcoords='offset points',fontsize=9,color='#a7322a')
        ax.set(title=title,xlabel='Laser distance (m)',ylabel='Disparity (px / angular step)',xlim=(18.8,21.4),ylim=(.085,.155))
        ax.grid(alpha=.18);ax.legend(fontsize=8,loc='lower left')
    fig.savefig(out/'new_capture_vs_calibration.png',dpi=180)
    fig.savefig(out/'new_capture_vs_calibration.pdf')
    plt.close(fig)
    model, circle = values['adapted_mean4'],values['circle']
    text = f'''# 20.114 m 新实拍验证

当前固定的 21 点标定未通过这张新实拍的 0.2 m 要求。微调模型测得 **{model['depth_m']:.3f} m**，偏差 **{model['error_m']:+.3f} m**；圆心法测得 **{circle['depth_m']:.3f} m**，两者高度一致。

用户确认当前激光仍照在圆靶面、读数为 20.114 m。装置从室内搬至楼道，镜头和激光测距仪分别放在桌面，未主动调节对焦或变焦环。搬动造成光学状态变化、参考点相对位置改变等可能性尚未区分，不能直接归因于振动。

| 方法 | 测距 / m | 相对激光误差 / m |
|---|---:|---:|
| 微调 V5 + mean4（主结果） | {model['depth_m']:.3f} | {model['error_m']:+.3f} |
| 原始 V5（原配套曲线） | {values['original_v5']['depth_m']:.3f} | {values['original_v5']['error_m']:+.3f} |
| 圆心视差 + 固定 21 点 PCHIP | {circle['depth_m']:.3f} | {circle['error_m']:+.3f} |
| 圆心法，100 ms 曝光诊断帧 | {values['circle_100ms']['depth_m']:.3f} | {values['circle_100ms']['error_m']:+.3f} |

40 ms 和 100 ms 的圆心测距相差 {summary['exposure_circle_depth_difference_m']*100:.2f} cm；该差异不足以解释约 89 cm 的共同偏差。尚不能据此排除全部光照影响，也未识别具体机械原因。

## 采集与处理

- 主帧时间（UTC）：{capture['captured_at_utc']}。
- 相机：{capture['settings']['DeviceModelName']}，9344×7000 Mono8，曝光 40 ms，增益 0 dB。
- 共保存三帧：1.5 ms 欠曝帧、100 ms 曝光诊断帧、40 ms 主帧。曝光选择只参考图像亮度，在推理深度之前完成。
- 主帧 9 个子视角圆边缘覆盖率均为 100%；中心视角边缘拟合 RMS 为 {prep['circle_edge_rms_px']:.4f} px。
- 继续使用原 13×13 白图标定、cross9 间隔 1、white320 归一化和原生 512×512 裁剪。目标区域为内圆半径的 0.6 倍。
- 未使用新激光值修改模型、拟合参数或选取推理模式。mean4 是此前确定的主方案。
- 采集结束已关闭相机，曝光恢复为原设置 1.5 ms。

本次通过校内 Ubuntu 的 SSH 通道完成采集。Tailscale 的 IPv4 控制接口已可访问，但重启和限时连接重试后仍未进入 Running。

## 证据

[原始帧](frame.raw) · [采集参数](capture.json) · [预处理](preprocessing.json) · [汇总数据](summary.json)

![圆靶定位与测量区域](target_detection.png)

![新实拍与原标定关系](new_capture_vs_calibration.png)

当前应先固定镜头、相机和测距仪的相对位置并明确测距基准，再核查白图及不同距离的对应关系；单个新点不能区分整体偏移、斜率变化或测距参考变化。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['disparity_residual_px','exposure_circle_depth_difference_m','status']},indent=2))


if __name__ == '__main__':
    main()
