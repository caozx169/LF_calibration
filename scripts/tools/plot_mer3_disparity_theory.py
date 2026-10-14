"""Plot measured inner-cross disparities against the nominal plenoptic model.

Uses saved observations without re-decoding or changing calibration. A free
constant aligns theory at a reference depth; theoretical slopes remain fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--nominal-geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.validation / "geometry_validation.json").read_text(encoding="utf-8"))
    stability = json.loads((args.validation / "inner_cross_stability.json").read_text(encoding="utf-8"))
    nominal = json.loads(args.nominal_geometry.read_text(encoding="utf-8"))
    specs = nominal['user_specs']
    pixel_mm = specs['pixel_um'] / 1000
    microlens_f_mm = specs['mla_f_um'] / 1000
    spatial_pitch_mm = nominal['theory']['measured_lattice_pitch_sensor_px'] * pixel_mm
    spatial_f_nominal_px = specs['main_f_mm'] / spatial_pitch_mm
    pupil_step_mm = specs['main_f_mm'] * pixel_mm / microlens_f_mm
    nominal_pm3 = spatial_f_nominal_px * (6 * pupil_step_mm) / 1000
    if not np.isclose(nominal_pm3, nominal['theory']['end_inverse_depth_coefficient_px_m'], rtol=1e-10):
        raise ValueError("Independent unit calculation disagrees with the nominal geometry record")
    q_span = 1/.65 - 1/1.35
    rows = []
    for name, case in data['cases'].items():
        for radius in [1, 2, 3]:
            theoretical_nominal = spatial_f_nominal_px * (2 * radius * pupil_step_mm) / 1000
            theoretical_fitted = case['camera_matrix'][0][0] * (2 * radius * pupil_step_mm) / 1000
            for axis, component in [('horizontal', 0), ('vertical', 1)]:
                fit = case['depth_fits'][f'{axis}_pm{radius}']
                values = np.array(fit['frame_median_delta_xy_px'], float)[:, component]
                measured = float(fit['inverse_depth_slope_xy_px_m'][component])
                paired = np.array(fit['paired_frame_indices']) - 1
                observer = next(row for row in stability['rows'] if row['case'] == name and row['radius'] == radius and row['axis'] == axis)
                rows.append({
                    'case': name, 'radius': radius, 'axis': axis, 'paired_frame_indices': (paired + 1).tolist(),
                    'measured_slope_px_m': measured,
                    'theoretical_abs_slope_nominal_px_m': float(theoretical_nominal),
                    'theoretical_abs_slope_fitted_spatial_scale_px_m': float(theoretical_fitted),
                    'measured_fraction_of_fitted_scale_theory': abs(measured) / theoretical_fitted,
                    'measured_frame_median_range_px': [float(np.nanmin(values)), float(np.nanmax(values))],
                    'measured_fitted_change_065_to_135m_px': abs(measured) * q_span,
                    'theoretical_nominal_change_065_to_135m_px': float(theoretical_nominal * q_span),
                    'theoretical_fitted_scale_change_065_to_135m_px': float(theoretical_fitted * q_span),
                    'frame_median_depth_law_r_squared': observer['frame_median_depth_law_r_squared'],
                })
    history = nominal['observed_horizontal_inverse_depth_fits']
    result = {
        'status': 'INNER_CROSS_CORRELATED_BUT_AMPLITUDE_BELOW_NOMINAL_MODEL',
        'source_validation': str(args.validation.resolve()),
        'source_nominal_geometry': str(args.nominal_geometry.resolve()),
        'unit': 'Decoded subview pixels, approximately 7 native sensor pixels per spatial sample; both theory and observations use the same spatial unit.',
        'assumptions': ['Standard plenoptic 1.0 with effective MLA-sensor distance equal to the nominal 27um focal length.',
                        'Independent pupil sampling at the native angular pixel spacing, paraxial main-lens/pupil model.',
                        'Actual exit pupil and angular mixing were not measured; this is a conditional nominal design comparison.'],
        'nominal_pupil_step_mm': float(pupil_step_mm), 'nominal_spatial_focal_px': float(spatial_f_nominal_px),
        'curve_alignment': 'Theory and empirical fit share their value at Z=1m; only the constant is aligned, not the slope. Alignment does not measure the physical focus plane.',
        'rows': rows,
        'earlier_rgb_pm3_history': {name: {'slope_px_m': row['dx_inverse_depth_slope_px_m'],
                                                'correlation': row['correlation'], 'correlation_squared': row['correlation']**2}
                                    for name, row in history.items()},
        'interpretation': 'A high correlation does not imply the expected parallax magnitude. Earlier very small shifts already had a trend; describing them as having no trend was inaccurate.',
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'inner_cross_theory_comparison.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'pdf.fonttype': 42})
    case_name = 'old_white_phase'  # Existing decoding baseline; chosen before this comparison.
    case = data['cases'][case_name]
    distance = np.linspace(.65, 1.35, 350)
    colors = {'horizontal': '#2563eb', 'vertical': '#e87924'}
    labels = {'horizontal': '水平', 'vertical': '纵向'}
    figure, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), constrained_layout=True)
    for column, radius in enumerate([1, 2]):
        for axis, component in [('horizontal', 0), ('vertical', 1)]:
            row = next(row for row in rows if row['case'] == case_name and row['radius'] == radius and row['axis'] == axis)
            fit = case['depth_fits'][f'{axis}_pm{radius}']
            z = np.array(case['board_center_z_m'])
            values = np.array(fit['frame_median_delta_xy_px'], float)[:, component]
            paired = np.array(fit['paired_frame_indices']) - 1
            z, values = z[paired], values[paired]
            intercept, slope = fit['intercept_xy_px'][component], fit['inverse_depth_slope_xy_px_m'][component]
            measured_curve = intercept + slope/distance
            anchor = intercept + slope  # Empirical value at 1m; not an inferred physical focus.
            sign = np.sign(slope)
            theoretical_nominal = anchor + sign * row['theoretical_abs_slope_nominal_px_m'] * (1/distance-1)
            theoretical_fitted = anchor + sign * row['theoretical_abs_slope_fitted_spatial_scale_px_m'] * (1/distance-1)
            for band in [0, 1]:
                ax = axes[band, column]
                ax.scatter(z, values, color=colors[axis], s=24, alpha=.9,
                           marker='o' if axis == 'horizontal' else 's', label=f"{labels[axis]}实测，R²={row['frame_median_depth_law_r_squared']:.2f}")
                ax.plot(distance, measured_curve, color=colors[axis], lw=1.8,
                        label=f"{labels[axis]}拟合，|b|={abs(slope):.2f} px·m")
                if band == 0:
                    ax.plot(distance, theoretical_fitted, '--', color=colors[axis], lw=1.5,
                            label=f"{labels[axis]}名义理论，|b|={row['theoretical_abs_slope_fitted_spatial_scale_px_m']:.2f}")
                    ax.fill_between(distance, theoretical_nominal, theoretical_fitted, color=colors[axis], alpha=.12)
        for band in [0, 1]:
            ax = axes[band, column]
            ax.axhline(0, color='gray', lw=.7)
            ax.set(xlabel='PnP棋盘中心距离 Z / m', ylabel='两端视角位移 / 子视图px', xlim=(.63, 1.37))
            ax.set_title(f"cross {2*radius+1}×{2*radius+1} 的 ±{radius}端点：" + ('理论与实测，同一纵轴' if band == 0 else '仅放大实测范围'))
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, loc='lower right')
    figure.suptitle('中心视角有距离趋势，但幅度明显低于名义理论\n旧中心解码基线；d=a+b/Z，理论只对齐常数项，b未拟合', fontsize=14)
    figure.savefig(args.output / 'inner_cross_theory_vs_measured.png', dpi=145)
    figure.savefig(args.output / 'inner_cross_theory_vs_measured.pdf')
    plt.close(figure)
    compact, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    for ax, radius in zip(axes, [1, 2]):
        for axis, component in [('horizontal', 0), ('vertical', 1)]:
            fit = case['depth_fits'][f'{axis}_pm{radius}']
            paired = np.array(fit['paired_frame_indices'])-1
            z = np.array(case['board_center_z_m'])[paired]
            values = np.array(fit['frame_median_delta_xy_px'], float)[paired, component]
            curve = fit['intercept_xy_px'][component] + fit['inverse_depth_slope_xy_px_m'][component]/distance
            ax.scatter(z, values, color=colors[axis], s=24, label=f'{labels[axis]}实测')
            ax.plot(distance, curve, color=colors[axis], label=f'{labels[axis]} a+b/Z拟合')
        ax.set(xlabel='PnP距离 Z / m', ylabel='两端视角位移 / 子视图px', title=f'cross {2*radius+1}×{2*radius+1}：±{radius}')
        ax.axhline(0, color='gray', lw=.7)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    compact.suptitle('实测位移曲线：中心十字范围，旧中心解码基线', fontsize=13)
    compact.savefig(args.output / 'inner_cross_measured_curves.png', dpi=150)
    plt.close(compact)
    print(json.dumps({'output': str(args.output.resolve()), 'rows': rows[:4], 'earlier_rgb_pm3_history': result['earlier_rgb_pm3_history']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
