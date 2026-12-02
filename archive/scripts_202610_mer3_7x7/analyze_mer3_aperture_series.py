"""MER3 7x7, 2026-11-16 aperture series (ring at F1.4 / F2 / F2.8, one exposure).

Only the glue that the existing pipeline lacks. Run in this order from the repo root:

  1. this script, stage grid      centre lattice per aperture (calibrate_mer3_centers_ideal.ideal_from_white),
                                  compared with the 11/10 lattice (compare_mer3_white_centers.compare_grid)
  2. measure_mer3_fnumber_blur_growth --sets o12,n10,a14,a20,a28 --out <out>/fnumber
     measure_mer3_fnumber_percell     same arguments (adds the clipping split)
  3. analyze_mer3_angular_mixing --cases a14,a20,a28 --out <out>/angular --stage all --gap-bounds 10 40
  4. this script, stage white     white view brightness per aperture through the canonical float-centre remap
                                  (decode_mer3_subaperture.extract_gray_views, the observer of the 11/10 widths),
                                  inspect_mer3_foam_groups.measure_zone, green flux ratios
  6. this script, stage figures   aperture_series.png
  5. this script, stage summary   k-F table, white width against pupil diameter, gap ray model
                                  (mer3_mixing_model.ray_white) fitted to the three apertures together
"""
from __future__ import annotations

import _winapi
import argparse
import hashlib
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import mer3_mixing_model as mm
from analyze_mer3_angular_mixing import CASES, OFFS, PARITY, H_VIEW, W_VIEW, PIX_UM, F_MM, frames, read_raw, white_views
from scripts.tools.calibrate_mer3_centers_ideal import ideal_from_white
from compare_mer3_white_centers import compare_grid
from scripts.tools.decode_mer3_subaperture import extract_gray_views
from inspect_mer3_aperture_sweep import half_width
from inspect_mer3_foam_groups import measure_zone

KEYS = {'a14': 'F1.4', 'a20': 'F2', 'a28': 'F2.8'}
RING = {'a14': 1.4, 'a20': 2.0, 'a28': 2.8}
REF_GRID = Path('runs/mer3_7x7_20261110/calibration/mla_centers_ideal.npy')
GREEN = (PARITY == 1) | (PARITY == 2)
THIRD = (slice(H_VIEW // 3, 2 * H_VIEW // 3), slice(W_VIEW // 3, 2 * W_VIEW // 3))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding='utf-8')


def stack(key, kind):
    pat = CASES[key]['white'] if kind == 'white' else CASES[key]['white'].replace('/white/', f'/{kind}/')
    return np.mean([read_raw(f).astype(np.float64) for f in frames(pat)], axis=0)


def stage_grid(out):
    ref = np.load(REF_GRID)
    rep, grids = {}, {}
    for key, ring in KEYS.items():
        fit = ideal_from_white(stack(key, 'white').astype(np.float32))
        g = grids[key] = fit['ideal']
        np.save(out / f'centers_ideal_{ring}.npy', g)
        par = fit['parameters']
        rep[key] = {'valid_fraction': float(fit['valid'].mean()),
                    'pitch_x_y_px': [float(par['x_beta'][1]), float(par['y_beta'][2])],
                    'local_minus_ideal_rms_px': float(np.sqrt(np.nanmean(np.sum((fit['filtered'] - g) ** 2, -1)))),
                    'vs_20261110_ideal': compare_grid(g, ref)}
    for key in ['a14', 'a20']:
        rep[key]['vs_ring_F2.8'] = compare_grid(grids[key], grids['a28'])
    # One lattice for the whole session: the F2.8 white has the most compact cores.
    np.save(out / 'centers_ideal.npy', grids['a28'])
    rep['frozen'] = 'centers_ideal.npy = ring F2.8 lattice, float32 [638,639,(y,x)], already cropped'
    # Inputs in the layout analyze_mer3_current_checkerboards expects (float/remap observer of 11/10):
    # <out>/remap_<ring>/{source_raw -> junction, source_inventory.json} and <out>/assets_<ring>/.
    for key, ring in KEYS.items():
        assets, root = out / f'assets_{ring}', out / f'remap_{ring}'
        assets.mkdir(exist_ok=True)
        root.mkdir(exist_ok=True)
        np.save(assets / 'mla_centers_ideal.npy', grids['a28'])
        w = stack(key, 'white')
        dump(assets / 'calibration.json', {
            'centers_file': 'mla_centers_ideal.npy', 'centers_sha256': hashlib.sha256((assets / 'mla_centers_ideal.npy').read_bytes()).hexdigest(),
            'shape_rows_cols_yx': list(grids['a28'].shape), 'white_cfa_parity_mean_R_G1_G2_B_dn': [float(w[PARITY == q].mean()) for q in range(4)],
            'note': f'2026-11-16 ring {ring}: session lattice from the ring F2.8 white, CFA means from this ring white'})
        src = Path(CASES[key]['boards']).parent
        if not (root / 'source_raw').exists():
            _winapi.CreateJunction(str(src.resolve()), str((root / 'source_raw').resolve()))
        dump(root / 'source_inventory.json', {'source_host': 'P16Gen2', 'source_directory': f'D:/20261116/{ring}/checker',
             'files': [{'name': f.name, 'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
                       for f in frames(CASES[key]['boards'])]})
    dump(out / 'grid.json', rep)
    for key in KEYS:
        r = rep[key]
        print(key, 'valid %.4f pitch %.5f/%.5f | vs 11/10 centre dxy %s p95 %.3f max %.3f' % (
            r['valid_fraction'], *r['pitch_x_y_px'], np.round(r['vs_20261110_ideal']['center_delta_xy_sensor_px'], 3),
            *np.array(r['vs_20261110_ideal']['difference']['norm_p50_p95_p99_max_sensor_px'])[[1, 3]]),
              ('| vs F2.8 p95 %.3f max %.3f' % tuple(np.array(r['vs_ring_F2.8']['difference']['norm_p50_p95_p99_max_sensor_px'])[[1, 3]])
               if 'vs_ring_F2.8' in r else ''))


def stage_white(out):
    cen = np.load(out / 'centers_ideal.npy')
    g = np.rint(cen).astype(np.int32)
    rep = {}
    for key, ring in KEYS.items():
        w, dk = stack(key, 'white'), stack(key, 'dark')
        r = {'ring': ring, 'frames': len(frames(CASES[key]['white'])), 'white_max_dn': float(w.max()),
             'dark_mean_dn': float(dk.mean()), 'dark_nonzero_fraction': float((dk > 0).mean()),
             'white_zero_fraction': float((w == 0).mean())}
        # Float centres + bilinear remap: independent of the lattice's sub-pixel phase. The integer observer
        # (white_views) is not used for shape here: over the central third the rounding residual of this
        # lattice is a fixed ~(-0.25, +0.20) px, which skews its 7x7 profile.
        pm = [float(w[PARITY == q].mean()) for q in range(4)]
        gray, _ = extract_gray_views(w, cen, np.array(OFFS, np.int16), pm)
        r['integer_third_W_view_norm'] = white_views(w, g[THIRD])[0].tolist()
        for name, gg, sl in [('all', g, (slice(None), slice(None))), ('third', g[THIRD], THIRD)]:
            W = gray[(slice(None),) + sl].mean((1, 2)).reshape(7, 7)
            W, Wc = W / W.mean(), W / W[3, 3]
            # green-only DN per view: the flux measure (no CFA balance, no dark: dark is clipped at 0)
            sy = gg[..., 0, None, None] + np.mgrid[-3:4, -3:4][0]
            sx = gg[..., 1, None, None] + np.mgrid[-3:4, -3:4][1]
            v, isg = w[sy, sx], GREEN[sy, sx]
            Gdn = (v * isg).sum((0, 1)) / isg.sum((0, 1))
            r[name] = {'W_view_norm': W.tolist(), 'W_centre_norm': Wc.tolist(),
                       'fwhm_u_px': half_width(Wc[3], .5), 'fwhm_v_px': half_width(Wc[:, 3], .5),
                       # plain brightness ratios (zeroth moment); none is a share of the light (errata ER-01)
                       'corner_over_centre': float(np.mean([Wc[0, 0], Wc[0, 6], Wc[6, 0], Wc[6, 6]])),
                       'edge_mid_over_centre': float(np.mean([Wc[3, 0], Wc[3, 6], Wc[0, 3], Wc[6, 3]])),
                       'min_over_centre': float(Wc.min()),
                       'min_at_dv_du': [int(k) - 3 for k in np.unravel_index(Wc.argmin(), Wc.shape)],
                       'green_dn_per_view': Gdn.tolist(), 'green_dn_sum49': float(Gdn.sum()),
                       'green_dn_centre': float(Gdn[3, 3]), 'cfa_means': pm}
        r['zones'] = {f'{fy}_{fx}': {k: v for k, v in measure_zone(w, cen, fy, fx).items()
                                     if k.startswith(('periodic', 'modulation', 'peak_dn', 'minimum_dn', 'half_modulation_core',
                                                      'horizontal_valley', 'vertical_valley', 'original_template'))}
                      for fy in (.15, .5, .85) for fx in (.15, .5, .85)}
        rep[key] = r
        t, z = r['third'], r['zones']['0.5_0.5']
        print(f"{ring}: centre-third W row {np.round(np.array(t['W_centre_norm'])[3], 3)} col {np.round(np.array(t['W_centre_norm'])[:, 3], 3)}")
        print(f"   FWHM u/v {t['fwhm_u_px']:.2f}/{t['fwhm_v_px']:.2f} px | corner/centre {t['corner_over_centre']:.3f} edge-mid/centre {t['edge_mid_over_centre']:.3f} min/centre {t['min_over_centre']:.3f}"
              f" | centre zone half-modulation {z['periodic_half_modulation_width_x_px']:.2f}x{z['periodic_half_modulation_width_y_px']:.2f} px,"
              f" valley/peak {z['horizontal_valley_over_peak']:.3f} | green sum49 {t['green_dn_sum49']:.1f} DN centre {t['green_dn_centre']:.1f} DN")
    for a, b in [('a14', 'a20'), ('a20', 'a28'), ('a14', 'a28')]:
        rep[f'flux_ratio_{a}_{b}'] = {n: rep[a][n]['green_dn_sum49'] / rep[b][n]['green_dn_sum49'] for n in ('all', 'third')}
        print(f"flux {KEYS[a]}/{KEYS[b]}: third {rep[f'flux_ratio_{a}_{b}']['third']:.3f} all {rep[f'flux_ratio_{a}_{b}']['all']:.3f}"
              f"  (ring areas {(RING[b] / RING[a]) ** 2:.3f})")
    dump(out / 'white.json', rep)


def stage_summary(out):
    fn = json.loads((out / 'fnumber/fnumber.json').read_text(encoding='utf-8'))
    pc = json.loads((out / 'fnumber/percell_fits.json').read_text(encoding='utf-8'))
    wh = json.loads((out / 'white.json').read_text(encoding='utf-8'))
    a = fn['synthetic']['rise_per_diameter']
    rep = {'synthetic_rise_per_diameter': a, 'sets': {}}
    print('set   ring  fx      k whole        k cells        k clip<2%      D mm   F_abs  F_rel(fx)  flux-F')
    flux28 = wh['a28']['third']['green_dn_sum49']
    for key, s in fn['sets'].items():
        kw, p = s['vfit']['full49'], pc[key]
        clean = p['by_clip'].get('clip<2%')
        best = clean if clean else p['robust']
        D = best['k_px_m'] / a / p['fx'] * 1000
        r = {'label': s['label'], 'fx_px': s['fx_px'], 'k_whole': kw['k_px_m'], 'k_whole_se': kw['k_se'],
             'k_cells': p['robust']['k_px_m'], 'k_cells_se': p['robust']['k_se'], 'by_clip': p['by_clip'],
             'k_used': best['k_px_m'], 'k_used_from': 'cells clip<2%' if clean else 'cells all',
             'D_mm': D, 'F_abs': F_MM / D, 'F_rel_fx': s['F_relative_to_o12_fx_normalised'],
             'board_clip_median': float(np.median(list(p['board_clip_fraction'].values())))}
        if key in wh:  # F from white flux, anchored at ring F2.8
            r['F_from_flux_anchor_F2.8'] = 2.8 * np.sqrt(flux28 / wh[key]['third']['green_dn_sum49'])
        rep['sets'][key] = r
        print('%-5s %-5s %.1f  %.2f±%.2f   %.2f±%.2f   %-13s  %.2f  %.2f   %.2f       %s' % (
            key, RING.get(key, ''), r['fx_px'], r['k_whole'], r['k_whole_se'], r['k_cells'], r['k_cells_se'],
            ('%.2f±%.2f' % (clean['k_px_m'], clean['k_se'])) if clean else '-', D, r['F_abs'], r['F_rel_fx'],
            ('%.2f' % r['F_from_flux_anchor_F2.8']) if key in wh else '-'))
    keys = [k for k in KEYS if k in rep['sets']]
    # White width against pupil: FWHM^2 = w0^2 + (b / (N ps))^2, N from blur growth.
    for axis in ['fwhm_u_px', 'fwhm_v_px']:
        for src in ['F_abs', 'ring']:
            N = np.array([rep['sets'][k]['F_abs'] if src == 'F_abs' else RING[k] for k in keys])
            y = np.array([wh[k]['third'][axis] for k in keys]) ** 2
            A = np.c_[np.ones(len(N)), 1 / N ** 2]
            c = np.linalg.lstsq(A, y, rcond=None)[0]
            b = float(np.sqrt(max(c[1], 0)) * PIX_UM)
            rep[f'width_fit_{axis}_{src}'] = {'b_um': b, 'w0_px': float(np.sqrt(max(c[0], 0))), 'N': N.tolist(), 'fwhm_px': np.sqrt(y).tolist()}
            print(f'width^2 vs 1/N^2 ({axis}, N={src}): b={b:.1f} um, w0={np.sqrt(max(c[0], 0)):.2f} px')
    # Gap ray model, one b for the three apertures; scale and a nuisance offset free per aperture.
    for src in ['F_abs', 'ring']:
        for band, power in [(0., 1.), (3., .45), (3., 0.)]:
            rows = []
            for b in np.arange(10, 30.1, 1.0):
                rms, offs, X1 = [], [], []
                for k in keys:
                    N = rep['sets'][k]['F_abs'] if src == 'F_abs' else RING[k]
                    H, X = mm.ray_white(b, N, band, power)
                    e, off = mm.fit_offset(H, np.array(wh[k]['third']['W_centre_norm']))
                    rms.append(e); offs.append(off); X1.append(float(-X[3, 4]))
                rows.append({'b_um': float(b), 'rms': rms, 'rms_joint': float(np.sqrt(np.mean(np.square(rms)))),
                             'offset': offs, 'x_plus1_mm': X1})
            best = min(rows, key=lambda r: r['rms_joint'])
            atf = min(rows, key=lambda r: abs(r['b_um'] - 27))
            rep[f'ray_scan_N={src}_band{band:g}_power{power:g}'] = rows
            print(f"ray model N={src} band {band:g}um power {power:g}: best b={best['b_um']:.0f} um joint rms {best['rms_joint']:.3f} "
                  f"per-aperture {np.round(best['rms'], 3)} offset {np.round(best['offset'], 2)} x(+1) {np.round(best['x_plus1_mm'], 2)} mm"
                  f" | b=27: joint {atf['rms_joint']:.3f} {np.round(atf['rms'], 3)}")
            print('    joint rms by b:', ' '.join(f"{r['b_um']:.0f}:{r['rms_joint']:.3f}" for r in rows[::2]))
    # Float/remap observer baselines (analyze_mer3_current_checkerboards), with the 11/10 batch alongside.
    rep['remap_baseline_mm_per_step'] = {}
    for name, root in [('n10', Path('runs/mer3_7x7_20261110/checkerboards'))] + [(k, out / f'remap_{KEYS[k]}') for k in keys]:
        f = root / 'analysis/disparity_analysis.json'
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding='utf-8'))
        m = d['models']['restricted_fitted']
        rep['remap_baseline_mm_per_step'][name] = r = {
            'frames': len(d['complete_center_frames']), 'grids': [d['total_complete_grids'], d['total_requested_grids']],
            'f_px': m['camera_matrix'][0][0], 'central_rms_px': m['central_reprojection_rms_px'], 'z_range_m': m['z_range_m'],
            **{k: {'per_step_mm': v['abs_effective_baseline_per_angular_step_mm'], 'r2': v['frame_median_r_squared'],
                   'slope_px_m': v['inverse_depth_slope_xy_px_m'][0 if k.startswith('h') else 1]} for k, v in m['fits'].items()}}
        print('remap %-4s ±1 %.3f/%.3f  ±2 %.3f/%.3f  ±3 %.3f/%.3f mm/step (h/v), ±3 slope %+.2f/%+.2f px·m' % (
            name, *[r[f'{a_}_pm{n}']['per_step_mm'] for n in (1, 2, 3) for a_ in ('horizontal', 'vertical')],
            r['horizontal_pm3']['slope_px_m'], r['vertical_pm3']['slope_px_m']))
    dump(out / 'summary.json', rep)


def stage_figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fn = json.loads((out / 'fnumber/fnumber.json').read_text(encoding='utf-8'))
    sm = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    wh = json.loads((out / 'white.json').read_text(encoding='utf-8'))
    ink, ink2, grid_c, surf = '#0b0b0b', '#52514e', '#d9d8d4', '#fcfcfb'  # palette of analyze_mer3_angular_mixing
    col = {'a14': '#2a78d6', 'a20': '#eb6834', 'a28': '#1baf7a', 'n10': '#9b9a96'}
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False, 'font.size': 9, 'axes.edgecolor': ink2,
                         'axes.labelcolor': ink, 'xtick.color': ink2, 'ytick.color': ink2, 'axes.facecolor': surf,
                         'figure.facecolor': surf, 'axes.grid': True, 'grid.color': grid_c, 'grid.linewidth': .6})
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True)
    ax = axs[0, 0]
    for k in KEYS:
        s_ = fn['sets'][k]
        x = np.array(s_['inv_z_minus_inv_z0'], float)
        y = np.array([r.get('full49', np.nan) for r in s_['rise_px']], float)
        v = s_['vfit']['full49']
        xs = np.linspace(np.nanmin(x) - .02, np.nanmax(x) + .02, 200)
        ax.scatter(x, y, s=14, color=col[k], edgecolors=surf, lw=.4, zorder=3)
        ax.plot(xs, np.hypot(v['b0_px'], v['k_px_m'] * (xs - v['x0_inv_m'])), color=col[k], lw=2,
                label=f"光圈环 {KEYS[k]}：k = {v['k_px_m']:.1f} px·m")
    ax.set(xlabel='1/Z − 1/Z0 (1/m)', ylabel='49像素和的边缘10–90%宽度 (px)')
    ax.legend(frameon=False, fontsize=8)
    ax = axs[0, 1]
    lim = [7, 19]
    ax.plot(lim, lim, color=ink2, lw=1, ls='--')
    for k in KEYS:
        r = sm['sets'][k]
        a = sm['synthetic_rise_per_diameter']
        ds = [kk / a / r['fx_px'] * 1000 for kk in [r['k_whole'], r['k_cells']] + ([r['by_clip']['clip<2%']['k_px_m']] if r['by_clip'].get('clip<2%') else [])]
        nominal = F_MM / RING[k]
        ax.plot([nominal, nominal], [min(ds), max(ds)], color=col[k], lw=2)
        ax.scatter([nominal], [r['D_mm']], s=46, color=col[k], edgecolors=surf, lw=.8, zorder=3)
        ax.annotate(f"{KEYS[k]} → F{r['F_abs']:.2f}", (nominal, r['D_mm']), xytext=(8, -4), textcoords='offset points', color=ink, fontsize=9)
    ax.set(xlim=lim, ylim=lim, aspect='equal', xlabel='光圈环标称入瞳直径 25/N (mm)', ylabel='模糊增长测得的系统等效入瞳直径 (mm)')
    ax = axs[1, 0]
    u = np.arange(-3, 4)
    ref = np.load('runs/mer3_7x7_20261110/decoded_remap_qa/frame_003/gray_views_linear.npz')['gray']
    W0 = ref[(slice(None),) + THIRD].mean((1, 2)).reshape(7, 7)
    ax.plot(u, W0[3] / W0[3, 3], color=col['n10'], lw=1.5, ls='--', marker='o', ms=3, label='11/10 白场')
    for k in KEYS:
        W = np.array(wh[k]['third']['W_centre_norm'])
        ax.plot(u, W[3], color=col[k], lw=2, marker='o', ms=4, label=f"{KEYS[k]}：半高宽 {wh[k]['third']['fwhm_u_px']:.2f} px")
    ax.set(xlabel='视角 u (px)', ylabel='白场视角亮度 / 中心视角', ylim=(0, 1.05))
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1, 1]
    for name, ls, lab in [('ray_scan_N=F_abs_band0_power1', '-', '理想薄透镜'), ('ray_scan_N=F_abs_band3_power0.45', '--', '外环3 μm焦度0.45'),
                          ('ray_scan_N=F_abs_band3_power0', ':', '外环3 μm焦度0')]:
        rows = sm[name]
        ax.plot([r['b_um'] for r in rows], [r['rms_joint'] for r in rows], color=ink, lw=1.8, ls=ls, label=lab)
    ax.axvline(mm.RAY['f'], color=ink2, lw=.8)
    ax.annotate('f = 26.85 μm', (mm.RAY['f'], ax.get_ylim()[1]), xytext=(-4, -12), textcoords='offset points', ha='right', color=ink2, fontsize=8)
    ax.set(xlabel='MLA–CMOS间距 b (μm)', ylabel='三档白场联合拟合残差 RMS', ylim=(0, None))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / 'aperture_series.png', dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path('runs/mer3_7x7_20261116/aperture_series'))
    ap.add_argument('stages', nargs='+', choices=['grid', 'white', 'summary', 'figures'])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.stages:
        {'grid': stage_grid, 'white': stage_white, 'summary': stage_summary, 'figures': stage_figures}[s](a.out)


if __name__ == '__main__':
    main()
