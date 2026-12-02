import sys, json, pathlib, numpy as np, torch
sys.path.insert(0, 'scripts/tools')
import calibrate_13x13_degradation_operator as op
core = op.core
dev = torch.device('cuda')
cache = pathlib.Path('runs/20261129_raw_domain_mle_100m/raw_roi_cache')
calib = json.loads(open('runs/20261129_raw_domain_mle_100m/calibration_30m_raw_and_2d.json').read())
meta, masters, geom = op.load_cache(cache)
tc, tb = calib['target_crosshair_30m'], calib['target_border_30m']
cross = {"half_w_ratio": tc["half_w_ratio"], "half_len_ratio": tc["half_len_ratio"], "angle_rad": tc["angle_rad_s17"], "dx": tc["dx_s17_px"], "dy": tc["dy_s17_px"]}
sts = sorted([s for s in meta['stations'] if s['dataset'] == 'scan30m_200mm' and s.get('is_unique_31')], key=lambda s: s['focus_pos'])[0::4]
packed = [op.pack_station(s, cache, meta, masters, geom, cross, 0.3726) for s in sts]
for p in packed: p['device'] = dev
crn = core.GPUCommonRandomRays(600_000, geom.pix_um, dev, seed=42)
fit = json.load(open('runs/20261129_degradation_operator/v3/fit_evenodd_P1.json'))
P = fit['params']
fitter = op.ProfileFitter(packed, crn, cross, 0.18, float(tb['alpha_border_w_over_rin']))
def cost():
    r = fitter.residual_vector(P); return 0.5 * float(r @ r)
c_box = fitter.coef.copy()
print('box-border start cost', cost())
for n_inner, ridge in [(1, 0.03), (2, 0.03), (6, 0.03), (2, 0.0), (6, 0.0), (6, 1e-4)]:
    fitter.coef = c_box.copy()
    hist = []
    for rep in range(4):
        fitter.update_target_profile(P, packed, n_inner=n_inner, ridge=ridge)
        hist.append(round(cost() * 1e3, 5))
    print(f'n_inner={n_inner} ridge={ridge}: cost x1e3 after successive updates {hist}  coef tail {np.round(fitter.coef[-5:], 3)} head {np.round(fitter.coef[:5], 3)}')
