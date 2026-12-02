"""White-field comparison: how the choice of reference (single centre view vs mean of the central 3x3 views)
and the Monte Carlo ray set change 'model / measured - 1' for one fixed set of optics."""
import sys, json, pathlib, numpy as np, torch
sys.path.insert(0, 'scripts/tools')
import calibrate_13x13_degradation_operator as op
core = op.core
cache = pathlib.Path('runs/20261129_raw_domain_mle_100m/raw_roi_cache')
meta, masters, geom = op.load_cache(cache)
st = [s for s in meta['stations'] if s['id'] == 's17_core_f32570'][0]
my0, _, mx0, _ = [int(v) for v in masters['master_box_yx'].tolist()]
ry0, ry1, rx0, rx1 = st['raw_box_yx']
wm = masters['white_200mm'][ry0 - my0:ry1 - my0, rx0 - mx0:rx1 - mx0]
dec = geom.decode_remap2d_views(wm, wm, np.zeros_like(wm), np.zeros_like(wm), st['raw_box_yx'], st['ml_box_yx'], max_r_view=6.05)
views = np.array(dec['views']); wmeas = dec['wv'].mean(axis=(1, 2))
grid = np.full((13, 13), np.nan); grid[views[:, 0] + 6, views[:, 1] + 6] = wmeas
ring = np.hypot(*np.mgrid[-6:7, -6:7]); ok = np.isfinite(grid)
def rms(g, m, lo, hi):
    s = ok & (ring > lo) & (ring <= hi); return round(float(np.sqrt(np.mean((g[s] / m[s] - 1) ** 2))), 4)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for path in sys.argv[1:]:
    P = json.load(open(path))['params']
    for n, seed in ((600_000, 42), (600_000, 7), (9_600_000, 42), (9_600_000, 7)):
        crn = core.GPUCommonRandomRays(n, geom.pix_um, dev, seed=seed)
        _, ws = core.build_2d_psf_grid_gpu(op.trace_rays_ext(crn, P), 0.0, mode='remap2d', return_white_sim=True)
        g = ws.cpu().numpy().astype(np.float64)
        a = [rms(g / g[6, 6], grid / grid[6, 6], lo, hi) for lo, hi in ((0, 3.5), (3.5, 4.5), (4.5, 6.05))]
        b = [rms(g / g[5:8, 5:8].mean(), grid / grid[5:8, 5:8].mean(), lo, hi) for lo, hi in ((0, 3.5), (3.5, 4.5), (4.5, 6.05))]
        print(f'{pathlib.Path(path).stem:34s} rays {n:>8d} seed {seed:2d} | reference = centre view: {a} | reference = central 3x3 mean: {b}')
