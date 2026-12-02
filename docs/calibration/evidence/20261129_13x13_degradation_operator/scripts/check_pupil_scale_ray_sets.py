"""Pupil-coordinate scale (p_norm_scale of trace_rays_ext) of fitted operators as a function of the ray set.

The scale is a Monte Carlo estimate. Every disparity obtained with a ray set carries its inverse, so the
spread printed here is the spread of the disparity unit between ray sets.

Usage: python check_pupil_scale_ray_sets.py <run dir> <comma separated fit names without the fit_ prefix>
"""
import json
import pathlib
import sys

import torch

sys.path.insert(0, "scripts/tools")
import calibrate_13x13_degradation_operator as op

core = op.core
meta, masters, geom = op.load_cache(pathlib.Path("runs/20261129_raw_domain_mle_100m/raw_roi_cache"))
O = pathlib.Path(sys.argv[1])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for name in sys.argv[2].split(","):
    P = json.load(open(O / f"fit_{name}.json"))["params"]
    for n, seed in ((600_000, 42), (600_000, 7), (600_000, 123), (2_400_000, 42), (2_400_000, 7), (9_600_000, 42), (9_600_000, 7)):
        crn = core.GPUCommonRandomRays(n, geom.pix_um, dev, seed=seed)
        tr = op.trace_rays_ext(crn, P)
        print(f"{name:28s} rays {n:>8d} seed {seed:3d} p_norm_scale {tr['p_norm_scale']:.5f}", flush=True)
        del crn, tr
