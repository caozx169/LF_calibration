"""Load every exported bank file with the LFdisp module snapshot (commit beafc57) and check what can be
checked without the LFdisp renderer: kernels non-negative, unit sum per (preset, output view), metadata keys,
and for the 7 x 7 files a constant image through apply_to_pupil_views for every preset.

Usage: python check_exported_banks.py <export dir> <bank module snapshot>
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, "scripts/tools")
import calibrate_13x13_degradation_operator as op

E = pathlib.Path(sys.argv[1])
mod = op.load_bank_module(pathlib.Path(sys.argv[2]))
for f in sorted(E.glob("*.pt")):
    raw = torch.load(f, map_location="cpu", weights_only=False)
    K = torch.as_tensor(np.asarray(raw["kernels"]))
    sums = K.reshape(K.shape[0], K.shape[1], -1).sum(-1)
    md = raw["metadata"]
    line = f"{f.name}: kernels {tuple(K.shape)} min {float(K.min()):.3g} max |sum-1| {float((sums - 1).abs().max()):.2g} presets {len(raw['preset_names'])} metadata keys {sorted(md[0].keys())}"
    if K.shape[-1] == 7:
        bank = mod.MLA13KernelBank.load(str(f))
        M = K.shape[2]
        dev = []
        for i in range(K.shape[0]):
            y = bank.apply_to_pupil_views(torch.full((1, M, 1, 24, 24), 0.5), i, linear_gamma=1.0)
            dev.append(float((y - 0.5).abs().max()))
        line += f" | constant image 0.5 through apply_to_pupil_views, all presets: output shape {tuple(y.shape)}, max |out-0.5| {max(dev):.2g}"
    else:
        line += " | 2x file: not passed through apply_to_pupil_views (that entry has no stride-2 path)"
    print(line)
