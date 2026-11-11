import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/mer3_7x7_20261110"
manifest = json.loads((RUN / "decoded_remap_qa/frame_003/decode_manifest.json").read_text(encoding="utf-8"))
meas = np.asarray(manifest["white_gray_response_by_dv_du_dn"], float)
meas /= meas[3, 3]

rng = np.random.default_rng(2)
ps = 2.74
p = 19.18
f = 26.85
L = 25e3
n = 3_000_000
r0 = np.sqrt(rng.random(n))
a = 2 * np.pi * rng.random(n)
rx = (rng.random(n) - 0.5) * p
ry = (rng.random(n) - 0.5) * p
result = []
for N in [1.57, 1.65]:
    R = L / (2 * N)
    X = R * r0 * np.cos(a)
    Y = R * r0 * np.sin(a)
    for b in np.arange(12, 27.9, 2.0):
        x = rx + b * ((rx - X) / L - rx / f)
        y = ry + b * ((ry - Y) / L - ry / f)
        ix = np.round(x / ps).astype(int)
        iy = np.round(y / ps).astype(int)
        mask = (np.abs(ix) <= 3) & (np.abs(iy) <= 3)
        Hm = np.zeros((7, 7))
        np.add.at(Hm, (iy[mask] + 3, ix[mask] + 3), 1)
        Hm /= Hm[3, 3]
        A = np.c_[np.ones(49), Hm.ravel()]
        coef = np.linalg.lstsq(A, meas.ravel(), rcond=None)[0]
        rms = np.sqrt(np.mean((A @ coef - meas.ravel()) ** 2))
        floor = coef[0] / coef[1]
        pure = []
        diluted = []
        for u in (1, 2, 3):
            selected = (ix == u) & (iy == 0)
            xc = -X[selected].mean() / 1e3 if selected.sum() else 0
            pure.append(xc)
            intensity = Hm[3, 3 + u]
            diluted.append(xc * intensity / (intensity + floor))
        central = (ix == 0) & (iy == 0)
        footprint = X[central].std() / X.std()
        row = {"N": N, "b_um": b, "white_rms": rms, "floor_over_scale": floor,
               "pure_u123_mm": pure, "diluted_u123_mm": diluted,
               "center_over_full_footprint": footprint}
        result.append(row)
        print(f"F{N} b={b:4.1f} whiteRMS={rms:.3f} floor={coef[0]:.2f} "
              f"pure={np.round(pure, 2)} diluted={np.round(diluted, 2)} footprint={footprint:.2f}", flush=True)

out = RUN / "review_kimi/gap_actual_white_scan.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
