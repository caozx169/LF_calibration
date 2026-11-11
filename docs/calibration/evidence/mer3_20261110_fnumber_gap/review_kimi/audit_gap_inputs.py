import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/mer3_7x7_20261110"
OUT = ROOT / "runs/mer3_7x7_20261110/review_kimi/gap_inputs_audit.json"

with np.load(RUN / "decoded_remap_qa/frame_003/gray_views_linear.npz") as z:
    gray = z["gray"]
white = gray.mean(axis=(1, 2)).reshape(7, 7)
white /= white[3, 3]
regions = []
center_dn = []
for iy in range(3):
    for ix in range(3):
        y0, y1 = iy * gray.shape[1] // 3, (iy + 1) * gray.shape[1] // 3
        x0, x1 = ix * gray.shape[2] // 3, (ix + 1) * gray.shape[2] // 3
        block = gray[:, y0:y1, x0:x1]
        w = block.mean(axis=(1, 2)).reshape(7, 7)
        w /= w[3, 3]
        regions.append(w)
        center_dn.append(float(gray[24, y0:y1, x0:x1].mean()))
regions = np.asarray(regions)

with (RUN / "fnumber_blur_growth/gap_model_scan.py").open(encoding="utf-8") as f:
    source = f.read()
namespace = {}
exec(source.split("n=3_000_000")[0], namespace)
hardcoded = namespace["meas"]

checker = json.loads((RUN / "checkerboards/analysis/disparity_analysis.json").read_text(encoding="utf-8"))
model = checker["models"]["restricted_fitted"]
fx = model["camera_matrix"][0][0]
fits = model["fits"]
b1x = fits["horizontal_pm1"]["abs_effective_baseline_per_angular_step_mm"]
b1y = fits["vertical_pm1"]["abs_effective_baseline_per_angular_step_mm"]
b2x = fits["horizontal_pm2"]["abs_effective_baseline_per_angular_step_mm"]
b2y = fits["vertical_pm2"]["abs_effective_baseline_per_angular_step_mm"]
b3x = fits["horizontal_pm3"]["abs_effective_baseline_per_angular_step_mm"]
b3y = fits["vertical_pm3"]["abs_effective_baseline_per_angular_step_mm"]
b1 = (b1x + b1y) / 2
pitch_mm = 19.18 / 1000
pixel_mm = 2.74 / 1000
image_distance_mm = fx * pitch_mm

result = {
    "white_shape_dtype": [list(gray.shape), str(gray.dtype)],
    "white_center_row_normalized": white[3].tolist(),
    "white_corners_normalized": white[[0, 0, 6, 6], [0, 6, 0, 6]].tolist(),
    "hardcoded_table_max_abs_difference": float(np.max(np.abs(white - hardcoded))),
    "regional_3x3_center_dn_min_max": [min(center_dn), max(center_dn)],
    "regional_3x3_horizontal_u_plus_3_min_max": [float(regions[:, 3, 6].min()), float(regions[:, 3, 6].max())],
    "regional_3x3_horizontal_u_minus_3_min_max": [float(regions[:, 3, 0].min()), float(regions[:, 3, 0].max())],
    "regional_3x3_corner00_min_max": [float(regions[:, 0, 0].min()), float(regions[:, 0, 0].max())],
    "effective_baseline_per_step_mm": {
        "horizontal_pm1_pm2_pm3": [b1x, b2x, b3x],
        "vertical_pm1_pm2_pm3": [b1y, b2y, b3y],
        "endpoint_pm1_pm2_pm3_using_mean_xy_per_step": [b1, 2 * (b2x + b2y) / 2, 3 * (b3x + b3y) / 2],
    },
    "paraxial_no_floor_gap_from_pm1": {
        "formula": "b = L * pixel_pitch / B_per_step; ignores lenslet aberration and all angular dilution",
        "using_L_25mm_um": 25 * pixel_mm / b1 * 1e3,
        "using_L_from_fx_and_19.18um_pitch_um": image_distance_mm * pixel_mm / b1 * 1e3,
        "L_from_fx_mm": image_distance_mm,
    },
}
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
