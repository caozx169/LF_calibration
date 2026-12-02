"""Collect the forward-fit logs of the LSF test into one JSON (lsf_forward_fits.json)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, OUT, TOOLS, tee
import json

# log -> (zero-disparity groups, defocused group); names as written by the scratch run
GEOMETRIC = {"lsf_compare.log": ("17,18", "11"), "lsf_compare2.log": ("17,18", "11"),
             "robust_16_10.log": ("16", "10"), "robust_16_09.log": ("16", "09")}
rows = []
for log, (zero, near) in GEOMETRIC.items():
    for line in (OUT / log).read_text(encoding="utf-8").splitlines():
        if "kappa_u1_4" not in line:
            continue
        name, payload = line.split(" {", 1)
        d = json.loads("{" + payload)
        rows.append(dict(model=name, zero_groups=zero, near_group=near, source_log=log, **d))
wave = json.loads((OUT / "wave_lsf_fit_11.json").read_text(encoding="utf-8"))
out = dict(
    purpose="13x13 view line-spread-function test: angle-free floor vs transparent-gap readings of the white corner light",
    residual="resid_frac = rms(model - measured) / rms(measured) over views -4..4 and |shift| <= 6 sub-view px",
    geometric_joint_kernel=rows,
    wave_angular_kernel_group11=wave,
    notes=["Geometric fits are Monte Carlo (8e6 rays); kappa values there carry about +/-0.03 sampling noise.",
           "lsf_compare.log stopped at O2 (convolution kernel longer than the window); O2 and P10 were rerun after the sigma clip as lsf_compare2.log.",
           "Wave-kernel kappa signs follow the incidence-angle convention (negative = same side as the lensed core); magnitudes are comparable."])
(OUT / "lsf_forward_fits.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("rows", len(rows))
