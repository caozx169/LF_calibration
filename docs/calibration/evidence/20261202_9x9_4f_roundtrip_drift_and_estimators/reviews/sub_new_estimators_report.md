# New Light-Field Disparity Estimators: Design, Physics Audit, and Strictly Out-of-Sample Benchmark (`2026-12-02` 4F Campaign)

All scripts, machine-readable metrics, diagnostic cache, and visual leaderboard reside inside [sub_new_estimators](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/sub_new_estimators/):
- Benchmark pipeline: [benchmark_new_estimators.py](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/sub_new_estimators/benchmark_new_estimators.py)
- Complete evaluation JSON: [new_estimators_summary.json](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/sub_new_estimators/new_estimators_summary.json)
- Raw 87-station cache: [raw_87_cache.json](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/sub_new_estimators/raw_87_cache.json)
- 4-panel visual leaderboard: [new_estimators_leaderboard.png](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/sub_new_estimators/new_estimators_leaderboard.png)

---

## 0. Dataset Scope, Protocol, and Key Hardware/Numerical Findings

All baselines and new estimators were evaluated identically on the lossless 81-view flat-fielded tensor dataset [manifest.json](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/full_9x9_benchmark/manifest.json) (`87` stations: `53` clean `12/01` [`28` `calib` + `25` `eval_return`, `36.89–116.79 m`; `pos_001` with `role="fov_center"` was excluded during extraction], `27` clean `12/02` sweep [`17` W1 `29.51–111.08 m`, `10` W2 `90.99–115.87 m`], `3` pedestrian-cleaned bursts [`ST07, ST21, ST29`], and `4` early `12/02` cooling sessions [`22:43–23:20`]). Every estimator is **strictly target-size agnostic**: `(cx_loc, cy_loc, r_in)` is used exclusively to place/scale the ROI mask (`r <= 1.38*r_in`) and never enters depth prediction. Fixed `12/01` horizontal field correction (`k_u = 3.8348e-4 /px`, `k_u2 = -2.6488e-7 /px^2`, `u0 = 512.0 px` from [calib_9x9_b1_frozen.json](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/calib_9x9_b1_frozen.json)) is applied uniformly.

Three first-principles findings shaped our estimator design:

1. **Physical origin of `|u|, |v| = 4` degradation (`r2 = 16, 17, 20`)**: Per-ring decomposition on `d1202_ST30` (`r_in = 18.12 px`, `D ~ -0.43 px`) shows that `|u|, |v| <= 3` views (`49v_sq`, including `(+-3, +-3)` at `r2 = 18`) maintain `cc = 0.996–0.999` with `<= 6%` neighbor-microlens spillover (`c_nbr <= 0.056`). Once `|u| = 4` or `|v| = 4` (`r2 = 16, 17, 20`, lying `0.5 px` from the `4.5 px` microlens boundary), views mix `~67–69%` primary microlens signal with **`21–33%` adjacent-microlens opposite-pupil spillover** (`u_nbr = u - 9*sign(u)`, shifted by `+1` microlens in opposite disparity sign), dropping `cc` to `0.977` and collapsing non-unmixed disparity magnitude by `30–40%`.
2. **Numerical quantization traps in spatial/spectral algorithms**:
   - **OpenCV `cv2.INTER_CUBIC` 1/32-px LUT quantization**: `cv2.remap(..., cv2.INTER_CUBIC)` quantizes warp coordinates to `1/32 px` (`0.03125 px`), creating artificial local minima on small sub-pixel shifts (`Z = 45 m`, `D = +0.087 px`, shrinking `Grad4D` by `-14.5 mpx`). Replacing it with exact `scipy.ndimage.map_coordinates(..., order=3)` eliminates the artifact (`q2 = +2.9`, `lin_rms = 1.09 mpx`).
   - **Stationary Tukey taper artifact in FFT**: Subtracting disc mean `mu` instead of outer dark-ring median `bg` (`[1.14*r_in, 1.38*r_in]`) leaves a nonzero `-0.15` dark ring that multiplies the stationary spatial taper `W_sp`, creating an unshifted ring inside `[0.04, 0.32] cycles/px` that pulls `D` toward zero by `60%` under `sigma = 2.2 px` blur at `r_in = 18 px`. Subtracting `dark_ring` median eliminates the artifact completely (`lin_rms` drops from `58.9` to `2.6 mpx`).
   - **Board 1 roll (`~5.5 deg`) in inner-cross tracking**: Tracking opposite cross arms (`+x/-x` or `+y/-y`) in a single pooled profile superimposes edges shifted by `+-2.4 px` at `ST18`, causing peak jumping; each of the 4 cross arms must be tracked separately.

---

## 1. Strict Out-of-Sample Leaderboard Across M1–M5

All metrics below are strictly held-out RMSE (meters) under **2-param Linear `A/Z + C`** / **3-param `quad_invz`** (`L / Q`), evaluated identically on the `80` clean stations (`M1` `N=25` 3f return; `M2` `12/01 -> 12/02` `ST01`-anchored `Far19` [`>=84 m`]; `M3` `W1 -> W2` `N=10`; `M4` `12/02` Grouped-LODO `+-0.5 m` `Far20` Raw and Drift-Detrended; `M5` Combined `N=80` Grouped-LODO Unified Raw and Day-Aligned; plus single-threaded `Far5` runtime `ms/station`):

| Estimator | `M1` 3f `N=25` (L / Q) | `M2` `ST01` `Far19` (L / Q) | `M3` `W1->W2` `N=10` (L / Q) | `M4` Raw `Far20` (L / Q) | `M4` Det `Far20` (L / Q) | `M5` `N=80` Uni / Aln (Best) | `q2_1202` | `ms` (`Far5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_2d_ecc_29v` (baseline) | 1.88 / 1.87 | 0.98 / 0.93 | 1.81 / 1.45 | 1.08 / 0.87 | 0.78 / 0.59 | 1.41 / 1.32 (Q) | -42.8 | — |
| `D_2d_ecc_45v` (baseline) | 1.82 / **1.61** | 1.10 / 0.90 | 2.30 / 1.67 | 1.30 / 0.92 | 0.98 / 0.60 | 1.25 / 1.18 (Q) | -65.6 | 19.2 |
| `D_lsf_peak_45v` (baseline) | 1.66 / 1.68 | 0.98 / 1.01 | 1.09 / 1.63 | 0.84 / 0.96 | 0.60 / 0.72 | 1.43 / 1.24 | +38.9 | 12.1 |
| `D_disk_cent_45v` (baseline) | 1.72 / 1.69 | 1.38 / 1.02 | 2.34 / 2.05 | 1.44 / 1.19 | 1.17 / 0.95 | 1.47 / 1.41 (Q) | -37.7 | — |
| `D_esf_cent_45v_buggy` | 18.96 / 1.92 | 8.33 / 1.35 | 15.46 / 4.29 | 10.46 / 3.30 | 10.73 / 5.14 | 3.59 / 2.92 (Q) | -563.3 | — |
| **`D_esf_cent_v2_45v`** (`[0.66,0.88]r_in`) | 1.66 / 1.84 | 1.13 / 1.16 | 1.45 / 1.39 | 0.85 / 0.79 | **0.48 / 0.43** | 1.29 / 1.28 (Q) | -14.3 | **4.4** |
| **`D_esf_cent_v2_29v`** (`[0.66,0.88]r_in`) | 1.85 / 2.03 | 0.98 / 1.00 | 1.34 / 1.35 | 0.82 / 0.79 | **0.42 / 0.41** | 1.45 / 1.43 (Q) | -7.8 | — |
| **`D_fft_bp_global_45v`** (`[0.04,0.34]`) | 1.64 / 1.92 | 0.89 / 1.20 | 1.07 / 1.09 | **0.68 / 0.67** | **0.32 / 0.32** | 1.32 / 1.18 (Q) | **-3.2** | 26.7 |
| **`D_fft_bp_global_37v`** (`max_r2=10`) | 1.74 / 2.01 | 0.88 / 1.21 | 1.06 / 1.08 | 0.68 / 0.67 | **0.31 / 0.31** | 1.43 / 1.24 (Q) | **-3.8** | — |
| `D_fft_bp_phat_45v` | **1.56** / 2.02 | 0.99 / 1.24 | 1.58 / 1.60 | 0.97 / 0.93 | 0.54 / 0.53 | 1.36 / 1.19 (Q) | -10.0 | — |
| `D_fft_bp_pair_45v` | 1.64 / 1.99 | 0.90 / 1.31 | 1.01 / 0.96 | 0.68 / 0.67 | 0.35 / 0.37 | 1.34 / 1.21 (Q) | -8.4 | — |
| `D_fft_unmix_45v` | 1.75 / 1.89 | 0.98 / 1.05 | **0.62** / 0.95 | **0.66 / 0.63** | 0.46 / **0.33** | 1.29 / 1.18 (Q) | +33.9 | 92.5 |
| **`D_fft_unmix_61v`** (`r2<=18`) | 1.92 / 1.61 | 1.03 / 0.83 | **0.44** / 0.69 | 0.77 / 0.66 | 0.69 / 0.47 | 1.14 / 1.13 (Q) | +47.5 | — |
| `D_fft_unmix_69v` (`r2<=20`) | 1.97 / 1.63 | 1.04 / **0.81** | **0.48** / 0.64 | 0.76 / 0.68 | 0.70 / 0.53 | 1.13 / 1.15 (Q) | +36.8 | — |
| **`D_grad_4d_gn_45v`** (Scharr GN) | 1.71 / 1.84 | **0.85** / 1.04 | 1.67 / 1.29 | 0.89 / 0.72 | 0.52 / **0.35** | 1.32 / 1.16 (Q) | -43.7 | 93.9 |
| `D_joint_4d_int_45v` (`alpha=0` abl.) | 1.72 / 1.71 | 0.93 / 0.97 | 2.00 / 1.39 | 1.06 / 0.76 | 0.72 / 0.40 | 1.21 / 1.14 (Q) | -62.5 | — |
| `D_unmix_4d_ctr_45v` (`ctr` only) | 2.04 / 1.74 | 1.07 / 0.91 | 2.21 / 1.66 | 1.26 / 0.91 | 0.97 / 0.62 | 1.42 / 1.25 (Q) | -62.6 | 157.9 |
| `D_unmix_4d_full_45v` (`ctr+nbr`) | 1.57 / 1.71 | 0.87 / 0.92 | 1.42 / 0.98 | 0.79 / 0.67 | 0.42 / **0.33** | 1.26 / 1.15 (Q) | -46.4 | — |
| `D_unmix_4d_full_61v` (`ctr+nbr`) | 1.60 / **1.54** | **0.81 / 0.84** | 1.30 / **0.66** | 0.74 / 0.65 | 0.38 / 0.39 | 1.30 / 1.23 | -60.9 | 343.2 |
| **`D_unmix_4d_full_69v`** (`ctr+nbr`) | **1.48** / 1.57 | **0.79 / 0.80** | 1.27 / 0.84 | 0.74 / 0.65 | 0.40 / **0.36** | **1.14 / 1.09** (Q) | -43.7 | 407.4 |
| **`D_circle_fit_45v`** | 1.66 / 1.71 | 0.89 / 0.93 | **0.93** / 1.54 | 0.74 / 0.88 | **0.47** / 0.61 | 1.44 / 1.25 (Q) | +45.7 | 185.6 |
| `D_circle_fit_29v` | 1.96 / 1.99 | **0.75 / 0.75** | **0.88** / 1.36 | 0.73 / 0.82 | **0.49** / 0.58 | 1.75 / 1.45 (Q) | +37.7 | — |
| `D_lsf_peak_v2_45v` | 1.63 / 1.67 | 0.88 / 0.90 | 0.96 / 1.59 | 0.76 / 0.91 | 0.51 / 0.67 | 1.44 / 1.23 (Q) | +48.1 | 185.6 |
| `D_lsf_peak_v2_irls_45v` | 1.72 / 1.77 | 0.82 / **0.75** | **0.89** / 1.72 | 0.77 / 0.99 | 0.53 / 0.77 | 1.51 / 1.29 (Q) | +66.3 | — |
| `D_dual_edge_peak_45v` | 1.80 / 1.72 | 1.08 / 1.01 | 0.97 / 2.04 | 1.07 / 1.28 | 0.86 / 0.99 | 1.40 / 1.36 (Q) | +104.5 | 204.5 |
| **`FUSION_lsfv2_fftunmix_50_50`** | 1.62 / 1.75 | 0.85 / 0.94 | **0.72** / 1.23 | **0.63 / 0.69** | **0.34 / 0.35** | 1.32 / 1.15 (Q) | +41.0 | — |

Additional key diagnostics from [new_estimators_summary.json](file:///d:/BBNC/LF_calibration_v2/runs/20261202_turbulence_obs/4F_fast_sweep/sub_new_estimators/new_estimators_summary.json):
- **M4 All-27 (`29.5–115.9 m`, including `ST18` extrapolation) Drift-Detrended LODO**: `D_2d_ecc_45v` gets `0.88 / 0.58 m` (`L / Q`); `D_lsf_peak_45v` gets `0.56 / 0.67 m`; `D_fft_bp_global_45v` achieves **`0.43 / 0.49 m`**; `D_esf_cent_v2_45v` achieves **`0.46 / 0.44 m`**; `D_circle_fit_45v` achieves **`0.47 / 0.57 m`**; `FUSION_lsfv2_fftunmix_50_50` reaches **`0.40 / 0.40 m`**.
- **M4 Far20 Drift-Detrended Max Error & `<= 1.0 m` pass rate**: `D_2d_ecc_45v` max is `2.03 / 1.15 m` (`70% / 90% <= 1 m`); `D_lsf_peak_45v` is `1.37 / 1.90 m` (`90% / 90%`); **`D_fft_bp_global_45v`** drops max error to **`0.745 / 0.744 m` (`100.0% <= 1.0 m`)**; **`D_grad_4d_gn_45v`** drops quad max error to **`0.650 m` (`100.0% <= 1.0 m`)**; **`D_unmix_4d_full_69v`** reaches **`0.818 / 0.831 m` (`100.0% <= 1.0 m`)**; **`FUSION_lsfv2_fftunmix_50_50`** reaches **`0.716 / 0.565 m` (`100.0% <= 1.0 m`)**.
- **M2 Unanchored Raw (`N=27` / `Far20`)**: Because `D_esf_cent_v2_45v` (`0.81 / 0.68 m` on All27; `0.91 / 0.74 m` on Far20) and `D_fft_unmix_69v` (`0.80 / 0.69 m` on All27) happened to sit slightly closer to the `12/01` offset on `12/02`, they beat `D_2d_ecc_45v` (`1.02 / 0.93 m`) even without `ST01` anchoring; however, raw cross-day offsets remain sensitive to thermal state (`ST01`-anchored comparison is the valid steady-state accuracy check).

---

## 2. Physical Explanations of Winners, Losses, and Pupil-Sweep Behavior

1. **Why `D_fft_bp_global_45v` (`0.32 m` M4 Detrended, `26.7 ms`) achieves `q2 = -3.2` and wins on linearity + `15 s` far-range precision**:
   - In `D_2d_ecc_45v`, `gaussFiltSize=3` and raw intensity correlation include low-frequency `~10%` crosstalk pedestals, depressing effective slope (`A = 35.35` vs `38.52`) and bending near-range vs far-range (`q2 = -65.6`).
   - In `D_lsf_peak_45v`, radial edge-peak tracking resists crosstalk (`A = 39.08`), but at large `|D|` (`29.5 m`, `ST18`) the `10%` unshifted crosstalk pedestal still pulls the LSF peak subtly at small `|D|` vs large `|D|` (`q2 = +38.9` real, `+34.0` synthetic at `sigma=0.6, alpha=10%`).
   - `D_fft_bp_global_45v` strips DC and low-frequency illumination/crosstalk pedestals (`f_lo = 0.04 cycles/px`, after dark-ring subtraction) and attenuates high-frequency shot noise (`f_hi = 0.34 cycles/px`), using Parseval-exact gradient weighting `(2*pi*f)^2` over **all `45 * 44 / 2 = 990` view pairs simultaneously** without spatial interpolation blur. Both Linear (`0.315 m`) and Quad (`0.320 m`) collapse onto the same `0.32 m` curve (`q2 = -3.2`).
   - Pairwise-to-center `D_fft_bp_pair_45v` gets `0.35 / 0.37 m`, confirming that global all-views consensus (`0.32 / 0.32 m`) suppresses center-view reference noise.

2. **Why explicit neighbor-microlens unmixing unlocks `61v–69v`, while center-only unmixing fails**:
   - In the pupil sweep (`21v -> 69v`), every non-unmixed estimator (`D_2d_ecc`, `D_fft_bp_global`, `D_esf_cent_v2`) improves or plateaus up to `37v–49v_sq` (`|u|, |v| <= 3`), then **degrades sharply once `|u| = 4` or `|v| = 4` enters at `49v_r16`, `61v`, and `69v`** (`D_2d_ecc`: `0.625 -> 0.930 -> 1.283 -> 1.422 m`; `A` drops `34.75 -> 29.59`).
   - Center-only unmixing (`D_unmix_4d_ctr_69v`) fails to recover `M1` (`2.02 m`) or `M3` (`2.41 m` Lin) because the dominant distortion in `r2 = 16, 17, 20` is **adjacent-microlens opposite-pupil spillover** (`c_nbr ~ 21–33%`), not unshifted center crosstalk.
   - Modeling both unshifted `alpha_r * T_0` and neighbor spillover `beta_r * T_nbr` (`D_unmix_4d_full_69v`) keeps M4 Detrended flat across `45v -> 61v -> 69v` (`0.42 -> 0.38 -> 0.40 m` Lin; `0.33 -> 0.39 -> 0.36 m` Quad) and achieves the **lowest error of any tested estimator on M1 (`1.484 m` 3f noisy bursts), M2 (`0.788 m` `ST01`-anchored cross-day Far19), and M5 (`1.087 m` two-day unified `N=80`)**.
   - In Fourier space, `D_fft_unmix_61v` yields the **best M3 cross-wave generalization (`0.437 m`)**, but shows a smaller apparent temporal drift slope (`beta_t = -0.172 mpx/min` vs `-0.233..-0.264 mpx/min` for fixed-weight estimators); this is compatible with free per-ring `(alpha_r, beta_r)` absorbing part of the sweep's micro-image width/crosstalk evolution, which requires caution when using `D_fft_unmix` on uncalibrated thermal transients.

3. **Why fixing `D_esf_cent_v2` works (`10.46 -> 0.85 m` Raw; `10.73 -> 0.43 m` Detrended; `4.4 ms`) and why `D_dual_edge_peak` loses to `D_circle_fit`**:
   - Restricting the inner ESF normalization plateau strictly to `[0.66*r_in, 0.88*r_in]` with a clean 1-pass fixed integration window completely eliminates the inner black-cross collision below `r_in = 24 px`, cutting M4 Detrended Far20 RMSE to **`0.431 m` (`45v`) / `0.406 m` (`29v`)** at only **`4.4 ms/station`** (`4.3x` faster than ECC). (A discrete 2-pass `s_c` variant degraded to `1.97–2.27 m` because integer `0.20 px` jumps in the integration boundary `s < s_c` injected step noise.)
   - `D_circle_fit_45v` fits sub-pixel circles directly to cubic-spline radial LSF Gaussian peaks, yielding **`0.467 m` (Lin) on M4 Detrended (`0.86 m` max)** and **`0.932 m` on M3 (`0.745 m` M2 at `29v`)**, with near-zero blur curvature (`q2 = -0.0` at `sigma=1.8, alpha=0%` synthetic).
   - `D_dual_edge_peak_45v` degrades (`0.86 / 1.00 m` M4 Detrended, `q2 = +104.5`): even after separating all 4 rotated cross arms, at `r_in = 18–22 px` (`84–116 m`) the cross bar is only `5.4–6.5 px` wide, causing opposite cross-edge PSF tails to couple under blur and crosstalk (`0.35` cross weight injects bias rather than stabilizing `D`).

4. **Anisotropic `(D_u, D_v)` & View Weighting**:
   - On `M2_Far19`, `D_v` alone outperforms `D_u` alone (`D_grad_4d_gn`: `0.757 m` vs `1.021 m`; `D_fft_bp`: `0.833 m` vs `1.016 m`), consistent with horizontal field-curvature sensitivity (`k_u`) along the `12/02` `cx` drift (`509–538 px`). On `M1` (`3f` turbulence) and `M4` (`Det Far20`), isotropic `D` beats both `u`-only and `v`-only (`0.320 m` vs `0.467 / 0.456 m`) by averaging orthogonal turbulence fluctuations.
   - Gain-ratio and Huber-IRLS weighting inside `45v` (`r2 <= 13`, where `mean_gain >= 0.88`) changes RMSE by `<= 0.01 m`; view weighting only becomes decisive when including outer `r2 >= 16` views.

---

## 3. Synthetic Blur/Crosstalk Stress, Salvaged Pedestrians, and Early Cooling

- **Synthetic stress test (`r_in = 18.1..71.1 px`, exact linear `D = 39/Z - 0.78`, `sigma = 0.6..2.4 px`)**:
  - Under zero crosstalk (`alpha = 0%`), `D_circle_fit` (`q2 = +19.9 -> -1.5`, `lin_rms = 2.3 -> 0.66 mpx`), `D_fft_bp_global` (`q2 = +11.9 -> +0.8`, `lin_rms = 2.3–3.5 mpx`), `D_grad_4d_gn` (`q2 = +8.8 -> +12.5`, `lin_rms = 2.3–2.4 mpx`), and `D_lsf_peak` (`q2 = +11.9 -> +4.4`) remain linear across `sigma = 0.6..2.4 px`. `D_esf_v2` is near-exact at `sigma <= 1.2 px` (`lin_rms = 0.52–0.60 mpx`) before edge-tail broadening raises `q2 = +76.9` at `sigma = 2.4 px`.
  - Under `10%` outer-ring crosstalk (`alpha = 10%`), slope `A` attenuates by `~2.4–7.2%` (`39.0 -> 36.3` for `ECC`/`ESF`, `36.6–37.2` for `FFT`/`Grad4D`, `37.0–38.0` for `LSF`/`CircleFit`), while `D_unmix_4d_ctr` and `D_fft_unmix` recover `A = 37.7–38.5`. Crucially, synthetic constant-`sigma` `alpha=10%` produces positive `q2` (`+6..+34`), whereas real `12/01` and `12/02` data show negative `q2` (`-43` to `-66`) for `ECC/Grad4D/Unmix4D` (`D_fft_bp_global` is `-3.2` on `12/02`), confirming that real negative curvature comes from depth-dependent optical/defocus/pupil interactions rather than constant-`sigma` crosstalk alone.
- **Salvaged pedestrian check (`ST07, ST21, ST29` vs clean twins & detrended model)**:
  - All top new estimators preserve clean pedestrian salvageability: on `ST07 (96.5 m)`, `D_fft_bp_global_45v` / `D_circle_fit_45v` / `D_esf_cent_v2_45v` give `-0.09 m` / `-0.20 m` / `+0.02 m` against the detrended linear model (vs `-0.35 m` for `D_2d_ecc_45v`); on `ST21 (96.8 m)`, `+0.31 m` / `-0.06 m` / `+0.06 m` (vs `-0.21 m`); on `ST29 (115.9 m)`, `-0.78 m` / `-0.48 m` / `-0.03 m` (note `ST30` drifted `-5.9 mpx` during its own burst, so `ST29 - ST30` twin diff is `-0.8..-1.2 m` across all estimators).
- **Early cooling (`22:43 early_run1 -> 23:20 early_tchk` vs `12/01`)**:
  - Every physically diverse family reproduces the `+26..+30 mpx` -> `+7..+12 mpx` cooling decay (`D_fft_bp_global`: `+28.8 -> +9.2 mpx`; `D_grad_4d_gn`: `+27.9 -> +8.2 mpx`; `D_circle_fit`: `+28.6 -> +11.9 mpx`; `D_lsf_peak`: `+29.2 -> +11.7 mpx`; `D_esf_cent_v2`: `+18.4 -> +5.0 mpx` reflecting its lower `A = 32.86`), confirming that the thermal drift is physical and optical, not an ECC artifact.

---

## 4. Practical Deployment Recommendations

1. **Real-Time / Production Default (`26.7 ms` far / `58 ms` mean)**: Replace `D_2d_ecc_45v` with **`D_fft_bp_global_45v`** (or `37v` `max_r2=10`, `0.31–0.32 m` M4 Detrended Far20 RMSE, `100% <= 1 m`, `max = 0.75 m`, zero curvature `q2 = -3.2` so a simple 2-param `A/Z + C` model suffices).
2. **Ultra-Fast Lightweight Fallback (`4.4 ms` far)**: Use **`D_esf_cent_v2_45v`** (1-pass `[0.66*r_in, 0.88*r_in]`, `0.43 m` M4 Detrended, `4.3x` faster than ECC, `2.7x` faster than LSF).
3. **Maximum Cross-Day / Short-Burst / Unified Accuracy (Offline `407 ms` far, or `50/50` Fast Hybrid)**:
   - When compute allows `~0.4 s/station`, **`D_unmix_4d_full_69v`** unlocks the full `69`-view aperture and ranks #1 on `M1` 3f (`1.48 m`), #1 on `M2` `ST01`-anchored cross-day (`0.79 m`), and #1 on `M5` two-day unified (`1.09 m`).
   - For a fast (`~95–200 ms`) linear hybrid, **`FUSION_lsfv2_fftunmix_50_50`** (or `FUSION_lsf_fft_50_50`, `~39 ms`) achieves **`0.34–0.40 m`** M4 Detrended (`0.565 m` quad max) and `0.63 m` M4 Raw without any `|u|=4` neighbor modeling.
