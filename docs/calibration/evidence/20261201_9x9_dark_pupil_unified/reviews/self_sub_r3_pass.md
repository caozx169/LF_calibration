# Round-3 Independent Claim Review — Local `self (pro)` Subagent

- Subagent Conversation ID: `5e98bd43-84dd-470f-8bf2-0454d26247de`
- Role: `Independent 9x9 Claim Reviewer` (`self`, `pro`)
- Target: `runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev3.md`

---

Round-3 independent `/claim-review` verification completed for `REPORT_9x9_dark_pupil_unified_rev3.md` (`MARS-6500 9×9`, `CFR24070002`) and all updated scripts, JSONs, and figures.

## Round-3 Verdict: `PASS`

Ready to archive into `docs/calibration/experiments/` and execute the `ER-17` sync (`extract_20261130_lossless_cache.py`, `campaign.md §2.2`, `white_6stop_focus_flux_models.json`, `fig1b`, `summary.json`, `MANIFEST.json`, `docs/calibration/errata.md`, `docs/calibration/registry/errata.yaml`, `README.md`, and `registry/`).

---

## Independent Verification Summary of Round-3 Fixes

### 1. Closure of Round-2 Blocking Defects (B1–B4)
- **B1 (`盲迁 W01` labels removed)**: Confirmed zero remaining instances of `盲迁 W01`, `严格零泄漏`, or `unseen` in `REPORT_9x9_dark_pupil_unified_rev3.md` body/tables (Tables 2–4 and §5.2/§6.1 uniformly use `W01 (+1 标量)`; only the revision header at `L9` records that those phrases were removed).
- **B2 (`Exp 3B` conservation bound, window denominator, and `f=32650` bridge)**:
  - Independently verified from `step3_lsf_decomposition.npz` and `step3e_r2_audit_reconciliations.json`: point-wise channel sum error across all 54 `(model, focus)` pairs is `4.4851×10⁻⁶` (`chrome_free_g` at `f=32970`) and `4.2257×10⁻⁶` across `S` models (`S2d` at `f=32970`), matching `rev3.md:10, :49, :205` (`4.485×10⁻⁶`, `4.226×10⁻⁶`, JSON 6-decimal `≤ 4×10⁻⁶`).
  - Verified `f=32650` bridge (`|u| ≤ 2.5`) mean densities and RMSEs directly from `step3_lsf_decomposition.npz`: `meas = 0.03014`, `S2d = 0.02439` (`RMSE = 0.00683`), `S4 = 0.02452` (`RMSE = 0.00711`), `S3_A = 0.02051` (`RMSE = 0.01019`), matching `rev3.md:10, :49, :227`.
  - Verified Table 5 (`L207`) and §6.2 (`L226`) explicitly distinguish `[-8, +8]` window-clipped denominators (`0.7355–0.8592` at `32050/33650`) from full-domain integrals (`1.3%–9.2%`, `S4@33650` `10.82%` in-window vs `9.24%` full-domain), disclose `32450` one-axis `+8.0` clipping, and note `neighbor_core` includes neighbor outer-rim rays.
- **B3 (Table 4 historical Black-6 column, `W01` corner, and Table 2 rounding)**:
  - Independently recomputed `step1` Black-6 6-card RMS from `step1_pupil_physics_and_models.json`: `1130_P1_w = 9.023%`, `1130_chrome_free_g = 4.575%`, `1130_P1_gapblur_w = 3.023%`, `1130_chrome_wide_psf_w = 2.953%`, `W01_chrome_wide_psf = 3.141%`, matching `rev3.md:135` and Table 4 (`L185–187`) with its explicit footnote (`L196`) and corrected `11/30 chrome_wide_psf_w` `W01` corner RMS (`1.37%`).
  - Verified `step2b` `A3_black6 / A4_black6` 4-card `±2 px` RMS (`1.1881% / 1.4054%` -> `1.19%* / 1.41%*`) and `M3` own-corner values (`0.01037 / 0.00874` -> `0.0104 / 0.0087`) in `rev3.md:147–150`.
- **B4 (`lf_4d_fast_diff_engine.py` `g_b2_exact` fix & `step3d` 65k Sobol QMC audit)**:
  - Inspected `scripts/tools/lf_4d_fast_diff_engine.py:89–129`: the `σ < 0.50` `erfc` difference branch was replaced by strictly non-negative support-clipped 24-point Gauss-Legendre quadrature per spline segment on `[d − 6.5σ, d + 6.5σ]`, with `moffat_gaussian_mixture` computed in FP64 (`L132–143`) and TF32 disabled (`L36–37`).
  - Independently tested `fast.g_b2_exact` against FP64 `scipy.integrate.quad` across `σ ∈ [0.005, 20.0]` and `d ∈ [-6, 200]`: worst error **`7.833×10⁻⁷`** (at `σ = 0.005`), exact `0.000e+00` at `d = 75.63` for `σ ≤ 5.0`, and finite autograd gradients `d/dσ` throughout (`rev3.md:11, :154, :276`).
  - Verified `step3d` / `step3e` numbers (`rev3.md:45–47, :156–166`): `65k Sobol QMC` vs `8M MC` Black-6 grid diff `0.490–0.806 pp`, `65k QMC` tie (`1.986%–2.004%` Black-6, `2.651%–2.669%` Blue-2, `F1 bh2 = 0.074%`), basin hit rates (`F4 4/5` vs `F1–F3 1/5`), `min_w01` (`1.961%`), `g/N_open` ranges (`31.311–31.367 μm` best-4, `31.303–31.733 μm` all-20), `F1` multiples (`0.00866/0.00705 = 1.23×`, `65k 1.18×`, `F16 0.00748/0.00308 = 2.43×`), and non-causal separation of `A2 → F1`.

### 2. Code, Provenance, `ER-17` Scope, and Visual Checks
- **`step1b_apod_ablations.py`**: Executed `step1b_apod_ablations.py --verify-only --verify-tol-pp 0.01`; exited `0` in `76.8s` with `max_abs_diff = 0.00350 pp` (`<= 0.0100 pp`, within the `0.0021–0.0035 pp` range stated in `rev3.md:13, :137, :274`).
- **`step3_deep_dive_9x9.py` & `.json`**: Confirmed renamed keys (`exp3a_even15_black6_loss_multistart`, `b3_odd15_fixedD_holdout`, `white_f32800_excl_loss_*`, `white_1130_6stop_3scalar`), zero legacy `strict_zero_leak` / `unseen` keys in `step3_deep_dive_9x9.json`, SHA-256 `_spec_sig` + `--no-ckpt` guard (`L891–897`), and full disclosure of warm-started vs independent initializations, `6/15` `f=32800` flat-field interpolation, `45 m` `z_gt` / middle-station search bounds, `480+520` evaluation budget, and `sigma_edge` lower-bound pins (`rev3.md:63, :177, :182–201`).
- **`step3c` / `step3e` & `ER-17` audit (`rev3.md:39, :235–255`)**: Confirmed `+4.159 pp` (`0.182022 − 0.140435 = 0.041587`), controlled same-recipe 1-tail A/B (`2.92 → 2.68 px`, `2.080% → 1.995%`, `0.851% → 0.665%`), `check_coordinates.py#L24` (`BL=80` subtraction verified), Track A `23.62% → 23.81%` / `43.08% → 43.41%` (`wa 9x9 focus_drift[-1]`), and Track B 74-station tile `(5,7)` `[0.1425, 0.3144] → [0.1357, 0.3091]` / `0.3041 → 0.3080` / `0.00329 → 0.00332`, plus Table 6 bound annotations (`dN=0.30`, `ar=14.40/14.39`).
- **Dark 9-pt regression (`rev3.md:93`)**: Recomputed directly from `mla_leak_deep_forensics.json` (`Δt` WLS slope `+29.482 mADU/s`, intercept `3.093 mADU`; `t` WLS intercept `2.946 mADU`; 9-pt OLS `+29.248 mADU/s`, `3.122 mADU`).
- **Updated Figures & `errata.yaml`**: Visually inspected `fig4_unified_4d_and_blue_pla_audit.png` and `fig5_multistart_4d_and_lsf_channels.png`; verified `make_fig4.py` (`3-station subset / 4-station set`) and `make_fig5_deep_dive.py` (`EVEN15 + Black-6 Loss`, hollow `|u|=8` window-edge markers, `% of [-8,+8] Window Integral` labels), plus `errata.yaml` scan (`0` hits) and §9 script links (`rev3.md:278`).
