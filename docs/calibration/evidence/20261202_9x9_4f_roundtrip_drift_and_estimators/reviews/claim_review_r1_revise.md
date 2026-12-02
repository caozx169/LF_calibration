# Independent `claim-review` Report (R1): `20261202_9x9_4f_roundtrip_drift_and_estimators.md`

**Reviewer**: Independent zero-context `pro` subagent (`aad7dd10-8480-4ebb-8549-ce2bf38ccfec`)  
**Overall Verdict**: `REVISE`

## Summary of Findings Requiring Revision

1. **Missing `MANIFEST.json` & premature sign-off line**: `MANIFEST.json` did not yet exist in the curated evidence directory, and the top review block pre-claimed final claim-review completion.
2. **Causal wording in titles/headers (`AGENTS.md` naming rule)**: Main title and §4 headers attributed observations to `大气湍流时频特性` / `大气湍流特性` / `湍流衰减规律`; `L21` used `早期冷却监控`; `L108` used `热稳定本底`. Reword strictly to measured quantities (`高帧率视差波动时频特征`, `迁场后前 50 分钟早期抓拍`, `回顾性时间去趋势本底`).
3. **Hardware metadata & sample-range precision**: `all_stations_summary.json` records `zoom_pos = 23900`, `focus_pos = 32850` (not `33738`); `ST12–ST18` spans `80.0–29.5 m` (`ST12 = 79.967 m`, not `78–29.5 m`); `12/01` return is 25 shots across 14 distinct positions.
4. **Telemetry & drift-fit precision**: Do not compare `replay_fit` (`tau = 44.41 min`, `rms = 1.52 mpx`) directly against `published_source_fit.linear_rms_mpx` (`2.19 mpx`, whose exponential RMS was `1.61 mpx`); drop unarchived `26.4 / 27.6 °C` motor temperatures (`all_stations_summary.json` has constant `24.4 / 26.6 °C` over `ST01–ST30`); correct sensor temp trace (`1.8 -> 1.1 °C` before `ST01`, `1.1 -> 1.0 °C` at `ST19–ST30`, not `ST12–ST30`).
5. **Wall/transom width numbers**: `12/01` `prior_far` fitted mean width change is `+0.286%` (`r = +0.463`), not `+0.1%`; `transom_top` counts span `2578–2611` (`2591` only at `early_st01/early_tchk`).
6. **Falsified operational rule**: `< 0.0002 px` over `5–10 min` on fixed-wall width is falsified by `mla_microimage_73min.json` (`ST01 -> ST10`, `7.3 min`: `sx_sub` changed `-0.000006 px` while B1 kept drifting `-5.6 mpx`). Replace with direct stationary-landmark / far-board stabilization checks.
7. **Section 2 & Section 4 precision fixes**:
   - Note near 7 stations (`ST12–ST18`) B1 and all stations' 8 landmarks use 3-frame reference images rather than 15 s bursts.
   - Distinguish `r1` frozen `ST18` error (`-0.847 m`) vs `r2` 54-shot M2 ECC (`-0.846 m`), and `r2` unified-tensor OpenCV `4.13.0` M1 (`1.554 m`) vs `r1` raw TIFF replay (`1.555 m`).
   - Note Fig 1 legacy labels (`tau=43.5 min`, retrospective subplot, `27 Clean` = B1 ROI unflagged).
   - Distinguish GN (`+0.348..+0.448 mpx`) vs ECC (`mean +0.370 mpx, max +0.737 mpx`) for align-then-average; separate `r(D, gx) = -0.37..+0.34` from `r(D, gy) = -0.15..+0.14`; clarify log-log slope `-0.05 [-2.99, +2.89]` is on `clean6` (6 full bursts).
8. **Table 5.2 protocol alignment & numeric accuracy**:
   - Separate Astra 88-station table (showing BOTH `M2 零锚点` and `M2 + ST01 锚点`) from Local 87-station table (showing `M2 零锚点`, `M2 + ST01 锚点`, `M5 跨两日原始 / 按日对齐`, and `far5_mean_ms` explicitly as 5-station mean rather than median).
   - Fix `D_fft_unmix_61v` `M4 raw_far20` (`0.766 / 0.659 m`, not `0.770 / 0.660 m`) and runtime (`92.5 ms` is `45v`, `61v` unmeasured); fix `D_fft_bp_global_45v/37v` `M4 raw` and `M5` values explicitly.
9. **Mechanism & post-hoc pair-selection scoping**:
   - Qualify `21%–33%` (`c_nbr`) as single-station (`d1202_ST30`) template-regression weight pending optical ground truth; separate `beta_t` by method (`D_fft_unmix_61v: -0.172`, `D_unmix_4d_full_69v: -0.190`, `D_fft_unmix_69v: -0.157 mpx/min`); replace `热瞬态下` with `扫站慢漂过程中`.
   - Label the `(Fixed-Bright-Band ESF, Joint Fourier 49v)` 50/50 blend as post-hoc pair selection (`事后选对等权融合`), state its `M2 + ST01` anchor (`1.004 / 1.121 m`) and `M1` (`1.669 m`), and note `6.6 ms` includes paired old+new ESF.
