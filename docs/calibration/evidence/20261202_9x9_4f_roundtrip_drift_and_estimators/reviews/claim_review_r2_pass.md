# Independent `claim-review` R2 Verification: `20261202_9x9_4f_roundtrip_drift_and_estimators.md`

**Reviewer**: Independent zero-context `pro` subagent (`aad7dd10-8480-4ebb-8549-ce2bf38ccfec`)  
**Overall Verdict**: `PASS`

All 14 items from R1 have been verified as resolved in the revised report (`L1–L158`), all relative links and `MANIFEST.json` (byte sizes and SHA-256 hashes) verify with zero mismatches, `reproduce_summary_checks.py` passes, and `errata_check.py` reports `0` uncited hits.

## Resolution Verification

1. **Manifest, Links & Review Metadata**: `MANIFEST.json` verified (0 missing, 0 hash/byte mismatches); all relative markdown links resolve; zero prose exclamation marks.
2. **Observable-Order & Naming Compliance**: Causal titles/headers replaced with measured observables (`高帧率视差波动时频特征`, `短时随机波动`, `迁场后前 50 分钟早期抓拍`, `回顾性时间去趋势本底`).
3. **Hardware Metadata & Sample Boundaries**: Reconciled `zoom_pos = 23900 / focus_pos = 32850`; fixed `ST12–ST18` to `80.0–29.5 m`; clarified 25 return captures across 14 positions; separated `OpenCV 4.13.0` unified-tensor M1 (`1.554 m`) vs Round 1 TIFF replay (`1.555 m`) and `ST18` `r1` (`-0.847 m`) vs `r2` (`-0.846 m`); updated Fig 1 caption and Table 1 reference-frame scope.
4. **Drift, Telemetry & Width Controls**: Separated `replay_fit` (`tau = 44.41 min, RMS 1.52 mpx`) vs `published_source_fit` (`tau = 43.48 min`, exp `1.61 mpx` vs linear `2.19 mpx`); corrected sensor/motor telemetry; fixed `12/01` `prior_far` width change (`+0.286%`, `r = +0.463`) and `transom_top` counts (`2578–2611`); replaced falsified `< 0.0002 px` readiness rule with `ST01->ST10` flat-wall counterexample and direct landmark/board monitoring.
5. **High-Frame-Rate Bursts**: Separated GN vs ECC align-then-average shifts, `r(D, gx)` vs `r(D, gy)`, and `clean6` log-log slope vs 20 sampled stations.
6. **Table 2a / 2b, Unmixing & Post-Hoc Blend**: Every cell in Table 2a and Table 2b plus footnote timings (`far5_mean_ms` and `all10_median_ms`) verified programmatically against archived JSONs; `21%–33%` scoped as single-station regression weight; `beta_t` separated by method (`-0.190 / -0.172 / -0.157 mpx/min`); post-hoc 50/50 blend labeled with balanced `M1` and `M2 + ST01` boundaries.

## Non-Blocking Landing Polishes Applied

1. Reworded `L143` to `但零锚点跨日线性 RMSE 达 1.354 m（均值偏置 −1.144 m）`.
2. Updated top review box to `R2 终验通过（PASS）` and synced into `docs/calibration/README.md`, `experiments/README.md`, `changelog.md`, and `motorized_rig_manual.md`.
