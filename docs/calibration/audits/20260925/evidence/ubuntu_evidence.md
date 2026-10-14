# Ubuntu LF calibration inventory and evidence map

Collected 2026-09-25 from `ssh Ubuntu:/home/caozx/LFdisp_deploy`. This is a read-only file/metadata audit: no camera, robot, model inference, or calibration was started. Canonical remote assets and private memory were not changed.

Machine-readable ledger: `ubuntu_inventory.json`. Reproduction scanner: `scan_ubuntu_inventory.py` (run on the remote conda interpreter over stdin, emits JSON only). The ledger includes exact per-session image references, existence checks, native PNG header counts, result metadata, asset paths and source references. It is not a decoded-image quality audit or proof that every capture is an independent pose.

## Scope and counts

- 21 LF calibration/checkerboard/white/hand-eye/diagnostic session directories; 14 contain full-sensor RAW PNGs.
- **673 full-sensor PNG files, 7000×9344**, confirmed by reading PNG headers, not inferred from filename count. 643 are in checkerboard/hand-eye/scan batches; 30 belong to the white-board optical batch.
- All 673 declared image references in these populated session manifests exist. Session data can still be corrupt or poor quality; images were not decoded.
- 7 additional PNGs inside `camera_lf_calib_20260704_1520/raw` are small auxiliary images (six 756×924, one 1890×1764); they are excluded from the 673 count.
- No `.mpdat` files were found anywhere inside these 21 session trees. This establishes no local structured-light container, **not** absence of external SL pairing. All external pairing stays unknown until cross-host sample keys are reconciled.
- Another 617 session directory names/purposes are retained in `other_session_scope_index`; they primarily represent manipulation and D435 work. The LF ledger is not a count of the entire robot/D435 research corpus.
- One rig family (`assets/rigs/20260526_2`), two field-offset ZIP research archives, retained field-v2 JSON series, and 105mm RealFT probe result metadata are inventoried.

## Acquisition batches

All paths below start at `/home/caozx/LFdisp_deploy/data/sessions/`. `N` counts native sensor PNGs. Board size is taken from session or associated calibration metadata and explicit correction records, never copied from the current rig.

| Session | N | Board square | Role and retained evidence |
|---|---:|---:|---|
| `20260620_handeye_v1` | 21 | 20 mm | Migrated Piper hand-eye; K/D alternatives; full and partial PnP field runs; old depth evaluation reference. |
| `20260625_handeye_v2` | 24 | 20 mm | Migrated raw hand-eye batch; no session-local calibration result found in this audit. |
| `calib_checker_20260701_153457` | 31 | 20 mm | Hand-eye old-K/reestimated-K comparison and 0710 branch-resolved reprocessing. |
| `camera_lf_calib_20260703_141650` | 155 | **25 mm corrected** | Center K144 accepted, cross5 field143 accepted; original 37-view field135; cross-session model and fixed-PnP evaluation sources. |
| `camera_lf_calib_20260704_1520` | 100 | **25 mm corrected** | Cross5 field95 accepted, original field91; dense/model/geometry/field-v2 diagnostics. Seven small raw-folder extras excluded. |
| `camera_lf_calib_20260704_2030` | 30 | N/A | Whiteboard/MLA lattice/flat-field/bad-mask optical batch, not a metric chessboard acquisition. |
| `calib_checker_20260709_234312` | 100 | 20 mm | Separate real 20mm session; K95 accepted, field95; hand-eye branch analysis and cross-session model residual tests. Also stores evaluations of 0704 25mm data, which are not contradictory board records. |
| `camera_lf_calib_20260715_225107` | 0 | unknown | Empty initialized session, not a calibration measurement. |
| `camera_lf_calib_20260715_230357` | 0 | unknown | Empty initialized session. |
| `flexiv_handeye_20260811_173648` | 81 | 15 mm | Refocus0812 calibration source; K66 and field68 accepted. |
| `flexiv_handeye_recalib_20260812_205600` | 11 | 15 mm | Hand-eye recalibration and LF model-versus-plane validation. |
| `daheng_holegrid_fix_20260824_205015` | 0 | hole grid | Hand-eye correction analysis, no sensor images under a raw tree found. |
| `flexiv_handeye_sweep_src_20260824` | 0 | unknown | Source/planning placeholder, no raw or computed result found. |
| `flexiv_handeye_replay_20260824_210626` | 11 | 15 mm | Replay; source of selected0824 K/D and hand-eye, retained prefield view/coef observations. |
| `flexiv_lf_checkerboard_corrected_20260824` | 12 | 15 mm | Corrected replay; no-field versus0812-field geometry coefficient fits. |
| `flexiv_xy_checkerboard_fov_yaw_20260825` | 14 | 15 mm | XY/FOV/yaw grid-spacing evaluation, field on/off. |
| `flexiv_xyz_checkerboard_scan_20260825_163029` | 62 | 15 mm | 62 saved records; analysis uses60, accepts53. Preserve all three denominators. |
| `checker_105mm_20260916_190312` | 0 | 15 mm declared | Empty setup; does not establish that0916 actual board was15mm. |
| `checker_105mm_20260916_192028` | 0 | 20 mm declared | Empty setup; does not establish that0916 actual board was20mm. |
| `checker_105mm_20260916_192035` | 21 | **25 mm** | Actual105mm batch. K21/model21 accepted, field17. Source for selected0916 LF geometry and model coefficient. |
| `lf_v6_corner_cross5x5_20260709` | 0 | mixed by source | Derived result container, not an additional raw acquisition. |

Each populated session records the same Daheng `MARS-6500-18GTM-TF` / `CFR24070002` where camera metadata is present. Lens is explicitly105mm for the0916 named batch. The0710 historical handoff describes the then-target family as50mm; **do not infer every earlier/later session's exact lens/focus from this description**. Focus, camera pose, and optical state need per-batch lineage.

## Board-size correction and historical validity

`docs/calibration/lf_camera_accuracy_robustness_fable_handoff_20260710.md:191-211` records that0703/0704 were initially treated as20mm but are25mm. Those old outputs remain retained for history, not current cross-asset ranking. The0710 reruns with25mm and `field_offset_cross5x5_20260709` are the valid comparison lineage.

0709 is a separate20mm session; 0824/0825 are15mm; actual0916 is25mm. Folder-level globbing for `square_mm` mixes own captures and stored cross-evaluations, so the result's `data_dirs`/source label must travel with each board dimension. The empty0916 15mm and20mm startup manifests must not be counted as captured datasets or evidence of a size error in the21-frame25mm batch.

## K/D, field, coefficient and model lineage

| Source/calibration | Accepted field samples | PnP corner depth support | Runtime geometry a, c | Retained status |
|---|---:|---:|---:|---|
| June20 full PnP field | 21 | 671.3–983.6 mm | 3257.3933, −3.362886 | Legacy migrated reference; partial3/6 sample checks also retained. |
| July03 cross5 | 143 | 655.7–1464.2 mm | 3384.1920, −3.545914 | Historical candidate and cross-eval asset. |
| July04 cross5 | 95 | 515.6–1483.7 mm | 3241.2209, −3.362640 | Preferred0710 candidate; not proof of current deployment selection. |
| July09 current | 95 | 602.7–1345.9 mm | 3548.0234, −3.764190 | Separate20mm session and transfer experiments. |
| August11/12 refocus | 68 | 522.7–885.2 mm | 3500.5420, −4.162956 | Retained refocus lineage; K66/81 accepted. |
| September16 105mm | 17 | 1659.5–2216.1 mm | 15271.9934, −7.935117 | Selected LF geometry; K/modelcoef use21 samples. |

Ranges are **existing summaries' fitted/support corner depths**, not a new scan of FOV×depth×tilt coverage. Full coverage and held-out pose independence remain unknown. JSON records preserve source summary and evidence line information.

For0916:

- K/D result `assets/rigs/20260526_2/lf_geometry/camera_intrinsics_105mm_20260916.json`: fx4151.9077, fy4154.9275, cx593.8360, cy371.9016; selected distortion model `none` (all D=0); reprojection RMS0.0952393px;21/21 K samples retained.
- Field summary `.../field_calibration_pnp_summary_105mm_20260916.json`:17 samples,1496 corners,4×3 blocks, no fallback; center residual0.060813, median block RMS0.178544, max0.335997. `source_field_calibration` points to retained `field_calibration_photometric.mat`; actual fit views use `extract_prefield_float` and do not apply existing field offset.
- Model coefficient `.../coef_model_disp_105mm_20260916.json`: `a=15940.2777717,b=0,c=-8.313801269`;1848 corners, fit label and eval label both0916; in-sample corner depth MAE10.4122mm, RMSE14.7076mm, P95abs28.2004mm against PnP. This is **not held-out external SL accuracy**.
- Provenance `data/sessions/checker_105mm_20260916_192035/derived/lf_calibration/corner_eval_0916/summary.json.inputs`: checkpoint/config/runtime are `assets/models/lfdisp_v6_pretrain_version_4`;21 samples,1848 corners, PnP depth1615.2–2216.1mm. The wider lower bound than field is expected because field retained only17 samples.

### Current manifest requires route-aware interpretation

`assets/rigs/20260526_2/manifest.yaml` is the current file authority, while root `STATUS.md:3-5` explicitly says it is a historical0710 snapshot.

- Manifest lines8-23 select0824 primary center K/D and hand-eye; that K has fx1931.9252/fy1931.0086 and nonzero D, from11 replay poses.
- Manifest lines46-68 select0916 105mm modelcoef, field/geometrycoef and a dedicated0916 calibration-input K/D.
- Manifest lines72-76 still declare a **V5 checkpoint/config**, whereas the0916 modelcoef provenance names **V6-pretrain-v4**. These are different ordinary checkpoint files (V5 126227054bytes, V6 126287266bytes), not symlinks to one file.

This is a concrete lineage/routing discrepancy to carry into the unified evidence map. It does **not** by itself prove which model/K a particular already-run viewer used: a command-line override or dedicated runtime can select another bundle. Never call this manifest one atomically consistent105mm bundle without inspecting that entrypoint's resolution. No asset was edited during this audit.

## Reusable implementations and completed evidence

| Family | Source/results | Completed contribution and limit |
|---|---|---|
| Center K + hand-eye | `apps/calibrate_rig/camera_handeye.py:252-260,416-440`; `src/lfdisp/calibration/camera_handeye/solver.py:176-213` | Board branch resolution, K policy, outliers, two-SE3 robust handeye refinement. Handeye refine fixes observed PnP poses; not a joint K/field/coef fit. |
| PnP field + geometry/model coef | `apps/calibrate_rig/lf_field_offset.py`, `lf_disp_depth.py`, `lf_model_coef.py` | Mature center-fit/other-block-fixed-coef route, cross5 support, per-depth-bin rejection; neural disparity coefficient kept distinct from geometry coefficient. |
| Fixed PnP evaluation | `apps/calibrate_rig/lf_v6_fixed_pnp_reproject.py:1-6,118-185` | Reprojects retained metric points to common K/D/PnP; excludes moving-reference confounding for0703/0704 comparison. |
| LF model geometry metrics | `apps/calibrate_rig/lf_v6_corner_eval.py`, `lf_depth_eval.py` | Raw/model disparity, corner/dense/plane/normal/edge metrics plus cross-eval; these are model-chain metrics, not all pure calibration metrics. |
| White/MLA frontend | `apps/calibrate_rig/lf_white_lattice_calibrate.py`;0704_2030 `derived/white_lattice_calibration/summary.json:16-75` | Mean white, template centers, affine lattice, occupancy and badmask references; summary mean-white shape7000×9344,775×1035 lattice groups,802058 valid centers. |
| Depth-free field/gauge |0704 `derived/depth_eval_v6_pretrain_v4_diagnostics/depth_free_field_offset_gauge/diagnostic_report.md:3-27` | Multi-view EPI latent disparity and gauge decomposition; PnP is diagnostic only. Includes NPZ outputs and per-block/depth/view CSV. |
| Internal chessboard edge/corner grayscale refinement + joint bundle | `data/field_offset_v2_final.zip` → `code/measurement.py`, `realviews.py`, `bundle.py`, `gauge.py`, `diagnostics.py`, runners | Real implemented erf edge-profile fitting, two-edge-family corner refinement, latent corner+edge bundle, IRLS/gauge/weight sweeps;49 archive entries preserve code and evidence. Distinct from a dense full-image PnP-plane photometric warp optimizer, which this audit did not locate. |
| FOV/metric grid tests | `tools/diagnostics/analyze_lf_checkerboard_spacing.py:137-179,221-305`;0825 XY/XYZ summaries | Model depth sampled near corners, undistorted rays, true3D adjacent distances; field on/off and position/yaw/depth variants. |
| Learned model/domain transfer | `data/experiments/v6realft_105mm_ood_probe/` | Modelcoef/eval summaries for pretrain versus105mm RealFT and training/deployment runtime sources; separate learned-model transfer from pure geometry claims. |

## Results that should not be rediscovered from scratch

1. Depth-free0704 EPI RMS0.1385→0.1184(stored)→0.1142(coef-free), yet latent-disparity/1Z global error0.0928 versus block-offset0.0653: internal EPI consistency does not fix metric gauge. Diagnostic report cited above, lines7-27.
2. **Final field-v2 status wins over earlier amended narrative**. ZIP `STATUS.md:15-23`: full-scale axis-aligned local-axis refinement,97.8% coverage285K/292K observations, worsened D1global0.0926→0.3103 and field RMS0.0546→0.4676. A true local grid/spline-axis estimator was still needed before deployment.
3. ZIP `STATUS.md:25-50`: same-convention1476-edge bundle edgeD2=0.096 versus corner0.103; near0.108 versus0.128; dropping8 radius4 views improved D1 by2–5.5%. Interesting evidence, **joint field/z0_b deployment still not accepted**. Cannot conclude edge is useless, q/centers is excluded, or D6 equals physical field.
4. `data/sessions/lf_v6_corner_cross5x5_20260709/slope_root_cause_20260710/report.md:7-14,43-64`: fixed-PnP0704→0703 ZRMSE12.39mm; per-frame offset oracle2.81mm but normal2.42°; per-frame plane oracle1.51mm. Smooth field/depth-dependent slope remained; oracle is not deployable runtime correction.
5.0709 `derived/cross_session_residual_analysis_20260710/lf_cross_session_residual_analysis.md:3-31`: refitted0709 field vs active paired improvement−0.033mm (bootstrap95%CI−0.296…0.248). UV/depth correction improved in-session7.12→5.13mm but worsened0709→0704 transfer16.05→26.12mm. More flexible fitting is not established generalization.
6.0825 XY/yaw14-frame15mm grid: horizontal14.857mm(−0.95%), vertical14.463mm(−3.58%). XYZ53 accepted: field horizontal14.915mm(−0.567%), vertical14.664mm(−2.237%); no-field vertical13.506mm(−9.958%). This is prior anisotropic whole-chain scale evidence, not SL-grounded calibration accuracy.
7.0812 model-plane validation `.../checkerboard_plane_validation_summary.json:2-6`: centered P95 median2.998mm, normal2.022°, planarity RMS median0.738mm. Centering/plane-fit metrics must not be labeled absoluteZ accuracy.

## Explicit unknowns for a unified validation map

- External SL pairing for these Ubuntu raw sessions; no `.mpdat` inside them is not proof no paired acquisition happened elsewhere.
- Exact lens/focus/temperature and optical-state continuity for older batches; rig ID alone is inadequate.
- Independent physical grid metrology and board flatness; metadata records intended dimensions, not traceable dimensional certification.
- Full FOV×depth×tilt coverage and leave-whole-pose/session-out tests for0916; current summaries only expose ranges/sample counts and in-sample modelcoef evaluation.
- Runtime selection for each UI/CLI relative to manifest's mixed0824 K/handeye,0916 field/modelcoef and V5 default checkpoint. Resolve command/config imports before scoring a bundle.
- Whether retained photometric MAT originated in the Windows structured-light project, another snapshot, or an earlier pure-checker implementation: manifest references alone do not establish provenance.
- Dense plane/patch photometric optimizer source outside the reviewed deploy paths/ZIPs; not found in this audit, not declared nonexistent.
- Pixel decoding/integrity, capture duplicates, physical pose independence and cross-machine content equivalence. Only filenames, headers, JSON and source files were read; no full hashes, reprojections, calibration or inference reruns were performed.

For future scoring, preserve one row per source capture and one row per evaluated bundle. Bundle keys should include optical asset family, K/D, field, geometry coefficient, model checkpoint/source, model-specific coefficient, crop/view convention and reference provenance. Separate fitting residual, same-session validation, whole-pose/session holdout, and independent SL/metric validation; keep invalid20mm interpretations and empty startup sessions out of current ranks.
