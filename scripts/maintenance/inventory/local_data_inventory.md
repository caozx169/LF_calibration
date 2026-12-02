# Local Untracked Data Inventory (`d:\BBNC\LF_calibration_v2`)

- **M1 Initial Scan (UTC)**: `2026-12-02T17:48:17Z`
- **Cross-Repo Reclassification (UTC)**: `2026-12-02T18:12:17Z`
- **Logical Reparse-Excluded Scan (UTC)**: `2026-12-02T18:10:00Z` (Astra Stage 1 verification, re-verified read-only)
- **Stage 2 Narrowed Dry-Run Verification (UTC)**: `2026-12-02T20:21:17Z` (`reorganize_local_data.py --root d:\BBNC\LF_calibration_v2 --dry-run`: `items=32`, `bytes=6,374,744,581` / `5.9369 GiB`, `files=883`, `conflicts=0`, `skipped_reparse=41`)
- **Units**: Binary GiB (`1 GiB = 1,073,741,824 B`) and exact bytes (`B`).

## 1. Root Volume Summary (Logical Sizes Excluding Directory Reparse Points)

| Root | Logical Bytes | Logical GiB | Logical Files | Tracked Files Excluded | Reparse Points Skipped | M1 Junction-Included Bytes |
|---|---:|---:|---:|---:|---|---|
| `runs/` | 230,303,714,067 | 214.49 | 58,714 | 0 | 4 dirs | 232,568,242,331 |
| `tmp/` | 27,083,109,616 | 25.22 | 14,743 | 0 | 0 | 27,083,102,565 |
| `scratch/` | 975,520,728 | 0.91 | 620 | 0 | 37 directory junctions under scratch/raw_20260604_valid/{checker,psf}/ (logical regular bytes = 0 B vs junction-followed 4,114,213,150 B) | 5,089,733,878 |
| `archive/` | 629,858,439 | 0.59 | 205 | 162 (297 post-merge) | 0 | 629,796,725 |
| `output/` | 86,850 | 0.00 | 2 | 1 (0 post-merge) | 0 | 86,850 |
| `outputs/` | 63,570,201 | 0.06 | 251 | 76 (77 post-merge) | 0 | 63,570,201 |

> **Astra `18:10Z` Logical-Size Note**: Earlier M1 scan followed Windows directory junctions inside `runs/mer3_7x7_20261116/aperture_series/remap_F{1.4,2,2.8}/source_raw`, `runs/presentation_demo/build/node_modules`, and 37 junctions under `scratch/raw_20260604_valid/{checker,psf}/`. Excluding reparse points yields `runs/` = **214.49 GiB** (`230,303,600,798 B`, `58,706` files), `tmp/` = **25.22 GiB** (`27,083,102,565 B`, `14,742` files), `scratch/` = **0.91 GiB** (`975,520,728 B`, `620` files; `scratch/raw_20260604_valid` has `0 B` logical regular files). `reorganize_local_data.py` strictly skips all junctions/reparse points.

## 2. Five-Tier Classification Summary (Top-Level Directories)

| Tier | Dirs | Total Bytes | Total GiB | Untracked Bytes | Files | Untracked Files |
|---|---:|---:|---:|---:|---:|---:|
| `SAFE_DELETE` | 13 | 663,262,679 | 0.62 | 641,491,660 | 278 | 243 |
| `CROSS_REPO_LFDISP_NL` | 10 | 26,083,490,628 | 24.29 | 26,083,490,628 | 13,640 | 13,640 |
| `MERGE_OR_RENAME` | 5 | 1,411,806,539 | 1.31 | 1,411,804,866 | 378 | 377 |
| `COLD_ARCHIVE` | 41 | 214,630,242,410 | 199.89 | 214,630,242,410 | 65,727 | 65,727 |
| `KEEP_IN_PLACE` | 49 | 22,638,092,468 | 21.08 | 22,612,779,106 | 3,174 | 2,972 |

## 3. Mandatory Protections & Surgical Carve-Outs

- **Git-tracked exclusions**: Pre-merge `master` (`c6ce6bd`): `archive/` (`162`), `outputs/` (`76`), `output/` (`1` PDF); Post-Commit-5 (`95e657f`): `archive/` (`297`), `outputs/` (`77`, including relocated `outputs/calibration-boards/checkerboard_1000x700mm_9x6_grid100mm.pdf`, SHA-256 `eeaf083eeb73b08cf1beb870c3c20957930f98c5348305ac360d24cc584d60cb`), `output/` (`0` tracked, `/output/` gitignored). Tracked files are NEVER moved or deleted by local data cleanup, and `--apply` / `build_plan()` fail closed if `git ls-files` fails.
- **Registry V2 dependencies (`79` total = `74` in `runs/` + `5` in `docs/calibration/evidence/`)**: The `74` V2 files in `runs/` consist of **`58` `.json` + `16` `.csv`** (`42,054,940 B` / `40.11 MiB`) across `runs/calibration/` (`73`) and `runs/mer3_7x7_20261012_center_validation/` (`1`); the `5` tracked docs V2 sources reside under `docs/calibration/evidence/<subdir>/` (moved from `experiments/<subdir>/` in `95e657f`). All 74 `runs/` files and their ancestor directories are strictly protected.
- **ER-16 (`runs/mars65_20261015_apertures/`)**: Entire directory tree protected (`63` files, `3,305,496,796 B` / `3.08 GiB`), containing **`50` Mono8 `.raw` files** (`10` each at `F2.8`, `F4`, `F5.6`, `F8`, `F16`).
- **`tmp/lfdisp_causes` (`COLD_ARCHIVE`) & diagnostic summary carve-out (`tmp/lfdisp_causes/summary_pred_old_new.txt`)**: Top-level `tmp/lfdisp_causes` is classified as `COLD_ARCHIVE` so all `59` `.py` analysis scripts (`analyze_causes.py`, `analyze_mask_validity.py`, `cloud_metric_proto.py`, etc.), `.md`/`.txt` summaries (including `summary_pred_old_new.txt` `4,425 B`, cited by `docs/pipeline/asset_contracts.md:77`, kept `KEEP_IN_PLACE`), JSON/JSONL, and plots (`260` files, `58,477,970 B`) are preserved. Only `8` verified binary cache targets (`636` `.tif`/`.npz`/`.pyc` files, `906,821,970 B`) inside `tmp/lfdisp_causes` are eligible for `SAFE_DELETE`.
- **`CROSS_REPO_LFDISP_NL` (`10` dirs, `26,083,490,628 B` / `24.29 GiB`, `13,640` files)**: Protected from `SAFE_DELETE`; includes `tmp/lfdisp_nlsynth/p2/dist_final.jpg` (`687,674 B`, sole local copy after Fit1 deletion), 7 `2026-11-29` external PBR/BRDF/mesh downloads (`dl_pbrt`, `dl_objaverse`, `dl_merl`, `mt_ext`, `dl_rii`, `dl_pb`, `dl_meta`), `tmp/mla13_artifact_ft_review`, and `tmp/nl_render_takeover`.
- **Active Nov 30–Dec 02 directories (`KEEP_IN_PLACE`) with 3 `.tar` carve-outs**: All Nov 30–Dec 02 directories remain `KEEP_IN_PLACE`, EXCEPT 3 exact `.tar` archives in `runs/20261201_dual_analysis/cache/` totaling **`4,826,419,200 B`** (`4.495 GiB`). Before marking them `SAFE_DELETE`, `build_plan()` verifies unpacked sibling directory existence and member path/size parity (`--apply` additionally verifies member SHA-256 parity), downgrading any missing or mismatched `.tar` to `KEEP_IN_PLACE`:
  - `runs/20261201_dual_analysis/cache/chunk1_white_atlas_lidar_meta.tar` (`179,097,600 B`, `chunk1/`, **`194/194`** verified)
  - `runs/20261201_dual_analysis/cache/chunk2_raw_rois_13x13.tar` (`2,385,899,520 B`, `chunk2_13x13/`, **`219/219`** verified)
  - `runs/20261201_dual_analysis/cache/chunk2_raw_rois_9x9.tar` (`2,261,422,080 B`, `chunk2_9x9/`, **`216/216`** verified)

## 4. `SAFE_DELETE` Candidates (Subject to Precedence & Carve-Outs)

| Target | Scope | Untracked Bytes | Notes |
|---|---|---:|---|
| `tmp/lfdisp_causes/zproj_maskvalid` | Verified binary `.tif` cache only | 670,098,000 | 213 `_z_proj.tif` files |
| `tmp/lfdisp_causes/objects/v4_pred_1222.npz` | Exact binary `.npz` cache file | 156,131,219 | 1 file |
| `tmp/lfdisp_causes/objects/seeds` | Verified binary `.npz` cache only | 77,034,297 | 55 `.npz` files |
| `tmp/lfdisp_causes/gt_inconsistent_masks` | Verified binary `.npz` cache only | 2,032,046 | 203 `.npz` files |
| `tmp/lfdisp_causes/objects/masks` | Verified binary `.npz` cache only | 608,511 | 55 `.npz` files |
| `tmp/lfdisp_causes/objects/final/masks` | Verified binary `.npz` cache only | 455,423 | 54 `.npz` files |
| `tmp/lfdisp_causes/objects/final_v2/masks` | Verified binary `.npz` cache only | 455,423 | 54 `.npz` files |
| `tmp/lfdisp_causes/objects/claim_review_tmp/__pycache__` | Python bytecode cache | 7,051 | 1 `.pyc` file |
| `tmp/mer3_20261116_check` | Full directory (unreferenced tmp/scratch) | 32,641,080 | 36 total files |
| `tmp/lfdisp_research` | Full directory (unreferenced tmp/scratch) | 1,294,747 | 6 total files |
| `tmp/a1003_disk_20261125` | Full directory (unreferenced tmp/scratch) | 126,008 | 8 total files |
| `tmp/pytest_mer3_timeseries_final` | Full directory (unreferenced tmp/scratch) | 68,127 | 43 total files |
| `tmp/pytest_mer3_timeseries_v2` | Full directory (unreferenced tmp/scratch) | 68,103 | 43 total files |
| `tmp/pytest_mer3_timeseries_v3` | Full directory (unreferenced tmp/scratch) | 68,103 | 43 total files |
| `tmp/pytest_mer3_timeseries` | Full directory (unreferenced tmp/scratch) | 40,466 | 26 total files |
| `tmp/mer3_warm_raw_reference` | Full directory (unreferenced tmp/scratch) | 5,363 | 1 total files |
| `scratch/agy_real_center_visual_qa` | Full directory (unreferenced tmp/scratch) | 0 | 0 total files |
| `scratch/slope_20251222_white` | Full directory (unreferenced tmp/scratch) | 0 | 0 total files |
| `archive/diagnostics_202605` | Unprotected untracked files only (preserve git-tracked files) | 518,124,914 | 19 total files |
| `archive/debug_probes_202605` | Unprotected untracked files only (preserve git-tracked files) | 88,927,656 | 29 total files |
| `archive/pointboard_probe` | Unprotected untracked files only (preserve git-tracked files) | 127,093 | 24 total files |
| `runs/20261201_dual_analysis/cache/chunk1_white_atlas_lidar_meta.tar` | Exact `.tar` file carve-out | 179,097,600 | Verified against `chunk1/` (194/194) |
| `runs/20261201_dual_analysis/cache/chunk2_raw_rois_13x13.tar` | Exact `.tar` file carve-out | 2,385,899,520 | Verified against `chunk2_13x13/` (219/219) |
| `runs/20261201_dual_analysis/cache/chunk2_raw_rois_9x9.tar` | Exact `.tar` file carve-out | 2,261,422,080 | Verified against `chunk2_9x9/` (216/216) |

## 5. `CROSS_REPO_LFDISP_NL` Groups (`10` Directories)

| Group | Members | Bytes | Files | Action |
|---|---|---:|---:|---|
| `group_1_lfdisp_nlsynth` | `tmp/lfdisp_nlsynth` | 139,625,100 | 969 | Preserve and migrate to D:\BBNC\LFdisp_nl (or cold archive after verifying remote Fit1 sync); DO NOT delete tmp/lfdisp_nlsynth/p2/dist_final.jpg. |
| `group_2_external_downloads` | `tmp/dl_pbrt`, `tmp/dl_objaverse`, `tmp/dl_merl`, `tmp/mt_ext`, `tmp/dl_rii`, `tmp/dl_pb`, `tmp/dl_meta` | 25,940,694,978 | 12,564 | Reclassify to CROSS_REPO_LFDISP_NL; verify Fit1 /data/czx/LFdisp-scratch/nl_render/assets/ext/ parity before moving to LFdisp_nl cold storage or deleting local staging copies. |
| `group_3_mla13_artifact_ft_review` | `tmp/mla13_artifact_ft_review` | 2,256,016 | 86 | Reclassify to CROSS_REPO_LFDISP_NL per user directive; verify against Fit1/A1003 LFdisp_mla13_ft & LF_calibration_v2 13x13 evidence before archiving. |
| `group_4_nl_render_takeover` | `tmp/nl_render_takeover` | 914,534 | 21 | Reclassify to CROSS_REPO_LFDISP_NL; merge unique review briefs (astra_held_*.md) and preview sheets (sheets/*.jpg) into D:\BBNC\LFdisp_nl or archive. |

## 6. `MERGE_OR_RENAME` (`5` Directories)

| Path | Bytes | Files | Notes |
|---|---:|---:|---|
| `runs/mer3_20261015` | 710,659,336 | 98 | Untracked: 710,659,336 B |
| `runs/mer3_20261015_2` | 666,689,193 | 117 | Untracked: 666,689,193 B |
| `output/pdf` | 86,850 | 2 | Untracked: 85,177 B |
| `outputs/p16gen2_color_20261110` | 28,100,574 | 103 | Untracked: 28,100,574 B |
| `outputs/01a16264-7c8a-7332-91f1-e96782515731` | 6,270,586 | 58 | Untracked: 6,270,586 B |

## 7. `COLD_ARCHIVE` (`41` Directories — Top 16 by Size)

| Path | M1 Raw Bytes | Files | Notes |
|---|---:|---:|---|
| `runs/calibration` | 176,713,810,212 | 50,947 | Contains 73 of 74 V2 registry files (must stay / protect ancestors) |
| `runs/20261020_recalibration` | 11,523,145,892 | 259 |  |
| `runs/mer3_white_timeseries_20261116` | 6,805,676,505 | 501 |  |
| `runs/mer3_7x7_20261116` | 4,646,405,692 | 687 | Logical excl. junctions: 2,719,234,172 B (592 files) |
| `runs/mer3_7x7_20261010` | 3,353,483,658 | 87 |  |
| `runs/20261019_circle_disparity` | 2,820,200,274 | 565 |  |
| `tmp/lfdisp_causes` | 965,299,940 | 896 | Preserves 59 `.py` scripts, `.md`/`.txt` summaries (incl. `summary_pred_old_new.txt`), JSON/JSONL, plots; 8 binary cache items (`906,821,970 B` / `636` files) staged by `SAFE_DELETE` |
| `runs/mer3_7x7_20261110` | 905,588,763 | 349 |  |
| `runs/presentation_demo` | 595,321,788 | 8,592 | Logical excl. node_modules junction: 253,798,753 B (64 files) |
| `runs/mer3_7x7_20261012_batch` | 522,721,470 | 140 |  |
| `runs/lf_synth_viewer` | 274,201,916 | 1,526 |  |
| `runs/mer3_7x7_20261012_pupil_mask` | 163,618,177 | 13 |  |
| `runs/mer3_7x7_20261012_aperture` | 143,238,053 | 15 |  |
| `runs/20261020_live_validation` | 66,476,486 | 14 |  |
| `runs/20261022_13x13_mla_reanalysis` | 23,321,989 | 99 |  |
| `runs/20261022_13x13_evidence_audit` | 10,041,779 | 7 |  |

## 8. Execution Policy

Use `scripts/maintenance/reorganize_local_data.py` (defaults to `--dry-run`, mutually exclusive with `--apply`/`--status`/`--restore`/`--purge-expired`). Staging requires explicit `--apply --confirm-stage`, acquires `.reorganize.lock`, uses write-ahead incremental `TRASH_MANIFEST.json` persistence, enforces fail-closed `git ls-files`, validates reconstructed `(root, rel_path)` / `(payload, rel_path)` boundaries and full ancestor reparse-point checks across apply/restore/purge, and moves targets via same-volume `os.replace` into `D:\BBNC\_trash_staging\20261202\`.
