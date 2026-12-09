# Repository Refactor Summary (`refactor/repo-cleanup`)

> **Status (2026-12-06): record of a finished refactor.** `refactor/repo-cleanup` is merged; the branch and its worktree have been removed, and the main line is now `main`. Items below that were pending when this was written (review sign-offs, the fast-forward merge) are not re-verified here.

- **Branch**: `refactor/repo-cleanup` (worktree `D:\BBNC\LF_calibration_v2_refactor`)
- **Base / Merge Anchor**: Started at `5d6effd`; merged `pre-refactor-merge-20261202` (`c6ce6bd`) at `cf13d31`
- **Shared Runtime Package**: `lf_common` (`0.1.0`) via `pyproject.toml`
- **Python Environment**: `C:\Users\Admin\.conda\envs\soap\python.exe` (`LF_PYTHON`, `PYTHONUTF8=1`)

## 1. Commit-by-Commit Inventory and Rollback Map

| Order | Commit | Subject | Diff Stat | Key Scope | Rollback Guidance |
|---|---|---|---|---|---|
| 1 | `5536651` | `chore: add inventory, local data staging tool, and branch validation hygiene` | `12 files, +47079/-6` | Added `.gitignore` cache rules, `pyproject.toml` (`testpaths = ["tests"]`), branch-usable flags on `errata_check.py` / `doc_state_check.py`, `scripts/maintenance/reorganize_local_data.py`, `scripts/maintenance/inventory/*`, and maintenance/validation tests. | Independent; safe to revert if no downstream inventory consumers remain. |
| 2 | `b015cf5` | `feat(lf_common): add shared io, rig, camera, viewer base library and unit tests` | `13 files, +4121/-0` | Added `lf_common/{__init__,camera,rig,viewer,io}.py`, `lf_common/static/viewer_common.{css,js}`, package discovery in `pyproject.toml`, and 28 unit/packaging tests. | Must NOT be reverted before reverting `e2526a1` and `62f783e` (`scripts/tools/` callers). |
| 3 | `cf13d31` | `Merge tag 'pre-refactor-merge-20261202' into refactor/repo-cleanup` | `137 files, +390715/-36` | Fast-included `385e38d`, `cb95fae`, `0b1845c`, `c6ce6bd` from `master`: governance (`AGENTS.md`, `errata.md`, `errata.yaml`, `motorized_rig_manual.md`, `rig_layout.yaml`), 4 12/01–02 reports + evidence packs, and 16 `12/01–02` `scripts/tools/` files (`15 .py + 1 .html`). | Merge commit; rollback whole branch via `git reset --hard pre-refactor-merge-20261202`. |
| 4 | `e2526a1` | `refactor(tools): extend lf_common and migrate base 5d6effd viewers and rig tools` | `17 files, +1916/-2104` | Extended `lf_common/{camera,io,viewer}` (pacing, framerate-limit opt-out, GigE LLA `force_ip`, query parsing) and migrated 13 base tools (`rig_control.py`, `calibrate_rig_limits.py`, `lf_lidar_viewer.py`, `fov_lidar_viewer.py`, `mars_white_timeseries_viewer.py`, `circle_depth_viewer.py`, and 7 capture scripts) + added `test_migrated_tools_smoke.py`. | Revert together with or after `62f783e`, before `b015cf5`. |
| 5 | `62f783e` | `refactor(tools): migrate 12/01-02 viewers & capture tools onto lf_common + regression tests` | `13 files, +2327/-2161` | Migrated 11 `12/01–02` scripts (`b1_9x9_ranging_viewer.py`, `lf_fast_station_viewer.py`, `lf_turbulence_viewer.py`, `pupil_cards_viewer.py`, `rgb_pupil_viewer.py`, `capture_dark_and_leak_check.py`, `capture_pupil_cards.py`, `capture_pupil_edge_sweep.py`, `capture_rgb_pupil_white.py`, `fit_b1_9x9_calib.py`, `lf_turbulence_core.py`) onto `lf_common` + added `test_1201_1202_tools_smoke.py`. | Revert before `e2526a1` / `b015cf5`. |
| 6 | `87838a3` | `chore(repo): archive legacy scripts, remove redundant files, unify outputs/, update .gitignore` | `159 files, +182/-904` | Archived 135 legacy scripts across 9 `archive/*` subdirectories, deleted 8 obsolete/redundant tracked scripts, relocated `output/pdf/checkerboard_1000x700mm_9x6_grid100mm.pdf` to `outputs/calibration-boards/` (SHA-256 `eeaf083...`), updated all doc/test/errata links, and added `/output/` to `.gitignore`. | Self-contained path+link commit; single-commit `git revert` restores prior layout. |
| 7 | `95e657f` | `docs(calibration): migrate 11 legacy experiments subdirs to evidence and sync links/pipeline docs` | `222 files, +1281/-1248` | Moved 11 Sept–Oct `docs/calibration/experiments/<subdir>/` directories into `docs/calibration/evidence/<subdir>/` and atomically updated 11 parent reports, `evidence.yaml`, `results.yaml`, `coverage_matrix.json`, `docs/pipeline/dataset_processing_flows.md`, `README.md`, audits, and `scripts/calibration_validation/` callers. | Self-contained doc+validator migration; single-commit `git revert` restores prior layout. |
| 8 | `e81195b` | `docs(handoff): refresh post-merge inventories and add REFACTOR_SUMMARY.md & MERGE_PLAYBOOK.md` | `7 files, +15744/-11851` | Refreshed `scripts/maintenance/inventory/{scripts_inventory.json,scripts_ref_graph.md,local_data_inventory.json,local_data_inventory.md}`, updated `reorganize_local_data.py` (`outputs/calibration-boards`), and added `REFACTOR_SUMMARY.md` and `MERGE_PLAYBOOK.md`. | Documentation and inventory only; zero runtime code dependency. |
| 9 | `3320170` | `fix(runtime,maintenance): resolve Stage 2 audit blockers in lf_common, tools, and data cleanup` | `18 files, +2621/-303` | Resolved Stage 2 Round 2 findings: real GalaxySDK int enums (`MONO12=0x01100005`, `NEWEST_ONLY=3`), `PixelFormat` readback, `GALAXY_GENICAM_ROOT` auto-resolution, strict multi-MARS fail-fast & SN binding (`--sn`/`--mla-block`/`cfg["camera"]`), self-contained `lf_common/circle_target.py` (`TargetMeter`), `EAFGetTemp` non-zero `rc` check, `_NEUV_DLL_HANDLES` retention, `configs/sample_lists/*.txt` wheel data, and `reorganize_local_data.py` WAL/lock/CLI-exclusion/fail-closed-git/path-reconstruction/narrowed-`SAFE_DELETE` + `.tar` parity + 16 new tests. | Self-contained Stage 2 remediation; revert before Commit 8 (`docs(handoff)`) if rolling back Stage 2 fixes. |
| 10 | `7b573b8` | `docs(handoff): sync summaries, playbook, and inventories after Stage 2 fixes` | `6 files, +368/-167` | Refreshed `scripts/maintenance/inventory/{scripts_inventory.json,scripts_ref_graph.md,local_data_inventory.json,local_data_inventory.md}` and synced `REFACTOR_SUMMARY.md` and `MERGE_PLAYBOOK.md` with `3320170`. | Documentation and inventory only; zero runtime code dependency. |
| 11 | `ac6a335` | `fix(runtime,maintenance): resolve Stage 2 Round 3 P1 blockers and sync summary` | `5 files, +476/-42` | Replaced `O_EXCL` lockfile with OS kernel process-scoped lock (`msvcrt.locking` / `fcntl.flock` on `.reorganize.lock`), added pre-delete `purging` WAL state + reconciliation in `reorganize_local_data.py`, enforced mandatory `PixelFormat` implementation + readback in `configure_mars_mono12()`, added 4 regression tests (`138` total), and updated `REFACTOR_SUMMARY.md`. | Self-contained Stage 2 Round 3 P1 remediation; revert before `7b573b8` if rolling back R3 fixes. |
| 12 | Commit 12 (Stage 2 R4 fix) | `fix(maintenance): preserve interrupted purging state and block partial restore` | `See git show --stat HEAD` | Kept interrupted `"purging"` entries with existing `staged_path` in `"purging"` (never reverting to `"staged"`), surfaced `purge_incomplete` in `get_status()`/`pending_anomalies` without counting them as healthy staged bytes/counts, blocked `restore_items()` from restoring or logging `"restored"` for partial `"purging"` entries while preserving healthy sibling `"staged"` restoration, allowed `--purge-expired` (`--confirm-purge`) to resume interrupted `"purging"` cleanup, added 2 regression tests (`140` total), and synced `REFACTOR_SUMMARY.md`. | Self-contained Stage 2 Round 4 P1 remediation; revert before `ac6a335` if rolling back R4 fix. |

### Exact Deletions and Archival Breakdown in `87838a3`

- **Deleted (`8` tracked files)**:
  - `scripts/launchers/preprocess_checkforcalib_1222.py`
  - `scripts/tools/apply_circle_model_20m.py`
  - `scripts/tools/extract_circle_roi_statistics.py`
  - `scripts/tools/prepare_circle_single_frame.py`
  - `scripts/tools/prepare_v5_historical_circles.py`
  - `scripts/tools/verify_circle_v5_candidate.py`
  - `scripts/tools/repair_agy_real_visual_qa.ps1`
  - `scripts/tools/run_agy_real_visual_qa.ps1`
- **Archived (`135` files moved into `archive/`)**:
  - `archive/calibration_validation_misc/` (`16`), `archive/mla13_reanalysis_20261022/` (`25`), `archive/scripts_202610_audits/` (`10`), `archive/scripts_202610_circle_v5/` (`42`), `archive/scripts_202610_legacy_launchers/` (`2`), `archive/scripts_202610_mars65_w01/` (`1`), `archive/scripts_202610_mer3_7x7/` (`22`), `archive/scripts_202611_13x13_mle_precursors/` (`7`), `archive/scripts_202611_20250802/` (`10`).
- **Relocated Deliverable (`1` file)**:
  - `output/pdf/checkerboard_1000x700mm_9x6_grid100mm.pdf` -> `outputs/calibration-boards/checkerboard_1000x700mm_9x6_grid100mm.pdf` (SHA-256 `eeaf083eeb73b08cf1beb870c3c20957930f98c5348305ac360d24cc584d60cb` preserved).

## 2. Before vs. After Quantitative Metrics

Computed directly from Git (`git ls-tree -r --name-only` and `git diff --shortstat`):

| Directory / Metric | Base (`5d6effd`) | Pre-Merge (`c6ce6bd`) | Post-Commit 7 (`3320170`) | Delta (`c6ce6bd` -> `3320170`) |
|---|---:|---:|---:|---:|
| Total tracked files | 1,639 | 1,769 | 1,787 | +18 |
| `scripts/tools/` (`.py`) | 162 (151 `.py`) | 178 (166 `.py`) | 54 (50 `.py`) | -124 (-116 `.py`) |
| `scripts/calibration_validation/` (`.py`) | 181 (175 `.py`) | 181 (175 `.py`) | 165 (162 `.py`) | -16 (-13 `.py`) |
| `scripts/launchers/` | 3 (3 `.py`) | 3 (3 `.py`) | 0 (0 `.py`) | -3 (-3 `.py`) |
| `scripts/maintenance/` | 0 | 0 | 6 (1 `.py`) | +6 (+1 `.py`) |
| `lf_common/` | 0 | 0 | 8 (6 `.py` + 2 static) | +8 (+6 `.py`) |
| `tests/` | 9 | 9 | 18 | +9 |
| `archive/` (`.py`) | 162 (103 `.py`) | 162 (103 `.py`) | 297 (229 `.py`) | +135 (+126 `.py`) |
| `docs/calibration/experiments/` | 252 (11 subdirs) | 256 (11 subdirs) | 82 (0 subdirs) | -174 (-11 subdirs) |
| `docs/calibration/evidence/` | 604 (55 subdirs) | 707 (59 subdirs) | 881 (70 subdirs) | +174 (+11 subdirs) |
| `output/` tracked | 1 | 1 | 0 | -1 |
| `outputs/` tracked | 76 | 76 | 77 | +1 |

- **Overall diff (`5d6effd..3320170`)**: `553 files changed, 451671 insertions(+), 4298 deletions(-)` (includes `cf13d31` merge of `12/01–02` research and evidence, `e81195b` handoff docs/inventories, and `3320170` Stage 2 fixes).
- **Refactor diff (`pre-refactor-merge-20261202..3320170`)**: `430 files changed, 63123 insertions(+), 6429 deletions(-)`.
- **Viewers & capture tools line-count reduction (`e2526a1` + `62f783e`)**: `4,243` insertions vs `4,265` deletions across the refactored tool files while adding `1,525` lines of new regression/loopback/subprocess tests (`test_migrated_tools_smoke.py` and `test_1201_1202_tools_smoke.py`).

## 3. Shared Base Architecture (`lf_common/`) and Preserved Invariants

`pyproject.toml` exposes `lf_common*`, `algorithms*`, `configs*`, and `pipelines*` via restricted package discovery, bundling `lf_common/static/*` (`viewer_common.css`, `viewer_common.js`), `configs/rig_devices.p16gen2.snapshot.json`, and `configs/sample_lists/*.txt`. All `scripts/tools/` entrypoints also retain a thin `sys.path` guard so flat-folder copies on `P16Gen2` (including the split `zwo_eaf_sdk/` and `lidar_tools/` layout) work identically to editable or wheel installs.

| Module | Responsibilities | Preserved Hardware & Protocol Invariants |
|---|---|---|
| `lf_common/camera.py` | Lazy `load_gxipy()` (DLL handle keep-alive for `APIDll/Win64`, GenICam, GenTL; `GALAXY_GENICAM_ROOT` auto-resolution from `sdk_root / "GenICam"` or actionable `RuntimeError`; `numpy.compat.long` fallback), `CameraBackend` protocol (`DahengCameraBackend`, `MockCameraBackend`), `FrameResult`, `CameraStreamWorker`, `configure_mars_mono12()`, `resolve_mars_serial()`, `read_camera_temps()`, `snapshot_settings()` / `restore_settings()`. | Strict unique SN selection (`_select_device_from_list()` fails fast whenever `len(matches) > 1` or `0`, zero silent fallback between `CFR24070004` `13x13` and `CFR24070002` `9x9`; `--sn`/`--mla-block`/`cfg["camera"]` bound across tools); real GalaxySDK integer enum constants (`MONO12=0x01100005`, `NEWEST_ONLY=3`, `GX_AUTO_OFF=0`, `GX_SWITCH_OFF=0`) on both backend and raw `gxipy` devices with `PixelFormat` readback verification; `BlackLevel=80.0`, `Gain=0.0`, `reverse_xy=False` (raw frame orientation unflipped); `NEWEST_ONLY` delivery policy separated from `set_acquisition_buffer_number(2)`; explicit `continuous` vs `software_trigger`; GigE LLA `force_ip` recovery; TEC private handle and `DeviceTemperatureSelector` writes serialized on camera owner thread with selector restoration and zero TEC/FAN writes on startup, mock, or `/api/status`; per-burst `req_id` + deadline + wakeups on cancel/disconnect/reconnect/shutdown. |
| `lf_common/circle_target.py` | Self-contained `TargetMeter`, `read_mono8`, `build_sampling_maps`, `extract_views`, `locate_disk`, `measure_disk`, `locate_anywhere`, `crop_origin`, and `predict_phases` (lazy `torch` import), extracted from `archive/scripts_202610_circle_v5/`. | Eliminates `archive/` runtime dependency for `circle_depth_viewer.py` and `capture_circle_exposure_sequence.py` across wheel and flat-folder `P16Gen2` deployments while preserving exact preprocessing, PCHIP lookup, and `V5View81PB` inference contracts. |
| `lf_common/rig.py` | `DualRigController(cfg_path=None, *, backend=None, mock=False, dll_path=DLL_PATH)`, `EAFBackend` (`ZwoEafDllBackend`, `MockEafBackend`), `RealRigHardware` (limit-calibration-only `reset_pos` / raw move), `load_rig_config()`, `read_motors_readonly()`. | `LF_RIG_DEVICES_JSON` evaluated before `CFG_PATH`; real hardware rejects missing config or unverified dual-axis SNs; snapshot reserved for `mock=True` or read-only metadata; `11/30` calibrated limits preserved (`zoom [33738, 36855]`, `overshoot_safe_max=36605`; `focus [31900, 36950]`, `hard_cap=37350`); single motion lock across full `+250` overshoot pre-leg and return leg; SDK return and `'E0'` error code checked on BOTH pre-leg and final leg (aborts immediately if pre-leg fails); `EAFGetTemp` non-zero `rc` raises `RuntimeError` (never masks errors as `-999.0`); 40 ms polling, 100 ms settle, timeout stop, idempotent `close()`, leak-free partial-open cleanup. |
| `lf_common/viewer.py` | `ThreadingHTTPServer` (one-shot async `request_shutdown`), `create_viewer_server()`, `send_json` (`Cache-Control: no-store`), `read_json`, `send_html`, `send_jpg` (`503` on empty), `stream_mjpg`, `encode_jpg`, `make_placeholder_jpg`, `load_static_text`. | All original HTTP routes, DOM IDs, `/snap/full.jpg` + `/snap/crop.jpg`, `409` conflict gating during capture/recording, and FastAPI lifecycle on `circle_depth_viewer.py` preserved; `/api/shutdown` exposed only where originally present. |
| `lf_common/io.py` | `write_tiff_u16_atomic` (10-tag uncompressed LE `uint16`, 256-byte data offset, optional SHA-256, `os.fsync` + `os.replace` cleanup), `write_tiff_u16`, `write_json_atomic`, `compute_exact_u16_stats`, `compute_u16_histogram_stats`, `compute_u8_raw_stats`, `write_capture_note`, `macro_upright`. | Preserves per-caller return types (`int` vs `(nbytes, sha256)` vs `None`), per-caller saturation thresholds (`>=4090`, `>=4095`, `>4095`, `254/255`), `*_full` / `zero_cnt` / `sat_cnt` keys, and `macro_upright` order (crop remainder -> block mean -> flip). |

### Intentional Defect & Safety Fixes Applied During Refactor

1. **Invalid JSON handling (`lf_lidar_viewer.py`, `fov_lidar_viewer.py`)**: Malformed JSON POST bodies now return `HTTP 400` with zero side effects instead of being coerced to `{}` (which could trigger an unintended default capture on `/api/capture`).
2. **`circle_depth_viewer.py` camera settings restoration**: Exiting the viewer now restores `ExposureTime`, `Gain`, `ExposureAuto`, and `GainAuto` with readback verification (`restore_settings(..., verify=True)`) instead of leaving modified exposure/gain active.
3. **`fov_lidar_viewer.py` frame-barrier failure propagation**: `wait_fresh_frames()` raises on camera timeout or disconnect and aborts the station task cleanly instead of writing stale timeout frames into `station_meta.json`.
4. **`python -O` safety (`capture_board_scan.py`, `capture_pupil_edge_sweep.py`, `lf_turbulence_viewer.py`, `lf_fast_station_viewer.py`)**: Removed side-effecting `assert` statements around hardware/SDK calls and critical guards so `python -O` executes identically to normal mode.
5. **GalaxySDK integer enum, mandatory `PixelFormat` readback, `GALAXY_GENICAM_ROOT`, and multi-MARS SN binding (`lf_common/camera.py`, `calibrate_rig_limits.py`, `capture_white_matrix.py`, `capture_board_scan.py`, `capture_fov_lidar.py`, `fov_lidar_viewer.py`)**: Raw `gxipy` and backend paths pass integer enum constants (`MONO12=0x01100005`, `NEWEST_ONLY=3`), require `PixelFormat` to be implemented/readable and verify `Mono12` readback before returning metadata (raising `RuntimeError` if missing, unimplemented, or unreadable), auto-resolve `GALAXY_GENICAM_ROOT` from `sdk_root / "GenICam"`, fail fast on ambiguous multi-MARS enumeration, and bind expected SN via `--sn` / `--mla-block` / `cfg["camera"]`.
6. **Self-contained `TargetMeter`, `EAFGetTemp` rc check, `_NEUV_DLL_HANDLES` retention, and wheel data (`lf_common/circle_target.py`, `lf_common/rig.py`, `lf_lidar_viewer.py`, `pyproject.toml`)**: Extracted `TargetMeter` into `lf_common/circle_target.py` (removing `archive/` runtime imports in `circle_depth_viewer.py` and `capture_circle_exposure_sequence.py`), added `EAFGetTemp` non-zero `rc` check raising `RuntimeError`, added `import os` + `_NEUV_DLL_HANDLES` cookie retention in `lf_lidar_viewer.py`, and packaged `configs/sample_lists/*.txt` in `pyproject.toml`.
7. **Atomic WAL staging, kernel lock, fail-closed path guards, and narrowed `SAFE_DELETE` (`scripts/maintenance/reorganize_local_data.py`)**: Added OS kernel process-scoped single-writer lock on `.reorganize.lock` (`msvcrt.locking` on Windows, `fcntl.flock` on POSIX, auto-released by the OS on process crash without requiring unlink), write-ahead incremental `TRASH_MANIFEST.json` (`staging_pending` / `staged` / `restoring` / `restored` / `purging` / `purged`) with duplicate-free history recording and disk reconciliation, `--dry-run` mutual exclusion with all mutating flags, fail-closed `git ls-files`, strict `(approved_root, rel_path)` and `(payload, rel_path)` reconstruction with full ancestor junction checks, narrowed `tmp/lfdisp_causes` `SAFE_DELETE` to 8 verified cache targets (preserving 59 `.py` sources and summaries), and dynamic `.tar` unpacked sibling parity checks (size in `--dry-run`, SHA-256 in `--apply`).

## 4. Verification, Validation, and Audit Status

All post-Round-4 checks ran cleanly in `D:\BBNC\LF_calibration_v2_refactor` with `LF_PYTHON=C:/Users/Admin/.conda/envs/soap/python.exe` and `PYTHONUTF8=1`:

- **Automated Test Suite (`pytest`)**: **140 passed** (`0` failed) across 18 test files:
  - Baseline algorithm/preprocess suite (`9` files): `38` tests
  - Maintenance & branch validation (`test_maintenance_reorganize_local_data.py` `17` + `test_branch_validation_tools.py` `2`): `19` tests
  - `lf_common` unit & packaging wheel import (`test_lf_common_camera.py` `13` + `test_lf_common_io.py` `8` + `test_lf_common_rig.py` `9` + `test_lf_common_viewer.py` `2` + `test_packaging_import.py` `1`): `33` tests
  - Base migrated tools, HTTP loopback (`port=0`), flat-layout out-of-repo execution (including `circle_depth_viewer.py`, `capture_circle_exposure_sequence.py`, and split `zwo_eaf_sdk/` + `lidar_tools/` folders), raw SDK int enums, dual-MARS SN binding, `_NEUV_DLL_HANDLES`, frame-barrier failure, and `python -O` (`test_migrated_tools_smoke.py`): `25` tests (`13` unit/smoke + `12` parametrized `--help`)
  - `12/01–02` tools `--help`, HTTP loopback (`port=0`) across all 5 new viewers, SN enforcement, pacing, and `python -O` (`test_1201_1202_tools_smoke.py`): `25` tests (`10` unit/smoke + `15` parametrized `--help`)
- **Native `pre-commit` Checks (no `--no-verify`)**:
  - `errata_check.py`: `0 uncited hit(s) across 13 entries`
  - `doc_state_check.py`: `0 error(s); newest ids E48, M17, W01`
  - `registry_check.py`: `V1 errors=0 warnings=59 tmp_links=0 evidence_files=196`; `V3 KI-01..KI-10=resolved` (V2 skipped in isolated worktree because `runs/` is untracked and stays in `d:\BBNC\LF_calibration_v2`)
- **Cross-Worktree Read-Only V2 Parity & Manifests**:
  - Read-only `registry_check.check_numbers()` against `d:\BBNC\LF_calibration_v2\runs`: `861 verified`, `142 verified_generated_table`, `6 verified_double_rounding`, `1193 source_only`, `22 unverified_report_only`, `0 mismatch`, `0 source_problem`; `41/41` verified V2 parity across migrated `E01..E06, E47`.
  - All `16/16` case-insensitive `manifest.json` / `MANIFEST.json` files intact (`14` under `docs/calibration/evidence/` including 308 unique SHA-256-verified payloads plus 99 December payloads = 407 SHA-256 checks, plus `2` under `outputs/`).
- **Local Data Dry-Run (`reorganize_local_data.py --root d:\BBNC\LF_calibration_v2 --dry-run`)**:
  - `items=32`, `bytes=6,374,744,581` (`5.9369 GiB`), `files=883`, `conflicts=0`, `skipped_reparse=41`.
- **External Review (`6.2 astra`, Collab `lf-calib-refactor-astra`)**:
  - **Stage 1**: `APPROVED_WITH_CHANGES` — all 4 blocking issues (branch validation flags, camera SN/trigger/frame-contract/TEC serialization, dual-leg `E0` + `assert` removal + `wait_fresh_frames` barrier, and 308-payload evidence + restricted package discovery + flat-layout test) were implemented and verified.
  - **Stage 2 Round 2**: `CHANGES_REQUIRED` — all Round 2 findings were remediated in `3320170` / `7b573b8` and independently verified by `6.2 astra` in Round 3 (`134 passed`, native `pre-commit` exit `0`, SDK enums, dual-MARS SN binding, `TargetMeter` flat-layout/wheel, `.tar` SHA-256 parity `194/194`, `219/219`, `216/216`, cross-worktree V2 `2,224/2,224`).
  - **Stage 2 Round 3 Remediation**: Round 3 returned `CHANGES_REQUIRED` on `7b573b8` due to 3 newly reproduced P1 items (`O_EXCL` lockfile left by `os._exit(37)`, `purge_expired()` deleting payload before persisting `purging` WAL intent when `_save_manifest()` raises `OSError`, and `configure_mars_mono12()` returning `pixel_format="Mono12"` when `PixelFormat` is missing or unimplemented). All 3 P1 items were fixed in `ac6a335` (`138 passed`) and independently verified by `6.2 astra` in Round 4.
  - **Stage 2 Round 4 Remediation (Pending Round 5 Sign-Off)**: Round 4 returned `CHANGES_REQUIRED` on `ac6a335` for 1 remaining P1: when `shutil.rmtree()` fails mid-way on a multi-file directory, `_reconcile_manifest()` saw `os.path.lexists(staged_path)` and reverted `"purging"` back to `"staged"`, letting `restore_items()` log partial recovery as `"restored"`. Fixed on this HEAD (interrupted `"purging"` stays `"purging"` / `purge_incomplete`, excluded from healthy staged counts and `restore_items()` while preserving sibling `"staged"` restoration, and resumable via `--purge-expired --confirm-purge`) with 2 regression tests (`140 passed`), queued for Round 5 `6.2 astra` sign-off before executing `--ff-only` merge to `master`. Live hardware motion/camera/LiDAR execution on `P16Gen2` was not run offline and stays separate from offline CI passes.

## 5. Minimal `P16Gen2` On-Rig Smoke Checklist

Run these checks on `P16Gen2` (SSH alias `P16Gen2`, conda env `LFDips_0326`) after deploying `lf_common/` (either copied beside the flat tool directory or installed via `pip install --no-deps --no-build-isolation -e .`):

1. **Deployment & Import Shadowing Check** (from `C:\Users\Thinkpad\lidar_tools` with `PYTHONPATH` unset):
   ```powershell
   $env:PYTHONPATH = ""
   $env:PYTHONUTF8 = "1"
   python -c "import lf_common, lf_common.rig, lf_common.camera, lf_common.circle_target; print(lf_common.__file__)"
   ```
   Confirm `lf_common.__file__` resolves to the deployed `lf_common` package and not a stale copy.
2. **Mandatory 15-Second Zoom Anchor Check** (`AGENTS.md` / `motorized_rig_manual.md`, before any long scan):
   ```powershell
   python C:\Users\Thinkpad\zwo_eaf_sdk\rig_control.py
   ```
   Verify both `zoom` (`60008053e069f0dc`, limits `[33738, 36855]`) and `focus` (`6000c49e7e82a410`, limits `[31900, 36950]`) report `connected`, valid positions, and temperatures, then capture 1 baseline frame -> execute one `zoom` overshoot-return (`move_safe("zoom", pos, use_overshoot=True)`) -> capture 1 post-move frame and verify `scale_prod` / disparity match.
3. **Dual-Axis Limit Calibration Dry-Check (`calibrate_rig_limits.py`)**:
   ```powershell
   python C:\Users\Thinkpad\zwo_eaf_sdk\calibrate_rig_limits.py --mock
   ```
   Confirm `--mock` finishes cleanly without `--write`; on hardware re-calibration, omit `--mock` and pass `--focus-only` / `--zoom-only` as needed.
4. **Live Viewer & Capture Smoke Checks** (one viewer at a time due to exclusive camera/LiDAR lock; test `/api/status` and live preview JPEG, then clean shutdown):
   - `lf_lidar_viewer.py` (`13x13` + LiDAR, port `8765`): `python C:\Users\Thinkpad\lidar_tools\lf_lidar_viewer.py --port 8765`, check `http://127.0.0.1:8765/api/status` and `/snap/lf.jpg`, stop via `/api/shutdown` (or Ctrl+C).
   - `fov_lidar_viewer.py` (`13x13` FoV/Ranging + LiDAR, port `8766`): `python C:\Users\Thinkpad\lidar_tools\fov_lidar_viewer.py --port 8766 --mode fov --mla-block 13`, verify `/api/status` and `/snap/lf.jpg`.
   - `mars_white_timeseries_viewer.py` (`13x13` or `9x9` thermal drift, port `8766`): `python C:\Users\Thinkpad\lidar_tools\mars_white_timeseries_viewer.py --port 8766`, verify `/api/status`, `/snap/full.jpg`, `/snap/crop.jpg`, and valid `Sensor / Mainboard` temperatures without `TEC` mutation on status poll.
   - `pupil_cards_viewer.py` (`--sn CFR24070002` or `CFR24070004`, port `8767`): `python C:\Users\Thinkpad\lidar_tools\pupil_cards_viewer.py --port 8767 --sn CFR24070002`, verify `/api/status` and EAF readonly motor status.
   - `rgb_pupil_viewer.py` (`9x9` `CFR24070002`, port `8768`): `python C:\Users\Thinkpad\lidar_tools\rgb_pupil_viewer.py --port 8768 --target-sn CFR24070002`, verify `/api/status`.
   - `b1_9x9_ranging_viewer.py` (`9x9` `CFR24070002` + LiDAR, port `8768`): `python C:\Users\Thinkpad\lidar_tools\b1_9x9_ranging_viewer.py --port 8768 --no-lidar` (or with LiDAR), verify `/api/status`.
   - `lf_turbulence_viewer.py` (`9x9`/`13x13`, port `8769`): `python C:\Users\Thinkpad\lidar_tools\lf_turbulence_viewer.py --port 8769 --sn CFR24070002`, verify `/api/status` and live stream.
   - `lf_fast_station_viewer.py` (camera + LiDAR fast station, port `8769`): `python C:\Users\Thinkpad\lidar_tools\lf_fast_station_viewer.py --port 8769 --no-lidar` (or with LiDAR), verify `/api/status`.
