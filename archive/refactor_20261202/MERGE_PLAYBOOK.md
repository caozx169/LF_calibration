# Merge, Deployment, and Local Data Playbook

> **Status (2026-12-06): the branch merge described here is finished.** `refactor/repo-cleanup` was fast-forwarded into the main line, the branch and its worktree `D:\BBNC\LF_calibration_v2_refactor` have been removed, and the main line was renamed from `master` to `main`. The rollback tag `pre-refactor-merge-20261202` still exists locally. Sections 1 and the merge steps are a record of that merge; read `master` below as `main`.

- **Refactor Branch**: `refactor/repo-cleanup` (`D:\BBNC\LF_calibration_v2_refactor`)
- **Main Repository**: `master` (`d:\BBNC\LF_calibration_v2`)
- **Rollback Anchor Tag**: `pre-refactor-merge-20261202` -> `c6ce6bd4e7c5bc6d8060a38ed6711e8ef1422709`

## 1. Phase 2 Merge Status and Fast-Forward Gates

Phase 2 merged `pre-refactor-merge-20261202` (`c6ce6bd`) into `refactor/repo-cleanup` at commit `cf13d31`, and all subsequent refactors (`e2526a1`, `62f783e`, `87838a3`, `95e657f`, `e81195b`, `3320170`, and Commit 8) sit strictly ahead of `c6ce6bd`. Because `master` is an ancestor of `refactor/repo-cleanup`, merging back to `master` is a pure fast-forward (`--ff-only`) once all four gates pass.

### The 4 Required Fast-Forward Gates

1. **Clean `master` and Immutable Anchor Tag**:
   - `pre-refactor-merge-20261202` exists and points to `c6ce6bd4e7c5bc6d8060a38ed6711e8ef1422709`.
   - `d:\BBNC\LF_calibration_v2` has zero tracked uncommitted changes and only the 4 expected untracked scatter items (`.claude/launch.json`, `outputs/01a16264-7c8a-7332-91f1-e96782515731/`, `outputs/lens-cap-70-200e-pla/temp_assembly_audit_viewer.html`, `outputs/p16gen2_color_20261110/`).
2. **Clean `refactor/repo-cleanup` Worktree**:
   - `refactor/repo-cleanup` contains `pre-refactor-merge-20261202` and `git status --short` is clean.
3. **Full Offline Suite and Native `pre-commit` Checks**:
   - `pytest -v` passes (`134` passed).
   - Native `errata_check.py`, `doc_state_check.py`, and `registry_check.py` pass without `--no-verify`.
4. **`6.2 astra` Stage 2 Round 3 Final Audit Approval**:
   - `6.2 astra` explicitly approves after verifying Stage 2 Round 2 remediation (`3320170` + Commit 8), auditing `git diff pre-refactor-merge-20261202..HEAD -- docs/calibration/ AGENTS.md`, and confirming zero lost experimental conclusions, hardware facts, or errata entries.

## 2. Pre-Merge Verification, Fast-Forward Merge, and Rollback Commands

### Step A: Pre-Merge Verification (Read-Only on `d:\BBNC\LF_calibration_v2`)

```powershell
$env:LF_PYTHON = "C:/Users/Admin/.conda/envs/soap/python.exe"
$env:PYTHONUTF8 = "1"

# 1. Confirm main repo tag and clean tracked state
git -C d:\BBNC\LF_calibration_v2 rev-parse --verify pre-refactor-merge-20261202
git -C d:\BBNC\LF_calibration_v2 rev-parse HEAD
git -C d:\BBNC\LF_calibration_v2 status --short

# 2. Confirm none of the 4 untracked main-repo items conflict with refactor/repo-cleanup
git -C D:\BBNC\LF_calibration_v2_refactor ls-tree -r --name-only HEAD | Select-String -Pattern "(\.claude/launch\.json|01a16264-7c8a-7332-91f1-e96782515731|temp_assembly_audit_viewer\.html|p16gen2_color_20261110)"

# 3. Inspect docs/calibration and AGENTS.md diff against pre-refactor-merge-20261202
git -C D:\BBNC\LF_calibration_v2_refactor diff --stat pre-refactor-merge-20261202..HEAD -- docs/calibration/ AGENTS.md

# 4. Run full tests and native checks in D:\BBNC\LF_calibration_v2_refactor
Set-Location D:\BBNC\LF_calibration_v2_refactor
& $env:LF_PYTHON -m pytest -v
& $env:LF_PYTHON scripts/calibration_validation/errata_check.py
& $env:LF_PYTHON scripts/calibration_validation/doc_state_check.py
& $env:LF_PYTHON scripts/calibration_validation/registry_check.py
```

### Step B: Fast-Forward Merge into `master` (Preserve `pre-refactor-merge-20261202` Tag)

```powershell
# Merge fast-forward ONLY (never delete pre-refactor-merge-20261202)
git -C d:\BBNC\LF_calibration_v2 merge --ff-only refactor/repo-cleanup
```

### Step C: Post-Merge Verification in `d:\BBNC\LF_calibration_v2`

```powershell
$env:LF_PYTHON = "C:/Users/Admin/.conda/envs/soap/python.exe"
$env:PYTHONUTF8 = "1"
Set-Location d:\BBNC\LF_calibration_v2

& $env:LF_PYTHON -m pytest -v
& $env:LF_PYTHON scripts/calibration_validation/errata_check.py
& $env:LF_PYTHON scripts/calibration_validation/doc_state_check.py
& $env:LF_PYTHON scripts/calibration_validation/registry_check.py
```

Note: Because `d:\BBNC\LF_calibration_v2\runs\` contains the 74 Registry V2 source files, running `registry_check.py` in `d:\BBNC\LF_calibration_v2` after merge executes full V1+V2+V3+V5 checks and regenerates `docs/calibration/registry/views/` if any table order changed. Inspect `git -C d:\BBNC\LF_calibration_v2 status --short` afterwards and verify the 4 untracked items remain untouched. After post-merge verification succeeds, remove the temporary worktree if no longer needed:

```powershell
git -C d:\BBNC\LF_calibration_v2 worktree remove D:\BBNC\LF_calibration_v2_refactor
```

### Step D: Rollback Command

If any regression appears after merging, reset `master` to the preserved anchor tag (untracked local data and the 4 untracked scatter items are unaffected):

```powershell
git -C d:\BBNC\LF_calibration_v2 reset --hard pre-refactor-merge-20261202
```

## 3. `P16Gen2` Deployment and Sync Guide

All 15+1 `12/01–02` scripts and base rig/viewer tools in `scripts/tools/` are already migrated onto `lf_common`. Choose one of two deployment modes on `P16Gen2` (SSH alias `P16Gen2`, conda env `LFDips_0326`):

### Option A: Flat-Folder Deployment (Zero `pip install`, Verified Offline)

Each refactored script in `scripts/tools/` checks `_HERE / "lf_common"` before climbing to a repo root. On `P16Gen2`, tools live in a two-directory flat layout (`C:\Users\Thinkpad\zwo_eaf_sdk\` for motor/limit tools and `C:\Users\Thinkpad\lidar_tools\` for viewers and capture scripts). Copy the following items from `d:\BBNC\LF_calibration_v2`:

1. Copy the full `lf_common/` package (`__init__.py`, `camera.py`, `circle_target.py`, `io.py`, `rig.py`, `viewer.py`, `static/viewer_common.css`, `static/viewer_common.js`) directly beside the flat `.py` scripts in BOTH `C:\Users\Thinkpad\zwo_eaf_sdk\lf_common\` and `C:\Users\Thinkpad\lidar_tools\lf_common\`. Including `circle_target.py` (`TargetMeter`) makes `circle_depth_viewer.py` and `capture_circle_exposure_sequence.py` completely self-contained with zero dependency on `archive/`.
2. Copy updated `scripts/tools/*.py` and `scripts/tools/*.html` (`rgb_screen_calibrator.html`, `circle_depth_viewer.html`) to their corresponding flat folders:
   - `C:\Users\Thinkpad\zwo_eaf_sdk\`: `rig_control.py`, `calibrate_rig_limits.py`.
   - `C:\Users\Thinkpad\lidar_tools\`: viewers, capture scripts, HTML assets, plus `calibrate_rig_limits.py` (imported by `capture_board_scan.py`, `capture_fov_lidar.py`, `capture_pupil_edge_sweep.py`, `fov_lidar_viewer.py`) and `rig_control.py` (if imported directly there).
3. Keep `C:\Users\Thinkpad\zwo_eaf_sdk\rig_devices.json` as the live field rig config (and pass `--sn` / `--mla-block` when running dual-MARS tools so SN selection never depends on USB/GigE enumeration order). Only use `configs/rig_devices.p16gen2.snapshot.json` as a read-only reference snapshot (do NOT overwrite live `rig_devices.json` with the snapshot unless re-syncing calibrated limits).
4. Verify no stale `lf_common.py` or old duplicate modules shadow the deployed package:
   ```powershell
   $env:PYTHONPATH = ""
   $env:PYTHONUTF8 = "1"
   python -c "import lf_common, lf_common.rig, lf_common.camera, lf_common.circle_target; print(lf_common.__file__)"
   ```

### Option B: Editable or Wheel Install into `LFDips_0326`

```powershell
# From a synced repo checkout on P16Gen2:
pip install --no-deps --no-build-isolation -e .

# Or build a wheel on the workstation and install on P16Gen2:
python -m pip wheel --no-deps --no-build-isolation -w dist .
pip install --no-deps dist\lf_calibration-0.1.0-py3-none-any.whl
```

The wheel bundles `lf_common/` (including `circle_target.py` and `static/*`), `algorithms/`, `configs/` (including `rig_devices.p16gen2.snapshot.json` and `sample_lists/*.txt`), and `pipelines/`. If using Option B while old `zwo_eaf_sdk/` or `lidar_tools/` folders exist, ensure no stale `lf_common/` folder remains in `sys.path[0]` to avoid shadowing the wheel.

## 4. 247 GB Local Data Cleanup Runbook (`reorganize_local_data.py`)

`scripts/maintenance/reorganize_local_data.py` defaults to read-only `--dry-run` (mutually exclusive with `--apply`, `--status`, `--restore`, and `--purge-expired`), fails closed if `git ls-files` errors on a tracked repo, and strictly skips Windows directory junctions/reparse points (`41` skipped across `runs/` and `scratch/`). When mutating `SAFE_DELETE` items, it acquires `.reorganize.lock` in `D:\BBNC\_trash_staging\20261202\`, persists write-ahead incremental state into `TRASH_MANIFEST.json` (`staging_pending` / `staged` / `restoring` / `restored` / `purged`) with disk reconciliation on status/retry, reconstructs `(approved_root, rel_path)` and `(payload, rel_path)` strictly, checks every ancestor directory for reparse points across apply/restore/purge, and uses zero-copy same-volume `os.replace` into `D:\BBNC\_trash_staging\20261202\` (+14-day `review_after_utc`) plus `README.md`.

### Step 1: Read-Only Dry-Run Audit

```powershell
$env:PYTHONUTF8 = "1"
C:/Users/Admin/.conda/envs/soap/python.exe scripts/maintenance/reorganize_local_data.py `
  --root d:\BBNC\LF_calibration_v2 `
  --dry-run
```

Expected clean summary before staging: `items=32`, `bytes=6,374,744,581` (`5.9369 GiB`), `files=883`, `conflicts=0`, `skipped_reparse=41`, `same_volume_with_staging=True`.

### Step 2: Stage `SAFE_DELETE` into Same-Volume Trash Staging

Only execute after confirming no live capture or analysis job is writing to `tmp/` or `runs/20261201_dual_analysis/cache/`:

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/maintenance/reorganize_local_data.py `
  --root d:\BBNC\LF_calibration_v2 `
  --apply `
  --confirm-stage
```

This moves ONLY the `32` `SAFE_DELETE` targets into `D:\BBNC\_trash_staging\20261202\payload\` and persists incremental WAL entries in `D:\BBNC\_trash_staging\20261202\TRASH_MANIFEST.json` (plus `README.md`), verifying member SHA-256 parity against unpacked sibling directories before staging any of the 3 `.tar` archives. All protected carve-outs (`tmp/lfdisp_causes/`'s `59` `.py` scripts, `.md`/`.txt` summaries including `summary_pred_old_new.txt`, JSON/JSONL, and plots; git-tracked files in `archive/`; `CROSS_REPO_LFDISP_NL`; `74` V2 `runs/` files; `ER-16`; and active Nov 30–Dec 02 directories) stay in place.

### Step 3: Check Status or Restore if Needed

```powershell
# Check staged count, total GiB, and 14-day review expiration reminder
C:/Users/Admin/.conda/envs/soap/python.exe scripts/maintenance/reorganize_local_data.py --status

# Restore a single item (by relative path, original path, or staged path)
C:/Users/Admin/.conda/envs/soap/python.exe scripts/maintenance/reorganize_local_data.py --restore --item "tmp/mer3_20261116_check"

# Or restore everything losslessly back to original paths
C:/Users/Admin/.conda/envs/soap/python.exe scripts/maintenance/reorganize_local_data.py --restore
```

### Step 4: Purge Expired Staged Items (After 14-Day Review)

```powershell
# 1. Dry listing of items past review_after_utc
C:/Users/Admin/.conda/envs/soap/python.exe scripts/maintenance/reorganize_local_data.py --purge-expired

# 2. Permanently delete expired items only after reviewing the dry listing
C:/Users/Admin/.conda/envs/soap/python.exe scripts/maintenance/reorganize_local_data.py --purge-expired --confirm-purge
```

### Step 5: Five-Tier Data Disposal Summary (`scripts/maintenance/inventory/local_data_inventory.md`)

| Tier | Scope | Policy / Follow-Up Action |
|---|---|---|
| `SAFE_DELETE` | 13 top-level dirs + 8 narrowed `tmp/lfdisp_causes` cache targets + 3 `.tar` carve-outs (`32` staged items, `5.9369 GiB`, `883` files) | Staged via `reorganize_local_data.py --apply --confirm-stage`. Includes 8 verified binary cache targets inside `tmp/lfdisp_causes` (`906,821,970 B`, `636` `.tif`/`.npz`/`.pyc` files; preserving all `59` `.py` scripts, `.md`/`.txt` summaries including `summary_pred_old_new.txt`, JSON/JSONL, and plots), `tmp/mer3_20261116_check`, `tmp/lfdisp_research`, `tmp/a1003_disk_20261125`, 4 `tmp/pytest_mer3_timeseries*` dirs, `tmp/mer3_warm_raw_reference`, 2 empty `scratch/` dirs, untracked binaries in `archive/{diagnostics_202605,debug_probes_202605,pointboard_probe}`, and the 3 dynamically parity-checked `.tar` files (`4,826,419,200 B`, `194/194`, `219/219`, `216/216` size parity in `--dry-run`, SHA-256 parity in `--apply`) in `runs/20261201_dual_analysis/cache/`. |
| `CROSS_REPO_LFDISP_NL` | `10` directories in `tmp/` (`26.08 GB` / `24.29 GiB`, `13,640` files) | Protected from `SAFE_DELETE`. Includes `tmp/lfdisp_nlsynth` (containing `tmp/lfdisp_nlsynth/p2/dist_final.jpg`, sole local copy), 7 `2026-11-29` external asset downloads (`dl_pbrt`, `dl_objaverse`, `dl_merl`, `mt_ext`, `dl_rii`, `dl_pb`, `dl_meta`), `tmp/mla13_artifact_ft_review`, and `tmp/nl_render_takeover`. Migrate to `D:\BBNC\LFdisp_nl` or cold storage after verifying Fit1 remote parity. |
| `MERGE_OR_RENAME` | `5` directories (`1.31 GiB`, `378` files) | `runs/mer3_20261015`, `runs/mer3_20261015_2`, `output/pdf` (contains remaining untracked `.png` after PDF relocation), `outputs/p16gen2_color_20261110`, and `outputs/01a16264-7c8a-7332-91f1-e96782515731`. Normalize names/locations manually and update any script path references (`simulate_mer3_white_raw.py`, etc.). |
| `COLD_ARCHIVE` | `41` historical directories (`runs/calibration`, `runs/20261020_recalibration`, `runs/mer3_*`, `tmp/lfdisp_causes` non-cache assets, `scratch/*`) | Move bulk `.npz`/`.tif`/`.fp32`/`.raw` stacks to cold archive ONLY while keeping the **74 Registry V2 files** (`58` JSON + `16` CSV, `40.11 MiB` across `runs/calibration/` and `runs/mer3_7x7_20261012_center_validation/`) in place. `tmp/lfdisp_causes` keeps `59` `.py` scripts, `.md`/`.txt` summaries, JSON/JSONL, and plots (`58,477,970 B`). Copy -> verify size/SHA-256 -> spot-check restore before removing source bulk files. |
| `KEEP_IN_PLACE` | `49` directories (`~21.08 GiB`) | Strictly preserved: `74` Registry V2 `runs/` sources, ER-16 `runs/mars65_20261015_apertures/` (`50` Mono8 `.raw`), `tmp/lfdisp_causes/summary_pred_old_new.txt` (`4,425 B`), active Nov 30–Dec 02 capture/analysis dirs (except the 3 `.tar`s when verified against unpacked siblings), and all git-tracked `archive/` (`297`) and `outputs/` (`77`) files. |
