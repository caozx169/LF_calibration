---
name: lf-calibration-playbook
description: Use when working in D:\BBNC\LF_calibration_v2 on calibration asset audits, photometric/fieldoffset/projection reruns, _interp.tif/_z_proj.tif freshness, sample QA/curation, or A1002/A1003 compare uploads that require proof-first mapping and parity verification.
---

# LF Calibration Playbook

Use this skill for LF_calibration_v2 workflows where stale assets, wrong set semantics, or remote upload mistakes can silently corrupt results.

## First Moves

1. Work from `D:\BBNC\LF_calibration_v2`.
2. Check real state before conclusions: `git status`, relevant configs, pipeline code, asset timestamps, and existing outputs.
3. Use the target conda environment, usually `soap`. On this Windows machine, pytest often needs `--basetemp tmp\...`.
4. Treat memories and prior reports as hints only; verify live counts, timestamps, hashes, and remote paths again.

## Invariants

- Keep generation, evaluation, and upload scopes separate. Do not infer evaluation sets from asset postfixes.
- `.tif` is pre-fieldoffset/public stack; `_interp.tif` is post-fieldoffset; `_z_proj.tif` is public projected depth sidecar.
- `depth_cache` is private implementation cache. Public projection is governed by `projection.sets/source`, not by `depth_cache.sets`.
- A valid `_z_proj.tif` must be newer than both its source public `.tif` and `iniCamPose.mat`. If stale, treat it as fatal unless the task explicitly asks only for a read-only report.
- `field_calibration_photometric.mat` is preferred by `run_apply_fieldoffset.py` when present; otherwise it falls back to `field_calibration.mat`.
- `20251222/pointboard/00033` is a known missing-depth-source exception; do not call it a projection regression without new evidence.
- For strict A/B or smoke work, use temp/staging output roots. Do not let a short smoke run overwrite canonical production assets.

## Asset Audit

Before reruns or uploads, build a small mapping table:

- Dataset root and config module.
- Root mats: `iniCamPose.mat`, `coef.mat`, `field_calibration.mat`, optional `field_calibration_photometric.mat`.
- Each public set directory and its remote target.
- Counts for raw `.tif`, `_interp.tif`, and `_z_proj.tif`.
- Missing, extra, and stale stems.
- Known exclusions and why they are excluded.
- Sample shape/dtype checks when the task is about data quality or production readiness.

For uploads, show the mapping and exclusions before changing the remote. Do not delete remote files until the user has accepted the scope.

## Projection

Use `pipelines/run_project_prefield_depths.py` for public `_z_proj.tif` generation.

- Prefer config-driven `projection.sets` and `projection.source`.
- `source=auto` means cache first only for cache-eligible sets, then MPDAT.
- Use `--overwrite` only when the intent is to refresh stale or changed projections.
- A failed sample or stale existing output should cause nonzero exit in production mode.
- After running, verify stem parity and freshness again; do not report only total counts.

## Photometric And Interp

For production photometric field refinement:

1. Confirm `field_calibration.mat` is the corner init and will not be regenerated.
2. Confirm `photometric_refine.sets`, sample lists, and real-set inclusion from config.
3. Run the default production command unless the user asks for an A/B or smoke:
   ```powershell
   conda run -n soap python pipelines/run_photometric_field_refine.py --config configs.dataset_YYYYMMDD
   ```
4. Verify `photometric_field_refine_summary.json`: sets, sample counts, initial/final loss, best iteration, timestamp.
5. Regenerate `_interp.tif` with:
   ```powershell
   conda run -n soap python pipelines/run_apply_fieldoffset.py --config configs.dataset_YYYYMMDD
   ```
6. Verify `_interp.tif` counts, timestamps, and configured `apply_fieldoffset.sets`.

## Long Runs

For MATLAB, photometric refine, Isaac-adjacent smoke, or any long calibration command:

- State expected markers and rough timing before launching.
- Write logs to a stable temp path when possible.
- Poll artifact timestamps and process command lines; do not assume a command is still useful just because it is running.
- If another process is active, identify the exact command line before killing anything.

## AGY Visual QA

Use this only when the task needs visual sample judgment.

- Extract a center-view PNG or another agreed stable visual proxy.
- Ask AGY/Antigravity to write strict JSON to a file; do not rely on PowerShell stdout from `agy --print`.
- Validate the JSON and aggregate decisions.
- Save reusable reviews under a stable repo path such as `configs/sample_lists/reviews/`.
- Re-ask AGY for uncertain/borderline samples instead of guessing.

For SAM/GroundingDINO or semantic-mask pilots:

- Keep the roles separate: AGY may propose prompts, audit masks, or classify materials/background risks; SAM/GroundingDINO produces masks; the pipeline script owns file naming and aggregation.
- Use stable inputs in each prompt: dataset id, set name, stem, center-view PNG path, source `_interp.tif` path, and the exact JSON output path.
- Require one strict JSON object per sample. Include at least `decision`, `confidence`, `objects_or_regions`, `background_or_table_risk`, `mask_prompt`, and `notes`; add task-specific keys only when the downstream aggregator needs them.
- Write JSON under a temp/staging review root first, for example `tmp/semantic_mask_pilot/...` or `tmp/agy_photo_refine_uncertain_review/...`. Promote only aggregated, reusable decisions into `configs/sample_lists/reviews/`.
- Validate that every requested stem has exactly one JSON review before using the results. Treat missing, malformed, or low-confidence reviews as `uncertain`, not as approval.

## Remote Upload

For A1002/A1003 compare uploads:

1. Prove local readiness first: stem parity, freshness, and mat presence.
2. Present local-to-remote mapping, exclusions, and cleanup targets.
3. After user acceptance, upload in small explicit batches. Keep remote shell commands simple under PowerShell.
4. Verify remote counts by set and suffix.
5. Verify root mat hashes with SHA256 when mats changed.
6. Report `OVERALL_CLEAN` only after no missing, extra, or stale stems remain.

## Reporting

End with:

- Changed files or assets.
- Commands run and whether they passed.
- Local/remote parity result.
- Known exceptions and remaining risk.

For source evidence behind this playbook, see `references/source-evidence.md`.
