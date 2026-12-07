# Handoff prompt: continue the calibration knowledge-registry rollout

> **Status (2026-12-06): historical snapshot of the 2026-10 registry rollout; the text below is kept unchanged.** Three statements in it no longer hold: the branch `research/knowledge-registry` was merged and deleted, the main line is now `main` (not `master`), and the repository has a remote (`origin`, GitHub). Current working rules are in `AGENTS.md`; the registry's current state is in `README.md` in this folder.

You are taking over an in-progress, offline research-documentation task in the repository `D:\BBNC\LF_calibration_v2` (Windows; use Git Bash or PowerShell). The repository contains light-field (LF) camera calibration research: a base camp of Chinese-language reports (E01–E47 plus MER3 reports M01–M09), a coverage matrix, and a structured **knowledge registry** that a previous agent built and validated cluster by cluster. Your job is to convert the remaining experiments into the registry, validate them against their source outputs, synthesize cross-hardware findings, and report back to the user after each cluster.

## 1. Start here

- Branch: `research/knowledge-registry` (already checked out; no remote exists — never push). Commit after each completed cluster with a descriptive message. Do not commit to `master`.
- Read, in this order:
  1. `docs/calibration/registry/README.md` — registry layout, vocabularies, maintenance rules.
  2. `docs/calibration/registry/pilot_report_20261012.md`, then the three cluster reports `cluster_reference_chain_20261012.md`, `cluster_frontend_20261012.md`, `cluster_texture_20261012.md` — these are the template for what you deliver.
  3. `docs/calibration/registry/claims.yaml` (claims, scope rules SR-01..03, known issues KI-01..08, count checks) and skim `hardware.yaml`, `datasets.yaml`, `evidence.yaml`, `results.yaml`.
  4. `docs/calibration/families.md` (user-confirmed hardware facts; do not re-ask anything recorded there) and `docs/calibration/README.md` (base camp).
- Run the checker to see the current state (it must show 0 errors, 0 warnings, 0 mismatches before you start):
  ```
  C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/registry_check.py
  ```
  The older delivery validator must also keep passing:
  ```
  C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/misc/validate_historical_delivery.py
  ```

## 2. What the registry is

Four layers, each a YAML file under `docs/calibration/registry/`:

- `hardware.yaml` — cameras, MLAs, lenses with spec sources and evidence grades.
- `datasets.yaml` — capture batches/sessions; each camera/MLA/lens/White/installation binding carries its own evidence grade (`user_confirmed`, `user_recollection`, `file_verified`, `historical_config`, `fingerprint`, `unknown`, `conflict`). `fingerprint` means "data dimensions consistent with", never identity.
- `evidence.yaml` — one entry per experiment (report path, outputs, observer, reference, design, datasets, summary, limits, revisions). E-numbers follow `coverage_matrix.json`; MER3 reports are M01–M09.
- `results.yaml` — result rows. Each row holds `reported` values **copied from the report text/table as strings at their written precision**, plus a `check` spec pointing at the experiment's machine-readable output. The checker re-reads the source and compares at the reported precision.
- `claims.yaml` — atomic claims (id, statement, status, scope, `results` selectors, support/contra evidence, boundary, revisions), scope rules, known doc issues, and `count_checks` that re-derive headline counts such as "15/17".

`scripts/calibration_validation/registry_check.py` runs V1 structure, V2 numbers, V3 doc-issue tracking, V4 hardware coverage, V5 scope rules, the X-01/X-02 derived checks, count checks, and regenerates `views/*.md` and `views/validation.json` (never hand-edit views). Check-spec features available: `file` (templated), `records` (dotted path, templated), `match`, `fields` (dotted column paths; JSON stored in CSV cells is parsed; list elements selectable as `name[attr=value]`; `{col, agg: mean|median}`), `aggregate: mean` over matched records; row-level `derive` expressions over source fields; V2 statuses `verified`, `verified_double_rounding` (value only matches via an intermediate extra digit, ≤0.55 of last unit — report separately, not an error), `mismatch`, `source_problem`, `source_only`, `unverified_report_only`. Count checks support `where`, `numerator`, `group_by`, and filters on row attributes.

## 3. Hard rules

1. Offline only. Never modify raw data (`D:/BBNC/Dataset`, `E:/rawdata`, `H:/`), production code/configs/assets (`algorithms/`, `pipelines/`, `configs/`, coef/K/T/field files), or anything on remote machines (A1003, P16, Ubuntu). No captures, no device operation, no SSH unless the user asks. Read-only analyses of existing assets are acceptable when they directly test a registry claim; put new scripts in `scripts/calibration_validation/`, outputs in a new `tmp/calibration/YYYYMMDD_topic/` directory, a short Chinese report in `docs/calibration/experiments/`, and a small versioned summary next to the report (see E47 for the pattern). Register such a check as the next E-number in both `evidence.yaml` and `coverage_matrix.json`.
2. **Never edit an existing report, `conclusions.md`, the base camp README, `dataset_inventory.md`, or `families.md` facts on your own.** When the checker or your reading finds a wrong, stale, or mislabelled statement, register it as a new `KI-xx` in `claims.yaml` (with a `present_pattern` or `absent_pattern` so it auto-resolves) and ask the user. Only after explicit authorization, fix it by keeping the original number and adding a dated correction note (see KI-01, KI-02, KI-06, KI-07, KI-08). User-supplied facts go into the `families.md` user-facts table and the relevant registry bindings.
3. `reported` values must come from the report text. Never fill them from the source; if a number exists only in source, import it as a `source_only` field. If a report does not state which support set/radius/variant its table used, test the candidates against the source, record the matching choice explicitly in the check spec, and say so in your cluster report.
4. Registry-derived statements (counts or groupings no report states) must be labelled `derived_by: registry <date>` and phrased as observations or hypotheses. Thresholds chosen after seeing data must be called that.
5. Scope/exclusion rules need a criterion that does not depend on the outcome being excluded; record when the rule was written relative to the results (see SR-01 vs SR-02).
6. Prose in repository documents is Chinese, matching existing style (careful, bounded, no over-claiming); YAML keys and code are English. Talk to the user in English.
7. Never treat proxies as accuracy: low reprojection, stable K, White uniformity, photo loss, and reference-to-reference agreement are not metric depth accuracy. Keep "executed" distinct from "passed".

## 4. Procedure for each cluster

1. Read the cluster's reports fully; list every per-batch table and headline number.
2. Locate the machine-readable source for each table (synthesis/summary JSON, CSV under `tmp/calibration/...`, or versioned evidence under `docs/calibration/experiments/<report>/`). `tmp/` is gitignored and very large (~156 GB) — do not run `du` or recursive greps over all of it; look inside the specific experiment directory and its scripts' output paths.
3. Add any missing datasets (with honest binding grades), evidence entries, check specs and result rows. Generate rows with a scratch scaffold script that parses the report tables (keep scaffolds in a scratch directory, not the repo).
4. Write atomic claims with scope and boundaries; add count checks for every headline count; add a view if the cluster has a natural matrix (batch × method, batch × hardware).
5. Run the checker until there are 0 structural errors and every mismatch is either explained (double rounding) or registered as a KI. Run the delivery validator. Verify all markdown links resolve.
6. Write `docs/calibration/registry/cluster_<topic>_<YYYYMMDD>.md` (Chinese) covering scope, verification results, mappings you had to determine, findings (especially anything visible only when results are grouped by hardware binding), and questions. Update the registry README and the base camp README entry row (already authorized for that one table row only).
7. Commit, then report to the user in English: what was verified, mismatches/KIs found, the main findings, and decisions needed.

## 5. Remaining work

Unconverted experiments (reports in `docs/calibration/experiments/`):

- **Model-observer cluster:** E10 `20261002_model_2x2_column.md`, E30 `20261009_history_model_batch_e30.md` (V6 model vs corner/LK observers; intensity-normalization branches; the model rows must stay separate from corner rows).
- **Curve and asset-identity cluster:** E32 `20261009_historical_forward_curve_check_e32.md` (forward D vs inverse Z, inverse-solution coverage), E33 `20261009_historical_field_asset_identity_e33.md` (file identity, pixel base, coef versions).
- **LF-only and other-modality cluster:** E22 `20261007_coverage_extension_e22.md`, E31 `20261009_lf_only_angular_checks_e31.md`, E34 `20261009_unclassified_reconciliation_e34.md`, E35 `20261009_deploy_remaining_sessions_e35.md`, E36 `20261009_historical_tof_checks_e36.md` (many hardware-unbound work groups; keep `unknown` where identity is unproven).

After the clusters, propose (do not execute without approval):

- Evidence portability: 199 links in `docs/calibration/*.md` point into the unversioned `tmp/`. Propose copying only the small cited summaries/figures next to each report.
- Base camp README slimming: move the dated changelog to a separate file and let `conclusions.md` reference claim IDs and generated views.

## 6. Open scientific threads (log; do not run new acquisitions)

- SF-11: spatial-calibration benefit has only been shown on the 65MP 9×9 MLA lattice; the only other bound body (20MP small sensor) failed on two installations that both had installation problems (0319 severely misaligned per user; 0524 re-mounted but with a White local-centre anomaly). MER3 7×7 is the first discriminating case once it has K/T and a reference.
- X-04: E44's White local-centre displacement flags 0524 but missed 0319's confirmed misalignment — look for an existing-data proxy that does detect it (angular anisotropy, outer micro-image sharpness, horizontal/vertical EPI asymmetry), and check 0319's 407×609 vs 768×1024 configuration mismatch (cleanup C04).
- X-01: the nominal plenoptic model matches the 105 mm line (0.99 after focus correction) but runs ~15–20% low at 25 mm; MER3 is ~0.11–0.17. The user can supply main-lens model numbers (useful for the two 25 mm lenses' real focal length and pupil data).
- E17-a/b (independent long-span length and verified axial displacement) remain future, optional, not blocking.

## 7. Environment notes

- Python: `C:/Users/Admin/.conda/envs/soap/python.exe -X utf8` (PyYAML, numpy, scipy, tifffile available).
- Git Bash heredocs mangle backslashes and some quoting; write multi-line Python to a file and run it instead. Windows paths inside YAML double-quoted strings need doubled backslashes; inside JSON prefer building paths with `pathlib.PureWindowsPath`.
- `coverage_matrix.json` entries use absolute Windows paths; when editing it, load and dump with `json.dumps(..., ensure_ascii=False, indent=2)` so the diff stays minimal, and keep `inventory_scope.workgroup_rows` equal to the number of families.
- `validate_historical_delivery.py` writes its result into `tmp/calibration/20261009_historical_synthesis/` and a few synthesis folders; that is expected.
