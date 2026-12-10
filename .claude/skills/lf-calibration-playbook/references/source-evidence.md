# Source Evidence

This skill is based on repeated LF_calibration_v2 workflows from late May to early June 2026.

- 2026-05-22: rebuilt 20251031 and 20251222 production data, uploaded to A1002, and verified remote counts and mats.
- 2026-05-25: ran strict 20-vs-25 square-size A/B in temp dirs and kept comparison artifacts out of canonical outputs.
- 2026-05-29: separated field/photometric generation from evaluation, reran 20251222 field and photometric stages, and learned to poll artifacts/process state for long jobs.
- 2026-06-02: fixed atomic center-calibration transfer, photometric batch/heldout behavior, and projection/cache contracts; validated with targeted tests.
- 2026-06-02: used AGY for file-backed visual QA and saved sample review outputs under `configs/sample_lists/reviews/`.
- 2026-06-04: corrected projection semantics so public `_z_proj.tif` generation is driven by `projection.sets/source`, with cache optional and MPDAT fallback.
- 2026-06-05: reran production photometric refine with real sets, regenerated `_interp.tif`, uploaded 20251222/20251031 compare sets to A1003, and verified remote stem parity/freshness/hash state.

Primary source files for detailed evidence live in:

- `C:\Users\Admin\.codex\memories\MEMORY.md`
- `C:\Users\Admin\.codex\memories\rollout_summaries\2026-05-22T06-15-58-EAhR-lf_calibration_v2_rebuild_1031_1222_upload_to_a1002.md`
- `C:\Users\Admin\.codex\memories\rollout_summaries\2026-05-25T04-37-50-931O-dataset_20251222_square_size_20_vs_25_center_calib_ab.md`
- `C:\Users\Admin\.codex\memories\rollout_summaries\2026-05-29T08-51-10-hUiN-lf_20251222_field_photometric_config_split.md`
- `C:\Users\Admin\.codex\memories\rollout_summaries\2026-06-02T09-54-37-Zr4J-lf_calibration_v2_atomic_center_transfer_photometric_batch_c.md`
- `C:\Users\Admin\.codex\memories\rollout_summaries\2026-06-02T16-14-17-TmFj-antigravity_cli_visual_qa_photo_refine_sample_selection.md`
- `C:\Users\Admin\.codex\memories\rollout_summaries\2026-06-05T04-23-45-0Oc4-lf_calibration_a1003_upload_verify_20251222_20251031.md`
