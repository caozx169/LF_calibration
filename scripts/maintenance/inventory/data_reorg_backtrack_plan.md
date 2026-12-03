# 存量数据倒推重组方案与执行回执

- **依据规范**：[docs/calibration/data_layout_spec.md](../../../docs/calibration/data_layout_spec.md)（按实验主题 `<YYYYMMDD>_<topic>` 单目录、取消 `session` 层、`raw/captures.jsonl` 图像级时间线）
- **基线核验时间（UTC）**：`2026-12-03T04:33:00Z`（双端实时只读扫描：`d:\BBNC\LF_calibration_v2\runs\` 与 `P16Gen2:D:\`）
- [机器可读清单](data_reorg_backtrack_plan.json) 列出逐批来源、引用文件、散件与合并规则。
- **执行状态（已落盘验收，UTC `2026-12-03T06:38Z`）**：
  - **工作站 `W1 + W2`**：已执行零拷贝迁移（`117` 文件、`21,568,150` B -> `9` 个主题目录，含更新 `scripts/maintenance/reorganize_local_data.py` 与 `runs/20261202_expAB_9x9_analysis/build_evidence_package.py`）；可逆日志位于 `D:\BBNC\_migration_logs\20261202_workstation_W1_W2_MIGRATION_MAP.json`。
  - **`P16Gen2:D:\` `P0`**：已移除 `2` 个空目录（`D:\20261201\pupil_white_9x9_20261201_165352_CFR24070002`、`D:\数据2`；`D:\按键精灵` 保持原位），`5` 个经逐成员 SHA-256 校验的 `.tar` 归档（`13,906,452,480` B / `12.9514 GiB`）已移入 `D:\_trash_staging\20261202_p16_cache_tars\`；日志位于 `D:\_migration_logs\20261202_p16gen2_P0_MIGRATION_MAP.json`。
  - **`P16Gen2:D:\` `P1–P4`**：经 `6.2 astra` 第 3 轮独立复核放行后，通过 `scripts/maintenance/migrate_to_topic_layout.py --allow-provisional-mtime` 执行零拷贝迁移：`6,158` 文件、`512,850,331,641` B（`477.6291 GiB`）归入 `24` 个主题目录，生成 `23` 份 `raw/captures.jsonl`（`1,716` 条采集、`3` 条事件、`1` 条作废、`4,944` 个原始文件引用、`1,017` 个旧站视图，全部通过 `CaptureStore.read_records(strict=True)` 校验，其中 `76` 条无闭区间 JSON 时间锚点的记录保留 `time_uncertain=true`），`calib_9x9_b1_frozen.json` 已重写并保留 `.legacy_paths.json` 备份，6 个清空的旧日期外壳目录已移除；日志位于 `D:\_migration_logs\20261202_p16gen2_P1_P2_P3_P4_MIGRATION_MAP.json`。
  - **消费端与部署边界**：本仓库 `lf_common/capture_store.py`（含 `build_legacy_path_index` / `iter_legacy_stations` / `iter_station_views` / `resolve_station_view` / `resolve_topic_asset`）与 `scripts/tools/` 下 18 个消费端脚本已同步更新并通过离线测试；`P16Gen2:C:\Users\Thinkpad\lidar_tools\` 尚未同步新版脚本与 `lf_common/`，恢复实机采集前需执行一次目录同步。

---

## 一、全局红线与硬编码引用清单

1. **本机硬路径冻结区（物理路径不动）**：
   - `runs/calibration/`（`164.58 GiB`，含 `73` 个 `registry_check.py` V2 依赖的 JSON/CSV）
   - `runs/mer3_7x7_20261012_center_validation/`（含 `1` 个 V2 依赖 JSON）
   - `runs/mars65_20261015_apertures/`（`ER-16` 唯一 `9×9` 五档光圈白场存档）
   - 被归档报告、证据包脚本或审稿记录直接按路径引用的分析目录（详见下文 Batch W3，默认保持原位，仅在需要时手工同步）。
2. **`P16Gen2` 上被 `scripts/tools/*.py` 设为默认 CLI 路径的目录（移动前须同步改代码默认值，或保留 `refs` 兼容）**：
   - `D:\20261125\calib_200mm_cross5x5\{mla_centers_ideal.npy, white_flat_200mm.npy}`：工具引用（`analyze_focus_zoom_scan_mp.py`、`diagnose_13x13_crosstalk.py`、`eval_4f_100m.py`、`extract_100m_radial_esf.py`、`extract_100m_raw_roi_cache.py` 等）
   - `D:\20261125_70_200_mono12\dark\masters\master_dark_exp0{20,50}ms_*.npy` 与 `white\zoom_sweep\masters`：多个工具与 `11/26` 证据脚本引用
   - `D:\20261127\focus_zoom_scan_30m`：`analyze_focus_zoom_scan_mp.py` 默认路径
   - `D:\20261127\lf_lidar_4f_100m`：`lf_lidar_viewer.py` 默认路径
   - `D:\20261130\white_matrix_9x8_9x9_20261201_020216_CFR24070002`：`capture_dark_and_leak_check.py` 引用；`D:\20261130` 与 `D:\20261130_cache`：`extract_20261130_lossless_cache.py` 默认路径
   - `D:\20261201\_4f_bringup\mla_centers_9x9_20261201.npy`、`D:\20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002\masters`、`D:\20261201\b1_9x9_4f_campaign\white_paired\*`：`b1_9x9_ranging_viewer.py`、`fit_b1_9x9_calib.py`、`lf_turbulence_viewer.py` 默认路径
   - `D:\20261202\4f_fast_sweep`：`lf_fast_station_viewer.py` 默认路径
3. **本机前期已收口项（无需再规划）**：
   - `outputs/p16gen2_color_20261110`、`outputs/01a16264-7c8a-7332-91f1-e96782515731`、`output/pdf` 已由用户清理，当前 `outputs/` 仅剩 6 个正式受跟踪 CAD/标定板交付目录；`tmp/` 已仅剩 `lfdisp_causes/`（`55.8 MiB` 源码/摘要）。

---

## 二、本机工作站 `d:\BBNC\LF_calibration_v2\runs\` 倒推方案

### Batch W1：2026-11-30 双机联采轻量回传（13 个原目录、5 个候选主题）

维护脚本 `scripts/maintenance/reorganize_local_data.py` 的 `ACTIVE_KEEP_IN_PLACE_DIRS` 逐项列出 W1 全部 13 个与 W2 全部 4 个目录。两批均保留原位。下表给出将来调整该策略时的候选映射。两机同名笔记保留原文和来源目录。

| 原路径（`runs/` 下） | 文件数 | 目标主题目录（`runs/` 下） | 内部落点与合并规则 |
|---|---:|---|---|
| `20261130_white_matrix_9x8` + `20261130_white_matrix_9x8_9x9` | 3 + 3 | `20261130_dual_white_matrix/` | 汇总 JSON / QA 图进 `analysis/`（加 `m13_` / `m9_` 前缀）；两份 `capture_note.txt` 合并入 `notes.md` |
| `20261130_board2_quad_30m` + `_9x9` + `20261130_board2_fov_lidar_30m` + `_9x9` | 3 + 3 + 10 + 5 | `20261130_dual_board2/` | `analysis/` 内加 `m13_quad_`、`m9_quad_`、`m13_fov_`、`m9_fov_` 前缀；合并 `notes.md` |
| `20261130_board3_main_30m` + `_9x9` + `20261130_board3_rot90_30m` + `_9x9` | 3 + 3 + 3 + 3 | `20261130_dual_board3/` | `analysis/` 内加 `m13_main_`、`m9_main_`、`m13_rot90_`、`m9_rot90_` 前缀；合并 `notes.md` |
| `20261130_corridor_range_45m` + `_9x9` | 7 + 7 | `20261130_dual_corridor45m/` | `analysis/` 内加 `m13_` / `m9_` 前缀；合并 `notes.md` |
| `20261130_9x9_qa` | 16 | `20261130_m9_bringup_qa/` | `analysis/`（对准/调焦 QA 拼图与初始标定 JSON） |

### Batch W2：2026-12-01 / 12-02 轻量 QA 回传（`4` 个目录规范命名对齐 `P16Gen2`）

| 原路径（`runs/` 下） | 大小 / 文件数 | 外部引用 | 目标主题目录（`runs/` 下） | 说明 |
|---|---:|---:|---|---|
| `20261201_4f_9x9_b1` | 2.84 MiB / 14 | KEEP_IN_PLACE | `20261201_m9_4f_100m_b1/analysis/` | 与 `P16Gen2` 主题 ID 对齐 |
| `20261201_pupil_white_9x9` | 3.49 MiB / 10 | KEEP_IN_PLACE | `20261201_m9_pupil_white/analysis/` | 保留 `capture_note.txt` -> `notes.md` |
| `20261202_expA_rgb_white_9x9` | 2.66 MiB / 14 | KEEP_IN_PLACE | `20261202_m9_rgb_white/analysis/` | 保留 `capture_note.txt` -> `notes.md` |
| `20261202_expB_pupil_edge_9x9` | 1.74 MiB / 10 | KEEP_IN_PLACE | `20261202_m9_pupil_edge/analysis/` | 保留 `capture_note.txt` -> `notes.md` |

`runs/20261202_expAB_9x9_analysis/build_evidence_package.py` 还分别读取 W2 的 Exp A、Exp B 原路径下的 `capture_note.txt`。更名和把笔记合入 Markdown 都会影响证据包复建。

### Batch W3：本机保持原位冻结目录（不建议强改路径）

- **硬红线冻结**：`runs/calibration/`（73 V2）、`runs/mer3_7x7_20261012_center_validation/`（1 V2）、`runs/mars65_20261015_apertures/`（ER-16）。
- **已归档报告/证据直接引用（默认留原位）**：`runs/20261125_200mm_calib`、`runs/20261125_lidar_gantry`、`runs/20261126_circle_lidar`、`runs/20261127_{4f_100m,focus_zoom_scan_30m,forward_model_100m}`、`runs/20261129_{degradation_operator,raw_domain_mle_100m}`、`runs/20261201_{dual_analysis,dark_9x9_pla_cap,9x9_unified_analysis}`、`runs/20261202_{expAB_9x9_analysis,turbulence_obs}`、`runs/mer3_20261015*`、`runs/20261019_circle_disparity`、`runs/20261020_recalibration`。
- **可选整理（W4，另案核查）**：`runs/mer3_7x7_20261012_{aperture,batch,pupil_mask}`（`0.77 GiB`，10/12 MER3 拆成 3 目录）与 `runs/mer3_white_timeseries_20261116`（`6.34 GiB`，内嵌多余一层 `run_20261116T131449_3825521Z/`），按需决定是否动。

---

## 三、采集机 `P16Gen2:D:\` 原始 RAW 盘倒推方案（按主题归一 + 补写 `captures.jsonl`）

### Batch P0：空目录与缓存核查

| 路径（`P16Gen2`） | 体积 / 文件数 | 建议动作 | 说明 |
|---|---:|---|---|
| `D:\20261201\pupil_white_9x9_20261201_165352_CFR24070002` | 0 B / 0 | 候选，执行前重查隐藏条目和活动写入者 | Viewer 重启前留下的空壳目录 |
| `D:\数据2` | 0 条目 | 范围待定，保留原位 | 已核对 Unicode 名；`D:\按键精灵` 是另一个目录，排除在清单外 |
| `D:\20261130_cache\*.tar`（5 个 `.tar`） | 12.95 GiB / 5 | `OPTIONAL_STAGE_AFTER_SHA256` | 同级已存在解包目录 `chunk1` / `chunk2_*`；若确认不再转传，逐个归档成员与对应解包文件比对相对路径、长度和 SHA-256 后可移入 `P16Gen2` 待删区 |

按 JSON 的 `mappings.sources` 在 P16Gen2 逐目录枚举。50 个来源均存在，候选目标均未占用。重名组按同一目标中重复出现的 basename 计数（忽略大小写），包括同一来源内的重复；排除另列的缓存、散件和 P0。

| 批次 | 来源目录 | 实有文件 | 直接平铺会重名的文件名组 |
|---|---:|---:|---:|
| P1 | 13 | 1,613 | 45 |
| P2 | 10 | 1,468 | 117 |
| P3 | 18 | 2,250 | 46 |
| P4 | 9 | 813 | 6 |

### Batch P1：2026-11-30 双机联采原始 RAW（`177.83 GiB`，`13` 目录 -> `5` 主题目录）

| 原路径（`D:\20261130\` 下） | 体积 / 文件数 | 目标主题目录（`P16Gen2:D:\`） | 合并与防冲突规则 | 需同步脚本默认值 |
|---|---:|---|---|---|
| `white_matrix_9x8_20261130_214941_CFR24070004` + `white_matrix_9x8_9x9_20261201_020216_CFR24070002` | 58.96 GiB / 490 | `D:\20261130_dual_white_matrix\` | 按拍摄时间顺延 `seq` 铺入 `raw/`（带 `white_m13` / `white_m9` 前缀），保留 `extra.legacy_rel_path` 与 `(zoom, focus)`；汇总 JSON/QA 进 `analysis/` | `capture_dark_and_leak_check.py`、`extract_20261130_lossless_cache.py` |
| `board2_quad_30m_*`（m13）+ `board2_quad_9x9_30m_*`（m9）+ `board2_fov_lidar_30m_*`（m13）+ `board2_fov_lidar_30m_9x9_*`（m9） | 36.23 GiB / 356 | `D:\20261130_dual_board2\` | 同上；四批各自 `s001..` / `pos_01..` 按时间戳 + `seq` + `m13/m9` + `tag`（`quad`/`fov_lidar`）平铺入 `raw/` 并写 `captures.jsonl`（**消除 `s001` 重名冲突**） | `extract_20261130_lossless_cache.py`、`capture_board_scan.py`、`capture_fov_lidar.py` |
| `board3_main_30m_*`（m13）+ `board3_main_9x9_30m_*`（m9）+ `board3_rot90_30m_*`（m13）+ `board3_rot90_9x9_30m_*`（m9） | 49.70 GiB / 420 | `D:\20261130_dual_board3\` | 同上；`tag` 区分 `main` 与 `rot90`，按原批目录与完整站名分配序号 | `extract_20261130_lossless_cache.py` |
| `corridor_range_45m_*`（m13）+ `corridor_range_45m_9x9_*`（m9） | 32.94 GiB / 344 | `D:\20261130_dual_corridor45m\` | 同上；每个外层 `pos_*` 的 `lidar_points.npz` 与 `station_meta.json` 只映射一次；内层各 `s*_z*_f*` 焦位分别绑定实有 TIFF，并记录外层位置键 | `extract_20261130_lossless_cache.py` |
| `white_thermal_30m_20261130_194504_CFR24070004` + 4 张散落 QA 图 | 0.00 GiB / 7 | `D:\20261130_m13_white_thermal\`（散落 4 张 QA 按板归入 `board2/3` `analysis/`） | 仅含 `capture_note.txt`/`manifest.json`/`timeseries.csv` | 无 |

### Batch P2：2026-12-01 / 12-02 9×9 实验原始 RAW（`137.58 GiB`，10 个主映射来源目录、7 个候选主题，缓存和散件另列）

| 原路径（`P16Gen2:D:\`） | 体积 / 文件数 | 目标主题目录 | 合并与防冲突规则 | 需同步脚本默认值 |
|---|---:|---|---|---|
| `20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002` + `dark_9x9_pla_cap_covered_20261201_162407_CFR24070002` | 20.47 GiB / 169 | `D:\20261201_m9_dark_pla_cap\` | 两次重开脚本拍的 `bare` 与 `covered` 暗场统一平铺入 `raw/`（`role="dark"`，`tag="bare"` / `"covered"`，消除 `raw_tif/` 冲突）；`masters/`、`dark_summary.json`、原笔记与 QA 分存 `analysis/bare/`、`analysis/covered/`；保留 `start/end`。冻结 B1 使用 bare 主暗 | **`b1_9x9_ranging_viewer.py`、`fit_b1_9x9_calib.py`、`lf_turbulence_viewer.py`**（主暗默认目录、回退路径或冻结标定字段） |
| `20261201\pupil_white_9x9_20261201_170003_CFR24070002` + `_white_probe\` + 散落 `_live_probe.jpg`/`_viewer_live_verify.jpg` | 9.38 GiB / 98 | `D:\20261201_m9_pupil_white\` | 8 块光瞳卡按时间平铺入 `raw/`（`role="white"`，`tag="M1_ap35mm"` 等）；试拍图 `role="bringup"` 或归 `analysis/` | 无 |
| `20261201\b1_9x9_4f_campaign` + `20261201\_4f_bringup` | 22.48 GiB / 402 | `D:\20261201_m9_4f_100m_b1\` | `pos_001..` 按拍摄时间写 `captures.jsonl`；`_trash_occluded/` 标 `invalidate` 记录；`_4f_bringup` 标 `bringup`；`white_paired/` 的原始白场入 `raw/`，派生白场与 `mla_centers_9x9_20261201.npy` 入 `analysis/refs/` | **`b1_9x9_ranging_viewer.py`、`fit_b1_9x9_calib.py`、`lf_turbulence_viewer.py`** |
| `20261202\expA_rgb_white_9x9_20261202_135916_CFR24070002` | 16.08 GiB / 146 | `D:\20261202_m9_rgb_white\` | `BLUE_*`/`GREEN_*`/`RED_*` 标 `role="white"`、`DARK_*` 标 `role="dark"`，通过 `tag` 记颜色与卡号 | `rgb_pupil_viewer.py` 默认输出根 |
| `20261202\expB_pupil_edge_9x9` | 19.74 GiB / 191 | `D:\20261202_m9_pupil_edge\` | `OPEN`/`M2`/`M4`/`M5` 扫焦图进 `raw/`（`tag` 记卡号），`DARK_0080ms` 标 `role="dark"`；QA 图进 `analysis/` | 无 |
| `20261202\4f_fast_sweep` | 30.95 GiB / 372 | `D:\20261202_m9_4f_fast_sweep\` | `ST01..` 各站 TIFF+NPZ 共享 `capture_id` 前缀铺入 `raw/` 并写 `captures.jsonl` | **`lf_fast_station_viewer.py`** 默认 `--out-dir` |
| `20261202\turbulence_obs` | 17.89 GiB / 92 | `D:\20261202_m9_turbulence\` | 拆清 `raw/` 与 `analysis/`（`_live_*`/`_diff_*` 预览图） | 无 |

（注：`20261201\_cache_for_local_9x9` 与 `20261202\cache_expAB_9x9` 均为提取后的轻量 `.npz` 缓存，可归入对应主题的 `cache/` 目录。）

### Batch P3：2026-11-25 / 11-26 / 11-27 电动 13×13 原始 RAW（`142.36 GiB`，高脚本引用密度，建议作为第二梯队或同步更新脚本默认路径）

| 原路径（`P16Gen2:D:\`） | 体积 / 文件数 | 目标主题目录 | 关键结构修复 | 需同步脚本默认值（高影响） |
|---|---:|---|---|---|
| `20261125\lf_lidar_circle_20261126` + `_analysis` + `_crosstalk13x13` + `_eval_v2` + `lidar_target_ab` | 3.96 GiB / 257 | `D:\20261126_m13_circle_lidar\` | **纠正 11/26 错塞在 `20261125\` 下的问题**，3 个平行分析目录归入 `analysis/` | `docs/calibration/evidence/20261126_circle_lidar/benchmark_nonneural_p16.py` |
| `20261125\{checker, calib_200mm_cross5x5, eval_pack_a1003}` + `20261125_70_200_mono12\*` | 49.35 GiB / 410 | `D:\20261125_m13_200mm_calib\` | 合并被拆成两套顶层目录的 11/25 棋盘格与白/暗场 | **多个工具与证据脚本**硬编码 `calib_200mm_cross5x5/*.npy` 与 `dark/masters/*.npy`（若不动旧路径可优先跳过本行，或同步改完再迁） |
| `20261127\lf_lidar_4f_100m` + `_audit` + `_eval` + `lf_lidar_4f_focus_32560` + `_eval` + `lf_lidar_4f_focus_test` + `_eval` + `remount_check` | 46.16 GiB / 946 | `D:\20261127_m13_4f_100m\` | **核心碎片治痛点**：把同晚 4 个平行目录（各自从头编号，目录和撤销日志需对账）按时间与对焦步位合并成一条无冲突 `raw/captures.jsonl`，4 个 `_eval`/`_audit` 收进 `analysis/` | `lf_lidar_viewer.py` 默认路径 |
| `20261127\focus_zoom_scan_30m` | 42.88 GiB / 637 | `D:\20261127_m13_focus_zoom_30m\` | 拆分 `raw/` 与 `analysis/`（`analysis_*.json`） | `analyze_focus_zoom_scan_mp.py` 默认路径 |

### Batch P4：早期 2026-10 / 11 历史原始目录（可选低优先级）

| 原路径（`P16Gen2:D:\`） | 体积 / 文件数 | 建议目标主题目录 | 说明 |
|---|---:|---|---|
| `20261015` + `20261015_2` | 1.19 GiB / 63 | `D:\20261015_mer3_checker_and_foam\` | 均为 `MER3` `W4504_H4504_FBayerRG8.raw`，消除 `_2` 分裂 |
| `20261015_1` | 3.05 GiB / 50 | `D:\20261015_m9_apertures_er16\` | **消除 `_1` 盲盒名**：实为 `MARS 9×9` F2.8–F16 五档白场（ER-16 原片） |
| `20261012`（`mer3` `.raw`） / `20261012-1`（`.bmp`） | 0.66 / 5.48 GiB | `D:\20261012_mer3_raw\` 与 `D:\20261012_bmp_capture\` | 扩展名与来源格式不同，建议分开命名而非硬合 |
| `20261110`、`20261116`、`20261117`、`MER3_white_timeseries` | 9.48 GiB / 575 | `D:\20261110_mer3_raw\`、`D:\20261116_mer3_apertures\`、`D:\20261116_mer3_white_timeseries\`、`D:\20261117_mer3_raw\` | 消除 `MER3_white_timeseries\run_20261116T131449_3825521Z\` 多余 session 嵌套 |

---

## 四、引用与逐文件核对

- **P1** 的 `extract_20261130_lossless_cache.py` 还写死了两机共 12 个来源目录、参考白场站名和 `frame_*.tiff` 规则。新采集默认输出的消费者还包括 `capture_white_matrix.py`、`fov_lidar_viewer.py`。暗场归档摘要内嵌了白场旧路径。标靶扫描的 `scan_summary.json` 要按原批与站名关联，保存锚点和帧序。走廊 `pos_01` 下实见九个焦位共用一份位置级雷达数据。
- **P2** 的 `pupil_cards_viewer.py`、`capture_dark_and_leak_check.py` 有日期输出根。冻结标定 JSON 的 `centers_path/dark_path/white_path` 指向旧盘；`fit_b1_9x9_calib.py` 也会把旧路径写回派生文件。两批暗场有六个同名 master/热像素文件，逐帧 `file` 是相对各自 `session_dir` 的路径。保留 B1 的 `records.json`、`measurements.csv`、站级 `meta.json`、废站与原始白场。按原始/派生性质分别归档 `white_paired` 内成员。
- **P3** 的附加消费者包括 11/30 缓存提取器、湍流 Viewer 的 13×13 配置，以及归档的 `run_stage34_calib.py`、`run_final75_bow_calib.py`。湍流配置另指 `D:\20261125\dark\masters`，现场该日期根未列出 `dark`，须单独核实来源。四批 11/27 实有 75、16、24、4 个 `pos_*` 目录。主批首条日志是 `pos_001_20261127_144205_precheck_undo`，首个实有目录为 `pos_002_20261127_145417`。按完整原站名对齐 `meta.json`、`session_manifest.jsonl`、审计排除项和帧文件。保留日志独有的撤销记录，并区分请求时刻、相机时刻与雷达时刻。11/25 根下的 `eval_pack_a1003_build.py` 是脚本，单独留原位。
- **P4** 的 `start_mer3_white_timeseries.ps1`、`registry/datasets.yaml`、10/12、10/15、11/10、11/16 实验报告以及 ER-16 证据仍引用原目录。证据保留历史路径，未来通过映射解析。11/10 与 11/17 的目录已分别补入 JSON，现场为 23 与 18 个文件。

逐文件映射以主机、原根目录、完整相对路径为键，每个原件记录目标路径、长度与校验值。批内、跨批以及已存在目标统一按 Windows 文件名规则查重。原始摘要、笔记与站级元数据保留来源，派生索引须能解析旧的绝对路径和相对路径。历史采集时间优先取带时区的图像或站记录，保留原精度与取时依据；无法定时的条目留待核对。仅有同名站号、mtime 或目录日期时不足以建立物理对应关系。

W1/W2 解除原位保留策略、P0 非实验目录是否纳入，以及 P1–P4 旧路径以兼容映射保留还是同步修改消费者，均留待迁移阶段审定。当前清单尚未生成逐文件迁移映射或验证负载哈希。
