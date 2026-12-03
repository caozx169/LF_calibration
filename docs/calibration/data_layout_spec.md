# 采集与实验数据目录规范（按实验主题单目录 + 图像级时间线）

返回 [电动变焦台架手册](motorized_rig_manual.md) · [研究大本营](README.md) · [项目约定](../../AGENTS.md)

本规范解决同一实验因反复启停 Viewer、分次补拍或跨机同步导致的碎片目录与空壳问题，适用于所有新启动的实拍采集、Viewer 开发，以及后续存量数据的倒推整理。程序实现入口为 [lf_common/capture_store.py](../../lf_common/capture_store.py)。

---

## 一、目录结构：按实验主题建顶层，不设 `session` 层

一次独立的实验主题对应一个顶层目录 `<YYYYMMDD>_<topic>`。**无论中途重启 Viewer 多少次、重连网口或补拍多少回，全部追加进同一个 `raw/` 目录**，不按进程启停再套 `session` 子目录。

```text
<YYYYMMDD>_<topic>/                     # 按实验主题命名（跨午夜连续采集归开拍日）
  notes.md                              # 人类可读实验笔记（事件摘要和现场备注）
  capture_note.txt                      # 按项目约定保留的现场采集条件记录
  raw/                                  # 平铺、只追加、永不覆写；Viewer 零帧退出时不创建或自动清理空目录
    captures.jsonl                      # 唯一元信息时间线（每张图/每站一行，含采集时间与硬件状态）
    20261202T140100Z_0001_dark_m9.tiff
    20261202T140230Z_0002_white_m9.tiff
    20261202T140512Z_0003_data_m9_lf0.tiff
    20261202T140512Z_0003_data_m9_lidar0.npz
  analysis/                             # 可选：离线分析统计、JSON、QA 拼图（取代平行 _eval / _audit / _analysis 目录）
  cache/                                # 可选：可重建的中间 ROI / .npz 缓存（可随时清理）
```

- **跨机同 ID 对齐**：采集机 `P16Gen2`（原始大体积 TIFF/RAW/LiDAR）与本机工作站 `runs/<YYYYMMDD>_<topic>/`（轻量 `analysis/`、QA 图、`notes.md` 与 `captures.jsonl` 副本）共用同一个 `<YYYYMMDD>_<topic>` 名称，不再各起一套名字。
- **不预建空子目录**：没有 `analysis/` 或 `cache/` 时不提前创建；`CaptureStore` 实例化零写盘，且退出时可调用 `cleanup_if_empty()` 清理未保存任何帧的空 `raw/`。
- **同一天换靶标或不同目标**：按实验主题各自建顶层目录（例如 `20261130_dual_board2`、`20261130_dual_corridor45m`）；同一主题下双机对照共用同一主题目录，在 `raw/` 内靠机身短码与 `camera_sn` 区分。

---

## 二、文件命名与机身短码约定

文件统一平铺在 `raw/` 下，命名格式为：

```text
<YYYYMMDDTHHMMSSZ>_<seq>_<role>_<cam>[_<part>].<ext>
```

- **时间戳固定 UTC（带 `Z`）**：消除 `P16Gen2`（UTC+8）与本机（UTC-8）16 小时跨机时差歧义。
- **`<seq>` 顺延递增防覆写**：重启 Viewer 时扫描 `captures.jsonl`、已写文件与尚未登记的 `.reserve` 序号取 `max_seq + 1`（4 位补零如 `0001`），严禁从 `0001` 重数覆写旧文件。
- **一站多文件绑定**：一次采集产出多个文件（如 3 帧光场 TIFF + 1 帧雷达 NPZ）时，共享同一个 `<YYYYMMDDTHHMMSSZ>_<seq>_<role>_<cam>` 前缀并用 `_<part>` 区分（如 `_lf0.tiff`、`_lidar0.npz`），在 `captures.jsonl` 同一条记录的 `files` 数组中绑定。
- **`<role>` 允许值**：`data`（正式目标图）、`white`（白场）、`dark`（暗场）、`anchor`（15 s 原地锚点复核）、`bringup`（对焦/瞄准试拍）。
- **`<cam>` 固定短码**（与 [AGENTS.md](../../AGENTS.md) 唯一实体机身一一对应，短码与 SN 冲突时代码直接报错）：
  - `m13` -> `CFR24070004`（`MARS-6500 13×13`，未镀铬）
  - `m9` -> `CFR24070002`（`MARS-6500 9×9`，已镀铬）
  - `mer3` -> `MAE26070011`（`MER3 7×7`，未镀铬）

---

写入时以数据根（主题目录的父目录）下一份常驻的 `.capture_store.lock` 串行化元数据操作。锁不随空主题清理。调用方在取得 `allocate_capture()` 的路径后独占写入本次负载，全部文件写完关闭后再用分配的 ID、序号、采集时间和机身调用 `append_capture()`。JSONL 刷盘只覆盖记录本身，负载持久化由写图端负责。正常退出时先等本 Viewer 的写图线程结束，再调用 `cleanup_if_empty()`。未开始采集的 Viewer 零写盘；进程中止可能留下预约或未登记的图，重开时跳过其序号。多机同步以采集端时间线为准，本机副本供只读分析。

本阶段提供公共模块与 CLI 参数注册函数，现役 Viewer 接入和现场部署另行实施。包安装使用 `lf_common.capture_store`，在独立工具目录可直接导入同一份 `capture_store.py`。机身映射由单测对照 `lf_common.camera.MARS_MLA_SN_MAP`，单文件模式仅依赖标准库。

## 三、`captures.jsonl` 时间线与白/暗场归属规则

`raw/captures.jsonl` 采用**只追加 JSONL**（UTF-8，每条记录以 LF 结束，`allow_nan=False`，追加后 `fsync`），分三类记录：

1. **`record_type: "capture"`**：每张图或每站追加一行，记录 `capture_id`、`seq`、`captured_at_utc`、`role`、`files`（`raw/` 内纯文件名，禁止子路径或 `..`）、`tag`、`note` 及 `hardware` 快照（`camera_sn`、`camera_tag`、`lens`、`exp_ms`、`gain_db`、`black_level`、`pixel_format`、`temp_sensor_c`、`temp_mainboard_c`、`zoom_pos`、`focus_pos`、`aperture`）。
2. **`record_type: "invalidate"`**：撤销或事后 QA 判废坏帧（行人遮挡、忘揭盖、打滑）时追加一条指向 `target_capture_id` 的作废记录与原因，不依赖物理删文件，下游通过 `iter_captures()` 自动跳过作废项。
3. **`record_type: "event"`**：记录 `power_on`（开机上电）、`hardware_change`（拆装/换镜头/碰环/改光圈）、`move_location`（迁楼层/搬台架）、`note`（一般现场笔记），默认同步追加到人类可读的 `notes.md`。

严格读取会报告损坏行。恢复读取 `read_records(strict=False)` 只略过末尾未完成的 JSON/UTF-8 片段；下次追加在锁内移除该片段。末条完整对象缺少换行时先补 LF。已换行的损坏记录会阻止写入。`notes.md` 是事件镜像，两次写入之间退出可能缺一条笔记，以 JSONL 为准。

**白场与暗场不靠采集时手工填“覆盖范围”**：
- 采集阶段只要求白/暗场与目标图一样如实落进 `captures.jsonl`（带时间戳、硬件状态与物理断点事件）。
- 分析阶段通过 `CaptureStore.find_matching_ref(target, ref_role)` 按时间线自动匹配最近有效参照，并显式返回目标减参照的 `dt_s`、`d_temp_sensor_c`、`d_temp_mainboard_c`：
  - `dark` 默认要求匹配：`camera_sn`、`exp_ms`、`gain_db`、`black_level`、`pixel_format`（不要求 `zoom_pos`/`focus_pos` 一致）；
  - `white` 默认要求匹配：`camera_sn`、`gain_db`、`black_level`、`pixel_format`、`lens`、`zoom_pos`、`focus_pos`、`aperture`（允许曝光与目标图不同）；
  - 任一必需字段缺失（包括两边均为 `null`）时跳过。固定镜头的不可调项经确认后可显式关闭该项匹配。温差用于诊断，曝光不同的白场由分析端按曝光与黑电平归一化。裸盖/遮盖、光瞳卡和光源颜色等实验条件通过 `ref_tag` 或指定来源筛选。
  - 先按 UTC 物理时间排序，保留原有小数秒；完全同刻才按各自追加行序打破平局。外部目标没有行号且与断点完全同刻时保守阻断。历史资料无法给出同刻先后时应保留不确定性。
  - 若目标图与参照之间存在影响该机身/该角色的 `hardware_change` 事件，默认阻断匹配（防跨拆装错配）；`allow_across_hardware_change=True` 可显式放宽断点限制，返回结果标记是否越过断点。查找只读取当前主题的时间线，跨主题借用参照须由分析端指定来源。

---

## 四、存量数据倒推整理原则

1. **硬路径冻结区不改物理路径**：受 `registry_check.py` V2 依赖的 `runs/calibration/`（73 个 JSON/CSV）、`runs/mer3_7x7_20261012_center_validation/`（1 个 JSON）、ER-16 `runs/mars65_20261015_apertures/`，以及被归档证据脚本硬编码引用的历史目录，保持原物理路径不变，仅做索引关联。
2. **先出只读映射表，核清全部脚本默认路径后再移动**：存量目录合并前必须先扫描 `scripts/tools/` 与 `docs/calibration/` 全部路径引用（例如 `P16Gen2` 上被多个 Viewer 设为默认参数的 `D:\20261201\_4f_bringup`、`D:\20261201\dark_9x9_pla_cap_20261201_155755_CFR24070002\masters`），确认同步改默认值或保留原位后再执行同盘零拷贝移动，并落盘可逆的 `MIGRATION_MAP.json`。
3. **补建历史 `captures.jsonl` 时如实保留未知字段**：历史目录缺失温度或步位时记为 `null`，不伪造数值；合并历史同主题多目录时对重名文件（如两批都含 `pos_001`）加原来源前缀或顺序重编，并为 `files` 的每个成员保留原主机、来源批和完整相对路径；单文件记录可使用 `extra.legacy_rel_path` 以便追溯。

逐批来源、冻结依据和待定的兼容策略见[存量重组预演清单](../../scripts/maintenance/inventory/data_reorg_backtrack_plan.md)。
