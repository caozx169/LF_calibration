# 报告引用证据（版本化副本）

返回 [标定研究大本营](../README.md)。

`docs/calibration` 各报告原先有199处链接指向不进版本库的 `tmp/`。2026-10-13起，这些被引用的小文件原样复制到本目录，报告链接改指这里；换一台机器或清理 `tmp/` 后，报告仍能打开它引用的表、图和summary。

- **路径规则**：`tmp/calibration/<实验目录>/<子路径>` → `evidence/<实验目录>/<子路径>`；MER3的 `tmp/<目录>/<子路径>` → `evidence/<目录>/<子路径>`。与 `tmp/` 一一对应，可直接按路径找回原件。
- **范围**：190个被报告直接链接的文件（其中E39 `angular_common/` 目录链接改指其 `findings.md`），加上这些Markdown快照自身链接的6张同目录图，共196个、约40 MB。另有5处链接指向整个产物目录（E26、E31、E35、E37、E39），这些目录很大，仍留在 `tmp/`，报告里改为纯文本路径。
- **一致性**：[MANIFEST.json](MANIFEST.json) 逐文件记录原路径、字节数、sha256与引用它的报告；`registry_check.py` 每次运行都重新核对哈希。副本不改动，内部链接保持原样。
- **未包括**：登记 `results.yaml` 取数规则读取的源文件仍指向 `tmp/`，那是另一个依赖闭包，尚未迁移。原始图、稠密预测、缓存与拟合中间包不进库。

新实验沿用此规则：报告引用的小表、summary和图复制到这里，大型产物留在 `tmp/`。

## 2026-10-13 工作目录映射

本次整理只移动磁盘工作目录：`tmp/calibration/<路径>` 对应 `runs/calibration/<路径>`，`tmp/mer3_7x7_<目录>/<路径>` 对应 `runs/mer3_7x7_<目录>/<路径>`；其余原仓库 `tmp/<路径>` 对应 `scratch/<路径>`。新实验的中间产物使用 `runs/calibration/`。

以上原路径说明、[MANIFEST.json](MANIFEST.json) 的 original path 字段、E33 asset manifest、登记中的历史路径与选择器保留原值。证据快照的字节和 SHA256 不变。`registry_check.py` 在读取磁盘文件时解析旧路径映射；生成视图仍由它生成。本节是工作目录说明，不改写历史记录。
