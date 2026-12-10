# LF calibration v2

光场前端、中心相机、结构光投影、视差–深度关系与场偏移的标定代码及研究记录。

## 持续推进的固定入口

**[光场标定研究大本营](docs/calibration/README.md)**

这里维护当前数据家族、证据入口、未决项和实验推进顺序。新的标定整理/验证任务先从该入口恢复上下文。

- [活状态板](docs/calibration/STATE.md)（开工先读，或运行 `python scripts/brief.py`）
- [数据家族登记](docs/calibration/families.md)
- [历史资产盘点与统一验证框架](docs/calibration/audits/20260925/README.md)
- [H盘补充盘点](docs/calibration/audits/20260925/hdrive_supplement_20260930.md)
- [现有数据处理流程](docs/pipeline/dataset_processing_flows.md)

生产实现位于`algorithms/`、`pipelines/`、`configs/`，公共采集/台架/IO/Viewer底座位于`lf_common/`，可复用核查与维护工具位于`scripts/`。大型原始数据保留在现有盘符和远端目录；仓库内的报告明确记录实际路径与来源。

## 仓库目录概览

| 目录 | 职责 |
|---|---|
| `lf_common/` | 公共底座包：大恒相机接口（`camera.py`）、双 `EAFN` 安全控制（`rig.py`）、原子 TIFF/JSON/统计（`io.py`）、嵌入式 HTTP Viewer 壳与静态模板（`viewer.py`、`static/`） |
| `algorithms/`、`pipelines/`、`configs/` | 核心光场前端预处理、中心标定、深度投影、场标定/光度细化生产实现与数据集配置 |
| `scripts/tools/` | 现役台架采集、标定、Live Viewer 与分析脚本（逐步统一至 `lf_common`） |
| `scripts/calibration_validation/` | 标定知识登记校验（`registry_check.py`、`doc_state_check.py`、`errata_check.py`）与历史离线复核脚本 |
| `scripts/maintenance/` | 仓内盘点与本地未跟踪数据整理工具（含默认 `--dry-run` 的 `reorganize_local_data.py` 与 `inventory/` 台账） |
| `scripts/hooks/` | Git 原生提交校验钩子（`pre-commit`） |
| `tests/` | `pytest` 离线自动化测试（`lf_common` 单元测试、Viewer/CLI 冒烟测试、维护与校验测试） |
| `docs/` | 研究文档、实验报告（`docs/calibration/experiments/`）、版本化证据包（`docs/calibration/evidence/`）、知识登记（`docs/calibration/registry/`）及管线说明（`docs/pipeline/`） |
| `outputs/` | 版本化 CAD / 3D 打印包与标定板产物（原 `output/pdf/` 标定板 PDF 已归位至 `outputs/calibration-boards/`；`/output/` 已列入 `.gitignore`） |
| `archive/` | 历史研究脚本、分析包与早期检查工具归档 |
| `matlab/`、`third_party/` | MATLAB 辅助脚本与第三方只读依赖 |
| `runs/`、`scratch/`、`tmp/`（`.gitignore` 排除） | 本地未跟踪运行产物：历史文档中记为 `tmp/calibration/...`、`tmp/mer3_7x7_...` 的产物对应本机 `runs/`，其余 `tmp/...` 对应 `scratch/`（脚本内通过 `configs.contracts.resolve_runtime_path` 自动映射） |
