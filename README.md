# LF calibration v2

光场前端、中心相机、结构光投影、视差–深度关系与场偏移的标定代码及研究记录。

## 持续推进的固定入口

**[光场标定研究大本营](docs/calibration/README.md)**

这里维护当前数据家族、证据入口、未决项和实验推进顺序。新的标定整理/验证任务先从该入口恢复上下文。

- [数据家族登记](docs/calibration/families.md)
- [历史资产盘点与统一验证框架](docs/calibration/audits/20260925/README.md)
- [H盘补充盘点](docs/calibration/audits/20260925/hdrive_supplement_20260930.md)
- [现有数据处理流程](docs/pipeline/dataset_processing_flows.md)

生产实现位于`algorithms/`、`pipelines/`、`configs/`，可复用核查工具位于`scripts/`。大型原始数据保留在现有盘符和远端目录；仓库内的报告明确记录实际路径与来源。
