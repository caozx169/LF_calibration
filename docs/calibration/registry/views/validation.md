# 登记校验结果

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

- V1 结构：0 错误，6 提示；docs/calibration 中指向未版本化 tmp/ 的链接 199 处
- V2 数值：mismatch 4，source_only 32，unverified_report_only 16，verified 85
- V3 已登记文档问题：KI-01 open，KI-02 open，KI-03 resolved，KI-04 open，KI-05 open

## V1 提示

- DS-MER3-20261010-white has no coverage-matrix workgroup
- DS-MER3-20261010-foam-dark has no coverage-matrix workgroup
- DS-MER3-20261010-checker-trial has no coverage-matrix workgroup
- DS-MER3-20261012-checker has no coverage-matrix workgroup
- DS-MER3-20261012-aperture has no coverage-matrix workgroup
- DS-MER3-20261012-pupil-mask has no coverage-matrix workgroup

## V2 不一致与取数问题

| 结果行 | 状态 | 明细 |
|---|---|---|
| R-E20-20251222 | mismatch | A: 报告-16719 vs 源-16742.0420 |
| R-E20-20260526_2 | mismatch | A: 报告-3493 vs 源-3494.8584 |
| R-E20-20260526 | mismatch | A: 报告-712 vs 源-705.9022 |
| R-E20-20260524 | mismatch | A: 报告-6321 vs 源-6334.8388 |

## V3 文档问题跟踪

| ID | 状态 | 文件 | 说明 |
|---|---|---|---|
| KI-01 | open | `docs/dataset_inventory.md` | dataset_inventory.md 无条件写“fieldoffset 不共享” |
| KI-02 | open | `docs/calibration/experiments/20261007_residual_structure_e20.md` | E20把单折A值写成“折均值” |
| KI-03 | resolved | `docs/calibration/families.md` | MER3 7×7线未进入家族登记 |
| KI-04 | open | `docs/calibration/coverage_matrix.json` | MER3 7×7线未进入覆盖矩阵 |
| KI-05 | open | `scripts/calibration_validation/validate_historical_delivery.py` | 交付校验器硬编码E01–E46与59工作组 |

## V5 范围规则影响

- SR-01：14 个结果行（被 6 条结论引用），结局分布 n/a×5, ns×8, −×1
