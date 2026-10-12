# 登记校验结果

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

- V1 结构：0 错误，6 提示；docs/calibration 中指向未版本化 tmp/ 的链接 199 处
- V2 数值：mismatch 1，source_only 62，unverified_report_only 19，verified 163
- 头条计数：CC-SF-01 一致，CC-SF-02 一致，CC-SF-03 一致，CC-SF-04 一致，CC-RC-01 一致，CC-RC-02 一致，CC-RC-03 一致，CC-RC-04 一致，CC-RC-05 一致，CC-RC-06 一致
- V3 已登记文档问题：KI-01 resolved，KI-02 resolved，KI-03 resolved，KI-04 open，KI-05 open，KI-06 open，KI-07 open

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
| R-E18-20250901 | mismatch | span: 报告1152 vs 源1151.3843 |

## 头条计数复核

| ID | 结论 | 报告 | 重算 | 一致 |
|---|---|---|---|---|
| CC-SF-01 | SF-01 | 15/17 | 15/17 | 是 |
| CC-SF-02 | SF-02 | 13/17 | 13/17 | 是 |
| CC-SF-03 | SF-06 | 20/20 | 20/20 | 是 |
| CC-SF-04 | SF-06 | 17/20 | 17/20 | 是 |
| CC-RC-01 | RC-02 | 20/22 | 20/22 | 是 |
| CC-RC-02 | RC-02 | 2/22 | 2/22 | 是 |
| CC-RC-03 | RC-04 | 21/24 | 21/24 | 是 |
| CC-RC-04 | RC-09 | 5/5 | 5/5 | 是 |
| CC-RC-05 | RC-11 | 13/22 | 13/22 | 是 |
| CC-RC-06 | RC-11 | 8/22 | 8/22 | 是 |

## V3 文档问题跟踪

| ID | 状态 | 文件 | 说明 |
|---|---|---|---|
| KI-01 | resolved | `docs/dataset_inventory.md` | dataset_inventory.md 无条件写“fieldoffset 不共享” |
| KI-02 | resolved | `docs/calibration/experiments/20261007_residual_structure_e20.md` | E20把单折A值写成“折均值” |
| KI-03 | resolved | `docs/calibration/families.md` | MER3 7×7线未进入家族登记 |
| KI-04 | open | `docs/calibration/coverage_matrix.json` | MER3 7×7线未进入覆盖矩阵 |
| KI-05 | open | `scripts/calibration_validation/validate_historical_delivery.py` | 交付校验器硬编码E01–E46与59工作组 |
| KI-06 | open | `docs/calibration/conclusions.md` | 持续结论把E16的扰动符号写成“∓9.9/±9.9/∓9.8” |
| KI-07 | open | `docs/calibration/experiments/20261005_cross_family_e18.md` | E18误差模式表中0901深度跨度写作1152mm |

## V5 范围规则影响

- SR-01：22 个结果行（被 14 条结论引用），结局分布 n/a×9, ns×8, −×1, 双改善×1, 取舍×1, 斜率+×2
- SR-02：12 个结果行（被 7 条结论引用），结局分布 n/a×5, 取舍×4, 斜率+×2, 斜率−×1
- SR-03：2 个结果行（被 2 条结论引用），结局分布 取舍×2
