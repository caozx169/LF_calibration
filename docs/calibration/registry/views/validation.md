# 登记校验结果

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

- V1 结构：0 错误，0 提示；docs/calibration 中指向未版本化 tmp/ 的链接 199 处
- V2 数值：mismatch 1，source_only 327，unverified_report_only 22，verified 821，verified_double_rounding 6
- 头条计数：CC-SF-01 一致，CC-SF-02 一致，CC-SF-03 一致，CC-SF-04 一致，CC-RC-01 一致，CC-RC-02 一致，CC-RC-03 一致，CC-RC-04 一致，CC-RC-05 一致，CC-RC-06 一致，CC-FE-01 一致，CC-FE-02 一致，CC-FE-03 一致，CC-FE-04 一致，CC-FE-05 一致，CC-FE-06 一致，CC-FE-07 一致，CC-FE-08 一致，CC-TX-01 一致，CC-TX-02 一致，CC-TX-03 一致，CC-TX-04 一致，CC-TX-05 一致，CC-TX-06 一致，CC-TX-07 一致，CC-TX-08 一致，CC-TX-09 一致，CC-SR-01 一致，CC-MO-01 一致，CC-MO-02 一致，CC-MO-03 一致，CC-MO-04 一致，CC-MO-05 一致，CC-MO-06 一致，CC-MO-07 一致，CC-MO-08 一致，CC-MO-09 一致，CC-MO-10 一致，CC-MO-11 一致
- V3 已登记文档问题：KI-01 resolved，KI-02 resolved，KI-03 resolved，KI-04 resolved，KI-05 resolved，KI-06 resolved，KI-07 resolved，KI-08 resolved，KI-09 open

## V2 不一致与取数问题

| 结果行 | 状态 | 明细 |
|---|---|---|
| R-E39-scene-real-20251031 | verified_double_rounding | mae_current: 报告17.42 vs 源17.4146（两次取整）; mae_full: 报告17.42 vs 源17.4148（两次取整） |
| R-E39-scene-real-20260524 | verified_double_rounding | mae_current: 报告78.84 vs 源78.8345（两次取整） |
| R-E39-lattice-real-20251031 | verified_double_rounding | mae_ideal: 报告17.42 vs 源17.4146（两次取整） |
| R-E39-lattice-real-20260524 | verified_double_rounding | mae_ideal: 报告78.84 vs 源78.8345（两次取整） |
| R-E39-lattice-real-20260526_2 | verified_double_rounding | mae_smooth: 报告20.65 vs 源20.6551（两次取整） |
| R-E44-motion-20251222 | verified_double_rounding | center_rms: 报告0.0805 vs 源0.0804（两次取整） |
| R-E10-pair-prefield-pnp-sl | mismatch | delta_mean: 报告+0.101 vs 源-0.1014；已登记 KI-09（保留原报告） |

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
| CC-FE-01 | FE-01 | 5/5 | 5/5 | 是 |
| CC-FE-02 | FE-01 | 4/5 | 4/5 | 是 |
| CC-FE-03 | FE-02 | 5/5 | 5/5 | 是 |
| CC-FE-04 | FE-02 | 4/5 | 4/5 | 是 |
| CC-FE-05 | FE-03 | 0/15 | 0/15 | 是 |
| CC-FE-06 | FE-03 | 0/15 | 0/15 | 是 |
| CC-FE-07 | FE-14 | 14/15 | 14/15 | 是 |
| CC-FE-08 | FE-14 | 10/15 | 10/15 | 是 |
| CC-TX-01 | TX-05 | 5/5 | 5/5 | 是 |
| CC-TX-02 | TX-05 | 5/5 | 5/5 | 是 |
| CC-TX-03 | TX-05 | 5/5 | 5/5 | 是 |
| CC-TX-04 | TX-05 | 1/5 | 1/5 | 是 |
| CC-TX-05 | TX-07 | 12/12 | 12/12 | 是 |
| CC-TX-06 | TX-07 | 0/4 | 0/4 | 是 |
| CC-TX-07 | TX-08 | 4/5 | 4/5 | 是 |
| CC-TX-08 | TX-08 | 4/5 | 4/5 | 是 |
| CC-TX-09 | TX-01 | 3/3 | 3/3 | 是 |
| CC-SR-01 | X-04 | 1/5 | 1/5 | 是 |
| CC-MO-01 | MO-05 | 20/20 | 20/20 | 是 |
| CC-MO-02 | MO-05 | 434/434 | 434/434 | 是 |
| CC-MO-03 | MO-05 | 12/12 | 12/12 | 是 |
| CC-MO-04 | MO-05 | 221/221 | 221/221 | 是 |
| CC-MO-05 | MO-05 | 427/434 | 427/434 | 是 |
| CC-MO-06 | MO-05 | 214/221 | 214/221 | 是 |
| CC-MO-07 | MO-03 | 24/24 | 24/24 | 是 |
| CC-MO-08 | MO-05 | 371/371 | 371/371 | 是 |
| CC-MO-09 | MO-05 | 17/17 | 17/17 | 是 |
| CC-MO-10 | MO-02 | 12/17 | 12/17 | 是 |
| CC-MO-11 | MO-02 | 10/10 | 10/10 | 是 |

## V3 文档问题跟踪

| ID | 状态 | 文件 | 说明 |
|---|---|---|---|
| KI-01 | resolved | `docs/dataset_inventory.md` | dataset_inventory.md 无条件写“fieldoffset 不共享” |
| KI-02 | resolved | `docs/calibration/experiments/20261007_residual_structure_e20.md` | E20把单折A值写成“折均值” |
| KI-03 | resolved | `docs/calibration/families.md` | MER3 7×7线未进入家族登记 |
| KI-04 | resolved | `docs/calibration/coverage_matrix.json` | MER3 7×7线未进入覆盖矩阵 |
| KI-05 | resolved | `scripts/calibration_validation/validate_historical_delivery.py` | 交付校验器硬编码E01–E46与59工作组 |
| KI-06 | resolved | `docs/calibration/conclusions.md` | 持续结论把E16的扰动符号写成“∓9.9/±9.9/∓9.8” |
| KI-07 | resolved | `docs/calibration/experiments/20261005_cross_family_e18.md` | E18误差模式表中0901深度跨度写作1152mm |
| KI-08 | resolved | `docs/calibration/experiments/20261009_historical_frontend_checks_e26.md` | E26资产表中0526的401.60ppm缺少解读 |
| KI-09 | open | `docs/calibration/experiments/20261002_model_2x2_column.md` | E10同帧配对表PnP/SL均值差符号错误 |

## V5 范围规则影响

- SR-01：120 个结果行（被 33 条结论引用），结局分布 n/a×57, ns×16, Δ<0×26, Δ≥0×12, ↑×4, −×1, 双改善×1, 取舍×1, 斜率+×2
- SR-02：54 个结果行（被 15 条结论引用），结局分布 +×10, n/a×27, ns×10, 取舍×4, 斜率+×2, 斜率−×1
- SR-03：2 个结果行（被 2 条结论引用），结局分布 取舍×2
