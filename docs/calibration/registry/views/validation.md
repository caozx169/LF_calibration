# 登记校验结果

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

- V1 结构：0 错误，0 提示；docs/calibration 中指向未版本化 tmp/ 的链接 0 处；版本化证据副本 196 个（逐个核对sha256）
- V2 数值：source_only 1193，unverified_report_only 22，verified 861，verified_double_rounding 6，verified_generated_table 142
- 头条计数：CC-LM-85 一致，CC-LM-86 一致，CC-SF-01 一致，CC-SF-02 一致，CC-SF-03 一致，CC-SF-04 一致，CC-RC-01 一致，CC-RC-02 一致，CC-RC-03 一致，CC-RC-04 一致，CC-RC-05 一致，CC-RC-06 一致，CC-FE-01 一致，CC-FE-02 一致，CC-FE-03 一致，CC-FE-04 一致，CC-FE-05 一致，CC-FE-06 一致，CC-FE-07 一致，CC-FE-08 一致，CC-TX-01 一致，CC-TX-02 一致，CC-TX-03 一致，CC-TX-04 一致，CC-TX-05 一致，CC-TX-06 一致，CC-TX-07 一致，CC-TX-08 一致，CC-TX-09 一致，CC-SR-01 一致，CC-MO-01 一致，CC-MO-02 一致，CC-MO-03 一致，CC-MO-04 一致，CC-MO-05 一致，CC-MO-06 一致，CC-MO-07 一致，CC-MO-08 一致，CC-MO-09 一致，CC-MO-10 一致，CC-MO-11 一致，CC-CI-01 一致，CC-CI-02 一致，CC-CI-03 一致，CC-CI-04 一致，CC-CI-05 一致，CC-CI-06 一致，CC-CI-07 一致，CC-CI-08 一致，CC-CI-09 一致，CC-CI-10 一致，CC-CI-11 一致，CC-CI-12 一致，CC-CI-13 一致，CC-CI-14 一致，CC-CI-15 一致，CC-CI-16 一致，CC-CI-17 一致，CC-CI-18 一致，CC-CI-19 一致，CC-CI-20 一致，CC-CI-21 一致，CC-CI-22 一致，CC-CI-23 一致，CC-CI-24 一致，CC-CI-25 一致，CC-CI-26 一致，CC-CI-27 一致，CC-CI-28 一致，CC-CI-29 一致，CC-CI-30 一致，CC-CI-31 一致，CC-CI-32 一致，CC-CI-33 一致，CC-CI-34 一致，CC-CI-35 一致，CC-CI-36 一致，CC-CI-37 一致，CC-CI-38 一致，CC-CI-39 一致，CC-CI-40 一致，CC-CI-41 一致，CC-CI-42 一致，CC-CI-43 一致，CC-CI-44 一致，CC-CI-45 一致，CC-CI-46 一致，CC-LM-10 一致，CC-LM-11 一致，CC-LM-12 一致，CC-LM-13 一致，CC-LM-14 一致，CC-LM-15 一致，CC-LM-16 一致，CC-LM-17 一致，CC-LM-18 一致，CC-LM-19 一致，CC-LM-20 一致，CC-LM-21 一致，CC-LM-22 一致，CC-LM-23 一致，CC-LM-24 一致，CC-LM-25 一致，CC-LM-26 一致，CC-LM-27 一致，CC-LM-28 一致，CC-LM-29 一致，CC-LM-30 一致，CC-LM-31 一致，CC-LM-32 一致，CC-LM-33 一致，CC-LM-01 一致，CC-LM-02 一致，CC-LM-03 一致，CC-LM-04 一致，CC-LM-40 一致，CC-LM-41 一致，CC-LM-42 一致，CC-LM-43 一致，CC-LM-45 一致，CC-LM-46 一致，CC-LM-47 一致，CC-LM-50 一致，CC-LM-51 一致，CC-LM-52 一致，CC-LM-53 一致，CC-LM-55 一致，CC-LM-56 一致，CC-LM-57 一致，CC-LM-60 一致，CC-LM-61 一致，CC-LM-62 一致，CC-LM-70 一致，CC-LM-71 一致，CC-LM-72 一致，CC-LM-73 一致，CC-LM-74 一致，CC-LM-75 一致，CC-LM-76 一致，CC-LM-77 一致，CC-LM-78 一致，CC-LM-79 一致，CC-LM-80 一致，CC-LM-81 一致，CC-LM-82 一致，CC-LM-83 一致，CC-LM-84 一致
- V3 已登记文档问题：KI-01 resolved，KI-02 resolved，KI-03 resolved，KI-04 resolved，KI-05 resolved，KI-06 resolved，KI-07 resolved，KI-08 resolved，KI-09 resolved，KI-10 resolved

## V2 不一致与取数问题

| 结果行 | 状态 | 明细 |
|---|---|---|
| R-E39-scene-real-20251031 | verified_double_rounding | mae_current: 报告17.42 vs 源17.4146（两次取整）; mae_full: 报告17.42 vs 源17.4148（两次取整） |
| R-E39-scene-real-20260524 | verified_double_rounding | mae_current: 报告78.84 vs 源78.8345（两次取整） |
| R-E39-lattice-real-20251031 | verified_double_rounding | mae_ideal: 报告17.42 vs 源17.4146（两次取整） |
| R-E39-lattice-real-20260524 | verified_double_rounding | mae_ideal: 报告78.84 vs 源78.8345（两次取整） |
| R-E39-lattice-real-20260526_2 | verified_double_rounding | mae_smooth: 报告20.65 vs 源20.6551（两次取整） |
| R-E44-motion-20251222 | verified_double_rounding | center_rms: 报告0.0805 vs 源0.0804（两次取整） |

## 头条计数复核

| ID | 结论 | 报告 | 重算 | 一致 |
|---|---|---|---|---|
| CC-LM-85 | LM-15 | 12/12 | 12/12 | 是 |
| CC-LM-86 | LM-15 | 29/29 | 29/29 | 是 |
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
| CC-CI-01 | CI-01 | 7/17 | 7/17 | 是 |
| CC-CI-02 | CI-01 | 1/17 | 1/17 | 是 |
| CC-CI-03 | CI-02 | 14/17 | 14/17 | 是 |
| CC-CI-04 | CI-01 | 4/17 | 4/17 | 是 |
| CC-CI-05 | CI-01 | 0/17 | 0/17 | 是 |
| CC-CI-06 | CI-02 | 12/17 | 12/17 | 是 |
| CC-CI-07 | CI-01 | 160/160 | 160/160 | 是 |
| CC-CI-08 | CI-01 | 20/20 | 20/20 | 是 |
| CC-CI-09 | CI-01 | 17/20 | 17/20 | 是 |
| CC-CI-10 | CI-03 | 106/107 | 106/107 | 是 |
| CC-CI-11 | CI-03 | 4/4 | 4/4 | 是 |
| CC-CI-12 | CI-03 | 118/118 | 118/118 | 是 |
| CC-CI-13 | CI-03 | 118/118 | 118/118 | 是 |
| CC-CI-14 | CI-04 | 24/58 | 24/58 | 是 |
| CC-CI-15 | CI-04 | 32/58 | 32/58 | 是 |
| CC-CI-16 | CI-04 | 2/58 | 2/58 | 是 |
| CC-CI-17 | CI-04 | 24/24 | 24/24 | 是 |
| CC-CI-18 | CI-04 | 24/24 | 24/24 | 是 |
| CC-CI-19 | CI-04 | 24/24 | 24/24 | 是 |
| CC-CI-20 | CI-04 | 24/24 | 24/24 | 是 |
| CC-CI-21 | CI-04 | 24/24 | 24/24 | 是 |
| CC-CI-22 | CI-04 | 19/24 | 19/24 | 是 |
| CC-CI-23 | CI-04 | 19/19 | 19/19 | 是 |
| CC-CI-24 | CI-06 | 5/5 | 5/5 | 是 |
| CC-CI-25 | CI-05 | 14/14 | 14/14 | 是 |
| CC-CI-26 | CI-07 | 0/15 | 0/15 | 是 |
| CC-CI-27 | CI-07 | 0/15 | 0/15 | 是 |
| CC-CI-28 | CI-07 | 1/2 | 1/2 | 是 |
| CC-CI-29 | CI-07 | 0/2 | 0/2 | 是 |
| CC-CI-30 | CI-07 | 5/15 | 5/15 | 是 |
| CC-CI-31 | CI-07 | 12/15 | 12/15 | 是 |
| CC-CI-32 | CI-07 | 4/15 | 4/15 | 是 |
| CC-CI-33 | CI-07 | 10/15 | 10/15 | 是 |
| CC-CI-34 | CI-07 | 2/2 | 2/2 | 是 |
| CC-CI-35 | CI-07 | 2/2 | 2/2 | 是 |
| CC-CI-36 | CI-07 | 0/2 | 0/2 | 是 |
| CC-CI-37 | CI-07 | 2/2 | 2/2 | 是 |
| CC-CI-38 | CI-01 | 3/17 | 3/17 | 是 |
| CC-CI-39 | CI-01 | 8/17 | 8/17 | 是 |
| CC-CI-40 | CI-07 | 3/15 | 3/15 | 是 |
| CC-CI-41 | CI-07 | 8/15 | 8/15 | 是 |
| CC-CI-42 | CI-07 | 0/2 | 0/2 | 是 |
| CC-CI-43 | CI-07 | 0/2 | 0/2 | 是 |
| CC-CI-44 | CI-01 | 0/17 | 0/17 | 是 |
| CC-CI-45 | CI-01 | 0/17 | 0/17 | 是 |
| CC-CI-46 | CI-01 | 2/17 | 2/17 | 是 |
| CC-LM-10 | LM-02 | 0/3 | 0/3 | 是 |
| CC-LM-11 | LM-02 | 0/3 | 0/3 | 是 |
| CC-LM-12 | LM-02 | 0/3 | 0/3 | 是 |
| CC-LM-13 | LM-02 | 1/3 | 1/3 | 是 |
| CC-LM-14 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-15 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-16 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-17 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-18 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-19 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-20 | LM-02 | 3/8 | 3/8 | 是 |
| CC-LM-21 | LM-02 | 3/8 | 3/8 | 是 |
| CC-LM-22 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-23 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-24 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-25 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-26 | LM-02 | 1/3 | 1/3 | 是 |
| CC-LM-27 | LM-02 | 0/3 | 0/3 | 是 |
| CC-LM-28 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-29 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-30 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-31 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-32 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-33 | LM-02 | 3/3 | 3/3 | 是 |
| CC-LM-01 | LM-01 | 12/12 | 12/12 | 是 |
| CC-LM-02 | LM-01 | 8/12 | 8/12 | 是 |
| CC-LM-03 | LM-03 | 14/14 | 14/14 | 是 |
| CC-LM-04 | LM-03 | 14/14 | 14/14 | 是 |
| CC-LM-40 | LM-06 | 204/204 | 204/204 | 是 |
| CC-LM-41 | LM-06 | 96/96 | 96/96 | 是 |
| CC-LM-42 | LM-07 | 8/19 | 8/19 | 是 |
| CC-LM-43 | LM-07 | 11/19 | 11/19 | 是 |
| CC-LM-45 | LM-08 | 5/21 | 5/21 | 是 |
| CC-LM-46 | LM-09 | 6/6 | 6/6 | 是 |
| CC-LM-47 | LM-09 | 89/89 | 89/89 | 是 |
| CC-LM-50 | LM-12 | 20/20 | 20/20 | 是 |
| CC-LM-51 | LM-12 | 4/20 | 4/20 | 是 |
| CC-LM-52 | LM-12 | 21/21 | 21/21 | 是 |
| CC-LM-53 | LM-12 | 9/21 | 9/21 | 是 |
| CC-LM-55 | LM-05 | 33/37 | 33/37 | 是 |
| CC-LM-56 | LM-04 | 31/41 | 31/41 | 是 |
| CC-LM-57 | LM-04 | 10/41 | 10/41 | 是 |
| CC-LM-60 | LM-02 | 41/41 | 41/41 | 是 |
| CC-LM-61 | LM-02 | 12/41 | 12/41 | 是 |
| CC-LM-62 | LM-02 | 29/41 | 29/41 | 是 |
| CC-LM-70 | LM-06 | 31/96 | 31/96 | 是 |
| CC-LM-71 | LM-06 | 9/96 | 9/96 | 是 |
| CC-LM-72 | LM-06 | 15/96 | 15/96 | 是 |
| CC-LM-73 | LM-06 | 6/96 | 6/96 | 是 |
| CC-LM-74 | LM-06 | 12/96 | 12/96 | 是 |
| CC-LM-75 | LM-06 | 9/96 | 9/96 | 是 |
| CC-LM-76 | LM-06 | 4/96 | 4/96 | 是 |
| CC-LM-77 | LM-06 | 6/96 | 6/96 | 是 |
| CC-LM-78 | LM-06 | 3/96 | 3/96 | 是 |
| CC-LM-79 | LM-06 | 1/96 | 1/96 | 是 |
| CC-LM-80 | LM-07 | 120/120 | 120/120 | 是 |
| CC-LM-81 | LM-08 | 79/79 | 79/79 | 是 |
| CC-LM-82 | LM-13 | 147/147 | 147/147 | 是 |
| CC-LM-83 | LM-11 | 4862/4862 | 4862/4862 | 是 |
| CC-LM-84 | LM-14 | 41/41 | 41/41 | 是 |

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
| KI-09 | resolved | `docs/calibration/experiments/20261002_model_2x2_column.md` | E10同帧配对表PnP/SL均值差符号错误 |
| KI-10 | resolved | `docs/calibration/experiments/20261009_historical_field_asset_identity_e33.md` | E33的418副本帧未区分412帧姿态绑定覆盖 |

## V5 范围规则影响

- SR-01：240 个结果行（被 41 条结论引用），结局分布 n/a×177, ns×16, Δ<0×26, Δ≥0×12, ↑×4, −×1, 双改善×1, 取舍×1, 斜率+×2
- SR-02：78 个结果行（被 16 条结论引用），结局分布 +×10, n/a×51, ns×10, 取舍×4, 斜率+×2, 斜率−×1
- SR-03：10 个结果行（被 5 条结论引用），结局分布 n/a×8, 取舍×2
