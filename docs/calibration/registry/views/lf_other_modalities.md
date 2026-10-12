# LF-only、未绑定图域与其他模态（LM簇）

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

表间单位/参考不同，不跨表排名。已确认的型号、MLA与镜头不自动绑定机身个体、对焦、安装或当前参数。

## 内圈留目标视角轨迹（E31，native output px）

| 批次 / set | MLA / 等级 | 原强度 线性→二阶 | 归一强度 线性→二阶 |
|---|---|---|---|
| 20250505 / focus1 | unknown / unknown | 0.0779→0.0925 | 0.0783→0.0921 |
| 20250505 / focus2 | unknown / unknown | 0.0798→0.0960 | 0.0812→0.0949 |
| 20250702 / center | unknown / unknown | 0.0830→0.0361 | 0.0802→0.0357 |
| 20250702 / random | unknown / unknown | 0.0820→0.0360 | 0.0816→0.0355 |
| 20251021 / center | MLA-65MP-13x13 / user_confirmed | 0.0586→0.0504 | 0.0558→0.0518 |
| 20251021 / checkboard | MLA-65MP-13x13 / user_confirmed | 0.0493→0.0490 | 0.0492→0.0501 |
| 20251021 / mtf | MLA-65MP-13x13 / user_confirmed | 0.0501→0.0425 | 0.0485→0.0452 |
| 20251021 / random | MLA-65MP-13x13 / user_confirmed | 0.0534→0.0472 | 0.0516→0.0475 |
| 20251021 / real | MLA-65MP-13x13 / user_confirmed | 0.0484→0.0512 | 0.0486→0.0519 |
| 20251024 / circle | unknown / unknown | 0.2315→0.1543 | 0.2130→0.1535 |
| 20251024 / mtf | unknown / unknown | 0.2368→0.1550 | 0.2133→0.1542 |
| 20251029 / circle | MLA-65MP-13x13 / user_confirmed | 0.0911→0.0696 | 0.0877→0.0708 |

## 未绑定二维图域（E34，各自拟合图域px）

| 协议数据ID | 选取/有效 | radial2 RMS / 条件留出RMS | fx LOO std pinhole / radial2 (%) |
|---|---|---|---|
| DS-unbound-2d-d-20250312-checkboard-776x1037-images | 10/10 | 0.091 / 0.083 | 1.459 / 1.405 |
| DS-unbound-2d-d-20250320-checkboard_extrin-776x1037-images | 15/13 | 0.473 / 0.144 | 21.909 / 23.491 |
| DS-unbound-2d-d-20250320-checkboard_intrin-776x1037-images | 24/20 | 0.394 / 0.121 | 1.117 / 1.598 |
| DS-unbound-2d-d-20250417-checkboard-537x717-images | 18/17 | 0.714 / 0.082 | 2.105 / 2.988 |
| DS-unbound-2d-h-20250417-checkboard-7000x9344-bmp | 18/17 | 1.551 / 0.484 | 4.266 / 3.440 |
| DS-unbound-2d-d-20241209-checkboard-2328x3111-tif | 15/15 | 0.563 / 0.488 | 0.226 / 0.352 |
| DS-unbound-2d-d-1018-Tor_20231018_19_26_07_2-379x499-tif | 22/19 | 0.536 / 0.537 | 0.394 / 0.090 |
| DS-unbound-2d-e-20250610-checkboard-918x1368-avi | 9/9 | 0.257 / 0.262 | 178.531 / 245.400 |

## 历史几何处理协议（E35，相对本协议参考mm）

| 协议 | raw→field | 胜帧/帧 | 共同/参考角点 |
|---|---|---|---|
| 0620_circle37_raw | 14.080→6.659 | 21/21 | 1848/1848 |
| 0620_cross9_raw | 12.715→6.164 | 21/21 | 1848/1848 |
| 0824_replay_cross9_raw | 8.786→4.178 | 11/11 | 968/968 |
| 0824_corrected_cross9_raw | 11.630→4.837 | 12/12 | 1056/1056 |
| 0824_corrected_cross9_priorfield | 2.692→2.007 | 12/12 | 1056/1056 |
| 0824_corrected_cross9_raw_frozen_replay_K | 7.685→3.185 | 12/12 | 1056/1056 |

六协议89次帧出现仅对应44源路径；corrected含弱K约束，冻结存量K单列为诊断。

## LF–ToF保存数组与页面覆盖（E36）

| 子集 | 同stem对 | 有效深度帧中位(%) | 深度中位mm | raw / 归一共同点帧中位 |
|---|---|---|---|---|
| LF_ToF_paired_data_01 | 20/20 | 94.758 | 1079.25 | 0 / 31 |
| LF_ToF_paired_data_02 | 21/21 | 60.765 | 763.25 | 0 / 1 |

保存depth为已配准页输出；缺原生ToF K/T、同步和角域生成，不是独立公制真值。

## 覆盖、失败与计数

| ID | 内容 | 报告/登记 | 重算 | 一致 |
|---|---|---|---|---|
| CC-LM-85 | 早期双倍角步chosen页面内容绑定数 | 12/12 | 12/12 | 是 |
| CC-LM-86 | 后期单倍角步chosen页面内容绑定数 | 29/29 | 29/29 | 是 |
| CC-LM-10 | E31 0505 focus1 raw二阶胜帧 | 0/3 | 0/3 | 是 |
| CC-LM-11 | E31 0505 focus1 exposure_normalized二阶胜帧 | 0/3 | 0/3 | 是 |
| CC-LM-12 | E31 0505 focus2 raw二阶胜帧 | 0/3 | 0/3 | 是 |
| CC-LM-13 | E31 0505 focus2 exposure_normalized二阶胜帧 | 1/3 | 1/3 | 是 |
| CC-LM-14 | E31 0702 center raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-15 | E31 0702 center exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-16 | E31 0702 random raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-17 | E31 0702 random exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-18 | E31 1021 center raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-19 | E31 1021 center exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-20 | E31 1021 checker raw二阶胜帧 | 3/8 | 3/8 | 是 |
| CC-LM-21 | E31 1021 checker exposure_normalized二阶胜帧 | 3/8 | 3/8 | 是 |
| CC-LM-22 | E31 1021 mtf raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-23 | E31 1021 mtf exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-24 | E31 1021 random raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-25 | E31 1021 random exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-26 | E31 1021 real raw二阶胜帧 | 1/3 | 1/3 | 是 |
| CC-LM-27 | E31 1021 real exposure_normalized二阶胜帧 | 0/3 | 0/3 | 是 |
| CC-LM-28 | E31 1024 circle raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-29 | E31 1024 circle exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-30 | E31 1024 mtf raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-31 | E31 1024 mtf exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-32 | E31 1029 circle raw二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-33 | E31 1029 circle exposure_normalized二阶胜帧 | 3/3 | 3/3 | 是 |
| CC-LM-01 | E31 扩大完整中心十字后共同覆盖下降 | 12/12 | 12/12 | 是 |
| CC-LM-02 | E31 宽角profile可评价（共同点≥8） | 8/12 | 8/12 | 是 |
| CC-LM-03 | E31 40511共享灰度全部8页共同点为0 | 14/14 | 14/14 | 是 |
| CC-LM-04 | E31 40511归一后全部8页共同点大于0（登记派生：按报告范围重组分子/分母） | 14/14 | 14/14 | 是 |
| CC-LM-40 | E34 旧总账当前存在性 | 204/204 | 204/204 | 是 |
| CC-LM-41 | E34 旧未知根当前存在性 | 96/96 | 96/96 | 是 |
| CC-LM-42 | E34 达到K/D拟合条件的协议 | 8/19 | 8/19 | 是 |
| CC-LM-43 | E34 未达到K/D拟合条件的协议 | 11/19 | 11/19 | 是 |
| CC-LM-45 | E35新增整图K/D会话（登记派生：按报告范围重组分子/分母） | 5/21 | 5/21 | 是 |
| CC-LM-46 | E35新增field处理协议平均误差改善（登记派生：按报告范围重组分子/分母） | 6/6 | 6/6 | 是 |
| CC-LM-47 | E35新增field协议胜帧数（协议帧出现次数，非独立场景） | 89/89 | 89/89 | 是 |
| CC-LM-50 | E36 LF_ToF_paired_data_01共享灰度共同点为0 | 20/20 | 20/20 | 是 |
| CC-LM-51 | E36 LF_ToF_paired_data_01归一后仍0共同点 | 4/20 | 4/20 | 是 |
| CC-LM-52 | E36 LF_ToF_paired_data_02共享灰度共同点为0 | 21/21 | 21/21 | 是 |
| CC-LM-53 | E36 LF_ToF_paired_data_02归一后仍0共同点 | 9/21 | 9/21 | 是 |
| CC-LM-55 | E22 0319有效检测帧 | 33/37 | 33/37 | 是 |
| CC-LM-56 | E22 SL-only有可测帧组 | 31/41 | 31/41 | 是 |
| CC-LM-57 | E22 SL-only零可测组 | 10/41 | 10/41 | 是 |
| CC-LM-60 | E31 chosen9页面内容匹配成功 | 41/41 | 41/41 | 是 |
| CC-LM-61 | E31 0505/0702 chosen9为2倍角步（登记派生：按报告范围重组分子/分母） | 12/41 | 12/41 | 是 |
| CC-LM-62 | E31 1021/1024/1029 chosen9为1倍角步（登记派生：按报告范围重组分子/分母） | 29/41 | 29/41 | 是 |
| CC-LM-70 | E34旧未知根路由：multi_page_image_domain_unmapped | 31/96 | 31/96 | 是 |
| CC-LM-71 | E34旧未知根路由：2D_checkerboard_candidate | 9/96 | 9/96 | 是 |
| CC-LM-72 | E34旧未知根路由：2D_image_domain_board_unconfirmed | 15/96 | 15/96 | 是 |
| CC-LM-73 | E34旧未知根路由：small_image_domain_semantics_unbound | 6/96 | 6/96 | 是 |
| CC-LM-74 | E34旧未知根路由：raw_or_video_image_domain_unbound | 12/96 | 12/96 | 是 |
| CC-LM-75 | E34旧未知根路由：linked_existing_work_group | 9/96 | 9/96 | 是 |
| CC-LM-76 | E34旧未知根路由：raw_source_in_inventory_pairing_pending | 4/96 | 4/96 | 是 |
| CC-LM-77 | E34旧未知根路由：point_cloud_image_candidate | 6/96 | 6/96 | 是 |
| CC-LM-78 | E34旧未知根路由：empty_within_bounded_scan | 3/96 | 3/96 | 是 |
| CC-LM-79 | E34旧未知根路由：camera_object_annotation_dataset | 1/96 | 1/96 | 是 |
| CC-LM-80 | E34成功协议有效文件总数（登记派生：按报告范围重组分子/分母） | 120/120 | 120/120 | 是 |
| CC-LM-81 | E35新增K/D有效帧总数（登记派生：按报告范围重组分子/分母） | 79/79 | 79/79 | 是 |
| CC-LM-82 | E22已普查81页产物总数（登记派生：按报告范围重组分子/分母） | 147/147 | 147/147 | 是 |
| CC-LM-83 | E31两PSF缓存合计patch出现次数（非独立采集） | 4862/4862 | 4862/4862 | 是 |
| CC-LM-84 | E36全部命名配对的保存图/深度尺寸一致 | 41/41 | 41/41 | 是 |
