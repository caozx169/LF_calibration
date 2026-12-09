# 四楼 B1 第三轮定向复核

**裁定 PASS。** 二轮的多数遮挡模板选择与慢路径掩码两项均已闭环。主报告 §5 的离线回放结论通过，P0 与主报告的实测裁定沿用二轮。P0 §3 余一处时间标签须在归档时改正。

## 二轮两项生产问题

| 核验项 | 独立回放结果 |
|---|---|
| 原始实拍 20 帧 | 复用二轮保存的原始 `pos_002` ROI、格点与暗白场。快慢路径均保留 `[5,6,13,14,15,16,17,18,19]`，模板 NCC `0.7634`，未触发降级。ECC、JF49、FFT-BP 分别为 `−0.347645 / −0.346553 / −0.390620 px`。快路径的 SD 和 SE 均为 `None`。 |
| 二轮 11 遮挡 / 9 清洁反例 | 将 `f13` 放在 `[1,2,4,5,7,8,9,11,12]`，其余 11 位填 `f00`，覆盖所有 7 个代表位。快慢路径均只保留这 9 个 `f13` 位置，模板 NCC 选为 `0.7634`。三个估计器为 `−0.361508 / −0.359593 / −0.402523 px`，与全 `f13` 对照在公开输出精度下完全相同。 |
| 全遮挡对照 | 20 张 `f00` 的模板 NCC 为 `0.6753`，`template_low_ncc` 和 `degraded_gate` 均为真，接口仍给降级测距值。20 张严重遮挡的 `f01` 返回 `ok=False`。 |
| 慢路径统计与 Viewer | 原始栈三条公布的 ECC 轨迹长度均为 20，有限值索引恰与上述 9 帧相同。由公布轨迹独立算出样本 SD `0.0118483 px`、SE `0.0039494 px`，与接口 `0.011848 / 0.003949 px` 的输出精度相符。全帧 `D_ecc_trace_raw`、`cc_ecc_trace` 和 Stage B `cc_trace` 分开保留。用模拟采集器经 Viewer `run_turb_bench` 回放同一真实栈，深度轨迹有限值同样只落在这 9 位。再将全帧 ECC 值注入公布轨迹，Viewer 自身仍按 `keep_indices` 屏蔽其余 11 位。 |

目前用同一 ROI 平场域比较各帧亮暗环对比度，增加非代表候选，并在 Stage A 同时约束与模板的相关性和亮度 MAE。组内混有足够可识别的清洁帧时，二轮留存的真实遮挡反例已闭环。慢路径公布轨迹取保留掩码与跨视角 ECC 门限的交集，SD/SE 在这一集合上还可能做 MAD 去离群。本次实拍 9 帧均进入统计。 [核心](../../scripts/tools/b1_9x9_core.py#L1127) · [Viewer](../../scripts/tools/b1_9x9_ranging_viewer.py#L865) · [回归测试](../../tests/test_b1_jf49_and_summary.py#L96) · [二轮反例](review_62sol_combined_r2.md)

主报告 §5 对原始突发、离线重排和单次突发边界的表述与上述验证一致。持续轻度遮挡可与同一突发内可重复的靶像混淆。核心接口的降级标志已验证，常规 Viewer 当前仍可显示该降级深度，汇总按现有的雷达遮挡字段筛选。现场使用时对降级结果的处置仍是上线验证项。 [主报告 §5](acceptance_optics_report_draft.md#5-pos_002-实拍回放与生产代码加固)

## 编校

- 主报告 §3 的全量程视差残差改为 `7.38 mpx`，证据值为 `7.376 mpx`。P0 JSON 已用 `cb_col8_minus_col1_px`，生成脚本同步，四个端点值一致。 [主报告](acceptance_optics_report_draft.md) · [P0 JSON](../20261203_4f_thermal_90min/p0_verified_summary.json)
- 实际查看两幅重绘图。P0 图 1(b) 标明 `−1.73 × med3 sx dW/W` 为比例参照。主报告图 4(a) 的标题与纵轴统一为首站锚定 RMSE，图 4(c) 标注零平场视差变化。 [P0 图](../20261203_4f_thermal_90min/thermal_90min_physics_v2.png) · [主报告图 4](fig4_day3_prospective_benchmark_and_ku.png)
- 用 29 槽视差、各路线水平修正和冻结二次系数，独立反解首槽视差锚定。FFT-BP 在 45 min、90 min 和后 28 槽 RMSE 分别为 `−1.4271 / +0.2166 / 1.1877 m`，Fixed-ESF 为 `−8.4640 / −6.3538 / 5.7218 m`，与 §3 表注一致。同节第 105 行「在全 90 min 仅再增 −1.43 m」仍须改为「首槽锚定后，45 min 残差为 −1.43 m，90 min 末槽残差为 +0.22 m」。此处为时间标签编校，实验与排序裁定通过。 [P0 §3](../20261203_4f_thermal_90min/thermal_90min_report_v2.md#3-冻结-12015453-组模型在-11716-m-的-day-3-误差与跨状态读数差)

## 执行与范围

用 `C:\Users\Admin\.conda\envs\soap\python.exe -B -` 执行临时独立命令，回放既有现场 RAW，重排实际采集帧、模拟 Viewer 采集入口并核对数值与图件。`-B runs/20261203_4f_accept_study/reproduce_summary_checks.py` 通过。`-B -m pytest -q -p no:cacheprovider --basetemp <TEMP>` 定向 `tests/test_b1_jf49_and_summary.py` 得 **9 passed in 3.51s**，全仓得 **197 passed, 13 warnings in 80.14s**。警告包括现有 SciPy 对 NumPy 2.5.4 的版本范围提示。只新增本复核文件。现场部署、在机前向采集和 TEC 写入待实机验证。
