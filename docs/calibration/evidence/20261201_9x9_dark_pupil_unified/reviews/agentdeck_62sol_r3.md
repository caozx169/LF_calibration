# Round-3 Independent Claim Review — AgentDeck `gpt-6.2-sol (xhigh)`

- Collaboration ID: `9x9-dark-pupil-claim-review-sol62`
- Node / Thread / Run: `a6e35166b293` / `01a23154-823a-7a71-aa64-1293ac0b721a` / `01a23206-021a-79f2-85a1-77b8371da90b`
- Model / Effort: `gpt-6.2-sol` (`effort: xhigh`)
- Target: `runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev3.md`

---

## Round‑3 判定 **NOT PASS**

Rev‑3 暂不归档，也不执行 `ER‑17` 同步。剩余问题集中在 FP32 误差上界、白场评分的归因、历史指标的复算口径，以及 4D 拟合产物的来源。

### 阻断项与精确改写

1. **全域 FP32 误差上界 — `not supported`。** 在本机 CUDA 上，用 FP64 96 点分段积分复算，`σ≈0.005, d=−0.53024459` 的绝对误差为 **`1.7923×10⁻⁶`**，超过存档采样网格的 `7.833×10⁻⁷`。`d=75.63, σ=0.25` 已精确归零。同一 `d` 在 `σ=20` 时为 `1.5723×10⁻⁵`。§5.2、§9 和审计键 `worst_err_all_sigma_d` 应限定到实际取样。建议改为「原审计离散网格的最大绝对误差为 `7.833×10⁻⁷`。扩展取样观察到 `1.7923×10⁻⁶`。低 σ 分支在 `d=75.63, σ=0.25` 返回零。」 [数值核](D:/BBNC/LF_calibration_v2/scripts/tools/lf_4d_fast_diff_engine.py:89) · [补充审计 JSON](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/step3e_r2_audit_reconciliations.json:4) · [Rev‑3 §5.2](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev3.md:154)

2. **黑 6 卡模型排序与命中率 — `holds with reworded scope`。** 20 组冻结参数复评分重现了双引擎网格差 `0.490–0.806 pp`。另换两个积分种子后，旧 8M MC 的黑 6 卡第一名依次为 `F4 / F3 / F4`，三次 65k QMC 的第一名均为 `F4`，四族最大分差为 `0.026 pp`。零阶通量残差支持有限样本下的排名和种子敏感性。两引擎还改变了积分与落箱实现，现有对照无法量化各因素对跨引擎差值的贡献。建议将§1、表 3 和§5.2改为「按存档 8M 黑 6 卡分数各选一组，固定 Sobol scramble 下四族黑 6 卡 RMS 为 `1.986%–2.004%`。以存档 8M RMS `<2.20%` 计，`F4` 为 `4/5`，其余各 `1/5`。」删去「无噪」「真实排序」和「主要源于」。同段应将次优黑 6 卡的 `2.047%` 改归 `seed=2`。`seed=4` 的黑 6 卡为 `2.085%`，该种子取得本族最低 `W01 +1` 标量 RMS `1.961%`。 [复评分逻辑](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/step3e_r2_audit_reconciliations.py:114) · [Rev‑3 §5.2 结论](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev3.md:164)

3. **ER‑17「官方 §2.1 全链敏感度」— `not supported`。** 从 74 站缓存按历史公式复算，`(5,7)` 瓦片以 **76 mm 末端锚点**为参考的最大形状 RMS 是 **`0.301157 → 0.305038`**。对 **全部 11×15 瓦片**逐块归一化后计算锚点重复性，结果是 **`0.00291808 → 0.00295459`**，此处统一使用 `95.087 ADU` 作敏感度对照。现稿的 `0.3041 → 0.3080` 和 `0.00329 → 0.00332` 分别用了起始锚点和单瓦片。Track A 的 `23.616% → 23.806%` 与 `43.082% → 43.410%` 可复现，仍缺历史正文 `23.2%` 的原口径复算。建议§7和 `official_sec21_*` 键明确写出参考站与聚合范围，并将 Track A 两项标为「相对 `f=32800` 的外圈点比 RMS／最大绝对差」。同步范围应覆盖 Track B `probes.py` 的末端锚点指标、`white.py` 的全瓦片重复性，以及两条未扣暗的 §2.2 拟合链。 [Rev‑3 §7](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev3.md:236) · [历史 §2.1](D:/BBNC/LF_calibration_v2/docs/calibration/experiments/20261201_dual_camera_13x13_vs_9x9_campaign.md:63) · [末端锚点公式](D:/BBNC/LF_calibration_v2/runs/20261201_dual_analysis/track_b_astra/white/probes.py:45) · [全瓦片公式](D:/BBNC/LF_calibration_v2/runs/20261201_dual_analysis/track_b_astra/white/white.py:193)

4. **同配方 A/B 与 `Exp 3A` 产物来源 — `holds with reworded scope`。** 用现行 `step3e` 在本机实际重跑，单尾尺度为 **`2.7118 → 2.6793 px`**，全网格 **`2.173% → 1.995%`**，四角 **`0.931% → 0.664%`**。存档为 `2.9212 → 2.6790 px`，减暗方向复现，尾宽变化幅度依赖当前优化运行。`step3e` 的 Powell `xtol=0.005`，表 6 的 9×9 `step3c` 拟合用 `0.003`。建议改为「`step3e` 在同一运行内只切换暗参考，存档与本机复跑均降低残差，尾宽变化幅度随运行而异。」另，现有七组 checkpoint 缺 `_spec_sig`，新守卫会拒绝它。守卫只覆盖参考站、参数域与模型规格。§9 应注明表 4 的拟合来源，并在声明签名版已复现前提供 `--no-ckpt` 运行证据。源文件残留 `strictly unseen` 和 `build_strict_zero_leak_b3_pack`，应统一改为 `EVEN15 reference` 口径。 [A/B 实现](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/step3e_r2_audit_reconciliations.py:270) · [表 6 拟合](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/step3c_dark_corrected_1130_white_6stop.py:272) · [checkpoint 守卫](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/step3_deep_dive_9x9.py:892)

### 已复核与执行记录

- **标题、暗场与遮挡白场 — `holds`。** 标题对应零阶亮度、轮廓和预测残差。两机近焦端的未减暗四角偏差独立重算为 `+4.15865 / +1.94704 pp`。Fig 1–3 的采样及归一化口径可辨。蓝黑白场差异仍与轴向采样、刀口定位、屏亮漂移和材料透射相容。长曝光暗场 A/B 仍受温度与槽缝遮光变化影响，保留在未定项。历史黑 6 卡 `4.58% / 3.02% / 2.95%` 与 A3/A4 黑卡重拟指标复算吻合。
- **表 4、Board 2 与 Fig 4–5 — `holds with reworded scope`。** 七组存档均为 `480+520` 调用。源码支持 `EVEN15 + Black‑6` 损失及报告披露的热启动、白场插值和逐站现拟口径。全部 54 组 NPZ 通道和最大点差为 `4.48513×10⁻⁶`，S 系列为 `4.22571×10⁻⁶`。桥区 RMSE 与邻胞模型占比重现，图例已标明窗边和分母。§6.2 的强离焦窗内积分若覆盖五个 S 模型，范围应为 **`0.6935–0.8752`**。若限 `S2d/S3_A/S4`，写 **`0.7355–0.8592`**，并把「折合全积分」改成「窗内对侧 `center_tail` 积分占归一化总积分的比例」。峰位是一阶观测，通道占比来自模型分组。 [Rev‑3 §6.2](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev3.md:226)
- **实际执行** `soap\python.exe -B step1b_apod_ablations.py --verify-only` 退出码 `0`，最大差 `0.00300 pp`，容差 `0.01 pp`。另用 `python -B -` 完成 CPU/CUDA 数值核对照、20 组冻结参数双引擎评分、四族三种子复评分、暗场 A/B 与 74 站缓存复算，以及 54 组 LSF NPZ 核验。SciPy 提示本机 NumPy 版本超出其支持范围，A/B 复跑结果按本机环境记录。

本轮改动和新增文件均为 **0**。验证范围为存档实测数据回放和离线数值评估。未重训完整 4D，也未进行现场采集、部署或正式文档同步。所有启动的命令均已结束。
