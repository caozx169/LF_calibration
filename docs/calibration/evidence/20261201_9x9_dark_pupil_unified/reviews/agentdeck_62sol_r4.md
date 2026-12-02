# Round-4 Independent Claim Review — AgentDeck `gpt-6.2-sol (xhigh)`

- Collaboration ID: `9x9-dark-pupil-claim-review-sol62`
- Node / Thread / Run: `a6e35166b293` / `01a23154-823a-7a71-aa64-1293ac0b721a` / `01a23218-fede-7780-9789-5819a65f137a`
- Model / Effort: `gpt-6.2-sol` (`effort: xhigh`)
- Target: `runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev4.md`

---

## Round‑4 判定 **NOT PASS**

唯一阻断项是 `step3e` 同配方 A/B 对残差改善的表述。本轮按现行源码复跑，全网格 RMS 从 **`2.086% → 2.020%`**，四角 RMS 从 **`0.715% → 0.956%`**，尾宽从 **`2.9533 → 2.6385 px`**。冻结本轮拟合参数后，重复两次 8M 评分均重现四角 RMS 上升。存档参数的冻结评分也重现了存档中的四角 RMS 下降。结论为 `holds with reworded scope`。 [Rev‑4 §7](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev4.md:254) · [A/B 实现](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/step3e_r2_audit_reconciliations.py:270)

建议统一改写修订记录、§1 和 §7：

> 在 `step3e` 的同配方 A/B 中，存档与独立复跑的全网格 RMS 均下降。四角 RMS 在当前存档中由 `0.960%` 降至 `0.649%`，在第四轮复跑中由 `0.715%` 升至 `0.956%`。尾宽变化幅度也随拟合运行而异。

其余三项和第 4 项的其他修订已核对：

- **FP32 误差范围 — `holds`。** 离散网格重现 `7.833×10⁻⁷`，独立 FP64 96 点积分得到细采反例 `1.79230×10⁻⁶`。`d=75.63` 时，`σ=0.25` 返回 `0`，`σ=20` 返回 `1.57230×10⁻⁵`。
- **白场排序与种子 — `holds`。** 20 组冻结复评分重现跨引擎差 `0.490–0.806 pp`。三种子复算重现 QMC 首名 `F4/F4/F4`、8M MC 首名 `F4/F3/F4`，QMC 最大族间差 `0.02566 pp`。阈值命中数和 `F4 seed=2/4` 的指标归属均正确。`step3e` 的文档字符串还留有 `noise-free`、`8-stop` 和 `Exact official`，建议随正文统一。
- **ER‑17 历史公式 — `holds`。** 从 74 站缓存重现 Track B 末端锚点形状 RMS `0.301157 → 0.305038`，全瓦片重复性 `0.00291808 → 0.00295459`，空间暗图结果 `0.00295139`。Track A 两项复算吻合。历史 `23.2%` 的公式来源仍待核清，同步时应保留这一边界。 [Rev‑4 §7 口径](D:/BBNC/LF_calibration_v2/runs/20261201_9x9_unified_analysis/REPORT_9x9_dark_pupil_unified_rev4.md:236)
- **表 4 来源与 LSF 分母 — `holds`。** 七个旧 checkpoint 条目均缺 `_spec_sig`，目标函数值与表 4 来源 JSON 一致。§9 已披露重训状态。NPZ 独立重算吻合两组窗内积分范围及对侧 `center_tail` 比例。

实际运行了 `rg` 源码与产物检查，以及 `soap\python.exe -B -` 下的积分、缓存和 NPZ 独立复算、`step3e` 四项函数回放、三种子评分及冻结参数复评。所有命令已结束。**改动及新增文件均为 0。** 本轮验证限于存档数据和离线计算，未执行 4D 全量重训、现场采集、部署或正式文档同步。
