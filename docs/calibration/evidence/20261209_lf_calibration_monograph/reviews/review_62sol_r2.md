monograph-rigor-review-20261209: status idle (phase idle), round 2, delivery delivered, elapsed 26 min
Worker: node a6e35166b293 (codex) · thread 01a25bf7-d1a2-7372-b1c0-422caae01d06 · "请对本仓库新整理的离线交互技术专著及同源 Markdown 总览做一次严谨性与物理/数据正确性独立审查，直接核对仓库真实源文件和脚本，无需修改源码，把全部发现按严重程度写回回复即可。" · model gpt-6.2-sol effort xhigh
Permissions: approval_policy=on-request, sandbox_mode=workspace-write, approvals_reviewer=auto_review, permission_profile=:workspace (source: explicit)
History: r1 completed → sent; r2 completed

--- Worker report: round 2, task monograph-rigor-review-20261209.r2.work, run 01a25c0b-7257-7c92-acd9-b5ac1c132fc2, status completed ---
Session: http://127.0.0.1:18911/#/t/a6e35166b293/01a25bf7-d1a2-7372-b1c0-422caae01d06
**最终裁决：暂缓归档。** 第 1 章符号和历史口径、ER-17 减暗对照、`pos_002` 三种聚合口径，以及 `ER-15` 第二轮四条撤回均已核对。现版还有 5 处可复现的问题，修订限于局部画图、文字和校验。

1. **Lab 2 的直穿线仍会穿过有效透镜区。** 三点共线已修好。我在 Node 中捕获实际画布坐标，宽 `620 px`、`13×13`、`u=+1` 时，三条橙线在 MLA 面距轴 `43.889 / 46.889 / 49.889 px`，全部落在有效口径边界 `54.760 px` 内。另有一条线越过图示出瞳。绘线时应同时约束落点在透光间隙、端点在出瞳内，无可行线时省略。 [光路代码](/D:/BBNC/LF_calibration_v2/docs/calibration/monograph/js/anim_ch2_mla_rays.js:127)

2. **第 4 章的 ROI 跳步仍写错。** 41 点原数据是 `103 → 101 → 99 → 97 → 95 px`，四次均跳 `2 px`，网页和交互仍写 `1 px`。`<f>` 两升两降、保留 49 视角的 `0.355 mpx` 口径均正确。 [网页说明](/D:/BBNC/LF_calibration_v2/docs/calibration/monograph/index.html:489) · [交互图注](/D:/BBNC/LF_calibration_v2/docs/calibration/monograph/js/anim_ch4_psf_dispersion.js:287)

3. **Markdown 仍把候选家族的排名写成 S2A 单模型最低。** S2A 在 Track A 综合 LSF 领先。Track B 的 ESF/LSF 最低是同家族的 `b≥0.25` 版本，分别为 `6.348 pp / 0.02581 vpx⁻¹`，S2A 为 `6.360 / 0.02631`。正文写“双尺度宽尾家族综合领先，本专著采用 S2A 生成冻结 OTF”即可。 [Markdown §4](/D:/BBNC/LF_calibration_v2/docs/calibration/lf_calibration_monograph.md:58) · [盲测评分表](/D:/BBNC/LF_calibration_v2/docs/calibration/experiments/20261202_9x9_rgb_and_masked_edge_mechanisms.md:74)

4. **Lab 6 左图数字与所画曲线不同口径。** 对页面实际绘制的 19 个半小时桶重算，12/08 远靶 FFT-BP 峰峰值为 `6.45 mpx`。图例的 `5.48 mpx` 来自只纳入至少 10 个有效组的桶。图和图例须使用同一批桶。12/09 则已消除静默丢弃，现场数据确有 `4` 个缺值，DoorCross 和 TransomT 各 `2` 点贴到 `±80 mpx`，标题“无裁切”宜改为“超界点标注贴边”。 [过夜图代码](/D:/BBNC/LF_calibration_v2/docs/calibration/monograph/js/anim_ch6_drift_occlusion.js:193) · [12/08 统计口径](/D:/BBNC/LF_calibration_v2/runs/20261207_tec15/overnight_drift_review_62sol.md:32)

5. **`--check` 仍把清单内容当成清单完整性的证明。** 我在内存将 `sources` 换成 `[]`，检查返回 `0` 并打印 `tracked sources 0/0`。当前实际清单的 10 份跟踪源和 9 份本机源都匹配。归档校验还需拒绝清单缺项和重复路径，同时保留克隆中缺少本机 `runs/` 文件时的显式提示。 [完整性校验](/D:/BBNC/LF_calibration_v2/scripts/calibration_validation/build_monograph_data.py:771)

**实际验证与交付状态。** `build_monograph_data.py --check` 通过，内存重抽取 `8/8` 一致，内存打包得到 `291,374 B`。`node --check` 通过 9 个 JS，Node VM 触发 30 个选项按钮并复算遮挡筛选，净 9 帧与归档一致，合图及逐帧均值差分别显示 `+1.4 / +2.4 mpx`。`errata_check.py`、`doc_state_check.py`、`registry_check.py` 均退出 `0`。本轮无文件改动或留存产物。浏览器实屏结果沿用你提供的记录，本轮独立复验覆盖脚本与画布坐标，未重跑现场采集、197 项 pytest 或在线部署。


