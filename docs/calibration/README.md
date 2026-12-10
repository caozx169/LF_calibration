# 光场标定研究大本营

**固定仓库：`D:\BBNC\LF_calibration_v2`。固定入口：本文件。** 在研线的当前状态、下一步和数据位置见[活状态板](STATE.md)。

最后更新：2026-12-09（保留 12/03 已镀铬 9×9 四楼固定双靶 90 分钟与跨 7 小时实测归档，并补充 12/04–12/09 跨环节与 LFdisp 训练入口索引）。本页用统一测量框架组织历史标定资产，记录各环节精度、可靠结论与未决问题，服务模型深度、实时应用和球面比较。新任务从本页恢复上下文，再进入对应来源；全周期物理机理与交互动画总览见[光场成像、标定与百米测距专著](lf_calibration_monograph.md)（离线交互网页版：[monograph/index.html](monograph/index.html)）。

**跨环节与近期在研索引（2026-12-04–12-09）：**
- **实拍非朗伯硬件退化 → LFdisp 训练落地**：12/05 已镀铬 9×9 双尺度宽尾 PSF、双线性 `d=0` 相邻相关噪声与暗屏编码取证（仅本机未跟踪草稿 `runs/20261205_nl_hardware_deep/REPORT.md`，不随 Git 同步，已过 6.2 sol 复核）已转化为 A1003 `LFdisp` 的 `V6Main/version_5`（硬件退化增强）、`V6Main/version_6`（统一 `γ=2.2` 线性光学底座）与现役 `V6Main/version_7`（方向 A 桌面支撑与资产池）。查看远端训练与评测实时真源统一运行 `ssh A1003-ts "cd /home/caozx/LFdisp && python3 scripts/brief.py"`。
- **9×9 百米测距、MBB-3030 重标与估计器研究（待现场闭环后沉淀进正式实验报告）**：12/07–09 现场百米验收与 12/09 全日台账、MBB-3030 雷达外参、宽量程 `pwlin_invz` 标定及四轨视差估计器离线研究（仅本机未跟踪草稿，不随 Git 同步；四轨估计器见 `runs/20261209_estimator_deep_dive/REPORT.md`，已过 `6.2 sol xhigh` 独立复核 `PASS WITH REVISIONS`，待 `P16Gen2` `12/09` 原始回放与 `AM5N` 2×2 实测）分别位于本机工作站 `runs/20261207_100m_ranging_audit`、`runs/20261208_mbb3030_extrinsic_and_viewer`、`runs/20261208_joint_mle_49v`、`runs/20261209_m9_accept_summary` 与 `runs/20261209_estimator_deep_dive`。

**电动变焦光场系统现役主线（2026-11-25–12-03）：** `MARS-6500`（`13×13` 与 `9×9`）+ `Nikon AF-S 70-200mm f/2.8E`（双 `ZWO EAFN` 电动变焦/对焦，电子光圈当前锁死全开 F2.8 不可调）+ `Titan M1-R` 激光雷达已接通程序化采集与扫描闭环。硬件可操控边界、双机分工、现实工程约束、现役脚本与已跑通的标定/扫焦套路统一见[电动变焦系统使用手册与资产索引](motorized_rig_manual.md)；近期已独立复核归档报告见[11/25 200 mm 棋盘标定](experiments/20261125_motorized_200mm_calib.md)、[11/26 圆靶外参与留出误差](experiments/20261126_circle_lidar_extrinsic_and_depth.md)、[11/26 V6 取证与百米预算](experiments/20261126_circle_lidar_forensics.md)、[11/27 百米三对焦步位](experiments/20261127_4f_3focus_100m.md)、[11/27 30.6 m 定距扫焦与四焦段变焦](experiments/20261127_focus_zoom_scan_30m.md)、[11/29 13×13 退化算子标定与训练 bank 表示方式回放](experiments/20261129_13x13_degradation_operator.md)、[12/01 双机 13×13 与 9×9 白场、斜边、4D 算子与 39–45 m 留站测距](experiments/20261201_dual_camera_13x13_vs_9x9_campaign.md)、[12/01 已镀铬 9×9 暗场、前置遮挡白场与 4D 联合评估](experiments/20261201_9x9_dark_pupil_unified.md)、[12/02 已镀铬 9×9 三色白场、前置遮挡离焦斜边与跨镜头非对称性实测](experiments/20261202_9x9_rgb_and_masked_edge_mechanisms.md)、[12/02 已镀铬 9×9 四楼百米往返测距、73 分钟视差慢漂移与多路线视差估计器实测](experiments/20261202_9x9_4f_roundtrip_drift_and_estimators.md)、[12/03 已镀铬 9×9 四楼固定双靶 90 分钟视差、背景微像宽度与传感器温显实测](experiments/20261203_9x9_4f_thermal_90min.md)与[12/03 已镀铬 9×9 四楼跨 7 小时分段热态、48 视角瞳面响应、波动特征与跨日离线留出评测](experiments/20261203_9x9_4f_acceptance_optics_and_benchmark.md)。

**历史离线横向验证主线（2026-10-09）：** 在所有可用历史数据家族上做离线横向验证，不拍新数据。方法起点是1222；E17独立测量是未来选项，不是前置条件。先读[历史综合讨论](historical_synthesis.md)，再用[覆盖矩阵](coverage_matrix.md)确定每个家族实际支持的子集。[旧执行交接](offline_cross_family_handoff.md)记录原目标与方法，任务状态以本页为准。

**空间标定是光场标定链的关键步骤（2026-10-09修订）：跨批次、双观察器和独立场景都显示收益。0319/0524是安装、成像和观察器各有问题的旧小面阵，单列为实现诊断，不是空间标定的反例。** 分块D残差、纹理图像＋SL稠密深度的二维光度细化、White平场是三类独立证据，分别记账。输入归一化属于兼容性排障；光度主线是平场及其增益、噪声与角域取舍。

**MER3当前状态（2026-11-16）：经整个系统测得全开等效约F1.6（镜头本身未单独测）；MLA–CMOS间距比焦距短（宽度上界22–23 μm，设计26.85 μm，具体数值依赖模型）；MLA方形满布、不镀铬，圆丘之外焦度不足的区域透过没有会聚到焦点的光，外圈视角因此不可用。11/10与11/16两批全开状态不同，原因未定。** 见[三档光圈系列 M17](experiments/20261116_mer3_aperture_series.md)。解释白场、微像或视角亮度之前先读[错题本](errata.md)。

**MER3 7×7新硬件支线（10/12旧装配的记录）：解码和角点检测已通；视差随逆距离线性变化，距离系数远小于名义理论。当时原因未定位，现行解释见上一段。** P16Gen2 `MER3-2020-42U3DC` / `MAE26070011`。RAW按7×7格点解码可用（[白场初始化](experiments/20261010_mer3_7x7_white_initial.md)、[多曝光与暗场](experiments/20261010_mer3_7x7_foam_exposure_dark.md)）；20张棋盘（20 ms、0 dB、20 mm格距）中心及抽查9视角180/180组均检出88内角点（[试拍](experiments/20261010_mer3_7x7_checkerboard_trial.md)、[批次](experiments/20261012_mer3_7x7_checkerboard_batch.md)）。中心十字视差与逆距离线性相关（cross 3×3 R²约0.87–0.91），距离系数实测约1.0–1.2 px·m，条件化名义理论约6.6–7.0 px·m（[视差与名义理论](experiments/20261012_mer3_disparity_theory_comparison.md)）。小光圈孔径像中心与白场相位格点是两种定义（全场P95差2.83 px），换用前者不改善棋盘相对几何（[中心核对](experiments/20261012_mer3_centers_geometry_validation.md)、[收光圈](experiments/20261012_mer3_aperture_sweep.md)）；卡片遮挡显示水平方向的角度选择，纵向未测（[遮挡扫动](experiments/20261012_mer3_pupil_mask_sweep.md)）；平场不是表观位移的主要来源（[装配检查](experiments/20261012_mer3_assembly_check_protocol.md)）。K/D、fieldoffset与公制深度还没求。下一步：当前对焦状态的White和倾斜姿态，然后做中心5视角标定。

**MER3重装支线（2026-11-10）：** 新白场已生成当前638×639的 `centers ideal`。固定提取保持float中心，复用 `algorithms/preprocess/view_sampling.py` 的格点方向maps与 `cv2.remap(INTER_LINEAR)`；整数native-green仅为早期诊断，不作为当前入口。[本轮中心与入口](experiments/20261110_mer3_centers_ideal_and_remap.md)。[新23张棋盘标定与视差深度](experiments/20261110_mer3_checkerboard_disparity.md)已完成：22张×49视角完整检出，中心RMS0.142 px，PnP 0.689–1.231 m；中心±1横/纵R²0.9948/0.9958，每步有效基线2.474/2.483 mm，±3明显退化。当前优先中心五视角；没有覆盖生产或继承旧装配几何。[F数与间距](experiments/20261110_mer3_fnumber_and_gap.md)：49视角求和的全孔径模糊给出约F1.55–1.65（比10/12小约11%）；白场角度宽度在均匀出瞳、同光圈前提下给出b≲20–21 μm，明显小于f=26.85 μm；两个前提由M17的三档光圈数据补上，11/10与11/16的读数都在系统等效F1.6左右。

**65MP 105 mm光圈支线（2026-10-15）：** [W01](experiments/20261015_mars65_aperture_white.md) 五档光圈白场的孔径像尺寸、通量与边缘渐晕；[E48](experiments/20261015_aperture_centers_e48.md) 五档白场、六套冻结网格与整段距离留出。**20250802重标定（2026-11-13）** 的七份报告见[实验索引](experiments/README.md)。

日期更新段落与逐批记录见[研究日志](changelog.md)；结构化结论、计数复核与跨硬件视图见[知识登记](registry/README.md)。

[电动变焦使用手册](motorized_rig_manual.md) · [错题本](errata.md) · [光场成像理论](imaging_framework.md) · [持续结论](conclusions.md) · [知识登记](registry/README.md) · [覆盖矩阵](coverage_matrix.md) · [数据家族](families.md) · [研究日志](changelog.md) · [后续实验](next_experiments.md) · [实验索引](experiments/README.md)

## 当前共识

**2026-10-09更新：** 下列共识与历史报告配合使用；新证据、收窄的旧推论和具体反例见[综合讨论](historical_synthesis.md)。已实际计算：20批434帧多视图角点与V6主链、221帧模型强度诊断、28项K/D模型与参考链、Ubuntu五会话418帧及另外五名册79帧K/D、全历史SL与前端资产。覆盖矩阵保留204根、另列46顶层项，按60个工作组组织（含10-12新增的mer3-7x7）；目录数不是独立实验数。校正收益要直接测深度：高折半相关单独预测不了它，低重投影和稳定K也代替不了深度验证。旧S2取样求解和CMOS坏点计数的实现错误已在隔离研究中修正，生产包未替换。

- 主要硬件是6500万9×9与6500万13×13两条线，搭配不同镜头/焦点；0319/0524小面阵和更早的未绑定资产继续保留。角域、空间扫描、选视图、分辨率、单位逐项记录。
- 0526/0526_2为6500万相机、25/50mm镜头；0604共用0526_2前端、有自己的K/T，对焦是否变过未知。
- **20260916→0924对焦未动（用户确认）；安装可能动过（用户记忆不确定）。** 光学状态与安装外参分开处理：刚性双相机组件整体移动时LF–SL相对外参不变，两传感器相对移动时需重估。机器人手眼是另一组相对关系；每组T按它描述的相对关系分别判断。
- 1021户外镜头属尼康70–200、目标200mm主线，精确zoom未知；板格距不再问用户，继续从保存数据查。165有脚本依据，20可能来自借用K的对象；两者都还不是实物尺量值。
- 1031/1109旧F配置的120组原始数据已在H找到，8组中心图核对支持同源；现役配置仍指向旧盘符，复跑时显式指定输入映射。
- 此前临时2×2精度表已撤回，不再引用。1222完成了E09—E16的2×2、输出/图像域校正、独立pointboard验证与参考差异分析，结论以各报告最新修订为准；这是1222单批结果，不是全家族或绝对公制精度验收。
- 家族/处理分支×11项检查与根目录逐条去向见[当前覆盖矩阵](coverage_matrix.md)。根目录、参数副本、日期批次与独立采集分开计数；原96条未分类根的逐条补查见E34。
- 全SL扩展完成27批539组配对记录的T目标对照（25批训练K/T留出、2批固定K诊断），以及59个SL来源/处理组的原生棋盘测量。1096条SL可计算记录含副本和处理版本，独立采集数少于此。1025/1126/0414的历史名义尺度与SL尺寸冲突，是尺度问题，不是普通精度误差。
- `Dataset/tmp`是1111的参数分支，补跑20帧：实验观测与主分支近乎相同，历史名义尺寸却是40/10 mm两个值。结果索引的28行含这个分支，独立采集少于28批。
