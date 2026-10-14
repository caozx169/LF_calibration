# E25 — 历史角域链扩展、曲线候选与按距离留出压力测试

日期：2026-10-09。全程本地离线、soap 环境；未运行模型、未修改原始数据/生产标定包、未拍摄新数据。

2026-10-09讨论修订：0319/0524是用户报告安装问题的旧小面阵支线；其负结果仅定位当前硬件/成像、观察器和简化4×3分块D场估计方案，不构成空间标定原理或一般效用反例，不削弱跨历史批次已有的空间标定收益。本报告“稳定性判据的反例”只针对r指标的充分性；不把分块校正反号解释为已证实物理射线随距离翻号。所有数值、失败名册和分母保持。

## 结论先行

本轮把统一可审计的图像观察器扩展到 **20 个历史批次、434 个可评分帧**，其中 **17 个非名义冲突批次/371 帧**进入主表，3 个名义冲突/参数副本批次只作诊断。主表包括 12 个 qualification=comparable 和 5 个 conditional，不是 17 套独立设备或 17 次独立采集。

1. **空间校正的收益已跨越年份和主要处理支线。** 固定 LK13 新观察器、同批次 interleaved5 留出下，主表 15/17 批次帧级改善，0319/0524 保留阴性结果；PnP/SL 两训练参考的对角格均得到同一分组。改用 LK9 也保留这 15/2 分组。这里的改善是对当前参考的一致性改善，不是已经认证的绝对深度精度。
2. **插值留出成功不保证距离覆盖外推。** 同样 20 批又跑了 depth3，全部 K/D/T/A/C/field 继续只用该折训练帧。主表 PnP 对角格变为 13 批改善、0524 显著恶化、1125/0813/0319 未检出差异。1222 的 12.54→7.25 mm 改善缩为 13.27→11.71 mm，单帧最坏退化 20.09 mm。depth3 同时改变了参考链 K/D/T，不能把变化单独归于观察器或 field。
3. **高折半相关只能辅助核验参数估计，r=0.8不能跨观察器直接复用。** LK13下0319 r=0.944、0524 r=0.875，仍未检出该简化方案收益；二者低分位约0.780/0.277，不能只看中位数。改用平均视差空间场或去掉每视角全局剖面后，r与方案收益不一致的记录保持。这个结果限制相关性筛查指标，不是空间标定原理或一般效用的反例。
4. **增加 1/Z² 不是统一补救。** interleaved5 主表中只有 0319 在 PnP 对角格检出小幅改善（61.53→60.10 mm，名义 p=0.0092）；depth3 上该改善扩大为 67.14→59.23 mm，但多数其他批次变差、不可区分或逆解失败。0514/0515_1 的二次曲线训练单调性/实根覆盖大量失败，不能比较剩余点条件均值后宣布胜出。本轮支持保留 A/Z+C 为默认低自由度候选，同时按批次检查曲线与外推稳定性；不证明光学规律必然严格为该式。

![统一新观察器的留出结果与稳定性](../evidence/20261009_historical_corner_expansion/historical_corner_expansion.png)

## 观察器、参考和泄漏边界

这是**新观察器** `seeded_forward_backward_LK_cross13_v2`，不是生产 MATLAB 37 视角角点重检测，也不是 V6 模型。中心角点的身份/坐标使用既有审计过的 camera_observations 导出；后续页通过 OpenCV LK 由中心页分别跟踪。种子和跟踪图像不使用参考深度，角点身份始终绑定同一个 sourceFile/slKey，不跨帧池化配对。

- 只接入实际存在的 81 页栈；中心页 zero-based 40。LK13 是中心行/列 ±1、±2、±3 的 12 个非中心视角，LK9 去掉 ±3。只声明处理栈角域索引，不能由 81 页反推采集硬件必定是物理 9×9，也不能由文件名否定上游空间扫描。
- 若参考导出来自 chosenviews 而观察器使用 raw81，先检查图像尺寸相同，并要求两中心页在固定 p0.5–p99.5 uint8 归一后相关≥0.95。选视角页序不靠 5/9 页目录名称猜；统一计算直接取实存 81 页。
- 参数预先固定：每页 p0.5–p99.5 归一、21×21 LK 窗、pyramid=2、30 次/eps=0.01、minEig=1e−5、forward/backward≤0.5 px、位移≤48 px。预测角点至少具有 75% 非中心视角。未根据参考误差选择检测参数。
- 视差为 `(p_v-p_center)·(du,dv)/(du²+dv²)`，单位是**处理栈索引的一步**对应的 px；测试观察器为有效视角均值。
- 每个评价折固定使用其档案中的 train_radial2 K/D 和 pixel 目标 T，在该 K/D/T 下重算训练、测试参考。每个参考列独立拟合 `D=p*(1000/Z)+c`，没有把各训练帧所属的其他外折参考拼入当前训练折。
- field 是 4×3 块×视角的训练残差中位数，两轮更新、每胞至少 10 个角点；与已有简化 D 空间校正同类，仍不是生产 GA/光度链。
- 曲线候选增加 `q*(1000/Z)²`；训练区间非单调则该折拒绝逆解。单调时按训练曲线导数符号选根，随后仅保留有限且正的深度。**不按测试真值选根，不裁掉大但有限的尾部。**
- raw/field 比较在同一帧、同一训练参考、同一评价参考的共同有效角点上作配对；二次曲线另与 raw 使用二者共同 mask。逐状态完整有效域 MAE、共同域 MAE、n_reference/n_valid/invalid_inverse 全部单列。
- 帧是统计单位。p 为探索性的配对 Wilcoxon 名义值；17 批存在不同资格、设备重复与部分共享观测，不把逐点数量或批次数当作独立物理复现次数。

## 主表：17 个非名义冲突批次

以下为 LK13，帧均留出 MAE(mm)；`raw→field` 是 train PnP/eval PnP。双参考四格以及 LK9 全表见 [family_comparison.csv](../evidence/20261009_historical_corner_expansion/family_comparison.csv)。每行均使用该批自己的系数，没有跨批共享 A/C/field。

| 批次 | 评分帧 | interleaved5 raw→field | field 胜场 | 名义 p | depth3 raw→field | depth3 胜场 |
|---|---:|---:|---:|---:|---:|---:|
| 20241013 | 15 | 11.73→7.50 | 15/15 | 6.1e−5 | 10.96→7.25 | 15/15 |
| 20241111 | 20 | 13.87→5.89 | 20/20 | 1.9e−6 | 13.75→6.09 | 20/20 |
| 20241125 | 14 | 26.02→17.13 | 13/14 | 0.0107 | 25.59→18.30 | 12/14 |
| 20250514 | 10 | 334.11→140.27 | 9/10 | 0.0059 | 2389.44→186.78 | 8/10 |
| 20250515_1 | 10 | 193.41→97.55 | 10/10 | 0.0020 | 548.55→124.22 | 10/10 |
| 20250515_2 | 10 | 37.03→23.34 | 10/10 | 0.0020 | 40.90→24.42 | 10/10 |
| 20250802 | 16 | 39.75→28.69 | 16/16 | 3.1e−5 | 38.81→28.17 | 16/16 |
| 20250813 | 15 | 14.54→7.48 | 14/15 | 0.0012 | 13.04→11.97 | 10/15 |
| 20250820 | 28 | 17.80→4.68 | 28/28 | 7.5e−9 | 18.66→4.83 | 28/28 |
| 20250901 | 36 | 22.32→9.73 | 33/36 | 3.2e−9 | 25.27→14.53 | 30/36 |
| 20250903 | 29 | 13.34→6.97 | 27/29 | 2.4e−6 | 18.19→9.39 | 27/29 |
| 20251031 | 24 | 14.45→7.62 | 23/24 | 2.4e−7 | 24.40→11.48 | 22/24 |
| 20251222 | 44 | 12.54→7.25 | 41/44 | 4.9e−12 | 13.27→11.71 | 36/44 |
| 20260319 | 37 | 61.53→59.47 | 23/37 | 0.145 | 67.14→76.60 | 23/37 |
| 20260524 | 27 | 24.25→23.85 | 14/27 | 0.413 | 39.41→43.66 | 5/27 |
| 20260526 | 11 | 41.31→30.31 | 11/11 | 0.0010 | 46.25→32.57 | 10/11 |
| 20260526_2 | 25 | 16.76→7.58 | 25/25 | 6.0e−8 | 21.74→11.49 | 25/25 |

depth3 的 1125 p=0.0676、0813 p=0.252、0319 p=0.952；0524 p=0.00138 且为恶化。0514/0515_1 即使校正有统计改善，剩余误差仍很大，不能称为精度已解决。0514 depth3 raw 有 13 个非正/无效逆解被单独计入覆盖损失；还存在大但有限的预测，最坏单帧 MAE 改善达 14.2 m，这反映近逆映射极点的长尾，未将其截掉。

三批诊断均保留完整四格但不入主表：1025 30 帧、1126 22 帧、legacy_tmp 11/20 名册帧。legacy 与1111是同观测的参数分支，绝不能当独立复制。legacy 前9帧在审计路径无可用81页，已计为源覆盖损失。

## 不同观察器/角域的对照

六个旧链基线都回跑了新协议。下表是**相同帧集合**上的 PnP 对角格帧均 MAE，旧链按自己的有效角点，新链按自己的有效角点；不是严格同角点、同角域的算法优劣比较。

| 批次 | 共同帧 | 旧37角点 raw/field | 新LK13 raw/field |
|---|---:|---:|---:|
| 1222 | 43 | 12.48 / 7.87 | 12.51 / 7.20 |
| 0526_2 | 25 | 19.67 / 9.39 | 16.76 / 7.58 |
| 0526 | 11 | 39.35 / 27.67 | 41.31 / 30.31 |
| 0524 | 27 | 20.97 / 20.37 | 24.25 / 23.85 |
| 0319 | 33 | 56.21 / 56.26 | 54.29 / 55.48 |
| 0903 | 29 | 13.31 / 6.94 | 13.34 / 6.97 |

完整数值见 [production37_comparison.csv](../evidence/20261009_historical_corner_expansion/production37_comparison.csv)。新 LK 可利用1222的00028部分角点和0319的早期4帧，所以完整主表是44/37帧，与此处43/33帧有意区分。

LK9 与 LK13 的 field 阳性/阴性分组一致，MAE 不能因此视为逐点等价。0319 raw 49.50 vs61.53 mm、0526 raw 46.76 vs41.31 mm 说明角域范围有实际影响。应同时注明角域集合、观察器和视差聚合方法。

## 稳定性判据的适用范围与覆盖

[stability_followup.csv](../evidence/20261009_historical_corner_expansion/stability_followup.csv) 复用冻结的折内 raw 拟合，无重跟踪或重拟合。折半在帧级进行；每个半集的胞至少来自2个不同帧，等帧中位数聚合。

- 0319 的完整 cell×view 相关 r=0.944，q05=0.780；去掉每视角全局剖面后 r=0.943；实际平均视差空间场 r=0.950，q05=0.731。field 仍未检出总体收益，且尾部退化明显。
- 0524 对应 r=0.875，q05=0.277；去全局剖面 r=0.861；平均视差空间场 r=0.868，q05=0.261。高相关中位数并未消除跨帧子集的不确定性。
- 0514 平均视差空间场每半集共同空间胞中位数仅3，100次分割无一次达到预设至少4胞要求；记为不可判别。0526 的中位共同胞仅4，只有52/100次分割可算该空间相关。不能把“胞×视角”展开后的点数当独立空间覆盖数。
- 两个阴性例不能简单归咎于全局角域剖面主导：去掉该剖面或直接看平均视差空间场后仍为阴性。因此本轮只划定了稳定性指标的**不充分性和协议依赖**，未定位物理原因。

原E20/E23的r指标来自37角点观察器、不同胞聚合和检测有效域。本轮不能把新r代入旧0.8门槛后声称外推预测已通过；两套指标均应保留定义、低分位与空间覆盖，再用实际留出收益验证。

## 曲线、几何放大与覆盖损失

[curve_identifiability.csv](../evidence/20261009_historical_corner_expansion/curve_identifiability.csv) 保存所有训练折 q/导数/单调性；完整逐帧逆解损失见各批 `per_frame.csv`。

- 1222 raw 增加二次项：interleaved5 12.538→12.573 mm，p=0.253；depth3 13.269→18.534 mm，p=0.00048，变差。
- 0319：interleaved5 61.529→60.098 mm，p=0.00917；depth3 67.141→59.233 mm，p≈1.0e−10。这是新LK观察器/当前参考下的候选非线性迹象，不能直接断言光学关系存在某个已识别二次项；它仍没有达到其他主线的深度误差水平。
- 0524：interleaved5 24.253→21.188 mm，p=0.129；depth3 39.408→48.520 mm，p=0.00594，变差。增加该二次项未稳定改善0524在当前观察器与分折协议下的结果。
- 0514/0515_1：interleaved5 二次模型分别仅4/10与2/10帧还有可评分逆解，分别552/715个逆解无效。用这些剩余帧的425/155 mm条件均值与raw全帧均值比较会造成选择偏差，故不认定二次模型获胜。
- 0526 interleaved5 二次模型也损失12个角点；depth3 在0802/0820等增加逆解损失。所有这些损失保留，图中只绘制与raw有效数量相同的二次候选点。

[geometry_conditioning.csv](../evidence/20261009_historical_corner_expansion/geometry_conditioning.csv) 用各折实际 raw A 和逐帧平均Z计算近似 `Zbar²/|A|`，不是独立噪声预算。中位数约：0514 2217、0526 1558、0515_1 1373、0802 1077 mm/(px/step)，0903/0820约75、0813约64。大MAE不能脱离逆几何放大率解释，也不能把“校正绝对减少更多mm”直接当作光学问题更严重的证据。

## 资产覆盖与明确缺口

逐帧 [inventory.json](../evidence/20261009_historical_corner_expansion/inventory.json) / [inventory.csv](../evidence/20261009_historical_corner_expansion/inventory.csv) 记录 sourceFile、raw81SourceFile、实存页数/尺寸/类型/mtime/大小、seed数、名册；批次级 [coverage.csv](../evidence/20261009_historical_corner_expansion/coverage.csv) 记录执行状态和原因。

- 名册范围：28个导出批次、580个LF姿态；460条姿态记录定位到81页栈，已全部完成新观察器跟踪，0运行失败。帧级平均跟踪成功率99.823%，最低89.476%；阈值后每个角点仍按75%角域覆盖规则判断。可接受轨迹无一超过其中心局部最近角点间距的一半；这是周期误跟风险检查，**不能证明不存在一致的周期误配**。
- 20批有 train-KD名册：446个有源栈记录，其中12个LF姿态没有可评分SL配对（0526的5个、0526_2的7个）；434帧正式进入评分。其名册总计443帧，另外9个legacy名册帧无81页源栈。
- 0604：14个81页栈已完成跟踪QC；仅5个配对帧的storedKD诊断资产，未冒充正式train-KD深度留出。后续若重新设计小样本K/T协议，需要明确欠约束程度。
- 20241202、20241224、20250317、20250414、20251223、20260318、20260418：580姿态名册所列路径只有中心图且其raw81不存在，本次无法计算角域视差。它们已有参考链/二维K/D等其他研究并未被宣判无用。这里的“无角域栈”限定为审计导出路径，不声称硬盘其他目录绝不存在副本。
- 20250814/H_20250509不在这28批LF观察导出中；已知SL原生15帧和复制关系仍属于E22证据。本轮未补齐其独立LF姿态/板尺绑定，不伪装成已完成的K/T/视差链。
- Ubuntu各session、P16 0806/0916/0924、户外200mm/LiDAR、其他LF-only未包含在这28批已绑定LF+SL观察导出中，应继续按总覆盖表的相应轴评价；本实验不等于“所有历史资产均完成公制深度认证”。

## 验证锚点、产物和复跑

[verification_anchors.json](../evidence/20261009_historical_corner_expansion/verification_anchors.json) / [reference_sanity_anchors.csv](../evidence/20261009_historical_corner_expansion/reference_sanity_anchors.csv)：20批重建的 PnP–SL参考差异与既有全SL外表逐值一致，最大差0.0 mm；种子中心与各帧参考XY身份最大差0.0 px。raw81/chosen中心图像相关最小0.95895，通过固定0.95门控；相关不能替代几何/硬件身份认证。

[verification_synthetic.json](../evidence/20261009_historical_corner_expansion/verification_synthetic.json)：已知1.7px/step角域位移的D公式最大差2.9e−15；线性/二次曲线精确数据逆解误差分别3.7e−12/1.2e−11mm。真实warp路径的已知±0.4px/step合成棋盘跟踪全覆盖、0反号；其中位估计±0.41099、p95误差0.02751px/step，说明该LK观察器不是无偏或理想精度真值。稳定性补算的完整r与原E25逐批/双参考最大差0.0。

新脚本：

- [historical_corner_expansion.py](../../../scripts/calibration_validation/common/historical_corner_expansion.py)：源普查、冻结LK跟踪、双角域、双训练/评价参考、raw/field/二次曲线、图。
- [historical_corner_depth_holdout.py](../../../scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_depth_holdout.py)：复用同一冻结图像跟踪，按距离留出重算全链。
- [historical_corner_stability_followup.py](../../../scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_stability_followup.py)：冻结曲线下的稳定性定义补充，明确空间有效胞数。
- [historical_corner_expansion_synthesis.py](../../../scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_expansion_synthesis.py)：完整覆盖、旧37角点对照、两种split压力表、几何放大与二次曲线覆盖摘要。
- [historical_corner_expansion_verify.py](../../../scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_expansion_verify.py)：复跑代数、已知位移合成图像、参考链逐值锚点、共同mask和稳定性锚点；记录库版本。

所有产物在 `tmp/calibration/20261009_historical_corner_expansion/`；各批有 `summary.json/fits.json/per_frame.csv/angular_linearity.csv`，距离协议对应 `depth_holdout/<dataset>/`；逐帧轨迹和forward/backward误差保存在 `tracking/`。跟踪缓存签名包含固定协议、源文件metadata和种子，重算参考/曲线不会使用旧深度结果缓存。5个新脚本已通过soap Python编译检查；主表和depth3图均已生成，主图已目检。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/common/historical_corner_expansion.py --workers 4
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_depth_holdout.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_stability_followup.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_expansion_synthesis.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e25_historical_corner_expansion/historical_corner_expansion_verify.py
```

源普查已完成后可为第一条增加 `--reuse-inventory`，但该选项只适合确认原数据/导出未变化的当前批续跑。没有新拍、模型运行、远端操作或生产包替换。
