# E48：五档光圈白场能否改进现役 centers / ideal

**现役 ideal 继续保留。F4 白场确实改善局部中心定位重复性，也产生了 K/T 重标和部分角域几何的正向结果；五个冻结替代网格均未形成一致的视差深度升级。** 因此，本次交付的是可复现的采集和定位研究方法、完整候选及否定替换的证据，生产算法、默认参数和标定资产均未替换。

“现役足够好”的成立范围是：在本次历史 RAW、现役图像观察器、固定参考链及相同下游模型复杂度下，继续细化这个中心网格没有显示稳定的深度收益。它不是物理中心最优性证明，也不表示目前自然场景深度已经达到应用精度要求。

## 数据、身份与问题

本研究承接 [W01 五档光圈白场](20261015_mars65_aperture_white.md)。P16Gen2 `D:\20261015_1` 的 F2.8/F4/F5.6/F8/F16 各 10 张 RAW，共 50 张；每张 9344×7000、Mono8、65,408,000 字节。用户确认这是 **105 mm 主镜头、65MP、F/2.8 MLA**，切换光圈时曝光、增益、对焦固定；具体曝光/增益值和实际 F 数未独立测量。

本地原图位于 `D:/BBNC/LF_calibration_v2/runs/mars65_20261015_apertures/source_raw`。研究未使用 MER3 彩色 7×7 相机结果。105 mm 是主镜头焦距；收的是主镜头光圈，MLA 不变。

比较基准为实际生产文件 `D:/BBNC/Dataset/20251222/raw_calib_assets/mla_centers_ideal.npy`，形状 **776×1036×2、YX0**。直接读取其横/纵节距约为 **9.01025/9.01062 sensor px**；9.017 px 是 0526/0526_2 的旧结果，不能套到这份资产上。

新 F4 相位格为 774×1035×2、XY0。逐一验证了全部 **801,090** 个重叠 cell，新列/行到旧列/行均为 **(+1,+1)**，最大对应距离 0.3485 px，无整格歧义。这个检查确认了候选网格的索引对应，未据此认定跨日期机械装配或焦点完全相同。见[身份映射](../evidence/20261015_aperture_centers_e48/white/identity_mapping.json)。

下游采用 E38/E40 已绑定来源的 20251222 **43 张棋盘 RAW + 107 张自然场景 RAW**。棋盘为历史 **25 mm 格距、3784 个物理角点、约 1.25–2.34 m**；不是 MER3 的 20 mm 棋盘，也不是 E39 更大的 70 帧棋盘名册。本次新提供的 65MP 数据只有白场，几何评价是新白场网格向历史 RAW 的迁移检验。

## 先冻结方案，再评价场景

[预先保存的协议](../evidence/20261015_aperture_centers_e48/protocol.md)与[候选清单](../evidence/20261015_aperture_centers_e48/candidate_manifest.json)记录了问题、观察器、六候选、留出方式和 2% 研究分辨尺度。场景分数不用于挑光圈、调局部正则或重做候选。

白场使用全视场均匀分布的 **31×41=1271** 个固定 cell，对每档十帧均值做形态和空间留出检查；另用 **11×15=165** 个固定 cell，逐帧测十次重复性。失败保留在分母中，不以初值补成成功点。观察器为：

| 名称 | 方法及作用 |
| --- | --- |
| production_circle | 现役 indexed NCC / circle 组件，固定 9 px NCC 模板、阈值与 11×11 圆拟合窗口 |
| continuous_circle | 既有连续 NCC 峰和连续窗口圆拟合，仍依赖现役 NCC 检出 |
| integrated_pupil | 实验性 4×4 像素面积积分软圆盘，联合中心、半径、边缘宽度和线性照度/背景；半径约束随声明 F 数缩放 |

所有方法沿用已核对的 cell 身份。实验 pupil 在旧 ideal 附近有中心范围约束，属于同索引亚像素细化，不能检验原资产是否存在大于一个 cell 的错误。模型成功与半径/边缘触界分别记录。

下游六候选包含现役原文件，以及在同一 **1271 个有效白场 cell** 上生成的五份完整 YX0 网格。803,936 个输出位置是拟合预测，不是对每一颗微透镜重新独立测量。

| 候选 | 构造 | 相对现役完整网格 RMS / 最大位移，px |
| --- | --- | ---: |
| ideal_current | 现役原文件 | 0 / 0 |
| F28_circle_affine | 新 F2.8 + 现役圆拟合 + 仿射网格；采集日期/重提取对照 | 0.0380 / 0.0765 |
| F4_circle_affine | 新 F4 + 现役圆拟合 + 仿射网格 | 0.1103 / 0.2129 |
| F4_pupil_affine | 新 F4 + 积分 pupil + 仿射网格 | 0.0514 / 0.1090 |
| F56_pupil_affine | 新 F5.6 + 积分 pupil + 仿射网格 | 0.0512 / 0.1106 |
| F4_pupil_local | F4 pupil 仿射 + 固定 5×7 平滑局部残差 | 0.0811 / 0.2334 |

见[候选白场统计](../evidence/20261015_aperture_centers_e48/white/candidate_summary.json)。局部候选的幅度/正则沿用既有研究设置，没有场景侧选择。

## 白场提取：F4 有帮助，但越小越好不成立

下面先固定到三方法在十帧中均成功的**相同 cell**。数值为逐 cell 去除自身十帧均值后的二维向量 RMS，单位为原生 sensor px；这是重复性，不是绝对物理误差。

| 光圈 | 共同 cell / 请求165 | 现役 circle | 连续 circle | 积分 pupil |
| --- | ---: | ---: | ---: | ---: |
| F2.8 | 158 / 165 | 0.07753 | 0.01453 | 0.01777 |
| F4 | 165 / 165 | 0.01730 | 0.01289 | **0.01026** |
| F5.6 | 116 / 165 | **0.01497** | 0.02115 | 0.01527 |

F4 下，积分 pupil 相比同档现役 circle 抖动下降约 **41%**。保持现役算法，仅改用 F4 白场，亦明显好于本批 F2.8 白场。F2.8 下连续 circle 比积分 pupil 更稳定；F5.6 下三者共同域中 pupil 没有胜过现役 circle，不能用不同有效点集的均值宣称胜出。

拟合全局仿射网格后，现役 F2.8 的网格重复 RMS 已是 **0.00930 px**；F4 circle 为 **0.00212 px**，F4 pupil 为 **0.00152 px**。大量 cell 的全局拟合把局部随机抖动平均掉，解释了为何局部定位的大幅改进，最终只改变完整 ideal 数百分之一到十分之一像素。此解释不等于证明全部系统误差已经消除。

| 光圈 | 均值图有效 cell：circle / continuous / pupil，分母1271 | pupil 十帧均成功 / 165 | pupil 自身有效域重复 RMS / px | pupil 均值拟合触界数 |
| --- | --- | ---: | ---: | ---: |
| F2.8 | 1271 / 1271 / 1257 | 158 | 0.01777 | 13 |
| F4 | 1271 / 1271 / 1271 | 165 | 0.01026 | 0 |
| F5.6 | 926 / 926 / 1271 | 165 | 0.01396 | 0 |
| F8 | 0 / 0 / 1271 | 164 | 0.02912 | 1 |
| F16 | 0 / 0 / 1260 | 158 | 0.06966 | **1054** |

F8/F16 的旧方法全失效，原因是固定 NCC 模板与收缩后的亮斑不匹配，不能把它写成实际中心不存在。Pupil 可扩大检出域，但 F16 大量半径/边缘触界；其“成功”包含这些触界拟合，不能把 1260 个成功结果当作可辨识的孔径或物理中心真值。

![白场重复性及网格结果](../evidence/20261015_aperture_centers_e48/white/white_comparison.png)

图展示每个观察器自身成功域，支持域随光圈/方法变化；同点比较以前表为准。右图是对各自图像中心的空间留出残差，不是独立物理精度。

F4 pupil 局部网格把空间留出的图像中心残差由仿射的 **0.06830 px 降至 0.02474 px**，说明白场上存在可预测的低频结构。反过来，现役 F2.8 的残差有约 **53.9%** 的留出 MSE 可由像素相位谐波解释，F4 仍有约 **34.9%**；连续 circle 在这两档的相位预测收益接近 0。F2.8 现役整数 NCC 峰在十帧中有 16/165 个 cell 换过像素。两者支持整数窗口敏感性这一线索，但相位和视场位置相关，不能唯一归因为像素锁定。

完整数值见[白场汇总](../evidence/20261015_aperture_centers_e48/white/white_study_summary.json)、[相位诊断](../evidence/20261015_aperture_centers_e48/white/phase_predictability.csv)及[中心位移图](../evidence/20261015_aperture_centers_e48/white/center_residuals.png)。

## 独立合成：检验偏差及反例

合成器使用 **8×8 像素面积积分的硬 pupil、邻居微像、高斯光学模糊和量化**；拟合器使用 4×4 软 pupil，生成与拟合不共用同一个响应模型。共五档×三场景×25个像素相位=375 个图案，三观察器各评一次。

| 合成条件 | 现役 circle / 连续 circle / 积分 pupil 的母圆中心 RMS，px |
| --- | --- |
| F4 均匀完整 pupil | 0.07946 / 0.00658 / 0.00604 |
| F4 照度梯度 | 0.15895 / 0.14940 / 0.01058 |
| F4 裁切 pupil | 0.81496 / 0.84114 / 0.13107；pupil 仅21/25有效 |
| F2.8 均匀完整 pupil | 0.23146 / **0.00861** / 0.14130 |

F4 积分模型在梯度条件下有明确优势，但 F2.8 的邻居/边缘模型失配造成显著偏差，裁切条件更是 0/25 有效。F16 均匀/梯度/裁切的 pupil 母圆误差为 0.121/0.205/0.260 px，亦不支持“收至最小光圈最准确”。裁切后的可见孔径中心与母圆中心不同，两个指标均保留在[合成汇总](../evidence/20261015_aperture_centers_e48/synthetic/summary.json)中。真实白场没有已知母圆中心，不能从这些合成误差推导真实机械中心精度。

## 视差深度：没有一致替换收益

RAW 前端沿用现役 all81 白场归一化/0.8 floor、badmask、裁切/翻转和 uint8 编码规则；每个候选重采样同一个历史 White，不把新 F4 白场兼作历史 F2.8 的平场。现役基准在 **150/150 帧**的 core9 重放与公共图像逐像素一致，最大误差 **0 DN**。

观察器固定为中心及水平/竖直 ±1、±2 的 **core9**，编码图上的 cornerSubPix / LK。棋盘角点和场景特征身份、SL 参考深度及来源 K/T 固定。比较使用 `D=A/Z+C, b=0` 与同样的每方向 XY、3×4 双线性二维 field；各候选只在训练棋盘上重拟合，场景不入训练。这是相同复杂度的实验标定模型，不宣称与生产 MATLAB 优化器逐参数等价。

两个协议均完整执行：index5 为整帧五折留出；depth3 复用 E43 固定距离三组，每个棋盘作为整段距离测试一次。下面是六候选**共同物理点**、field 状态的逐帧等权 MAE；不是把所有角点混成独立样本。共同支持域为 3764/3784 棋盘角点、57451/70040 自然特征。

| 候选 | index5 棋盘 / mm | index5 自然场景 / mm | depth3 整段距离棋盘 / mm |
| --- | ---: | ---: | ---: |
| **ideal_current** | **6.045** | **61.877** | **11.239** |
| F28_circle_affine | 6.022 | 61.968 | 11.151 |
| F4_circle_affine | 6.014 | 62.194 | 11.289 |
| F4_pupil_affine | 6.030 | 62.059 | 11.303 |
| F56_pupil_affine | 6.037 | 61.973 | 11.333 |
| F4_pupil_local | 6.050 | 62.109 | 11.352 |

F4 pupil 的白场收益未转成稳定深度收益。F2.8 重提取对照在距离留出有不到 1% 的改善，但自然场景无一致改善，也不能归功于收光圈。

为避免六候选共同域过严影响判断，另做每个候选与现役的**两两共同物理点**比较。差值为候选−现役，负值更好；5000 次整帧配对 bootstrap，95% 区间如下。

| 候选 | index5 棋盘 ΔMAE [95%CI] / mm | index5 场景 ΔMAE [95%CI] / mm | depth3 棋盘 ΔMAE [95%CI] / mm |
| --- | --- | --- | --- |
| F28 circle | −0.021 [−0.073,+0.024] | +0.040 [−0.321,+0.268] | −0.100 [−0.158,−0.048] |
| F4 circle | −0.021 [−0.097,+0.053] | +0.246 [−0.068,+0.507] | +0.050 [−0.054,+0.142] |
| F4 pupil affine | −0.023 [−0.085,+0.029] | **+0.175 [+0.072,+0.265]** | +0.053 [−0.010,+0.106] |
| F5.6 pupil affine | −0.005 [−0.047,+0.033] | +0.154 [−0.070,+0.437] | +0.098 [+0.047,+0.146] |
| F4 pupil local | +0.023 [−0.035,+0.080] | +0.231 [+0.033,+0.421] | +0.122 [+0.036,+0.209] |

两两共同域不同于六候选共同域，所以差值未必等于上一表两格直接相减。见[差值图](../evidence/20261015_aperture_centers_e48/synthesis/depth_differences.png)及[完整配对结果](../evidence/20261015_aperture_centers_e48/geometry_summary/paired_bootstrap.json)。curve-only、各方向横向残差和逐视角 D-MAD 也完整保存，没有只留下有利状态。

预先规定的 **2%** 是研究分辨尺度，不是用户深度容差。15 项 field-MAE 两两共同域比较的 99% **逐项**区间上界均低于 2% 改善；六候选共同域在 95% 下亦如此。但六候选共同域 F4 circle/index5 棋盘的 99% 改善区间为 **[−1.325%,+2.408%]**，仍容许 2% 收益。因此不作“全部口径已证明等价”的表述。bootstrap 没有重新拟合模型，也未重采样共享训练集、采集相关性或参考链误差；多个候选/指标未作多重比较校正。

## 覆盖、尾部和相对二维几何

| 候选 | 自身有效棋盘 / 3784 | 自身有效场景 / 70040 | 自身场景 MAE / mm | 场景中心 transport 失败 |
| --- | ---: | ---: | ---: | ---: |
| ideal_current | 3775 | 57764 | 61.566 | 0（原点直通） |
| F28 circle | 3778 | 57757 | 63.151 | 487 |
| F4 circle | 3776 | 57771 | 63.028 | 753 |
| F4 pupil affine | 3780 | 57751 | 61.856 | 577 |
| F5.6 pupil affine | 3781 | 57737 | 61.624 | 557 |
| F4 pupil local | 3779 | 57756 | **63.847** | 666 |

这些是各自有效域，点数接近不代表点集合相同。F4 local 的场景 MAE 自身域变化 **+2.281 mm，95%CI [+0.357,+4.949]**，帧 MAE 的 P95 为 **143.04→155.07 mm**；它包含点集合改变的影响，不能当成相同物理点上的纯几何偏差，但对实际采用候选的代价有意义。现役 transport 为原点直通，与候选重定位并非对称失败率实验。

所有候选深度逆解失败均为 **0**；没有因较大的正深度误差而裁剪。现役自然点自身域最大绝对误差 **2254.0 mm**、最大预测 Z **4123.9 mm**；F4 local 分别为 2247.2/4118.2 mm。尾部完整保留，“没有换中心的必要”不能写成“自然场景深度已经准确”。详见[覆盖总表](../evidence/20261015_aperture_centers_e48/geometry_summary/coverage_totals.csv)和[逐帧尾部](../evidence/20261015_aperture_centers_e48/geometry_summary/per_frame_with_tails.csv)。

存在局部二维几何收益：F4 local 的棋盘横向 RMS 在 index5 为 **0.05019→0.04875 px/step**，差值 95%CI [−0.00292,−0.00025]；depth3 为 **0.05136→0.04999**，区间 [−0.00289,−0.00019]。自然场景横向 RMS、逐视角 D-MAD 和深度未一致改善。故应表述为“部分角域横向一致性改善”，不能概括为几何完全无收益。

## 单列 K/T 重标：有用线索，尚未构成整链升级

在同一物理角点支持域上，中心相机径向二阶内参 K/D 和刚体外参 T 仅用训练帧拟合，再检验 43 个留出棋盘，共同参考点 3782 个。这里度量的是 PnP–SL 参考链一致性，和上面的视差反演深度是不同实验。

| 候选 | PnP–SL Z MAE / mm | PnP 重投影 RMS / px | SL→LF 重投影 RMS / px |
| --- | ---: | ---: | ---: |
| ideal_current | 7.339 | 0.24075 | 0.50645 |
| F28 circle | 7.648 | 0.24251 | 0.55260 |
| F4 circle | 6.910 | 0.23766 | **0.39276** |
| F4 pupil affine | 7.441 | 0.24001 | 0.53743 |
| F5.6 pupil affine | 7.317 | 0.23895 | 0.51804 |
| F4 pupil local | **6.549** | **0.23629** | 0.44135 |

F4 local 的 Z MAE 下降 **0.789 mm、约10.8%**，配对 95%CI **[−1.143,−0.423] mm**；SL 重投影下降 0.06510 px，区间 [−0.09710,−0.03149]。这是值得保留的条件性收益。F4 circle 的 Z 均值也下降，但差值区间 [−0.982,+0.122] mm 跨 0；其 SL 重投影改善较明确。两者的 PnP 重投影均值下降，95% 区间都仍跨 0，不能把三列均写成已确证提升。

![单独重标K/T的配对结果](../evidence/20261015_aperture_centers_e48/synthesis/reference_chain_differences.png)

历史 `stored_public` 观察器另有诊断结果，但与本次 uint8/cornerSubPix 基准不同，未混入上表。参考 Z/K/T 的独立物理真值不因重标而获得认证。当前结果支持将 F4 local 保留为未来**完整参考链重标**候选；未执行用新 K/T/Z 整链更新所有深度标签并重新验收，不能把本表当作视差深度升级。

## 决策与原理解释

对固定观测包补做了实际九视图检测位移分解：每个点只保留候选与现役在九视图均有效的观测，把九个二维位移分为均值共同项与均值为零的相对项，逐点验证平方能量相加恒等式。

| 候选 | 棋盘共同项占位移能量 / 共同点 | 场景共同项占位移能量 / 共同点 | 场景相对视差变化向量 RMS / LF px/step |
| --- | ---: | ---: | ---: |
| F4 circle | 81.5% / 3769 | 90.7% / 57586 | 0.04473 |
| F4 pupil affine | 61.4% / 3773 | 81.0% / 57650 | 0.02688 |
| F4 pupil local | 67.3% / 3773 | 87.2% / 57605 | 0.03801 |

这是解码后 LF 图坐标，与前面的原生 sensor 中心 RMS 单位不同；百分数是池化平方能量占比，不是位移幅值百分比。若 `x'_u=x_u+δ_common+δ_u`，则相对视差变化是 `d'_u−d_u=δ_u−δ_0`，共同项严格抵消。因此，中心图坐标/K/T 可以明显变化，视差深度只对剩余相对项响应。分解直接支持本批存在大量共同移动；剩余相对移动是否被 field 补偿、或者代表真实光学误差，本轮没有单独证明。完整五候选结果见[共同/相对位移分解](../evidence/20261015_aperture_centers_e48/synthesis/common_view_summary.json)。

1. **继续使用现役 ideal 和生产默认路径。** 五个新网格都很接近现役；全局网格池化及九视图共同移动解释了局部中心重复性与深度收益之间的落差。没有把“都被 field 吸收”当成已证实的归因。
2. **F4 白场有实际采集价值。** 本批 F4 保留足够光子、亮斑分离、所有采样 cell 成功且无 pupil 触界，是五档中较好的辅助中心提取条件。现役 circle 在 F4 也已明显更稳定；不必先换复杂算法才得到采集收益。F4 辅助中心白场和实际工作光圈的平场应各自采集。
3. **保留实验 pupil 和局部网格，不设为默认。** 它对照度梯度、部分角域几何和 K/T 有用；全开邻居影响、裁切和 F16 退化已有反例，且当前自然场景深度存在代价。
4. **物理中心与解码中心继续区分。** 收光圈看到的是主镜头出瞳经微透镜形成的孔径像；其中心会受出瞳位置、裁切、照度梯度、像差和像素积分影响。更圆、更稳定的亮斑不自动等于机械 MLA 中心，更不自动规定最优的解码采样网格。

若未来要检验完整重标收益，最有辨别力的补充是同次装配/同次焦点下的 F4 辅助白场、工作光圈白场与工作光圈棋盘/自然场景，并保留独立参考；当前不需要为等待这些数据而改变生产。名义孔径成像模型及本批 1/N 尺寸证据见 W01；这里的具体改进/失败结论均来自本批实际计算。

## 验证、产物与复现

计算根目录：`D:/BBNC/LF_calibration_v2/runs/calibration/20261015_aperture_centers`。完整候选 NPY、观测 NPZ、各折拟合及点包留在这里；小型证据原样快照到本报告引用目录，并在 [MANIFEST.json](../evidence/20261015_aperture_centers_e48/MANIFEST.json) 登记字节和 SHA256。脚本位于 `scripts/calibration_validation/e48_aperture_centers/`，通用 RAW 引擎沿用 E40。

- [数值/来源/留出验证](../evidence/20261015_aperture_centers_e48/geometry_summary/validation.json)：**passed**；独立重算 index5 的 6600 行和 depth3 的 1892 行，共 **8492 行**，96 个 curve/field 拟合模型，训练测试帧交集 0。最大深度重算差 2.91×10⁻¹¹ mm、MAE 差 4.27×10⁻¹⁴ mm。核对了物理来源/深度、候选顺序、field/逆解、共同点/失败数及尾部；不是仅复读汇总表。
- [K/T 验证](../evidence/20261015_aperture_centers_e48/intrinsic/validation.json)：**passed**；70 个训练模型、602 个留出点包独立核对，Z/点数差 0、训练测试交集 0。数量包含独立的历史观察器诊断与两种支持域。
- [主共同域表](../evidence/20261015_aperture_centers_e48/synthesis/primary_all_common.csv)、[自身有效域表](../evidence/20261015_aperture_centers_e48/synthesis/own_support.csv)、[K/T 配对区间](../evidence/20261015_aperture_centers_e48/synthesis/intrinsic_paired.json)、[机器决策摘要](../evidence/20261015_aperture_centers_e48/synthesis/decision_summary.json)均保留。
- 原始 RAW、生产 `mla_centers_ideal.npy`、算法/defaults、硬件登记均未修改；未创建提交。

在仓库根目录使用 `C:/Users/Admin/.conda/envs/soap/python.exe`，按以下模块顺序可重建（RAW 提取最耗时）：

```text
scripts.calibration_validation.e48_aperture_centers.white_centers --phase white
scripts.calibration_validation.e48_aperture_centers.white_centers --phase register
scripts.calibration_validation.e48_aperture_centers.white_centers --phase synthetic
scripts.calibration_validation.e48_aperture_centers.summarize_white
scripts.calibration_validation.common.mla_refine_eval_e40 --phase anchors
scripts.calibration_validation.common.mla_refine_eval_e40 --phase extract
scripts.calibration_validation.common.mla_refine_eval_e40 --phase evaluate
scripts.calibration_validation.common.mla_refine_eval_e40 --phase intrinsic
scripts.calibration_validation.e48_aperture_centers.summarize_geometry --phase depth3
scripts.calibration_validation.e48_aperture_centers.summarize_geometry --phase summarize
scripts.calibration_validation.e48_aperture_centers.summarize_geometry --phase validate
scripts.calibration_validation.e48_aperture_centers.common_view
scripts.calibration_validation.e48_aperture_centers.render_results
scripts.calibration_validation.e48_aperture_centers.publish_evidence
```

每行为 `python -m` 后的模块及参数；E40 四行都必须附加 `--datasets 20251222 --root runs/calibration/20261015_aperture_centers --candidate-manifest runs/calibration/20261015_aperture_centers/candidate_manifest.json`，以免误用 E40 的历史目录。白场阶段读取 W01 已生成的 F4 相位格；协议及现有冻结候选先保存再执行场景计算。
