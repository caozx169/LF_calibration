# 标定结论覆盖矩阵

更新：2026-10-12（新增mer3-7x7工作组与E47，共60个工作组）。结构化来源：[coverage_matrix.json](coverage_matrix.json)。
先读[历史综合讨论](historical_synthesis.md)，硬件事实见[家族登记](families.md)。

**E表示已执行特定子集，包含正例、负例和诊断，不表示通过精度验收。** 没有任何家族已获得全链独立公制认证。模型2×2已实际执行；其范围由E09/E10及E30名册限定。

本表按已有资产实际可回答的问题更新：无SL者保留LF-only/二维K检查，SL-only不填模型格，角域映射未知不猜中心视角。原始/生产参数未覆盖，当前未采新数据。

**空间标定是关键步骤：跨批次、跨观察器和独立场景都有收益。** 0319/0524单列为旧小面阵硬件/成像/观察器与简化估计方案的异常诊断，不是空间标定的反例。原负结果与分母保留；MLA倾斜是未验证的假设。

[纹理板＋SL深度二维空间标定路线](spatial_calibration_routes.md)已补查原代码和44个字符纹理栈，两批有保存shiftmap及30个warp。[E37](experiments/20261009_texture_sl_e37.md)新增44字符板/57棋盘帧固定旧几何下的五折优化、二维/标量场与纹理联合对照；E25/E30简化D场、E12应用warp与E26旧summary复核分别记账。

[E38](experiments/20261009_natural_texture_e38.md)已把没有专门字符板的1031等五批普通图像与角点联立A/C＋二维field：247张real/mixed、142绑定棋盘五折，另全221棋盘photo附件、1031整组场景互留及四方向跨批迁移。K/T固定、SL相对评价，权重和两类留出一起报告，不按目标测试选最优参数。

[E39](experiments/20261010_flatfield_lattice_e39.md)已用实际RAW验证平场与MLA：五White源143曝光、五批389棋盘/场景输入及214附件输入；各前端独立训练K/T与同点角域范围对照。0319只增加White/MLA，不扩成其场景或K/T完成；所有分母与候选范围分报。

[E41](experiments/20261010_mla_components_e41.md)已实际复用现役NCC/circle、多曝光质量和频谱组件，六组合在同389 RAW重提并另做350 K/T。匹配重标控制分离了重新标定与组件增益：精度变化小且不统一；同目标Python求解组件在25个真实问题加速比中位3.95倍。0319只White，生产标定包未切换。

[E42](experiments/20261010_mla_phase_e42.md)用真实四窗交叉定位粗峰跳变，并完成连续/像素积分五候选389 RAW及硬件跨镜头对应；White重复性收益与深度收益分报。[E43](experiments/20261010_mla_holdouts_e43.md)固定参考链，另做整段距离/板心半径留出与覆盖/尾部诊断，不把逐折场景当新样本。

[E44](experiments/20261010_mla_local_joint_e44.md)已把连续定位的局部模板接入同389 RAW、各自K/T与三种整帧分组的训练侧联合选择；White更贴中心并未带来统一深度收益。实际共同视图移动与微小相对响应、编码/定位非线性、field自由度分别诊断，不把数值秩当物理中心认证。

[E45](experiments/20261011_angular_field_e45.md)进一步验证逐视角场的角域共享：310拟合、双向未拟合角圈预测和55冻结场模式；linear减参保住多数Z收益，二维/角步/场景代价单列。[E46](experiments/20261011_texture_angular_e46.md)分别执行原MAT/LK纹理联合与真正象限留出；整块无数据的bilinear节点不参加有效排名，有全局先验的区域外推保留覆盖与尾部。两个观察器协议不混榜，五批之外不填新执行范围。

## 状态与指标

M=元数据/表示复核，H=历史数值，E=已执行注明子集，R=输入已定位尚未执行，B=缺具体来源或条件，U=未知，—=对子集不适用，W=其他任务尚未交付。

参考链MAE、观察器预测MAE、图像photo/EPI proxy与独立公制精度是不同对象；交错/深度/跨会话留出也是不同设计。目录、处理副本和帧数不等于独立采集数量。

## 工作组×检查

| 工作组/处理分支 | White/MLA | K/D | 独立PnP | 原生参考 | LF–ref T |
|---|---|---|---|---|---|
| legacy-2024 | M | E | E | E | E |
| psf-0317 | M | E | E | E | E |
| optics-0424 | M | U | B | U | B |
| scan-0429 | M | U | B | U | B |
| outdoor-0505 | M | M | B | R | B |
| outdoor-0702 | M | M | B | R | B |
| outdoor-1024 | M | M | B | R | B |
| outdoor-1021 | M | M | B | R | H |
| outdoor-1029 | M | M | B | R | H |
| legacy-lidar | M | M | B | R | B |
| paired-0820 | M | E | E | E | E |
| paired-0903 | M | E | E | E | E |
| h-sl-september | M | U | B | E | B |
| d-0916-k | M | M | B | B | B |
| 1031-scan | M | M | B | E | B |
| 1031-noscan | E | E | E | E | E |
| 1222 | E | E | E | E | E |
| 0319 | E | E | E | E | E |
| 0524 | E | E | E | E | E |
| 0526 | E | E | E | E | E |
| 0526-2 | E | E | E | E | E |
| 0604 | E | M | R | E | E |
| mer3-7x7 | E | E | E | B | B |
| ubuntu-june | M | E | E | U | U |
| ubuntu-0703 | M | E | E | U | U |
| ubuntu-0704 | M | E | E | U | U |
| ubuntu-0709 | M | E | E | U | U |
| ubuntu-white | E | — | — | — | — |
| ubuntu-0811 | M | E | E | U | U |
| ubuntu-handeye-only | M | E | E | U | — |
| ubuntu-0824 | M | E | E | U | U |
| ubuntu-0825 | M | M | R | U | U |
| p16-0806 | M | H | B | B | B |
| ubuntu-0916 | M | E | E | U | U |
| p16-0924 | M | M | R | E | H |
| legacy-paired-depth | M | E | E | E | E |
| tof-pairs | U | U | B | M | B |
| unclassified | U | U | B | U | B |
| early-2d-0925 | U | E | U | E | U |
| early-2d-1120 | U | E | U | E | U |
| paired-0414-conflict | U | E | E | E | E |
| paired-1223-unbound | U | E | E | E | E |
| paired-0318-unbound | U | E | E | E | E |
| paired-0418-unbound | U | E | E | E | E |
| sl-h0509 | U | U | U | E | U |
| unbound-2d-d-20250312-checkboard-776x1037-images | U | E | U | U | U |
| unbound-2d-d-20250320-checkboard_extrin-776x1037-images | U | E | U | U | U |
| unbound-2d-d-20250320-checkboard_intrin-776x1037-images | U | E | U | U | U |
| unbound-2d-d-20250324-checkboard_extrin-776x1037-images | U | B | U | U | U |
| unbound-2d-d-20250417-checkboard-537x717-images | U | E | U | U | U |
| unbound-2d-h-20250417-checkboard-7000x9344-bmp | U | E | U | U | U |
| unbound-2d-e-20250610-checkboard-918x1368-avi | U | E | U | U | U |
| unbound-2d-e-20250611-checkboard-1836x2744-avi | U | B | U | U | U |
| unbound-2d-e-20250611-checkboard-1836x2744-tif | U | B | U | U | U |
| unbound-2d-d-20241209-checkboard-2328x3111-tif | U | E | U | U | U |
| unbound-2d-d-1018-Tor_20231018_19_23_25_1-379x499-tif | U | B | U | U | U |
| unbound-2d-d-1018-Tor_20231018_19_26_07_2-3032x3992-tif | U | B | U | U | U |
| unbound-2d-d-1018-Tor_20231018_19_26_07_2-379x499-tif | U | E | U | U | U |
| unbound-2d-d-1018-Tor_20231018_20_01_00_1-3032x3992-tif | U | B | U | U | U |
| unbound-2d-d-1018-Tor_20231018_20_01_00_1-379x499-tif | U | B | U | U | U |

| 工作组/处理分支 | 角点/EPI | 模型 | A/Z+C | field | photo | CD/球面 |
|---|---|---|---|---|---|---|
| legacy-2024 | E | E | E | E | E | B |
| psf-0317 | E | B | B | B | B | — |
| optics-0424 | R | B | B | U | B | — |
| scan-0429 | R | B | B | U | B | — |
| outdoor-0505 | E | B | B | U | B | B |
| outdoor-0702 | E | B | B | U | B | B |
| outdoor-1024 | E | B | B | U | B | B |
| outdoor-1021 | E | B | M | U | B | B |
| outdoor-1029 | E | B | M | U | B | B |
| legacy-lidar | R | B | B | U | B | B |
| paired-0820 | E | E | E | E | B | B |
| paired-0903 | E | E | E | E | B | B |
| h-sl-september | B | B | B | U | B | B |
| d-0916-k | R | B | B | U | B | B |
| 1031-scan | R | B | B | B | B | B |
| 1031-noscan | E | E | E | E | E | B |
| 1222 | E | E | E | E | E | B |
| 0319 | E | E | E | E | E | B |
| 0524 | E | E | E | E | E | B |
| 0526 | E | E | E | E | E | B |
| 0526-2 | E | E | E | E | E | B |
| 0604 | E | B | B | B | B | B |
| mer3-7x7 | E | B | E | B | M | B |
| ubuntu-june | E | B | E | E | B | B |
| ubuntu-0703 | E | H | E | E | H | B |
| ubuntu-0704 | E | H | E | E | H | B |
| ubuntu-0709 | E | H | E | E | B | B |
| ubuntu-white | — | — | — | — | — | — |
| ubuntu-0811 | E | H | E | E | B | B |
| ubuntu-handeye-only | M | B | M | M | B | B |
| ubuntu-0824 | E | B | E | E | B | B |
| ubuntu-0825 | H | H | M | H | B | B |
| p16-0806 | R | H | H | H | B | B |
| ubuntu-0916 | E | H | E | E | U | B |
| p16-0924 | R | B | M | M | U | B |
| legacy-paired-depth | E | E | E | E | B | B |
| tof-pairs | E | B | B | U | B | B |
| unclassified | U | U | U | U | U | B |
| early-2d-0925 | U | U | U | U | U | U |
| early-2d-1120 | U | U | U | U | U | U |
| paired-0414-conflict | U | U | U | U | U | U |
| paired-1223-unbound | U | U | U | U | U | U |
| paired-0318-unbound | U | U | U | U | U | U |
| paired-0418-unbound | U | U | U | U | U | U |
| sl-h0509 | U | U | U | U | U | U |
| unbound-2d-d-20250312-checkboard-776x1037-images | U | U | U | U | U | U |
| unbound-2d-d-20250320-checkboard_extrin-776x1037-images | U | U | U | U | U | U |
| unbound-2d-d-20250320-checkboard_intrin-776x1037-images | U | U | U | U | U | U |
| unbound-2d-d-20250324-checkboard_extrin-776x1037-images | U | U | U | U | U | U |
| unbound-2d-d-20250417-checkboard-537x717-images | U | U | U | U | U | U |
| unbound-2d-h-20250417-checkboard-7000x9344-bmp | U | U | U | U | U | U |
| unbound-2d-e-20250610-checkboard-918x1368-avi | U | U | U | U | U | U |
| unbound-2d-e-20250611-checkboard-1836x2744-avi | U | U | U | U | U | U |
| unbound-2d-e-20250611-checkboard-1836x2744-tif | U | U | U | U | U | U |
| unbound-2d-d-20241209-checkboard-2328x3111-tif | U | U | U | U | U | U |
| unbound-2d-d-1018-Tor_20231018_19_23_25_1-379x499-tif | U | U | U | U | U | U |
| unbound-2d-d-1018-Tor_20231018_19_26_07_2-3032x3992-tif | U | U | U | U | U | U |
| unbound-2d-d-1018-Tor_20231018_19_26_07_2-379x499-tif | U | U | U | U | U | U |
| unbound-2d-d-1018-Tor_20231018_20_01_00_1-3032x3992-tif | U | U | U | U | U | U |
| unbound-2d-d-1018-Tor_20231018_20_01_00_1-379x499-tif | U | U | U | U | U | U |

## 每行的最新实际子集

旧证据索引及完整限定保留在JSON；下面列出本轮实际扩展，不把状态填满整个物理家族。

### legacy-2024 — 2024 LF29/扫描及其他旧SL派生

登记成员：20240511、20241013、20241025、20241111、20241125、20241126、20241202、20241224。

处理域：早期8×8/8×16scan文件名与64页产物；不同日期不能合并成一个K域。

- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20241013, 20241025, 20241111, 20241125, 20241126, legacy_tmp。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20241013, 20241025, 20241111, 20241125, 20241126, 20241202, legacy_tmp。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20241013, 20241013_real, 20241025, 20241111, 20241125, 20241126, 20241202, 20241202_real, 20241224, legacy_tmp。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20241013, 20241025, 20241111, 20241125, 20241126, legacy_tmp。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20240511。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20241013, 20241025, 20241111, 20241125, 20241126, legacy_tmp。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。
- [E37](experiments/20261009_texture_sl_e37.md)：20241013, 20241111, 20241126。44字符板/57棋盘帧；新五折标量/二维角点场、SL纹理细化和联合目标，独立纹理LK；冻结旧K/T，仅field/曲线留出；1126尺度冲突保留。

原有限定：40511纸面18×27/11mm为印字非实物尺测；多个旧projection版本；其他日期只有LF/depth共存语义。

### psf-0317 — 20250317像差/PSF

登记成员：20250317。

处理域：45×45×187×13 PSF/offset；1836×2744浮点棋盘派生。

- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20250317。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20250317。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20250317。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。

原有限定：coefs187×5不是runtime A/Z+C；187点×13条件不等于187独立标定姿态；硬件/尺度未定。

### optics-0424 — 20250424/0521光度与PSF

登记成员：20250424、20250521。

处理域：65MP RAW与旧photometric/PSF资产，非独立SL已配对组。

本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。

原有限定：0521 depth.txt为粗距离叙述；未建立逐spot公制GT。

### scan-0429 — 20250429空间扫描

登记成员：20250429。

处理域：9344×7000 RAW；scan3×3/9×9，9×9样例81 BMP不是81角域页。

本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。

原有限定：MLA角域和扫描位移标定未定，不能把扫描帧作为多视角EPI。

### outdoor-0505 — 20250505 13×13空间3倍

登记成员：20250505。

处理域：169页1611×2151完整栈、9页选择栈；focus1/focus2分别保留。

- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20250505。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。

原有限定：PCD几何可读但物理单位/轴与LF配对须来源确认；早期zoom/focus与后期尼康链不强并；选择栈不是新硬件。

### outdoor-0702 — 20250702 13×13空间3倍

登记成员：20250702。

处理域：169页1611×2151完整栈、9页选择栈；center/random。

- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20250702。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。

原有限定：PCD几何可读但物理单位/轴与LF配对须来源确认；早期zoom/focus与后期尼康链不强并；选择栈不是新硬件。

### outdoor-1024 — 20251024 13×13空间3倍

登记成员：20251024。

处理域：169页1611×2151完整栈、9页选择栈；circle。

- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20251024。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。

原有限定：PCD几何可读但物理单位/轴与LF配对须来源确认；早期zoom/focus与后期尼康链不强并；选择栈不是新硬件。

### outdoor-1021 — 20251021户外大板与圆板

登记成员：20251021。

处理域：169页537×717、scan1；派生9页241 crop/57 ROI；尼康70–200目标200，实际zoom未知。

- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20251021。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。

原有限定：8 RAW棋盘组和8 TIFF只证计数；165为脚本输入且未save，20为继承对象；不能任取作为实物格距；T11圆点为拟合。

### outdoor-1029 — 20251029户外scan1

登记成员：20251029。

处理域：169页537×717完整、9页选择；原PCD→XY翻号→T→griddata_z。

- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20251029。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。

原有限定：checkboard17BMP/17PCD和circle29/29不等于已证配对；T14圆点拟合；插值_z与原PCD不能混为独立参照。

### legacy-lidar — 其他早期LiDAR与动态样本

登记成员：20250506、20250529、20250529_01、20250529_02、20250529_03、20250711、20250606。

处理域：旧LF/PCD树与运动视频，实际angular/scan逐子集unknown。

本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。

原有限定：13×13物理归属未逐批证；4×2.25 FOV为虚拟LiDAR投影；0606文字70cm不是逐帧GT。

### paired-0820 — 20250820十字棋盘

登记成员：20250820。

处理域：扫描/noscan分支；对象格距15mm、十字板。

- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20250820。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20250820。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20250820, E_20250820__board, E_20250820__board2, E_20250820__checkboard。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20250820。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20250820。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。

原有限定：代码10不能覆盖对象15；理想WorldPoints不等于实体尺测；视域/scan模型需复原。

### paired-0903 — 20250903普通棋盘

登记成员：20250903。

处理域：扫描/noscan分支；对象格距20mm、普通板。

- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20250903。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20250903。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20250903, E_20250903__checkboard, H_20250903__00001。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20250903。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20250903。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。

原有限定：不与0820十字15mm板强并；旧代码10非统一物理尺。

### h-sl-september — H 2025九月SL原采集

登记成员：20250916、20250917、20250918、20250923。

处理域：9月17/23为timestamp_0000 LF与_0001 SL；MLA/scan未定。

- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：H_20250916__202509161, H_20250917__bdb, H_20250918__timestamp_groups, H_20250923__timestamp_groups。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：不是20260916；9 BMP不证明9×9 MLA；H→D0916_k逐样本未证。

### d-0916-k — D 20250916_k派生9×9

登记成员：20250916_k。

处理域：81页2328×3111完整栈、9页选择；空间3倍。

本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。

原有限定：不能依据日期自动绑定H0916原始MPDAT；13×13户外硬件不适用于本处理证据。

### 1031-scan — 20251031/1109保留扫描分支

登记成员：20251031、20251109。

处理域：9 BMP→9角度选择页2328×3111；镜前反射镜；与noscan不同像素尺度。

- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：H_20251031__board。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：120 F旧输入映射H及8中心同源支持已存，但配置没改；不能把noscan K/coef直接乘用于scan。

### 1031-noscan — 20251031现役noscan3分支

登记成员：20251031。

处理域：81×768×1024，借1222White/MLA/K，自身LF–SL T；镜面状态独立。

- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20251031。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E26](experiments/20261009_historical_frontend_checks_e26.md)：20251031。实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20251031。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20251031。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20251031。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20251031。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。
- [E38](experiments/20261009_natural_texture_e38.md)：20251031。无专门字符板的五批247场景/142绑定棋盘；共享A/C与二维场五折、全221棋盘photo附件、1031整组互留及四方向迁移。固定K/T、SL相对评价、原角点不动；0526含点板/平台；权重候选并报不选测试最优。
- [E39](experiments/20261010_flatfield_lattice_e39.md)：20251031。五唯一White源143曝光留出/中心代理；1031复用1222 White但单独重放。五批389 RAW做12前端与折内A/C/二维field，214输入编码域/相位/采样顺序候选附件；142棋盘标K、130独立SL标T并留出。0319仅White/MLA，不填场景/K/T。White均匀度、几何重复性、跟踪覆盖及深度分报；没有时间噪声实测，不改生产。
- [E40](experiments/20261010_mla_refinement_e40.md)：20251031。五源White/合成冻结圆弧及受约束网格、全局频谱候选；五批389 RAW同核心9视角、实际编码观察器与相同复杂度折内A/C/二维field，另重标K/T。自身、全候选和与现役配对共同支持分报；0319仅White，不由代理定位RMS认证光学中心或生产改进。
- [E41](experiments/20261010_mla_components_e41.md)：20251031。五White源固定格元身份复用原NCC/circle、频谱初值/格距及多曝光质量聚合；六候选389 RAW、300训练折曲线/二维场、350 K/T/1820点包。组件增益相对匹配重标控制与现役分别报告，中心精度无统一提升；25个真实同目标Python问题求解速度比中位3.95倍，数值mask不变。0319仅White；不把White重复性、求解加速或条件参考Z当绝对精度，也不替换生产。
- [E42](experiments/20261010_mla_phase_e42.md)：20251031。五源已有White四窗交叉实验证实整数切窗足以复现中心跳变；连续NCC/circle改善跨曝光重复性，积分模型有合成收益但真实深度不统一。五冻结候选389 RAW、250训练参数、300 K/T/1560点包；0526两镜头同格身份与White响应分报，0524旧小面阵异常不混入同机重装。0319仅White；原生/输出方向及标称焦距来源明确。
- [E43](experiments/20261010_mla_holdouts_e43.md)：20251031。冻结E41 ideal实际编码core9、参考Z/K/T及训练资格；index5逐值回归，depth3/fov3只改训练帧组成。55split/3143点包/12572行；四批整段留出仍有field收益，距离外推绝对误差增加。测试板心半径不是完整区域外推；场景各折只作诊断，0524保留为具体硬件/观察器案例，不削弱空间标定一般作用。
- [E44](experiments/20261010_mla_local_joint_e44.md)：20251031。五源24619/24705 White格固定5x7局部模板，alpha0/.5/1真实389 RAW、150曲线/场参数和200 K/T/1040点包；55split训练侧归一White+二维几何离散选择及有限响应自由度诊断。White空间留出五源均改善，固定field态棋盘MAE变化<0.2mm、未有统一几何增益；实际全幅检测位移能量65–96%为视图共同分量，不能简单归为field吸收或认证物理中心。0319仅White；0524旧小面阵异常与0526大面阵分报，不削弱空间标定一般作用，不替换生产包。
- [E45](experiments/20261011_angular_field_e45.md)：20251031。冻结E41/E43编码core9与参考K/T/Z；160主index5/depth3加150整帧/角圈双重留出拟合、55冻结场模式诊断。50参数线性场保住多数194参数自由场深度收益，1031/1222/0526_2双向角圈有配对收益；0526压缩有代价，二次角域项改善二维但不统一改善Z。十字角域不辨识uxuy，原生/每角步、普通场景重复折及巨大正Z分报；无RAW重提/K/T重标/推理，不替换生产。
- [E46](experiments/20261011_texture_angular_e46.md)：20251031。两协议分别记账：原E38 MAT/LK五批389源帧，free/角域linear九分支225参数包与150次180迭代优化；固定J.05联合权重方案五批场景有配对收益、棋盘代价并报，非光度单独贡献；同权重J5收益小，640配对逐值复核。另E43编码角点20真正象限组16可执行、5512唯一测试点。整块无观测时bilinear节点欠约束，只作最小范数外推诊断；poly2全局先验四批有收益，0526深度/空间同时外推且尾误差增大。原K/T/Z冻结，非全链独立公制认证；0524旧小面阵异常不削弱一般空间标定，不改生产。

原有限定：T重投影1.64→0.301px是同对应点拟合；46field姿态Z1756.2–2674.7mm；纸板/镜面/借前端混杂。

### 1222 — 20251222 105mm硬板非扫描

登记成员：20251222。

处理域：81×768×1024 prefield.tif，_interp postfield，_z_proj为prefield参考；b=0。

- [E09](experiments/20260930_corner_2x2_half_table.md)：20251222。1222原37角点链；43帧双参考、输出域折内场
- [E10](experiments/20261002_model_2x2_column.md)：20251222。1222模型原44帧/共同43帧；prefield双参考2×2
- [E11](experiments/20261002_model_dspace_correction.md)：20251222。1222模型输出校正；按A/C控制变量修订解释
- [E12](experiments/20261004_image_domain_field.md)：20251222。1222严格同field训练/测试输入图像域实验，候选处理非生产替换
- [E13](experiments/20261004_pointboard_independent.md)：20251222。1222的36个棋盘拟合外pointboard样本；单SL参考族
- [E14](experiments/20261004_reference_divergence_modes.md)：20251222。1222参考差异恒等式分解，代数项非独立物理贡献率
- [E15](experiments/20261004_sphere_evaluator.md)：20251222。仅合成球/评价器灵敏度，不是真实球面验收
- [E16](experiments/20261005_distance_trend_attribution.md)：20251222。1222扰动补偿/距离关联，不排除K/板尺/SL任一环节
- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20251222。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E26](experiments/20261009_historical_frontend_checks_e26.md)：20251222。实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20251222。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20251222。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20251222。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20251222。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。
- [E33](experiments/20261009_historical_field_asset_identity_e33.md)：20251222。四主链106帧9328角点逐文件配对与旧真实行ID一致；24真实MAT坐标自洽非物理精度。
- [E38](experiments/20261009_natural_texture_e38.md)：20251222。无专门字符板的五批247场景/142绑定棋盘；共享A/C与二维场五折、全221棋盘photo附件、1031整组互留及四方向迁移。固定K/T、SL相对评价、原角点不动；0526含点板/平台；权重候选并报不选测试最优。
- [E39](experiments/20261010_flatfield_lattice_e39.md)：20251222。五唯一White源143曝光留出/中心代理；1031复用1222 White但单独重放。五批389 RAW做12前端与折内A/C/二维field，214输入编码域/相位/采样顺序候选附件；142棋盘标K、130独立SL标T并留出。0319仅White/MLA，不填场景/K/T。White均匀度、几何重复性、跟踪覆盖及深度分报；没有时间噪声实测，不改生产。
- [E40](experiments/20261010_mla_refinement_e40.md)：20251222。五源White/合成冻结圆弧及受约束网格、全局频谱候选；五批389 RAW同核心9视角、实际编码观察器与相同复杂度折内A/C/二维field，另重标K/T。自身、全候选和与现役配对共同支持分报；0319仅White，不由代理定位RMS认证光学中心或生产改进。
- [E41](experiments/20261010_mla_components_e41.md)：20251222。五White源固定格元身份复用原NCC/circle、频谱初值/格距及多曝光质量聚合；六候选389 RAW、300训练折曲线/二维场、350 K/T/1820点包。组件增益相对匹配重标控制与现役分别报告，中心精度无统一提升；25个真实同目标Python问题求解速度比中位3.95倍，数值mask不变。0319仅White；不把White重复性、求解加速或条件参考Z当绝对精度，也不替换生产。
- [E42](experiments/20261010_mla_phase_e42.md)：20251222。五源已有White四窗交叉实验证实整数切窗足以复现中心跳变；连续NCC/circle改善跨曝光重复性，积分模型有合成收益但真实深度不统一。五冻结候选389 RAW、250训练参数、300 K/T/1560点包；0526两镜头同格身份与White响应分报，0524旧小面阵异常不混入同机重装。0319仅White；原生/输出方向及标称焦距来源明确。
- [E43](experiments/20261010_mla_holdouts_e43.md)：20251222。冻结E41 ideal实际编码core9、参考Z/K/T及训练资格；index5逐值回归，depth3/fov3只改训练帧组成。55split/3143点包/12572行；四批整段留出仍有field收益，距离外推绝对误差增加。测试板心半径不是完整区域外推；场景各折只作诊断，0524保留为具体硬件/观察器案例，不削弱空间标定一般作用。
- [E44](experiments/20261010_mla_local_joint_e44.md)：20251222。五源24619/24705 White格固定5x7局部模板，alpha0/.5/1真实389 RAW、150曲线/场参数和200 K/T/1040点包；55split训练侧归一White+二维几何离散选择及有限响应自由度诊断。White空间留出五源均改善，固定field态棋盘MAE变化<0.2mm、未有统一几何增益；实际全幅检测位移能量65–96%为视图共同分量，不能简单归为field吸收或认证物理中心。0319仅White；0524旧小面阵异常与0526大面阵分报，不削弱空间标定一般作用，不替换生产包。
- [E45](experiments/20261011_angular_field_e45.md)：20251222。冻结E41/E43编码core9与参考K/T/Z；160主index5/depth3加150整帧/角圈双重留出拟合、55冻结场模式诊断。50参数线性场保住多数194参数自由场深度收益，1031/1222/0526_2双向角圈有配对收益；0526压缩有代价，二次角域项改善二维但不统一改善Z。十字角域不辨识uxuy，原生/每角步、普通场景重复折及巨大正Z分报；无RAW重提/K/T重标/推理，不替换生产。
- [E46](experiments/20261011_texture_angular_e46.md)：20251222。两协议分别记账：原E38 MAT/LK五批389源帧，free/角域linear九分支225参数包与150次180迭代优化；固定J.05联合权重方案五批场景有配对收益、棋盘代价并报，非光度单独贡献；同权重J5收益小，640配对逐值复核。另E43编码角点20真正象限组16可执行、5512唯一测试点。整块无观测时bilinear节点欠约束，只作最小范数外推诊断；poly2全局先验四批有收益，0526深度/空间同时外推且尾误差增大。原K/T/Z冻结，非全链独立公制认证；0524旧小面阵异常不削弱一般空间标定，不改生产。

原有限定：70棋盘、61fieldaccepted、Z1249.9–2338.7；pointboard36有MPDAT，00033排除。本轮SL原生坐标长度中位25.08051mm对名义25；44 LF帧/3863角点完整5折整帧留出radial2 Z逐帧等权MAE7.425mm。无认证长度标准；近重复物理姿态和同session系统误差未证明独立。storedKD_trainT 7.490mm与存量KD/T同批3.191mm均仅诊断，不能按完整留出精度比较。旧scaled-to-SL PnP非独立，旧2x2撤回；模型2x2已执行，范围由E09/E10及E30名册限定。

### 0319 — 20260319小面阵

登记成员：20260319。

处理域：RAW3672×5496，stack81×407×609与配置768×1024冲突。

- [E24](experiments/20261009_observer_failure_followup_e24.md)：20260319。0319指定尾部帧分解和0524预选12帧共同角点三观察器；非物理真值仲裁。
- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20260319。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E26](experiments/20261009_historical_frontend_checks_e26.md)：20260319。实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20260319。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20260319。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20260319。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20260319。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。
- [E39](experiments/20261010_flatfield_lattice_e39.md)：20260319。五唯一White源143曝光留出/中心代理；1031复用1222 White但单独重放。五批389 RAW做12前端与折内A/C/二维field，214输入编码域/相位/采样顺序候选附件；142棋盘标K、130独立SL标T并留出。0319仅White/MLA，不填场景/K/T。White均匀度、几何重复性、跟踪覆盖及深度分报；没有时间噪声实测，不改生产。
- [E40](experiments/20261010_mla_refinement_e40.md)：20260319。五源White/合成冻结圆弧及受约束网格、全局频谱候选；五批389 RAW同核心9视角、实际编码观察器与相同复杂度折内A/C/二维field，另重标K/T。自身、全候选和与现役配对共同支持分报；0319仅White，不由代理定位RMS认证光学中心或生产改进。
- [E41](experiments/20261010_mla_components_e41.md)：20260319。五White源固定格元身份复用原NCC/circle、频谱初值/格距及多曝光质量聚合；六候选389 RAW、300训练折曲线/二维场、350 K/T/1820点包。组件增益相对匹配重标控制与现役分别报告，中心精度无统一提升；25个真实同目标Python问题求解速度比中位3.95倍，数值mask不变。0319仅White；不把White重复性、求解加速或条件参考Z当绝对精度，也不替换生产。
- [E42](experiments/20261010_mla_phase_e42.md)：20260319。五源已有White四窗交叉实验证实整数切窗足以复现中心跳变；连续NCC/circle改善跨曝光重复性，积分模型有合成收益但真实深度不统一。五冻结候选389 RAW、250训练参数、300 K/T/1560点包；0526两镜头同格身份与White响应分报，0524旧小面阵异常不混入同机重装。0319仅White；原生/输出方向及标称焦距来源明确。
- [E44](experiments/20261010_mla_local_joint_e44.md)：20260319。五源24619/24705 White格固定5x7局部模板，alpha0/.5/1真实389 RAW、150曲线/场参数和200 K/T/1040点包；55split训练侧归一White+二维几何离散选择及有限响应自由度诊断。White空间留出五源均改善，固定field态棋盘MAE变化<0.2mm、未有统一几何增益；实际全幅检测位移能量65–96%为视图共同分量，不能简单归为field吸收或认证物理中心。0319仅White；0524旧小面阵异常与0526大面阵分报，不削弱空间标定一般作用，不替换生产包。

原有限定：67棋盘无已配置投影；所谓MLA歪仅待验证原因；域不一致前不得用现配置K/PnP深度评分。

当前空间标定解释：用户报告安装问题的旧小面阵支线；当前负结果用于具体硬件/成像/观察器/分块估计方案排障，不是空间标定的反例。

### 0524 — 20260524小面阵

登记成员：20260524。

处理域：81×400×608、2.4µm/50mm、nominal20mm；ownWhite。

- [E24](experiments/20261009_observer_failure_followup_e24.md)：20260524。0319指定尾部帧分解和0524预选12帧共同角点三观察器；非物理真值仲裁。
- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20260524。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E26](experiments/20261009_historical_frontend_checks_e26.md)：20260524。实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20260524。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20260524。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20260524。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20260524。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。
- [E33](experiments/20261009_historical_field_asset_identity_e33.md)：20260524。四主链106帧9328角点逐文件配对与旧真实行ID一致；24真实MAT坐标自洽非物理精度。
- [E38](experiments/20261009_natural_texture_e38.md)：20260524。无专门字符板的五批247场景/142绑定棋盘；共享A/C与二维场五折、全221棋盘photo附件、1031整组互留及四方向迁移。固定K/T、SL相对评价、原角点不动；0526含点板/平台；权重候选并报不选测试最优。
- [E39](experiments/20261010_flatfield_lattice_e39.md)：20260524。五唯一White源143曝光留出/中心代理；1031复用1222 White但单独重放。五批389 RAW做12前端与折内A/C/二维field，214输入编码域/相位/采样顺序候选附件；142棋盘标K、130独立SL标T并留出。0319仅White/MLA，不填场景/K/T。White均匀度、几何重复性、跟踪覆盖及深度分报；没有时间噪声实测，不改生产。
- [E40](experiments/20261010_mla_refinement_e40.md)：20260524。五源White/合成冻结圆弧及受约束网格、全局频谱候选；五批389 RAW同核心9视角、实际编码观察器与相同复杂度折内A/C/二维field，另重标K/T。自身、全候选和与现役配对共同支持分报；0319仅White，不由代理定位RMS认证光学中心或生产改进。
- [E41](experiments/20261010_mla_components_e41.md)：20260524。五White源固定格元身份复用原NCC/circle、频谱初值/格距及多曝光质量聚合；六候选389 RAW、300训练折曲线/二维场、350 K/T/1820点包。组件增益相对匹配重标控制与现役分别报告，中心精度无统一提升；25个真实同目标Python问题求解速度比中位3.95倍，数值mask不变。0319仅White；不把White重复性、求解加速或条件参考Z当绝对精度，也不替换生产。
- [E42](experiments/20261010_mla_phase_e42.md)：20260524。五源已有White四窗交叉实验证实整数切窗足以复现中心跳变；连续NCC/circle改善跨曝光重复性，积分模型有合成收益但真实深度不统一。五冻结候选389 RAW、250训练参数、300 K/T/1560点包；0526两镜头同格身份与White响应分报，0524旧小面阵异常不混入同机重装。0319仅White；原生/输出方向及标称焦距来源明确。
- [E43](experiments/20261010_mla_holdouts_e43.md)：20260524。冻结E41 ideal实际编码core9、参考Z/K/T及训练资格；index5逐值回归，depth3/fov3只改训练帧组成。55split/3143点包/12572行；四批整段留出仍有field收益，距离外推绝对误差增加。测试板心半径不是完整区域外推；场景各折只作诊断，0524保留为具体硬件/观察器案例，不削弱空间标定一般作用。
- [E44](experiments/20261010_mla_local_joint_e44.md)：20260524。五源24619/24705 White格固定5x7局部模板，alpha0/.5/1真实389 RAW、150曲线/场参数和200 K/T/1040点包；55split训练侧归一White+二维几何离散选择及有限响应自由度诊断。White空间留出五源均改善，固定field态棋盘MAE变化<0.2mm、未有统一几何增益；实际全幅检测位移能量65–96%为视图共同分量，不能简单归为field吸收或认证物理中心。0319仅White；0524旧小面阵异常与0526大面阵分报，不削弱空间标定一般作用，不替换生产包。
- [E45](experiments/20261011_angular_field_e45.md)：20260524。冻结E41/E43编码core9与参考K/T/Z；160主index5/depth3加150整帧/角圈双重留出拟合、55冻结场模式诊断。50参数线性场保住多数194参数自由场深度收益，1031/1222/0526_2双向角圈有配对收益；0526压缩有代价，二次角域项改善二维但不统一改善Z。十字角域不辨识uxuy，原生/每角步、普通场景重复折及巨大正Z分报；无RAW重提/K/T重标/推理，不替换生产。
- [E46](experiments/20261011_texture_angular_e46.md)：20260524。两协议分别记账：原E38 MAT/LK五批389源帧，free/角域linear九分支225参数包与150次180迭代优化；固定J.05联合权重方案五批场景有配对收益、棋盘代价并报，非光度单独贡献；同权重J5收益小，640配对逐值复核。另E43编码角点20真正象限组16可执行、5512唯一测试点。整块无观测时bilinear节点欠约束，只作最小范数外推诊断；poly2全局先验四批有收益，0526深度/空间同时外推且尾误差增大。原K/T/Z冻结，非全链独立公制认证；0524旧小面阵异常不削弱一般空间标定，不改生产。

原有限定：42/49fieldaccepted Z1032.5–1909.6；92旧投影时间戳。photo总体改善2.53%但棋盘/点板子组恶化，不能叫全面提升。

当前空间标定解释：用户报告安装问题的旧小面阵支线；当前负结果用于具体硬件/成像/观察器/分块估计方案排障，不是空间标定的反例。

### 0526 — 20260526大面阵25mm

登记成员：20260526。

处理域：81×768×1024、3.2µm/25mm、nominal25mm；非0524同机。

- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20260526。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E26](experiments/20261009_historical_frontend_checks_e26.md)：20260526。实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20260526。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20260526。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20260526。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20260526。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。
- [E33](experiments/20261009_historical_field_asset_identity_e33.md)：20260526。四主链106帧9328角点逐文件配对与旧真实行ID一致；24真实MAT坐标自洽非物理精度。
- [E38](experiments/20261009_natural_texture_e38.md)：20260526。无专门字符板的五批247场景/142绑定棋盘；共享A/C与二维场五折、全221棋盘photo附件、1031整组互留及四方向迁移。固定K/T、SL相对评价、原角点不动；0526含点板/平台；权重候选并报不选测试最优。
- [E39](experiments/20261010_flatfield_lattice_e39.md)：20260526。五唯一White源143曝光留出/中心代理；1031复用1222 White但单独重放。五批389 RAW做12前端与折内A/C/二维field，214输入编码域/相位/采样顺序候选附件；142棋盘标K、130独立SL标T并留出。0319仅White/MLA，不填场景/K/T。White均匀度、几何重复性、跟踪覆盖及深度分报；没有时间噪声实测，不改生产。
- [E40](experiments/20261010_mla_refinement_e40.md)：20260526。五源White/合成冻结圆弧及受约束网格、全局频谱候选；五批389 RAW同核心9视角、实际编码观察器与相同复杂度折内A/C/二维field，另重标K/T。自身、全候选和与现役配对共同支持分报；0319仅White，不由代理定位RMS认证光学中心或生产改进。
- [E41](experiments/20261010_mla_components_e41.md)：20260526。五White源固定格元身份复用原NCC/circle、频谱初值/格距及多曝光质量聚合；六候选389 RAW、300训练折曲线/二维场、350 K/T/1820点包。组件增益相对匹配重标控制与现役分别报告，中心精度无统一提升；25个真实同目标Python问题求解速度比中位3.95倍，数值mask不变。0319仅White；不把White重复性、求解加速或条件参考Z当绝对精度，也不替换生产。
- [E42](experiments/20261010_mla_phase_e42.md)：20260526。五源已有White四窗交叉实验证实整数切窗足以复现中心跳变；连续NCC/circle改善跨曝光重复性，积分模型有合成收益但真实深度不统一。五冻结候选389 RAW、250训练参数、300 K/T/1560点包；0526两镜头同格身份与White响应分报，0524旧小面阵异常不混入同机重装。0319仅White；原生/输出方向及标称焦距来源明确。
- [E43](experiments/20261010_mla_holdouts_e43.md)：20260526。冻结E41 ideal实际编码core9、参考Z/K/T及训练资格；index5逐值回归，depth3/fov3只改训练帧组成。55split/3143点包/12572行；四批整段留出仍有field收益，距离外推绝对误差增加。测试板心半径不是完整区域外推；场景各折只作诊断，0524保留为具体硬件/观察器案例，不削弱空间标定一般作用。
- [E44](experiments/20261010_mla_local_joint_e44.md)：20260526。五源24619/24705 White格固定5x7局部模板，alpha0/.5/1真实389 RAW、150曲线/场参数和200 K/T/1040点包；55split训练侧归一White+二维几何离散选择及有限响应自由度诊断。White空间留出五源均改善，固定field态棋盘MAE变化<0.2mm、未有统一几何增益；实际全幅检测位移能量65–96%为视图共同分量，不能简单归为field吸收或认证物理中心。0319仅White；0524旧小面阵异常与0526大面阵分报，不削弱空间标定一般作用，不替换生产包。
- [E45](experiments/20261011_angular_field_e45.md)：20260526。冻结E41/E43编码core9与参考K/T/Z；160主index5/depth3加150整帧/角圈双重留出拟合、55冻结场模式诊断。50参数线性场保住多数194参数自由场深度收益，1031/1222/0526_2双向角圈有配对收益；0526压缩有代价，二次角域项改善二维但不统一改善Z。十字角域不辨识uxuy，原生/每角步、普通场景重复折及巨大正Z分报；无RAW重提/K/T重标/推理，不替换生产。
- [E46](experiments/20261011_texture_angular_e46.md)：20260526。两协议分别记账：原E38 MAT/LK五批389源帧，free/角域linear九分支225参数包与150次180迭代优化；固定J.05联合权重方案五批场景有配对收益、棋盘代价并报，非光度单独贡献；同权重J5收益小，640配对逐值复核。另E43编码角点20真正象限组16可执行、5512唯一测试点。整块无观测时bilinear节点欠约束，只作最小范数外推诊断；poly2全局先验四批有收益，0526深度/空间同时外推且尾误差增大。原K/T/Z冻结，非全链独立公制认证；0524旧小面阵异常不削弱一般空间标定，不改生产。

原有限定：16/16field、Z635.1–1513.2；空间仅6/12且深度联合18/60；photo21fit/7heldout只能覆盖该子集。

### 0526-2 — 20260526_2大面阵50mm

登记成员：20260526_2。

处理域：81×768×1024、3.2µm/50mm、nominal25mm；ownWhite/K/field。

- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20260526_2。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E26](experiments/20261009_historical_frontend_checks_e26.md)：20260526_2。实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20260526_2。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20260526_2。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20260526_2。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20260526_2。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。
- [E33](experiments/20261009_historical_field_asset_identity_e33.md)：20260526_2。四主链106帧9328角点逐文件配对与旧真实行ID一致；24真实MAT坐标自洽非物理精度。
- [E38](experiments/20261009_natural_texture_e38.md)：20260526_2。无专门字符板的五批247场景/142绑定棋盘；共享A/C与二维场五折、全221棋盘photo附件、1031整组互留及四方向迁移。固定K/T、SL相对评价、原角点不动；0526含点板/平台；权重候选并报不选测试最优。
- [E39](experiments/20261010_flatfield_lattice_e39.md)：20260526_2。五唯一White源143曝光留出/中心代理；1031复用1222 White但单独重放。五批389 RAW做12前端与折内A/C/二维field，214输入编码域/相位/采样顺序候选附件；142棋盘标K、130独立SL标T并留出。0319仅White/MLA，不填场景/K/T。White均匀度、几何重复性、跟踪覆盖及深度分报；没有时间噪声实测，不改生产。
- [E40](experiments/20261010_mla_refinement_e40.md)：20260526_2。五源White/合成冻结圆弧及受约束网格、全局频谱候选；五批389 RAW同核心9视角、实际编码观察器与相同复杂度折内A/C/二维field，另重标K/T。自身、全候选和与现役配对共同支持分报；0319仅White，不由代理定位RMS认证光学中心或生产改进。
- [E41](experiments/20261010_mla_components_e41.md)：20260526_2。五White源固定格元身份复用原NCC/circle、频谱初值/格距及多曝光质量聚合；六候选389 RAW、300训练折曲线/二维场、350 K/T/1820点包。组件增益相对匹配重标控制与现役分别报告，中心精度无统一提升；25个真实同目标Python问题求解速度比中位3.95倍，数值mask不变。0319仅White；不把White重复性、求解加速或条件参考Z当绝对精度，也不替换生产。
- [E42](experiments/20261010_mla_phase_e42.md)：20260526_2。五源已有White四窗交叉实验证实整数切窗足以复现中心跳变；连续NCC/circle改善跨曝光重复性，积分模型有合成收益但真实深度不统一。五冻结候选389 RAW、250训练参数、300 K/T/1560点包；0526两镜头同格身份与White响应分报，0524旧小面阵异常不混入同机重装。0319仅White；原生/输出方向及标称焦距来源明确。
- [E43](experiments/20261010_mla_holdouts_e43.md)：20260526_2。冻结E41 ideal实际编码core9、参考Z/K/T及训练资格；index5逐值回归，depth3/fov3只改训练帧组成。55split/3143点包/12572行；四批整段留出仍有field收益，距离外推绝对误差增加。测试板心半径不是完整区域外推；场景各折只作诊断，0524保留为具体硬件/观察器案例，不削弱空间标定一般作用。
- [E44](experiments/20261010_mla_local_joint_e44.md)：20260526_2。五源24619/24705 White格固定5x7局部模板，alpha0/.5/1真实389 RAW、150曲线/场参数和200 K/T/1040点包；55split训练侧归一White+二维几何离散选择及有限响应自由度诊断。White空间留出五源均改善，固定field态棋盘MAE变化<0.2mm、未有统一几何增益；实际全幅检测位移能量65–96%为视图共同分量，不能简单归为field吸收或认证物理中心。0319仅White；0524旧小面阵异常与0526大面阵分报，不削弱空间标定一般作用，不替换生产包。
- [E45](experiments/20261011_angular_field_e45.md)：20260526_2。冻结E41/E43编码core9与参考K/T/Z；160主index5/depth3加150整帧/角圈双重留出拟合、55冻结场模式诊断。50参数线性场保住多数194参数自由场深度收益，1031/1222/0526_2双向角圈有配对收益；0526压缩有代价，二次角域项改善二维但不统一改善Z。十字角域不辨识uxuy，原生/每角步、普通场景重复折及巨大正Z分报；无RAW重提/K/T重标/推理，不替换生产。
- [E46](experiments/20261011_texture_angular_e46.md)：20260526_2。两协议分别记账：原E38 MAT/LK五批389源帧，free/角域linear九分支225参数包与150次180迭代优化；固定J.05联合权重方案五批场景有配对收益、棋盘代价并报，非光度单独贡献；同权重J5收益小，640配对逐值复核。另E43编码角点20真正象限组16可执行、5512唯一测试点。整块无观测时bilinear节点欠约束，只作最小范数外推诊断；poly2全局先验四批有收益，0526深度/空间同时外推且尾误差增大。原K/T/Z冻结，非全链独立公制认证；0524旧小面阵异常不削弱一般空间标定，不改生产。

原有限定：32/32field，2792/2816正深度，Z698.4–1303.9；右上/低深度缺点；real00023坏RAW明确排除。

### 0604 — 20260604大面阵50mm

登记成员：20260604。

处理域：借0526_2White/MLA，独立14姿态K/T；无已定位独立coef/field。

- [E26](experiments/20261009_historical_frontend_checks_e26.md)：20260604。实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20260604, E_20260604__checker。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E31](experiments/20261009_lf_only_angular_checks_e31.md)：20260604。169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。

原有限定：焦点unknown；32vs14K姿态、1408vs176LF–SL对应，T差非调焦；多数PSF仅1–2px，形状拟合不可靠。

### mer3-7x7 — MER3 7×7新硬件线（P16Gen2，2026-10-10/12）

2026-10-12新增工作组（KI-04），覆盖矩阵由59行增至60行。登记成员：20261010、20261012（采集明细见[登记datasets.yaml](registry/datasets.yaml) DS-MER3-*）。

处理域：4504×4504 BayerRG8原生阵列；642×643格点；中心十字cross3×3/5×5；无SL。

- [M01](experiments/20261010_mer3_7x7_white_initial.md)–[M02](experiments/20261010_mer3_7x7_foam_exposure_dark.md)：白场格点初始化、9档泡沫白场与盖帽暗场。
- [M03](experiments/20261010_mer3_7x7_checkerboard_trial.md)/[M04](experiments/20261012_mer3_7x7_checkerboard_batch.md)：49视图试检测与20张棋盘批次。
- [M05](experiments/20261012_mer3_assembly_check_protocol.md)–[M07](experiments/20261012_mer3_pupil_mask_sweep.md)：装配检查、收光圈与卡片遮挡。
- [M08](experiments/20261012_mer3_centers_geometry_validation.md)/[M09](experiments/20261012_mer3_disparity_theory_comparison.md)：两种中心定义、中心十字距离规律与名义理论（10/12装配约10–17%）。

后续报告（采集2026-10-15、11-10、11-16，尚未进入登记）：

- [M10](experiments/20261015_mer3_stopped_checkerboards.md)/[M11](experiments/20261015_mer3_foam_and_batch2.md)：F2–F2.8新棋盘的逆距离规律与理论幅度；近F2.8两档泡沫微像、24张棋盘与三格点对照。
- [M12](experiments/20261015_mer3_angular_mixing.md)/[M13](experiments/20261015_mer3_mla_surface.md)：10/15旧装配各视角实际入瞳位置只有名义的14–22%；MLA白光干涉截图，圆丘之外焦度不足且未镀铬。
- [M14](experiments/20261110_mer3_centers_ideal_and_remap.md)/[M15](experiments/20261110_mer3_checkerboard_disparity.md)：11/10重装后的centers ideal与固定remap提取；中心±1基线2.48 mm/步（名义97%），±2未翻倍、±3塌缩。
- [M16](experiments/20261110_mer3_fnumber_and_gap.md)/[M17](experiments/20261116_mer3_aperture_series.md)：系统等效全开约F1.6（镜头本身未测）；MLA–CMOS间距比焦距短（宽度上界22–23 μm）。

原有限定：对焦在白场与棋盘之间改变；无SL参考；受限中心K无留出；空间标定未做（登记SF-11）。

### ubuntu-june — Ubuntu0620/0625/0701 Piper

登记成员：20260620_handeye_v1、20260625_handeye_v2、calib_checker_20260701_153457。

处理域：65MP RAW；LF PnP/handeye lineage；非SL T。

- [E35](experiments/20261009_deploy_remaining_sessions_e35.md)：20260620_handeye_v1, calib_checker_20260701_153457。另5个保存名册79帧的测试pose条件重投影；21session来源刷新；无独立公制真值。

原有限定：21/24/31raw；0625无独立session-local fit已定位；0710 branch-resolved不是新采集。session内无MPDAT不证明外部从无SL。

### ubuntu-0703 — Ubuntu 0703 25mm纠正支线

登记成员：camera_lf_calib_20260703_141650。

处理域：65MP RAW→prefield/cross5x5，25mm尺度纠正；model V6与geometry分别拟合。

- [E28](experiments/20261009_deploy_history_validation_e28.md)：camera_lf_calib_20260703_141650。五个历史有效名册418帧条件性整帧留出；无SL；20方向迁移分别固定field或field+A/C。

原有限定：155raw；K144/field143；fieldZ 655.7–1464.2mm。旧20mm成果失效；gray edge光度细化全量失败保留；model评价为PnP链。

### ubuntu-0704 — Ubuntu 0704 25mm纠正支线

登记成员：camera_lf_calib_20260704_1520。

处理域：65MP RAW→prefield/cross5x5，25mm尺度纠正；model V6与geometry分别拟合。

- [E28](experiments/20261009_deploy_history_validation_e28.md)：camera_lf_calib_20260704_1520。五个历史有效名册418帧条件性整帧留出；无SL；20方向迁移分别固定field或field+A/C。

原有限定：100raw；K95/field95；fieldZ 515.6–1483.7mm。旧20mm成果失效；gray edge光度细化全量失败保留；model评价为PnP链。

### ubuntu-0709 — Ubuntu0709 Piper20mm

登记成员：calib_checker_20260709_234312。

处理域：100raw、K95/field95；保存0704 cross-eval不是本板尺寸冲突。

- [E28](experiments/20261009_deploy_history_validation_e28.md)：calib_checker_20260709_234312。五个历史有效名册418帧条件性整帧留出；无SL；20方向迁移分别固定field或field+A/C。

原有限定：Z602.7–1345.9mm；跨会话柔性校正负例；不自动指认当前Flexiv机械臂25mm板。

### ubuntu-white — Ubuntu0704 White

登记成员：camera_lf_calib_20260704_2030。

处理域：30张7000×9344，775×1035 lattice，802058valid centers。

- [E26](experiments/20261009_historical_frontend_checks_e26.md)：camera_lf_calib_20260704_2030。E26保存均值White/中心网格代理，不是多曝光响应斜率或深度精度。

原有限定：White/MLA/badmask光学来源，非棋盘公制dataset；是否晋升为各session现役前端需来源字段。

### ubuntu-0811 — Ubuntu0811 refocus

登记成员：flexiv_handeye_20260811_173648。

处理域：81raw、K66、field68、modelcoef69；15mm机械臂LF板；refocus来源。

- [E28](experiments/20261009_deploy_history_validation_e28.md)：flexiv_handeye_20260811_173648。五个历史有效名册418帧条件性整帧留出；无SL；20方向迁移分别固定field或field+A/C。

原有限定：新光学拟合事件与后续手眼分开；15mm为名义板规格；没有已定位原生SL配对。

### ubuntu-handeye-only — Ubuntu0812及0824 holegrid仅外参事件

登记成员：flexiv_handeye_recalib_20260812_205600、daheng_holegrid_fix_20260824_205015、flexiv_handeye_sweep_src_20260824。

处理域：0812 11raw provided K/D；0824holegrid K/D未变；不是LF–SL T。

- [E35](experiments/20261009_deploy_remaining_sessions_e35.md)：flexiv_handeye_recalib_20260812_205600。另5个保存名册79帧的测试pose条件重投影；21session来源刷新；无独立公制真值。

原有限定：只改handeye不新增已调焦家族；source聚合容器不计额外原图；不能把handeye验证等同内参/field精度。

### ubuntu-0824 — Ubuntu0824晚replay/12图coef

登记成员：flexiv_handeye_replay_20260824_210626、flexiv_lf_checkerboard_corrected_20260824。

处理域：11raw replay重估K/D/T；12raw几何coef对照with/without0812field。

- [E35](experiments/20261009_deploy_remaining_sessions_e35.md)：flexiv_handeye_replay_20260824_210626, flexiv_lf_checkerboard_corrected_20260824。另5个保存名册79帧的测试pose条件重投影；21session来源刷新；无独立公制真值。

原有限定：K变化约0.2%非动焦证明；未定位新field fit，不能由目录名算一套新field。

### ubuntu-0825 — Ubuntu0825 XY/XYZ验证

登记成员：flexiv_xy_checkerboard_fov_yaw_20260825、flexiv_xyz_checkerboard_scan_20260825_163029。

处理域：14XY/yaw+62XYZraw，既有model+field验证链。

本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。

原有限定：14+62原图不全等同accepted；已见H/V非均匀尺度，不是SL独立准确度。

### p16-0806 — P16 0806/0807调焦105mm

登记成员：P16:20260806、P16:20260807。

处理域：旧PA0807no_flip场，V5coef+旧手动深度offset；111calib raw。

本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。

原有限定：与1222同body/lens但已调焦；40accuracy组不等于原生SL XYZ；旧ball分支未证LF配对。

### ubuntu-0916 — Ubuntu0916 105mm21帧

登记成员：checker_105mm_20260916_192035。

处理域：dedicated0916K/D0+field+geometrycoef+V6modelcoef；source别名photometric.mat不证明densephoto优化。

- [E28](experiments/20261009_deploy_history_validation_e28.md)：checker_105mm_20260916_192035。五个历史有效名册418帧条件性整帧留出；无SL；20方向迁移分别固定field或field+A/C。

原有限定：21fit/eval同批，17field；文件名与实际extract_prefield_float算法区分；default V5混V6coef来源未解决。

### p16-0924 — P16 0924双板采集

登记成员：P16:20260924_230215。

处理域：2LF+1SL顺序采集；0916K及候选LF–SL T，焦点连续用户确认。

- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：P16_20260924。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：一场景两板不是多采集姿态留出；安装相对关系unknown；旧临时2×2数值已撤回。

### legacy-paired-depth — 其他已有LF/depth共存旧批次

登记成员：20250514、20250515_1、20250515_2、20250802、20250813、20250814、20250901。

处理域：处理/配对尚未逐样本追溯，日期集合是证据工作组非同硬件断言。

- [E25](experiments/20261009_historical_corner_expansion_e25.md)：20250514, 20250515_1, 20250515_2, 20250802, 20250813, 20250901。新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。
- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20250514, 20250515_1, 20250515_2, 20250802, 20250813, 20250901。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20250514, 20250515_1, 20250515_2, 20250802, 20250813, 20250814, 20250901, E_20250802__checkboard_pose1, E_20250802__checkboard_pose2, E_20250802__checkboard_pose3, E_20250802__checkboard_pose6, E_20250802__checkboard_pose7, E_20250813__checkboard, E_20250901__board。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。
- [E30](experiments/20261009_history_model_batch_e30.md)：20250514, 20250515_1, 20250515_2, 20250802, 20250813, 20250901。V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。
- [E32](experiments/20261009_historical_forward_curve_check_e32.md)：20250514, 20250515_1, 20250515_2, 20250802, 20250813, 20250901。复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。

原有限定：有派生深度不等于有可独立验证的原生参考；未确认成员共享光学状态。

### tof-pairs — LF–ToF paired01/02

登记成员：LF_ToF_paired_data_01、LF_ToF_paired_data_02。

处理域：64页361×481 uint16容器；声明第29页配准depth double/mm、零无效；角域生成与K/T未知。。

- [E36](experiments/20261009_historical_tof_checks_e36.md)：LF_ToF_paired_data_01, LF_ToF_paired_data_02。41对保存注册depth和64页LF；README声明mm/page29，原生ToF XYZ/K/T未恢复；只做页间代理。

原有限定：ToF内参、深度单位、对齐与相对T未建立本轮独立证据；不能承接结构光精度。

### unclassified — 已盘点但身份/处理语义仍未分类

登记成员：see root_reconciliation.unclassified。

处理域：保留每个根目录及scope；不按年份/相近文件名合并。

本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。

原有限定：全量文件账不能代表全量结论；也不意味着这些批次从未做过标定。

### early-2d-0925 — 20240925二维棋盘，设备身份未绑定

登记成员：20240925。

处理域：单视角JPEG；E23单位网格K/D；同日期SL不视为已配对。

- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20240925。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：单视角JPEG；E23单位网格K/D；同日期SL不视为已配对

### early-2d-1120 — 20241120二维棋盘，设备身份未绑定

登记成员：20241120。

处理域：12帧×3重复页；E23单位网格K/D，非多角度LF。

- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20241120。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：12帧×3重复页；E23单位网格K/D，非多角度LF

### paired-0414-conflict — 20250414名义尺度冲突诊断

登记成员：20250414。

处理域：名义板尺与SL长度冲突；只作条件诊断。

- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20250414。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20250414。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：名义板尺与SL长度冲突；只作条件诊断

### paired-1223-unbound — 20251223配对参考链，硬件未绑定

登记成员：20251223。

处理域：已有中心棋盘/SL来源；角域与硬件身份不由日期继承。

- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20251223。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20251223, E_20251223__checkfix。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：已有中心棋盘/SL来源；角域与硬件身份不由日期继承

### paired-0318-unbound — 20260318配对参考链，硬件未绑定

登记成员：20260318。

处理域：独立保存中心观测和参考链；不并入0319。

- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20260318。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20260318。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：独立保存中心观测和参考链；不并入0319

### paired-0418-unbound — 20260418配对参考链，硬件未绑定

登记成员：20260418。

处理域：独立保存中心观测和参考链；不由图像尺寸指认相机。

- [E27](experiments/20261009_historical_intrinsic_models_e27.md)：20260418。26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。
- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：20260418。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：独立保存中心观测和参考链；不由图像尺寸指认相机

### sl-h0509 — H20250509原生SL子集，LF配对未证

登记成员：H:20250509:SL_sources。

处理域：E29命名原生SL来源；与0814关系保留推断，不自动合并采集身份。

- [E29](experiments/20261009_sl_native_residual_all_history_e29.md)：H_20250509__board, H_20250509__board2, H_20250509__calib, H_20250509__calib2, H_20250509__calib3, H_20250509__checkboard。59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。

原有限定：E29命名原生SL来源；与0814关系保留推断，不自动合并采集身份

### unbound-2d-d-20250312-checkboard-776x1037-images — D:20250312/checkboard二维工作组

登记成员：D:20250312/lf/checkboard@776x1037/images。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:20250312/lf/checkboard@776x1037/images。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-20250320-checkboard_extrin-776x1037-images — D:20250320/checkboard_extrin二维工作组

登记成员：D:20250320/lf/checkboard_extrin@776x1037/images。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:20250320/lf/checkboard_extrin@776x1037/images。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-20250320-checkboard_intrin-776x1037-images — D:20250320/checkboard_intrin二维工作组

登记成员：D:20250320/lf/checkboard_intrin@776x1037/images。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:20250320/lf/checkboard_intrin@776x1037/images。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-20250324-checkboard_extrin-776x1037-images — D:20250324/checkboard_extrin二维工作组

登记成员：D:20250324/lf/checkboard_extrin@776x1037/images。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:20250324/lf/checkboard_extrin@776x1037/images。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-20250417-checkboard-537x717-images — D:20250417/checkboard二维工作组

登记成员：D:20250417/lf/checkboard@537x717/images。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:20250417/lf/checkboard@537x717/images。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-h-20250417-checkboard-7000x9344-bmp — H:20250417/checkboard二维工作组

登记成员：H:20250417/lf/checkboard@7000x9344/bmp。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：H:20250417/lf/checkboard@7000x9344/bmp。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-e-20250610-checkboard-918x1368-avi — E:20250610/checkboard二维工作组

登记成员：E:20250610/checkboard@918x1368/avi。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：E:20250610/checkboard@918x1368/avi。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-e-20250611-checkboard-1836x2744-avi — E:20250611/checkboard二维工作组

登记成员：E:20250611/checkboard@1836x2744/avi。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：E:20250611/checkboard@1836x2744/avi。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-e-20250611-checkboard-1836x2744-tif — E:20250611/checkboard二维工作组

登记成员：E:20250611/checkboard@1836x2744/tif。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：E:20250611/checkboard@1836x2744/tif。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-20241209-checkboard-2328x3111-tif — D:20241209/checkboard二维工作组

登记成员：D:20241209/raw/lf/checkboard@2328x3111/tif。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:20241209/raw/lf/checkboard@2328x3111/tif。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-1018-Tor_20231018_19_23_25_1-379x499-tif — D:1018/Tor_20231018_19_23_25_1二维工作组

登记成员：D:1018/8x8/Tor_20231018_19_23_25_1@379x499/tif。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:1018/8x8/Tor_20231018_19_23_25_1@379x499/tif。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-1018-Tor_20231018_19_26_07_2-3032x3992-tif — D:1018/Tor_20231018_19_26_07_2二维工作组

登记成员：D:1018/8x8/Tor_20231018_19_26_07_2@3032x3992/tif。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:1018/8x8/Tor_20231018_19_26_07_2@3032x3992/tif。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-1018-Tor_20231018_19_26_07_2-379x499-tif — D:1018/Tor_20231018_19_26_07_2二维工作组

登记成员：D:1018/8x8/Tor_20231018_19_26_07_2@379x499/tif。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:1018/8x8/Tor_20231018_19_26_07_2@379x499/tif。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-1018-Tor_20231018_20_01_00_1-3032x3992-tif — D:1018/Tor_20231018_20_01_00_1二维工作组

登记成员：D:1018/8x8/Tor_20231018_20_01_00_1@3032x3992/tif。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:1018/8x8/Tor_20231018_20_01_00_1@3032x3992/tif。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

### unbound-2d-d-1018-Tor_20231018_20_01_00_1-379x499-tif — D:1018/Tor_20231018_20_01_00_1二维工作组

登记成员：D:1018/8x8/Tor_20231018_20_01_00_1@379x499/tif。

处理域：fixed resized image, zero-based OpenCV coordinates。

- [E34](experiments/20261009_unclassified_reconciliation_e34.md)：D:1018/8x8/Tor_20231018_20_01_00_1@379x499/tif。204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。

原有限定：E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。

## 根目录与未覆盖项

旧清单204根逐条保留，E34增加当前分类与代表证据；新增根单列，不偷偷改变原204分母。
类别计数：multi_page_image_domain_unmapped=31；2D_checkerboard_candidate=9；2D_image_domain_board_unconfirmed=15；small_image_domain_semantics_unbound=6；raw_or_video_image_domain_unbound=12；family_workgroup=91；linked_existing_work_group=9；raw_source_in_inventory_pairing_pending=4；point_cloud_image_candidate=6；empty_within_bounded_scan=3；support_or_unclassified_non_acquisition=16；camera_object_annotation_dataset=1；derived_export=1。

类别路由不等于硬件身份解决。未检测到棋盘、没有代表图、目录不可访问和语义未绑定分别保存。
[根目录补查报告](experiments/20261009_unclassified_reconciliation_e34.md)。

Ubuntu21个命名LF标定session已由E35逐项刷新；E28五名册418帧，E35另五名册79帧。E35六个field协议只对应44条源路径/89次协议帧出现，不重复计作独立场景。其他617个历史session索引未逐一重评分；P16本轮SSH连接未恢复，保留09/25—26快照与本地副本证据，不宣称远端新鲜状态。

仍未建立：独立板长/轴向位移、历史实际曝光、部分设备/对焦身份、混板MAT尾部边界、真实配对球面CD。这些缺口只限制对应结论；E17不执行、不阻塞本轮离线扩展。

## 本轮报告索引

| 实验 | 报告 / 范围 |
|---|---|
| E24 | [0319尾部与0524三观察器](experiments/20261009_observer_failure_followup_e24.md) |
| E25 | [20批角点、距离留出及曲线](experiments/20261009_historical_corner_expansion_e25.md) |
| E26 | [White/MLA/曝光与历史光度](experiments/20261009_historical_frontend_checks_e26.md) |
| E27 | [K/D模型及参考链](experiments/20261009_historical_intrinsic_models_e27.md) |
| E28 | [Ubuntu LF-only及迁移](experiments/20261009_deploy_history_validation_e28.md) |
| E29 | [原生SL全历史与取样修正](experiments/20261009_sl_native_residual_all_history_e29.md) |
| E30 | [V6历史双参考模型列](experiments/20261009_history_model_batch_e30.md) |
| E31 | [169/64页LF-only及PSF](experiments/20261009_lf_only_angular_checks_e31.md) |
| E32 | [正向D误差与逆解覆盖](experiments/20261009_historical_forward_curve_check_e32.md) |
| E33 | [field MAT身份及坐标单位](experiments/20261009_historical_field_asset_identity_e33.md) |
| E34 | [未分类根与新根补查](experiments/20261009_unclassified_reconciliation_e34.md) |
| E35 | [Ubuntu其余命名会话来源与可执行验证](experiments/20261009_deploy_remaining_sessions_e35.md) |
| E36 | [早期LF–ToF来源、覆盖与页间反例](experiments/20261009_historical_tof_checks_e36.md) |
| E37 | [原字符纹理板SL二维空间标定与角点对照](experiments/20261009_texture_sl_e37.md) |
| E38 | [普通棋盘/场景与角点联合及跨数据验证](experiments/20261009_natural_texture_e38.md) |
| E39 | [RAW平场×MLA格联合验证与K/T重标](experiments/20261010_flatfield_lattice_e39.md) |
| E40 | [MLA圆弧/受约束网格与全局频谱候选的真实RAW验证](experiments/20261010_mla_refinement_e40.md) |
| E41 | [现役MLA组件复用、六组合真实RAW与同目标求解加速](experiments/20261010_mla_components_e41.md) |
| E42 | [粗峰窗口反事实、连续/像素积分中心与硬件对应](experiments/20261010_mla_phase_e42.md) |
| E43 | [固定参考链的整段距离与视场半径留出](experiments/20261010_mla_holdouts_e43.md) |
| E44 | [White局部中心与二维角域几何联合检验](experiments/20261010_mla_local_joint_e44.md) |
| E45 | [角域耦合二维场与未拟合角步预测](experiments/20261011_angular_field_e45.md) |
| E46 | [角域耦合纹理联合与真正二维象限留出](experiments/20261011_texture_angular_e46.md) |

E01—E23的日期报告、历史数值、反例和撤回记录继续由[大本营](README.md)、[结论表](conclusions.md)及JSON的historical_evidence/current_experiment_evidence定位。旧报告中的当时计划不覆盖当前执行状态。
