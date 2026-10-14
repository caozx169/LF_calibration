# 光场前端证据图：MLA、白场、坏点、中心视角与内参

审计日期：2026-09-25。覆盖 `D:\BBNC\LF_calibration_v2` 及旧项目 `D:\BBNC\LF_calibration`；补查配置实际指向的七批小型标定资产。只读审阅、MAT/NPY 小数组重核、TIFF 头部读取；没有采集、重新检测角点、运行标定或网络。只创建本报告及对应 JSON。

## 先看当前可确认的结论

- 现有前端包含多轮原型、负结果和正式实现；不能把 archive 只当无用旧脚本，也不能把有脚本当已证明。
- 必须区分物理几何中心、照明质心、局部光斑拟合中心、理想格点和中心子视图。现役 circle 是光斑边缘代理，没有独立光轴真值。
- 棋盘自身内参误差、SL→LF 重投影、光度一致性、MLA 格残差互不等价。当前 MAT 重算证实保存的带畸变诊断与实际 pinhole 投影数值不同。
- 20260319 尚有真实 schema 冲突：3672×5496 raw、407×609 lattice、配置 crop768×1024，full mask仍是sensor域；不能按现役已迁移数据叙述。
- 1222 的20/25mm A/B 已做过，本轮复核小MAT：板位姿缩放1.25，但SL外参不同比缩放；纯PnP度量深度与SL辅助路线必须分别讨论。

## 证据等级

| 等级 | 含义 |
|---|---|
| 当前重核 | Source/code/metadata or small-array computation verified this run; does not imply new field experiment. |
| 历史产物 | Existing saved result read; not re-running its experiment. |
| 仅代码 | Implementation verified; usable result not found in searched scope. |
| 未找到 | Scoped evidence gap, not proof never done. |

## 当前小型资产核对

所有 reprojection 只用原有拟合对应点，单位 pixel；不是 holdout 误差。表内“重算”使用原 MAT 的坐标约定，不验证 Python renderer 的像素中心约定。

| 数据集 | raw/ideal grid | 输出配置 H×W | 翻转 H/W | fx/fy | SL对应点 | 保存RMS / pinhole重算RMS |
|---|---|---|---|---|---:|---:|
| 20251031 | 7000×9344 / 776×1036 | 768×1024 | true/false | 4080.2572/4079.9939 | 2112 | 0.3712 / 0.3712 |
| 20251222 | 7000×9344 / 776×1036 | 768×1024 | true/true | 4080.2572/4079.9939 | 3608 | 1.4536 / 1.4334 |
| 20260319 | 3672×5496 / 407×609 | 768×1024 | true/true | 无中心MAT | — | — |
| 20260524 | 3672×5496 / 408×609 | 400×608 | false/false | 2416.9070/2418.9079 | 2376 | 0.3117 / 0.3291 |
| 20260526 | 7000×9344 / 775×1035 | 768×1024 | true/true | 897.8689/898.0651 | 704 | 0.4689 / 0.4792 |
| 20260526_2 | 7000×9344 / 775×1035 | 768×1024 | true/true | 1915.8267/1916.2909 | 1408 | 0.2957 / 0.3263 |
| 20260604 | 7000×9344 / 775×1035 | 768×1024 | true/true | 1919.3169/1919.4759 | 176 | 0.5362 / 0.4799 |

1031实际root为 `D:\BBNC\Dataset\20251031\noscan3`；0604 raw资产复用0526_2。全部当前存在的center stage均all81、MATLAB中心页41。当前MATLAB度量板标称：1031/0319/0524为20mm，1222/0526/0526_2/0604为25mm；这是配置声明，不能替代板实体核验。

## 逐条证据

### FE-01｜这里的四种中心是不是同一个量？

**当前重核 · 概念/规范核查**。数据/子集：legacy根、v2生产与archive研究。

方法：按legacy/v2源代码逐层追踪，不从文件名推断物理意义。

结果：geometric MLA center指硬件几何/光轴中心，目前没有独立计量证据；illumination centroid指强度加权中心，随照明/渐晕/CRA变化；local fitted center是circle边缘或paraboloid峰值的算法代理；ideal lattice是local中心的全局正则格点；central subview是每个格点du=dv=0组成的整幅图，不是sensor中心的一个像素。

边界：circle拟合使用白场亮度边缘，不等于独立测到了物理光轴。

矛盾/分歧：旧脚本注释直接把拟合结果叫微透镜光学中心；其算法包含质心fallback，物理解释比代码证据更强。

可复用验证：将各中心定义写在统一图例；用同一原图比较中心法与最终角点/EPI/深度误差，不用拟合残差自证几何真值。

来源：

- [D:/BBNC/LF_calibration/mla_calibration.py:10](D:/BBNC/LF_calibration/mla_calibration.py:10)
- [D:/BBNC/LF_calibration/mla_calibration.py:235](D:/BBNC/LF_calibration/mla_calibration.py:235)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:42](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:42)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:347](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:347)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:78](D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:78)

### FE-02｜legacy前端有哪些已实现路线？

**当前重核 · 历史实现/资产仍存在**。数据/子集：D:/BBNC/LF_calibration；raw7000x9344、grid776x1036。

方法：读旧根两份MLA脚本和现存NPY。

结果：legacy mla_calibration.py是中心35%黄金样本→全局格→局部残缺圆微调；mla_calibration_raw.py用中心行/列模板峰构造粗格后11x11 circle逐点拟合。旧根mla_centers.npy与local逐元素相同；old ideal与当前1222 ideal距离median .197460、P95 .257372、max .282809 raw px。

边界：数组差只能说明版本不同，不证明哪版更准；旧根不是git仓库。

矛盾/分歧：raw脚本doc说全图逐行/逐列，实际检测入口只用中心行/中心列；不能照doc理解为全图独立定位。

可复用验证：迁移时保留legacy用途与数据根；不要把同名NPY视为等价文件。

来源：

- [D:/BBNC/LF_calibration/mla_calibration.py:3](D:/BBNC/LF_calibration/mla_calibration.py:3)
- [D:/BBNC/LF_calibration/mla_calibration.py:176](D:/BBNC/LF_calibration/mla_calibration.py:176)
- [D:/BBNC/LF_calibration/mla_calibration_raw.py:124](D:/BBNC/LF_calibration/mla_calibration_raw.py:124)
- [D:/BBNC/LF_calibration/mla_calibration_raw.py:158](D:/BBNC/LF_calibration/mla_calibration_raw.py:158)
- [D:/BBNC/LF_calibration/mla_centers.npy [NPY full-array equality]](D:/BBNC/LF_calibration/mla_centers.npy)
- [D:/BBNC/LF_calibration/mla_centers_ideal.npy [NPY difference]](D:/BBNC/LF_calibration/mla_centers_ideal.npy)

### FE-03｜当前生产MLA如何拟合？

**当前重核 · 现役**。数据/子集：7份规范化配置；圈11，affine。

方法：核对默认配置与算法。

结果：slope_map上模板相关/NMS粗定位；circle用3x3 sigma.8高斯、Sobel幅值>max*.2取边、梯度加权代数circle；成功点排格，失败点NaN；最后全局OLS affine lattice。默认成功率>=.90、grid occupancy>=.85。

边界：几何中心精度没有在这一步直接测量；affine grid去除局部抖动也可能隐藏真实非仿射结构。

矛盾/分歧：archive有robust/poly lattice代码，现役fit_global_lattice是np.linalg.lstsq；不可把robust研究结果归到当前生产。

可复用验证：基于现存局部中心比较affine/robust/poly在独立角点残差上的表现。

来源：

- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:42](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:42)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:89](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:89)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:347](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:347)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:523](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:523)
- [D:/BBNC/LF_calibration_v2/configs/contracts.py:213](D:/BBNC/LF_calibration_v2/configs/contracts.py:213)

### FE-04｜circle与paraboloid以及rect/robust/poly是否做过？

**仅代码 · 候选/归档**。数据/子集：主要1222 slope；部分1203 slope。

方法：读候选源代码并查小结果表。

结果：circle7/11对比、paraboloid7矢量化与对比、robust lattice、poly ideal模型都已实现。当前生产保留circle/paraboloid选项与rect/affine格；所查archive中没找到证明paraboloid/robust/poly最终胜出的可审计数字summary。

边界：paraboloid用峰值模型，circle用边缘模型；改变估计量并非单纯更高精度。

矛盾/分歧：archive不保留大图/NPY，缺结果不等于从未运行；不能说已有实现即已有推荐结论。

可复用验证：找历史日志/产物后比较同一白场；若只剩代码，复用时先核对imports与输入版本。

来源：

- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/test_circle_vs_paraboloid.py:60](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/test_circle_vs_paraboloid.py:60)
- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/compare_circle11_paraboloid7_refine.py:24](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/compare_circle11_paraboloid7_refine.py:24)
- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_ideal_model_compare.py:34](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_ideal_model_compare.py:34)
- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/test_robust_lattice.py:1](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/test_robust_lattice.py:1)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:498](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/mla_calibration.py:498)

### FE-05｜local和ideal的差有多大？

**历史产物 · 完成诊断/已归档**。数据/子集：1222；每个128x128 raw crop可见256个MLA。

方法：读取五区域历史crop统计。

结果：local−ideal距离median：左上.261、右上.115、中心.124、左下.211、右下.284 raw px；P95分别.310/.268/.178/.504/.337。circle半径中位中心4.444、边缘约4.04–4.20px。

边界：此为拟合点相对全局格的偏差，不是ground-truth中心误差。

矛盾/分歧：不能把中心区域半径/偏差推广整个视场；局部大的偏差可能有光斑形状贡献。

可复用验证：联查same-ROI角点偏差、白场斜率和角域边缘质量。

来源：

- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/mla_centers_20251222__mla_centers_local_ideal_crops_summary.txt:7](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/mla_centers_20251222__mla_centers_local_ideal_crops_summary.txt:7)

### FE-06｜白场还是中心导致边缘条纹？

**历史产物 · 完成诊断/已归档**。数据/子集：1203 20个有效exposure TIFF；1222 25个，50/60 TIFF损坏跳过。

方法：读1203/1222 slope×centers 2×2交叉remap历史证据。

结果：理想中心1222−1203距离median约.203 raw px、P95 .304、max .352；拟合平面后残余约.001px。换slope比换center更改变条纹，换center不能消除。

边界：同历史raw和重映射约定下的观察；不是对所有硬件版本的因果证据。

矛盾/分歧：历史报告偏好更干净1222；当前正式1222中心已与该历史report坐标不同，不能把历史诊断当当前array的逐元素说明。

可复用验证：保留slope和centers两个独立变量，统一scale看新旧资产。

来源：

- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__summary.md:10](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__summary.md:10)
- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__summary.md:23](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__summary.md:23)
- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md:61](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md:61)

### FE-07｜直接用local centers是否更好？

**历史产物 · 负结果/未采用**。数据/子集：1222角域极边view4/36/44/76。

方法：对比同1222 slope在local/ideal采样的stripe指标。

结果：local/ideal stripe RMS比：top3.56、left2.57、right2.82、bottom3.18；该实验中local反而放大条纹，ideal具有正则作用。

边界：只测白场条纹，不代表ideal一定获得更准的三维深度。

矛盾/分歧：局部拟合更贴合观测≠重映射/深度更好；过于自由的模型也可能吸收照明结构。

可复用验证：未来如试local或poly，必须同时量化角点几何、白场均匀度和heldout深度。

来源：

- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md:85](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md:85)

### FE-08｜坏点修补后需要重做MLA中心吗？

**历史产物 · 完成诊断/已归档**。数据/子集：历史1222资产，local803745个有效点。

方法：读取427 raw坏点mask修补前后中心重拟合报告。

结果：local距离max1.02135px，>0.05px91点，>0.1px19点；ideal距离mean3.52e-6、max.00109183px，没有>0.05px。此批稀疏坏点对理想格影响极小。

边界：只对历史427点mask有效。

矛盾/分歧：当前正式summary sensor_bad_count505，非相同版本；不能声称今天全部坏点修补已经验证对中心无影响。

可复用验证：若mask大改，针对当前差异点局部分析，而非无条件重标或跳过。

来源：

- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:6](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:6)
- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:18](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:18)
- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:32](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:32)

### FE-09｜白场slope的来源和参数是什么？

**当前重核 · 现役；legacy实现前身**。数据/子集：旧1203 exposure1..20；当前以各config sum_dir为准。

方法：读legacy debug_white与v2 ext_slope。

结果：每pixel在强度>10至首次>=250之前，至少3个exposure线性拟合I=slope*t+bias；保存slope/bias/R²。v2从数字文件名解析exposure、过滤读头失败TIFF；不是把不等曝光白图直接平均。

边界：文件名单位必须一致；当前readability预检只看header，不能保证全数据页可读取。

矛盾/分歧：legacy依赖dir序与手写exposure对齐；v2按numeric stem排序，二者不应混用曝光向量。

可复用验证：使用现成source list核查曝光单位与每pixel有效曝光段；不必重新拟合先查元数据。

来源：

- [D:/BBNC/LF_calibration/debug_white.m:5](D:/BBNC/LF_calibration/debug_white.m:5)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_slope.py:18](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_slope.py:18)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_slope.py:72](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_slope.py:72)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_slope.py:144](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_slope.py:144)

### FE-10｜白场应用域和运行scale是什么？

**当前重核 · 现役**。数据/子集：现役各日期配置；1031/1222/0526系列output_scale320，0524/0319默认350。

方法：核对v2 NoScanPreprocessorV2。

结果：先分别把raw与slope沿相同maps remap，再raw_views/white_views；white scale为99.95百分位，selected white-view用max(normalized slope,0.8*center_slope)限制极大增益；输出除scale后clip再uint8。当前bias_map未用于输入减bias。

边界：floor会留下部分真实角域亮度差；选外圈views不一定启用white correction；不能等同完整辐射标定。

矛盾/分歧：旧preprocess先在raw域除white再插值，与现役先分别插值再相除数学不等价；旧scale诊断不可直接宣称对应当前输出。

可复用验证：固定raw对两种顺序、bias处理及floor做受控比较前，先统计实际参数。

来源：

- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:58](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:58)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:317](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:317)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:376](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:376)
- [D:/BBNC/LF_calibration_v2/configs/contracts.py:276](D:/BBNC/LF_calibration_v2/configs/contracts.py:276)

### FE-11｜历史white scale优化改善了什么？

**历史产物 · 完成诊断/已归档**。数据/子集：1222 real1/00002；1031 real/00005、00009（旧raw根）。

方法：读取white_scale_diagnostics.txt。

结果：跨view mean CV：1222 .0258626→.0086094；1031/00005 .0294561→.0057240、00009 .0278431→.0042663。1031/00009实际sample >scale300占6.552%，>350占.1288%，>400占.00621%。

边界：仅三帧光度一致性，不是几何/深度精度。

矛盾/分歧：同报告另列全部饱和raw ceiling模拟的>scale比例（例如300约53%），那不是实际sample clipping率。

可复用验证：统一输出scale后比较未裁剪float数据、量化clipping和暗部噪声。

来源：

- [D:/BBNC/LF_calibration_v2/archive/white_balance/white_scale_basis_20251222__white_scale_diagnostics.txt:59](D:/BBNC/LF_calibration_v2/archive/white_balance/white_scale_basis_20251222__white_scale_diagnostics.txt:59)
- [D:/BBNC/LF_calibration_v2/archive/white_balance/white_scale_basis_20251031__white_scale_diagnostics.txt:59](D:/BBNC/LF_calibration_v2/archive/white_balance/white_scale_basis_20251031__white_scale_diagnostics.txt:59)
- [D:/BBNC/LF_calibration_v2/archive/white_balance/white_scale_basis_20251031__white_scale_diagnostics.txt:73](D:/BBNC/LF_calibration_v2/archive/white_balance/white_scale_basis_20251031__white_scale_diagnostics.txt:73)

### FE-12｜坏点诊断overlay能否代表子视图亮度？

**历史产物 · 已识别可视化陷阱**。数据/子集：1222 view_bad_mask_overlay，1203 slope/cen对应历史产物。

方法：历史存图重建/说明核对。

结果：overlay为各view各自1–99百分位normalize的RGB uint8加红mask；历史报告说能逐pixel重建。各view独立normalize会掩盖相对亮度与渐晕。

边界：本轮未重建大图，报告结论为历史证据。

矛盾/分歧：看overlay觉得边缘均匀不等于raw slope均匀。

可复用验证：所有brightness比较用统一scale，mask overlay只判位置。

来源：

- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md:27](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/slope_centers_1203_1222_cross_remap__stripe_diagnostics__stripe_findings.md:27)

### FE-13｜坏点现役检测包含哪些机制？

**当前重核 · 现役（来源于debug-tuned方案）**。数据/子集：所有调用v2 raw-calib的资产；配置51x51 context、25x25 output、9x9 local patch。

方法：读patch-stack算法与生产调用。

结果：模板super-Gaussian与Huber IRLS拟合，按core/edge的abs residual和robust-z筛partial defect；whole-MLA peak异常；全局31x31 median残差+邻接的thin-scratch分支。现役参数abs3、z4、thin z4.6/res1.4、corr<.992。

边界：阈值是实现配置，没有本次独立precision/recall标注验证。

矛盾/分歧：注释中的20x speedup没有同口径benchmark产物，本审计不采用速度claim。

可复用验证：复用archive ROI annotations和threshold sweep，再评估保留/误杀，避免只用坏点count优化。

来源：

- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:15](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:15)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:129](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:129)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:208](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:208)
- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:334](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/bad_pixel_patch_stack.py:334)

### FE-14｜sensor_bad与full_img_mask是否一张mask？

**当前重核 · 现役；覆盖范围需另验证**。数据/子集：当前1222 raw资产；raw7000x9344 vs local6984x9324。

方法：追踪生产ext_bad_pixels和preprocess输入。

结果：sensor_bad_mask是raw坐标的invalid/hot/dead/unstable并集；full_img_mask是MLA local mosaic，独立由slope patch detector输出。当前1222保存summary为sensor505、full68145（.104647%）；两个域/数量不可直接比较。生产没有将sensor_bad_mask转换后显式并入full_img_mask。

边界：这不证明505 raw defect一定漏掉；patch detector可能检测到同一损坏。

矛盾/分歧：函数总述称CMOS和MLA缺陷，但实际预处理只吃full local mask；不能以sensor总数说明运行时处理了这些点。

可复用验证：只读把已知raw sensor缺陷映射到local mask支持域核对覆盖，无需重标即可定量。

来源：

- [D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_bad_pixels.py:154](D:/BBNC/LF_calibration_v2/algorithms/raw_calib/ext_bad_pixels.py:154)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:118](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:118)
- [D:/BBNC/Dataset/20251222/raw_calib_assets/bad_pixel_mask_summary.txt:9](D:/BBNC/Dataset/20251222/raw_calib_assets/bad_pixel_mask_summary.txt:9)

### FE-15｜坏点研究是否有失败/废弃路线和人工检查？

**历史产物 · ROI审阅完成；多候选归档**。数据/子集：1222十ROI：dense/moderate/edge/sparse，另15/24ROI迭代脚本。

方法：查archive ROI review、precision sweep、glue-spatter多版。

结果：10ROI报告保留，dense roi1 mask1998/82944=2.409%，sparse roi10=1/.0012%；有ROI阈值sweep、line-support、whole-MLA、glue-spatter、lossless stitch、production-vs-debug核查实现。本次未找到完整GT标注或precision/recall终值。

边界：count是检测规模，不是准确率；密集区域没有真值就不能判过检/漏检。

矛盾/分歧：名称precision sweep不等于已测precision；输出主要候选count/支持特征。

可复用验证：优先恢复10ROI overlays和明确TP/FP判读，沿用同ROI评候选。

来源：

- [D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/bad_pixel_roi_review__20251222__review_index.md:7](D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/bad_pixel_roi_review__20251222__review_index.md:7)
- [D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/badpixel_precision_sweep.py:85](D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/badpixel_precision_sweep.py:85)
- [D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/verify_production_bad_pixels.py:17](D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/verify_production_bad_pixels.py:17)

### FE-16｜CRA/照明变形能否解释条纹？

**历史产物 · 仿真机制验证/归档**。数据/子集：synthetic256x320 MLA、9px patch；radius3.65，edge1.5。

方法：检查合成raw mosaic→同采样器的CRA模拟。

结果：模拟scale0.84–1.16、field shift±.65px；中心view恒1，极边view明显亮度空间变化；summary与脚本均保存。说明该机制足以产生类似效应。

边界：模拟参数不是对实机拟合出的CRA值。

矛盾/分歧：历史解释同时列CRA、渐晕、pupil形状、采样phase和illumination；没有唯一归因证据，不应把模拟称为确认物理成因。

可复用验证：保持raw→同remap的验证方法，用实测场/角分布约束模型。

来源：

- [D:/BBNC/LF_calibration_v2/archive/cra_simulation/pupil_cra_sim_raw__summary.md:11](D:/BBNC/LF_calibration_v2/archive/cra_simulation/pupil_cra_sim_raw__summary.md:11)
- [D:/BBNC/LF_calibration_v2/archive/cra_simulation/pupil_cra_sim_raw__simulate_cra_raw_mosaic.py:125](D:/BBNC/LF_calibration_v2/archive/cra_simulation/pupil_cra_sim_raw__simulate_cra_raw_mosaic.py:125)

### FE-17｜图像/角域翻转和坐标顺序是否一致？

**当前重核 · 现役规范**。数据/子集：所有N=9现役配置，尤其1031 h=true w=false与1222 h/w=true。

方法：核对sampling maps、badmask取页、config与现存NPY。

结果：centers数组是(rows,cols,2)且component(y,x)；lattice基向量输出(x,y)。du/dv沿单位lattice方向，非固定sensor X/Y。flip同时翻空间H/W和相应angular sign；badmask也按同样规则转角域和空间。

边界：当前测试源验证合成maps关系，本轮未跑test；不同preprocess版的flip顺序必须单独核对。

矛盾/分歧：0526/0526_2 slope-summary的centers_x_range/y_range标签倒置，但真实NPY/采样代码一致为(y,x)，不据此误判采样错。

可复用验证：直接以真实maps和中心raw坐标确认手性；迁移field需同时镜像block/view/dx。

来源：

- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:16](D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:16)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:82](D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:82)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:118](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:118)
- [D:/BBNC/LF_calibration_v2/tests/test_view_sampling.py:17](D:/BBNC/LF_calibration_v2/tests/test_view_sampling.py:17)

### FE-18｜中心view是40还是41，能否默认取中间页？

**当前重核 · 现役规范；部分辅助入口脆弱**。数据/子集：所有已存在center-stage MAT均all81。

方法：读全view ID到stack页映射和当前stage MAT。

结果：物理中心N9=(v,u)=(4,4)，flatten零基ID40；全81 TIFF MATLAB页41，Python页40。生产center pipeline找viewidxs.index(40)+1，当前6份stage都41；选25/37视图应查映射，不是仍页41。

边界：对对称排序subset中间页恰为中心；非对称/任意顺序不保证。

矛盾/分歧：preprocess缺中心时warn后fallback中间页；质量评估用median(viewidxs)而非Nnum中心，非对称选集可能错误。

可复用验证：审计每批stack的viewidx→page map，缺中心应说明用途；不要跨栈按固定页号取中心。

来源：

- [D:/BBNC/LF_calibration_v2/pipelines/run_center_calib.py:205](D:/BBNC/LF_calibration_v2/pipelines/run_center_calib.py:205)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:34](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:34)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:70](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:70)
- [D:/BBNC/LF_calibration_v2/pipelines/evaluate_fieldoffset_quality.py:175](D:/BBNC/LF_calibration_v2/pipelines/evaluate_fieldoffset_quality.py:175)

### FE-19｜像素坐标0/1基是否也已处理？

**当前重核 · 待验证坐标口径**。数据/子集：MATLAB生成iniCamPose，Python/OpenCV/pyrender消费者。

方法：检查MATLAB角点/内参与Python projection入口。

结果：源代码明确处理view索引1→0，但未见K主点、camCoord在MATLAB→Python像素坐标入口的显式减1/约定字段；Python直接用K作投影。当前重算与保存残差比较是在原MAT camCoord同坐标内，不可用该一致性排除半/一pixel渲染偏移。

边界：本次未调用MATLAB标定API或重渲染，尚未证明实际存在1px偏移；不能直接修减1。

矛盾/分歧：view-page基与pixel坐标基是两回事，不能以view转换正确推断pixel转换正确。

可复用验证：使用已有3D↔2D点和极小合成平面分别验证MATLAB投影/OpenCV/pyrender像素中心，不需采集。

来源：

- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:138](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:138)
- [D:/BBNC/LF_calibration_v2/pipelines/run_center_calib.py:116](D:/BBNC/LF_calibration_v2/pipelines/run_center_calib.py:116)
- [D:/BBNC/LF_calibration_v2/algorithms/depth_projection/project_depth.py:74](D:/BBNC/LF_calibration_v2/algorithms/depth_projection/project_depth.py:74)
- [D:/BBNC/LF_calibration_v2/configs/contracts.py:539](D:/BBNC/LF_calibration_v2/configs/contracts.py:539)

### FE-20｜中心标定与实际投影的畸变口径是否一致？

**当前重核 · 现役存在真实评估口径差**。数据/子集：1031 noscan3、1222、0524、0526、0526_2、0604。

方法：读MATLAB流程并从当前MAT的K/T/pcCoord重新算无畸变reprojection。

结果：MATLAB估计2 radial、无tangential；pose却使用cleanIntrinsics；保存reproj_error使用camParams且ApplyDistortion=true；实际depth renderer只用K。重核1222 savedRMS1.453644 vs pinhole1.433441px，0526 .468924 vs .479166px，逐点max差1.186558px；1031两者完全相同。详见current_assets。

边界：数字为同批拟合对应点的复投影，不是holdout精度；差值不自动全部是径向畸变，也包括保存计算路径。

矛盾/分歧：小RMS的指标与runtime投影未必同模型；SciPy读取MATLAB object不能完整恢复camParams，不能伪造radial系数。

可复用验证：复用diagnostics/compare_center_distortion_models.m，但先修其旧png枚举路径/输入域；明确带畸变或统一去畸变后重核。

来源：

- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:51](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:51)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:147](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:147)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:157](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:157)
- [D:/BBNC/LF_calibration_v2/algorithms/depth_projection/project_depth.py:74](D:/BBNC/LF_calibration_v2/algorithms/depth_projection/project_depth.py:74)

### FE-21｜重投影很小能否担保毫米深度？

**当前重核 · 指标定义核查**。数据/子集：1222 square20/25 A/B，当前3608个SL对应点。

方法：分开棋盘自身内参拟合与SL到LF位姿拟合的历史指标和当前重算。

结果：棋盘camParams MeanReprojectionError约.12057px；同一资产SL↔LF纯pinhole RMS1.43344px。两种误差对象不同，不能用前者代替SL对齐精度，更不能当深度MAE。

边界：同源拟合残差仍非独立验证。

矛盾/分歧：不得把Ubuntu .095px与本地SL外参1.43px直接同表比较而不标任务。

可复用验证：分别报告intrinsic checkerboard reprojection、SL registration reprojection、留出3D距离。

来源：

- [D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/camparams_compare.txt:12](D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/camparams_compare.txt:12)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:157](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:157)
- [D:/BBNC/Dataset/20251222/center_calib_assets/iniCamPose.mat [K/T/pcCoord/camCoord]](D:/BBNC/Dataset/20251222/center_calib_assets/iniCamPose.mat)

### FE-22｜20/25mm格距对两条路线的尺度影响相同吗？

**当前重核 · 已完成A/B，纠正口径**。数据/子集：1222 square20与square25，44板姿态、每板88corner；SL对应3608。

方法：重读历史MATLAB board-pose输出并重新比较两份A/B MAT K/T。

结果：worldPoints比1.25；board Translation norm比1.2499978；K maxdiff.00790087px，SL外参T maxdiff.00452000（平移mm）。说明SL路线度量尺度来自SL XYZ；纯PnP板深度直接跟square比例。

边界：不意味着板尺寸可随意填：板位姿/纯PnP深度/制造精度与翘曲仍受影响。

矛盾/分歧：先前将square设置一概解释成改变所有标定尺度是错误的；要按谁提供metric XYZ区分。

可复用验证：对当前板标称实测格距分别记录；对SL和PnP depth分别验证scale。

来源：

- [D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/camparams_compare.txt:1](D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/camparams_compare.txt:1)
- [D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/compare_square20_square25_summary.md:63](D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/compare_square20_square25_summary.md:63)
- [D:/BBNC/LF_calibration_v2/tmp/center_calib_ab_20251222/square20/iniCamPose.mat [K/T]](D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/square20/iniCamPose.mat)
- [D:/BBNC/LF_calibration_v2/tmp/center_calib_ab_20251222/square25/iniCamPose.mat [K/T]](D:/BBNC/LF_calibration_v2/scratch/center_calib_ab_20251222/square25/iniCamPose.mat)

### FE-23｜1031借1222内参与field迁移目前是什么状态？

**当前重核 · 已应用资产/现役入口已替代旧脚本**。数据/子集：1031 actual root D:/BBNC/Dataset/20251031/noscan3；1222。

方法：核对当前config、MAT K值和NPY，不只读旧说明。

结果：当前两份K逐元素同值fx4080.2571555；ideal centers也逐元素相同；1031 pinhole reprojRMS .371222px，与保存误差完全一致。config已intrinsic_source=dataset_20251222，但当前1031 MAT无intrinsic_source字段，旧迁移/生成来源记录不完整。

边界：只能确认当前数值关系，不能由相同K反推出物理硬件完全未变。

矛盾/分歧：mirror_analysis历史fx表写4088.6，不是当前4080.257；当前MAT缺现役脚本会写的provenance，提示版本时点差。

可复用验证：保留历史改进结论但按当前MAT值建总账，后续用heldout点检验借K。

来源：

- [D:/BBNC/LF_calibration_v2/configs/dataset_20251031.py:4](D:/BBNC/LF_calibration_v2/configs/dataset_20251031.py:4)
- [D:/BBNC/LF_calibration_v2/configs/dataset_20251031.py:48](D:/BBNC/LF_calibration_v2/configs/dataset_20251031.py:48)
- [D:/BBNC/LF_calibration_v2/scripts/tools/recalib_1031_with_1222_intrinsics.py:3](D:/BBNC/LF_calibration_v2/scripts/tools/recalib_1031_with_1222_intrinsics.py:3)
- [D:/BBNC/LF_calibration_v2/scripts/tools/transfer_field_calib_1222_to_1031.py:1](D:/BBNC/LF_calibration_v2/scripts/tools/transfer_field_calib_1222_to_1031.py:1)
- [D:/BBNC/Dataset/20251031/noscan3/center_calib_assets/iniCamPose.mat [K/reproj_error]](D:/BBNC/Dataset/20251031/noscan3/center_calib_assets/iniCamPose.mat)

### FE-24｜20260319能否按现役768×1024线继续处理？

**当前重核 · 历史资产/未完成迁移**。数据/子集：20260319。

方法：只读TIFF headers、NPY尺寸、config。

结果：raw slope3672×5496；ideal407×609；config crop768×1024、50mm/2.4µm。切片不会放大，实际最多407×609；旧full_img_mask3672×5496是sensor域，不等于当前local期望3663×5481；mask功能当前关闭，center MAT不存在。

边界：物理焦距/像元仅配置声明，未有独立硬件身份核验；实际public输出尺寸待主总账确认。

矛盾/分歧：不能按文件存在判它符合新mask contract；当前禁用white/badmask也不表示当年没研究过白场。

可复用验证：先记录data/version/schema，不重新生成；恢复时明确真实crop、mask域和光学配置。

来源：

- [D:/BBNC/LF_calibration_v2/configs/dataset_20260319.py:60](D:/BBNC/LF_calibration_v2/configs/dataset_20260319.py:60)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:89](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:89)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:118](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:118)
- [D:/BBNC/Dataset/20260319/raw_calib_assets/mla_centers_ideal.npy [shape]](D:/BBNC/Dataset/20260319/raw_calib_assets/mla_centers_ideal.npy)
- [D:/BBNC/Dataset/20260319/raw_calib_assets/full_img_mask.tif [TIFF header]](D:/BBNC/Dataset/20260319/raw_calib_assets/full_img_mask.tif)

### FE-25｜旧扫描中心内参与今日无扫描标定如何区分？

**仅代码 · 历史实现，产物归主总账追查**。数据/子集：20241013 scan_center_g、20251021 chosenviews。

方法：读legacy checkboard_intrin_calib/extractIntrinsic和README。

结果：20241013脚本square15、3 radial+tangential；20251021脚本square165、200mm/3.2µm/13为focal初值、TIFF页5、2 radial无tangential。这些是不同光学/扫描输出约定，不能统一成N9/页41。

边界：脚本hardcode不是硬件真值；165单位/实际目标仍需历史数据证实，本轮不纠正。

矛盾/分歧：旧README默认square40又不同；这些是多时期配置，不应合成一套全局默认。

可复用验证：依数据日期/脚本入口追踪K与图像域；检查cameraParams.mat是否存在后再做比较。

来源：

- [D:/BBNC/LF_calibration/extractIntrinsic.m:4](D:/BBNC/LF_calibration/extractIntrinsic.m:4)
- [D:/BBNC/LF_calibration/extractIntrinsic.m:29](D:/BBNC/LF_calibration/extractIntrinsic.m:29)
- [D:/BBNC/LF_calibration/checkboard_intrin_calib.m:1](D:/BBNC/LF_calibration/checkboard_intrin_calib.m:1)
- [D:/BBNC/LF_calibration/readme.md:5](D:/BBNC/LF_calibration/readme.md:5)

### FE-26｜角点离焦鲁棒性是否已有研究？

**历史产物 · 已完成仿真/归档**。数据/子集：synthetic88corner、board12×9，Gaussian sigma与disk radius sweep。

方法：查MATLAB blur simulation summary与脚本。

结果：无blur平均定位误差.0256058px；部分sigma=1/2.5检测成4×4、9点而非原88点，误差NaN；大sigma某些拟合误差很低，不能只看成功行均值。

边界：理想对称PSF不等于真实离轴像差、纹理、印刷板翘曲。

矛盾/分歧：只统计有效corner误差会隐藏board识别失败；mean趋小不代表实机深度改善。

可复用验证：同时报告检测成功率、棋盘shape、定位bias与视差传播误差。

来源：

- [D:/BBNC/LF_calibration_v2/archive/optical_checkerboard_simulation/matlab_checkerboard_blur_robustness__matlab_checkerboard_blur_summary.csv:1](D:/BBNC/LF_calibration_v2/archive/optical_checkerboard_simulation/matlab_checkerboard_blur_robustness__matlab_checkerboard_blur_summary.csv:1)
- [D:/BBNC/LF_calibration_v2/archive/optical_checkerboard_simulation/test_matlab_checkerboard_blur_robustness.m:1](D:/BBNC/LF_calibration_v2/archive/optical_checkerboard_simulation/test_matlab_checkerboard_blur_robustness.m:1)
- [D:/BBNC/LF_calibration_v2/archive/optical_checkerboard_simulation/test_scheme2_line_intersection.py:15](D:/BBNC/LF_calibration_v2/archive/optical_checkerboard_simulation/test_scheme2_line_intersection.py:15)

### FE-27｜镜面反射光学影响有哪些量化积累？

**历史产物 · 历史综合分析**。数据/子集：1031/1203/1222。

方法：读mirror_analysis的raw亮度、曝光归一slope与角域/空间域区分。

结果：历史raw中心亮度比1031/1222 .764；normalized slope spatial envelope maxdiff1031/1222 6.0%、1203/1222 7.2%；角域差分别2.8%、3.6%。已尝试解释mirror背景下K借用和field横向镜像。

边界：raw brightness ratio只是throughput proxy，不能分离照明/曝光/镜反射率；表中老K/field数据不是今日资产。

矛盾/分歧：正文仍把.764写反射率约76.4%，紧接着又称proxy；对外应使用proxy限定。

可复用验证：复用曝光归一slope×view分域比较，独立验证硬件几何是否可共享K。

来源：

- [D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:18](D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:18)
- [D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:78](D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:78)
- [D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:245](D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:245)

### FE-28｜当前前端资产差异能否由小文件复核？

**当前重核 · 本轮新增只读证据**。数据/子集：1031/1222/0319/0524/0526/0526_2/0604。

方法：通过conda soap读取7份config、MAT/NPY和TIFF headers，没有运行标定。

结果：本JSON current_assets保存K、frame/map尺寸、参数、stage页号和用原SL角点重算的pinhole残差；0604复用0526_2 raw_assets，只有176个SL对应点，深度1043–1126mm；不能因已有K就认为覆盖2m。

边界：仅当前配置解析的资产，不覆盖主agent总账发现的其他历史目录；重算用拟合点且未重新检测。

矛盾/分歧：不同日期fx差异很大可能是相机/镜头/分辨率变化，不能看数值就判标定失效。

可复用验证：与主总账物理设备/镜头/采样版本关联，再决定能否共享参数。

来源：

- [D:/BBNC/LF_calibration_v2/configs/contracts.py:168](D:/BBNC/LF_calibration_v2/configs/contracts.py:168)
- [D:/BBNC/LF_calibration_v2/configs/dataset_20260604.py:3](D:/BBNC/LF_calibration_v2/configs/dataset_20260604.py:3)
- [D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat [K/T/pcCoord/camCoord]](D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat)

### FE-29｜历史报告是否能直接当当前资产真值？

**当前重核 · 已定位冲突，未改源文件**。数据/子集：1222中心/坏点、1031 K、0526 slope summary、legacy多配置。

方法：比对当前NPY/MAT和历史文本。

结果：已发现四类时点/标签冲突：427旧sensor mask vs505当前；mirror报告1222 fx4088.6 vs当前4080.257；历史1203/1222中心值vs当前array不同；0526/0526_2 range x/y标签互换。

边界：冲突不等于历史实验无效；要给每个结论附source时点与输入。

矛盾/分歧：数值冲突已明确，不强行选一份历史文档覆盖当前资产。

可复用验证：在主证据地图维持历史结果/当前再核/仅代码/未找到四级，不混写。

来源：

- [D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:6](D:/BBNC/LF_calibration_v2/archive/center_lattice_raw_calib/center_refit_after_mask_20251222__center_refit_summary.txt:6)
- [D:/BBNC/Dataset/20251222/raw_calib_assets/bad_pixel_mask_summary.txt:15](D:/BBNC/Dataset/20251222/raw_calib_assets/bad_pixel_mask_summary.txt:15)
- [D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:251](D:/BBNC/LF_calibration_v2/docs/pipeline/mirror_analysis.md:251)
- [D:/BBNC/LF_calibration_v2/archive/diagnostics_202605/slope_remap_20260526/summary.txt:14](D:/BBNC/LF_calibration_v2/archive/diagnostics_202605/slope_remap_20260526/summary.txt:14)

### FE-30｜有哪些前端精度结论目前仍没有证据？

**未找到 · 证据空缺**。数据/子集：legacy+v2所审前端研究。

方法：限定范围查source与小产物；不以未找到证明不存在。

结果：未找到独立实测MLA物理光轴真值；未找到现役mask全图标注precision/recall；未找到整姿态holdout的中心K/SL T全链独立毫米深度校验；未找到paraboloid/robust/poly确定优于circle-affine并正式promote的可审计报告。

边界：archive明确不保留大产物；结果可能在别的机器/历史任务，不能说从未做过。

矛盾/分歧：low reprojection、white CV、local-fit残差、view视差一致性分别回答不同问题，不可合并为统一mm精度。

可复用验证：先和Ubuntu及主总账合并，再选真正缺失的验证，避免重复工作。

来源：

- [D:/BBNC/LF_calibration_v2/archive/README.md:3](D:/BBNC/LF_calibration_v2/archive/README.md:3)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:185](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:185)
- [D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/badpixel_precision_sweep.py:138](D:/BBNC/LF_calibration_v2/archive/bad_pixel_and_defect_review/badpixel_precision_sweep.py:138)

## 跨条目优先问题

1. 先统一图像域与实际资产版本，再比较中心、白场或K。FE-17–19、FE-23–25给出转换与遗留入口；不能直接拼同名MAT/NPY。
2. 若要判断标定本身精度，选已有独立姿态/SL数据，明确固定K/T和拟合划分；FE-20–22解释为什么内部重投影小不等于depth真值准确。
3. 对前端算法的选择，应使用同一raw下最终heldout几何误差；FE-05–08说明更贴local观测可能让子视图更差。
4. 文本报告的时间点和计量对象要保留。FE-29列出已发现的实质版本/标签冲突，FE-30仅列限定范围未找到的证据，不宣称从未做过。

本文件不替代主任务全量资产总账；远端Ubuntu的PnP/板内光度工作由主任务另行汇总。

