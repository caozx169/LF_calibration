# 最小完整2×2(Package D):输入清单与执行条件

2026-09-30。按[next_experiments.md](../next_experiments.md) §2 与R7准备。2×2 = 视差观察器{角点, 模型} × 深度参考{PnP, 变换后SL};同帧同角点,每组合仅在训练帧拟合自己的A/C,相同留出帧/角点位置/评价mask;四套拟合在测试帧对**两种**参考交叉打分。本文只登记输入与条件,不执行实验。参考链诊断结论见[B包](20260930_sl_sampling_residuals.md)与[C包](20260930_kd_stability.md)。

## 资产盘点(已核实存在性)

| 输入 | 路径 | 状态 |
|---|---|---|
| PnP参考(44帧) | `tmp\calibration\20260930_all_sl\camera_observations_final_20251222.npz` | 就绪。44×88×2 MATLAB 1基xy+detected mask+88板点(25mm名义);43帧88点,00028为79点 |
| SL参考(44帧) | `tmp\calibration\20260930_all_sl\20251222\sl_native\checkerboard__*.npz` | 就绪。88角点XYZ+pixel_xy;缓存版本已锁定(与实验存档逐点一致) |
| 两种T(参考敏感性附表) | `tmp\calibration\20260930_all_sl\20251222\extrinsic_verified\models.json` | 就绪。pixel/rigid3d两目标,交错五折 |
| LF多视角栈(44帧) | `D:\BBNC\Dataset\20251222\checkboard_remap\00002…00046.tif` | 就绪。81页uint8 768×1024 prefield,中心页=第41页(0基40);checkerboard2另有26栈 |
| 原始65MP BMP+MPDAT | `E:\rawdata\20251222\checkboard\00002…00046\` | 就绪(重跑预处理时才需要) |
| SL投影深度sidecar | `checkboard_remap\NNNNN_z_proj.tif` | 44个就绪(SL XYZ经中心K/T投影,模型侧GT口径) |
| 中心标定K/T | `D:\BBNC\Dataset\20251222\center_calib_assets\iniCamPose.mat` | 就绪(2026-06-01,与A1003同哈希) |
| 现役coef(SL参考!) | `D:\BBNC\Dataset\20251222\field_calib_assets\coef.mat` | 存在但**参考是SL(z_proj),不是PnP**;a=16516.43,c=−8.300。b锁0 |
| 现役field(37视角4×3块) | `field_calib_assets\field_calibration.mat` | 存在(2026-06-02);源sets=checkerboard+checkerboard2;`impts2d_valid`串联存储,**18个部分板无帧边界**,仅前3784行=43整板可按88点切 |
| 角点观察器实现 | `algorithms\field_calib_matlab\run_field_calibration.m`(生产,37视角检测);`archive\field_disparity_analysis\epi_slope_vs_perview.py`、`epi_slope_probe.py`(归档对比) | 生产链可用;归档代码仅跑过单帧00002,扩到44帧需少量适配 |
| 模型观察器(V6) | A1003 `/home/disk1/LFdisp/exps/V6Pretrain/version_4/checkpoints/last.ckpt`(SHA256 dbdf8c4d…)+ `src/`(A1003)+ vit prior `da_ckpts` | **本机缺失**;输入=81页`_interp.tif`(post-field)取9视角十字,mindisp−9/maxdisp20,resize 1;本机`D:\BBNC\LFdisp`为旧代,不能顶替 |

## 缺口与执行前必须满足的条件

1. **模型列本机不可执行**:V6权重/代码/vit prior均在A1003;且模型从未在1222的44帧棋盘跑过(A1003侧只有real+pointboard共9个txt)。两条路:(a)从A1003拷回代码+权重+prior在本机soap环境(torch 2.9.0+cu126)跑;(b)在A1003侧新增checkerboard txt并跑eval。**未选定**。
2. **checkerboard无`_interp.tif`**:模型输入约定是post-field栈;需先决定"模型吃prefield还是postfield"(混用会把field效应与观察器差异混淆),若postfield则先跑 `run_apply_fieldoffset.py --sets checkerboard checkerboard2`(现役`field_calibration_photometric.mat`,2026-06-05)。建议协议:**两观察器都给prefield与postfield两版**,把field当作单独因素。
3. **PnP参考版coef不存在**:现役coef是SL参考(z_proj);2×2要求每个(观察器×参考)组合**仅用训练帧自拟合A/C**,因此现役coef只作对照,不作输入;拟合实现新写但口径沿用`z=a/(D−c)−b`(b锁0),训练/测试帧划分沿用交错五折与`extrinsic_verified`相同名单。
4. **角点观察器需扩跑44帧**:优先生产MATLAB链(37视角circle3.5)重检测并**保留逐帧边界**;归档EPI/逐视角实现作对照观察器附列(单帧已有产物,扩跑需修导入)。
5. **参考链不确定度预算(来自B/C包,必须写进D协议)**:
   - SL参考含板跟随+传感器跟随两种约±0.1 mm结构成分,非白噪声;1031那种量级的板跟随成分(±0.6 mm)若存在会直接污染参考。
   - 焦距/板尺/SL-Z尺度一阶等价；**约±1%等效尺度不确定度(标定集组成,严格分折确认)**是参考链的系统性不可辨识带(不是随机噪声底,同分布bootstrap仅0.3–0.4%σ),对应留出斜率可被移动数mm/m至约10 mm/m级。该数值作为解读2×2差值与斜率的数量级参照列出；排名与差值如实报告,不设"带内不判优劣"的门槛,但仍不据此宣判K、板尺或SL谁更准确(一阶等价)。
   - 训练与测试严格分帧;`legacy_tmp`类分支/副本不进本实验;留出名册以`extrinsics/20251222/input_selection.json`为准。

## 建议执行顺序(条件满足后)

1. 先跑**原始视差对照**(角点 vs 模型,同帧同角点,不做任何曲线拟合)——R7要求先比原始视差,避免曲线吸收差异后无法解释。
2. 四组合各自仅在训练帧拟合A/C → 留出帧上得到四种深度。
3. 交叉评价表:行=训练参考{PnP,SL},列=评价参考{PnP,SL},另附两种T的敏感性附表;同时报失败率、有效率与分组误差(深度段/视场区)。
4. 交付按§5:命令、输入清单、逐帧指标、关键图、负结果与不可判定项。

## 当前决策点(2026-09-30更新)

- 模型列：用户已定**在A1003执行**(新增1222棋盘txt,跑V6 eval),产出后并入半表为完整2×2。
- checkerboard `_interp.tif`(postfield协议)：角点列已实现prefield/postfield双版本(postfield分现役资产诊断与训练折内拟合两协议);模型列的prefield/postfield口径沿用同一约定。
- ~~是否先出角点×两参考半表~~：已完成,见[角点半表实验](20260930_corner_2x2_half_table.md)。
- 角点观察器主列用生产37视角链(43/44帧);EPI/逐视角对照列与44帧重检测(补00028)留作后续扩展。
