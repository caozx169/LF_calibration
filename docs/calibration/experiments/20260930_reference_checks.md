# 1222：PnP与结构光参考链的第一轮独立检查

日期：2026-09-30。所属家族：[1222及其他数据家族](../families.md)。本轮离线恢复历史观测、重新检测SL角点、重拟训练集K/D和刚性外参；未采集、未运行深度模型、未替换生产标定。

**结果：重投影小不等于深度一致。44帧整帧留出时，PnP重投影中位只有0.0532 px，PnP–SL角点轴向Z差的逐帧等权MAE却是7.425 mm。** 这是两个参考之间的差，不是LF模型误差，也不是某台相机的绝对精度。70帧结构光原生棋盘的相邻格距中位数25.0805 mm，比名义25 mm大约0.32%。下一步要拆开参考尺度与外参拟合目标。

## 输入和恢复证据

- LF：`D:\BBNC\Dataset\20251222\checkboard_remap`，现有中心视角角点/相机对象；44帧，43帧88点，`00028`有79点，共3863点。坐标保留MATLAB数值域，K的主点保持同域。
- 角点由`ReprojectedPoints - ReprojectionErrors`恢复。与3608条保存的SL配对图像点逐项零差异、唯一匹配；部分检测帧`00028`重新运行原检测流程，有限值与缺点mask完全一致。详见[观测恢复说明](../evidence/20260930_reference_checks/observation_recovery.md)。没有把保存的三维板姿态当作独立PnP结果。
- SL：1222的`checkerboard`44帧和`checkerboard2`26帧，输入文件绝对路径逐条保存在[SL检测清单](../evidence/20260930_reference_checks/sl_native_summary.json)。使用保存的SDK滤波后XYZ缓存，不使用投影到LF的`_z_proj.tif`，也不是原始条纹观测。
- SL角点58帧由OpenCV SB检测，12帧由MATLAB检测补齐；70帧全部纳入。角点位置双线性取XYZ，检查有限值、无效哨兵和邻域状态；不先用理想板拟合点云再测格距。
- 缓存到历史SL参考系为`(Xcache,-Ycache,Zcache)`，其中`Zcache=1500-Zsdk`。T只允许刚体6自由度，无尺度拟合。
- 数据来源和物理板事实属于历史记录；名义25 mm不是本轮独立溯源尺量。不能据此唯一判定SL有0.32%的比例误差。

## 验证设计

1. 对44个已证明身份的LF源文件排序，索引模5分成五折；每帧恰好测试一次。每折35/36帧训练，8/9帧测试。
2. 训练帧重估K/D。`radial2`拟合k1/k2，切向及k3固定零；`pinhole`同时固定k1/k2为零。两者都不拿全量保存K作拟合初值。
3. 用训练帧LF二维点与直接观测SL三维点拟合SL→LF刚性T，最小化像素重投影；初值也只用训练帧。
4. 每个测试帧用名义板坐标、测试二维点和训练得到的K/D解PnP。板姿态是该测试图像的必要未知量，允许独立求解；不能调整K/D或T去贴测试深度。
5. 矩形无编码棋盘有四种候选顺序，以固定T的二维投影决定配对；不用测试深度误差、ICP或尺度对齐挑顺序。本轮最佳与次佳RMS差至少199.98 px，未见顺序近似并列。
6. 对应物理角点比较`Z_PnP-Z_SL`；正负、逐角点差、逐帧MAE、平面法向、像素误差同时保留。

这是**同会话整帧留出**，不是跨会话、留出整个深度区间或独立计量验收。相近姿态和共同系统误差可能跨折存在。不能将3863个角点当作3863次独立实验。

## 主结果

角点Z MAE先在每帧内平均，再对44帧等权平均；偏差也是帧等权。其他表列为帧指标的中位数。SL板中心Z约1.30–2.33 m。

| 训练内参模型 | Z MAE mm | Z偏差 mm | 相对Z偏差 % | PnP像素RMS px | SL→LF像素RMS px | 法向差 ° |
|---|---:|---:|---:|---:|---:|---:|
| k1/k2 | 7.425 | -7.420 | -0.375 | 0.0532 | 0.2766 | 0.2565 |
| 无畸变 | 7.599 | -7.577 | -0.380 | 0.0610 | 0.3106 | 0.2446 |

radial2逐帧平均Z差绝对值的P95为13.546 mm；深处偏差总体更负。不能由两种模型近似推出畸变永远不重要，这只约束当前中心图、姿态和覆盖下的比较。五折radial2的fx范围4072.51–4108.28 px，说明需要继续检查姿态覆盖与参数稳定性；它不是置信区间。

0.0532 px是每个测试帧使用自身角点求位姿后的内部拟合残差中位数，不是未参与求位姿角点的预测误差。44帧中9帧超过0.2 px，最大0.668 px；完整分布在逐帧表中。不能让中位数掩盖较难的近距帧。

![参考深度差、法向和重投影](../evidence/20260930_reference_checks/reference_agreement.png)

## 区分原因的诊断，不与留出验收混用

| 对照 | Z MAE mm | SL→LF像素RMS中位数 px | 边界 |
|---|---:|---:|---|
| 固定存量K/D，只在各折训练帧重估T | 7.490 | 0.2494 | K/D已见过测试图；只隔离重估T这一变化 |
| 存量K/D及存量T | 3.191 | 1.0825 | 同批拟合诊断；不是完整留出结果 |

固定存量K/D、只重估T，深度差仍有7.490 mm，所以差异不来自五折K的变动。旧T深度差更小而像素对齐更差，指向像素目标与三维一致性之间的取舍（随后的[外参目标对照](20260930_extrinsic_objectives.md)直接证实了这一取舍）；坐标、采样、标定噪声与尺度失配也可能参与。旧T的3.191更小不说明它泛化更好，新T像素更好也不是替换生产外参的理由。

## SL自身的名义尺寸一致性

| 子集 | 帧数 | 相邻格距中位数 mm | 相邻格距P05/P95 mm | 长跨距折算单格中位数 mm |
|---|---:|---:|---|---:|
| checkerboard | 44 | 25.0870 | 24.9867 / 25.1639 | 25.0858 |
| checkerboard2 | 26 | 25.0655 | 24.9252 / 25.1708 | 25.0601 |
| 合计 | 70 | 25.0805 | 24.9581 / 25.1661 | — |

相邻长度共10990条。长跨距为每行首尾距离/10、每列首尾距离/7，减轻逐格欧氏长度被局部噪声抬高的影响；仍偏于25 mm一侧。数值只说明当前缓存和角点取样相对名义板的表现，尚不足以裁定板制造尺寸、SL尺度、SDK处理和边缘混合各占多少。这个检查不依赖LF外参，后续可以统一推广到其他有SL棋盘的家族。

长跨距指内部角点首尾，不是整块板外缘；水平/垂直分组详见[端点统计](../evidence/20260930_reference_checks/endpoint_summary.json)。

## 尚未完成及下一项判别实验

- 先固定同一K/D、同一配对和训练/测试划分，对比像素目标T与三维刚体目标T，并在按深度/位置分组的留出集上比较。不允许自由尺度或测试帧ICP掩盖系统差。
- 再把角点视差、模型视差分别接到PnP/SL两列，形成完整2×2。本轮没有重新运行模型，不能引用为模型精度结论。此前撤回的临时2×2数字仍无效。
- 1222 field保存5092个串联点但缺失部分帧边界；只证明前3784行对应43个完整板，剩余18个部分板不能按88点硬切。恢复边界或重新检测后才用于整帧视差留出。
- 0524、0526、0526_2已恢复27/16/32帧的观测身份，可以迁移相同协议；0604有14个数值姿态但文件身份尚未证明，1031当前center MAT没有camParams，分别补身份和原始检测。
- 独立尺寸标准、跨会话与13×13户外验证仍缺。本轮不回答所有数据的全链绝对精度。

## 复跑和保存位置

脚本：`scripts/calibration_validation/e02_reference_checks/export_camera_observations.m`、`check_sl_native_geometry.py`、`export_sl_corner_fallback.m`、`validate_pnp_sl_reference.py`。观测恢复命令见上方说明。SL检测需先运行Python记录失败项，再运行MATLAB补检、重跑Python聚合；该流程显式保留检测器差异。

```powershell
& 'C:\Users\Admin\.conda\envs\soap\python.exe' scripts/calibration_validation/common/check_sl_native_geometry.py
& 'C:\Program Files\MATLAB\R2024a\bin\matlab.exe' -batch "addpath('D:/BBNC/LF_calibration_v2/scripts/calibration_validation'); export_sl_corner_fallback"
& 'C:\Users\Admin\.conda\envs\soap\python.exe' scripts/calibration_validation/common/check_sl_native_geometry.py
& 'C:\Users\Admin\.conda\envs\soap\python.exe' scripts/calibration_validation/common/validate_pnp_sl_reference.py --observations runs/calibration/20260930_reference_checks/camera_observations.json --sl-dir runs/calibration/20260930_reference_checks/sl_native --output runs/calibration/20260930_reference_checks/pnp_sl_cv_repeat
```

PnP验证必须使用新的空输出目录；SL补检流程有意读写同一隔离目录。可重用数值观测与逐点NPZ留在`D:\BBNC\LF_calibration_v2\tmp\calibration\20260930_reference_checks`；主报告采用`pnp_sl_cv_v3`（v3仅收紧协议说明，主数值不变）。小证据随本报告保存：[汇总](../evidence/20260930_reference_checks/summary.json)、[每折参数与训练测试名单](../evidence/20260930_reference_checks/models.json)、[逐帧表](../evidence/20260930_reference_checks/per_frame.csv)、[SL来源和检测记录](../evidence/20260930_reference_checks/sl_native_summary.json)。

程序通过合成带畸变平面PnP和无尺度SE(3)恢复检查，训练/测试文件集合显式互斥。当前小证据用于长期引用；原始大文件和生产参数保持原位。

独立代码审查并从逐点NPZ复算帧等权MAE，得到相同7.424999773 mm；检查了像素基数、SL坐标翻转、棋盘顺序、每帧唯一测试和训练测试互斥。没有发现推翻主两模式结果的实现错误；这不替代外部公制验证。
