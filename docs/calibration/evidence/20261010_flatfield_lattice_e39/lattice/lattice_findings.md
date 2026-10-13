# E39 B轨：多曝光White的固定微透镜中心重复性与估计器印记

五个唯一源全部完成：1222/0319/0524/0526/0526_2，共145个数值命名曝光候选，143个有效TIFF；1222的50/60仍是损坏文件，保留在分母。每源固定31×41=1271个saved-ideal格点，直接读局部patch，不重复全图检测。所有坐标为原生raw XY0；输出lattice NPY与原资产一样为YX0。

**主要发现：固定窗口下，局部中心高度可重复；但它含有显著像素相位和窗口起点印记。不能仅因跨曝光稳定就把local−ideal解释为真实镜片中心误差。** 以下单位全部是raw pixel，不是LF子视角pixel或公制深度。

| White源 | 有效曝光 | circle两折共同cell | 去affine后两折差中位 | 局部有符号两折r | 低→高响应中心差中位 / 共同cell |
|---|---:|---:|---:|---:|---:|
| 1222 | 25 | 1271 | 0.00138 | 0.99990 | 0.00266 / 1271 |
| 0319 | 19 | 1271 | 0.00326 | 0.99939 | 0.00702 / 573 |
| 0524 | 49 | 1245 | 0.00451 | 0.99966 | 0.00765 / 1245 |
| 0526 | 26 | 1271 | 0.00272 | 0.99982 | 0.00502 / 1055 |
| 0526_2 | 24 | 1271 | 0.00317 | 0.99977 | 0.00456 / 1271 |

两折为按数值曝光标签排序后奇偶分组，每cell每训练折至少两个有效曝光；局部结构为去各折全局affine后的同cell偏移。低/高响应另取该cell的20–80DN与150–240DN两段，分别至少两个未饱和观测，避免奇偶混合所有亮度掩盖系统漂移。circle亮度段差的P95为0.0167/0.0294/0.0205/0.0218/0.0194px。0319与0526的亮度段覆盖不足全场，不能外推到所有cell。

paraboloid7也整体重复，但0524更弱：共同cell1160，r=0.97034；亮度段共同cell1135，差中位0.0211px、P95=0.1376px。这里只比较同一种定义在曝光间的稳定性，不判circle与paraboloid哪种物理中心正确。

## 相位、窗口与两种中心定义

在另一项独立的cell＋曝光交叉留出中，用一个曝光半集、一个空间cell半集拟合`affine + round(ideal)−ideal`，到另一曝光半集、另一cell半集评价。circle结果如下：

| White源 | 仅空间affine MAE | 加像素相位 MAE | 相位X→X系数 | 相位Y→Y系数 |
|---|---:|---:|---:|---:|
| 1222 | 0.2185 | 0.0359 | 0.547 | 0.611 |
| 0319 | 0.2213 | 0.0653 | 0.509 | 0.596 |
| 0524 | 0.2506 | 0.0506 | 0.618 | 0.673 |
| 0526 | 0.2323 | 0.0600 | 0.516 | 0.649 |
| 0526_2 | 0.2270 | 0.0506 | 0.514 | 0.627 |

这首先是新固定ideal初始化代理的结果。原生产saved local使用NCC粗定位，其本身也有较弱的相位关联，系数X约0.24–0.40、Y约0.34–0.44；完整参数及描述性RMS另列，不把新代理与原saved local混作同一检测器复现。

真实反事实更直接：同一White文件、同一lenslet，只将11×11拟合窗口整数起点移动±1px（远小于约9px节距），circle返回中心跟随变化的中位数为0.64–0.78px；paraboloid为0.086–0.272px。每方向用全部五起点共同有效cell，资格损失保留。此处没有重跑生产NCC、不代表生产所有粗定位都在错误位置；它说明这些图像代理依赖窗口定义。

circle与paraboloid在同曝光同cell的中心差中位为0.388/0.310/0.414/0.521/0.493px，明显大于各自跨曝光差。重复性不能裁定两种定义的光学含义。

已知完美对称合成spot也可产生相位关联：circle11对Gaussian、截断paraboloid、尖边soft disk的相位系数约0.392/0.262/0.070，相位扫描中分量RMS误差约0.117/0.080/0.031px。相同解析几何、不同强度轮廓会改变估计偏差；这不是对真实White偏差的完整归因。

## ideal、自由local与受约束local

曝光留出circle到图像代理中心的MAE，ideal约0.206–0.261px，训练折per-cell local均值约0.004–0.013px；affine＋3×4平滑局部场约0.205–0.247px。自由local很好地复现了该估计器的稳定高频结果，低频模型仅解释其中少量部分。**这些是代理复现指标，不是自由local优于ideal的光学几何或深度证据。**

局部patch不对称、White低频梯度也分报。patch不对称以固定整数窗口的180度差/contrast定义，自身与相位共变；控制相位后相关普遍下降。White梯度来自固定31×41响应网格，相关方向不统一。这些观测不唯一指向MLA倾斜、离轴像差、真实镜片偏移或曝光响应机制。

原始White不做强度归一再资格判断；finite、peak>10DN、contrast≥2DN、无pixel≥250DN为固定条件。circle11复用生产代数circle，paraboloid7复用同一二次顶点/负定Hessian/相对RMS≤0.15公式，另固定中心不超过0.45节距。低响应、饱和、形状失败、越界逐曝光/区域统计；不依据误差挑选样本。每模型对同曝光采用完全相同的测试cell mask。多曝光保留的是平均图，不是同一曝光的逐次原帧；两折差不直接称传感器噪声。

## 可用于根代理场景实验的候选

以下全部仅用White资产、未看checker/自然场景结果，不改原生产文件。

- `{dataset}_mla_centers_smooth_local_circle11.npy`：saved ideal＋全曝光affine＋3×4平滑残差，与曝光留出`constrained_local`是同一参数化；另存affine-only和严格去affine的smooth-residual-only。完整grid的候选位移中位约0.025/0.036/0.048/0.021/0.035px。完整参数、有效曝光数、samplecell与条件在各`*_circle11_candidates.json`。
- `{dataset}_mla_centers_phase_corrected_local.npy`：独立附表预登记，针对原saved production local−ideal，用固定samplecell拟合空间affine＋与该affine正交的像素相位，仅扣相位项；保留sample上的affine分量。全域用同一分离系数延拓，NaN填ideal，所有填补计数保留。它是移除统计相位印记的工程候选，不是物理纠偏真值；不拼入此前根代理三lattice主表。

相位候选在sample上移除的affine系数约1e−17px；float32落盘误差另列。全grid NaN填ideal依次56/361/5170/95/61。来源与注册时刻在`phase_corrected_local_candidates.json`和每批metadata。

当前证据**不支持仅凭曝光重复性将自由local直接替换ideal**。能支持的工程动作是保留理想格作为基线，把自由local、平滑场和相位去印记候选放到独立场景/几何评价中；那部分由根代理另算，本B轨不声称场景收益。

## 产物与复跑

`summary.json`/逐批summary：曝光折与候选入口。`qualification.csv`：方法、曝光、中心/四角资格分母。`heldout.csv`：五种几何代理同mask的测试误差。`affine_by_exposure.csv`：各曝光全局参数。`proxy_followup.json`：cell/曝光相位留出、亮度段、两定义差异与White梯度。`initialization_sensitivity.json`：同文件窗口反事实。`synthetic_checks.json`：平移/缩放、已知轮廓与强度不变性检查。

图：`lattice_proxy_holdout.png`、`stable_local_structure.png`、`pixel_phase_association.png`、`brightness_drift_cdf.png`。后两图已目视检查。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/historical_lattice_stability_e39.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/historical_lattice_stability_e39.py --proxy-followup-only
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/historical_lattice_stability_e39.py --initialization-followup-only
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/historical_lattice_stability_e39.py --phase-candidate-only
```

全部本地离线，只写本脚本和本输出目录；没有访问相机、远端、原始/生产写入或模型运行。
