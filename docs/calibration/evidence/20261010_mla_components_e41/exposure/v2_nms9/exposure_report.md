# E41多曝光聚合：冻结候选与White内验证

五个唯一White源、每源两个候选已生成并冻结。**多曝光稳健聚合得到的全局格参数对单个曝光留出较稳定，但不能消除现役NCC/circle观察器的共同像素相位及猫眼偏差。** 是否改善历史场景的角域几何和深度由根代理的冻结正式实验评价；本轨没有读取场景分数或按它修改参数。

入口：`exposure/candidate_index.json`，全部指向`exposure/v2_nms9/<date>/`。早期3×3局部NMS的first4源pilot留在旧根目录，`pilot3x3_status.json`已标superseded。正式使用更新组件库的**全图等价9×9 NMS，局部读取包含4px NMS halo**；此后库算法和候选数组都未改变。

## 复用组件与固定方案

调用`algorithms/raw_calib/mla_grid_components.py`中的`ncc_map`、`refine_indexed_circles`、`fit_indexed_affine`、`fit_indexed_fixed_basis`和`affine_grid_yx0`，未复制或修改这些组件。

全源固定savedideal的61×81=4941格身份，9px binarydisk模板半径4，NCC>0.5，4px匹配半径小于约9px格距的一半。整数coarse之后调用原生产circle11。`qualify_dn=True`要求11×11片区有限、contrast>2DN、峰值>10且<250；失败不回填seed，不变更格元身份。

每源选旧E40同一规则的三个已有曝光：中央White中位最接近45/110/185DN的数值文件标签，不按场景/定位误差选择。对每格有效观察逐坐标中位聚合，至少2个曝光合格。radialMAD=`median(||观测−中位中心||)`，质量权重固定为：

```
median(valid NCC)^2 / (1 + (radialMAD / 0.05rawpx)^2)
```

两个候选共享完全相同的观察、资格和质量权重：

- `exposure_robust_affine_current`：组件的稳健全局affine，6次IRLS、固定残差scale0.1px。
- `exposure_robust_spectral_current`：固定E40 v3的两根频谱basis向量，仅用这些观察估计全局平移；不重估格距/旋转。

输出原生raw sensor YX0，shape=savedideal，不预flip/crop、不重新索引、`nan_fill=reject`。整格是声明的global模型预测，不伪称每格均有实测中心。1031复用1222源，但由下游处理其不同flip/crop，不能算作第六个White独立源；0319本轨可做White，不据此声称其旧mask可直接接入场景链。

## 曝光资格与聚合损失

| 源 | 三曝光标签 | 逐曝光合格格数 | ≥2曝光聚合合格/4941 | 三曝光全共同 | MAD中位/P95 px | 生成两全格s |
|---|---|---|---:|---:|---:|---:|
| 1222 | 2/5/9 | 4941/4941/4941 | 4941 | 4941 | 0.00144/0.00464 | 4.65 |
| 0319 | 1/3/5 | 4941/4941/3985 | 4941 | 3985 | 0.00252/0.01619 | 2.80 |
| 0524 | 12/32/52 | 4831/4864/4865 | 4867 | 4819 | 0.00443/0.02242 | 2.80 |
| 0526 | 36/90/140 | 4941/4795/3647 | 4795 | 3647 | 0.00260/0.01127 | 4.57 |
| 0526_2 | 30/60/90 | 4941/4941/4932 | 4941 | 4932 | 0.00205/0.00650 | 11.17 |

0524的74格、0526的146格不足两个曝光，不参加模型拟合；所有失败和原因保留在原请求分母。0319有956格仅2曝光，0526有1148格仅2曝光，两个曝光的中位聚合等于两点中点，对同向共同偏差无判别力。

质量权重中位约0.58–0.68；单独MAD衰减因子中位0.992–0.999，说明多数格的MAD几乎不降权，NCC质量差也影响权重。MAD因子<0.5的位置为1/7/77/38/1格。权重是工程规则，不是已标定的置信区间或相机噪声方差。

## 真实White重复性：整数NCC峰变化必须单列

以下每源严格使用三个曝光都合格的同一格集合，三对曝光的RMS等权平均。same/changed粗定位条件只是诊断分组，未拿它筛掉正式拟合或测试点。

| 源 | 三曝光共同格数 | NCC整数峰变化比例（三对均值） | 全共同raw RMS px | 不变整数峰RMS px | 改变整数峰RMS px |
|---|---:|---:|---:|---:|---:|
| 1222 | 4941 | 0.99% | 0.0642 | 0.00859 | 0.640 |
| 0319 | 3985 | 1.24% | 0.0761 | 0.01704 | 0.672 |
| 0524 | 4819 | 4.32% | 0.1720 | 0.02499 | 0.828 |
| 0526 | 3647 | 1.79% | 0.0916 | 0.01505 | 0.680 |
| 0526_2 | 4932 | 1.16% | 0.0682 | 0.01095 | 0.628 |

同一格中，选择相同整数NCC coarse时现役circle较重复；少量整数峰改变伴随明显较大定位差异。这里真实复用NCC、NMS和circle，不能沿用E40“固定round(savedideal)切片”较小的重复性数字冒称全生产粗定位也同样稳定。表格支持integercoarse/窗口相位是值得进一步检查的组件边界，但不单凭条件分组证明它是全部物理误差来源。

这批是不同White曝光级的已有平均图，不是同曝光时间序列；不把RMS称时间噪声或绝对中心误差。聚合降低少数异常观察的影响，并不证明相机本身不变、真实光轴已经恢复。

## 空间五折和曝光LOO

空间五折按固定`(row+2*col)%5`，只用训练格拟合global参数，以测试格的多曝光聚合观察作proxy目标。曝光LOO每次用其余两个曝光重新算中位/MAD/NCC权重并拟合，用被留出的曝光观察评价；共同集合要求两个训练曝光及测试都合格。下表是折RMS等权平均，**不是跨像素pooled RMS**。

| 源 | 空间测试RMS affine / spectral px | 曝光测试RMS affine / spectral px | train2与冻结train3模型最大折RMS变化 affine / spectral px |
|---|---:|---:|---:|
| 1222 | 0.2442 / 0.2469 | 0.2442 / 0.2470 | 0.00111 / 0.00091 |
| 0319 | 0.2665 / 0.2825 | 0.2772 / 0.2980 | 0.01282 / 0.01041 |
| 0524 | 0.4171 / 0.4333 | 0.4028 / 0.4180 | 0.00681 / 0.00123 |
| 0526 | 0.2782 / 0.2813 | 0.2767 / 0.2820 | 0.01318 / 0.00707 |
| 0526_2 | 0.2588 / 0.2618 | 0.2588 / 0.2619 | 0.00220 / 0.00184 |

预测全局格相对曝光留出较稳定，不代表单格proxy残差同样小，也不证明global affine已经解释所有局部变化。频谱basis对这套circle proxy的误差各源略大于自由affine，不据此判定物理basis谁更准确。资格/分布变化可以移动拟合，0319/0526尤其有较多高曝光饱和损失。

留出范围必须明确：测试曝光不进入该折聚合、权重和affine/translation拟合；**存量savedideal身份与固定频谱basis来自既有White资产**，可能包含测试曝光。因此它是条件于固定身份/basis的留出，不是整条White/MLA前端无泄漏标定。空间模型的测试目标同样是当前观察器proxy，没有第三方真实中心参考。

## 合成反例：多曝光不能消除共享偏差

复用E40已知父孔径中心的12×12像素面积积分模型，包括3×3邻近9px格距瞳像、0.22px blur。三类disk/gradient/cat_eye各81个pixelphase×4曝光缩放，共324观察/类，现役indexedNCC+circle全324/324合格，≥2曝光聚合全81/81合格。

| 合成模型 | 单曝光NCC/circle对父中心RMS px | 多曝光中位聚合RMS px | 聚合radialMAD中位 px |
|---|---:|---:|---:|
| disk | 0.16086 | 0.16086 | 1.21e−8 |
| gradient | 0.32695 | 0.32695 | 1.22e−8 |
| cat_eye | 0.85188 | 0.85188 | 1.21e−8 |

无噪声的曝光强度缩放不改变共享像素相位/裁切形状偏差。MAD几乎为0、NCC/circle跨曝光高度一致，也可能对父中心仍偏0.85px；因此不能用“高重复性＋高质量权重”认证中心正确。合成的真实父孔径中心、裁切面积/亮度质心与circle proxy本来就是不同对象。

组件锚点：每个合成有效观察重新调用原`fit_circle_algebraic`，中心逐值差为0；已知affine参数恢复max1.78e−14，固定basis/translation恢复0且basis改变0；float32 YX导出的坐标舍入max3.42e−6rawpx。精确恢复锚点检验接口/单位/坐标，不是验证现实光学准确度。

## 工程解释与交付

多曝光有两个价值：增加在暗端/饱和互补下的有效格覆盖，并使全局模型对异常曝光位置更稳健。它的边界也清楚：共同观察器偏差不会被中位/MAD/NCC质量自动纠正，现役NCC整数coarse的相位/峰选择仍在。场景评价需保持独立，不能从White proxy0.24–0.43px残差直接换算mm精度；不得将不同目标的E40halo结果当本轨circle精度对照。

10张候选相对savedideal的整格坐标RMS变化约0.006–0.149px，这是定义变化，不是精度。两候选均保留，不按White proxy略好或场景成绩择优。原始White/RAW、生产数组/平场、父库、通用runner和canonical文档全部只读。

交付：

- `exposure/candidate_index.json`：五源两name、全格原生YX0路径、SHA-256与metadata。
- `v2_nms9/<date>/metadata.json`、`observations.npz`、`aggregation.npz`、`aggregate_cells.csv`：逐曝光NCC/整数coarse/circle/资格、逐格聚合/质量、全格模型参数、生成耗时。
- 每源`validation.json`：空间5折、曝光LOO、全部同/变整数峰重复性与共同分母、冻结数组核验。
- `v2_nms9/delivery_tables.json`及`coverage.csv/repeatability.csv/proxy_fits.csv`：报告机器表。
- `synthetic/summary.json`及逐phase/exposure/aggregate CSV：合成完整分母与共享偏差反例。
- `exposure_quality_and_repeatability.png`、`candidate_displacement_from_savedideal.png`、`synthetic_shared_bias.png`：已目检。
- 新主脚本`scripts/calibration_validation/mla_exposure_components_e41.py`；仅派生表/绘图的`v2_nms9/postprocess.py`。冻结之后`--phase validate`只读数组补metadata，重新生成会拒绝覆盖。

正式图像/角点/深度评价由根代理执行；本轨不读取或复述其尚未独立核验的分数。
