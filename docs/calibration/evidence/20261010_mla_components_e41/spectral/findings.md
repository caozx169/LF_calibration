# E41：频谱组件与现役 NCC / circle 的三项对照

五个独立 White 源已生成三套完整格，正式入口 `candidate_index.json` 只引用 `*_v2.npy`；1031 复用 1222。所有候选在场景评分前固定，未写回生产。原生坐标为 YX0，格尺寸、行列身份和翻转约定均保持现有资产定义。

## 实验构造

每批固定取 saved ideal 第3至倒数第4行/列范围中的61×81个格元，共4941身份。White slope 原值用于整幅 NCC，模板为现役9×9半径4圆，threshold=0.5；局部取峰包含完整9×9 NMS halo，因此与整图NMS相同。每身份只选择离种子最近且距离≤4 raw px 的已有峰，然后运行原生产 `fit_circle_algebraic` 的circle11。失败不回填种子；最终完整格由声明的全局模型生成，不表示每个格元都有实际观测。

三项候选：

1. `ncc_circle_affine_current`：saved ideal种子，原NCC/circle，普通无权重affine。控制重新标定与抽样差异。
2. `spectral_seed_circle_current`：仅种子换为E40冻结频谱格，其余相同。
3. `spectral_basis_circle_current`：与第1项完全相同的中心观测和valid mask；固定E40频谱basis，仅对所有有效中心的平移残差取均值。

没有依据White拟合残差或场景成绩优选其中一项，也没有以光学真值误差解释circle观测残差。

## 最重要结果：频谱种子没有改变粗定位

| White源 | 共同粗峰 / 不同粗峰 | control有效 / spectral种子有效 | 全格对saved ideal中位位移：control / spectral seed / fixed basis，raw px |
|---|---:|---:|---:|
| 1222 | 4941 / 0 | 4941 / 4941 | 0.00293 / 0.00293 / 0.03122 |
| 0319 | 4941 / 0 | 4941 / 4941 | 0.00189 / 0.00189 / 0.08485 |
| 0524 | 4867 / 0 | 4867 / 4865 | 0.00369 / 0.00261 / 0.11473 |
| 0526 | 4941 / 0 | 4941 / 4941 | 0.00519 / 0.00519 / 0.03805 |
| 0526_2 | 4941 / 0 | 4941 / 4941 | 0.00712 / 0.00712 / 0.03357 |

四批的control与spectral-seed完整NPY逐值相同。0524共同4865个有效中心也逐值相同；种子变化只使两个原本有效中心的身份半径资格失败，导致微小affine差异。其格身份为(row344,col18)和(row364,col26)：原seed距为3.906/3.891 px，频谱seed距为4.134/4.087 px。该差异不是定位改善，也不能用更小拟合残差判断种子更好。

fixed-basis分支改变格距/方向，同时共享control所有中心与资格，因而是本轮隔离频谱周期作用的主要对照。它对White circle的残差RMS稍增：1222 0.246→0.248、0319 0.267→0.284、0524 0.419→0.443、0526 0.281→0.284、0526_2 0.258→0.261 raw px；这只表示与同一image-defined circle观测的一致程度。

0524 control失格74项：72项无过阈值NCC峰、2项无身份半径内峰；spectral种子失格76项。其余四批4941/4941有效。完整原因与每个格元valid/coarse/center均保存在观测NPZ。

## 验证

- 两种seed的五批全部实际粗峰，与真正完整9×9 NMS邻域最大值零矛盾。
- 每批每种观测独立抽取132–134个circle窗口，直接重跑原生产函数；总共1336次，XY最大差均为0.0 px。
- 所有有效中心反算最近整数格身份，十组均无身份混淆。
- 15个完整格形状与saved ideal相同、全部finite、由metadata系数重建逐值相同；fixed basis与冻结E40 basis的差为0.0。
- 已知数值affine / fixed-basis恢复系数误差分别4.64e−13 / 2.56e−13。
- 已知微像位移的四个circle11案例与直接生产函数逐值吻合；软圆图像的中心估计偏差可达0.152 px，明确保留为方法边界。
- 已知1240格周期图像全部有效、零身份错误；定位误差中位0.0927 px，拟合整格误差RMS0.0774 px。该例不构成真实相机定位精度承诺。

初批使用局部3×3 NMS，随后父库增加完整9×9 halo。已重新启动进程实际重算所有五批；两种定位的coarse、center与mask，以及15个全格均与初批逐值相同。初批数组/metadata保留为obsolete pilot，不在正式候选索引。

每源共享整图NCC耗时0.24–0.81 s，两次4941点细化各约0.53–0.59 s，总计约1.53–2.31 s。这是当前机器、已有slope输入、固定抽样的有界重新标定耗时，不与全量生产任务冒充等工作量速度比较。

## 产物

- 实现：`scripts/calibration_validation/mla_spectral_components_e41.py`，只调用父库，不修改父库或生产源。
- 入口：`candidate_index.json`；五批各三项 `_v2.npy` 与metadata。
- 观测：`{dataset}_observations_v2.npz`，包含固定row/col、两种seed/coarse/center/valid及原因。
- 汇总：`summary.json`、每批summary、`candidate_summary.csv`。
- 验证：`synthetic_validation.json`、`validation.json`。
- 图：`components_summary.png`。

原始数据、现役MLA资产和K/T未修改。候选的真实RAW几何与重新标K/T评价由主任务独立执行，不从本报告的White拟合指标直接决定上线。
