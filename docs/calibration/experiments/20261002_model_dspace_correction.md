# 模型输出域折内D空间校正(E11)

日期：2026-10-02，**2026-10-04 修订（补控制变量组 curve_only / transfer_field_refit_model_curve，修正归因表述，见"修订记录")**。家族：1222(6500万9×9)。状态：**已完成**。紧接 [E10 模型列](20261002_model_2x2_column.md)，回答用户提出的待检验假设："V6 未学到 field"需要直接给模型输出加校正才能测。本实验**无需再次推理**，在 E10 已采样的逐角点模型视差上做折内D空间校正，全程沿用 E10 协议(43帧共同集、fold名册、角点对应、仅训练帧拟合、双参考交叉评价)。只读输入，未改生产资产。

## 两个校正变体 + 两个控制组(2026-10-04 补)

| 变体 | 做法 | 回答的问题 |
| --- | --- | --- |
| `model_dspace_transfer` | 角点训练折拟合的 4×3×37 块中位数校正包(与半表同一实现重拟)迁移到模型输出：取36个非中心视角的均值偏移(4×3),D_corr = D_model − off̄[bx,by]，曲线也用角点包的(a,c) | 空间残差结构是否两观察器共享？ |
| `model_dspace_own` | 同一2迭代块中位数方案直接拟合在模型自身训练折D上(每角点单值 → 4×3块，无视角轴)，并用模型自己的校正后D重拟(a,c) | 模型输出自身是否仍带可校正的同量级空间残差？ |
| `curve_only`(控制A1) | 不加空间field，只把角点包的(a,c)应用到原始模型D | A/C匹配单独贡献多少？ |
| `transfer_field_refit_model_curve`(控制A2) | 保持角点训练折field不变(视角均值聚合)，用它校正该折模型训练/测试数据，**只在校正后的模型训练数据上重拟模型A/C** | 保持角点field不变、只匹配A/C，是否已能达到own水平？ |

注意 transfer 迁移的是角点field+角点A/C整包，own 同时改变field与A/C；两者差距不控制变量，不能直接归因于"模型特有空间残差"——这正是补 A1/A2 的原因。聚合依据：角点管线用逐视角校正后的**视角均值**D转深度，因此迁移到单值模型D的等效校正是视角均值偏移。校正目标对着各训练参考拟合，会部分吸收该参考的空间偏差——这是协议固有属性。

## 锚点

角点dspace重拟合应用到角点D后与半表parquet逐角点比较 **max|dz|=0.00e+00**——本实验的角点校正包与 E09 完全一致。参考链 6.983mm、视差实现 1.8e-15 锚点同 E10。偏移量级：角点包视角均值偏移 |off| 中位 0.049–0.059 px/步，模型自拟合 0.067–0.073 px/步（同一量级）。

## 留出 MAE(mm) 主表

| 状态 | train pnp / eval pnp | train pnp / eval sl | train sl / eval pnp | train sl / eval sl |
| --- | --- | --- | --- | --- |
| model_prefield(E10) | 12.515 | 13.951 | 13.845 | 12.642 |
| curve_only(A1) | 12.739 | 13.955 | 14.336 | 12.871 |
| model_dspace_transfer | 7.659 | 9.467 | 10.771 | 7.670 |
| transfer_field_refit_model_curve(A2) | 6.811 | 9.643 | 9.057 | 6.817 |
| model_dspace_own | 6.917 | 9.642 | 9.054 | 6.904 |
| （对照）角点 dspace_infold | 7.866 | 10.581 | 9.450 | 7.875 |

A1/A2 数值与一次独立的外部复算线索(Codex 2026-10-04，未落盘)逐值一致(max|diff|<5e-5mm,记入 summary.json `codex_clue_crosscheck`)；线索仅作复核，非目标值。

## 控制变量分解(对角格，帧级 n=43)

| 步骤 | 组合 | 帧均MAE差 (mm) | 帧中位差 | 胜场 | 帧级p | 解读 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 − prefield | pnp/pnp | +0.224 | −0.025 | 22/43 | 0.19 | 只换角点A/C：未检出改善 |
| A1 − prefield | sl/sl | +0.230 | +0.069 | 20/43 | 0.14 | 同上 |
| transfer − A1 | pnp/pnp | −5.080 | −4.978 | 40/43 | 1.6e-11 | 固定角点A/C，空间field贡献≈5mm |
| transfer − A1 | sl/sl | −5.202 | −4.947 | 42/43 | 3.2e-12 | 同上 |
| A2 − transfer | pnp/pnp | −0.848 | −0.208 | 23/43 | 0.020 | 固定角点field，重拟模型A/C再得≈0.85mm |
| A2 − transfer | sl/sl | −0.852 | −0.204 | 23/43 | 0.018 | 同上 |
| own − A2 | pnp/pnp | +0.106 | −0.068 | 25/43 | 0.52 | **未检出差异** |
| own − A2 | sl/sl | +0.087 | −0.072 | 24/43 | 0.51 | **未检出差异** |

其余帧级对照(含交叉格、对角点dspace）见 summary.json `compares`。

## 帧级配对比较(n=43帧，效应量优先)

| 比较 | 组合(train/eval) | 帧均MAE差 (mm) | 帧中位差 | 胜场 | 帧级Wilcoxon p |
| --- | --- | --- | --- | --- | --- |
| transfer − model_prefield | pnp/pnp | −4.856 | −4.985 | 40/43 | 3.1e-11 |
| transfer − model_prefield | sl/sl | −4.972 | −4.832 | 40/43 | 1.6e-11 |
| own − model_prefield | pnp/pnp | −5.598 | −5.731 | 41/43 | 2.3e-12 |
| own − model_prefield | sl/sl | −5.737 | −5.820 | 41/43 | 1.1e-12 |
| transfer − 角点dspace | pnp/pnp | −0.208 | −0.824 | 29/43 | 0.31 |
| transfer − 角点dspace | sl/sl | −0.205 | −0.788 | 29/43 | 0.32 |
| own − 角点dspace | pnp/pnp | −0.949 | −1.074 | 26/43 | 1.6e-3 |
| own − 角点dspace | sl/sl | −0.970 | −1.048 | 26/43 | 1.5e-3 |
| transfer − 角点dspace | pnp/eval_sl(交叉) | −1.114 | −1.023 | 29/43 | 4.1e-4 |
| transfer − 角点dspace | sl/eval_pnp(交叉) | **+1.321** | +0.805 | 13/43 | 5.4e-3 |
| own − 角点dspace | sl/eval_pnp(交叉) | −0.396 | +0.260 | 19/43 | 0.78 |
| own − model_prefield | pnp/eval_sl(交叉) | −4.309 | −5.473 | 35/43 | 1.9e-5 |
| transfer − model_prefield | pnp/eval_sl(交叉) | −4.484 | −5.545 | 36/43 | 1.6e-6 |
| own − model_prefield | sl/eval_pnp(交叉) | −4.791 | −4.005 | 40/43 | 8.5e-10 |
| transfer − model_prefield | sl/eval_pnp(交叉) | −3.074 | −2.163 | 33/43 | 1.0e-4 |
| own − 角点dspace | pnp/eval_sl(交叉) | −0.939 | −0.733 | 32/43 | 8.6e-5 |

## 结论(2026-10-04 修订版)

1. **空间残差结构在两观察器间共享**：角点训练的校正迁移到模型输出即把对角MAE从12.5/12.6降到7.66/7.67mm,40/43帧改善(帧级p~1e-11)；与角点dspace的7.87/7.87之间**帧级未检出差异**(p=0.31/0.32——不显著不等于证明等效)。
2. **own相对transfer的额外增益可由A/C重拟解释，现有结果不需要"模型特有空间残差"解释**(修订):A2(角点field+模型A/C重拟)对角6.811/6.817mm，与own(6.917/6.904）帧级未检出差异(p=0.51/0.52,24–25/43帧)；贡献分解为：空间field≈5mm(固定角点A/C),A/C重拟≈0.85mm(固定角点field,帧级p≈0.02)，单独换A/C无贡献。模型输出仍有可校正残差成立，但这**不等于证明网络内部学到或没有学到某种field**。
3. **跨参考分歧在对角/交叉格之间仍然存在**：校正后交叉格仍是9.1–10.8mm(vs 对角6.8–7.7)。交叉格高于对角**不等于参考差异完全没有被拟合吸收**——校正对着训练参考拟合，天然偏向对角；两参考分歧本身留待参考链侧研究。
4. ~~唯一反向格：transfer sl/eval_pnp 比角点dspace差1.32mm——迁移包在这个交叉组合上过拟合了角点观察器特有的成分。~~(**2026-10-04撤回**)A2在该格与角点dspace未检出差异(−0.39mm,21/43,p=0.63),transfer整包在该格的劣势主要来自角点A/C与模型D不匹配，而非field过拟合。
5. **适用范围**：所有改善限于1222当前数据、本协议与两个训练参考，不自动外推到其他会话、自然场景或球面评价。

## 修订记录

- 2026-10-04(任务A)：补控制组 curve_only(A1)与 transfer_field_refit_model_curve(A2)，与外部复算线索逐值一致(<5e-5mm)；撤回结论2中"模型输出另有自身可校正成分"的表述与结论4的"迁移包过拟合角点特有成分"归因；"帧级不可区分"统一改为"未检出差异"；补适用范围声明。旧版主表数值不变。

## 产物与复跑

- 代码：[model_dspace_correction.py](D:/BBNC/LF_calibration_v2/scripts/calibration_validation/model_dspace_correction.py:1)(约5s)；产物 `tmp/calibration/20261002_model_dspace_correction/`(summary.json、per_frame_dspace.csv)。
- 图：[dspace_states_mae.png](20261002_model_dspace_correction/dspace_states_mae.png)(五状态双榜)、[frame_diff_vs_prefield.png](20261002_model_dspace_correction/frame_diff_vs_prefield.png)(逐帧改善分布)。

## 边界

- 校正对着各训练参考拟合，对角增益含"吸收该参考空间偏差"成分；交叉评价格因此比对角更诚实，但受两参考分歧主导。
- 不宣判K/板尺/SL；不与现役 `_interp` 资产合并解读；统计以帧级(n=43)为准。
- 模型列仍是 prefield 输入；图像域折内field(原始/零位移重采样/非零field三组)是下一项独立实验。

## 下一步

1. ~~图像域折内field × 模型输出：原始/零位移重采样/训练折内非零field三组对照，先小批核对位移方向、中心视角与角点对应，再扩展全折。~~(**2026-10-04 已完成并经严格复核**，见 [E12 图像域field三组对照](20261004_image_domain_field.md)：收益迁移到输入端且更大，严格版模型对角5.77/5.71mm。)
2. 参考分歧(常数+斜率+FOV不对称)研究不变。
