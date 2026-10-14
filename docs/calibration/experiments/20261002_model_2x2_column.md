# 模型列(prefield完整2×2,D阶段二)

日期：2026-10-02。家族：1222(6500万9×9)。状态：**已完成(prefield模型列)；图像域折内field与postfield `_interp` 模型列为后续独立实验**。

本实验把 [角点半表(20260930)](20260930_corner_2x2_half_table.md) 缺失的模型观察器列补齐：V6(version_4,last.ckpt)对同一批 44 帧 prefield 栈推理，输出视差在与角点完全相同的 43 帧共同评价集、fold 名册、角点对应、A/C 拟合协议下做双参考交叉评价。只读输入，未改任何生产资产。

## 结论

- **V6与角点prefield总体精度相同、逐点不同。** 1222共同43帧上帧均MAE只差+0.024…+0.034 mm（帧级p 0.63–0.93），逐点预测深度差中位却约2.96–3.00 mm；18–20/43帧模型更好，改善与退化相互抵消。
- **两种观察器在裸视差层基本一致**：逐帧视差图中位偏移+0.0096 px/步，Pearson 0.94–0.999。
- **参考分歧在模型列上等量复现。** 对角线恒胜；视场左右不对称随参考配对整体翻向、两观察器幅度几乎一致，指向参考链（或视场相关系统差）。±6.9 mm偏差的复现则是恒等式的结果（同一预测对两参考的残差之差等于参考之差），不构成新的因果定位。
- **field收益有实质支持：** 折内校正角点比裸V6低4.65/4.77 mm，36/43帧更好。这次比较同时改变了观察器与校正状态；模型输出本身同样可以校正，见[E11](20261002_model_dspace_correction.md)。

## 输入与协议

- **模型推理(A1003)**:`/home/disk1/LFdisp/exps/V6Pretrain/version_4`,ckpt `checkpoints/last.ckpt`(SHA256 dbdf8c4d…c52e9)，严格 src 取 `backup/src`、config 取 `backup/configs`。数据 `/home/disk2/realdata/20251222_checkerboard44/`(44 个 prefield 栈 + coef.mat + iniCamPose.mat 拷自 20251222_81_photo + `checkerboard44_prefield.txt` 44 行；缺 00004，帧号 00002…00046)。新配置 `backup/configs/evaluation/checkerboard44_prefield.yaml`(real_dense9x9,file_suffix: null，仅 DispMAE)。命令：

  ```bash
  ~/miniconda3/envs/LFdisp/bin/python src/eval.py --logs_dir <version_4> \
    --eval_config checkerboard44_prefield --checkpoint last --device 0 \
    --save_path <version_4>/eval_checkerboard44_prefield --force
  ```

  44/44 npz 全部有限值，1.77it/s。npz 回传 `tmp/calibration/20261002_model_2x2_column/npz_prefield/`。

- **模型视差语义**(`backup/src` 确认，勿重推）:`dispnetv6.py` 输出 `pred_disp`(768×1024 float32)，单位 px/相邻视角步(9×9网格步)，warp 约定 `src_xy = xy − disp·(du,dv)`，与 coef.mat 的 legacy 符号一致；转 MATLAB 符号取 `D = −pred_disp`。在角点中心视角 xy 处双线性采样得逐角点模型 D。
- **评价协议**：与半表逐条相同——43 帧共同集(00028 角点检测被拒，计缺失，覆盖率分母保留 44)、`extrinsic_verified/models.json` fold 名册、88 角点、仅训练帧拟合 D=a/z+c(soft_l1，深度门 [1000,2600]mm),ẑ=a/(D−c)，双参考(PnP/SL）交叉评价。角点侧观察者列直接复用半表 parquet（序校验 max|diff|=0.0)。
- **复跑**:`'C:\Users\Admin\.conda\envs\soap\python.exe' scripts/calibration_validation/common/model_2x2_column.py`(约 3s，读 npz + 半表 parquet)。

## 复现锚点

| 锚点 | 结果 |
| --- | --- |
| 参考链复现（逐帧相等测试 MAE) | 6.983 mm ✓（同半表） |
| 视差实现 vs 生产 mat | max\|diff\|=1.8e-15 ✓ |
| 角点配对距离 | max/median 0.000 px ✓ |
| parquet 序校验 | 0.0 ✓ |
| **pointboard 复现锚（A1003)** | 同配置重跑 `real81_pointboard_nomesh` + last.ckpt,pred_disp 与现存 `eval_last/pointboard` npz **逐值 max\|diff\|=0.0**——推理链路与既有评估一致 |
| **模型 vs 角点 D 一致性** | 逐帧视差图中位偏移：43 帧中位 **+0.0096 px/步**，最差帧 00005 +0.0775；逐帧 Pearson 0.94–0.999(>0.99 居多）。两者在裸视差层基本一致，差异随深度序列由正转零 |

## 交叉评价主表(43帧×88角点，留出 MAE mm / 斜率 mm/m)

| 组合 | eval PnP | eval SL |
| --- | --- | --- |
| **模型 prefield × PnP** | **12.515** / −3.28 | 13.951 / −13.55(bias −6.90) |
| **模型 prefield × SL** | 13.845 / +7.31(bias +6.91) | **12.642** / −3.06 |
| （对照）角点 prefield × PnP | 12.481 / −4.47 | 14.052 / −14.73 |
| （对照）角点 prefield × SL | 13.785 / +6.09 | 12.617 / −4.27 |

n=3784/格。模型拟合 a_legacy≈16552(PnP)/16487(SL)、c_legacy≈−8.355/−8.289——PnP−SL 的 a 分裂方向与角点侧一致。模型 p95 29.0–33.6mm，逐帧 MAE 中位 11.58(train pnp)。

结构结论：

1. **模型与角点 prefield 的总体 MAE 接近，但不是逐点等价**：帧均值差 +0.024…+0.034mm，而两者预测深度的逐点绝对差中位 2.96–3.00mm，绝对误差之差的绝对值中位 2.72–2.76mm；帧级 18–20/43 帧模型更好、其余角点更好——改善与退化大致抵消，才使总体 MAE 接近。稳妥结论是：**在1222这43帧棋盘角点上两者总体MAE接近，空间校正值得继续验证**。
2. **对角线恒胜在模型列同样成立**(12.515<13.845;12.642<13.951)。
3. **跨参考 ±6.9mm 符号化 bias 与翻号斜率在模型列复现**——注意这不是新增的因果定位：同一预测对两参考的残差之差本来就等于两参考之差。它支持"该现象不是某个角点实现独有"，但不能排除两种观察器共同的偏差。

## 同帧配对误差差值（|dz| 模型 − 对照，负=模型更小）

| 对照 | 组合(train/eval) | 差值中位 (mm) | \|差值\|中位 (mm) | \|Δ预测深度\|中位 (mm) | 帧均MAE差 (mm) | 模型帧胜 | 帧级Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 角点 prefield | pnp / pnp | −0.052 | 2.720 | 2.957 | +0.034 | 19/43 | 0.73 |
| 角点 prefield | pnp / sl | −0.131 | 2.714 | 2.957 | +0.101 | 18/43 | 0.93 |
| 角点 prefield | sl / pnp | −0.021 | 2.757 | 2.996 | +0.060 | 20/43 | 0.63 |
| 角点 prefield | sl / sl | −0.024 | 2.755 | 2.996 | +0.024 | 18/43 | 0.72 |
| 角点折内D空间校正 | pnp / pnp | +4.293 | 6.743 | 9.599 | +4.649 | 7/43 | 3.4e-9 |
| 角点折内D空间校正 | pnp / sl | +3.726 | 7.478 | 9.599 | +3.370 | 9/43 | 4.8e-4 |
| 角点折内D空间校正 | sl / pnp | +3.911 | 7.337 | 9.670 | +4.395 | 8/43 | 2.6e-6 |
| 角点折内D空间校正 | sl / sl | +4.336 | 6.831 | 9.670 | +4.767 | 7/43 | 2.3e-9 |

2026-10-12更正：上表角点prefield、pnp/sl格的帧均MAE差原写+0.101mm，按本表“模型−对照”定义应为−0.101mm（源diff_mean=−0.101387，亦等于13.951−14.052）。保留原值以记录修订；幅度、胜帧和帧级p=0.93不变，不改变总体MAE接近但不逐点等价的结论。

统计口径说明：逐点样本（3784角点）聚集在同一批43帧内，逐点Wilcoxon的p值（旧版报告的1e-153量级）**不能当作实验级显著性**，本版以效应量（mm、帧胜场）与帧级检验（n=43）为准。旧表"差值中位接近零"的正确解读是改善与退化大致抵消，而非逐点差异≈0：对角点prefield，|差值|中位约2.7mm、预测深度逐点差中位约3.0mm，帧级无显著差异（p 0.63–0.93）。

解读：**field方向的收益有实质支持**——模型prefield比带折内D空间校正的角点帧均MAE高4.65(PnP同参考)/4.77mm(SL同参考)，校正角点在36/43帧更好，帧级p≤5e-4。本次比较同时改变了观察器与校正状态，所以这4.65/4.77mm是两者合计；要测模型自身的校正收益，需直接对模型输出加校正——随后的[E11](20261002_model_dspace_correction.md)做了，模型输出同样可校正到校正角点水平。

## 双参考排名（两榜，MAE mm)

eval_pnp 榜：postfield现役资产（泄漏诊断） 7.05 < 角点折内D空间校正×pnp 7.87 < 角点折内D空间校正×sl 9.45 < 角点prefield×pnp 12.48 < **模型×pnp 12.51** < 角点prefield×sl 13.79 < **模型×sl 13.84**。

eval_sl 榜：postfield现役资产（泄漏诊断） 7.05 < 角点折内D空间校正×sl 7.87 < 角点折内D空间校正×pnp 10.58 < 角点prefield×sl 12.62 < **模型×sl 12.64** < **模型×pnp 13.95** < 角点prefield×pnp 14.05。

注意：**固定组合的排名随评价参考变化**，不能说两榜一致无翻转（例如模型×pnp 在 eval_pnp 榜第5、eval_sl 榜第6；角点prefield×sl 在两榜的位置同样互换）。两榜中稳定成立的是：折内D空间校正角点行总体领先（对角7.87，交叉9.45/10.58)，模型prefield行与对应角点prefield行总体接近且相邻（差0.02–0.10mm)，泄漏诊断行最低。泄漏诊断行仅作对照，不与折内协议直接相减。

## 分组结果

深度三等（g0近→g2远),eval_pnp 对角：模型 11.33 / 13.01 / 13.20;eval_sl 对角：11.30 / 13.21 / 13.42——远段(g2）误差最大，与角点侧同构。视场 x 三等出现**随 train/eval 参考配对翻向的不对称**:

| 组合 | 左 | 中 | 右 |
| --- | --- | --- | --- |
| 模型 train pnp, eval sl | 20.34 | 11.24 | 10.27 |
| 模型 train sl, eval pnp | 10.25 | 9.76 | 21.53 |
| 角点 prefield train pnp, eval sl | 19.8 | 11.9 | 10.5 |
| 角点 prefield train sl, eval pnp | 10.5 | 10.2 | 20.6 |

左右不对称随参考配对整体翻向，且模型与角点幅度几乎一致——指向参考链（或视场相关系统差），不属于观察器。

## 00028 annex（模型独有）

00028 角点检测被拒（79点）但模型可推理；用参考链角点 xy 直接采样，79 角点：MAE 8.26–20.61mm,bias +0.96…+20.6mm；单板单深度"斜率"933–1092 mm/m 无物理意义，仅描述。annex 不并入 43 帧共同集统计。覆盖率分母：模型 44/44，角点 43/44。

## 产物与图

- 脚本：[model_2x2_column.py](D:/BBNC/LF_calibration_v2/scripts/calibration_validation/common/model_2x2_column.py:1)；产物 `tmp/calibration/20261002_model_2x2_column/`(summary.json、per_corner_model.parquet、per_frame_model.csv、model_vs_corner_D_sanity.csv)。
- 远端会话产物（非生产）：数据目录、eval 配置、`eval_cb44_pilot/`、`eval_sanity_pb_last/`、`eval_checkerboard44_prefield/`(A1003,/home/disk1 98%、/home/disk2 99% 满，后续注意清理)。

| 图 | 内容 |
| --- | --- |
| [model_cross_eval_dz_vs_z.png](20261002_model_2x2_column/model_cross_eval_dz_vs_z.png) | 模型四组合 dz–z 散点与拟合线 |
| [paired_absdiff.png](20261002_model_2x2_column/paired_absdiff.png) | 同帧配对 \|dz\| 差值分布 |
| [rankings.png](20261002_model_2x2_column/rankings.png) | 双参考排名 |
| [model_vs_corner_D.png](20261002_model_2x2_column/model_vs_corner_D.png) | 模型 vs 角点逐帧视差一致性 |

## 边界与不宣判

- **不宣判 K、板尺或 SL-Z 谁更准确**(C包一阶等价）；排名与差值如实报告，不设"带内不判优劣"门槛。±1%fx 量级参照（≈10mm/m）仅作数量级解读。
- 模型列只有 prefield。本表不能单独回答“V6是否学到field”，因为观察器与校正状态同时改变；直接对模型输出加校正的检验见E11（模型输出域折内D空间校正，无需再次推理），图像域折内field见E12。折内D空间校正不与现役 `_interp` 资产合并解读。
- 逐点样本聚集于43帧内，统计结论以效应量与帧级（n=43）检验为准。
- 模型推理用 last.ckpt 与 pointboard 评估锚定；best.ckpt 未用于本表。
- 00028 annex 仅描述性；参考链角点 xy 直接采样与观察者检测的差异（若有）不影响主表。

## 下一步

1. ~~模型输出域折内D空间校正：迁移角点校正包与模型自拟合两条线，检验空间残差是否共享、模型是否仍有同量级可校正误差（不设7.9mm为必达目标）。~~ **已完成(2026-10-02,E11)**,见[模型输出域D空间校正实验](20261002_model_dspace_correction.md):残差共享(迁移即达角点dspace水平),模型自拟合进一步到6.9mm。
2. ~~图像域折内 field × 模型输出：原始输入/同流程零位移重采样/训练折内非零field三组，双方同一图像变换、各自仅训练折拟合A/C；先小批核对位移方向、中心视角与角点对应。~~ **已完成并经严格复核(2026-10-04,E12)**，见[图像域field三组对照](20261004_image_domain_field.md)：收益迁移到输入端且更大，严格版模型对角5.77/5.71mm，角点同步受益7.2mm。
3. 参考分歧（常数+斜率+FOV不对称）仍为下一优先级研究对象。
