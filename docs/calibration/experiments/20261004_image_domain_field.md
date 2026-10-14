# 图像域折内field三组对照(E12,严格复核版)

日期：2026-10-04（初版与严格复核同日完成）。家族：1222(6500万9×9)。状态：**已完成（严格复核确认，数值以严格版为准）**。紧接 [E11 输出域校正](20261002_model_dspace_correction.md)，回答：**输出域D空间校正的收益能否迁移到模型输入端（图像域）**。四组图像 × 两个观察器（V6模型、棋盘角点），沿用 E09–E11 协议主体（43帧共同评价集、44帧覆盖分母、五折名册、双参考交叉评价）。统计单位＝独立帧(n=43)，逐点相关样本不作实验级显著性。

## 结论

- **field收益能迁移到输入端，而且更大。** 图像域field让V6对角MAE 12.5→5.768/5.713 mm（41/43帧，帧级p≈1e-12），比输出域最好的6.811 mm再低约1.0–1.1 mm；角点观察器同步受益到约7.2 mm。直接修输入，多视角匹配就在一致的几何上进行，优于事后修聚合输出。
- **两个参考分支相差<0.15 mm，收益跨深度与视场普遍存在**（模型pnp/pnp近→远11.3/13.0/13.2→4.7/6.7/6.0 mm）。
- **严格复核没有改变结论。** 去掉跨折field依赖后，与初版的差异帧级未检出（16格p=0.21–1.0，帧均差−0.07~+0.08 mm）。
- **field不碰参考分歧。** 交叉格仍8.1–10.0 mm，对角斜率没有改善（−3.3→−4.5 mm/m）。收益归于“非零位移＋伴随的重采样”整体，位移与插值平滑在本设计里分不开。

## 复核状态与修订记录

- **2026-10-04 初版**：完成三组对照；当日复核发现 **A/C 拟合存在跨折field依赖**——折 f 的曲线拟合所用训练帧按各训练帧自身折的field(field_g,g≠f）扭曲，而非评价折的 field_f；且 field_g 的拟合集包含折 f 的测试帧观测。训练/测试不在同一field下，训练侧输入依赖评价折。初版数字标记"待严格复核"保留（见"原协议记录"节）。
- **2026-10-04 严格复核**：按评价折生成同一field下的训练/测试输入（344个训练侧warp栈），补齐训练侧模型推理（A1003,10组）与角点检测（MATLAB,10组344/344有效），重新拟合A/C并重算全部指标。**结果：严格−原协议差异在帧级未检出（16格 Wilcoxon p=0.21–1.0，帧均差 −0.07~+0.08mm）**——跨折依赖对本数据集的数值影响小于帧级分辨力，初版定性结论全部成立，数值以本版为准。

## 三组与构造

| 组 | 内容 | 作用 |
| --- | --- | --- |
| `raw` | 原始 prefield 栈（模型npz复用 [E10](20261002_model_2x2_column.md) 缓存；角点＝生产 `impts2d_valid`) | 基线 |
| `zero` | 零位移重采样：与非零field**完全相同的读写、uint8 roundtrip、bicubic grid_sample、border边界**流程，位移置零 | 恒等控制（只验证重采样流程；**不能**声称隔离了非零组亚像素插值的平滑影响） |
| `field_pnp` / `field_sl` | 训练折内非零field：该折角点dspace偏移(`fit_trainfold_field`，同E11角点包）经**最小位移候选构造**转为逐视角二维位移：`F[...,v] = −off_v·(du,dv)`，中心视角不动 | 处理组 |

field 只含37个角点视角（V6实际推理用的9视角十字 ⊂ 37，未覆盖视角原样保留，同生产 `run_apply_fieldoffset.py`);warp 语义逐项复刻生产实现（4×3块场→bilinear上采样 align_corners=False→`corrected(y,x)=input(y−shift)`→grid_sample bicubic/border/align_corners=True→uint8回写）。逐折位移量级：max 0.64–0.87 px、median ≈0.12 px(**亚像素**，插值平滑属于处理的一部分）。**最小位移构造是候选方法，不是已识别的真实光学畸变**；D空间标量本就不能唯一确定二维位移。PnP/SL 两参考各拟合一套field，作为两个独立分支记录，未混用。

**严格协议（2026-10-04)**：对每个评价折 f 与分支 b，折 f 的**训练帧也用 F_b[f] 扭曲**（与折 f 测试帧同一field),344个训练侧栈（35/34/34/34/35×2分支）经 V6 重推理与 MATLAB 重检测；A/C 每（组×观察器×训练参考×折）只在该折**同field训练输入**上拟合（普通曲线 D=a/z+c，不做输出域校正）；测试输入与初版相同（折 f 测试帧按 F_b[f] 扭曲,field_f 未接触该帧）。

## 锚点（全部通过）

- 零组44帧逐像素恒等；zero vs raw 模型输出逐位相同（max|Δdisp|=0)。
- raw 组重检测与生产 `impts2d_valid`：有效集完全一致（43/44,00028 invalid)，点位 max|diff|=0.0。
- 严格训练侧：10组检测 344/344 帧全部有效；抽查同帧 strict-warp(field_f）与原warp(field_g）图像差异符合两套field之差，中心页不变。
- 参考链 6.983mm、视差实现 1.8e-15、配对 0.000px；严格版 raw/zero 行与原 E12 汇总逐值一致（max|diff|=0.0)。
- 严格−原协议 field 行：帧级 Wilcoxon p=0.21–1.0(16格，未检出差异）。

## 留出 MAE(mm) 主表（严格版，权威；列序 pnp/pnp, pnp/sl, sl/pnp, sl/sl)

| 观察器 | 组 | pnp/pnp | pnp/sl | sl/pnp | sl/sl |
| --- | --- | --- | --- | --- | --- |
| 模型 | raw | 12.515 | 13.951 | 13.845 | 12.642 |
| 模型 | zero | 12.515 | 13.951 | 13.845 | 12.642 |
| 模型 | field_pnp | **5.768** | 8.834 | 8.140 | **5.713** |
| 模型 | field_sl | **5.764** | 8.780 | 8.152 | **5.700** |
| 角点 | raw | 12.481 | 14.052 | 13.785 | 12.617 |
| 角点 | zero | 12.481 | 14.052 | 13.785 | 12.617 |
| 角点 | field_pnp | 7.197 | 10.039 | 8.950 | 7.170 |
| 角点 | field_sl | 7.189 | 10.021 | 8.974 | 7.156 |

各组检测覆盖完全相同（43/43帧、逐格 n=3784 角点），固定共同mask比较与主表逐值一致（summary.json `common_mask_results`)。

## 帧级对照（严格版，n=43;field − zero)

| 观察器 | 组合 | 帧均MAE差 | 帧中位差 | 胜场 | 帧级Wilcoxon p |
| --- | --- | --- | --- | --- | --- |
| 模型 f_pnp | pnp/pnp | −6.747 | −6.309 | 41/43 | 1.1e-12 |
| 模型 f_pnp | sl/sl | −6.929 | −6.586 | 41/43 | 1.1e-12 |
| 模型 f_pnp | pnp/eval_sl（交叉） | −5.117 | −6.506 | 35/43 | 6.4e-05 |
| 模型 f_pnp | sl/eval_pnp（交叉） | −5.705 | −5.023 | 40/43 | 5.6e-09 |
| 角点 f_pnp | pnp/pnp | −5.285 | −4.907 | 37/43 | 1.3e-09 |
| 角点 f_pnp | sl/sl | −5.447 | −4.921 | 37/43 | 6.3e-10 |

field_sl 各格与 field_pnp 相差 <0.15mm。逐点三量（分开命名，模型 f_pnp pnp/pnp)：逐点误差差值中位数 −5.935mm、误差差值绝对值中位数 7.081mm、预测深度绝对差中位数 10.695mm——改善大且非逐点等价。严格版 field 组内模型对角 MAE 比角点低约 1.4mm（帧级 p≈2e-5，原始组未检出差异 p=0.6–0.9)。完整表见 `eval_strict/summary.json compares`。

## 与输出域（E11）对比（严格版，模型对角 pnp/pnp · sl/sl)

| 方法 | MAE (mm) |
| --- | --- |
| 输出域 transfer 整包（E11) | 7.659 · 7.670 |
| 输出域 A2=角点field+模型A/C重拟（E11) | 6.811 · 6.817 |
| 输出域 own(E11) | 6.917 · 6.904 |
| **图像域 field_pnp/f_sl（严格版）** | **5.768/5.764 · 5.713/5.700** |
| （参照）角点 dspace_infold(E09) | 7.866 · 7.875 |
| （参照）角点图像域 field（严格版） | 7.197 · 7.170 |

## 原协议记录（2026-10-04 初版，含跨折field依赖；保留供审计，不作结论引用）

模型 field_pnp 5.806 | 8.900 | 8.104 | 5.745;field_sl 5.799 | 8.844 | 8.115 | 5.730。角点 field_pnp 7.200 | 10.064 | 8.918 | 7.173;field_sl 7.188 | 10.041 | 8.943 | 7.153。与严格版最大逐格差 0.07mm；帧级严格−原协议 p=0.21–1.0。初版汇总保留在 `eval/summary.json` 与 `eval/per_frame.csv`。

## 结论（严格复核确认；限当前数据/协议/参考）

1. **输出域空间校正收益能迁移到图像域，且更大**：模型对角 12.5→5.7–5.8mm,41/43帧改善（帧级 p≈1e-12)，比输出域最好（E11 A2,6.81mm）再低约1.0–1.1mm；角点观察器同步受益（→7.2mm)。与"field 是图像层面的共享空间结构"一致；直接修输入让多视角匹配在一致几何上进行，优于事后修聚合输出。
2. **两个参考下都保持**:field_pnp 与 field_sl 相差 <0.15mm，对角/交叉格全部改善（交叉格 35–40/43帧）。
3. **跨深度与视场普遍存在**：深度三组（近→远）模型 pnp/pnp 由 11.3/13.0/13.2 降到 4.7/6.7/6.0mm;x 向三组同步改善（5.1/5.6/6.7mm);2/43帧例外。
4. **变化来源分解**：零位移组验证的是恒等重采样流程本身（图像、模型输出、检测点全部逐位相同，检测覆盖零损失）；它**不能**隔离非零组亚像素 bicubic 重采样必然伴随的平滑影响。收益应归因于"非零位移+其伴随的重采样"这一整体处理，本三组设计内无法进一步分离位移与平滑各自的贡献，也不能分离"模型内部响应"与"几何一致性"——本实验不能判定网络是否"学到/没学到 field"。
5. **工程用途**：图像域field收益更大且对模型与角点观察器同时生效，适合作为预处理；输出域D校正（E11）无需重推理、可在已有预测上事后快速应用，收益略小。两者不天然等价（严格版对角差约1.0mm)。

## 边界与负结果

- 交叉参考格仍 8.1–10.0mm(vs 对角 5.7–7.2)。交叉格残差＝两参考间的系统性分歧（常数 ±6.6–7.2mm 与翻号距离斜率）＋拟合对训练参考的吸收，**其物理来源（K/板尺/SL/参考链任一侧）未定位**，不能记为"参考链误差项"；空间field不触及该分歧，对角 slope 未见改善（模型 pnp/pnp −3.3→−4.5 mm/m)。
- 亚像素位移经 bicubic 重采样必然引入平滑；零组只验证恒等流程。field 组无失败帧（344/344 训练侧、43/43 测试侧检测有效），平滑未造成可检出的检测/覆盖损失。
- 不宣判 K/板尺/SL 谁更准确；改善不自动外推到其他会话、自然场景或球面评价。

## 产物与复跑

- field构造：[image_domain_field_stacks.py](D:/BBNC/LF_calibration_v2/scripts/calibration_validation/common/image_domain_field_stacks.py:1) → `tmp/calibration/20261004_image_domain_field/fields.npz` + `manifest.json`。
- warp（含严格训练侧 `--strict-train` 模式）:[warp_stacks_remote.py](D:/BBNC/LF_calibration_v2/runs/calibration/20261004_image_domain_field/warp_stacks_remote.py:1)；测试侧栈远端 `/home/disk2/realdata/20251222_cb44_{zero,field_pnp,field_sl}/`，严格训练侧远端 `/home/disk2/realdata/20251222_cb44tr_f{0-4}_{field_pnp,field_sl}/`(10组），本地镜像 `stacks_local/`。
- 检测：[detect_corners_groups.m](D:/BBNC/LF_calibration_v2/runs/calibration/20261004_image_domain_field/detect_corners_groups.m:1)（测试侧）、[detect_corners_strict_train.m](D:/BBNC/LF_calibration_v2/runs/calibration/20261004_image_domain_field/detect_corners_strict_train.m:1)（训练侧，约2.2h)。
- 推理（A1003,V6 version_4 backup/src+configs,last.ckpt):`--eval_config cb44_<g>`（测试侧3组）与 `--eval_config cb44tr_f<f>_<b>`（训练侧10组）;npz 已回传 `tmp/.../npz_<g>/`、`npz_cb44tr_f<f>_<b>/`。
- 评价：初版 [image_domain_field_eval.py](D:/BBNC/LF_calibration_v2/scripts/calibration_validation/common/image_domain_field_eval.py:1) → `eval/`（原协议记录）;**严格版** [image_domain_field_strict_eval.py](D:/BBNC/LF_calibration_v2/scripts/calibration_validation/common/image_domain_field_strict_eval.py:1) → `eval_strict/{summary.json,per_frame.csv}`（权威）。
- 图：[e12_strict_states_mae.png](20261004_image_domain_field/e12_strict_states_mae.png)、[e12_strict_frame_diff_vs_zero.png](20261004_image_domain_field/e12_strict_frame_diff_vs_zero.png)（严格版）;[e12_states_mae.png](20261004_image_domain_field/e12_states_mae.png)、[e12_frame_diff_vs_zero.png](20261004_image_domain_field/e12_frame_diff_vs_zero.png)（初版记录）。
- 远端新增：测试侧3组+训练侧10组 warped 栈（disk2，合计约56GB)+ 13组 eval 输出（disk1);A1003 余量 disk1 149G / disk2 272G（执行前读数）。未删除任何已有数据。

## 下一步

1. **球面/部署评价**：严格结果已确认，图像域field可作为球面实验的**候选处理分支**进入评价——与 raw 对照并列报告，**不直接替换部署标定包**。
2. 两参考间系统性分歧（来源未定位，见"边界与负结果"）是后续研究对象。
3. field 构造目前锚在角点观察器：最小位移假设之外的二维位移构造（如直接拟合逐视角二维场）可作为后续分支。
