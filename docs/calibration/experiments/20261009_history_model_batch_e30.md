# E30 — 历史 V6 模型列、强度政策与同点 LK9 对照

日期：2026-10-09。20批434帧主分支、12批221帧归一化诊断及同点比较全部完成；最终数字见[summary_complete.json](../evidence/20261009_history_model_batch/summary_complete.json)。本轮没有拍摄新数据，没有改动原始图像、生产标定包或模型权重。

2026-10-09讨论修订：0319/0524为带用户报告安装问题的旧小面阵支线，本报告保留的是当前模型/跟踪器及4×3标量D场估计的异常记录，不作为空间标定原理或一般作用反例。输入归一化定位为基础兼容性排障，不列为光学标定核心结论。本实验未重跑纹理图像＋SL稠密深度驱动的二维光度field优化。

## 结论先行

1. **输入强度的存储语义是跨历史模型比较的首要控制变量。** 在预先按图像值定义的12批高值float上，共同9页p99.9相对原loader的field态PnP对角MAE在**221/221帧**改善，批内名义配对p均<0.002；非冲突子集188/188帧同向。0820从原loader的33.80→25.75 mm，变为归一化后的17.80→4.63 mm；0802原loader的field显著恶化316.76→381.00 mm，在归一化分支变成38.52→27.49 mm。不能把这些主分支失败直接归为物理相机或网络能力问题。0514共同域为865/880点，覆盖损失保留；不把不同mask的主表均值直接相减。
2. **固定模型的空间校正收益也跨越了历史批次，但依赖命名处理链。** 原loader非冲突17批中，PnP对角格12批检出改善、0802检出恶化、1125/0515_1/0319/0524未检出差异；高值float独立归一化分支的10个非冲突批全部检出field收益。0514/0515_1即使归一化并校正仍余142/95 mm，绝不能称精度已经解决。0319/0524对field的阴性结果在模型列保留。
3. **模型与LK9没有跨家族统一胜负。** 两者同角域、同训练点、同测试点且均使用标量A/C+4×3field时，1222为6.92/6.76 mm(p=0.79)；高值float归一后10个非冲突批中8个field态未检出差异，另两个仅为小幅名义差异（0515_2模型好0.88 mm、0901模型差0.40 mm）。但0319模型37.99 vs LK9 50.87、0526模型22.72 vs36.70 mm；0524与0526_2则模型较差，27.90 vs21.72、8.67 vs7.51 mm。这些是完整处理链的差异；MAE接近也不是逐点等价。
4. **距离覆盖约束同样作用于模型列。** 1222从interleaved5的12.50→6.92 mm变为depth3的13.55→11.36 mm。0514归一化depth3 raw出现35个无效逆解及4358 mm的共同域长尾均值，field为190 mm，但仅6/10帧改善、p=0.084；巨大均值下降不能替代帧级一致性和覆盖检查。该压力测试也改变训练K/D/T，不能把差异独归field或模型。
5. **对角精度与绝对尺度可信度必须分开。** 1025/1126的两参考对角线可到5–13 mm，交叉却仍约531/2144 mm。A/C可以吸收各参考尺度，因此小对角留出误差不能独立认证真实尺度；这两批和legacy同观测支线只作诊断。

![历史模型、归一化与同点LK9](../evidence/20261009_history_model_batch/model_history_overview.png)

以上MAE均为帧内角点平均后再作帧均，单位mm，默认train/eval PnP；完整双参考四格、逐状态尾部和覆盖见下列产物。名义p是探索性统计，多个批次并非独立硬件复现。

## 本实验回答的问题

把 E10–E13 的模型观察器列从1222扩到历史上可绑定原81页栈、五折LF/SL参考名册的全部20批434帧，检验三个可分开评价的问题：固定V6在不同历史输入语义下给出什么；训练折输出域空间校正是否仍有收益；在相同角域、训练角点和测试角点上，V6与固定LK9处理链的差异有多大。模型在A1003运行，所有几何标定和统计在本地soap环境运行。

这里的20批包括17个非名义冲突批次371帧和3个诊断支线63帧，不是20套独立硬件。20241025、20241126保留尺度冲突标签；legacy_tmp的11个输入与20241111同stem视角采样逐值相同，是同观测的参数/可检测点子集，不能算独立复制。

## 17个非名义冲突批次逐批结果

帧均MAE(mm)，train/eval PnP，`raw→输出域field`。每条政策内部使用两状态共同点，政策之间的正式配对另见`comparison_intensity`；`—`为该输入不请求高值float诊断，不是失败。各批使用自己的训练折系数，没有跨批共享field。

| 批次 | 帧 | 原loader | 共同9页p99.9 |
|---|---:|---:|---:|
| 20241013 | 15 | 12.20→8.11 | — |
| 20241111 | 20 | 22.89→15.75 | 14.18→5.92 |
| 20241125 | 14 | 74.08→72.54 | 27.18→17.64 |
| 20250514 | 10 | 1178.58→598.02 | 345.28→142.44 |
| 20250515_1 | 10 | 449.29→433.27 | 203.21→95.18 |
| 20250515_2 | 10 | 60.37→56.82 | 37.65→23.65 |
| 20250802 | 16 | 316.76→381.00 | 38.52→27.49 |
| 20250813 | 15 | 23.69→20.31 | 14.38→7.26 |
| 20250820 | 28 | 33.80→25.75 | 17.80→4.63 |
| 20250901 | 36 | 35.88→29.90 | 23.01→9.45 |
| 20250903 | 29 | 39.54→37.15 | 13.75→6.76 |
| 20251031 | 24 | 15.69→8.21 | — |
| 20251222 | 44 | 12.50→6.92 | — |
| 20260319 | 37 | 39.02→37.99 | — |
| 20260524 | 27 | 27.93→27.90 | — |
| 20260526 | 11 | 36.10→22.72 | — |
| 20260526_2 | 25 | 19.21→8.67 | — |

包含3个诊断支线、双参考对角线、同点LK9和同点强度配对的完整可读表见[tables.md](../evidence/20261009_history_model_batch/tables.md)。该表和`model_summary.csv`均保留帧数、点数、胜场与名义p；所有四格在JSON/CSV中逐项列出。

这不是跨批相机精度榜。相同视差扰动映射到深度约按`Z²/|A|`放大，各批参考链与光学状态也不同；应同时查看[E25几何条件表](../evidence/20261009_historical_corner_expansion/geometry_conditioning.csv)。例如0514/0515_1归一化后模型和LK9都仍有大深度误差，仅凭本表不能把其来源归到某个观察器。

## 输入和模型：明确两个命名政策

- 冻结V6：`/home/disk1/LFdisp/exps/V6Pretrain/version_4/checkpoints/last.ckpt`，源代码来自同实验`backup/src`，实际配置和运行环境保存在`predictions/runtime.json`。FP32，batch1，GPU4，原TF32设置，不训练、不替换权重。
- 固定十字9页：zero-based `[22,31,38,39,40,41,42,49,58]`，对应处理栈中心行/列±1、±2。相同图像送三个重复RGB通道。不由81页标签推断物理硬件必定是9×9，也不由文件名否定上游扫描。
- 主分支`loader_saved`完全沿用原`RealMetaDataset._image_to_tensor`：整数除其dtype最大值，float保留存储单位，非有限像素置零。原函数快照在[real_meta_dataset.py](../evidence/20261009_history_model_batch/source_snapshots/real_meta_dataset.py)。float单位与整数归一并不等价，因此不能把这条处理链的失败直接归为相机质量或网络能力问题。
- 独立候选`stack_p999`预先固定为：当输入为float且全栈最大值>1.5时，用9页所有有限像素的共同99.9分位作一个缩放因子，除后clip到[0,1]，再送同一原loader。不逐视角独立归一，不用深度选择因子。该分支只请求12批221帧；其余213帧没有请求该诊断，不能记作推理失败。
- 原始空间分辨率保留。对407×609、400×608、776×1037、2328×3111等不能满足模型pixel-unshuffle的尺寸，固定在右/下reflect补到32倍数，只在输出端去pad；没有resize或源图裁切。该边界适配是新工程分支，不能称为所有历史栈均原封不动经过旧eval入口。
- 每帧输出保留角点采样和预测分位数。只有1222数字锚保留完整深度前的视差图，避免产生重复的大幅dense输出。角点坐标按MATLAB XY减1后双线性采样，`D_model=-pred_disp`。

强度诊断与原loader主表同时报告，不按测试误差逐批择优拼成一张“最好精度”表。LK9继续采用每页p0.5–p99.5归一到uint8的固定预处理，因此模型/LK9是完整命名处理链的比较，不是仅隔离网络结构的机制实验。

## 几何拟合、共同域和统计

每批复用已审计的`train_radial2/interleaved5`名册。K/D与pixel目标T完全来自该外折训练帧；在同一外折K/D/T下重算训练帧和测试帧的PnP、SL参考。训练角点身份绑定sourceFile/slKey，同帧配对，不从其他帧借检测行。名义板尺寸、板形状及单位使用各批导出，绝不强制所有板都是88角点。

每个训练参考独立拟合`D=A/Z+C`，soft_l1、f_scale=0.3；曲线和field均只使用有限正训练深度。输出域field为4×3块训练残差中位数、两轮更新，每胞至少10个训练角点；不足10点的胞保留零校正，不从测试补齐。块坐标依每帧实际宽高计算，训练胞角点数保存在fits.json，测试点落入训练支持胞的数量在per_frame.csv单列。当前模型field是标量输出视差场，不是生产37视角field，不是图像域扭曲。没有使用测试深度调参，也没有使用E10的特定训练深度门或初始化，因此属于同类简化协议，不冒称E11数值逐值复现。

1. 原loader与p99.9各自的raw/field主表：同帧、同训练参考、两状态和两参考共同有效点；另保留逐状态完整有效域MAE、p95、max、逆解失败和未观测角点数量。
2. 模型/LK9对照：LK使用相同±1、±2的8个非中心视角，至少6/8跟踪有效。两观察器分别拟合自己的标量A/C和4×3field，但使用相同有限训练角点；测试域为模型raw/field与LKraw/field四状态、两参考的共同正深度交集。
3. 两强度政策对照：两政策也使用相同有限训练角点各自拟合，测试域为两政策×raw/field四状态和两参考的共同交集。不能直接把两张不同覆盖主表的均值相减当正式效应量。
4. 只要求逆解有限且正；不裁掉大但有限的深度尾部。不把无效逆解换成别的模型，也不通过删除失败帧改善均值。
5. 帧为统计单位，MAE先在帧内平均再作帧均。Wilcoxon为探索性的名义p；多个批次有共享硬件、共享观测及多重检验，不把角点数当独立实验数。“未检出差异”不等于逐点等价。

还复用同一批模型输出作`depth3`距离留出压力测试。此时K/D/T/A/C/field全部改用该距离折训练帧；无需额外GPU推理。由于参考链也随分折改变，不能把与interleaved5的差异单独归于模型或field。

depth3主分支实际评分427/434帧，归一化分支214/221帧；损失全部来自legacy_tmp的一个折：现存子集只留下4个训练帧，不满足预先固定的至少5训练帧门槛，7个测试帧记入`unscored_frames`和`skipped_folds`。其他19批及17批主复现数据均完整；没有降低门槛来补齐分母。

## 尺度冲突支线：小对角误差不能认证绝对尺度

20241025原loader的field四格为：PnP/PnP 5.255、PnP/SL 531.016、SL/PnP 531.582、SL/SL 6.980 mm。20241126共同p99.9的field四格为：12.549、2144.371、2144.422、6.111 mm。

这两批可以分别很好地拟合各自参考，却完全不能跨参考一致。A/C会吸收各参考的尺度和偏移，因此对角线留出误差小，首先说明处理链能够预测其训练参考，不能独立认证绝对尺度正确。它们保留诊断价值，不加入17批371帧的主复现分母，也不据此判定实物板尺、K或SL中的某个环节有错。

## 数字锚和可逆传输

- 1222 `checkerboard/00002`新推理完整视差图与E10逐值`max|diff|=0.0`；88角点采样值与E10 parquet逐值差0，坐标差0。
- 大幅float NPZ只作一个显式dtype/shape的字节重排+zlib无损编码，不作任何强度或单位转换。全部434个解码视角数组逐字节相同；原始临时输入41.587 GB，传输缓存33.599 GB（十进制），节省19.2%。原临时输入保留。
- 1222锚强制走同一个编码/解码路径后，loader张量SHA一致，完整模型视差图仍与E10逐值0。该锚验证传输实现，不将它包装成历史样本间的精度证据。
- 已知`A/Z+C+4×3field`合成检查恢复深度最大差9.1e−13 mm；全NaN拟合得到显式无效系数，而非换模型。
- 655个主/候选输出全部核对XY、角点行数及native输出尺寸；654个新schema输出核对强度标签/补齐元数据，另1个保留的最初E10 pilot无新增元数据，通过完整视差图尺寸及逐值锚核验，不重写旧NPZ。所有dense预测有限比例为1.0，坐标最大差0、padding不一致0。
- 20批参考链sanity与E25逐值差0；新增distance选项后最初5批20格interleaved MAE回归逐值差0。所有模型、LK及强度配对fits的train/test名单不相交，共同训练点数一致；`n_state_finite+invalid_inverse+missing_model_disparity=n_ref`逐行成立。非正训练深度不进入field，加入零/负深度及恶劣D值的合成不变量检查逐值差0。

1222本轮为44帧，含00028的部分可观察角点；E10/E11主表为43帧。模型前向锚逐值一致，不代表不同帧名册、训练点和校正参数下汇总指标应相同，不能用44帧的新均值宣称模型精度改变。

## 产物和复跑

统一根目录：`tmp/calibration/20261009_history_model_batch/`。

- 主分支：`summary.json`、`model_summary.csv`、`per_frame.csv`、`fits.json`、`per_point/`。
- 强度诊断：`summary_p999.json`（`eval_p999/summary.json`的镜像）、`eval_p999/per_frame.csv`。
- 同点LK9：`comparison/summary.json`与`comparison_p999/summary.json`，各自包含训练点数和测试共同覆盖。
- 同点政策：`comparison_intensity/summary.json`。
- 距离压力：`depth3/summary.json`、`depth3_p999/summary.json`。
- 综合：`summary_complete.json`、`tables.md`、`model_history_overview.png`。
- 远端本轮目录：输入`/home/disk2/calibration_history_20261009/inputs`，输出`/home/disk1/LFdisp/data/experiments/calibration_history_20261009/`。未删除历史资产，未改其他GPU任务。

```powershell
$e30Python = 'C:/Users/Admin/.conda/envs/soap/python.exe'
& $e30Python scripts/calibration_validation/common/history_model_batch.py evaluate
& $e30Python scripts/calibration_validation/common/history_model_batch.py evaluate --prediction-subdir predictions_p999 --report-subdir eval_p999 --datasets 20241111 20241125 20241126 20250514 20250515_1 20250515_2 20250802 20250813 20250820 20250901 20250903 legacy_tmp
& $e30Python scripts/calibration_validation/common/history_model_compare_lk.py --report-subdir comparison
& $e30Python scripts/calibration_validation/common/history_model_compare_lk.py --prediction-subdir predictions_p999 --report-subdir comparison_p999 --datasets 20241111 20241125 20241126 20250514 20250515_1 20250515_2 20250802 20250813 20250820 20250901 20250903 legacy_tmp
& $e30Python scripts/calibration_validation/e30_history_model_batch/history_model_policy_compare.py
& $e30Python scripts/calibration_validation/common/history_model_batch.py evaluate --reference-scheme depth3 --report-subdir depth3
& $e30Python scripts/calibration_validation/common/history_model_batch.py evaluate --reference-scheme depth3 --prediction-subdir predictions_p999 --report-subdir depth3_p999 --datasets 20241111 20241125 20241126 20250514 20250515_1 20250515_2 20250802 20250813 20250820 20250901 20250903 legacy_tmp
& $e30Python scripts/calibration_validation/e30_history_model_batch/history_model_audit.py
& $e30Python scripts/calibration_validation/e30_history_model_batch/history_model_synthesis.py
```

## 适用边界

这张模型表只覆盖能绑定源81页和LF/SL外折参考的20批434帧。其余只有LF/单视角、缺原栈、仅有stored K/D、设备身份不明或没有足够训练折的数据仍由E25及总覆盖账登记；没有把这些资产默默改称“模型已验证”。五折严格隔离的是本轮几何参数拟合，尚未审计冻结checkpoint整个训练谱系，不能据此宣称这434帧对网络均是从未见过的独立场景。

空间校正若在某批有效，结论首先是对当前参考的一致性改善；PnP与SL仍可能共享或存在各自的系统误差。模型/LK9的总体MAE接近也不说明逐点预测相同。所有候选仍为研究分支，未替换生产标定包。
