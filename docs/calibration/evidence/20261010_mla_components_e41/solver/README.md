# E41：真实问题上的稳健线性求解组件复用

**25 个真实 field 问题完成。复用小 Gram 求解的逐问题中位速度比为 3.95×；与原 LSMR 比较，正深度逆解 mask 没有任何变化，最大帧 MAE 差为 1.27e−5 mm。**

新增可选组件 `algorithms/robust_linear.py`，`robust_linear(..., solver="lsmr")` 默认保持原稀疏求解器；`solver="gram"` 或 `fast_robust_linear` 是显式选择。`lsmr_robust_linear` / `fast_robust_linear` 都保持 bridge 的调用签名。E41 runner 已明确导入该组件；E39/E40 的旧主脚本没有被改写。

Gram 后端逐项提取自 E39 的小矩阵正则方程 SVD IRLS，rcond=1e−13。所有后端仍用同一个 componentwise soft-L1（scale 0.3）、最多 15 轮、预测变化 1e−8 停止、相同平方根残差权重，不做样本删除、坐标/参数重标度或隐藏 fallback。默认 LSMR 的 atol/btol=1e−11、conlim=1e12 和迭代上限保持原值。小 Gram 的条件数平方风险仍存在；这次实际验证不说明任何任意病态矩阵都可替换。

## 实际测试协议

脚本 `scripts/calibration_validation/mla_solver_reuse_e41.py` 从 E40 的编码 core9 ideal/current 包恢复五批，每批五折，共 25 个 joint A/C + 8-view 2D 3×4 field 问题。**严格沿用 E40 当时五候选正式共同棋盘训练 mask**，不是 E41 新六候选 mask，也不根据求解器输出改变采样。板/场景的源物理 ID、Z、角页和编码均不变。

每问题分别测两个后端的第一次 warmup，单独记录、不放入正式时间。随后各运行三次，按 fold / 重复数交替先后顺序，固定 CPU 数值库 1 线程。时间包括完整 `fit_corner_calibration` 的原始曲线两列解、194 列 joint 解、设计/支持/秩诊断与 gauge 处理，排除数据读盘和预测比较。它是当前机器/负载下的 CPU wall-clock；期间根任务并行进行 E41 预处理，交错顺序减轻时序影响，不冒称独占机器或通用硬件性能。

每折对该批全部 checker 与 real/mixed 包比较正向坐标、逐视角 D、正逆解 mask、共同正逆解下逐点 Z 和帧 MAE。训练棋盘行明确标为 `training_checker_diagnostic`，测试棋盘为 `heldout_checker`，真实场景为 `independent_scene`。共 1,945 个 fold × 源帧比较；不把同一图在五折下的比较冒充五个独立采样。非正/非有限参考 Z 和失效观测不进入数值评分，但请求/有效/失败数量保留。

## 性能与数值

下表是每批五个问题的计时中位（每问题本身先取三次中位），速度列是五个比值的中位。不同时间/比值聚合口径可能不会严格相除。

| 批次 | LSMR 秒 | Gram 秒 | 速度比中位 | 五问题速度比范围 |
|---|---:|---:|---:|---|
| 1031 | 0.340 | 0.077 | 4.48× | 3.85–5.42× |
| 1222 | 0.442 | 0.142 | 3.10× | 3.07–3.57× |
| 0524 | 0.424 | 0.120 | 3.49× | 3.19–3.61× |
| 0526 | 1.710 | 0.064 | 22.87× | 16.77–32.03× |
| 0526_2 | 0.411 | 0.095 | 4.42× | 3.64–4.62× |

25 折组件 Gram 对 E40 原快速函数的 A、C、field 参数差均 0，三次重复的 field 差也为 0。与原 LSMR 相比：

- 所有有效 checker/real 点 native forward 最大差 8.362e−6 px，D 最大差 4.195581e−6 px/步（完整值 4.195580531829446e−6），与 `summary.json` 一致。
- 正深度逆解 mask 差总计 0；共同正逆解点的 Z 最大差 0.000736 mm，帧 MAE 差最大 1.268e−5 mm。
- 三个最大全出现在 0526 real1/00002 的不同折；逐帧 CSV 保存实际分母与两后端 MAE，未丢弃这些差异。
- 预先记录的诊断路由条件（任何 mask 差、native forward >0.001 px 或帧 MAE 差 >0.01 mm）没有命中。它们只用于列出数值不稳定 case，不是物理精度门槛，也未据此筛模型/样本。最大值始终完整报告。

此结果支持在这套 actual core9 / 3×4 参数化下显式复用 Gram，**没有观测到需要增加直接 QR / SVD 候选的数值问题**。没有因此增加目标/参数自由度；也不把求解器加速称为模型精度改善，更不替代目标不同的生产 MATLAB GA。

## 产物与复跑

`summary.json` 含 25 条问题记录、warmup 与三次交错时间、数值极值、诊断 case 和边界；`timings.csv` 共 200 行（50 warmup + 150 timed）；`per_frame_comparisons.csv` 共 1,945 行。每批每折 `fits.npz` / `fit_info.json` 保存两后端 A/C、field、训练 mask、名册与诊断。`component_extraction_regression.json` 是小型直接提取回归，两组件分别对旧实现参数 / forward 差均 0，不能代替真实 25 问题结果。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/mla_solver_reuse_e41.py
```

不写原始 RAW、生产资产或任何旧实验输出；本轮不运行模型推理、相机、机器人或远端任务。
