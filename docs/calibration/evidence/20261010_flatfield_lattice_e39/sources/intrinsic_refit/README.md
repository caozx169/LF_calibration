# E39 D：前端改变后，在训练折内重标 K / T

五批 version2 观测已完整重算：142 帧可标 K，其中 130 帧有独立原生 SL 角点可标 T / 评价 Z；400 个训练折内 K/T 模型，2080 个逐点包全部独立复算通过。`study_summary.json` 无待完成批次，版本下限为 2；version1 输出全部只留在明确作废的历史目录。

本轨只读 RAW 派生观测、E38 物理角点身份、历史 LF/SL 参考资产。脚本是 `scripts/calibration_validation/flatfield_intrinsic_refit_e39.py`；输出只在本目录。没有新拍摄、改写原始/生产资产、推理、远端操作或 Git 提交。

## 协议与身份

固定 E38 每批 `corner_packet.frame_keys` 名册与 `corner_index` 物理角点身份。旧参考帧通过声明的原始 `sourceFile` 与公有图像路径精确连接，不按相似姿态/坐标跨帧借角点，也不仅按文件 stem 配对。新 XY0 加 1 后与旧参考 XY1 在相应物理角点上逐值一致（max 0）。板点保持原保存 MATLAB 列主序和名义格距，不从深度误差重新估尺寸。

SL 格点方向沿用既有五折 `train_radial2` 模型全部同意的身份标签，作为冻结的采样对应关系；不根据 E39 测试误差重新选镜像/符号。中心页通过 `uv_vu==[0,0]` 显式定位。每个新观测包必须为 `variant_order_version>=2`，且变体标签唯一、与两种角点数组轴数一致。

每批 index modulo 5 留出；每折仅训练帧拟合 radial2 K/D 和 SL→LF 刚体 T。测试图只估自身板姿态 PnP，再评价 PnP–SL 的 Z MAE、SL 投影重投影 RMS 与板点 PnP 重投影 RMS。K 可用有中心角点但缺 SL 的帧，T 与 Z 评价必须有直接 SL 原生角点。0526 的 16 帧中 11 帧、0526_2 的 32 帧中 25 帧有独立 SL；缺失名单和各环节覆盖分别保留，不能静默删掉分母。

预先指定七个前端：ideal/current、local/current、smooth/current，以及 ideal/none、ideal/full、ideal/bias_current、ideal/cap2_all；另列存量 `stored_public` MAT 观察器。`own_support` 按各自有效中心角点；`common_support` 在每张图中对这八支取同一物理角点交集，训练与测试均使用该支持域。两张表分开报告，不依深度误差筛角点或挑分支。

## 正确 version2 结果

下表为共同物理角点支持、train-only K/D/T 重拟的帧均值。Z 单位 mm，SL / PnP 重投影为 px，fx 为五训练折的均值（px）。K 的折间波动、全部七个前端和冻结旧几何诊断都在 `frontend_refit_comparison.csv`，不以测试集结果选择最优分支。

| 批次（SL 帧） | 观察器 / lattice | Z MAE | SL reproj | PnP reproj | fx 折均 |
|---|---|---:|---:|---:|---:|
| 1031（24） | stored_public | 12.669 | 1.2913 | 0.2066 | 4383.771 |
| 1031 | ideal/current | 13.440 | 1.3673 | 0.2331 | 4405.208 |
| 1031 | local/current | 12.783 | 1.3291 | 0.3783 | 4386.701 |
| 1031 | smooth/current | 13.881 | 1.4034 | 0.2324 | 4417.803 |
| 1222（43） | stored_public | 6.919 | 0.3562 | 0.1367 | 4083.263 |
| 1222 | ideal/current | 7.523 | 0.5318 | 0.2388 | 4071.008 |
| 1222 | local/current | 6.042 | 0.7655 | 0.5218 | 4118.625 |
| 1222 | smooth/current | 7.137 | 0.4976 | 0.2391 | 4078.639 |
| 0524（27） | stored_public | 2.179 | 0.2003 | 0.0704 | 2419.072 |
| 0524 | ideal/current | 2.375 | 0.2495 | 0.1051 | 2424.715 |
| 0524 | local/current | 2.351 | 0.3761 | 0.2513 | 2429.522 |
| 0524 | smooth/current | 2.156 | 0.2250 | 0.1001 | 2423.442 |
| 0526（11） | stored_public | 2.794 | 0.1210 | 0.0478 | 897.912 |
| 0526 | ideal/current | 2.663 | 0.1939 | 0.1315 | 897.018 |
| 0526 | local/current | 2.437 | 0.2141 | 0.1681 | 896.380 |
| 0526 | smooth/current | 2.657 | 0.1940 | 0.1316 | 897.055 |
| 0526_2（25） | stored_public | 2.305 | 0.2136 | 0.0454 | 1915.850 |
| 0526_2 | ideal/current | 2.248 | 0.2382 | 0.0894 | 1917.462 |
| 0526_2 | local/current | 1.939 | 0.4058 | 0.2188 | 1927.256 |
| 0526_2 | smooth/current | 2.264 | 0.2380 | 0.0890 | 1917.562 |

局部 lattice 的 Z 帧均 MAE 在本五批都略低于 ideal/current，但板点 PnP 重投影均增大，SL 重投影四批增大、一批降低。1222 最明显：Z 7.523→6.042 mm，同时 SL 重投影 0.5318→0.7655 px、PnP 0.2388→0.5218 px；不能单靠 Z 改善认为物理几何已更准。smooth 的效果也随批次变化，不能把它视为通用修复。

冻结旧 K/T 与重标 K/T 同样没有统一的 Z 排名。ideal/current 在 1031 的 Z 差异为 5.216→13.440 mm，1222 为 3.076→7.523 mm，0524 为 3.724→2.375 mm，0526 为 3.455→2.663 mm，0526_2 为 1.280→2.248 mm；这里前数是整会话旧几何诊断，后数才是训练折内重标，协议与目标不同，不能宣称谁绝对更准或拟合失败。它表明重投影目标、两链尺度定义与深度差异需要一起审视。

总请求中心物理角点 12,496 个。四批各分支全部 88/帧有效；1222 仅 `checkerboard/00003` 少量角点不满足观察器有效/图内条件，own 支持 3782–3784 点，共同支持为 3781 点（该帧 85 个），全五批共同支持 12,493 个。初始失败点逐分支保留在 `center_coverage.csv` / `coverage_summary.json`，未按测试 Z 误差排除。

## 不同观察器域与诊断边界

- 新 E39 棋盘用未 clip 的浮点图像做 cornerSubPix；E39 场景 LK 使用 clip/round 后的 uint8。存量 MAT 又是历史观察器。本轨不宣称三者是完全同一编码的生产链。
- 所有 lattice / gain 分支共用保存的局部 MLA / 角页坏点掩码。这隔离了 lattice/gain 变化，没有逐分支重新标定传感器坏点。
- `frozen_existing_KDT_diagnostic` 用整会话旧 K/D/T 对相同新角点作诊断，不能当不见测试帧的标定留出。1031 没有可验证的旧 cameraParameters 内参对象，显式使用保存的 inherited savedK 与 pinhole D0；这不说明实际无畸变。其他批保留存量径向/切向参数。
- 重标 K/T 后的误差权衡才回答本实验的问题。参数变化或某单项下降不能独立判定物理 lattice、焦距或空间标定原理正确/失败。PnP 和 SL 都是参考链，Z MAE 是两链差异，不是已知真值误差。
- 五批硬件、焦距、板材与采样范围不同，不按 mm 数值直接判哪个设备或板子更精确。

## 可复核产物

`all_results.csv` / `study_summary.json` 是所有完成的 version2 数据表，含自身支持、共同支持与冻结旧几何诊断。`frontend_refit_comparison.csv` 并列 Z / SL / PnP 像素误差与 fx/fy/tz（训练折均值与 fx 折间标准差）；`paired_frontend_comparisons.csv` 给固定候选相对同批 ideal/current 的逐帧均值差、中位数差与胜场；`intrinsic_parameter_changes.csv` 给同折 K/T 的参数变化。所有候选均保留，不选测试集最优版本。

各批 `input_identity.json` / `center_coverage.csv` / `readiness.json` 保存物理身份、失败点、SL 缺失、源包和实际版本；`models.json` 保存每折 K/D/T 及训练/测试文件身份；`per_frame.csv/json` 和逐点 NPZ 保留每帧结果及真实评价 mask。`validation.json` 从 2080 个逐点 NPZ 独立复算 Z MAE / 点数（max 差均 0）、检查源身份（max 0）及 400 模型 train/test 分离（交叠 0）。图 `refit_tradeoffs.png` 展示同批 local/smooth 对 ideal/current 的三指标比例，已目检。

`1031_stored_public_regression.json`：24 帧存量观察器自身支持、五折 pixel 目标结果与旧 E01 逐帧 Z MAE / PnP 与 SL reprojection 三项 max diff 均 0；源 key 与 fold 完全一致。其他批有 K/T 名册变化，不强求复现旧不同分母的数值。

## version1 作废记录

主提取脚本第一版把实际数组排成 ideal 的六支后接 local、smooth，但标签排成 ideal/local/smooth 各三支后接 ideal 附加三支。前三列正确，其余错位。所有旧 D 表、模型、图与汇总（包括依赖不同候选的共同 mask）已完整保存在 `invalid_variant_order_v1/` 并明确作废。现在入口拒绝 version1，修复包按显式变体轴重排后才重算；汇总也拒绝 version1 旧结果。

`variant_reorder_audit.json` 保存已重算分支与旧实际数组对应后的数值关系，只用于核实修复，没有恢复旧错误标签下的科学结论。RAW 来源核验 C 不受这个问题影响。上述作废目录为历史记录，不作为当前结果入口。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_intrinsic_refit_e39.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_intrinsic_refit_e39.py --summary-only
```
