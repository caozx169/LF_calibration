# P16 最近LF/SL实验支线：只读资产与证据地图

核对日期：2026-09-26。机器：SSH `P16Gen2`。本次只查两个根目录：`D:\LFdisp_repro_20260924`、`D:\LFdisp_PA_0806`，以及本机已知scratch `D:\tmp\lfdisp_repro_20260924` 的对应文件。用户此前写的 `D:\LFdisp\_PA\_0806` 在P16不存在，实际旧PA目录是 `D:\LFdisp_PA_0806`。

没有启动相机、机器人、推理、标定或服务，没有修改远端文件。只读文件列表、JSON/source和PNG/BMP/NPY头；没有图像解码、全盘扫描或hash去重。`p16_inventory.json` 是逐组文件账，所有旧分数只作为存在的历史输出，**不采用已撤回的临时2×2数字，也不在本文重新评价精度**。

## 一、真正的最近跨设备双板采集

唯一近期LF/SL双板共同样本key：

`D:\LFdisp_repro_20260924\pairs\20260924_230215`

这是一组静态场景顺序采集，不是硬同步，也不是两个独立标定姿态。`capture.json` 明确顺序：

| 顺序 | 文件/动作 | 保存时间 | 头信息与含义 |
|---|---|---|---|
| 1 | `sl_gray.png` | 23:02:18.162 | 1472×1944，SL灰度相机无投影灰度 |
| 2 | `lf_raw_before.npy` | 23:02:19.390 | uint8，7000×9344，完整LF传感器图 |
| 3 | `sl_frame.npy`、`sl_texture.png` | 23:02:21.927 | float32，1472×1944×7，SDK完整多通道frame；texture1472×1944 |
| 4 | `lf_raw_after.npy` | 23:02:23.418 | uint8，7000×9344，完整LF传感器图 |
| 5 | 设备关闭 | 23:02:23.781 | capture状态`captured` |

所以应记为 **1个配对场景、2张LF原图、1个SL原生XYZ容器**。两张LF是before/after静止检查，不应当作两套独立LF/SL标定样本。两个LF SDK `frame_id`都为3（分别重新打开相机），不能拿单独frame_id作为唯一索引；完整key应为目录key＋before/after标签。

- LF保存设备：Daheng MARS-6500-18GTM-TF，serial `CFR24070002`，曝光50000μs、gain0、请求12fps。
- capture中保存ChArUco配置：12×9 squares，square15mm、marker11mm、DICT_5X5_100。普通棋盘格尺寸并未在capture metadata独立确认；不可把旧讨论中的推测尺寸升格为实物已测量值。
- SL由旧PA的MPS适配器读入。capture记录称native XYZ单位mm；`analyze_pair.py:17-26`从通道4:7局部拟合三维角点。此组capture没有保存可独立确认的SL设备serial/model，仍需后续补设备级来源。
- 此组没有`.mpdat`。这里的“原生SL数据”指保存的SDK7通道float32数组，**不是厂家原始容器或原始相移条纹序列**。
- `lf_center_before/after.png`：768×1024；`lf_depth_before/after.npy`与`lf_disp_before/after.npy`：float32、768×1024。它们是派生图，不能再计为新采集。

直接源码证据：`capture_extrinsics.py:14-43`（静态顺序、原图/SL保存）；`process_pair.py:7-20`（既存LF派生链）；`analyze_pair.py:7-8,17-26,53-56`（K、SLXYZ与坐标约定）。逐项行号也在JSON `source_evidence`。

## 二、候选外参与深度链的来源必须分开

此目录保留：

- `T_LF_from_SL_candidate.npy` / `extrinsics_candidate.json`：单ChArUco板候选。
- `T_LF_from_SL_two_board.npy` / `extrinsics_two_board.json`：两板共同SL三维角点→LF二维角点候选。
- `grid_check.json`、overlay/corner图：派生检查记录；本盘点不重新引用其中精度数字。

两个transform都是4×4 float64。记录约定为列向量：

`XYZ_LF_mm = R @ native_SL_XYZ_mm + t_mm`

候选外参用 `D:\LFdisp_repro_20260924\lf_intrinsics.json` 的0916中心K/D，native SL XYZ到LF2D拟合，不用模型深度拟合、不加scale、不做ICP。两板版本仍标为candidate，单次姿态、SL灰度/XYZ顺序采集；尚不能当作多姿态验证后的正式跨相机外参。

**原图对应明确，不代表旧LF派生深度的model/coef来源已一致。** 现有保存配置给出以下可审计区别：

| 资产/步骤 | 保存的来源 |
|---|---|
| 外参、LF三维角点射线K | 根`lf_intrinsics.json`，0916 105mm中心标定副本；fx≈4151.9077、fy≈4154.9275、D=0 |
| `process_pair.py`入口 | 导入`throughput_support.py --phase board_pair --setup-only`，再用其runtime预处理/推理 |
| 已保存benchmark运行配置 | `results/p16_throughput.json.config`（也有pipeline配置） |
| 上述配置checkpoint | `bundle/assets/models/lfdisp_v5_20260526_2/last.ckpt` |
| 上述配置field | `bundle/assets/rigs/20260526_2/lf_geometry/field_calibration_pnp_105mm_20260916.mat` |
| 上述配置深度coef | `.../coef_model_disp_105mm_20260916.mat` |
| 上述配置handeye/K路由 | `.../handeye/center_handeye_result_flexiv_recalib_20260824.json` |
| 0916 coef拟合的Ubuntu来源 | 0916 corner-eval元数据指V6-pretrain-v4（见Ubuntu证据地图） |

这使“V5权重＋源自V6拟合的0916coef”成为**有保存运行配置支持的lineage不一致**，不是仅从文件名猜测。`process_pair.py`源码当前也指向同一默认runtime，但其自身没有完整不可变运行配置快照；不能仅凭现存源码宣称每一份历史depth的执行细节都已证明。原始配对图仍然有用；后续重评时，应先指定明确一致的bundle，再在同一原图上重放。此处不引用撤回的2×2数字或推演该不一致造成了多少毫米误差。

## 三、旧PA目录已有的数据和独立配置

旧根：`D:\LFdisp_PA_0806`。与09/24 reproduction根是两个运行分支，根中存在0916资产副本不意味着旧viewer已自动切换配置。

| 目录族 | 目录/样本数 | LF完整原图 | SL原生XYZ容器 | 可以确认的配对含义 |
|---|---:|---:|---:|---|
| `data/CharuCo` | 28个BMP | 28 | 0 | LF-only标定，15mm ChArUco |
| `data/checker` | 56个BMP | 56 | 0 | LF-only棋盘，11×8角点、20mm |
| `data/white` | 27个BMP | 27 | 0 | LF-only光学白板 |
| `acceptance_results/accuracy/<key>` | 40组 | 40 | 0 | 每组LF RAW＋`structured_depth.tif`＋SL texture，共同目录key；SL只保留派生深度/纹理，非完整XYZ |
| `acceptance_results/ball/<key>` | 6组 | 0 | 6 | SL-only球面SDK frame，不能自动算LF/SL配对 |
| `acceptance_results/ball_pair/<key>` | 2组 | 0 | 2 | SL自身projector-off gray与3D配对，**不是两台相机配对** |
| `acceptance_results/resolution/<key>` | 17组 | 17 | 0 | LF分辨率检查数据 |
| `acceptance_results/fps/<key>` | 30组 | 0 | 0 | FPS输出与中心图等派生记录，不是新的校准RAW批次 |

上述LF BMP均读header确认7000×9344。111张标定源图按原名保留：ChArUco `Pic_1..28.bmp`；棋盘 `Pic_29..84.bmp`；白板 `Pic_1..27.bmp`。这些与本地D/E数据是否为复制批次，需要主总账对来源目录/sample key核对，不能仅因同名就去重。

标定session `calibration/sessions/charuco_15mm/session.json`、`checker_20mm/session.json`保存source_dir与逐图metadata。`calibration/results/no_flip_20260807/calibration_manifest.json`声明28 ChArUco、56棋盘、27白板；现有field summary记录35个有效棋盘样本，PnP深度支持1128.6–1755.2mm。存在holdout/model A/B JSON只说明检查曾留存，本盘点未重新验收这些数字。

当前旧PA `acceptance_viewer/config.json`选择：

- `calibration/results/no_flip_20260807/lf_optics`及其`field_offset/field_calibration_pnp.mat`。
- V5 checkpoint，V6共享runtime源码；model系数`[17555.18037480984,0,-12.983310540886725]`。
- 9×3×768×1024输入；depth上采样4倍仅为输出配置，不能计作额外原始空间分辨率。
- `calibration/lf_structured_alignment_no_flip_20260807.json`中LF +74mm offset。
- 旧SL显示深度为`reference_z_mm(1500)-native_Z`，见`acceptance_viewer/backends.py:707-710`；与最近双板直接nativeXYZ外参的约定不同。

**+74mm不是SE3外参，也不是多位置拟合结果。** 其JSON明确`method=operator_selected_at_nominal_distance`、nominal1.5m、2个accuracy source sessions/10 observations，并说明非多位置拟合。不能把旧PA校正后标量深度验收当作新的固定外参证据。`calibration/README.md`写了模型签名校验机制，但这份offset文件本身不含model_signature，历史manifest也记录`model_signature_verified:false`；切换模型时不能把旧offset视作天然可继承。

## 四、SL-only“ball_pair”的作废与替代记录

`acceptance_results/ball_pair/20260924_135724/INVALID_GRAY.md`明确第一份projector-off灰度提取错误：对Image2D/format8调用GetGrayBitmap导致全零，gray/comparison不能作为场景证据；SL深度frame仍保存。替代为`20260924_135846`，改为packed uint8 Image2D buffer读取，capture记录status captured、mode restored和sensor closed。

因此两个目录应各保留，但不能统计成两份有效gray/depth对，更不能当作2个LF/SL配对标定场景。

## 五、Ubuntu回放样本与本机scratch副本边界

Repro bundle还保存3张Ubuntu历史RAW：

- `bundle/data/depth_debug_cases/20260916_225539_128240/raw.npy`
- `.../20260916_225728_131201_ball_review/raw.npy`
- `.../20260916_231929_733708_ball_lowtexture_review/raw.npy`

都是7000×9344 uint8回放输入，不能当09/24 P16新采集，也不能与Ubuntu总账叠加为新的独立实验数量。根`live_raw.npy`为额外单帧实采缓存；`model_1222_*`等临时重放产物仅列根目录存在性，不使用其撤回的评估结果。

本机 `D:\tmp\lfdisp_repro_20260924` 没有`pairs`目录。按近期pair20个文件名对照其扁平根，仅以下5个文件存在且大小一致：

- `extrinsics_two_board.json`：3844bytes。
- `grid_check.json`：4348bytes。
- `joint_overlay.png`：1065485bytes。
- `sl_gray.png`：1298309bytes。
- `T_LF_from_SL_two_board.npy`：256bytes。

本机该scratch根未发现此pair的`lf_raw_before/after.npy`、`sl_frame.npy`、LF派生depth/disp等。因此它是**部分报告/图像/候选变换副本，不能算原始pair的完整本地备份**。匹配依据只有路径名称和大小，未比较内容/hash，不宣称二进制同一性；也未搜索其他本地目录是否另有副本。

## 未确认事项

- 双板场景只有一组原图，未多姿态验证；普通棋盘实际格距、SL设备serial/model、独立SL精度仍缺直接记录。
- 顺序采集时间差约数秒，物体静止只有历史场景/前后图检查可支持；不能当硬同步数据。
- 40个旧accuracy目录可追共同key，但其SL仅派生Z/texture，且带参考坐标变换与标量offset；不能无条件变成nativeXYZ外参数据集。
- 旧PA111张源图与本地D/E批次是否同源、不同文件副本或不同采集，当前未做内容核验；只给潜在匹配键。
- 最近pair模型派生链与coeff来源的版本差异必须先解决再算正式精度。当前只整理既存资产，不恢复撤回的临时分数。
- 所有文件存在/shape/dtype都是metadata/header级；未验证数组所有值、图像内容完整性或设备现场运行状态。
