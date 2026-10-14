# MER3 7×7 光场：首张白板 RAW 与标定初始化

2026-10-10 用户明确启动新相机采集。这是新硬件支线，不修改历史 9×9 / 13×13 数据、现役标定参数或部署配置。

## 结论

- **MER3 RAW是Bayer RGGB上叠加约7像素的光场周期。** White基频格点步长横/纵6.99918155/7.00019654 sensor px，旋转−0.0115126°；全幅可容纳642×643的公共网格。
- **7×7的全部49个角度位置都有光。** 平衡CFA后White中位响应相对中心0.77–1.00，四角约0.77，没有全黑的角度。
- **这是格点初始化，不是标定。** 中心是White相位代理（块相位RMS 0.36598px），不是微透镜中心精度；单张White不能代替多曝光响应斜率与暗场，后者同日已补（见[多曝光与暗场](20261010_mer3_7x7_foam_exposure_dark.md)）。

## 本次实际采集

- 主机：SSH `P16Gen2`，Windows 主机名 `LAPTOP-UT6VA9I1`。
- SDK 和相机属性 `DeviceModelName` 均为 `MER3-2020-42U3DC`，序列号 `MAE26070011`。Windows USB 设备描述仍显示 MER2；不将该描述用作光学身份依据。
- Galaxy SDK `2.6.2608.9131`；驱动 `GxU3VBase`，版本 `1.1.2512.8031`，设备状态 OK / ProblemCode 0。
- 用户确认白板就位后重拍。正式分析帧为 4504×4504、uint8、BayerRG8，曝光 40000 µs，增益 10。自动曝光、自动增益、自动白平衡关闭，GammaEnable=false；ROI 为全幅，未 binning/decimation/flip。
- TIFF 直接保存 `get_numpy_array()` 原始二维传感器阵列，未去马赛克、白平衡、裁剪、翻转或重采样；读回后与采集阵列逐像素相同。相机在采集后恢复原参数并关闭采集句柄。
- 正式帧只有 5 / 20,286,016 个饱和像素，p50=119，p99=180。单帧中的这 5 个像素尚未分类为坏点。
- 2 ms 探查帧 p99=10，亮度不足；用于正式分析的是 40 ms 帧。
- 首次拍摄时尚未摆白板，拍到桌面/螺丝刀/背景。这张场景探查图不作为 White 输入，移到 diagnostics 并在元数据中排除。

实际路径：

- P16 原始帧：`D:\LF_calibration_7x7_20261010\white\capture_20261010_162124\white_raw.tif`
- 本机原始帧：`D:\BBNC\LF_calibration_v2\tmp\mer3_7x7_20261010\capture_20261010_162124\white_raw.tif`
- 本机采集参数：同目录 `capture_metadata.json`。
- 原像素局部图：同目录 `white_native_patches.png`。
- 初始化结果：同目录 `white_analysis\white_lattice_candidate.json`。
- 候选中心：同目录 `white_analysis\mla_centers_white_candidate_yx.npy`。
- 检查图：同目录 `white_analysis\white_lattice_diagnostic.png`。

## 白板支持的初步结论

RAW 同时存在 Bayer 2×2 色滤阵列和约 7 像素的光场周期。几何诊断先按四个 CFA parity 的全图中位数平衡，降低 CFA 周期干扰；这只是本张白图的诊断处理，不是正式颜色重建或逐像素平场。

中心 1024×1024 频谱检出的主峰位于横、纵方向约 ±0.14258 cycles/pixel。再对全幅 9×9 个 512×512 块的基频相位做稳健仿射拟合，得到：

| 项目 | 结果 |
| --- | --- |
| 横向格点步长长度 | 6.99918155 sensor px |
| 纵向格点步长长度 | 7.00019654 sensor px |
| 横向步向量 (dx,dy) | (6.99918141, -0.00140637) px |
| 纵向步向量 (dx,dy) | (0.00122966, 7.00019643) px |
| 横向步向量角度 | -0.0115126°，原始 sensor x 向右、y 向下 |
| 可容纳 ±3 像素角度偏移的初始公共网格 | 642 行 × 643 列 |
| 块相位等效 RMS / P95 | 0.36598 / 0.71144 px |

这里的中心是 White 响应基频的相位中心代理，状态标为 `WHITE_PHASE_LATTICE_INITIALIZATION_ONLY`。块相位残差说明全幅单一仿射格点只是起点，还要检查局部中心偏移和白斑形态；它不是微透镜中心的测量精度，也不是棋盘重投影误差。

按初始中心加 `(du,dv) ∈ [-3,3]²` 探查全部 49 个位置，平衡 CFA 后的 White 中位响应相对于中心约为 0.77–1.00；四角约 0.77，没有全黑的角度位置。这仅用于角域亮度初查，尚未验证实景子视图、视角方向、边缘清晰度或颜色串扰。

保存的中心数组采用 `[row,col,(y,x)]`、0-based 原始 sensor 坐标，无 flip/crop。候选 642×643 网格只是本次全幅公共采样范围，不应被当作已验证的最终输出分辨率。

## 针对这套相机的标定路线

1. **固定最终光学状态。** 镜头、焦点、光圈、光场组件及相机 ROI 固定；继续采集时记录曝光、增益、Bayer 格式。原始数据单独保存，预览图不作为标定输入。
2. **补暗场和多曝光白板。** 在同一增益下拍若干暗场，白板按多个无饱和曝光档采多帧平均，估计暗偏置、像素响应斜率、拟合稳定性及异常响应。单张白图只支持几何/亮度初查，不能替代响应斜率和噪声估计。
3. **局部微透镜中心和格点细化。** 利用响应图及当前约 7 px 的格点初始化定位局部亮斑中心，检查中心/边缘/四角。拟合窗口和模板按实测白斑选取，不能直接沿用旧 9 px 模板、11 px refine window；注意 Bayer 周期与光场周期分离。确认全局仿射与局部残差后再生成正式 `mla_centers_local/ideal.npy`。
4. **解码 49 个子视图并做平场。** 新配置 `Nnum=7`、`view_spec='all'`；角度初始偏移为 -3…3，中心为 0-based `(3,3)`。使用测得的中心/格点做重映射，确认镜像/方向、有效公共 ROI 和暗角掩模。彩色 CFA 的重建需单独验证，不能把当前白图 parity balance 直接用于普通场景，也不能把任意普通去马赛克结果当作无串扰的光场解码。
5. **棋盘几何与空间标定。** 之后采集覆盖视场、多姿态、多工作距离的已知格距棋盘。先验证中心子视图及畸变，再联合 49 个角度观测估计视角关系/空间校正，留出帧验证重投影及对齐。若需要毫米深度，再加已知距离/独立几何验证；白板本身无法提供公制深度约束。

仓库已有入口为 `pipelines/run_raw_calib.py`（响应斜率 → MLA → 异常像素/掩模）、`pipelines/run_checkerboard_preprocess.py`、`pipelines/run_center_calib.py` 和 `pipelines/run_field_calib.py`。本次没有拿单帧白板冒充完整曝光序列调用生产 raw calibration，也没有将任何候选覆盖到既有资产。

方法背景：[Dansereau et al., CVPR 2013, Section 3](https://www.cv-foundation.org/openaccess/content_cvpr_2013/papers/Dansereau_Decoding_Calibration_and_2013_CVPR_paper.pdf) 使用 White 定位微透镜响应中心、估计间距/偏移/旋转，再进行解码；文中也明确指出普通 Bayer 去马赛克在微透镜边缘的影响。其 Lytro 六边形实现和数值不直接移植到本次方形 7×7 装置。

## 已执行的检查

使用本机 conda `soap`：

```powershell
& 'C:\Users\Admin\.conda\envs\soap\python.exe' scripts/tools/inspect_lf_white_raw.py --raw runs/mer3_7x7_20261010/capture_20261010_162124/white_raw.tif --output runs/mer3_7x7_20261010/capture_20261010_162124/white_analysis --angular-size 7
```

命令通过，已检查原像素局部图及初始中心叠加图。正式 raw calibration、RGB 解码和棋盘几何标定仍待后续采集与验证。

同日后续已完成 0 dB 的 9 档泡沫白场及对应盖帽暗场，共 168 RAW，扣暗后执行现有响应斜率拟合；详见[多曝光与暗场结果](20261010_mer3_7x7_foam_exposure_dark.md)。RGB 解码和棋盘几何标定仍待进行。
