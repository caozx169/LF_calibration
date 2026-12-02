# MER3 7×7：泡沫白场多曝光与盖帽暗场

2026-10-10，接续[首张 White RAW 初始化](20261010_mer3_7x7_white_initial.md)。用户确认当前白场是近距离、覆盖整个视场的白色泡沫，允许调整增益，并在白场结束后确认盖好镜头盖。MacBook Air 全白屏幕对照尚未采集。

## 结论

- **响应高度线性。** 0 dB下9档曝光、白/暗各84帧共168 RAW：99.99827%的像素得到正斜率，逐像素R²中位0.999611，99.98955%的R²>0.99；四个CFA全图平均R² 0.999969–0.999984。
- **时间稳定性因组而异。** 三次参考组均值极差0.25835%，但80/120 ms组内逐帧有约1.4–1.6%的短时亮度变化，来源（照明、泡沫微动或其他瞬态）未分离。
- **暗场能扣除，测不了噪声。** 当前输出只有8 bit，暗场零值比例99.98407–99.99919%，时间标准差的中位数到P99都是0 DN；读噪声、暗电流与转换增益需要更高位深才能测。
- **响应图是相对响应。** 它包含泡沫照明、主镜头/光场组件与传感器的共同作用，不是纯传感器PRNU或绝对辐射标定，也没有覆盖现役标定包。

## 采集与存放

相机 `MER3-2020-42U3DC` / `MAE26070011`，全幅 4504×4504 BayerRG8，无 crop/flip/binning/decimation。固定 0 dB，曝光为 **10、20、30、40、60、80、100、120、150 ms**，每档 8 帧；开始、中间、结束各补 4 帧 80 ms 参考图。

- 白场：72 正式帧 + 12 参考帧 = **84 RAW**。
- 暗场：相同参数和帧数，**84 RAW**。
- 共 **168 帧**原始传感器阵列，lossless LZW TIFF；每档另存 float32 均值及无偏时间方差，单位分别为 DN、DN²。
- 白/暗场的 serial、gain、曝光档位、shape/dtype、所记录 ROI/像素格式/方向特征一致。每个采集块首帧 RAW 和全部均值 TIFF 均通过读回一致性检查。
- 远端实查 RAW 数量为 84 / 84，常规均值各 9 张、参考均值各 3 张。本机已取回两组均值、参考均值与完整 manifest；逐帧 RAW 和方差图保存在 P16Gen2。
- 采集完成后实查恢复为 Gain=10 dB、ExposureTime=20000 µs、BayerRG8、软件触发，GammaEnable=false；采集句柄已释放。

远端目录：

```text
D:\LF_calibration_7x7_20261010\multiexposure\foam_white_gain0_20261010_164823
D:\LF_calibration_7x7_20261010\multiexposure\capped_dark_gain0_20261010_165346
```

本机目录：

```text
D:\BBNC\LF_calibration_v2\tmp\mer3_7x7_20261010\multiexposure\foam_white_gain0_20261010_164823
D:\BBNC\LF_calibration_v2\tmp\mer3_7x7_20261010\multiexposure\capped_dark_gain0_20261010_165346
D:\BBNC\LF_calibration_v2\tmp\mer3_7x7_20261010\multiexposure\paired_response_analysis
```

文件名中的时分秒来自 P16 的采集主机时钟，不能直接作为用户所在时区的时间解释。

## 亮度和时间稳定性

| 曝光 ms | 白场全图均值 DN | 白场均值图 P99 DN | 8 帧全图均值的极差/组均值 | 单帧最大饱和像素数 |
| --- | --- | --- | --- | --- |
| 10 | 8.110 | 13.250 | 0.136% | 0 |
| 20 | 17.600 | 27.125 | 0.086% | 0 |
| 30 | 27.156 | 41.250 | 0.161% | 0 |
| 40 | 36.700 | 55.375 | 0.116% | 0 |
| 60 | 55.867 | 83.875 | 0.085% | 0 |
| 80 | 74.782 | 111.750 | 1.411% | 0 |
| 100 | 94.237 | 140.375 | 0.354% | 0 |
| 120 | 112.748 | 167.375 | 1.645% | 1 |
| 150 | 142.138 | 210.000 | 0.142% | 28 |

三次同曝光参考图的**组均值**极差/平均值为 **0.25835%**；这与表中**组内逐帧**极差是不同口径。80/120 ms 组确有约 1.4–1.6% 的短时亮度变化，不能把参考组均值的 0.26% 推广成所有帧均同样稳定。当前未区分照明变化、泡沫微动和其他瞬态来源；原帧已保留，屏幕对照时继续检查。

## 已执行的响应拟合

逐档计算 `white_mean - dark_mean`，保留负值而不提前裁剪；再使用现有 `algorithms/raw_calib/ext_slope.py`，在 DN > 10 且未达 250 DN 饱和阈值的连续曝光范围中拟合。曝光单位为 ms，斜率单位为 DN/ms。

- 正斜率且 R² 有限的像素占全幅 **99.99827%**。
- 有效像素逐像素 R² 的 P01 / 中位数 / P99：**0.997384 / 0.999611 / 0.999953**。
- 有效像素中 **99.98955%** 的 R² > 0.99。
- 四个 Bayer parity 的全图平均响应 R² 为 **0.999969–0.999984**；相对信号跨度的最大绝对线性拟合残差约 **0.295–0.366%**。

| CFA | 全图平均响应斜率 DN/ms | 拟合截距 DN | R² |
| --- | --- | --- | --- |
| R | 0.951380 | -2.277345 | 0.9999694 |
| G，R 行 | 1.075483 | -0.827637 | 0.9999830 |
| G，B 行 | 1.076344 | -0.840927 | 0.9999836 |
| B | 0.720123 | -2.153251 | 0.9999691 |

输出：

- `paired_response_analysis\exposure_analysis.json`：逐档、CFA 与拟合指标。
- `paired_response_analysis\exposure_quality.png`：响应曲线、R² 分布、响应图和暗场统计。
- `paired_response_analysis\dark_subtracted_mean\*.tif`：9 档配对扣暗均值。
- `paired_response_analysis\response_assets\slope_map.tif`、`bias_map.tif`、`fits_map.tif`：本次隔离分析资产。

这里的 `bias_map` 是**扣暗白场响应对曝光时间的拟合截距**，不能直接称为传感器黑电平。响应图包括泡沫照明、主镜头/光场组件和传感器的共同作用；没有将其当作纯传感器 PRNU 或绝对辐射标定，也没有覆盖现役标定包。当前结果支持首轮相对响应分析，并为后续格点细化提供输入；棋盘几何标定仍未进行。

## 暗场的实际限制

暗场平均 RAW 零值比例从 10 ms 的 **99.99919%** 到 150 ms 的 **99.98407%**。全图平均值约 0.000031–0.000953 DN；所有曝光的时间标准差中位数、P90、P99 都为 0 DN。当前黑电平设置实查为 BlackLevel=0。

这是当前 8-bit 输出下的强烈零值量化现象，不能据此认证传感器真实读出噪声为零。暗场仍可以按同格式用于本次白场扣除和可见异常响应检查；读噪声、暗电流及转换增益的精确测量尚未成立。

SDK 枚举了 BayerRG10/12 等 PixelFormat，但当前 PixelFormat、SensorBitDepth、PixelSize 均报告 8 bit，且当前 SensorBitDepth 可选范围仅 Bpp8。不能仅凭输出格式列表宣称已具备或已采到原生 12-bit 数据；后续若改位深，应先验证实际读出与量化，再重拍配对白/暗场。

## 泡沫与屏幕的后续对照

当前泡沫白场的线性拟合很好，适合继续做这套光学装置的初始格点和相对响应分析；空间缓变的照明梯度仍会混入响应图。[EMVA 1288 Linear §8.1](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf) 同样区分不均匀照明与传感器响应的影响，本次不声称符合该标准的完整测量协议。

MacBook Air 到位后，保持主镜头对焦、光圈和光场组件状态，用近距离屏幕自然产生散焦；全屏纯白、固定亮度，关闭会改变亮度/色温的自动调整。Apple 官方说明 [True Tone](https://support.apple.com/en-us/102147) 会随环境改变显示颜色和强度，[Night Shift](https://support.apple.com/en-us/102191) 会改变显示色温；[自动亮度](https://support.apple.com/en-om/guide/mac-help/mchlp2704/mac) 也应在这次测量中关闭。

是否足够均匀由实拍检查：像素/条纹残留、逐帧亮度变化、全幅梯度，以及与泡沫拍摄的格点/角域响应一致性。散焦有助于平均细小像素结构，但不能单独证明屏幕在空间、角度和时间上均匀。关室内灯能减少混合照明，仍保留相同曝光参考帧；具体屏幕型号和调光方式尚未核实。

## 工具与验证

- 新增 `scripts/tools/capture_galaxy_exposure_stack.py`：同一程序采白/暗场，逐帧 RAW、均值、方差及 manifest，结束时恢复相机设置。
- 新增 `archive/scripts_202610_mer3_7x7/analyze_galaxy_exposure_stack.py`：验证配对参数、扣暗，复用现有 `ext_slope` 拟合并绘图。
- 两次真实采集、均值读回、远端 RAW/均值数量核对、局部 conda `soap` 拟合均通过；已查看输出图。

本机分析命令：

```powershell
& 'C:\Users\Admin\.conda\envs\soap\python.exe' archive/scripts_202610_mer3_7x7/analyze_galaxy_exposure_stack.py --white runs/mer3_7x7_20261010/multiexposure/foam_white_gain0_20261010_164823 --dark runs/mer3_7x7_20261010/multiexposure/capped_dark_gain0_20261010_165346 --output runs/mer3_7x7_20261010/multiexposure/paired_response_analysis
```
