# MER3 重装后 centers ideal 与固定亚像素提取

2026-11-10，MER3-2020-42U3DC / MAE26070011；主镜头25 mm、F1.4，用户确认只调整MLA到CMOS距离。实际补采4张4504×4504 BayerRG8白场，20 ms、0 dB，自动曝光、增益、白平衡关闭，采后恢复参数并释放相机。

## 固定流程与入口

本次与以后提取均复用项目已固化的 `algorithms/preprocess/view_sampling.py`：

`float mla_centers_ideal.npy → build_lattice_sampling_maps → extract_selected_subapertures → cv2.remap(INTER_LINEAR)`。

中心、maps保持浮点；视角偏移沿拟合格点方向。正式预处理 `NoScanPreprocessorV2` 和 `run_extract_prefield.py` 调用同一核心。本次只接入取样核心，没有为凑完整预处理接口而借用旧dark/flat。

本轮包装入口为 `scripts/tools/decode_mer3_subaperture.py`。黑白棋盘灰度支路只加本次白场固定的四个CFA全局增益，再调用公共核心；输出是混合CFA强度 `gray_views_linear.npz`，不能称为green。RGB常规去马赛克后使用同一float maps，仅作显示预览。

本机包：`runs/mer3_7x7_20261110`。P16Gen2包：`D:\LF_calibration_7x7_20261110`，入口 `Decode_MER3.cmd 原生RAW或目录`，输出 `decoded_remap`。

## 中心结果

本次4帧均值经全局CFA平衡、81窗口相位初始化、7×7原生亮核重心定位，复用现有 `fit_global_lattice` 得到638×639×2的float32仿射ideal格点，坐标为原生sensor零起点(y,x)，已裁共同边界，不再二次裁边。

407516/407682颗支持局部拟合；局部观测到ideal的RMS0.0826、P950.1439 sensor px；横/纵格距7.001323/7.001485 px。四帧相位对均值的P95差0.00031–0.00069 px，仅是同条件短时重复性。

## 这次发现并修复的入口错误

最初误用了早期整数诊断观察器，对ideal先 `np.rint` 再取样。纵向 `round(center_y)-7*row` 在19与20之间切换，边界随列从第310行斜向移到421行，使±1图出现约18–22 DN的台阶。索引合法、CFA实测值保留和旧诊断一致，均不足以排除此伪影。

用户指出已有固定remap流程后，本次包装回接公共核心；不再把旧整数诊断或临时4D插值当作正式提取。新旧产物分目录保留，当前入口默认写 `decoded_remap`。

## 已执行验证

- 49视角全部float采样及双线性邻域在sensor内，输出 `[49,638,639]` 全有限。
- 保存灰度栈与直接调用现有公共函数逐像素相等。
- 既有格点方向和flip回归通过；新增半像素跨越时的连续性回归通过。conda的soap环境未安装pytest框架，实际直接加载并执行三个无fixture测试函数。
- 原取整分界两侧的±1亮度台阶由约18–22 DN降至标准remap的约0.5–1.1 DN，已目视检查Wigner及中心图。
- 远端同步后的19个包文件/源白场SHA256全部通过；P16Gen2实际经新 `Decode_MER3.cmd` 复跑。同一本机/远端采样核心原字节一致，float maps和灰度线性数组的SHA256均完全一致。现场结果记录在包的部署验证JSON。

本页记录白场中心和固定取样验证。[后续23张棋盘标定与视差深度](20261110_mer3_checkerboard_disparity.md)现已实际完成；新匹配dark、逐像素响应与field仍未求，本页白场结果本身不作为几何或深度验收。
