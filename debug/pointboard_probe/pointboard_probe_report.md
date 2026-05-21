# 20251222 Point Board Probe Report

## TL;DR

这次 pointboard 只作为 debug / validation source 使用，所有产物都在 `debug/pointboard_probe/`，没有修改 production pipeline，也没有覆盖 `D:\BBNC\Dataset\20251222` 里的正式 calibration assets。

主要结论：

- 不建议用 pointboard 直接替代 20251222 checkerboard calibration。
- 建议把 pointboard 作为 independent validation source，用来检查 checkerboard-derived `fieldoffset` 和 disparity-depth trend。
- 目前两条 debug tracking 路径都支持同一个结论：checkerboard field correction 在 pointboard 上也能让 normalized disparity scatter 变紧。
- 对跨视角 tracking，最好用 `center-seeded correlation + local dark-dot centroid refine`，而不是每个 view 都全图独立 detect 后最近邻匹配。

## 你优先看这些图

先看全局结果：

- `debug/pointboard_probe/validation/pointboard_corrshift_global_norm_disp_before_after.png`
  - 这是目前我最推荐看的 summary figure。
  - 左边是 pointboard correction 前，右边是加 checkerboard `fieldoffset` 后。
  - Tracking 用的是 `center-seeded correlation shift + centroid refine`。

- `debug/pointboard_probe/validation/pointboard_global_norm_disp_before_after.png`
  - 这是旧一点的 independent per-view blob detection + nearest-neighbor matching 版本。
  - 用来对照 corrshift 版，看两种 tracking assumption 下结论是否一致。

再看几个代表性 sample：

- `debug/pointboard_probe/validation/00038_corrshift_fieldoffset_before_after.png`
  - 远距离样本，tracking 很干净，fieldoffset 后 scatter 明显收紧。

- `debug/pointboard_probe/validation/00022_corrshift_fieldoffset_before_after.png`
  - 原来 edge false positives 比较明显的样本。适合看新 tracking 是否避开边缘错检。

- `debug/pointboard_probe/validation/00009_corrshift_fieldoffset_before_after.png`
  - 中等偏难样本，仍有一些厚度，可以看 residual / tracking jitter。

再看 tracking overlay：

- `debug/pointboard_probe/corr_shift_overlays/00038_center_tracks.png`
  - corrshift 版理想样本，基本全点可用。

- `debug/pointboard_probe/corr_shift_overlays/00022_center_tracks.png`
  - 可用点主要丢在边缘 / incomplete crop 区域，行为合理。

如果想诊断 edge false positive：

- `debug/pointboard_probe/remap_overlays/00022_view39_simple_blob.png`
  - radius-mode filtering 后，边缘小 blob 基本被清掉。

- `debug/pointboard_probe/remap_overlays/00009_view30_simple_blob.png`
  - 右边缘 false positive 被去掉后的效果。

- `debug/pointboard_probe/remap_overlays/00038_view59_simple_blob.png`
  - 远距离 board 的 clean detection case。

如果想看 NN tracking 的局部匹配：

- `debug/pointboard_probe/nn_match_overlays/00009_center40_to_view31_crop.png`
- `debug/pointboard_probe/nn_match_overlays/00009_center40_to_view20_crop.png`
- `debug/pointboard_probe/nn_match_overlays/00038_center40_to_view59_crop.png`

## Data Structure

Pointboard raw data root:

```text
E:\rawdata\20251222\pointboard
```

盘点结果：

- 一共 37 个 sample folders：`00002` 到 `00038`。
- 每个 folder 有一张 `Pic_*.bmp`。
- 36 个 folder 有 `SizectorS_DataExport.mpdat`。
- `00033` 没有 `.mpdat`，所以不能参与需要 depth 的 validation。
- BMP 尺寸是 `7000 x 9344`, `uint8`。

命名方式和 checkerboard raw roots 基本一致：

- `E:\rawdata\20251222\checkboard`
- `E:\rawdata\20251222\checkboard2`

## Current Pipeline Contract

读过的 production / MATLAB entry：

- `pipelines/run_checkerboard_preprocess.py`
- `pipelines/run_center_calib.py`
- `pipelines/run_field_calib.py`
- `algorithms/center_calib_matlab/run_center_calibration.m`
- `algorithms/field_calib_matlab/run_field_calibration.m`
- `algorithms/field_calib_matlab/compute_norm_disp.m`

当前 production calibration entry 不是 generic point-set API：

- Center calibration 前端硬编码 `detectCheckerboardPoints`。
- Field calibration 前端也硬编码 checkerboard corner detection。
- 后面的数学部分原则上可以复用，但需要 debug adapter 把 pointboard tracks 转成 `imagePoints / impts2d / center depths` 这种中间格式。

所以 pointboard 现在不适合直接接进 production MATLAB。更稳妥的定位是 independent validation。

## Remap-Based Detection

重要修正：不要在 raw BMP mosaic 上做结论。Raw BMP 是 MLA / sensor-domain mosaic；真正应该检测的是 remapped view image。

相关 debug scripts：

- `debug/pointboard_probe/pointboard_remap_probe.py`
- `debug/pointboard_probe/pointboard_detection_probe.py`

主要 artifacts：

- Remapped stacks: `debug/pointboard_probe/remap/*.tif`
- Mpdat-derived maps: `debug/pointboard_probe/remap/*_x.tif`, `*_y.tif`, `*_z.tif`, `*_z_proj.tif`
- Detection overlays: `debug/pointboard_probe/remap_overlays/*.png`

Detection 方法：

- 先用当前 20251222 `NoScanPreprocessorV2` remap raw pointboard sample。
- 在 remapped view 上检测 dark dots。
- 主方法是 OpenCV `SimpleBlobDetector`。
- fallback 是 DoG / connected-component dark blob。
- `findCirclesGrid` 只作为 conservative attempt，因为 board pattern size 不固定且经常 partial visible。
- 再用 row/column clustering + grid-component filtering 清掉 edge clutter。

## Edge False Positive Fix

最主要的 single-view detection 问题不是圆心 localization，而是边缘 / 背景的 over-detection：

- table holes
- clamp edges
- tape / printed marks
- board boundary texture

现在 debug detector 做了几层过滤：

- 根据 blob radius 做 band-pass。
- radius 不再用简单 median/MAD，而是先找 dominant radius mode，再围绕主峰过滤。
- 在 fitted row/col lattice 里只保留 largest grid component。
- sparse row/column 会被过滤。
- local support 适配 alternating lattice，不强行要求直接 `+/-1` neighbor。

代表性效果：

- `00022 view=39`: fitted points 从 `157` 降到 `133`，grid 回到 `19x14`, occupancy `0.500`。
- `00009 view=30`: 保持 `119` 个 clean points，右侧 edge false positive 被去掉。
- `00038 view=59`: 保持 `133` 个 clean points，grid RMS `2.29 px`。

推荐看图：

- `debug/pointboard_probe/remap_overlays/00022_view39_simple_blob.png`
- `debug/pointboard_probe/remap_overlays/00009_view30_simple_blob.png`
- `debug/pointboard_probe/remap_overlays/00038_view59_simple_blob.png`

## Independent Detection + NN Matching

这是第一条 validation path：

- 每个 view 独立 detect dots。
- 用 center view dots 和 target view dots 做 global shift + nearest-neighbor matching。
- 再计算 normalized disparity vs projected depth。
- 最后把 checkerboard `fieldoffset` 加到 tracked coordinates 上，看 correction 前后 scatter 是否变紧。

脚本：

- `debug/pointboard_probe/pointboard_field_correction_validation.py`

全量结果：

- Samples: 36 个有 depth 的 pointboard samples。
- Global point-view pairs: `84,519`。
- Summary: `debug/pointboard_probe/validation/pointboard_field_correction_validation_summary.csv`
- Global plot: `debug/pointboard_probe/validation/pointboard_global_norm_disp_before_after.png`

Aggregate metrics:

| Metric | Valid samples | Improved samples | Median before | Median after | Median after/before |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trimmed reciprocal-fit RMS | 24 | 21 | 0.0460 | 0.0349 | 0.748 |
| Per-point MAD | 32 | 21 | 0.0253 | 0.0214 | 0.860 |
| Per-view MAD | 32 | 31 | 0.0781 | 0.0546 | 0.673 |

Interpretation:

- 最关键的是 `Per-view MAD`: 31/32 valid samples 改善，median after/before 约 `0.67`。
- 这说明 checkerboard-derived fieldoffset 对 pointboard 这种 independent target 也有效。
- 这个路径的缺点是 target-view independent detection 容易受 edge clutter 和 missed detection 影响。

## Center-Seeded Correlation Shift

这是第二条、更推荐的 validation path：

- 只在 center view detect clean dots。
- 对每个 target view，在 center point 附近 crop search window。
- 用 DoG / high-pass dark-dot response 做 normalized cross-correlation。
- correlation 只负责 association / coarse shift。
- 最终 target coordinate 用 original gray image 里的 local dark-dot weighted centroid refine。
- 每个 view 再做 median-shift outlier rejection。

脚本：

- `debug/pointboard_probe/pointboard_corr_shift_validation.py`

Artifacts：

- Summary CSV: `debug/pointboard_probe/validation/pointboard_corrshift_field_correction_validation_summary.csv`
- Summary JSON: `debug/pointboard_probe/validation/pointboard_corrshift_field_correction_validation_summary.json`
- Global scatter CSV: `debug/pointboard_probe/validation/pointboard_corrshift_global_norm_disp_scatter.csv`
- Global before/after plot: `debug/pointboard_probe/validation/pointboard_corrshift_global_norm_disp_before_after.png`
- Center-track overlays: `debug/pointboard_probe/corr_shift_overlays/`

全量结果：

- Samples: 36 个有 depth 的 samples。
- Global point-view pairs: `104,399`。
- 比 independent detection + NN 的 `84,519` 多，说明 center-seeded tracking 保留了更多有效 tracks。

Aggregate metrics:

| Metric | Valid samples | Improved samples | Median before | Median after | Median after/before |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trimmed reciprocal-fit RMS | 33 | 31 | 0.0582 | 0.0477 | 0.841 |
| Per-point MAD | 36 | 26 | 0.0386 | 0.0363 | 0.969 |
| Per-view MAD | 36 | 35 | 0.0880 | 0.0609 | 0.715 |

Representative samples:

- `00022`: trimmed RMS `0.0403 -> 0.0447`, per-view MAD `0.0755 -> 0.0449`。
- `00038`: trimmed RMS `0.0679 -> 0.0477`, per-view MAD `0.0453 -> 0.0318`。
- `00009`: trimmed RMS `0.1196 -> 0.1065`, per-view MAD `0.0905 -> 0.0766`。

Interpretation:

- Plain NCC alone 不够稳，subpixel jitter 偏大。
- 加上 local dark-dot centroid refine 后，tracking 明显变稳。
- Corrshift 避免了 target-view full-image detection 的 edge false positives，因此更适合作为 pointboard validation 主路径。

## Checkerboard Field Correction Verdict

Pointboard validation 支持当前 20251222 checkerboard field calibration：

- 两条 tracking path 都显示 fieldoffset 后 scatter band 更紧。
- `Per-view MAD` 是最直接对应 view-dependent field correction 的指标，两条路径都大多数样本改善。
- 这说明 correction 不是只拟合 checkerboard-specific artifact；它对 independent pointboard target 也有效。

不过 pointboard 不建议直接替代 checkerboard calibration：

- Board 方向 / anchor 不唯一，存在 180-degree flip 和 row/col origin ambiguity。
- 物理 point spacing 未知时，不能直接做 metric board calibration。
- 当前 production MATLAB front-end 是 checkerboard-specific。
- Pointboard 更适合作为 validation / supplemental diagnostic，而不是 primary calibration source。

## Current Recommendation

短期建议：

- 用 `pointboard_corrshift_global_norm_disp_before_after.png` 作为主图，判断 field correction 是否靠谱。
- 用 `pointboard_global_norm_disp_before_after.png` 作为 independent-detection sanity check。
- 对异常样本，再看 `*_corrshift_fieldoffset_before_after.png` 和 `corr_shift_overlays/*_center_tracks.png`。

如果继续推进：

- 保留 checkerboard 作为 production calibration source。
- 把 pointboard corrshift validation 固化成 debug QA tool。
- 后续可以加 sample-level dashboard，把 `before/after RMS`, `per-view MAD`, usable tracks, depth range 放在一张表里。

