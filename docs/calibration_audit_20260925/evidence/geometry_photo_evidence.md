# 后端几何/光度研究证据审阅
日期：2026-09-25。只读审阅；未运行标定、设备、SSH。历史结果不是当前独立复测。
## 关键边界
- 内部observed shift为target-center正向投影/||uv||²；导出coef.a/c取负，runtime model disparity=-observed shift，指南负号与导出相容。
- b在现役拟合中锁为0；旧PnP采样对照按SL均值缩放，不是独立metric验证。
- 旧interp光度probe与现役prefield光度细化delta符号/输入语义不同。
- AGE术语尚未确认；edge代码存在。
- 下方数字来自本次读取的历史产物；source代码仅证明实现，非实验成功。

## GEO-001 — SL投影坐标与单位
方法：T旋转与平移映射，渲染深度；t /1000 后输出depth *1000

子集：各dataset配置指定public sets

等级：当前重核(代码)；状态：现役；独立重算：否。
数字/样本：
```json
{
  "translation_input": "mm",
  "renderer": "m",
  "public_depth": "mm"
}
```
证据：
- `D:\BBNC\LF_calibration_v2\algorithms\depth_projection\project_depth.py:87` — `t = mat['T']`
- `D:\BBNC\LF_calibration_v2\docs\asset_contracts.md:68` — `center-view depth sidecar`
边界：未重跑SL投影；深度属于prefield中心坐标，不得误认为field校正结果
复用入口：pipelines/run_project_prefield_depths.py

## GEO-002 — 视差符号、尺度与fieldoffset
方法：target-center二维位移投影到uv后除||uv||²；field以像素dx/dy加到观测坐标，图像反向warp用x-shift

子集：现役MATLAB field calibration

等级：当前重核(代码)；状态：现役；导出符号已澄清；独立重算：否。
数字/样本：
```json
{
  "uv_order": "vu",
  "component_order": "xy",
  "block_order": "xy"
}
```
证据：
- `D:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\run_field_calibration.m:155` — `impts2d_valid(:, :, idx) -`
- `D:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\compute_norm_disp.m:11` — `norm_disp(:, k) =`
- `D:\BBNC\LF_calibration_v2\pipelines\run_apply_fieldoffset.py:92` — `wx = (xx -`
- `D:\BBNC\LF_calibration_v2\docs\field_offset_calibration_guide.md:31` — `D_{model} = -`
边界：更正：导出coef.a/c取负（run_field_calibration.m:442-444），指南负号与runtime coef相容；内部field系数与导出coef必须分层，不能跨来源直接套。归一化单位为pixel/angular-grid-step，不是raw sensor pixel；未验证网络输出符号
复用入口：pipelines/run_field_calib.py; pipelines/run_apply_fieldoffset.py

## GEO-003 — coef b是否自由
方法：公式a/(z+b)+c，但拟合上下界强制b=0；中心a,c拟合，局部a固定、c拟合并折算offset

子集：现役checkerboard分块

等级：当前重核(代码)；状态：现役；独立重算：否。
数字/样本：
```json
{
  "b": 0
}
```
证据：
- `D:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\createFit.m:26` — `opts.Lower`
- `D:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\createFit.m:27` — `opts.Upper`
- `D:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\obj_aberration.m:44` — `opts.Lower = [fa`
- `D:\BBNC\LF_calibration_v2\algorithms\field_calib_matlab\run_field_calibration.m:443` — `coef.b =`
边界：不能把三字段格式称为自由三参数模型；不同dataset、remap、视角步长、field/photometric版本不得仅因mat字段同名混用
复用入口：algorithms/field_calib_matlab/createFit.m

## GEO-004 — PnP corner sampling已有能力及独立性
方法：构建棋盘物理角点+solvePnP，并与projected bilinear/local-plane采样比较；后续将PnP深度缩放至SL均值

子集：脚本CLI指定，默认路径须复核

等级：仅代码；状态：已归档；独立重算：否。
数字/样本：
```json
{}
```
证据：
- `D:\BBNC\LF_calibration_v2\archive\field_disparity_analysis\disparity_depth_sampling_comparison.py:111` — `def estimate_depth_pnp`
- `D:\BBNC\LF_calibration_v2\archive\field_disparity_analysis\disparity_depth_sampling_comparison.py:467` — `scale_factor =`
- `D:\BBNC\LF_calibration_v2\archive\field_disparity_analysis\disparity_depth_sampling_comparison.py:102` — `Standard fallback camera matrix`
边界：存在真实PnP，但scaled-to-projected非独立metric验证；fallback K、棋盘尺寸和旧debug导入路径必须显式复核
复用入口：archive/field_disparity_analysis/disparity_depth_sampling_comparison.py --include-pnp

## GEO-005 — 借K与重估外参
方法：借源dataset K，当前dataset自身2D-3D correspondences solvePnPRansac+solvePnP；staging原子替换

子集：center_calib.intrinsic_source配置dataset

等级：历史产物+当前代码；状态：现役；独立重算：否。
数字/样本：
```json
{
  "documented_1031_mean_px_before": 1.64,
  "documented_after": 0.301
}
```
证据：
- `D:\BBNC\LF_calibration_v2\pipelines\run_center_calib.py:50` — `cv2.solvePnPRansac`
- `D:\BBNC\LF_calibration_v2\pipelines\run_center_calib.py:182` — `os.replace`
- `D:\BBNC\LF_calibration_v2\docs\mirror_analysis.md:155` — `0.301`
边界：重投影误差是在标定对应点上的拟合误差，非独立深度误差；本轮未重算
复用入口：pipelines/run_center_calib.py

## GEO-006 — EPI与per-view corners比较
方法：A逐视角角点+线性拟合；B中心角点位置EPI结构张量斜率

子集：20251222/checkboard_remap/00002.tif

等级：历史产物；状态：已归档；独立重算：否。
数字/样本：
```json
{
  "views": 25,
  "center_view": 40,
  "corners": 88
}
```
证据：
- `D:\BBNC\LF_calibration_v2\archive\field_disparity_analysis\epi_slope_vs_perview.py:3` — `Method A`
- `D:\BBNC\LF_calibration_v2\archive\field_disparity_analysis\epi_slope_probe__00002__summary.json:40` — `"corners"`
- `D:\BBNC\LF_calibration_v2\archive\field_disparity_analysis\epi_slope_vs_perview__slope_comparison.csv:1` — `corner_id`
边界：单样本方法差异表不是精度真值；归档注释仍指debug旧路径
复用入口：archive/field_disparity_analysis/epi_slope_vs_perview.py

## GEO-007 — edge及AGE来源
方法：edge脚本亚像素梯度峰+区域统计；相关源码/研究目录精确AGE/age词未命中

子集：edge硬编码20260524/checker_remap与field_calib_assets

等级：仅代码；状态：实验；独立重算：否。
数字/样本：
```json
{}
```
证据：
- `D:\BBNC\LF_calibration_v2\debug\test_edge_detection.py:12` — `def subpixel_edge`
- `D:\BBNC\LF_calibration_v2\debug\test_edge_detection.py:43` — `remap_dir =`
- `D:\BBNC\LF_calibration_v2\debug\test_edge_detection.py:171` — `edge_linearity_verification.png`
边界：AGE未确认含义，不能代指edge；未找到可据以引用的文本汇总，输出PNG应另看；路径和ROI均硬编码
复用入口：debug/test_edge_detection.py

## GEO-008 — pointboard是否独立支持checkerboard field
方法：独立dot NN和center-seeded NCC+centroid两种tracking；校正前后scatter比较

子集：20251222 pointboard 00002..00038，排除无mpdat 00033

等级：历史产物；状态：已归档；独立重算：否。
数字/样本：
```json
{
  "depth_samples": 36,
  "NN_pairs": 84519,
  "corrshift_pairs": 104399,
  "NN_per_view_MAD_improved": "31/32",
  "corrshift_per_view_MAD_improved": "35/36",
  "corrshift_MAD_median_before": 0.088,
  "corrshift_MAD_median_after": 0.0609
}
```
证据：
- `D:\BBNC\LF_calibration_v2\archive\pointboard_probe\pointboard_probe__pointboard_probe_report.md:216` — `104,399`
- `D:\BBNC\LF_calibration_v2\archive\pointboard_probe\pointboard_probe__validation__pointboard_corrshift_field_correction_validation_summary.json:2` — `{`
边界：独立target不等于独立深度系统；依赖相同SL投影；部分RMS会恶化(00022 .0403→.0447)。原debug大图路径归档后可能缺失
复用入口：archive/pointboard_probe/pointboard_probe__pointboard_corr_shift_validation.py

## GEO-009 — 光度delta符号版本
方法：旧probe在interp上学delta，temporary_asset采用corner-delta；现役prefield输入，corner+delta

子集：旧20251222 pointboard 8样本；现役各配置

等级：历史产物+当前代码；状态：旧实验/现役已分离；独立重算：否。
数字/样本：
```json
{
  "old_point_heldout_improvement_fraction": 0.0913970806313443
}
```
证据：
- `D:\BBNC\LF_calibration_v2\debug\photometric_warp_probe\summary.json:433` — `fieldoffset_new = fieldoffset_corner - delta`
- `D:\BBNC\LF_calibration_v2\pipelines\run_photometric_field_refine.py:294` — `final fieldoffset = corner + photometric_delta`
- `D:\BBNC\LF_calibration_v2\docs\asset_contracts.md:89` — `Image-level held-out`
边界：旧point级split不可冒充image heldout；旧interp输入probe不可和现役prefield生产资产直接拼接。loss下降非深度精度证明
复用入口：pipelines/run_photometric_field_refine.py

## GEO-010 — PSF与深度趋势
方法：三组bright spot跨视角跟踪，形状+视差/深度相关

子集：20260604 PSF候选；upper_left 6/lower_left 9/center 8

等级：历史产物；状态：实验；独立重算：否。
数字/样本：
```json
{
  "all_corr_disp_inv_z": 0.4803,
  "center_corr_disp_inv_z": 0.2698,
  "center_max_axis_ratio": 4687,
  "upper_left_max_axis_ratio": 5502
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\psf_depth_shape_analysis\summary.txt:29` — `corr(disp,1/z)`
- `D:\BBNC\LF_calibration_v2\tmp\psf_depth_shape_analysis\psf_disparity_shape_metrics.csv:1` — `group,sample`
- `D:\BBNC\LF_calibration_v2\tmp\psf_depth_shape_analysis\psf_view_tracks.csv:1` — `sample`
- `D:\BBNC\LF_calibration_v2\tmp\psf_center_find\center_view_bright_spots.csv:1` — `sample`
边界：多数spot面积1~2px，axis ratio巨大且circularity可6.283，欠采样形状指标不可视为可靠像差估计；相关性弱，不支持depth/PSF标定成功
复用入口：tmp/psf_depth_shape_analysis/*.csv（生成代码未在本轮定位）

## GEO-011 — 旧仓库演变与失效风险
方法：旧obj_aberration逐分量mask除uv；v2改为向量投影。旧estimateSubpixelDisparity支持interp/FFT、optimizePose多起点优化

子集：D:/BBNC/LF_calibration 历史版本

等级：仅代码；状态：历史；独立重算：否。
数字/样本：
```json
{
  "optimizePose_starts": 10,
  "translation_z_bound": "t0 +/-5, 注释却说50%"
}
```
证据：
- `D:\BBNC\LF_calibration\obj_aberration.m:32` — `mask = uv_offsets == 0`
- `D:\BBNC\LF_calibration\utils\estimateSubpixelDisparity.m:35` — `imwriteTFmeta`
- `D:\BBNC\LF_calibration\optimizePose.m:24` — `lb =`
边界：旧mask与除法布局需单独验证；旧亚像素函数会写debug.tif，不能直接当只读工具运行；旧系数不应混用
复用入口：D:/BBNC/LF_calibration/{lidar_calib.m,optimizePose.m,test_estimateSubpixelDisparity.m}

## GEO-HIST-12 — 光度/分块历史结果 photometric_ablation_20260529/samples16_views36.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20251222

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20251222",
  "set_names": [
    "pointboard",
    "checkerboard"
  ],
  "cell_grid": {
    "nx": 4,
    "ny": 3
  },
  "fit": {
    "initial_train": 0.02342383563518524,
    "initial_held_out": 0.02301141619682312,
    "final_train": 0.01900431513786316,
    "final_held_out": 0.018622301518917084,
    "best_iter": 30,
    "held_out_improvement_fraction": 0.1907363997228464
  },
  "image_heldout": {
    "all_fit_images": {
      "sample_count": 14,
      "initial_all_points": 0.023293523117899895,
      "final_all_points": 0.01887720637023449,
      "obs": 1541934,
      "improvement_fraction": 0.18959419428792587
    },
    "all_heldout_images": {
      "sample_count": 2,
      "initial_all_points": 0.027120813727378845,
      "final_all_points": 0.023380279541015625,
      "obs": 220865,
      "improvement_fraction": 0.13792116357434725
    },
    "checkerboard_fit_images": {
      "sample_count": 7,
      "initial_all_points": 0.028028080239892006,
      "final_all_points": 0.021846193820238113,
      "obs": 771118,
      "improvement_fraction": 0.2205604653170392
    },
    "checkerboard_heldout_images": {
      "sample_count": 1,
      "initial_all_points": 0.030006134882569313,
      "final_all_points": 0.023718202486634254,
      "obs": 110546,
      "improvement_fraction": 0.2095548933757458
    },
    "pointboard_fit_images": {
      "sample_count": 7,
      "initial_all_points": 0.018558964133262634,
      "final_all_points": 0.015908217057585716,
      "obs": 770816,
      "improvement_fraction": 0.14282839584382134
    },
    "pointboard_heldout_images": {
      "sample_count": 1,
      "initial_all_points": 0.024235496297478676,
      "final_all_points": 0.023042358458042145,
      "obs": 110319,
      "improvement_fraction": 0.04923100500156287
    }
  },
  "asset": {
    "path": "tmp\\photometric_ablation_20260529\\samples16_views36.mat",
    "selected_views": 36,
    "fieldoffset_shape": [
      4,
      3,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.5418734790139281,
      "p95": 1.2562002977188922,
      "max": 1.4576620059474965
    },
    "final_minus_corner_norm_px": {
      "mean": 0.4524056672368552,
      "p95": 0.8992291492042026,
      "max": 1.1803980296282004
    }
  },
  "samples": [
    {
      "set": "pointboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00002_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00003_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00004",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00004_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00005_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00006",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00006_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00007_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00008_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00002_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00003_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00005_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00006_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00007",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00007_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00008_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00010_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_ablation_20260529\samples16_views36.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-13 — 光度/分块历史结果 photometric_ablation_20260529/samplesfull_views24.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20251222

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20251222",
  "set_names": [
    "pointboard",
    "checkerboard"
  ],
  "cell_grid": {
    "nx": 4,
    "ny": 3
  },
  "fit": {
    "initial_train": 0.02899622730910778,
    "initial_held_out": 0.029065459966659546,
    "final_train": 0.02668529935181141,
    "final_held_out": 0.026752064004540443,
    "best_iter": 48,
    "held_out_improvement_fraction": 0.07959261490348876
  },
  "image_heldout": {
    "all_fit_images": {
      "sample_count": 65,
      "initial_all_points": 0.029009683057665825,
      "final_all_points": 0.026697484776377678,
      "obs": 4592264,
      "improvement_fraction": 0.07970436204669762
    },
    "all_heldout_images": {
      "sample_count": 15,
      "initial_all_points": 0.0307732243090868,
      "final_all_points": 0.02853950671851635,
      "obs": 1066647,
      "improvement_fraction": 0.07258640070130291
    },
    "checkerboard_fit_images": {
      "sample_count": 36,
      "initial_all_points": 0.03306012973189354,
      "final_all_points": 0.030262509360909462,
      "obs": 2479121,
      "improvement_fraction": 0.0846221836898957
    },
    "checkerboard_heldout_images": {
      "sample_count": 8,
      "initial_all_points": 0.034837108105421066,
      "final_all_points": 0.03207799792289734,
      "obs": 557500,
      "improvement_fraction": 0.07920032208684903
    },
    "pointboard_fit_images": {
      "sample_count": 29,
      "initial_all_points": 0.02398153766989708,
      "final_all_points": 0.022271934896707535,
      "obs": 2113143,
      "improvement_fraction": 0.0712882883792531
    },
    "pointboard_heldout_images": {
      "sample_count": 7,
      "initial_all_points": 0.02612878382205963,
      "final_all_points": 0.02449551783502102,
      "obs": 509147,
      "improvement_fraction": 0.06250830494681127
    }
  },
  "asset": {
    "path": "tmp\\photometric_ablation_20260529\\samplesfull_views24.mat",
    "selected_views": 24,
    "fieldoffset_shape": [
      4,
      3,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.10780338705650552,
      "p95": 0.3916039241514281,
      "max": 0.648449430823205
    },
    "final_minus_corner_norm_px": {
      "mean": 0.041846333481163664,
      "p95": 0.12643967747522394,
      "max": 0.23431894511821996
    }
  },
  "samples": [
    {
      "set": "pointboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00002_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00003_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00004",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00004_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00005_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00006",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00006_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00007_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00008_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00009_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00010_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00011",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00011_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00012",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00012_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00013_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00014_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00015_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00016",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00016_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00017",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00017_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00018_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00019_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00020",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00020_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00021",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00021_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00022",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00022_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00023",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00023.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00023_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00024",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00024.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00024_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00025",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00025.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00025_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00026",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00026.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00026_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00027",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00027.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00027_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00028",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00028.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00028_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00029",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00029.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00029_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00030",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00030.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00030_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00031",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00031.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00031_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00032",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00032.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00032_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00034",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00034.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00034_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00035",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00035.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00035_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00036",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00036.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00036_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00037",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00037.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00037_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00038",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00038.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00038_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00002_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00003_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00005_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00006_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00007",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00007_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00008_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00010_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00011_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00012",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00012_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00013_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00014_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00015_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00016",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00016_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00017",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00017_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00018_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00019_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00020",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00020_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00021",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00021_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00022",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00022_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00023",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00023.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00023_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00024",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00024.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00024_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00025",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00025.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00025_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00026",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00026.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00026_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00027",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00027.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00027_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00028",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00028.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00028_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00029",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00029.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00029_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00030",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00030.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00030_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00031",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00031.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00031_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00032",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00032.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00032_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00033",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00033.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00033_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00034",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00034.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00034_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00035",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00035.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00035_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00036",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00036.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00036_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00037",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00037.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00037_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00038",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00038.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00038_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00039",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00039.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00039_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00040",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00040.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00040_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00041",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00041.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00041_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00042",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00042.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00042_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00043",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00043.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00043_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00044",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00044.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00044_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00045",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00045.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00045_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00046",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00046.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00046_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_ablation_20260529\samplesfull_views24.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-14 — 光度/分块历史结果 photometric_ablation_20260529/samplesfull_views36.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20251222

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20251222",
  "set_names": [
    "pointboard",
    "checkerboard"
  ],
  "cell_grid": {
    "nx": 4,
    "ny": 3
  },
  "fit": {
    "initial_train": 0.02899276278913021,
    "initial_held_out": 0.02906939946115017,
    "final_train": 0.02662462182343006,
    "final_held_out": 0.026698382571339607,
    "best_iter": 48,
    "held_out_improvement_fraction": 0.08156401349051982
  },
  "image_heldout": {
    "all_fit_images": {
      "sample_count": 65,
      "initial_all_points": 0.029008574783802032,
      "final_all_points": 0.026639144867658615,
      "obs": 6888625,
      "improvement_fraction": 0.0816803284477965
    },
    "all_heldout_images": {
      "sample_count": 15,
      "initial_all_points": 0.030714422464370728,
      "final_all_points": 0.028440378606319427,
      "obs": 1600004,
      "improvement_fraction": 0.0740383075960237
    },
    "checkerboard_fit_images": {
      "sample_count": 36,
      "initial_all_points": 0.03305189311504364,
      "final_all_points": 0.030165251344442368,
      "obs": 3718828,
      "improvement_fraction": 0.08733665453151945
    },
    "checkerboard_heldout_images": {
      "sample_count": 8,
      "initial_all_points": 0.034823644906282425,
      "final_all_points": 0.031991131603717804,
      "obs": 836256,
      "improvement_fraction": 0.08133879466631065
    },
    "pointboard_fit_images": {
      "sample_count": 29,
      "initial_all_points": 0.023989278823137283,
      "final_all_points": 0.022261904552578926,
      "obs": 3169797,
      "improvement_fraction": 0.07200609419289136
    },
    "pointboard_heldout_images": {
      "sample_count": 7,
      "initial_all_points": 0.026018166914582253,
      "final_all_points": 0.024382377043366432,
      "obs": 763748,
      "improvement_fraction": 0.06287106530548923
    }
  },
  "asset": {
    "path": "tmp\\photometric_ablation_20260529\\samplesfull_views36.mat",
    "selected_views": 36,
    "fieldoffset_shape": [
      4,
      3,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.1637337283267022,
      "p95": 0.4308800156837548,
      "max": 0.6484296425018847
    },
    "final_minus_corner_norm_px": {
      "mean": 0.06204578296091427,
      "p95": 0.13318469927624724,
      "max": 0.2618777381854638
    }
  },
  "samples": [
    {
      "set": "pointboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00002_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00003_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00004",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00004_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00005_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00006",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00006_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00007_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00008_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00009_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00010_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00011",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00011_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00012",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00012_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00013_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00014_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00015_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00016",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00016_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00017",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00017_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00018_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00019_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00020",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00020_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00021",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00021_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00022",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00022_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00023",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00023.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00023_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00024",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00024.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00024_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00025",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00025.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00025_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00026",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00026.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00026_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00027",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00027.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00027_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00028",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00028.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00028_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00029",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00029.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00029_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00030",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00030.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00030_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00031",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00031.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00031_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00032",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00032.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00032_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00034",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00034.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00034_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00035",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00035.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00035_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00036",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00036.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00036_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00037",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00037.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00037_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00038",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00038.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\pointboard_remap\\00038_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00002_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00003_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00005_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00006_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00007",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00007_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00008_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00010_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00011_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00012",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00012_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00013_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00014_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00015_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00016",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00016_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00017",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00017_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00018_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00019_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00020",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00020_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00021",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00021_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00022",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00022_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00023",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00023.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00023_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00024",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00024.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00024_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00025",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00025.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00025_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00026",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00026.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00026_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00027",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00027.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00027_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00028",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00028.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00028_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00029",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00029.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00029_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00030",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00030.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00030_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00031",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00031.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00031_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00032",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00032.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00032_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00033",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00033.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00033_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00034",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00034.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00034_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00035",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00035.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00035_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00036",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00036.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00036_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00037",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00037.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00037_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00038",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00038.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00038_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00039",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00039.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00039_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00040",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00040.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00040_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00041",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00041.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00041_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00042",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00042.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00042_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00043",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00043.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00043_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00044",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00044.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00044_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00045",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00045.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00045_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00046",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00046.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20251222\\checkboard_remap\\00046_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_ablation_20260529\samplesfull_views36.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-15 — 光度/分块历史结果 photometric_candidates_fixed_field_heldout/20260524_summary.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20260524

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20260524",
  "set_names": [
    "checkerboard",
    "checkerboard2",
    "pointboard"
  ],
  "cell_grid": {
    "nx": 3,
    "ny": 2
  },
  "fit": {
    "initial_loss": 0.03430543839931488,
    "final_loss": 0.03288141265511513,
    "best_iter": 42,
    "obs": 2521832,
    "improvement_fraction": 0.04151020393979843
  },
  "image_heldout": {
    "all_fit_images": {
      "sample_count": 47,
      "initial_all_points": 0.03430543839931488,
      "final_all_points": 0.03288141265511513,
      "obs": 2521823,
      "improvement_fraction": 0.04151020393979843
    },
    "all_heldout_images": {
      "sample_count": 13,
      "initial_all_points": 0.03326768800616264,
      "final_all_points": 0.03242693841457367,
      "obs": 709632,
      "improvement_fraction": 0.025272257916848027
    },
    "checkerboard_fit_images": {
      "sample_count": 21,
      "initial_all_points": 0.03500258922576904,
      "final_all_points": 0.034867774695158005,
      "obs": 1136412,
      "improvement_fraction": 0.003851558801592518
    },
    "checkerboard_heldout_images": {
      "sample_count": 6,
      "initial_all_points": 0.032825298607349396,
      "final_all_points": 0.0332634337246418,
      "obs": 331776,
      "improvement_fraction": -0.013347483065829849
    },
    "checkerboard2_fit_images": {
      "sample_count": 17,
      "initial_all_points": 0.03839407488703728,
      "final_all_points": 0.03500013425946236,
      "obs": 887780,
      "improvement_fraction": 0.08839751022939202
    },
    "checkerboard2_heldout_images": {
      "sample_count": 5,
      "initial_all_points": 0.03556635230779648,
      "final_all_points": 0.0327797457575798,
      "obs": 267264,
      "improvement_fraction": 0.07834951771553543
    },
    "pointboard_fit_images": {
      "sample_count": 9,
      "initial_all_points": 0.024955760687589645,
      "final_all_points": 0.024244530126452446,
      "obs": 497631,
      "improvement_fraction": 0.02849965465051483
    },
    "pointboard_heldout_images": {
      "sample_count": 2,
      "initial_all_points": 0.028848204761743546,
      "final_all_points": 0.029035406187176704,
      "obs": 110592,
      "improvement_fraction": -0.006489188044082806
    }
  },
  "input_stack_semantics": ".tif is the pre-fieldoffset input domain",
  "fieldoffset_refine_semantics": "corner init plus photometric_delta",
  "asset": {
    "path": "tmp\\photometric_candidates_fixed_field_heldout\\20260524_field_calibration_photometric_heldout.mat",
    "selected_views": 36,
    "fieldoffset_shape": [
      3,
      2,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.12107808382435792,
      "p95": 0.2925051137198364,
      "max": 0.42665206530610666
    },
    "final_minus_corner_norm_px": {
      "mean": 0.1210780838243579,
      "p95": 0.2925051137198364,
      "max": 0.42665206530610666
    }
  },
  "samples": [
    {
      "set": "checkerboard",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00001_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00002_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00003_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00004",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00004_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00005_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00006_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00007_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00008",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00008_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00010_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00011_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00012",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00012_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00013_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00014_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00015_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00016",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00016_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00017",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00017_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00018_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00019_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00020",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00020_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00021",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00021_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00022",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00022_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00023",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00023.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00023_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00024",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00024.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00024_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00025",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00025.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00025_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00026",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00026.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00026_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00027",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00027.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00027_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00001_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00002_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00003_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00004",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00004_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00005_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00006_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00007_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00008",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00008_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00010_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00011_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00012",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00012_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00013_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00014_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00015_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00016",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00016_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00017",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00017_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00018_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00019_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00020",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00020_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00021",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00021_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00022",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00022_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00002_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00003_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00004",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00004_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00005",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00005_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00006_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00007_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00008_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00009",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00009_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00010_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00011_z_proj.tif"
    },
    {
      "set": "pointboard",
      "name": "00012",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\pointboard_remap\\00012_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_candidates_fixed_field_heldout\20260524_summary.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-16 — 光度/分块历史结果 photometric_candidates_fixed_field_heldout/20260526_2_summary.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20260526_2

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20260526_2",
  "set_names": [
    "checkerboard",
    "real1"
  ],
  "cell_grid": {
    "nx": 4,
    "ny": 3
  },
  "fit": {
    "initial_loss": 0.024617310613393784,
    "final_loss": 0.02417191118001938,
    "best_iter": 48,
    "obs": 4630739,
    "improvement_fraction": 0.01809293632311208
  },
  "image_heldout": {
    "all_fit_images": {
      "sample_count": 47,
      "initial_all_points": 0.024617310613393784,
      "final_all_points": 0.02417191118001938,
      "obs": 4630739,
      "improvement_fraction": 0.01809293632311208
    },
    "all_heldout_images": {
      "sample_count": 15,
      "initial_all_points": 0.025669140741229057,
      "final_all_points": 0.02523564174771309,
      "obs": 1523147,
      "improvement_fraction": 0.016887943304611453
    },
    "checkerboard_fit_images": {
      "sample_count": 24,
      "initial_all_points": 0.02843085117638111,
      "final_all_points": 0.02778587117791176,
      "obs": 2134781,
      "improvement_fraction": 0.022685919407336243
    },
    "checkerboard_heldout_images": {
      "sample_count": 8,
      "initial_all_points": 0.030891941860318184,
      "final_all_points": 0.030267933383584023,
      "obs": 758219,
      "improvement_fraction": 0.02019971679202604
    },
    "real1_fit_images": {
      "sample_count": 23,
      "initial_all_points": 0.020637961104512215,
      "final_all_points": 0.020400820299983025,
      "obs": 2495958,
      "improvement_fraction": 0.011490515139954518
    },
    "real1_heldout_images": {
      "sample_count": 7,
      "initial_all_points": 0.019700227305293083,
      "final_all_points": 0.01948445290327072,
      "obs": 764928,
      "improvement_fraction": 0.010952888952930366
    }
  },
  "input_stack_semantics": ".tif is the pre-fieldoffset input domain",
  "fieldoffset_refine_semantics": "corner init plus photometric_delta",
  "asset": {
    "path": "tmp\\photometric_candidates_fixed_field_heldout\\20260526_2_field_calibration_photometric_heldout.mat",
    "selected_views": 36,
    "fieldoffset_shape": [
      4,
      3,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.0504769321054003,
      "p95": 0.15246238617796506,
      "max": 0.2201034035690429
    },
    "final_minus_corner_norm_px": {
      "mean": 0.0504769321054003,
      "p95": 0.15246238617796506,
      "max": 0.2201034035690429
    }
  },
  "samples": [
    {
      "set": "checkerboard",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00001_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00002_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00003_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00004",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00004_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00005_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00006_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00007_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00008",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00008_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00010_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00011_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00012",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00012_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00013_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00014_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00015_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00016",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00016_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00017",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00017_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00018_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00019_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00020",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00020_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00021",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00021_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00022",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00022_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00023",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00023.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00023_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00024",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00024.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00024_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00025",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00025.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00025_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00026",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00026.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00026_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00027",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00027.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00027_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00028",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00028.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00028_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00029",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00029.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00029_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00030",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00030.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00030_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00031",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00031.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00031_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00032",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00032.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00032_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00001_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00002_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00003_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00004",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00004_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00005_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00006_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00007_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00008",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00008_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00009_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00010_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00011_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00012",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00012_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00013_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00014",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00014_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00015_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00016",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00016_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00017",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00017_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00018",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00018_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00019",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00019.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00019_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00020",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00020.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00020_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00021",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00021.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00021_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00022",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00022.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00022_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00024",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00024.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00024_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00025",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00025.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00025_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00026",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00026.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00026_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00027",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00027.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00027_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00028",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00028.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00028_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00029",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00029.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00029_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00030",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00030.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00030_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00031",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00031.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\real_remap\\00031_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_candidates_fixed_field_heldout\20260526_2_summary.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-17 — 光度/分块历史结果 photometric_candidates_fixed_field_heldout/20260526_summary.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20260526

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20260526",
  "set_names": [
    "checkerboard",
    "real1"
  ],
  "cell_grid": {
    "nx": 4,
    "ny": 3
  },
  "fit": {
    "initial_loss": 0.03464803472161293,
    "final_loss": 0.033223263919353485,
    "best_iter": 60,
    "obs": 871956,
    "improvement_fraction": 0.041121258787318586
  },
  "image_heldout": {
    "all_fit_images": {
      "sample_count": 21,
      "initial_all_points": 0.03464803472161293,
      "final_all_points": 0.033223263919353485,
      "obs": 871956,
      "improvement_fraction": 0.041121258787318586
    },
    "all_heldout_images": {
      "sample_count": 7,
      "initial_all_points": 0.03690046817064285,
      "final_all_points": 0.03593507409095764,
      "obs": 248940,
      "improvement_fraction": 0.026162109250777908
    },
    "checkerboard_fit_images": {
      "sample_count": 12,
      "initial_all_points": 0.037786077708005905,
      "final_all_points": 0.03603889048099518,
      "obs": 501048,
      "improvement_fraction": 0.04623891477999429
    },
    "checkerboard_heldout_images": {
      "sample_count": 4,
      "initial_all_points": 0.03815389424562454,
      "final_all_points": 0.03677370026707649,
      "obs": 137628,
      "improvement_fraction": 0.036174393357142814
    },
    "real1_fit_images": {
      "sample_count": 9,
      "initial_all_points": 0.03046398051083088,
      "final_all_points": 0.029469098895788193,
      "obs": 370908,
      "improvement_fraction": 0.03265763693253991
    },
    "real1_heldout_images": {
      "sample_count": 3,
      "initial_all_points": 0.035229235887527466,
      "final_all_points": 0.03481690585613251,
      "obs": 111312,
      "improvement_fraction": 0.011704200247526218
    }
  },
  "input_stack_semantics": ".tif is the pre-fieldoffset input domain",
  "fieldoffset_refine_semantics": "corner init plus photometric_delta",
  "asset": {
    "path": "tmp\\photometric_candidates_fixed_field_heldout\\20260526_field_calibration_photometric_heldout.mat",
    "selected_views": 36,
    "fieldoffset_shape": [
      4,
      3,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.06106657677176763,
      "p95": 0.2861072733360341,
      "max": 0.7548611263599262
    },
    "final_minus_corner_norm_px": {
      "mean": 0.06106657677176764,
      "p95": 0.2861072733360341,
      "max": 0.7548611263599262
    }
  },
  "samples": [
    {
      "set": "checkerboard",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00001_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00003_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00004",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00004_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00006",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00006_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00007_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00008",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00008_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00009_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00010",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00010_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00011_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00012",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00012_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00013",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00013.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00013_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00014",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00014.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00014_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00015",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00015.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00015_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00016",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00016.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00016_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00017",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00017.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00017_z_proj.tif"
    },
    {
      "set": "checkerboard",
      "name": "00018",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00018.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00018_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00001_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00002",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00002.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00002_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00003",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00003.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00003_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00004",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00004.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00004_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00005",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00005.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00005_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00006",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00006.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00006_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00007",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00007.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00007_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00008",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00008.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00008_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00009",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00009.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00009_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00010",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00010.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00010_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00011",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00011.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00011_z_proj.tif"
    },
    {
      "set": "real1",
      "name": "00012",
      "image_split": "heldout",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00012.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\real_remap\\00012_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_candidates_fixed_field_heldout\20260526_summary.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-18 — 光度/分块历史结果 photometric_smoke_fixed_field/20260524_summary.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20260524

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20260524",
  "set_names": [
    "checkerboard",
    "checkerboard2",
    "pointboard"
  ],
  "cell_grid": {
    "nx": 3,
    "ny": 2
  },
  "fit": {
    "initial_loss": 0.03442354127764702,
    "final_loss": 0.033682454377412796,
    "best_iter": 1,
    "obs": 1536,
    "improvement_fraction": 0.02152849104794016
  },
  "input_stack_semantics": ".tif is the pre-fieldoffset input domain",
  "fieldoffset_refine_semantics": "corner init plus photometric_delta",
  "asset": {
    "path": "D:\\BBNC\\LF_calibration_v2\\tmp\\photometric_smoke_fixed_field\\20260524_photometric_smoke.mat",
    "selected_views": 4,
    "fieldoffset_shape": [
      3,
      2,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.007644086729126041,
      "p95": 0.07070914805933555,
      "max": 0.07071013653172224
    },
    "final_minus_corner_norm_px": {
      "mean": 0.007644086729126041,
      "p95": 0.07070914805933555,
      "max": 0.07071013653172224
    }
  },
  "samples": [
    {
      "set": "checkerboard",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker_remap\\00001_z_proj.tif"
    },
    {
      "set": "checkerboard2",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260524\\checker2_remap\\00001_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_smoke_fixed_field\20260524_summary.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-19 — 光度/分块历史结果 photometric_smoke_fixed_field/20260526_2_summary.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20260526_2

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20260526_2",
  "set_names": [
    "checkerboard"
  ],
  "cell_grid": {
    "nx": 4,
    "ny": 3
  },
  "fit": {
    "initial_loss": 0.032744139432907104,
    "final_loss": 0.031409189105033875,
    "best_iter": 1,
    "obs": 1152,
    "improvement_fraction": 0.040769137653122615
  },
  "input_stack_semantics": ".tif is the pre-fieldoffset input domain",
  "fieldoffset_refine_semantics": "corner init plus photometric_delta",
  "asset": {
    "path": "D:\\BBNC\\LF_calibration_v2\\tmp\\photometric_smoke_fixed_field\\20260526_2_photometric_smoke.mat",
    "selected_views": 4,
    "fieldoffset_shape": [
      4,
      3,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.005732973896593767,
      "p95": 0.07070836768199519,
      "max": 0.0707103419975475
    },
    "final_minus_corner_norm_px": {
      "mean": 0.005732973896593767,
      "p95": 0.07070836768199519,
      "max": 0.0707103419975475
    }
  },
  "samples": [
    {
      "set": "checkerboard",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526_2\\checker_remap\\00001_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_smoke_fixed_field\20260526_2_summary.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-20 — 光度/分块历史结果 photometric_smoke_fixed_field/20260526_summary.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20260526

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20260526",
  "set_names": [
    "checkerboard"
  ],
  "cell_grid": {
    "nx": 4,
    "ny": 3
  },
  "fit": {
    "initial_loss": 0.04276609048247337,
    "final_loss": 0.039827555418014526,
    "best_iter": 1,
    "obs": 768,
    "improvement_fraction": 0.06871180019747498
  },
  "input_stack_semantics": ".tif is the pre-fieldoffset input domain",
  "fieldoffset_refine_semantics": "corner init plus photometric_delta",
  "asset": {
    "path": "D:\\BBNC\\LF_calibration_v2\\tmp\\photometric_smoke_fixed_field\\20260526_photometric_smoke.mat",
    "selected_views": 4,
    "fieldoffset_shape": [
      4,
      3,
      37,
      2
    ],
    "learned_residual_norm_px": {
      "mean": 0.0038219727839090356,
      "p95": 0.07069543353748763,
      "max": 0.07071022872850903
    },
    "final_minus_corner_norm_px": {
      "mean": 0.0038219727839090356,
      "p95": 0.07069543353748763,
      "max": 0.07071022872850903
    }
  },
  "samples": [
    {
      "set": "checkerboard",
      "name": "00001",
      "image_split": "fit",
      "stack_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00001.tif",
      "depth_path": "D:\\BBNC\\Dataset\\20260526\\checker_remap\\00001_z_proj.tif"
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\tmp\photometric_smoke_fixed_field\20260526_summary.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## GEO-HIST-21 — 光度/分块历史结果 block_granularity_probe/summary.json
方法：读取已保存JSON；未重跑

子集：configs.dataset_20251222

等级：历史产物；状态：实验/历史；独立重算：否。
数字/样本：
```json
{
  "config": "configs.dataset_20251222",
  "corner": [],
  "photometric": [
    {
      "candidate": "4x3",
      "mode": "constant",
      "grid_xy": [
        4,
        3
      ],
      "block_count": 12,
      "points_per_cell": 256,
      "sample_records": [
        {
          "set": "pointboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00004",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00005",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00006",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3067,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00009",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00005",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00006",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00009",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00010",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        }
      ],
      "fit": {
        "sample_count": 12,
        "initial_loss": 0.02316816709935665,
        "final_loss": 0.019192513078451157,
        "obs": 1321071,
        "improvement_fraction": 0.17159985094444064
      },
      "image_heldout": {
        "sample_count": 4,
        "initial_loss": 0.025583233684301376,
        "final_loss": 0.020391523838043213,
        "obs": 441718,
        "improvement_fraction": 0.2029340743365038
      },
      "train_val_points": {
        "initial_train": 0.023259542882442474,
        "final_train": 0.019283080473542213,
        "initial_val": 0.022992655634880066,
        "final_val": 0.019041825085878372,
        "best_iter": 30
      },
      "delta_norm_px": {
        "mean": 0.5607926845550537,
        "p95": 1.241300708055496,
        "max": 1.4534990787506104
      },
      "selected_view_count": 36
    },
    {
      "candidate": "4x3",
      "mode": "bilinear",
      "grid_xy": [
        4,
        3
      ],
      "block_count": 12,
      "points_per_cell": 256,
      "sample_records": [
        {
          "set": "pointboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00004",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00005",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00006",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3067,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "pointboard",
          "name": "00009",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00005",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00006",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00009",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 256
        },
        {
          "set": "checkerboard",
          "name": "00010",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 256
        }
      ],
      "fit": {
        "sample_count": 12,
        "initial_loss": 0.02316816709935665,
        "final_loss": 0.01919141598045826,
        "obs": 1321074,
        "improvement_fraction": 0.17164720462538535
      },
      "image_heldout": {
        "sample_count": 4,
        "initial_loss": 0.025583233684301376,
        "final_loss": 0.020421406254172325,
        "obs": 441737,
        "improvement_fraction": 0.20176602746260727
      },
      "train_val_points": {
        "initial_train": 0.023259542882442474,
        "final_train": 0.019284270703792572,
        "initial_val": 0.022992655634880066,
        "final_val": 0.01903555542230606,
        "best_iter": 30
      },
      "delta_norm_px": {
        "mean": 0.5614492893218994,
        "p95": 1.2459123492240904,
        "max": 1.4534039497375488
      },
      "selected_view_count": 36
    },
    {
      "candidate": "6x4",
      "mode": "constant",
      "grid_xy": [
        6,
        4
      ],
      "block_count": 24,
      "points_per_cell": 128,
      "sample_records": [
        {
          "set": "pointboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00004",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00005",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00006",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00009",
          "image_split": "heldout",
          "points": 2944,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00005",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00006",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00009",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00010",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 128
        }
      ],
      "fit": {
        "sample_count": 12,
        "initial_loss": 0.023843346163630486,
        "final_loss": 0.019405638799071312,
        "obs": 1321619,
        "improvement_fraction": 0.1861193195830979
      },
      "image_heldout": {
        "sample_count": 4,
        "initial_loss": 0.02483021281659603,
        "final_loss": 0.01921306736767292,
        "obs": 437310,
        "improvement_fraction": 0.22622220318501338
      },
      "train_val_points": {
        "initial_train": 0.02381659857928753,
        "final_train": 0.019385026767849922,
        "initial_val": 0.02392544597387314,
        "final_val": 0.019489439204335213,
        "best_iter": 30
      },
      "delta_norm_px": {
        "mean": 0.5764955878257751,
        "p95": 1.3815025806427,
        "max": 1.638839840888977
      },
      "selected_view_count": 36
    },
    {
      "candidate": "6x4",
      "mode": "bilinear",
      "grid_xy": [
        6,
        4
      ],
      "block_count": 24,
      "points_per_cell": 128,
      "sample_records": [
        {
          "set": "pointboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00004",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00005",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00006",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "pointboard",
          "name": "00009",
          "image_split": "heldout",
          "points": 2944,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00005",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00006",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00009",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 128
        },
        {
          "set": "checkerboard",
          "name": "00010",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 128
        }
      ],
      "fit": {
        "sample_count": 12,
        "initial_loss": 0.023843346163630486,
        "final_loss": 0.01937534287571907,
        "obs": 1321625,
        "improvement_fraction": 0.18738994339337725
      },
      "image_heldout": {
        "sample_count": 4,
        "initial_loss": 0.02483021281659603,
        "final_loss": 0.019162414595484734,
        "obs": 437310,
        "improvement_fraction": 0.22826216847094646
      },
      "train_val_points": {
        "initial_train": 0.02381659857928753,
        "final_train": 0.019355228170752525,
        "initial_val": 0.02392544597387314,
        "final_val": 0.019458139315247536,
        "best_iter": 30
      },
      "delta_norm_px": {
        "mean": 0.5758479237556458,
        "p95": 1.384153068065643,
        "max": 1.646454095840454
      },
      "selected_view_count": 36
    },
    {
      "candidate": "8x6",
      "mode": "constant",
      "grid_xy": [
        8,
        6
      ],
      "block_count": 48,
      "points_per_cell": 64,
      "sample_records": [
        {
          "set": "pointboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00004",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00005",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00006",
          "image_split": "fit",
          "points": 3008,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00007",
          "image_split": "fit",
          "points": 2986,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00009",
          "image_split": "heldout",
          "points": 2951,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00005",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00006",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00009",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00010",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 64
        }
      ],
      "fit": {
        "sample_count": 12,
        "initial_loss": 0.023593273013830185,
        "final_loss": 0.018986161798238754,
        "obs": 1315814,
        "improvement_fraction": 0.1952722376793919
      },
      "image_heldout": {
        "sample_count": 4,
        "initial_loss": 0.025624671950936317,
        "final_loss": 0.019759250804781914,
        "obs": 437436,
        "improvement_fraction": 0.22889741407753253
      },
      "train_val_points": {
        "initial_train": 0.023482397198677063,
        "final_train": 0.018870094791054726,
        "initial_val": 0.02388339675962925,
        "final_val": 0.01930045895278454,
        "best_iter": 30
      },
      "delta_norm_px": {
        "mean": 0.5763227939605713,
        "p95": 1.4136892199516295,
        "max": 1.858154296875
      },
      "selected_view_count": 36
    },
    {
      "candidate": "8x6",
      "mode": "bilinear",
      "grid_xy": [
        8,
        6
      ],
      "block_count": 48,
      "points_per_cell": 64,
      "sample_records": [
        {
          "set": "pointboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00004",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00005",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00006",
          "image_split": "fit",
          "points": 3008,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00007",
          "image_split": "fit",
          "points": 2986,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "pointboard",
          "name": "00009",
          "image_split": "heldout",
          "points": 2951,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00002",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00003",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00005",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00006",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00007",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00008",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00009",
          "image_split": "fit",
          "points": 3072,
          "points_per_cell": 64
        },
        {
          "set": "checkerboard",
          "name": "00010",
          "image_split": "heldout",
          "points": 3072,
          "points_per_cell": 64
        }
      ],
      "fit": {
        "sample_count": 12,
        "initial_loss": 0.023593273013830185,
        "final_loss": 0.018971620127558708,
        "obs": 1315819,
        "improvement_fraction": 0.19588858585081864
      },
      "image_heldout": {
        "sample_count": 4,
        "initial_loss": 0.025624671950936317,
        "final_loss": 0.01972796581685543,
        "obs": 437441,
        "improvement_fraction": 0.23011830728492205
      },
      "train_val_points": {
        "initial_train": 0.023482397198677063,
        "final_train": 0.018856819719076157,
        "initial_val": 0.02388339675962925,
        "final_val": 0.01928233727812767,
        "best_iter": 30
      },
      "delta_norm_px": {
        "mean": 0.5767979025840759,
        "p95": 1.413916152715683,
        "max": 1.8614304065704346
      },
      "selected_view_count": 36
    }
  ]
}
```
证据：
- `D:\BBNC\LF_calibration_v2\debug\block_granularity_probe\summary.json:2` — `"config"`
边界：loss是光度一致性proxy；heldout只在明确image_heldout时成立；当前资产版本/更新时间未由本子任务证明
复用入口：pipelines/run_photometric_field_refine.py 或 debug/block_granularity_probe.py

## 覆盖范围与遗漏边界
JSON中的discovered_research_files列出各目录发现的相关路径；发现清单不代表每个文件已逐行审核。机械设计等无关大目录已排除。没有全盘hash；没有更改仓库或private memory。

## 当前重核：历史pointboard表格重新汇总
这是对保存JSON重新汇总，不是重新提取原始图像。
```json
{
  "rows": 36,
  "norm_disp_pairs": 104399,
  "trimmed_rms": {
    "valid": 33,
    "improved": 31,
    "median_before": 0.05816127359867096,
    "median_after": 0.04765290766954422
  },
  "per_point_mad": {
    "valid": 36,
    "improved": 26,
    "median_before": 0.03863811492919922,
    "median_after": 0.03632347285747528
  },
  "per_view_mad": {
    "valid": 36,
    "improved": 35,
    "median_before": 0.0880117416381836,
    "median_after": 0.0608968548476696
  }
}
```


更正核验：GEO-002最初仅追到内部field fit，遗漏coef.mat导出a/c取负；现在已核到run_field_calibration.m:442-444。GEO-005对应1031借1222，而非0524。JSON为修正后的结构化结论。
