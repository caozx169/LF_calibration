# 旧数据语义与参数来源（有界只读审阅）
2026-09-25。仅浅层目录、指定小MAT数值/元数据与旧代码；不重复主agent全量资产计数。
## 批次语义
|批次|scan/non-scan|配对证据|
|---|---|---|
|20240511|scan明确：LF/calibration/01/01_scan.tif及8x8scan/8x16scan标定文件名|structuredlight投影矩阵文件明确存在，但跨20240429/20240515版本；未证明当前逐样本配对|
|20241013|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20241025|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20241111|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20241125|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20241126|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20241202|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20241224|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250317|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250424|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|浅层无成对SL证据，分别为光度/PSF/运动研究资产|
|20250429|raw中scan_3x3及scan_9x9明确共存，不能统一当non-scan|浅层只见LF，未确认SL|
|20250505|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF+LiDAR链路（raw/lidar或PCD）；不是SL|
|20250506|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF+LiDAR链路（raw/lidar或PCD）；不是SL|
|20250514|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250515_1|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250515_2|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250521|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|浅层无成对SL证据，分别为光度/PSF/运动研究资产|
|20250529|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF+LiDAR链路（raw/lidar或PCD）；不是SL|
|20250606|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|浅层无成对SL证据，分别为光度/PSF/运动研究资产|
|20250702|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|center两样本抽查PCD/PNG+多BMP共置；LF+LiDAR而非SL|
|20250711|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF+LiDAR链路（raw/lidar或PCD）；不是SL|
|20250802|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250813|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250814|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250820|9 BMP序列明确；另有noscan实验资产，不可由noscan脚本名认定整批非扫描|已抽查checkerboard两个样本各9 BMP+SizectorS_DataExport.mpdat同文件夹；证明样本级共置，不证明触发同步|
|20250901|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF与depth目录共存，未证明逐样本严格配对/同步|
|20250903|9 BMP序列明确；另有noscan实验资产，不可由noscan脚本名认定整批非扫描|已抽查checkerboard两个样本各9 BMP+SizectorS_DataExport.mpdat同文件夹；证明样本级共置，不证明触发同步|
|20251029|未知；多页LF/chosenviews名称本身不能证明扫描或非扫描|LF+LiDAR链路（raw/lidar或PCD）；不是SL|

## 光学参数来源
除40511文件名携带50mm/f2及扫描布局外，本轮没有可靠硬件来源；不能以K像素焦距反推物理焦距，不能默认同一天或相邻日期同光学配置。
## 专项发现

### LEG-40511
{
  "claim_id": "LEG-40511",
  "claim": "多标定版本不能合并",
  "paths": [
    "D:/BBNC/Dataset/20240511/tmp/LF29_calib_50mm_f2_8x8scan_HR_20240515.mat",
    "D:/BBNC/Dataset/20240511/tmp/projectionMatrix_20240429_structuredlight_undist_8x16scan_HR_wo_LensCorrection.mat",
    "D:/BBNC/Dataset/20240511/tmp/disp_depth_pairs_8x8_fit_2.mat"
  ],
  "observations": "LF29 MATLAB对象未展开；projection文件P 3x4；disp_depth_pairs为v7.3未读取；同目录多个scan_center_g_21/27/28/29/30/37/45保留候选版本",
  "boundary": "文件名8x8与8x16、日期不同；没有来源链不能挑一个默认最新正确"
}

### LEG-50317
{
  "claim_id": "LEG-50317",
  "claim": "像差/defocus/phase PSF研究为独立资产家族",
  "paths": [
    "D:/BBNC/Dataset/20250317/aberration/data.mat",
    "D:/BBNC/Dataset/20250317/aberration/aberration_coefs.mat",
    "D:/BBNC/Dataset/20250317/aberration/defocus_coef.mat",
    "D:/BBNC/Dataset/20250317/aberration/phase_mask_psf_20250317.mat"
  ],
  "observations": {
    "whosmat_data": {
      "centers": [
        187,
        2
      ],
      "offsets": [
        13,
        187,
        2
      ],
      "psfs": [
        45,
        45,
        187,
        13
      ],
      "radiuss": [
        13,
        187
      ],
      "thetas": [
        13,
        187
      ]
    },
    "aberration_coefs": [
      187,
      5
    ],
    "defocus_coef": [
      1,
      187
    ],
    "K_fx": 13081.2438,
    "K_fy": 13056.6418
  },
  "boundary": "只读元数据和小数值，未加载psfs大数组；phase_mask v7.3未读；系数基底/单位和拟合精度未知；不能当作runtime深度coef"
}

### LEG-RECT
{
  "claim_id": "LEG-RECT",
  "claim": "rect_calib是LF-LiDAR外参/投影研究",
  "source": "D:/BBNC/LF_calibration/debug_rect_calib.m:1",
  "source_detail": "line2-5 fov_h=16/4, fov_v=9/4, resolution_h=900/4；line13 filenum=6；line17 PCD；line156 save rect_calib.mat",
  "datasets": [
    "20250505",
    "20250506"
  ],
  "observations": {
    "script_lidar_fov_deg": [
      4,
      2.25
    ],
    "script_samples": 6,
    "20250506_K_fx": 5190.82326,
    "20250506_K_fy": 5222.28262
  },
  "boundary": "这些是脚本虚拟LiDAR投影参数，非LF镜头物理FOV；PCD单位需进一步核实"
}

### LEG-NS
{
  "claim_id": "LEG-NS",
  "claim": "20250820保留扫描/非扫描派生对照而非单一标定",
  "source": "D:/BBNC/LF_calibration/debug_checkboard_noscan.m:2",
  "paths": [
    "D:/BBNC/Dataset/20250820/lf/checkboard/data_depthfromother.mat",
    "D:/BBNC/Dataset/20250820/lf/checkboard/data_depthfromother_noscan.mat"
  ],
  "observations": "script squareSize=10 at line3, centeruv=[5,5] at line12；原raw样本9 BMP+MPDAT",
  "boundary": "squareSize来源仅代码，物理板须核验；normal/noscan不可当duplicate；同名coef无法跨视角配置混用"
}

### LEG-PSF
{
  "claim_id": "LEG-PSF",
  "claim": "20250521 RGB PSF与深度记事；20250606 motion",
  "paths": [
    "E:/rawdata/20250521/depth.txt",
    "E:/rawdata/20250606/depth.txt"
  ],
  "observations": "0521 depth.txt有0 -0.7m及0:20:200,250:50:500,600:100:900；0606写0 70cm；无法由此建立每帧深度映射",
  "boundary": "记事不是GT标注；RGB目录不代表已标定色差"
}

## K/coef版本与duplicate
固定位置选择性读取的K/T/P/a/b/c见JSON small_mat_fields。相同K不等于整文件duplicate。以下组仅K数值完全一致：
[
  [
    "D:\\BBNC\\Dataset\\20250505\\rect_calib.mat",
    "D:\\BBNC\\Dataset\\20250506\\rect_calib.mat"
  ]
]

## 限制
- 仅主agent列出的28批次；2023未有具体批次，本子任务未全盘搜
- SciPy whosmat对MATLAB opaque对象TypeError，selective loadmat K/T/P成功；v7.3未展开
- 无README实验硬件权威来源，不把目录日期推为相同光学设置
- LF+depth共存不自动等于严格SL配对
- 绝大多数scan/non-scan未知；不强行按年份分类