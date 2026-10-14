# 早期家族补充审阅
2026-09-26，有界只读。用户口述与文件实证分开。
**1031明确保留3×3扫描分支；noscan3是第一帧派生，不是整批无扫描的证据。**
## 用户新事实
{
  "scan": "主镜头前外置振镜，像面逐pixel的亚MLA空间扫描，通常3×3；非角度视图数",
  "SL": "始终S028800",
  "board_history": "借20mm12×9，后来定制25mm12×9；机械臂15mm12×9主要LF；机械臂25mm12×9给RealSense，用户称LF未采该种25mm机械臂板",
  "1031_1222": "相同相机/MLA/105mm，对焦大概没动；1031镜前反射镜；1222全非扫描"
}

## 2024 early / 20240511
- camera：未知；不能由派生TIFF确认型号
- raw_size：本轮未定位原始BMP，不能把派生尺寸当sensor
- lens：LF29_calib_50mm_f2_8x8scan_HR_20240515.mat文件名提供50mm/f2历史标签，非实物确认
- board：未确认；不自动继承后来的20mm12×9
- scan：01_scan.tif明确扫描派生；文件名另有8×8scan与8×16scan，两轴是否空间扫描及具体采集需用户补充
- boundary：64 TIFF页不能直接称64个扫描位置；空间扫描与角度维度必须分别确认
```json
{
  "path": "D:/BBNC/Dataset/20240511/LF/calibration/01/01_scan.tif",
  "pages": 64,
  "shape_hw": [
    3024,
    3992
  ],
  "dtype": "uint8"
}
```

## 20250317 aberration
- camera：未知
- raw_size：未知；checkerboard单页1836×2744是派生图
- lens：没有可靠型号/焦距来源
- board：只尝试01.tif 11×8内角点未检出；不能推断板不符，float图仅简单clip未做强度调优
- scan：未知
- boundary：像差基底/单位、PSF像元坐标和相机家族仍未知；此前读取的是MAT元数据，不是重拟合
```json
{
  "path": "D:/BBNC/Dataset/20250317/checkboard/01.tif",
  "pages": 1,
  "shape_hw": [
    1836,
    2744
  ],
  "dtype": "float32",
  "aberration_positions": 187,
  "observations": 13,
  "psf_patch": [
    45,
    45
  ],
  "aberration_coefficients": [
    187,
    5
  ],
  "defocus_coefficients": [
    1,
    187
  ]
}
```

## 20250429 spatial scans
- camera：型号未知；尺寸匹配不代表同型号
- raw_size：[7000, 9344]
- lens：未知
- board：未知
- scan：存在lf/scan_3x3、lf/scan_9x9；抽查scan_9x9/10为81 BMP，支持9×9空间扫描分支
- boundary：这里只抽查一文件夹，81张不是81角度视图；未查每帧振镜位置记录
```json
{
  "path": "E:/rawdata/20250429/lf/scan_9x9/10",
  "bmp_count": 81,
  "mpdat_count": 0,
  "first_bmp_wh": [
    9344,
    7000
  ]
}
```

## 20250820 / 20250903
- camera：型号未知；raw为9344×7000
- raw_size：[7000, 9344]
- lens：本轮未找到这两批可靠物理镜头来源
- board：旧debug_checkboard_noscan.m:3与debug_checkboard.m:8设squareSize=10；用户明确早期有多种打印板，不能默认这就是借用20mm板，也不以代码常数断定真板尺寸
- scan：每个抽查原始样本9 BMP+MPDAT；chosenviews2328×3111与3×空间超采样一致；需结合当次采集确认，保留noscan研究分支
- boundary：data_depthfromother_noscan.mat与scan派生不是duplicate；S028800来自用户，不是本轮从MPDAT读取型号
```json
{
  "raw_samples": [
    "E:/rawdata/20250820/checkboard/00001",
    "E:/rawdata/20250903/checkboard/00002"
  ],
  "bmp_count_each": 9,
  "mpdat_count_each": 1,
  "tiff_paths": [
    "D:/BBNC/Dataset/20250820/lf/checkboard/chosenviews/01.tif",
    "D:/BBNC/Dataset/20250903/lf/checkboard/chosenviews/01.tif"
  ],
  "tiff_pages_each": 9,
  "shape_hw": [
    2328,
    3111
  ]
}
```

## 20251021 / neighboring LiDAR branch
- camera：型号未确认
- raw_size：未读原始BMP
- lens：checkboard_intrin_calib.m:11 initial focal=200e-3/3.2e-6/13；仅代码参数证据
- board：checkboard_intrin_calib.m:3 squareSize=165，明显需用户确认用途，不能套20/25mm板
- scan：代表chosenviews是537×717，关联13 MLA角度采样代码；这批是否扫不由9页推断。邻近1029 main_lidar.m scan_num=1不能直接反投1021
- boundary：单独家族待确认；main_lidar.m当前指1029而非1021
```json
{
  "path": "D:/BBNC/Dataset/20251021/lf/checkboard/chosenviews/01.tif",
  "pages": 9,
  "shape_hw": [
    537,
    717
  ],
  "dtype": "float32"
}
```

## 20251031 scan and noscan derivatives
- camera：用户确认与1222同相机/MLA/105mm；型号未在本子任务重新读设备
- raw_size：[7000, 9344]
- lens：main.m:18 ftl=105e-3，与用户一致；:19 pixelpitch=3.4e-6但v2 config为3.2e-6，前者不可默认为硬件事实
- board：v2 config square_size=20；代表noscan中心图成功检测11×8=88内角点；用户此前将1031描述为纸目标，不能指认为借来的20mm硬板
- scan：明确有3×3扫描处理分支：main.m scan_num=3且root为1031；9 BMP与3倍空间尺寸相互支持。现役noscan3是从目录第一张BMP提取，不表示整次原始采集未扫描
- boundary：确认保留扫描分支和代表样本，不断言1031所有set/每次采集均扫描；镜前反射镜与近似不改焦来自用户
```json
{
  "raw_sample": "E:/rawdata/20251031/checkboard/00001",
  "bmp_count": 9,
  "mpdat_count": 1,
  "scan_tiff": "D:/BBNC/Dataset/20251031/checkboard/chosenviews/01.tif",
  "scan_pages": 9,
  "scan_shape_hw": [
    2328,
    3111
  ],
  "noscan_tiff": "D:/BBNC/Dataset/20251031/noscan3/checkboard_remap/00001.tif",
  "noscan_pages": 81,
  "noscan_shape_hw": [
    768,
    1024
  ],
  "inner_corner_pattern": [
    11,
    8
  ],
  "detected_corners": 88
}
```

## 源码入口
- D:/BBNC/LF_calibration/main.m:3
- D:/BBNC/LF_calibration/main.m:44
- D:/BBNC/LF_calibration/checkboard_intrin_calib.m:3
- D:/BBNC/LF_calibration/main_lidar.m:2
- D:/BBNC/LF_calibration_v2/configs/dataset_20251031.py:1
- D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:367

## 最值得补充的三个分界
- 20240511→20250317：LF29 50mm/f2是哪台相机和MLA？20250317像差/PSF是否延续这套，何时换到后来的9344×7000系统？
- 20250429→20250820/20250903：这几批是否同相机/MLA/镜头；0820/0903代码10mm棋盘是实际小板还是遗留常数（相对借20mm12×9）？
- 20251021 vs 20251031：1021是否200mm/13-pixel MLA的LiDAR分支？squareSize=165对应什么板/单位；转到1031的105mm/9采样镜前反射镜时具体换了什么？

检测边界：1031代表noscan图11×8内角点成功；50317 float图简单clip后失败不用于判板。12×9按方格数、11×8内角点表达，未强推所有早期数据。
