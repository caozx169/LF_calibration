# 棋盘打印标识、算法尺度与实际尺度
2026-09-30。当前结论整合版；仅只读已有图、源码和MATLAB标定对象，无拟合或设备操作。
## 当前尺度结论
|批次|保存标定对象|代码输入|实际物理格距|
|---|---|---|---|
|0820|15mm，154点|旧noscan脚本10mm|未知；对象与代表十字板的身份映射也待证|
|0903|20mm，88点|旧debug 10/10.4实际针对0901并借0903 K|未知|
|1021|20mm，88点，可能继承旧内参对象|户外intrin脚本165|未知，不能任选20或165当测量|
|1031|20mm，88点；stage也20|20mm|未知；用户确认纸目标，不能绑定借过的20mm实体板|

**保存对象的WorldPoints是理想格点，证明采用的算法尺度，不证明实际打印格距。** 名义印字也必须与尺测/独立三维测量分开。
## 逐项证据

### BOARD-01 H 20250509 / 20250514
```json
{
  "id": "BOARD-01",
  "batch": "H 20250509 / 20250514",
  "finding": "目录日期不能当采集日期或板沿革分界",
  "evidence": [
    "H:/20250509/checkboard/00010/Pic_20250814191707122-18.bmp",
    "H:/20250514/20250529_01/00003/Pic_20250529154801606-162.bmp",
    "H:/20250514/20250529_01/00003/neuvsnap_0529_154801.pcd"
  ],
  "nominal_print": "未读到",
  "algorithm_square_mm": null,
  "actual_3d_scale": "未验证",
  "boundary": "H 0509实际至少含0814/0817图；0514嵌入0529数据。不能称之为五月早期板身份"
}
```

### BOARD-02 20250820 / H 20250819
```json
{
  "id": "BOARD-02",
  "batch": "20250820 / H 20250819",
  "finding": "代表图为带十字棋盘；实际camparams.mat对象采用15mm、154个理想格点，与旧noscan脚本10mm分列",
  "evidence": [
    "D:/BBNC/Dataset/20250820/lf/checkboard/chosenviews/01.tif page4",
    "H:/20250819/checkboard/00001/Pic_20250820142208473-0.bmp",
    "D:/BBNC/LF_calibration/debug_checkboard_noscan.m:2-3"
  ],
  "nominal_print": "本图未可靠读到格距",
  "algorithm_square_mm": {
    "old_script": 10,
    "saved_cameraParams_WorldPoints": 15
  },
  "actual_3d_scale": "未验证",
  "boundary": "对象格距15mm证明保存的算法尺度；未证明此对象使用该代表图的同一实体板，更未实测打印尺寸"
}
```

### BOARD-03 20250903
```json
{
  "id": "BOARD-03",
  "batch": "20250903",
  "finding": "代表图为普通有框棋盘；实际iniCamPose.mat对象采用20mm、88个理想格点",
  "evidence": [
    "D:/BBNC/Dataset/20250903/lf/checkboard/chosenviews/01.tif page4",
    "H:/20250903/checkboard/00002/Pic_20250903160730612-0.bmp",
    "D:/BBNC/LF_calibration/debug_checkboard.m:4-9"
  ],
  "nominal_print": "底部有尺寸/规格文字但模糊，本轮不确认11mm；看起来含12*9，不能当测量",
  "algorithm_square_mm": {
    "saved_camParams_WorldPoints": 20,
    "other_debug_context": {
      "active": 10,
      "commented": 10.4,
      "actual_root": "20250901/lf/board/chosenviews",
      "borrowed_K": "20250903"
    }
  },
  "actual_3d_scale": "未验证",
  "boundary": "旧debug指0901 board并借0903 K，10/10.4不能笼统赋给0903；对象20mm也不是实际打印尺测"
}
```

### BOARD-04 20251021 / H20251024
```json
{
  "id": "BOARD-04",
  "batch": "20251021 / H20251024",
  "finding": "1021户外代表图为大棋盘；户外脚本输入165，但实际camPose.mat的cameraParams保存20mm、88个理想格点",
  "evidence": [
    "D:/BBNC/Dataset/20251021/lf/checkboard/chosenviews/01.tif page4",
    "D:/BBNC/LF_calibration/checkboard_intrin_calib.m:1-13",
    "H:/20251021/checkboard/2025_10_21_16_16_55",
    "H:/20251024/circle/2025_10_24_11_56_54"
  ],
  "nominal_print": "远处图未能读到165标注",
  "algorithm_square_mm": {
    "outdoor_intrin_script": 165,
    "saved_cameraParams_WorldPoints": 20
  },
  "actual_3d_scale": "未验证；WorldPoints为20mm理想格点，可能继承早期内参对象",
  "boundary": "lidar_calib代码有借0417对象机制，但1021具体生成版本未证明；既不能用对象20判实物20，也不能把脚本165说成已观察的WorldPoints。1024抽查circle不得自动继承1021板身份"
}
```

### BOARD-05 20251031
```json
{
  "id": "BOARD-05",
  "batch": "20251031",
  "finding": "1031纸目标代表图有12×9方格、88个内角点；旧K对象、stage配置和代码一致采用20mm理想格距",
  "evidence": [
    "D:/BBNC/Dataset/20251031/checkboard/chosenviews/01.tif page4",
    "D:/BBNC/Dataset/20251031/noscan3/checkboard_remap/00001.tif page40",
    "D:/BBNC/LF_calibration/main.m:17",
    "D:/BBNC/LF_calibration/debug_checkboard_1031.m:4",
    "D:/BBNC/LF_calibration_v2/configs/dataset_20251031.py:57",
    "H:/20251031/checkboard/00001/Pic_20251031155433892-9.bmp"
  ],
  "nominal_print": "本轮不依据模糊文字判数字",
  "algorithm_square_mm": {
    "code": 20,
    "saved_original_camParams_WorldPoints": 20,
    "center_stage_config": 20
  },
  "actual_3d_scale": "unknown；用户确认1031是纸目标，未将此前借20mm实体板绑定此批",
  "boundary": "用户借过20mm板不证明1031纸目标实际打印20mm。模糊打印文字不提供可靠数字，物理格距unknown"
}
```

### BOARD-06 legacy MAT evidence
```json
{
  "id": "BOARD-06",
  "batch": "legacy MAT evidence",
  "finding": "MATLAB R2024a已成功只load四个cameraParameters对象和1031 stage，exit0；实际采用尺度见actual_mat_verification",
  "evidence": [
    "D:/BBNC/Dataset/20250820/lf/checkboard/camparams.mat",
    "D:/BBNC/Dataset/20250903/lf/calibration/iniCamPose.mat"
  ],
  "nominal_print": null,
  "algorithm_square_mm": null,
  "actual_3d_scale": "unknown",
  "boundary": "SciPy早期selective为空的限制已由MATLAB对象读取解决；未拟合。WorldPoints仍是理想输入网格，不是实际打印测量"
}
```

## 实际MAT对象核验
MATLAB R2024a只load，exit0；未拟合。
```json
{
  "date": "2026-09-30",
  "method": "MATLAB R2024a -batch load five fixed MATs; inspect cameraParameters.WorldPoints/WorldUnits and squareSize; exit0; no fitting",
  "records": [
    {
      "batch": "20250820",
      "path": "D:/BBNC/Dataset/20250820/lf/checkboard/camparams.mat",
      "object": "cameraParams",
      "world_units": "mm",
      "world_points": 154,
      "unique_x": [
        0,
        15,
        30,
        45,
        60,
        75,
        90,
        105,
        120,
        135,
        150,
        165,
        180,
        195
      ],
      "unique_y": [
        0,
        15,
        30,
        45,
        60,
        75,
        90,
        105,
        120,
        135,
        150
      ],
      "adopted_grid_step_mm": 15,
      "interpretation": "该存档相机标定对象实际采用15mm理想网格，14×11内点。不是10mm，也不证明chosenviews/01十字板就是用于此对象的板；物理打印尺寸仍未量测"
    },
    {
      "batch": "20250903",
      "path": "D:/BBNC/Dataset/20250903/lf/calibration/iniCamPose.mat",
      "object": "camParams",
      "world_units": "mm",
      "world_points": 88,
      "unique_x": [
        0,
        20,
        40,
        60,
        80,
        100,
        120,
        140,
        160,
        180,
        200
      ],
      "unique_y": [
        0,
        20,
        40,
        60,
        80,
        100,
        120,
        140
      ],
      "adopted_grid_step_mm": 20,
      "interpretation": "此存档对象采用20mm理想网格，11×8内点；旧debug脚本10/10.4不应覆盖该资产事实。不能据此确认实物打印20mm"
    },
    {
      "batch": "20251021",
      "path": "D:/BBNC/Dataset/20251021/lf/calibration/camPose.mat",
      "object": "cameraParams",
      "world_units": "mm",
      "world_points": 88,
      "unique_x": [
        0,
        20,
        40,
        60,
        80,
        100,
        120,
        140,
        160,
        180,
        200
      ],
      "unique_y": [
        0,
        20,
        40,
        60,
        80,
        100,
        120,
        140
      ],
      "adopted_grid_step_mm": 20,
      "interpretation": "保存cameraParams采用20mm，与户外intrin脚本165不同。可能携带早期内参对象而非户外板重新标定；不能断言户外板20或165已实证。保存另有11个centers_lidar/centers_img，仅目标中心对应非棋盘邻接"
    },
    {
      "batch": "20251031",
      "path": "D:/BBNC/Dataset/20251031/noscan3/center_calib_assets/iniCamPose_backup_1031K.mat",
      "object": "camParams",
      "world_units": "mm",
      "world_points": 88,
      "unique_x": [
        0,
        20,
        40,
        60,
        80,
        100,
        120,
        140,
        160,
        180,
        200
      ],
      "unique_y": [
        0,
        20,
        40,
        60,
        80,
        100,
        120,
        140
      ],
      "adopted_grid_step_mm": 20,
      "interpretation": "原1031 K备份对象实际采用20mm；center_stage_config.squareSize=20与代码一致。用户确认纸目标，实际打印尺度unknown，不绑定借过的20mm实体板"
    }
  ],
  "additional_stage": {
    "path": "D:/BBNC/Dataset/20251031/noscan3/center_calib_assets/center_stage_config.mat",
    "squareSize": 20
  },
  "independent_SL_distance": "Not computed. 1031 pcCoord has 2112x3 points; source run_center_calibration.m:120-137 samples original SL XYZ via interp2 and flips y, but skips invalid points and does not store per-row capture/corner ids in this asset. Dividing rows into 88-point blocks without reconstructing validity risks false adjacency.",
  "asset_borrowing_evidence": "D:/BBNC/LF_calibration/lidar_calib.m:50 loads D:/BBNC/Dataset/20250417/tmp/lf/calibration/camPose.mat; line205 saves cameraParams along with new T/K/P and target-center pairs. This demonstrates pipeline capability to carry old cameraParams, not proof that this exact 1021 file used that current script revision."
}
```
## 剩余unknown
- 0820带十字板与0903普通板的实体格距/打印缩放
- 1021的165单位与实际尺测记录、1024是否相同板
- H0509/0514混装归档的真实时间映射，需按文件时间及会话来源

## 图像观察
![代表中心图](board_contact.png)
![0903规格文字ROI](0903_label.png)
![1031规格文字ROI](1031scan_label.png)
预览只用于板身份，不作为物理尺寸测量。H0509/0514目录含后续日期文件，不能据文件夹日期建立板沿革。