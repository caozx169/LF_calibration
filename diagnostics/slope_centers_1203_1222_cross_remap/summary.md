# 1203/1222 slope-center cross remap diagnostic

out_root: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap
preprocess: {'Nnum': 9, 'crop_h': 768, 'crop_w': 1024, 'flip_h': True, 'flip_w': True}

## Batches

### 1203

source_dir: E:\rawdata\20251203\sum
valid_count: 20
valid_files: 01.tif, 02.tif, 03.tif, 04.tif, 05.tif, 06.tif, 07.tif, 08.tif, 09.tif, 10.tif, 11.tif, 12.tif, 13.tif, 14.tif, 15.tif, 16.tif, 17.tif, 18.tif, 19.tif, 20.tif
skipped_files:
- none
slope_map: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\1203\slope_map.tif
centers_local: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\1203\mla_centers_local.npy
centers_ideal: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\1203\mla_centers_ideal.npy
slope_stats: {'image_shape': (7000, 9344), 'valid_pixel_count': 65407634, 'positive_slope_count': 65407601, 'slope_percentiles_0_1_50_99_100': [0.34999990463256836, 1.8268864154815674, 14.403840065002441, 21.451969146728516, 56.47333526611328], 'fits_lt_0p95_count': 26}
center_stats: {'candidate_count': 803746, 'centers_local_shape': (776, 1036, 2), 'centers_local_valid_count': 803745, 'centers_ideal_shape': (776, 1036, 2), 'centers_ideal_first_center_last': [[9.639617919921875, 4.688050270080566], [3505.7470703125, 4671.90869140625], [6992.84375, 9330.1201171875]]}

### 1222

source_dir: E:\rawdata\20251222\white
valid_count: 25
valid_files: 01.tif, 02.tif, 03.tif, 04.tif, 05.tif, 06.tif, 07.tif, 08.tif, 09.tif, 10.tif, 11.tif, 13.tif, 14.tif, 15.tif, 16.tif, 17.tif, 18.tif, 19.tif, 20.tif, 21.tif, 22.tif, 25.tif, 30.tif, 35.tif, 40.tif
skipped_files:
- 50.tif: invalid TIFF: not a TIFF file b'\x00\x00\x00\x00'
- 60.tif: invalid TIFF: not a TIFF file b'\x00\x00\x00\x00'
slope_map: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\1222\slope_map.tif
centers_local: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\1222\mla_centers_local.npy
centers_ideal: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\1222\mla_centers_ideal.npy
slope_stats: {'image_shape': (7000, 9344), 'valid_pixel_count': 65407780, 'positive_slope_count': 65407742, 'slope_percentiles_0_1_50_99_100': [0.2800000309944153, 2.8265414357185366, 16.59288787841797, 22.763132095336914, 64.18336486816406], 'fits_lt_0p95_count': 245}
center_stats: {'candidate_count': 803880, 'centers_local_shape': (776, 1036, 2), 'centers_local_valid_count': 803880, 'centers_ideal_shape': (776, 1036, 2), 'centers_ideal_first_center_last': [[9.85007095336914, 4.650794982910156], [3505.9384765625, 4671.95654296875], [6993.0166015625, 9330.251953125]]}

## Remaps

### slope1203_centers1203

output_tif: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1203_centers1203_bilinear.tif
center5x5_sheet: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1203_centers1203_center5x5_sheet.png
shape: (81, 768, 1024)
dtype: float32
global_percentiles_1_50_99: [2.010485239028931, 13.917580127716064, 21.388023376464844]
view_median_grid:
- 3.0138, 4.4384, 7.7251, 11.3120, 12.6801, 11.2749, 7.7870, 4.3824, 2.9056
- 4.0120, 8.5786, 14.3137, 17.0201, 17.5637, 16.7345, 14.0447, 8.6513, 4.2628
- 6.8728, 13.7069, 17.5503, 18.5475, 18.6937, 18.2884, 17.1530, 13.5959, 7.2326
- 9.9744, 16.2533, 18.4371, 18.9891, 19.0647, 18.8152, 18.0949, 16.0911, 10.2856
- 11.2181, 16.9995, 18.6714, 19.1147, 19.1935, 18.9750, 18.3785, 16.7736, 11.4916
- 10.0204, 16.3513, 18.5249, 19.0319, 19.0931, 18.8483, 18.1994, 16.2417, 10.3781
- 7.0544, 13.8187, 17.7003, 18.6231, 18.7436, 18.3714, 17.3424, 13.8663, 7.2494
- 4.3447, 8.8167, 14.2598, 16.8033, 17.3945, 16.6779, 14.1322, 8.7233, 4.2274
- 3.1446, 4.6074, 7.7622, 11.2139, 12.6426, 11.1927, 7.6593, 4.1743, 2.9592

### slope1203_centers1222

output_tif: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1203_centers1222_bilinear.tif
center5x5_sheet: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1203_centers1222_center5x5_sheet.png
shape: (81, 768, 1024)
dtype: float32
global_percentiles_1_50_99: [2.0126161575317383, 13.932024002075195, 21.385955810546875]
view_median_grid:
- 2.9569, 4.1569, 6.7956, 10.2883, 11.8496, 10.4937, 7.0983, 4.1053, 2.8212
- 3.6488, 7.2397, 12.9841, 16.3097, 17.0943, 16.2290, 13.2734, 7.8933, 3.8777
- 6.0566, 12.4972, 17.0901, 18.3617, 18.5691, 18.1467, 16.9361, 13.2188, 6.7220
- 9.2096, 15.6714, 18.2679, 18.9080, 19.0083, 18.7513, 18.0225, 16.0010, 10.0683
- 10.9251, 16.8471, 18.6083, 19.0818, 19.1740, 18.9644, 18.3851, 16.8782, 11.7025
- 10.2054, 16.3971, 18.5428, 19.0454, 19.1241, 18.8980, 18.3029, 16.6124, 11.0484
- 7.5198, 14.2424, 17.9092, 18.7198, 18.8413, 18.5181, 17.6568, 14.7848, 8.1301
- 4.6783, 9.6024, 15.1402, 17.3372, 17.8176, 17.2730, 15.1378, 10.0666, 4.7637
- 3.2456, 4.9180, 8.6504, 12.2881, 13.7948, 12.5278, 9.0396, 4.7517, 3.1120

### slope1222_centers1203

output_tif: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1222_centers1203_bilinear.tif
center5x5_sheet: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1222_centers1203_center5x5_sheet.png
shape: (81, 768, 1024)
dtype: float32
global_percentiles_1_50_99: [3.1468524718284607, 16.33567237854004, 22.693063907623284]
view_median_grid:
- 4.6915, 7.4521, 12.2411, 15.9987, 17.1931, 15.6925, 11.9223, 7.1823, 4.6357
- 6.9877, 12.9017, 17.4084, 18.9705, 19.2806, 18.6911, 16.8482, 12.3025, 7.1088
- 11.2482, 16.6755, 18.9037, 19.6723, 19.8288, 19.5705, 18.7315, 16.2040, 11.0387
- 14.2886, 18.1626, 19.4460, 19.9501, 20.0733, 19.9566, 19.3165, 17.9329, 14.2803
- 14.9948, 18.4253, 19.5619, 19.9810, 20.1089, 20.0364, 19.4580, 18.3499, 14.8966
- 13.2845, 17.8285, 19.3352, 19.8318, 19.9499, 19.8248, 19.1979, 17.7128, 13.1795
- 9.6537, 15.6429, 18.6730, 19.4719, 19.5876, 19.3351, 18.3940, 15.3041, 9.5044
- 6.0116, 10.7993, 15.8664, 18.2648, 18.7522, 18.0971, 15.4256, 10.1971, 5.8234
- 4.4583, 6.3943, 10.4306, 14.5089, 16.1276, 14.3068, 9.9703, 5.8775, 4.2541

### slope1222_centers1222

output_tif: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1222_centers1222_bilinear.tif
center5x5_sheet: D:\BBNC\LF_calibration_v2\diagnostics\slope_centers_1203_1222_cross_remap\remaps\slope1222_centers1222_center5x5_sheet.png
shape: (81, 768, 1024)
dtype: float32
global_percentiles_1_50_99: [3.1543813633918765, 16.35223388671875, 22.698524475097656]
view_median_grid:
- 4.4615, 6.6212, 11.0732, 15.1943, 16.6353, 15.1130, 11.1024, 6.6439, 4.3985
- 6.2557, 11.5491, 16.7211, 18.6902, 19.1170, 18.5054, 16.4331, 11.5948, 6.5564
- 10.2132, 15.9912, 18.6875, 19.5542, 19.7522, 19.4741, 18.6060, 15.9608, 10.5208
- 13.6953, 17.8739, 19.3428, 19.8966, 20.0296, 19.9122, 19.2649, 17.9011, 14.0111
- 14.9108, 18.3593, 19.5359, 19.9726, 20.1051, 20.0473, 19.4910, 18.4570, 15.1056
- 13.6915, 17.9102, 19.3746, 19.8538, 19.9777, 19.8803, 19.3121, 18.0505, 13.9040
- 10.2233, 16.0730, 18.8064, 19.5477, 19.6645, 19.4460, 18.6803, 16.1834, 10.5793
- 6.4221, 11.6183, 16.5900, 18.6017, 18.9863, 18.5189, 16.4665, 11.6115, 6.5666
- 4.5575, 6.7013, 11.0246, 14.9211, 16.5110, 14.9246, 10.9686, 6.5129, 4.4440

