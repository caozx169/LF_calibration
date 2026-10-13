# E39 C轨：历史RAW来源与前端重放

2026-10-10。只读原始BMP、公有TIFF、raw/MLA标定资产和配置；输出限本目录及独立脚本 `scripts/calibration_validation/flatfield_source_inventory_e39.py`。未操作相机、远端、生产配置/标定包或Git。

**468份公有图像全部定位到具体RAW文件；1031全部120份所选RAW的中心页逐值重放成功。当前前端14组首帧9视角检查，12份逐值一致；0524两个棋盘组存在明确编码版本差异，单列保留。**

## 来源名册

`manifest.json:frames`、`source_mapping.csv`提供每份dataset/group/key、public_views_path、source_raw_path、配置原路径、重定位依据、全部RAW候选/mtime及并列候选、BMP header、图域/编码、深度路径。这里只沿E38的468份输入、配置目录与09/30保存F→H对应表查找，没有无界深扫磁盘。

| 批次 | 公有图像 | 每目录BMP | RAW H×W | 来源 |
|---|---:|---:|---|---|
| 1031-noscan3 | 120：24/30棋盘＋32/34 real | 9 | 7000×9344 | H1031 checkboard/checkboard2/real；H1109 real |
| 1222 | 177：44/26棋盘＋107 real | 1 | 7000×9344 | 配置E:/rawdata/20251222 |
| 0524 | 81：27/22棋盘＋32 real | 1 | 3672×5496 | 配置E:/rawdata/20260524 |
| 0526 | 28：16棋盘＋12 real | 1 | 7000×9344 | 配置E:/rawdata/20260526 |
| 0526_2 | 62：32棋盘＋30 real | 1 | 7000×9344 | 配置E:/rawdata/20260526_2 |

全部所选BMP为8bit、无压缩、header声明/实际文件长度匹配；实际重放解码为uint8灰度。文件数是来源身份数，不认证独立采集姿态数。0526_2缺公有图像00023不伪造输入。

1031的9BMP是空间扫描采集轴；现役noscan3取一个BMP，不合成scan3。生产源码按目录BMP的mtime稳定排序取首个，**112/120帧最早mtime存在并列**。名册记录现在选中的完整文件名，后续主链应直接用source_raw_path，避免换盘/重拷后目录顺序改变而偷偷选另一扫描位置。

`1031_all_center_identity.json/csv`对全部120份**所选RAW**做现役完整White、坏点与填洞、编码/clip后中心页重放：94,371,840个中心页像素，120/120逐值相同，max差0，未拟亮度或几何。这证实这些具体文件与对应public中心图的关系；不认证旧F盘字节与H一致、不说明其余8扫描位置等价，也不代替全81视角重放。

## 代表9视角重放与版本差异

每个来源组取数字名册首帧，共14份；显式源零基页 `[22,31,38,39,40,41,42,49,58]`。先按生产**全部81视图**计算White归一化，再选9页，以保留同一比例。坏点local mosaic与翻转、20轮NaN填洞、configured输出尺度、[0,1]clip和uint8 round全部按当前代码执行。五配置均关闭高光匹配，故选页后的后续运算按视角独立。

1031四组、1222三组、0526两组、0526_2两组及0524 real组，12份9页重放逐像素差0。0524当前配置省略output_scale，normalize_config补默认350，但两个棋盘组代表图与当前350版本不相同：

| 0524样本 | 当前350 MAE / max灰度 | 固定候选320 MAE / max灰度 |
|---|---:|---:|
| checkerboard/00001 | 7.1443 / 22 | 0 / 0 |
| checkerboard2/00001 | 8.0971 / 22 | 0 / 0 |
| real1/00001 | 0 / 0 | 6.9931 / 22 |

320是其他四批显式配置值，作为固定版本候选试验，未拟合连续亮度比例。结果支持这三个样本的编码档位差异，不能由首帧就宣称全批每份历史参数均恢复，也不把处理差异解释为换相机/物理畸变。

E39从RAW做新比较时应明示：统一当前350基线，还是按已保存public的不同set档位保持输入；后者若扩到全文件需要另核验。这些代表负结果完整留在 `replay_results.json`、`0524_encoding_version_probe.json/csv`，未覆盖旧公有TIFF。

## 主链必须保持的边界

- 白平场p99.95按81视角共同样本计算；直接构造9/17页预处理器会改变归一化，不能当同一现役比例。
- 现役white_view_spec=circle3.5，仅37/81角页平场；十字±4在圈外，因此current对±4不补偿。把平场扩到±4是有意义的新候选，需明确命名。
- public uint8除255得到[0,1]；output_scale320/350是更上游RAW→prefield的响应尺度，两者不可混用。
- 全量名册是468份头/路径绑定，像素核验是1031全部120中心＋14代表9页。不要把代表逐值相同升级为468份×81页全覆盖。
- 像素可复现不认证MLA物理中心、内参/外参或深度准确性；场景real分组仍含材料板/圆点板/透明弱纹理等。

汇总入口：`source_summary.json`。小型重放采样包 `*_replay_sparse.npz`只保存每16像素取样，用于复核展示，不替代原尺寸差值计算。脚本中的RAW哈希是**解码像素数组**SHA-256，不冒称原BMP文件字节哈希。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_source_inventory_e39.py --phase inventory
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_source_inventory_e39.py --phase replay
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_source_inventory_e39.py --phase identity1031
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_source_inventory_e39.py --phase version0524
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_source_inventory_e39.py --phase finalize
```
