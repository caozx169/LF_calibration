# E38 自然/混合场景独立LK观察器

原始图像、SL缓存、生产参数只读；这里只写跟踪缓存、逐帧覆盖、独立评价和小预览。主实验的优化、名册与正式报告由主agent维护。

## 观察器契约

- 81页TIFF明确选源零基 `[22,31,38,39,40,41,42,49,58]`。源中心40映射选页局部中心4；八个非中心按实际VU `[-2,0],[-1,0],[0,-2],[0,-1],[0,1],[0,2],[1,0],[2,0]`。
- `intensity_scale`是转换到[0,1]的**乘数**；已存uint8使用1/255，再round×255供LK。配置中的output_scale=320属于传感器→prefield的上游增益，不能拿来作现存uint8的归一化除数。本观察器没有逐图增益归一化。
- 中心goodFeatures：最多1800点、quality=.006、minDistance=12px；中心必须是指定SL sidecar的正有限Z，5×5邻域至少9个正像素、有效深度范围≤20mm，排除图像边缘32px和近黑/近饱和强度。这里不由深度推算目标视差。
- 八视角分别forward/backward LK，21×21、三级金字塔，FB误差≤.35px，目标边界16px。**八视角全部合格**才进入主评价。自然遮挡、低纹理与边界造成的损失单独计数，不靠预测深度误差剔点。
- 永久缓存原始坐标、每视角status/FB/边界gate、中心SL Z、局部深度范围与有效邻居数。相同源路径/尺寸/mtime和观察器参数才复用，不在不同方法间重检测。
- 源SL sidecar可能含上游投影/插值；这里的正像素是**保存投影域支持**，不认证为未插值的原生SL测量。观察器自己不补洞，正像素数和跟踪点数均不当独立原生测量次数。

评价规范：`side−center=(A/Z+C)·uv_xy+field(side_xy)`，field为 `[8,2,Gh,Gw]` 的原生像素XY端点双线性场；每方法使用自己的训练A/C，b=0。先记每方法正有限逆解覆盖，再固定跨方法共同mask，报告Z MAE/bias、沿基线及垂直基线RMS、逐视角D的MAD。LK只是独立观察器，SL参考/K/T仍冻结，非公制真值认证。

## 接口与复跑

```python
packet, reused, cache = cached_track_frame(frame, root=E38_ROOT)
rows, detail = evaluate(packet, {
    "raw": {"field": zero_field, "A": raw_A, "C": raw_C},
    "candidate": {"field": field, "A": A, "C": C},
}, return_detail=True)
```

`detail`含 `eligible/common/predictions/residuals/disparities`。逐方法预测及共同mask也可保存供复核。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/natural_texture_tracker.py --phase anchors
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/natural_texture_tracker.py --dataset 20251031
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/natural_texture_tracker.py --phase evaluate --scheme interleaved5
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/natural_texture_tracker.py --phase coverage
```

评价逐文件遵循solver每fold的 `fit_info.json:test_image_keys`，不另推断分折；检查natural train/test无交集，且每帧不重复出现在多个评价折。`--fit-root`允许读取独立pilot参数，`--label pilot`把产物隔离为 `pilot_interleaved5_*`，仍使用本根的原轨迹缓存。

## 已完成覆盖

| 批次/组 | 文件 | 检测中心 | 八视角共同支持 | 最少单帧支持 |
|---|---:|---:|---:|---:|
| 1031 real1 | 32 | 22628 | 21928 | 5 |
| 1031 real2 | 34 | 29596 | 29025 | 74 |
| 1222 real1 | 107 | 70040 | 57764 | 6 |
| 0524 real1 | 32 | 8903 | 8573 | 110 |
| 0526 real1 | 12 | 2838 | 2797 | 155 |
| 0526_2 real1 | 30 | 28681 | 28302 | 457 |

247文件全部成功读取/跟踪，162686检测中心中148389通过八视角共同gate。后3批74real文件使用输入准备阶段的隔离current-K/T/native-SL重投影；生产旧depth未改。0526_2原有31个数值目录但公prefield缺00023，因此本观察器明确30/31图像覆盖，不伪造空图。

1031有4帧、1222有17帧少于100个合格点，完整名册见 `coverage_all_groups.json`；这些帧保留，统计方差和视场代表性不与上千点帧等同。文件数不自动当作独立物理姿态数。

real是来源分组，不等于247张全是纯自然场景。0526首/中/末图实际为圆点板及光学台；0526_2代表图包括材料纹理板和圆点板。只读取实际图像作这一内容记录，没有据此筛去图像、改物理板身份或称专门字符板。

`1222_low_track_support.png`针对00077/00078按跟踪损失挑选，未按深度误差选图。两帧中心页大部分近均匀/模糊，goodFeatures检测背景细颗粒，全部8视角gate只留21/29个中心，集中在暗目标与边缘。这里记录纹理/观察器覆盖，不物理归因MLA，也不据此筛去两帧。

`coverage_by_group.png`分别显示固定名册检测/共同支持和12格视场支持；格坐标按各自图域归一，仅是覆盖描述，不代表不同硬件的同一物理成像区域。

## 合成/接口锚点

`synthetic_anchors.json`全部通过：已知field+curve精确逆解最大9.1e−13mm；只改评价参考Z，预测不变；[0,255]与显式[0,1]转换逐值同一uint8；单视角失败使该中心不进八视角共同集；负逆解计损失；深度0和边界跳变排除。合成锚点不替代实际场景测量准确性。

## 跨批参数条件

另见 `../transfer/parameter_conditions.json`。实际配置和 `algorithms/preprocess/view_sampling.py`都已读取：1031 flipW=false，1222=true；该实现同时翻空间W与角域U。因此 `reflect_field_and_views`同时进行UV-U重排、控制网格X反序与dx翻号。往返场差0、采样协变误差4.4e−16px。A/C对这一个坐标操作本身不变，目标曲线仍须只用目标训练帧估计。

这只转换坐标约定，**不移除1031镜面/扫描及1222无镜面非扫描的光路差异**。两者同硬件是用户确认，“没调焦”仍有回忆边界。0526与0526_2同65MP相机/MLA，但25/50mm镜头不同，数字同形的field不据此等价。0524小面阵与大面阵支线不当相同设备的直接转移对照。

有意义的转移候选应冻结来源field、仅在目标训练帧重拟A/C，与目标自身训练field及无field一起在目标测试帧比较；保留不能对应的条件，不按测试误差反选反射/符号/尺度。数字转移结果只能评价此候选协议，不能宣判空间标定原理有效或无效。

## Pilot 与正式产物分开

1031 pilot仅fold0的14张自然测试图：八方法共同10452/10688检测中心，0逆解损失。raw/corner_xy/natural_joint/combined_joint/natural_photo_fixed帧均MAE分别23.729/16.430/16.455/16.462/16.361mm；这是接口复核和pilot记录，不替代正式五折或跨场景排名。正式参数完成后使用无pilot标签的同名scheme产物。

1031正式五折66图已经按每fold真实测试名册评价，全部50953/52224检测中心共同，10方法均无逆解损失；5份fit_info的A/C与NPZ逐值一致。八基础分支及两权重候选都保留：

| 方法 | 帧均MAE mm | 胜raw /66 |
|---|---:|---:|
| raw | 24.5205 | — |
| corner_xy | 19.0878 | 52 |
| geometry_joint | 19.1433 | 53 |
| checker_joint | 19.1254 | 53 |
| natural_joint | 19.1185 | 53 |
| combined_joint，几何权重5 | 19.1291 | 53 |
| combined_joint，几何权重.5 | 18.9027 | 54 |
| combined_joint，几何权重.05 | 17.8165 | 59 |
| checker_fixed | 19.1550 | 52 |
| natural_photo_fixed | 18.4005 | 58 |

权重候选由主agent预列，不从这张测试表选生产参数。横向RMS raw→corner→.05候选为.127664/.123753/.122877px；视角D的MAD为.030901/.021840/.021446px。共同MAE接近不等于逐点预测等价。分组结果/逐帧CSV/预测与共同maskNPZ均存 `interleaved5_*`；只作为1031当前光学/参考条件下结果，后续其他批次另表。

`full_checker_*`为只用棋盘角点及棋盘图像拟场的独立来源对照：66real图均未进这次新field/curve训练，raw24.5500→corner19.0049、geometry18.9860、checker_joint18.9801、checker_fixed19.0593mm，各校正分支55/66胜raw。历史K/T仍冻结，不能称整条参考链全部留出。

所有p为探索性名义帧级检验，历史数据已反复查看，未作多重比较校正；逐点数不当独立实验样本数。生产参数未替换，未拍摄或模型推理。
