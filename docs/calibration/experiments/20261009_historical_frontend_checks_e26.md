# E26｜全历史前端资产横向检查与 White 曝光档位留出

日期：2026-10-09。执行脚本：[historical_frontend_checks.py](../../../scripts/calibration_validation/e26_historical_frontend_checks/historical_frontend_checks.py)。产物目录：`tmp/calibration/20261009_historical_frontend_checks/`。

2026-10-09讨论补充：本报告White/MLA/曝光部分为实际复算，光度field部分仅重聚合旧summary，没有重跑字符纹理板＋SL稠密深度的二维场优化。旧LF_calibration的characterboard/shiftmap路线和v2二维delta路线另见[空间标定路线](../spatial_calibration_routes.md)。0319/0524的具体设备/估计异常不作为一般空间标定反例；White CV与local−ideal也不是安装三维几何的独立验证。

随后[E37](20261009_texture_sl_e37.md)已新增三批44字符板/57棋盘帧的实际条件留出优化，包含二维角点、纯光度、几何联合与独立纹理LK。它与本报告旧summary聚合分别记账，不改本报告历史数值。

## 可以用于讨论的结论

1. **前端已有相当多资产，但独立覆盖远少于文件数。** 本地 15 个 White/MLA 目录均已实算；Ubuntu 当前 rig 及 0704 三个处理分支另实算 4 个目录。1031/noscan3 的 slope、ideal、local 与 1222 逐元素相同；0604 的配置直接复用 0526_2 的前端。它们不能作为额外独立前端验证。
2. **新定位到两处曝光标签与表观响应不一致，且确实进入了保存的 slope。** 1222 `11.tif` 表观响应约为名义 10 档；0526_2 `020.tif` 约为名义 12 档。生产规则复算与保存 slope 的相对差 P95 约为 4×10⁻⁸。只说明输入响应与当前曝光标签的仿射模型不一致；不能定位为传感器非线性、快门、照明或文件处理中的哪一环。
3. **高 R²、低 White CV、较小 local−ideal，不能互相替代，更不能替代公制深度。** 曝光疑点隔离后，1222 的内部校正 White CV 反而增大；0526_2 略减小。0524 的 White 一致性最好，但 E19/E23 的静态 D 空间校正没有检出总体收益。0704 的局部中心偏离更大，而其内部 White CV 更低。这些都是“单一前端总分”的反例，不排除前端参与误差机制。
4. **旧 E21 的 CMOS 坏点数口径有误。** `cmos_bad_pixel_map.tif` 是类别码 0/1/2/3；338、1469 是码值之和，真正非零像素数为 148、637。归一到各自传感器面积，0524/0526_2 分别为 7.33/9.74 ppm。不同 mask 的坐标域和阈值仍需分开，不做并集，也不把算法检出数解释成硬件缺陷数量。
5. **中心视角坐标实现可核对，光学意义仍需独立证据。** 7 个现役配置的零角偏移 map 与翻转后的 saved ideal 逐值一致，四种空间/角域联动 flip 合成检查均为 0；9×9 中心为零基 40 / 一基 41。0319 仍有真实配置冲突：crop 768×1024 大于 grid 407×609，实际 stack 是 407×609，不能按该 crop 复述成标准 768×1024 前端。

## 范围与逐资产覆盖

输入来自 2026-09-25 的 D/E/H 小资产、目录清单以及当前 7 份配置；重新检查文件存在性并读取数组，不无界遍历磁盘。覆盖表逐行保留缺口，不因没有 SL 排除整族。

| 层次 | 本轮实际工作 | 边界 |
|---|---|---|
| 本地 White/MLA | 15 个目录；其中 14 个有 slope+ideal 可运行 White proxy，另一目录只有重新整理的 slope/bias/fits | 包括历史候选、复制/复用资产，并非 15 次采集 |
| 现役配置 | 7 份配置、6 个实际 raw asset 目录 | 1031 与 1222 是数组相同的两个目录；0604 复用 0526_2 路径 |
| 中心 MAT | 37 个候选路径；36 份可读 K，1 份缺失（0319 现役 center 目录） | 读取已存 K/诊断，不是重标定或留出精度检验 |
| 全历史登记 | 204 个根目录、37 个 family 行均有本轮覆盖状态 | 根目录/处理支线不是独立设备或独立采集数 |
| White 曝光输入 | 5 个唯一源目录，143 个有效数值 TIFF；另有 2 个损坏 TIFF | 1031/1222、0526_2/0604 各共享一源 |
| 保留光度结果 | 11 份 summary 重聚合；6 份有 image holdout | 6 份只覆盖 4 个家族，含同一 1222 数据的多个设置 |
| Ubuntu | 当前 rig optics + 0704 三个处理分支，4 个目录、15 个存在的前端文件 | 同一 0704 平均 White 的三个处理版本，不是三次采集；未写远端 |
| P16 | 读取本地保留的 09/26 清单，10/09 SSH 连接超时 | 不声称刷新了 P16 实际前端或安装状态 |

本地根目录状态：12 根含已重算的 White/MLA 资产，24 根仅定位到 center MAT，168 根在此次有界清单内未定位到二者。37 个 family 中 8 行关联本地 White/MLA 子集、5 行仅 center MAT、24 行未定位本地前端参数；这些包含 unclassified/处理支线行，不能换算成设备比例。1031 的 **scan** 行不因日期相同继承 `noscan3` 的前端结论。

机器表：[asset_manifest.csv](../evidence/20261009_historical_frontend_checks/asset_manifest.csv)、[raw_asset_metrics.csv](../evidence/20261009_historical_frontend_checks/raw_asset_metrics.csv)、[root_coverage.csv](../evidence/20261009_historical_frontend_checks/root_coverage.csv)、[family_coverage.csv](../evidence/20261009_historical_frontend_checks/family_coverage.csv)、[exposure_input_manifest.csv](../evidence/20261009_historical_frontend_checks/exposure_input_manifest.csv)。主参数文件清单有 152 个本地存在文件；曝光 TIFF 另列，不混入参数数量。

## White、MLA 与 mask：重新计算结果

`local−ideal` 是局部光斑代理中心与全局理想格的差，单位 raw px，不是物理光轴中心误差。R² 中位数用固定每 4 行/列网格样本，全图分区统计另保留在 JSON。White CV 用当前插值/flip/crop，全部 81 页确定 99.95% 归一化尺度，在 circle3.5 的 37 视角上计算，relative floor=0.8；仅保留所有被评价视角都为正、有限响应的空间位置。未作 bias 减除、坏点修补或实际图像量化。

| 配置/资产 | raw H×W / grid H×W | local−ideal 中位 raw px | R² 中位 | 四角/中心响应 | sensor 非零 ppm | White CV 原始→校正 |
|---|---|---:|---:|---:|---:|---:|
| 1031/noscan3 | 7000×9344 / 776×1036 | 0.227 | 0.99587 | 0.703 | 7.72 | 0.05075→0.00222 |
| 1222 | 同上 | 0.227 | 0.99587 | 0.703 | 7.72 | 0.05054→0.00209 |
| 0319 | 3672×5496 / 407×609 | 0.230 | 0.99995 | 0.683 | 缺 sensor mask | 0.07638→0.01297 |
| 0524 | 3672×5496 / 408×609 | 0.268 | 0.99993 | 0.681 | 7.33 | 0.03742→0.00060 |
| 0526 | 7000×9344 / 775×1035 | 0.250 | 0.99993 | 0.158 | 401.60 | 0.07945→0.01991 |
| 0526_2 / 0604 | 7000×9344 / 775×1035 | 0.235 | 0.99806 | 0.351 | 9.74 | 0.07693→0.01647 |

1031 与 1222 的 White/MLA 数组相同；表中 CV 略不同源于 flip_w/crop 的实际取样。不能据此把数据间差异归因到光学硬件。上述区域为 **raw sensor 方位**，不是翻转后的输出图方位。

2026-10-12补注（[E47](20261012_mask_vignetting_e47.md)）：上表0526的401.60ppm不应读作传感器缺陷率。其26,268个被标像素中26,209个来自`slope≤0`判据，98.5%位于局部响应不足中央25%且距最近微透镜中心超过4px的位置，即25mm镜头重渐晕下外圈微像间隙的未受光像素；同一传感器在1222/0526_2上的被标像素为505/637个，不集中于低响应区。原数值保留；按批坏点率不能跨镜头比较。

当前这几份资产的 sensor mask 与 CMOS map 非零数一致。CMOS 类别码的数值之和不能当数量。0319 CMOS map 非零约 10.78%，但历史阈值/版本与当前 mask 管线未完成绑定，**不能称为 10.78% 物理坏点**；图像响应、阈值与有效曝光覆盖可能参与分类。`full_img_mask` 是 MLA local mosaic（如 0526_2 为 6975×9315），其分母与 raw sensor 不同，另表报告，不与 sensor mask 直接相加。

![前端横向分项指标](../evidence/20261009_historical_frontend_checks/frontend_comparison.png)

## 曝光档位留出：不再只看原拟合 R²

生产源码链：[run_raw_calib.py:34](../../../pipelines/run_raw_calib.py:34) 传入 `ext_slope.exposure_time`；[configs/contracts.py:187](../../../configs/contracts.py:187) 默认 None；[ext_slope.py:98](../../../algorithms/raw_calib/ext_slope.py:98) 在 None 时采用数值 TIFF 文件名。当前 7 份规范化配置均未设置独立曝光数组。`11`、`020` 因而在当前生产入口中是曝光标签，并非本文擅自把一般帧号解释成曝光。它们仍是继承标签，未独立测量实际快门或照明量。

每隔 16 个 raw pixel 取固定网格；按排序后的曝光档交替分成两折，逐像素只用训练档拟合 `I=s·t+b`，测试档只评价 10<DN<250 的未饱和响应，至少 3 个训练有效档。训练与测试曝光不交叉；并列无偏置 `I=s·t`。有效像素分母、逐档观察数和误差均落盘。这里留出的是曝光档，不是独立场景或逐次原始曝光帧。

| White 源 | 有效 TIFF | 每折可拟合像素比例 | 仿射留出 MAE DN（两折） | 无偏置留出 MAE DN（两折） |
|---|---:|---:|---:|---:|
| 1222（1031复用） | 25 / 27候选 | 100% / 100% | 2.339 / 2.462 | 2.359 / 2.437 |
| 0319 | 19 | 84.87% / 96.15% | 0.877 / 0.815 | 1.155 / 1.133 |
| 0524 | 49 | 100% / 100% | 0.450 / 0.457 | 0.507 / 0.508 |
| 0526 | 26 | 99.27% / 98.99% | 0.375 / 0.389 | 0.421 / 0.426 |
| 0526_2（0604复用） | 24 | 100% / 100% | 1.909 / 1.945 | 0.638 / 1.955 |

1222 的 `50.tif`、`60.tif` 为零字节头而非合法 TIFF，明确计入损失，不当有效曝光。0526_2 一折中无偏置模型反而更好：一个异常训练档会拉动截距；增加自由度不能自动保证留出收益。此结果不推荐取消 bias，也不定位传感器机制。

### 两个响应疑点与生产参数的联系

保留主协议所有曝光后，再做事后 source-QC 的 leave-one-exposure-out（LOEO）；没有剔除正式评价帧、重写曝光标签或产出替代标定包。

| 源文件 | LOEO MAE DN | 在其余标签与仿射响应成立条件下的“有效曝光”中位 | 与邻档强度比中位 | 是否为相同采样数组 |
|---|---:|---:|---:|---|
| 1222 `11.tif` | 15.388 | 9.9959（名义11） | 相对 `10.tif` 为1.000 | 否 |
| 0526_2 `020.tif` | 13.981 | 11.8027（名义20） | 相对 `012.tif` 为1.000 | 否 |

这些量只支持表观响应异常。实际曝光未写入这些 TIFF 的 description（只有 shape）；不能判定到底是标签、采集、照明漂移还是平均图处理。亦不能把两张近响应图称作字节相同副本。

使用生产的“首次 DN>10 至首次 DN≥250、至少3点”连续区间重拟 slope，固定 raw 网格上复现保存资产：1222 / 0526_2 的相对差 P95 为 4.26×10⁻⁸ / 4.10×10⁻⁸；另与独立逐像素 float32 `lstsq` 的最大斜率差为 9.46×10⁻⁷ / 1.19×10⁻⁷。它证明疑点所在源确实参与当前保存 slope。

仅隔离对应一个观测、保留原拟合区间的条件敏感性：

| 源 | slope 比例变化中位 | raw 中央区域 | TL / TR / BL / BR 中位 | bias 变化中位 DN |
|---|---:|---:|---:|---:|
| 1222 隔离11档 | +1.860% | +4.640% | +0.543 / +1.285 / +0.007 / +0.191% | −0.955 |
| 0526_2 隔离20档 | −1.394% | −2.405% | 0 / 0 / −0.898 / −0.915% | +2.339 |

影响不是一个全图统一倍率；首次饱和和有效曝光区间随空间位置变化。但它仍不证明 field 误差来自这些曝光疑点，也不能把 slope 的百分比直接换算成焦距或深度百分比。

冻结已有 ideal MLA、flip、crop，在每 16 个 MLA 取一点（48×64，共3072个）上查询全部81视角。仅重拟被这些双线性采样点用到的307200个 raw pixel，不生成完整新标定图。重拟 slope 与保存 map 的视角值误差 P95 为 6.09×10⁻⁷ / 6.06×10⁻⁸；OpenCV 1/32 子像素插值核的中心页对照最大差为 2.72×10⁻⁶ / 3.45×10⁻⁷。

内部校正 White CV：1222 **0.001906→0.003410**，0526_2 **0.016297→0.015490**。前者变差、后者改善；它们使用各自拟合 slope 的内部 proxy，**不是独立光度精度或最终深度改善**。这也说明不能用更低的自一致 loss 决定曝光标签问题已经解决。

![曝光源诊断与空间影响](../evidence/20261009_historical_frontend_checks/exposure_diagnostics.png)

## 光度细化：历史 image holdout 独立列出

本轮只重新聚合这些已保存数值、核对图像名册不重叠及收益计算；没有重新运行 GPU 光度优化。5 份现役生产 summary 均是 fit-only，不把其训练收益当留出。

| 既有实验 | fit / heldout 图像 | 整体 image-heldout loss 改善 | 子集与反例 |
|---|---:|---:|---|
| 1222 full，24视角 | 65 / 15 | 7.259% | checker8图7.920%，pointboard7图6.251% |
| 1222 full，36视角 | 65 / 15 | 7.404% | checker8图8.134%，pointboard7图6.287% |
| 0524 fixed field | 47 / 13 | 2.527% | 主棋盘6图−1.335%，次棋盘5图+7.835%，pointboard2图−0.649% |
| 0526 fixed field | 21 / 7 | 2.616% | checker4图+3.617%，real1三图+1.170% |
| 0526_2 fixed field | 47 / 15 | 1.689% | checker8图+2.020%，real1七图+1.095% |

1222 另有 14 fit / 2 heldout 的小设置，完整数值保留但不与15图设置视作独立复现。所有重聚合 gain 与原 JSON 差为0，fit/test `(set,name)` 交集为0。上游 corner field、K、参考深度可能利用全会话，因此这些是**条件于保留标定资产的 image holdout 光度 proxy**，不是 E12 那样整个外折重新拟合后的度量深度实验。

## Ubuntu 与中心定义的边界

Ubuntu 当前 rig `lf_optics` 的 local−ideal 中位 0.23454 raw px；0704 White 候选为 0.40218，二者 ideal 的点距离中位0.03576、P95 0.07189 raw px。0704 候选 slope 文件实际来自同一 `mean_white_float32.tif`，没有新的多曝光 R²/bias；不能把它与旧多曝光斜率图当相同辐射估计量比较。三份候选仅 mask 路径不同，不能计为三次光学复现。

“中心视角”在本轮可核对的实现意义是 saved ideal 上零角偏移的采样图；不是 raw sensor 中心一个 pixel，也不等于已独立测量物理光轴。当前接口 `viewidxs_to_uvs` 返回 MATLAB 一基 `[v,u]`，必须减5才是9×9的有符号偏移；本轮实现与合成锚点明确检查了这一点。主点偏心本身不是 K 错误证据。

## 与跨家族 field 结果怎样联系

已有 E20/E23 的稳定性与校正收益提供另一条观察轴：1222/0526_2/0526/0903 收益明确，0524/0319 未检出总体收益。此处只有前五者中的四种独立 White 源及0319有可用本地前端；0903 的 White 来源未绑定，不能借同尺寸资产补上。

0524 的 White 内部 CV 比有收益的0526/0526_2小很多；0319 的 local−ideal 中位也没有明显大于收益家族。因此当前数据**不支持使用坏点数、MLA拟合残差、曝光R²或White CV任何一项单独决定静态 field 是否有益**。它没有排除更具体的离轴PSF、逐帧耦合、偏置/曝光异常或边缘反射机制；尤其不能沿用“前端已排除”的强表述。

## 验证、复跑与当前缺口

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e26_historical_frontend_checks/historical_frontend_checks.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e26_historical_frontend_checks/historical_frontend_checks.py --exposure-only
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e26_historical_frontend_checks/historical_frontend_checks.py --exposure-diagnostics-only
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e26_historical_frontend_checks/historical_frontend_checks.py --remote-only
```

`--refresh-white-only`、`--refresh-ledgers-only` 用已有主表补算对应模块，避免重复读取其它大图。所有产物在本轮独占 tmp 目录，原始/生产资产、模型权重与远端文件均未改变。

- 坐标合成四种 flip 与7配置中心 map 锚点均为0；实际6份 center stage 均记录中心页41。
- 36份保存 K 可读；这是资产检查，不是36次新 K 标定或独立精度试验。
- 两异常源的生产 slope、独立逐像素 `lstsq` 和 OpenCV 插值锚点如上，曝光样本损失明确。
- 光度历史 holdout 的 gain 重算与名册检查通过；没有伪造新的光度优化结果。
- 尚未验证曝光响应疑点的物理原因，也没有重估 MLA 或把替代 White 接到自然场景/模型深度。此条保留为下一轮可纯离线执行的有界敏感性实验。
- 早期扫描、户外、LF-only与PSF数据即使没有这些前端参数，仍可进行成像域、角域与2D内参检查；本轮不把缺少 White 或SL当成整族退出依据。
