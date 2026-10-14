# E34：历史未归类根的实查与新二维 K/D 支线

2026-10-09。离线，只读原始/生产资产；所有新产物位于 `tmp/calibration/20261009_unclassified_reconciliation/`。未拍摄、未推理、未改远端、未提交 Git。这里只解决此前未看过的历史范围与可执行的二维检查，不把目录路由当成硬件身份标定。

## 结果与边界

旧总账的 **204 个根逐条保留并检查当前存在性，均存在**。此前 **96 个 unclassified 根全部做了有界实查**：读取现有索引后，按真实路径检查文件头、有限目录条目、代表图和 metadata；旧未知根共取 **272 张代表图，每根最多 3 张**。新顶层刷新另外发现 **46 项：16 个目录、30 个散文件/归档**，单列而未混入旧 204 分母。

这消除了“96 个根完全未检查”的空白，**没有消除角域、硬件、对焦、材料、尺度等未知**。目前的分类是下一步可问问题的路由，不能叫 96 个新物理家族，也不表示全部历史帧已经算完。

9 个旧未知根能精确关联既有 E05/E23/E27/E29 输入或解码 manifest，4 个只能关联已盘点 raw 源与候选缓存（尚未证明是同一观测）；9 个另列二维棋盘候选。合计 19 个旧未知根的代表图检测到棋盘，其中包含这些已绑定根。

对 **9 个新增二维棋盘候选根全部做了有界 K/D 尝试**：12 个目录、19 个固定图域/观察器协议，185 个预选源文件（每目录最多 24 个）。最终 **8 个目录/8 个协议、120 个有效源文件**完成 unit-grid K/D 留一验证，其余 11 个协议按不足/失败保留。文件数不等于独立物理姿态数，尤其 1018 的同一叶目录板心跨度不足 1 像素。

主要新现象是：**0.26–0.47 px 的棋盘 RMS 可以伴随 23%–245% 的留一焦距波动；0.09% 的极小同模型留一波动也可出现在几乎没有板姿态变化、模型间焦距差 16% 的序列中**。像素残差、同模型稳定性、模型设定差异与实际姿态多样性需要分开报告。首批四目录的计算结果逐值不变。

## 1. 逐根证据与范围

输入是 `docs/calibration/coverage_matrix.json` 的旧 204 行、`docs/calibration_audit_20260925/{inventory,hdrive_inventory}/directories.json`、assets/evidence 索引，以及 E05/E27/E29 的真实来源记录。

本次不重走 49 万文件的全盘扫描。每根 live BFS 最多 14 个目录、每目录先读 96 条目；已索引的优先目录最多读 256 条目。`check/calib/board` 等字样只用于安排检查顺序，不能据此判定目标类型或硬件。

每根最多三张代表图，TIFF 记录真实页数/页形状/dtype，并取 `floor(page_count/2)` 页作为确定性的二维代理。它 **不是已确认的中心视角**。AVI 只取首帧；RAW 没有独立 schema 不猜解码。图像语义探测最长边 1200、逐图 p1/p99.5 转 8 bit，完整记录缩放；这些坐标不作为全分辨率计量坐标。

固定棋盘候选内角点尺寸为 11×8、8×11、8×5、5×8、19×13、13×19、26×17、17×26、14×11、11×14、9×6、6×9。先 classic FAST_CHECK/adaptive/normalize，必要时 SB；失败只描述所抽图与这些配方，**不证明全根不存在棋盘或其他标定目标**。

最终 96 根路由如下，互斥且和为 96：

| 当前路由 | 根数 | 已知内容与仍缺的东西 |
|---|---:|---|
| 多页图像域、页面语义未绑定 | 31 | 实际多页头/代理图已读取；不猜扫描位置、角域、页顺序、物理中心 |
| 二维图像域、所抽图未确认棋盘 | 15 | 不意味着全根无板；包含其他真实目标/自然场景 |
| raw/video 图像域、光学身份未绑定 | 12 | 文件或首帧可读；未凭尺寸/日期推硬件 |
| 新二维棋盘候选 | 9 | 至少一张抽图固定配方检测成功；不自动绑定板尺/材料 |
| 精确来源关联已有工作组 | 9 | 来源路径关系直接成立；物理硬件与会话边界仍按原实验限制 |
| 小图像域、用途未绑定 | 6 | 包含 PSF 线候选；小尺寸本身不能证明是 PSF，图标也不能当光学数据 |
| 点云/图像候选 | 6 | 有实际 PCD 等 schema；不把 LiDAR 当成 SL |
| 已盘 raw 源、缓存对应待证 | 4 | 有 source inventory 路径与候选缓存；不当已证明的独立配对帧 |
| 有界检查中为空 | 3 | 当前根存在但所查目录无文件；不从旧损坏名字猜别名 |
| camera/object 标注数据 schema | 1 | 真实 JSON 有 camera_data/objects/pose 等字段；不仅凭目录名认定 synthetic |

“为空”的三个根为长哈希命名根、字面名称 `2…`、`scene 10`，本次它们确实存在，不需要猜测改名或删除旧总账行。旧 JSON 中损坏的中文未尝试恢复，新的说明按实际路径、文件 schema 与数值重写。

![逐根覆盖与二维稳定性](../evidence/20261009_unclassified_reconciliation/root_coverage_kd.png)

## 2. 与既有实验的绑定不是日期推断

以下 9 根的至少一条来源关系直接成立：

| 根 | 可复用证据 |
|---|---|
| D:/BBNC/Dataset/20240925 | E23 独立二维支线 + E29 原生 SL；二维相机身份仍未绑定 |
| D:/BBNC/Dataset/20241120 | E23 独立二维支线 + E29 SL；二维 3 页近重复协议仍按 E23，不改为物理中心 |
| D:/BBNC/Dataset/20250414 | E05/E27 参考/内参线 + E29；原名义尺度冲突限制保留 |
| D:/BBNC/Dataset/20251223 | E05/E27 + E29 checkboard/checkboardfix |
| D:/BBNC/Dataset/20260318 | E05/E27 + E29 checker |
| D:/BBNC/Dataset/20260418 | E05/E27 + E29 checker |
| D:/BBNC/Dataset/tmp | E05/E27 legacy_tmp + E29；原重复/名义冲突限制保留 |
| E:/rawdata/20251223 | E29 解码源中的 checkfix 精确原始路径；其他 set 仍各自保留 raw/cache 待证边界 |
| H:/20250509 | E29 checkboard 解码源；其他 board/calib/test 等 set 未因同根而自动共享其资格 |

另四根 D:/BBNC/Dataset/20241008、E:/rawdata/20260318、E:/rawdata/20260418、H:/20250819 有已盘点 MPDAT/raw 源与候选缓存关系，但当前文件映射只支持 source inventory 关系，**没有升级为已证明的共同观测**。

机器表每条 `source_relations` 给出真实输入路径例子、工作组、关系强度与边界。尤其不把 E:/rawdata/20260318 和 D:/BBNC/Dataset/20260318 单凭同日期当成逐帧相等。

## 3. 代表图揭示目录名的陷阱

- `20250624/lf/calibration/center/chosenviews/01.tif` 抽取的页是室外圆形包围的单十字目标；`calibration/center` 不等于棋盘标定，也不等于已定义物理中心。
- `20251118/board/00.tif` 所抽页是 USAF 1951 分辨率卡。`board` 不等于棋盘；这类数据可服务清晰度/分辨率/视角一致性，但不能直接放进矩形棋盘 PnP 口径。
- `1018/.../Tor_20231018_19_23_25_1_1.tif` 所抽页中 11×8 角点确实落在棋盘交点，文件头为 64 页；仅这两项仍不能决定 64 页是角域、扫描序列或其他组织。
- `fat` 的实读 JSON 包含 camera_data、objects、object pose/cuboid 等字段。它可按标注数据路由；这不证明它是本地物理标定采集，更不凭名字给它分材料精度等级。
- `all/data/artroom1` 的 `calib.txt` 实际包含 cam0/cam1、baseline、width/height，伴随 PFM 浮点图；它属于需要独立 schema 解释的立体参考支线，不应混入本机 LF/SL 观测。
- 新顶层 `Blender_file` 的 `.blend` 文件有真实 `BLENDER` 二进制头，可明确记录为场景源/支持资产。其他新名称没有同等 schema 证据的仍保留用途未定。

这些视觉判断只落在指定图/页，不把一张目标的类型推广到整个根。记录在 `visual_target_examples.json` 与每根 ledger 的 representative_evidence 中。

![代表图](../evidence/20261009_unclassified_reconciliation/representative_contact_sheet.png)

## 4. 新二维 K/D 实验

### 固定协议

首批先完成 4 个满足至少 8 帧条件的目录，随后把这次发现的 9 个候选根全部做有界扩展。**目录之间不合并，相同日期也不合并**。每目录最多 24 个文件，选文件次序与等距子样本索引在检测/误差评价之前固定；失败文件逐条记录，不按深度/像素误差筛帧。两个同日目录不是两个已确认独立硬件状态。

首批固定 11×8 图案；扩展按代表图预先固定 26×17、8×5、9×6 等图案。TIFF 页索引固定，视频首帧与同目录 TIFF **分协议**；1018 的 379×499 与 3032×3992 两个图域也先读头分开。校准使用最长边 1600 的固定解码域，**像素单位只属于这个保存的图域**。首批四目录不发生缩放；后续 H0417、20241209 确实缩放，不能把它们的 px RMS 直接与原分辨率 RMS 比较。对象点是单位平面网格，不给物理格距，也不输出公制深度。

比较 pinhole（无畸变）与 radial2（k1/k2，固定 k3，零切向）。两者使用同图同角点。每个留一折只用 n−1 图拟合 K/D，然后在留出图上单独 solvePnP 姿态并报告像素 RMS。故“留出 RMS”测的是该 K/D 下的板面投影相容性，**不是完全不拟合姿态的纯预测误差，更不是绝对深度真值**。

LOO 离散是当前算法/图集下的数值敏感性，包含非凸优化、模型设定和几何约束的影响；不等于已校准的无偏参数置信区间。大离散不能单凭本实验物理区分“优化病态”与“观测约束不足”，小离散也不能代替多姿态/跨状态外部验证。

所有候选的 hardware_identity=unbound，metric_board_pitch=unknown。图域可标二维 K，并不意味着它能安全挂到现役中心视角或生产标定包。

### 首批四目录（逐值保留）

下表 RMS、fx、主点波动均为各自固定图域的像素单位；焦距离散为 LOO 各折 fx 标准差/均值。

| 目录 | 选取 / 有效 | 图域 HW | radial2 全拟合 RMS | radial2 留出姿态 RMS 中位 | LOO fx 波动 pinhole / radial2 | radial2 主点 LOO std(x,y) |
|---|---:|---|---:|---:|---:|---:|
| 20250312/lf/checkboard | 10 / 10 | 776×1037 | 0.091 | 0.083 | 1.46% / 1.40% | 3.17 / 13.75 |
| 20250320/lf/checkboard_extrin | 15 / 13 | 776×1037 | 0.473 | 0.144 | 21.91% / 23.49% | 16.96 / 91.10 |
| 20250320/lf/checkboard_intrin | 24 / 20 | 776×1037 | 0.394 | 0.121 | 1.12% / 1.60% | 12.26 / 46.55 |
| 20250417/lf/checkboard | 18 / 17 | 537×717 | 0.714 | 0.082 | 2.10% / 2.99% | 21.60 / 22.82 |

`20250320/checkboard_intrin` 全目录有 25 个候选文件，本实验预先等距抽 24 个；**不是全 25 帧实验**。首批成功分母是 67 个预选文件、60 个有效文件；另 0324 为不足例 8 选 / 4 有效。所有失败信息仍在每目录 summary。

`20250324/lf/checkboard_extrin` 固定配方只得到 4/8 有效图，因此未拟合 K/D，也没有换低阈值/换图案去追求满足 n≥8。检测失败不判源图无棋盘，代表图恰有一张棋盘检测成功。

### 可讨论的新现象

1. **小像素误差不保证内参充分约束。** 0320 extrin 的 radial2 RMS 0.473 px，但 fx LOO std 23.49%、主点 y std 91.10 px；无畸变模型也同样不稳定，不是只加畸变参数才出现。
2. **同模型留一波动不涵盖模型设定差异。** 0320 intrin 的 fx 从 pinhole 3577.37 到 radial2 3907.73 px（+9.23%），两者 LOO fx std 仅 1.12%/1.60%；0417 从 4972.89 到 5485.97 px（+10.32%），LOO std 2.10%/2.99%。可以讨论模型/主点/畸变耦合，但不凭此挑哪一个是真 K。
3. **有相对稳定的反例对照。** 0312 pinhole/radial2 fx 3825.90/3812.40 px（−0.35%）、RMS 都约 0.091 px；说明不能把所有历史二维标定一概说成严重不稳。但相机身份与尺度未绑定，仍不外推到生产。
4. **目标/图域可用性要独立于目录名。** 同为 `board/calibration` 路径可以是棋盘、十字、分辨率卡或白场；可执行的问题不同。现阶段不强行让每根都满足同一完整公制评价链。

四个成功目录的角点数组未出现跨文件逐值完全相同的副本（`kd_duplicate_array_check.json`）。这是有限的角点数组检查，不宣称原始图像或物理姿态全部独立，也不取消既有全历史去重规则。

### 扩展：其余候选与 1018 已索引支线

| 新成功协议 | 选取 / 有效 | 原始 HW → 拟合 HW | 固定页/目标 | radial2 RMS / 留出姿态 RMS中位 | fx LOO std pinhole / radial2 |
|---|---:|---|---|---:|---:|
| H:/20250417/lf/checkboard | 18 / 17 | 7000×9344 → 1199×1600 | 单 BMP、11×8 | 1.551 / 0.484 px | 4.27% / 3.44% |
| 20241209/raw/lf/checkboard | 15 / 15 | 2328×3111 → 1197×1600 | 81 页中 page40（0-based）、26×17 | 0.563 / 0.488 px | 0.226% / 0.352% |
| 1018/.../Tor_20231018_19_26_07_2 低分辨域 | 22 / 19 | 379×499 → 不缩放 | 64 页中 page32、11×8 | 0.536 / 0.537 px | 0.394% / 0.090% |
| E:/rawdata/20250610/checkboard（补充观察器） | 9 / 9 | 918×1368 → 不缩放 | AVI首帧、连续8×5子网格 | 0.257 / 0.262 px | 178.53% / 245.40% |

这些表中的新增 60 个有效源文件使成功总数达到 120，但 D/H 同日、同源处理版本可能相关，不能把它们当 120 个独立物理观测；本实验只按明确路径/图域分别保留，不偷偷合并来源。

**1018 的稳定不是多姿态精度证据。** 阳性代表图所在 19:23 叶目录只有 2 个文件，2/2 有效仍不足。另两条已索引兄弟叶目录当前有 66/65 个 TIFF，包含低分辨图域与尺寸正好 8 倍的高分辨图域；不池化。19:26 叶目录预选 24 个文件，拆为高分辨 2 个、低分辨 22 个；后者 19 有效。其板心跨度仅 **0.954×0.785 px**，水平格距范围 27.232–27.304 px。LOO fx std 虽为 0.090%，pinhole→radial2 的 fx 2761.67→2324.95（−15.8%）、fy 4934.24→3206.34（−35.0%）。这里只得到近重复几何中的拟合稳定性，不能说有 19 个独立姿态，也不判硬件真实像素比例或焦距。页/扫描语义仍待来源确认。

**裁切棋盘的补充观察器。** E0610 代表图中棋盘大面积超过画幅，固定 8×5 与 9×6 检测各只有 2/9。为避免把“整板尺寸不匹配”当成“没有棋盘”，追加一个明确分开的探索协议：按本机 OpenCV `findChessboardCornersSBWithMeta` 的 `CALIB_CB_LARGER` schema，预先固定最小 8×5，在实际返回的角点格点中取连续的 8×5 子网格。整格 shape 与转置都逐帧记录；不是根据 K/误差挑子网格。该补充协议恢复 9/9，但 K 极不稳定：pinhole fx **11466.18 px** 与 radial2 **538.99 px**，二者 RMS 仅 0.270/0.257 px，radial2 fx LOO std **245.40%**。源数据有二维棋盘，不代表具备充分的内参约束。

子网格的物理原点不要求跨图相同，因为二维 K-only 中每图单独拟合板姿态；**该观察器不能直接用于 LF/SL 同板角点身份、外参或绝对深度配对**。所有输出标明没有共用物理格点原点，亦未把 8×5 当完整实物板规格。它是补充观察器协议，原固定 pattern 负结果保留。

### 全部不足/负结果

| 支线 | 固定域预选/有效 | 处理 |
|---|---:|---|
| 20250324/extrin | 8 / 4 | 保留首批不足例，不拟合 K/D |
| 1018/19:23 叶目录 | 2 / 2 | 源文件本来不足，不跨叶目录补帧 |
| 1018/19:26 高分辨域 | 2 / 2 | 与低分辨域分开，不混为24个同域样本 |
| 1018/20:01 高分辨域 | 1 / 0 | 固定配方失败，仍保留头/路径 |
| 1018/20:01 低分辨域 | 23 / 0 | 固定11×8失败，不判无其他目标 |
| E0610 AVI、固定8×5 | 9 / 2 | 原观察器不足，保留 |
| E0610 AVI、固定9×6 | 9 / 2 | 与上一协议相同源文件，不算独立样本 |
| E0611 AVI、固定11×8 | 9 / 4 | 与 TIFF 不池化为8帧 |
| E0611 TIFF、固定11×8 | 9 / 4 | 单独域不足 |
| E0611 AVI、补充子网格 | 9 / 3 | 补充观察器未普遍恢复覆盖 |
| E0611 TIFF、补充子网格 | 9 / 3 | 同上，不勉强拟合 |

另 1018/19:11 叶目录当前只有 5 个文件，未进入至少8文件的 K/D 拟合；原根的两张抽图阴性不扩成五张全部无板。计数写入 `2d_kd_directory_coverage.json`。总账中的 12 个“尝试目录”不把这条预先因文件数不足而未检测的目录算入 K/D 尝试。

扩展不改变首批任何数值：`initial_four_unchanged_anchor.json` 中保存原五条结果（四成功、一不足）的逐对象相等检查为 true。

## 5. 失败、限制与下一步路由

总体代表图探测（旧未知 + 新目录）尝试 288 张、成功解码 287 张。剩余 1 张是 `f6_226_wigner/__MACOSX/.../._...tif` 的资源分支文件，真实头不是 TIFF；按失败保留，未据此判全根损坏。两处 int32 PNG resize 不支持的问题通过 float32 语义代理转换修复，原始 dtype 和首次失败保留；未改源图。

部分高纹理/白场图使 OpenCV 棋盘搜索耗时过长，第一次本任务私有 probe 进程在保留已完成根后中止；重启仅补未完成根，并为私有检测子进程加 25 秒硬时限。最终 H:/20251203 一张白场 BMP 记录 `timed_out/unresolved_not_negative`，其文件头与代表图仍保留。没有因此中止或清理其他任务/共享进程。

仍开放：

- 31 个多页图像域尚未证明页顺序、角域/扫描身份及物理中心，不做 EPI 或跨视角视差计量。
- 12 个 raw/video 域、6 个点云候选、6 个小图像域仅有有界代表证据，仍需逐支线 schema/生产器关联；不会把它们算成已完成完整标定验证。
- 4 个 raw/cache 候选关系不等于共同帧身份，尤其跨 D/E/H 的同名、同日期不可替代内容/生成链证据。
- 新发现的 16 目录只做相同有界探测；未解码/未达到图域下层的保留 evidence_insufficient。包含系统/应用支持根，不自动扩成光学实验。
- 2D 棋盘支线不判断板材、印刷精度、焦距毫米值；没有绝对深度，也不能挂生产相机。不能用本批的 pixel RMS 给硬板/纸板排精度等级。
- 未建立共用物理光学状态的两个目录不能仅凭图像尺寸/日期共享 K；0320 intrin/extrin 的差异应作为需要来源核验的现象，而不是宣布两者应当同 K。
- 原 108 个已有分类根只补当前存在性与精确来源关系，本批没有重新抽全部代表图；已有 E05–E33 科学结论按各自覆盖范围保留。

主 agent 另行只读补了新顶层归档的中央目录/schema 证据，见 [archive_headers.md](../evidence/20261009_historical_synthesis/archive_headers.md)：25 个 ZIP 可列头、1 个 `20251222.7z` 列头失败。少量成员同值只支持那些成员，不能说整个归档等于现有目录；归档不被计作新的独立数据集。该补证未由本脚本扫描、解压或修复。

可继续的离线路由是：先把已有明确角域 schema 的棋盘候选接入相应观察器协议；没有角域 schema 的继续作为独立二维图域；十字/USAF/PSF/white 分支用它们实际支持的定位、分辨率、光度/前端一致性问题。不存在必须先拍新数据才能做下一步的门槛。

## 6. 交付与复现

- 脚本：[historical_unclassified_reconciliation.py](../../../scripts/calibration_validation/e34_unclassified_reconciliation/historical_unclassified_reconciliation.py)。
- 总账更新：[root_reconciliation_updates.json](../evidence/20261009_unclassified_reconciliation/root_reconciliation_updates.json)，**list[dict] 共 204 行**，字段至少 `root/classification/representative_evidence/remaining_gap/suggested_family_ids`；同时保留 previous/current category、was_unclassified、exists、source_relations、工作组建议、旧文件数未重扫标记。
- `input_root_reconciliation_snapshot.json` 保存本轮开始时 204/96 的实际范围；主 agent 随后合并分类时，重跑不会把旧未知队列悄悄变成零。
- 新顶层另表：[new_top_level_entries.json](../evidence/20261009_unclassified_reconciliation/new_top_level_entries.json)，46 行，其中 16 目录。`top_level_refresh.json` 保存实际一级目录条目。
- 每根 `roots/*.json`、`representatives/*.png`，新二维 `kd_2d/*/{observations.npz,summary.json}`、`2d_kd_summary.{json,csv}`、不足例及全部检测失败信息。
- 扩展目录/分域结果在 `kd_2d_extended/`，裁切棋盘补充观察器在 `kd_2d_partial/`；`2d_kd_directory_coverage.json` 与 `initial_four_unchanged_anchor.json` 给出新增范围和原表不变锚点。`2d_kd_summary.json` 汇总 19 个协议，只有 8 个达到 K/D 拟合条件。
- [summary.json](../evidence/20261009_unclassified_reconciliation/summary.json)、[validation.json](../evidence/20261009_unclassified_reconciliation/validation.json)。204 根唯一、所有必需合并字段、每根≤3图、固定目录/页、LOO n−1 且留出文件不在训练名单、最少8帧、unit-grid 无公制深度等检查通过。

```powershell
& C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/e34_unclassified_reconciliation/historical_unclassified_reconciliation.py --phase probe --workers 2
& C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/e34_unclassified_reconciliation/historical_unclassified_reconciliation.py --phase repair-probes
& C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/e34_unclassified_reconciliation/historical_unclassified_reconciliation.py --phase kd --kd-limit 4
& C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/e34_unclassified_reconciliation/historical_unclassified_reconciliation.py --phase expand-kd
& C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/e34_unclassified_reconciliation/historical_unclassified_reconciliation.py --phase partial-grid
& C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/e34_unclassified_reconciliation/historical_unclassified_reconciliation.py --phase finalize
```

probe 复用本隔离目录已保存的每根证据；完整从头复跑应指定新的隔离输出目录/显式清除自身缓存后再跑，不能把缓存读取称为重新读了所有源图。K/D 同样复用已完成目录的实验结果。本批实际做过首次源读与计算，图已目检。共享 README/families/conclusions/coverage 由主 agent 统一整合，本报告未写这些共享文件。
