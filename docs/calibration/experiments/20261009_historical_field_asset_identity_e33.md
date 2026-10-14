# E33：生产field资产的帧身份、角域与视差单位审计

2026-10-09。状态：已完成。全程本地离线只读；未改生产资产、旧通用配对函数或历史实验数值。脚本：[historical_field_asset_identity.py](../../../scripts/calibration_validation/e33_historical_field_asset_identity/historical_field_asset_identity.py)。入口：[summary.json](../evidence/20261009_historical_field_asset_identity/summary.json)。

**四条当前MAT主链的旧池化配对，均与严格按源文件绑定的结果逐点一致。** 本次核验的是实际MAT行ID、参考角点ID和37视角数值，不是仅比较hash或最终MAE。现有1222、0524、0526_2、0526主链结果无需因此撤回；但跨帧池化仍不是可推广的安全接口。

## 1. 四条主链：先绑定文件，再匹配该帧角点

生产源码先对每个有效source得到角点数组，再按`valid_files_path`连接到`impts2d_valid`。不同文件可以返回不同角点数，故**总行数除以文件数不能恢复边界**。

本次只对有独立证据的主板连续prefix恢复边界：每个声明为88行的文件块，分别与该**指定文件**的`center_calib_assets/iniCamPose.mat`恢复观测进行帧内配对，最大差必须小于1e−7px；不搜索其他文件补点。全部118个主板文件块锚点为0.000px。

随后，每个名册key先通过`camera_observations`绑定同一source文件，只在该块内匹配参考角点。旧全局Hungarian仅作为待审计实现重放，补存原MAT行ID；该重放另与未改动的原函数逐点核对，确认记录行ID没有改变其行为。

| 主链 | MAT总行/有效文件 | 已证主板源块 | 名册帧 | 严格评价帧/角点 | 与旧池化不同的行ID |
|---|---|---:|---:|---|---:|
| 1222 | 5092 / 61 | 43×88 | 44 | 43 / 3784 | 0 |
| 0524 | 3354 / 42 | 27×88 | 27 | 27 / 2376 | 0 |
| 0526_2 | 2816 / 32 | 32×88 | 25 | 25 / 2200 | 0 |
| 0526 | 1408 / 16 | 16×88 | 11 | 11 / 968 | 0 |

四条主链共106个评价帧、9328角点：旧/严格配对的`ref_idx`、MAT真实行ID及所有视角的坐标**完全一致**，因此后续A/C与field拟合的科学输入不变，无需通过重复拟合来推断数值是否变化。

覆盖与部分角点没有被填补：

- 1222的00028未出现在生产field的有效文件清单中；旧/严格两路均0个观察角点，继续作为43/44帧覆盖损失，未从次板或相近帧借行。
- 0526_2的00016有完整88个LF观察角点，但只有79个有效SL参考；0526的00011为88个LF角点、73个有效SL参考。生产通用评价对SL分支继续使用原`valid_mask`，缺失参考角点不靠其他帧补齐。PnP分支保留其自身完整观测。

### 独立源图像复查

对上述118个明确命名的源文件，读取实际中心页并做OpenCV棋盘检测：固定11×8，优先SB、失败时经典adaptive＋subpixel，记录算法，不以检测结果或深度误差重新选择source。118/118均独立重检测到88角点。

每组“逐帧检测器间坐标差中位”的中位/最大值：

| 主链 | 中位(px) | 最大帧中位(px) |
|---|---:|---:|
| 1222 | 0.095 | 0.695 |
| 0524 | 0.189 | 0.275 |
| 0526_2 | 0.151 | 0.320 |
| 0526 | 0.102 | 0.234 |

这些是独立检测器定位差，不是0.000px源块锚点，也不是源图像误差真值；两种证据分别保存。图像检测没有用于选择或删除科学评价帧。

### 仍未恢复的边界

1222主板后的18个次板文件共1308行，0524主板后的15个次板文件共978行。保存文件没有逐帧row-count字段，本次没有猜测其可变边界；相关次板source文件列表与未知范围保存在各`*_strict_source_boundaries.json`及`main_chain_results.json`。它们不影响上述主板一致性结论，但不能据此声称所有次板角点身份也已恢复。

## 2. 有界资产普查

仅从D/E/H现有asset inventory与7个配置的输出资产目录发现候选，没有全盘递归：58个路径中，24个真实field MAT读取检查、32个pytest合成fixture单列排除、2个配置期望文件当前缺失（0319/0604）。缺少这两个field MAT不等于对应家族没有标定数据，检测源支线仍存在。

逐资产结果见[asset_manifest.json](../evidence/20261009_historical_field_asset_identity/asset_manifest.json)和[asset_coordinate_summary.csv](../evidence/20261009_historical_field_asset_identity/asset_coordinate_summary.csv)。24个真实资产包含当前包、历史backup、photometric候选/heldout/probe和0916 staging；这些版本不是24组独立采集。

| 检查 | 24个真实MAT结果 |
|---|---|
| `uv_offsets`中心 | 均唯一 |
| `uvs−center_uvs`与`uv_offsets` | 均逐项一致 |
| `viewidxs`页布局 | 均与9×9、行主序(v,u)、1-based页索引精确一致 |
| 重算`norm_disparitys` | 最大差≤1.78e−15 px/角向步；逐文件保留参与点数 |
| `fieldoffset`中心gauge | 均为0.0px |
| a/b/c | 19个资产保存齐全，均b=0；5个历史/诊断快照未保存，不补猜 |

视差定义由源码和声明的`uv_order='vu'`核对：

`D_v = ((x_v−x_0) du + (y_v−y_0) dv) / (du²+dv²)`。

单位是**输出子视角图像的像素/整数角向步**；不是原始传感器像素、相机基线毫米或默认某固定9-view网络单位。center的normD有的存0、有的NaN且valid=false，均不作为非中心测量使用。

曲线源码为`D=a/(Z+b)+c`。若Z输入以mm计，则a为`mm·pixel/角向步`、b为mm、c为`pixel/角向步`；场位移`fieldoffset[...,dx,dy]`为图像像素。坐标检查通过只证明表示/计算内部一致，不证明field物理正确。

### coef导出与路径版本

MATLAB源码导出中心块`coef.a=−a`、`coef.b=b`、`coef.c=−c`，适配另一视差符号约定；本次有对应兄弟`coef.mat`的资产均符合此规则。不能将field MAT的负A与导出的正A当成尺度矛盾。

1222还实际保留两份不同位置的coef：

| 路径 | A | C |
|---|---:|---:|
| `D:/BBNC/Dataset/20251222/coef.mat` | 16915.181 | −8.452294 |
| `.../20251222/field_calib_assets/coef.mat` | 16516.427 | −8.300164 |

A相差2.414%。它们是不同参数版本，不根据文件名、数值差异直接推断重新调焦或硬件漂移。当前E09–E24主链明确使用field资产/折内拟合，本次没有改其来源。

跨会话比较A/C至少应同时绑定：二维像素坐标/图像尺寸、角向offset与步长、D符号、深度单位与参考、raw/field状态、具体资产版本及光学状态。仅看A值不足以判定焦距/对焦是否一致。

## 3. MATLAB文件不保证统一像素基与棋盘顺序

复核E28的5个本地Ubuntu数值副本：418帧、相同9十字视角，normD重算最大差均0。用保存的每帧姿态重投影区分row/column棋盘顺序及0/1像素基，五者均为**row顺序、pixel offset=0**，重投影中位0.0367–0.0565px；没有用深度或field收益选择约定。

2026-10-12补注：418帧为五个数值副本的总规模；姿态重投影约定检查实际绑定412/418帧，0709为92/95、0811为65/68，其余会话全部绑定。五会话row顺序、pixel offset=0的结论仍有支持，但不是418/418独立姿态验证。normD自洽检查按副本保存字段进行，不补造六帧姿态。

可直接核验的反例：本地`D:/LFdisp_0916_staging/field_calibration_pnp_105mm_20260916.mat`的`impts2d_valid`与Ubuntu0916副本逐点完全相同。该MAT保存`uv_index_base=1`，但姿态绑定证明其二维像素为0-based。

必须分别记录以下约定：

| 维度 | 四条本地主链 | E28 Ubuntu/deploy副本 |
|---|---|---|
| 2D图像像素 | MATLAB 1-based，由独立center观测锚定 | OpenCV 0-based，由每图姿态重投影绑定 |
| 棋盘角点线性顺序 | MATLAB列遍历（y快、x慢），帧内几何配对 | row顺序（x快、y慢），姿态绑定 |
| 角域offset | `[dv,du]`，中心为[0,0] | `[dv,du]`，中心为[0,0] |
| 保存的绝对uv/page索引 | uv/page为1-based，角域栈按(v,u)行主序 | NPZ仅保留offset；同值staging MAT的绝对uv/page为1-based |

`uv_index_base`声明的是角域绝对uv，不是二维pixel base。统一给所有点减1会使合法OpenCV坐标错位。反过来，整体给所有视角加/减同一像素偏移会在view−center中抵消，**normD锚点本身检不出0/1像素基错误**，必须另有K/姿态/源图像约定证据。

Ubuntu数值副本没有保存`fieldoffset`和a/b/c，本次只检查其实际保留字段，不从重算结果臆造生产field中心gauge或coef。未重新远端拉取。

## 4. 后续接口修复的具体建议

当前科学结果一致不代表旧池化接口可以继续用于新家族。建议下一次由统一接口改成：

1. 载入源文件→MAT行范围的显式manifest，核对源路径和该块中心角点；边界未知即报告unknown/需重检测，不回退全局池。
2. 每个参考key先从sourceFile绑定唯一文件，再仅在对应块内Hungarian匹配，保留原`ref_idx`与角点级覆盖损失。
3. 显式输入pixel base、棋盘顺序、uv_order和页索引，不能从`.mat`扩展名或`uv_index_base`推导二维像素基。
4. 对四条已审计主链用本次逐点manifest回归；缺帧必须仍缺失，增加“禁止向其他源文件借行”的约束。

这是可应用的接口补丁建议；本轮遵守独占范围，**没有修改正在共享使用的`corner_correction_family.py`**。实际生产导出未来宜保存逐帧row_start/row_count、source_file以及二维pixel base，从源头消除可变连接数组的身份歧义。

## 5. 交付和复跑

产物目录`tmp/calibration/20261009_historical_field_asset_identity/`：

- `main_chain_identity_per_frame.csv`、`main_chain_identity_per_point.csv`：106个评价帧/9328角点的严格与旧配对行ID。
- 四个`*_strict_source_boundaries.json`：118个源块、独立源图像检测算法/偏差、明确文件身份。
- `asset_manifest.json`、`asset_coordinate_summary.csv`：58个候选的实际状态、24个真实资产的坐标/单位/中心gauge。
- `ubuntu_numeric_copy_checks.json`：5个副本的source、418帧坐标绑定候选与staging等值锚点。
- `synthetic_unit_anchor.json`：已知像素/角向步合成位移检查。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/e33_historical_field_asset_identity/historical_field_asset_identity.py
```

未解边界：两条混板MAT尾段仍缺逐帧边界；其余资产的normD/坐标自洽检查不等于全部源帧身份已恢复；实际角点物理身份仍需与对应棋盘/源图像约定一起解释。当前结论是**四主链的科学输入被直接确认，跨实现坐标和全局池化接口的风险被明确限定**，不升级为所有历史field包均正确。
