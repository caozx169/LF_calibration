# E35｜Ubuntu剩余命名会话：中心K/D、原始几何视差与覆盖收口

2026-10-09。仅只读SSH核查coverage_matrix已经登记的21个命名session；没有遍历617个无关session，没有采集、运动、推理、写远端或替换生产参数。5个E28会话只刷新raw文件数；其余16个会话核查162个结果文件，取得小型本地副本，在soap环境用CPU重算。

脚本：[deploy_remaining_sessions.py](../../../scripts/calibration_validation/e35_deploy_remaining_sessions/deploy_remaining_sessions.py)。产物：`tmp/calibration/20261009_deploy_remaining_sessions/`。权威范围入口：[21会话状态表](../evidence/20261009_deploy_remaining_sessions/session_status.csv)、[summary.json](../evidence/20261009_deploy_remaining_sessions/summary.json)、[field源子集逐路径映射](../evidence/20261009_deploy_remaining_sessions/field_source_subset.csv)。

## 主要结论与支持范围

1. **补上5个会话、79帧的整图分折K/D验证。** 0620、0701、0812晚、0824 replay各有明确保存角点；0824 corrected从12张已有center PNG按生产检测器快照重新检测，12/12成功。结果限这些已保留/可绑定的名册；无SL或独立长度真值。
2. **空间校正在新增历史几何分支上有收益，不能把支线当新增场景数。** 0620的37视角与9视角、0824 replay以及corrected几种处理共6个协议，但只对应44条源路径/名册记录。44个原始PNG的SHA256各不相同，排除本名册内字节精确副本；仍不构成44个独立场景、光学状态或参考。
3. **低像素残差与弱内参约束可以同时出现。** 0824 corrected板法线跨度仅0.166°；测试pose条件RMS约0.08px，radial2+切向模型的fx折间CV却达8.81%、cx折间标准差247px。增加位移帧数不能替代足够的姿态变化。
4. **target metadata错误能产生“检测全失败”的假象。** 0625虽然写11×8棋盘，24张已有center图按该协议全部检测失败；代表图实际显示圆点阵和孔板。该批不是“LF数据不存在”或“相机坏了”，而是目标维度/角点ID尚未绑定。
5. **只有旧summary的会话仍有可保留的证据，但不是新留出验证。** 0825 XY/XYZ按共同可接受帧重聚合既有格距表；两方向都改善，垂直方向仍有更大残差。未恢复全角点/多视角D时不将它们混入新K/D或field拟合。

## 21个命名会话逐项状态

raw列为当前PNG图像数，不把JSON位姿记录当图像。K/D列是本轮新数值验证帧数；“E28”表示已有验证，不重复累计。完整字段、真实source路径和原因见机器表。

| session_id | 当前raw图像 | K/D | 本轮处理 / 具体边界 |
|---|---:|---:|---|
| 20260620_handeye_v1 | 21 | 21 | circle37 MAT与raw cross9 CSV分别做field；迁移原文件名显式映射 |
| 20260625_handeye_v2 | 24 | 0 | 有24张center PNG；名义棋盘0/24；圆点目标维度/ID未绑定 |
| calib_checker_20260701_153457 | 31 | 24 | 保存中心检测24帧；没有可直接绑定的多视角D |
| calib_checker_20260709_234312 | 100 | E28 | E28有效名册95帧；本轮仅刷新当前来源状态 |
| camera_lf_calib_20260703_141650 | 155 | E28 | E28有效名册143帧 |
| camera_lf_calib_20260704_1520 | 100 | E28 | E28有效名册95帧 |
| camera_lf_calib_20260704_2030 | 30 | — | White/MLA会话，E26已重算；不需要棋盘深度身份 |
| camera_lf_calib_20260715_225107 | 0 | — | 空初始化，仅session metadata |
| camera_lf_calib_20260715_230357 | 0 | — | 空初始化，仅session metadata |
| checker_105mm_20260916_190312 | 0 | — | 空初始化 |
| checker_105mm_20260916_192028 | 0 | — | 空初始化 |
| checker_105mm_20260916_192035 | 21 | E28 | E28 field有效名册17帧 |
| daheng_holegrid_fix_20260824_205015 | 0 | — | 已有刚体外参修正结果；不是LF–SL外参或新的光学K |
| flexiv_handeye_20260811_173648 | 81 | E28 | E28 refocus field有效名册68帧 |
| flexiv_handeye_recalib_20260812_205600 | 11 | 11 | 历史事件仍是provided-K手眼更新；本轮另做离线K可约束性验证，不改事件身份 |
| flexiv_handeye_replay_20260824_210626 | 11 | 11 | raw cross9 CSV做field；全帧身份可绑定 |
| flexiv_handeye_sweep_src_20260824 | 0 | — | 41个raw JSON位姿/计划记录，没有图像；不是空的光学标定数据 |
| flexiv_lf_checkerboard_corrected_20260824 | 12 | 12 | 全部center重检测；raw、旧0812 imagefield支线及冻结存量K诊断分报 |
| flexiv_xy_checkerboard_fov_yaw_20260825 | 14 | — | 14帧旧格距表，仅2张带角点绘制的center预览；全角点坐标/多视角D未保存于这些结果 |
| flexiv_xyz_checkerboard_scan_20260825_163029 | 62 | — | 60条计划评价表、共同接受53帧；没有保留clean center/全角点/多视角D |
| lf_v6_corner_cross5x5_20260709 | 0 | — | 已有0703/0704/0620的模型评价容器，不能算新的原始采集或焦点家族 |

“本轮未执行K/D”不等于没有raw或永久不可做。0825若继续离线提取，应先恢复其确切预处理/中心定义及角点ID；0625应先解决圆点目标身份。本文不通过现在的canonical资产强造历史对应。

## 中心内参与评价协议

中心坐标绑定到OpenCV pixel0，而非MATLAB pixel1；这里的中心是已命名的虚拟视角，不额外认定它就是主镜头光轴。只读保存的`src/lfdisp/calibration/checkerboard.py`返回OpenCV角点；手眼solver使用row顺序的单位棋盘网格，未加1。源码快照来自本轮当前checkout，不冒充不可变的历史版本；0824重检测属于该命名观察器，内容身份另由保存平面指纹核对。0620迁移名册通过`session.json.frames[].original.image`绑定到新raw文件，不按姿态相近或全池抢行。

每会话五折整图留出；两种模型分别为radial2（k1/k2，切向固定0，k3固定0）与radial2+切向。K/D只使用训练图，测试图在该K下拟合自己的pose，再计算该图角点RMS。因此是**测试pose条件重投影**，不是姿态预测或深度真值评价。帧数/印刷尺寸为记录口径；板尺没有由本轮独立验证。

| 会话 / 帧数 | radial2 RMS中位 px | 加切向后 RMS中位 px | fx折间CV：radial2 / 加切向 | 加切向后cx折间std px |
|---|---:|---:|---:|---:|
| 0620 / 21 | 0.0849 | 0.0785 | 0.083% / 0.096% | 0.77 |
| 0701 / 24 | 0.0713 | 0.0711 | 0.066% / 0.072% | 0.66 |
| 0812晚 / 11 | 0.0867 | 0.0859 | 0.136% / 0.144% | 1.69 |
| 0824 replay / 11 | 0.0921 | 0.0910 | 0.135% / 0.147% | 2.02 |
| 0824 corrected / 12 | 0.0848 | 0.0828 | **0.798% / 8.807%** | **247.00** |

corrected的fx折中位分别2745/3051px，与重投影都很小并存；两模型也给出明显不同的主点。不能据此宣布实体相机焦距发生变化，或宣布某个主点偏心必然错误。保存replay K下，这12帧板法线最大夹角只有0.166°，而其余四组为49–60°：这是当前采样几何对K约束不足的具体反例。法线范围仅为存量K下的输入几何诊断，不是独立姿态真值。

![中心留出与可约束性](../evidence/20261009_deploy_remaining_sessions/center_identifiability.png)

## 几何视差：新增协议分报

沿用E28的`D=a/Z+c`、4×3逐视角静态场与两轮训练折拟合。主协议每折重标中心K/D，再给训练/测试图计算PnP，A/C与field仅训练折拟合。**不使用MAT的`depths_valid`或CSV的旧`depth_mm`作新拟合/评价参考；不使用旧`kept/residual`筛点。** 保存深度仅作角点ID/顺序的来源指纹核验。

0620原始MAT以明确`valid_files_path`分21×88角点，37视角normD重算差0。其最后一帧存在已经记录的rot180分支；在该帧内按像素匹配重排88角点，最大配对差0.0058px，未跨帧配对。0620 raw cross9通过迁移旧检测JSON绑定相同角点。其余CSV通过`raw_image/corner_index/view_index`和相同OpenCV中心检测口径绑定；`dx/dy→D`最大差4.44e−16。保存平面指纹核验最大0.0375mm，远小于错误180°顺序的差异；该指纹值不是新评分结果。

| 协议 | 帧 / 视角 | 校正前→本折输出域校正后 MAE mm | 胜帧 | 名义帧级p | 共同角点 / 参考角点 |
|---|---|---:|---:|---:|---:|
| 0620 circle37 raw | 21 / 37 | 14.080→6.659 | 21/21 | 9.54e−7 | 1848/1848 |
| 0620 cross9 raw | 21 / 9 | 12.715→6.164 | 21/21 | 9.54e−7 | 1848/1848 |
| 0824 replay cross9 raw | 11 / 9 | 8.786→4.178 | 11/11 | 9.77e−4 | 968/968 |
| 0824 corrected cross9 raw | 12 / 9 | 11.630→4.837 | 12/12 | 4.88e−4 | 1056/1056 |
| 同12帧、已有0812 imagefield输入 | 12 / 9 | 2.692→2.007 | 12/12 | 4.88e−4 | 1056/1056 |
| 同12帧raw、**冻结存量replay K诊断** | 12 / 9 | 7.685→3.185 | 12/12 | 4.88e−4 | 1056/1056 |

六行的比较是各行内部的处理差。circle37与cross9角域、历史角点观察器不同，不据表排名“37视角更差”；corrected的弱内参约束使其自拟PnP绝对mm值尤其不能当作物理精度。冻结replay K一行明确为**存量K诊断**，不称独立参考或无泄漏K认证，也没有重新把该K当生产真值。收益在这项诊断仍存在，支持“空间校正收益不只出现在自由K的该次拟合中”；仍没有定位光学机制。

所有行自身有限预测数均等于共同角点数，无逆解删点制造收益；37视角每角点36个非中心D全有限，cross9每角点8个全有限。原E28的五会话迁移表未扩写，避免混入不同角域/来源的协议。

六行共89次协议帧出现，只对应0620 21条、replay 11条、corrected 12条，共44条source paths/roster记录；[raw_source_identity.csv](../evidence/20261009_deploy_remaining_sessions/raw_source_identity.csv)逐条给出SHA256，44个hash不同。metadata的保存时刻与相机帧记录也支持replay/corrected是不同capture记录。这个核验仅排除字节副本，不能把相同靶标/光学状态的重复拍摄算独立计量实验。

![新增field协议](../evidence/20261009_deploy_remaining_sessions/field_protocols.png)

## 0625的目标类型与0825旧格距表

0625现存24张1024×768中心图，原检测JSON的samples为空。本轮采用保存的生产检测器配方按metadata的11×8棋盘重新检测，0/24；首/中/末代表图显示圆点阵，维度与ID未绑定，前景纸张还存在裁切/反光。对首张若干常见圆点阵维度的快速探测也未绑定完整格点；不是完整圆点模型搜索，因此不据此断言该批永远不能标K。当前可以确认的是“名义棋盘协议不匹配”，而不是“光场前端或内参失败”。

![0625已有中心图](../evidence/20261009_deploy_remaining_sessions/0625_target_contact.png)

0825的完整raw仍在，但已有结果仅保存标量格距/覆盖，未保存可直接重标K的全角点或raw多视角D。因此只重聚合共同可接受帧；没有运行旧模型或重新提取深度。下表量为**每帧格距中位数相对记录15mm的绝对差，再按帧取均值**，不是全部相邻边逐条MAE，更不是结构光真值误差。

| 既有表 | 共同接受帧 / 表中候选 | 横向无field→有field mm | 纵向无field→有field mm |
|---|---:|---:|---:|
| XY/yaw | 14/14 | 0.351→0.166 | 1.595→0.569 |
| XYZ | 53/60（原始capture62） | 0.319→0.104 | 1.471→0.419 |

保留横/纵两个方向可以看出剩余各向差异；合并格距中位数会遮蔽它。这里只确认存量表的统计现象，旧模型/完整预处理版本和真实板尺仍限制物理解读。

## 可复用认识与剩余缺口

- **session名字、调焦事件与可执行观测是不同对象。** 手眼更新也能提供有用的中心图；White不需要SL；derived模型评价容器可以有丰富结果但没有新的采集。
- **先看目标身份和姿态覆盖，再看K的像素残差。** 0625是目标类型反例，0824 corrected是低残差却弱约束K的反例。后者不能以“多拍几张平移”替代姿态多样性。
- **中心、角域、D符号和文件帧界必须先绑定。** 本轮圈37/十字9与prior imagefield分别保留；0620式旧迁移文件名不能用当前stem猜对应。
- **参考受限时仍可验证处理收益，但不能同时宣布绝对精度。** 本轮field对本折PnP的改善与内参/板尺物理准确性是两项不同结论。

仍需纯离线恢复的具体缺项：0625圆点阵的维度/ID；0825全角点/多视角D及确切中心提取版本；不同日期光学文件的不可变版本。没有要求新采集，这些缺项不阻塞其他已可执行家族。当前所有新包均为研究候选，不替换生产。

## 复跑与验证

已有本地副本时，以下四步完全离线：

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 -B scripts/calibration_validation/e35_deploy_remaining_sessions/deploy_remaining_sessions.py centers
C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 -B scripts/calibration_validation/e35_deploy_remaining_sessions/deploy_remaining_sessions.py fields
C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 -B scripts/calibration_validation/e35_deploy_remaining_sessions/deploy_remaining_sessions.py overview
C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 -B scripts/calibration_validation/e35_deploy_remaining_sessions/deploy_remaining_sessions.py validate
```

只读刷新入口分别为`discover`、`fetch`、`fetch-followup`、`fetch-source`、`identity`。`detect`使用已取回的center PNG重检测，结果缓存只写本轮tmp。源文件副本以SHA256核验；E28旧报告/模型/共享索引未修改。

验证包含21会话覆盖与远端路径范围、全部本地副本hash、50个K/D模型整图train/test分离、30个field折模型分离及完整预测覆盖、normD/CSV符号与角点身份、44路径/89协议帧分母、冻结K诊断标记和报告链接。明细见[validation.json](../evidence/20261009_deploy_remaining_sessions/validation.json)。
