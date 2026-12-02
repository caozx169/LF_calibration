# 资格清单与冲突分层(Package A)

2026-09-30。执行[next_experiments.md](../next_experiments.md)第一批执行包的A包:从已有证据生成"可比较/有条件/排除/未知"机器可读清单。本轮只做证据整理与明确标注的反事实计算;没有启动设备、重新测量、修改原始数据或生产标定,也没有用SL数值改任何名义板尺。

## 结论

- **81项分为可比较17、有条件31、排除12、未知21。** “可比较”只表示未发现粗大冲突，不是认证参考集。
- **4个尺度冲突项的症状正是纯尺度错误的样子。** 若唯一误差是名义板尺，PnP深度按名义/真值比例缩放，Z偏差随Z线性增长且纯同号；实测与预测相差0.3%–13%，两种T目标拟合出的ΔZ平移也吻合。这支持“名义尺度错误为主导项”，但不确认实物尺寸。
- **17个多成员观测族决定留出分组。** 例如1111与legacy_tmp是同一观测的参数分支，0820/board与0901/board有33组精确副本；同族成员必须进入同一留出组。

## 交付物

- **机器可读清单:[qualification_inventory.json](../evidence/20260930_qualification_inventory/qualification_inventory.json)**(81项,含分层、原因、使用条件、升级路径、证据链接、观测族映射)
- 平铺表:[qualification_inventory.csv](../evidence/20260930_qualification_inventory/qualification_inventory.csv)
- 生成脚本:`scripts/calibration_validation/e06_qualification_inventory/build_qualification_inventory.py`;判断层以带证据引用的注释表显式写在脚本内,全部数值从证据文件机械读取

复跑:

```powershell
& 'C:\Users\Admin\.conda\envs\soap\python.exe' scripts/calibration_validation/e06_qualification_inventory/build_qualification_inventory.py
```

输入(只读):[全SL实验证据目录](../evidence/20260930_all_sl_datasets/) 的 `extrinsic_summary.json`、`board_summary.json`、`board_per_frame.csv`、`camera_observation_coverage.json`、`source_duplicates.json`、`sl_measurement_coverage.json`、`final_cache_closure.json`、`legacy_tmp_pixel_cache_equivalence.json`、`p16_charuco_summary.json`,以及各批 `extrinsics/<dataset>/input_selection.json`(机械恢复每批配对的SL set)。

## 分层定义与计数

| 分层 | 含义 | 数量 |
|---|---|---:|
| comparable 可比较 | 身份、配对、名义尺度一致性均未发现冲突,可进入受控对照;**不等于认证真值** | 17 |
| conditional 有条件 | 可使用但附明确条件(残差需先分解/仅诊断协议/副本同留出组/名义未独立确认) | 31 |
| excluded 排除 | 不进普通精度比较(尺度冲突、场景错配、非棋盘、观测异常、非独立副本),保留为诊断资产 | 12 |
| unknown 未知 | 身份/名义/映射/覆盖未建立;无独立证据前保持未知,不用SL数值回填 | 21 |

按类型:28个LF–SL配对批(含legacy_tmp参数分支)、41个SL-only组、5个unbound LF集、7个专项资产。清单逐项保留**原始名义值**与SL测得值两列,冲突项不互相覆盖。

关键边界:17个comparable批次只是"未发现上述粗大冲突",仍不是认证参考集;conditional中1031/0901/0820/1111/1013五批残差或副本问题未分解,作参考前需先完成B/C包诊断。

## 尺度冲突的反事实症状检验(明确标注为假设)

对4个尺度冲突项计算:若真实格距为候选值(标注"SL定尺假设")且唯一误差为名义尺度,则PnP深度按 `名义/候选` 比例缩放,预测的有符号Z偏差 ≈ 帧均Z×(比例−1)。这是症状一致性检验,**不能确认实物尺寸**;比例关系为(弱)透视近似,且未计SL自身误差。

| 数据集 | 原名义 mm | 候选 mm | 帧均Z mm | 预测偏差 mm | 实测Z MAE/偏差 mm | 实测/预测 | 拟合T的ΔZ mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20241025 | 15 | 20.063(SL假设) | 2110.7 | −532.6 | 531.2 / −531.2 | 0.997 | −532.6 |
| 20241126 | 40 | 20.051(SL假设) | 1945.1 | +1935.2 | 2144.4 / +2144.4 | 1.108 | +2135.5 |
| 20250414 | 10 | 10.766(SL假设) | 1173.1 | −83.5 | 86.5 / −86.5 | 1.036 | −86.8 |
| legacy_tmp | 40 | 10.016(1111名义) | 1870.9 | +5601.0 | 6323.3 / +6323.3 | 1.129 | +6299.3 |

四项实测偏差均为纯符号、随Z线性增长,幅度与纯尺度误差预测相差0.3%–13%,且两种T目标拟合出的ΔZ平移独立吻合同一量级。**结论:症状与"名义尺度错误为主导项"一致**;1126/legacy_tmp约11–13%的超出部分可能来自透视近似、Z分布加权或SL侧贡献,不构成尺量证据。实物尺寸仍需独立长度来源;在此之前三批+分支保持excluded,不进入任何毫米级精度排名。

## 观测族(留出分组与独立性约束)

由222个精确副本簇、274对"灰度相同-XYZ不同"版本对和`observation_variant_of`经并查集机械合并,共17个多成员源组族,完整列表随JSON。对后续实验有直接约束的:

- **20241111 ↔ legacy_tmp**:同观测参数分支(3个set各自成族),永不拆到训练/测试两侧,跨批独立性不重复计数。
- **20250820/board ↔ 20250901/board**(含E盘重解码,4成员):33组精确副本;0901与0820在普遍性声明中按同一观测族处理。
- **20250814 ↔ H_20250509**:board/calib/checkboard三组逐版本对应——H0509是0814同采集的解码来源,不是新批次。
- **20241013 characterboard/checkboard ↔ real**:real目录混入主组精确副本,支持real配对整体排除。
- **1031 noscan/noscan2/noscan3 的real1/real2**:同一采集跨处理分支,三个目录不是三次独立采集。
- **1222 checkboard与checkerboard2各自存在 `depth_cache` 第二缓存版本**:同一观测的两个缓存版本,B包比较SL取样时必须固定版本并分别报告共同有效点与各版本全部有效点。

规则:同族成员进入同一留出组;处理版本结果分别报告共同有效点和各版本全部有效点,不只挑最有利mask。

## 缺口与有界后续(不阻塞可用子集)

1. 1025/1126图像仅辨认`GP290 12*9`,无独立20mm印字;0414打印/名义来源未查明 → 需要独立长度来源或印刷/标定记录,当前保持excluded。
2. 0820 board2约10.411mm、P16 0924普通棋盘约20.054mm、20240925约19.997mm:SL可测但名义未建立 → 保持unknown,不定尺。
3. 10个零可测组(0813/board、0814/board+calib、H0509五组、H0923、H1031__board)检测分母保留在覆盖清单;不据此宣称无棋盘。
4. 1021户外板尺度与200mm zoom实值继续沿[1021来源核查](../20251021_sources.md)核对,保持unknown。
5. 0604焦点、0526_2→0604安装变化、0916→0924安装关系:R12参数复用专项,当前conditional/unknown。

## 结论口径

- 实测(本轮直接读数):81项分层、17个观测族、4项反事实数值,均可由复跑命令重现。
- 推断:尺度冲突症状与纯尺度误差假设一致(幅度差≤13%);H0509与0814同族由灰度/XYZ副本证据支持。
- 不可辨识:任何冲突项的实物真实尺寸;零可测组是否含棋盘;未建立名义组的物理格距。

下一步:按[next_experiments.md](../next_experiments.md)进入B包(1222起步的SL取样敏感性与板/视场残差归因)和C包(K/D稳定性);D包输入清单以本清单的comparable批次为候选池。
