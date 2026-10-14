# E39：已有RAW上的平场、MLA格与几何链联合验证

日期：2026-10-10。范围：只用已有D/E/H数据，未采集、未运行模型或设备，未覆盖原始/生产资产。接续[E38普通图像与角点联合](20261009_natural_texture_e38.md)，本轮从真实RAW重新提取，而不是只改已保存子视角的亮度。完整派生产物：E39目录（`tmp/calibration/20261010_flatfield_lattice_e39/`）。

**平场的亮度一致性收益在五套独立White源上成立，场景跟踪覆盖的收益也很大；这两项不能直接替代几何精度。MLA局部中心跨曝光高度重复，但估计器带有窗口/像素相位印记，且前端变化会改变中心视角及对应K/T。合适的工程路线是把White响应、采样几何、K/T、空间field和有效角域联动验证。**

这些结论支持认真做前端与空间标定，不把0319/0524的具体设备/观察器问题升级为一般空间标定反例，也不依据单个光度、像素或深度指标选生产包。

## 实际覆盖与共同协议

| 层 | 实际输入与执行 | 分母和边界 |
|---|---|---|
| 来源闭合 | 14组、468个真实RAW，全部BMP头完整；1031/1109迁移到H盘的120个中心页逐像素重放差0 | 1031每文件夹9张是扫描原始帧，本实验按原noscan规则取最早mtime的具体路径，不合并9张；112/120存在mtime并列，已保存实际选中路径 |
| White留出 | 1222/0319/0524/0526/0526_2五唯一源，145候选、143可读曝光图，两折交错曝光留出 | 1222的50/60为坏TIFF；部分极暗/饱和测试曝光无共同支持。1031复用1222 White，0604复用0526_2，不重复算独立White |
| MLA几何代理 | 每源固定31×41=1271个格点，circle11/paraboloid7跨曝光、窗口起点反事实、cell＋曝光交叉留出、完美spot合成 | 原生RAW像素坐标；代理重复性不是物理镜片中心真值 |
| 主RAW实验 | 五批142绑定棋盘＋247 real/mixed=389个RAW，每个12前端、17十字视角 | 1031 24＋66、1222 43＋107、0524 27＋32、0526 16＋12、0526_2 32＋30；其余79棋盘没有本轮固定角点身份，不填成已完成几何对照 |
| 独立附件 | 全142棋盘＋每组按文件序等距选12 real，共214输入、5候选 | 1031两组共24 real，其余每批12，共72；不是247场景全量的等价重跑 |
| 前端对应K/T | 各前端整帧五折，142棋盘标K、130帧有独立SL用于T/Z；400个模型、2080点包复核 | 原生SL身份按源文件闭合，缺12帧不以旧投影图冒充独立SL；本轮未重标0319 K/T |

来源名册及重放：[sources](../evidence/20261010_flatfield_lattice_e39/sources/README.md)。主实验保持E38同一物理特征/角点及Z身份；radiometric候选共享同lattice的中心点，改lattice时仅用图像LK运输场景中心点，不用SL目标位置初始化。checker为相同角点ID的5×5 cornerSubPix，不是重新检测整板；外侧视角由已观测±2视角的位移外推初始化，随后同规则细化。场景用图像前后向LK≤0.35px，失败和逆解失败保留，不按Z误差删点。

主checker使用**未截断float图像**；scene LK使用实际编码/截断uint8；附件checker使用编码uint8。这三种观察器与原生产MATLAB检测另行区分。每个前端的A/C及3×4完整二维field均只在训练棋盘拟合，所有前端使用相同训练角点交集。主表SL参考K/T冻结；前端K/T重标作为另一实验，不能混排。半径1/2/3/4评价复用同一17-view训练参数，不是各半径重新拟合。

## 一、平场：均值响应更一致，增益和支持范围须同时看

White响应模型为`I=a*t+b`，只用训练曝光拟合逐RAW像素a/b和归一尺度S。采样位置固定saved ideal；测试四个双线性邻居均须未饱和且训练可拟合。表中每个非空测试曝光等权，误差为视角与同MLA中心亮度差除以训练定义的`S*t`；不是独立绝对光度参考。

| White源 | 有共同支持测试曝光 / 可读曝光 | 不补偿% | 现役floor0.8% | 全逆响应% | 减截距＋全逆% |
|---|---:|---:|---:|---:|---:|
| 1222 | 16/25 | 5.374 | 0.794 | 0.707 | 0.493 |
| 0319 | 10/19 | 4.336 | 0.532 | 0.414 | 0.346 |
| 0524 | 41/49 | 2.589 | 0.430 | 0.421 | 0.367 |
| 0526 | 23/26 | 2.873 | 1.316 | 0.628 | 0.588 |
| 0526_2 | 17/24 | 4.636 | 1.329 | 0.548 | 0.586 |

这是circle3.5的37视角。五源均支持平场改善留出亮度一致性；0526_2说明减截距不一定更好。截距未经独立暗场认证，还可能混入照明、杂散光、已有聚合图、曝光标签与仿射模型偏离，不能直接叫sensor dark。曝光轴继承文件名，不是独立测量快门。

最外32视角全逆响应的增益P95为2.52–9.29、增益²P95为6.37–86.34。这是确定性放大系数；现有均值White没有时间重复原帧，**本轮没有测到实际时间噪声或证明SNR改善**。完整逆响应在这些边缘也改善均值一致性，但不能恢复没有被采集到的信息。现役仅补偿circle37，外部44视角增益=1，不能把“边缘相对已增益中心更暗”称为边缘原始信号被破坏。

固定相同未截断`S/a`公式的采样前/后留出差平均0.009–0.050 DN，随局部White梯度变化；已知仿射合成与整数采样交换性锚点分别约1.8e−15和0。这个结果不能独立换算为深度收益。[White完整表与逐fold支持](../evidence/20261010_flatfield_lattice_e39/white/white_report.md)。

## 二、真实场景：显著的工程收益首先体现在覆盖

主RAW候选：ideal/local/White-only smooth三种lattice各配none/current/full，另ideal floor08_all、bias_current、cap2_all，共12种。归一尺度均取该lattice完整81页的P99.95，不在17选视角内另定尺度。`current`在这17十字页里只补偿内13页，外±4不补；`full`对全部17页用完整逆响应；`floor08_all`把相对中心的0.8下限扩至全部17；`cap2_all`是绝对增益≤2，**不等于**White轨的相对中心floor0.5。

以下固定radius≤3、field态，MAE是同帧同点共同支持上的SL相对深度差，帧等权；“有效点”是该候选自身观测有效数，不能和共同点误差混成一个分数。

| 批次 | real计分/原名册 | 自身有效点：none→current→full | 共同点数 | MAE mm：none→current→full |
|---|---:|---:|---:|---:|
| 1031 | 65/66 | 24,954→46,928→47,486 | 23,549 | 17.97→17.42→17.42 |
| 1222 | 100/107 | 18,647→52,432→52,853 | 16,524 | 67.50→67.78→67.79 |
| 0524 | 32/32 | 4,385→8,135→8,156 | 4,162 | 82.20→78.84→78.83 |
| 0526 | 12/12 | 2,350→2,746→2,747 | 2,283 | 115.28→111.49→112.04 |
| 0526_2 | 30/30 | 6,299→21,075→27,759 | 5,960 | 22.61→20.66→20.64 |

平场覆盖收益在五批都成立，而共同点MAE没有普遍、等比例下降；1222就不是深度改善。这没有推翻平场，而是说明亮度可比性、可用支持与对应点几何是不同指标。0526部分正逆失败继续记录；巨大有限深度没有裁掉。这套17视角重细化/重拟合与E38原9视角MAT观察器不同，绝对MAE不作前后单因素比较。

扩大到radius4时，current自身有效点在1031/1222/0524/0526/0526_2为1,465/1,357/758/830/577；full为28,994/34,198/6,321/2,442/23,100。这反映了**补偿作用域应与使用角域配套**：不能在扩大角域时把已补偿中心与未补偿外侧当成同光度状态。但该对照同时改变scope和floor，不证明无限制增益最优；floor08_all、cap2_all的覆盖/截断和误差也完整保留。

不同radius的默认主表会改变共同mask，不能用它直接证明“基线越宽越好”。独立[同点角域实验](../evidence/20261010_flatfield_lattice_e39/angular_common/findings.md)固定点身份及训练参数，分别报告所有12候选共同域和每候选自身跨半径共同域、观测域与正逆域。严格全候选×两状态×四半径交集仅保留real 3,409/162,686点（2.10%），棋盘12,410/12,496（99.31%）；由此得到的radius结论仅适用于这些点。严格域的ideal_current+field中棋盘五批r1→r4 MAE均下降，但真实场景仅0526同向，其余反升，横向/MAD也不能省略。宽角信息与像差/曝光/定位/估计的代价要一起验，不只追求更宽基线。

为避免none失败压缩full的证据，又在每个候选内部固定它自己的跨半径共同点；这些不同候选mask不能互相排名。`ideal_full+field`的r4−r2场景MAE依次为+5.31/+12.27/+21.77/−56.99/+8.65 mm（1031/1222/0524/0526/0526_2），名义帧级p均<0.001。full的场景共同点为28,994/34,198/6,321/2,440/23,100；逐角步视差MAD在237/237可评分场景帧中均增大，已按angular-step归一，不是像素位移随基线变长的自然放大。0526深度改善却MAD恶化，进一步说明离散度、参考Z与覆盖不能互相替代；原因仍可能包含定位、离轴成像、拟合参数化及参考，未单独定因。

![E39主要对照](../evidence/20261010_flatfield_lattice_e39/synthesis/flatfield_lattice_summary.png)

## 三、MLA lattice：重复性、几何正确性和前端参数一致性

固定窗口circle中心跨曝光两折差中位仅0.0014–0.0045 RAW px，局部结构r>0.9993；低/高响应分组差中位0.0027–0.0077 px。但是同White、同lenslet只移动拟合窗口起点±1 RAW px，circle中心移动中位0.64–0.78 px；paraboloid为0.086–0.272 px。完美对称spot也有像素相位关联，因此存在估计器/窗口印记的直接机制证据。

在独立cell＋曝光留出中，affine模型到代理中心的MAE约0.218–0.251 px，加入`round(ideal)−ideal`像素相位后降到0.036–0.065 px。原保存production local使用NCC粗定位，与本次固定ideal窗口代理不同；其相位关联较弱但非零。**这些数据不证明所有local都是错误，也不证明所有局部偏移都是实际MLA不规则。** 自由local很好地复现稳定代理，却需要独立成像/几何检验。[完整重复性、合成、窗口与候选结果](../evidence/20261010_flatfield_lattice_e39/lattice/lattice_findings.md)。

主表以下均使用current平场、radius≤3、field态，冻结SL参考K/T，候选使用同训练/测试角点mask：

| 批次 | checker MAE mm：ideal→local→smooth | real MAE mm：ideal→local→smooth |
|---|---:|---:|
| 1031 | 9.57→11.43→9.60 | 17.42→17.23→17.41 |
| 1222 | 7.00→9.53→6.98 | 67.78→68.89→67.75 |
| 0524 | 19.50→19.58→19.46 | 78.84→78.34→78.85 |
| 0526 | 70.26→60.70→70.35 | 111.49→94.03→111.56 |
| 0526_2 | 8.36→8.50→8.35 | 20.66→20.30→20.65 |

自由local在0526确有显著量级的收益，不能简单抹掉；同时不能从“局部中心更贴White”推出所有批次的棋盘/场景更好。smooth为White-only affine＋3×4平滑残差，不是独立确认的光学真值，也不是只改变非线性一项。

进一步每前端训练折内重新标radial2 K、像素目标SL→LF T，得到的是另一层参考链结果：

| 批次 | PnP–SL留出Z MAE mm：ideal→local→smooth |
|---|---:|
| 1031 | 13.440→12.783→13.881 |
| 1222 | 7.523→6.042→7.137 |
| 0524 | 2.375→2.351→2.156 |
| 0526 | 2.663→2.437→2.657 |
| 0526_2 | 2.248→1.939→2.264 |

local的Z差异五批均降低，但**PnP重投影五批均增大**。例如1222 PnP RMS 0.239→0.522 px、SL RMS 0.532→0.766 px、fx折均4071.0→4118.6 px；0526_2 PnP约0.089→0.219 px。改采样会改变中心图和内参定义，重标后的Z改善与像素退化是实测取舍，不能认证local物理中心更准。此表是参考链，不是上一表视差深度，也不把冻结旧K/T的诊断与训练折内结果公平混排。[K/T完整协议、失败与全指标](../evidence/20261010_flatfield_lattice_e39/sources/intrinsic_refit/README.md)。

## 四、附件：相位移除与RAW先校正候选

附件的5候选为ideal none/current/full/raw_first及phase_current。phase只根据White及原saved local拟合，扣除与空间affine正交的像素相位项，保留affine，不看场景误差选系数。每批最多12 real（1031两组24），checker全部参与相同五折，编码域观察器单独报告。

phase_current在棋盘对ideal_current并无统一改善：1031 9.56→11.27、1222 7.05→8.97、0524 19.50→19.86、0526 70.23→63.87、0526_2 8.36→9.14 mm。因而发现估计器相位关联，不等于当前统计扣除法已得到正确光学中心；也不能把本附件与主表不同场景分母混排成全量收益。

`full=R(I)/max(clip(R(a)/(S+eps),0,1),eps)`；`raw_first=R(I*S/max(a,eps))`。二者共享S，但上尾截断/零值保护所在域不同，**不是严格只改操作顺序**；White轨的未截断pre/post才是相同公式交换性对照。RAW先校正候选在0526改善较大、其余不普遍，完整逐帧/半径表保留，不能由此替换生产顺序。其实际均匀单位RAW输入有效增益为`R(S/a)`，已独立补算并修正附件元数据；这不是任意纹理上的输出/输入比。[候选公式审查](../evidence/20261010_flatfield_lattice_e39/white/root_protocol_audit.md)。

## 当前可采用的认识与后续离线问题

1. **平场值得做；验收同时看响应、支持和几何。** 现有数据充分支持它改善亮度一致性与可跟踪覆盖，不能仅用White更白选增益，也不能因共同点Z改善有限说它无用。
2. **声明有效角域并配套补偿。** circle37是现役定义，扩大角域需要重新评价补偿scope、增益上限、饱和和定位；全逆、相对floor与绝对cap是不同候选。
3. **White可同时服务响应估计与采样定位，但两类证据不能相互认证。** White自除在五源×9个故意采样偏移下均精确为1，是恒等式，不验证lattice。局部中心须同时通过相位/窗口检查和独立场景几何，改变中心视角定义还要重标/验证K/T。
4. **保持前端与field联动，结论不依赖单个漂亮指标。** 本轮重跑了各前端曲线与二维场、对应K/T；像素/参考Z/场景深度会发生真实取舍。空间标定的一般关键作用由E12/E13/E25/E37/E38支持，本轮不把具体前端候选的失败冒充一般反例。

仍可不补拍继续推进：同一已声明角域的增益加权几何/光度联合求解；把独立RAW响应模型（含可靠bias或不减bias）与field放入整段距离/FOV留出；原生产MATLAB检测与本次float/编码观察器的误差分解。先看本报告已完成结果，再决定优先项，不以现场补拍或E17为阻塞。

## 修复、验证与复跑

根脚本早期主表保存顺序与候选标签不一致（前三列正确、其后错位），已按实际生成顺序原子重排全部389派生包并标`variant_order_version=2`；受影响主表和K/T全部重算。旧结果分别保留在各批`superseded_variant_order_v1`和K/T的`invalid_variant_order_v1`，全部作废，不混入当前表。独立Decoder对0524一帧12候选×17页×88角点重放，坐标、有效mask、图像统计max diff均0。

389主输入及214附件的现役9页RAW重放max diff=0；SL/物理角点身份与同lattice各平场候选中心身份检查无差；K/T 400个模型训练测试源交集0，2080点包重算Z/计数差0。IRLS加速求解器保留相同soft-L1目标、训练mask与gauge，五批真实样本与原LSMR作数值回归；非bit-identical差异另存，不当作新算法收益。

完整验证入口：[validation.json](../evidence/20261010_flatfield_lattice_e39/synthesis/validation.json)、[solver回归](../evidence/20261010_flatfield_lattice_e39/synthesis/solver_all_families_anchor.json)、[全结果CSV](../evidence/20261010_flatfield_lattice_e39/synthesis/scene_results.csv)。图已目检，正式数值以这些派生产物及各轨summary为准。名义帧级配对p未经多重校正，仅辅助探索，不能用角点数冒充独立实验数。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/historical_white_holdout_e39.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/historical_lattice_stability_e39.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/flatfield_source_inventory_e39.py --phase inventory
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/flatfield_source_inventory_e39.py --phase replay
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/flatfield_source_inventory_e39.py --phase identity1031
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/flatfield_source_inventory_e39.py --phase version0524
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/flatfield_source_inventory_e39.py --phase finalize
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/common/flatfield_scene_e39.py --phase extract
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/common/flatfield_scene_e39.py --phase evaluate
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/common/flatfield_scene_e39.py --phase extract --annex
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/common/flatfield_scene_e39.py --phase evaluate --annex
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/common/flatfield_intrinsic_refit_e39.py
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/flatfield_angular_common_e39.py --all-studies
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/e39_flatfield_lattice/flatfield_synthesis_e39.py
```

均用soap环境；base SciPy已有LAPACK崩溃，未再使用。离线范围限本轮兼容RAW/White，不将9×9结果外推到13×13、其他焦点或未绑定早期相机。坏点mask固定同一local域以隔离候选，不是每lattice重新标传感器坏点；场景测试特征是E38预先选定支持，未重新发现新角点。没有新模型推理、真实时间噪声或独立绝对长度验收，生产包保持原样。
