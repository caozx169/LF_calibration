# 角点观察器2×2半表(Package D阶段一):prefield/postfield × PnP/SL

2026-09-30。执行[next_experiments.md](../next_experiments.md) R7的角点半表,输入条件见[2×2输入清单](20260930_2x2_input_inventory.md)。按用户决策:**模型列(V6)在A1003执行,不在本报告范围**;postfield分两种协议——**现役资产诊断**(production photometric field,全帧+SL z_proj参考拟合,泄漏标注)与**折内D空间校正**(`dspace_infold`,简化D空间块中位数field,每折每参考各自重拟;原名trainfold-field,与现役`_interp`资产不是同一协议,不合并解读)。四组合={prefield, 折内D空间校正}×{PnP, SL训练参考},另附现役资产两行诊断。只读源资产,未运行MATLAB/模型,未改任何生产文件。

## 输入与验证锚点

- 参考链:逐角点PnP/SL参考深度按`extrinsic_verified/models.json`(train_radial2,交错五折)的**折内训练K/D与T**重算,配对冻结为pixel-T的二维顺序。**复现校验:留出帧帧等权Z MAE=6.983 mm,与现役协议逐值一致**。
- 观察器:生产`field_calibration.mat`的`impts2d_valid`前3784行=43整板×88角点×37视角(circle3.5),`checkerboard/00028`(79点)被生产检测器剔除,位于fold-0测试名册——记为覆盖损失。视差=视角−中心投影到视角偏移方向,px/步;**与mat自带`norm_disparitys`逐点max|diff|=1.8e-15**。观察器↔参考角点对应用中心视角坐标匈牙利匹配,**43帧全部最大匹配距离0.000 px**(同一检测器同一中心视角)。
- 转换曲线:`D=a/z+c`,b锁0,MATLAB符号(a<0,c>0);鲁棒soft_l1(f_scale=0.3),深度门[1000,2600]mm;**每组合仅在训练帧自拟合**;留出转换`z=a/(D_mean−c)`,D_mean为≥18/36有效视角的均值。
- 现役coef(a=16516.43,c=−8.300,SL z_proj参考全帧拟合)与现役field只作诊断参照,不进任何正式组合的输入。

复跑(conda soap,约1分钟):

```powershell
& 'C:\Users\Admin\.conda\envs\soap\python.exe' scripts/calibration_validation/corner_2x2_half_table.py
```

输出:`tmp/calibration/20260930_corner_2x2_half_table/`(summary.json、per_corner.parquet、per_frame_metrics.csv、图);图随本报告目录保存。

## 原始视差(不定曲线,先看裸观测)

- 视角间重复性:逐角点跨36视角的视差std中位 **0.041 px/步**(prefield)→ 0.032(现役field后)。
- 与参考的单调性:D vs 1/z Pearson r = **−0.9983**(PnP与SL参考相同到小数点后4位)——裸视差与两参考都高度线性,差异在系数不在形态。
- 对现役coef(固定诊断线):残差中位+0.018(对PnP深度)/−0.014(对SL深度)px/步,MAD≈0.065——**现役曲线正好坐在两参考之间**,两参考的系统性分歧在裸视差层就可见。
- 现役field的实际作用:ΔD(asset−prefield)是平滑的左右梯度,块均值从+0.08(左缘)到−0.16 px/步(右缘),中央块≈0——主要校正一道横向视差斜坡。

![raw](20260930_corner_2x2_half_table/raw_disparity_vs_invz.png)
![deltaD](20260930_corner_2x2_half_table/asset_field_deltaD_blocks.png)

## A/C拟合(折均值±std;legacy符号,可与coef.mat直接比)

| 组合 | a_legacy | c_legacy | 训练样本 |
|---|---:|---:|---:|
| prefield × PnP | 16742±61 | −8.441±0.008 | 110880 |
| prefield × SL | 16676±112 | −8.374±0.034 | 110880 |
| 折内D空间校正 × PnP | 16755±57 | −8.451±0.005 | 110880 |
| 折内D空间校正 × SL | 16690±109 | −8.385±0.032 | 110880 |
| 现役资产field × PnP(诊断) | 16740±56 | −8.402±0.004 | 110880 |
| 现役资产field × SL(诊断) | 16674±107 | −8.335±0.031 | 110880 |
| (参照)现役coef | 16516.4 | −8.300 | 中心块924样本 |

折间稳定(std≤0.7%);PnP参考拟合的a系统性地比SL参考大≈66(0.4%)、c更负≈0.07——与两参考自身的深度分歧一致。现役coef与任何折内拟合的差异(≈1.4% a)来自拟合集(中心块vs全板)、参考(z_proj网格渲染vs逐角点)与稳健化口径,不据此判优劣。

## 双参考交叉评价(留出帧,逐角点池化,n=3784)

| field状态 | 训练参考 | eval PnP MAE / 斜率 | eval SL MAE / 斜率 |
|---|---|---|---|
| prefield | PnP | **12.48** / −4.5 | 14.05 / −14.7 |
| prefield | SL | 13.79 / +6.1 | **12.62** / −4.3 |
| 折内D空间校正 | PnP | **7.87** / −5.5 | 10.58 / −15.7 |
| 折内D空间校正 | SL | 9.45 / +5.1 | **7.87** / −5.3 |
| 现役资产(泄漏诊断) | PnP | 7.05 / −5.5 | 10.21 / −15.8 |
| 现役资产(泄漏诊断) | SL | 8.29 / +5.1 | 7.05 / −5.3 |

单位:MAE为mm,斜率为mm/m(有符号dz对z_ref的pooled线性趋势)。逐帧MAE中位、逐深度段/视场段MAE见summary.json与per_frame_metrics.csv。

读法:

1. **对角线恒胜**:PnP训练的组合在PnP评价上更好,SL训练的在SL评价上更好——两个参考自身带相反符号的距离趋势(eval SL斜率在PnP训练时−15mm/m级,eval PnP斜率随训练参考翻号),这正是E01−E03留下的PnP−SL参考分歧(−10.4mm/m)在观察器层的镜像。**交叉表结构本身说明:参考分歧未被任何观察器侧拟合吸收,也不能由本半表归因到K、板尺或SL任何单一环节**(C包一阶等价结论)。
2. **field是观察器侧最大单项改善**:prefield→折内D空间校正,对角MAE 12.5→7.9 mm(约−37%)。现役资产对角7.05mm与折内D空间校正7.87mm属**不同协议**(现役含全帧SL参考泄漏),两数值并列仅作对照,不据其差值推断生产GA链的增益大小或上界。
3. 偏差项:凡跨参考评价,带约±7mm的符号化整体偏移(bias),同参考评价bias≈0——两参考之间有一层常数级+斜率级分歧,常数部分会被C吸收,斜率部分不会。
4. 分段结构:跨参考评价的远深度段(g2)MAE最大(≈17mm),斜率主要由远段驱动;同参考评价分段较平。

![cross](20260930_corner_2x2_half_table/cross_eval_dz_vs_z.png)
![mae](20260930_corner_2x2_half_table/cross_table_mae.png)

## 覆盖率

- 43/44帧(00028剔除,见上);3784角点全部满足≥18/36有效视角(中位36/36),prefield与postfield覆盖率相同——field校正不丢点。
- PnP参考:全部88角点/帧可用(名义板模型);SL参考:`valid_mask`逐角点门控(取样支撑),两参考的拟合样本量均为110880(训练折池化)。

## 两种T敏感性附表

prefield × SL参考,把pixel-T换成rigid3d-T(仅换参考T,重拟A/C):eval SL MAE 12.61(vs pixel-T 12.62)、eval PnP 12.83(vs 13.79)——**T目标选择对该半表结论几乎无影响**,与E03"目标取舍改变MAE但不改斜率结构"一致;两T附表不按测试结果择优。

## 结论口径

- **实测**:全部表格、图、parquet可复跑;三个复现锚点(6.983mm、1.8e-15、0.000px)已验证。
- **推断**:角点观察器在1222上的留出转换精度对角线约7.9mm(折内D空间校正)/12.5mm(prefield);field校正是观察器侧主导改善项。C包给出的标定集组成等效尺度不确定度约±1%fx量级(留出斜率可被移动数mm/m至10mm/m级),作为解读上表差值与斜率的数量级参照列出;本表如实报告各组合的排名与差值,不设"带内不判优劣"的门槛规则。
- **不可辨识/不宣判**:K、板尺、SL-Z尺度谁贡献多少(一阶等价);现役field资产相对折内D空间校正的真实增益(含泄漏,两协议不可直接相减);00028缺失对fold-0统计的轻微影响;模型列(prefield)已由E10补齐,见[模型列实验](20261002_model_2x2_column.md)。

## 下一步

1. ~~模型列:在A1003用相同43帧、相同fold名册、相同评价mask跑V6(prefield与postfield `_interp`两版),产出后并入本表为完整2×2。~~ **已完成prefield模型列(2026-10-02,E10)**,见[模型列实验](20261002_model_2x2_column.md);postfield `_interp`两版留待checkerboard `_interp`协议建立。
2. 角点观察器可扩展项:生产MATLAB链重检测44帧(补上00028)、EPI/逐视角对照观察器(归档实现)作为观察器稳健性附列。
3. 参考分歧本身(常数+斜率)是下一优先级研究对象,与补拍候选§4.2(独立长度参考)绑定。
