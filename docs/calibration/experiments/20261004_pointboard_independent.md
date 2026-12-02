# pointboard独立场景验证(E13)

日期:2026-10-04。家族:1222(6500万9×9)。状态:**已完成**。对应[next_experiments](../next_experiments.md)三轨指令第1条:"优先验证同一光学状态的独立场景……仅用棋盘确定候选标定包,然后固定参数比较raw/输出域校正/图像域校正。这样最直接检验收益是否超出棋盘纹理与角点。"

**场景独立性**:pointboard(棋盘背面点阵板,36个样本,均有SL/mpdat `z_proj`侧车;00033无mpdat除外)从未参与E09–E12任何field或A/C拟合。候选标定包由[pointboard_independent_package.py](D:/BBNC/LF_calibration_v2/scripts/calibration_validation/e13_pointboard_independent/pointboard_independent_package.py:1)在**全部43帧棋盘**上拟合(逐帧用其own-fold参考链,与E09–E12同一链)并冻结;pointboard侧**不重拟任何参数**。

## 结论

- **field收益不依赖棋盘。** 在36个从未参与拟合的pointboard样本上，冻结的棋盘标定包零重拟：输出域校正让模型MAE 15.752/16.816→10.740/10.641 mm（30–32/36样本更好），跟踪器改善3.8–4.6 mm；视场内外两半都改善，外半更多（模型img−raw外半−7.5/−8.9 mm）。
- **图像域与输出域总体同水平**（img−out p=0.062–0.70），逐点不等价（预测深度差中位≈4 mm）。输出域零推理成本，图像域要重推理。
- **免参考检查同样改善。** 跟踪器逐视角视差MAD 0.0826→0.0565/0.0544 px（约−33%），不读z_proj，说明warp改善的是多视角几何一致性本身，不是对参考的拟合。
- **field不消除距离趋势和参考间偏差。** 模型pnp的趋势raw −13.77→img −19.19 mm/m，pnp/sl分支间约5.9 mm的偏差也保留：它们是整板级成分（E14），不是视场内的空间图案。

## 协议

- **三组**(参数全部来自冻结棋盘包):
  - `raw`:原始prefield栈;
  - `out_dspace`:输出域校正——跟踪器逐视角D减`off[bx,by,v]`(4×3×37),模型D减视角均值`off_mean[bx,by]`(E11聚合),各自冻结的校正A/C;不需重新推理;
  - `img_field_{pnp,sl}`:图像域最小位移候选field warp(生产warp语义,与E12同一实现),模型在A1003重新推理,跟踪器本地重跑;A/C在同field的棋盘输入上拟合(模型用cb43full warped npz在生产角点中心位置采样,中心页不动故生产点位仍适用;跟踪器用warped栈上重跟踪的角点)。
- **双观察器**:V6模型(version_4/last.ckpt,与E10–E12同一套资产)与中心播种相关位移跟踪器(归档probe实现,`archive/pointboard_probe`按原模块名加载;TRACK_PARAMS={template_radius:10, search_radius:20, score_threshold:0.35, peak_gap_threshold:0.015})。跟踪器标定与测试用同一观察器,其系统偏差在组间比较中抵消。
- **双分支**:pnp/sl指**棋盘参考**拟合field与A/C的来源。pointboard参考只有SL/mpdat `z_proj`单参考族(点阵板无可信绝对度量几何,无PnP分支)——分支间差异反映标定包来源差异,不是两个独立pointboard参考。
- **统计单位=独立样本(n=36)**:逐样本MAE配对Wilcoxon;逐点三量(误差差值中位数/误差差值绝对值中位数/预测深度绝对差中位数)分开命名;固定共同mask与全有效域并列;深度三分组;FOV内外半(后补脚本);免参考逐视角MAD。

## 锚点与资产核验(全过)

- 参考链sanity **6.983mm** ✓;视差实现检查 **1.78e-15** ✓(与E09–E14同值)。
- 跟踪器↔生产角点视差锚点(raw态,43棋盘帧):中位绝对差 **0.128px**——跟踪器复现生产角点视差到亚像素。
- warp锚点(本地warp,158栈):零位移恒等误差=0、中心页不变误差=0 ✓。
- warp报告中的NCC位移方向检查(229/1447,16%方向一致)**经合成基准验证后作废**:[ncc_checker_synthetic.py](D:/BBNC/LF_calibration_v2/runs/calibration/20261004_pointboard_independent/ncc_checker_synthetic.py:1)对frame 00005施加已知恒定亚像素位移(同一生产warp路径,内容按+s移动),该检查在+0.10/+0.20/+0.40px下仅报9.9%/18.4%/37.2%正向胜率(≥0.8px才到100%),即**在field实际幅度(|s|≲0.68px,多数<0.3px)下该检查器不可靠**;真实field上的16%与已知正确符号的合成位移表现一致,不构成符号错误证据。(此前"用E12 field复现16%"只是两个一致观测,不能单独证明检查器错误;合成基准才是判决性证据。)
- **field符号依据(2026-10-05亚像素检查器,替代初版"符号证据=下游指标"的口径)**:[ncc_checker_subpixel.py](D:/BBNC/LF_calibration_v2/runs/calibration/20261004_pointboard_independent/ncc_checker_subpixel.py:1)合成组 + [ncc_checker_real_only.py](D:/BBNC/LF_calibration_v2/runs/calibration/20261004_pointboard_independent/ncc_checker_real_only.py:1)真实组。方法:在精确亚像素位置cubic采样patch,三假设(H+沿预测位移/H0不动诊断/H−反方向),胜负平局判定,eps=无运动null组P99 |ncc+−ncc−|=4.8e-3,**平局单独报告、不计失败**。**合成标定**(已知位移走同一生产warp路径):s=0全平局✓;|s|=0.1px全平局(低于分辨极限);±0.2px约30%解析、解析全为真方向、零反号;|s|≥0.4px 3168/3168全为真方向。**真实E12 field**(frame 00005,fold 2):field_pnp 2875对角点×视角对中**752胜/0负**/2123平,field_sl 2881对中**759胜/0负**/2122平;不warp的null组全部平局(胜负结构来自warp本身,非采样伪影);按位移幅度分档:<0.1px全平(多数位移低于分辨极限)、0.2–0.4px约96%胜、≥0.4px 100%胜——**所有可解析角点的实际运动方向与拟合field预测方向一致,零反号**。符号证据因此保留为三层:已知位移合成基准+实际warp映射锚点(零位移恒等/中心页不变)+亚像素位置测量;下游精度改善只支持处理方案整体有效,不单独作为坐标符号证据。
- 远端模型资产漂移检查:`version_4/last.ckpt` mtime 2026-06-18(E10之前),`backup/src`无10-02后改动的.py(仅__pycache__刷新),configs仅有本实验新增eval yaml——与E10–E12同一套资产。
- 首次远端推理因yaml写`save_visualization: false`未落npz(eval_utils.py仅在`save_visualization and save_path`时建npz目录);已修正重跑,本报告全部基于重跑npz。

## 冻结标定包(全43棋盘帧)

| 分支 | field \|shift\| max | 角点校正a/c | 模型raw a/c | 模型out校正a/c |
|---|---:|---|---|---|
| pnp | 0.684px | −16747.20 / +8.443 | −16550.67 / +8.354 | −16558.13 / +8.358 |
| sl | (同量级) | −16682.02 / +8.377 | −16485.36 / +8.287 | −16493.23 / +8.293 |

校正后D空间残差下降(棋盘角点rms 0.0567→0.0452,模型0.0576→0.0336);这只说明校正有效,field符号由上文的亚像素检查器确认。图像域组模型A/C在cb43full warped npz上重拟:pnp −16561.52/+8.358(rms 0.0310),sl −16495.64/+8.292(rms 0.0291)——棋盘侧残差与输出域校正后(0.0322–0.0336)同量级,与E12严格版一致。

## 主结果(pointboard留出,整体MAE mm;n=4571点模型/4430点跟踪器)

| 组 | 模型/pnp | 模型/sl | 跟踪器/pnp | 跟踪器/sl |
|---|---:|---:|---:|---:|
| raw | 15.752 | 16.816 | 19.912 | 22.839 |
| out_dspace | **10.740** | **10.641** | 16.149 | 18.142 |
| img_field(同分支) | **10.454** | **10.681** | **15.415** | 18.434 |

固定共同mask数值与全有效域相同(模型4571点全覆盖;跟踪器4429/4430,差1点)。36/36样本均≥12有效点(模型每样本105–142点,跟踪器102–137点)。

bias:raw模型pnp +3.01/sl +9.09mm → out +0.33/+6.28 → img +0.14/+6.06。**sl分支在各组保留约+6mm系统偏差,pnp/sl分支间偏差(≈5.9mm)不被field消除**——与E14"参考分歧主要是整板级偏移"一致,属于参考链差异向标定包的传递,不是field能吸收的成分。

距离趋势:raw模型pnp **−13.77mm/m** → out −18.67 → img −19.19;sl分支 −3.63 → −8.79 → −9.31。**field校正不消除距离趋势**(棋盘上的−10.4mm/m在独立场景raw态重现为−13.8mm/m,同号同量级)——距离趋势与视场空间field不同源,指向K/尺度类成分(E14候选一致)。

深度三分组(模型pnp,近/中/远):raw 11.46/20.28/15.52 → img **5.48/12.17/13.72**;模型sl:11.93/23.54/14.97 → 6.80/17.28/7.96。近端改善最大;pnp分支远端改善有限(15.5→13.7)而sl分支远端改善近半(15.0→8.0),深度剖面形态两分支不同,机制未定位。P95:模型pnp 41.3→25.1,sl 43.5→24.3。

## 配对比较(逐样本MAE,n=36,Wilcoxon;逐点三量mm)

**差值方向统一为标签字面方向**:"A − B"在样本级与逐点级都是A减B;**负值=减号前一组更好**。胜场=减号前一组胜。(修订前逐点列曾用相反方向,见修订记录。)

| 比较 | 观察器/分支 | 帧均差 | 中位差 | 胜场/36 | p | 误差差值中位 | 误差差值绝对值中位 | 预测深度绝对差中位 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| out−raw | 模型/pnp | −5.04 | −4.68 | 30 | 1.9e−5 | −4.03 | 6.65 | 8.67 |
| out−raw | 模型/sl | −6.14 | −4.51 | 32 | 4.9e−9 | −5.43 | 6.40 | 8.64 |
| img−raw | 模型/pnp | −5.32 | −5.06 | 27 | 1.4e−3 | −4.33 | 9.03 | 12.62 |
| img−raw | 模型/sl | −6.08 | −5.38 | 30 | 1.1e−5 | −4.93 | 7.32 | 12.63 |
| **img−out** | 模型/pnp | −0.27 | −0.52 | 23 | 0.56 | −0.42 | 3.53 | 3.98 |
| **img−out** | 模型/sl | +0.07 | −0.44 | 22 | 0.70 | −0.02 | 3.36 | 4.00 |
| out−raw | 跟踪器/pnp | −3.77 | −2.22 | 26 | 3.3e−3 | −3.06 | 6.75 | 8.55 |
| out−raw | 跟踪器/sl | −4.58 | −3.32 | 29 | 1.6e−3 | −4.25 | 7.49 | 8.84 |
| img−raw | 跟踪器/pnp | −4.45 | −3.06 | 28 | 2.6e−3 | −3.46 | 7.47 | 10.61 |
| img−raw | 跟踪器/sl | −4.25 | −2.93 | 28 | 4.1e−3 | −3.51 | 8.80 | 10.52 |
| **img−out** | 跟踪器/pnp | −0.68 | −0.78 | 25 | 0.062 | −0.52 | 2.96 | 3.22 |
| **img−out** | 跟踪器/sl | +0.34 | +0.08 | 15 | 0.42 | +0.22 | 3.06 | 3.28 |
| 模型−跟踪器 | raw/pnp | −4.27 | −3.29 | 26(模型胜) | 2.3e−3 | −5.50 | 7.79 | 9.11 |
| 模型−跟踪器 | raw/sl | −6.14 | −5.34 | 31 | 1.2e−5 | −6.84 | 7.94 | 9.20 |
| 模型−跟踪器 | out/pnp | −5.55 | −5.11 | 24 | 9.9e−4 | −5.78 | 7.30 | 8.70 |
| 模型−跟踪器 | out/sl | −7.70 | −5.99 | 31 | 1.1e−7 | −7.38 | 7.73 | 8.78 |
| 模型−跟踪器 | img_pnp/pnp | −5.14 | −5.53 | 23 | 7.8e−3 | −6.68 | 10.65 | 11.43 |
| 模型−跟踪器 | img_sl/sl | −7.97 | −7.63 | 32 | 1.8e−6 | −8.79 | 9.87 | 11.56 |

读法:

1. **输出域校正收益迁移到独立场景**:raw→out在模型上改善5.0–6.1mm(胜场30–32/36,p≤2e−5),跟踪器上3.8–4.6mm(26–29/36,p≤3.3e−3)。收益不依赖棋盘纹理与角点。
2. **图像域field在独立场景达到输出域同水平**:img−out在所有观察器×分支组合上均未检出差异(p=0.062–0.70),方向五五开(15–25/36胜)。注意逐点层面两者**并不等价**(预测深度绝对差中位≈4.0mm,误差差值绝对值中位≈3.4mm)——是改善与退化抵消后总体不可区分,不是逐点相同。
3. **模型总体优于跟踪器**(各组模型胜23–32/36),跟踪器残留大bias(+10~+18mm)——观察器自身系统误差,不影响组间比较口径。

## FOV内外半(后补;半径分位279.5px,几何中心(512,384) 0-based)

| 组 | 模型/pnp 内/外 | 模型/sl 内/外 | 跟踪器/pnp 内/外 | 跟踪器/sl 内/外 |
|---|---:|---:|---:|---:|
| raw | 10.98 / 19.71 | 12.04 / 21.01 | 16.01 / 24.00 | 19.25 / 26.73 |
| out_dspace | 8.82 / 12.53 | 9.17 / 11.83 | 13.91 / 18.81 | 16.65 / 19.97 |
| img_field | 8.91 / 12.19 | 9.26 / 12.13 | 13.48 / 18.12 | 17.41 / 19.85 |

raw误差外半显著更大(模型约+9mm),与棋盘field径向形态一致;**内外两半均改善**,外半改善更大(模型img−raw:内−2.1/−2.8mm,外−7.5/−8.9mm),两半胜场24–31/36。收益跨视场存在,不是中心区局部效应。

## 免参考一致性(跟踪器逐视角归一化视差MAD中位,pointboard)

raw **0.0826px** → img_field_pnp **0.0565px** / img_field_sl **0.0544px**(收紧约33%)。该指标不读z_proj,独立表明warping改善了多视角几何一致性,不是参考拟合的表象。跟踪器在warped棋盘上的A/C拟合rms(0.1322–0.1331)也低于raw态(0.1444–0.1449),再叠D空间校正反而变差(0.1427–0.1433,过校正)——自洽。

## 结论(限当前数据/协议/参考)

1. **field校正收益超出棋盘纹理与角点**:在从未参与拟合的pointboard上,输出域与图像域校正都给出5–6mm(模型)/3.8–4.6mm(跟踪器)的MAE改善,样本级显著,跨深度分组、FOV内外半和多数样本存在。
2. **图像域校正收益可以复现到独立场景的模型输入端**:img≈out(未检出差异),两观察器、两分支一致。E12在棋盘上的结论迁移到独立场景。
3. **不能宣称逐点等价或"模型必须达到7.9mm"**:img与out逐点预测差中位≈4mm;pointboard绝对水平(≈10.5mm)高于棋盘留出(E12严格版对角5.7–7.2mm),场景/参考族/深度分布不同,只有组内对比有意义。
4. **field不吸收的成分**:距离趋势(−13.8→−19.2mm/m,未消除甚至略增)与分支间≈5.9mm偏差——与E14定位一致,指向K/尺度/参考链整板级成分。**目前优先研究整板级距离趋势的判别实验更有价值**;但"继续增加空间自由度收益已尽"未被当前实验验证——距离、视场与姿态可能耦合,空间自由度路线未被排除,只是优先级低于整板级成分定位。
5. **工程分工**:输出域校正零推理成本、即插即用,适合部署在现有模型输出后;图像域校正需要warp+重推理,棋盘模型残差略低(0.029–0.031 vs 0.032–0.034px)且对非模型观察器同样有效,适合作为离线标定/数据增强分支。两者总体精度当前不可区分。**图像域field可作为球面实验候选处理分支,保留raw对照,暂不直接替换部署标定包**(三轨指令第3条边界)。

## 边界与替代解释

- 单参考族:z_proj是SL/mpdat投影深度图,非独立绝对认证;pointboard无PnP分支。
- 最小位移二维field是候选构造,不是已识别的真实光学畸变。
- 图像域组含亚像素双三次重采样影响,本实验内不能与位移分离(E12零位移组已在棋盘上限定重采样本身不改变模型结论)。
- 跟踪器与模型在img组读同一套warped图像,两者都改善;但跟踪器绝对精度低于模型,其证据角色是"独立观察器交叉验证",不是精度基准。
- 结果限于1222光学状态、本协议与参考;不外推其他会话、自然场景或球面。
- 球面实拍数据尚不存在(E15只交付评价器+合成验证),E15真实评价待现场条件。

## 复跑

```
# 冻结标定包(本地)
C:\Users\Admin\.conda\envs\soap\python.exe scripts/calibration_validation/e13_pointboard_independent/pointboard_independent_package.py
# 本地warp 158栈(生产语义;GPU约4分钟)
C:\Users\Admin\.conda\envs\soap\python.exe runs/calibration/20261004_pointboard_independent/warp_stacks_local.py
# 上传+远端推理(A1003,GPU4,约3分钟;yaml须save_visualization: true否则npz不落盘)
bash tmp/calibration/20261004_pointboard_independent/upload_e13.sh
tr -d '\r' < tmp/calibration/20261004_pointboard_independent/run_e13_evals.sh | ssh a1003 "bash -s"
bash tmp/calibration/20261004_pointboard_independent/download_npz.sh
# 跟踪(本地)+主评价+FOV后补
C:\Users\Admin\.conda\envs\soap\python.exe scripts/calibration_validation/common/pointboard_independent_eval.py --stage track
C:\Users\Admin\.conda\envs\soap\python.exe scripts/calibration_validation/common/pointboard_independent_eval.py --stage eval
C:\Users\Admin\.conda\envs\soap\python.exe scripts/calibration_validation/e13_pointboard_independent/pointboard_fov_split.py
```

## 产物

本地 `tmp/calibration/20261004_pointboard_independent/`:`package_{pnp,sl}.json`、`e13_fields.npz`、`manifest_e13.json`、`stacks_local/`(158栈)、`tracks/`(6个跟踪缓存)、`npz_{pb36_raw,pb36_field_pnp,pb36_field_sl,cb43full_field_pnp,cb43full_field_sl}/`(194 npz)、`eval/{summary.json, per_sample.csv, fov_split.json, e13_pb_mae_by_group.png, e13_pb_sample_paired.png}`、5个eval yaml与脚本日志;2026-10-05新增`ncc_checker_subpixel.py`(合成组,日志存`ncc_checker_subpixel_synthetic_log.txt`)与`ncc_checker_real_only.py`+`ncc_checker_subpixel_real.json`(真实field组)。

远端新增:A1003 `/home/disk2/realdata/20251222_{pb36_raw, pb36_field_pnp, pb36_field_sl, cb43full_field_pnp, cb43full_field_sl}`(栈+txt+coef/iniCamPose,共11.8G);`/home/disk1/LFdisp/exps/V6Pretrain/version_4/eval_{同名5组}`(npz+面板,共1.0G;面板图可供抽查,若需清理请先确认)。磁盘:disk1余99G(98%),disk2余190G(95%)。未删除任何已有远端数据,未改生产配置。

## 修订记录

- 2026-10-04 初版。eval脚本运行前修复两处:补`GROUPS`定义;跟踪器校正D的off索引广播错误(N·37一维 vs (N,37),改为`off[b][bx,by,:]`)。NCC位移方向检查的处理见锚点节。
- 2026-10-04 复审修订:**统一差值方向**——样本级差值原本就是标签字面方向("out − raw" = out减raw),但`point_triple`/`point_triple_obs`的逐点差值用了相反方向(raw减out),导致同一行出现−5.04与+4.03并存;已将逐点三量改为标签字面方向,误差差值中位数翻号(如out−raw模型pnp +4.03→−4.03mm),并补齐模型−跟踪器行的逐点三量。MAE、误差差值绝对值中位、预测深度绝对差中位、胜场与p值不受影响。外部复算(逐样本CSV)与本文样本级数字一致。
- 2026-10-05 复审修订:**撤下"field符号证据=下游指标"口径**——精度改善只支持处理方案有效,不能独立证明坐标符号。新建亚像素胜负平局检查器(合成已知位移标定分辨极限+真实E12 field逐角点方向测量),可解析位移全部确认field方向、零反号;旧整数NCC检查器作废理由不变(合成基准判决)。检查器合成组曾把s<0的正确解析误标为loss(H+恒在真实位置,正确方向恒为diff>0),脚本已修正;日志对称性(s=±0.2/±0.4镜像)印证该解读。
