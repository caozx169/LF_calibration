# 结论卡片

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

## SF-01 · supported_in_scope

**空间校正（训练折内估计的块×视角field）在6500万9×9线上稳定降低深度误差：E25的17个非冲突批中15批交错留出名义显著改善（相对各批自身参考）**

- 范围：hardware=MLA-65MP-9x9线（4批用户确认＋11批及5个Ubuntu会话为格点指纹）；25/50/105mm；含1031镜面；observers=['LK13', '旧37角点', '会话角点']；protocol=interleaved5；reference=各批自身PnP（另有SL交叉格），非公制认证
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 27行/20批, ↓ 1行/1批；MLA-20MP-9x9: ns 5行/2批
- 支持：[E09](../../experiments/20260930_corner_2x2_half_table.md)；[E18](../../experiments/20261005_cross_family_e18.md)；[E19](../../experiments/20261007_corner_field_0526_0524_e19.md)；[E23](../../experiments/20261008_detect_family_chain_e23.md)；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)；[E28](../../experiments/20261009_deploy_history_validation_e28.md)；[E43](../../experiments/20261010_mla_holdouts_e43.md)
- 反例/限制：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：DS-20260319, DS-20260524（SR-01）
- 边界：改善是相对各批参考的一致性改善；17批含不同资格与共享观测，不是17次独立复现；名义p未做多重校正。
- 修订 2026-10-09：0319/0524由“反例”改为SR-01诊断支线
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## SF-02 · supported_in_scope

**改成整段距离留出（depth3）后，收益大多保留但变小：E25中13/17批仍显著改善，外推有代价**

- 范围：hardware=同SF-01；protocol=depth3（E25重估K/D/T/A/C/field；E43冻结参考链）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 17行/13批, ns 2行/2批；MLA-20MP-9x9: ns 2行/2批, − 1行/1批
- 支持：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)；[E43](../../experiments/20261010_mla_holdouts_e43.md)
- 反例/限制：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：depth3未检出差异；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：depth3显著恶化（SR-01）
- 边界：E25的depth3同时重估K/D/T，退化不能单独归于field；E43冻结参考链后，训练Z范围外的角点占54–65%。
- 下一步：把“有效距离/FOV范围”写入参数包元数据
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## SF-03 · supported_in_scope

**棋盘上冻结的field迁移到未参与拟合的场景仍然有效：1222 pointboard 15.75/16.82→10.74/10.64mm（输出域），1031普通场景24.55→18.98mm**

- 范围：hardware=1222（pointboard，单参考SL）、1031（普通场景）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/1批, ↓ 2行/1批
- 支持：[E13](../../experiments/20261004_pointboard_independent.md)；[E38](../../experiments/20261009_natural_texture_e38.md)
- 边界：pointboard绝对水平高于棋盘留出，只作组内比较；1031场景以SL为相对参考。
- 下一步：其他已有场景的批次（0526/0526_2 real）按同协议补测
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## SF-04 · supported_in_scope

**空间残差来自数据而不是观察器：角点、LK与V6模型同向受益；角点训练的校正包直接用于V6输出，即与校正角点帧级无差异（E11）**

- 范围：hardware=1222（模型）；6批（旧37角点 vs LK13）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 3行/3批, n/a 1行/1批, ↓ 3行/1批；MLA-20MP-9x9: ns 2行/2批
- 支持：[E11](../../experiments/20261002_model_dspace_correction.md)；[E12](../../experiments/20261004_image_domain_field.md)；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)
- 边界：同向受益不等于逐点等价。
- 修订 2026-10-13：措辞改为结论先行并补充物理解释；删去“不裁决网络是否学到field”，陈述已不涉及；范围与状态不变

## SF-05 · mixed

**图像域field比输出域多出的收益依家族与场景而变：1222模型棋盘5.77对6.81mm、0526_2角点6.5–7.1对9.4–9.7mm，1222 pointboard上两者相当**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 4行/1批, ↓ 4行/1批, 斜率+ 8行/8批, 斜率− 10行/10批；unknown: n/a 2行/2批, 斜率+ 3行/3批, 斜率− 1行/1批；MLA-20MP-9x9: 斜率+ 2行/2批
- 支持：[E12](../../experiments/20261004_image_domain_field.md)：1222模型棋盘：图像域5.77 vs 输出域6.81mm；[E18](../../experiments/20261005_cross_family_e18.md)：0526_2角点：6.5–7.1 vs 9.4–9.7mm
- 反例/限制：[E13](../../experiments/20261004_pointboard_independent.md)：1222 pointboard图像域≈输出域（帧级未检出差异）
- 边界：输出域免重推理、成本低；图像域收益可能更大，但需重推理与重检测。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## SF-06 · supported_in_scope

**跨会话/跨批复用时只迁移field、在目标重拟A/C：E28中20/20方向均值改善、17/20显著；field＋A/C整包冻结在光学状态改变时失效（迁入0916约1m误差）；迁移有方向性**

- 范围：hardware=Ubuntu五会话（50mm七月、0811 refocus、0916 105mm）；1031↔1222；0526→0526_2
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 23行/5批, n/a 15行/4批, ns 14行/5批, − 3行/3批
- 支持：[E28](../../experiments/20261009_deploy_history_validation_e28.md)；[E38](../../experiments/20261009_natural_texture_e38.md)
- 反例/限制：[E28](../../experiments/20261009_deploy_history_validation_e28.md)：指向0916（换105mm）的3/4个field-only方向未检出帧级差异；[E38](../../experiments/20261009_natural_texture_e38.md)：1222→1031 real2未改善
- 边界：迁移收益始终弱于目标自拟field；迁移成功不说明两场物理相同。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## SF-07 · supported_in_scope

**field不消除整板级距离趋势与PnP–SL参考分歧：field校正的是视场内的空间图案，而这一分歧几乎全是整板级成分（RC-05）**

- 范围：hardware=1222
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 2行/1批
- 支持：[E13](../../experiments/20261004_pointboard_independent.md)；[E14](../../experiments/20261004_reference_divergence_modes.md)
- 边界：分歧来源（焦距/板尺/SL-z）一阶不可辨识（RC-06）。
- 修订 2026-10-13：措辞改为结论先行并补充物理解释；范围与状态不变

## SF-08 · hypothesis

**静态场折半稳定性r≥0.8可预先筛查某批能否从field获益——只在37角点观察器上成立（四家族同向，E23两次先记预测均正确），换LK13后失效**

- 范围：observers=仅在37角点观察器上成立过；LK13下失效
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 5行/4批；MLA-20MP-9x9: n/a 5行/2批
- 支持：[E20](../../experiments/20261007_residual_structure_e20.md)：四家族r与收益同向；[E23](../../experiments/20261008_detect_family_chain_e23.md)：0903/0319先记预测后检验均正确
- 反例/限制：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：LK13下0319 r=0.944、0524 r=0.875仍无收益
- 边界：指标依赖观察器与胞聚合；不能据此跳过新家族的实测。
- 修订 2026-10-07：E20提出
- 修订 2026-10-08：E23首个先验检验通过
- 修订 2026-10-09：E25限制跨观察器使用
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## SF-09 · supported_in_scope

**逐视角field有低维角域共享结构：50参数linear场与194参数free场深度只差+0.017/−0.010/+0.045mm（1031/1222/0526_2），并能预测未拟合角步**

- 范围：hardware=1031/1222/0526_2（十字core9）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/3批
- 支持：[E45](../../experiments/20261011_angular_field_e45.md)
- 边界：十字视角uxuy全零，未检验混合角域项；0526压缩代价约3.83mm。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## SF-10 · supported_in_scope

**小面阵0319/0524上，当前简化field估计未检出收益；0524在普通场景与象限留出上加场后明显变差（TX-07/TX-08）**

- 范围：hardware=MLA-20MP-9x9
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-20MP-9x9: ns 8行/2批, − 1行/1批
- 支持：[E19](../../experiments/20261007_corner_field_0526_0524_e19.md)；[E23](../../experiments/20261008_detect_family_chain_e23.md)；[E24](../../experiments/20261009_observer_failure_followup_e24.md)；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)；[E43](../../experiments/20261010_mla_holdouts_e43.md)；[E38](../../experiments/20261009_natural_texture_e38.md)；[E46](../../experiments/20261011_texture_angular_e46.md)
- 边界：这是观察记录，不说明该相机没有可校正的空间偏差；两次安装都有已确认的安装问题，物理原因未定位。
- 受范围规则约束：SR-01
- 修订 2026-10-13：措辞改为结论先行；2026-10-12纹理簇补充并入陈述；范围与状态不变

## SF-11 · open

**空间标定收益能跨相机本体/MLA泛化（待检验）**

- 依据：所有正向结果都在6500万9×9线上（确认或指纹），配三种镜头。唯一另一已绑定本体小面阵的两批均无收益，且两次安装都有安装问题：用户确认0319严重未对准，之后重调安装座再采0524。“装坏了”与“不跨本体”因此分不开。
- 下一步：MER3 7×7完成中心K/T与参考后，按E25或37角点协议跑一次空间校正；与SR-01的独立判据检查配合
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## MR-00 · supported_in_scope

**MER3原始RAW可按7×7格点解码，完整棋盘在全部抽查子视图中都检出88内角点（试拍49/49视图，批次20中心＋180抽查视图）**

- 范围：hardware=CAM-MER3-2020＋MLA-MER3-7x7；试拍49/49视图、批次20中心＋180抽查视图
- 支持：[M01](../../experiments/20261010_mer3_7x7_white_initial.md)；[M03](../../experiments/20261010_mer3_7x7_checkerboard_trial.md)；[M04](../../experiments/20261012_mer3_7x7_checkerboard_batch.md)
- 边界：只证明可解码、可检测；未求K/D、field或公制深度。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## MR-01 · supported_in_scope

**MER3中心十字±1/±2视角的相对位移随逆距离线性变化且可重复：20张棋盘、0.65–1.35m，±1的R²约0.87–0.91（±2为0.73–0.89），±1留一时距离系数始终同号**

- 范围：hardware=CAM-MER3-2020＋MLA-MER3-7x7，FS-MER3-B；20张棋盘，0.65–1.35m
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-MER3-7x7: n/a 4行/1批
- 支持：[M08](../../experiments/20261012_mer3_centers_geometry_validation.md)；[M09](../../experiments/20261012_mer3_disparity_theory_comparison.md)
- 边界：中心K/PnP由全部中心图拟合；留一只留出相对位移回归。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## MR-02 · supported_in_scope

**MER3的距离系数只有条件化名义理论的约10–17%：趋势存在，幅度小约6–10倍**

- 范围：hardware=同MR-01
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-MER3-7x7: n/a 4行/1批
- 支持：[M09](../../experiments/20261012_mer3_disparity_theory_comparison.md)
- 边界：原因（实际出瞳/角域混合、轴向后焦、取样补色、观察器）尚不可辨识；不据此判定MLA间距偏长或偏短。
- 下一步：见X-01：同一名义模型在9×9线上是否成立
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变
- 修订 2026-11-16：M17（2026-11-16，未登记）后来测得MLA–CMOS间距短于焦距（宽度上界22–23μm，设计26.85μm）、经整个系统的全开等效光圈约F1.6（镜头本身未测）；本条描述的是10/12装配，名义值按旧规格19/27μm计算（errata ER-11）。状态不变

## MR-03 · supported_in_scope

**小光圈孔径像中心与宽白场相位格点是两种定义（全场P95差2.826px）；换用更贴亮斑的前者没有改善棋盘相对几何**

- 范围：hardware=同MR-01
- 支持：[M01](../../experiments/20261010_mer3_7x7_white_initial.md)；[M02](../../experiments/20261010_mer3_7x7_foam_exposure_dark.md)；[M06](../../experiments/20261012_mer3_aperture_sweep.md)；[M08](../../experiments/20261012_mer3_centers_geometry_validation.md)
- 边界：旧解码保持为基线，小光圈中心作候选与独立校验；多曝光斜率格点复现旧相位（P95 0.107px）。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## MR-04 · supported_in_scope

**MER3水平方向有角度选择响应：卡片横扫时同一ROI去除局部变暗后的左右端差+6.51%/−12.77%（第04/07张），四种CFA相位各自反号；纵向未验证**

- 范围：hardware=同MR-01
- 支持：[M07](../../experiments/20261012_mer3_pupil_mask_sweep.md)
- 边界：不换算光学串扰、后焦偏差或公制基线。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## MR-05 · supported_in_scope

**逐像素平场不是MER3中心十字表观位移的主要来源：平场只改变斜率约10%（±2：−1.528→−1.369px·m），±3小于±2的格局不变**

- 范围：hardware=同MR-01；旧泡沫白场＋20张棋盘的绿色±2/±3控制
- 支持：[M02](../../experiments/20261010_mer3_7x7_foam_exposure_dark.md)；[M05](../../experiments/20261012_mer3_assembly_check_protocol.md)
- 边界：这不是后焦或倾斜测量。
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## X-01 · supported_in_scope

**近轴名义光场模型A_step = v²·p/(pitch·f_MLA)在6500万9×9线上一阶成立：对焦修正后实测/名义105mm 0.990、50mm 0.911、25mm 0.784，同一MLA换镜头A大致按像距²标度（实测比4.79/4.95对像距²比4.41/4.26）；MER3只有0.11–0.17，偏差远超同焦距的9×9线，名义模型与规格不确定都解释不了**

- 范围：hardware=MLA-65MP-9x9（F/2.8，用户确认）配105/50/25mm；MER3 7×7（F1.4，用户确认）；小面阵MLA规格未登记，仅作假设参照
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 6行/3批；MLA-20MP-9x9: n/a 2行/1批；MLA-MER3-7x7: n/a 4行/1批
- 支持：[E09](../../experiments/20260930_corner_2x2_half_table.md)；[E18](../../experiments/20261005_cross_family_e18.md)；[E19](../../experiments/20261007_corner_field_0526_0524_e19.md)；[E20](../../experiments/20261007_residual_structure_e20.md)；[M09](../../experiments/20261012_mer3_disparity_theory_comparison.md)
- 边界：短焦端偏低15–20%的原因未定位（实际焦距、入瞳/出瞳放大率等）；不认证任何硬件参数。
- 下一步：25mm镜头（0526的25mm F2.8与MER3的25mm F1.4）型号可用于查实际焦距与瞳孔放大率，检验短焦端偏差与MER3缺口中有多少来自主镜头
- 修订 2026-10-12：试点初版以F数匹配推算MLA焦距，状态hypothesis
- 修订 2026-10-12：用户确认6500万线MLA F/2.8；加入Z0对焦修正；状态改为supported_in_scope
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变
- 修订 2026-11-16：M17（2026-11-16，未登记）后来测得MER3的MLA–CMOS间距短于焦距、经整个系统的全开等效光圈约F1.6（镜头本身未测）；MER3一项描述的是10/12装配。hardware.yaml的MER3 MLA改为19.18/26.85μm、0.5mm（errata ER-11），视图里的f_MLA随之由27.0改为26.85，实测/名义约小0.6%。状态不变

## RC-01 · supported

**重投影小、K稳定都不代表深度对：1222 PnP重投影中位0.0532px，PnP–SL深度差却7.425mm；1025像素中位0.120px而Z差531mm**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/2批
- 支持：[E01](../../experiments/20260930_reference_checks.md)：1222 PnP重投影中位0.0532px，但PnP–SL轴向Z MAE 7.425mm；[E05](../../experiments/20260930_all_sl_datasets.md)：1025像素中位0.120px而Z差531mm（名义冲突）；[E27](../../experiments/20261009_historical_intrinsic_models_e27.md)：0901固定主点fx折间CV 3.58→1.74%，Z差22.30→33.40mm
- 边界：两个参考都不是真值；像素与参数稳定性指标不能替代深度验证。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## RC-02 · supported_in_scope

**外参的拟合目标决定它优化什么：三维目标在20/22批降低留出PnP–SL深度差、抬高像素误差，且主要移动截距、不消除距离斜率（1222 −10.448→−10.430mm/m）**

- 范围：hardware=22个非冲突完整留出批，硬件绑定见reference_chain_by_hardware视图
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: 取舍 23行/19批；MLA-20MP-9x9: 双改善 1行/1批, 取舍 1行/1批；unknown: 双改善 1行/1批, 取舍 6行/6批
- 支持：[E03](../../experiments/20260930_extrinsic_objectives.md)；[E05](../../experiments/20260930_all_sl_datasets.md)；[E27](../../experiments/20261009_historical_intrinsic_models_e27.md)
- 反例/限制：[E05](../../experiments/20260930_all_sl_datasets.md)：两项均改善（留出帧，不违反训练目标定义）
- 边界：三维目标以训练帧PnP为参照，不能称更接近物理真值。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## RC-03 · supported

**历史名义板尺可能错，像素拟合发现不了：1025/1126/0414名义值与SL长跨距相差>5%；tmp分支与1111同一观测，名义却是40/10mm**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: 取舍 3行/3批；unknown: 取舍 1行/1批
- 支持：[E05](../../experiments/20260930_all_sl_datasets.md)；[E06](../../experiments/20260930_qualification_inventory.md)
- 边界：冲突是筛查标记，不裁定哪一侧物理正确；没有用SL自动改名义；对角留出小MAE也不能认证尺度（E30）。
- 受范围规则约束：SR-02
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## RC-04 · hypothesis

**SL测得的长跨距格距在多数板上略大于历史名义（约+0.1~+0.3%，21/24个非冲突批）：板误差的符号应当随机，这里多数同号，更像SL侧或其处理链的共同尺度偏差**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 2行/1批, 取舍 19行/19批；MLA-20MP-9x9: 双改善 1行/1批, 取舍 1行/1批；unknown: 双改善 1行/1批, 取舍 6行/6批
- 支持：[E02](../../experiments/20260930_reference_checks.md)：1222相邻格距中位25.0805mm；[E16](../../experiments/20261005_distance_trend_attribution.md)：1222 69帧格距比中位1.00298；[E05](../../experiments/20260930_all_sl_datasets.md)：非冲突批SL长跨距多数大于名义
- 反例/限制：[E05](../../experiments/20260930_all_sl_datasets.md)：SL略小于名义
- 边界：没有独立长度标准；同一块板可能跨日期复用，“多块板”的数目未知；横向格距不约束SL轴向尺度，解释不了1222的−10.4mm/m趋势。
- 下一步：E17-a独立长跨距（不确定度<0.1%）是唯一能区分板与SL的已设计实验
- 修订 2026-10-13：措辞改为结论先行并补入支持数字并补充物理解释；范围与状态不变

## RC-05 · supported_in_scope

**1222的PnP–SL分歧几乎全是整板级成分：δ总RMS 7.80mm按平方分解为帧间7.79与帧内0.42，帧间部分即共同偏移＋距离趋势**

- 范围：hardware=1222
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 1行/1批
- 支持：[E14](../../experiments/20261004_reference_divergence_modes.md)
- 边界：分歧来源（焦距/板尺/SL-z/T）未定位。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## RC-06 · not_identifiable

**焦距、名义板尺与SL-z尺度对1222距离趋势一阶等价（每+1%约+9.9/+9.9/−9.8mm/m）：焦距和板尺都按比例放大PnP深度，SL-z尺度作用相反，现有数据分不开**

- 范围：hardware=1222；sl_z为Z-only候选误差模型
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 6行/3批；MLA-20MP-9x9: n/a 1行/1批
- 支持：[E08](../../experiments/20260930_kd_stability.md)；[E16](../../experiments/20261005_distance_trend_attribution.md)
- 边界：重拟T吸收常数项（约17mm/1%）而不吸收趋势；不把焦距列为主要嫌疑。
- 下一步：E17-a/E17-b（未执行，不阻塞）
- 修订 2026-10-13：措辞改为结论先行并补充物理解释；范围与状态不变

## RC-07 · supported_in_scope

**简单姿态/位置控制不消除1222的整板距离关联：控制tilt/cx/cy后系数−10.33mm/m，加rfov线性项−9.89，rfov±30px窄带−9.70mm/m**

- 范围：hardware=1222
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 1行/1批
- 支持：[E16](../../experiments/20261005_distance_trend_attribution.md)
- 边界：距离与FOV共变（r=0.60），非线性/交互项在n=43下不可分辨。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## RC-08 · supported_in_scope

**换一组标定帧就能把留出斜率移到观测趋势的量级：趋势约10mm/m每1% fx，归零所需的fx偏移只是bootstrap噪声的1.1–2.4σ**

- 范围：hardware=1222/0526_2/0319/0901
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/3批；MLA-20MP-9x9: n/a 1行/1批
- 支持：[E08](../../experiments/20260930_kd_stability.md)
- 边界：只界定K的贡献；0901的内参约束不住。
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## RC-09 · supported_in_scope

**距离趋势的符号在已绑定硬件内按配置分组：6500万9×9无镜面三镜头均为小负斜率、共同偏差为主；|斜率|>40mm/m的非冲突批全部帧间主导，其中只有1031有确认绑定（镜面＋纸板）**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: 斜率+ 8行/8批, 斜率− 10行/10批；unknown: n/a 2行/2批, 斜率+ 3行/3批, 斜率− 1行/1批；MLA-20MP-9x9: 斜率+ 2行/2批
- 支持：[E18](../../experiments/20261005_cross_family_e18.md)：1222 −10.4（共同0.786）、0526_2 −5.3（0.836）、0526 −3.9（0.903）；[E08](../../experiments/20260930_kd_stability.md)
- 反例/限制：[E18](../../experiments/20261005_cross_family_e18.md)：斜率随K来源移动或翻号（RC-10）
- 边界：斜率是留出残差的描述，不是标定量；大斜率批多为硬件未绑定，分不清是光学状态差异还是参考链问题。名义尺度冲突3批几乎全为共同偏差（0.993–0.997），正是纯尺度错误的样子（RC-03）。
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## RC-10 · supported

**存量K敏感批的距离斜率不是稳定物理量：0820、0318、0418的斜率随K来源移动甚至翻号**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: 斜率− 1行/1批；unknown: 斜率+ 1行/1批, 斜率− 1行/1批
- 支持：[E18](../../experiments/20261005_cross_family_e18.md)
- 边界：这些批的斜率不作外推

## RC-11 · supported

**加切向畸变更常改善像素重投影而非参考深度：13/22批像素改善，只有8/22批深度改善；参数波动更小不等于更准**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 18行/18批；unknown: n/a 6行/6批；MLA-20MP-9x9: n/a 2行/2批
- 支持：[E27](../../experiments/20261009_historical_intrinsic_models_e27.md)
- 边界：方向计数，批次不全独立，不是显著性计数。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## RC-12 · supported

**旧S2取样失效含实现错误（IRLS重复加权），不能记为硬件证据；早期“格距变化≤0.002mm”只限三组样本**

- 硬件覆盖（按MLA，结局 行数/批数）：aggregate: n/a 1行/1批
- 支持：[E07](../../experiments/20260930_sl_sampling_residuals.md)；[E29](../../experiments/20261009_sl_native_residual_all_history_e29.md)
- 边界：修正后0526_2恢复475角点；全历史S1−S0格距变化5–95%约−0.082～+0.109mm

## RC-13 · supported_in_scope

**板坐标/视场坐标的残差模板是统计模式，不能直接命名为板形或传感器故障**

- 支持：[E07](../../experiments/20260930_sl_sampling_residuals.md)；[E29](../../experiments/20261009_sl_native_residual_all_history_e29.md)
- 边界：1031板模板收益较大（板跟随），0526_2低阶模板轻微恶化，不否定其右缘条带

## RC-14 · supported_in_scope

**球面评价要分系统级（固定外参）与形状级（仅平移对齐）两种口径：焦距类误差主要把球心沿视线平移（z缩放0.25%→球心3.3mm），仅平移对齐恰好吸收这一移动，所以形状级对它几乎看不见**

- 范围：hardware=合成球（球心1500mm、R60mm）
- 硬件覆盖（按MLA，结局 行数/批数）：aggregate: n/a 1行/1批
- 支持：[E15](../../experiments/20261004_sphere_evaluator.md)
- 边界：合成球（球心1500mm、R60mm）；真实配对球面数据缺失，不用棋盘误差替代球面CD。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字并补充物理解释；范围与状态不变

## RC-15 · supported_in_scope

**匹配距离/倾角窗口下，1222硬板比1031纸板平约3倍（SL平面RMS 0.151 vs 0.456mm）**

- 范围：hardware=1031/1222主棋盘，各17帧
- 支持：[E04](../../experiments/20260930_all_sl_datasets.md)
- 边界：探索性分层；距离、倾角、反射与SL噪声仍混在一起，不划分制造精度等级。
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## X-02 · supported_in_scope

**参考K的fx能认出未绑定批次的主镜头：子视图的一个像素对应一个微透镜，fx乘微透镜节距就是主镜头有效像距。多数2024–2025未绑定批落在105mm级，0514与0515_1约35mm级，0515_2（与0515_1同日）与0802为50mm级**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: 斜率+ 8行/8批, 斜率− 10行/10批；unknown: n/a 2行/2批, 斜率+ 3行/3批, 斜率− 1行/1批；MLA-20MP-9x9: 斜率+ 2行/2批
- 支持：[E18](../../experiments/20261005_cross_family_e18.md)；[E08](../../experiments/20260930_kd_stability.md)
- 边界：F_eff是有效像距而非镜头型号；K域按主点推断；镜头绑定仍按fingerprint登记。
- 下一步：逐会话的镜头绑定仍为fingerprint；如有采集记录可把0514/0515_1/0515_2/0802升为file_verified
- 修订 2026-10-12：由fx指纹提出0514/0515_1约35mm（hypothesis）
- 修订 2026-10-12：用户确认2025年5月使用过35mm镜头，先于确认作出的预测得到支持；状态改为supported_in_scope，镜头绑定按fingerprint登记
- 修订 2026-10-13：措辞改为结论先行并补充物理解释；范围与状态不变

## FE-01 · supported

**White平场在全部五个White源上改善留出曝光的亮度一致性（circle37 2.59–5.37%→0.43–1.33%）；减截距并不总是更好（4/5）**

- 范围：hardware=1222/0319/0524/0526/0526_2五个White源（1031复用1222，0604复用0526_2）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/3批；MLA-20MP-9x9: n/a 2行/2批
- 支持：[E39](../../experiments/20261010_flatfield_lattice_e39.md)；[E26](../../experiments/20261009_historical_frontend_checks_e26.md)
- 边界：亮度一致性不是几何或深度指标；增益²是确定的噪声放大系数，不是时间噪声实测。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## FE-02 · supported_in_scope

**平场在五批都扩大了场景可跟踪点（如0526_2 r3 6299→21075），但共同点深度误差只在4/5批小幅下降，1222反而略升**

- 范围：hardware=1031/1222/0524/0526/0526_2，编码观察器17十字视角，radius≤3，field态
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 4行/4批；MLA-20MP-9x9: n/a 1行/1批
- 支持：[E39](../../experiments/20261010_flatfield_lattice_e39.md)
- 边界：覆盖与共同点误差是不同指标；17视角重细化观察器与E38的9视角MAT观察器不同，绝对MAE不作前后比较。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## FE-03 · supported_in_scope

**15个MLA中心/格点候选（E40/E41/E42/E44）都没有带来统一的深度收益：在棋盘field态与未拟合场景上，没有任何候选在五批全部优于现役ideal，多数变化小于0.1mm**

- 范围：hardware=6500万9×9四批＋小面阵0524；编码观察器核心9；固定参考链
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 44行/4批, Δ<0 64行/4批, Δ≥0 88行/4批；MLA-20MP-9x9: n/a 11行/1批, Δ<0 26行/1批, Δ≥0 12行/1批
- 支持：[E40](../../experiments/20261010_mla_refinement_e40.md)；[E41](../../experiments/20261010_mla_components_e41.md)；[E42](../../experiments/20261010_mla_phase_e42.md)；[E44](../../experiments/20261010_mla_local_joint_e44.md)
- 边界：例外幅度较大的只有存量local（五批全差，+0.29~+4.46mm）与面积积分瞳像（0526 −0.32mm、0526_2 +0.39mm）；不按测试选每批最佳

## FE-04 · supported

**White侧的定位重复性收益不会自动转为深度收益：连续NCC/circle使五源跨曝光重复性约提高4–8倍，而同一候选的棋盘field态变化不超过0.03mm**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/3批, Δ<0 14行/4批, Δ≥0 18行/4批；MLA-20MP-9x9: n/a 2行/2批, Δ<0 5行/1批, Δ≥0 3行/1批
- 支持：[E41](../../experiments/20261010_mla_components_e41.md)；[E42](../../experiments/20261010_mla_phase_e42.md)
- 边界：重复性高不等于物理中心正确；照明梯度/非对称瞳像未全部分离

## FE-05 · supported

**现役circle中心的大跳变主要可由整数裁窗起点复现（同图换窗0.62–0.86px，固定窗换图0.005–0.057px）**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-20MP-9x9: n/a 1行/1批
- 支持：[E42](../../experiments/20261010_mla_phase_e42.md)；[E39](../../experiments/20261010_flatfield_lattice_e39.md)
- 边界：曝光仍可触发粗峰切换；窗口不变性改进不等于更准的射线原点（FE-12）

## FE-06 · supported_in_scope

**同一6500万传感器与MLA上，White四角/中心响应随主镜头焦距缩短而急剧下降（105mm 0.703、50mm 0.351、25mm 0.158）：格点身份可跨镜头复用，平场不可。这符合短焦下离轴主光线更斜、外圈微像被渐晕的预期**

- 范围：hardware=CAM-MARS-GMAX3265＋MLA-65MP-9x9配105/50/25mm（F/2.8）；对照小面阵50mm F1.8为0.68
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/3批；MLA-20MP-9x9: n/a 2行/2批
- 支持：[E26](../../experiments/20261009_historical_frontend_checks_e26.md)；[E42](../../experiments/20261010_mla_phase_e42.md)
- 边界：光圈与照明未独立受控；不把响应差归为MLA缺陷。
- 修订 2026-10-13：措辞改为结论先行并补充物理解释（标为预期，未单独验证）；范围与状态不变

## FE-07 · supported_in_scope

**局部中心候选造成的检测位移64.6–96.0%是九视图共同移动，在求相对视差时抵消**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 4行/4批；MLA-20MP-9x9: n/a 1行/1批
- 支持：[E44](../../experiments/20261010_mla_local_joint_e44.md)
- 边界：共同移动会改变中心图K/T指标，这与深度无统一改善并不矛盾。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## FE-08 · supported_in_scope

**按批“坏点率”不能跨镜头比较：0526的401.6ppm几乎全是25mm重渐晕下外圈微像间隙的未受光像素（slope≤0），不是传感器缺陷**

- 范围：hardware=6500万传感器1222/0526/0526_2
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 6行/3批；MLA-20MP-9x9: n/a 2行/2批
- 支持：[E47](../../experiments/20261012_mask_vignetting_e47.md)；[E26](../../experiments/20261009_historical_frontend_checks_e26.md)
- 边界：同一传感器真实缺陷量级约500–640个（7.7–9.7ppm）；不建议改生产判据，只修正解读

## FE-09 · supported

**前端参数须核实际输入元数据：曝光档位异常帧进入了生产slope拟合，代码在缺exposure_time时用文件名作曝光值**

- 支持：[E26](../../experiments/20261009_historical_frontend_checks_e26.md)
- 边界：单帧剔除只是条件性灵敏度，不是已确认坏数据

## FE-10 · supported_in_scope

**0524与0526_2的前端聚合指标互有优劣，不能统一解释两者空间校正收益的差异**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-20MP-9x9: n/a 1行/1批；MLA-65MP-9x9: n/a 1行/1批
- 支持：[E21](../../experiments/20261007_frontend_line_e21.md)
- 边界：前端机制仍开放；主点偏移量不等于标定质量差

## FE-11 · supported_in_scope

**扩大角域的收益由增益、可用支持与几何质量共同决定：radius4下current→full使0526_2有效点577→23100，但ideal_full＋field的radius4−radius2场景误差四批变差、0526改善**

- 支持：[E39](../../experiments/20261010_flatfield_lattice_e39.md)
- 边界：每候选自身mask与跨候选共同mask分列；不外推13×13。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## FE-12 · supported

**定位窗口不变性可以改进，但不等于找到了更准的射线原点：halo边缘法消除裁窗依赖、合成误差下降，真实跨曝光重复性却在五源均退化**

- 支持：[E40](../../experiments/20261010_mla_refinement_e40.md)
- 边界：旧circle代理与生产ideal不同

## FE-13 · supported

**同目标的小矩阵Python求解组件可复用，25个真实问题速度比中位3.95倍且数值等价**

- 支持：[E41](../../experiments/20261010_mla_components_e41.md)
- 边界：是标定求解速度，不是精度或模型FPS；不替换不同目标的MATLAB GA

## FE-14 · mixed

**检验“借用1222 White的1031上中心改进失效”的设想：棋盘field态14/15个候选使1031略变差，但未拟合场景10/15个候选使1031改善**

- 范围：hardware=1031（105mm＋镜面，White/MLA借用1222，file_verified）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: Δ<0 14行/1批, Δ≥0 24行/1批
- 支持：[E41](../../experiments/20261010_mla_components_e41.md)：棋盘field态1031几乎所有候选Δ≥0
- 反例/限制：[E41](../../experiments/20261010_mla_components_e41.md)：场景field态1031多数候选Δ<0
- 边界：两种集合方向相反，现有数据不支持“借用White”这一简单解释；1031棋盘变差幅度多在0.03mm以内（存量local与面积积分除外）

## X-03 · supported_in_scope

**三条MLA线上一致：更贴White或孔径像的中心定义都没有带来统一的相对几何收益**

- 范围：hardware=6500万9×9（E40–E44）、小面阵0524（同实验）、MER3 7×7（M08）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: Δ<0 64行/4批, Δ≥0 88行/4批；MLA-20MP-9x9: Δ<0 26行/1批, Δ≥0 12行/1批
- 支持：[E42](../../experiments/20261010_mla_phase_e42.md)：6500万与0524：15候选无一五批全胜；[M08](../../experiments/20261012_mer3_centers_geometry_validation.md)：MER3小光圈孔径像格点与宽白场相位全场P95差2.826px，但中心十字R²略低、未改善棋盘几何
- 边界：观察器、视角范围与指标在两类硬件上不同，只比较“是否出现统一收益”这一定性结论

## TX-01 · supported_in_scope

**原字符纹理板路线中，棋盘上估计的空间场迁移到独立纹理LK观察器后三批全部改善：11.46→8.50、14.08→4.22、21.68→5.95mm，44/44帧**

- 范围：hardware=2024年1013/1111/1126（格点指纹为6500万9×9）；1126为名义尺度冲突诊断
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 24行/3批
- 支持：[E37](../../experiments/20261009_texture_sl_e37.md)：纹理LK 11.46→8.50、14.08→4.22、21.68→5.95mm，44/44帧改善
- 边界：冻结旧K/T的条件五折；不是旧全图交替b曲线算法的逐值复现。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## TX-02 · supported_in_scope

**纯光度目标改善纹理、损害几何，与几何联合目标不能混称：1013纯光度使纹理LK 8.50→5.42mm，棋盘却4.41→6.17mm**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 21行/3批
- 支持：[E37](../../experiments/20261009_texture_sl_e37.md)：1013纯光度纹理LK 8.50→5.42mm而棋盘4.41→6.17mm；联合保持棋盘4.494→4.498而纹理9.152→8.251mm
- 边界：图像一致性与参考Z分别验收；联合权重尚非最优。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## TX-03 · supported_in_scope

**标量与二维（vector）角点场深度结果相同，但二维场进一步降低横向残差与图像L1：标量D只测沿角基线方向的位移，垂直方向[-dv,du]的错位它看不见**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 21行/3批
- 支持：[E37](../../experiments/20261009_texture_sl_e37.md)
- 边界：三批字符板；这一不可辨识是代数事实，不否定完整二维路线。
- 修订 2026-10-13：措辞改为结论先行并补充物理解释；范围与状态不变

## TX-04 · supported_in_scope

**专门字符纹理板不是必要条件：仅用棋盘求解的A/C＋二维场可迁移到完全未拟合的普通场景**

- 范围：hardware=1031（全部66场景未参与拟合）；另全棋盘图像附件五批
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 23行/4批；MLA-20MP-9x9: n/a 3行/1批
- 支持：[E38](../../experiments/20261009_natural_texture_e38.md)：1031仅24棋盘→66场景24.55→18.98mm
- 反例/限制：[E38](../../experiments/20261009_natural_texture_e38.md)：全棋盘附件中0524加场后场景73.04→83.50mm（SR-01）
- 边界：K/T固定、SL相对参考；原检测角点不动；0526含点板/平台

## TX-05 · supported_in_scope

**图像联合权重是稳定的取舍：E38与E46两套实现中，加入场景纹理的固定小权重都使五批场景误差下降、五批棋盘误差上升（仅0526的棋盘退化达到帧级显著）**

- 范围：hardware=1031/1222/0524/0526/0526_2
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 12行/4批；MLA-20MP-9x9: n/a 3行/1批
- 支持：[E38](../../experiments/20261009_natural_texture_e38.md)；[E46](../../experiments/20261011_texture_angular_e46.md)
- 边界：J.05同时改变几何/正则比例，不是光度单独的贡献；棋盘与场景两端同时验收。
- 修订 2026-10-13：措辞改为结论先行；范围与状态不变

## TX-06 · supported_in_scope

**50参数角域linear场与194参数free场在联合场景上总体接近（ΔMAE −0.094…+0.304mm），逐点却不等价（中位|ΔZ| 0.41–2.48mm）**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 56行/4批；MLA-20MP-9x9: n/a 14行/1批
- 支持：[E46](../../experiments/20261011_texture_angular_e46.md)：linear−free J.05 ΔMAE −0.094…+0.304mm，逐点中位|ΔZ| 0.41–2.48mm
- 边界：总体接近不等于预测等价。
- 修订 2026-10-13：措辞改为结论先行并补入支持数字；范围与状态不变

## TX-07 · supported_in_scope

**真正二维象限留出中，poly2全局平滑先验在四批12个可测象限全部改善，0524四个象限全部变差；0526同时空间/距离外推，最坏点增大**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: ↓ 12行/4批；MLA-20MP-9x9: ↑ 4行/1批
- 支持：[E46](../../experiments/20261011_texture_angular_e46.md)
- 反例/限制：[E46](../../experiments/20261011_texture_angular_e46.md)：四象限全部变差（SR-01）
- 边界：bilinear无支持节点欠约束只作诊断；冻结参考非全链象限隔离；全局先验不是实测覆盖

## TX-08 · supported_in_scope

**在普通场景上加入空间场，只有小面阵0524变差（E38 +6.2mm、E46 +10.0mm），其余四批均改善**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 8行/4批；MLA-20MP-9x9: n/a 2行/1批
- 支持：[E38](../../experiments/20261009_natural_texture_e38.md)；[E46](../../experiments/20261011_texture_angular_e46.md)
- 边界：与SF-10一致且方向更明确（场景上是变差而非未检出）；仍不能区分安装缺陷与相机本体差异（SF-11）
- 受范围规则约束：SR-01

## X-04 · supported_in_scope

**不依赖收益结果的White侧局部中心位移只把0524标为异常（p99 1.44px）；用户确认严重未对准的0319与6500万批同量级（0.34px），因此该指标能佐证0524的异常，却不足以检出0319那类未对准**

- 范围：hardware=五个White源（1222/0319/0524/0526/0526_2）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/3批；MLA-20MP-9x9: n/a 2行/2批
- 支持：[E44](../../experiments/20261010_mla_local_joint_e44.md)；[E42](../../experiments/20261010_mla_phase_e42.md)
- 边界：局部模板位移是White代理，不是物理MLA形变测量；阈值1px为事后选择的筛查线，只用于区分这一组源
- 下一步：寻找能检出0319未对准的White/几何代理（如角域各向异性、外圈微像清晰度、EPI横纵不对称），并对0319单独检查407×609处理域与配置不一致（C04）
- 修订 2026-10-12：初版读作“SR-01对0319缺少独立支持”
- 修订 2026-10-12：用户确认0319为严重未对准的另一次安装；改读为该White代理对0319那类未对准不敏感

## MO-01 · supported_in_scope

**1222共同43帧上V6与角点prefield总体精度相同、逐点误差不同：帧均MAE只差0.02–0.03mm（帧级p=0.63–0.93），逐点预测深度差中位约3mm，改善与退化在点上相互抵消**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 4行/1批
- 支持：[E10](../../experiments/20261002_model_2x2_column.md)
- 边界：帧级检验未检出差异，不是等价性检验；3784点同处43帧，不作独立样本。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## MO-02 · supported_in_scope

**V6输出仍带着可校正的空间场：裸V6比折内校正角点的对角误差高4.65–4.77mm（校正角点36/43帧更好）；把角点训练的校正包直接用于模型输出，误差12.5/12.6→7.66/7.67mm，与校正角点帧级无差异（E11，p=0.31/0.32）**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 95行/18批, n/a 4行/1批, ns 21行/6批, − 4行/1批；MLA-20MP-9x9: ns 8行/2批
- 支持：[E10](../../experiments/20261002_model_2x2_column.md)；[E11](../../experiments/20261002_model_dspace_correction.md)；[E12](../../experiments/20261004_image_domain_field.md)；[E30](../../experiments/20261009_history_model_batch_e30.md)
- 边界：E10一次同时改变观察器与校正状态，4.65–4.77mm是两者合计；模型输出可校正这一半由E11/E30直接校正支持。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## MO-03 · supported_in_scope

**V6对输入亮度尺度敏感：同一冻结模型，把高值float栈统一按共同p99.9归一后，12个请求批的同点误差在raw与field两态全部下降（24/24），如1111 field 15.75→5.92mm、0820 25.75→4.63mm**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 24行/12批
- 支持：[E30](../../experiments/20261009_history_model_batch_e30.md)
- 边界：12批含2个诊断支线（1126、legacy_tmp）；其余213帧未做此诊断。两种政策并列报告，不按测试结果逐批择优。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## MO-04 · mixed

**模型与LK9的大差距主要来自输入亮度政策：原loader下10个非诊断高值float批模型比LK9差10–461mm，统一p99.9后收窄到−2.2…+4.4mm（8批在±1mm内）。不需强度适配的1013、1031、1222、0526_2差距在1.2mm内；剩余差异按批分裂：0319与0526模型更好（−12.9、−14.0mm），0524 LK9更好（+6.2mm）**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 30行/18批；MLA-20MP-9x9: n/a 2行/2批
- 支持：[E30](../../experiments/20261009_history_model_batch_e30.md)
- 边界：比较的是完整观察器处理链（LK9另有逐页归一），不是网络结构本身；0319与0524是两次不同安装；0526短焦，深度放大大。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## MO-05 · supported_in_scope

**距离段留出评分427/434帧（候选214/221）：缺的7帧全部来自legacy_tmp一折，该折训练帧少于5而不评分；其余19批完整**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 30行/18批；MLA-20MP-9x9: n/a 2行/2批
- 支持：[E30](../../experiments/20261009_history_model_batch_e30.md)
- 边界：这是评分覆盖，不是推理失败率；K/D/T随分折变化，性能差异不单独归于模型或field。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## MO-06 · supported_in_scope

**对角误差小不证明尺度对：尺度冲突批1025、1126在模型上对PnP与SL各自拟合，对角误差只有5.26/6.98与12.55/6.11mm，两参考之间却相差约531/2144mm——A/C把参考的尺度错误整体吸收了**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 10行/3批, ns 10行/3批
- 支持：[E30](../../experiments/20261009_history_model_batch_e30.md)
- 边界：两批只作诊断；legacy_tmp是1111同观测的参数子集，不是独立采集。
- 受范围规则约束：SR-02
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## MO-07 · supported_in_scope

**E30推理链逐值复现E10（完整视差图与角点采样锚差0）；E30按44帧名册、E10按43帧，两者汇总不同来自名册，不是精度变化**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 1行/1批
- 支持：[E10](../../experiments/20261002_model_2x2_column.md)；[E30](../../experiments/20261009_history_model_batch_e30.md)
- 边界：只有一个完整图锚；checkpoint训练谱系未审计，折内几何隔离不保证网络没见过这些历史数据。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## CI-01 · supported_in_scope

**保持两参数曲线D=A/Z+C：17个主批上加1/Z²项，交错留出1批名义显著改善、3批显著变差；距离留出0批改善、8批显著变差——多出的自由度在距离外推时伤害最大**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 30行/15批；MLA-20MP-9x9: n/a 4行/2批
- 支持：[E32](../../experiments/20261009_historical_forward_curve_check_e32.md)
- 边界：D误差单位是子视图px/角向步，不是公制深度。名义p未做多重校正；每协议17批Bonferroni后改善0批、距离留出变差2批（0820、1222），该校正为2026-10-13复核时补做。结论是保留两参数曲线，不是证明它为精确物理定律：它本身是近轴一阶模型。
- 修订 2026-10-13：复核补登显著变差与Bonferroni敏感性计数（registry派生，E32报告未写），陈述不变
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变；并入CC-CI-38/39派生计数，结论表述为保留两参数曲线

## CI-02 · supported_in_scope

**曲线评价要并报前向D误差、反解Z误差与能否反解：二次曲线在量程内可能不单调或无实根，0515_1前向D均值下降，却只有18.75%的点还能合法反解；0319距离留出前向D略差而反解Z均值下降——同一视差误差换算到深度按Z²/|A|放大，远处点权重更大，两指标可以反向**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 144行/18批；MLA-20MP-9x9: n/a 18行/2批
- 支持：[E32](../../experiments/20261009_historical_forward_curve_check_e32.md)；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)
- 边界：反解Z相对PnP/SL参考；无合法逆解的点留在分母里，只看剩余点的条件误差不能宣布可部署。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## CI-03 · supported_in_scope

**四条主链的科学输入不受旧配对方式影响：106评价帧/9328角点按源严格绑定与旧池化配对的ref_idx、MAT行及37视角坐标逐点相同，已有A/C与field拟合无需重做**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 174行/3批；MLA-20MP-9x9: n/a 55行/1批
- 支持：[E33](../../experiments/20261009_historical_field_asset_identity_e33.md)
- 边界：只覆盖主板；1222/0524次板（1308/978行）无逐帧边界，旧跨帧池化接口不能用于它们；1222缺1帧。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## CI-04 · supported_in_scope

**24个真实field MAT在角域offset、9×9页布局、normD重算与中心gauge四项上全部自洽；19个保存完整a/b/c的资产b均为0**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 22行/5批；MLA-20MP-9x9: n/a 7行/2批；aggregate: n/a 29行/29批
- 支持：[E33](../../experiments/20261009_historical_field_asset_identity_e33.md)
- 边界：24是资产版本数（当前包、备份、候选、staging），不是独立采集；58个候选路径另含32个合成fixture、2个缺失；只覆盖9×9。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## CI-05 · supported_in_scope

**1222有两版coef：根目录A=16915.181、field目录A=16516.427，差2.414%，是不同参数版本；coef导出与field MAT的a/c反号是D符号约定不同，不是尺度矛盾**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 23行/5批；MLA-20MP-9x9: n/a 7行/2批；aggregate: n/a 29行/29批
- 支持：[E33](../../experiments/20261009_historical_field_asset_identity_e33.md)
- 边界：参数差本身不说明重新调焦或硬件漂移；跨会话比较A/C前须对齐像素域、角向步、D符号、深度单位/参考、raw/field与资产版本。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## CI-06 · supported_in_scope

**二维像素基必须逐资产记录，扩展名和uv_index_base都定不了它：四本地主链是MATLAB 1-based；五个Ubuntu副本按姿态重投影是OpenCV row顺序、0-based；0916 staging MAT写uv_index_base=1，指的是角域索引，二维像素仍是0-based**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 5行/5批；aggregate: n/a 1行/1批
- 支持：[E33](../../experiments/20261009_historical_field_asset_identity_e33.md)
- 边界：normD检查对像素基是盲的：所有视角同时平移1px在view−center中抵消。姿态绑定412/418帧（0709、0811各缺3帧）；未保存fieldoffset/a/b/c的副本不作该字段检验。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## CI-07 · supported_in_scope

**按MLA分组也看不到曲线升级的收益：6500万9×9线15批两协议均0批显著改善，交错3批、距离8批显著变差；小面阵唯一的名义改善（0524交错，p=0.0082）过不了每协议17批的Bonferroni阈值，34次检验出现1次正是随机预期（约1.7次）**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 30行/15批；MLA-20MP-9x9: n/a 4行/2批
- 支持：[E32](../../experiments/20261009_historical_forward_curve_check_e32.md)
- 边界：MLA分组沿用逐批证据等级，fingerprint不当身份；两次小面阵安装都有问题；两协议共用同批数据，检验不独立；Bonferroni为复核时看到结果后补做的敏感性检查；MER3未参与。
- 修订 2026-10-13：复核：原陈述“6500万9×9线15批在交错与距离两协议均0批前向D显著改善；唯一交错显著改善批0524在小面阵9×9线”只列显著改善，易读成小面阵特异收益；补登显著变差（CC-CI-40…43）与Bonferroni敏感性（CC-CI-44…46），改写陈述与边界
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-01 · supported_in_scope

**视角越往外，可共同跟踪的点越少：12个同源profile从内圈十字扩到完整中心十字，两种处理的共同覆盖全部下降，其中4个1021 profile不足8个共同点、无法评价**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 6行/3批；MLA-65MP-13x13: n/a 6行/2批
- 支持：[E31](../../experiments/20261009_lf_only_angular_checks_e31.md)
- 边界：渐晕、模糊与跟踪器各自的贡献未分离；不足8点的profile不记为零误差；144个非中心行列页未查。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-02 · mixed

**角域二阶轨迹模型的留目标页收益随数据而变：0702、1024、1029及1021 center/mtf/random两种处理全胜（3/3）；0505两档焦点与1021 checker/real多数不胜（0–1/3、3/8）**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 48行/3批；MLA-65MP-13x13: n/a 58行/2批
- 支持：[E31](../../experiments/20261009_lf_only_angular_checks_e31.md)
- 边界：轨迹模型同时混入处理、扫描、PSF与观察器；它检验角域轨迹，不检验D=A/Z+C，也不认证深度。
- 修订 2026-10-13：措辞改为结论先行；反例补列1021 real（raw 1/3、归一0/3，原陈述只列0505与1021棋盘），状态不变

## LM-03 · supported_in_scope

**没有角域映射也能做二维问题：40511固定page0原强度下14帧共同点全为0，归一后14帧各有250–284个共同点，足以做二维K/D**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 31行/1批
- 支持：[E31](../../experiments/20261009_lf_only_angular_checks_e31.md)
- 边界：page0不是已确认的光轴中心；条件重投影与稳定性不是物理K或深度真值。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-04 · supported_in_scope

**SL-only原生几何按全部41组核验：31组有可测帧（508帧，27组可比、4组仅诊断），10组零可测；约1.003的格距比只出现在有名义依据的4–5组**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 34行/34批；MLA-65MP-9x9: n/a 5行/4批；MLA-20MP-9x9: n/a 2行/2批；aggregate: n/a 1行/1批
- 支持：[E22](../../experiments/20261007_coverage_extension_e22.md)
- 边界：名义尺寸不是独立长度标准，部分观测为完全副本；格距不约束轴向深度尺度。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-05 · supported_in_scope

**0319检测配方可逐值复现：重新检测的33个有效中心页与参考链检测逐值一致（0.000px），0319由此扩为37视角锚点**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-20MP-9x9: n/a 38行/1批
- 支持：[E22](../../experiments/20261007_coverage_extension_e22.md)
- 边界：只验证中心页；其余36视角无第三方锚；33/37帧有效，4帧覆盖损失保留。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-06 · supported_in_scope

**96个旧未知根已全部有界实查（每根≤3张、共272张代表图）并各有路由；按目录归类不等于确定了硬件或独立数据家族**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 205行/1批
- 支持：[E34](../../experiments/20261009_unclassified_reconciliation_e34.md)
- 边界：未全盘扫描，也未验证全部历史帧；原108个已分类根未重抽代表图。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-07 · supported_in_scope

**残差小、同模型K稳定都证明不了内参可辨识：1018留一fx波动仅0.090%，但板姿态几乎重复，pinhole→radial2的fx变化约−15.8%；E0610 radial2全拟合RMS 0.257px，留一fx波动却达245.40%；E35 corrected残差约0.08px，切向模型fx折间CV 8.807%。1018是典型的姿态退化：板面几乎平行时，fx与板距分不开**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 32行/20批
- 支持：[E34](../../experiments/20261009_unclassified_reconciliation_e34.md)；[E35](../../experiments/20261009_deploy_remaining_sessions_e35.md)
- 边界：像素残差只属于各自图域；留一测试图仍拟合自己的姿态；同日不同图域不合并为同一硬件。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-08 · supported_in_scope

**E35给5个命名会话补了K/D验证（79帧），21个会话的状态逐一登记：空初始化、目标未绑定或已在E28**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 16行/16批；MLA-65MP-9x9: n/a 5行/5批；aggregate: n/a 1行/1批
- 支持：[E35](../../experiments/20261009_deploy_remaining_sessions_e35.md)
- 边界：会话名不决定光学状态；本轮未执行不等于没有数据；没有新增独立公制参考。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-09 · supported_in_scope

**E35六个历史几何处理协议都降低了相对本协议参考的平均误差，89/89协议帧改善**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: + 6行/3批
- 支持：[E35](../../experiments/20261009_deploy_remaining_sessions_e35.md)
- 边界：89次协议帧只对应44个源路径/名册，不是89个独立场景；corrected协议K约束弱，冻结存量K只作诊断；不跨角域排名。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-10 · supported_in_scope

**0825旧存量格距表横纵两向均改善，纵向残差仍大于横向**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: ↓ 4行/2批
- 支持：[E35](../../experiments/20261009_deploy_remaining_sessions_e35.md)
- 边界：15mm名义未经独立计量；未恢复全角点和多视角D，不是新的K/D或field拟合。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-11 · supported_in_scope

**PSF大小随视场位置平滑变化、可以预测：0317缓存的位置留出中，二维二次R80模型优于常数模型和以BBox中心为圆心的径向模型**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 2行/1批；MLA-65MP-9x9: n/a 1行/1批
- 支持：[E31](../../experiments/20261009_lf_only_angular_checks_e31.md)
- 边界：光轴中心未知，圆心放错的径向模型也会输，因此这不说明像差非径向；单位为crop px；group index不对应视角或深度；两份缓存不是独立采集。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-12 · supported_in_scope

**LF–ToF共享灰度下两组全部帧零共同点（20/20、21/21）；逐页归一后降到4/20与9/21帧**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 43行/2批
- 支持：[E36](../../experiments/20261009_historical_tof_checks_e36.md)
- 边界：深度是已配准的保存页输出，不是原生XYZ；K/T、同步与角域映射未恢复；覆盖提升不等于深度更准。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-13 · supported_in_scope

**0901/0820保存产物是81页9×9行主序布局（147个栈无一例外，无169页栈），scan/noscan是保存深度分支**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 8行/2批
- 支持：[E22](../../experiments/20261007_coverage_extension_e22.md)
- 边界：布局证据不排除上游已做13×13选页或小位移扫描；单对raw页不同不推翻处理观测副本的判断。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-14 · supported_in_scope

**LF–ToF两组保存数组20/20与21/21同stem配对，尺寸一致，无负数或非有限值**

- 范围：hardware=逐项数据绑定；unknown不由日期/页数升级；reference=图像/内部一致性或存量参考
- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 4行/2批
- 支持：[E36](../../experiments/20261009_historical_tof_checks_e36.md)
- 边界：同stem、同尺寸与README声明只绑定保存数组；像素配准、同步与公制深度未独立核实。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变

## LM-15 · supported_in_scope

**历史“九视角”有两种基线：0505/0702的chosen9取±2/±4角步，1021/1024/1029取±1/±2，相邻页角步差2倍；保存图另有1611×2151（0505/0702/1024）与537×717（1021/1029）两种空间采样，相差3倍。九页之间不能共用D单位、coef或网络输入**

- 硬件覆盖（按MLA，结局 行数/批数）：unknown: n/a 7行/4批；MLA-65MP-13x13: n/a 6行/2批；aggregate: n/a 2行/2批
- 支持：[E31](../../experiments/20261009_lf_only_angular_checks_e31.md)
- 边界：41个paired TIFF按页面内容绑定（有信号区域P95≤2.55×10⁻⁸），不是全像素逐值相等；振镜物理位移未恢复。
- 修订 2026-10-13：措辞改为结论先行；数字、范围与状态不变
