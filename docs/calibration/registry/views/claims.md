# 结论卡片

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

## SF-01 · supported_in_scope

**训练折内估计的块×视角空间校正（field），在同批交错留出上降低相对该批参考的深度误差**

- 范围：hardware=MLA-65MP-9x9线（4批用户确认＋11批及5个Ubuntu会话为格点指纹）；25/50/105mm；含1031镜面；observers=['LK13', '旧37角点', '会话角点']；protocol=interleaved5；reference=各批自身PnP（另有SL交叉格），非公制认证
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 27行/20批, ↓ 1行/1批；MLA-20MP-9x9: ns 5行/2批
- 支持：[E09](../../experiments/20260930_corner_2x2_half_table.md)；[E18](../../experiments/20261005_cross_family_e18.md)；[E19](../../experiments/20261007_corner_field_0526_0524_e19.md)；[E23](../../experiments/20261008_detect_family_chain_e23.md)；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)；[E28](../../experiments/20261009_deploy_history_validation_e28.md)；[E43](../../experiments/20261010_mla_holdouts_e43.md)
- 反例/限制：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：DS-20260319, DS-20260524（SR-01）
- 边界：改善是相对当前参考的一致性改善；17批含不同资格与共享观测，不是17次独立复现；名义p未做多重校正
- 修订 2026-10-09：0319/0524由“反例”改为SR-01诊断支线

## SF-02 · supported_in_scope

**改为整段距离留出（depth3）后收益多数保留但缩小，存在外推代价**

- 范围：hardware=同SF-01；protocol=depth3（E25重估K/D/T/A/C/field；E43冻结参考链）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 17行/13批, ns 2行/2批；MLA-20MP-9x9: ns 2行/2批, − 1行/1批
- 支持：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)；[E43](../../experiments/20261010_mla_holdouts_e43.md)
- 反例/限制：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：depth3未检出差异；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：depth3显著恶化（SR-01）
- 边界：E25的depth3同时改变K/D/T，退化不能单独归于field；E43训练Z范围外角点54–65%
- 下一步：把“有效距离/FOV范围”写入参数包元数据

## SF-03 · supported_in_scope

**在棋盘上冻结的field，迁移到未参与拟合的场景仍降低误差**

- 范围：hardware=1222（pointboard，单参考SL）、1031（普通场景）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: ↓ 3行/2批
- 支持：[E13](../../experiments/20261004_pointboard_independent.md)；[E38](../../experiments/20261009_natural_texture_e38.md)
- 边界：pointboard绝对水平高于棋盘留出，仅组内比较；1031场景为SL相对参考
- 下一步：其他已有场景的批次（0526/0526_2 real）按同协议补测

## SF-04 · supported_in_scope

**空间残差结构在不同视差观察器之间共享（角点、LK、V6模型同向受益）**

- 范围：hardware=1222（模型）；6批（旧37角点 vs LK13）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 3行/3批, n/a 1行/1批, ↓ 3行/1批；MLA-20MP-9x9: ns 2行/2批
- 支持：[E11](../../experiments/20261002_model_dspace_correction.md)；[E12](../../experiments/20261004_image_domain_field.md)；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)
- 边界：同向受益不等于逐点等价；不裁决网络是否“学到”field

## SF-05 · mixed

**图像域field相对输出域field的额外收益依家族与场景而异**

- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 4行/1批, ↓ 4行/1批
- 支持：[E12](../../experiments/20261004_image_domain_field.md)：1222模型棋盘：图像域5.77 vs 输出域6.81mm；[E18](../../experiments/20261005_cross_family_e18.md)：0526_2角点：6.5–7.1 vs 9.4–9.7mm
- 反例/限制：[E13](../../experiments/20261004_pointboard_independent.md)：1222 pointboard图像域≈输出域（帧级未检出差异）
- 边界：输出域免重推理、成本低；图像域收益大但需重推理与重检测；不替换生产包

## SF-06 · supported_in_scope

**跨会话/跨批复用时，仅迁移field并在目标重拟A/C通常有效；field＋A/C整包冻结在光学状态改变时失效；迁移有方向性**

- 范围：hardware=Ubuntu五会话（50mm七月、0811 refocus、0916 105mm）；1031↔1222；0526→0526_2
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: + 23行/5批, ns 14行/5批, ↑ 1行/1批, ↓ 2行/2批, − 3行/3批
- 支持：[E28](../../experiments/20261009_deploy_history_validation_e28.md)；[E38](../../experiments/20261009_natural_texture_e38.md)
- 反例/限制：[E28](../../experiments/20261009_deploy_history_validation_e28.md)：指向0916（换105mm）的3/4个field-only方向未检出帧级差异；[E38](../../experiments/20261009_natural_texture_e38.md)：1222→1031 real2未改善
- 边界：迁移收益始终弱于目标自拟field；不证明两场物理相同

## SF-07 · supported_in_scope

**field不消除整板级距离趋势与PnP–SL参考分歧**

- 范围：hardware=1222
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 2行/1批
- 支持：[E13](../../experiments/20261004_pointboard_independent.md)；[E14](../../experiments/20261004_reference_divergence_modes.md)
- 边界：分歧来源（焦距/板尺/SL-z）一阶不可辨识（E16）

## SF-08 · hypothesis

**静态场折半稳定性r≥0.8可预先筛查某批能否从field获益**

- 范围：observers=仅在37角点观察器上成立过；LK13下失效
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 5行/4批；MLA-20MP-9x9: n/a 5行/2批
- 支持：[E20](../../experiments/20261007_residual_structure_e20.md)：四家族r与收益同向；[E23](../../experiments/20261008_detect_family_chain_e23.md)：0903/0319先记预测后检验均正确
- 反例/限制：[E25](../../experiments/20261009_historical_corner_expansion_e25.md)：LK13下0319 r=0.944、0524 r=0.875仍无收益
- 边界：指标定义依赖观察器与胞聚合；不得据此跳过新家族实测
- 修订 2026-10-07：E20提出
- 修订 2026-10-08：E23首个先验检验通过
- 修订 2026-10-09：E25限制跨观察器使用

## SF-09 · supported_in_scope

**逐视角field具有低维角域共享结构，50参数linear可保住194参数free的大部分深度收益并预测未拟合角步**

- 范围：hardware=1031/1222/0526_2（十字core9）
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 3行/3批
- 支持：[E45](../../experiments/20261011_angular_field_e45.md)
- 边界：十字视角uxuy全零，未检验混合角域项；0526压缩有约3.83mm代价

## SF-10 · supported_in_scope

**小面阵0319/0524上，当前简化field估计方案未检出收益**

- 范围：hardware=MLA-20MP-9x9
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-20MP-9x9: ns 8行/2批, − 1行/1批
- 支持：[E19](../../experiments/20261007_corner_field_0526_0524_e19.md)；[E23](../../experiments/20261008_detect_family_chain_e23.md)；[E24](../../experiments/20261009_observer_failure_followup_e24.md)；[E25](../../experiments/20261009_historical_corner_expansion_e25.md)；[E43](../../experiments/20261010_mla_holdouts_e43.md)
- 边界：观察记录，不等于该相机不存在可校正的空间偏差；物理原因未定位
- 受范围规则约束：SR-01

## SF-11 · open

**空间标定收益可跨相机本体/MLA泛化**

- 依据：试点范围内所有正向结果都落在MLA-65MP-9x9线上（确认或指纹）；唯一另一已绑定本体MLA-20MP-9x9两批均无收益且由SR-01排除。因此“跨年份/跨支线”的普遍性在硬件轴上相当于一套微透镜格配三种镜头
- 下一步：MER3 7×7完成中心K/T与参考后，按E25或37角点协议跑一次空间校正；与SR-01的独立判据检查配合

## MR-00 · supported_in_scope

**MER3原始RAW可按7×7格点解码，完整棋盘在全部抽查子视图中可检出88内角点**

- 范围：hardware=CAM-MER3-2020＋MLA-MER3-7x7；试拍49/49视图、批次20中心＋180抽查视图
- 支持：[M01](../../experiments/20261010_mer3_7x7_white_initial.md)；[M03](../../experiments/20261010_mer3_7x7_checkerboard_trial.md)；[M04](../../experiments/20261012_mer3_7x7_checkerboard_batch.md)
- 边界：只证明可解码与可检测；未求K/D、field或公制深度

## MR-01 · supported_in_scope

**MER3中心十字±1/±2视角的相对位移随逆距离有可重复的趋势**

- 范围：hardware=CAM-MER3-2020＋MLA-MER3-7x7，FS-MER3-B；20张棋盘，0.65–1.35m
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-MER3-7x7: n/a 4行/1批
- 支持：[M08](../../experiments/20261012_mer3_centers_geometry_validation.md)；[M09](../../experiments/20261012_mer3_disparity_theory_comparison.md)
- 边界：中心K/PnP由全部中心图拟合；留一只留出相对位移回归

## MR-02 · supported_in_scope

**MER3实测距离系数只有条件化名义理论的约10–17%**

- 范围：hardware=同MR-01
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-MER3-7x7: n/a 4行/1批
- 支持：[M09](../../experiments/20261012_mer3_disparity_theory_comparison.md)
- 边界：原因（实际出瞳/角域混合、轴向后焦、取样补色、观察器）不可辨识；不以此判定MLA间距偏长/偏短
- 下一步：见X-01：同一名义模型在9×9线上是否成立

## MR-03 · supported_in_scope

**小光圈孔径像中心与宽白场相位格点是不同定义，更贴亮斑未改善棋盘相对几何**

- 范围：hardware=同MR-01
- 支持：[M01](../../experiments/20261010_mer3_7x7_white_initial.md)；[M02](../../experiments/20261010_mer3_7x7_foam_exposure_dark.md)；[M06](../../experiments/20261012_mer3_aperture_sweep.md)；[M08](../../experiments/20261012_mer3_centers_geometry_validation.md)
- 边界：保持旧解码为基线，小光圈中心作候选与独立校验；多曝光斜率格点复现旧相位（P95 0.107px）

## MR-04 · supported_in_scope

**水平方向存在角度选择响应；纵向未验证**

- 范围：hardware=同MR-01
- 支持：[M07](../../experiments/20261012_mer3_pupil_mask_sweep.md)
- 边界：不换算光学串扰、后焦偏差或公制基线

## MR-05 · supported_in_scope

**逐像素平场不是MER3中心十字表观位移模式的主要解释**

- 范围：hardware=同MR-01；旧泡沫白场＋20张棋盘的绿色±2/±3控制
- 支持：[M02](../../experiments/20261010_mer3_7x7_foam_exposure_dark.md)；[M05](../../experiments/20261012_mer3_assembly_check_protocol.md)
- 边界：平场改变斜率约10%量级（±2：−1.528→−1.369px·m），不改变±3小于±2的格局；不是后焦/倾斜测量

## X-01 · supported_in_scope

**近轴名义光场模型 A_step = v²·p/(pitch·f_MLA) 对6500万9×9线给出一阶正确的距离系数（105mm几乎吻合，焦距越短实测越低）；MER3的偏离远超该线在同焦距下的偏差，不能用名义模型或规格不确定解释**

- 范围：hardware=MLA-65MP-9x9（F/2.8，用户确认）配105/50/25mm；MER3 7×7（F1.4，用户确认）；小面阵MLA规格未登记，仅作假设参照
- 硬件覆盖（按MLA，结局 行数/批数）：MLA-65MP-9x9: n/a 6行/3批；MLA-20MP-9x9: n/a 2行/1批；MLA-MER3-7x7: n/a 4行/1批
- 支持：[E09](../../experiments/20260930_corner_2x2_half_table.md)；[E18](../../experiments/20261005_cross_family_e18.md)；[E19](../../experiments/20261007_corner_field_0526_0524_e19.md)；[E20](../../experiments/20261007_residual_structure_e20.md)；[M09](../../experiments/20261012_mer3_disparity_theory_comparison.md)
- 边界：短焦端偏低的原因未定位（实际焦距、入瞳/出瞳放大率等）；不认证任何硬件参数
- 下一步：25mm镜头（0526的25mm F2.8与MER3的25mm F1.4）型号可用于查实际焦距与瞳孔放大率，检验短焦端偏差与MER3缺口中有多少来自主镜头
- 修订 2026-10-12：试点初版以F数匹配推算MLA焦距，状态hypothesis
- 修订 2026-10-12：用户确认6500万线MLA F/2.8；加入Z0对焦修正；状态改为supported_in_scope
