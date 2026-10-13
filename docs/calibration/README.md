# 光场标定研究大本营

**固定仓库：`D:\BBNC\LF_calibration_v2`。固定入口：本文件。**

最后更新：2026-10-13。目标是用统一测量框架组织历史标定资产、验证各环节精度、记录可靠结论与未决问题，支持后续模型深度、实时应用和球面比较。后续任务先读本页，再按对应来源继续，避免依赖某个聊天或临时目录才能恢复工作。

**当前主线：在过往所有可用数据家族上离线横向验证，暂不拍摄新数据。** 1222为方法起点；E17独立测量保留为未来可选项，不是继续研究的前置条件。先读[历史综合讨论](historical_synthesis.md)，再按[覆盖矩阵](coverage_matrix.md)找到实际支持的子集。[旧执行交接](offline_cross_family_handoff.md)保留原目标与方法，不再表示这些任务全部待执行。

**2026-10-09空间标定结论修订：空间标定是光场标定链的关键步骤，已有跨批次、双观察器和独立场景收益支持。0319/0524单列为带安装/成像/观察器问题的旧小面阵实现诊断，不作为空间标定原理或一般作用的反例。** 分块D残差实验、纹理图像＋SL稠密深度二维光度细化、White平场三者分别记账；现有前两类证据不能相互冒充。输入归一化归为基础兼容性排障，光度主线回到平场及其增益/噪声/角域取舍。

**MER3 7×7新硬件支线（至2026-10-12）。** P16Gen2 `MER3-2020-42U3DC` / `MAE26070011`。RAW按7×7格点解码可用（[白场初始化](experiments/20261010_mer3_7x7_white_initial.md)、[多曝光与暗场](experiments/20261010_mer3_7x7_foam_exposure_dark.md)）；20张棋盘（20 ms、0 dB、20 mm格距）中心及抽查9视角180/180组均检出88内角点（[试拍](experiments/20261010_mer3_7x7_checkerboard_trial.md)、[批次](experiments/20261012_mer3_7x7_checkerboard_batch.md)）。中心十字视差随逆距离线性变化（cross 3×3 R²约0.87–0.91），但距离系数实测约1.0–1.2 px·m，条件化名义理论约6.6–7.0 px·m，差距原因未定位（[视差与名义理论](experiments/20261012_mer3_disparity_theory_comparison.md)）。小光圈孔径像中心与白场相位格点是两种不同定义（全场P95差2.83 px），换用前者没有改善棋盘相对几何（[中心核对](experiments/20261012_mer3_centers_geometry_validation.md)、[收光圈](experiments/20261012_mer3_aperture_sweep.md)）；卡片遮挡给出水平方向的角度选择，纵向未验（[遮挡扫动](experiments/20261012_mer3_pupil_mask_sweep.md)）；平场不是表观位移的主要来源（[装配检查](experiments/20261012_mer3_assembly_check_protocol.md)）。尚未求K/D、fieldoffset或公制深度。下一步：当前对焦状态的White和倾斜姿态，然后做中心5视角标定。

日期更新段落与逐批记录见[研究日志](changelog.md)；结构化结论、计数复核与跨硬件视图见[知识登记](registry/README.md)。

## 当前从哪里读

**2026-10-11完成[E46角域纹理联合与真正二维区域留出](experiments/20261011_texture_angular_e46.md)：** 原MAT/LK五批389源帧、25分折、九分支225参数包；固定联合权重方案使五批场景均值改善，1031 19.14→17.82、1222 50.86→48.50、0526_2 24.24→22.73mm，棋盘代价同时报告。J.05改变光度/几何及正则比例，不当单独光度贡献；linear压缩与free的总体接近不当逐点等价。另一编码观察器协议完成16真正象限留出组，双线性无支持节点不排名，poly2四批区域均值受益，但0526最坏点增大。现役包保持原版本，五批之外不填新数值覆盖。

**同日完成[E45角域耦合field与未拟合角步预测](experiments/20261011_angular_field_e45.md)：** 同五批142棋盘/247普通混合场景、冻结参考链，共310拟合；50参数linear在1031/1222/0526_2保住194参数free的大部分深度收益，两个角圈预测方向均有配对收益。quadratic改善二维残差但不统一改善Z，0526压缩有代价；55冻结场模式诊断保留支持范围、奇偶和稳定额外成分。十字core9不能检验混合角域项，0524旧小面阵异常不削弱一般空间标定。

**2026-10-10完成[E44 White局部中心与二维角域几何联合检验](experiments/20261010_mla_local_joint_e44.md)：** 五源24619个合格White格固定5×7局部模板，三幅度实际重提389 RAW、各自重标共200 K/T，并在55个index5/depth3/fov3分折仅用训练几何选择幅度。White空间留出均改善，但固定field态棋盘MAE变化不到0.2mm，未有统一深度升级；实际全幅检测位移能量的65–96%为视图共同分量，求相对位移时抵消。剩余有限响应多数未被低阶field稳定吸收，且半幅/全幅非线性同量级，不宣判物理可辨识性。0524旧小面阵与0526大面阵分开，原数据/现役包未动。

**2026-10-10继续完成[E42整数窗口/连续中心与硬件对应](experiments/20261010_mla_phase_e42.md)、[E43距离/视场整组留出](experiments/20261010_mla_holdouts_e43.md)：** 四窗交叉实验证实同图换窗足以复现0.62–0.86raw px跳变，连续NCC/circle使五源White重复性RMS降低约4–8倍；五新旧组合389 RAW与300 K/T完成，但最终深度没有统一gain。0526两镜头格索引对应不等于White可复用，0524旧小面阵左下异常与大面阵回忆分开。E43固定参考链，55split整段距离/板心半径留出，四批仍保留空间校正收益，同时揭示距离外推代价与尾部。两批只用历史数据，组件/原理/硬件证据均已落盘。

**2026-10-10完成[E41现役组件复用](experiments/20261010_mla_components_e41.md)：** 六种冻结网格组合在同389 RAW上完整比较，并另做350 K/T/1820点包。频谱初值几乎选回同一NCC峰，固定频谱格距与多曝光仅有小幅、跨批不统一的精度变化；与现役及匹配重标控制分开计数。明确可复用的是同目标Python求解组件：25个真实问题速度比中位**3.95倍**，逆解mask不变、最大帧MAE差0.0000127mm。网格/质量/失败诊断和求解组件已接入隔离runner；生产默认与标定包不切换。

**2026-10-10完成[E40微透镜中心改进对照](experiments/20261010_mla_refinement_e40.md)：** White/合成冻结的局部圆弧/受约束网格及全局频谱，五候选同核心9视角重提389 RAW，并做300折内K/T。带halo的径向边缘/稳健拟合整套方法消除裁窗依赖、合成中心误差下降，但真实跨曝光重复性退化；局部网格只拟合A/C时棋盘均值小幅下降，加同一二维field后多数收益消失且部分场景变差，尚无统一替代现役ideal的方案。1031/1222的PnP–SL Z有局部收益，reproj与场景指标存在代价；原生产包不替换。**组件补测见报告第9节：仅加halo保留旧圆拟合使五源窗口变化更大，不能单独并入；频谱周期诊断、逐格质量及同目标Python求解加速可复用，但不称已集成生产。**

**2026-10-10新增[E39平场与MLA联合验证](experiments/20261010_flatfield_lattice_e39.md)：** 五唯一White源143曝光、五批389真实RAW棋盘/场景、214附件输入，12前端及对应K/T重标完成。平场在五源改善留出亮度一致性，并扩大真实场景跟踪覆盖；自由local具有窗口/相位印记，改中心视角需要配套K/T。完整逆响应和宽角域的增益、支持及几何代价分别实算，不用White均匀度替代几何验收，不动生产包。

| 内容 | 唯一持续维护入口或证据位置 |
| --- | --- |
| 本轮统一认识、正反例、逐批对照与讨论问题 | [历史综合讨论](historical_synthesis.md) |
| 原字符纹理板＋SL深度、二维field与本轮简化对照的区别 | [空间标定路线与实际覆盖](spatial_calibration_routes.md) |
| White平场、MLA中心/相位、有效角域与前端对应K/T | [E39真实RAW联合对照](experiments/20261010_flatfield_lattice_e39.md) |
| MLA中心新算法是否优于现役，窗口/曝光/几何/覆盖取舍 | [E40五候选冻结对照](experiments/20261010_mla_refinement_e40.md) |
| 现役NCC/circle组件组合的精度与实际求解加速 | [E41六组合与25个真实计时问题](experiments/20261010_mla_components_e41.md) |
| 整数窗口归因、连续/像素积分中心及硬件跨镜头对应 | [E42反事实与五候选真实RAW](experiments/20261010_mla_phase_e42.md) |
| 固定参考链下field的整段距离/视场半径泛化与训练覆盖 | [E43整组留出](experiments/20261010_mla_holdouts_e43.md) |
| 局部White中心与实际相对二维几何、共同视图移动 | [E44局部模板与训练选择](experiments/20261010_mla_local_joint_e44.md) |
| 各视角是否能共享场、未拟合角步是否可预测 | [E45角域结构与310拟合](experiments/20261011_angular_field_e45.md) |
| 普通图像纹理与角域约束、真正二维区域外推 | [E46两协议结果与覆盖](experiments/20261011_texture_angular_e46.md) |
| 硬件、镜头、焦点、扫描、板身份及用户补充 | [数据家族登记](families.md) |
| 结构化登记：硬件绑定、实验、结果行与原子结论，自动核对数值、头条计数与跨硬件覆盖（已转换空间标定簇、MER3线、参考链簇、前端簇、纹理簇、模型观察器簇、曲线/资产身份簇、LF-only/其他模态簇） | [登记说明](registry/README.md)、[试点报告](registry/pilot_report_20261012.md)、[参考链簇报告](registry/cluster_reference_chain_20261012.md)、[前端簇报告](registry/cluster_frontend_20261012.md)、[纹理簇报告](registry/cluster_texture_20261012.md)、[模型观察器簇报告](registry/cluster_model_observer_20261012.md)、[曲线/资产身份簇报告](registry/cluster_curve_identity_20261012.md)、[LF/其他模态簇报告](registry/cluster_lf_other_modality_20261012.md)、[本轮收口](registry/rollout_review_20261012.md) |
| 各家族哪些环节已检验、缺什么、已有反例 | [覆盖矩阵](coverage_matrix.md)及[结构化索引](coverage_matrix.json) |
| 可用于后续工作的认识、成立范围和下一次检验 | [持续结论](conclusions.md) |
| 下一阶段脑暴、判别实验及Kimi首批执行包 | [后续实验路线与交接](next_experiments.md) |
| 历史执行任务及其边界，当前状态由本页维护 | [全家族离线执行包](offline_cross_family_handoff.md) |
| 首轮真实参考链验证：44帧LF、70帧SL | [1222 PnP–SL实验](experiments/20260930_reference_checks.md) |
| 外参目标对照：像素/三维与深度/位置留出 | [1222外参判别实验](experiments/20260930_extrinsic_objectives.md) |
| 全SL扩展：尺寸/平面、27批外参、名义尺度冲突 | [全数据实验总报告](experiments/20260930_all_sl_datasets.md) |
| 资格清单与冲突分层(A包)：81项分层、观测族、尺度反事实 | [资格清单实验](experiments/20260930_qualification_inventory.md) |
| SL取样敏感性与板/视场残差归因(B包) | [SL取样与残差归因](experiments/20260930_sl_sampling_residuals.md) |
| K/D稳定性与距离趋势(C包)：斜率灵敏度与标定集组成 | [K/D稳定性实验](experiments/20260930_kd_stability.md) |
| 受控2×2输入清单(D包准备)：资产就绪情况与缺口 | [2×2输入清单](experiments/20260930_2x2_input_inventory.md) |
| 角点2×2半表(D阶段一)：prefield/postfield×双参考交叉评价 | [角点半表实验](experiments/20260930_corner_2x2_half_table.md) |
| 模型列(D阶段二)：prefield完整2×2，模型与角点prefield总体MAE接近，field收益有实质支持 | [模型列实验](experiments/20261002_model_2x2_column.md) |
| 模型输出域折内D空间校正：残差两观察器共享，模型自拟合对角6.9mm | [模型D空间校正实验](experiments/20261002_model_dspace_correction.md) |
| 图像域折内field三组对照(严格复核确认)：输出域收益迁移到模型输入端且更大，对角5.7–5.8mm | [图像域field实验](experiments/20261004_image_domain_field.md) |
| pointboard独立场景验证(E13)：校正收益超出棋盘纹理，图像域≈输出域，距离趋势不被field消除 | [pointboard独立场景实验](experiments/20261004_pointboard_independent.md) |
| 参考分歧模式分解(E14)：PnP–SL分歧几乎全是整板级成分(帧间7.79mm+距离趋势−10.4mm/m) | [参考分歧模式实验](experiments/20261004_reference_divergence_modes.md) |
| 球面评价器(E15)：固定外参/仅刚体对齐两口径并列，合成扰动灵敏度已量化 | [球面评价器实验](experiments/20261004_sphere_evaluator.md) |
| 整板距离趋势归因(E16)：简单姿态/位置控制未消除距离关联；焦距/板尺/SL-z三者1%扰动对趋势等价不可辨识 | [距离趋势归因实验](experiments/20261005_distance_trend_attribution.md) |
| 跨家族离线横向验证首批(E18)：26批误差模式总表(距离趋势符号跨家族分裂，不支持单一全局归因)；0526_2角点raw/输出域/图像域对照跑通，图像域6.5–7.1mm优于输出域9.4–9.7mm | [跨家族横向验证实验](experiments/20261005_cross_family_e18.md) |
| 标定链的统一原理、PnP/SL独立性、指标口径 | [统一框架](../calibration_audit_20260925/framework.md) |
| 现有算法/实验积累与结论边界 | [研究地图](../calibration_audit_20260925/research_map.md) |
| 原始D/E、Ubuntu、P16目录与历史审计 | [09/25—26审计总览](../calibration_audit_20260925/README.md) |
| H盘补充、120组F→H对应、文件完整性与板尺度 | [09/30 H盘报告](../calibration_audit_20260925/hdrive_supplement_20260930.md) |
| 当前配置、图像头、场参数与FOV×深度覆盖 | [检查报告](../calibration_audit_20260925/checks.md) |
| 1021户外大板尺寸与旧K来源专项 | [1021来源核查](20251021_sources.md) |
| 版本冲突、撤回结果、路径/副本问题 | [整理登记](../calibration_audit_20260925/cleanup_register.md) |
| 后续实验如何构造及每批适用范围 | [验证设计](../calibration_audit_20260925/next_checks.md) |

家族登记只在`families.md`更新；旧日期目录的`family_register.md`保留跳转。历史审计按检查日期解读，其中的“未知”可能已被家族登记中的后续用户确认解决。

## 2026-10-09新增实验入口

| 实验 | 实际工作 |
|---|---|
| [E24](experiments/20261009_observer_failure_followup_e24.md) | 0319失效尾部拆解、0524共同mask三观察器 |
| [E25](experiments/20261009_historical_corner_expansion_e25.md) | 20批434帧角点、距离留出、r筛查反例、曲线逆解 |
| [E26](experiments/20261009_historical_frontend_checks_e26.md) | White/MLA/曝光、实际输入标签、光度历史资产 |
| [E27](experiments/20261009_historical_intrinsic_models_e27.md) | 28项K/D选择与参考链，区分像素/深度/参数稳定性 |
| [E28](experiments/20261009_deploy_history_validation_e28.md) | Ubuntu五会话418帧条件性留出、20方向参数迁移 |
| [E29](experiments/20261009_sl_native_residual_all_history_e29.md) | 原生SL全历史、S2实现修正、板/视场低阶模板 |
| [E30](experiments/20261009_history_model_batch_e30.md) | V6历史模型列、强度协议及同角域LK9对照 |
| [E31](experiments/20261009_lf_only_angular_checks_e31.md) | 169/64页、宽角覆盖、PSF、固定页内参 |
| [E32](experiments/20261009_historical_forward_curve_check_e32.md) | 正向D残差、逆向Z与失败覆盖的区别 |
| [E33](experiments/20261009_historical_field_asset_identity_e33.md) | 四生产主链逐文件身份、24真实MAT坐标与单位 |
| [E34](experiments/20261009_unclassified_reconciliation_e34.md) | 原未分类根及新增根有界复查，缺项逐条保留 |
| [E35](experiments/20261009_deploy_remaining_sessions_e35.md) | Ubuntu其余命名会话源恢复与额外二维/视差验证 |
| [E36](experiments/20261009_historical_tof_checks_e36.md) | 早期LF–ToF共41对、已配准深度覆盖、固定页间反例 |
| [E37](experiments/20261009_texture_sl_e37.md) | 原字符纹理板44图/57棋盘帧，二维/标量角点场、纹理与联合目标五折、独立纹理LK和旧warp重放 |
| [E38](experiments/20261009_natural_texture_e38.md) | 1031等五批247场景/142棋盘，A/C与二维场联合、221棋盘photo附件、整组场景留出及四方向跨批迁移 |

## 2026-10-10新增实验入口

| 实验 | 实际工作 |
|---|---|
| [E39](experiments/20261010_flatfield_lattice_e39.md) | 五White源143曝光留出与MLA窗口/相位机制；389 RAW×12前端、214编码/相位/顺序附件；400折内K/T、同点角域与增益/覆盖/几何联合评价 |
| [E40](experiments/20261010_mla_refinement_e40.md) | 五源White/合成冻结局部圆弧与受约束网格、全局频谱候选；389 RAW×五前端核心9、250折内A/C/二维field、300 K/T与1560点包复核；窗口问题修复但没有统一几何升级 |
| [E41](experiments/20261010_mla_components_e41.md) | 现役NCC/circle、频谱与多曝光六组合，389 RAW、300曲线/二维field、350 K/T及1820点包；精度小幅分裂；同目标Python求解25问题加速中位3.95倍，1945帧数值回归 |
| [E42](experiments/20261010_mla_phase_e42.md) | 五White源实际四窗反事实、连续/像素积分定位；389 RAW五组合、250训练参数及300 K/T/1560点包；硬件/格/flip/镜头与响应核对；重复性收益与深度不混称 |
| [E43](experiments/20261010_mla_holdouts_e43.md) | 冻结E41 ideal与参考K/T/Z，55split距离/板心半径整组留出、原五折逐值回归；3143点包/12572行，训练覆盖及巨大正Z尾部完整保留 |
| [E44](experiments/20261010_mla_local_joint_e44.md) | 五White源5×7局部中心，三幅度389 RAW/200 K/T；55split训练侧White＋二维几何离散选择、共同视图移动及相对响应自由度诊断；White改善但未有统一深度升级 |

## 当前共识

**2026-10-09更新：** 下列既有共识连同历史报告使用；新证据、旧推论收窄及具体反例统一见[综合讨论](historical_synthesis.md)。20批434帧的多视图角点与V6主链、221帧模型强度诊断、28项K/D模型与参考链、Ubuntu五会话418帧及另外五名册79帧K/D、全历史SL与前端资产已实际计算。覆盖矩阵保留204根、另列46顶层项，按59个工作组组织，不把目录数当独立实验数。高折半相关不能单独预测校正收益；低重投影/稳定K不能替代深度验证。旧S2取样求解和CMOS坏点计数的实现错误已在隔离研究中修正，生产包未替换。

- 主要硬件为6500万9×9与6500万13×13两条线，搭配不同镜头/焦点；0319/0524小面阵及更早未绑定资产继续保留。角域、空间扫描、选视图、分辨率、单位各自记录。
- 0526/0526_2为6500万相机、25/50mm镜头；0604共用0526_2前端且有自己的K/T，但对焦是否变化仍未知。
- **20260916→0924对焦未动：用户已确认。安装可能动过：用户带保留回忆。** 光学状态与安装外参分开。若只整体移动刚性双相机组件，LF–SL相对外参未必变化；若两传感器相对移动，则需重估/验证。机器人手眼是另一个相对关系，不能把“安装动过”笼统解释成全部T一定有效或全部失效。
- 1021户外镜头属于尼康70–200目标200mm主线，精确zoom未知；板格距不再要求用户回忆，继续查保存数据。165有脚本依据，20可能随借用K的对象保留，两者都不能直接升级为实物尺量。
- 1031/1109旧F配置对应的120组原始数据已在H找到，8组中心图核对支持同源；现役配置尚未改盘符，复跑时应显式选择输入映射。
- 此前临时2×2精度表已撤回，不恢复引用。1222已完成E09—E16中的2×2、输出/图像域校正、独立pointboard验证与参考差异分析；结论按各报告最新修订解释，尚非全家族或绝对公制精度验收。
- 家族/处理分支×11项检查与根目录逐条去向见[当前覆盖矩阵](coverage_matrix.md)。根目录、参数副本、日期批次与独立采集分开计数；原96条未分类根的补查见E34，不以模糊的“都有去向”替代真实检查。
- 全SL扩展已完成27批539组配对记录的T目标对照（25批训练K/T留出、2批固定K诊断），以及59个SL来源/处理组的原生棋盘测量。1096条SL可计算记录含副本和处理版本，不等于独立采集数。1025/1126/0414出现历史名义尺度与SL尺寸冲突，不能归为普通精度误差。
- `Dataset/tmp`另外作为1111的参数分支补跑20帧：当前实验观测近乎相同，但历史名义40/10 mm不同。结果索引28行包含这个分支，不是28批独立采集。

## 本轮已经推进到哪里

| 顺序 | 工作 | 当前实际状态 |
| --- | --- | --- |
| 1 | 参考链、K/D、T、SL原生几何 | E27覆盖28索引项、547配对记录；E29覆盖59来源/处理组。参考分歧、名义尺度冲突、取样软件误差分别记录 |
| 2 | 角点/模型与输出域校正 | E24完成反例分解；E25扩至20批434帧及距离留出；E30为同批V6模型列，原始/公共强度诊断口径分开 |
| 3 | LF-only、宽角域与迁移 | E28完成五Ubuntu会话418帧及20方向迁移；E35刷新21命名会话并补五名册79帧K/D与六field协议；E31补169/64页、PSF与固定页内参；E36补41对早期ToF。缺SL并未整族跳过 |
| 4 | 前端、坐标、资产身份与剩余根目录 | E26完成White/MLA/曝光及历史photo检查；E33四主链逐文件配对一致；E34补原未分类根；E37原字符板留出、E38普通图像/角点共享A/C与二维场及跨数据验证已完成，未知身份继续保留 |
| 保留项 | 独立长度、真实球面、物理故障归因 | 当前没有新增观测；E17不执行、不阻塞，生产包不自动替换。已有数据的具体能力边界见综合讨论 |

本页维护当前实际状态；日期报告中的计划作为方法和历史依据。每完成一个实验，更新本页状态和相关家族/结论，并链接具体报告，避免在多个文件里维护不同版本的“下一步”。

## 数据、代码和结果放在哪里

| 类型 | 位置与维护方式 |
| --- | --- |
| 原始图、MPDAT、PCD、大型处理数据 | 保持在D:/BBNC/Dataset、E:/rawdata、H:/原目录及Ubuntu/P16原路径；这里只维护来源链接与样本映射 |
| 生产算法与配置 | 现有`algorithms/`、`pipelines/`、`configs/`；研究检查不悄悄覆盖生产资产 |
| 可复用审计/检查工具 | 现有`scripts/`；本次已有audit/check/preview脚本 |
| 每次实验的命令、输入、指标、结果解释 | 后续写`docs/calibration/experiments/YYYYMMDD_主题.md`，由本页链接；文件按完成的工作创建 |
| 大型中间产物 | 采用独立`tmp/calibration/YYYYMMDD_主题/`或计算机器上的对应输出目录，报告写真实绝对路径；报告引用的小表、summary和图复制到[evidence/](evidence/README.md)（与tmp同相对路径，哈希登记），链接指向副本 |
| 历史盘点与证据 | 继续保留`docs/calibration_audit_20260925/`，不搬动已引用的数GB/TB原始数据 |

日常继续工作应打开本仓库项目；AISecretary不是这项实验的代码或数据主目录。此入口及小报告可随仓库版本管理，原始大数据不因建立大本营而复制进Git。

## 更新记录

按日期的完整记录已移入[研究日志](changelog.md)。
