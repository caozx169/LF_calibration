# 标定实验索引

[返回研究大本营](../README.md)

**路径对照：** 2026-10-13起，报告中记录的`tmp/calibration/…`、`tmp/mer3_7x7_…`产物位于`runs/`下同名路径，其余`tmp/…`临时目录位于`scratch/`。报告原文保留记录时的路径；脚本通过`configs.contracts.resolve_runtime_path`自动换算。

| 实验 | 日期 | 报告 | 主题 |
| --- | --- | --- | --- |
| E01 | 2026-09-30 | [报告](20260930_reference_checks.md) | 首轮真实参考链验证：44帧LF、70帧SL |
| E02 | 2026-09-30 | [报告](20260930_reference_checks.md) | 首轮真实参考链验证：44帧LF、70帧SL |
| E03 | 2026-09-30 | [报告](20260930_extrinsic_objectives.md) | 外参目标对照：像素/三维与深度/位置留出 |
| E04 | 2026-09-30 | [报告](20260930_all_sl_datasets.md) | 全SL扩展：尺寸/平面、27批外参、名义尺度冲突 |
| E05 | 2026-09-30 | [报告](20260930_all_sl_datasets.md) | 全SL扩展：尺寸/平面、27批外参、名义尺度冲突 |
| E06 | 2026-09-30 | [报告](20260930_qualification_inventory.md) | 资格清单与冲突分层(A包)：81项分层、观测族、尺度反事实 |
| E07 | 2026-09-30 | [报告](20260930_sl_sampling_residuals.md) | SL取样敏感性与板/视场残差归因(B包) |
| E08 | 2026-09-30 | [报告](20260930_kd_stability.md) | K/D稳定性与距离趋势(C包)：斜率灵敏度与标定集组成 |
| E09 | 2026-09-30 | [报告](20260930_corner_2x2_half_table.md) | 角点2×2半表(D阶段一)：prefield/postfield×双参考交叉评价 |
| E10 | 2026-10-02 | [报告](20261002_model_2x2_column.md) | 模型列(D阶段二)：prefield完整2×2，模型与角点prefield总体MAE接近，field收益有实质支持 |
| E11 | 2026-10-02 | [报告](20261002_model_dspace_correction.md) | 模型输出域折内D空间校正：残差两观察器共享，模型自拟合对角6.9mm |
| E12 | 2026-10-04 | [报告](20261004_image_domain_field.md) | 图像域折内field三组对照(严格复核确认)：输出域收益迁移到模型输入端且更大，对角5.7–5.8mm |
| E13 | 2026-10-04 | [报告](20261004_pointboard_independent.md) | pointboard独立场景验证(E13)：校正收益超出棋盘纹理，图像域≈输出域，距离趋势不被field消除 |
| E14 | 2026-10-04 | [报告](20261004_reference_divergence_modes.md) | 参考分歧模式分解(E14)：PnP–SL分歧几乎全是整板级成分(帧间7.79mm+距离趋势−10.4mm/m) |
| E15 | 2026-10-04 | [报告](20261004_sphere_evaluator.md) | 球面评价器(E15)：固定外参/仅刚体对齐两口径并列，合成扰动灵敏度已量化 |
| E16 | 2026-10-05 | [报告](20261005_distance_trend_attribution.md) | 整板距离趋势归因(E16)：简单姿态/位置控制未消除距离关联；焦距/板尺/SL-z三者1%扰动对趋势等价不可辨识 |
| E17 | 2026-10-05 | [报告](../next_experiments.md) | 独立长跨距与轴向位移补测（未来可选，未执行） |
| E18 | 2026-10-05 | [报告](20261005_cross_family_e18.md) | 跨家族离线横向验证首批(E18)：26批误差模式总表(距离趋势符号跨家族分裂，不支持单一全局归因)；0526_2角点raw/输出域/图像域对照跑通，图像域6.5–7.1mm优于输出域9.4–9.7mm |
| E19 | 2026-10-07 | [报告](20261007_corner_field_0526_0524_e19.md) | 输出域折内D空间校正扩展到0526与0524 |
| E20 | 2026-10-07 | [报告](20261007_residual_structure_e20.md) | 四家族视差残差结构直接比较 |
| E21 | 2026-10-07 | [报告](20261007_frontend_line_e21.md) | 0524 vs 0526_2前端线首个切片（White/MLA、中心K/D、光度细化、EPI） |
| E22 | 2026-10-07 | [报告](20261007_coverage_extension_e22.md) | 覆盖扩展：可追溯锚点、SL-only与采样语义 |
| E23 | 2026-10-08 | [报告](20261008_detect_family_chain_e23.md) | 检测源家族链接入0319/0903（先记预测再看收益） |
| E24 | 2026-10-09 | [报告](20261009_observer_failure_followup_e24.md) | 0319失效尾部拆解、0524共同mask三观察器 |
| E25 | 2026-10-09 | [报告](20261009_historical_corner_expansion_e25.md) | 20批434帧角点、距离留出、r筛查反例、曲线逆解 |
| E26 | 2026-10-09 | [报告](20261009_historical_frontend_checks_e26.md) | White/MLA/曝光、实际输入标签、光度历史资产 |
| E27 | 2026-10-09 | [报告](20261009_historical_intrinsic_models_e27.md) | 28项K/D选择与参考链，区分像素/深度/参数稳定性 |
| E28 | 2026-10-09 | [报告](20261009_deploy_history_validation_e28.md) | Ubuntu五会话418帧条件性留出、20方向参数迁移 |
| E29 | 2026-10-09 | [报告](20261009_sl_native_residual_all_history_e29.md) | 原生SL全历史、S2实现修正、板/视场低阶模板 |
| E30 | 2026-10-09 | [报告](20261009_history_model_batch_e30.md) | V6历史模型列、强度协议及同角域LK9对照 |
| E31 | 2026-10-09 | [报告](20261009_lf_only_angular_checks_e31.md) | 169/64页、宽角覆盖、PSF、固定页内参 |
| E32 | 2026-10-09 | [报告](20261009_historical_forward_curve_check_e32.md) | 正向D残差、逆向Z与失败覆盖的区别 |
| E33 | 2026-10-09 | [报告](20261009_historical_field_asset_identity_e33.md) | 四生产主链逐文件身份、24真实MAT坐标与单位 |
| E34 | 2026-10-09 | [报告](20261009_unclassified_reconciliation_e34.md) | 原未分类根及新增根有界复查，缺项逐条保留 |
| E35 | 2026-10-09 | [报告](20261009_deploy_remaining_sessions_e35.md) | Ubuntu其余命名会话源恢复与额外二维/视差验证 |
| E36 | 2026-10-09 | [报告](20261009_historical_tof_checks_e36.md) | 早期LF–ToF共41对、已配准深度覆盖、固定页间反例 |
| E37 | 2026-10-09 | [报告](20261009_texture_sl_e37.md) | 原字符纹理板44图/57棋盘帧，二维/标量角点场、纹理与联合目标五折、独立纹理LK和旧warp重放 |
| E38 | 2026-10-09 | [报告](20261009_natural_texture_e38.md) | 1031等五批247场景/142棋盘，A/C与二维场联合、221棋盘photo附件、整组场景留出及四方向跨批迁移 |
| E39 | 2026-10-10 | [报告](20261010_flatfield_lattice_e39.md) | 五White源143曝光留出与MLA窗口/相位机制；389 RAW×12前端、214编码/相位/顺序附件；400折内K/T、同点角域与增益/覆盖/几何联合评价 |
| E40 | 2026-10-10 | [报告](20261010_mla_refinement_e40.md) | 五源White/合成冻结局部圆弧与受约束网格、全局频谱候选；389 RAW×五前端核心9、250折内A/C/二维field、300 K/T与1560点包复核；窗口问题修复但没有统一几何升级 |
| E41 | 2026-10-10 | [报告](20261010_mla_components_e41.md) | 现役NCC/circle、频谱与多曝光六组合，389 RAW、300曲线/二维field、350 K/T及1820点包；精度小幅分裂；同目标Python求解25问题加速中位3.95倍，1945帧数值回归 |
| E42 | 2026-10-10 | [报告](20261010_mla_phase_e42.md) | 五White源实际四窗反事实、连续/像素积分定位；389 RAW五组合、250训练参数及300 K/T/1560点包；硬件/格/flip/镜头与响应核对；重复性收益与深度不混称 |
| E43 | 2026-10-10 | [报告](20261010_mla_holdouts_e43.md) | 冻结E41 ideal与参考K/T/Z，55split距离/板心半径整组留出、原五折逐值回归；3143点包/12572行，训练覆盖及巨大正Z尾部完整保留 |
| E44 | 2026-10-10 | [报告](20261010_mla_local_joint_e44.md) | 五White源5×7局部中心，三幅度389 RAW/200 K/T；55split训练侧White＋二维几何离散选择、共同视图移动及相对响应自由度诊断；White改善但未有统一深度升级 |
| E45 | 2026-10-11 | [报告](20261011_angular_field_e45.md) | 各视角是否能共享场、未拟合角步是否可预测 |
| E46 | 2026-10-11 | [报告](20261011_texture_angular_e46.md) | 普通图像纹理与角域约束、真正二维区域外推 |
| E47 | 2026-10-12 | [报告](20261012_mask_vignetting_e47.md) | 0526“坏点”的位置检查：渐晕区微像间隙未受光像素 |
| M01 | 2026-10-10 | [报告](20261010_mer3_7x7_white_initial.md) | MER3 首张白场RAW与格点初始化 |
| M02 | 2026-10-10 | [报告](20261010_mer3_7x7_foam_exposure_dark.md) | MER3 泡沫白场9档多曝光与盖帽暗场 |
| M03 | 2026-10-10 | [报告](20261010_mer3_7x7_checkerboard_trial.md) | MER3 棋盘试拍与49视图角点检测 |
| M04 | 2026-10-12 | [报告](20261012_mer3_7x7_checkerboard_batch.md) | MER3 20张棋盘批次检查 |
| M05 | 2026-10-12 | [报告](20261012_mer3_assembly_check_protocol.md) | MER3 不拆机装配检查协议与已有数据检查 |
| M06 | 2026-10-12 | [报告](20261012_mer3_aperture_sweep.md) | MER3 7档逐次收光圈白场 |
| M07 | 2026-10-12 | [报告](20261012_mer3_pupil_mask_sweep.md) | MER3 卡片横向扫动角度响应 |
| M08 | 2026-10-12 | [报告](20261012_mer3_centers_geometry_validation.md) | MER3 小光圈中心核对与中心十字几何检查 |
| M09 | 2026-10-12 | [报告](20261012_mer3_disparity_theory_comparison.md) | MER3 中心十字视差与名义理论曲线 |

## 原大本营导航表

| 内容 | 唯一持续维护入口或证据位置 |
| --- | --- |
| 本轮统一认识、正反例、逐批对照与讨论问题 | [历史综合讨论](../historical_synthesis.md) |
| 原字符纹理板＋SL深度、二维field与本轮简化对照的区别 | [空间标定路线与实际覆盖](../spatial_calibration_routes.md) |
| White平场、MLA中心/相位、有效角域与前端对应K/T | [E39真实RAW联合对照](20261010_flatfield_lattice_e39.md) |
| MLA中心新算法是否优于现役，窗口/曝光/几何/覆盖取舍 | [E40五候选冻结对照](20261010_mla_refinement_e40.md) |
| 现役NCC/circle组件组合的精度与实际求解加速 | [E41六组合与25个真实计时问题](20261010_mla_components_e41.md) |
| 整数窗口归因、连续/像素积分中心及硬件跨镜头对应 | [E42反事实与五候选真实RAW](20261010_mla_phase_e42.md) |
| 固定参考链下field的整段距离/视场半径泛化与训练覆盖 | [E43整组留出](20261010_mla_holdouts_e43.md) |
| 局部White中心与实际相对二维几何、共同视图移动 | [E44局部模板与训练选择](20261010_mla_local_joint_e44.md) |
| 各视角是否能共享场、未拟合角步是否可预测 | [E45角域结构与310拟合](20261011_angular_field_e45.md) |
| 普通图像纹理与角域约束、真正二维区域外推 | [E46两协议结果与覆盖](20261011_texture_angular_e46.md) |
| 硬件、镜头、焦点、扫描、板身份及用户补充 | [数据家族登记](../families.md) |
| 结构化登记：硬件绑定、实验、结果行与原子结论，自动核对数值、头条计数与跨硬件覆盖（已转换空间标定簇、MER3线、参考链簇、前端簇、纹理簇、模型观察器簇、曲线/资产身份簇、LF-only/其他模态簇） | [登记说明](../registry/README.md)、[试点报告](../registry/pilot_report_20261012.md)、[参考链簇报告](../registry/cluster_reference_chain_20261012.md)、[前端簇报告](../registry/cluster_frontend_20261012.md)、[纹理簇报告](../registry/cluster_texture_20261012.md)、[模型观察器簇报告](../registry/cluster_model_observer_20261012.md)、[曲线/资产身份簇报告](../registry/cluster_curve_identity_20261012.md)、[LF/其他模态簇报告](../registry/cluster_lf_other_modality_20261012.md)、[本轮收口](../registry/rollout_review_20261012.md) |
| 各家族哪些环节已检验、缺什么、已有反例 | [覆盖矩阵](../coverage_matrix.md)及[结构化索引](../coverage_matrix.json) |
| 可用于后续工作的认识、成立范围和下一次检验 | [持续结论](../conclusions.md) |
| 下一阶段脑暴、判别实验及Kimi首批执行包 | [后续实验路线与交接](../next_experiments.md) |
| 历史执行任务及其边界，当前状态由本页维护 | [全家族离线执行包](../offline_cross_family_handoff.md) |
| 首轮真实参考链验证：44帧LF、70帧SL | [1222 PnP–SL实验](20260930_reference_checks.md) |
| 外参目标对照：像素/三维与深度/位置留出 | [1222外参判别实验](20260930_extrinsic_objectives.md) |
| 全SL扩展：尺寸/平面、27批外参、名义尺度冲突 | [全数据实验总报告](20260930_all_sl_datasets.md) |
| 资格清单与冲突分层(A包)：81项分层、观测族、尺度反事实 | [资格清单实验](20260930_qualification_inventory.md) |
| SL取样敏感性与板/视场残差归因(B包) | [SL取样与残差归因](20260930_sl_sampling_residuals.md) |
| K/D稳定性与距离趋势(C包)：斜率灵敏度与标定集组成 | [K/D稳定性实验](20260930_kd_stability.md) |
| 受控2×2输入清单(D包准备)：资产就绪情况与缺口 | [2×2输入清单](20260930_2x2_input_inventory.md) |
| 角点2×2半表(D阶段一)：prefield/postfield×双参考交叉评价 | [角点半表实验](20260930_corner_2x2_half_table.md) |
| 模型列(D阶段二)：prefield完整2×2，模型与角点prefield总体MAE接近，field收益有实质支持 | [模型列实验](20261002_model_2x2_column.md) |
| 模型输出域折内D空间校正：残差两观察器共享，模型自拟合对角6.9mm | [模型D空间校正实验](20261002_model_dspace_correction.md) |
| 图像域折内field三组对照(严格复核确认)：输出域收益迁移到模型输入端且更大，对角5.7–5.8mm | [图像域field实验](20261004_image_domain_field.md) |
| pointboard独立场景验证(E13)：校正收益超出棋盘纹理，图像域≈输出域，距离趋势不被field消除 | [pointboard独立场景实验](20261004_pointboard_independent.md) |
| 参考分歧模式分解(E14)：PnP–SL分歧几乎全是整板级成分(帧间7.79mm+距离趋势−10.4mm/m) | [参考分歧模式实验](20261004_reference_divergence_modes.md) |
| 球面评价器(E15)：固定外参/仅刚体对齐两口径并列，合成扰动灵敏度已量化 | [球面评价器实验](20261004_sphere_evaluator.md) |
| 整板距离趋势归因(E16)：简单姿态/位置控制未消除距离关联；焦距/板尺/SL-z三者1%扰动对趋势等价不可辨识 | [距离趋势归因实验](20261005_distance_trend_attribution.md) |
| 跨家族离线横向验证首批(E18)：26批误差模式总表(距离趋势符号跨家族分裂，不支持单一全局归因)；0526_2角点raw/输出域/图像域对照跑通，图像域6.5–7.1mm优于输出域9.4–9.7mm | [跨家族横向验证实验](20261005_cross_family_e18.md) |
| 标定链的统一原理、PnP/SL独立性、指标口径 | [统一框架](../audits/20260925/framework.md) |
| 现有算法/实验积累与结论边界 | [研究地图](../audits/20260925/research_map.md) |
| 原始D/E、Ubuntu、P16目录与历史审计 | [09/25—26审计总览](../audits/20260925/README.md) |
| H盘补充、120组F→H对应、文件完整性与板尺度 | [09/30 H盘报告](../audits/20260925/hdrive_supplement_20260930.md) |
| 当前配置、图像头、场参数与FOV×深度覆盖 | [检查报告](../audits/20260925/checks.md) |
| 1021户外大板尺寸与旧K来源专项 | [1021来源核查](../20251021_sources.md) |
| 版本冲突、撤回结果、路径/副本问题 | [整理登记](../audits/20260925/cleanup_register.md) |
| 后续实验如何构造及每批适用范围 | [验证设计](../audits/20260925/next_checks.md) |

家族登记只在`families.md`更新；旧日期目录的`family_register.md`保留跳转。历史审计按检查日期解读，其中的“未知”可能已被家族登记中的后续用户确认解决。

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
| 大型中间产物 | 采用独立`runs/calibration/YYYYMMDD_主题/`或计算机器上的对应输出目录，报告写真实绝对路径；报告引用的小表、summary和图复制到[evidence/](../evidence/README.md)（与tmp同相对路径，哈希登记），链接指向副本 |
| 历史盘点与证据 | 继续保留`docs/calibration/audits/20260925/`，不搬动已引用的数GB/TB原始数据 |

日常继续工作应打开本仓库项目；AISecretary不是这项实验的代码或数据主目录。此入口及小报告可随仓库版本管理，原始大数据不因建立大本营而复制进Git。
