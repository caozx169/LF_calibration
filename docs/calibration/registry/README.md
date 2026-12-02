# 标定知识登记（试点）

返回 [标定研究大本营](../README.md)。本目录把分散在大本营、家族登记、持续结论、综合讨论和各实验报告中的事实，拆成四层可交叉校验的登记，再由脚本生成视图。**已转换：空间标定簇（SF）、MER3 7×7新硬件线（MR）、参考链/K-D/外参簇（RC）、前端/White/MLA簇（FE）、纹理/光度簇（TX）、模型观察器簇（MO）、曲线/资产身份簇（CI）、LF-only/其他模态簇（LM），以及跨硬件派生检查X-01（名义模型）、X-02（镜头指纹）、X-03（中心定义）、X-04（SR-01独立判据）。** 登记覆盖E01–E47与M01–M09；M10–M17、E48与W01尚未登记，MER3在10/12之后的装配与光圈结论（M14–M17）只在报告、实验索引和覆盖矩阵里。E17仍为未执行的未来可选项。登记不替代原报告，也不自动改写历史结论。

转换报告：[试点（SF/MR）](pilot_report_20261012.md)、[参考链簇（RC）](cluster_reference_chain_20261012.md)、[前端簇（FE）](cluster_frontend_20261012.md)、[纹理簇（TX）](cluster_texture_20261012.md)、[模型观察器簇（MO）](cluster_model_observer_20261012.md)、[曲线/资产身份簇（CI）](cluster_curve_identity_20261012.md)、[LF-only/其他模态簇（LM）](cluster_lf_other_modality_20261012.md)。[转换收口](rollout_review_20261012.md)汇总覆盖、跨硬件认识与已执行的变更（KI-09/10补注、证据版本化、大本营瘦身）。

## 四层登记

| 文件 | 内容 | 一行是什么 |
|---|---|---|
| [hardware.yaml](hardware.yaml) | 相机、MLA、主镜头组件及规格来源 | 一个物理组件 |
| [datasets.yaml](datasets.yaml) | 采集批次/会话：硬件绑定（逐项证据等级）、光学状态、板、采集设置 | 一次采集或一个会话 |
| [evidence.yaml](evidence.yaml) | 实验：报告、输出目录、观察器、参考、留出设计、修订记录 | 一个实验（E编号沿用；MER3报告为M01–M09） |
| [results.yaml](results.yaml) | 结果行：报告写出的数值＋指向实验输出的取数规则 | 某实验在某批上的一组数 |
| [claims.yaml](claims.yaml) | 原子结论、范围规则（SR）、已登记文档问题（KI） | 一个可检验陈述 |

生成视图（勿手改）：[views/claims.md](views/claims.md) 结论卡片、[views/cross_hardware_spatial_field.md](views/cross_hardware_spatial_field.md) 空间标定×硬件、[views/transfer_matrix.md](views/transfer_matrix.md) 跨会话迁移、[views/cross_hardware_nominal.md](views/cross_hardware_nominal.md) 名义模型核对、[views/reference_chain_by_hardware.md](views/reference_chain_by_hardware.md) 参考链×硬件、[views/lens_fingerprint.md](views/lens_fingerprint.md) 镜头指纹、[views/frontend_candidates.md](views/frontend_candidates.md) MLA中心候选×批次、[views/texture_tradeoffs.md](views/texture_tradeoffs.md) 纹理联合与区域留出、[views/validation.md](views/validation.md) 校验结果（另有 validation.json）。

## 词表

**硬件绑定证据等级**（沿用 families.md 的区分）：

| 等级 | 含义 |
|---|---|
| user_confirmed | 用户明确确认 |
| user_recollection | 用户带保留的回忆 |
| file_verified | 文件元数据/序列号/图像可辨标识直接核对 |
| historical_config | 历史配置或文档记载，未独立核对 |
| fingerprint | 数据尺寸/格点与某硬件一致；**不是身份证明** |
| unknown / conflict | 未知 / 来源冲突 |

**结论状态**：supported（登记范围内直接支持、无未解释反例）、supported_in_scope（支持但范围受限或有受规则约束的反例）、mixed（方向依家族/协议而异）、hypothesis（待检验）、not_identifiable（现有数据不可辨识）、open（尚未检验）、withdrawn（撤回，保留记录）。

**结果结局**（视图中）：+ field更好且名义帧级p<0.05；− 显著变差；ns 未检出差异；↓/↑ 只有方向、无检验；n/a 该行不是raw/field对照。名义p未做多重校正，批次也不全独立。

## 校验内容

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe -X utf8 scripts/calibration_validation/registry_check.py
```

- **V1 结构**：ID唯一；硬件/批次/证据/规则引用可解析；报告存在；E编号的报告路径与 coverage_matrix.json 一致；workgroup 存在于覆盖矩阵；统计 docs/calibration 指向未版本化 tmp/ 的链接数。另查：evidence 的 `generated_tables` 生成脚本存在；结果行的 `report_table` 已在其实验的 `generated_tables` 中声明；头条计数文字写“登记派生”时必须带 `derived_by`。
- **V2 数值**：按 results.yaml 的取数规则重读实验输出，把报告数值按其书写精度比较（`11.73` 容差0.005；`6.1e-5` 容差0.05e-5；`0.27–0.35` 为区间）。状态：verified（与报告正文人工书写值一致）/ verified_generated_table（至少一个reported取自脚本自动写出的表，如E30的tables.md；一致只说明生成器与源一致，不是人工转录核对，2026-10-13起单列）/ verified_double_rounding（只在先取多一位再取整时一致，误差≤末位0.55单位，单列不算错误）/ mismatch / source_problem / source_only（只从源导入）/ unverified_report_only（尚无机器可读源）。
- **V3 文档问题**：claims.yaml 的 known_issues 用固定文本判断是否仍存在，修好后自动变为 resolved。
- **V4 硬件覆盖**：每条结论的结果行按 MLA 分组统计结局。
- **V5 范围规则**：列出受 SR 规则约束的结果行及其结局。
- **头条计数**：claims.yaml 的 count_checks 用结果行重算“20/22”之类的计数（where 过滤池、numerator 判定命中），与报告写法比较。
- **派生字段**：结果行可用 derive 由源字段计算（如 E16 的趋势变化量 = 扰动后斜率 − 基线斜率），再与报告值比较。
- **取数扩展**：`records`/`fields`数字路径可索引数组（如`K.0.0`），键中的字面点用`\.`；`aggregate`支持mean/median/min/max/sum，字段的`agg`另支持len以核对列表计数。头条计数的`sum_fields: {numerator: scored, denominator: requested}`按批相加重算帧级覆盖，避免把批次数当帧数。
- [模型×硬件视图](views/model_observers.md)：原loader、共同p99.9与严格同点模型/LK9三种比较分列。
- [曲线与资产身份视图](views/curve_asset_identity.md)：前向D、逆解覆盖与指定源身份并列；`agg: exists`每次重读可选coef键是否存在，不沿用登记时的快照。
- [LF与其他模态视图](views/lf_other_modalities.md)：各图域保留自己的像素单位；未证实的硬件保持unknown。

脚本只写 views/，不改原始数据、生产资产或任何报告。`--strict` 时 V2 mismatch 也返回非零。它校验登记一致性与转录，不认证物理精度。

## 维护规则

1. 新实验先写报告，再在 evidence.yaml 登记；关键数值进 results.yaml 并尽量给 check 取数规则。
2. 结论变化改 claims.yaml 的 status 并追加 revisions，不删旧记录；撤回用 withdrawn。2026-11-16起，报告正文里的错误说法原位替换为现行说法，原文存档在[错题本](../errata.md)；known_issues 的匹配规则随之改为检查改正后的正文。
3. 排除某些批次时写成 scope_rules：判据、记录日期、与结果先后关系、可检验方式。
4. 发现文档表述过期或不一致，登记到 known_issues；修正原文后重跑脚本确认 resolved。
5. 生成视图不手改；README/结论类正文需要的表格逐步改为引用视图。
