# Deploy标定家族、调焦与手眼更新的区分

2026-09-26，只读核对 `/home/caozx/LFdisp_deploy` 的现存session metadata、K/D/field/coef/handeye结果、git纠错记录，并目视6张**已存在的**中心视图。没有连接相机/机械臂、推理、重新提取视图或重拟合。机器可读结果为`deploy_families.json`；原始15个有内容/有变换的家族分支逐项保留source路径与行号。空初始化session和纯结果容器沿用上一轮inventory，不能当作新的调焦事件。

## 本次应采用的事实层次

用户新说明优先保留：六月至八月既有调焦后重标定，也有只改相机/机械臂外参后的重标定。P16旧0806和1222使用同一camera/MLA/105mm主镜头但调过焦；0916/0924属于同样硬件背景且有调焦历史，但两日期间准确关系未定，**不自动合并焦点状态**。机械臂15mm、12×9格板主要用于LF；机械臂25mm、12×9格板用于RealSense，用户称LF未拍该机械臂25mm板。

本文将三件事分别记录：

1. **做过什么计算/切过什么资产**：由明确source/result证据确认。
2. **物理是否调焦或更换镜头**：需要操作记录/用户记忆，不能由文件名或系数变化唯一推断。
3. **拍的究竟是哪块板**：保留`reported_square_mm`、物理板身份和夹持方式；不把相同尺寸当成相同板，不把`11×8 inner corners`误当成`11×8格`。这类普通棋盘对应12×9格。

## 逐分支的改动类别与资产来源

| 数据/事件 | 能确认的计算/资产变化 | Hand-eye情况 | 调焦结论 |
|---|---|---|---|
| 0620/0625 Piper手眼 | legacy K/D重估及PnP几何；legacy JSON合并列两个source session | 保存Piper手眼变换 | 无物理焦点日志；旧JSON created_at早于其中一个source日期，迁移source记录不能冒充原始不可变时间证据 |
| 0701 Piper板 | 同批有provided旧K与reestimated K版本、后来做board-branch处理 | 有手眼求解 | 重估K不等于调焦，物理原因unknown |
| 0703/0704 camera-only大板 | 两批分别重估K/D；field/geometry coef重拟合；后续cross5支持重跑；V6 modelcoef另拟 | K结果明确**不含handeye transform** | 是光学/几何重标定计算；没有证据证明两天之间调过焦，也不据K近似相等宣布完全同焦点 |
| 0704白板30帧 | 有mean white、MLA center/lattice、badmask产物 | 无手眼 | 白板/MLA计算独立于调焦，canonical推广状态未证明 |
| 0709 Piper20mm框板 | 重估K/D、PnP field、modelcoef与跨session对照 | 有Piper手眼及分支分析 | 同时做过光学与外参计算；调焦原因unknown |
| 0811采集→0812 refocus | source目录明确`lf_calibration_refocus_20260812`；K66、field68、V5 modelcoef69样本 | 随后手眼使用该K，74姿态 | 可标为**文档/产物命名的refocus重标定家族**；没有记录镜头环位置/圈数，不能还原具体焦距 |
| **0812晚11姿态recalib** | K/D `source=provided`，与上述重估K/D数值完全一致；该session未发现新field拟合 | **重新求手眼** | 明确的“固定光学K/D、更新手眼”实例，不能数成一个新调焦家族 |
| **0824 20:50 holegrid_fix** | K/D与0812完全一致，结果`derived_from`明确来自0812 handeye | **修正外参**，记录约0.0698°、平移[5.187,0.843,0]mm | 只改外参的直接实例，不是调焦/新field |
| 0824 21:06 replay11帧 | K/D重新估计；另存prefield几何coef；未找到此run新field拟合 | 同时重算手眼 | 不能叫only-handeye；但K变化也不能证明镜头被动过 |
| 0824 corrected12帧 | 固定0824 K，分别无field/用0812 field拟几何coef | 使用既有handeye/K来源 | 是配准/观测定义对照，没有独立调焦记录 |
| 0825 XY/yaw与XYZ扫描 | 复用资产、做field on/off及格距验证 | 机器人位姿用于采集/角点引导 | 验证数据，不是新的光学标定或焦点事件 |
| 0916 105mm21帧 | standalone大板新K、17帧field、21帧V6 modelcoef；沿用existing光学提取资产路径 | 该K文件明确不含handeye；manifest另保留0824手眼 | 与此前数值光学家族明显不同，但“何时怎么调焦”不由a/K唯一决定 |
| 0924 P16 LF/SL双板 | 两相机候选外参求解；当时depth/射线加载0916资产副本 | 是**SL→LF跨相机外参**，不是机器人handeye | 资产沿用与物理同焦点是两回事。用户未确认0916→0924是否再调焦，保持分开 |

源码中也有同样边界：`docs/workflows/calibration_workflow.md:34-41`将camera/arm mounting→handeye、focus/MLA/extraction→相关K/optics/geometry、white illumination→lf_optics、depth model→modelcoef分别列出。

## K/D与两种coef不能混在一起比较

以下是**现存结果参数**，不是新的精度评价。geometry列统一取cross5 PnP field的runtime `d=a/Z+c,b=0`，model列另列神经网络输出拟合，不能跨列把差异解释成对焦。

| source | fx / fy（像素） | geometry a / c | model a / c | 关键差异 |
|---|---:|---:|---:|---|
| 0703 corrected25mm | 1913.904 / 1914.338 | 3384.192 / −3.545914 | V6:3480.169 / −3.665932 | 143有效field样本 |
| 0704 corrected25mm | 1913.841 / 1914.116 | 3241.221 / −3.362640 | V6:3439.764 / −3.600255 | 95有效field样本 |
| 0709 recorded20mm | 1911.238 / 1910.178 | 3548.023 / −3.764190 | 分支结果见JSON | 不同板/位姿和PnP参考 |
| 0811→0812 refocus15mm | 1927.898 / 1927.176 | 3500.542 / −4.162956 | **V5**:3745.035 / −4.483179 | 模型已由V6评价分支变为V5，不可与上行model a直接解释焦点 |
| 0824 replay15mm | 1931.925 / 1931.009 | **prefield全角点**3501.769 / −4.073843 | 未发现此run独立新modelcoef | 该geometry估计器与上列中心field联合拟合不同，故明确标prefield，不能当完全同口径 |
| 0916 reported25mm | 4151.908 / 4154.928 | 15271.993 / −7.935117 | V6:15940.278 / −8.313801 | D=0选择，深度范围约1.6–2.2m；不直接与0.5–1.5m旧家族合并 |

三个能阻止错误归因的现存对照：

- **同批0703 raw、只纠正20→25mm尺度，a就从2707.353464150变3384.191961463，恰为1.25倍**；c几乎不变。证据为git `571cebf754e8913318312cadad8afb3f1effdfdd` 的STATUS差异。这是参考尺度变化，不是重新拍摄或调焦。
- 在当前同cross5/b=0定义下，0703与0704的fx只差约**0.0033%**，geometry a却差约**4.411%**。数据覆盖、K/D、参考深度、field gauge/拟合都可能影响结果；它既不能证明调焦，也不能仅靠K接近证明同焦点。
- 0824 corrected的同12张原图、同K，无field与0812 field两次几何拟合给a3801.665与3777.979、c−4.651175与−4.629273；变更的是预处理/角点观测，不是两次物理调焦。来源JSON的`preprocess.apply_existing_field_offset`分别false/true。

此外0812→0824 replay fx变化约0.209%，是“重新估出了不同参数”的证据；没有镜头操作记录时不能将它唯一解释成焦点移动。反过来，调焦也可能不在K中显著显现而主要改变光场视差零点/有效映射，所以也不能拿K近似不变排除调焦。

## 光学白板/MLA来源与handeye来源是两条线

大部分历史几何结果的`asset_dir`都指向逻辑路径`assets/rigs/20260526_2/online_assets`，field种子多数指`field_calibration_photometric.mat`；canonical `lf_optics`列有slope_map、full_img_mask、mla_centers_ideal/local和stage configs。这只说明**路径复用**，不证明六月到九月这些文件始终相同，也不证明它们与每次物理焦点变化同步重标定。

已能落地到源数据的白板分支是0704_2030的30帧及其white-lattice产物；P16旧0807则有另一套27帧白板产生的独立`no_flip_20260807/lf_optics`。不能因二者同属LF相机就合并。0916的K/field/modelcoef明确新拟合，但没有看到该0916 session自带新white/MLA采集或新white拟合链；应写“使用既存光学路径，历史内容版本待定位”，而非断言那时没调焦或无需更新。

当前manifest还保留0824 handeye/中心K和0916 LF-specific K/field/modelcoef两种路由。此前盘点已记录V5运行默认与0916 V6 modelcoef来源不一致。这里不再用那条链的临时数字判断focus，只保留可核验来源。

## 25mm记录与用户的机械臂板身份并不必然冲突

这次逐张读取了所有相关raw JSON的机器人字段，并看了6张既有中心预览：

| 批次 | raw metadata机器人字段 | 图像观察 | `reported_square_mm`与实体身份 |
|---|---|---|---|
| 0703 | 155/155无piper/flexiv/arm | 较大无金属框DFvision白板，放在支架/物体上；0703_077能看清支撑夹具，未见机械臂夹持 | 算法记录25mm；字样Q12-34…部分被遮。不能独立确认具体序列号/尺量值 |
| 0704 | 100/100无机器人字段 | 同类大白板；0704_050立在DFvision纸箱等物体上，没有机械臂连接 | 算法记录25mm；独立身份与0703是否同一实体仍不由外观唯一证明 |
| 0709 | 100/100含Piper pose | 小金属框棋盘位于Piper末端，画面/metadata一致 | recorded20mm的旧Piper板；不能套成当前Flexiv15mm/RealSense25mm两块板 |
| 0916 | 21/21无机器人字段 | **完整可读`DFvision Q12-340-25`**，大无框独立板，放在物体前，未见机器人夹持 | reported25mm并有印刷型号支持；这是standalone板证据，不能因为user说LF没拍机械臂25板就直接判metadata错 |

预览均按原文件复制，未做模型推理或新标定：`0703_center.png`、`0703_077_center.png`、`0704_center.png`、`0704_050_center.png`、`0709_center.png`、`0916_center.png`。

这能解释表面冲突：**用户谈的是“某块机械臂夹持的25mm板”；旧0710/0916记录还包含独立放置的DFvision大板。** 现有证据支持把这两个身份先分开，不需要假设用户记错。它也没有证明所有25mm板都不是同一实体曾更换安装方式；最终实体对应、精确尺寸和板平整度仍由实物/采购标签或用户确认补齐。照片无手持动作证据，所以本文用“独立/支撑放置”，不擅自称“手持”。

## 20→25纠错的精确来源

1.0703/0704最初session.json没有checkerboard项，后来的`camera_intrinsics_result.json`与`calibration_summary.json`保存11×8角点、25mm，created_at均在0704晚上。这是**处理阶段记录**，不是原始相机传回的板尺寸。
2.`docs/calibration/lf_depth_eval_protocol_20260704.md:66-69`明确“two camera-only sessions…correcting20mm to25mm”；`:224-227`记载compare子调用忘传`--square-mm`会静默使用20.0默认。
3.git `571cebf754e8913318312cadad8afb3f1effdfdd`（0709 16:26）新增metadata resolver，移除静默20mm fallback，STATUS把旧scale对应系数改为25mm结果。这是软件口径/重跑证据，未找到当日尺量照片或物理计量记录。
4.`docs/calibration/lf_camera_accuracy_robustness_fable_handoff_20260710.md:191-211`列出纠错/旧结果保留范围；`:295-319`特别区分独立0709实际20mm session与0703/4在0709重跑的目录后缀。
5.0916的25mm则来自原始`session.json.checkerboard`，K结果`metadata_source`明确指回它；本次预览还能读出Q12-340-25型号。它不是从七月纠错数字无条件继承过来。

## 家族划分建议与保留的unknown

当前可按“实体光学链＋焦点状态（若已知）＋提取/坐标约定”建立候选家族；手眼更新作为同家族可变外参记录；K/field/modelcoef重拟合分别连source，不用“重标定日期”直接生成新焦点ID。

- 0812晚和0824 holegrid_fix可明确标为固定K/D外参分支。
- 0703/4、0709、0824 replay确有重新光学拟合，但具体物理focus变化未证，分别保留采集session与结果，不擅自合并/拆成“已证调焦”。
- 0811→0812保留`documented_refocus_family`，未知实际镜头环/光圈设置。
- P16旧0806与1222按用户事实“同硬件、不同focus”记录；不因主镜头105mm相同共享一套无条件coef。
- 0916与0924按用户要求保留未知关系，0924引用0916资产不构成物理焦点连续证明。
- 旧文档所谓50mm是历史标签；用户确认的硬件事实优先。fx约1900/4150、a约3500/15000只能表明有效成像/几何参数不同，不能反推出哪天换镜头还是调焦。
- 没有在本次读取0526_2/0604图像或重复主agent的本地审计；这些家族由主总账与本报告按source连接。

所有结论为文件、metadata、原有图像和用户事实的分层盘点；未给新的相机精度、refocus量或外参泛化保证。
