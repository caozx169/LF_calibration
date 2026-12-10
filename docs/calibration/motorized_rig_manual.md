# 电动变焦光场系统使用手册与资产索引

返回 [研究大本营](README.md) · 硬件规格底账 [hardware.yaml](registry/hardware.yaml) · 项目约定 [AGENTS.md](../../AGENTS.md) · 错题本 [errata.md](errata.md) · [采集目录规范](data_layout_spec.md)

**最后更新**：2026-12-03（补充 12/03 已镀铬 `9×9` 四楼 90 分钟固定双靶热态实测、跨 7 小时分段热态/48 视角瞳面分解/跨日离线留出评测归档，以及 B1 测距生产代码加固：`D_fft_bp_45v`、估计器专属 `k_u` 校验、`--lodo-group-tol` 重复深度分组留一与多数部分遮挡双阶段门控；保留 12/02 推车布局与热流底账 [registry/rig_layout.yaml](registry/rig_layout.yaml) 及 11/30 双轴软限位与长扫前 15 秒锚点复核约定）。本手册收敛 2026-11-18 以来电动变焦光场系统已经跑通的硬件边界、多机目录分工、现实工程约束、资产索引与实验套路；后续加装云台、更换 9×9 机身或定焦镜头时按节刷新。

---

## 一、当前系统配置与可操控自由度（硬边界）

提出任何实拍或排查计划前，先对照下表确认哪些量当前能动、哪些量被硬件锁死。

| 子系统 / 自由度 | 当前硬件与实测口径 | 控制权限 | 已知硬约束与实操注意 |
|---|---|---|---|
| **光场相机** | `MARS-6500-18GTM-TF`（`SN: CFR24070004`，GigE IP `192.168.102.11` / NIC `192.168.102.1`，`CAM-MARS-GMAX3265`，`9344×7000`，`3.2 μm`，TEC `0.0 °C`）+ 未镀铬 `MLA-65MP-13x13`（`41.6 μm` 节距、`39.6 μm` 圆口径，解码正立视图 `537×716`，格距实测 `13.0148 / 13.0155 raw px`，30.6 m 批记 `13.0114`） | 程序控制曝光/采图 | 物理 `180°` 倒装，现役采集统一 `Mono12`（右对齐存 `uint16`）、`BlackLevel=80`、`Gain=0 dB`、`reverse_xy=False`（RAW 与暗/白场同坐标系，预览与解码时旋转正立）；暗场无截零（约 `40–44 ADU`）。注意：`lf_lidar_viewer.py` 当前按设备索引 `1` 开机，未按序列号绑定，也不在代码里设 TEC |
| **主镜头—变焦** | `Nikon AF-S 70-200mm f/2.8E FL ED VR` + `Tilta TA-FGR-8587` 无缝橡胶齿圈 + `ZWO EAFN`（SN `60008053e069f0dc`，fw `3.8.1`；11/30 已换黄铜小齿轮） | **程序可电控**（11/30 已重标验收；长扫前须做 15 s 锚点复核） | 方向：`+` 为 `200 mm → 70 mm`（广角）、`-` 为 `70 mm → 200 mm`。**2026-11-30 现役标定口径**：迁至 `MBB-3030` 并换装黄铜小齿轮后，用 [calibrate_rig_limits.py](../../scripts/tools/calibrate_rig_limits.py) 实测硬限位 `[33628, 36970]`、总程 `3342` 步、空程 `58` 步，软限位 **`[33738, 36855]`**（完整 `+250` 过冲安全上限 **`36605`**）；经 `DualRigController.move_safe()` 连跑 5 趟满量程往返（`>31000` 步）累计漂移 `0.00` 步、200 mm 端点复检 `+0.93` 步（`E0`）。**风险留档**：重标初期往长焦方向曾出现单向递减丢步（`-43 → -1` 步后收敛至 `0.0`），与移位重套橡胶齿圈跑合坐实或摔落电机初始微阻趋稳均相容、外部观测未完全拆开；**每次正式长扫前须先执行 15 秒原地锚点复核**确认无复发。原 11/25–27 软限位 `[35150, 38300]` 已作废 |
| **主镜头—对焦** | 同上，第二台 `ZWO EAFN`（SN `6000c49e7e82a410`，fw `3.8.1`；11/30 已换黄铜小齿轮） | **程序可电控**（11/30 已重标验收） | 方向：`-` 往无穷远、`+` 往近距 MFD（约 `1.1 m`）。**2026-11-30 现役标定口径**：换装黄铜小齿轮并移位耦合后，带行人拒收重标测得滑环极限 `[31600, 37450]`、总程 `5850` 步（与 11/25 完全一致），新软限位 **`[31900, 36950]`**；两轮满行程复检清晰度误差 `0.32% / 0.42%`（`E0`，零打滑）。**对焦环内置行星摩擦滑环，超限会无声打滑**，严禁绕过软限位。原 11/25–27 软限位 `[31820, 36860]` 已作废（新旧步位整体平移约 `+90` 步） |
| **主镜头—光圈与 VR** | 同上（尼康 E 型电磁光圈） | **当前锁死不可调** | 脱离尼康机身断电状态下**光圈锁死在全开 F2.8**、VR 未通电；**不得对当前装配直接安排“扫光圈”实验**。若需变光圈对照，必须换用带机械光圈环的镜头（如手头 `105 mm f/2.8`）或先给出可落地的电控光圈转接/驱动方案 |
| **激光雷达** | `Neuvition Titan M1-R`（`192.168.1.101:6668`） | 程序控制扫频/功率/采帧 | **生命周期边界**：主要用于近期验收，**未必随光场系统上 `AM5N` 云台**，不要默认把雷达或龙门架绑定进 `AM5N` 侧挂方案。11/30 改装至 `MBB-3030` 后，11/26 旧雷达—光场外参已作废；12/08 已按新装机位重解（5 自由度 + 有效焦距，求解器 [recalib_mbb3030_extrinsic.py](../../scripts/tools/recalib_mbb3030_extrinsic.py)，读数与出处见 [STATE.md](STATE.md)，正式报告未写）。采集口径：软件同步（无硬件触发，百米晚场 `dt_lf_minus_lidar0_ms` 最低 `-786 ms`）；C-SDK 左手转右手为 `P_rh = (-x_sdk, +y_sdk, +z_sdk)`；不同 APD 通道有台阶（`APD1 - APD2 ≈ -28..-35 mm`），深度参考统一取纯 `APD2` 中位 `z_apd2_med_m`（反光贴纸同通道存在约 `-2.5..-3.0 cm` walk 偏置对照）；按批次功率/帧数：11/26 圆靶 `35%`×3 帧、11/27 百米 `45%`×3 帧、11/27 30.6 m 扫描每站 `3 LF + 1 LiDAR` |
| **相机姿态（俯仰/偏航）** | 当前为三脚架 / 麓邦 `MBB-3030` 台板 | **仅手动调整**（待 `AM5N` 云台升级） | 已验证固定靶标、摆动相机扫二维视场路线；采购中的 `ZWO AM5N` 谐波云台到位并完成原厂鞍座尺寸冻结后，以 90° 侧挂方式承载纯光场变焦系统（默认不含雷达），把俯仰/偏航升级为程序可电控自由度 |
| **备用待交叉验证硬件** | 唯一在役 `65MP 9×9` 机身（`SN: CFR24070002`，`MLA-65MP-9x9`，**已镀铬 `chrome: true`**，与 `2026-10-15 W01/E48` `105 mm F2.8–F16` 五档白场为同一台实体机身，ER-16）、`105 mm f/2.8` 定焦、定制蜂窝铝刚性棋盘板（替代拟合峰谷 `6.4 mm` 翘曲的 KT 软板） | 离线 / 交替上机 | 2×2 跨机身/跨镜头排查与最终公制内参定稿的直接硬件杠杆（`9×9` 已有五档机械光圈白场存档，无需再拍多 F 数白场判镀铬） |

### 台架空间布局、实体隔断与热流/风道事实（`CART-4040-MBB3030-20261202`）

机器可读坐标与排风矢量真源见 [registry/rig_layout.yaml](registry/rig_layout.yaml)（修改后运行 [render_rig_layout.py](../../scripts/tools/render_rig_layout.py) 自动重绘），配套视图见 [工程二视图](assets/rig_layout/rig_layout_schematic.png) 与 [四角度实拍拼图](assets/rig_layout/rig_photos_annotated.jpg)。提出任何涉及近场热流、风道、遮挡、微振或雷达—镜头粗几何的物理假设前，先核对以下已确认事实（2026-12-02 结合 8 张实拍图与 `V7.2 / C7` CAD 确认）：

- **实体上下隔断**：推车顶层为整块 `600×600 mm` 实体黑色光学面包板（`Y ≈ 800 mm`），`MBB-3030`（`300×300 mm`）横向基本居中、靠推车后沿留约 `25 mm`，将中层（`Y ≈ 400 mm`）热源与顶层光学系统上下完全物理隔断。
- **相机 TEC 与雷达散热**：`MARS-6500` 尾部圆形 TEC 风扇严格朝正后方（`-Z`）排出推车外，距镜头前口约 `320 mm`；`Titan M1-R` 雷达位于白色 `C7` 龙门架正上方（相对镜头前口 `ΔX ≈ 0, ΔY ≈ +113 mm, ΔZ ≈ -80 mm`），铝壳被动散热向上浮升（`+Y`）；两者均无直吹镜头前口的热风路径。
- **中层主机与电源块朝向边界**：`ThinkPad P16 Gen 2` 位于中层实体板后半区，后沿红条排风口已调整为**严格朝后（`-Z`，背离镜头拍摄方向）**直接排出推车外部，上方另有顶层 `600×600 mm` 实体光学面包板完全隔断，前半区为 3–4 只电源适配器；无论是常规轻载采图还是中层实时 GPU 深度推理，均无热风绕过推车前沿进入镜头前口光路的路径。
- **镜头前口缩进与净空**：主镜头前口含方形光瞳插槽位于 `Z ≈ 355 mm`（光轴 `Y ≈ 913 mm`），缩进推车前沿约 `245 mm`；`200 mm` 长焦与 `70 mm` 广角下缘光线在前沿 `Z = 600` 处分别高于顶面约 `64 / 39 mm`，顶板前半区不得堆放高于 `35 mm` 的杂物。

### 控制入口与机械档案

1. **双电机控制（本机真源 [scripts/tools/rig_control.py](../../scripts/tools/rig_control.py)，`P16Gen2` 实机部署于 `C:\Users\Thinkpad\zwo_eaf_sdk\rig_control.py`）**：`DualRigController` 读取 `P16Gen2` 本地 `rig_devices.json`（只读快照见 [configs/rig_devices.p16gen2.snapshot.json](../../configs/rig_devices.p16gen2.snapshot.json)）。移动统一走 `move_safe(role, target, use_overshoot=True)` 单向 `+250` 步过冲回位并校验返回码（正常 `E0`）。源码中临时过冲点钳位至 `hard_cap = hard_stop_est - 100`（11/30 新版 `zoom` 为 `36870`、`focus` 为 `37350`），因此 `zoom ≤ 36620` 满足完整 `+250` 步过冲、`zoom ≤ 36812` 满足 `≥ 58` 步空程消除（`zoom = 36855` 时实际仅过冲 `+15` 步，不足以消尽 `58` 步空程，广角工作位推荐取 `≤ 36605`）；另注意 `E0` 与电机温度读数不等价于独立光学位移回读或 CMOS 温度。搬动、怀疑碰过镜环或每次正式长扫前，均须对双轴执行过冲回位并做 15 秒原地锚点核验。
   - **11/30 新坐标系常用工作步位映射（旧 11/25 步位已作废）**：`zoom = 33738`（~195 mm 主长焦，`soft_min`）、`34517`（~150 mm）、`35296`（~118 mm）、`36465`（~82 mm）、`36605`（~76 mm，完整过冲上限）；对焦 `31900`（无穷远 `soft_min`）、`32310 / 32435 / 32650`（按 `+90` 步对应旧百米 `32220 / 32344 / 32560`）、`32920`（对应旧 30–50 m `32830`）、`36950`（近距 `soft_max`，13×13 定相参考位）。
2. **光场 + 雷达同步采集服务**：[scripts/tools/lf_lidar_viewer.py](../../scripts/tools/lf_lidar_viewer.py)（在 `P16Gen2` 上运行副本 `C:\Users\Thinkpad\lidar_tools\lf_lidar_viewer.py`，默认 `http://127.0.0.1:8765`，缩略图按 `12.96 px` 锁相去摩尔纹，采图中配置锁定返回 `HTTP 409`）。
   - HTTP 接口：`GET /api/status`、`/snap/lf.jpg`、`/snap/lidar.jpg`、`POST /api/capture`（传 `note`）、`/api/undo`、`/api/camera`（`exp_ms` / `flip180`）、`/api/lidar`（`power_pct` / `scanning` 控启停 / `mode` 仅切显示）、`/api/app`（`lf_frames` / `lidar_frames`）、`/api/shutdown`。
   - **独占锁注意**：Viewer 运行期间独占 `MARS-6500` 与 `Titan M1-R`，自动扫描脚本须通过 HTTP API 抓拍，不能另起进程直连相机；另须留意 `/api/status` 只读轮询与电机移动脚本之间的 EAF USB 句柄并发。
3. **冷机 30 分钟白场热漂单按钮采集工具（2026-11-30 新增）**：[scripts/tools/mars_white_timeseries_viewer.py](../../scripts/tools/mars_white_timeseries_viewer.py)（同步部署于 `P16Gen2:C:\Users\Thinkpad\lidar_tools\mars_white_timeseries_viewer.py`，桌面一键启动 `Start_White_Thermal_Viewer.bat`，默认 `http://127.0.0.1:8766`）。无格距硬编码，兼容 `13×13` 与 `9×9` `MARS-6500`，冷机通电即连并单按钮录制 `0–10 min` 每 1 min、`10–30 min` 每 2 min 共 21 组 × 3 帧 `Mono12` 白场及实时 `Sensor / Mainboard` 温度。
4. **机械支架与编码器实况**：
   - 双轴电动支架 V7.2（0.4 mm PLA 免支撑打印包含 **8 个支架 STL**，同目录打印说明第 9 件为独立 `T1` 扳手）：[outputs/v7-pla-print/v7_pla_design_and_bom.md](../../outputs/v7-pla-print/v7_pla_design_and_bom.md)、打印包 `outputs/v7-pla-print/v7_pla_print_package.zip`。注：后续 90° 侧挂上 `AM5N` 前须补强 `C4` 反向约束（避免卸载压 F 卡口）并把 `C1L/C1R` 内侧垫圈承压边拓宽 `2–3 mm`。
   - `AS5048A` 14-bit 小齿轮轴端磁编码器（名义气隙 `1.2 mm`）：目前仅预留机械接口与设计，**尚未闭环接入控制代码**。
   - 雷达龙门架：`runs/20261125_lidar_gantry/`（`C7A` 侧板 ×2、`C7B` 横梁 ×2，装配图 `c7_pla_gantry_views.png`）。在 `MBB-3030` `25 mm` 孔阵上仅存在 `10 mm` 窄 Z 相位窗（60% 相位无合法孔），11/30 已通过微调电机耦合装稳供近期验收使用，验收后上 `AM5N` 时直接整套拆下，不再为其重做云台转接。
   - 拟购/待测结构件草稿：`AM5N` 一体 CNC L 架 `V3.1` 询价包见 `outputs/am5n-l-bracket-v3/`（`review_62sol_xhigh_v3.md`，待振旺原厂鞍座尺寸冻结后方可下单）；`70–200E` 前置遮挡镜头盖见 `outputs/lens-cap-70-200e-pla/`（目前基于标称 `Ø88.5 mm` 估算，送打前须先用卡尺实测镜筒外径并评估简化方案）。

---

## 二、多机分工、目录约定与现场运行约束

整个研发链路横跨三层主机，先划清归属可避免代码漂移和资产丢失：

| 主机与角色 | 环境与关键路径 | 唯一真源归属 | 同步与使用规则 |
|---|---|---|---|
| **本机 Windows 工作站**（研究、代码、文档、复核） | `D:\BBNC\LF_calibration_v2`；Python 为 `conda\envs\soap`（含 OpenCV 5.0；注意无先验平面标定行为与旧 OpenCV 有差异） | **所有控制/采集/分析代码真源**（`scripts/tools/`）、配置快照（`configs/`）、文档与归档报告（`docs/calibration/experiments/`）、轻量标定包与复现证据（`docs/calibration/evidence/`）、CAD 设计（`outputs/`） | 改代码统一在本机改完后单向推到 `P16Gen2`；**临时工作目录 `runs/` 在 `.gitignore` 中不被 Git 跟踪**，定稿的报告与轻量证据统一归档至受 Git 跟踪的 `docs/calibration/experiments/` 与 `docs/calibration/evidence/` |
| **现场采集与推理机 `P16Gen2`**（SSH 别名 `P16Gen2`，RTX 5000 Ada） | `miniconda3\envs\LFDips_0326`（含 GalaxySDK、PyTorch）；运行目录 `C:\Users\Thinkpad\lidar_tools\` 与 `C:\Users\Thinkpad\zwo_eaf_sdk\`；历史采集工具使用 `D:\YYYYMMDD\<session>\`；接入新规范的工具写入 `D:\<YYYYMMDD>_<topic>\raw\` | **原始大体积采集数据**（`130 MB`/帧 `Mono12` TIFF、原始雷达 `.npz`）、**闭源 SDK 与现场硬件绑定**（`EAF_focuser.dll`、`rig_devices.json`）、以及大体积标定平场（如 `white_flat_200mm.npy`、`master_dark_*.npy`） | 不在本机拷大 RAW；`P16Gen2` 上代码作为本机同步副本运行，数据目录下只放数据、`capture_note.txt` 与日志，不再随手新建孤本 `.py`。轻量 JSON、预览/诊断图与 `capture_note.txt` 拉回本机 `runs/` |
| **远程 GPU 训练集群**（`A1003` / `Fit1` / `Fit2` / `worker49` / `Ubuntu`） | 各服务器训练目录 | 神经网络训练、微调与多 ckpt 评测 | 通过打包后的轻量评测包（如 `P16Gen2:D:\20261125\eval_pack_a1003`）交互，不直接传原始 65MP TIFF |

**四条现场运维提醒（2026-11-27 实测）**：
1. **磁盘余量**：`P16Gen2` `D:` 盘已用 `1533.1 GB`，**仅剩 `285.2 GB`**（`C:` 剩 `1091.4 GB`）。65MP `Mono12` 单次 50–75 站多帧扫描即占 `20–50 GB`，长扫前先看盘空间，及时清理确认废掉的 `_occluded` 目录与已归档历史大 RAW，切勿误删主暗场/白场和标定包。
2. **跨机时区差**：`P16Gen2` 为 UTC+8，本机工具环境为 UTC-8（差 16 小时），跨机比对修改时间或 `meta.json` 时不要直接按表面时间判断先后。
3. **双端代码同步状态（2026-11-27 已对齐）**：`rig_control.py` 与 `analyze_focus_zoom_scan_mp.py` 已收回本机 [scripts/tools/](../../scripts/tools/)，`rig_devices.json` 只读快照已存至 [configs/rig_devices.p16gen2.snapshot.json](../../configs/rig_devices.p16gen2.snapshot.json)，`diagnose_13x13_crosstalk.py` 已由本机推回 `P16Gen2` 并核验 SHA256 一致。后续若在 `P16Gen2` 上改代码，须立即回传本机 Git。
4. **现役大标定资产与归档包落点**：大体积 `.npy`（`white_flat_200mm.npy`、`mla_centers_ideal.npy`、`master_dark_*.npy`）存放在 `P16Gen2:D:\20261125\calib_200mm_cross5x5\` 与 `D:\20261125\dark\`；轻量定稿标定包（`calib_200mm_cross5x5_final75_bundle.npz`、`final75_report.json` 等）与五篇复核报告的逐站 JSON/图件已全部归档至受 Git 跟踪的 `docs/calibration/evidence/20261125_*`–`20261127_*`。

**现场采集 viewer 与 `P16Gen2` 稳定性（2026-12-07–08 实测）**：
1. **默认最快的实时路径**：走廊里行人来往，可用的采集窗口只有几秒。给用户起现场 viewer 时用 blend 标定与 `--default-mode fast`，精度优先的估计器离线重算（每站 RAW ROI 堆栈都落盘）；起之前看上一次现场的启动方式与 `runs/b1_1207_verify/p16_latency_bench.json`。ECC 实时约 `4.2 s`，blend 与带通 FFT 后处理约 `0.5–0.6 s`；运行中的 viewer 用 `POST /api/reload_calib` 换标定，不必重启。
2. **白场分开拍**：viewer 里拍白场会把它正在用的白场和格点换成新文件，脱离已加载的标定；白场在单独的 viewer 实例里拍，输出目录分开。
3. **饱和统计范围**：只拍不算模式按整块 ROI 统计饱和，地面反光会报假“过曝”；正常模式只统计靶内。
4. **蓝屏**：`P16Gen2` 12/08 12:48 关 viewer 后蓝屏一次（`0x1E`），更早的 minidump 在 10/19 与 11/19，原因未查。掉出 Tailscale 时先看 `C:\Windows\Minidump`；SSH 要有人在电脑前才恢复。

---

## 三、现实工程约束画像（方案落地的成本与周期边界）

给所有在本仓库提出实验、改造或算法方案的 Agent 校准落地体感：

- **预算体感**：几百至数千元的标品模块、齿圈、转接环、靶标、光源或 3D 打印耗材可快速决策；万元级高杠杆设备（如高精度电动云台，直接替代人工摆姿并自动化扫二维视场）只要收益明确也可采纳；十万级专业光学台或昂贵定制光学件不在常规范围内。
- **采购与搭建周期**：优先淘宝/京东现货标品、成熟工业件，或 1–3 天内可用 `0.4 mm PLA` 打印拼装落地的方案；交期数周以上的加工定制件默认只作长期备选，不阻塞当前主线。
- **双轨边界意识**：区分当前任务是**验收交付主线**（收敛、稳妥、少变数）还是**光学机理排查**（允许拆解与换硬件对照），不在同一轮混跑。
- **鼓励务实硬件破局**：当手头硬件让标定或排查很别扭、或算法已撞到物理上限时，不要默认只在软件里硬补；优先评估低阻力硬件/工装改造，并按 [AGENTS.md](../../AGENTS.md) 并列给出「当下可执行版」与带成本/周期/收益账本的「务实破局版」。

---

## 四、近期资产树状索引（2026-11-25 至 11-27）

### 1. 现役脚本与关键标定包

| 入口 | 角色与功能 | 关键口径与已知限制 |
|---|---|---|
| [rig_control.py](../../scripts/tools/rig_control.py) · [rig_devices.p16gen2.snapshot.json](../../configs/rig_devices.p16gen2.snapshot.json) | 双 `ZWO EAFN` 安全控制（软限位 + 单向 `+250` 步过冲）与 `P16Gen2` 硬件配置快照 | 实机运行于 `P16Gen2:C:\Users\Thinkpad\zwo_eaf_sdk\`；11/30 新版 `zoom` 软限位 `[33738, 36855]`（完整过冲上限 `36605`），`focus` `[31900, 36950]` |
| [calibrate_rig_limits.py](../../scripts/tools/calibrate_rig_limits.py) | 双轴自主光学限位、空程与零打滑闭环标定（支持 `--focus-only` / `--zoom-only` / `--mock`） | 同步部署于 `P16Gen2:C:\Users\Thinkpad\zwo_eaf_sdk\`；内置中心 70% 截尾抗屏闪、50 Hz 整周期曝光、相邻帧行人拒收与零打滑写盘门禁 |
| [lf_lidar_viewer.py](../../scripts/tools/lf_lidar_viewer.py) | 光场 + 雷达同步采集 Web 服务与 HTTP 控制口 | 运行于 `P16Gen2`；**写死 `721×540`（`12.96 px` 锁相预览）与设备索引 `1` 开机**，换 `9×9` 机身或双机共插时需调整 |
| [mars_white_timeseries_viewer.py](../../scripts/tools/mars_white_timeseries_viewer.py) | `MARS-6500` 冷机 0–30 分钟白场热漂单按钮录制器（`http://127.0.0.1:8766`） | 运行于 `P16Gen2`（桌面 `Start_White_Thermal_Viewer.bat`）；无格距硬编码，兼容 `13×13` 与 `9×9`，同步记录 `Sensor / Mainboard` 温度与 `timeseries.csv` |
| [lf_wide_angle_estimator.py](../../scripts/tools/lf_wide_angle_estimator.py) | 宽角非神经主瓣视差估计器（`WideAngleDecoder` + 五阶样条 `aa0_81` / `aa080_81_hp` + 条件数保护 `poly2`） | 符号锁定 `D = -d > 0`（近于零视差面为正），正立图 `(537, 716)`；已修复旧版 `INTER_CUBIC` 整数锁相 |
| [eval_4f_100m.py](../../scripts/tools/eval_4f_100m.py) | 百米圆靶—雷达一键评测（APD2 提取 + 2D 圆心 + 4/6-DOF 外参 + 留出验证） | 内置 `DEFAULT_K`（11/25 `deg2_fixpp`），**当前 CLI 无覆盖 `DEFAULT_K` 的参数**（换机身/焦段/新内参需改源码或补参数）；提供 `--fixed-tz` |
| [diagnose_13x13_crosstalk.py](../../scripts/tools/diagnose_13x13_crosstalk.py) · [analyze_focus_zoom_scan_mp.py](../../scripts/tools/analyze_focus_zoom_scan_mp.py) | 全 `13×13`（169 视角）圆边 ESF/LSF 诊断工具与 6 进程并行定距扫焦/变焦分析器 | 浮点重采样 + 五阶样条法向切片，纯观测量键名；**写死 `13×13` 循环**，换 `9×9` 需参数化 |
| [run_stage34_calib.py](evidence/20261125_motorized_200mm_calib/run_stage34_calib.py) · [run_final75_bow_calib.py](evidence/20261125_motorized_200mm_calib/run_final75_bow_calib.py) | 200 mm 棋盘格中心内参 `K, D`、二次板面分离与 `A, C + field` 联合求解 | 换用蜂窝铝刚性板后应关闭二次板面自由度回归刚性平面；归档产出见 [calib_200mm_cross5x5_final75_bundle.npz](evidence/20261125_motorized_200mm_calib/calib_200mm_cross5x5_final75_bundle.npz) 与 [final75_report.json](evidence/20261125_motorized_200mm_calib/final75_report.json) |
| [eval_frozen_1125_vs_lidar.py](evidence/20261126_circle_lidar/eval_frozen_1125_vs_lidar.py) · [benchmark_nonneural_p16.py](evidence/20261126_circle_lidar/benchmark_nonneural_p16.py) | 11/25 标定参数冻结迁移至 11/26 圆靶的负向对照与非神经多估计器基准 | 对应归档结果 [frozen_1125_eval.json](evidence/20261126_circle_lidar/frozen_1125_eval.json)、[wide_angle_benchmark_results.json](evidence/20261126_circle_lidar/wide_angle_benchmark_results.json) |
| [reproduce_3focus_analysis.py](evidence/20261127_4f_3focus_100m/reproduce_3focus_analysis.py) | 11/27 百米三对焦步位全量重算与六联图复现 | 用 `soap` Python 运行，对应归档证据 `docs/calibration/evidence/20261127_4f_3focus_100m/` |
| [rgb_pupil_viewer.py](../../scripts/tools/rgb_pupil_viewer.py) · [capture_rgb_pupil_white.py](../../scripts/tools/capture_rgb_pupil_white.py) · [capture_pupil_edge_sweep.py](../../scripts/tools/capture_pupil_edge_sweep.py) · [rgb_screen_calibrator.html](../../scripts/tools/rgb_screen_calibrator.html) | `9×9` 名义 IPS 三色纯色白场交互/CLI 采集器与黑色前置光瞳卡离焦斜边程序化扫焦采集器 | 运行于 `P16Gen2`；自动按 50 Hz 整周期曝光、单向过冲走焦并记录温度/饱和/同温暗场，对应 12/02 归档证据与校验入口 [reproduce_summary_checks.py](evidence/20261202_9x9_rgb_and_masked_edge/reproduce_summary_checks.py) |
| [b1_9x9_core.py](../../scripts/tools/b1_9x9_core.py) · [b1_9x9_ranging_viewer.py](../../scripts/tools/b1_9x9_ranging_viewer.py) · [fit_b1_9x9_calib.py](../../scripts/tools/fit_b1_9x9_calib.py) · [lf_fast_station_viewer.py](../../scripts/tools/lf_fast_station_viewer.py) · [lf_turbulence_core.py](../../scripts/tools/lf_turbulence_core.py) · [lf_turbulence_viewer.py](../../scripts/tools/lf_turbulence_viewer.py) · [lf_4d_fast_diff_engine.py](../../scripts/tools/lf_4d_fast_diff_engine.py) | `9×9` 圆靶 B1 实时测距核、15 秒快速扫站采集器（`http://127.0.0.1:8769`）与高帧率视差波动/湍流观测器 | 2026-12-03 已实现并离线验证矢量化 `D_fft_bp_45v`、估计器专属水平多项式（[horiz_fov_5pt_all_estimators.json](evidence/20261203_9x9_4f_acceptance_optics_and_benchmark/horiz_fov_5pt_all_estimators.json)）、`--lodo-group-tol`（默认 `0.5 m` 防重复站泄露）、多数部分遮挡同域双阶段门控与慢路径 `keep_mask` 掩码一致（尚未同步部署 `P16Gen2`）；现场采集前须热机 `45–60 min` 且勿以冷机 `T_sen = 0.0 °C` 判稳，并保留 `JF49 / ECC` 留存对照 |

**关键标定包口径防混提示**：
- 11/25 [calib_200mm_cross5x5_final75_bundle.npz](evidence/20261125_motorized_200mm_calib/calib_200mm_cross5x5_final75_bundle.npz) 中的 `selected_K` 是 **`deg2_freepp`**（`fx = 4804.51`，主点 `(378.57, 275.01)`），而 11/26 外参（[extrinsic_4dof_rh_20261126.json](evidence/20261126_circle_lidar/extrinsic_4dof_rh_20261126.json)）和 `eval_4f_100m.py` 用的是 **`deg2_fixpp`**（`fx = 4823.09`，主点 `(357.5, 268.0)`）；两套主点切换会引入 `0.250°` yaw 耦合，切勿混用。
- 11/25 完整白暗场底座：7 曝光×10 帧暗场（`dark/`）、9 焦段×5 帧白场（`white_zoom/`，固定 `f = 32830`）、3 焦段×5 焦步×3 帧白场（`white_focus/`），汇总 JSON 与 `capture_note.txt` 已归档至 `docs/calibration/evidence/20261125_motorized_200mm_calib/`；`35150 / 32344` 工作白场 `white_flat_200mm.npy` 目前由 `31820 / 32830` 按 `α = 0.5188` 线性插值合成，仍待实拍同步位白场验真。11/27 30.6 m 扫描中 `195 mm` 沿用该插值白场、短焦沿用 `f = 32830` 白场，暗场沿用 11/25 20 ms 主暗 `+20 ADU`。

### 2. 已复核归档报告与核心沉淀

| 日期与证据目录 | 归档报告入口 | 独立复核 | 核心已确认结论（及未定边界） |
|---|---|---|---|
| **11/25 前置与 200 mm 棋盘内参**（`evidence/20261125_motorized_200mm_calib/`） | [20261125_motorized_200mm_calib.md](experiments/20261125_motorized_200mm_calib.md) | `6.2 sol xhigh`（§5 `V6` 为复核后追加，导出集 `v6_export_15frames.npz` 留在 `runs/`） | ① 暗场无截零、双电机单向角点径向重复性 `0.0213 / 0.0480 view px`；② 定位未镀铬 `13×13` 200 mm 远距白场“重叠桥亮于中心”陷阱并靠近距定相解决；③ 200 mm 枕形畸变 `k1 ≈ +2.9`，走廊 `LOSO` 空间场将相对 PnP 误差由 `6.94%` 降至 `2.89%`；④ 暴露 KT 板拟合峰谷 `6.4 mm` 翘曲、缺 pitch 导致主点不稳、底部 `y > 71%` 无覆盖且格距仍为名义 `100 mm`（待蜂窝铝板定稿最终 `K, D`）；⑤ `LK` 与 `SB` 斜率差 `24%–37%`，系数强绑定观测器；⑥ `V6Pretrain/v4` 明显优于旧 `V5` |
| **11/26 圆靶外参、冻结迁移、V6 取证与 100 m 预算**（`evidence/20261126_circle_lidar/`） | [20261126_circle_lidar_extrinsic_and_depth.md](experiments/20261126_circle_lidar_extrinsic_and_depth.md) · [20261126_circle_lidar_forensics.md](experiments/20261126_circle_lidar_forensics.md) | 独立 `pro` + `6.2 sol xhigh` | ① 确立雷达右手坐标与纯 `APD2` 真值口径；② 单轨直线轨迹下只能锁 4-DOF（`roll=0, tz=0`，二维像素留出 `0.695 px`），`tz` 不可辨识；③ 统一全去程重拟后 `42–44.5 m` 留出 MAE：`LK prefield 0.711 m`（步长 `0.134 m`、`ρ=1.000`）、`D_geom 1.072 m`、`V6 2.320 m`；④ **冻结迁移反例**：直接套 11/25 棋盘系数，`LK prefield` 恶化至 `5.228 m`；81 视角冻结 EdgePeak 为 `0.129 m`（最大 `0.237 m`），加棋盘 `poly2` 场反而恶化至 `2.973 m`；冻结 `V6` 七方案为 `0.962–3.956 m`；⑤ 取证确认 `V6` 为 100% 合成针孔预训练，对背景先验和反向成分敏感；⑥ 100 m / 1 m 预算：`A ≈ 23 px·m` 时全链路视差总误差上限仅 `0.0023 view px/step` |
| **11/27 百米三对焦步位对照**（`evidence/20261127_4f_3focus_100m/`） | [20261127_4f_3focus_100m.md](experiments/20261127_4f_3focus_100m.md) | `6.2 sol xhigh` | ① `90–118 m` 上 `aa0_81` 局部斜率：`32220` 为 `31.15`（`D(100 m) = +0.371`）、`32344` 为 `11.00`（`+0.098`）、`32560` 为 `22.12 px·m`（`-0.403 px/step`，视差有符号）；② `32220` 同趟 `95–105 m` 的 **5 站** LODO 全落 `±1 m` 内（`MAE = 0.515 m`），全段 15 站（12 距离组）`MAE = 1.076 m` / 最大 `4.486 m`，作为下一轮独立复采候选位；③ 暴露单轨 `v` 与 `1/Z` 强共线（`r = -0.98`，独立加 `v` 回归翻转晚场排序），跨时段回位与多视场解耦待补测 |
| **11/27 30.6 m 定距扫焦与四焦段变焦扫描**（`evidence/20261127_focus_zoom_scan_30m/`） | [20261127_focus_zoom_scan_30m.md](experiments/20261127_focus_zoom_scan_30m.md) | 独立 `pro` + `6.2 sol xhigh` | ① 73 站保留 70 站（65 唯一焦步，首帧 ROI 38/70 有极少量削顶、最高 `0.00437%`）；② `195 mm` 二维 LSF 瀑布图直接测得主峰与反侧次级分支及其合并区；③ 两种一阶矩质心（`ESF / 2D`）在 `32525..32585` 低斜率带无塌陷（`R² > 0.99`），三类峰值算子同步跌落 2–3 倍；④ 跨 `195 / 151 / 118 / 83 mm`（灵敏度跨 `4.42×`）在相近正视差带（`D ≈ +0.06..+0.09`）均现低响应且三特征焦步先后一致，与 `13×13` 未会聚/弱会聚光路相容；⑤ 逐环峰值零点在 `195 mm` 偏负、`151/118/83 mm` 偏正（注：`118 mm` 水平 `r = 1` 有 3 处过零，多根翻转符号）；⑥ 定距扫焦未重现百米 `32220/32560` 的 `1.41–1.68×` 斜率比，留待定焦变距与 `9×9` 跨机拆分 |
| **11/29 13×13 退化算子与训练 bank 回放**（`evidence/20261129_13x13_degradation_operator/`） | [20261129_13x13_degradation_operator.md](experiments/20261129_13x13_degradation_operator.md) | 独立 `6.2 sol xhigh` | 在 30.60 m 定距扫焦上标定未镀铬 `13×13` 4D 退化算子，完成留出焦步轮廓残差、白场通量核对、训练 bank 表示回放与百米三焦位冻结检验（网络未重训） |
| **12/01 双机联采对比与 9×9 暗场/遮挡联合 4D 评估**（`evidence/20261201_dual_camera_13x13_vs_9x9/` · `evidence/20261201_9x9_dark_pupil_unified/`） | [20261201_dual_camera_13x13_vs_9x9_campaign.md](experiments/20261201_dual_camera_13x13_vs_9x9_campaign.md) · [20261201_9x9_dark_pupil_unified.md](experiments/20261201_9x9_dark_pupil_unified.md) | `6.2 sol xhigh`（双机十轮 `PASS`）+ `6.1 sol xhigh`（9×9 多轮 `PASS`） | ① 确立三台在役机身唯一序列号与 `9×9` 已镀铬（[ER-16](errata.md#er-16)）；② 修正历史未减暗白场偏差（[ER-17](errata.md#er-17)）；③ 在 `t_gap=0` 下于黑 6 卡、`W01`、Board 2/3 上评估双尺度宽尾、外缘滚降+长尾与单 Moffat 宽尾模型族，完成 Board 2 `r=4` 5 通道分解与 39–45 m 留站测距 |
| **12/02 9×9 三色白场、遮挡离焦斜边与跨镜头非对称性**（`evidence/20261202_9x9_rgb_and_masked_edge/`） | [20261202_9x9_rgb_and_masked_edge_mechanisms.md](experiments/20261202_9x9_rgb_and_masked_edge_mechanisms.md) | `6.1 sol xhigh`（两轮 `PASS`，含 `6.2 astra` 独立双轨） | ① 名义 IPS 三色白场不支持红光深吸收硅串扰单一无抵消分量同时主导 `M3` 四角（`+0.022 pp`）与 `M4 +2`（`−0.358 pp`）；② 在 12/01 六套冻结主候选的遮挡离焦斜边一阶盲测中，双尺度宽尾族综合误差最低，归档 `rw=2.57 μm` 参数组综合误差最高，双尺度有效宽尾作白光前向算子候选基线；③ 同机身跨镜头（70–200 vs 105 mm）均观测到机身关联的 `(+u, -v)` 分布不对称与轴向高于对角；物理分层、WLI 面形与光谱/训练适用性仍未定 |
| **12/02 9×9 四楼百米往返测距、73 分钟慢漂移与多路线估计器**（`evidence/20261202_9x9_4f_roundtrip_drift_and_estimators/`） | [20261202_9x9_4f_roundtrip_drift_and_estimators.md](experiments/20261202_9x9_4f_roundtrip_drift_and_estimators.md) | `6.2 astra xhigh`（两轮对抗复核）+ 无上下文独立 `pro`（两轮 `PASS`） | ① 两日 88 站无损评测：现行 45 视角 ECC 同夜远 20 站留距 `0.987 m`、`ST01` 锚定加 8 地标严格因果 `0.690 / 0.769 m`、回顾去趋势 `0.411 m`；② 迁场后 73 分钟远板偏移呈 `τ = 44.41 min` 单指数衰减，墙面原始微像宽度同步收缩 `−0.630% / −0.606%`，但经角向衰减反例、跨日外推失败（`9.055 m`）与 `ST01→ST10` 假平坦反例否决作场景无关温补或就绪判据，机镜热松弛与长廊空气待 90 分钟近距对照拆分；③ 修订亮端边缘积分（跨日 `0.581 m`、`6.6 ms`）、49 视角联合频域（`M1 1.557 m`、`M2 0.660 m`、`M5 1.109 m`）、带通频域全局（曲率 `−3.2`、去趋势直线 `0.315 m`）、69 视角中心+邻胞解混（`M1 1.484 m`、`M5 1.087 m`）及事后选对 50/50 融合（跨日 `0.578 m` 全在 `0.904 m` 内、去趋势 `0.275 m`）冻结待独立日期前瞻验收 |
| **12/03 9×9 四楼固定双靶 90 分钟视差、背景微像宽度与传感器温显**（`evidence/20261203_9x9_4f_thermal_90min/`） | [20261203_9x9_4f_thermal_90min.md](experiments/20261203_9x9_4f_thermal_90min.md) | `6.2 sol xhigh`（初始 + 三轮 `PASS`） | ① 29 配对槽全 2,591 帧 RAW 零饱和、平场消融差 `0.8%–1.6%`、白场中心质心漂移 `< 0.015 raw px`；② 前 `12 min` 温显停滞 `0.0 °C` 时双靶与门楣宽度已漂移 `37%–51%` 总量，不能单凭冷机 `0.0 °C` 判稳（只读 TEC 节点为 `0.0 °C`、风扇 `4680 rpm`，改设 `8–10 °C` 写入待实测）；③ `117.2 m` 0→45 min 漂移随空间频率收窄：`Fixed-ESF +22.42` → `ECC +13.30` → `FFT-BP 45v +4.06 mpx`，首槽锚定后 `45/90 min` 残差 `−1.43 / +0.22 m`（vs `Fixed-ESF −8.46 / −6.35 m`）；④ 两套背景宽度指标同步上升 `+3.38% / +3.27%`，与 `MLA–CMOS` 间距及主镜头热漂物理占比仍未定 |
| **12/03 9×9 四楼跨 7 小时热态、48 视角瞳面响应与跨日离线留出评测**（`evidence/20261203_9x9_4f_acceptance_optics_and_benchmark/`） | [20261203_9x9_4f_acceptance_optics_and_benchmark.md](experiments/20261203_9x9_4f_acceptance_optics_and_benchmark.md) | `6.2 sol xhigh`（三轮 `PASS`） | ① `0.7–7.0 hr`（`N=98`）门楣 `tr53_sx` 对量化 `T_sen` 拟合紧密（`r=+0.9903`, RMS `0.606 mpx`），5 地标仿射跨度同步往复（`−2.70% → −3.27% → −3.24%`）；② 后段波次 `Var(D_jf49)` 仅为前段 `1/10–1/7`（`69.22 → 6.89 mpx²`），88 清洁站先图均与逐帧均差 RMS `0.114–0.202 mpx`；③ 48 视角分解解释 `98.14%` 方差（LOO `0.0249 px`）：`b` 为 `72.52%` 偶宇称（Seidel 彗差型拟合内圈 `98.88%`），`c` 为 `99.07%` 奇宇称且 `r²=16` 有效斜率骤降至 `0.571×`，剔除 `r²=16` 与频域梯度加权共同改善线性度；④ `12/01→12/03` 离线留出中 `D_fft_bp_45v` 分组首站锚定纯线性 `0.56 / 0.57 / 0.27 m`、全晚单锚二次 `0.85 m`、零平场仅 `0.301 mpx`；⑤ 完成 `pos_002` 复盘及 B1 生产代码加固（离线 197 项 pytest 全过，待现场部署） |

（注：早期 10/22 未镀铬 `13×13` 光学分析见 [evidence/20261022_13x13_mla_reanalysis/REPORT.md](evidence/20261022_13x13_mla_reanalysis/REPORT.md)；历史多家族与 MER3 7×7 资产仍从 [README.md](README.md) 进入。）

---

## 五、已跑通的标定主流程、失效速查与排查套路

### 1. 「改了什么 → 哪些标定作废」速查表

| 发生的变动 | 立刻受影响/作废的项 | 必做恢复动作 |
|---|---|---|
| **搬动三脚架、拆装或怀疑碰过镜环** | 变焦 `~50` 步空程可能吃入、对焦零点可能微漂；雷达相对支架若动过则外参作废 | 先双轴过冲回位 → 同距锚点验 `scale_prod` 与视差；雷达支架动过重标外参，视差零点漂则重拟 `C` |
| **更换 `zoom` 或大幅改动 `focus`** | 原工作步位白场、`K/D`、`A/C` 与空间场均作废 | 重拍配对白场（或验证插值误差），在新步位重标 `K/D` 与 `A/C` |
| **改动曝光、`BlackLevel` 或增益** | 原主暗场作废（严禁跨 `BL` 手工加减固定 ADU 补丁） | 盖黑布按新曝光与新 `BL` 重拍 10 帧主暗场 |
| **切换深度观测器**（`LK` / `aa0_81` / `D_geom` / `V6`） | 另一观测器的 `A, C` 与空间场不可直接套用 | 用目标观测器自身观测独立重拟 `A, C` |
| **更换光场机身**（`13×13` ↔ `9×9`） | 所有格点、白/暗场、内参、`A/C` 与脚本内 `13×13` 硬编码全部失效 | 重做探测层本底验收 + 适配 Viewer / 诊断 / 评测脚本硬编码后再标定 |

### 2. 变焦镜头 + 光场相机标定主流程（当前推荐做法）

1. **上电与机械前置检查**：双轴执行单向 `+250` 步过冲回位（注意 `zoom ≤ 38050` 过冲安全上限）；核对 `Mono12`、`BlackLevel=80`、`Gain=0 dB`、`TEC=0.0 °C` 与上电时长，确认暗场最小值 `> 0`、目标 ROI 无 `4095` 削顶。
2. **暗场与配对白场**：盖黑布采同曝光、同黑电平 10 帧平均作主暗场；白场需与目标 `(zoom, focus)` 步位配对。未镀铬 `13×13` 在 `200 mm` 远距对焦存在“重叠桥亮于中心”的半周期错锁陷阱，必须先借近距分离微像（如 `f = 36860`）定格点相位，再用对称模板拟合目标白场。当前用 MacBook IPS 白屏仅作实用快检（存在偏振与角度衰减，不等价于朗伯积分球）。
3. **内参 `K, D` 与二维空间场采集（核心经验：动相机不动板）**：
   - **固定刚性靶标/棋盘格，通过摆动相机（未来用电动云台程序化扫偏航/俯仰）扫满二维视场**，省去反复搬动大靶标且重复性更高。
   - 内参标定须用刚性平面板（蜂窝铝板）并实测格距，覆盖 **yaw 与 pitch 倾角**与视场底部，避免主点退化；禁止拿翘曲 KT 软板定公制焦距。
   - 空间视场偏置 $C_0(u, v)$ 在**固定距离**扫二维 `(u, v)` 单独标定，严禁指望从单轨距离序列里回归 `v` 项；未覆盖区域禁止盲目外推（11/26 冻结 `poly2` 场已实测把 EdgePeak 从 `0.129 m` 恶化到 `2.973 m`）。
4. **观测器专属 `A, C`、外参与验收**：每个观测器在目标上独立拟合 `A, C`；6-DOF 外参需要非共线三维分布，单轨走廊仅锁 4-DOF（固定 `roll=0, tz=0`）；验证统一按**整站/距离组留出（LOSO / LODO）**并叠加跨时段、重回位独立复测。

### 3. 程序化扫对焦 / 扫变焦排查套路（Agent 闭环实操经验）

对着**固定距离（如 20–35 m）的高对比黑白边缘或圆形靶标**做程序化扫描，十几分钟即可摸清系统主要光学与机械特性：

| 排查套路 | 怎么扫（Setting） | 看什么观测量与图 | 能挖出什么（及已知边界） |
|---|---|---|---|
| **A. 定距加密对焦扫描** | 固定靶距与焦段，覆盖正负离焦两翼（30+ 步，过零与合并区按 `15` 步加密），间隔约 10 站回扫 1 次固定锚点 | `LSF(s, focus)` 瀑布图；峰值算子（`aa0_81`/`IndepCtr`）vs 一阶矩质心（`ESF`/`2D`）焦步斜率；峰高最大/峰零/质心零次序；逐环过零点；`Du/Dv` 差；锚点序列 | ① 直接看到反侧次峰分支与合并区；② 区分光学次峰压低峰值斜率（质心仍线性）与共同机械死区；③ 观察逐环球差迹象与横纵像散（注意单轴多根，如 `118 mm` 水平 `r=1` 三零点）；④ 量化扫描期锚点总漂移（拆热漂/回差仍需独立位移回读） |
| **B. 多焦段联动小扫 + 末端复测** | 在 3–4 个焦段（如 195 / 151 / 118 / 83 mm）各扫 10–15 步跨过零点，末尾过冲回首焦段锚点复测 | 跨焦段按 `2D` 质心斜率归一响应曲线；同视差 1D LSF 叠加；逐环零点随焦段变化；末端回位 `r_in` 与视差差 | ① 区分跨焦段在相近视差带重现的探测层/MLA 共性特征与随焦段翻转的主镜头像差迹象；② 检验全行程变焦往返重复性 |
| **C. 15 秒原地过冲快诊（长扫前必做）** | 重装后、怀疑碰镜环或**每次正式长扫前**，原地抓 1 站 → `zoom` 执行一次过冲回位（或往返锚点） → 再抓 1 站 | 前后对比 `scale_prod (r_in × Z)` / 宏观画面尺度比与各算子视差 | 快速确认变焦无 11/30 初期滑移复发及齿轮空程未被碰入；若回位后倍率复位但视差仍偏，提示对焦零点/滑环/卡口存在残余位移需重标 |

**自动化长扫与走廊场地四条避坑**：
- 行人遮挡检出不能只看在线雷达指向探针（30.6 m `z25` 在线探针仍报 `30.604 m` 而离线 `APD2` 已跌至 `26.958 m`），应联合检查**光场环边内点/扇区覆盖、离线 `APD2` 距离与 LF–LiDAR 同步时差 `dt`**；
- 四楼走廊顶灯会造成局部过曝和暗区站（如 `pos_014`），长扫前固定曝光并核查靶区削顶；
- 整批锁死曝光与连拍帧数不中途切换，目录必落 `capture_note.txt`。

### 4. 换新镜头或新机身（CMOS + MLA 封装）时的最小核查单

- **换装新镜头（保留同一机身）**：
  1. 先登记焦距范围、最大光圈、**光圈是机械环还是电子光圈（能否手动/电控调节）**、有无滑环或内部防抖。
  2. 拍暗场 + 配对白场，检查渐晕、微像中心随变焦/对焦位移及是否存在白场重叠桥。
  3. 对 20–35 m 固定靶标跑一套「套路 A + B」：看逐环零点（球差迹象）、H–V 差（像散）、`r_in` 随焦步变化（对焦呼吸）与畸变 `k1`；远距测距前先按 `dZ / dD ≈ Z² / A` 算物理灵敏度余量。
- **换装新购或未验收的光场机身 / 新 CMOS + MLA 封装（现役 `13×13`、`9×9`、`MER3` 镀铬状态均已登记，仅新机身走本核查单）**：
  1. **先改脚本里的三处 `13×13` 硬编码**：`lf_lidar_viewer.py`（`721×540` 锁相 `12.96 px` 预览，且双机共插时注意设备索引 `1`）、`eval_4f_100m.py`（写死 `DEFAULT_K` 且无 CLI 覆盖）、`diagnose_13x13_crosstalk.py`（写死 `13×13` 循环）。
  2. **先验收新机身探测层本底**：暗场黑电平与噪声、实测白场格距与有效视角数、镀铬遮光与间隙透光情况；仅靠单档白场不足以独立锁死 $g$ 与工作 F 数，建议配合带机械光圈环的镜头（如 `105 mm f/2.8` 拍 F2.8–F16 五档白场）或裸机对 2–4 m 磨砂白光 LED 剥离主镜头测定。
  3. **同镜头对照扫描**：用同一支主镜头、靶心对准相同光轴像素跑「套路 A」，对照低响应区间位置、LSF 反侧面积占比与 `D_cent / D_peak` 比例，把 MLA/封装特征与主镜头特征切开。
