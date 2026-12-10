# 标定侧活状态板

最后核对：2026-12-09

本页只记现在在做什么、下一步、东西在哪、现场有什么坑。开工先读本页或运行 `python scripts/brief.py`；收工把变化原位改写进本页，和改动同一个提交，不按日期追加，全文不超过 120 行（`doc_state_check.py` 检查）。已定稿的结论在 [README](README.md) 与[实验索引](experiments/README.md)；LFdisp 训练与评测的活状态在 A1003，运行 `ssh A1003-ts "cd /home/caozx/LFdisp && python3 scripts/brief.py"`。下文 `runs/` 路径只在本机工作站，`P16Gen2:` 路径在现场机。

## 现场与硬件

- `MARS-6500 9×9`（`CFR24070002`）TEC 自 12/07 22:36 起设在 15.0 °C，12/09 全天保持。用户没有明确定下长期用 15 °C 还是 0 °C；标定曲线不能跨设定温度套用（0 °C 曲线用到 15 °C 数据上偏 6–11 m）。
- 台架在推车 + `MBB-3030` 上（布局真源 [rig_layout.yaml](registry/rig_layout.yaml)）。雷达外参 12/08 已按新机位重标：5 自由度 + 有效焦距 `f_eff = 5872.52 px`，12/01–12/08 共 100 个干净站（25.8–117.1 m），2D RMSE `5.085 px / 0.866 mrad`；求解器 `scripts/tools/recalib_mbb3030_extrinsic.py`，结果与逐日留出在 `runs/20261208_mbb3030_extrinsic_and_viewer/extrinsic_mbb3030_20261208_report.json`，尚未写成正式报告。
- 12/09 现场在用的标定：`P16Gen2:D:\20261208_m9_4f_demo_30m\calib_9x9_b1_tec15_1208_pwlin_34to106_blend_fftbp_jf49.json`（`pwlin_invz` 34–106 m，`D_fft_bp_45v` 与 `D_jf49` 等权）；配对白场与格点 `P16Gen2:D:\20261208_m9_4f_b1_tec15_base\white_paired\`；暗场 `P16Gen2:D:\20261201_m9_dark_pla_cap\analysis\bare\masters\master_dark_0020ms.npy`。
- P16 现场代码在 12/09 白天与本地 `main` 的 `7467582` 同步；之后的 `e6fd515` 改了 `fit_b1_9x9_calib.py`、USAF 与湍流 viewer，P16 上是否一致未核。P16Gen2 从 12/09 晚起 SSH 连不上。
- 现场采集 viewer 与 P16 稳定性的坑见[使用手册](motorized_rig_manual.md)第二节。

## 在研线

### 1. 9×9 百米 1 m 测距验收（指标 1.4 与 1.3）

- **已测到**：12/09 走廊 6 次零点锚定、66 个已提交测站。`100 m × 5` 判据四轮 `blend` MAE 为 0.281、0.437、0.345、0.307 m，全部小于 1 m。指标 1.3 有 13/15 站达标，有效感知 85.98–115.81 m，MTF 0.693–0.814。零点日间正向漂移，中午约 +3.3–4.0 mpx/h，下午 +7.7–12 mpx/h（100 m 处约 2.0–3.2 m/h）；锚定后 15–20 min 内误差在 0.3–0.4 m，超过 20–40 min 不复锚出现 −1.1 至 −1.6 m。推车移位后同靶位零点出现约 −4.0 mpx 的阶跃，移台后必须原地重锚。漂移和阶跃的原因未分离。
- **在哪**：台账 `runs/20261209_m9_accept_summary/campaign_log_20261209.md`（未经独立复核）与 `eod_inventory_20261209.json`；原始数据 `P16Gen2:D:\20261209_m9_4f_accept_*` 与 `D:\20261209_m9_tec15_overnight`（10 h 通宵零点监测）。12/07–08 的前序：`runs/20261207_100m_ranging_audit/`（含被放弃会话的摘要）、`runs/20261207_tec15/`（TEC 阶跃与通宵漂移，6.2 sol 复核过；通宵远靶在 117.3 m，不是 86.3 m，按错距离换算的 mpx→m 曾通过一次复核）。
- **下一步**：P16 恢复后做 12/09 原始 RAW 回放；把验收写成 `experiments/` 正式报告并过独立复核，`formal_2/_undone` 的 6 个撤销站要在报告里交代时间分布。

### 2. 视差估计器与漂移联合研究

- **已测到**：`runs/20261209_estimator_deep_dive/REPORT.md`，6.2 sol xhigh 五轮复核 `PASS WITH REVISIONS`。在线默认保持 `pwlin_invz` blend。2 参数的 `JMLE49_S2A` 在标定段 MAE 略差，`MAX` 与 27.82 m 外推更好，是替换候选；漂移告警规则全部是待在线验证的候选。
- **前序草稿**：`runs/20261208_wide_range_calib_design/`（`pwlin_invz` 设计，7 轮复核）、`runs/20261208_joint_mle_49v/`（49 视角联合估计）。
- **下一步**：切换默认前要过三道门：P16 上 12/09 全量盲评、一个独立的中近距会话实拍、接进 viewer。另有 `AM5N` 2×2 四条件交叉实验，以及补一个高分辨 USB 温度探头。
- **代码债**：拟合加权有两套口径，`b1_9x9_core.py` 与 `build_b1_9x9_wide_calib.py` 是 `Z²` 平方损失，`fit_b1_9x9_calib.py` 与 `eval_leakfree_benchmark.py` 是 `Z⁴`；统一时在标定 JSON 写明 `sq_loss_power` 并兼容旧配置。`b1_9x9_core.py` 还没有 `k_v` 修正路径。

### 3. 非朗伯实拍硬件退化（已转入 LFdisp）

- 已完成并过 6.2 sol 复核：`runs/20261205_nl_hardware_deep/REPORT.md`（双线性 `d=0` 相关噪声、9×9 宽尾 PSF、暗屏编码），已落地到 LFdisp `V6Main/version_5`、`version_6`。
- **下一步**：归档进 `experiments/` 与 `evidence/`。A1003 台账的 `L-HW-NOISE` 依据现在指向这个只在本机的路径，归档后改指受跟踪文件。

### 4. 1031/1222 实拍高光研究（12/04）

- 过程报告 `runs/20261204_highlights/REPORT.md`，本地 viewer `viewer/index.html`（`.claude/launch.json` 的 `highlight-viewer`，端口 8791；数据由 `h41_text.py` 再 `h40_viewer_data.py` 重建），6.2 sol 复核原文 `review_62sol*.md`。未归档、未提交。引用前先读报告：早期几条标题在复核中撤回了（所有偏移一条规则、1222 只有一盏灯、灯在约 2 m、南瓜高光在表面之后）。灯距在没有独立法向或单灯对照之前定不下来。
- 方法坑：高光的表面参照用同一跟踪器测的相邻纹理，全批的 label→光场直线不能当参照（1222 桌面特征上读 −1.0）；1222 的物体类型与帧段混在一起（猫和南瓜只在 00015–00059），先按摆放和帧段拆开再谈可复现；接近满量程的白色物体上检出数为 0 是检测器余量造成的（平滑背景超过 8 位 186.9 DN 后相对对比门过不去），不是关于灯的证据。

### 5. AM5N 云台 CNC L 型支架

- V3.2 的 STEP、STL、国标 A3 询价图与 SolidWorks 源在 `outputs/am5n-l-bracket-v3/`，V3.1 过了 6.2 sol 机械复核。询价、下单与加工进度没有记录，问用户。

## 跨仓库指针

- LFdisp 训练与评测：上面的 A1003 `brief.py`。
- 视频时序稳定性：代码在本机 `D:\BBNC\LFdisp_capstab`（`capture-stability` 分支）与 `D:\BBNC\LFdisp_capstab_synth`，推到 `Fit1:/data/czx/LFdisp-scratch/capstab/code*`；契约与过程记录在 `runs/20261209_capture_stability/`（`contract.md`、`run_notes.md`）。
- 机器、仓库副本与数据根：[locations.yaml](registry/locations.yaml)。
