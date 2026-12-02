# 13×13 MLA重新审查（2026-10-22）脚本

把MLA的制造与重做史（41.6 μm周期上39.6 μm圆口径、重做片不镀铬）放进模型后，重新检验P10“约六成光无角度选择”的读法。报告与引用证据：`docs/calibration/evidence/20261022_13x13_mla_reanalysis/REPORT.md`；全部输出：`runs/20261022_13x13_mla_reanalysis/`（不进版本库）。

只读：不改RAW、格点、标定包。输入是本地 `runs/` 下已有的10/19白场与P10池化微像、10/20的172张RAW与白图格点、P11逐帧圆位置。

运行环境：`C:\Users\Admin\.conda\envs\soap\python.exe`（base环境的 `scipy.optimize` 会异常退出）。脚本可在任意工作目录运行，路径见 `paths.py`。

| 顺序 | 脚本 | 作用 | 约耗时 |
|---|---|---|---|
| 1 | `dark_check.py` | 暗像素与10/20曝光序列：Mono8线性检查 | 1 min |
| 2 | `mla_wave.py`（模块） | 单元周期标量波动模型：白场微像W(s)与一阶角度矩M(s) | — |
| 3 | `fit_mc.py`、`family.py white_microimage_MC` | 1960个模型拟合视场中心白场，并给出各自的κ_u | 6 min |
| 4 | `components.py`、`white_metrics.py`、`gscan.py` | 透镜光/间隙光分量；P10指标；固定光瞳像半径扫间距 | 各1–2 min |
| 5 | `white_ratio.py`、`ratio_plot.py`、`show_zones.py` | 10/19与10/20白场同格点比值、分区微像图（只作记录） | 3 min |
| 6 | `esf_extract.py <组> <标签> [noarm]` | 单视角亮盘边缘的径向扩散函数（near: 08–11；zero: 16–18；nearzero_noarm: 11,17,18 noarm；farnoarm: 38,41,43–45 noarm） | 每组约1 min |
| 7 | `esf_lsf.py`（模块）、`esf_plot.py`、`two_comp.py`、`far_check.py` | 线扩散函数、一阶矩、两高斯分解 | 数分钟 |
| 8 | `ray_lsf.py`（模块）、`ray_check.py`、`lsf_compare.py [模型|all] [零视差组] [离焦组]` | 几何联合核（空间取样位置×光瞳坐标）正演拟合 | 每组模型20–40 min |
| 9 | `wave_kernels.py`（模块）、`wave_lsf_fit.py 11` | 波动角向核正演拟合（不含空间偏移） | 约40 min |
| 10 | `collect_results.py`、`plot_family.py`、`plot_geo.py` | 汇总JSON与报告图 | 1–2 min |

这些脚本由2026-10-22在临时目录完成的运行整理而来，原样副本在 `runs/20261022_13x13_mla_reanalysis/scratch_run_scripts/`。整理只改了路径、输出捕获（`tee`）、把带/不带十字臂排除的两份提取脚本合为一个 `noarm` 选项、`far_check.py` 跳过空分箱、`dark_check.py` 加上曝光序列比值；重跑核对：白场指标JSON逐值相同，`components`/`gscan`输出相同，两种边缘提取在17、18组上逐值相同。几何正演是蒙特卡洛，κ约有±0.03的抽样噪声。
