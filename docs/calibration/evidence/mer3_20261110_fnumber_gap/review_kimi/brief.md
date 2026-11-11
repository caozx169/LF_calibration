请独立检查一个光场相机的分析结论，看结论是否成立，推理和计算里有没有错误、漏掉的因素或者过度解读。

背景：项目在 `D:\BBNC\LF_calibration_v2`。相机是 MER3-2020-42U3DC 彩色（BayerRG8，4504×4504，像元 2.74 μm）。前面是 MLA（石英，方形满填充，节距 19.18 μm，名义焦距 26.85 μm，设计空气间隙等于一倍焦距），每个微透镜下 7×7 像素，主镜头 25 mm，用户说开在 F1.4。2026-11-10 重新安装过 MLA，据用户说只调了 MLA 到 CMOS 的距离。10 月的旧装配数据和分析在 `docs/calibration/experiments/20261015_mer3_angular_mixing.md`、`20261015_mer3_mla_surface.md`，里面也记录了 MLA 面形的缺陷。

待检查的结论写在 `runs/mer3_7x7_20261110/fnumber_blur_growth/README.md`，主要两点：
1. 主镜头实际约 F1.6，不是 F1.4。依据是 49 个视角求和得到的全孔径图像，其边缘模糊随离焦的增长率：新数据 k=14.0 px·m，10/12 那批 15.8 px·m。另有一个用合成棋盘换算的绝对标定，结果是 F1.65。
2. 在 F1.6 下，MLA–CMOS 间距约 18–20 μm，比焦距近约 8 μm，b=f 被排除。依据是一个几何光线模型（薄透镜 MLA、均匀圆形入瞳，外加一个无视差的均匀底光），同时拟合白场 7×7 视角亮度、±1/±2/±3 视角在入瞳上的等效位置，以及中心视角与全孔径的模糊足迹比。

相关代码和数据：
- `scripts/tools/measure_mer3_fnumber_blur_growth.py`、`scripts/tools/measure_mer3_fnumber_percell.py`，它们复用 `scripts/tools/analyze_mer3_angular_mixing.py` 的估计器
- `runs/mer3_7x7_20261110/fnumber_blur_growth/` 下的 `fnumber.json`、`percell_fits.json`、`gap_model_scan.py`
- 棋盘视差标定结果在 `runs/mer3_7x7_20261110/checkerboards/analysis/`（`README.md`、`disparity_analysis.json`）
- 白场解码结果在 `runs/mer3_7x7_20261110/decoded_remap_qa/frame_003/gray_views_linear.npz`
- 新白场 RAW 在 `runs/mer3_7x7_20261110/white_capture/`，新棋盘 RAW 在 `runs/mer3_7x7_20261110/checkerboards/source_raw/`

Python 环境：`C:\Users\Admin\.conda\envs\soap\python.exe -s`，在仓库根目录运行。可以跑代码复核，但请只读，不要修改仓库里已有的文件。如果需要写临时脚本或输出，放到 `runs/mer3_7x7_20261110/review_kimi/` 下。

请给出：你认为成立和不成立的部分、各自的依据（最好有你自己算出的数字），以及你认为还缺什么证据才能定论。
