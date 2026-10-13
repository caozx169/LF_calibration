# E39：变体顺序独立复核与固定点角域比较

20251031/1222/0524/0526/0526_2全部389个主观察包完成，无重拟训练。使用原已拟17页曲线/二维field，比较cardinal十字±1/±2/±3/±4，共4/8/12/16个非中心视角。这里的像素单位是LF子视角pixel；与White lattice轨的raw sensor pixel不同。

## 主包顺序修复：实际Decoder重放通过

原v1主包数组实际按`ideal6 + local3 + smooth3`输出，标签却为`ideal3 + local3 + smooth3 + idealextra3`。修复索引为`[0,1,2,6,7,8,9,10,11,3,4,5]`，root脚本对全部七个variant轴字段同时重排，新提取在写盘前也重排，并标记version2。

独立从0524 checker00001的真实RAW BMP重放全部12变体×17页×88个角点：corner XY最大差0、全部有效标记一致、image_statistics最大差0。只检验了这一帧的实际重放；全389包另逐一要求version2、相同变体/UV协议和完整源名册。annex是ideal none/current/full/raw_first加phase current五项，其原顺序与lattice-first一致，不混入此主角域比较。

## 两套固定点集

- 严格全变体：每帧要求12变体×curve/field×4半径全都观测有效且逆解正值有限，一帧所有比较共用相同源point ID。175182个请求点保留15819；棋盘12410/12496约99.3%，自然3409/162686约2.10%。自然场景该交集非常窄，不能仅凭其MAE外推到完整自然图。
- within-variant：每变体独立要求自己的curve/field×4半径全有效，比较同变体的半径变化。不同变体点集不同，不能据此直接排名不同变体的MAE。各自另外给无Z/无逆解资格过滤的observation-only固定点集，供免参考残差检查。

所有半径的支持损失在`coverage.csv`、`frame_coverage.csv`，实际同点mask和源point索引在`masks/`。资格和逆解失败不靠误差裁剪；零共同点帧保留，分母不消失。曲线与field状态始终使用各自原有A/C，半径改变不重拟。

## 同变体同点的自然场景结果

下面固定看预先定义的`ideal__full + field`分支，r2对应9页含中心，r4对应17页。均为帧等权MAE(mm)，与冻结历史SL参考比较，不认证公制真值，也不依测试选择生产半径。

| 批次 | 可评分自然帧 / 请求 | 固定共同点 / 请求 | r2 MAE | r4 MAE | r4−r2 | 名义帧级p |
|---|---:|---:|---:|---:|---:|---:|
| 1031 | 64/66 | 28994/52224 | 16.914 | 22.220 | +5.306 | 7.85e−12 |
| 1222 | 99/107 | 34198/70040 | 57.190 | 69.457 | +12.267 | 5.70e−18 |
| 0524 | 32/32 | 6321/8903 | 67.983 | 89.755 | +21.772 | 4.66e−10 |
| 0526 | 12/12 | 2440/2838 | 128.283 | 71.296 | −56.988 | 4.88e−4 |
| 0526_2 | 30/30 | 23100/28681 | 17.697 | 26.347 | +8.650 | 8.01e−8 |

四个预定义方案current/full/floor08_all/cap2_all的自然角域变化方向在五批一致：四批r4相对r2更差，0526更接近参考。**这不是四种gain方案之间的精度排名**；其固定mask不同。覆盖可以比较：自然observation-only共同点current4987、full95055、floor40835、cap75751，同一请求总数162686。它直接显示可用角域支持大幅依赖辐射处理；不能把当前策略外侧未校正视角的大量失检记成MLA几何已经失败。

**免参考一致性有一个清晰反例：full分支全部237/237可评分自然帧，r4的逐角步视差MAD都大于r2。** 五批均值增加0.01084/0.02184/0.02608/0.00750/0.01271 LF px/角步。observation-only口径同向，未依靠正逆筛选得到。这里已除角步，不能只解释成更长baseline在原生pixel残差上的数值放大。

0526深度MAE下降而MAD上升，说明参考深度接近程度与角域一致性并不互相替代。它支持继续研究角域/场景条件，不唯一指向遮挡、光度、SL参考、窗口、PSF或视差模型中的某个物理原因。

同一full分支的棋盘r4−r2：1031 −3.341mm(p3.02e−5)、1222 −0.414(p.454)、0524 −0.176(p.991)、0526 −43.954(p3.05e−5)、0526_2 −2.789(p1.00e−4)。不能写成五批都检出收益；更不能由棋盘均值下降推断自然场景也受益。

## 残差的含义

- `reference_forward_component_rms_px`：校正位移减`(A/SL_Z+C)*uv`，不经逆解但仍用SL参考。
- `self_forward_component_rms_px`：校正位移减该点观察到的平均逐角步D乘uv，计算不需要测试Z。
- `along_dispersion_rms_px_per_step`和`view_MAD_px_per_step`：逐角步D在视角间的分散，避免直接比较不同baseline长度。
- `transverse_rms_px`与`transverse_per_step_rms_px_per_step`：横向对齐，分别原生子视角pixel和每角步pixel；另存self-forward每角步版本。

这些免参考评价量仍条件于已保存field，field训练可能使用SL；输入point宇宙也继承E38原有资格，其选择可能用过SL支持。observation-only只是本层不额外按Z或逆解筛选，不把“测试公式不读Z”偷换成整个处理链与SL独立。主表和within-variant的observation-only结果都保留。

## 验证与交付

合成已知0.2px横向扰动的解析RMS匹配；故意加入外角域失检、某变体负逆解及无效参考Z，严格/within/observation-only mask按预期区别。改变参考Z不改变observation-only mask。

实际回归：16320个与root原表点mask相同的行，MAE/bias/横向/MAD逐值差0，reference-forward最大差3.55e−15px；saved fits与root summary的A/C差0。389个严格frame组、4668个within-variant frame组的点分母固定；实际mask嵌套、逆解分母闭合均通过。图已目视检查。

- `summary.json`：严格交集结果，`results/paired/observation_only_results/observation_only_paired/frame_coverage`。
- `within_variant/summary.json`：同字段；paired只做同variant半径比较，不做跨variant排名。`comparison=radius_minus_radius2, radius=4`是上表。
- 两目录分别含逐帧CSV、coverage、paired、实际mask及图。within图归一到各自r2，只展示范围效应，避免不同mask的绝对误差排名。
- `audit/decoder_replay.json`、`synthetic_checks.json`、`validation.json`保存审阅与数值锚点。

```powershell
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_angular_common_e39.py --audit-replay
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_angular_common_e39.py --all-studies
C:/Users/Admin/.conda/envs/soap/python.exe scripts/calibration_validation/flatfield_angular_common_e39.py --validate-only
```

全部只读源与冻结拟合，未改root脚本、原始/生产数据或canonical文档，未重拟、未运行模型或相机。
