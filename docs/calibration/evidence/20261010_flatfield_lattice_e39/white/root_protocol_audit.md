# E39根场景协议有界交叉审查

审查对象为`flatfield_scene_e39.py`当前源码及实际派生包，不使用`superseded_variant_order_v1`汇总。检查到的主包`scene/20260526/checkerboard/00001_observations.npz`已为variant_order_version=2；三个annex包的标签顺序与annex迭代顺序一致。本审查不重新评价场景性能，也未改根脚本/场景包/canonical文件。

## 两处实质差别

**full与raw_first不是严格运算顺序单因素。** 令`R`为同一个ideal lattice双线性采样，`a`为存量raw slope，`S`为该lattice的all81/crop正有限响应P99.95。根脚本166–168、181、186、190行实现：

```
w = clip(R(a)/(S+1e-6), 0, 1)
full = R(I) / max(w, 1e-6)
```

而192–193行实现：

```
raw_first = R(I*S/max(a,1e-6))
```

两者使用同一个S，没有另算raw像素P99.95。不同在于上尾截断和小响应保护所在的域，外加真正的采样/相除非交换性。尤其`a>S`时raw_first允许局部raw增益小于1，而full的view-domain增益至少1。A轨交换性对照两侧均使用未截断S/a，因此A轨才是该固定仿射模型下的同公式运算顺序对照。现有annex输出仍可作为两种候选管线的实测比较，不能称其差值隔离了顺序效应，也不能把A轨0.009–0.050 DN直接对应为annex性能差。

**raw_first登记的gain_p99在审查时是full的surrogate。** 根脚本184、187–188行先以view-domain full分母登记P99；192–193行覆盖实际图像结果，却未覆盖此元数据。336行把它写入image_statistics。因此该字段不等于实际raw-first单位均匀RAW输入的有效输出增益`R(S/max(a,eps))`的P99。此问题不改变已存图像、LK或角点坐标，只影响增益/噪声放大系数的解释。根代理已采信并负责修正annex派生包，保留旧surrogate作诊断；本审查未代改这些包。

独立补算已写入`raw_first_effective_gain_audit.json`。每个源均按原native float32 slope、同17view/实际crop、相同OpenCV采样计算。五个唯一White源之外，1031另按其实际flip/crop计算，未直接把1222统计改标签。

| 数据配置 | S | full增益P99 | 实际raw_first有效增益P99 | raw正有限slope中a>S |
|---|---:|---:|---:|---:|
| 1031（复用1222 White） | 23.256843 | 2.206244 | 2.331279 | 0.10277% |
| 1222 | 23.256843 | 2.227199 | 2.366632 | 0.10277% |
| 0319 | 56.810483 | 2.635423 | 2.658309 | 0.07552% |
| 0524 | 4.351547 | 1.771849 | 1.774469 | 0.10159% |
| 0526 | 2.644518 | 9.902127 | 10.835302 | 0.14078% |
| 0526_2 | 2.643139 | 4.089326 | 4.431491 | 0.09990% |

JSON分别记录`a>S`与`a>S+eps`，以存量float32值提升float64与未舍入阈值比较；另记录实际float32广播阈值及计数。给出全raw/有限raw/正有限raw三种分母，以及center1、inner13、outer4、radius≤2共9页的共同有限支持和各增益分位。上述增益P99定义在bad-mask填补前，与原系数登记位置一致；它是单位均匀RAW输入的有效增益，不是任意纹理图上逐点`输出/原图`，也不是实测时间噪声。

0319仅执行坡度/采样增益统计。该旧源直接构造当前scene.Decoder会在独立mask契约处失败：ideal要求3663×5481的MLA mosaic，存量mask为3672×5496。补算只镜像Decoder的slope/maps/percentile支路，没有修源mask或声称0319可做场景重放。

## 已核对正确、但应明确的协议边界

1. **实际生产作用域一致。** 五个主场景配置均为`view_spec=all`、`white_view_spec=circle3.5`、P99.95、floor0.8，highlight处理关闭。根脚本161–168行用all81正常化，176–180行仅给circle3.5内视角加增益；这与`no_scan_preprocess.py:319–330`匹配。场景抽取只保留十字17页，其中内13页属于circle37，最外四页不属于。它不是完整37或81角域结果。

2. **不同半径对照含不同因素。** radius≤3时，current与full比较同一激活范围内的floor限制；radius4加入未被current补偿的外四页，因此current↔full同时改变scope与floor。`floor08_all`与current可作外四页scope对照，`floor08_all`与full可作同scope的floor对照。根脚本453–465行随半径也改变共同支持，且所有半径沿用17页训练的A/C/field，不是各半径重新训练。同一半径内方法共mask是公平的；跨半径不能当作只改变角基线。以已增益中心为参照导致未补偿边缘亮度差变大，不等于边缘原始输出被破坏。

3. **cap2_all不是A轨的相对中心floor0.5。** 根183行使用`max(w,0.5)`，实际增益最多2倍；A轨`floor05_*`使用`max(w,0.5*w_center)`，当中心也较暗时增益可超过2倍。两者均可作为候选，但不能共用“floor0.5”标签并解释成同一实验。

4. **bias_current与A轨相应候选操作一致，但不是认证暗场修正。** 根189行先对全部17页减去采样后的存量bias，再按current分母缩放。A轨`subtract_bias_floor08_circle37`也对全部页减截距，circle外仅不增益；不是“只在37页减bias”。根使用全历史White拟合的存量截距，A使用训练折仿射截距，数字不可直接互换。无独立暗场，均不认证为sensor dark。raw_first分支没有减截距，应对照A轨未减bias的交换性诊断。

5. **White来源与正常化支持不同。** 根用存量slope/bias、整幅裁剪域all81百分位；A用严格训练曝光重拟合、每16个MLA稀疏采样百分位。根场景图本身未参加White拟合，可作冻结White的独立场景验证；不能把它称为多曝光train-only White重拟合或将两轨残差当同一精度。更换lattice时根也重算White采样和S，因此`local/smooth current`对`ideal current`是lattice+White联合前端变体，不是固定增益下的纯几何单因素；同lattice内的平场候选共享S。

6. **场景观察器/光度指标不等同A轨White指标。** 根319、325行自然场景LK使用固定scale、裁剪量化后的uint8，329–331行光度值则取未裁剪float图在各候选各自跟踪位置上的样本；主checker 348行用float，annex用encoded域。annex与主表跨表比较还改变观察器域、real名册及共同支持，不能把跨表差归因于raw-first。根测试帧的photo_affine_l1另在该帧拟合亮度仿射消除项，是条件诊断，不是冻结光度参数的独立留出成绩。

7. **增益与clip率支持不同于有效点支持。** 根335–337行的clip率和gain_p99来自整幅17页/crop；几何/深度指标来自共同有效角点或跟踪点。不能用整图gain分位或clip率直接代替评价点集的实测SNR或失败比例。A轨也只报告确定性增益/增益²，不声称测得时间噪声。

## 审查范围

源码数学和配置核对、最新派生包字段抽查、五唯一White源加1031复用配置的有界增益统计。未重提取场景、重跑优化或推理；未据这些定义差别否定已有几何收益。实现可保留候选公式，报告需要按以上范围描述，避免把联合变化称为单因素归因。
