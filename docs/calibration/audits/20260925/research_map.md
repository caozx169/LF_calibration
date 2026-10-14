# 已有积累、可复用入口与结论边界

09/26补充：早期棋盘实物、1031扫描、0524硬件身份冲突及光学/手眼重标定区分，见[数据家族登记](family_register.md)。

返回 [总览](README.md)。证据索引：前端30条`FE-*`、本地几何/光度21条`GEO-*`，以及旧数据和Ubuntu/P16账本。各证据文件保存源路径、行号/JSON键、数据子集和限制。下表是解释层，不用它替代原始记录。

“历史结果”指本次读到了保存的报告/数值，没有重新执行原实验；“实现”只说明代码存在；“当前重核”说明本次读代码/参数或重新计算了已有观测。

## 前端：White、MLA、坏点、中心相机

| 主题 | 已有工作与数据落点 | 可以使用的结论 | 未闭合部分与证据 |
| --- | --- | --- | --- |
| MLA中心与格点 | 旧LF_calibration黄金区/残缺圆、现役circle11+affine；archive有paraboloid、robust/poly；1203/1222交叉remap | 中心估计和格点正则化是两个层次；本次核出旧ideal与当前1222约0.197px中位差 | 差异不是精度差；缺物理光轴真值和最终深度公平比较。FE-01—08 |
| White与曝光 | slope/bias/R²多曝光线性估计；三帧历史white-scale对照；当前分视角relative floor | 历史mean CV明显下降，例如1222 0.02586→0.00861 | 仅光度proxy；bias未用于减偏置，floor限制增益，不能叫完整辐射标定。FE-09—12 |
| 坏点/划痕/整微透镜 | raw bad-pixel检测、MLA-local mask、IRLS/局部模板、thin scratch、ROI阈值和人工检查产物 | 两张mask的坐标域不同，不能拿点数直接互比；生产没有显式转换后求并集 | 可能检出同一缺陷，不能断言漏检；缺全图GT和precision/recall。FE-13—15 |
| 猫眼/CRA/条纹 | CRA模拟；1222/1203中心与slope交叉实验；镜面支线 | 已证明某些机制足以产生类似空间/角域亮度现象；换slope在该历史实验中比换center影响大 | 模拟CRA不是实机估计；多因素没有全部因果分离。FE-06/16/27 |
| 采样坐标约定 | centers=(y,x)，lattice向量=(x,y)，角域vu；空间flip联动角域 | 现役N9中心是零基40/一基41；本轮5份field索引、归一化、导出符号相容 | 任意subset必须查映射；像素0/1基渲染边界仍需专门验证。FE-17—19、GEO-002 |
| 中心K与畸变 | MATLAB中心标定、cleanIntrinsics位姿、SL XYZ投影；20/25mm A/B；1031借1222 | PnP尺度随格距同比变化，而SL路线的公制尺度来自SL；这两种误差不能混为一谈 | 同一资产存储带D残差与针孔投影残差不同；缺独立跨姿态全链毫米验证。FE-20—23 |
| 不同传感器/扫描配置 | 0319旧分辨率；旧中心页5/扫描标定；0524/0526/0526_2/0604多配置 | 0319实际407×609输出不满足配置768×1024假设；0604复用0526_2前端 | “有K”不等于该FOV/Z已覆盖；物理镜头信息只在有来源时采用。FE-24/25/28 |
| 角点离焦鲁棒性 | 理想棋盘blur仿真与MATLAB检测日志 | 必须统计检测失败、错误棋盘尺寸，而不是只平均成功行 | 对称模糊不能代表真实离轴像差/板反射；有些sigma检成9点不是88点。FE-26 |

完整来源：[前端证据](evidence/frontend_evidence.md)、[参数与本次重投影JSON](evidence/frontend_evidence.json)。现役入口：`pipelines/run_raw_calib.py`、`pipelines/run_extract_prefield.py`、`pipelines/run_center_calib.py`；算法位于`algorithms/raw_calib`、`algorithms/preprocess`和`algorithms/center_calib_matlab`。这些是可复用入口，不表示现在应直接全量重跑。

## 视差、深度关系、场偏移与光度

| 主题 | 已有工作与数据落点 | 可以使用的结论 | 未闭合部分与证据 |
| --- | --- | --- | --- |
| SL参考投影 | 原始MPDAT→XYZ→LF针孔中心深度；public Z与私有depth cache分开 | 明确mm/m转换及prefield中心域，提供模型以外的参考链 | T/K/D、遮挡/边界与时间戳配套需共同成立。GEO-001 |
| a/Z+c与分块场 | 中心a/c、外场固定a估c，constant/bilinear分块；5批现役MAT | 现役b被锁0，不能称作自由三参数曲线；已存场可直接复核覆盖 | 单一offset不能概括所有Z依赖；更细网格需留出检验。GEO-003、HIST-21 |
| 角点视差/EPI | per-view corner、线性/二次EPI、角域平面去噪；00002单帧88角点/25视图 | 已有比较实现与结果，不必从零写 | 单帧方法差异没有真值优劣排序；旧debug导入需修复。GEO-006 |
| 棋盘边缘灰度细化 | 本地edge脚本；Ubuntu field_offset_v2_final.zip含erf边缘、双方向corner、latent corner+edge bundle、IRLS和gauge研究 | 棋盘内部光度/边缘细化确实做过；1476个匹配edge案例D2为0.096对corner0.103 | 不是所有区域都更好，也不是完整稠密PnP平面光度优化已找到。AGE术语来源仍未确认。GEO-007、Ubuntu |
| 场的非棋盘验证 | 1222 pointboard 36样本，104399点-视角观测 | 35/36样本MAD改善，中位0.0880→0.0609，支持部分几何一致性改善 | 同SL参考且部分曲线重拟合；不是独立公制系统，部分RMS恶化。GEO-008 |
| 光度field细化 | 1222 80图、24/36视图；0524/0526/0526_2固定field候选与图像留出；生产delta与旧probe输入域不同 | 1222图像留出loss改善约7.26%/7.40%；0526/0526_2约2.62%/1.69% | 0524总体+2.53%，checkerboard子集−1.33%、pointboard−0.65%；需分目标看，不能以总体下结论。GEO-009、HIST-12—20 |
| 深度自由场/gauge | Ubuntu0704的多视图EPI latent disparity，stored/coef-free对照 | EPI RMS 0.1385→0.1184→0.1142支持内部一致性变化 | 不固定公制尺度与全部自由度；不能把较低EPI loss当深度真值。Ubuntu |
| 失败/负迁移 | field-v2全量局部轴细化、0709 UV/depth校正、slope oracle | field-v2覆盖97.8%却D1 0.0926→0.3103恶化；0709同会话7.12→5.13mm、跨0704 16.05→26.12mm恶化 | 覆盖更大/自由度更多不足以部署；oracle每帧平移/平面校正不是可运行模型。Ubuntu |
| 模型与几何coef | 0916 105mm几何coef及V6模型coef；0806 V5系数与单距离offset；不同运行配置 | 模型特定coef与几何coef需分开，checkpoint也是组合的一部分 | 0916模型coef 21帧1848点MAE10.41mm为同拟合数据评估；不能当独立精度。Ubuntu/P16 |
| 真实网格尺度 | Ubuntu0825 XYZ 62保存/60分析/53接受，15mm板 | field后水平14.915mm、垂直14.664mm，垂直无field为13.506mm；已有方向性整链尺度证据 | 包含模型/射线/field/K，不是SL独立参照，不能全部归因field。Ubuntu |

完整来源：[本地几何/光度](evidence/geometry_photo_evidence.md)、[Ubuntu](evidence/ubuntu_evidence.md)、[P16](evidence/p16_evidence.md)。现役入口：`run_field_calib.py`、`run_photometric_field_refine.py`、`run_apply_fieldoffset.py`、`run_project_prefield_depths.py`。旧EPI/edge脚本主要在`archive/field_disparity_analysis`与相关archive；部分原debug路径失效，不直接当作无副作用只读工具执行。

## 像差、扫描与其他深度来源

| 家族 | 本次找到的资产 | 可支持的研究 | 不能混用的内容 |
| --- | --- | --- | --- |
| 20240511扫描历史 | 347个MAT候选，LF29 50mm/f2/8×8scan与不同日期8×16scan的SL投影版本 | 追溯扫描/不同中心构造、多版本内参和投影 | 文件名/版本不一致时不能自动配对；MATLAB对象内部仍未完整解码 |
| 20250317像差 | 187个空间点；13组offset；45×45×187×13 PSF；187×5像差系数、187个defocus系数 | 空间/条件变化的PSF与像差模型追溯 | 系数基底/单位未明；不能当runtime深度a,c；HDF头读取不是PSF拟合重现 |
| 20260604点源 | 14棋盘、23 PSF处理样本，点源center/left区域分析 | 检查点源视差与深度趋势、重新设计有效采样 | 多数spot仅1–2px，极端axis ratio不可靠；当前不支持“像差校准成功” |
| 20250429、0820/0903扫描与noscan | 3×3/9×9 scan目录；0820/0903单样本9BMP+MPDAT，另有noscan派生 | 比较采样/扫描与输出约定 | 9张图是序列/扫描还是独立帧需来源核实；不能按脚本名定整批non-scan |
| 0505/0506/0529/0702/0711/1029 | LF+LiDAR、PCD与投影 | 另一深度传感器的配准及尺度支线 | 旧rect_calib的4°×2.25°是虚拟LiDAR投影FOV，不是LF镜头FOV |
| LF_ToF_paired_data_01/02 | LF–ToF导入与参数 | 多模态方法/配对格式复用 | 不能算本机结构光设备的校验 |

这些资产都纳入总账，但深度/视场范围只在读取到有含义的数值时填写。未确定的旧日期目录仍保留逐目录文件/图像/MPDAT证据，而非从研究主线中消失。

## 跨主题已清晰与仍有歧义的边界

**已清晰：** 有多条真正实现并留下结果的前端、角域与光度路线；现役field的符号/索引约定可复核；White、格点与场偏移处理不同误差；存在跨目标和跨会话负迁移；参数与数据覆盖高度不均。

**仍有歧义：** 哪种中心定义在公制深度上最好；径向畸变与采样误差各占多少；场残差来自MLA/PSF/K/SL/T/观测器的比例；SL在工作体积内的独立尺度精度；A/Z+C之外的自由度能否泛化；“AGE”具体指什么。已有proxy不能替这些问题提前结案。

下一步应优先做能区分解释的实验，而不是把所有旧脚本各重跑一遍。具体可证伪假设见 [验证计划](next_checks.md)。
