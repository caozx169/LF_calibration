# 0526_2 与 0604：光学状态和标定资产连续性

2026-09-26，只读核对。没有采集、重检角点、重新拟合或覆盖标定；本次仅用MATLAB `load`读取无法由SciPy解码的既有camParams对象，并用conda Python读取小MAT/CSV。图像对照由主任务负责，本分支未重复。

**目前无法确认是否动过对焦。** 0604共用0526_2白场/坏点/MLA，但中心K/D/T是独立结果；本地没有找到0604独立coef/field。因此没有两条同定义的coef曲线可以直接比较。

## 核心量化对照

| 项目 | 0526_2 | 0604 | 解释 |
|---|---:|---:|---|
| raw/MLA来源 | 本批 | 直接指向0526_2资产 | 共用文件不是重复测量稳定性 |
| 中心内参棋盘姿态数 | 32 | 14 | 来自camParams对象 |
| fx / fy (px) | 1915.8267 / 1916.2909 | 1919.3169 / 1919.4759 | +0.1822% / +0.1662%，尺度接近 |
| cx / cy (px) | 496.6864 / 401.5364 | 495.3677 / 399.9813 | −1.3187 / −1.5551px |
| k1 / k2 | −0.0127481 / −0.0315088 | −0.0133569 / −0.0063970 | 数据覆盖、拟合耦合不同 |
| 棋盘内参mean reprojection (px) | 0.039977 | 0.040137 | 不是SL对齐或深度误差 |
| SL↔LF有效对应点 | 1408 | 176 | 0604远少于14×88 |
| SL点变换后的LF深度范围 (mm) | 893.51–1303.92 | 1043.37–1125.92 | 外参约束范围不同 |
| 保存的SL reprojection RMS (px) | 0.295688 | 0.536164 | 两者诊断含畸变，runtime投影另有口径 |
| 几何coef/field | 有，37view、4×3 blocks | 未找到 | 不能直接比较coef连续性 |

两份T的相对旋转0.313943°、平移范数14.33990mm。它可能受两相机相对位置、有效点覆盖及配对误差影响，不能解释成对焦变化。176点虽然是2×88，但没有逐点frame ID，不能无条件写成恰好两张。

## 每项证据与边界

### OC-01 0604是否有独立coef/field，与0526_2是否仅共享白场/MLA？

**当前文件/配置核查**。0604 canonical目录只找到center_stage_config.mat与iniCamPose.mat，没有coef.mat、field_calibration.mat、field_calibration_photometric.mat；repo tmp内也未找到0604命名或归属的独立field/coef。config明确将raw asset_dir指向0526_2，故共享slope/bias/badmask/MLA，不是独立白场/MLA重复测量。K/T由0604自己的checker数据生成。

边界：未找到是所查local canonical与repo tmp范围，不排除其他机器的研究输出。config enable_field_offset=true仅是选项，不代表已有field资产。

来源：

- [D:/BBNC/LF_calibration_v2/configs/dataset_20260604.py:5](D:/BBNC/LF_calibration_v2/configs/dataset_20260604.py:5)
- [D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_processing_flows.md:647](D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_processing_flows.md:647)
- [D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_processing_flows.md:667](D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_processing_flows.md:667)
- [D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat [K/T]](D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat)

### OC-02 K与D能否证明未调焦？

**当前MAT对象只读提取**。0526_2用32个棋盘姿态拟合K/D，0604用14个；fx变化+0.18218%、fy+0.16621%，主点变化(-1.3187,-1.5551)px。k1从-.0127481到-.0133569，k2从-.0315088到-.0063970；两者均2 radial、0 tangential。棋盘内参拟合mean error均约.040px。可说成像尺度接近，不能据此判断没有动对焦。

边界：数据姿态、距离和视场不同；K/D与姿态可耦合，温漂、镜头重新安装或焦距/焦点微变也可能影响。saved parameter estimation errors不含系统误差，不能直接做未调焦判定。

来源：

- [D:/BBNC/Dataset/20260526_2/center_calib_assets/iniCamPose.mat [camParams, estimationErrors]](D:/BBNC/Dataset/20260526_2/center_calib_assets/iniCamPose.mat)
- [D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat [camParams, estimationErrors]](D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:49](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:49)

### OC-03 两个SL外参是否稳定，约束覆盖是否相同？

**当前小MAT重算**。SL↔LF有效对应点0526_2有1408，LF Z893.51–1303.92mm；0604仅176，LF Z1043.37–1125.92mm。相对变换T0604*inv(T0526_2)转角.313943°、平移范数14.33990mm。0604有14个intrinsic姿态，不等于14个全部用于SL外参。

边界：176等于2×88，但未保存逐点frame ID，且代码过滤无效深度；因此只能说两整板量级，不能断言恰好2张。SL或LF安装位置变化、有限采样/角点或配对误差均可改变T；T差不是对焦证据。T使用旧(X,-Y,1500-Z)结构光坐标，不能直接套原SDK XYZ。

来源：

- [D:/BBNC/Dataset/20260526_2/center_calib_assets/iniCamPose.mat [pcCoord/camCoord/T]](D:/BBNC/Dataset/20260526_2/center_calib_assets/iniCamPose.mat)
- [D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat [pcCoord/camCoord/T]](D:/BBNC/Dataset/20260604/center_calib_assets/iniCamPose.mat)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:92](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:92)
- [D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:133](D:/BBNC/LF_calibration_v2/algorithms/center_calib_matlab/run_center_calibration.m:133)

### OC-04 0526_2自己的coef历史稳定性说明什么？

**当前MAT与备份对比**。现役coef a=3490.4458460562732, b=0, c=-3.6957396472044786，零视差参考Z=944.4512274279134mm。backup_before_fixed_mad_20260602_201645是a=3575.726980152858,c=-3.772770439736716，同批数据算法重拟合已有约-2.385% a变化。

边界：coef中的c和fieldoffset规范/经验偏置耦合；由-a/c给出的只是该规范下的零视差参考深度，不是独立测得的镜头对焦距离。不能用coef变了即调焦，也不能用coef近似即未调焦。

来源：

- [D:\BBNC\Dataset\20260526_2\field_calib_assets\coef.mat [a/b/c]](D:\BBNC\Dataset\20260526_2\field_calib_assets\coef.mat)
- [D:\BBNC\Dataset\20260526_2\field_calib_assets\backup_before_fixed_mad_20260602_201645\coef.mat [a/b/c]](D:\BBNC\Dataset\20260526_2\field_calib_assets\backup_before_fixed_mad_20260602_201645\coef.mat)
- [D:/BBNC/LF_calibration_v2/algorithms/field_calib_matlab/obj_aberration.m:17](D:/BBNC/LF_calibration_v2/algorithms/field_calib_matlab/obj_aberration.m:17)
- [D:/BBNC/LF_calibration_v2/algorithms/field_calib_matlab/run_field_calibration.m:440](D:/BBNC/LF_calibration_v2/algorithms/field_calib_matlab/run_field_calibration.m:440)

### OC-05 0604已有PSF研究能否提供独立disp–Z证据？

**已有CSV结果重新读值，未重新追踪/拟合**。有23个PSF点的view tracks与disp/shape CSV，分upper_left6、lower_left9、center8；Z约753–1219mm。包含有符号dx_du/dy_dv以及非负disp_rms，center/00027在Z947.9136mm时signed half-trace约-.03665px/view，附近视差趋零。

边界：这是prefield亮斑tracking，49–81views，非生产circle3.5的37view棋盘field校正视差；disp_rms会丢符号，不能直接拟合a/z+c。fit_rmse有7.226px坏例、单像素shape及极端axis ratio，源分析脚本本次未找到。只说明大致零视差位置相近，不是等口径0604 coef，更不是未调焦证明。

来源：

- [D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/psf_disparity_shape_metrics.csv:1](D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/psf_disparity_shape_metrics.csv:1)
- [D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/psf_disparity_shape_metrics.csv:21](D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/psf_disparity_shape_metrics.csv:21)
- [D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/psf_view_tracks.csv:1](D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/psf_view_tracks.csv:1)
- [D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/summary.txt:19](D:/BBNC/LF_calibration_v2/scratch/psf_depth_shape_analysis/summary.txt:19)

### OC-06 用户同camera/MLA时间线与旧文档是否冲突？

**用户新事实＋历史文档＋当前元数据分层**。用户本轮明确0526/0526_2/0604同相机同MLA、镜头25/50切换；这三批配置和raw7000×9344相容。对于0524→0526重装是否仍同一硬件，旧inventory明确将0524列为IMX183/MERCURY2、2.4µm、5496×3672，0526列GMAX3265/MARS、3.2µm、9344×7000；存在需要辨认的历史记录/硬件身份冲突。

边界：用户当前描述不能被旧文档自动否决；文档也有已识别过期数字。本次没有相机序列号/采集配置证明；raw大小可以受ROI或模式影响，单凭分辨率不能100%定硬件。

来源：

- [D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_inventory.md:6](D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_inventory.md:6)
- [D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_inventory.md:19](D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_inventory.md:19)
- [D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_inventory.md:41](D:/BBNC/LF_calibration_v2/docs/pipeline/dataset_inventory.md:41)
- [D:/BBNC/LF_calibration_v2/configs/dataset_20260524.py:79](D:/BBNC/LF_calibration_v2/configs/dataset_20260524.py:79)
- [D:/BBNC/LF_calibration_v2/configs/dataset_20260526.py:49](D:/BBNC/LF_calibration_v2/configs/dataset_20260526.py:49)

### OC-07 ROI、binning或中间resize有没有具体支持？

**源代码/sidecar范围只读核查**。v2 avi2tif只抽green并平均，不resize；当前prefield直接按MLA maps remap和裁crop，没有把7000×9344缩成3672×5496的中间步骤。在E:/rawdata/{20260524,20260526,20260526_2,20260604}搜索ini/xml/json/cfg/txt/csv/config/gxfeature/gxpf未找到摄像机ROI/binning/序列号记录。

边界：未找到sidecar不证明相机采集时没用ROI；大小比例也不是一个简单等比缩放。binning/ROI不能改变sensor物理pitch，若2.4/3.2是有效而非物理单位则需另有记录，目前没有。旧legacy脚本确有resize，但未找到这几批使用它产生raw/white的证据。

来源：

- [D:/BBNC/LF_calibration_v2/scripts/tools/avi2tif.py:24](D:/BBNC/LF_calibration_v2/scripts/tools/avi2tif.py:24)
- [D:/BBNC/LF_calibration_v2/scripts/tools/avi2tif.py:41](D:/BBNC/LF_calibration_v2/scripts/tools/avi2tif.py:41)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:89](D:/BBNC/LF_calibration_v2/algorithms/preprocess/no_scan_preprocess.py:89)
- [D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:82](D:/BBNC/LF_calibration_v2/algorithms/preprocess/view_sampling.py:82)

### OC-08 当前最值得做的离线验证与需要确认的信息是什么？

**基于现有证据的提议，尚未执行**。无需马上现场：可在0604自己的14个checker stack上复用现有corner提取，并在共同图像域/相同37views/相同fieldoffset定义下与0526_2比较signed视差对SL深度或PnP平面深度；保持一个版本的角点和warp口径，只比较数据批次。先不重新标定正式资产，也不把不等口径PSF RMS当coef。

边界：当前0604 checker没有公共_z_proj侧车、SL配对有效性低，首先要查匹配/深度有效点，不能直接跑生产field覆盖。需要用户回忆或找到交付/维修记录：0524到底哪台body/MLA；重装发生在0524与0526之间哪一套；0604前是否移过两传感器/镜头/对焦环。这些不用阻塞现有只读工作。

来源：

- [D:/BBNC/LF_calibration_v2/pipelines/run_field_calib.py:56](D:/BBNC/LF_calibration_v2/pipelines/run_field_calib.py:56)
- [D:/BBNC/LF_calibration_v2/algorithms/field_calib_matlab/run_field_calibration.m:161](D:/BBNC/LF_calibration_v2/algorithms/field_calib_matlab/run_field_calibration.m:161)
- [D:/BBNC/LF_calibration_v2/archive/field_disparity_analysis/disparity_depth_sampling_comparison.py:14](D:/BBNC/LF_calibration_v2/archive/field_disparity_analysis/disparity_depth_sampling_comparison.py:14)

## 信息不足如何表述

目前可以说“0526_2与0604沿用同一套前端提取资产，独立中心内参的成像尺度接近，已有PSF视差在约一米附近过零”。不能说“已证明没调焦”或“0604的coef与0526_2一致”。

0524与0526之间的硬件身份冲突应保留为待辨认的历史事实：用户记忆、旧文档、raw尺寸、物理pitch各自说明不同事情，不替任何一方补猜结论。

