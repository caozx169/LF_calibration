# 全SL棋盘来源盘点与闭环

2026-09-30。初始376份待解码候选已全部完成，0失败；另为H/E别名边界补解3份，合计379份。现存源数据、生产参数和设备未改。完整逐样本源路径、SDK/坐标约定、结果关联及排除理由见[source_inventory.json](source_inventory.json)；机器可读闭环见[source_closure.json](source_closure.json)。

本次覆盖85个既有完整gray+XYZ目录、114个原始MPDAT工作组，以及P16近期双板。数量含非棋盘和副本，不等于独立棋盘帧。未知命名的48个原始SL组另读首/中/末138张代表图，中文路径SDK失败的3张经保留原文件的ASCII路径副本解决，最终预览0失败。

**仍未证实的unknown另列：** 48个其他原始SL场景组只做首/中/末代表图审阅；未逐帧查看的成员目标类型仍为unknown，不能声称每张都不存在棋盘。名义尺寸、LF身份或处理域不明也不以推测补齐。本轮覆盖限定为已定位棋盘候选。

## 最终处理状态

| 状态 | 实际处理 |
|---|---|
| 已解码 | 初始376/376成功，追加3/3成功；每个输出有_source.json绑定MPDAT、LF同目录/时间戳来源、SDK2.4.7.0与坐标X/Ynative、Z=1500-Znative。 |
| 已测/检测失败 | Native结果逐源关联到*/sl_native/summary.json；失败和QA排除保留在分母。持续总表sl_measurement_coverage.json由量测任务维护。 |
| 精确副本 | source_duplicates.json证明222簇/288冗余gray+XYZ数值完全相同；仅原始2304记录范围，含非棋盘，不据此宣传独立棋盘总数。 |
| 同灰度、mask不同 | 274对灰度完全相同；所查13种来源组代表共同有限XYZ差为0，但有效mask不同且哨兵归一未消除差异。是保留处理版本，不能充作新独立拍照。 |
| 明确非棋盘 | H50923全20图静物；H1031board全22图字母板；2024 characterboard代表为随机字符；0813/0814及H0509部分board/calib为USAF。 |
| 图像不支持格点 | D41008全30幅饱和白板，无可用棋盘角点；不编板规格。 |
| 混合/遮挡 | D41013real混棋盘/字符板副本；D0820board混USAF与0901棋盘副本；D1202real棋盘被雕像遮挡，已交检测，不能按real名排除。 |
| 缺XYZ或配对 | P16old0806的40accuracy仅SL scalarZ/texture，nativeXYZ/K未证；111标定raw是LF-only；球支线非LF棋盘pair。 |
| 名义/外参边界 | H9月、密棋盘、单页/未定域数据可测原生mm格距，不以缺名义尺寸为由不测；完整LF–SL对照仍按LF身份、名义尺与图域条件分别解释。 |

## P16两板分开

- 普通棋盘：独立native检测中位约20.07490mm，nominal未知，结果P16_20260924/sl_native。
- ChArUco：保存15mm metadata，ID约束56有效角点/78邻边，中位15.03835mm；19长跨距折算单格中位15.02939mm。结果P16_20260924_charuco_native。
- 两者仍只有一个顺序采集场景。未用T、模型或尺度拟合改格距，不能成为多姿态外参验收。

## 去重和来源陷阱

- D41013real中15套checkboard、14套characterboard与本批对应目录gray+XYZ精确相同。
- D0820board有33套与D0901boardgray+XYZ精确相同；不能把旧混合目录直接当全部0820拍照。
- E0802pose3与D0802的17套、H0509checkboard与D0814的15套、E0901board与D0901等灰度完全相同，但NaN/有效域处理不同。来源映射见source_duplicates.json及source_duplicate_variants.json，禁止计新独立帧。
- 新MPDAT解码严格沿现有process_mpdat；该历史函数没有传播SDK mask byte。旧cache可能另加无效/范围筛选，因此同灰度并不保证全图XYZ有效mask相同；本审计没有为追求一致随意加范围阈值。
- E1031/checkboard/00019实为电脑场景，灰度同当前1031 real2/00019；不要被目录名和LF文件日期误导。H50903/00001是额外真棋盘，不能按整H根与E同名就排除，已单独交原生量测。

## 每组源的闭环索引

| 源组 | 原MPDAT数量 | 新解码成功 | 状态及理由 |
|---|---:|---:|---|
| D_20240925__root | 17 | 0 | cache_or_source_identity_boundary：See explicit per-source cache/alias/target evidence; not a new independent checkerboard batch. |
| D_20241008__root | 30 | 0 | cache_or_source_identity_boundary：See explicit per-source cache/alias/target evidence; not a new independent checkerboard batch. |
| E_20250802__checkboard_pose1 | 20 | 20 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250802__checkboard_pose2 | 14 | 14 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250802__checkboard_pose3 | 17 | 17 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250802__checkboard_pose6 | 13 | 13 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250802__checkboard_pose7 | 20 | 20 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250802__continue | 11 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose1 | 71 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose2 | 51 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose3 | 382 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose4 | 870 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose5 | 601 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose6 | 14 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose7 | 35 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__continue_pose8 | 155 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250802__mtf_pose3 | 31 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20250813__board | 9 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20250813__checkboard | 16 | 1 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250814__test2 | 5 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20250820__board | 16 | 16 | confirmed_non_checker_or_representative_non_checker：USAF in original source16; old D board49 is a mixed/copied directory |
| E_20250820__board2 | 19 | 19 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250820__checkboard | 32 | 32 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250901__board | 49 | 49 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250901__real | 31 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20250903__checkboard | 29 | 29 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20250903__depth | 28 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20250903__mtf | 25 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20251031__checkboard | 2 | 2 | mixed_alias_extra3_verified：00001 gray equals canonical1031 checkerboard00001; 00019 is computer scene and gray equals1031 real2/00019, not checkerboard. LF filename date must not be used to label SL board. |
| E_20251222__checkboard | 44 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20251222__checkboard2 | 26 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20251222__pointboard | 36 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20251222__real1 | 107 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20251223__checkboard | 19 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20251223__checkboardfix | 15 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20251223__checkfix | 18 | 18 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20251223__psf1 | 20 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20251223__psf2 | 21 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20251223__psffix | 39 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20251223__real | 22 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20251223__realfix | 18 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260318__checker | 25 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260318__psf | 83 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260318__real1 | 16 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260318__real2 | 11 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260319__checker | 37 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260319__checker2 | 30 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260319__real | 10 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260418__checker | 30 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260418__dot | 23 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260418__psf | 45 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260418__real | 31 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260524__checker | 27 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260524__checker2 | 22 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260524__pointboard | 11 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260524__real | 32 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260526__checker | 16 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260526__real | 12 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260526_2__checker | 32 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| E_20260526_2__real | 31 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| E_20260604__checker | 15 | 1 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| E_20260604__psf | 23 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| H_20250509__board | 8 | 8 | confirmed_non_checker_or_representative_non_checker：USAF target in first/last images |
| H_20250509__board2 | 27 | 27 | confirmed_non_checker_or_representative_non_checker：USAF target in first/last images |
| H_20250509__calib | 6 | 6 | confirmed_non_checker_or_representative_non_checker：USAF target in first/last images |
| H_20250509__calib2 | 4 | 4 | confirmed_non_checker_or_representative_non_checker：USAF target in first/last images |
| H_20250509__calib3 | 5 | 5 | confirmed_non_checker_or_representative_non_checker：USAF target in first/last images |
| H_20250509__checkboard | 15 | 15 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| H_20250509__test1 | 1 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250509__test2 | 5 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250509__test3 | 5 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250509__test4 | 5 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250509__test5 | 5 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250514__depth | 1 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250802__checkboard_pose1 | 20 | 0 | duplicate_working_alias：Canonical working source E_20250802__checkboard_pose1; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__checkboard_pose2 | 14 | 0 | duplicate_working_alias：Canonical working source E_20250802__checkboard_pose2; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__checkboard_pose3 | 17 | 0 | duplicate_working_alias：Canonical working source E_20250802__checkboard_pose3; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__checkboard_pose6 | 13 | 0 | duplicate_working_alias：Canonical working source E_20250802__checkboard_pose6; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__checkboard_pose7 | 20 | 0 | duplicate_working_alias：Canonical working source E_20250802__checkboard_pose7; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue | 11 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose1 | 71 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose1; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose2 | 51 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose2; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose3 | 382 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose3; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose4 | 870 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose4; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose5 | 601 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose5; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose6 | 14 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose6; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose7 | 35 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose7; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__continue_pose8 | 155 | 0 | duplicate_working_alias：Canonical working source E_20250802__continue_pose8; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250802__mtf_pose3 | 31 | 0 | duplicate_working_alias：Canonical working source E_20250802__mtf_pose3; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250819__board | 16 | 0 | duplicate_working_alias：Canonical working source E_20250820__board; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250819__board2 | 19 | 0 | duplicate_working_alias：Canonical working source E_20250820__board2; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250819__checkboard | 32 | 0 | duplicate_working_alias：Canonical working source E_20250820__checkboard; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250819__test | 5 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250819__test2 | 5 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250819__tmp | 5 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250819__tmp2 | 1 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250901__board | 49 | 0 | duplicate_working_alias：Canonical working source E_20250901__board; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250901__real | 31 | 0 | duplicate_working_alias：Canonical working source E_20250901__real; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250903__00001 | 1 | 1 | additional_checker_identified_and_handed_to_native_measurement：H-only raw group not present in E mirror; one genuine checker image, no gray match in1031 caches; standalone native measurement, nominal/LF identity unestablished. |
| H_20250903__checkboard | 29 | 0 | duplicate_working_alias：Canonical working source E_20250903__checkboard; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250903__depth | 28 | 0 | duplicate_working_alias：Canonical working source E_20250903__depth; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250903__mtf | 25 | 0 | duplicate_working_alias：Canonical working source E_20250903__mtf; see name/size/source evidence. No binary parity or independent-pose claim. |
| H_20250916__202509161 | 2 | 2 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| H_20250917__bdb | 15 | 15 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| H_20250917__hua | 15 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20250918__timestamp_groups | 3 | 3 | decoded_complete_native_result_linked：All selected MPDAT outputs exist; result references include any target/detection failures. Nominal or LF pairing limitations remain per source. |
| H_20250923__timestamp_groups | 20 | 20 | confirmed_non_checker_or_representative_non_checker：20/20 images are boxes/bottles/cables, no checkerboard |
| H_20251031__board | 22 | 22 | confirmed_non_checker_or_representative_non_checker：22/22 images are alphabet character target, no checkerboard |
| H_20251031__checkboard | 24 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| H_20251031__checkboard2 | 30 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| H_20251031__mtf | 22 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_20251031__real | 32 | 0 | existing_cache_native_result_or_target_QA：Use retained native cache and per-cache result/classification; no duplicate decoding required. |
| H_20251109__real | 34 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |
| H_项目验收__课题四 | 46 | 0 | not_checker_in_representative_source_images：Read first/middle/last raw SL intensities (or all if fewer): robot, object, pointboard, USAF or texture; not newly identified checkerboard. Representative sampling is not an exhaustive assertion about every scene frame. |

## 既有缓存目录

| 缓存目录 | 套数 | 状态 |
|---|---:|---|
| D:\BBNC\Dataset\20240925 | 17 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241008 | 30 | no_usable_checker_grid_in_all_30_images：全30图为饱和白板，没有可定位棋盘格；不从空白推断实体板规格。 |
| D:\BBNC\Dataset\20241013\raw\depth\characterboard | 14 | non_checker_target_in_representative_images：首尾为随机字符/噪声四象限板，不是棋盘。 |
| D:\BBNC\Dataset\20241013\raw\depth\checkboard | 15 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241013\raw\depth\real | 41 | mixed_target_native_measured_with_duplicates：真实棋盘与字符板/场景混合；15checkboard+14characterboard为gray和XYZ精确副本，另有其他记录；不可计41独立棋盘。 |
| D:\BBNC\Dataset\20241025\raw\depth\characterboard | 15 | non_checker_target_in_representative_images：首尾为随机字符/噪声四象限板，不是棋盘。 |
| D:\BBNC\Dataset\20241025\raw\depth\checkboard | 30 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241025\raw\depth\real | 40 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20241111\raw\depth\characterboard | 15 | non_checker_target_in_representative_images：首尾为随机字符/噪声四象限板，不是棋盘。 |
| D:\BBNC\Dataset\20241111\raw\depth\checkboard | 20 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241111\raw\depth\real | 15 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20241120\checkboard | 1 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241125\raw\depth\characterboard | 4 | non_checker_target_in_representative_images：首尾为随机字符/噪声四象限板，不是棋盘。 |
| D:\BBNC\Dataset\20241125\raw\depth\checkboard | 14 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241125\raw\depth\real | 25 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20241125\raw\depth\video | 108 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20241126\raw\depth\characterboard | 15 | non_checker_target_in_representative_images：首尾为随机字符/噪声四象限板，不是棋盘。 |
| D:\BBNC\Dataset\20241126\raw\depth\checkboard | 22 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241126\raw\depth\real | 15 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20241202\depth\checkboard | 15 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241202\depth\real | 9 | occluded_checker_background_native_attempted：棋盘在雕像背景，遮挡须保留检测失败/可见子集；未定尺度LF不能完整外参对照。 |
| D:\BBNC\Dataset\20241224\depth\checkboard | 12 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20241224\depth\real | 45 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250317\depth\checkboard | 12 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250317\depth\real | 15 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250413\depth | 1 | source_or_pattern_limited：保留源路径和目标/配对限制，需按其他关联证据解释，未宣称已测。 |
| D:\BBNC\Dataset\20250414\depth\checkboard | 9 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250414\depth\focuschange | 6 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250414\depth\real | 3 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250514\raw\depth\badlabels | 12 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250514\raw\depth\checkboard | 10 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250514\raw\depth\goodlabels | 4 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250515_1\raw\depth\badlabels | 16 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250515_1\raw\depth\checkboard | 10 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250515_2\raw\depth\checkboard | 10 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250515_2\raw\depth\goodlabels_action2_light_010 | 8 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250515_2\raw\depth\goodlabels_action2_light_101 | 10 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250515_2\raw\depth\goodlabels_action3_light_010 | 7 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250515_2\raw\depth\goodlabels_action3_light_101 | 7 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250515_2\raw\depth\goodlabels_noaction_light_111 | 15 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250802\raw\depth\checkboard_pose3 | 17 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250802\raw\depth\mtf_pose3 | 31 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20250813\raw\depth\board | 9 | non_checker_USAF_target：代表图为USAF分辨率板；规则假角点不算棋盘格。 |
| D:\BBNC\Dataset\20250813\raw\depth\checkboard | 15 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250814\raw\depth\board | 8 | non_checker_USAF_target：代表图为USAF分辨率板；规则假角点不算棋盘格。 |
| D:\BBNC\Dataset\20250814\raw\depth\calib | 6 | non_checker_USAF_target：代表图为USAF分辨率板；规则假角点不算棋盘格。 |
| D:\BBNC\Dataset\20250814\raw\depth\checkboard | 15 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250814\raw\depth\test2 | 5 | non_checker_USAF_target：代表图为USAF分辨率板；规则假角点不算棋盘格。 |
| D:\BBNC\Dataset\20250820\raw\depth\board | 49 | mixed_USAF_and_checker_native_measured：不可整组排除，逐图QA；board中33套gray+XYZ与0901board精确相同。 |
| D:\BBNC\Dataset\20250820\raw\depth\board2 | 19 | mixed_USAF_and_checker_native_measured：不可整组排除，逐图QA；board中33套gray+XYZ与0901board精确相同。 |
| D:\BBNC\Dataset\20250820\raw\depth\checkboard | 32 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250901\raw\depth\board | 49 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250903\raw\depth\checkboard | 29 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20250903\raw\depth\depth | 28 | source_or_pattern_limited：保留源路径和目标/配对限制，需按其他关联证据解释，未宣称已测。 |
| D:\BBNC\Dataset\20250903\raw\depth\mtf | 25 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251031\noscan\checkboard_remap | 24 | source_or_pattern_limited：保留源路径和目标/配对限制，需按其他关联证据解释，未宣称已测。 |
| D:\BBNC\Dataset\20251031\noscan\real2_remap | 34 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251031\noscan\real_remap | 32 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251031\noscan2\real | 32 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251031\noscan2\real2 | 34 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251031\noscan3\depth_cache\checkerboard | 24 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20251031\noscan3\depth_cache\checkerboard2 | 30 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20251031\noscan3\depth_cache\real1 | 32 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251031\noscan3\depth_cache\real2 | 34 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251222\checkboard | 44 | source_or_pattern_limited：保留源路径和目标/配对限制，需按其他关联证据解释，未宣称已测。 |
| D:\BBNC\Dataset\20251222\checkboard2 | 26 | source_or_pattern_limited：保留源路径和目标/配对限制，需按其他关联证据解释，未宣称已测。 |
| D:\BBNC\Dataset\20251222\depth_cache\checkerboard | 44 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20251222\depth_cache\checkerboard2 | 26 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20251222\depth_cache\pointboard | 36 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251222\depth_cache\real1 | 107 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\20251223\checkboard | 19 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20251223\checkboardfix | 15 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260318\checker | 25 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260319\checker2_remap | 30 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260319\checker_remap | 37 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260418\checker | 30 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260524\checker2_remap | 22 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260524\checker_remap | 27 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260526\checker_remap | 16 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260526_2\checker_remap | 32 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260604\depth_cache\checkerboard | 14 | native_measurement_executed：真实结果见关联summary；检测/QA失败也在分母，不把可执行当已通过。 |
| D:\BBNC\Dataset\20260604\depth_cache\psf | 23 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |
| D:\BBNC\Dataset\tmp\raw\depth\characterboard | 15 | non_checker_target_in_representative_images：首尾为随机字符/噪声四象限板，不是棋盘。 |
| D:\BBNC\Dataset\tmp\raw\depth\checkboard | 20 | source_or_pattern_limited：保留源路径和目标/配对限制，需按其他关联证据解释，未宣称已测。 |
| D:\BBNC\Dataset\tmp\raw\depth\real | 15 | non_checker_scene_in_representative_images：代表首尾为机器人、雕像、点板、USAF或非棋盘纹理；非本次棋盘格距对象。 |

## 可复用入口

- `D:\BBNC\LF_calibration_v2\scripts\calibration_validation\inventory_all_sl_sources.py`
- `D:\BBNC\LF_calibration_v2\scripts\calibration_validation\decode_inventory_mpdat.py`
- `D:\BBNC\LF_calibration_v2\scripts\calibration_validation\preview_sl_source_groups.py`
- `D:\BBNC\LF_calibration_v2\scripts\calibration_validation\measure_p16_charuco_native.py`
- `D:\BBNC\LF_calibration_v2\scripts\calibration_validation\audit_sl_source_duplicates.py`

脚本已迁到scripts/calibration_validation；tmp副本仅保留原执行版本。解码只读MPDAT，不创建或连接sensor。SDK安装路径/版本、坐标与mask边界都在逐帧manifest；P16 SDK原生产版本未由capture独立记录，不冒用本机解码SDK版本。
