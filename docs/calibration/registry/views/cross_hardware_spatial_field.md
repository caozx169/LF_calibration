# 空间标定收益 × 硬件绑定（SF簇）

> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。

格式 `raw→field (胜帧/总帧) 结论`；**+**＝field更好且名义帧级p<0.05，**−**＝显著变差，ns＝未检出差异，↓/↑＝无检验只有方向。
各列协议、观察器与参考不同，不能横向排名；数值优先取已核对的源值。绑定等级：user_confirmed/file_verified＝已绑定，fingerprint＝仅格点尺寸指纹。

## MLA-65MP-9x9

| 批次 | 相机/MLA/镜头绑定 | E25 LK13 interleaved5 | E25 LK13 depth3 | 旧37角点 interleaved5 | E43 index5 | E43 depth3 | E43 fov3 | E28 会话 |
|---|---|---|---|---|---|---|---|---|
| DS-20241013 | fingerprint/fingerprint/?(unknown) | 11.73→7.50 (15/15) **+** | 10.96→7.25 (15/15) **+** | — | — | — | — | — |
| DS-20241111 | fingerprint/fingerprint/?(unknown) | 13.87→5.89 (20/20) **+** | 13.75→6.09 (20/20) **+** | — | — | — | — | — |
| DS-20241125 | fingerprint/fingerprint/?(unknown) | 26.02→17.13 (13/14) **+** | 25.59→18.30 (12/14) ns | — | — | — | — | — |
| DS-20250514 | fingerprint/fingerprint/LENS-35(fingerprint) | 334.11→140.27 (9/10) **+** | 2389.44→186.78 (8/10) **+** | — | — | — | — | — |
| DS-20250515_1 | fingerprint/fingerprint/LENS-35(fingerprint) | 193.41→97.55 (10/10) **+** | 548.55→124.22 (10/10) **+** | — | — | — | — | — |
| DS-20250515_2 | fingerprint/fingerprint/50mm?(fingerprint) | 37.03→23.34 (10/10) **+** | 40.90→24.42 (10/10) **+** | — | — | — | — | — |
| DS-20250802 | fingerprint/fingerprint/50mm?(fingerprint) | 39.75→28.69 (16/16) **+** | 38.81→28.17 (16/16) **+** | — | — | — | — | — |
| DS-20250813 | fingerprint/fingerprint/?(unknown) | 14.54→7.48 (14/15) **+** | 13.04→11.97 (10/15) ns | — | — | — | — | — |
| DS-20250820 | fingerprint/fingerprint/?(unknown) | 17.80→4.68 (28/28) **+** | 18.66→4.83 (28/28) **+** | — | — | — | — | — |
| DS-20250901 | fingerprint/fingerprint/?(unknown) | 22.32→9.73 (33/36) **+** | 25.27→14.53 (30/36) **+** | — | — | — | — | — |
| DS-20250903 | fingerprint/fingerprint/?(unknown) | 13.34→6.97 (27/29) **+** | 18.19→9.39 (27/29) **+** | 13.31→6.94 **+** | — | — | — | — |
| DS-20251031 | user_confirmed/user_confirmed/LENS-105-F2.8(user_confirmed) | 14.45→7.62 (23/24) **+** | 24.40→11.48 (22/24) **+** | — | 13.25→5.28 (23/24) **+** | 24.39→10.13 (23/24) **+** | 14.58→6.01 (23/24) **+** | — |
| DS-20251222 | user_confirmed/user_confirmed/LENS-105-F2.8(user_confirmed) | 12.54→7.25 (41/44) **+** | 13.27→11.71 (36/44) **+** | 12.48→7.87 ↓ | 12.33→6.07 (43/43) **+** | 13.43→11.26 (31/43) **+** | 12.46→8.00 (38/43) **+** | — |
| DS-20260526 | user_confirmed/user_confirmed/LENS-25-F2.8(user_confirmed) | 41.31→30.31 (11/11) **+** | 46.25→32.57 (10/11) **+** | 39.35→27.67 **+** | 47.86→35.59 (14/16) **+** | 48.05→37.89 (14/16) **+** | 48.16→35.88 (15/16) **+** | — |
| DS-20260526_2 | user_confirmed/user_confirmed/LENS-50-F2.8(user_confirmed) | 16.76→7.58 (25/25) **+** | 21.74→11.49 (25/25) **+** | 19.67→9.39 **+** | 18.84→6.01 (32/32) **+** | 22.79→12.06 (28/32) **+** | 19.22→6.52 (32/32) **+** | — |
| DS-ubuntu-0703 | fingerprint/fingerprint/50mm?(historical_config) | — | — | — | — | — | — | 26.58→14.75 (132/143) **+** |
| DS-ubuntu-0704 | fingerprint/fingerprint/50mm?(historical_config) | — | — | — | — | — | — | 25.09→10.40 (90/95) **+** |
| DS-ubuntu-0709 | fingerprint/fingerprint/50mm?(historical_config) | — | — | — | — | — | — | 18.78→9.47 (89/95) **+** |
| DS-ubuntu-0811 | fingerprint/fingerprint/?(unknown) | — | — | — | — | — | — | 11.23→4.58 (68/68) **+** |
| DS-ubuntu-0916 | fingerprint/fingerprint/LENS-105-F2.8(historical_config) | — | — | — | — | — | — | 20.58→17.25 (12/17) **+** |

## MLA-20MP-9x9

| 批次 | 相机/MLA/镜头绑定 | E25 LK13 interleaved5 | E25 LK13 depth3 | 旧37角点 interleaved5 | E43 index5 | E43 depth3 | E43 fov3 | E28 会话 |
|---|---|---|---|---|---|---|---|---|
| DS-20260319 `SR-01` | fingerprint/fingerprint/50mm?(historical_config) | 61.53→59.47 (23/37) ns | 67.14→76.60 (23/37) ns | 56.21→56.26 ns | — | — | — | — |
| DS-20260524 `SR-01` | historical_config/fingerprint/LENS-50-F1.8(historical_config) | 24.25→23.85 (14/27) ns | 39.41→43.66 (5/27) **−** | 20.97→20.37 ns | 16.07→15.53 (13/27) ns | 27.90→29.08 (13/27) ns | 17.45→17.96 (15/27) ns | — |

## 读法

- 正向结果全部落在 `MLA-65MP-9x9` 组；其中只有1031/1222/0526/0526_2四批为用户确认绑定，其余为格点指纹。
- `MLA-20MP-9x9` 组是试点范围内唯一另一相机本体（配置记录＋格点指纹），两批均受 SR-01 约束；见 SF-11 与 SR-01 的 confound 字段。
- `MLA-MER3-7x7` 尚无空间校正结果（SF-11 的首个可判别对象）。
