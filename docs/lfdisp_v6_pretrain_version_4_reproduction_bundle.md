# `lfdisp_v6_pretrain_version_4` 完整复现与数据交接包

> 生成日期：2026-07-10。训练侧事实来自 A1003 实机；pointboard 生成链来自 `D:\BBNC\LF_calibration_v2` 当前仓库及其 Git 历史。本文是单文件 Markdown 文本包；TIFF/MAT 二进制不转成 base64，而以真实路径、大小、SHA256 和精确复制命令交付。

## 0. 结论与交付状态

`lfdisp_v6_pretrain_version_4` 在 A1003 上的实际目录是 `/home/disk1/LFdisp/exps/V6Pretrain/version_4`。当前 `/home/caozx/LFdisp` 是脏工作树，因此本文不拿当前 checkout 充当历史源码；严格对应关系一律以该实验目录自己的 `backup/configs/`、`backup/scripts/`、根 `run.sh` 和 `hparams.yaml` 为准。

| 要求 | 状态 | 证据/处理 |
|---|---|---|
| 严格对应的 `configs/` | 完整 | 内嵌 111 个文件，逐文件 SHA256 |
| 严格对应的 `scripts/` | 完整 | 内嵌 12 个文件，逐文件 SHA256 |
| 原始命令与 `run.sh` | 完整 | 实验根 `run.sh` 原文、单行命令、恢复出的 override 列表 |
| 原始 `.hydra/config.yaml`、`overrides.yaml` | 原文件不存在 | 配置明确 `hydra.output_subdir: null`；用完整 `hparams.yaml` 与根 `run.sh` 分别作为 composed config / overrides 的可审计恢复件 |
| conda 与版本 | 完整但带时间语义 | 2026-07-10 live export；核心包安装时间早于训练，checkpoint 另证 Lightning 版本 |
| 真实最小样例 | 完整 manifest | 36 行 `pointboard.txt` + `00002` TIFF/depth + 两个 MAT，含哈希和元数据 |
| 历史 pointboard 生成脚本 | 完整 | Git 历史提交中的单体生成脚本、同提交 config/wrapper；另附当前拆分链 |
| V6 real-data fine-tune | 存在 | `V6RealFT` canonical v2，以及直接继承 Pretrain v4 的 v4/v5 命令 |

关键语义：这个 `V6Pretrain/version_4` 的所有 real/pointboard **训练权重均为 0**；真实数据仍在 validation/evaluation 配置中。所以下面的 pointboard 样例是该 run 的真实数据加载/评估最小样例，不是声称它参与了 v4 pretrain 梯度更新。

## 1. 来源与严格对应关系

````text
experiment=/home/disk1/LFdisp/exps/V6Pretrain/version_4
/home/disk1/LFdisp/exps/V6Pretrain/version_4/run.sh|1589|2026-06-17 20:51:35.659704740 +0800
/home/disk1/LFdisp/exps/V6Pretrain/version_4/hparams.yaml|113630|2026-06-17 20:52:10.020347773 +0800
/home/disk1/LFdisp/exps/V6Pretrain/version_4/backup/scripts/run.sh|19505|2026-06-16 01:33:39.634741776 +0800
fe18b5b02c2dd5fe0a70b89efc8bc2ed5c3c1d7d4f64226f46b6606b60c23df7  /home/disk1/LFdisp/exps/V6Pretrain/version_4/run.sh
1d75c4a3e19731bc73c7f9b547f21b3c774e171b01450ff20505540cb003244d  /home/disk1/LFdisp/exps/V6Pretrain/version_4/hparams.yaml
d0c8c766c8a16af47d8ca3754714d4301c82e19bc2804700b704768620662b19  /home/disk1/LFdisp/exps/V6Pretrain/version_4/backup/scripts/run.sh
.hydra=ABSENT
current_repo_head=03981743ebf35273cb90422839e67e8483998aae
current_repo_worktree=DIRTY
````

`configs/` manifest digest：`ebdb2d6b3c668a2fc7855f758df2b46e2e101a373da2f9c41e37017a22eba103`；`scripts/` manifest digest：`32ebaef2fb5a09feabe25aa6d2273c5ab4d3388d3359700888503e32919b280c`；合并 manifest digest：`81e17902061f9aafcc2a599a278796acbef18c67d7919803710d695a8db5672b`。digest 的输入格式为每行 `<sha256><两个空格><相对路径>`，按路径排序。

### 1.1 逐文件 SHA256 manifest

| 路径 | 字节 | SHA256 |
|---|---:|---|
| `configs/callbacks/monitor_dispnetv3_minimal.yaml` | 522 | `192c3ef6592d706d7e14ca22e7108dfae2151d51c1875b322744fb3ee7f5a192` |
| `configs/config_base.yaml` | 1914 | `b82a1576b400ac943b737d628516fdca0a85565a7d3f1a31e81dedf8025453cb` |
| `configs/evaluation/full_mesh.yaml` | 5732 | `e6b732d852a065788c0292c084cee38806c9e2b6f701aa79e677e031181ad378` |
| `configs/evaluation/hci_basic.yaml` | 1123 | `6d0bbdce8f9d116ea179112e7b44fb8927b71d5a0a47abb0aa8376d387425386` |
| `configs/evaluation/hci_real2s.yaml` | 2559 | `381a241d5334d659d874813a4483d11600b8d5f431fcbb35767841466dbe6225` |
| `configs/evaluation/hci_sr_proxy.yaml` | 815 | `5dac7ebf3b3c45a707709286d3cd060779a055975ab0a84f238c148db86e82db` |
| `configs/evaluation/hci_sr_replay.yaml` | 918 | `209308a80ae7183c6d9ae73ca3116271891c67001db75b4882e24e38efa5db9c` |
| `configs/evaluation/real81_pointboard_nomesh.yaml` | 6285 | `fd19af9a14ac0c2dfaaf29787c344b0c678a4d16f01cfd2277f943f7a26ae130` |
| `configs/evaluation/real_nomesh.yaml` | 4911 | `a8f51b0738a11098aad7deb4468b406e00f6a39e3baa43d88298437f301a3393` |
| `configs/evaluation/sr.yaml` | 3843 | `0b5a8eaa08869440dd4b353be4fabbe1761f7b653d793a21ec2aa7f742fca8cb` |
| `configs/experiments/baseline_esmnet_dense9x9.yaml` | 1713 | `e1b957832a841a8ddef7cbc26e4af024d11d1a49b54917eb7f11bcc24a62a8b0` |
| `configs/experiments/baseline_oacc_dense9x9.yaml` | 1702 | `82ca04381f630f449a84544c7f31b6459b6d6f41c47bc275670e081e66b86168` |
| `configs/experiments/baseline_planedistgdisp_dense5x5.yaml` | 1232 | `1e6862433346af5ef9ad23ab332136e3ee03b580fc6a5e0f23bf91c6c4c83b27` |
| `configs/experiments/baseline_planedistgdisp_dense9x9.yaml` | 1729 | `25067d9d9a08104d9833e9059d264a62be92652184ac891087b0ed896b12b437` |
| `configs/experiments/dispnetv5_rgb_tartan_mix.yaml` | 1169 | `cfb6263d64602496b880d5dc7fc75b61f49d38b1b29b73177576c0078a00b3e9` |
| `configs/experiments/fullres_gru_ablation.yaml` | 1389 | `651e602675addaf5279c765ea592c040dba9b84bd4d24fb21829ca90bdb4c352` |
| `configs/experiments/hci_stable_repro.yaml` | 702 | `0d40c198fab5722fb36be7f2a7fadc0eeec502bfb6b078c29428526d4d9111e9` |
| `configs/experiments/hyper_residual.yaml` | 1384 | `64b052cd04be54c68dba3ab75b7913960d87def708591ffabf01f3bd9de3509d` |
| `configs/experiments/mono_real_sr_aux.yaml` | 2103 | `13bdd69d22db04bcb4652293e9a0a1fadd63f7f2ebdfab06687278d99a00cd92` |
| `configs/experiments/multiresolution.yaml` | 3345 | `fa280f82b5dbd711a1c886dc1c840db460a73108c915126b6dfaf09e7d202485` |
| `configs/experiments/real_finetune_domain.yaml` | 1010 | `e1841dc0d4134f9889d43d7030c3f8164abc88dd70742d3f3f73af3236ddf6dd` |
| `configs/experiments/sr_hci.yaml` | 1779 | `f39ef40da4fb423a9e54a422b48e4bf7c2dc1e695c042b50c0f9504186f604b6` |
| `configs/experiments/sr_hci_v5_per_view_corr_direct2048.yaml` | 1496 | `db39353c79421ae20459b15f5a6dd787b4216b3acf25fc3acdd529021e5cffd2` |
| `configs/experiments/sr_hypersim_v5_per_view_corr_hci.yaml` | 2237 | `16afc142d3824570d4a7ff55a4f76a91007d16e0786b44016cd834a1da6005bc` |
| `configs/experiments/sr_mono.yaml` | 2168 | `c7dc52b232153630e078902e8c8202617f2968d1f156232c42e6e3466197a160` |
| `configs/experiments/view81_fullres.yaml` | 1600 | `7e7db718f3168680a3edd95d7370f2eb19f788d982b5ca727e930c1330fa02d7` |
| `configs/experiments/view81_fullres_ft.yaml` | 1542 | `4720f50669a3675fb59a97fd03073b70c39f5a0574d0a6476a7b42e41aa6f906` |
| `configs/experiments/view81_real_l1.yaml` | 1017 | `83edf07bc2a01d73429eee76753c235ddfb3d0b8d6c14be63c7ac347a1ca9a9d` |
| `configs/gpuaug/default.yaml` | 2168 | `ea293572bfb140db05a44dbd574ae4c1f5af577a22eb711f199501f29a9f8e3f` |
| `configs/loss/disp_l1.yaml` | 311 | `9b8bf156870b7ba1eea412e07dfe85745b04d63e5c3f2acdac86dd085919ebff` |
| `configs/loss/esmnet_official.yaml` | 166 | `6528ac51484076f19050f6a7679a820140dc23fe0056f2322556208cb2f56d83` |
| `configs/loss/fullres_gru_v3.yaml` | 957 | `0eb4ba06ba7bcfffc723db8d756a5910b9a25b5b74eba4540860eb7120bf510d` |
| `configs/loss/gru.yaml` | 729 | `3b3162a2acb19553fed000e3f4a717239b7d5598e3143603d5a4e91af00d5f1d` |
| `configs/loss/gru_domain.yaml` | 1733 | `a019348234da6b2f140bcc78546172a3a8cf9b782acc5ef42061ccb29e49fdaa` |
| `configs/loss/gru_only.yaml` | 680 | `9031648ce06c1b033c528db972a9a024f0bd0fc40a1bbe71bd240cee27f3a3e4` |
| `configs/loss/gru_sr_aux.yaml` | 802 | `4d2f2cb01a08bdc4323b5b14cee0696d2c22f569dd6e22094a8f2dd1fa91e867` |
| `configs/loss/l1_ssi_grad.yaml` | 547 | `3364d4304e8b43bf5a8f6246b230fb11086def2c8d9465e48935be42d6de1f89` |
| `configs/loss/l1_ssi_grad_mask_oracle.yaml` | 873 | `3ec392d79ab1e2816c0dc658903f53a4f4ac5df2b0c2597e5964c9eba650b259` |
| `configs/loss/l1_ssi_grad_real_labeled.yaml` | 1186 | `4c3becb1ce7cc5eeac346128a3c8f4138ac95185b4edad7750572ed9eafe6142` |
| `configs/loss/l1_wn_real_labeled.yaml` | 1154 | `c2ef2550abdc49f09f245d24188cb0174700cf27aaa0c43870fc21c3927492b0` |
| `configs/loss/sr_wn.yaml` | 819 | `35b6e5c7dc8246e1f64dc3ddcbf124dd9d12e1b7192690c420aca4e758eeb544` |
| `configs/metric/depth_normal_basic.yaml` | 810 | `f5275929036ce123692fef91d123eba15d8e35ed7981aeb07da7829601f101ff` |
| `configs/metric/disp_and_sr.yaml` | 307 | `6922a77197bf122ecd70a2234ad8c12987f05db42dd8d400138146f53b2175c9` |
| `configs/model/dispnet.yaml` | 330 | `d9223274a6f64262054dc8fe8e1f4860ac56ce174a68d5ee47c23dd1c7682a66` |
| `configs/model/dispnet3d.yaml` | 342 | `e35d8c96876f26f81efda759479ca4d0831a16df752c11606e198e72577aa777` |
| `configs/model/dispnet_gru.yaml` | 338 | `b406d20dbb049f3f09e2c18830a215ec61535b6798ead9fc258cd94d1740949b` |
| `configs/model/dispnet_hourglass.yaml` | 339 | `b108613bb3750ed2824b8ae516e6241a8fe97760747d407c86f32400952bfa57` |
| `configs/model/dispnet_hourglass_mono.yaml` | 298 | `e8d4163b22203995925a13da35988e89ccdce1c3dfeca2f9f478ba88194ef056` |
| `configs/model/dispnet_mono.yaml` | 317 | `8e356dc1260f320077d73e90f6be7d025ab6d452cd2eca4718f597dc7b818586` |
| `configs/model/dispnet_mono_gru.yaml` | 561 | `c544e8acf37dc82d8a36eec2f7b03cbea0df237a6cb21a3e781489b5ecbe96e4` |
| `configs/model/dispnet_mono_gru3d.yaml` | 712 | `3252e679c95c23ba44c581ad06a95574c3a9b3a26e81b00bb425f1ee16311ba5` |
| `configs/model/dispnet_mono_gru3dctx.yaml` | 680 | `248e737a412438c010471d22c320cb53da747669ebd25ab0f7afa9c155aeb0dd` |
| `configs/model/dispnet_mono_gruv2.yaml` | 583 | `a210ad1b24642b86adc098e40ccb3a372907a4da6415c347fcd86fb05566a275` |
| `configs/model/dispnet_oc_gru.yaml` | 522 | `ae1a9a887c568c3bbf3ca57797e34eca911cf18066774d8c10f6632988a66185` |
| `configs/model/dispnetbase.yaml` | 651 | `24ca2eb4d9aba2c20f7a23a605a72629e4e47aa842b0e384a40992c6d357f605` |
| `configs/model/dispnetv2.yaml` | 703 | `cdcd0c91adf62afe781ca5ab18463593eb4846a70958105b4724ade907953f0d` |
| `configs/model/dispnetv3.yaml` | 771 | `c5dbcc3c4763662cc473ec09675e124ed0fd555b9ccc2b794c5c42f6a475de95` |
| `configs/model/dispnetv3_ms_add.yaml` | 323 | `f0f46f20d304aa4112feb71d2ddb573d112b68e463f9a708a0a9baa7a700833d` |
| `configs/model/dispnetv3_ms_concat.yaml` | 213 | `d0f3bc09eb5d9a3fd818b6e53a77d9653c4e0cfdcb5fe85a668980864dfa0a6a` |
| `configs/model/dispnetv3_ms_concat8_stem3_full1.yaml` | 350 | `006ffbfc0020cd3133ccbb4d98aa928964bc0c8b2bf1e989387538900e5da983` |
| `configs/model/dispnetv3_ms_concat_same.yaml` | 198 | `79b2daca4781bff0100ac241f4231c3c06781a51d9638ff06df69e998dbaafa1` |
| `configs/model/dispnetv3_shallow.yaml` | 154 | `50d9d6bfa64e389af917abba1d885aac07c4a05acfe5a7f0f8cd89926c0cd76a` |
| `configs/model/dispnetv4.yaml` | 800 | `d61851bf5f228edf2bc057cd735c946cd9302d0dfb5b2b59b78a200dd7b2093b` |
| `configs/model/dispnetv4_ms.yaml` | 114 | `ec708b4614e99eee791c74434334e254f087d23f048b29bff8bbb6a09134be49` |
| `configs/model/dispnetv5.yaml` | 820 | `3bdb2e268ec6223a875f2879bc7338f2fb583900ee1383f5b30c28c7495bcd99` |
| `configs/model/dispnetv5_ms.yaml` | 114 | `8cf0f5977b9a56fa81b4ed138a67e16c9a5078b8797074943bf23d4bfbd390d6` |
| `configs/model/dispnetv6.yaml` | 943 | `d3701b055094cdf79583efa5a5e4a733da7b70f0f3359252515c04ce5099a224` |
| `configs/model/dispnetv6_ms.yaml` | 114 | `982ae3a81e3c44d083a3fd680ed75233839ba6d99234facd28d61b382c1896f0` |
| `configs/model/esmnet_dense9x9.yaml` | 282 | `ebf266e7c72db28522acbe53700f0143f7630f36040cc60dd409b564e74c81cd` |
| `configs/model/invdepnet.yaml` | 207 | `89c949c46b26a2872dae6abc44f1828fe51c0a7467f359f6cad24ec98ca2aea7` |
| `configs/model/oaccnet_dense9x9.yaml` | 245 | `56caa2455d20cc41cbf9c1b49b4fc197fd02b46227b5605f7415ed643359316a` |
| `configs/model/planedistgdisp_dense5x5.yaml` | 283 | `6028cb9fe8da6bd90673f5e0409af4bc2ae9d3a162dcb0bce46d1ce9890925e7` |
| `configs/model/planedistgdisp_dense9x9.yaml` | 272 | `965cf431b734fc291b5d718a10baf8a2e79cb13fbd83f99e5e5ecf6cfd669fcc` |
| `configs/paths/a100.yaml` | 2729 | `e951e04a8040489abb3346b2fb9f89aae9ebd56ffd6d250768aa1e3c1d5953fa` |
| `configs/sr/convex_b1.yaml` | 118 | `bc9e4130d994a3381f445c22eeef9307ecc5626570938a848dc0f98bcbe833fe` |
| `configs/sr/per_view_corr.yaml` | 139 | `b668be26bc44dd6237d2fd89530b868280caf6c0de82c695a896caa317eeb94c` |
| `configs/train_dataset/hci.yaml` | 325 | `5e8155be00e97c8406157d9b6887a633e08481e4f40c5b2f3eae93472dc7879d` |
| `configs/train_dataset/hci_sr_direct.yaml` | 395 | `f1a44585fae14c3f377bc790dfd0699b04c3f99014fba89a45ea133e8cccded0` |
| `configs/train_dataset/inria.yaml` | 310 | `4d3211fee34b2a7ceac2b06b0a832b9307ef8833513f07f66d2cd7a6b400b1bf` |
| `configs/train_dataset/mono.yaml` | 103 | `256ee6ed6f3dd0dbd5284076368cdac7920b8d8a8ef9987fab673d05e5ada08a` |
| `configs/train_dataset/mono_base.yaml` | 1951 | `287eae205c0b9bd61ec581f66ec6651d41a4ab80fec97fcf210d3b089e59c3a7` |
| `configs/train_dataset/mono_dataset/blendedmvs.yaml` | 307 | `572a71515574fc74da6b9e32f4298bfeb21e837f84ade1a7de19292bfd1a417e` |
| `configs/train_dataset/mono_dataset/fly.yaml` | 183 | `15edc02872f858746b9017517c412560dc2c081626939c572020a79561018600` |
| `configs/train_dataset/mono_dataset/fsd.yaml` | 425 | `93a5eb8844f8c0c7124febc25ee0678005fae2ee3b865edbfe0237dd6cb2b01b` |
| `configs/train_dataset/mono_dataset/hci.yaml` | 302 | `3a5e28e554380e79e6beb0d501836a6397663c71e522ca496973ccce3d58452e` |
| `configs/train_dataset/mono_dataset/hci_mono.yaml` | 201 | `c2ceb967b065f913a56016241f1938706a48f78dca4f24227fde545fc461fc45` |
| `configs/train_dataset/mono_dataset/hypersim.yaml` | 371 | `3389095f2fbe67add7f80cebea9725f496f9fd1223ac85e3e4170018258a4a22` |
| `configs/train_dataset/mono_dataset/irs.yaml` | 422 | `af97dfcabbde5f6da84eb995927e0b14dc61fe5514ebc283081a15e9c86a3a7a` |
| `configs/train_dataset/mono_dataset/omini.yaml` | 253 | `585e8f11b0684a2fdbd9e65a70e406560267c1876dd0d1c8ddb29a1cb6dc4417` |
| `configs/train_dataset/mono_dataset/real.yaml` | 210 | `b24c20be24e4a466a4d1ff652d671874544e32edc89ea567914906ea18fc2adb` |
| `configs/train_dataset/mono_dataset/tartanair.yaml` | 369 | `71c87ad4002c87cec8d4c4938d394397909dd43984ebdd903772bd02ada8d264` |
| `configs/train_dataset/mono_dataset/unrealstereo.yaml` | 311 | `a4c5a9d4af03aede383b16b495ecb65c28c7212c48365c566646219171d5cb94` |
| `configs/train_dataset/mono_dataset/vkitti2.yaml` | 338 | `07548dc13b4141b41d9609c7e35eb9a0beb5f5d010406944519d85e45f9377cc` |
| `configs/train_dataset/mono_lf_mix.yaml` | 3027 | `6dc62bb4336c3918cae7037c4630df82bfc16b285f17c4f5758a74d36526b51f` |
| `configs/train_dataset/mono_lf_real81_pointboard_mix.yaml` | 7397 | `d1f78df22979310aa3addf8bd2eb3e3f7938b6ad5dab37d56f42ef58acfda89e` |
| `configs/train_dataset/monomix.yaml` | 535 | `d752eae407aca62a7d62398e7e74a6e8c56256b0b8ff1da169bfab12cab35be4` |
| `configs/train_dataset/real.yaml` | 248 | `236244b110d668a0f5ce3ebd0a55586ea4b95aa511b7954a0510e4aa392f8be7` |
| `configs/train_dataset/real_domain_mix.yaml` | 575 | `069a993c9af0f1f87d9197759dab1f8334f45de2c859a767079eb70834446271` |
| `configs/train_dataset/urban.yaml` | 310 | `785a40690f5fae236b7eca0d11206003429187ea7269d0ad7a60476352735d0d` |
| `configs/val_dataset/hci.yaml` | 430 | `e9735ae7d254365ec65503c0d490c4d3cf289d2f657ea79516cdaef68f33419d` |
| `configs/val_dataset/hci_real2s.yaml` | 141 | `82f1b4a58ab64e6f02bf307486d73b9ff6c81009d5a39ed1d12bb5698aa37339` |
| `configs/val_dataset/hci_real81_pointboard.yaml` | 1176 | `adaf233cb854882ad37b7c08f61f1449573e0e3a92b0337f18c0ff0bfa09a578` |
| `configs/val_dataset/inria.yaml` | 366 | `e36883639475075895dd10fd4aab4273197000ff86ac3748e66693d1dc5d110c` |
| `configs/val_dataset/mono.yaml` | 301 | `9ea94fe0a84f28c651bf7f9411240d5cfb30b286da8e2230749b4a1ebce312c3` |
| `configs/val_dataset/mono_dataset/fly.yaml` | 109 | `a670ed38a552209225b1289e53439692d653125f84e8b619b20fd17b09425ed0` |
| `configs/val_dataset/mono_dataset/hci_mono.yaml` | 188 | `0f723c532d937ebc636fa06ef7cf436bcbaa08e1d2e77b4eda1db623f67beb8a` |
| `configs/val_dataset/real.yaml` | 270 | `4e1fc7ec8ea4a8523ed298d5b1593511fbfca051e5f8a9d3521060dcc4711dee` |
| `configs/val_dataset/real_766.yaml` | 273 | `ae3b495f7e714a6e2cce45798ab6be8e0926b1e86fefc8449ef9aaec5c028be1` |
| `configs/val_dataset/real_combined.yaml` | 978 | `17b9027aa294b917a5f72ee44a3f077fd15dd1ede0327f67a7a3a73c15dd7c1f` |
| `configs/val_dataset/real_dense9x9.yaml` | 314 | `4ed7018061b86c37753e01bda6e04b433811786c84f6e5325ca6edc59bcb70be` |
| `configs/val_dataset/urban_total.yaml` | 382 | `338780ba61dbe2123b0b40bae7c2d38b8c3ae85e69a93973324e13f858f68267` |
| `scripts/distill_codex_rollouts.py` | 27499 | `fd9ef795733792dba2ad8da83f0dadb4ceefec25847620c909d785f2e221e166` |
| `scripts/eval.sh` | 2990 | `f1c16247d327de58485e3f7505468ed24db8b13736027d9ffe243c9052232123` |
| `scripts/eval_opal_hci_inria.py` | 9858 | `eeb15c82af1c9dfbb73f1d2ac86a4d8652b7edc3b6d63e76f761abfdea080a68` |
| `scripts/run.sh` | 19505 | `d0c8c766c8a16af47d8ca3754714d4301c82e19bc2804700b704768620662b19` |
| `scripts/run_766.sh` | 1166 | `22e39f795279c73d6510d59a129697c733b63d48133aa697521dbb9f8ce9ae27` |
| `scripts/run_a100.sh` | 914 | `76b3d7510ec8526233341568a60a63611df98e6be873c1558fc8d60f22dc6130` |
| `scripts/train_esm_8gpu.sh` | 1099 | `5e46d92d4e96c0bafa5d6eb8473ae0e05804a9ce5e7c703c5fbc967b45571366` |
| `scripts/train_oacc_dense9x9_single_gpu.sh` | 670 | `8e98f1b834d38a5fc3f07280457104b37fee6c2daea8ac638ea543119d87eccd` |
| `scripts/train_plane_5x5_8gpu.sh` | 1160 | `2366fd0d9e81bb3e1443c354966c8a381448494275af6054c9643e48bbde6299` |
| `scripts/train_plane_8gpu.sh` | 1108 | `1c0b80d5b946113c5914fceaf192aa0190fe6eb4dd7523d5ecadc4c8cba0f79c` |
| `scripts/train_sr_aux_hypersim_8gpu.sh` | 272 | `16a9e0ccfc5ca1edc967501f39a03d78fb5472e0fd61ed5385dfcef9aa2000c5` |
| `scripts/watch_esm_ckpts.sh` | 536 | `85556ad81274a94196427216f7a5107c653442f8cf52ba08ec1af5b858bd092e` |

## 2. 原始启动命令、`run.sh` 与 Hydra 证据

### 2.1 原始实验根 `run.sh`（原文，字节级身份见 SHA256）

````bash
python \
    src/train.py \
    experiments=view81_real_l1 \
    loss=l1_wn_real_labeled \
    model=dispnetv6_ms \
    name=V6Pretrain \
    resume=version_4 \
    resume_ckpt_path=/home/disk1/LFdisp/exps/V6Pretrain/version_3/checkpoints/clean_step60000.ckpt \
    cropsize=[480,480] \
    training.devices=[0,1,2,3] \
    training.max_steps=96000 \
    training.batchsize=4 \
    training.accumulate_grad_batches=1 \
    monitor_datasets=[hci] \
    train_dataset.mono_datasets.vkitti2.weight=0.0 \
    train_dataset.datasets.real_S.weight=0.0 \
    train_dataset.datasets.real_M.weight=0.0 \
    train_dataset.datasets.real_SC1.weight=0.0 \
    train_dataset.datasets.real_MC1.weight=0.0 \
    train_dataset.datasets.real2_S.weight=0.0 \
    train_dataset.datasets.real2_M.weight=0.0 \
    train_dataset.datasets.real2_SC1.weight=0.0 \
    train_dataset.datasets.real2_MC1.weight=0.0 \
    train_dataset.datasets.real2_SB.weight=0.0 \
    train_dataset.datasets.real2_MB.weight=0.0 \
    train_dataset.datasets.real2_SBC1.weight=0.0 \
    train_dataset.datasets.real2_MBC1.weight=0.0 \
    train_dataset.datasets.pointboard.weight=0.0 \
    train_dataset.datasets.hci.randomrotaug=true \
    train_dataset.datasets.hci.image_mode=RGB \
    train_dataset.datasets.inria.randomrotaug=true \
    train_dataset.datasets.inria.randomcrop=true \
    train_dataset.datasets.inria.image_mode=RGB \
    train_dataset.datasets.urban.randomrotaug=true \
    train_dataset.datasets.urban.randomcrop=true \
    train_dataset.datasets.urban.image_mode=RGB \
    gpuaug.random_latent_alias_aug=true \
````

对应单行命令：

````bash
python src/train.py experiments=view81_real_l1 loss=l1_wn_real_labeled model=dispnetv6_ms name=V6Pretrain resume=version_4 resume_ckpt_path=/home/disk1/LFdisp/exps/V6Pretrain/version_3/checkpoints/clean_step60000.ckpt 'cropsize=[480,480]' 'training.devices=[0,1,2,3]' training.max_steps=96000 training.batchsize=4 training.accumulate_grad_batches=1 'monitor_datasets=[hci]' train_dataset.mono_datasets.vkitti2.weight=0.0 train_dataset.datasets.real_S.weight=0.0 train_dataset.datasets.real_M.weight=0.0 train_dataset.datasets.real_SC1.weight=0.0 train_dataset.datasets.real_MC1.weight=0.0 train_dataset.datasets.real2_S.weight=0.0 train_dataset.datasets.real2_M.weight=0.0 train_dataset.datasets.real2_SC1.weight=0.0 train_dataset.datasets.real2_MC1.weight=0.0 train_dataset.datasets.real2_SB.weight=0.0 train_dataset.datasets.real2_MB.weight=0.0 train_dataset.datasets.real2_SBC1.weight=0.0 train_dataset.datasets.real2_MBC1.weight=0.0 train_dataset.datasets.pointboard.weight=0.0 train_dataset.datasets.hci.randomrotaug=true train_dataset.datasets.hci.image_mode=RGB train_dataset.datasets.inria.randomrotaug=true train_dataset.datasets.inria.randomcrop=true train_dataset.datasets.inria.image_mode=RGB train_dataset.datasets.urban.randomrotaug=true train_dataset.datasets.urban.randomcrop=true train_dataset.datasets.urban.image_mode=RGB gpuaug.random_latent_alias_aug=true
````

### 2.2 恢复的 `.hydra/overrides.yaml`

原目录未生成 `.hydra/overrides.yaml`。以下列表是从上面的原始 `run.sh` argv 无损解析得到的恢复件；它不是伪称存在过的原文件。

````yaml
- 'experiments=view81_real_l1'
- 'loss=l1_wn_real_labeled'
- 'model=dispnetv6_ms'
- 'name=V6Pretrain'
- 'resume=version_4'
- 'resume_ckpt_path=/home/disk1/LFdisp/exps/V6Pretrain/version_3/checkpoints/clean_step60000.ckpt'
- 'cropsize=[480,480]'
- 'training.devices=[0,1,2,3]'
- 'training.max_steps=96000'
- 'training.batchsize=4'
- 'training.accumulate_grad_batches=1'
- 'monitor_datasets=[hci]'
- 'train_dataset.mono_datasets.vkitti2.weight=0.0'
- 'train_dataset.datasets.real_S.weight=0.0'
- 'train_dataset.datasets.real_M.weight=0.0'
- 'train_dataset.datasets.real_SC1.weight=0.0'
- 'train_dataset.datasets.real_MC1.weight=0.0'
- 'train_dataset.datasets.real2_S.weight=0.0'
- 'train_dataset.datasets.real2_M.weight=0.0'
- 'train_dataset.datasets.real2_SC1.weight=0.0'
- 'train_dataset.datasets.real2_MC1.weight=0.0'
- 'train_dataset.datasets.real2_SB.weight=0.0'
- 'train_dataset.datasets.real2_MB.weight=0.0'
- 'train_dataset.datasets.real2_SBC1.weight=0.0'
- 'train_dataset.datasets.real2_MBC1.weight=0.0'
- 'train_dataset.datasets.pointboard.weight=0.0'
- 'train_dataset.datasets.hci.randomrotaug=true'
- 'train_dataset.datasets.hci.image_mode=RGB'
- 'train_dataset.datasets.inria.randomrotaug=true'
- 'train_dataset.datasets.inria.randomcrop=true'
- 'train_dataset.datasets.inria.image_mode=RGB'
- 'train_dataset.datasets.urban.randomrotaug=true'
- 'train_dataset.datasets.urban.randomcrop=true'
- 'train_dataset.datasets.urban.image_mode=RGB'
- 'gpuaug.random_latent_alias_aug=true'
````

### 2.3 `.hydra/config.yaml` 缺失原因与恢复件

严格搜索确认实验目录没有 `.hydra/`。对应快照 `configs/config_base.yaml` 明确设置 `hydra.output_subdir: null` 和 `hydra.run.dir: .`，所以这是配置导致的未生成，不是本次漏拷。Lightning 在 run 根保存了完整 `hparams.yaml`；本文将其完整内嵌为 composed config 的恢复件。它可复现实验参数，但不能声称与一个从未存在的 `.hydra/config.yaml` 字节相同。

<details>
<summary><code>recovered/.hydra/config.yaml (source: version_4/hparams.yaml)</code></summary>

````yaml
debug: false
lightning_module:
  _target_: model_interface.ModelInterface
name: V6Pretrain
logdir: /home/disk1/LFdisp/exps
log_every_n_steps: 96
logimg_every_n_steps: 9600
val_check_interval: 9600
check_val_every_n_epoch: null
resume: version_4
resume_ckpt_path: /home/disk1/LFdisp/exps/V6Pretrain/version_3/checkpoints/clean_step60000.ckpt
ckpt_path: null
sr: null
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
resize_factor: 1
viewspos:
- - -2
  - 0
- - -1
  - 0
- - 0
  - -2
- - 0
  - -1
- - 0
  - 0
- - 0
  - 1
- - 0
  - 2
- - 1
  - 0
- - 2
  - 0
viewsnum: 9
cropsize:
- 480
- 480
optimizer:
  name: AdamW
  scratch_lr: 0.0005
  finetuned_lr: 5.0e-05
  same_lr: true
  weight_decay: 0.0001
  betas:
  - 0.9
  - 0.999
  eps: 1.0e-08
  scheduler: poly
  warmup_ratio: 0.1
  start_div_factor: 25
  final_div_factor: 50
  power: 0.9
training:
  precision: '32'
  max_epochs: -1
  max_steps: 96000
  batchsize: 4
  num_workers: 4
  accumulate_grad_batches: 1
  devices:
  - 0
  - 1
  - 2
  - 3
  val_check_interval: 1200
  check_val_every_n_epoch: null
  log_every_n_steps: 96
  limit_train_batches: 0.8
  limit_val_batches: 0.8
  gradient_clip_val: 10.0
  num_sanity_val_steps: 1
checkpoint:
  monitor: depth_MAE
  mode: min
  save_top_k: 2
  save_last: false
  filename: v5vis-{step:04d}-{depth_MAE:.4f}
paths:
  mnt0: /home/disk2
  mnt1: /home/disk1
  project_logs: /home/disk1/LFdisp/exps
  project_checkpoints_da: /home/disk1/LFdisp/da_ckpts
  blendedmvs: /home/disk2/blendedmvs
  hypersim: /home/disk2/hypersim
  irs: /home/disk2/irs
  hci: /home/disk2/hci
  hci_mono: /home/disk2/hci/hci
  fly: /home/disk2/flyingthings3d
  omini: /home/disk2/ominiworld
  fsd: /home/disk2/fsd/EXT
  tartanair: /home/disk2/tartanair
  vkitti2: /home/disk2/vkitti2
  unrealstereo4k: /home/disk2/unrealstereo4k
  real: /home/disk2/realdata/20251031
  urban: /home/disk2/urbanlf/train
  urban_root: /home/disk2/urbanlf
  inria: /home/disk2/inrialf/DLFD
  real_766: /home/disk2/realdata/766/01
  real_20241111: /home/disk2/20241111/real
  real_20251222: /home/disk2/realdata/20251222/real
  real_20251031_S: /home/disk2/realdata/20251031/S.txt
  real_20251031_M: /home/disk2/realdata/20251031/M.txt
  real_20251031_SC1: /home/disk2/realdata/20251031/SC1.txt
  real_20251031_MC1: /home/disk2/realdata/20251031/MC1.txt
  real2_S: /home/disk2/realdata/20251222/S.txt
  real2_M: /home/disk2/realdata/20251222/M.txt
  real2_SC1: /home/disk2/realdata/20251222/SC1.txt
  real2_MC1: /home/disk2/realdata/20251222/MC1.txt
  real2_SB: /home/disk2/realdata/20251222/SB.txt
  real2_MB: /home/disk2/realdata/20251222/MB.txt
  real2_SBC1: /home/disk2/realdata/20251222/SBC1.txt
  real2_MBC1: /home/disk2/realdata/20251222/MBC1.txt
  real81_20251031_S: /home/disk2/realdata/20251031_81_photo/S.txt
  real81_20251031_M: /home/disk2/realdata/20251031_81_photo/M.txt
  real81_20251031_SC1: /home/disk2/realdata/20251031_81_photo/SC1.txt
  real81_20251031_MC1: /home/disk2/realdata/20251031_81_photo/MC1.txt
  real81_20251222_S: /home/disk2/realdata/20251222_81_photo/S.txt
  real81_20251222_M: /home/disk2/realdata/20251222_81_photo/M.txt
  real81_20251222_SC1: /home/disk2/realdata/20251222_81_photo/SC1.txt
  real81_20251222_MC1: /home/disk2/realdata/20251222_81_photo/MC1.txt
  real81_20251222_SB: /home/disk2/realdata/20251222_81_photo/SB.txt
  real81_20251222_MB: /home/disk2/realdata/20251222_81_photo/MB.txt
  real81_20251222_SBC1: /home/disk2/realdata/20251222_81_photo/SBC1.txt
  real81_20251222_MBC1: /home/disk2/realdata/20251222_81_photo/MBC1.txt
  real81_20251222_pointboard: /home/disk2/realdata/20251222_81_photo/pointboard.txt
  real81_20260524_all: /home/disk2/realdata/20260524_81/all.txt
  real81_20260524_real: /home/disk2/realdata/20260524_81/real.txt
  real81_20260524_pointboard: /home/disk2/realdata/20260524_81/pointboard.txt
gpuaug:
  randomnoise: true
  noise_fwc: 1000
  noise_std: 0.01
  random_photometric_aug: true
  random_photometric_aug_ratio: 0.3
  brightness: 0.4
  contrast: 0.4
  gamma: 0.2
  randomblur: false
  randomblur_ratio: 0.3
  blur_sigma_min: 0.1
  blur_sigma_max: 3.0
  random_latent_alias_aug: true
  latent_alias_ratio: 0.25
  latent_alias_num_patches_min: 2
  latent_alias_num_patches_max: 5
  latent_alias_terms_min: 2
  latent_alias_terms_max: 6
  latent_alias_patch_size_min: 48
  latent_alias_patch_size_max: 160
  latent_alias_folded_freq_min: 0.0125
  latent_alias_folded_freq_max: 0.25
  latent_alias_strength_min: 0.01
  latent_alias_strength_max: 0.05
  latent_alias_texture_kernel: 9
  latent_alias_texture_quantile: 0.7
  latent_alias_disp_grad_scale: 0.25
  latent_alias_surface_disp_tol: 0.18
  latent_alias_target_margin: 4
  latent_alias_rms_clip: 2.5
  latent_alias_envelope_smooth_kernel: 31
  latent_alias_envelope_activity_floor: 0.35
  latent_alias_valid_ratio_min: 0.95
  latent_alias_brightness_floor: 0.05
  random_lf_blob: false
  lf_blob_ratio: 0.25
  lf_blob_num_min: 10
  lf_blob_num_max: 15
  lf_blob_gaussian_prob: 0.7
  lf_blob_local_disp_prob: 0.5
  lf_blob_block_prob: 0.5
  lf_blob_disk_prob: 0.3
  lf_blob_cross_prob: 0.2
  lf_blob_gaussian_radius_min: 2.0
  lf_blob_gaussian_radius_max: 4.0
  lf_blob_gaussian_tail_prob: 0.1
  lf_blob_gaussian_tail_max: 6.0
  lf_blob_cluster_points_min: 3
  lf_blob_cluster_points_max: 6
  lf_blob_cluster_radius_min: 1.0
  lf_blob_cluster_radius_max: 2.5
  lf_blob_cluster_extent_min: 3.0
  lf_blob_cluster_extent_max: 6.0
  lf_blob_disp_offset_min: 0.7
  lf_blob_disp_offset_max: 3.0
  lf_blob_alpha_min: 0.55
  lf_blob_alpha_max: 0.95
  lf_blob_color_delta_min: 0.25
  lf_blob_color_delta_max: 0.65
  add_cocblur: true
  cocblur_ratio: 0.3
  cocblur_binsnum: 11
  cocblur_method: alpha
  cocblur_psf_size: 55
  cocblur_psf_scale: 9
  cocblur_num_parallel: 1
  randomgray: true
  randomgray_ratio: 0.6
train_dataset:
  mono_datasets:
    hypersim:
      _target_: dataset.hypersim.Hypersim
      rootpath: /home/disk2/hypersim
      cropsize:
      - 480
      - 480
      randomresize: false
      resize_factor:
      - 0.8
      - 1.2
      randomdispscale: false
      dispscale_factor:
      - 0.5
      - 2
      randomblock: false
      image_mode: RGB
      ensure_min_crop_size: false
      keep_aspect: true
      median_thresholds:
      - 2.5
      - 10
      median_multipliers:
      - 16
      - 10
      - 5
      beta: -9.0
      weight: 0.1812108407402011
    irs:
      _target_: dataset.irs.IRS
      rootpath: /home/disk2/irs
      cropsize:
      - 480
      - 480
      randomresize: false
      resize_factor:
      - 0.8
      - 1.2
      randomdispscale: false
      dispscale_factor:
      - 0.5
      - 2
      randomblock: false
      image_mode: RGB
      ensure_min_crop_size: false
      keep_aspect: true
      median_multipliers:
      - 8
      - 16
      - 16
      beta: -9.0
      tonemap_aug:
        detector:
          ng_smoothing: gaussian
      weight: 0.2509009665355287
    tartanair:
      _target_: dataset.tartanair.TartanAir
      rootpath: /home/disk2/tartanair
      cropsize:
      - 480
      - 480
      randomresize: false
      resize_factor:
      - 0.8
      - 1.2
      randomdispscale: false
      dispscale_factor:
      - 0.5
      - 2
      randomblock: false
      image_mode: RGB
      ensure_min_crop_size: false
      keep_aspect: true
      median_thresholds:
      - 100
      median_multipliers:
      - 10
      - 10
      beta: -9.0
      weight: 0.19791393462528536
    vkitti2:
      _target_: dataset.vkitti2.VKitti2
      rootpath: /home/disk2/vkitti2
      cropsize:
      - 480
      - 480
      randomresize: false
      resize_factor:
      - 0.8
      - 1.2
      randomdispscale: false
      dispscale_factor:
      - 0.5
      - 2
      randomblock: false
      image_mode: RGB
      ensure_min_crop_size: false
      keep_aspect: true
      median_multipliers:
      - 16
      - 16
      beta: -9.0
      weight: 0.0
    fsd:
      _target_: dataset.irs.FSD
      rootpath: /home/disk2/fsd/EXT
      cropsize:
      - 480
      - 480
      randomresize: true
      resize_factor:
      - 0.8
      - 1.2
      randomdispscale: false
      dispscale_factor:
      - 0.5
      - 2
      randomblock: false
      image_mode: RGB
      ensure_min_crop_size: false
      keep_aspect: true
      median_multipliers:
      - 8
      - 12
      - 16
      - 16
      beta: -9.0
      tonemap_aug:
        detector:
          ng_smoothing: gaussian
      weight: 0.11834474719510418
  datasets:
    hci:
      _target_: dataset.synthetic_hci_dataset.HCI_LFDepthDataset
      rootpath: /home/disk2/hci
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: true
      randomcrop: true
      randomdisp: false
      randomview: false
      randomresize_aug: false
      ensure_min_crop_size: false
      keep_aspect: true
      image_mode: RGB
      weight: 0.05
      ispreload: false
    inria:
      _target_: dataset.urbanLF.InriaLFDataset
      rootpath: /home/disk2/inrialf/DLFD
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: true
      randomcrop: true
      randomdisp: false
      randomview: false
      randomresize_aug: false
      ensure_min_crop_size: false
      keep_aspect: true
      image_mode: RGB
      weight: 0.05
      ispreload: false
    urban:
      _target_: dataset.urbanLF.UrbanLFDataset
      rootpath: /home/disk2/urbanlf/train
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: true
      randomcrop: true
      randomdisp: false
      randomview: false
      randomresize_aug: false
      ensure_min_crop_size: false
      keep_aspect: true
      image_mode: RGB
      weight: 0.05
      ispreload: false
      split: train
    real_S:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251031_81_photo/S.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_labeled
      skip_gpuaug: true
      ispreload: false
    real_M:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251031_81_photo/M.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    real_SC1:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251031_81_photo/SC1.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_labeled
      skip_gpuaug: true
      ispreload: false
    real_MC1:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251031_81_photo/MC1.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    real2_S:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/S.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_labeled
      skip_gpuaug: true
      ispreload: false
    real2_M:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/M.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    real2_SC1:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/SC1.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_labeled
      skip_gpuaug: true
      ispreload: false
    real2_MC1:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/MC1.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    real2_SB:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/SB.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    real2_MB:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/MB.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    real2_SBC1:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/SBC1.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    real2_MBC1:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/MBC1.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_photo
      skip_gpuaug: true
      ispreload: false
    pointboard:
      _target_: dataset.real_meta_dataset.RealMetaDataset
      rootpath: /home/disk2/realdata/20251222_81_photo/pointboard.txt
      cropsize:
      - 480
      - 480
      mindisp: -9
      maxdisp: 20
      viewspos:
      - - -2
        - 0
      - - -1
        - 0
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 1
        - 0
      - - 2
        - 0
      randomrotaug: false
      file_suffix: interp
      downsample_factor: 1
      weight: 0.0
      source_viewspos:
      - - -4
        - -4
      - - -4
        - -3
      - - -4
        - -2
      - - -4
        - -1
      - - -4
        - 0
      - - -4
        - 1
      - - -4
        - 2
      - - -4
        - 3
      - - -4
        - 4
      - - -3
        - -4
      - - -3
        - -3
      - - -3
        - -2
      - - -3
        - -1
      - - -3
        - 0
      - - -3
        - 1
      - - -3
        - 2
      - - -3
        - 3
      - - -3
        - 4
      - - -2
        - -4
      - - -2
        - -3
      - - -2
        - -2
      - - -2
        - -1
      - - -2
        - 0
      - - -2
        - 1
      - - -2
        - 2
      - - -2
        - 3
      - - -2
        - 4
      - - -1
        - -4
      - - -1
        - -3
      - - -1
        - -2
      - - -1
        - -1
      - - -1
        - 0
      - - -1
        - 1
      - - -1
        - 2
      - - -1
        - 3
      - - -1
        - 4
      - - 0
        - -4
      - - 0
        - -3
      - - 0
        - -2
      - - 0
        - -1
      - - 0
        - 0
      - - 0
        - 1
      - - 0
        - 2
      - - 0
        - 3
      - - 0
        - 4
      - - 1
        - -4
      - - 1
        - -3
      - - 1
        - -2
      - - 1
        - -1
      - - 1
        - 0
      - - 1
        - 1
      - - 1
        - 2
      - - 1
        - 3
      - - 1
        - 4
      - - 2
        - -4
      - - 2
        - -3
      - - 2
        - -2
      - - 2
        - -1
      - - 2
        - 0
      - - 2
        - 1
      - - 2
        - 2
      - - 2
        - 3
      - - 2
        - 4
      - - 3
        - -4
      - - 3
        - -3
      - - 3
        - -2
      - - 3
        - -1
      - - 3
        - 0
      - - 3
        - 1
      - - 3
        - 2
      - - 3
        - 3
      - - 3
        - 4
      - - 4
        - -4
      - - 4
        - -3
      - - 4
        - -2
      - - 4
        - -1
      - - 4
        - 0
      - - 4
        - 1
      - - 4
        - 2
      - - 4
        - 3
      - - 4
        - 4
      expected_view_count: 81
      name: real_labeled
      skip_gpuaug: true
      ispreload: false
  _target_: dataset.weighted_mix_dataset.WeightedMixDataset
  mode: manual
  _recursive_: false
  cropsize:
  - 480
  - 480
  mindisp: -9
  maxdisp: 20
  viewspos:
  - - -2
    - 0
  - - -1
    - 0
  - - 0
    - -2
  - - 0
    - -1
  - - 0
    - 0
  - - 0
    - 1
  - - 0
    - 2
  - - 1
    - 0
  - - 2
    - 0
  image_mode: RGB
  mono_wrapper:
    _target_: dataset.monosynthetic.MonoSyntheticDataset
    randomrotaug: false
    randomdispoffset: true
    randomnoise: true
    randomblur: false
    randomblur_ratio: 0.3
    blur_sigma_min: 0.1
    blur_sigma_max: 3.0
    noise_fwc: 1000
    noise_std: 0.01
    pad: random
    interp_method: linear
    add_cocblur: true
    cocblur_binsnum: 11
    cocblur_method: alpha
    cocblur_psf_size: 55
    cocblur_psf_scale: 9
    cocblur_num_parallel: 1
    disp_clip: false
    random_disp_jitter: true
    random_photometric_aug: true
    random_photometric_aug_ratio: 0.3
    brightness: 0.4
    contrast: 0.4
    gamma: 0.2
    debug_masks: false
    random_residual_aug: true
    random_residual_aug_ratio: 1.0
    residual_output_gamma: 2.2
    tonemap_aug:
      highlight:
        enabled: true
        apply_prob_after_detect: 1.0
      planar:
        enabled: true
        modes:
        - specular
        - transparent
        mode_probs:
        - 0.5
        - 0.5
        apply_prob_after_detect: 1.0
        push:
          tilted_plane_prob: 0.5
        transparency:
          alpha_range:
          - 0.05
          - 0.25
      detector:
        ng_smoothing: bilateral
        ng_gaussian_sigma: 0.7
    residual_carrier_aug_prob: 1.0
    residual_highlight_aug_prob: 1.0
val_dataset:
  hci:
    _target_: dataset.synthetic_hci_dataset.HCI_LFDepthDataset
    name: hci
    rootpath: /home/disk2/hci
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    randomrotaug: false
    randomcrop: false
    randomdisp: false
    randomview: false
    randomresize_aug: false
    randomnoise: false
    randomblur: false
    noise_fwc: 10000
    noise_std: 0.01
    image_mode: RGB
    istrain: false
    ispreload: false
  real2_S:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/S.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    name: real2_S
  pointboard:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/pointboard.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    name: pointboard
  _recursive_: true
model:
  _target_: model.dispnetv6.LFDispNetV6
  maxdisp: 20
  mindisp: -9
  in_dim: 3
  out_dim: 16
  enc_ksize:
  - 3
  - 3
  enc_dila:
  - 1
  - 1
  enc_norm: in
  enc_nparams: null
  enc_type: multiscale
  enc_depth: 2
  enc_mid_channels: 0
  enc_ms_stem_depth: 1
  enc_ms_stem_hidden_ch: 0
  enc_ms_full_ch: 16
  enc_ms_half_ch: 24
  enc_ms_qtr_ch: 32
  enc_ms_full_depth: 0
  enc_ms_half_depth: 2
  enc_ms_qtr_depth: 3
  enc_ms_num_blocks: 1
  enc_ms_fusion_mode: add
  enc_ms_concat_ch: 4
  ctx_dim: 32
  ctx_norm: in
  ctx_nparams: null
  corr_levels: 4
  corr_radius: 2
  num_groups: 8
  gru_hidden_dim: 32
  gru_n_layers: 3
  gru_iters: 8
  disp_upfactor: 2
  cost_downfactor: 4
  viewspos:
  - - -2
    - 0
  - - -1
    - 0
  - - 0
    - -2
  - - 0
    - -1
  - - 0
    - 0
  - - 0
    - 1
  - - 0
    - 2
  - - 1
    - 0
  - - 2
    - 0
  vit_type: vits
  vit_ckpt: /home/disk1/LFdisp/da_ckpts
  ablate_no_prior: false
  backward_mode: triton
  use_visibility: true
  feat_compress_ch: 4
  output_per_view_corr: false
  refine_hidden_dim: 32
  refine_blocks: 2
  refine_use_photo_residual: true
  refine_zero_init: false
loss:
  .templates:
    l1:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weighted_normal:
      _target_: losses.loss.DistanceWeightedNormalAngularLoss
      erode_pixels: 0
      depth_scale: 50.0
      mean_weight: 1.0
      candidate_weight: 1.0
    synthetic_group:
      disp:
        l1:
          _target_: losses.loss.MultiScaleNormLoss
          scale: 1
          p_norm: 1
          weight: 1.0
        weighted_normal:
          _target_: losses.loss.DistanceWeightedNormalAngularLoss
          erode_pixels: 0
          depth_scale: 50.0
          mean_weight: 1.0
          candidate_weight: 1.0
          weight: 2.0
      disp_preds:
        seql1:
          _target_: losses.loss.SeqLoss
          gamma: 0.9
          base_loss:
            _target_: losses.loss.MultiScaleNormLoss
            scale: 1
            p_norm: 1
          weight: 1.0
  default:
    disp:
      l1:
        _target_: losses.loss.MultiScaleNormLoss
        scale: 1
        p_norm: 1
        weight: 1.0
      weighted_normal:
        _target_: losses.loss.DistanceWeightedNormalAngularLoss
        erode_pixels: 0
        depth_scale: 50.0
        mean_weight: 1.0
        candidate_weight: 1.0
        weight: 2.0
    disp_preds:
      seql1:
        _target_: losses.loss.SeqLoss
        gamma: 0.9
        base_loss:
          _target_: losses.loss.MultiScaleNormLoss
          scale: 1
          p_norm: 1
        weight: 1.0
  real_photo:
    disp:
      photo:
        _target_: losses.photometric_loss.PhotometricLoss
        occ_mode: visibility
        ssim_weight: 0.0
        erode_pixels: 5
        weight: 5.0
  real_labeled:
    disp:
      photo:
        _target_: losses.photometric_loss.PhotometricLoss
        occ_mode: visibility
        ssim_weight: 0.0
        erode_pixels: 5
        weight: 5.0
      l1:
        _target_: losses.loss.MultiScaleNormLoss
        scale: 1
        p_norm: 1
        erode_pixels: 5
        weight: 1.0
      weighted_normal:
        _target_: losses.loss.DistanceWeightedNormalAngularLoss
        erode_pixels: 5
        depth_scale: 50.0
        mean_weight: 1.0
        candidate_weight: 1.0
        weight: 1.0
metric:
  disp:
    MAE:
      _target_: metrics.spatial.BaseDepthMetric
      metric_type: mae
    MSE:
      _target_: metrics.spatial.BaseDepthMetric
      metric_type: mse
    BP01:
      _target_: metrics.spatial.BadPix
      threshold: 0.1
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
  depth:
    MAE:
      _target_: metrics.spatial.BaseDepthMetric
      metric_type: mae
    MSE:
      _target_: metrics.spatial.BaseDepthMetric
      metric_type: mse
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
  normal:
    MAE:
      _target_: metrics.angular.MeanAngularError
evaluation:
  hci:
    _target_: dataset.synthetic_hci_dataset.HCI_LFDepthDataset
    name: hci
    rootpath: /home/disk2/hci
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    randomrotaug: false
    randomcrop: false
    randomdisp: false
    randomview: false
    randomresize_aug: false
    randomnoise: false
    randomblur: false
    noise_fwc: 10000
    noise_std: 0.01
    image_mode: RGB
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.01
        - 0.03
        - 0.07
        erosion_pixels: 5
      Edge_MAE:
        _target_: metrics.spatial.EdgeMAE
        edge_threshold: 0.1
      Edge_MSE:
        _target_: metrics.spatial.EdgeMSE
        edge_threshold: 0.1
      Edge_BadPix:
        _target_: metrics.spatial.EdgeBadPix
        threshold:
        - 0.01
        - 0.03
        - 0.07
        edge_threshold: 0.1
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.02
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.02
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.01
        - 0.03
        - 0.07
        planar_threshold: 0.02
  real_S:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251031_81_photo/S.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real_M:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251031_81_photo/M.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real_SC1:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251031_81_photo/SC1.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real_MC1:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251031_81_photo/MC1.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_S:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/S.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_M:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/M.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_SC1:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/SC1.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_MC1:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/MC1.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_SB:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/SB.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_MB:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/MB.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_SBC1:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/SBC1.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  real2_MBC1:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/MBC1.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  pointboard:
    _target_: dataset.real_meta_dataset.RealMetaDataset
    rootpath: /home/disk2/realdata/20251222_81_photo/pointboard.txt
    cropsize:
    - 480
    - 480
    mindisp: -9
    maxdisp: 20
    viewspos:
    - - -2
      - 0
    - - -1
      - 0
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 1
      - 0
    - - 2
      - 0
    source_viewspos:
    - - -4
      - -4
    - - -4
      - -3
    - - -4
      - -2
    - - -4
      - -1
    - - -4
      - 0
    - - -4
      - 1
    - - -4
      - 2
    - - -4
      - 3
    - - -4
      - 4
    - - -3
      - -4
    - - -3
      - -3
    - - -3
      - -2
    - - -3
      - -1
    - - -3
      - 0
    - - -3
      - 1
    - - -3
      - 2
    - - -3
      - 3
    - - -3
      - 4
    - - -2
      - -4
    - - -2
      - -3
    - - -2
      - -2
    - - -2
      - -1
    - - -2
      - 0
    - - -2
      - 1
    - - -2
      - 2
    - - -2
      - 3
    - - -2
      - 4
    - - -1
      - -4
    - - -1
      - -3
    - - -1
      - -2
    - - -1
      - -1
    - - -1
      - 0
    - - -1
      - 1
    - - -1
      - 2
    - - -1
      - 3
    - - -1
      - 4
    - - 0
      - -4
    - - 0
      - -3
    - - 0
      - -2
    - - 0
      - -1
    - - 0
      - 0
    - - 0
      - 1
    - - 0
      - 2
    - - 0
      - 3
    - - 0
      - 4
    - - 1
      - -4
    - - 1
      - -3
    - - 1
      - -2
    - - 1
      - -1
    - - 1
      - 0
    - - 1
      - 1
    - - 1
      - 2
    - - 1
      - 3
    - - 1
      - 4
    - - 2
      - -4
    - - 2
      - -3
    - - 2
      - -2
    - - 2
      - -1
    - - 2
      - 0
    - - 2
      - 1
    - - 2
      - 2
    - - 2
      - 3
    - - 2
      - 4
    - - 3
      - -4
    - - 3
      - -3
    - - 3
      - -2
    - - 3
      - -1
    - - 3
      - 0
    - - 3
      - 1
    - - 3
      - 2
    - - 3
      - 3
    - - 3
      - 4
    - - 4
      - -4
    - - 4
      - -3
    - - 4
      - -2
    - - 4
      - -1
    - - 4
      - 0
    - - 4
      - 1
    - - 4
      - 2
    - - 4
      - 3
    - - 4
      - 4
    expected_view_count: 81
    randomrotaug: false
    file_suffix: interp
    downsample_factor: 1
    istrain: false
    ispreload: false
    metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  _definitions:
    photo_metrics:
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
    normal_metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
    textureless_metrics:
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
    real_metrics:
      Normal_MAE:
        _target_: metrics.angular.MeanAngularError
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Med:
        _target_: metrics.angular.MedianAngularError
        mode: histogram
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      Normal_Acc:
        _target_: metrics.angular.AngularThresholdAccuracy
        thresholds:
        - 11.25
        - 22.5
        - 30.0
        erosion_pixels: 5
        filter_depth_edges: true
        depth_edge_percentile: 0.05
      FPhoto:
        _target_: metrics.photometric.PhotometricConsistency
      RPhoto:
        _target_: metrics.photometric.ReversePhotometricConsistency
      Textureless_MAE:
        _target_: metrics.spatial.TexturelessMAE
      Textureless_MSE:
        _target_: metrics.spatial.TexturelessMSE
      Textureless_BadPix:
        _target_: metrics.spatial.TexturelessBadPix
        threshold:
        - 0.07
        - 0.2
      DepthPlanar_MAE:
        _target_: metrics.spatial.DepthPlanarMAE
        planar_threshold: 0.001
      DepthPlanar_MSE:
        _target_: metrics.spatial.DepthPlanarMSE
        planar_threshold: 0.001
      DepthPlanar_BadPix:
        _target_: metrics.spatial.DepthPlanarBadPix
        threshold:
        - 0.07
        - 0.2
        planar_threshold: 0.001
      Eroded_MAE:
        _target_: metrics.spatial.ErodedMAE
        erosion_pixels: 5
      Eroded_MSE:
        _target_: metrics.spatial.ErodedMSE
        erosion_pixels: 5
      Eroded_BadPix:
        _target_: metrics.spatial.ErodedBadPix
        threshold:
        - 0.07
        - 0.2
        erosion_pixels: 5
  save_path: eval_real81_pointboard_nomesh
  save_visualization: true
  save_compressed: true
  save_debug_masks: false
seed: 42
monitor_datasets:
- hci
val_img_datasets:
- hci
- real2_S
- pointboard
````

</details>

### 2.4 必需的 resume checkpoint（原清单未写，但严格复现不可缺）

v4 不是从零开始：它从 v3 的 60K checkpoint 续训到 96K。`clean_step60000.ckpt` 是指向 `v5vis-step=60000-depth_MAE=0.0302.ckpt` 的符号链接。

````text
source_link=v5vis-step=60000-depth_MAE=0.0302.ckpt
/home/disk1/LFdisp/exps/V6Pretrain/version_3/checkpoints/clean_step60000.ckpt|126297442|2026-06-17 01:36:33.394413942 +0800
84a36e5493953481e80a150d08a9aec912b4650c833316fc5bef6caa10af1459 */home/disk1/LFdisp/exps/V6Pretrain/version_3/checkpoints/v5vis-step=60000-depth_MAE=0.0302.ckpt
/home/disk1/LFdisp/exps/V6Pretrain/version_4/checkpoints/last.ckpt|126287266|2026-06-18 12:19:06.072403531 +0800
dbdf8c4d6960a00a6224b1fe35c495df89430762c9be7a11aab77cdfb7ec52e9  /home/disk1/LFdisp/exps/V6Pretrain/version_4/checkpoints/last.ckpt
/home/disk1/LFdisp/exps/V6Pretrain/version_3/checkpoints/clean_step60000.ckpt {'epoch': 3, 'global_step': 60000, 'pytorch-lightning_version': '2.6.1'}
/home/disk1/LFdisp/exps/V6Pretrain/version_4/checkpoints/last.ckpt {'epoch': 5, 'global_step': 96000, 'pytorch-lightning_version': '2.6.1'}
````

## 3. conda 环境与 CUDA/PyTorch/Lightning/Hydra

版本结论：Python 3.10.20；PyTorch `2.5.1+cu121`；PyTorch CUDA runtime 12.1；cuDNN 9.1；PyTorch Lightning 2.6.1；Hydra 1.3.2；OmegaConf 2.3.0；NVIDIA driver 535.54.03；A100-SXM4-80GB；系统 `nvcc` 不在 PATH。

环境导出是在 2026-07-10 从同一个 `LFdisp` 环境实时执行的。可追溯性较强：conda 只有 2026-04-30 的 rev 0；torch/Lightning/Hydra/OmegaConf 安装目录时间均为 2026-05-01，早于 2026-06-17 的训练；v3/v4 checkpoint 内均记录 `pytorch-lightning_version=2.6.1`。但历史 run 没有另存当时的 `conda env export`，因此仍应把这一段称为“同环境 live export + 历史旁证”，而不是不存在的 launch-time export。

### 3.1 运行时版本

````text
python=3.10.20 | packaged by conda-forge | (main, Mar  5 2026, 16:42:22) [GCC 14.3.0]
torch=2.5.1+cu121
torch_cuda=12.1
cudnn=90100
pytorch_lightning=2.6.1
hydra=1.3.2
omegaconf=2.3.0
cuda_available=True
gpu0=NVIDIA A100-SXM4-80GB
driver_and_gpu=535.54.03, NVIDIA A100-SXM4-80GB;
nvcc=ABSENT
````

### 3.2 环境历史与核心包安装时间

````text
CONDA_REVISIONS
2026-04-30 23:52:21  (rev 0)
    +_openmp_mutex-4.5 (conda-forge/linux-64)
    +bzip2-1.0.8 (conda-forge/linux-64)
    +ca-certificates-2026.4.22 (conda-forge/noarch)
    +icu-78.3 (conda-forge/linux-64)
    +ld_impl_linux-64-2.45.1 (conda-forge/linux-64)
    +libexpat-2.7.5 (conda-forge/linux-64)
    +libffi-3.5.2 (conda-forge/linux-64)
    +libgcc-15.2.0 (conda-forge/linux-64)
    +libgcc-ng-15.2.0 (conda-forge/linux-64)
    +libgomp-15.2.0 (conda-forge/linux-64)
    +liblzma-5.8.3 (conda-forge/linux-64)
    +libnsl-2.0.1 (conda-forge/linux-64)
    +libsqlite-3.53.0 (conda-forge/linux-64)
    +libstdcxx-15.2.0 (conda-forge/linux-64)
    +libuuid-2.42 (conda-forge/linux-64)
    +libxcrypt-4.4.36 (conda-forge/linux-64)
    +libzlib-1.3.2 (conda-forge/linux-64)
    +ncurses-6.6 (conda-forge/linux-64)
    +openssl-3.6.2 (conda-forge/linux-64)
    +packaging-26.2 (conda-forge/noarch)
    +pip-26.0.1 (conda-forge/noarch)
    +python-3.10.20 (conda-forge/linux-64)
    +readline-8.3 (conda-forge/linux-64)
    +setuptools-82.0.1 (conda-forge/noarch)
    +tk-8.6.13 (conda-forge/linux-64)
    +tzdata-2025c (conda-forge/noarch)
    +wheel-0.47.0 (conda-forge/noarch)
    +zstd-1.5.7 (conda-forge/linux-64)

PACKAGE_MTIMES
/home/caozx/miniconda3/envs/LFdisp/lib/python3.10/site-packages/torch-2.5.1+cu121.dist-info|2026-05-01 01:27:47.985209756 +0800
/home/caozx/miniconda3/envs/LFdisp/lib/python3.10/site-packages/pytorch_lightning-2.6.1.dist-info|2026-05-01 22:11:36.343436677 +0800
/home/caozx/miniconda3/envs/LFdisp/lib/python3.10/site-packages/hydra_core-1.3.2.dist-info|2026-05-01 22:11:35.579424202 +0800
/home/caozx/miniconda3/envs/LFdisp/lib/python3.10/site-packages/omegaconf-2.3.0.dist-info|2026-05-01 22:11:35.487422699 +0800
````

### 3.3 完整 `conda env export -n LFdisp`

````yaml
name: LFdisp
channels:
  - conda-forge
  - defaults
dependencies:
  - _openmp_mutex=4.5=20_gnu
  - bzip2=1.0.8=hda65f42_9
  - ca-certificates=2026.4.22=hbd8a1cb_0
  - icu=78.3=h33c6efd_0
  - ld_impl_linux-64=2.45.1=default_hbd61a6d_102
  - libexpat=2.7.5=hecca717_0
  - libffi=3.5.2=h3435931_0
  - libgcc=15.2.0=he0feb66_18
  - libgcc-ng=15.2.0=h69a702a_18
  - libgomp=15.2.0=he0feb66_18
  - liblzma=5.8.3=hb03c661_0
  - libnsl=2.0.1=hb9d3cd8_1
  - libsqlite=3.53.0=hf4e2dac_0
  - libstdcxx=15.2.0=h934c35e_18
  - libuuid=2.42=h5347b49_0
  - libxcrypt=4.4.36=hd590300_1
  - libzlib=1.3.2=h25fd6f3_2
  - ncurses=6.6=hdb14827_0
  - openssl=3.6.2=h35e630c_0
  - packaging=26.2=pyhc364b38_0
  - pip=26.0.1=pyh8b19718_0
  - python=3.10.20=h3c07f61_0_cpython
  - readline=8.3=h853b02a_0
  - tk=8.6.13=noxft_h366c992_103
  - wheel=0.47.0=pyhd8ed1ab_0
  - zstd=1.5.7=hb78ec9c_6
  - pip:
      - absl-py==2.4.0
      - aiohappyeyeballs==2.6.1
      - aiohttp==3.13.5
      - aiosignal==1.4.0
      - altair==6.1.0
      - antlr4-python3-runtime==4.9.3
      - anyio==4.13.0
      - async-timeout==5.0.1
      - attrs==26.1.0
      - blessed==1.38.0
      - blinker==1.9.0
      - cachetools==7.1.2
      - certifi==2026.4.22
      - charset-normalizer==3.4.7
      - click==8.4.0
      - contourpy==1.3.2
      - cycler==0.12.1
      - einops==0.8.2
      - exceptiongroup==1.3.1
      - filelock==3.25.2
      - fonttools==4.62.1
      - frozenlist==1.8.0
      - fsspec==2026.2.0
      - gitdb==4.0.12
      - gitpython==3.1.50
      - gpustat==1.1.1
      - grpcio==1.80.0
      - h11==0.16.0
      - h5py==3.16.0
      - httptools==0.7.1
      - hydra-core==1.3.2
      - idna==3.13
      - imageio==2.37.3
      - itsdangerous==2.2.0
      - jinja2==3.1.6
      - jsonschema==4.26.0
      - jsonschema-specifications==2025.9.1
      - kiwisolver==1.5.0
      - lightning-utilities==0.15.3
      - llvmlite==0.47.0
      - loguru==0.7.3
      - markdown==3.10.2
      - markupsafe==3.0.3
      - matplotlib==3.10.9
      - mpmath==1.3.0
      - multidict==6.7.1
      - narwhals==2.21.2
      - networkx==3.4.2
      - noise==1.2.2
      - numba==0.65.1
      - numpy==2.2.6
      - nvidia-cublas-cu12==12.1.3.1
      - nvidia-cuda-cupti-cu12==12.1.105
      - nvidia-cuda-nvrtc-cu12==12.1.105
      - nvidia-cuda-runtime-cu12==12.1.105
      - nvidia-cudnn-cu12==9.1.0.70
      - nvidia-cufft-cu12==11.0.2.54
      - nvidia-curand-cu12==10.3.2.106
      - nvidia-cusolver-cu12==11.4.5.107
      - nvidia-cusparse-cu12==12.1.0.106
      - nvidia-ml-py==13.595.45
      - nvidia-nccl-cu12==2.21.5
      - nvidia-nvjitlink-cu12==12.9.86
      - nvidia-nvtx-cu12==12.1.105
      - omegaconf==2.3.0
      - opencv-python==4.12.0.88
      - pandas==2.3.3
      - perlin-numpy==0.0.1
      - pillow==12.1.1
      - plotly==6.7.0
      - propcache==0.4.1
      - protobuf==7.34.1
      - psutil==7.2.2
      - pyarrow==24.0.0
      - pydeck==0.9.2
      - pynvml==13.0.1
      - pyparsing==3.3.2
      - python-dateutil==2.9.0.post0
      - python-multipart==0.0.29
      - pytorch-lightning==2.6.1
      - pytz==2026.1.post1
      - pyyaml==6.0.3
      - referencing==0.37.0
      - requests==2.34.2
      - rpds-py==0.30.0
      - scipy==1.15.3
      - seaborn==0.13.2
      - setuptools==80.10.2
      - six==1.17.0
      - smmap==5.0.3
      - starlette==1.0.0
      - streamlit==1.57.0
      - sympy==1.13.1
      - tenacity==9.1.4
      - tensorboard==2.20.0
      - tensorboard-data-server==0.7.2
      - thop==0.1.1-2209072238
      - tifffile==2025.5.10
      - toml==0.10.2
      - torch==2.5.1+cu121
      - torchmetrics==1.9.0
      - torchvision==0.20.1+cu121
      - tqdm==4.67.3
      - trimesh==4.12.2
      - triton==3.1.0
      - typing-extensions==4.15.0
      - tzdata==2026.2
      - urllib3==2.7.0
      - uvicorn==0.47.0
      - watchdog==6.0.0
      - wcwidth==0.7.0
      - websockets==16.0
      - werkzeug==3.1.8
      - yarl==1.23.0
prefix: /home/caozx/miniconda3/envs/LFdisp
````

## 4. 一个真实数据最小样例：20251222 pointboard/00002

样例根：`/home/disk2/realdata/20251222_81_photo`。列表第 1 行解析为 `pointboard/00002_interp.tif`；loader 将 `_interp.tif` 替换成 `_z_proj.tif`，并从 txt 所在目录加载 `coef.mat` 与 `iniCamPose.mat`。这里的 `pointboard.txt` 是指向 `/home/disk2/realdata/20251222_81/pointboard.txt` 的符号链接；目标文件为 1008 bytes、36 行，已排除没有 pointboard depth sidecar 的 `00033`。

### 4.1 文件大小、时间与 SHA256

````text
-rw-rw-rw- 1 caozx caozx      271 Jun  2 16:08 /home/disk2/realdata/20251222_81_photo/coef.mat
-rw-rw-rw- 1 caozx caozx   157728 Jun  1 15:29 /home/disk2/realdata/20251222_81_photo/iniCamPose.mat
lrwxrwxrwx 1 caozx caozx       47 Jun  1 14:16 /home/disk2/realdata/20251222_81_photo/pointboard.txt -> /home/disk2/realdata/20251222_81/pointboard.txt
-rw-rw-rw- 1 caozx caozx 63714528 Jun  5 12:17 /home/disk2/realdata/20251222_81_photo/pointboard/00002_interp.tif
-rw-rw-rw- 1 caozx caozx  3146000 Jun  1 18:40 /home/disk2/realdata/20251222_81_photo/pointboard/00002_z_proj.tif
resolved_pointboard_txt=/home/disk2/realdata/20251222_81/pointboard.txt
/home/disk2/realdata/20251222_81_photo/pointboard.txt|1008|2026-06-12 15:37:43.138065662 +0800|regular file
/home/disk2/realdata/20251222_81_photo/pointboard/00002_interp.tif|63714528|2026-06-05 12:17:12.000000000 +0800|regular file
/home/disk2/realdata/20251222_81_photo/pointboard/00002_z_proj.tif|3146000|2026-06-01 18:40:33.563540803 +0800|regular file
/home/disk2/realdata/20251222_81_photo/coef.mat|271|2026-06-02 16:08:18.000000000 +0800|regular file
/home/disk2/realdata/20251222_81_photo/iniCamPose.mat|157728|2026-06-01 15:29:26.000000000 +0800|regular file
e07fa288fda0d0dd5daf0e61b5e0d47d3de680640f0e1cda9130f83d6e376b49  /home/disk2/realdata/20251222_81_photo/pointboard.txt
5c2cf8bcca19469347f7b987633f514da981a85cb27330f37c1c24c92d4a7c0f  /home/disk2/realdata/20251222_81_photo/pointboard/00002_interp.tif
f056e3c7ed82053b1853c859f0f323b489e4879d5b16bd04e63eb757b6ae9b28  /home/disk2/realdata/20251222_81_photo/pointboard/00002_z_proj.tif
d9d344b22c73ac88ae593607e603e95c80ccb29500f23cb39e13d2fad1b8e3ce  /home/disk2/realdata/20251222_81_photo/coef.mat
0183b45df1ce2ce041aacea1981286b1e781c22a586e0701378b440f06f182bc  /home/disk2/realdata/20251222_81_photo/iniCamPose.mat
````

### 4.2 TIFF/MAT 元数据

````text
interp: shape=(81, 768, 1024), dtype=uint8, min=3, max=255
z_proj: shape=(768, 1024), dtype=float32, min=1126.6453857421875, max=1160.6676025390625, nonzero=786432
coef.mat: a=16516.42667218405, b=0, c=-8.300164241996741
iniCamPose.mat keys: pcCoord(3608,3), camCoord(3608,2), inlierIdx(3608,1), reproj_error(3608,1), R_w2c(3,3), t_w2c(3,1), T(4,4), K(3,3), P(3,4)
````

### 4.3 完整 `pointboard.txt`

````text
pointboard/00002_interp.tif
pointboard/00003_interp.tif
pointboard/00004_interp.tif
pointboard/00005_interp.tif
pointboard/00006_interp.tif
pointboard/00007_interp.tif
pointboard/00008_interp.tif
pointboard/00009_interp.tif
pointboard/00010_interp.tif
pointboard/00011_interp.tif
pointboard/00012_interp.tif
pointboard/00013_interp.tif
pointboard/00014_interp.tif
pointboard/00015_interp.tif
pointboard/00016_interp.tif
pointboard/00017_interp.tif
pointboard/00018_interp.tif
pointboard/00019_interp.tif
pointboard/00020_interp.tif
pointboard/00021_interp.tif
pointboard/00022_interp.tif
pointboard/00023_interp.tif
pointboard/00024_interp.tif
pointboard/00025_interp.tif
pointboard/00026_interp.tif
pointboard/00027_interp.tif
pointboard/00028_interp.tif
pointboard/00029_interp.tif
pointboard/00030_interp.tif
pointboard/00031_interp.tif
pointboard/00032_interp.tif
pointboard/00034_interp.tif
pointboard/00035_interp.tif
pointboard/00036_interp.tif
pointboard/00037_interp.tif
pointboard/00038_interp.tif
````

### 4.4 加载 YAML 链

精确链为：`configs/experiments/view81_real_l1.yaml` -> `configs/val_dataset/hci_real81_pointboard.yaml` -> `configs/val_dataset/real_dense9x9.yaml`，路径由 `configs/paths/a100.yaml` 的 `real81_20251222_pointboard` 解析。四个文件全文均在第 7 节快照中。

<details>
<summary><code>configs/experiments/view81_real_l1.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - dispnetv5_rgb_tartan_mix
  - override /train_dataset: mono_lf_real81_pointboard_mix
  - override /val_dataset: hci_real81_pointboard
  - override /loss: l1_ssi_grad_real_labeled
  - override /evaluation: real81_pointboard_nomesh

name: "V5View81PB"
monitor_datasets: [real2_S]
val_img_datasets: ["hci", "real2_S", "pointboard"]

# Same view setting as V5View81PB/version_2: 9-view axial cross.
viewspos: [[-2, 0], [-1, 0], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]
viewsnum: 9

gpuaug:
  random_lf_blob: false

train_dataset:
  datasets:
    real_S:
      weight: 0.007
      name: real_labeled
    real_SC1:
      weight: 0.011
      name: real_labeled
    real2_S:
      weight: 0.008
      name: real_labeled
    real2_SC1:
      weight: 0.008
      name: real_labeled
    pointboard:
      name: real_labeled

loss:
  real_photo:
    disp:
      photo:
        weight: 5.0
  real_labeled:
    disp:
      photo:
        weight: 5.0
      l1:
        weight: 1.0
````

</details>

<details>
<summary><code>configs/val_dataset/hci_real81_pointboard.yaml</code></summary>

````yaml
_recursive_: true

defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real2_S: real_dense9x9
  - /val_dataset@pointboard: real_dense9x9

real2_S:
  rootpath: ${paths.real81_20251222_S}
  source_viewspos: &dense9x9_viewspos
    [[-4, -4], [-4, -3], [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2], [-4, 3], [-4, 4],
     [-3, -4], [-3, -3], [-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-3, 3], [-3, 4],
     [-2, -4], [-2, -3], [-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-2, 3], [-2, 4],
     [-1, -4], [-1, -3], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [-1, 3], [-1, 4],
     [0, -4], [0, -3], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4],
     [1, -4], [1, -3], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4],
     [2, -4], [2, -3], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4],
     [3, -4], [3, -3], [3, -2], [3, -1], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4],
     [4, -4], [4, -3], [4, -2], [4, -1], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
  expected_view_count: 81
  name: real2_S

pointboard:
  rootpath: ${paths.real81_20251222_pointboard}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  name: pointboard
````

</details>

<details>
<summary><code>configs/val_dataset/real_dense9x9.yaml</code></summary>

````yaml
_target_: dataset.real_meta_dataset.RealMetaDataset
rootpath: null
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
source_viewspos: ${viewspos}
expected_view_count: 81
randomrotaug: false
file_suffix: "interp"
downsample_factor: ${resize_factor}
istrain: false
ispreload: false
````

</details>

<details>
<summary><code>configs/paths/a100.yaml</code></summary>

````yaml
# 路径配置文件
# 所有绝对路径统一管理，便于在不同环境间切换

# 基础路径
mnt0: "/home/disk2"
mnt1: "/home/disk1"

# 项目相关路径
project_logs: "${paths.mnt1}/LFdisp/exps"
project_checkpoints_da: "${paths.mnt1}/LFdisp/da_ckpts"

blendedmvs: "${paths.mnt0}/blendedmvs"
hypersim: "${paths.mnt0}/hypersim"
irs: "${paths.mnt0}/irs"
hci: "${paths.mnt0}/hci"
hci_mono: "${paths.mnt0}/hci/hci"
fly: "${paths.mnt0}/flyingthings3d"
omini: "${paths.mnt0}/ominiworld"
fsd: "${paths.mnt0}/fsd/EXT"
tartanair: "${paths.mnt0}/tartanair"
vkitti2: "${paths.mnt0}/vkitti2"
unrealstereo4k: "${paths.mnt0}/unrealstereo4k"
real: "${paths.mnt0}/realdata/20251031"
urban: "${paths.mnt0}/urbanlf/train"
urban_root: "${paths.mnt0}/urbanlf"
inria: "${paths.mnt0}/inrialf/DLFD"

real_766: "${paths.mnt0}/realdata/766/01"
real_20241111: "${paths.mnt0}/20241111/real"
real_20251222: "${paths.mnt0}/realdata/20251222/real"
real_20251031_S: "${paths.mnt0}/realdata/20251031/S.txt"
real_20251031_M: "${paths.mnt0}/realdata/20251031/M.txt"
real_20251031_SC1: "${paths.mnt0}/realdata/20251031/SC1.txt"
real_20251031_MC1: "${paths.mnt0}/realdata/20251031/MC1.txt"
real2_S: "${paths.mnt0}/realdata/20251222/S.txt"
real2_M: "${paths.mnt0}/realdata/20251222/M.txt"
real2_SC1: "${paths.mnt0}/realdata/20251222/SC1.txt"
real2_MC1: "${paths.mnt0}/realdata/20251222/MC1.txt"
real2_SB: "${paths.mnt0}/realdata/20251222/SB.txt"
real2_MB: "${paths.mnt0}/realdata/20251222/MB.txt"
real2_SBC1: "${paths.mnt0}/realdata/20251222/SBC1.txt"
real2_MBC1: "${paths.mnt0}/realdata/20251222/MBC1.txt"
real81_20251031_S: "${paths.mnt0}/realdata/20251031_81_photo/S.txt"
real81_20251031_M: "${paths.mnt0}/realdata/20251031_81_photo/M.txt"
real81_20251031_SC1: "${paths.mnt0}/realdata/20251031_81_photo/SC1.txt"
real81_20251031_MC1: "${paths.mnt0}/realdata/20251031_81_photo/MC1.txt"
real81_20251222_S: "${paths.mnt0}/realdata/20251222_81_photo/S.txt"
real81_20251222_M: "${paths.mnt0}/realdata/20251222_81_photo/M.txt"
real81_20251222_SC1: "${paths.mnt0}/realdata/20251222_81_photo/SC1.txt"
real81_20251222_MC1: "${paths.mnt0}/realdata/20251222_81_photo/MC1.txt"
real81_20251222_SB: "${paths.mnt0}/realdata/20251222_81_photo/SB.txt"
real81_20251222_MB: "${paths.mnt0}/realdata/20251222_81_photo/MB.txt"
real81_20251222_SBC1: "${paths.mnt0}/realdata/20251222_81_photo/SBC1.txt"
real81_20251222_MBC1: "${paths.mnt0}/realdata/20251222_81_photo/MBC1.txt"
real81_20251222_pointboard: "${paths.mnt0}/realdata/20251222_81_photo/pointboard.txt"
real81_20260524_all: "${paths.mnt0}/realdata/20260524_81/all.txt"
real81_20260524_real: "${paths.mnt0}/realdata/20260524_81/real.txt"
real81_20260524_pointboard: "${paths.mnt0}/realdata/20260524_81/pointboard.txt"
````

</details>

### 4.5 从 A1003 复制成最小目录

````bash
mkdir -p lfdisp_real_minimal/pointboard
scp A1003:/home/disk2/realdata/20251222_81_photo/pointboard.txt lfdisp_real_minimal/
scp A1003:/home/disk2/realdata/20251222_81_photo/pointboard/00002_interp.tif lfdisp_real_minimal/pointboard/
scp A1003:/home/disk2/realdata/20251222_81_photo/pointboard/00002_z_proj.tif lfdisp_real_minimal/pointboard/
scp A1003:/home/disk2/realdata/20251222_81_photo/coef.mat lfdisp_real_minimal/
scp A1003:/home/disk2/realdata/20251222_81_photo/iniCamPose.mat lfdisp_real_minimal/
````

若目录里只放 `00002`，应把 `pointboard.txt` 缩成单行 `pointboard/00002_interp.tif`；上面先保留原始 36 行列表是为了交付原证据。

## 5. 历史 pointboard TIFF / `_z_proj.tif` 生成脚本

历史单体实现来自 Git commit `fe0a32a3021f670037d660bf040d5b41c7599ea1`（2026-06-01 拆分前版本）。当时 `process_real_1222.py` 调 `pipelines/run_real_extract.py`，一次生成 pre-field `.tif`、field-corrected `_interp.tif`，并在样例目录含 `.mpdat` 时生成 `_z_proj.tif`。

````powershell
conda run -n soap python process_real_1222.py --sets pointboard
````

Git blob `8f02016ebca29b20d03f0bcb54e4a376fb76783e`

<details>
<summary><code>fe0a32a3021f670037d660bf040d5b41c7599ea1:pipelines/run_real_extract.py</code></summary>

````python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tifffile as tif
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.io import loadmat

from algorithms.depth_projection.project_depth import mesh_depth_project, mesh_gen
from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2, process_mpdat
from project_contracts import load_config, load_field_calibration, real_set, resolve_viewidxs, validate_center_calib_assets, validate_raw_calib_assets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--sets', nargs='*', default=None, help='Optional real set names to process.')
    parser.add_argument('--field-calibration-mat', type=Path, default=None)
    return parser


def build_field_shifts(field_data, height: int, width: int, device):
    shifts = torch.from_numpy(field_data['fieldoffset']).permute(1, 0, 2, 3).float()
    shifts = F.interpolate(
        shifts.permute(2, 3, 0, 1),
        size=(height, width),
        mode='bilinear',
        align_corners=False,
    ).permute(2, 3, 0, 1)
    return shifts.to(device)


def apply_field_offsets(viewimg, field_data, nnum, viewidxs, device):
    if field_data['uv_order'] != 'vu':
        raise ValueError(f"Unsupported uv_order: {field_data['uv_order']}")
    if field_data['offset_component_order'] != 'xy':
        raise ValueError(f"Unsupported offset_component_order: {field_data['offset_component_order']}")
    if field_data['block_axis_order'] != 'xy':
        raise ValueError(f"Unsupported block_axis_order: {field_data['block_axis_order']}")

    img = torch.from_numpy(viewimg).float().to(device)
    _, height, width = img.shape
    yy, xx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device))
    shifts = build_field_shifts(field_data, height, width, device)
    view_index_to_stack = {int(viewidx): stack_idx for stack_idx, viewidx in enumerate(viewidxs)}
    corrected = 0
    for j, view_idx in enumerate(field_data['viewidxs']):
        view_idx = int(view_idx)
        if view_idx not in view_index_to_stack:
            continue
        shift_x = shifts[:, :, j, 0]
        shift_y = shifts[:, :, j, 1]
        wx = (xx - shift_x).clamp(0, width - 1)
        wy = (yy - shift_y).clamp(0, height - 1)
        grid = torch.stack((2.0 * wx / (width - 1) - 1.0, 2.0 * wy / (height - 1) - 1.0), dim=-1).unsqueeze(0)
        stack_idx = view_index_to_stack[view_idx]
        warped = F.grid_sample(img[stack_idx:stack_idx + 1][None], grid, mode='bicubic', padding_mode='border', align_corners=True)
        img[stack_idx:stack_idx + 1] = warped[0, 0].clamp(0, 1)
        corrected += 1
    uncalibrated_kept = len(viewidxs) - corrected
    logger.info(f'Field offset views: corrected={corrected}, uncalibrated_kept={uncalibrated_kept}')
    return img.cpu().numpy().clip(0, 1)


def format_view_output(viewimg, output_dtype: str):
    output_dtype = str(output_dtype).lower()
    if output_dtype == 'float32':
        return viewimg.astype('float32')
    if output_dtype == 'uint8':
        return (viewimg.clip(0, 1) * 255.0).round().astype('uint8')
    raise ValueError(f'Unsupported output_dtype: {output_dtype}')


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    raw_assets = validate_raw_calib_assets(config)
    preprocess_cfg = config['preprocess']
    extract_cfg = config['extract_options']
    viewidxs = resolve_viewidxs(preprocess_cfg['view_spec'], preprocess_cfg['Nnum'])
    white_viewidxs = resolve_viewidxs(preprocess_cfg['white_view_spec'], preprocess_cfg['Nnum'])
    preprocessor = NoScanPreprocessorV2(
        slope_map_path=raw_assets['slope_map'],
        error_map_path=raw_assets['full_img_mask'],
        centers_npy_path=raw_assets['mla_centers_ideal'],
        Nnum=preprocess_cfg['Nnum'],
        viewidxs=viewidxs,
        white_viewidxs=white_viewidxs,
        crop_h=preprocess_cfg['crop_h'],
        crop_w=preprocess_cfg['crop_w'],
        flip_h=preprocess_cfg['flip_h'],
        flip_w=preprocess_cfg['flip_w'],
        overexposed_grid_size=preprocess_cfg['overexposed_grid_size'],
        apply_white_balance=extract_cfg['enable_white_balance'],
        apply_bad_pixel_mask=extract_cfg['enable_bad_pixel_mask'],
        white_percentile=preprocess_cfg['white_percentile'],
        white_core_radius=preprocess_cfg['white_core_radius'],
        white_patch_radius=preprocess_cfg['white_patch_radius'],
        white_relative_floor=preprocess_cfg['white_relative_floor'],
        min_valid_weight=preprocess_cfg['min_valid_weight'],
        output_scale=preprocess_cfg['output_scale'],
        output_dtype='float32',
        enable_highlight_processing=preprocess_cfg['enable_highlight_processing'],
        highlight_saturation_threshold=preprocess_cfg['highlight_saturation_threshold'],
        highlight_min_area=preprocess_cfg['highlight_min_area'],
        highlight_target_percentile=preprocess_cfg['highlight_target_percentile'],
        highlight_inner_feather_px=preprocess_cfg['highlight_inner_feather_px'],
        highlight_pad=preprocess_cfg['highlight_pad'],
        nan_fill_iterations=preprocess_cfg['nan_fill_iterations'],
    )
    field_data = load_field_calibration(config, args.field_calibration_mat) if extract_cfg['enable_field_offset'] else None
    center_assets = validate_center_calib_assets(config) if extract_cfg['export_projected_depth'] else None
    center_mat = loadmat(center_assets['calibration_mat'], variable_names=['T', 'K']) if center_assets is not None else None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    requested_sets = set(args.sets) if args.sets else None
    for entry in config['paths']['real_sets']:
        if requested_sets is not None and entry['name'] not in requested_sets:
            continue
        dataset = real_set(config, entry['name'])
        dataset['output_dir'].mkdir(parents=True, exist_ok=True)
        for folder in sorted(dataset['input_root'].iterdir()):
            if not folder.is_dir():
                continue
            viewimg = preprocessor.process(folder, postfix=preprocess_cfg['input_postfix'])
            tif.imwrite(dataset['output_dir'] / f'{folder.name}.tif', format_view_output(viewimg, preprocess_cfg['output_dtype']))
            if field_data is not None:
                interp_viewimg = apply_field_offsets(viewimg, field_data, preprocess_cfg['Nnum'], viewidxs, device)
            else:
                interp_viewimg = viewimg
            tif.imwrite(dataset['output_dir'] / f'{folder.name}_interp.tif', format_view_output(interp_viewimg, preprocess_cfg['output_dtype']))

            if center_mat is not None:
                mpdat_files = sorted([path for path in folder.iterdir() if path.suffix.lower() == '.mpdat'])
                if mpdat_files:
                    _, depth, x, y = process_mpdat(mpdat_files[0])
                    mesh = mesh_gen(x, -y, depth)
                    vertices = mesh['vertices'] / 1e3
                    faces = mesh['faces']
                    depth_proj = mesh_depth_project(
                        vertices,
                        faces,
                        center_mat['K'],
                        center_mat['T'][:3, :3],
                        center_mat['T'][:3, 3:] / 1e3,
                        preprocess_cfg['crop_w'],
                        preprocess_cfg['crop_h'],
                    )
                    tif.imwrite(dataset['output_dir'] / f'{folder.name}_z_proj.tif', 1000 * depth_proj)
            logger.info(f'Processed real folder: {folder.name}')


if __name__ == '__main__':
    main()
````

</details>

Git blob `814fb068940f6c05522a285c70e3e584949ff049`

<details>
<summary><code>fe0a32a3021f670037d660bf040d5b41c7599ea1:configs/dataset_20251222.py</code></summary>

````python
CONFIG = {
    "dataset_name": "20251222",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20251222",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20251222",
            "sum_dir": r"E:\rawdata\20251222\white",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": r"E:\rawdata\20251222\checkboard",
                "preprocess_dir": r"D:\BBNC\Dataset\20251222\checkboard_remap",
            },
            {
                "name": "checkerboard2",
                "input_root": r"E:\rawdata\20251222\checkboard2",
                "preprocess_dir": r"D:\BBNC\Dataset\20251222\checkboard2_remap",
            },
        ],
        "real_sets": [
            {
                "name": "real1",
                "input_root": r"E:\rawdata\20251222\real1",
                "output_dir": r"D:\BBNC\Dataset\20251222\real_remap",
            },
            {
                "name": "pointboard",
                "input_root": r"E:\rawdata\20251222\pointboard",
                "output_dir": r"D:\BBNC\Dataset\20251222\pointboard_remap",
            },
        ],
    },
    "raw_calib_options": {
        "mla_calibration": {
            "refine_method": "circle",
            "refine_size": 11,
        },
    },
    "preprocess": {
        "Nnum": 9,
        "view_spec": "all",
        "white_view_spec": "circle3.5",
        "crop_h": 768,
        "crop_w": 1024,
        "flip_h": True,
        "flip_w": True,
        "input_postfix": ".bmp",
        "output_scale": 320.0,
        "output_dtype": "uint8",
        "enable_highlight_processing": False,
        "overexposed_grid_size": 5,
    },
    "checkerboard": {
        "square_size": 25,
        "grid_size": 9,
        "view_grid_size": 5,
        "field_view_spec": "circle3.5",
        "center_uv": [5, 5],
        "center_focal_m": 105e-3,
        "pixel_size_m": 3.2e-6,
        "center_calib_source": "checkerboard",
        "field_calib_sources": ["checkerboard", "checkerboard2"],
    },
    "extract_options": {
        "enable_white_balance": True,
        "enable_bad_pixel_mask": True,
        "enable_field_offset": True,
        "export_projected_depth": True,
    },
    "matlab": {
        "show_figures": False,
        "save_figures": True,
    },
}
````

</details>

Git blob `e644b061d22202db93fef360b68f5247c5ed7133`

<details>
<summary><code>fe0a32a3021f670037d660bf040d5b41c7599ea1:process_real_1222.py</code></summary>

````python
from pipelines.run_real_extract import main


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1:
        sys.argv = [sys.argv[0], '--config', 'configs.dataset_20251222']
    main()
````

</details>

当前仓库已把职责拆开；`process_real_1222.py` 仍指向弃用 stub，不能再当现行入口。现在等价的 production 链是：

````powershell
conda run -n soap python pipelines/run_extract_prefield.py --config configs.dataset_20251222 --sets pointboard
conda run -n soap python pipelines/run_project_prefield_depths.py --config configs.dataset_20251222 --sets pointboard --source mpdat --overwrite
conda run -n soap python pipelines/run_apply_fieldoffset.py --config configs.dataset_20251222 --sets pointboard
````

现行语义：`.tif` 是 pre-fieldoffset public stack；`_interp.tif` 是 fieldoffset 后 stack；`_z_proj.tif` 是 public projected depth sidecar。

<details>
<summary><code>current:configs/dataset_20251222.py</code></summary>

````python
CONFIG = {
    "dataset_name": "20251222",
    "paths": {
        "output_root": r"D:\BBNC\Dataset\20251222",
        "raw_calib": {
            "data_dir": r"E:\rawdata\20251222",
            "sum_dir": r"E:\rawdata\20251222\white",
        },
        "checkerboard_sets": [
            {
                "name": "checkerboard",
                "input_root": r"E:\rawdata\20251222\checkboard",
                "preprocess_dir": r"D:\BBNC\Dataset\20251222\checkboard_remap",
            },
            {
                "name": "checkerboard2",
                "input_root": r"E:\rawdata\20251222\checkboard2",
                "preprocess_dir": r"D:\BBNC\Dataset\20251222\checkboard2_remap",
            },
        ],
        "real_sets": [
            {
                "name": "real1",
                "input_root": r"E:\rawdata\20251222\real1",
                "output_dir": r"D:\BBNC\Dataset\20251222\real_remap",
            },
            {
                "name": "pointboard",
                "input_root": r"E:\rawdata\20251222\pointboard",
                "output_dir": r"D:\BBNC\Dataset\20251222\pointboard_remap",
            },
        ],
    },
    "raw_calib_options": {
        "mla_calibration": {
            "refine_method": "circle",
            "refine_size": 11,
        },
    },
    "preprocess": {
        "Nnum": 9,
        "view_spec": "all",
        "white_view_spec": "circle3.5",
        "crop_h": 768,
        "crop_w": 1024,
        "flip_h": True,
        "flip_w": True,
        "input_postfix": ".bmp",
        "output_scale": 320.0,
        "output_dtype": "uint8",
        "enable_highlight_processing": False,
        "overexposed_grid_size": 5,
    },
    "checkerboard": {
        "square_size": 25,
        "grid_size": 9,
        "view_grid_size": 5,
        "field_view_spec": "circle3.5",
        "center_uv": [5, 5],
        "center_focal_m": 105e-3,
        "pixel_size_m": 3.2e-6,
        "center_calib_source": "checkerboard",
        "field_calib_sources": ["checkerboard", "checkerboard2"],
    },
    "prefield": {
        "sets": ["checkerboard", "checkerboard2", "pointboard"],
    },
    "photometric_refine": {
        "sets": ["checkerboard", "checkerboard2", "pointboard", "real1"],
        "sample_lists": {
            "real1": r"configs\sample_lists\20251222_real1_lambertian_strict.txt",
        },
    },
    "apply_fieldoffset": {
        "sets": ["pointboard", "real1"],
    },
    "fieldoffset_quality": {
        "sets": ["checkerboard", "checkerboard2", "pointboard"],
    },
    "depth_cache": {
        "sets": ["checkerboard", "checkerboard2"],
    },
    "extract_options": {
        "enable_white_balance": True,
        "enable_bad_pixel_mask": True,
        "enable_field_offset": True,
    },
    "matlab": {
        "show_figures": False,
        "save_figures": True,
    },
}
````

</details>

<details>
<summary><code>current:pipelines/run_extract_prefield.py</code></summary>

````python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tifffile as tif
from loguru import logger

from algorithms.preprocess.no_scan_preprocess import NoScanPreprocessorV2
from project_contracts import (
    ensure_dir,
    load_config,
    raw_asset_paths,
    resolve_requested_sets,
    resolve_set,
    resolve_set_public_dir,
    resolve_set_view_spec,
    resolve_viewidxs,
    validate_raw_calib_assets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract public pre-fieldoffset .tif stacks.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sets", nargs="*", default=None, help="Configured checkerboard/real set names. Defaults to config prefield.sets.")
    return parser


def resolve_prefield_source(config: dict[str, Any], name: str) -> tuple[dict[str, Any], str, Path, str]:
    dataset, kind = resolve_set(config, name)
    return dataset, kind, resolve_set_public_dir(config, name), resolve_set_view_spec(config, name)


def format_view_output(viewimg: np.ndarray, output_dtype: str) -> np.ndarray:
    output_dtype = str(output_dtype).lower()
    if output_dtype == "float32":
        return viewimg.astype("float32")
    if output_dtype == "uint8":
        return (viewimg.clip(0, 1) * 255.0).round().astype("uint8")
    raise ValueError(f"Unsupported output_dtype: {output_dtype}")


def build_preprocessor(
    config: dict[str, Any],
    view_spec: str,
    raw_assets: dict[str, Path],
) -> NoScanPreprocessorV2:
    preprocess_cfg = config["preprocess"]
    extract_cfg = config["extract_options"]
    viewidxs = resolve_viewidxs(view_spec, preprocess_cfg["Nnum"])
    white_viewidxs = resolve_viewidxs(preprocess_cfg["white_view_spec"], preprocess_cfg["Nnum"])
    return NoScanPreprocessorV2(
        slope_map_path=raw_assets["slope_map"],
        error_map_path=raw_assets["full_img_mask"],
        centers_npy_path=raw_assets["mla_centers_ideal"],
        Nnum=preprocess_cfg["Nnum"],
        viewidxs=viewidxs,
        white_viewidxs=white_viewidxs,
        crop_h=preprocess_cfg["crop_h"],
        crop_w=preprocess_cfg["crop_w"],
        flip_h=preprocess_cfg["flip_h"],
        flip_w=preprocess_cfg["flip_w"],
        overexposed_grid_size=preprocess_cfg["overexposed_grid_size"],
        apply_white_balance=extract_cfg["enable_white_balance"],
        apply_bad_pixel_mask=extract_cfg["enable_bad_pixel_mask"],
        white_percentile=preprocess_cfg["white_percentile"],
        white_core_radius=preprocess_cfg["white_core_radius"],
        white_patch_radius=preprocess_cfg["white_patch_radius"],
        white_relative_floor=preprocess_cfg["white_relative_floor"],
        min_valid_weight=preprocess_cfg["min_valid_weight"],
        output_scale=preprocess_cfg["output_scale"],
        output_dtype="float32",
        enable_highlight_processing=preprocess_cfg["enable_highlight_processing"],
        highlight_saturation_threshold=preprocess_cfg["highlight_saturation_threshold"],
        highlight_min_area=preprocess_cfg["highlight_min_area"],
        highlight_target_percentile=preprocess_cfg["highlight_target_percentile"],
        highlight_inner_feather_px=preprocess_cfg["highlight_inner_feather_px"],
        highlight_pad=preprocess_cfg["highlight_pad"],
        nan_fill_iterations=preprocess_cfg["nan_fill_iterations"],
    )


def extract_collection(
    config: dict[str, Any],
    dataset: dict[str, Any],
    kind: str,
    output_dir: Path,
    preprocessor: NoScanPreprocessorV2,
) -> None:
    preprocess_cfg = config["preprocess"]
    ensure_dir(output_dir)
    for folder in sorted(dataset["input_root"].iterdir()):
        if not folder.is_dir():
            continue
        viewimg = preprocessor.process(folder, postfix=preprocess_cfg["input_postfix"])
        tif.imwrite(output_dir / f"{folder.name}.tif", format_view_output(viewimg, preprocess_cfg["output_dtype"]))
        logger.info(f"Extracted prefield {kind} folder: {folder.name}")


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    raw_assets = validate_raw_calib_assets(config)
    requested_sets = resolve_requested_sets(args.sets, config["prefield"]["sets"], "prefield")

    preprocessors: dict[str, NoScanPreprocessorV2] = {}
    for set_name in requested_sets:
        dataset, kind, output_dir, view_spec = resolve_prefield_source(config, set_name)
        if view_spec not in preprocessors:
            preprocessors[view_spec] = build_preprocessor(config, view_spec, raw_assets)
        extract_collection(config, dataset, kind, output_dir, preprocessors[view_spec])


if __name__ == "__main__":
    main()
````

</details>

<details>
<summary><code>current:pipelines/run_project_prefield_depths.py</code></summary>

````python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger

from algorithms.depth_projection.project_depth import project_depth_file
from algorithms.preprocess.no_scan_preprocess import process_mpdat
from project_contracts import (
    depth_cache_dir,
    depth_cache_sets,
    load_config,
    projection_sets,
    projection_source,
    public_stack_paths,
    resolve_requested_sets,
    resolve_set,
    resolve_set_public_dir,
    validate_center_calib_assets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate public _z_proj.tif depth sidecars for prefield .tif stacks.  "
            "Source can be private depth cache (fast, no PyMps) or raw mpdat files."
        ),
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--sets", nargs="*", default=None,
        help="Set names to project. Defaults to projection.sets in config.",
    )
    parser.add_argument(
        "--source", choices=["auto", "cache", "mpdat"], default=None,
        help="Depth source override. Defaults to projection.source in config.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing _z_proj.tif files.")
    return parser


def list_public_stacks(public_dir: Path) -> list[tuple[str, Path]]:
    """List public prefield .tif stacks (excluding sidecars)."""
    return [(path.stem, path) for path in public_stack_paths(public_dir)]


def _try_cache_source(
    stem: str,
    cache_dir: Path | None,
    center_calibration_mat: Path,
    width: int,
    height: int,
    output_path: Path,
) -> bool:
    """Project from cache _x/_y/_z.tif files.  Returns True on success."""
    if cache_dir is None or not cache_dir.exists():
        return False
    x_path = cache_dir / f"{stem}_x.tif"
    y_path = cache_dir / f"{stem}_y.tif"
    z_path = cache_dir / f"{stem}_z.tif"
    if not x_path.exists() or not y_path.exists() or not z_path.exists():
        return False
    project_depth_file(x_path, y_path, z_path, center_calibration_mat, width, height, output_path)
    return True


def _try_mpdat_source(
    stem: str,
    input_root: Path | None,
    center_calibration_mat: Path,
    width: int,
    height: int,
    output_path: Path,
) -> bool:
    """Project directly from mpdat in input_root/stem/.  Returns True on success."""
    if input_root is None:
        return False
    sample_dir = input_root / stem
    if not sample_dir.is_dir():
        return False
    mpdat_files = sorted(p for p in sample_dir.iterdir() if p.suffix.lower() == ".mpdat")
    if not mpdat_files:
        return False
    import tifffile as tif
    _img, depth, x, y = process_mpdat(mpdat_files[0])
    # Write to temp xyz then project (reuse existing project_depth_file).
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tif.imwrite(tmp / "x.tif", x)
        tif.imwrite(tmp / "y.tif", y)
        tif.imwrite(tmp / "z.tif", depth)
        project_depth_file(tmp / "x.tif", tmp / "y.tif", tmp / "z.tif", center_calibration_mat, width, height, output_path)
    return True


def project_set_depths(
    config: dict[str, Any],
    set_name: str,
    center_calibration_mat: Path,
    width: int,
    height: int,
    source_mode: str,
    overwrite: bool,
) -> dict[str, Any]:
    """Project _z_proj.tif sidecars for one set, enumerated from public stacks."""
    dataset, kind = resolve_set(config, set_name)
    public_dir = resolve_set_public_dir(config, set_name)
    if not public_dir.exists():
        raise FileNotFoundError(f"Public prefield directory does not exist: {public_dir}")

    # Only use cache for sets explicitly listed in depth_cache.sets to avoid
    # consuming stale cache from a previous config that included this set.
    cache_eligible = set_name in depth_cache_sets(config)
    cache_dir: Path | None = depth_cache_dir(config, set_name) if cache_eligible else None
    input_root: Path | None = dataset.get("input_root")

    stacks = list_public_stacks(public_dir)
    projected = 0
    skipped_existing = 0
    stale_existing: list[str] = []
    source_used: dict[str, str] = {}
    failed: list[str] = []

    # Freshness floor: _z_proj must be newer than both the public stack and
    # the center calibration mat (changing extrinsics invalidates all z_proj).
    try:
        calib_mtime = center_calibration_mat.stat().st_mtime
    except OSError:
        calib_mtime = 0.0

    for stem, stack_path in stacks:
        output_path = public_dir / f"{stem}_z_proj.tif"
        if output_path.exists() and not overwrite:
            skipped_existing += 1
            try:
                z_mtime = output_path.stat().st_mtime
                freshness_floor = max(stack_path.stat().st_mtime, calib_mtime)
                if z_mtime < freshness_floor:
                    stale_existing.append(stem)
                    logger.warning(
                        f"Stale _z_proj.tif for {set_name}/{stem}: "
                        f"older than source .tif or iniCamPose.mat (use --overwrite to regenerate)"
                    )
            except OSError:
                pass
            continue

        ok = False
        used = "none"
        if source_mode in ("cache", "auto"):
            ok = _try_cache_source(stem, cache_dir, center_calibration_mat, width, height, output_path)
            if ok:
                used = "cache"

        if not ok and source_mode in ("mpdat", "auto"):
            ok = _try_mpdat_source(stem, input_root, center_calibration_mat, width, height, output_path)
            if ok:
                used = "mpdat"

        if ok:
            projected += 1
            source_used[stem] = used
            logger.info(f"Projected {set_name}/{stem} via {used}")
        else:
            failed.append(stem)
            logger.warning(f"No depth source for {set_name}/{stem}")

    return {
        "set": set_name,
        "kind": kind,
        "public_dir": str(public_dir),
        "source_mode": source_mode,
        "public_stacks": len(stacks),
        "projected": projected,
        "skipped_existing": skipped_existing,
        "stale_existing": stale_existing,
        "failed": failed,
        "source_used_summary": {
            "cache": sum(1 for v in source_used.values() if v == "cache"),
            "mpdat": sum(1 for v in source_used.values() if v == "mpdat"),
        },
    }


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    center_assets = validate_center_calib_assets(config)
    requested_sets = resolve_requested_sets(args.sets, projection_sets(config), "projection")
    source_mode = args.source if args.source is not None else projection_source(config)

    preprocess_cfg = config["preprocess"]
    summary = {
        "config": args.config,
        "center_calibration_mat": str(center_assets["calibration_mat"]),
        "source_mode": source_mode,
        "image_size": {
            "width": int(preprocess_cfg["crop_w"]),
            "height": int(preprocess_cfg["crop_h"]),
        },
        "overwrite": bool(args.overwrite),
        "sets": {},
    }
    all_failed: list[str] = []
    all_stale: list[str] = []
    for set_name in requested_sets:
        result = project_set_depths(
            config,
            set_name,
            center_assets["calibration_mat"],
            int(preprocess_cfg["crop_w"]),
            int(preprocess_cfg["crop_h"]),
            source_mode,
            bool(args.overwrite),
        )
        summary["sets"][set_name] = result
        for stem in result.get("failed", []):
            all_failed.append(f"{set_name}/{stem}")
        for stem in result.get("stale_existing", []):
            all_stale.append(f"{set_name}/{stem}")
    print(json.dumps(summary, indent=2))
    errors: list[str] = []
    if all_failed:
        errors.append(
            f"{len(all_failed)} sample(s) with no available depth source: {all_failed[:10]}"
        )
    if all_stale:
        errors.append(
            f"{len(all_stale)} existing _z_proj.tif file(s) are stale "
            f"(older than source .tif or iniCamPose.mat): {all_stale[:10]}. "
            f"Re-run with --overwrite to regenerate."
        )
    if errors:
        raise RuntimeError("Projection pipeline failed:\n  " + "\n  ".join(errors))


if __name__ == "__main__":
    main()
````

</details>

<details>
<summary><code>current:pipelines/run_apply_fieldoffset.py</code></summary>

````python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tifffile as tif
import torch
import torch.nn.functional as F
from loguru import logger

from project_contracts import (
    field_asset_paths,
    load_config,
    load_field_calibration,
    public_stack_paths,
    resolve_requested_sets,
    resolve_set_public_dir,
    resolve_set_view_spec,
    resolve_viewidxs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply a fieldoffset calibration to prefield .tif stacks and write _interp.tif.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sets", nargs="*", default=None, help="Configured checkerboard/real set names. Defaults to config apply_fieldoffset.sets.")
    parser.add_argument("--field-calibration-mat", type=Path, default=None)
    return parser


def default_field_calibration_mat(config: dict[str, Any]) -> Path:
    assets = field_asset_paths(config)
    photometric = assets["asset_dir"] / "field_calibration_photometric.mat"
    return photometric if photometric.exists() else assets["calibration_mat"]


def normalize_stack(stack: np.ndarray) -> np.ndarray:
    out = stack.astype(np.float32)
    if np.nanmax(out) > 2.0:
        if np.issubdtype(stack.dtype, np.integer):
            out /= float(np.iinfo(stack.dtype).max)
        else:
            out /= 255.0
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def restore_dtype(stack: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        max_value = float(np.iinfo(dtype).max)
        return np.rint(stack.clip(0.0, 1.0) * max_value).astype(dtype)
    return stack.astype(dtype)


def build_field_shifts(field_data: dict[str, Any], height: int, width: int, device: torch.device) -> torch.Tensor:
    shifts = torch.from_numpy(np.asarray(field_data["fieldoffset"])).permute(1, 0, 2, 3).float()
    shifts = F.interpolate(
        shifts.permute(2, 3, 0, 1),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).permute(2, 3, 0, 1)
    return shifts.to(device)


def apply_field_offsets(stack: np.ndarray, field_data: dict[str, Any], stack_viewidxs: list[int], device: torch.device) -> np.ndarray:
    if field_data["uv_order"] != "vu":
        raise ValueError(f"Unsupported uv_order: {field_data['uv_order']}")
    if field_data["offset_component_order"] != "xy":
        raise ValueError(f"Unsupported offset_component_order: {field_data['offset_component_order']}")
    if field_data["block_axis_order"] != "xy":
        raise ValueError(f"Unsupported block_axis_order: {field_data['block_axis_order']}")

    img = torch.from_numpy(normalize_stack(stack)).float().to(device)
    _, height, width = img.shape
    yy, xx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    shifts = build_field_shifts(field_data, height, width, device)
    view_index_to_stack = {int(viewidx): stack_idx for stack_idx, viewidx in enumerate(stack_viewidxs)}
    corrected = 0
    for local_view, view_idx in enumerate(np.asarray(field_data["viewidxs"]).reshape(-1)):
        view_idx = int(view_idx)
        if view_idx not in view_index_to_stack:
            continue
        shift_x = shifts[:, :, local_view, 0]
        shift_y = shifts[:, :, local_view, 1]
        wx = (xx - shift_x).clamp(0, width - 1)
        wy = (yy - shift_y).clamp(0, height - 1)
        grid = torch.stack((2.0 * wx / (width - 1) - 1.0, 2.0 * wy / (height - 1) - 1.0), dim=-1).unsqueeze(0)
        stack_idx = view_index_to_stack[view_idx]
        warped = F.grid_sample(img[stack_idx : stack_idx + 1][None], grid, mode="bicubic", padding_mode="border", align_corners=True)
        img[stack_idx : stack_idx + 1] = warped[0, 0].clamp(0, 1)
        corrected += 1
    logger.info(f"Field offset views: corrected={corrected}, uncalibrated_kept={len(stack_viewidxs) - corrected}")
    return img.cpu().numpy().clip(0.0, 1.0)


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    field_mat = args.field_calibration_mat or default_field_calibration_mat(config)
    field_data = load_field_calibration(config, field_mat)
    requested_sets = resolve_requested_sets(args.sets, config["apply_fieldoffset"]["sets"], "apply_fieldoffset")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Applying fieldoffset from {field_mat} on device {device}")

    for set_name in requested_sets:
        stack_dir = resolve_set_public_dir(config, set_name)
        view_spec = resolve_set_view_spec(config, set_name)
        stack_viewidxs = resolve_viewidxs(view_spec, config["preprocess"]["Nnum"])
        for stack_path in public_stack_paths(stack_dir):
            stack_disk = tif.imread(stack_path)
            corrected = apply_field_offsets(stack_disk, field_data, stack_viewidxs, device)
            out_path = stack_path.with_name(f"{stack_path.stem}_interp.tif")
            tif.imwrite(out_path, restore_dtype(corrected, stack_disk.dtype))
            logger.info(f"Wrote fieldoffset-corrected stack: {out_path}")


if __name__ == "__main__":
    main()
````

</details>

## 6. V6 real-data fine-tune 配置

存在，family 为 `/home/disk1/LFdisp/exps/V6RealFT`。基础 YAML 是快照内 `configs/experiments/view81_fullres_ft.yaml`，模型 override 为 `model=dispnetv6_ms`，loss 为 `l1_wn_real_labeled`。`version_2` 是 clean canonical baseline；与本包 Pretrain v4 直接对应的是 `V6RealFT/version_4` 和 `version_5`：两者都从 `V6Pretrain/version_4/checkpoints/last.ckpt` 初始化，区别是 FT 阶段 latent alias 开/关。

<details>
<summary><code>configs/experiments/view81_fullres_ft.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - view81_real_l1

name: "V5View81FullResFT"
ckpt_path: "/home/disk1/LFdisp/exps/V5View81PB/version_8/checkpoints/last.ckpt"

# Small probe: full-resolution supervised real finetune only.
# The later from-scratch resolution ablation should add RGBD/mono resize support separately.
cropsize: [768, 1024]

training:
  batchsize: 1
  max_steps: 3000
  val_check_interval: 300
  num_workers: 4
  devices: [0,1,2,3,4,5,6,7]

optimizer:
  scratch_lr: 5e-5
  finetuned_lr: 5e-5
  same_lr: true
  warmup_ratio: 0.05

checkpoint:
  filename: "frft-{step:04d}-{depth_MAE:.4f}"

train_dataset:
  mono_datasets:
    hypersim:
      weight: 0.0
    irs:
      weight: 0.0
    tartanair:
      weight: 0.0
    vkitti2:
      weight: 0.0
    fsd:
      weight: 0.0
  datasets:
    hci:
      weight: 0.0
    inria:
      weight: 0.0
    urban:
      weight: 0.0
    real_M:
      weight: 0.0
    real_MC1:
      weight: 0.0
    real2_M:
      weight: 0.0
    real2_MC1:
      weight: 0.0
    real2_SB:
      weight: 0.0
    real2_MB:
      weight: 0.0
    real2_SBC1:
      weight: 0.0
    real2_MBC1:
      weight: 0.0
    real_S:
      weight: 0.007
      name: real_labeled
      randomrotaug: false
    real_SC1:
      weight: 0.011
      name: real_labeled
      randomrotaug: false
    real2_S:
      weight: 0.008
      name: real_labeled
      randomrotaug: false
    real2_SC1:
      weight: 0.008
      name: real_labeled
      randomrotaug: false
    pointboard:
      name: real_labeled
      randomrotaug: false
````

</details>

<details>
<summary><code>/home/disk1/LFdisp/exps/V6RealFT/version_2/run.sh</code></summary>

````bash
python \
    src/train.py \
    experiments=view81_fullres_ft \
    model=dispnetv6_ms \
    loss=l1_wn_real_labeled \
    name=V6RealFT \
    ckpt_path=/home/disk1/LFdisp/exps/V6Pretrain/version_0/checkpoints/last.ckpt \
    cropsize=[768,1024] \
    training.devices=[0,1,2,3] \
    training.batchsize=4 \
    training.accumulate_grad_batches=1 \
    training.max_steps=12000 \
    training.val_check_interval=1200 \
    train_dataset.mono_datasets.hypersim.weight=0.4234525865213901 \
    train_dataset.mono_datasets.fsd.weight=0.27654741347860984 \
    train_dataset.mono_datasets.irs.weight=0.0 \
    train_dataset.mono_datasets.tartanair.weight=0.0 \
    train_dataset.mono_datasets.vkitti2.weight=0.0 \
    train_dataset.mono_datasets.hypersim.randomresize=false \
    train_dataset.mono_datasets.fsd.randomresize=false \
    train_dataset.mono_datasets.hypersim.ensure_min_crop_size=false \
    train_dataset.mono_datasets.fsd.ensure_min_crop_size=false \
    train_dataset.datasets.hci.weight=0.0 \
    train_dataset.datasets.inria.weight=0.0 \
    train_dataset.datasets.urban.weight=0.0 \
    train_dataset.datasets.real_S.weight=0.03935767707875055 \
    train_dataset.datasets.real_S.name=real_labeled \
    train_dataset.datasets.real_SC1.weight=0.061847778266608 \
    train_dataset.datasets.real_SC1.name=real_labeled \
    train_dataset.datasets.real2_S.weight=0.04498020237571491 \
    train_dataset.datasets.real2_S.name=real_labeled \
    train_dataset.datasets.real2_SC1.weight=0.04498020237571491 \
    train_dataset.datasets.real2_SC1.name=real_labeled \
    train_dataset.datasets.pointboard.weight=0.04883413990321162 \
    train_dataset.datasets.pointboard.name=real_labeled \
    train_dataset.datasets.real_M.weight=0.0 \
    train_dataset.datasets.real_MC1.weight=0.0 \
    train_dataset.datasets.real2_M.weight=0.0 \
    train_dataset.datasets.real2_MC1.weight=0.0 \
    train_dataset.datasets.real2_SB.weight=0.03777777777777778 \
    train_dataset.datasets.real2_SB.name=real_photo \
    train_dataset.datasets.real2_MB.weight=0.0 \
    train_dataset.datasets.real2_SBC1.weight=0.02222222222222222 \
    train_dataset.datasets.real2_SBC1.name=real_photo \
    train_dataset.datasets.real2_MBC1.weight=0.0 \
    loss.real_labeled.disp.photo.occ_mode=visibility \
    loss.real_labeled.disp.photo.weight=5.0 \
    loss.real_labeled.disp.photo.erode_pixels=5 \
    loss.real_labeled.disp.l1.weight=1.0 \
    loss.real_labeled.disp.l1.erode_pixels=5 \
    loss.real_labeled.disp.weighted_normal.weight=2.0 \
    loss.real_labeled.disp.weighted_normal.erode_pixels=5 \
    loss.real_photo.disp.photo.occ_mode=visibility \
    loss.real_photo.disp.photo.weight=5.0 \
    loss.real_photo.disp.photo.erode_pixels=5 \
````

</details>

<details>
<summary><code>/home/disk1/LFdisp/exps/V6RealFT/version_4/run.sh</code></summary>

````bash
python \
    src/train.py \
    experiments=view81_fullres_ft \
    model=dispnetv6_ms \
    loss=l1_wn_real_labeled \
    name=V6RealFT \
    ckpt_path=/home/disk1/LFdisp/exps/V6Pretrain/version_4/checkpoints/last.ckpt \
    cropsize=[768,1024] \
    training.devices=[0,1,2,3] \
    training.batchsize=4 \
    training.accumulate_grad_batches=1 \
    training.max_steps=12000 \
    training.val_check_interval=1200 \
    train_dataset.mono_datasets.hypersim.weight=0.4234525865213901 \
    train_dataset.mono_datasets.fsd.weight=0.27654741347860984 \
    train_dataset.mono_datasets.irs.weight=0.0 \
    train_dataset.mono_datasets.tartanair.weight=0.0 \
    train_dataset.mono_datasets.vkitti2.weight=0.0 \
    train_dataset.mono_datasets.hypersim.randomresize=false \
    train_dataset.mono_datasets.fsd.randomresize=false \
    train_dataset.mono_datasets.hypersim.ensure_min_crop_size=false \
    train_dataset.mono_datasets.fsd.ensure_min_crop_size=false \
    train_dataset.datasets.hci.weight=0.0 \
    train_dataset.datasets.inria.weight=0.0 \
    train_dataset.datasets.urban.weight=0.0 \
    train_dataset.datasets.real_S.weight=0.03935767707875055 \
    train_dataset.datasets.real_S.name=real_labeled \
    train_dataset.datasets.real_SC1.weight=0.061847778266608 \
    train_dataset.datasets.real_SC1.name=real_labeled \
    train_dataset.datasets.real2_S.weight=0.04498020237571491 \
    train_dataset.datasets.real2_S.name=real_labeled \
    train_dataset.datasets.real2_SC1.weight=0.04498020237571491 \
    train_dataset.datasets.real2_SC1.name=real_labeled \
    train_dataset.datasets.pointboard.weight=0.04883413990321162 \
    train_dataset.datasets.pointboard.name=real_labeled \
    train_dataset.datasets.real_M.weight=0.0 \
    train_dataset.datasets.real_MC1.weight=0.0 \
    train_dataset.datasets.real2_M.weight=0.0 \
    train_dataset.datasets.real2_MC1.weight=0.0 \
    train_dataset.datasets.real2_SB.weight=0.03777777777777778 \
    train_dataset.datasets.real2_SB.name=real_photo \
    train_dataset.datasets.real2_MB.weight=0.0 \
    train_dataset.datasets.real2_SBC1.weight=0.02222222222222222 \
    train_dataset.datasets.real2_SBC1.name=real_photo \
    train_dataset.datasets.real2_MBC1.weight=0.0 \
    loss.real_labeled.disp.photo.occ_mode=visibility \
    loss.real_labeled.disp.photo.weight=5.0 \
    loss.real_labeled.disp.photo.erode_pixels=5 \
    loss.real_labeled.disp.l1.weight=1.0 \
    loss.real_labeled.disp.l1.erode_pixels=5 \
    loss.real_labeled.disp.weighted_normal.weight=2.0 \
    loss.real_labeled.disp.weighted_normal.erode_pixels=5 \
    loss.real_photo.disp.photo.occ_mode=visibility \
    loss.real_photo.disp.photo.weight=5.0 \
    loss.real_photo.disp.photo.erode_pixels=5 \
    gpuaug.random_latent_alias_aug=true \
````

</details>

<details>
<summary><code>/home/disk1/LFdisp/exps/V6RealFT/version_5/run.sh</code></summary>

````bash
python \
    src/train.py \
    experiments=view81_fullres_ft \
    model=dispnetv6_ms \
    loss=l1_wn_real_labeled \
    name=V6RealFT \
    ckpt_path=/home/disk1/LFdisp/exps/V6Pretrain/version_4/checkpoints/last.ckpt \
    cropsize=[768,1024] \
    training.devices=[0,1,2,3] \
    training.batchsize=4 \
    training.accumulate_grad_batches=1 \
    training.max_steps=12000 \
    training.val_check_interval=1200 \
    train_dataset.mono_datasets.hypersim.weight=0.4234525865213901 \
    train_dataset.mono_datasets.fsd.weight=0.27654741347860984 \
    train_dataset.mono_datasets.irs.weight=0.0 \
    train_dataset.mono_datasets.tartanair.weight=0.0 \
    train_dataset.mono_datasets.vkitti2.weight=0.0 \
    train_dataset.mono_datasets.hypersim.randomresize=false \
    train_dataset.mono_datasets.fsd.randomresize=false \
    train_dataset.mono_datasets.hypersim.ensure_min_crop_size=false \
    train_dataset.mono_datasets.fsd.ensure_min_crop_size=false \
    train_dataset.datasets.hci.weight=0.0 \
    train_dataset.datasets.inria.weight=0.0 \
    train_dataset.datasets.urban.weight=0.0 \
    train_dataset.datasets.real_S.weight=0.03935767707875055 \
    train_dataset.datasets.real_S.name=real_labeled \
    train_dataset.datasets.real_SC1.weight=0.061847778266608 \
    train_dataset.datasets.real_SC1.name=real_labeled \
    train_dataset.datasets.real2_S.weight=0.04498020237571491 \
    train_dataset.datasets.real2_S.name=real_labeled \
    train_dataset.datasets.real2_SC1.weight=0.04498020237571491 \
    train_dataset.datasets.real2_SC1.name=real_labeled \
    train_dataset.datasets.pointboard.weight=0.04883413990321162 \
    train_dataset.datasets.pointboard.name=real_labeled \
    train_dataset.datasets.real_M.weight=0.0 \
    train_dataset.datasets.real_MC1.weight=0.0 \
    train_dataset.datasets.real2_M.weight=0.0 \
    train_dataset.datasets.real2_MC1.weight=0.0 \
    train_dataset.datasets.real2_SB.weight=0.03777777777777778 \
    train_dataset.datasets.real2_SB.name=real_photo \
    train_dataset.datasets.real2_MB.weight=0.0 \
    train_dataset.datasets.real2_SBC1.weight=0.02222222222222222 \
    train_dataset.datasets.real2_SBC1.name=real_photo \
    train_dataset.datasets.real2_MBC1.weight=0.0 \
    loss.real_labeled.disp.photo.occ_mode=visibility \
    loss.real_labeled.disp.photo.weight=5.0 \
    loss.real_labeled.disp.photo.erode_pixels=5 \
    loss.real_labeled.disp.l1.weight=1.0 \
    loss.real_labeled.disp.l1.erode_pixels=5 \
    loss.real_labeled.disp.weighted_normal.weight=2.0 \
    loss.real_labeled.disp.weighted_normal.erode_pixels=5 \
    loss.real_photo.disp.photo.occ_mode=visibility \
    loss.real_photo.disp.photo.weight=5.0 \
    loss.real_photo.disp.photo.erode_pixels=5 \
    gpuaug.random_latent_alias_aug=false \
````

</details>

## 7. 严格对应的完整 `configs/` 与 `scripts/` 文件内容

以下不是当前 repo checkout，而是 `V6Pretrain/version_4/backup/` 的实验时快照。

<details>
<summary><code>configs/callbacks/monitor_dispnetv3_minimal.yaml</code></summary>

````yaml
callbacks:
  weight_stats:
    _target_: callbacks.simple_weight_stats_logger.SimpleWeightStatsLogger
    log_every_n_steps: 200
    modules:
      encoder: "model.encoder"
      costprocess: "model.costprocess_af"
      gru: "model.update_block"

  erf_probe:
    _target_: callbacks.erf_probe_logger.ERFProbeLogger
    enabled: true
    every_n_val_epochs: 1
    crop_hw: [256, 256]
    num_samples: 1
    modules:
      encoder: "model.encoder"
      costprocess: "model.costprocess_af"
      gru: "model.update_block"
````

</details>

<details>
<summary><code>configs/config_base.yaml</code></summary>

````yaml
defaults:
  - _self_
  - paths: a100
  - gpuaug: default
  - train_dataset: mono
  - val_dataset: real_combined
  - model: dispnetv2
  - loss: disp_l1
  - metric: depth_normal_basic
  - evaluation: full_mesh
  - experiments: null
  - override hydra/job_logging: disabled

hydra:
  output_subdir: null
  run:
    dir: .

debug: false
lightning_module:
  _target_: model_interface.ModelInterface
name: "LFdisp"
logdir: ${paths.project_logs}
log_every_n_steps: 200
logimg_every_n_steps: null  # 将在代码中设置为max_steps/10
val_check_interval: null
check_val_every_n_epoch: null

resume: null
resume_ckpt_path: null
ckpt_path: null
sr: null

mindisp: -9
maxdisp: 10
# minz 和 maxz 必须显式指定（单位：mm）
# 这些值用于深度范围的可视化和分析
minz: 500.0  # 最小深度值，需要根据实际数据集调整
maxz: 3000.0  # 最大深度值，需要根据实际数据集调整
resize_factor: 1
viewspos: [[-2, 0], [-1, 0], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]
viewsnum: 9
cropsize: [512, 512]

optimizer:
  name: "AdamW"
  scratch_lr: 5e-4
  finetuned_lr: 5e-5
  same_lr: true
  weight_decay: 0
  betas: [0.9, 0.999]
  eps: 1e-8
  scheduler: "poly"
  warmup_ratio: 0.1
  start_div_factor: 25
  final_div_factor: 50
  power: 0.9

training:
  precision: "32"
  max_epochs: -1
  max_steps: 5000
  batchsize: 2
  num_workers: 2
  accumulate_grad_batches: 1
  devices: [0]
  val_check_interval: ${val_check_interval}
  check_val_every_n_epoch: ${check_val_every_n_epoch}
  log_every_n_steps: ${log_every_n_steps}
  limit_train_batches: 0.8
  limit_val_batches: 0.8
  gradient_clip_val: 10.0
  num_sanity_val_steps: 1

checkpoint:
  monitor: "depth_MAE"  # 关键字段：指定要监控的指标
  mode: "min"               # 关键字段：指定'越小越好'还是'越大越好'
  save_top_k: 2
  save_last: false
  filename: "dispnet-{step:02d}-{depth_MAE:.4f}"
````

</details>

<details>
<summary><code>configs/evaluation/full_mesh.yaml</code></summary>

````yaml
# ==========================
# 1. 定义可复用的指标块 (Anchors)
# ==========================
_definitions:
  # 光度一致性 (所有数据集通用)
  photo_metrics: &photo_metrics
    FPhoto:
      _target_: metrics.photometric.PhotometricConsistency
    RPhoto:
      _target_: metrics.photometric.ReversePhotometricConsistency

  # 法线误差 (所有数据集通用)
  normal_metrics: &normal_metrics
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
      erosion_pixels: 5              # 过滤边界不稳定区域
      filter_depth_edges: true       # 过滤深度突变区域
      depth_edge_percentile: 0.05    # 剔除梯度最大的 5%
    Normal_Med:
      _target_: metrics.angular.MedianAngularError
      mode: histogram                # 内存友好，分布式兼容
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Acc:
      _target_: metrics.angular.AngularThresholdAccuracy
      thresholds: [11.25, 22.5, 30.0]  # 标准阈值
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05

  # 无纹理区域指标 (HCI 和 部分 Real 通用)
  textureless_metrics: &textureless_metrics
    Textureless_MAE:
      _target_: metrics.spatial.TexturelessMAE
    Textureless_MSE:
      _target_: metrics.spatial.TexturelessMSE
    Textureless_BadPix:
      _target_: metrics.spatial.TexturelessBadPix
      threshold: [0.07, 0.2]

  # Mesh 指标 (Chamfer Distance + F-score，按需启用，较慢)
  mesh_metrics: &mesh_metrics
    Mesh_CD:
      _target_: metrics.mesh.ChamferDistanceMetric
      max_edge_len: 50.0
      align_per_component: true
      min_component_faces: 1000
    Mesh_FScore:
      _target_: metrics.mesh.FScoreMetric
      thresholds: [1.0, 5.0, 10.0]
      max_edge_len: 50.0
      align_per_component: true
      min_component_faces: 1000

  # Real 数据集的基础指标 (Planar + Eroded + Normal + Photo)
  real_metrics_base: &real_metrics_base
    <<: *normal_metrics
    <<: *photo_metrics
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.001
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.001
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.07, 0.2]
      planar_threshold: 0.001
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.07, 0.2]
      erosion_pixels: 5

  # Real 数据集的基础指标 + Mesh (仅用于朗伯体无失焦的 S/SC 系列)
  real_metrics_base_mesh: &real_metrics_base_mesh
    <<: *real_metrics_base
    <<: *mesh_metrics

  # Real 数据集的完整指标 (Base + Textureless)
  real_metrics_full: &real_metrics_full
    <<: *real_metrics_base
    <<: *textureless_metrics

  # Real 数据集的完整指标 + Mesh (仅用于朗伯体无失焦的 S/SC 系列)
  real_metrics_full_mesh: &real_metrics_full_mesh
    <<: *real_metrics_base
    <<: *textureless_metrics
    <<: *mesh_metrics

# ==========================
# 2. 实际配置部分
# ==========================
defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real_S: real
  - /val_dataset@real_M: real
  - /val_dataset@real_SC1: real
  - /val_dataset@real_MC1: real
  - /val_dataset@real2_S: real
  - /val_dataset@real2_M: real
  - /val_dataset@real2_SC1: real
  - /val_dataset@real2_SB: real
  - /val_dataset@real2_MB: real
  - /val_dataset@real2_SBC1: real

save_path: "evaluation"
save_visualization: true
save_compressed: true
save_debug_masks: false

# --- HCI 数据集 (混合了部分通用指标和独有指标) ---
hci:
  metrics:
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    <<: *mesh_metrics
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.01, 0.03, 0.07]
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    Edge_MSE:
      _target_: metrics.spatial.EdgeMSE
      edge_threshold: 0.1
    Edge_BadPix:
      _target_: metrics.spatial.EdgeBadPix
      threshold: [0.01, 0.03, 0.07]
      edge_threshold: 0.1
    # HCI 的 Planar 阈值是 0.02，与 Real 的 0.001 不同，所以单独写
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.02
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.02
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.01, 0.03, 0.07]
      planar_threshold: 0.02

# --- Real 数据集 (S 是子集，其他是全集) ---

real_S:
  rootpath: ${paths.real_20251031_S}
  metrics: *real_metrics_base_mesh

real_M:
  rootpath: ${paths.real_20251031_M}
  metrics: *real_metrics_full

real_SC1:
  rootpath: ${paths.real_20251031_SC1}
  metrics: *real_metrics_full_mesh

real_MC1:
  rootpath: ${paths.real_20251031_MC1}
  metrics: *real_metrics_full

real2_S:
  rootpath: ${paths.real2_S}
  metrics: *real_metrics_full_mesh

real2_M:
  rootpath: ${paths.real2_M}
  metrics: *real_metrics_full

real2_SC1:
  rootpath: ${paths.real2_SC1}
  metrics: *real_metrics_full_mesh

real2_SB:
  rootpath: ${paths.real2_SB}
  metrics: *real_metrics_full

real2_MB:
  rootpath: ${paths.real2_MB}
  metrics: *real_metrics_full

real2_SBC1:
  rootpath: ${paths.real2_SBC1}
  metrics: *real_metrics_full
````

</details>

<details>
<summary><code>configs/evaluation/hci_basic.yaml</code></summary>

````yaml
# Basic HCI-only evaluation for baseline model sanity checks.
defaults:
  - /val_dataset@hci: hci
save_path: "evaluation"
save_visualization: true
save_compressed: true

hci:
  metrics:
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.01, 0.03, 0.07]
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    Edge_BadPix0.07:
      _target_: metrics.spatial.EdgeBadPix
      threshold: 0.07
      edge_threshold: 0.1
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.1
    DepthPlanar_BadPix0.07:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: 0.07
      planar_threshold: 0.1
    Textureless_MAE:
      _target_: metrics.spatial.TexturelessMAE
    Textureless_BadPix0.07:
      _target_: metrics.spatial.TexturelessBadPix
      threshold: 0.07
````

</details>

<details>
<summary><code>configs/evaluation/hci_real2s.yaml</code></summary>

````yaml
# Minimal eval config: HCI + real2_S only.
# Used for cost_downfactor=1 ablation experiments.

_definitions:
  normal_metrics: &normal_metrics
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Med:
      _target_: metrics.angular.MedianAngularError
      mode: histogram
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05

  photo_metrics: &photo_metrics
    FPhoto:
      _target_: metrics.photometric.PhotometricConsistency
    RPhoto:
      _target_: metrics.photometric.ReversePhotometricConsistency

  textureless_metrics: &textureless_metrics
    Textureless_MAE:
      _target_: metrics.spatial.TexturelessMAE
    Textureless_MSE:
      _target_: metrics.spatial.TexturelessMSE
    Textureless_BadPix:
      _target_: metrics.spatial.TexturelessBadPix
      threshold: [0.07, 0.2]

  real_metrics: &real_metrics
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.001
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.001
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.07, 0.2]
      planar_threshold: 0.001
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.07, 0.2]
      erosion_pixels: 5

defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real2_S: real

save_path: "evaluation"
save_visualization: true
save_compressed: true

hci:
  metrics:
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.01, 0.03, 0.07]
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.02
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.01, 0.03, 0.07]
      planar_threshold: 0.02

real2_S:
  rootpath: ${paths.real2_S}
  metrics: *real_metrics
````

</details>

<details>
<summary><code>configs/evaluation/hci_sr_proxy.yaml</code></summary>

````yaml
defaults:
  - /val_dataset@hci: hci

save_path: "eval_hci_sr_proxy"
save_visualization: false
save_debug_masks: false
scale_disp_with_resolution: true

hci:
  sr_scale: 4
  name: "hci"
  scale_disp_with_resolution: true
  metrics:
    MAE:
      _target_: metrics.spatial.BaseDepthMetric
      metric_type: mae
    BadPix0.1:
      _target_: metrics.spatial.BadPix
      threshold: 0.1
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    Edge_BadPix0.1:
      _target_: metrics.spatial.EdgeBadPix
      threshold: 0.1
      edge_threshold: 0.1
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
    Normal_Median:
      _target_: metrics.angular.MedianAngularError
      mode: histogram
````

</details>

<details>
<summary><code>configs/evaluation/hci_sr_replay.yaml</code></summary>

````yaml
defaults:
  - /val_dataset@hci: hci

save_path: "eval_hci_sr_replay"
save_visualization: false
save_debug_masks: false
scale_disp_with_resolution: true

replay_scale: 4
replay_image_downsample_method: "area"
replay_disparity_downsample_method: "nearest"

hci:
  sr_scale: 4
  name: "hci"
  scale_disp_with_resolution: true
  metrics:
    MAE:
      _target_: metrics.spatial.BaseDepthMetric
      metric_type: mae
    BadPix0.1:
      _target_: metrics.spatial.BadPix
      threshold: 0.1
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    Edge_BadPix0.1:
      _target_: metrics.spatial.EdgeBadPix
      threshold: 0.1
      edge_threshold: 0.1
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
    Normal_Median:
      _target_: metrics.angular.MedianAngularError
      mode: histogram
````

</details>

<details>
<summary><code>configs/evaluation/real81_pointboard_nomesh.yaml</code></summary>

````yaml
# No-mesh evaluation for 81-view real data plus pointboard.
_definitions:
  photo_metrics: &photo_metrics
    FPhoto:
      _target_: metrics.photometric.PhotometricConsistency
    RPhoto:
      _target_: metrics.photometric.ReversePhotometricConsistency

  normal_metrics: &normal_metrics
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Med:
      _target_: metrics.angular.MedianAngularError
      mode: histogram
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Acc:
      _target_: metrics.angular.AngularThresholdAccuracy
      thresholds: [11.25, 22.5, 30.0]
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05

  textureless_metrics: &textureless_metrics
    Textureless_MAE:
      _target_: metrics.spatial.TexturelessMAE
    Textureless_MSE:
      _target_: metrics.spatial.TexturelessMSE
    Textureless_BadPix:
      _target_: metrics.spatial.TexturelessBadPix
      threshold: [0.07, 0.2]

  real_metrics: &real_metrics
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.001
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.001
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.07, 0.2]
      planar_threshold: 0.001
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.07, 0.2]
      erosion_pixels: 5

defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real_S: real_dense9x9
  - /val_dataset@real_M: real_dense9x9
  - /val_dataset@real_SC1: real_dense9x9
  - /val_dataset@real_MC1: real_dense9x9
  - /val_dataset@real2_S: real_dense9x9
  - /val_dataset@real2_M: real_dense9x9
  - /val_dataset@real2_SC1: real_dense9x9
  - /val_dataset@real2_MC1: real_dense9x9
  - /val_dataset@real2_SB: real_dense9x9
  - /val_dataset@real2_MB: real_dense9x9
  - /val_dataset@real2_SBC1: real_dense9x9
  - /val_dataset@real2_MBC1: real_dense9x9
  - /val_dataset@pointboard: real_dense9x9

save_path: "eval_real81_pointboard_nomesh"
save_visualization: true
save_compressed: true
save_debug_masks: false

hci:
  metrics:
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.01, 0.03, 0.07]
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    Edge_MSE:
      _target_: metrics.spatial.EdgeMSE
      edge_threshold: 0.1
    Edge_BadPix:
      _target_: metrics.spatial.EdgeBadPix
      threshold: [0.01, 0.03, 0.07]
      edge_threshold: 0.1
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.02
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.02
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.01, 0.03, 0.07]
      planar_threshold: 0.02

real_S:
  rootpath: ${paths.real81_20251031_S}
  source_viewspos: &dense9x9_viewspos
    [[-4, -4], [-4, -3], [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2], [-4, 3], [-4, 4],
     [-3, -4], [-3, -3], [-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-3, 3], [-3, 4],
     [-2, -4], [-2, -3], [-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-2, 3], [-2, 4],
     [-1, -4], [-1, -3], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [-1, 3], [-1, 4],
     [0, -4], [0, -3], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4],
     [1, -4], [1, -3], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4],
     [2, -4], [2, -3], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4],
     [3, -4], [3, -3], [3, -2], [3, -1], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4],
     [4, -4], [4, -3], [4, -2], [4, -1], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real_M:
  rootpath: ${paths.real81_20251031_M}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: *real_metrics

real_SC1:
  rootpath: ${paths.real81_20251031_SC1}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real_MC1:
  rootpath: ${paths.real81_20251031_MC1}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_S:
  rootpath: ${paths.real81_20251222_S}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_M:
  rootpath: ${paths.real81_20251222_M}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_SC1:
  rootpath: ${paths.real81_20251222_SC1}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_MC1:
  rootpath: ${paths.real81_20251222_MC1}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_SB:
  rootpath: ${paths.real81_20251222_SB}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_MB:
  rootpath: ${paths.real81_20251222_MB}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_SBC1:
  rootpath: ${paths.real81_20251222_SBC1}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

real2_MBC1:
  rootpath: ${paths.real81_20251222_MBC1}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}

pointboard:
  rootpath: ${paths.real81_20251222_pointboard}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  metrics: ${evaluation.real_M.metrics}
````

</details>

<details>
<summary><code>configs/evaluation/real_nomesh.yaml</code></summary>

````yaml
# Real/HCI evaluation without mesh metrics (much faster).
_definitions:
  photo_metrics: &photo_metrics
    FPhoto:
      _target_: metrics.photometric.PhotometricConsistency
    RPhoto:
      _target_: metrics.photometric.ReversePhotometricConsistency

  normal_metrics: &normal_metrics
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Med:
      _target_: metrics.angular.MedianAngularError
      mode: histogram
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Acc:
      _target_: metrics.angular.AngularThresholdAccuracy
      thresholds: [11.25, 22.5, 30.0]
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05

  textureless_metrics: &textureless_metrics
    Textureless_MAE:
      _target_: metrics.spatial.TexturelessMAE
    Textureless_MSE:
      _target_: metrics.spatial.TexturelessMSE
    Textureless_BadPix:
      _target_: metrics.spatial.TexturelessBadPix
      threshold: [0.07, 0.2]

defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real_S: real
  - /val_dataset@real_M: real
  - /val_dataset@real_SC1: real
  - /val_dataset@real_MC1: real
  - /val_dataset@real2_S: real
  - /val_dataset@real2_M: real
  - /val_dataset@real2_SC1: real
  - /val_dataset@real2_MC1: real
  - /val_dataset@real2_SB: real
  - /val_dataset@real2_MB: real
  - /val_dataset@real2_SBC1: real
  - /val_dataset@real2_MBC1: real

save_path: "eval_nomesh"
save_visualization: true
save_compressed: true
save_debug_masks: false

hci:
  metrics:
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.01, 0.03, 0.07]
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    Edge_MSE:
      _target_: metrics.spatial.EdgeMSE
      edge_threshold: 0.1
    Edge_BadPix:
      _target_: metrics.spatial.EdgeBadPix
      threshold: [0.01, 0.03, 0.07]
      edge_threshold: 0.1
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.02
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.02
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.01, 0.03, 0.07]
      planar_threshold: 0.02

real_S:
  rootpath: ${paths.real_20251031_S}
  metrics:
    <<: *normal_metrics
    <<: *photo_metrics
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.001
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.001
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.07, 0.2]
      planar_threshold: 0.001
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.07, 0.2]
      erosion_pixels: 5

real_M:
  rootpath: ${paths.real_20251031_M}
  metrics:
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.001
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.001
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.07, 0.2]
      planar_threshold: 0.001
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.07, 0.2]
      erosion_pixels: 5

real_SC1:
  rootpath: ${paths.real_20251031_SC1}
  metrics: ${evaluation.real_M.metrics}

real_MC1:
  rootpath: ${paths.real_20251031_MC1}
  metrics: ${evaluation.real_M.metrics}

real2_S:
  rootpath: ${paths.real2_S}
  metrics: ${evaluation.real_M.metrics}

real2_M:
  rootpath: ${paths.real2_M}
  metrics: ${evaluation.real_M.metrics}

real2_SC1:
  rootpath: ${paths.real2_SC1}
  metrics: ${evaluation.real_M.metrics}

real2_MC1:
  rootpath: ${paths.real2_MC1}
  metrics: ${evaluation.real_M.metrics}

real2_SB:
  rootpath: ${paths.real2_SB}
  metrics: ${evaluation.real_M.metrics}

real2_MB:
  rootpath: ${paths.real2_MB}
  metrics: ${evaluation.real_M.metrics}

real2_SBC1:
  rootpath: ${paths.real2_SBC1}
  metrics: ${evaluation.real_M.metrics}

real2_MBC1:
  rootpath: ${paths.real2_MBC1}
  metrics: ${evaluation.real_M.metrics}
````

</details>

<details>
<summary><code>configs/evaluation/sr.yaml</code></summary>

````yaml
# SR-aware evaluation protocol.
# HCI has LR and HR disparity GT, so both backbone and SR outputs are measured.
# Real datasets keep backbone metrics and export SR predictions qualitatively.

_definitions:
  hci_metrics: &hci_metrics
    MAE:
      _target_: metrics.spatial.BaseDepthMetric
      metric_type: mae
    BadPix0.1:
      _target_: metrics.spatial.BadPix
      threshold: 0.1
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Edge_MAE:
      _target_: metrics.spatial.EdgeMAE
      edge_threshold: 0.1
    Edge_BadPix0.1:
      _target_: metrics.spatial.EdgeBadPix
      threshold: 0.1
      edge_threshold: 0.1
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
    Normal_Median:
      _target_: metrics.angular.MedianAngularError
      mode: histogram

  photo_metrics: &photo_metrics
    FPhoto:
      _target_: metrics.photometric.PhotometricConsistency
    RPhoto:
      _target_: metrics.photometric.ReversePhotometricConsistency

  normal_metrics: &normal_metrics
    Normal_MAE:
      _target_: metrics.angular.MeanAngularError
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Med:
      _target_: metrics.angular.MedianAngularError
      mode: histogram
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05
    Normal_Acc:
      _target_: metrics.angular.AngularThresholdAccuracy
      thresholds: [11.25, 22.5, 30.0]
      erosion_pixels: 5
      filter_depth_edges: true
      depth_edge_percentile: 0.05

  textureless_metrics: &textureless_metrics
    Textureless_MAE:
      _target_: metrics.spatial.TexturelessMAE
    Textureless_MSE:
      _target_: metrics.spatial.TexturelessMSE
    Textureless_BadPix:
      _target_: metrics.spatial.TexturelessBadPix
      threshold: [0.07, 0.2]

  real_metrics: &real_metrics
    <<: *normal_metrics
    <<: *photo_metrics
    <<: *textureless_metrics
    DepthPlanar_MAE:
      _target_: metrics.spatial.DepthPlanarMAE
      planar_threshold: 0.001
    DepthPlanar_MSE:
      _target_: metrics.spatial.DepthPlanarMSE
      planar_threshold: 0.001
    DepthPlanar_BadPix:
      _target_: metrics.spatial.DepthPlanarBadPix
      threshold: [0.07, 0.2]
      planar_threshold: 0.001
    Eroded_MAE:
      _target_: metrics.spatial.ErodedMAE
      erosion_pixels: 5
    Eroded_MSE:
      _target_: metrics.spatial.ErodedMSE
      erosion_pixels: 5
    Eroded_BadPix:
      _target_: metrics.spatial.ErodedBadPix
      threshold: [0.07, 0.2]
      erosion_pixels: 5

defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real2_S: real

save_path: "eval_last"
save_visualization: true
save_debug_masks: false

sr_eval:
  scale_disp_with_resolution: true
  outputs:
    - name: disp
      target: disp
      mask: masks
      metrics: ${evaluation.hci.metrics}
      visualize: true
    - name: sr_nearest
      target: source_disp
      mask: source_masks
      metrics: ${evaluation.hci.metrics}
      visualize: false
    - name: sr_bilinear
      target: source_disp
      mask: source_masks
      metrics: ${evaluation.hci.metrics}
      visualize: true
    - name: sr_bicubic
      target: source_disp
      mask: source_masks
      metrics: ${evaluation.hci.metrics}
      visualize: false
    - name: sr_disp
      target: source_disp
      mask: source_masks
      metrics: ${evaluation.hci.metrics}
      visualize: true

hci:
  sr_scale: 4
  name: "hci"
  scale_disp_with_resolution: true
  metrics: *hci_metrics

real2_S:
  rootpath: ${paths.real2_S}
  name: "real2_S"
  metrics: *real_metrics
  sr_eval:
    scale_disp_with_resolution: true
    outputs:
      - name: disp
        target: disp
        mask: masks
        metrics: ${evaluation.real2_S.metrics}
        visualize: true
      - name: sr_disp
        visualize: true
````

</details>

<details>
<summary><code>configs/experiments/baseline_esmnet_dense9x9.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: esmnet_dense9x9
  - override /train_dataset: monomix
  - override /val_dataset: hci
  - override /loss: esmnet_official
  - override /metric: depth_normal_basic
  - override /evaluation: hci_basic

name: "Baseline_ESMNet_Dense9x9"
seed: 42

viewspos: [[-4, -4], [-4, -3], [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2], [-4, 3], [-4, 4], [-3, -4], [-3, -3], [-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-3, 3], [-3, 4], [-2, -4], [-2, -3], [-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-2, 3], [-2, 4], [-1, -4], [-1, -3], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [-1, 3], [-1, 4], [0, -4], [0, -3], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [1, -4], [1, -3], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [2, -4], [2, -3], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4], [3, -4], [3, -3], [3, -2], [3, -1], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4], [4, -4], [4, -3], [4, -2], [4, -1], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
viewsnum: 81
cropsize: [64, 64]
mindisp: -4
maxdisp: 4
minz: 500.0
maxz: 3000.0

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 1e-3
  weight_decay: 0
  warmup_ratio: 0.1

checkpoint:
  monitor: "depth_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "esmnet-{step:02d}-{depth_MAE:.4f}"

train_dataset:
  mode: "manual"
  image_mode: "L"
  randomrotaug: false
  mono_datasets:
    hypersim:
      weight: 1.0
    irs:
      weight: 1.0
    blendedmvs:
      weight: 0.0
    fsd:
      weight: 0.0

val_dataset:
  image_mode: "L"

logdir: "${paths.project_logs}"
````

</details>

<details>
<summary><code>configs/experiments/baseline_oacc_dense9x9.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: oaccnet_dense9x9
  - override /train_dataset: monomix
  - override /val_dataset: hci
  - override /loss: disp_l1
  - override /metric: depth_normal_basic
  - override /evaluation: hci_basic

name: "Baseline_OACC_Dense9x9"
seed: 42

viewspos: [[-4, -4], [-4, -3], [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2], [-4, 3], [-4, 4], [-3, -4], [-3, -3], [-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-3, 3], [-3, 4], [-2, -4], [-2, -3], [-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-2, 3], [-2, 4], [-1, -4], [-1, -3], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [-1, 3], [-1, 4], [0, -4], [0, -3], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [1, -4], [1, -3], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [2, -4], [2, -3], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4], [3, -4], [3, -3], [3, -2], [3, -1], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4], [4, -4], [4, -3], [4, -2], [4, -1], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
viewsnum: 81
cropsize: [64, 64]
mindisp: -4
maxdisp: 4
minz: 500.0
maxz: 3000.0

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 1e-3
  weight_decay: 0
  warmup_ratio: 0.1

checkpoint:
  monitor: "depth_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "oacc-{step:02d}-{depth_MAE:.4f}"

train_dataset:
  mode: "manual"
  image_mode: "L"
  randomrotaug: false
  mono_datasets:
    hypersim:
      weight: 1.0
    irs:
      weight: 1.0
    blendedmvs:
      weight: 0.0
    fsd:
      weight: 0.0

val_dataset:
  image_mode: "L"

logdir: "${paths.project_logs}"
````

</details>

<details>
<summary><code>configs/experiments/baseline_planedistgdisp_dense5x5.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: planedistgdisp_dense5x5
  - override /train_dataset: monomix
  - override /val_dataset: hci
  - override /loss: disp_l1
  - override /metric: depth_normal_basic
  - override /evaluation: hci_basic

name: "Baseline_PlaneDistgDisp_Dense5x5"
seed: 42

viewspos: [[-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2]]
viewsnum: 25
cropsize: [64, 64]
mindisp: -4
maxdisp: 4
minz: 500.0
maxz: 3000.0

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 1e-3
  weight_decay: 0
  warmup_ratio: 0.1

checkpoint:
  monitor: "depth_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "planedistgdisp5x5-{step:02d}-{depth_MAE:.4f}"

train_dataset:
  mode: "manual"
  image_mode: "L"
  randomrotaug: false
  mono_datasets:
    hypersim:
      weight: 1.0
    irs:
      weight: 1.0
    blendedmvs:
      weight: 0.0
    fsd:
      weight: 0.0

val_dataset:
  image_mode: "L"

logdir: "${paths.project_logs}"
````

</details>

<details>
<summary><code>configs/experiments/baseline_planedistgdisp_dense9x9.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: planedistgdisp_dense9x9
  - override /train_dataset: monomix
  - override /val_dataset: hci
  - override /loss: disp_l1
  - override /metric: depth_normal_basic
  - override /evaluation: hci_basic

name: "Baseline_PlaneDistgDisp_Dense9x9"
seed: 42

viewspos: [[-4, -4], [-4, -3], [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2], [-4, 3], [-4, 4], [-3, -4], [-3, -3], [-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-3, 3], [-3, 4], [-2, -4], [-2, -3], [-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-2, 3], [-2, 4], [-1, -4], [-1, -3], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [-1, 3], [-1, 4], [0, -4], [0, -3], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [1, -4], [1, -3], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [2, -4], [2, -3], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4], [3, -4], [3, -3], [3, -2], [3, -1], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4], [4, -4], [4, -3], [4, -2], [4, -1], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
viewsnum: 81
cropsize: [64, 64]
mindisp: -4
maxdisp: 4
minz: 500.0
maxz: 3000.0

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 1e-3
  weight_decay: 0
  warmup_ratio: 0.1

checkpoint:
  monitor: "depth_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "planedistgdisp-{step:02d}-{depth_MAE:.4f}"

train_dataset:
  mode: "manual"
  image_mode: "L"
  randomrotaug: false
  mono_datasets:
    hypersim:
      weight: 1.0
    irs:
      weight: 1.0
    blendedmvs:
      weight: 0.0
    fsd:
      weight: 0.0

val_dataset:
  image_mode: "L"

logdir: "${paths.project_logs}"
````

</details>

<details>
<summary><code>configs/experiments/dispnetv5_rgb_tartan_mix.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: dispnetv5_ms
  - override /train_dataset: mono_lf_mix
  - override /val_dataset: hci_real2s
  - override /loss: l1_ssi_grad
  - override /metric: depth_normal_basic
  - override /evaluation: hci_real2s

name: "V5VisData"
seed: 42
monitor_datasets: [real2_S]
val_img_datasets: ["hci", "real2_S"]

gpuaug:
  add_cocblur: true
  randomnoise: true
  random_photometric_aug: true
  randomgray: true
  randomgray_ratio: 0.6

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 96000
  val_check_interval: 1200
  num_sanity_val_steps: 1
  devices: [0,1,2,3,4,5,6,7]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

checkpoint:
  monitor: "depth_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "v5vis-{step:04d}-{depth_MAE:.4f}"

model:
  in_dim: 3
  vit_ckpt: "${paths.project_checkpoints_da}"
  disp_upfactor: 2
  cost_downfactor: 4
  out_dim: 16
  gru_iters: 8
  backward_mode: "triton"
  use_visibility: true

logdir: "${paths.project_logs}"
train_dataset:
  image_mode: "RGB"
cropsize: [512, 512]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/fullres_gru_ablation.yaml</code></summary>

````yaml
# @package _global_
# Ablation: cost_downfactor=1 (full-resolution GRU) on Hypersim + IRS.
# Purpose: verify whether normal ringing artifacts come from low-res GRU
# plus convex upsampling, using the mature V4 multiscale encoder setting.

defaults:
  - override /model: dispnetv4_ms
  - override /train_dataset: monomix
  - override /val_dataset: real
  - override /loss: gru_only
  - override /evaluation: hci_real2s
  - override /metric: depth_normal_basic

name: "FullResGRU"
seed: 42
monitor_datasets: [real2_S]

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

checkpoint:
  monitor: "depth_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "dispnet-{step:02d}-{depth_MAE:.4f}"

train_dataset:
  mode: "manual"
  mono_datasets:
    hypersim:
      weight: 1.0
      median_thresholds: [2.5, 10]
      median_multipliers: [16, 10, 5]
    irs:
      weight: 1.0
    blendedmvs:
      weight: 0.0
    fsd:
      weight: 0.0

val_dataset:
  rootpath: ${paths.real2_S}
  name: real2_S

model:
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_downfactor: 1
  gru_iters: 8
  out_dim: 8
  backward_mode: "triton"

logdir: "${paths.project_logs}"
cropsize: [512, 512]
mindisp: -9
maxdisp: 20
minz: 1000.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/hci_stable_repro.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: dispnetv3
  - override /train_dataset: hci
  - override /val_dataset: real_combined
  - override /loss: gru
  - override /metric: depth_normal_basic

name: "THci_stable_repro"
cropsize: [128,128]
training:
  batchsize: 16
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 8000
  val_check_interval: 400
  num_sanity_val_steps: 0
  devices: [0]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

model:
  vit_ckpt: "${paths.project_checkpoints_da}" # 使用 path 变量，不要写死绝对路径！
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 16

mindisp: -9
maxdisp: 20
minz: 600.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/hyper_residual.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: dispnetv3
  - override /train_dataset: monomix
  - override /val_dataset: real_combined
  - override /loss: gru
  - override /metric: depth_normal_basic

name: "Hyper_RESIDUAL"
seed: 42

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  num_sanity_val_steps: 1
  devices: [0,1,2,3,4,5,6,7]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

model:
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 8

train_dataset:
  pad: "random"
  randomdispoffset: true
  random_disp_jitter: true

  random_residual_aug: true
  random_residual_aug_ratio: 1.0
  residual_output_gamma: 2.2

  tonemap_aug:
    highlight:
      enabled: true
      apply_prob_after_detect: 1.0
    planar:
      enabled: true
      modes: [specular, transparent]
      mode_probs: [0.5, 0.5]
      apply_prob_after_detect: 1.0
      push:
        tilted_plane_prob: 0.5
      transparency:
        alpha_range: [0.05, 0.25]

  mono_datasets:
    hypersim:
      weight: 1.0
    irs:
      weight: 1.0
    blendedmvs:
      weight: 0.0
    fsd:
      weight: 0.0

gpuaug:
  add_cocblur: true
  randomblur: false
  randomblur_ratio: 0.3

logdir: "${paths.project_logs}"
cropsize: [768, 768]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/mono_real_sr_aux.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - override /model: dispnetv5_ms
  - override /train_dataset: mono
  - override /val_dataset: real_combined
  - override /loss: gru_sr_aux
  - override /metric: depth_normal_basic

name: "MonoReal_SRAux"
seed: 42

lightning_module:
  _target_: model_interface_sr.SRModelInterface

training:
  batchsize: 1
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  num_sanity_val_steps: 1
  devices: [7]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

model:
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 16
  gru_iters: 16
  output_per_view_corr: true

sr:
  _target_: model.depth_sr.PerViewCorrSRNet
  scale: 4
  enc_dim: 16
  num_views: 8
  num_groups: 8
  hidden_dim: 128
  scale_disp_with_resolution: true
  freeze_backbone: false
  train_mode: hr_supervised
  run_in_eval: false
  target_field: source_disp
  target_mask_field: source_masks

train_dataset:
  pad: "random"
  randomdispoffset: true
  random_disp_jitter: true
  downsample_after_render: true
  render_downscale: 4
  sensor_downsample_method: nearest
  return_source: true
  scale_disp_with_resolution: true

  random_residual_aug: true
  random_residual_aug_ratio: 1.0
  residual_output_gamma: 2.2

  tonemap_aug:
    highlight:
      enabled: true
      apply_prob_after_detect: 1.0
    planar:
      enabled: true
      modes: [specular, transparent]
      mode_probs: [0.5, 0.5]
      apply_prob_after_detect: 1.0
      push:
        tilted_plane_prob: 0.5
      transparency:
        alpha_range: [0.05, 0.25]

gpuaug:
  randomblur: false
  randomblur_ratio: 0.3
  add_cocblur: true

monitor_datasets:
  - real_S
  - real_M
  - real_SC1
  - real_MC1
  - real2_S
  - real2_M
  - real2_SC1
  - real2_MC1
  - real2_SB
  - real2_MB
  - real2_SBC1
  - real2_MBC1

checkpoint:
  monitor: "depth_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "dispnet-{step:02d}-{depth_MAE:.4f}"

logdir: "${paths.project_logs}"
cropsize: [768, 1024]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/multiresolution.yaml</code></summary>

````yaml
# @package _global_
defaults:
  - override /model: dispnetv2
  - override /train_dataset: monomix
  - override /val_dataset: real_combined
  - override /loss: disp_l1
  - override /metric: depth_normal_basic

# 基础配置
# 注意：cropsize, training.batchsize, training.max_steps, optimizer.lr 等
# 会在 pipeline 的 overrides 中被覆盖，所以这里不需要定义
name: "MultiRes"
logdir: "${paths.project_logs}"
mindisp: -9
maxdisp: 10
minz: 1000.0
maxz: 3000.0

# 这些训练参数不会被 pipeline 覆盖，可以在这里设置
training:
  accumulate_grad_batches: 1
  num_workers: 4
  num_sanity_val_steps: 0
  devices: [0,1,2,3,4,5,6,7]

# 这些优化器参数不会被 pipeline 覆盖，可以在这里设置
optimizer:
  weight_decay: 1e-4
  scheduler: "poly"
  warmup_ratio: 0.1

# 多阶段训练管道配置
pipeline:
  # 阶段 1: Warmup - 低分辨率、大批量、简单损失、高学习率
  - name: "512Hyper+IRS+BlendedMVS"  # 日志目录名称：logs/MultiRes/version_N/512Hyper+IRS+BlendedMVS/
    resume_from_last: false  # 第一个阶段从头开始
    overrides:
      cropsize: [512, 512]  # 低分辨率
      training.batchsize: 4  # 大批量
      training.max_steps: 8000  # 阶段1的训练步数
      optimizer.scratch_lr: 5e-4  # 高学习率
      # 简单损失：L1 + SSI MAGE
      loss:
        disp:
          l1:
            _target_: losses.loss.MultiScaleNormLoss
            scale: 1
            p_norm: 1
            weight: 1.0
          ssi_mage:
            _target_: losses.loss.MultiScaleDerivativeLoss
            scale: 4
            p_norm: 1
            order: 1
            ssi: true
            weight: 2.0

  # 阶段 2: Finetune - 高分辨率、小批量、复杂损失、低学习率
  - name: "540Hyper+IRS"  # 日志目录名称：logs/MultiRes/version_N/540Hyper+IRS/
    resume_from_last: true  # 从阶段1的最佳检查点加载权重
    overrides:
      cropsize: [540, 960]  # 高分辨率
      training.batchsize: 2  # 小批量
      training.max_steps: 8000  # 阶段2的训练步数
      optimizer.scratch_lr: 1e-4  # 低学习率
      train_dataset.mono_datasets.blendedmvs.weight: 0.0
      loss:
        disp:
          l1:
            _target_: losses.loss.MultiScaleNormLoss
            scale: 1
            p_norm: 1
            weight: 1.0
          ssi_mage:
            _target_: losses.loss.MultiScaleDerivativeLoss
            scale: 4
            p_norm: 1
            order: 1
            ssi: true
            weight: 2.0

  - name: "768Hyper"  # 日志目录名称：logs/MultiRes/version_N/768Hyper/
    resume_from_last: true  # 从阶段1的最佳检查点加载权重
    overrides:
      cropsize: [768, 1024]  # 高分辨率
      training.batchsize: 1  # 小批量
      training.max_steps: 8000  # 阶段2的训练步数
      optimizer.scratch_lr: 1e-4  # 低学习率
      train_dataset.mono_datasets.blendedmvs.weight: 0.0
      train_dataset.mono_datasets.irs.weight: 0.0
      loss:
        disp:
          l1:
            _target_: losses.loss.MultiScaleNormLoss
            scale: 1
            p_norm: 1
            weight: 1.0
          ssi_mage:
            _target_: losses.loss.MultiScaleDerivativeLoss
            scale: 4
            p_norm: 1
            order: 1
            ssi: true
            weight: 2.0
````

</details>

<details>
<summary><code>configs/experiments/real_finetune_domain.yaml</code></summary>

````yaml
# @package _global_
# Domain-aware real-data finetune recipe. Pass the initialization checkpoint
# and model-family overrides from the launch command.

defaults:
  - override /model: dispnetv4
  - override /train_dataset: real_domain_mix
  - override /val_dataset: real_combined
  - override /loss: gru_domain
  - override /metric: depth_normal_basic

name: "RealFinetuneDomain"
seed: 42
ckpt_path: null

training:
  batchsize: 2
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 3000
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 5e-5
  finetuned_lr: 5e-5
  same_lr: true
  weight_decay: 1e-4
  warmup_ratio: 0.05

model:
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 16
  corr_radius: 2
  gru_hidden_dim: 32
  enc_type: "multiscale"
  enc_norm: "in"
  enc_nparams: null

train_dataset:
  randomrotaug: false

logdir: "${paths.project_logs}"
cropsize: [512, 512]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/sr_hci.yaml</code></summary>

````yaml
# @package _global_
# Temporary HCI highres SR probe with LR patch training.

defaults:
  - override /model: dispnetv5_ms
  - override /train_dataset: hci_sr_direct
  - override /val_dataset: hci
  - override /loss: sr_wn
  - override /metric: disp_and_sr
  - override /evaluation: null

name: "SRMono"
seed: 42

lightning_module:
  _target_: model_interface_sr.SRModelInterface

ckpt_path: null

training:
  batchsize: 4
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 4000
  val_check_interval: 400
  num_sanity_val_steps: 1
  devices: [0, 1, 2, 3]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

model:
  in_dim: 3
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 16
  gru_iters: 16
  output_per_view_corr: true

sr:
  _target_: model.depth_sr.PerViewCorrSRNet
  scale: 4
  enc_dim: 16
  num_views: 8
  num_groups: 8
  hidden_dim: 128
  scale_disp_with_resolution: true
  freeze_backbone: false
  train_mode: hr_supervised
  run_in_eval: true
  target_field: source_disp
  target_mask_field: source_masks

train_dataset:
  image_mode: "RGB"
  randomcrop: true
  randomrotaug: false
  randomresize_aug: false
  sr_scale: 4
  scale_disp_with_resolution: true
  train_sr_from_highres_gt: true

loss:
  disp:
    l1:
      weight: 0.0
    weighted_normal:
      weight: 0.0
  disp_preds:
    seql1:
      weight: 0.0

val_dataset:
  image_mode: "RGB"
  sr_scale: 4
  name: "hci"
  scale_disp_with_resolution: true

monitor_datasets:
  - hci

checkpoint:
  monitor: "sr_disp_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "srhci-{step:04d}-{sr_disp_MAE:.4f}"

logdir: "${paths.project_logs}"
cropsize: [128, 128]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/sr_hci_v5_per_view_corr_direct2048.yaml</code></summary>

````yaml
# @package _global_
# Direct HCI-domain SR diagnosis:
# train on HCI 512 input with 2048 highres disparity supervision.

defaults:
  - override /model: dispnetv5_ms
  - override /train_dataset: hci_sr_direct
  - override /val_dataset: hci
  - override /loss: sr_wn
  - override /metric: disp_and_sr
  - override /evaluation: null

name: "SR_HCI_V5_PerViewCorr_Direct2048"
seed: 42

lightning_module:
  _target_: model_interface_sr.SRModelInterface

ckpt_path: null

training:
  batchsize: 1
  accumulate_grad_batches: 1
  num_workers: 2
  max_steps: 6000
  val_check_interval: 200
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.05

model:
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 16
  gru_iters: 16
  output_per_view_corr: true

sr:
  _target_: model.depth_sr.PerViewCorrSRNet
  scale: 4
  enc_dim: 16
  num_views: 8
  num_groups: 8
  hidden_dim: 128
  scale_disp_with_resolution: true
  freeze_backbone: true
  train_mode: hr_supervised
  run_in_eval: true
  target_field: source_disp
  target_mask_field: source_masks

val_dataset:
  sr_scale: 4
  name: "hci"
  scale_disp_with_resolution: true

monitor_datasets:
  - hci

checkpoint:
  monitor: "sr_disp_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "sr-{step:02d}-{sr_disp_MAE:.4f}"

logdir: "${paths.project_logs}"
cropsize: [512, 512]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/sr_hypersim_v5_per_view_corr_hci.yaml</code></summary>

````yaml
# @package _global_
# Hypersim SR training with a frozen DispNetV5 backbone and HCI SR validation.
# Requires a DispNetV5-compatible checkpoint via ckpt_path.

defaults:
  - override /model: dispnetv5_ms
  - override /train_dataset: mono
  - override /val_dataset: hci
  - override /loss: sr_wn
  - override /metric: disp_and_sr
  - override /evaluation: null

name: "SR_Hypersim_V5_PerViewCorr_HCI"
seed: 42

lightning_module:
  _target_: model_interface_sr.SRModelInterface

ckpt_path: null

training:
  batchsize: 1
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 24000
  val_check_interval: 1200
  num_sanity_val_steps: 1
  devices: [0]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

model:
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 16
  gru_iters: 16
  output_per_view_corr: true

sr:
  _target_: model.depth_sr.PerViewCorrSRNet
  scale: 4
  enc_dim: 16
  num_views: 8
  num_groups: 8
  hidden_dim: 128
  scale_disp_with_resolution: true
  freeze_backbone: true
  train_mode: hr_supervised
  run_in_eval: true
  target_field: source_disp
  target_mask_field: source_masks

train_dataset:
  pad: "random"
  randomdispoffset: true
  random_disp_jitter: true
  downsample_after_render: true
  render_downscale: 4
  sensor_downsample_method: nearest
  return_source: true
  scale_disp_with_resolution: true

  random_residual_aug: true
  random_residual_aug_ratio: 1.0
  residual_output_gamma: 2.2

  tonemap_aug:
    highlight:
      enabled: true
      apply_prob_after_detect: 1.0
    planar:
      enabled: true
      modes: [specular, transparent]
      mode_probs: [0.5, 0.5]
      apply_prob_after_detect: 1.0
      push:
        tilted_plane_prob: 0.5
      transparency:
        alpha_range: [0.05, 0.25]

gpuaug:
  randomblur: false
  randomblur_ratio: 0.3
  add_cocblur: true

val_dataset:
  sr_scale: 4
  name: "hci"
  scale_disp_with_resolution: true

monitor_datasets:
  - hci

checkpoint:
  monitor: "sr_disp_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "sr-{step:02d}-{sr_disp_MAE:.4f}"

logdir: "${paths.project_logs}"
cropsize: [768, 1024]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/sr_mono.yaml</code></summary>

````yaml
# @package _global_
# End-to-end MonoSynthetic SR training: HR render/GT, LR model input.

defaults:
  - override /model: dispnetv5_ms
  - override /train_dataset: mono_lf_mix
  - override /val_dataset: hci
  - override /loss: sr_wn
  - override /metric: disp_and_sr
  - override /evaluation: null

name: "SRMono"
seed: 42

lightning_module:
  _target_: model_interface_sr.SRModelInterface

ckpt_path: null

training:
  batchsize: 4
  accumulate_grad_batches: 1
  num_workers: 4
  max_steps: 12000
  val_check_interval: 1200
  num_sanity_val_steps: 1
  devices: [0, 1, 2, 3]

optimizer:
  scratch_lr: 5e-4
  weight_decay: 1e-4
  warmup_ratio: 0.1

model:
  in_dim: 3
  vit_ckpt: "${paths.project_checkpoints_da}"
  cost_interp_method: "naive_triton"
  disp_upfactor: 2
  out_dim: 16
  gru_iters: 16
  output_per_view_corr: true

sr:
  _target_: model.depth_sr.PerViewCorrSRNet
  scale: 4
  enc_dim: 16
  num_views: 8
  num_groups: 8
  hidden_dim: 128
  scale_disp_with_resolution: true
  freeze_backbone: false
  train_mode: hr_supervised
  run_in_eval: true
  target_field: source_disp
  target_mask_field: source_masks

train_dataset:
  image_mode: "RGB"
  mono_wrapper:
    pad: "random"
    randomdispoffset: true
    random_disp_jitter: true
    downsample_after_render: true
    render_downscale: 4
    sensor_downsample_method: nearest
    return_source: true
    scale_disp_with_resolution: true
  mono_datasets:
    hypersim:
      weight: 0.6050935947017041
      randomresize: false
      ensure_min_crop_size: false
    irs:
      weight: 0.0
    tartanair:
      weight: 0.0
    vkitti2:
      weight: 0.0
  datasets:
    hci:
      weight: 0.0
    inria:
      weight: 0.0
    urban:
      weight: 0.0
    real_photo:
      weight: 0.0

gpuaug:
  randomblur: false
  randomblur_ratio: 0.3
  add_cocblur: true

val_dataset:
  sr_scale: 4
  name: "hci"
  scale_disp_with_resolution: true

monitor_datasets:
  - hci

checkpoint:
  monitor: "sr_disp_MAE"
  mode: "min"
  save_top_k: 2
  save_last: false
  filename: "srmono-{step:04d}-{sr_disp_MAE:.4f}"

logdir: "${paths.project_logs}"
cropsize: [720, 1024]
mindisp: -9
maxdisp: 20
minz: 500.0
maxz: 3000.0
````

</details>

<details>
<summary><code>configs/experiments/view81_fullres.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - view81_real_l1

name: "V5View81FullRes"

# From-scratch resolution ablation against V5View81PB/version_8:
# same 9-view axial cross, same real-labeled L1/photo setting, but train crops at
# full real-data resolution. Low-res synthetic/LF sources are resized only enough
# to make this crop possible, preserving aspect ratio.
cropsize: [768, 1024]
ckpt_path: null

training:
  batchsize: 1
  accumulate_grad_batches: 2

checkpoint:
  filename: "v5full-{step:04d}-{depth_MAE:.4f}"

train_dataset:
  mono_datasets:
    hypersim:
      ensure_min_crop_size: false
    irs:
      ensure_min_crop_size: false
    tartanair:
      ensure_min_crop_size: false
      randomresize: false
    vkitti2:
      ensure_min_crop_size: false
      randomresize: false
    fsd:
      ensure_min_crop_size: false
      randomresize: false
  datasets:
    hci:
      ensure_min_crop_size: false
      randomrotaug: false
    inria:
      ensure_min_crop_size: false
      randomrotaug: false
    urban:
      ensure_min_crop_size: false
      randomrotaug: false
    real_S:
      randomrotaug: false
    real_M:
      randomrotaug: false
    real_SC1:
      randomrotaug: false
    real_MC1:
      randomrotaug: false
    real2_S:
      randomrotaug: false
    real2_M:
      randomrotaug: false
    real2_SC1:
      randomrotaug: false
    real2_MC1:
      randomrotaug: false
    real2_SB:
      randomrotaug: false
    real2_MB:
      randomrotaug: false
    real2_SBC1:
      randomrotaug: false
    real2_MBC1:
      randomrotaug: false
    pointboard:
      randomrotaug: false
````

</details>

<details>
<summary><code>configs/experiments/view81_fullres_ft.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - view81_real_l1

name: "V5View81FullResFT"
ckpt_path: "/home/disk1/LFdisp/exps/V5View81PB/version_8/checkpoints/last.ckpt"

# Small probe: full-resolution supervised real finetune only.
# The later from-scratch resolution ablation should add RGBD/mono resize support separately.
cropsize: [768, 1024]

training:
  batchsize: 1
  max_steps: 3000
  val_check_interval: 300
  num_workers: 4
  devices: [0,1,2,3,4,5,6,7]

optimizer:
  scratch_lr: 5e-5
  finetuned_lr: 5e-5
  same_lr: true
  warmup_ratio: 0.05

checkpoint:
  filename: "frft-{step:04d}-{depth_MAE:.4f}"

train_dataset:
  mono_datasets:
    hypersim:
      weight: 0.0
    irs:
      weight: 0.0
    tartanair:
      weight: 0.0
    vkitti2:
      weight: 0.0
    fsd:
      weight: 0.0
  datasets:
    hci:
      weight: 0.0
    inria:
      weight: 0.0
    urban:
      weight: 0.0
    real_M:
      weight: 0.0
    real_MC1:
      weight: 0.0
    real2_M:
      weight: 0.0
    real2_MC1:
      weight: 0.0
    real2_SB:
      weight: 0.0
    real2_MB:
      weight: 0.0
    real2_SBC1:
      weight: 0.0
    real2_MBC1:
      weight: 0.0
    real_S:
      weight: 0.007
      name: real_labeled
      randomrotaug: false
    real_SC1:
      weight: 0.011
      name: real_labeled
      randomrotaug: false
    real2_S:
      weight: 0.008
      name: real_labeled
      randomrotaug: false
    real2_SC1:
      weight: 0.008
      name: real_labeled
      randomrotaug: false
    pointboard:
      name: real_labeled
      randomrotaug: false
````

</details>

<details>
<summary><code>configs/experiments/view81_real_l1.yaml</code></summary>

````yaml
# @package _global_

defaults:
  - dispnetv5_rgb_tartan_mix
  - override /train_dataset: mono_lf_real81_pointboard_mix
  - override /val_dataset: hci_real81_pointboard
  - override /loss: l1_ssi_grad_real_labeled
  - override /evaluation: real81_pointboard_nomesh

name: "V5View81PB"
monitor_datasets: [real2_S]
val_img_datasets: ["hci", "real2_S", "pointboard"]

# Same view setting as V5View81PB/version_2: 9-view axial cross.
viewspos: [[-2, 0], [-1, 0], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]
viewsnum: 9

gpuaug:
  random_lf_blob: false

train_dataset:
  datasets:
    real_S:
      weight: 0.007
      name: real_labeled
    real_SC1:
      weight: 0.011
      name: real_labeled
    real2_S:
      weight: 0.008
      name: real_labeled
    real2_SC1:
      weight: 0.008
      name: real_labeled
    pointboard:
      name: real_labeled

loss:
  real_photo:
    disp:
      photo:
        weight: 5.0
  real_labeled:
    disp:
      photo:
        weight: 5.0
      l1:
        weight: 1.0
````

</details>

<details>
<summary><code>configs/gpuaug/default.yaml</code></summary>

````yaml
# Global GPU-side training augmentation.
# Dataset configs may reference these values when they need matching payloads
# (for example MonoSynthetic uses add_cocblur to render views_disp).

randomnoise: true
noise_fwc: 1000
noise_std: 0.01

random_photometric_aug: true
random_photometric_aug_ratio: 0.3
brightness: 0.4
contrast: 0.4
gamma: 0.2

randomblur: false
randomblur_ratio: 0.3
blur_sigma_min: 0.1
blur_sigma_max: 3.0

# Hidden-frequency object alias. Disabled by default; enable only for explicit
# ablations after checking debug_output/latent_alias_aug.
random_latent_alias_aug: false
latent_alias_ratio: 0.25
latent_alias_num_patches_min: 2
latent_alias_num_patches_max: 5
latent_alias_terms_min: 2
latent_alias_terms_max: 6
latent_alias_patch_size_min: 48
latent_alias_patch_size_max: 160
latent_alias_folded_freq_min: 0.0125
latent_alias_folded_freq_max: 0.25
latent_alias_strength_min: 0.01
latent_alias_strength_max: 0.05
latent_alias_texture_kernel: 9
latent_alias_texture_quantile: 0.70
latent_alias_disp_grad_scale: 0.25
latent_alias_surface_disp_tol: 0.18
latent_alias_target_margin: 4
latent_alias_rms_clip: 2.5
latent_alias_envelope_smooth_kernel: 31
latent_alias_envelope_activity_floor: 0.35
latent_alias_valid_ratio_min: 0.95
latent_alias_brightness_floor: 0.05

random_lf_blob: false
lf_blob_ratio: 0.25
lf_blob_num_min: 10
lf_blob_num_max: 15
lf_blob_gaussian_prob: 0.7
lf_blob_local_disp_prob: 0.5
lf_blob_block_prob: 0.5
lf_blob_disk_prob: 0.3
lf_blob_cross_prob: 0.2
lf_blob_gaussian_radius_min: 2.0
lf_blob_gaussian_radius_max: 4.0
lf_blob_gaussian_tail_prob: 0.1
lf_blob_gaussian_tail_max: 6.0
lf_blob_cluster_points_min: 3
lf_blob_cluster_points_max: 6
lf_blob_cluster_radius_min: 1.0
lf_blob_cluster_radius_max: 2.5
lf_blob_cluster_extent_min: 3.0
lf_blob_cluster_extent_max: 6.0
lf_blob_disp_offset_min: 0.7
lf_blob_disp_offset_max: 3.0
lf_blob_alpha_min: 0.55
lf_blob_alpha_max: 0.95
lf_blob_color_delta_min: 0.25
lf_blob_color_delta_max: 0.65

add_cocblur: false
cocblur_ratio: 0.3
cocblur_binsnum: 11
cocblur_method: "alpha"
cocblur_psf_size: 55
cocblur_psf_scale: 9
cocblur_num_parallel: 1

randomgray: false
randomgray_ratio: 0.3
````

</details>

<details>
<summary><code>configs/loss/disp_l1.yaml</code></summary>

````yaml
# Basic disparity L1 loss for legacy/baseline disparity models.
disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  # ssi_mage:
  #   _target_: losses.loss.MultiScaleDerivativeLoss
  #   scale: 4
  #   p_norm: 1
  #   order: 1
  #   ssi: true
  #   weight: 2.0
````

</details>

<details>
<summary><code>configs/loss/esmnet_official.yaml</code></summary>

````yaml
esmnet:
  official:
    _target_: losses.loss.ESMNetOfficialLoss
    mindisp: ${mindisp}
    maxdisp: ${maxdisp}
    delta: 0.5
    align_weight: 0.5
    weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/fullres_gru_v3.yaml</code></summary>

````yaml
disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  mage:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: false
    weight: 2.0
  mlge:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 1
    p_norm: 1
    order: 2
    ssi: false
    weight: 0.25
disp_preds:
  seql1:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weight: 1.0
  seq_mage:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleDerivativeLoss
      scale: 4
      p_norm: 1
      order: 1
      ssi: false
    weight: 1.0
  seq_mlge:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleDerivativeLoss
      scale: 1
      p_norm: 1
      order: 2
      ssi: false
    weight: 0.10
````

</details>

<details>
<summary><code>configs/loss/gru.yaml</code></summary>

````yaml
# GRU 模型 loss 配置
disp_raw:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  mage:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: false
    weight: 2.0
disp_preds:
  seql1:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weight: 1.0
  seq_mage:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleDerivativeLoss
      scale: 4
      p_norm: 1
      order: 1
    weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/gru_domain.yaml</code></summary>

````yaml
# 1. 先定义基础的 Loss 模板作为锚点
.templates:
  l1: &base_l1
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    erode_pixels: 0

  mage: &base_mage
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: false
    erode_pixels: 0
    
  default_group: &default_group
    disp:
      l1:
        <<: *base_l1
        weight: 1.0
      mage:
        <<: *base_mage
        weight: 2.0
    disp_preds:
      seql1:
        _target_: losses.loss.SeqLoss
        gamma: 0.9
        base_loss: *base_l1
        weight: 1.0
      seq_mage:
        _target_: losses.loss.SeqLoss
        gamma: 0.9
        base_loss: *base_mage
        weight: 1.0

# 2. 实际的数据集分支配置
# 默认分支 (HCI 等合成数据集走这里)
default:
  <<: *default_group

# Real S / SC1 分支 (仅重写 mage 的 erode_pixels，其他全继承 default)
real_clean:
  <<: *default_group
  disp:
    l1:
      <<: *base_l1
      erode_pixels: 5
      weight: 1.0
    mage:
      <<: *base_mage
      erode_pixels: 5
      weight: 2.0
  disp_preds:
    seql1:
      _target_: losses.loss.SeqLoss
      gamma: 0.9
      base_loss:
        <<: *base_l1
        erode_pixels: 5
      weight: 1.0
    seq_mage:
      _target_: losses.loss.SeqLoss
      gamma: 0.9
      base_loss:
        <<: *base_mage
        erode_pixels: 5
      weight: 1.0

# Real SBC1 分支 (删掉 mage)
real_noisy:
  disp:
    l1:
      <<: *base_l1
      erode_pixels: 5
      weight: 1.0
    # 彻底不要 mage
  disp_preds:
    seql1:
      _target_: losses.loss.SeqLoss
      gamma: 0.9
      base_loss:
        <<: *base_l1
        erode_pixels: 5
      weight: 1.0
    # 不要 seq_mage
````

</details>

<details>
<summary><code>configs/loss/gru_only.yaml</code></summary>

````yaml
# GRU Only模型 loss 配置
disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  # mage:
  #   _target_: losses.loss.MultiScaleDerivativeLoss
  #   scale: 4
  #   p_norm: 1
  #   order: 1
  #   ssi: false
  #   weight: 2.0
disp_preds:
  seql1:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weight: 1.0
  # seq_mage:
  #   _target_: losses.loss.SeqLoss
  #   gamma: 0.9
  #   base_loss:
  #     _target_: losses.loss.MultiScaleDerivativeLoss
  #     scale: 4
  #     p_norm: 1
  #     order: 1
  #     ssi: false
  #   weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/gru_sr_aux.yaml</code></summary>

````yaml
# GRU model loss with HR SR auxiliary supervision
disp_raw:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  ssi_mage:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: true
    weight: 2.0
disp_preds:
  seql1:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weight: 1.0
sr_disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 0.5
  ssi_mage:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: true
    weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/l1_ssi_grad.yaml</code></summary>

````yaml
disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  ssi_mage:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: true
    weight: 2.0
  ssi_mlge:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 1
    p_norm: 1
    order: 2
    ssi: true
    weight: 0.15

disp_preds:
  seql1:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/l1_ssi_grad_mask_oracle.yaml</code></summary>

````yaml
# V5 loss with mask oracle-upsample auxiliary supervision.
# The auxiliary loss reads output["up_mask"] and uses GT low-res samples
# to isolate convex upsampling mask quality from low-res disparity error.

disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  ssi_mage:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: true
    weight: 2.0
  ssi_mlge:
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 1
    p_norm: 1
    order: 2
    ssi: true
    weight: 0.15

disp_preds:
  seql1:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weight: 1.0

up_mask:
  oracle:
    _target_: losses.loss.MaskOracleUpsampleLoss
    p_norm: 1
    erode_pixels: 5
    weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/l1_ssi_grad_real_labeled.yaml</code></summary>

````yaml
.templates:
  l1: &base_l1
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1

  ssi_mage: &base_ssi_mage
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 4
    p_norm: 1
    order: 1
    ssi: true

  ssi_mlge: &base_ssi_mlge
    _target_: losses.loss.MultiScaleDerivativeLoss
    scale: 1
    p_norm: 1
    order: 2
    ssi: true

  synthetic_group: &synthetic_group
    disp:
      l1:
        <<: *base_l1
        weight: 1.0
      ssi_mage:
        <<: *base_ssi_mage
        weight: 2.0
      ssi_mlge:
        <<: *base_ssi_mlge
        weight: 0.15
    disp_preds:
      seql1:
        _target_: losses.loss.SeqLoss
        gamma: 0.9
        base_loss: *base_l1
        weight: 1.0

default:
  <<: *synthetic_group

real_photo:
  disp:
    photo:
      _target_: losses.photometric_loss.PhotometricLoss
      occ_mode: "visibility"
      ssim_weight: 0.0
      erode_pixels: 5
      weight: 0.2

real_labeled:
  disp:
    photo:
      _target_: losses.photometric_loss.PhotometricLoss
      occ_mode: "visibility"
      ssim_weight: 0.0
      erode_pixels: 5
      weight: 0.2
    l1:
      <<: *base_l1
      erode_pixels: 5
      weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/l1_wn_real_labeled.yaml</code></summary>

````yaml
.templates:
  l1: &base_l1
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1

  weighted_normal: &base_weighted_normal
    _target_: losses.loss.DistanceWeightedNormalAngularLoss
    erode_pixels: 0
    depth_scale: 50.0
    mean_weight: 1.0
    candidate_weight: 1.0

  synthetic_group: &synthetic_group
    disp:
      l1:
        <<: *base_l1
        weight: 1.0
      weighted_normal:
        <<: *base_weighted_normal
        weight: 2.0
    disp_preds:
      seql1:
        _target_: losses.loss.SeqLoss
        gamma: 0.9
        base_loss: *base_l1
        weight: 1.0

default:
  <<: *synthetic_group

real_photo:
  disp:
    photo:
      _target_: losses.photometric_loss.PhotometricLoss
      occ_mode: "visibility"
      ssim_weight: 0.0
      erode_pixels: 5
      weight: 0.2

real_labeled:
  disp:
    photo:
      _target_: losses.photometric_loss.PhotometricLoss
      occ_mode: "visibility"
      ssim_weight: 0.0
      erode_pixels: 5
      weight: 0.2
    l1:
      <<: *base_l1
      erode_pixels: 5
      weight: 1.0
    weighted_normal:
      <<: *base_weighted_normal
      erode_pixels: 5
      weight: 1.0
````

</details>

<details>
<summary><code>configs/loss/sr_wn.yaml</code></summary>

````yaml
# SR auxiliary loss with LR backbone and HR SR geometry supervision.
disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  weighted_normal:
    _target_: losses.loss.DistanceWeightedNormalAngularLoss
    erode_pixels: 0
    depth_scale: 50.0
    mean_weight: 1.0
    candidate_weight: 1.0
    weight: 2.0
disp_preds:
  seql1:
    _target_: losses.loss.SeqLoss
    gamma: 0.9
    base_loss:
      _target_: losses.loss.MultiScaleNormLoss
      scale: 1
      p_norm: 1
    weight: 1.0
sr_disp:
  l1:
    _target_: losses.loss.MultiScaleNormLoss
    scale: 1
    p_norm: 1
    weight: 1.0
  weighted_normal:
    _target_: losses.loss.DistanceWeightedNormalAngularLoss
    erode_pixels: 0
    depth_scale: 50.0
    mean_weight: 1.0
    candidate_weight: 1.0
    weight: 2.0
````

</details>

<details>
<summary><code>configs/metric/depth_normal_basic.yaml</code></summary>

````yaml
# Basic validation metrics for disparity, depth, and normal outputs.
disp:
  MAE:
    _target_: metrics.spatial.BaseDepthMetric
    metric_type: mae
  MSE:
    _target_: metrics.spatial.BaseDepthMetric
    metric_type: mse
  BP01:
    _target_: metrics.spatial.BadPix
    threshold: 0.1
  Eroded_MAE:
    _target_: metrics.spatial.ErodedMAE
    erosion_pixels: 5
  Eroded_MSE:
    _target_: metrics.spatial.ErodedMSE
    erosion_pixels: 5

depth:
  MAE:
    _target_: metrics.spatial.BaseDepthMetric
    metric_type: mae
  MSE:
    _target_: metrics.spatial.BaseDepthMetric
    metric_type: mse
  Eroded_MAE:
    _target_: metrics.spatial.ErodedMAE
    erosion_pixels: 5
  Eroded_MSE:
    _target_: metrics.spatial.ErodedMSE
    erosion_pixels: 5

normal:
  MAE:
    _target_: metrics.angular.MeanAngularError
````

</details>

<details>
<summary><code>configs/metric/disp_and_sr.yaml</code></summary>

````yaml
# SR validation metrics with both backbone disparity and SR disparity outputs.
disp:
  MAE:
    _target_: metrics.spatial.BaseDepthMetric
    metric_type: mae

sr_disp:
  MAE:
    _target_: metrics.spatial.BaseDepthMetric
    metric_type: mae
  BP01:
    _target_: metrics.spatial.BadPix
    threshold: 0.1
````

</details>

<details>
<summary><code>configs/model/dispnet.yaml</code></summary>

````yaml
_target_: model.dispnet.LFDispNet
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_chans: 1
out_chans: 6
k_size: [3, 3]
dila1: [1, 1]
num_blocks: 16
feature_dim: 32
expansion: 3
ksize: 3
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
norm: "bn"
norm_params: {"num_groups": 1}
# coef: ${coef}
# resize_factor: ${resize_factor}
````

</details>

<details>
<summary><code>configs/model/dispnet3d.yaml</code></summary>

````yaml
_target_: model.dispnet.LFDispNet3d
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_chans: 1
mid_chans: 6
fk_size: [3, 3]
f_dila: [1, 1]
num_blocks: 16
rfeature_dim: 32
expansion: 3
rk_size: 3
ck_size: [3, 3, 3]
c_dila: [1, 1, 1]
use_3d_cost: true
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
norm: "bn"
norm_params: {"num_groups": 1}
````

</details>

<details>
<summary><code>configs/model/dispnet_gru.yaml</code></summary>

````yaml
_target_: model.dispnet_gru.LFDispNet_GRU
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_chans: 1
out_chans: 6
k_size: [3, 3]
dila1: [1, 1]
num_blocks: 16
feature_dim: 32
expansion: 3
ksize: 3
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
norm: "bn"
norm_params: {"num_groups": 1}
# coef: ${coef}
# resize_factor: ${resize_factor}
````

</details>

<details>
<summary><code>configs/model/dispnet_hourglass.yaml</code></summary>

````yaml
_target_: model.dispnet.LFDispNetHourglass
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_chans: 1
out_chans: 6
k_size: [3, 3]
dila1: [1, 1]
num_blocks: 16
feature_dim: 32
expansion: 3
ksize: 3
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
norm: "bn"
norm_params: {"num_groups": 1}
# coef: ${coef}
# resize_factor: ${resize_factor}
````

</details>

<details>
<summary><code>configs/model/dispnet_hourglass_mono.yaml</code></summary>

````yaml
_target_: model.dispnet_mono.LFDispNetHourglassMono
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_chans: 1
out_chans: 6
k_size: [3, 3]
dila1: [1, 1]
num_blocks: 16
feature_dim: 32
expansion: 3
ksize: 3
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
norm: "bn"
norm_params: {"num_groups": 1}
````

</details>

<details>
<summary><code>configs/model/dispnet_mono.yaml</code></summary>

````yaml
_target_: model.dispnet_mono.LFDispNetMono
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_chans: 1
out_chans: 6
k_size: [3, 3]
dila1: [1, 1]
num_blocks: 16
feature_dim: 32
expansion: 3
ksize: 3
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
norm: "bn"
norm_params: {"num_groups": 1}
cost_interp_method: "naive"
````

</details>

<details>
<summary><code>configs/model/dispnet_mono_gru.yaml</code></summary>

````yaml
_target_: model.dispnet_mono_gru.LFDispNetMonoGRU
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 6
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
cost_dim: 8
cost_ksize: 3
cost_dila: 1
cost_norm: "gn"
cost_nparams: {"num_groups": 1}
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 2
corr_radius: 1
gru_hidden_dim: 32
gru_n_layers: 3
gru_ngroup: 1
disp_upfactor: 2
cost_downfactor: 1
viewspos: ${viewspos} 
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
cost_interp_method: "naive"
````

</details>

<details>
<summary><code>configs/model/dispnet_mono_gru3d.yaml</code></summary>

````yaml
_target_: model.dispnet_mono_gru.LFDispNetMonoGRU3d
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 16
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
cost_dim: 16
cost_ksize_xy: 3
cost_ksize_d: 3
cost_dila: 1
cost_dim_keep: true
cost_norm: "gn"
cost_nparams: {"num_groups": 1}
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 24
disp_upfactor: 2
disp_raw_corrupt: false
cost_downfactor: 4
viewspos: ${viewspos} 
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
cost_interp_method: "naive"
ncc3D: "cosine"
ncc3D_normalize: true
ncc3D_args: {"reduce": true, "num_groups": 1}
````

</details>

<details>
<summary><code>configs/model/dispnet_mono_gru3dctx.yaml</code></summary>

````yaml
_target_: model.dispnet_mono_gru.LFDispNetMonoGRU3dCtxUp
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 6
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
cost_dim: 16
cost_ksize_xy: 3
cost_ksize_d: 3
cost_dila: 1
cost_dim_keep: true
cost_norm: "gn"
cost_nparams: {"num_groups": 1}
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 24
disp_upfactor: 2
disp_raw_corrupt: false
ctx_up_mode: 4
ctxup_nparams: {"num_groups": 1}
cost_downfactor: 4
viewspos: ${viewspos} 
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
cost_interp_method: "naive"
````

</details>

<details>
<summary><code>configs/model/dispnet_mono_gruv2.yaml</code></summary>

````yaml
_target_: model.dispnet_mono_gru.LFDispNetMonoGRUV2
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 6
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
cost_dim: 8
cost_ksize: 3
cost_dila: 1
cost_dim_keep: true
cost_norm: "gn"
cost_nparams: {"num_groups": 1}
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 2
corr_radius: 1
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 12
disp_upfactor: 2
cost_downfactor: 1
viewspos: ${viewspos} 
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
cost_interp_method: "naive"
````

</details>

<details>
<summary><code>configs/model/dispnet_oc_gru.yaml</code></summary>

````yaml
_target_: model.dispnet_oc_gru.LFDispNetOCGRU
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 16
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
feature_dim: 32
ctx_dim: ${.feature_dim}
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
gru_hidden_dim: ${.feature_dim}
gru_n_layers: 3
gru_iters: 24
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
group_divisor: 4
cost_interp_method: "naive_triton"
ncc3D_normalize: true
use_vit_context: true
````

</details>

<details>
<summary><code>configs/model/dispnetbase.yaml</code></summary>

````yaml
_target_: model.dispnet_base.LFDispNetMonoGRU3dBase
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 6
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
cost_dim: 16
cost_ksize_xy: 3
cost_ksize_d: 3
cost_dila: 1
cost_dim_keep: true
cost_norm: "gn"
cost_nparams: {"num_groups": 1}
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 24
disp_upfactor: 2
disp_raw_corrupt: false
cost_downfactor: 4
viewspos: ${viewspos}
cost_interp_method: "naive"
ncc3D: "cosine"
ncc3D_normalize: true
ncc3D_args: {"reduce": true, "num_groups": 1}
````

</details>

<details>
<summary><code>configs/model/dispnetv2.yaml</code></summary>

````yaml
_target_: model.dispnetv2.LFDispNetV2
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 16
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
cost_dim: 32
cost_ksize_xy: 3
cost_ksize_d: 3
cost_dila: 1
cost_dim_keep: true
cost_norm: "gn"
cost_nparams: {"num_groups": 1}
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 24
disp_upfactor: 2
disp_raw_corrupt: false
cost_downfactor: 4
viewspos: ${viewspos} 
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
cost_interp_method: "naive_triton"
ncc3D: "GWC"
ncc3D_normalize: true
ncc3D_args: {"reduce": false, "num_groups": 8}
````

</details>

<details>
<summary><code>configs/model/dispnetv3.yaml</code></summary>

````yaml
_target_: model.dispnetv3.LFDispNetV3
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 16
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "in"
enc_nparams: null
cost_dim: 8
cost_ksize_xy: 3
cost_ksize_d: 3
cost_dila: 1
cost_dim_keep: true
cost_conv_impl: "conv3d"
cost_norm: "pgn"
cost_nparams: {"num_groups": 1}
ctx_dim: 32
ctx_norm: "in"
ctx_nparams: null
corr_levels: 4
corr_radius: 2
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 8
disp_upfactor: 2
disp_raw_corrupt: false
ablate_no_prior: false
ablate_no_vis: false
ablate_no_disp_raw: false
cost_downfactor: 4
viewspos: ${viewspos}
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
cost_interp_method: "naive_triton"
ncc3D: "GWC"
ncc3D_normalize: true
ncc3D_args: {"reduce": false, "num_groups": 8}
````

</details>

<details>
<summary><code>configs/model/dispnetv3_ms_add.yaml</code></summary>

````yaml
# V3 with MultiScaleShallowEncoder, add fusion (lightest multi-scale option)
defaults:
  - dispnetv3

enc_type: "multiscale"
enc_norm: "in"
enc_nparams: null
# enc_ms_* parameters use MultiScaleShallowEncoder defaults:
#   full_ch=16, half_ch=24, qtr_ch=32
#   half_depth=2, qtr_depth=3, num_blocks=1
#   fusion_mode="add"
````

</details>

<details>
<summary><code>configs/model/dispnetv3_ms_concat.yaml</code></summary>

````yaml
# V3 with MultiScaleShallowEncoder, concat_small fusion (4ch context concat)
defaults:
  - dispnetv3

enc_type: "multiscale"
enc_norm: "in"
enc_nparams: null
enc_ms_fusion_mode: "concat_small"
enc_ms_concat_ch: 4
````

</details>

<details>
<summary><code>configs/model/dispnetv3_ms_concat8_stem3_full1.yaml</code></summary>

````yaml
# V3 with stronger multi-scale encoder:
# - 3-layer full-res stem
# - one dedicated full-res 3x3 conv inside each MS block
# - concat_small fusion with 8ch low-res context
defaults:
  - dispnetv3

enc_type: "multiscale"
enc_norm: "in"
enc_nparams: null
enc_ms_stem_depth: 3
enc_ms_full_depth: 1
enc_ms_fusion_mode: "concat_small"
enc_ms_concat_ch: 8
````

</details>

<details>
<summary><code>configs/model/dispnetv3_ms_concat_same.yaml</code></summary>

````yaml
# V3 with MultiScaleShallowEncoder, concat_same fusion (full-ch concat, strongest)
defaults:
  - dispnetv3

enc_type: "multiscale"
enc_norm: "in"
enc_nparams: null
enc_ms_fusion_mode: "concat_same"
````

</details>

<details>
<summary><code>configs/model/dispnetv3_shallow.yaml</code></summary>

````yaml
# V3 with ShallowFeatureExtraction encoder (baseline for encoder ablation)
defaults:
  - dispnetv3

enc_type: "shallow"
enc_depth: 3
enc_mid_channels: 16
````

</details>

<details>
<summary><code>configs/model/dispnetv4.yaml</code></summary>

````yaml
_target_: model.dispnetv4.LFDispNetV4
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 8
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
enc_type: "default"
enc_depth: 2
enc_mid_channels: 0
enc_ms_stem_depth: 1
enc_ms_stem_hidden_ch: 0
enc_ms_full_ch: 16
enc_ms_half_ch: 24
enc_ms_qtr_ch: 32
enc_ms_full_depth: 0
enc_ms_half_depth: 2
enc_ms_qtr_depth: 3
enc_ms_num_blocks: 1
enc_ms_fusion_mode: "add"
enc_ms_concat_ch: 4
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
num_groups: 8
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 8
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
ablate_no_prior: false
backward_mode: "triton"
use_visibility: false
````

</details>

<details>
<summary><code>configs/model/dispnetv4_ms.yaml</code></summary>

````yaml
defaults:
  - dispnetv4

enc_type: "multiscale"
enc_norm: "in"
enc_nparams: null
ctx_norm: "in"
ctx_nparams: null
````

</details>

<details>
<summary><code>configs/model/dispnetv5.yaml</code></summary>

````yaml
_target_: model.dispnetv5.LFDispNetV5
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 8
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
enc_type: "default"
enc_depth: 2
enc_mid_channels: 0
enc_ms_stem_depth: 1
enc_ms_stem_hidden_ch: 0
enc_ms_full_ch: 16
enc_ms_half_ch: 24
enc_ms_qtr_ch: 32
enc_ms_full_depth: 0
enc_ms_half_depth: 2
enc_ms_qtr_depth: 3
enc_ms_num_blocks: 1
enc_ms_fusion_mode: "add"
enc_ms_concat_ch: 4
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
num_groups: 8
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 8
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
ablate_no_prior: false
backward_mode: "triton"
use_visibility: false
feat_compress_ch: 4
````

</details>

<details>
<summary><code>configs/model/dispnetv5_ms.yaml</code></summary>

````yaml
defaults:
  - dispnetv5

enc_type: "multiscale"
enc_norm: "in"
enc_nparams: null
ctx_norm: "in"
ctx_nparams: null
````

</details>

<details>
<summary><code>configs/model/dispnetv6.yaml</code></summary>

````yaml
_target_: model.dispnetv6.LFDispNetV6
maxdisp: ${maxdisp}
mindisp: ${mindisp}
in_dim: 1
out_dim: 8
enc_ksize: [3, 3]
enc_dila: [1, 1]
enc_norm: "gn"
enc_nparams: {"num_groups": 1}
enc_type: "default"
enc_depth: 2
enc_mid_channels: 0
enc_ms_stem_depth: 1
enc_ms_stem_hidden_ch: 0
enc_ms_full_ch: 16
enc_ms_half_ch: 24
enc_ms_qtr_ch: 32
enc_ms_full_depth: 0
enc_ms_half_depth: 2
enc_ms_qtr_depth: 3
enc_ms_num_blocks: 1
enc_ms_fusion_mode: "add"
enc_ms_concat_ch: 4
ctx_dim: 32
ctx_norm: "gn"
ctx_nparams: {"num_groups": 1}
corr_levels: 4
corr_radius: 2
num_groups: 8
gru_hidden_dim: 32
gru_n_layers: 3
gru_iters: 8
disp_upfactor: 2
cost_downfactor: 4
viewspos: ${viewspos}
vit_type: "vits"
vit_ckpt: ${paths.project_checkpoints_da}
ablate_no_prior: false
backward_mode: "triton"
use_visibility: false
feat_compress_ch: 4
output_per_view_corr: false
refine_hidden_dim: 32
refine_blocks: 2
refine_use_photo_residual: true
refine_zero_init: false
````

</details>

<details>
<summary><code>configs/model/dispnetv6_ms.yaml</code></summary>

````yaml
defaults:
  - dispnetv6

enc_type: "multiscale"
enc_norm: "in"
enc_nparams: null
ctx_norm: "in"
ctx_nparams: null
````

</details>

<details>
<summary><code>configs/model/esmnet_dense9x9.yaml</code></summary>

````yaml
_target_: model.dense_lf_baselines.ESMNetDense9x9
input_dim: 1
feats_dim: 8
branch_dim: 70
hidden_dim: 100
mindisp: ${mindisp}
maxdisp: ${maxdisp}
official_ckpt_path: null
strict_official_load: true
eval_patch_size: 128
eval_stride: 64
eval_mini_batch: 1
reorder_by_viewspos: false
````

</details>

<details>
<summary><code>configs/model/invdepnet.yaml</code></summary>

````yaml
_target_: model.invdepnet.LFInvDepthNet
in_channels: 1
hidden_channels: 16
out_channels: 16
kernel_size: 3
viewsnum: ${viewsnum}
num_blocks: 2
branch_kernel_size: 1
upsample_factor: 1
num_residual_blocks: 10
````

</details>

<details>
<summary><code>configs/model/oaccnet_dense9x9.yaml</code></summary>

````yaml
_target_: model.dense_lf_baselines.OACCNetDense9x9
mindisp: ${mindisp}
maxdisp: ${maxdisp}
cost_channels: 512
agg_channels: 160
use_gt_mask_during_training: true
eval_patch_size: 128
eval_stride: 64
eval_mini_batch: 1
reorder_by_viewspos: false
````

</details>

<details>
<summary><code>configs/model/planedistgdisp_dense5x5.yaml</code></summary>

````yaml
_target_: model.dense_lf_baselines.PlaneDistgDispDense9x9
ang_res: 5
mindisp: ${mindisp}
maxdisp: ${maxdisp}
feature_channels: 16
agg_channels: 160
official_ckpt_path: null
strict_official_load: true
eval_patch_size: 128
eval_stride: 64
eval_mini_batch: 1
reorder_by_viewspos: false
````

</details>

<details>
<summary><code>configs/model/planedistgdisp_dense9x9.yaml</code></summary>

````yaml
_target_: model.dense_lf_baselines.PlaneDistgDispDense9x9
mindisp: ${mindisp}
maxdisp: ${maxdisp}
feature_channels: 16
agg_channels: 160
official_ckpt_path: null
strict_official_load: true
eval_patch_size: 128
eval_stride: 64
eval_mini_batch: 1
reorder_by_viewspos: false
````

</details>

<details>
<summary><code>configs/paths/a100.yaml</code></summary>

````yaml
# 路径配置文件
# 所有绝对路径统一管理，便于在不同环境间切换

# 基础路径
mnt0: "/home/disk2"
mnt1: "/home/disk1"

# 项目相关路径
project_logs: "${paths.mnt1}/LFdisp/exps"
project_checkpoints_da: "${paths.mnt1}/LFdisp/da_ckpts"

blendedmvs: "${paths.mnt0}/blendedmvs"
hypersim: "${paths.mnt0}/hypersim"
irs: "${paths.mnt0}/irs"
hci: "${paths.mnt0}/hci"
hci_mono: "${paths.mnt0}/hci/hci"
fly: "${paths.mnt0}/flyingthings3d"
omini: "${paths.mnt0}/ominiworld"
fsd: "${paths.mnt0}/fsd/EXT"
tartanair: "${paths.mnt0}/tartanair"
vkitti2: "${paths.mnt0}/vkitti2"
unrealstereo4k: "${paths.mnt0}/unrealstereo4k"
real: "${paths.mnt0}/realdata/20251031"
urban: "${paths.mnt0}/urbanlf/train"
urban_root: "${paths.mnt0}/urbanlf"
inria: "${paths.mnt0}/inrialf/DLFD"

real_766: "${paths.mnt0}/realdata/766/01"
real_20241111: "${paths.mnt0}/20241111/real"
real_20251222: "${paths.mnt0}/realdata/20251222/real"
real_20251031_S: "${paths.mnt0}/realdata/20251031/S.txt"
real_20251031_M: "${paths.mnt0}/realdata/20251031/M.txt"
real_20251031_SC1: "${paths.mnt0}/realdata/20251031/SC1.txt"
real_20251031_MC1: "${paths.mnt0}/realdata/20251031/MC1.txt"
real2_S: "${paths.mnt0}/realdata/20251222/S.txt"
real2_M: "${paths.mnt0}/realdata/20251222/M.txt"
real2_SC1: "${paths.mnt0}/realdata/20251222/SC1.txt"
real2_MC1: "${paths.mnt0}/realdata/20251222/MC1.txt"
real2_SB: "${paths.mnt0}/realdata/20251222/SB.txt"
real2_MB: "${paths.mnt0}/realdata/20251222/MB.txt"
real2_SBC1: "${paths.mnt0}/realdata/20251222/SBC1.txt"
real2_MBC1: "${paths.mnt0}/realdata/20251222/MBC1.txt"
real81_20251031_S: "${paths.mnt0}/realdata/20251031_81_photo/S.txt"
real81_20251031_M: "${paths.mnt0}/realdata/20251031_81_photo/M.txt"
real81_20251031_SC1: "${paths.mnt0}/realdata/20251031_81_photo/SC1.txt"
real81_20251031_MC1: "${paths.mnt0}/realdata/20251031_81_photo/MC1.txt"
real81_20251222_S: "${paths.mnt0}/realdata/20251222_81_photo/S.txt"
real81_20251222_M: "${paths.mnt0}/realdata/20251222_81_photo/M.txt"
real81_20251222_SC1: "${paths.mnt0}/realdata/20251222_81_photo/SC1.txt"
real81_20251222_MC1: "${paths.mnt0}/realdata/20251222_81_photo/MC1.txt"
real81_20251222_SB: "${paths.mnt0}/realdata/20251222_81_photo/SB.txt"
real81_20251222_MB: "${paths.mnt0}/realdata/20251222_81_photo/MB.txt"
real81_20251222_SBC1: "${paths.mnt0}/realdata/20251222_81_photo/SBC1.txt"
real81_20251222_MBC1: "${paths.mnt0}/realdata/20251222_81_photo/MBC1.txt"
real81_20251222_pointboard: "${paths.mnt0}/realdata/20251222_81_photo/pointboard.txt"
real81_20260524_all: "${paths.mnt0}/realdata/20260524_81/all.txt"
real81_20260524_real: "${paths.mnt0}/realdata/20260524_81/real.txt"
real81_20260524_pointboard: "${paths.mnt0}/realdata/20260524_81/pointboard.txt"
````

</details>

<details>
<summary><code>configs/sr/convex_b1.yaml</code></summary>

````yaml
_target_: model.depth_sr.DepthSRNet
scale: 4
enc_dim: 8
hidden_dim: 32
num_blocks: 1
scale_disp_with_resolution: true
````

</details>

<details>
<summary><code>configs/sr/per_view_corr.yaml</code></summary>

````yaml
_target_: model.depth_sr.PerViewCorrSRNet
scale: 4
enc_dim: 16
num_views: 8
num_groups: 8
hidden_dim: 128
scale_disp_with_resolution: true
````

</details>

<details>
<summary><code>configs/train_dataset/hci.yaml</code></summary>

````yaml
_target_: dataset.synthetic_hci_dataset.HCI_LFDepthDataset
rootpath: ${paths.hci}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: true
randomdisp: false
randomview: false
randomresize_aug: false
ensure_min_crop_size: false
keep_aspect: true
image_mode: "L"
````

</details>

<details>
<summary><code>configs/train_dataset/hci_sr_direct.yaml</code></summary>

````yaml
_target_: dataset.synthetic_hci_dataset.HCI_LFDepthDataset
rootpath: ${paths.hci}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: false
randomdisp: false
randomview: false
randomresize_aug: false
image_mode: "L"
istrain: true
name: "hci_train_direct"
sr_scale: 4
scale_disp_with_resolution: true
train_sr_from_highres_gt: true
````

</details>

<details>
<summary><code>configs/train_dataset/inria.yaml</code></summary>

````yaml
_target_: dataset.urbanLF.InriaLFDataset
rootpath: ${paths.inria}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: false
randomdisp: false
randomview: false
randomresize_aug: false
ensure_min_crop_size: false
keep_aspect: true
image_mode: "L"
````

</details>

<details>
<summary><code>configs/train_dataset/mono.yaml</code></summary>

````yaml
defaults:
  - mono_base
  - mono_dataset: hypersim
_target_: dataset.monosynthetic.MonoSyntheticDataset
````

</details>

<details>
<summary><code>configs/train_dataset/mono_base.yaml</code></summary>

````yaml
# 参数基类：包含所有 MonoSyntheticDataset 的增强参数
# 不包含 _target_ 和 defaults，供 mono.yaml 和 monomix.yaml 继承使用

cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomdispoffset: false
randomnoise: ${gpuaug.randomnoise}
randomblur: ${gpuaug.randomblur}
randomblur_ratio: ${gpuaug.randomblur_ratio}
blur_sigma_min: ${gpuaug.blur_sigma_min}
blur_sigma_max: ${gpuaug.blur_sigma_max}
image_mode: "L"
noise_fwc: ${gpuaug.noise_fwc}
noise_std: ${gpuaug.noise_std}
pad: 'random'
interp_method: 'linear'
add_cocblur: ${gpuaug.add_cocblur}
cocblur_ratio: ${gpuaug.cocblur_ratio}
cocblur_binsnum: ${gpuaug.cocblur_binsnum}
cocblur_method: ${gpuaug.cocblur_method}
cocblur_psf_size: ${gpuaug.cocblur_psf_size}
cocblur_psf_scale: ${gpuaug.cocblur_psf_scale}
cocblur_num_parallel: ${gpuaug.cocblur_num_parallel}  # 并行处理的 view 数: 1=最小显存, 9=逐sample并行, 36=全batch并行
randomocc: false
randomocc_ratio: 0.1
occ_num: 3
occ_size: [50, 100]
occ_color: false
disp_clip: false
random_disp_jitter: true
random_photometric_aug: ${gpuaug.random_photometric_aug}
random_photometric_aug_ratio: ${gpuaug.random_photometric_aug_ratio}
random_residual_aug: false
random_residual_aug_ratio: 1.0
residual_output_gamma: 2.2
tonemap_aug:
  highlight:
    enabled: false
    apply_prob_after_detect: 1.0
  planar:
    enabled: false
    modes: []
    mode_probs: null
    apply_prob_after_detect: 1.0
    push:
      tilted_plane_prob: 0.5
    transparency:
      alpha_range: [0.05, 0.4]
  detector:
    ng_smoothing: "bilateral"
    ng_gaussian_sigma: 0.7
residual_carrier_aug_prob: 1.0
residual_highlight_aug_prob: 1.0
brightness: ${gpuaug.brightness}
contrast: ${gpuaug.contrast}
gamma: ${gpuaug.gamma}
debug_masks: false
downsample_after_render: false
render_downscale: 1
sensor_downsample_method: nearest
return_source: false
scale_disp_with_resolution: false
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/blendedmvs.yaml</code></summary>

````yaml
_target_: dataset.blendedmvs.BlendedMVS
rootpath: ${paths.blendedmvs}
cropsize: ${train_dataset.cropsize}
filter_scenes: true
randomcrop: true
randomblock: false
image_mode: ${train_dataset.image_mode}
dataset_names: ["BlendedMVS", "BlendedMVS1", "BlendedMVS2"]
median_multipliers: [16, 8, 4, 2]
beta: -9.0
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/fly.yaml</code></summary>

````yaml
_target_: dataset.flyingthings3d.FlyingClean
rootpath: ${paths.fly}
cropsize: ${train_dataset.cropsize}
disparity_scale: 10
randomresize: true
image_mode: ${train_dataset.image_mode}
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/fsd.yaml</code></summary>

````yaml
_target_: dataset.irs.FSD
rootpath: ${paths.fsd}
cropsize: ${train_dataset.cropsize}
randomresize: true
resize_factor: [0.8,1.2]
randomdispscale: false
dispscale_factor: [0.5,2]
randomblock: false
image_mode: ${train_dataset.image_mode}
ensure_min_crop_size: false
keep_aspect: true
median_multipliers: [8, 12, 16, 16]
beta: -9.0
tonemap_aug:
  detector:
    ng_smoothing: "gaussian"  # 24-bit disparity, no bilateral needed
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/hci.yaml</code></summary>

````yaml
_target_: dataset.synthetic_hci_dataset.HCI_LFDepthDataset
rootpath: ${paths.hci}
cropsize: [448, 448]
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: true
randomdisp: false
randomview: false
randomresize_aug: false
image_mode: ${train_dataset.image_mode}
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/hci_mono.yaml</code></summary>

````yaml
_target_: dataset.synthetic_hci_dataset.HCI_MonoDepthDataset
rootpath: ${paths.hci_mono}
cropsize: ${train_dataset.cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
randomrotaug: false
randomcrop: true
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/hypersim.yaml</code></summary>

````yaml
_target_: dataset.hypersim.Hypersim
rootpath: ${paths.hypersim}
cropsize: ${train_dataset.cropsize}
randomresize: false
resize_factor: [0.8,1.2]
randomdispscale: false
dispscale_factor: [0.5,2]
randomblock: false
image_mode: ${train_dataset.image_mode}
ensure_min_crop_size: false
keep_aspect: true
median_thresholds: [2.5, 10]
median_multipliers: [16, 10, 5]
beta: -9.0
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/irs.yaml</code></summary>

````yaml
_target_: dataset.irs.IRS
rootpath: ${paths.irs}
cropsize: ${train_dataset.cropsize}
randomresize: false
resize_factor: [0.8,1.2]
randomdispscale: false
dispscale_factor: [0.5,2]
randomblock: false
image_mode: ${train_dataset.image_mode}
ensure_min_crop_size: false
keep_aspect: true
median_multipliers: [8, 16, 16]
beta: -9.0
tonemap_aug:
  detector:
    ng_smoothing: "gaussian"  # uint16 disparity, no bilateral needed
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/omini.yaml</code></summary>

````yaml
_target_: dataset.ominiworld.OmniWorld
rootpath: ${paths.omini}
cropsize: ${train_dataset.cropsize}
randomresize: false
resize_factor: [0.8,1.2]
randomdispscale: false
dispscale_factor: [0.5,2]
randomblock: false
image_mode: ${train_dataset.image_mode}
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/real.yaml</code></summary>

````yaml
_target_: dataset.hypersim.RealPseudo
rootpath: ${paths.real}
cropsize: ${train_dataset.cropsize}
randomresize: false
resize_factor: [0.8,1.2]
randomdispscale: true
dispscale_factor: [0.5,2]
randomblock: false
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/tartanair.yaml</code></summary>

````yaml
_target_: dataset.tartanair.TartanAir
rootpath: ${paths.tartanair}
cropsize: ${train_dataset.cropsize}
randomresize: false
resize_factor: [0.8, 1.2]
randomdispscale: false
dispscale_factor: [0.5, 2]
randomblock: false
image_mode: ${train_dataset.image_mode}
ensure_min_crop_size: false
keep_aspect: true
median_thresholds: [100]
median_multipliers: [10, 10]
beta: -9.0
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/unrealstereo.yaml</code></summary>

````yaml
_target_: dataset.unrealstereo.UnrealStereo4K
rootpath: ${paths.unrealstereo4k}
cropsize: ${train_dataset.cropsize}
randomresize: true
resize_factor: [0.2, 0.4] 
randomdispscale: false
dispscale_factor: [0.5, 2]
randomblock: false
image_mode: ${train_dataset.image_mode}
median_multipliers: [16, 16]
beta: -9.0
````

</details>

<details>
<summary><code>configs/train_dataset/mono_dataset/vkitti2.yaml</code></summary>

````yaml
_target_: dataset.vkitti2.VKitti2
rootpath: ${paths.vkitti2}
cropsize: ${train_dataset.cropsize}
randomresize: false
resize_factor: [0.8, 1.2]
randomdispscale: false
dispscale_factor: [0.5, 2]
randomblock: false
image_mode: ${train_dataset.image_mode}
ensure_min_crop_size: false
keep_aspect: true
median_multipliers: [16, 16]
beta: -9.0
````

</details>

<details>
<summary><code>configs/train_dataset/mono_lf_mix.yaml</code></summary>

````yaml
defaults:
  - /train_dataset/mono_dataset@mono_datasets.hypersim: hypersim
  - /train_dataset/mono_dataset@mono_datasets.irs: irs
  - /train_dataset/mono_dataset@mono_datasets.tartanair: tartanair
  - /train_dataset/mono_dataset@mono_datasets.vkitti2: vkitti2
  - /train_dataset@datasets.hci: hci
  - /train_dataset@datasets.inria: inria
  - /train_dataset@datasets.urban: urban
  - /train_dataset@datasets.real_photo: real

_target_: dataset.weighted_mix_dataset.WeightedMixDataset
mode: "manual"
_recursive_: false

# Common parameters for both MonoSynthetic and direct LF datasets.
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
image_mode: "L"

# MonoSynthetic-only augmentation lives here to avoid passing unsupported
# options into HCI/Inria/UrbanLF.
mono_wrapper:
  _target_: dataset.monosynthetic.MonoSyntheticDataset
  randomrotaug: false
  randomdispoffset: true
  randomnoise: ${gpuaug.randomnoise}
  randomblur: ${gpuaug.randomblur}
  randomblur_ratio: ${gpuaug.randomblur_ratio}
  blur_sigma_min: ${gpuaug.blur_sigma_min}
  blur_sigma_max: ${gpuaug.blur_sigma_max}
  noise_fwc: ${gpuaug.noise_fwc}
  noise_std: ${gpuaug.noise_std}
  pad: "random"
  interp_method: "linear"
  add_cocblur: ${gpuaug.add_cocblur}
  cocblur_binsnum: ${gpuaug.cocblur_binsnum}
  cocblur_method: ${gpuaug.cocblur_method}
  cocblur_psf_size: ${gpuaug.cocblur_psf_size}
  cocblur_psf_scale: ${gpuaug.cocblur_psf_scale}
  cocblur_num_parallel: ${gpuaug.cocblur_num_parallel}
  disp_clip: false
  random_disp_jitter: true
  random_photometric_aug: ${gpuaug.random_photometric_aug}
  random_photometric_aug_ratio: ${gpuaug.random_photometric_aug_ratio}
  brightness: ${gpuaug.brightness}
  contrast: ${gpuaug.contrast}
  gamma: ${gpuaug.gamma}
  debug_masks: false
  random_residual_aug: true
  random_residual_aug_ratio: 1.0
  residual_output_gamma: 2.2
  tonemap_aug:
    highlight:
      enabled: true
      apply_prob_after_detect: 1.0
    planar:
      enabled: true
      modes: [specular, transparent]
      mode_probs: [0.5, 0.5]
      apply_prob_after_detect: 1.0
      push:
        tilted_plane_prob: 0.5
      transparency:
        alpha_range: [0.05, 0.25]
    detector:
      ng_smoothing: "bilateral"
      ng_gaussian_sigma: 0.7
  residual_carrier_aug_prob: 1.0
  residual_highlight_aug_prob: 1.0

mono_datasets:
  hypersim:
    weight: 0.325
  irs:
    weight: 0.325
    tonemap_aug:
      detector:
        ng_smoothing: "gaussian"
  tartanair:
    weight: 0.20
    randomresize: false
  vkitti2:
    weight: 0.0
    randomresize: false

datasets:
  hci:
    weight: 0.05
    ispreload: false
    randomrotaug: true
    randomcrop: true
  inria:
    weight: 0.05
    ispreload: false
    randomrotaug: true
    randomcrop: true
  urban:
    weight: 0.05
    ispreload: false
    split: "train"
    randomrotaug: true
    randomcrop: true
  real_photo:
    weight: 0.0
    rootpath: ${paths.real2_S}
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
````

</details>

<details>
<summary><code>configs/train_dataset/mono_lf_real81_pointboard_mix.yaml</code></summary>

````yaml
defaults:
  - /train_dataset/mono_dataset@mono_datasets.hypersim: hypersim
  - /train_dataset/mono_dataset@mono_datasets.irs: irs
  - /train_dataset/mono_dataset@mono_datasets.tartanair: tartanair
  - /train_dataset/mono_dataset@mono_datasets.vkitti2: vkitti2
  - /train_dataset/mono_dataset@mono_datasets.fsd: fsd
  - /train_dataset@datasets.hci: hci
  - /train_dataset@datasets.inria: inria
  - /train_dataset@datasets.urban: urban
  - /train_dataset@datasets.real_S: real
  - /train_dataset@datasets.real_M: real
  - /train_dataset@datasets.real_SC1: real
  - /train_dataset@datasets.real_MC1: real
  - /train_dataset@datasets.real2_S: real
  - /train_dataset@datasets.real2_M: real
  - /train_dataset@datasets.real2_SC1: real
  - /train_dataset@datasets.real2_MC1: real
  - /train_dataset@datasets.real2_SB: real
  - /train_dataset@datasets.real2_MB: real
  - /train_dataset@datasets.real2_SBC1: real
  - /train_dataset@datasets.real2_MBC1: real
  - /train_dataset@datasets.pointboard: real

_target_: dataset.weighted_mix_dataset.WeightedMixDataset
mode: "manual"
_recursive_: false

cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
image_mode: "RGB"

mono_wrapper:
  _target_: dataset.monosynthetic.MonoSyntheticDataset
  randomrotaug: false
  randomdispoffset: true
  randomnoise: ${gpuaug.randomnoise}
  randomblur: ${gpuaug.randomblur}
  randomblur_ratio: ${gpuaug.randomblur_ratio}
  blur_sigma_min: ${gpuaug.blur_sigma_min}
  blur_sigma_max: ${gpuaug.blur_sigma_max}
  noise_fwc: ${gpuaug.noise_fwc}
  noise_std: ${gpuaug.noise_std}
  pad: "random"
  interp_method: "linear"
  add_cocblur: ${gpuaug.add_cocblur}
  cocblur_binsnum: ${gpuaug.cocblur_binsnum}
  cocblur_method: ${gpuaug.cocblur_method}
  cocblur_psf_size: ${gpuaug.cocblur_psf_size}
  cocblur_psf_scale: ${gpuaug.cocblur_psf_scale}
  cocblur_num_parallel: ${gpuaug.cocblur_num_parallel}
  disp_clip: false
  random_disp_jitter: true
  random_photometric_aug: ${gpuaug.random_photometric_aug}
  random_photometric_aug_ratio: ${gpuaug.random_photometric_aug_ratio}
  brightness: ${gpuaug.brightness}
  contrast: ${gpuaug.contrast}
  gamma: ${gpuaug.gamma}
  debug_masks: false
  random_residual_aug: true
  random_residual_aug_ratio: 1.0
  residual_output_gamma: 2.2
  tonemap_aug:
    highlight:
      enabled: true
      apply_prob_after_detect: 1.0
    planar:
      enabled: true
      modes: [specular, transparent]
      mode_probs: [0.5, 0.5]
      apply_prob_after_detect: 1.0
      push:
        tilted_plane_prob: 0.5
      transparency:
        alpha_range: [0.05, 0.25]
    detector:
      ng_smoothing: "bilateral"
      ng_gaussian_sigma: 0.7
  residual_carrier_aug_prob: 1.0
  residual_highlight_aug_prob: 1.0

mono_datasets:
  hypersim:
    weight: 0.1812108407402011
  irs:
    weight: 0.2509009665355287
    tonemap_aug:
      detector:
        ng_smoothing: "gaussian"
  tartanair:
    weight: 0.19791393462528536
    randomresize: false
  vkitti2:
    weight: 0.05162951090388072
    randomresize: false
  fsd:
    weight: 0.11834474719510418
    tonemap_aug:
      detector:
        ng_smoothing: "gaussian"

datasets:
  hci:
    weight: 0.05
    ispreload: false
    randomrotaug: true
    randomcrop: true
  inria:
    weight: 0.05
    ispreload: false
    randomrotaug: true
    randomcrop: true
  urban:
    weight: 0.05
    ispreload: false
    split: "train"
    randomrotaug: true
    randomcrop: true
  real_S:
    weight: 0.0028169014084507044
    rootpath: ${paths.real81_20251031_S}
    source_viewspos: &dense9x9_viewspos
      [[-4, -4], [-4, -3], [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2], [-4, 3], [-4, 4],
       [-3, -4], [-3, -3], [-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-3, 3], [-3, 4],
       [-2, -4], [-2, -3], [-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-2, 3], [-2, 4],
       [-1, -4], [-1, -3], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [-1, 3], [-1, 4],
       [0, -4], [0, -3], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4],
       [1, -4], [1, -3], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4],
       [2, -4], [2, -3], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4],
       [3, -4], [3, -3], [3, -2], [3, -1], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4],
       [4, -4], [4, -3], [4, -2], [4, -1], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real_M:
    weight: 0.003521126760563381
    rootpath: ${paths.real81_20251031_M}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real_SC1:
    weight: 0.004460093896713615
    rootpath: ${paths.real81_20251031_SC1}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real_MC1:
    weight: 0.004694835680751174
    rootpath: ${paths.real81_20251031_MC1}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_S:
    weight: 0.003286384976525822
    rootpath: ${paths.real81_20251222_S}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_M:
    weight: 0.004694835680751174
    rootpath: ${paths.real81_20251222_M}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_SC1:
    weight: 0.003286384976525822
    rootpath: ${paths.real81_20251222_SC1}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_MC1:
    weight: 0.0009389671361502348
    rootpath: ${paths.real81_20251222_MC1}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_SB:
    weight: 0.003990610328638498
    rootpath: ${paths.real81_20251222_SB}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_MB:
    weight: 0.006103286384976526
    rootpath: ${paths.real81_20251222_MB}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_SBC1:
    weight: 0.002347417840375587
    rootpath: ${paths.real81_20251222_SBC1}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  real2_MBC1:
    weight: 0.0011737089201877935
    rootpath: ${paths.real81_20251222_MBC1}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
  pointboard:
    weight: 0.008685446009389673
    rootpath: ${paths.real81_20251222_pointboard}
    source_viewspos: *dense9x9_viewspos
    expected_view_count: 81
    name: real_photo
    skip_gpuaug: true
    ispreload: false
    randomrotaug: false
````

</details>

<details>
<summary><code>configs/train_dataset/monomix.yaml</code></summary>

````yaml
defaults:
  - mono_base
  - /train_dataset/mono_dataset@mono_datasets.hypersim: hypersim
  - /train_dataset/mono_dataset@mono_datasets.irs: irs
  - /train_dataset/mono_dataset@mono_datasets.blendedmvs: blendedmvs
  - /train_dataset/mono_dataset@mono_datasets.fsd: fsd
_target_: dataset.weighted_mix_dataset.WeightedMixDataset
mode: "concat"  # 可选: "concat", "balanced", "manual"
_recursive_: false

mono_datasets:
  'hypersim':
    weight: 1.0 
  'irs':
    weight: 1.0 
  'blendedmvs':
    weight: 1.0 
  'fsd':
    weight: 1.0
````

</details>

<details>
<summary><code>configs/train_dataset/real.yaml</code></summary>

````yaml
_target_: dataset.real_meta_dataset.RealMetaDataset
rootpath: ${paths.real_20251031_S}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
file_suffix: "interp"
downsample_factor: ${resize_factor}
````

</details>

<details>
<summary><code>configs/train_dataset/real_domain_mix.yaml</code></summary>

````yaml
_target_: dataset.weighted_mix_dataset.WeightedMixDataset
mode: "manual"
_recursive_: false

defaults:
  - /train_dataset@datasets.0: real
  - /train_dataset@datasets.1: real
  - /train_dataset@datasets.2: real
  - /train_dataset@datasets.3: hci

datasets:
  '0':
    rootpath: ${paths.real_20251031_S}
    randomrotaug: false
    name: real_clean
  '1':
    rootpath: ${paths.real_20251031_SC1}
    randomrotaug: false
    name: real_clean
  '2':
    rootpath: ${paths.real2_SBC1}
    randomrotaug: false
    name: real_noisy
  '3':
    randomrotaug: true
    name: default
````

</details>

<details>
<summary><code>configs/train_dataset/urban.yaml</code></summary>

````yaml
_target_: dataset.urbanLF.UrbanLFDataset
rootpath: ${paths.urban}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: false
randomdisp: false
randomview: false
randomresize_aug: false
ensure_min_crop_size: false
keep_aspect: true
image_mode: "L"
````

</details>

<details>
<summary><code>configs/val_dataset/hci.yaml</code></summary>

````yaml
_target_: dataset.synthetic_hci_dataset.HCI_LFDepthDataset
name: 'hci'
rootpath: ${paths.hci}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: false
randomdisp: false
randomview: false
randomresize_aug: false
randomnoise: false
randomblur: false
noise_fwc: 10000
noise_std: 0.01
image_mode: ${oc.select:train_dataset.image_mode,L}
istrain: false
ispreload: false
````

</details>

<details>
<summary><code>configs/val_dataset/hci_real2s.yaml</code></summary>

````yaml
_recursive_: true

defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real2_S: real

real2_S:
  rootpath: ${paths.real2_S}
  name: real2_S
````

</details>

<details>
<summary><code>configs/val_dataset/hci_real81_pointboard.yaml</code></summary>

````yaml
_recursive_: true

defaults:
  - /val_dataset@hci: hci
  - /val_dataset@real2_S: real_dense9x9
  - /val_dataset@pointboard: real_dense9x9

real2_S:
  rootpath: ${paths.real81_20251222_S}
  source_viewspos: &dense9x9_viewspos
    [[-4, -4], [-4, -3], [-4, -2], [-4, -1], [-4, 0], [-4, 1], [-4, 2], [-4, 3], [-4, 4],
     [-3, -4], [-3, -3], [-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-3, 3], [-3, 4],
     [-2, -4], [-2, -3], [-2, -2], [-2, -1], [-2, 0], [-2, 1], [-2, 2], [-2, 3], [-2, 4],
     [-1, -4], [-1, -3], [-1, -2], [-1, -1], [-1, 0], [-1, 1], [-1, 2], [-1, 3], [-1, 4],
     [0, -4], [0, -3], [0, -2], [0, -1], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4],
     [1, -4], [1, -3], [1, -2], [1, -1], [1, 0], [1, 1], [1, 2], [1, 3], [1, 4],
     [2, -4], [2, -3], [2, -2], [2, -1], [2, 0], [2, 1], [2, 2], [2, 3], [2, 4],
     [3, -4], [3, -3], [3, -2], [3, -1], [3, 0], [3, 1], [3, 2], [3, 3], [3, 4],
     [4, -4], [4, -3], [4, -2], [4, -1], [4, 0], [4, 1], [4, 2], [4, 3], [4, 4]]
  expected_view_count: 81
  name: real2_S

pointboard:
  rootpath: ${paths.real81_20251222_pointboard}
  source_viewspos: *dense9x9_viewspos
  expected_view_count: 81
  name: pointboard
````

</details>

<details>
<summary><code>configs/val_dataset/inria.yaml</code></summary>

````yaml
_target_: dataset.urbanLF.InriaLFDataset
rootpath: ${paths.inria}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: false
randomdisp: false
randomview: false
randomresize_aug: false
randomnoise: false
randomblur: false
noise_fwc: 10000
noise_std: 0.01
image_mode: "L"
istrain: false
ispreload: false
````

</details>

<details>
<summary><code>configs/val_dataset/mono.yaml</code></summary>

````yaml
defaults:
  - mono_dataset: fly
_target_: dataset.monosynthetic.MonoSyntheticDataset
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomdispoffset: false
randomnoise: false
noise_fwc: 10000
noise_std: 0.01
pad: 'noise'
interp_method: 'linear'
````

</details>

<details>
<summary><code>configs/val_dataset/mono_dataset/fly.yaml</code></summary>

````yaml
_target_: dataset.flyingthings3d.FlyingClean
rootpath: ${paths.fly}
cropsize: ${cropsize}
disparity_scale: 50
````

</details>

<details>
<summary><code>configs/val_dataset/mono_dataset/hci_mono.yaml</code></summary>

````yaml
_target_: dataset.synthetic_hci_dataset.HCI_MonoDepthDataset
rootpath: ${paths.hci_mono}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
randomrotaug: false
randomcrop: false
````

</details>

<details>
<summary><code>configs/val_dataset/real.yaml</code></summary>

````yaml
_target_: dataset.real_meta_dataset.RealMetaDataset
rootpath: ${paths.real}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
file_suffix: "interp"
downsample_factor: ${resize_factor}
istrain: false
ispreload: false
````

</details>

<details>
<summary><code>configs/val_dataset/real_766.yaml</code></summary>

````yaml
_target_: dataset.real_meta_dataset.Real766Dataset
rootpath: ${paths.real_766}
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
file_suffix: "interp"
downsample_factor: ${resize_factor}
istrain: false
ispreload: false
````

</details>

<details>
<summary><code>configs/val_dataset/real_combined.yaml</code></summary>

````yaml

_recursive_: true

defaults:
  - /val_dataset@real_S: real
  - /val_dataset@real_M: real
  - /val_dataset@real_SC1: real
  - /val_dataset@real_MC1: real
  - /val_dataset@real2_S: real
  - /val_dataset@real2_M: real
  - /val_dataset@real2_SC1: real
  - /val_dataset@real2_SB: real
  - /val_dataset@real2_MB: real
  - /val_dataset@real2_SBC1: real

# Real 20251031
real_S:
  rootpath: ${paths.real_20251031_S}
  name: real_S
real_M:
  rootpath: ${paths.real_20251031_M}
  name: real_M
real_SC1:
  rootpath: ${paths.real_20251031_SC1}
  name: real_SC1
real_MC1:
  rootpath: ${paths.real_20251031_MC1}
  name: real_MC1

# Real 20251222
real2_S:
  rootpath: ${paths.real2_S}
  name: real2_S
real2_M:
  rootpath: ${paths.real2_M}
  name: real2_M
real2_SC1:
  rootpath: ${paths.real2_SC1}
  name: real2_SC1
real2_SB:
  rootpath: ${paths.real2_SB}
  name: real2_SB
real2_MB:
  rootpath: ${paths.real2_MB}
  name: real2_MB
real2_SBC1:
  rootpath: ${paths.real2_SBC1}
  name: real2_SBC1
````

</details>

<details>
<summary><code>configs/val_dataset/real_dense9x9.yaml</code></summary>

````yaml
_target_: dataset.real_meta_dataset.RealMetaDataset
rootpath: null
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
source_viewspos: ${viewspos}
expected_view_count: 81
randomrotaug: false
file_suffix: "interp"
downsample_factor: ${resize_factor}
istrain: false
ispreload: false
````

</details>

<details>
<summary><code>configs/val_dataset/urban_total.yaml</code></summary>

````yaml
_target_: dataset.urbanLF.UrbanLFDataset
rootpath: ${paths.urban_root}
split: all
cropsize: ${cropsize}
mindisp: ${mindisp}
maxdisp: ${maxdisp}
viewspos: ${viewspos}
randomrotaug: false
randomcrop: false
randomdisp: false
randomview: false
randomresize_aug: false
randomnoise: false
randomblur: false
noise_fwc: 10000
noise_std: 0.01
image_mode: "L"
istrain: false
ispreload: false
````

</details>

<details>
<summary><code>scripts/distill_codex_rollouts.py</code></summary>

````python
#!/usr/bin/env python3
"""Distill Codex rollout JSONL files into reusable knowledge cards."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EVENT_USER = "event_msg"
RESPONSE_ITEM = "response_item"


ERROR_PATTERNS = (
    "Traceback",
    "Error:",
    "ERROR",
    "Exception",
    "ModuleNotFoundError",
    "FileNotFoundError",
    "No such file",
    "not found",
    "Permission denied",
    "CUDA out of memory",
    "RuntimeError",
    "ValueError",
    "ImportError",
    "Killed",
    "Command failed",
    "报错",
    "失败",
    "错误",
)

STOP_USER_PREFIXES = (
    "# AGENTS.md instructions",
    "<environment_context>",
    "<skill>",
)


TAG_KEYWORDS = {
    "lfdisp": ("LFdisp", "light field", "光场", "HCI", "INRIA"),
    "debugging": ("报错", "Traceback", "Error", "修复", "debug", "排查", "失败"),
    "training": ("train", "训练", "ckpt", "checkpoint", "tensorboard", "epoch", "step"),
    "evaluation": ("eval", "metric", "MAE", "MSE", "BP", "评估", "验证"),
    "dataset": ("dataset", "数据", "loader", "dataloader", "Hypersim", "IRS", "FSD"),
    "augmentation": ("augment", "augmentation", "Specular", "Residual", "tonemap", "mask"),
    "rendering": ("render", "渲染", "views", "view", "depth", "normal", "disparity"),
    "config": ("config", "yaml", "Hydra", "路径", "参数", "preset"),
    "refactor": ("refactor", "重构", "整理", "抽象", "统一"),
    "analysis": ("分析", "对比", "解释", "原因", "why", "review"),
    "docs": ("文档", "README", "wiki", "report", "总结", "说明"),
    "tooling": ("script", "脚本", "CLI", "命令", "conda", "环境"),
}


@dataclass
class CommandRecord:
    call_id: str
    cmd: str
    timestamp: str
    output: str = ""


@dataclass
class PatchRecord:
    timestamp: str
    files: list[str] = field(default_factory=list)
    status: str = ""
    snippet: str = ""


@dataclass
class SessionData:
    path: Path
    session_id: str = "unknown"
    timestamps: list[str] = field(default_factory=list)
    cwd: str = "unknown"
    model: str = "unknown"
    user_messages: list[tuple[str, str]] = field(default_factory=list)
    assistant_messages: list[tuple[str, str]] = field(default_factory=list)
    commands: dict[str, CommandRecord] = field(default_factory=dict)
    patches: list[PatchRecord] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    files_seen: Counter[str] = field(default_factory=Counter)
    raw_text_for_tags: list[str] = field(default_factory=list)
    thread_name: str = "unknown"


def extract_user_request(text: str) -> str:
    """Extract the user's real request from IDE wrapper text when present."""
    marker = "## My request for Codex:"
    if marker in text:
        text = text.split(marker, 1)[1]
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def is_low_signal_request(text: str) -> bool:
    stripped = extract_user_request(text).strip()
    if not stripped:
        return True
    if re.fullmatch(r"\[\$[a-zA-Z0-9_-]+\]\([^)]+\)\s*", stripped):
        return True
    if stripped in {"继续", "确认", "没问题", "可以", "可以的", "ok", "OK", "好", "行"}:
        return True
    return False


def substantive_user_messages(data: SessionData) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for idx, (ts, msg) in enumerate(data.user_messages, start=1):
        if not is_low_signal_request(msg):
            out.append((idx, ts, extract_user_request(msg)))
    return out


def parse_timestamp(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def yaml_scalar(value: Any) -> str:
    text = str(value)
    if not text:
        return "unknown"
    if re.fullmatch(r"[A-Za-z0-9_./:+\-]+", text):
        return text
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def content_text(payload: dict[str, Any]) -> str:
    content = payload.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    pieces: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        text = item.get("text") or item.get("input_text") or item.get("output_text")
        if isinstance(text, str):
            pieces.append(text)
    return "\n".join(pieces)


def is_injected_user_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    return any(stripped.startswith(prefix) for prefix in STOP_USER_PREFIXES)


def compact_text(text: str, limit: int = 420) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def block_quote(text: str, limit: int = 360) -> str:
    text = compact_text(text, limit)
    if not text:
        return "> unknown"
    return "\n".join(f"> {line}" for line in text.splitlines())


def fenced(text: str, lang: str = "", limit: int = 1200) -> str:
    body = text.strip()
    if len(body) > limit:
        body = body[: limit - 1].rstrip() + "…"
    return f"```{lang}\n{body}\n```"


def extract_command(arguments: str) -> str:
    try:
        data = json.loads(arguments)
    except json.JSONDecodeError:
        return compact_text(arguments, 240)
    cmd = data.get("cmd")
    if isinstance(cmd, str):
        return cmd
    return compact_text(arguments, 240)


def command_result(output: str) -> str:
    exit_code = "unknown"
    match = re.search(r"Process exited with code (-?\d+)", output)
    if match:
        exit_code = match.group(1)
    body = output.split("Output:", 1)[-1] if "Output:" in output else output
    lines = [ln.rstrip() for ln in body.strip().splitlines() if ln.strip()]
    interesting = lines[-6:]
    if not interesting:
        summary = "(无输出)"
    else:
        summary = " / ".join(compact_text(ln, 120) for ln in interesting)
    return f"exit={exit_code}; {summary}"


def command_exit_code(output: str) -> int | None:
    if not isinstance(output, str):
        output = json.dumps(output, ensure_ascii=False)
    match = re.search(r"Process exited with code (-?\d+)", output)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def looks_like_error_output(output: str) -> bool:
    if not isinstance(output, str):
        output = json.dumps(output, ensure_ascii=False)
    exit_code = command_exit_code(output)
    if exit_code is not None and exit_code != 0:
        return True
    return any(pat in output for pat in ERROR_PATTERNS)


def parse_patch(input_text: str, timestamp: str) -> PatchRecord:
    files: list[str] = []
    for line in input_text.splitlines():
        for prefix in ("*** Update File: ", "*** Add File: ", "*** Delete File: "):
            if line.startswith(prefix):
                files.append(line[len(prefix) :].strip())
    return PatchRecord(timestamp=timestamp, files=files, snippet=input_text[:1800])


def extract_output_files(text: str) -> list[str]:
    pattern = r"(?:(?:[./]|/home/)[A-Za-z0-9_@%+=:,./\-]+|[A-Za-z0-9_.\-]+/(?:[A-Za-z0-9_@%+=:,./\-]+))"
    matches = re.findall(pattern, text)
    kept: list[str] = []
    for item in matches:
        if any(item.endswith(ext) for ext in (".py", ".yaml", ".yml", ".md", ".json", ".jsonl", ".png", ".jpg", ".pth", ".pt", ".ckpt", ".sh", ".txt")):
            kept.append(item.rstrip(".,:;"))
    return kept


def parse_session(path: Path, index_names: dict[str, str]) -> SessionData:
    data = SessionData(path=path)
    rows = read_jsonl(path)
    pending_patch: PatchRecord | None = None

    for obj in rows:
        ts = obj.get("timestamp") or ""
        if ts:
            data.timestamps.append(ts)
        typ = obj.get("type")
        payload = obj.get("payload") or {}

        if typ == "session_meta":
            data.session_id = payload.get("id") or data.session_id
            data.cwd = payload.get("cwd") or data.cwd
        elif typ == "turn_context":
            data.cwd = payload.get("cwd") or data.cwd
            data.model = payload.get("model") or data.model
        elif typ == EVENT_USER and payload.get("type") == "user_message":
            msg = payload.get("message") or ""
            if not is_injected_user_text(msg):
                data.user_messages.append((ts, msg))
                data.raw_text_for_tags.append(extract_user_request(msg))
                for f in extract_output_files(msg):
                    data.files_seen[f] += 1
        elif typ == RESPONSE_ITEM:
            ptype = payload.get("type")
            if ptype == "message":
                role = payload.get("role")
                text = content_text(payload)
                if role == "assistant" and text.strip():
                    data.assistant_messages.append((ts, text))
                    data.raw_text_for_tags.append(text)
                    for f in extract_output_files(text):
                        data.files_seen[f] += 1
                elif role == "user" and text.strip() and not is_injected_user_text(text):
                    data.raw_text_for_tags.append(text)
            elif ptype == "function_call":
                name = payload.get("name")
                call_id = payload.get("call_id") or ""
                if name == "exec_command" and call_id:
                    data.commands[call_id] = CommandRecord(
                        call_id=call_id,
                        cmd=extract_command(payload.get("arguments") or ""),
                        timestamp=ts,
                    )
            elif ptype == "function_call_output":
                call_id = payload.get("call_id") or ""
                out = payload.get("output") or ""
                if call_id in data.commands:
                    data.commands[call_id].output = out
                    for f in extract_output_files(out):
                        data.files_seen[f] += 1
                if looks_like_error_output(out):
                    data.errors.append((ts, out))
            elif ptype == "custom_tool_call":
                name = payload.get("name")
                if name == "apply_patch":
                    pending_patch = parse_patch(payload.get("input") or "", ts)
                    data.patches.append(pending_patch)
                    for f in pending_patch.files:
                        data.files_seen[f] += 3
            elif ptype == "custom_tool_call_output":
                out = payload.get("output") or ""
                if pending_patch is not None and not pending_patch.status:
                    pending_patch.status = out
                if looks_like_error_output(out):
                    data.errors.append((ts, out))

    if data.session_id == "unknown":
        match = re.search(r"rollout-[^-]+T[^-]+-([0-9a-f\-]+)\.jsonl$", path.name)
        if match:
            data.session_id = match.group(1)
    data.thread_name = index_names.get(data.session_id, "unknown")
    return data


def first_last_datetimes(data: SessionData) -> tuple[datetime | None, datetime | None]:
    parsed = [dt for ts in data.timestamps if (dt := parse_timestamp(ts))]
    if not parsed:
        return None, None
    return min(parsed), max(parsed)


def duration_min(data: SessionData) -> int:
    first, last = first_last_datetimes(data)
    if first is None or last is None:
        return 0
    return max(0, round((last - first).total_seconds() / 60))


def session_date(data: SessionData) -> str:
    first, _ = first_last_datetimes(data)
    if first is None:
        return "unknown"
    return first.astimezone(timezone.utc).date().isoformat()


def repo_name(cwd: str) -> str:
    if cwd == "unknown":
        return "unknown"
    return Path(cwd).name or "unknown"


def effective_turn_count(data: SessionData) -> int:
    return len(data.user_messages)


def is_trivial(data: SessionData) -> tuple[bool, str]:
    real_turns = substantive_user_messages(data)
    if effective_turn_count(data) == 0:
        return True, "没有有效用户消息。"
    if not real_turns and not data.patches and not any(c.output for c in data.commands.values()):
        return True, "只有 skill/继续/确认等低信息消息，且没有可复用产出。"
    has_patch = bool(data.patches)
    has_commands = any(c.output for c in data.commands.values())
    assistant_chars = sum(len(text) for _, text in data.assistant_messages)
    final_text = data.assistant_messages[-1][1] if data.assistant_messages else ""
    substantial = has_patch or len(final_text) > 900 or len(data.commands) >= 4
    if not real_turns and not has_patch and not has_commands and assistant_chars < 2000:
        return True, "没有实质任务请求或落地产出。"
    if len(real_turns) < 3 and not substantial:
        return True, "有效来回少于 3 且没有可复用产出。"
    return False, ""


def choose_tags(data: SessionData) -> list[str]:
    text = "\n".join(data.raw_text_for_tags[:80])
    scores: Counter[str] = Counter()
    for tag, words in TAG_KEYWORDS.items():
        for word in words:
            if word.lower() in text.lower():
                scores[tag] += 1
    if data.patches:
        scores["refactor"] += 1
    if data.commands:
        scores["tooling"] += 1
    tags = [tag for tag, _ in scores.most_common(7)]
    if len(tags) < 3:
        for fallback in ("lfdisp", "analysis", "tooling"):
            if fallback not in tags:
                tags.append(fallback)
            if len(tags) >= 3:
                break
    return tags[:7]


def one_line(data: SessionData) -> str:
    title = data.thread_name if data.thread_name != "unknown" else ""
    if not title:
        real_turns = substantive_user_messages(data)
        if real_turns:
            title = compact_text(real_turns[0][2], 44)
        elif data.user_messages:
            title = compact_text(extract_user_request(data.user_messages[0][1]), 44)
    title = title.strip("「」\"' ")
    replacements = {
        "Explain model identity": "说明模型身份",
        "Add depth eval result saving": "保存深度评估结果",
        "Fix single-channel eval error": "修复单通道评估报错",
        "Review ECCV preamble": "审阅 ECCV 引言",
        "Generate depth-based COC composite": "生成基于深度的 COC 合成",
    }
    line = replacements.get(title, title or "unknown")
    line = re.sub(r"\s+", " ", line)
    return line[:30]


def objective_text(data: SessionData) -> str:
    bits: list[str] = []
    if data.thread_name != "unknown":
        bits.append(f"会话标题索引为 `{data.thread_name}`。")
    real_turns = substantive_user_messages(data)
    if real_turns:
        idx, ts, msg = real_turns[0]
        bits.append(f"首个实质用户请求（u{idx}, {ts or 'unknown'}）是：\n{block_quote(msg, 520)}")
    elif data.user_messages:
        ts, msg = data.user_messages[0]
        bits.append(f"首个有效用户请求（u1, {ts or 'unknown'}）是：\n{block_quote(extract_user_request(msg), 520)}")
    if len(real_turns) > 1:
        idx, ts, msg = real_turns[1]
        bits.append(f"后续关键约束/追问（u{idx}, {ts or 'unknown'}）：\n{block_quote(msg, 420)}")
    if not bits:
        bits.append("unknown")
    return "\n\n".join(bits)


def decision_items(data: SessionData) -> list[str]:
    finals = [text for _, text in data.assistant_messages[-4:]]
    joined = "\n".join(finals)
    decisions: list[str] = []
    patterns = [
        (r"(建议|推荐|优先|决定|选择|不要|不建议|改为|保持|采用)([^。\n]{5,120}[。]?)", "执行策略"),
        (r"(原因是|因为)([^。\n]{8,140}[。]?)", "原因判断"),
    ]
    for pat, title in patterns:
        for match in re.finditer(pat, joined):
            phrase = compact_text(match.group(0), 180)
            decisions.append(f"- **{title}**：{phrase}。原话依据：\n{block_quote(phrase, 220)}")
            if len(decisions) >= 4:
                return decisions
    for idx, ts, msg in substantive_user_messages(data):
        if len(decisions) >= 4:
            break
        if any(key in msg for key in ("先讨论", "别动手", "不改", "只保留", "必须", "不要", "PLEASE IMPLEMENT THIS PLAN")):
            quote = compact_text(msg, 260)
            decisions.append(
                f"- **用户限定执行边界**：按 u{idx} 的约束收窄行动范围；为什么：避免把讨论型请求误执行，或避免改到本轮明确排除的链路。原话依据：\n{block_quote(quote, 300)}"
            )
    if data.patches:
        files = ", ".join(sorted({f for p in data.patches for f in p.files})[:6])
        reason = "通过 `apply_patch` 修改文件，说明该会话从讨论进入了代码落地。"
        quote = substantive_user_messages(data)[-1][2] if substantive_user_messages(data) else "unknown"
        decisions.append(f"- **落地为文件改动**：修改 `{files or 'unknown'}`；为什么：{reason} 原话依据：\n{block_quote(quote, 260)}")
    return decisions


def done_items(data: SessionData) -> list[str]:
    items: list[str] = []
    file_to_actions: dict[str, list[str]] = defaultdict(list)
    for patch in data.patches:
        for f in patch.files:
            file_to_actions[f].append("通过 patch 修改")
    for f, actions in sorted(file_to_actions.items()):
        items.append(f"- 改动的文件 / 创建的文件：`{f}` — {'；'.join(sorted(set(actions)))}。")

    commands = [cmd for cmd in data.commands.values() if cmd.output]
    important_cmds = []
    for cmd in commands:
        if any(key in cmd.cmd for key in ("pytest", "python", "conda", "git ", "rg ", "find ", "ls ", "nvidia-smi", "tensorboard", "train", "eval")):
            important_cmds.append(cmd)
    for cmd in important_cmds[:8]:
        items.append(f"- 跑通的命令 / 验证过的事实：`{cmd.cmd}` → {command_result(cmd.output)}")

    if data.patches:
        snippet_patch = next((p for p in data.patches if p.snippet), None)
        if snippet_patch:
            core_lines = []
            for line in snippet_patch.snippet.splitlines():
                if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                    core_lines.append(line)
                if len(core_lines) >= 20:
                    break
            if core_lines:
                items.append("- 写出的代码片段值得留存的：\n" + fenced("\n".join(core_lines), "diff", 1400))

    return items


def gotcha_sections(data: SessionData) -> list[str]:
    sections: list[str] = []
    seen: set[str] = set()
    for ts, err in data.errors:
        body = err.split("Output:", 1)[-1] if "Output:" in err else err
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        chosen = ""
        for line in lines:
            if any(pat in line for pat in ERROR_PATTERNS):
                chosen = line
                break
        if not chosen and lines:
            chosen = lines[-1]
        key = chosen[:120]
        if not chosen or key in seen:
            continue
        seen.add(key)
        sections.append(
            "### " + compact_text(chosen, 36) + "\n"
            f"- **现象**：{block_quote(chosen, 260)}\n"
            "- **根因**：unknown\n"
            "- **修法**：unknown\n"
            "- **预防**：下次把该报错原文保留到会话卡片中，并优先定位触发命令。"
        )
        if len(sections) >= 4:
            break
    return sections


def open_threads(data: SessionData) -> list[str]:
    final = data.assistant_messages[-1][1] if data.assistant_messages else ""
    lines = []
    for line in final.splitlines():
        stripped = line.strip("-* 0123456789.\t")
        if any(key in stripped for key in ("下一步", "还", "未", "TODO", "待", "可以继续", "建议")):
            if 8 <= len(stripped) <= 180:
                lines.append(f"- [ ] {stripped}")
    dedup = []
    seen = set()
    for line in lines:
        if line not in seen:
            seen.add(line)
            dedup.append(line)
    return dedup[:5]


def reusable_items(data: SessionData) -> list[str]:
    items: list[str] = []
    commands = [c.cmd for c in data.commands.values() if c.output]
    for cmd in commands:
        if any(key in cmd for key in ("rg ", "find ", "jq", "python", "conda", "git ")):
            items.append(f"- 命令片段：`{cmd}`")
        if len(items) >= 8:
            break
    top_files = [f for f, _ in data.files_seen.most_common(8)]
    for f in top_files[:5]:
        items.append(f"- 可复用路径：`{f}`")
    return items


def meta_items(data: SessionData) -> list[str]:
    items: list[str] = []
    if data.errors:
        items.append("- 这次 Agent 遇到过命令/运行错误；复盘时应先保留触发命令和完整报错，再写结论。")
    if len(data.commands) > 40:
        items.append("- 工具调用较多；如果重来，前置 prompt 可要求先列最小验证路径，减少探索噪声。")
    return items


def load_index_names(index_path: Path | None) -> dict[str, str]:
    if index_path is None or not index_path.exists():
        return {}
    out: dict[str, str] = {}
    with index_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = obj.get("id")
            name = obj.get("thread_name")
            if sid and name:
                out[sid] = name
    return out


def card_filename(data: SessionData) -> str:
    date = session_date(data)
    sid = data.session_id[:8] if data.session_id != "unknown" else "unknown"
    slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "-", one_line(data)).strip("-")
    if not slug:
        slug = "session"
    return f"{date}-{sid}-{slug[:36]}.md"


def render_card(data: SessionData) -> str:
    trivial, reason = is_trivial(data)
    date = session_date(data)
    duration = duration_min(data)
    turn_count = effective_turn_count(data)
    tags = choose_tags(data)
    line = one_line(data)
    if trivial:
        return (
            "---\n"
            f"session_id: {yaml_scalar(data.session_id)}\n"
            f"date: {yaml_scalar(date)}\n"
            f"duration_min: {duration}\n"
            f"cwd: {yaml_scalar(data.cwd)}\n"
            f"repo_or_project: {yaml_scalar(repo_name(data.cwd))}\n"
            f"model: {yaml_scalar(data.model)}\n"
            f"turn_count: {turn_count}\n"
            "triviality: true\n"
            f"reason: {yaml_scalar(reason)}\n"
            "---\n"
        )

    out: list[str] = []
    out.extend(
        [
            "---",
            f"session_id: {yaml_scalar(data.session_id)}",
            f"date: {yaml_scalar(date)}",
            f"duration_min: {duration}",
            f"cwd: {yaml_scalar(data.cwd)}",
            f"repo_or_project: {yaml_scalar(repo_name(data.cwd))}",
            f"model: {yaml_scalar(data.model)}",
            f"turn_count: {turn_count}",
            "triviality: false",
            "tags: [" + ", ".join(tags) + "]",
            f"one_line: {yaml_scalar(line)}",
            "---",
            "",
            "## 1. 目标与背景",
            objective_text(data),
            "",
            "## 2. 关键决策（Decisions）",
        ]
    )
    decisions = decision_items(data)
    out.extend(decisions if decisions else ["(无)"])
    out.extend(["", "## 3. 产出（What was done）"])
    done = done_items(data)
    out.extend(done if done else ["(无)"])
    out.extend(["", "## 4. 踩坑与教训（Gotchas）"])
    gotchas = gotcha_sections(data)
    out.extend(gotchas if gotchas else ["(无)"])
    out.extend(["", "## 5. 悬而未决（Open threads）"])
    opens = open_threads(data)
    out.extend(opens if opens else ["(无)"])
    out.extend(["", "## 6. 可复用知识（Reusable）"])
    reusable = reusable_items(data)
    out.extend(reusable if reusable else ["(无)"])
    meta = meta_items(data)
    out.extend(["", "## 7. 元反思（Meta，可选）"])
    out.extend(meta if meta else ["(无)"])
    out.append("")
    return "\n".join(out)


def write_index(cards: list[tuple[SessionData, Path]], out_dir: Path) -> None:
    lines = ["# Codex Rollout Cards", ""]
    for data, rel in sorted(cards, key=lambda x: (session_date(x[0]), x[0].session_id)):
        trivial, _ = is_trivial(data)
        status = "trivial" if trivial else "card"
        lines.append(
            f"- `{session_date(data)}` `{data.session_id}` `{status}` "
            f"[{one_line(data)}]({rel.as_posix()})"
        )
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=Path)
    args = parser.parse_args()

    index_names = load_index_names(args.index)
    cards_dir = args.out / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    rollouts = sorted(args.sessions.rglob("rollout-*.jsonl"))
    written: list[tuple[SessionData, Path]] = []
    summary: list[dict[str, Any]] = []
    for rollout in rollouts:
        data = parse_session(rollout, index_names)
        filename = card_filename(data)
        card_path = cards_dir / filename
        card_path.write_text(render_card(data), encoding="utf-8")
        rel = Path("cards") / filename
        written.append((data, rel))
        trivial, reason = is_trivial(data)
        summary.append(
            {
                "session_id": data.session_id,
                "source": str(rollout),
                "card": str(rel),
                "date": session_date(data),
                "duration_min": duration_min(data),
                "cwd": data.cwd,
                "model": data.model,
                "turn_count": effective_turn_count(data),
                "triviality": trivial,
                "trivial_reason": reason,
                "thread_name": data.thread_name,
                "one_line": one_line(data),
                "patch_count": len(data.patches),
                "command_count": len(data.commands),
                "error_count": len(data.errors),
            }
        )

    write_index(written, args.out)
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(written)} cards to {args.out}")


if __name__ == "__main__":
    main()
````

</details>

<details>
<summary><code>scripts/eval.sh</code></summary>

````bash
#!/bin/bash
# 批量评估脚本：评估 PATCH_ABLATION 下的 version_0 到 version_11

BASE_DIR="/mnt/data1/LFdisp/exps/HCI"
EVAL_CONFIG="full_mesh"  # 评估配置名称，对应 configs/evaluation/full_mesh.yaml
DEVICE=0

for i in {0..1}; do
    LOGS_DIR="${BASE_DIR}/version_${i}"

    if [ ! -d "$LOGS_DIR" ]; then
        echo "跳过 version_${i}（目录不存在）"
        continue
    fi

    echo "=========================================="
    echo "开始评估 version_${i}"
    echo "=========================================="

    python src/eval.py \
        --logs_dir "$LOGS_DIR" \
        --eval_config "$EVAL_CONFIG" \
        --checkpoint best \
        --device $DEVICE \
        --force

    echo "version_${i} 评估完成"
    echo ""
done

echo "所有版本评估完成！"

BASE_DIR="/mnt/data1/LFdisp/exps/DC_ABLATION"
EVAL_CONFIG="full_mesh"  # 评估配置名称，对应 configs/evaluation/full_mesh.yaml
DEVICE=0

for i in {0..1}; do
    LOGS_DIR="${BASE_DIR}/version_${i}"

    if [ ! -d "$LOGS_DIR" ]; then
        echo "跳过 version_${i}（目录不存在）"
        continue
    fi

    echo "=========================================="
    echo "开始评估 version_${i}"
    echo "=========================================="

    python src/eval.py \
        --logs_dir "$LOGS_DIR" \
        --eval_config "$EVAL_CONFIG" \
        --checkpoint best \
        --device $DEVICE \
        --force

    echo "version_${i} 评估完成"
    echo ""
done

echo "所有版本评估完成！"

BASE_DIR="/mnt/data1/LFdisp/exps/AUG_ABLATION"
EVAL_CONFIG="full_mesh"  # 评估配置名称，对应 configs/evaluation/full_mesh.yaml
DEVICE=0

for i in {0..4}; do
    LOGS_DIR="${BASE_DIR}/version_${i}"

    if [ ! -d "$LOGS_DIR" ]; then
        echo "跳过 version_${i}（目录不存在）"
        continue
    fi

    echo "=========================================="
    echo "开始评估 version_${i}"
    echo "=========================================="

    python src/eval.py \
        --logs_dir "$LOGS_DIR" \
        --eval_config "$EVAL_CONFIG" \
        --checkpoint best \
        --device $DEVICE \
        --force

    echo "version_${i} 评估完成"
    echo ""
done

echo "所有版本评估完成！"

BASE_DIR="/mnt/data1/LFdisp/exps/BS_ABLATION"
EVAL_CONFIG="full_mesh"  # 评估配置名称，对应 configs/evaluation/full_mesh.yaml
DEVICE=0

for i in {0..6}; do
    LOGS_DIR="${BASE_DIR}/version_${i}"

    if [ ! -d "$LOGS_DIR" ]; then
        echo "跳过 version_${i}（目录不存在）"
        continue
    fi

    echo "=========================================="
    echo "开始评估 version_${i}"
    echo "=========================================="

    python src/eval.py \
        --logs_dir "$LOGS_DIR" \
        --eval_config "$EVAL_CONFIG" \
        --checkpoint best \
        --device $DEVICE \
        --force

    echo "version_${i} 评估完成"
    echo ""
done

echo "所有版本评估完成！"
````

</details>

<details>
<summary><code>scripts/eval_opal_hci_inria.py</code></summary>

````python
#!/usr/bin/env python3
"""Evaluate OPAL checkpoints on the HCI4 and INRIA4 scene subsets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPAL_ROOT = Path("/home/caozx/backup_caozx/OPAL")
DEFAULT_HCI_ROOT = Path("/home/disk2/hci")
DEFAULT_INRIA_ROOT = Path("/home/disk2/inrialf/DLFD")
DEFAULT_OUT_DIR = Path("/home/disk1/LFdisp/results/opal_hci_inria_4scene")

HCI4 = ("boxes", "cotton", "dino", "sideboard")
INRIA4 = ("Flying_dice_dense", "Furniture_dense", "Pinenuts_blue_dense", "Toy_friends_dense")


@dataclass(frozen=True)
class WeightSpec:
    name: str
    ckpt: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opal_root", type=Path, default=DEFAULT_OPAL_ROOT)
    parser.add_argument("--hci_root", type=Path, default=DEFAULT_HCI_ROOT)
    parser.add_argument("--inria_root", type=Path, default=DEFAULT_INRIA_ROOT)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_npz", action="store_true", default=True)
    return parser.parse_args()


def import_opal_model(opal_root: Path):
    sys.path.insert(0, str(opal_root))
    from model.model_OPENet import Unsup27_16_16  # type: ignore

    return Unsup27_16_16


def make_opt() -> SimpleNamespace:
    return SimpleNamespace(
        input_c=3,
        use_views=9,
        grad_v=5,
    )


def load_model(model_cls, ckpt: Path, device: torch.device) -> torch.nn.Module:
    net = model_cls(make_opt(), device, is_train=False).to(device)
    state = torch.load(ckpt, map_location="cpu")
    if hasattr(state, "_metadata"):
        del state._metadata
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


def read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        identifier = f.readline().decode("utf-8").rstrip()
        if identifier != "Pf":
            raise ValueError(f"Expected Pf PFM, got {identifier!r} in {path}")
        line = f.readline().decode("utf-8").rstrip()
        while line.startswith("#"):
            line = f.readline().decode("utf-8").rstrip()
        width, height = [int(x) for x in line.split()]
        scale = float(f.readline().decode("utf-8").rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, f"{endian}f").reshape(height, width)
    return np.flipud(data).astype(np.float32) * abs(scale)


def load_rgb(path: Path) -> torch.Tensor:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.transpose(rgb, (2, 0, 1)).copy()).float()


def load_hci_scene(scene_dir: Path) -> tuple[list[torch.Tensor], np.ndarray]:
    grid = [[None for _ in range(9)] for _ in range(9)]
    for idx in range(81):
        u, v = divmod(idx, 9)
        grid[u][v] = load_rgb(scene_dir / f"input_Cam{idx:03d}.png")
    gt = read_pfm(scene_dir / "gt_disp_lowres.pfm")
    return build_opal_inputs(grid), gt


def load_inria_scene(scene_dir: Path) -> tuple[list[torch.Tensor], np.ndarray]:
    grid = [[None for _ in range(9)] for _ in range(9)]
    for u in range(9):
        for v in range(9):
            grid[u][v] = load_rgb(scene_dir / f"lf_{u + 1}_{v + 1}.png")
    gt = np.load(scene_dir / "disparity_5_5.npy").astype(np.float32)
    return build_opal_inputs(grid), gt


def build_opal_inputs(grid: list[list[torch.Tensor | None]]) -> list[torch.Tensor]:
    center = 4
    out: list[torch.Tensor] = []
    for j in range(9):
        out.append(grid[center][j])
    for j in range(9):
        out.append(grid[j][center])
    for j in range(9):
        out.append(grid[j][j])
    for j in range(9):
        out.append(grid[j][8 - j])
    if any(x is None for x in out):
        raise RuntimeError("Missing LF view while building OPAL inputs")
    return [x.unsqueeze(0) for x in out if x is not None]


def crop_array(arr: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return arr
    return arr[border:-border, border:-border]


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float | int]:
    mask = np.isfinite(pred) & np.isfinite(gt)
    n = int(mask.sum())
    if n == 0:
        return {"valid_pixels": 0, "mae_x100": math.nan, "mse_x100": math.nan, "bp07_pct": math.nan}
    err = pred[mask].astype(np.float64) - gt[mask].astype(np.float64)
    abs_err = np.abs(err)
    return {
        "valid_pixels": n,
        "mae_x100": float(abs_err.mean() * 100.0),
        "mse_x100": float(np.mean(err * err) * 100.0),
        "bp07_pct": float(np.mean(abs_err > 0.07) * 100.0),
    }


def flatten(prefix: str, metrics: dict[str, float | int]) -> dict[str, float | int]:
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def eval_scene(
    net: torch.nn.Module,
    device: torch.device,
    method: str,
    dataset: str,
    scene: str,
    root: Path,
    out_dir: Path,
    save_npz: bool,
) -> dict[str, float | int | str]:
    if dataset == "hci":
        inputs, gt = load_hci_scene(root / scene)
    elif dataset == "inria":
        inputs, gt = load_inria_scene(root / scene)
    else:
        raise ValueError(dataset)

    inputs_gpu = [x.to(device, non_blocking=True) for x in inputs]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        pred, _ = net(inputs_gpu)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime = time.perf_counter() - start

    pred_np = pred[0, 0].detach().cpu().numpy().astype(np.float32)
    row: dict[str, float | int | str] = {
        "method": method,
        "dataset": dataset,
        "scene": scene,
        "height": int(gt.shape[0]),
        "width": int(gt.shape[1]),
        "runtime_sec": float(runtime),
        "pred_min": float(np.nanmin(pred_np)),
        "pred_max": float(np.nanmax(pred_np)),
        "pred_mean": float(np.nanmean(pred_np)),
        "gt_min": float(np.nanmin(gt)),
        "gt_max": float(np.nanmax(gt)),
        "gt_mean": float(np.nanmean(gt)),
    }
    row.update(flatten("full", compute_metrics(pred_np, gt)))
    if dataset == "hci":
        row.update(flatten("crop15", compute_metrics(crop_array(pred_np, 15), crop_array(gt, 15))))

    if save_npz:
        pred_dir = out_dir / "predictions" / method / dataset
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_dir / f"{scene}.npz", pred_disp=pred_np, gt_disp=gt)

    del inputs_gpu, pred
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def average_rows(rows: list[dict[str, float | int | str]], method: str, dataset: str, prefix: str) -> dict:
    subset = [r for r in rows if r["method"] == method and r["dataset"] == dataset]
    out = {"method": method, "dataset": dataset, "metric_prefix": prefix, "num_scenes": len(subset)}
    for key in ("mae_x100", "mse_x100", "bp07_pct"):
        vals = [float(r[f"{prefix}_{key}"]) for r in subset]
        out[key] = float(np.mean(vals)) if vals else math.nan
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    weights = (
        WeightSpec(
            "OPAL_2025-11-13-14-41_latest",
            args.opal_root / "checkpoints/OPENet/2025-11-13-14-41/latest_net_EPI.pth",
        ),
        WeightSpec(
            "OPAL_2025-11-18-19-54_latest",
            args.opal_root / "checkpoints/OPENet/2025-11-18-19-54/latest_net_EPI.pth",
        ),
    )

    model_cls = import_opal_model(args.opal_root)
    rows: list[dict[str, float | int | str]] = []
    for weight in weights:
        print(f"Loading {weight.name}: {weight.ckpt}", flush=True)
        net = load_model(model_cls, weight.ckpt, device)
        for dataset, root, scenes in (
            ("hci", args.hci_root, HCI4),
            ("inria", args.inria_root, INRIA4),
        ):
            for scene in scenes:
                print(f"[{weight.name}] {dataset}/{scene}", flush=True)
                row = eval_scene(net, device, weight.name, dataset, scene, root, args.out_dir, args.save_npz)
                rows.append(row)
                print(
                    f"  full MSEx100={row['full_mse_x100']:.4f} BP07={row['full_bp07_pct']:.4f}",
                    flush=True,
                )
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = []
    for weight in weights:
        for dataset in ("hci", "inria"):
            summary.append(average_rows(rows, weight.name, dataset, "full"))
            if dataset == "hci":
                summary.append(average_rows(rows, weight.name, dataset, "crop15"))

    write_csv(args.out_dir / "per_scene_metrics.csv", rows)
    write_csv(args.out_dir / "summary.csv", summary)
    (args.out_dir / "per_scene_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
````

</details>

<details>
<summary><code>scripts/run.sh</code></summary>

````bash
#!/bin/bash

# GPU 自动检测和训练脚本
# 在下面的配置区域添加你的训练命令和需要的GPU数量

set -e

cd "$(dirname "$0")/.."

# Make tmux logs appear promptly and keep matplotlib caches off the repo tree.
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER}}"
unset PROMPT_COMMAND
mkdir -p "$MPLCONFIGDIR"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    echo "错误: 找不到 conda.sh"
    exit 1
fi

conda activate LFdisp

# ==================== 配置区域 ====================
# 在这里添加你的训练命令，格式: "命令|需要的GPU数量"
# 多个命令用空格分隔，脚本会按顺序检查并执行第一个找到空闲GPU的命令

TRAIN_JOBS=(
# --- V6RealFT version_3 candidate: same as V6RealFT/version_2, only init changes to V6Pretrain/version_2 downsample=4 last.ckpt ---
"python src/train.py experiments=view81_fullres_ft model=dispnetv6_ms loss=l1_wn_real_labeled name=V6RealFT ckpt_path=/home/disk1/LFdisp/exps/V6Pretrain/version_2/checkpoints/last.ckpt cropsize=[768,1024] training.batchsize=4 training.accumulate_grad_batches=1 training.max_steps=12000 training.val_check_interval=1200 train_dataset.mono_datasets.hypersim.weight=0.4234525865213901 train_dataset.mono_datasets.fsd.weight=0.27654741347860984 train_dataset.mono_datasets.irs.weight=0.0 train_dataset.mono_datasets.tartanair.weight=0.0 train_dataset.mono_datasets.vkitti2.weight=0.0 train_dataset.mono_datasets.hypersim.randomresize=false train_dataset.mono_datasets.fsd.randomresize=false train_dataset.mono_datasets.hypersim.ensure_min_crop_size=false train_dataset.mono_datasets.fsd.ensure_min_crop_size=false train_dataset.datasets.hci.weight=0.0 train_dataset.datasets.inria.weight=0.0 train_dataset.datasets.urban.weight=0.0 train_dataset.datasets.real_S.weight=0.03935767707875055 train_dataset.datasets.real_S.name=real_labeled train_dataset.datasets.real_SC1.weight=0.061847778266608 train_dataset.datasets.real_SC1.name=real_labeled train_dataset.datasets.real2_S.weight=0.04498020237571491 train_dataset.datasets.real2_S.name=real_labeled train_dataset.datasets.real2_SC1.weight=0.04498020237571491 train_dataset.datasets.real2_SC1.name=real_labeled train_dataset.datasets.pointboard.weight=0.04883413990321162 train_dataset.datasets.pointboard.name=real_labeled train_dataset.datasets.real_M.weight=0.0 train_dataset.datasets.real_MC1.weight=0.0 train_dataset.datasets.real2_M.weight=0.0 train_dataset.datasets.real2_MC1.weight=0.0 train_dataset.datasets.real2_SB.weight=0.03777777777777778 train_dataset.datasets.real2_SB.name=real_photo train_dataset.datasets.real2_MB.weight=0.0 train_dataset.datasets.real2_SBC1.weight=0.02222222222222222 train_dataset.datasets.real2_SBC1.name=real_photo train_dataset.datasets.real2_MBC1.weight=0.0 loss.real_labeled.disp.photo.occ_mode=visibility loss.real_labeled.disp.photo.weight=5.0 loss.real_labeled.disp.photo.erode_pixels=5 loss.real_labeled.disp.l1.weight=1.0 loss.real_labeled.disp.l1.erode_pixels=5 loss.real_labeled.disp.weighted_normal.weight=2.0 loss.real_labeled.disp.weighted_normal.erode_pixels=5 loss.real_photo.disp.photo.occ_mode=visibility loss.real_photo.disp.photo.weight=5.0 loss.real_photo.disp.photo.erode_pixels=5|4"

# --- SRMono version_2: HCI highres-only SR probe, LR patch 128, train backbone + SR head ---
# "python src/train.py experiments=sr_hci resume=version_2 ckpt_path=/home/disk1/LFdisp/exps/SRMono/version_1/checkpoints/last.ckpt|4"

# --- V5View81FullRes version_10: v9-only LF blob ablation, PB-v9 init, no M-series real, eroded real WN ---
# "python src/train.py experiments=view81_fullres loss=l1_wn_real_labeled resume=version_10 ckpt_path=/home/disk1/LFdisp/exps/V5View81PB/version_9/checkpoints/last.ckpt training.max_steps=12000 training.batchsize=4 training.accumulate_grad_batches=1 gpuaug.random_lf_blob=true loss.real_labeled.disp.weighted_normal.erode_pixels=5 train_dataset.mono_datasets.hypersim.weight=0.4839458131673031 train_dataset.mono_datasets.fsd.weight=0.3160541868326969 train_dataset.mono_datasets.irs.weight=0.0 train_dataset.mono_datasets.tartanair.weight=0.0 train_dataset.mono_datasets.vkitti2.weight=0.0 train_dataset.mono_datasets.hypersim.randomresize=false train_dataset.mono_datasets.fsd.randomresize=false train_dataset.mono_datasets.hypersim.ensure_min_crop_size=false train_dataset.mono_datasets.fsd.ensure_min_crop_size=false train_dataset.datasets.hci.weight=0.0 train_dataset.datasets.inria.weight=0.0 train_dataset.datasets.urban.weight=0.0 train_dataset.datasets.real_S.weight=0.019512195121951223 train_dataset.datasets.real_M.weight=0.0 train_dataset.datasets.real_SC1.weight=0.030894308943089432 train_dataset.datasets.real_MC1.weight=0.0 train_dataset.datasets.real2_S.weight=0.02276422764227642 train_dataset.datasets.real2_M.weight=0.0 train_dataset.datasets.real2_SC1.weight=0.02276422764227642 train_dataset.datasets.real2_MC1.weight=0.0 train_dataset.datasets.real2_SB.weight=0.027642276422764227 train_dataset.datasets.real2_MB.weight=0.0 train_dataset.datasets.real2_SBC1.weight=0.016260162601626018 train_dataset.datasets.real2_MBC1.weight=0.0 train_dataset.datasets.pointboard.weight=0.06016260162601626 train_dataset.datasets.pointboard.name=real_labeled|4"

# --- V5View81FullResFT version_1: load v8 last, full-res supervised real finetune + eroded MAGE ---
# "python src/train.py experiments=view81_fullres_ft 'loss.real_labeled.disp.ssi_mage={_target_:losses.loss.MultiScaleDerivativeLoss,scale:4,p_norm:1,order:1,ssi:true,erode_pixels:5,weight:2.0}'|8"

# --- V5View81FullResFT: load v8 last, full-res 768x1024 real S/SC + pointboard supervised finetune ---
# "python src/train.py experiments=view81_fullres_ft|8"

# --- V5View81PB: v2 9-view axial cross + labeled S/SC1/pointboard L1 on top of real photo loss ---
# "python src/train.py experiments=view81_real_l1|8"

# --- V5View81PB: 7x7 axial cross, 13 views, no blob ---
# "python src/train.py experiments=view81_real_l1 'viewspos=[[-3,0],[-2,0],[-1,0],[0,-3],[0,-2],[0,-1],[0,0],[0,1],[0,2],[0,3],[1,0],[2,0],[3,0]]' viewsnum=13 gpuaug.random_lf_blob=false|8"

# --- V5VisData version_6: RealFinetune, stronger real photometric loss (5.0) ---
# "python src/train.py experiments=dispnetv5_rgb_tartan_mix loss=l1_ssi_grad_real_labeled evaluation=real_nomesh train_dataset.mono_datasets.hypersim.weight=0.266 train_dataset.mono_datasets.irs.weight=0.368 train_dataset.mono_datasets.tartanair.weight=0.290 train_dataset.mono_datasets.vkitti2.weight=0.076 train_dataset.datasets.real_photo.weight=0.10 loss.real_photo.disp.photo.weight=5.0|8"

# --- V5VisData version_5: RealFinetune, mono concat-like mix + real photometric loss (0.2) ---
# "python src/train.py experiments=dispnetv5_rgb_tartan_mix loss=l1_ssi_grad_real_labeled evaluation=real_nomesh train_dataset.mono_datasets.hypersim.weight=0.266 train_dataset.mono_datasets.irs.weight=0.368 train_dataset.mono_datasets.tartanair.weight=0.290 train_dataset.mono_datasets.vkitti2.weight=0.076 train_dataset.datasets.real_photo.weight=0.10|8"

# --- V5VisData version_4: keep visibility + TartanAir, increase VKITTI2 weight to 0.20 ---
# "python src/train.py experiments=dispnetv5_rgb_tartan_mix evaluation=real_nomesh +train_dataset/mono_dataset@train_dataset.mono_datasets.vkitti2=vkitti2 train_dataset.mono_datasets.hypersim.weight=0.225 train_dataset.mono_datasets.irs.weight=0.225 train_dataset.mono_datasets.tartanair.weight=0.20 +train_dataset.mono_datasets.vkitti2.weight=0.20|8"

# --- V5 oracle mask fine-tune W1: load 96K anchor weights, train 16K fresh steps ---
# "python src/train.py experiments=dispnetv5_rgb_tartan_mix loss=l1_ssi_grad_mask_oracle name=V5Oracle ckpt_path=/home/disk1/LFdisp/exps/V5Mix_RGB/version_1/checkpoints/last-v1.ckpt training.max_steps=16000 optimizer.scratch_lr=1e-4 optimizer.warmup_ratio=0.05 train_dataset.mono_datasets.hypersim.weight=0.425 train_dataset.mono_datasets.irs.weight=0.425 train_dataset.mono_datasets.tartanair.weight=0.0|8"

# --- FullResGRU version_3: load v2 weights, add MAGE/MLGE, fresh optimizer ---
# "python src/train.py experiments=fullres_gru_ablation loss=fullres_gru_v3 name=FullResGRU ckpt_path=/home/disk1/LFdisp/exps/FullResGRU/version_2/checkpoints/best_v2.ckpt training.max_steps=12000 optimizer.scratch_lr=1e-4 optimizer.warmup_ratio=0.05|8"

# --- Dense 9x9 LF baselines for rebuttal (uncomment one when needed) ---
# "python src/train.py experiments=baseline_oacc_dense9x9|1"
# "python src/train.py experiments=baseline_esmnet_dense9x9|1"
# "python src/train.py experiments=baseline_planedistgdisp_dense9x9|1"

# --- Train AUG_AB_V2 on v9 baseline with DispNetV4 multi-scale encoder ---
# "python src/train.py experiments=hyper_residual model=dispnetv4_ms name=ResidualV2 training.max_steps=24000 train_dataset.random_residual_aug_ratio=1.0 model.out_dim=16 model.gru_iters=16 cropsize=[512,512] training.batchsize=8 resume=version_3|8"

# Previous reference commands:
# "python src/train.py experiments=hyper_residual model=dispnetv3_ms_concat8_stem3_full1 name=AUG_AB_V2 training.max_steps=24000 training.batchsize=2 train_dataset.random_residual_aug_ratio=0.5 model.out_dim=16 model.gru_iters=4|8"
# "python src/train.py experiments=hyper_residual name=AUG_AB_V2 training.max_steps=24000 train_dataset.random_residual_aug_ratio=0.5 model=dispnetv4 model.gru_iters=24 model.out_dim=8 checkpoint.save_top_k=10 ~model.cost_interp_method resume=version_10|8"
# "python src/train.py experiments=hyper_residual model=dispnetv3_ms_concat8_stem3_full1 name=AUG_AB_V2 training.max_steps=24000 training.batchsize=2 train_dataset.random_residual_aug_ratio=0.5 model.out_dim=16 model.gru_iters=24|8"
# "python src/train.py experiments=hyper_residual model=dispnetv3_ms_add name=AUG_AB_V2 training.max_steps=24000 training.batchsize=4 train_dataset.random_residual_aug_ratio=0.5|4"

# E2: V0 default aug setup + enable FSD in monomix, train to 48k
# "python src/train.py experiments=hyper_residual name=AUG_AB_V2 training.max_steps=48000 train_dataset.mono_datasets.fsd.weight=1.0|8"
)

# GPU内存使用率阈值（%），低于此值认为空闲
MEMORY_THRESHOLD=5

# 检查间隔（秒）。当前 V6Pretrain/version_2 约 1.44 it/s，剩余十余小时量级；
# 5 分钟轮询足够及时接力，同时避免反复读 checkpoint。
CHECK_INTERVAL=300

# Job preconditions.
V6_PRETRAIN_DS4_CKPT="/home/disk1/LFdisp/exps/V6Pretrain/version_2/checkpoints/last.ckpt"
V6_PRETRAIN_DS4_REQUIRED_STEP=96000

# ==================== 以下为脚本逻辑 ====================

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 检查 nvidia-smi 是否可用
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}错误: 未找到 nvidia-smi 命令${NC}"
    exit 1
fi

# 检查 bc 是否可用（用于计算）
if ! command -v bc &> /dev/null; then
    echo -e "${RED}错误: 未找到 bc 命令，请安装: apt-get install bc${NC}"
    exit 1
fi

# 获取GPU信息
get_gpu_info() {
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits
}

# 检查GPU是否空闲
is_gpu_free() {
    local mem_used=$1
    local mem_total=$2
    local mem_percent=$(echo "scale=2; $mem_used * 100 / $mem_total" | bc)

    if (( $(echo "$mem_percent < $MEMORY_THRESHOLD" | bc -l) )); then
        return 0  # GPU空闲
    else
        return 1  # GPU忙碌
    fi
}

# 查找空闲GPU
find_free_gpus() {
    local required=$1
    local free_gpus=()

    while IFS=',' read -r idx mem_used mem_total; do
        idx=$(echo "$idx" | xargs)
        mem_used=$(echo "$mem_used" | xargs)
        mem_total=$(echo "$mem_total" | xargs)

        if is_gpu_free "$mem_used" "$mem_total"; then
            free_gpus+=("$idx")
        fi
    done < <(get_gpu_info)

    if [ ${#free_gpus[@]} -ge "$required" ]; then
        echo "${free_gpus[@]:0:$required}"
        return 0
    else
        return 1
    fi
}

get_checkpoint_step() {
    local ckpt_path=$1

    python - "$ckpt_path" <<'PY'
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import torch

    ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    print(int(ckpt.get("global_step", -1)))
except Exception as exc:
    print(f"ERROR: {exc}", file=sys.stderr)
    sys.exit(1)
PY
}

is_v6_pretrain_ds4_running() {
    pgrep -fa "src/train.py .*name=V6Pretrain .*resume=version_2" >/dev/null 2>&1
}

check_job_preconditions() {
    local cmd=$1

    if [[ "$cmd" == *"$V6_PRETRAIN_DS4_CKPT"* ]]; then
        if [ ! -f "$V6_PRETRAIN_DS4_CKPT" ]; then
            echo -e "${YELLOW}等待 V6Pretrain/version_2: 未找到 $V6_PRETRAIN_DS4_CKPT${NC}"
            return 1
        fi

        local step
        if ! step=$(get_checkpoint_step "$V6_PRETRAIN_DS4_CKPT"); then
            echo -e "${YELLOW}等待 V6Pretrain/version_2: 暂时无法读取 checkpoint step${NC}"
            return 1
        fi

        if ! [[ "$step" =~ ^[0-9]+$ ]]; then
            echo -e "${YELLOW}等待 V6Pretrain/version_2: checkpoint step 异常: $step${NC}"
            return 1
        fi

        if [ "$step" -lt "$V6_PRETRAIN_DS4_REQUIRED_STEP" ]; then
            local state="not-running"
            if is_v6_pretrain_ds4_running; then
                state="running"
            fi
            echo -e "${YELLOW}等待 V6Pretrain/version_2 完成: last.ckpt step=${step}/${V6_PRETRAIN_DS4_REQUIRED_STEP}, pretrain=${state}${NC}"
            return 1
        fi

        echo -e "${GREEN}✓ V6Pretrain/version_2 checkpoint ready: step=${step}/${V6_PRETRAIN_DS4_REQUIRED_STEP}${NC}"
    fi

    return 0
}

# 显示GPU状态
show_gpu_status() {
    echo -e "${BLUE}当前GPU状态:${NC}"
    echo "----------------------------------------"
    printf "%-6s %-12s %-12s %-10s %-10s\n" "GPU" "内存使用" "总内存" "使用率%" "状态"
    echo "----------------------------------------"

    while IFS=',' read -r idx mem_used mem_total; do
        idx=$(echo "$idx" | xargs)
        mem_used=$(echo "$mem_used" | xargs)
        mem_total=$(echo "$mem_total" | xargs)

        local mem_percent=$(echo "scale=1; $mem_used * 100 / $mem_total" | bc)

        if is_gpu_free "$mem_used" "$mem_total"; then
            status="${GREEN}空闲${NC}"
        else
            status="${RED}忙碌${NC}"
        fi

        printf "%-6s %-8sMB %-8sMB %-10s %s\n" \
            "$idx" "$mem_used" "$mem_total" "$mem_percent%" "$status"
    done < <(get_gpu_info)
    echo "----------------------------------------"
}

# 主函数
main() {
    # 检查是否有配置的任务
    if [ ${#TRAIN_JOBS[@]} -eq 0 ]; then
        echo -e "${RED}错误: 未配置训练任务${NC}"
        echo "请在脚本的 TRAIN_JOBS 数组中添加训练命令"
        exit 1
    fi

    # 记录已完成的任务索引
    declare -A completed_jobs

    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}开始持续监控和调度训练任务${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo "工作目录: $(pwd)"
    echo "路径配置: configs/paths/a100.yaml"
    echo "FullResGRU 目标版本: /home/disk1/LFdisp/exps/FullResGRU/version_3"
    echo ""

    # 持续循环，直到所有任务完成
    while true; do
        # 显示GPU状态
        show_gpu_status
        echo ""

        local all_completed=true
        local found_runnable=false

        # 遍历所有任务
        for idx in "${!TRAIN_JOBS[@]}"; do
            job="${TRAIN_JOBS[$idx]}"

            # 跳过已完成的任务
            if [ -n "${completed_jobs[$idx]}" ]; then
                continue
            fi

            all_completed=false

            # 解析命令和GPU数量
            IFS='|' read -r cmd num_gpus <<< "$job"
            cmd=$(echo "$cmd" | xargs)  # 去除前后空格
            num_gpus=$(echo "$num_gpus" | xargs)

            # 跳过注释和空行
            if [[ "$cmd" =~ ^#.*$ ]] || [ -z "$cmd" ]; then
                continue
            fi

            if ! check_job_preconditions "$cmd"; then
                echo ""
                continue
            fi

            echo -e "${YELLOW}[任务 $((idx+1))/${#TRAIN_JOBS[@]}] 检查任务: 需要 ${num_gpus} 个GPU${NC}"
            echo "命令: $cmd"

            # 查找空闲GPU
            if free_gpus=$(find_free_gpus "$num_gpus"); then
                read -ra gpu_array <<< "$free_gpus"

                echo -e "${GREEN}✓ 找到空闲GPU: ${gpu_array[*]}${NC}"

                # 构建完整的训练命令，添加GPU设备配置
                local gpu_array_str="[$(IFS=','; echo "${gpu_array[*]}")]"
                local full_cmd="$cmd training.devices=$gpu_array_str"

                echo -e "${BLUE}执行命令:${NC}"
                echo "$full_cmd"
                echo ""
                echo -e "${GREEN}========================================${NC}"
                echo -e "${GREEN}开始执行任务 $((idx+1))/${#TRAIN_JOBS[@]}${NC}"
                echo -e "${GREEN}========================================${NC}"
                echo ""

                # 执行命令
                if eval "$full_cmd"; then
                    echo ""
                    echo -e "${GREEN}========================================${NC}"
                    echo -e "${GREEN}任务 $((idx+1))/${#TRAIN_JOBS[@]} 执行完成${NC}"
                    echo -e "${GREEN}========================================${NC}"
                    echo ""
                    # 标记任务为已完成
                    completed_jobs[$idx]=1
                    found_runnable=true
                    break  # 执行完一个任务后重新检查所有任务
                else
                    echo ""
                    echo -e "${RED}========================================${NC}"
                    echo -e "${RED}任务 $((idx+1))/${#TRAIN_JOBS[@]} 执行失败${NC}"
                    echo -e "${RED}========================================${NC}"
                    echo ""
                    # 可以选择是否标记为完成（这里选择标记，避免重复执行失败的任务）
                    completed_jobs[$idx]=1
                    found_runnable=true
                    break
                fi
            else
                echo -e "${RED}✗ GPU不足，需要 ${num_gpus} 个空闲GPU${NC}"
                echo ""
            fi
        done

        # 检查是否所有任务都已完成
        if [ "$all_completed" = true ]; then
            echo -e "${GREEN}========================================${NC}"
            echo -e "${GREEN}所有任务已完成！${NC}"
            echo -e "${GREEN}========================================${NC}"
            exit 0
        fi

        # 如果这一轮没有找到可执行的任务，等待一段时间
        if [ "$found_runnable" = false ]; then
            echo -e "${YELLOW}当前没有可执行的任务，等待 ${CHECK_INTERVAL} 秒后重新检查...${NC}"
            echo ""
            sleep "$CHECK_INTERVAL"
        else
            # 如果刚执行完任务，短暂等待后继续（给GPU一些时间释放）
            sleep 10
        fi
    done
}

# 运行主函数
main
````

</details>

<details>
<summary><code>scripts/run_766.sh</code></summary>

````bash

python \
    src/train.py \
    viewspos=[[-1,0],[0,-1],[0,0],[0,1],[1,0]] \
    viewsnum=5 \
    val_dataset=real_766 \
    train_dataset=monomix \
    train_dataset.pad=random \
    train_dataset.randomdispoffset=false \
    train_dataset.random_disp_jitter=false \
    train_dataset.randomocc=false \
    train_dataset.occ_color=false \
    train_dataset.randomocc_ratio=0.5 \
    train_dataset.randomblur=false \
    train_dataset.occ_num=1 \
    model=dispnetv2 \
    model.out_dim=32 \
    model.vit_ckpt=/mnt/data1/LFdisp/da_ckpts \
    model.cost_interp_method=naive_triton \
    model.disp_upfactor=4 \
    model.cost_downfactor=8 \
    model.ncc3D=GWC \
    model.ncc3D_args.num_groups=8 \
    logdir=/mnt/data1/LFdisp/exps \
    cropsize=[1152,1536] \
    training.batchsize=2 \
    training.accumulate_grad_batches=1 \
    training.num_workers=4 \
    training.max_steps=10000 \
    training.num_sanity_val_steps=1 \
    optimizer.scratch_lr=5e-4 \
    optimizer.weight_decay=0e-4 \
    optimizer.warmup_ratio=0 \
    training.devices=[0,1,2,3] \
    mindisp=-5 \
    maxdisp=5 \
    name=LFdisp766

# 加RandomBlur，大disp范围别完全陷在这里
````

</details>

<details>
<summary><code>scripts/run_a100.sh</code></summary>

````bash
python src/train.py \
  experiments=sr_hci_phase1 \
  paths=a100 \
  name=SR_hci_overfit_antinous_hrsup_freeze \
  ckpt_path=/mnt/data1/LFdisp/exps/ResidualV2/version_3/checkpoints/last.ckpt \
  training.devices=[0] \
  training.batchsize=1 \
  training.num_workers=0 \
  training.max_steps=1000 \
  training.val_check_interval=50 \
  training.limit_train_batches=1.0 \
  training.limit_val_batches=1.0 \
  log_every_n_steps=10 \
  logimg_every_n_steps=50 \
  train_dataset.rootpath=/home/caozx/LFdisp/tmp/hci_overfit_antinous \
  val_dataset.rootpath=/home/caozx/LFdisp/tmp/hci_overfit_antinous \
  train_dataset.randomcrop=false \
  val_dataset.randomcrop=false \
  train_dataset.sr_scale=4 \
  val_dataset.sr_scale=4 \
  +train_dataset.istrain=false \
  val_dataset.istrain=false \
  +train_dataset.name=hci_overfit \
  val_dataset.name=hci_overfit \
  +sr.freeze_backbone=true \
  +sr.train_mode=hr_supervised
````

</details>

<details>
<summary><code>scripts/train_esm_8gpu.sh</code></summary>

````bash
#!/bin/bash

python src/train.py \
  experiments=baseline_esmnet_dense9x9 \
  name=ESM_DCV11 \
  mindisp=-4 \
  maxdisp=4 \
  cropsize=[256,256] \
  training.devices=[0,1,2,3,4,5,6,7] \
  training.batchsize=2 \
  training.num_workers=4 \
  training.max_steps=8000 \
  training.val_check_interval=800 \
  training.num_sanity_val_steps=0 \
  checkpoint.monitor=null \
  checkpoint.save_top_k=-1 \
  +checkpoint.every_n_train_steps=800 \
  'checkpoint.filename="esmnet-step-{step:04d}"' \
  train_dataset.mode=concat \
  train_dataset.mono_datasets.hypersim.weight=1.0 \
  train_dataset.mono_datasets.irs.weight=0.0 \
  train_dataset.mono_datasets.blendedmvs.weight=0.0 \
  train_dataset.mono_datasets.fsd.weight=0.0 \
  train_dataset.randomdispoffset=true \
  train_dataset.random_disp_jitter=true \
  train_dataset.random_residual_aug=true \
  train_dataset.random_residual_aug_ratio=1.0 \
  train_dataset.residual_output_gamma=2.2 \
  train_dataset.add_cocblur=true \
  train_dataset.random_specular=false \
  train_dataset.random_transparency=false \
  train_dataset.random_tonemap_highlight=false
````

</details>

<details>
<summary><code>scripts/train_oacc_dense9x9_single_gpu.sh</code></summary>

````bash
#!/bin/bash

python src/train.py \
  experiments=baseline_oacc_dense9x9 \
  name=Baseline_OACC_Dense9x9_DC_V11_Fair \
  mindisp=-4 \
  maxdisp=4 \
  cropsize=[128,128] \
  training.devices=[0] \
  training.batchsize=8 \
  training.max_steps=8000 \
  training.val_check_interval=800 \
  train_dataset.mode=concat \
  train_dataset.mono_datasets.hypersim.weight=1.0 \
  train_dataset.mono_datasets.irs.weight=0.0 \
  train_dataset.mono_datasets.blendedmvs.weight=0.0 \
  train_dataset.mono_datasets.fsd.weight=0.0 \
  train_dataset.randomdispoffset=true \
  train_dataset.add_cocblur=true \
  train_dataset.random_specular=true \
  train_dataset.random_transparency=false
````

</details>

<details>
<summary><code>scripts/train_plane_5x5_8gpu.sh</code></summary>

````bash
#!/bin/bash

python src/train.py \
  experiments=baseline_planedistgdisp_dense5x5 \
  name=Plane5x5_DCV11 \
  mindisp=-4 \
  maxdisp=4 \
  cropsize=[384,384] \
  training.devices=[0,1,2,3,4,5,6,7] \
  training.batchsize=2 \
  training.num_workers=4 \
  training.max_steps=8000 \
  training.val_check_interval=800 \
  training.num_sanity_val_steps=0 \
  checkpoint.monitor=null \
  checkpoint.save_top_k=-1 \
  +checkpoint.every_n_train_steps=800 \
  +checkpoint.auto_insert_metric_name=false \
  'checkpoint.filename="plane5x5-step-{step:04d}"' \
  train_dataset.mode=concat \
  train_dataset.mono_datasets.hypersim.weight=1.0 \
  train_dataset.mono_datasets.irs.weight=0.0 \
  train_dataset.mono_datasets.blendedmvs.weight=0.0 \
  train_dataset.mono_datasets.fsd.weight=0.0 \
  train_dataset.randomdispoffset=true \
  train_dataset.random_disp_jitter=true \
  train_dataset.random_residual_aug=true \
  train_dataset.random_residual_aug_ratio=1.0 \
  train_dataset.residual_output_gamma=2.2 \
  train_dataset.add_cocblur=true \
  train_dataset.random_specular=false \
  train_dataset.random_transparency=false \
  train_dataset.random_tonemap_highlight=false
````

</details>

<details>
<summary><code>scripts/train_plane_8gpu.sh</code></summary>

````bash
#!/bin/bash

python src/train.py \
  experiments=baseline_planedistgdisp_dense9x9 \
  name=Plane_DCV11 \
  mindisp=-4 \
  maxdisp=4 \
  cropsize=[256,256] \
  training.devices=[0,1,2,3,4,5,6,7] \
  training.batchsize=2 \
  training.num_workers=4 \
  training.max_steps=8000 \
  training.val_check_interval=800 \
  training.num_sanity_val_steps=0 \
  checkpoint.monitor=null \
  checkpoint.save_top_k=-1 \
  +checkpoint.every_n_train_steps=800 \
  'checkpoint.filename="plane-step-{step:04d}"' \
  train_dataset.mode=concat \
  train_dataset.mono_datasets.hypersim.weight=1.0 \
  train_dataset.mono_datasets.irs.weight=0.0 \
  train_dataset.mono_datasets.blendedmvs.weight=0.0 \
  train_dataset.mono_datasets.fsd.weight=0.0 \
  train_dataset.randomdispoffset=true \
  train_dataset.random_disp_jitter=true \
  train_dataset.random_residual_aug=true \
  train_dataset.random_residual_aug_ratio=1.0 \
  train_dataset.residual_output_gamma=2.2 \
  train_dataset.add_cocblur=true \
  train_dataset.random_specular=false \
  train_dataset.random_transparency=false \
  train_dataset.random_tonemap_highlight=false
````

</details>

<details>
<summary><code>scripts/train_sr_aux_hypersim_8gpu.sh</code></summary>

````bash
python src/train.py \
  experiments=mono_real_sr_aux \
  name=SRAttempt \
  training.devices=[0,1,2,3,4,5,6,7] \
  training.batchsize=4 \
  training.max_steps=12000 \
  training.num_workers=4 \
  training.num_sanity_val_steps=1 \
  val_check_interval=1200 \
  ~evaluation
````

</details>

<details>
<summary><code>scripts/watch_esm_ckpts.sh</code></summary>

````bash
#!/bin/bash
set -euo pipefail

src="${1:?source checkpoint dir required}"
keep="${2:?keep checkpoint dir required}"
interval="${3:-60}"

mkdir -p "$keep"

while true; do
  shopt -s nullglob
  for ckpt in "$src"/epoch=*-step=*.ckpt "$src"/esmnet-step=*-depth_MAE=*.ckpt; do
    [ -f "$ckpt" ] || continue
    base="$(basename "$ckpt")"
    dst="$keep/$base"
    if [ ! -f "$dst" ]; then
      tmp="$dst.tmp"
      cp "$ckpt" "$tmp"
      mv "$tmp" "$dst"
      echo "$(date '+%F %T') copied $base"
    fi
  done
  sleep "$interval"
done
````

</details>

## 8. 复核命令

````bash
# A1003: verify preserved launch/config evidence
sha256sum /home/disk1/LFdisp/exps/V6Pretrain/version_4/run.sh \
  /home/disk1/LFdisp/exps/V6Pretrain/version_4/hparams.yaml \
  /home/disk1/LFdisp/exps/V6Pretrain/version_4/backup/scripts/run.sh

# A1003: verify real minimal sample
sha256sum /home/disk2/realdata/20251222_81_photo/pointboard.txt \
  /home/disk2/realdata/20251222_81_photo/pointboard/00002_interp.tif \
  /home/disk2/realdata/20251222_81_photo/pointboard/00002_z_proj.tif \
  /home/disk2/realdata/20251222_81_photo/coef.mat \
  /home/disk2/realdata/20251222_81_photo/iniCamPose.mat
````

## 9. 剩余边界

- 不存在的原始 `.hydra/*` 无法字节级恢复；本文明确给的是 `run.sh`/`hparams.yaml` 恢复件。
- 本文没有把 60K resume checkpoint、最终 checkpoint、TIFF/MAT 二进制塞进 Markdown；已给出真实位置、大小、SHA256 与复制命令。
- 完整训练还依赖 `version_4/backup/src/` 与四类 synthetic dataset。本次按要求完整内嵌 `configs/`、`scripts/`，未把整个 `src/` 和大数据集重复塞入本文。
