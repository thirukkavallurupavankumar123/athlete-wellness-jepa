# Files held back from this archive

These files exist in the authors' development repository but are not published here. Each is listed with its size and
SHA-256, so that the hash pins elsewhere in this archive can still be matched against the original files.

| Reason | Files |
|---|---|
| contains athlete identifiers | 19 |
| binary model fit or prediction cache (not archived; see ZENODO.md) | 140 |
| internal working document | 2 |

Reasons:

- **Contains athlete identifiers.** These files hold the pseudonymous athlete IDs of the SoccerMon release (for example the
  list of athletes used to fit a normaliser, or per-athlete windows). Rebuilding them needs the SoccerMon data, which
  must be downloaded from its official source (see README).
- **Binary model fit or prediction cache.** Model checkpoints (`*.pt`) and NumPy archives (`*.npz`) of readouts and
  per-window predictions. `paper/ZENODO.md` excludes them; per-window predictions also carry athlete IDs.
- **Internal working document.** Notes written for the authors during development, not needed for reproduction.

## Contains athlete identifiers

| File | Bytes | SHA-256 |
|---|---:|---|
| `analysis/baselines_h7/athlete_training_means.csv` | 7537 | `b4a54ae1c63ce1c463c5babadeb6aa51e938fa3748de66416195642cf38d73d5` |
| `analysis/baselines_h7/normalization.json` | 6171 | `1ed17900a4f31642b833429e1d6c10bcdbe2ca1e24af18d1fe0996b2c967ec33` |
| `analysis/jepa_attention_h7/normalization.json` | 6171 | `1ed17900a4f31642b833429e1d6c10bcdbe2ca1e24af18d1fe0996b2c967ec33` |
| `analysis/jepa_attention_h7/train_window_manifest.csv` | 3724185 | `63ec0c39eaad1c448224a67bbf426e1f507425479aa8d8f078f1ef9a7535ea75` |
| `analysis/jepa_attention_h7/validation_window_manifest.csv` | 802422 | `81f1b4e6f641acbad771e1bbdac290afd2c2ac488f629fb557eb83a5ef8ee79e` |
| `analysis/supervised_attention_h7/normalization.json` | 6171 | `1ed17900a4f31642b833429e1d6c10bcdbe2ca1e24af18d1fe0996b2c967ec33` |
| `analysis/supervised_gru_h7/normalization.json` | 6171 | `1ed17900a4f31642b833429e1d6c10bcdbe2ca1e24af18d1fe0996b2c967ec33` |
| `analysis/supervised_mlp_h7/normalization.json` | 6171 | `1ed17900a4f31642b833429e1d6c10bcdbe2ca1e24af18d1fe0996b2c967ec33` |
| `experiments/robustness_dev/blocks/2020-Q4.json` | 26030 | `dfc980d1fe06c2302c3807f848ff93e3d5be4c53449749a4e6c9668fdec42867` |
| `experiments/robustness_dev/blocks/2021-Q1.json` | 29426 | `097cd3223b77a5b8171975b11095b952a4ab49e686edf7a0c73d930612caf202` |
| `experiments/robustness_dev/blocks/2021-Q2.json` | 29681 | `8a8559e1ceea7605a2a5420ffa3c12a0e85711ab23be58efa260dfca7be84846` |
| `experiments/robustness_dev/blocks/2021-Q3.json` | 32082 | `2d94b851d770b0f5370c649eca2c854136098ea56d75665398e763b151af3c69` |
| `experiments/robustness_dev/blocks_amendment1/2020-Q4.json` | 35136 | `a8ccab32f50e2c710fc844735ecd9cba86d366ed59b1070eb6d49c2b4ef88367` |
| `experiments/robustness_dev/blocks_amendment1/2021-Q1.json` | 39232 | `7e469cb904e9c43d61bfc2edd6f90b8eed1b533bb4d0d45a902966e8fdec3559` |
| `experiments/robustness_dev/blocks_amendment1/2021-Q2.json` | 39593 | `1cba77971934f36ed8bc968dbf5b9998429ea9a204f4299fe7a4ce4d613fdcf9` |
| `experiments/robustness_dev/blocks_amendment1/2021-Q3.json` | 42448 | `e0ed19a6c9bc1f313b51dc9fba2782bf37c86777a78e4b41ba4f2866d710b1a7` |
| `experiments/robustness_dev/dev_amendment1.json` | 29182 | `f1213d46235661ea33eb5757c235e36c33a1f5443d14c8241832b0a9d2763312` |
| `experiments/robustness_dev/dev_equivalence.json` | 23212 | `88cab0e73b902856c35422ee2b1fb4a579eb1db064dba1de1421234ba0cdb909` |
| `synth/tests/test_calendar_pipeline.py` | 20858 | `429ecb08919744b63fbd4fe753592def6e8506a938555cba327ad71eadbdd70b` |

## Binary model fit or prediction cache (not archived; see ZENODO.md)

| File | Bytes | SHA-256 |
|---|---:|---|
| `analysis/baselines_h7/ridge_both.npz` | 10444 | `05ff666de819b19e7d6e5475ac7862d480f252139e5e184ce0a7fc6fd6bea850` |
| `analysis/baselines_h7/ridge_wellness_only.npz` | 10895 | `3e668c4c0c1f52cccf448b42d7b69086ef1126a57f15ba4ac087572af4704310` |
| `analysis/jepa_attention_h7/both/seed_0/best_checkpoint.pt` | 136127 | `1e6f4486255491f39f34de5083f4690fc97d5c8eb4c13656d18a1d2894c61f16` |
| `analysis/jepa_attention_h7/both/seed_0/selected_prediction_probe.npz` | 3320 | `664f5aa75cf46292fdd58a5cc2d6e9135ab23d4fbc7ad71b2a822f3dba0c5392` |
| `analysis/jepa_attention_h7/both/seed_1/best_checkpoint.pt` | 136127 | `3be9d6a7880f89aa8a02fc9d618741f991c5c3970f327944ec973c6e465612d9` |
| `analysis/jepa_attention_h7/both/seed_1/selected_prediction_probe.npz` | 3331 | `a4ba838bf22e36d2acca271a404f45cbf063e8ccc2b13e31ab89eb402553304c` |
| `analysis/jepa_attention_h7/both/seed_2/best_checkpoint.pt` | 136127 | `db7638a583c16fa9d8ed3b67a88d51a48ed5d0a605bfd762af0daddc68b2a130` |
| `analysis/jepa_attention_h7/both/seed_2/selected_prediction_probe.npz` | 3324 | `666848aacaf0126316f3c42d640f0233526b48841d3a201b04f1d4022a340a54` |
| `analysis/supervised_attention_h7/attention_both/seed_0/best_checkpoint.pt` | 129243 | `6c339ad400a1df0827aa2050ff9621f21f06eb8dfca7ef0be86ab987e26fba23` |
| `analysis/supervised_attention_h7/attention_both/seed_1/best_checkpoint.pt` | 129243 | `4169a0b76048b9ae5c811c11ba2430fa9647b55dd234ef939212783970c95299` |
| `analysis/supervised_attention_h7/attention_both/seed_2/best_checkpoint.pt` | 129243 | `63eb1da00f5e46f3821f62d88b2fde619ad2b2208d0bec3ddc48a6b3869ef42e` |
| `analysis/supervised_attention_h7/attention_wellness_only/seed_0/best_checkpoint.pt` | 129243 | `1acd6e3195d7984af2a6b87c6193228ab74dfecf83c919663a87fcacd178e6fb` |
| `analysis/supervised_attention_h7/attention_wellness_only/seed_1/best_checkpoint.pt` | 129243 | `2cc15fa99048768651e931bab4c3e2d3f2a0211d2753ec8ae6d8af9aeccc70cf` |
| `analysis/supervised_attention_h7/attention_wellness_only/seed_2/best_checkpoint.pt` | 129243 | `d2636cac2e4f63c253452d220bcc80b194714b392ec1746a7ab2dea1ab77e6c2` |
| `analysis/supervised_attention_h7/concat_both/seed_0/best_checkpoint.pt` | 103107 | `693d412d62687510c5a7eaf4ea146e207cdb899a8357d5050d226c5a45ce752e` |
| `analysis/supervised_attention_h7/concat_both/seed_1/best_checkpoint.pt` | 103107 | `8ff368cca5c2387accd622aa5c399e120ac86d8ba97dd8fde1a063937a947c97` |
| `analysis/supervised_attention_h7/concat_both/seed_2/best_checkpoint.pt` | 103107 | `97974c1c670b0a4bc1e228f37c7fbe592dc4c7d99d931c939a65b96a23a996da` |
| `analysis/supervised_gru_h7/both/seed_0/best_checkpoint.pt` | 45717 | `ba7695353e646b4c6f6e15728f5860ddd54f00905281de7baef17a4dd9479d19` |
| `analysis/supervised_gru_h7/both/seed_1/best_checkpoint.pt` | 45717 | `72ad9beb7460ea0f3e2a337ba2bf624d643fed6f39394ecbb7ae63a598a6a470` |
| `analysis/supervised_gru_h7/both/seed_2/best_checkpoint.pt` | 45717 | `55020b8ce47b0095acf6bf4d2a5d0907d36861619774665e27c0c8f0fc156cf5` |
| `analysis/supervised_mlp_h7/both/seed_0/best_checkpoint.pt` | 55957 | `1ecf6d3ee0bc77c54c13647dce57b6fc40dbba8e9d1cfa9b5211ae35042fc6a0` |
| `analysis/supervised_mlp_h7/both/seed_1/best_checkpoint.pt` | 55957 | `79b433036810ed76cc3830155a6055728e60fd3c8fda0007bfadcbd58e0bd30a` |
| `analysis/supervised_mlp_h7/both/seed_2/best_checkpoint.pt` | 55957 | `00466cd183e682e137f4eee55b8eef696077ffd10c3f1d6d219e071094ff9e81` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_0/best_checkpoint.pt` | 136127 | `1e6f4486255491f39f34de5083f4690fc97d5c8eb4c13656d18a1d2894c61f16` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_0/probe_seed_0/selected_mlp.pt` | 34405 | `e67b4009be25ae5b9a8c8cec462cdae98c1dd7a697534b517d70a77a6447fd87` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_0/probe_seed_1/selected_mlp.pt` | 34405 | `553d2bed4dc2b388afd6c32c1f66dfeb9cfad2dc3ba0a18d477f255c5aa9bff6` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_0/probe_seed_2/selected_mlp.pt` | 34469 | `3d2a63f21f4729bdde3143d4ad47cf4adac9d4803b36d934f8f81e7e0ddb708f` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_0/selected_prediction_probe.npz` | 3320 | `664f5aa75cf46292fdd58a5cc2d6e9135ab23d4fbc7ad71b2a822f3dba0c5392` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_1/best_checkpoint.pt` | 136127 | `3be9d6a7880f89aa8a02fc9d618741f991c5c3970f327944ec973c6e465612d9` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_1/probe_seed_0/selected_mlp.pt` | 34405 | `228cfdb9c99a5bed6c3ab79ea9747183658097d61586d8762694d63c2ab7389e` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_1/probe_seed_1/selected_mlp.pt` | 34405 | `823e547b8ac89488906424a3efbf7bcc321c963adf967a3bfcf393ee94935e27` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_1/probe_seed_2/selected_mlp.pt` | 34469 | `ee5b87708ee27eb85144d982fafc85aacdd80354116be3be3687da096993349e` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_1/selected_prediction_probe.npz` | 3331 | `a4ba838bf22e36d2acca271a404f45cbf063e8ccc2b13e31ab89eb402553304c` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_2/best_checkpoint.pt` | 136127 | `db7638a583c16fa9d8ed3b67a88d51a48ed5d0a605bfd762af0daddc68b2a130` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_2/probe_seed_0/selected_mlp.pt` | 34405 | `59111270b17e15b08816d231370daae6ed5a92e21d4470ba7379fa964d05842e` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_2/probe_seed_1/selected_mlp.pt` | 34405 | `474fcc704f1dd24b0193296fb0b4b30032801b272e0e1742e4571417ffcc7fff` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_2/probe_seed_2/selected_mlp.pt` | 34469 | `c8307f1f392b47f0a1a48e62d86b71c9dc914ec4f82ce461f2431a676b2ec63e` |
| `analysis/v1/stage2_capacity/run_002/d16/both/encoder_seed_2/selected_prediction_probe.npz` | 3324 | `666848aacaf0126316f3c42d640f0233526b48841d3a201b04f1d4022a340a54` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_0/best_checkpoint.pt` | 951743 | `6404e5be229714c68714a954feae82a3aa460e56a263c63f1885f171a38f613a` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_0/probe_seed_0/selected_mlp.pt` | 53669 | `3eccc5e4f7eb49fa0e503cfbba5cd6b8b478fec50e1b7700908dc46e5c070457` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_0/probe_seed_1/selected_mlp.pt` | 53733 | `2dfa6068a1ef31bc397396e314295a44ca4f29e0ddf7b43b02c49f03a870aed2` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_0/probe_seed_2/selected_mlp.pt` | 53797 | `296de56313296a1e2d7b9e02bfafd43d3fb7fb48ddf4c4cdd0af5d9bbe8854fc` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_0/selected_prediction_probe.npz` | 6688 | `864e5203d1a7e64a4fad454aea895de432d28be5716758326001b2106c8062eb` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_1/best_checkpoint.pt` | 951743 | `749fd877d25f235833f8708c4c5fb1e7ba5ab03ccbb29402555dae7ff9bac768` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_1/probe_seed_0/selected_mlp.pt` | 53669 | `f41553201966a276f7a754d8355c50110dc8921ecc4341caf67a373141e53a23` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_1/probe_seed_1/selected_mlp.pt` | 53733 | `219dbd1003957c60d66ab06d8392e59fa29f062a212af10e4473b72fdf4ef638` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_1/probe_seed_2/selected_mlp.pt` | 53797 | `5b5a6916a0af08e6bed76fa79c9d8aa8720289a54b333a1daded43810a79a40c` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_1/selected_prediction_probe.npz` | 6676 | `e5564e69129ffa9beaef2fd09f39596f534d07069360706124817eb8f5a509ed` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_2/best_checkpoint.pt` | 951743 | `8c72d8f2aa8a80975518c6cc4695fe8a0ff0abd3c5dd2e3e1b36dfe5fecd10ea` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_2/probe_seed_0/selected_mlp.pt` | 53669 | `56ef4550895b8d97e954990e15a3ac9cde45d72dc66e30315506e6aa191046bd` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_2/probe_seed_1/selected_mlp.pt` | 53733 | `ad5b0af51a0fbe4a24dbfe7faddde0916f5839116cce7ecbdee2f444cf14cd3f` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_2/probe_seed_2/selected_mlp.pt` | 53797 | `499a56ea88ef5064dc80d1e5f8330364476b189aeab398bd2f0b111a66ef0ac5` |
| `analysis/v1/stage2_capacity/run_002/d64/both/encoder_seed_2/selected_prediction_probe.npz` | 6702 | `50430f6c93621f985e80d6071b7540615c446df74077c115adf1bb44bc8a4f4a` |
| `experiments/improve/checkpoints/aux_0.3_seed0.pt` | 323747 | `0a54f3f2d7fc150de7c710275ed34937291496d97964366b98545f027372bc31` |
| `experiments/improve/checkpoints/aux_0.3_seed1.pt` | 323747 | `80e246ab0e9b71ab61cfa580256007ff632777f6f961f371806e4166a565368f` |
| `experiments/improve/checkpoints/aux_0.3_seed2.pt` | 323747 | `c84d029d54f7add67df0b3c3da798966e2d7eb9caf71b4c93f40352f18f3cf29` |
| `experiments/improve/checkpoints/aux_1.0_seed0.pt` | 323747 | `abb7370a9181ffee690496eacdd6d2096e9ad89c9f32a508cfec7936bcc38c5c` |
| `experiments/improve/checkpoints/aux_1.0_seed1.pt` | 323747 | `ca093a88c056ab632ccdd3c5743847c563778b9997f4a38212b03a2cf6a3b6cb` |
| `experiments/improve/checkpoints/aux_1.0_seed2.pt` | 323747 | `afa64ec981cbb3c9c1d081efef4891a0b5a397783acb3ada10f56e560b68c094` |
| `experiments/improve/checkpoints/control_seed0.pt` | 321373 | `6b102608d46f2de074cd1645a55ca244ab6490e8fe9ab46be1c6382f6d6e2e06` |
| `experiments/improve/checkpoints/control_seed1.pt` | 321373 | `758d0cab9e29082aca32b453de55e80b6b0e6817789b7e358d0cd3b211772c4c` |
| `experiments/improve/checkpoints/control_seed2.pt` | 321373 | `b483202c7a1c9bedbe9b778a0c0a996fb5f57ffe9ee0183ddf0143012dc9a93e` |
| `experiments/improve/checkpoints/magnitude_seed0.pt` | 321485 | `a8d3d73dbb706db8eec02a4b557551922aca32a9d71d785515996e89fca3eaa0` |
| `experiments/improve/checkpoints/magnitude_seed1.pt` | 321485 | `db4ccc4c41107b9ae945e75d692944191fe63ba7ef2e946136d73603fc656fa1` |
| `experiments/improve/checkpoints/magnitude_seed2.pt` | 321485 | `181168ef384e7c53ac1bbe41698af46761b3990790761169e7805e6d8518449f` |
| `experiments/robustness_dev/fits/2020-Q4/aux_0.3_seed0.npz` | 546524 | `8b1987e8e97f5414990eb0c2f8d8dde8d96724882e0612b9a945e4cadca66ed6` |
| `experiments/robustness_dev/fits/2020-Q4/aux_0.3_seed1.npz` | 546524 | `186ff192d788d55bd45ef71eed51062e6e58decb843c26d1e7263fb943c3f057` |
| `experiments/robustness_dev/fits/2020-Q4/aux_0.3_seed2.npz` | 546524 | `d594cb5d8834fe6145963f19cb45d29ffa2ae3b8883b605bb30b3fe3ed048e9b` |
| `experiments/robustness_dev/fits/2020-Q4/concat_blend_seed0.npz` | 546524 | `1d10ccd90bcbe4d987504d2d0d6bc476f8b2134581d936cb5a7b95c230008d2b` |
| `experiments/robustness_dev/fits/2020-Q4/concat_blend_seed1.npz` | 546524 | `f411f018ec3e8cef62c4ce84ab504995ce7095a5b18f198e6baafb9aacce5e67` |
| `experiments/robustness_dev/fits/2020-Q4/concat_blend_seed2.npz` | 546524 | `59d762ca5297cff44db460cf3fc17d64721497ac0f2c7a9c82098f0e3ca743b8` |
| `experiments/robustness_dev/fits/2020-Q4/concat_seed0.npz` | 546524 | `546261af6bcc8ba31c47177e2df41b7df43a0462ed165215326c05d28ce4db84` |
| `experiments/robustness_dev/fits/2020-Q4/concat_seed1.npz` | 546524 | `4e50e1989e05e00b70ec2137dfdba82c319a1ca893fd35b885f58405f41565e2` |
| `experiments/robustness_dev/fits/2020-Q4/concat_seed2.npz` | 546524 | `4746fde1e1008a531aedb2e40dcf561796bf77b406e975306c6b5536e77f6566` |
| `experiments/robustness_dev/fits/2020-Q4/control_blend_seed0.npz` | 546524 | `7beec1544412a35a4fe9af84b393f295f0337bf989994ae2d223ff5bee088c6b` |
| `experiments/robustness_dev/fits/2020-Q4/control_blend_seed1.npz` | 546524 | `ed4a692a17970297a55b49739800f38eab3411c1d970654805ea2920f9d3904b` |
| `experiments/robustness_dev/fits/2020-Q4/control_blend_seed2.npz` | 546524 | `78646976426373260f8c794f9d551c8583a615b0e2fd386a9a9a87ad4b414f3f` |
| `experiments/robustness_dev/fits/2020-Q4/control_seed0.npz` | 546524 | `66f5125bd10b9c4387e340e365f8ec63acce7aae84977ced85d6cc2f9de20803` |
| `experiments/robustness_dev/fits/2020-Q4/control_seed1.npz` | 546524 | `fb88aa1ccf069a33a407c3a03c31266965677fc1979da679e4264138b97c4bd5` |
| `experiments/robustness_dev/fits/2020-Q4/control_seed2.npz` | 546524 | `e40b1108ca428688956a90a06d26a8b658a32718c81a3d01fbd507cb11863857` |
| `experiments/robustness_dev/fits/2021-Q1/aux_0.3_seed0.npz` | 716204 | `4885c1b4d821f297330177a95490cde94572eb272db4ea538e4e9ec3f08c27f3` |
| `experiments/robustness_dev/fits/2021-Q1/aux_0.3_seed1.npz` | 716204 | `d2c1b291a79b10322d4c3ef72dcc16af116b449ce9d41418f732ffcfa4bc5a05` |
| `experiments/robustness_dev/fits/2021-Q1/aux_0.3_seed2.npz` | 716204 | `513e36592e20443159797a849775c2f8f18644bde563e0505e24ab2ea479f251` |
| `experiments/robustness_dev/fits/2021-Q1/concat_blend_seed0.npz` | 716204 | `c06e505f77715676d114e931075a5e71556a26eac158a3725c06fd4dfc2ee398` |
| `experiments/robustness_dev/fits/2021-Q1/concat_blend_seed1.npz` | 716204 | `ba5184a28a136e03dc4825362caf094b8904406be56d44abf4eaa99894801ed3` |
| `experiments/robustness_dev/fits/2021-Q1/concat_blend_seed2.npz` | 716204 | `d8bb971b39dced4d917b094c8cdb79e0f7786340ecaaf5877a868e5fc2159c60` |
| `experiments/robustness_dev/fits/2021-Q1/concat_seed0.npz` | 716204 | `05fbb11dccbf5caea551f363e44e88d82ce384d29891ba93b7aa1c8ac3a557c2` |
| `experiments/robustness_dev/fits/2021-Q1/concat_seed1.npz` | 716204 | `f3c1522db5ad5918a57c4deb33b30df53cbaf8bf189f54d123103bf8dcc445f0` |
| `experiments/robustness_dev/fits/2021-Q1/concat_seed2.npz` | 716204 | `6449d01db141eb856aabd716d4ad8339b4566d42087df263423baa14f5129f0d` |
| `experiments/robustness_dev/fits/2021-Q1/control_blend_seed0.npz` | 716204 | `578de5cc6709c2af378e39ab51a30d429cc6f57a5d5b56391fa8ad4be8649ab4` |
| `experiments/robustness_dev/fits/2021-Q1/control_blend_seed1.npz` | 716204 | `2b840394c338b280af8274cf088aac1688d54ecf3a8bbb603bb73360dd75dcde` |
| `experiments/robustness_dev/fits/2021-Q1/control_blend_seed2.npz` | 716204 | `68ab2873eb67524ae9ca9467974117a687857cb98e6dde46ccdc15ed8d7c2f2f` |
| `experiments/robustness_dev/fits/2021-Q1/control_seed0.npz` | 716204 | `9017903c134c17dcf2eaae6c1a331753e19c1ef274c56a191201c6ab0fd0b204` |
| `experiments/robustness_dev/fits/2021-Q1/control_seed1.npz` | 716204 | `2b1b8da6923a727fbe62c96fe87a6d4cf2f25f8441e3d4e828da7e4a8805c2bb` |
| `experiments/robustness_dev/fits/2021-Q1/control_seed2.npz` | 716204 | `bef09f56a97966972502fc5c93bdcb24f251310cdf9e714ed7d901ba897d761b` |
| `experiments/robustness_dev/fits/2021-Q2/aux_0.3_seed0.npz` | 671684 | `5266abd967e143a32cc6236685c97b1eccf37e3aab16d9afdc8e00911766fc92` |
| `experiments/robustness_dev/fits/2021-Q2/aux_0.3_seed1.npz` | 671684 | `590a415899622eb3d99e374d3b3e96979dab18d29434e6a9326d632fd000e3b3` |
| `experiments/robustness_dev/fits/2021-Q2/aux_0.3_seed2.npz` | 671684 | `fd0393ed6f905b46728d06e719bbe8364d31be91ca142d4ae5c62d7e72b6b5c8` |
| `experiments/robustness_dev/fits/2021-Q2/concat_blend_seed0.npz` | 671684 | `5968e3d482318fdd3abd9f11765217479961c53aa76acfe5bf748dff3546fa9a` |
| `experiments/robustness_dev/fits/2021-Q2/concat_blend_seed1.npz` | 671684 | `8e0b4b7892374825b6c9bb8e6be282db603b09b23a3c22d2382edefd2541005b` |
| `experiments/robustness_dev/fits/2021-Q2/concat_blend_seed2.npz` | 671684 | `af0930c6821f58d0edf538b8e84ae12569b5cf35fcad256763098f372a0b6861` |
| `experiments/robustness_dev/fits/2021-Q2/concat_seed0.npz` | 671684 | `241e3fbd5f0ad6a842eb2b854c32ab25208656bf7082e229f3c0f80ea437f220` |
| `experiments/robustness_dev/fits/2021-Q2/concat_seed1.npz` | 671684 | `b5fda92268a0cdf1edfa3c31b6733ca6fc3491cba43f8c9fa1e8a41930a7912c` |
| `experiments/robustness_dev/fits/2021-Q2/concat_seed2.npz` | 671684 | `a05152c2333b73db39aff9f73adf8c41938b0bb64d8b3196a32045892ea0c384` |
| `experiments/robustness_dev/fits/2021-Q2/control_blend_seed0.npz` | 671684 | `086d07e72bad4dee3e259de67ad875691649a5c0adca496ee1381674be4561d3` |
| `experiments/robustness_dev/fits/2021-Q2/control_blend_seed1.npz` | 671684 | `ff072294ded8bb1a078f95b532c2f556b848ca4da74df34fe9bc8ac2cde6814b` |
| `experiments/robustness_dev/fits/2021-Q2/control_blend_seed2.npz` | 671684 | `59b938d6288ad6827ab5b71e224c6d8ec685f38b724abe59979dbe9d9b98ace0` |
| `experiments/robustness_dev/fits/2021-Q2/control_seed0.npz` | 671684 | `131119bc10a67f1963d82fd7b2962bbb29afb05410061b89ef9b62f929cbd89d` |
| `experiments/robustness_dev/fits/2021-Q2/control_seed1.npz` | 671684 | `7af3c026a6b6edef63b808b7a23c8bb812c222b6d8f13388895fe0df8eac2480` |
| `experiments/robustness_dev/fits/2021-Q2/control_seed2.npz` | 671684 | `f711dca94870e5ee2a218c2aa43a8a59f58777caf727cbecb2ea9f464cef100f` |
| `experiments/robustness_dev/fits/2021-Q3/aux_0.3_seed0.npz` | 792924 | `00cdfaa0cd3ba6b4c433d604cef048eb93cb1fd91eff5d3b232757009d2658f8` |
| `experiments/robustness_dev/fits/2021-Q3/aux_0.3_seed1.npz` | 792924 | `b3c02ca86d3d9141c213e69eac91933e903262b5de9bdc3f67fa89d7b5de8740` |
| `experiments/robustness_dev/fits/2021-Q3/aux_0.3_seed2.npz` | 792924 | `0e3edc471e052ff5d60726547e97e26a8c5eeaa05521f94f14951e553846f661` |
| `experiments/robustness_dev/fits/2021-Q3/concat_blend_seed0.npz` | 792924 | `2414a513d948ddf2ea6646c3cfd30588a7ec9170c5eb527b3b532503e86f4d91` |
| `experiments/robustness_dev/fits/2021-Q3/concat_blend_seed1.npz` | 792924 | `fb3321c0b925d9c2d5cda675f9b4181556554de2810025e4ed8e7ed0b848546d` |
| `experiments/robustness_dev/fits/2021-Q3/concat_blend_seed2.npz` | 792924 | `1791ab492c248accbfba81dea31740e996fa5a030fc68f939ffa8afb4783932d` |
| `experiments/robustness_dev/fits/2021-Q3/concat_seed0.npz` | 792924 | `79e38356f562e809d552aa5abc6932f35ca5373964a82ae34267dde336d13a0d` |
| `experiments/robustness_dev/fits/2021-Q3/concat_seed1.npz` | 792924 | `a60d37fe35ec4cffdde113dc66bf30a1ef89723294a3c645b7837581c5fac1d0` |
| `experiments/robustness_dev/fits/2021-Q3/concat_seed2.npz` | 792924 | `7a074b4e5d1a506b81080fb1478a3b13940b7a3ae4b5354c3933e36709d40389` |
| `experiments/robustness_dev/fits/2021-Q3/control_blend_seed0.npz` | 792924 | `80046895d78e09a2add7243cc94d62c91b5c28c8664875fb794056b3e53b8c1d` |
| `experiments/robustness_dev/fits/2021-Q3/control_blend_seed1.npz` | 792924 | `8e27ecce29f9fc23781bd9290419f3ba28d96e197231a318bb276e2ef4c7381b` |
| `experiments/robustness_dev/fits/2021-Q3/control_blend_seed2.npz` | 792924 | `bf028b203e8d111de5f87a7e0649c8e140e40be3b46aaf2359f3fa9ecb9cdad4` |
| `experiments/robustness_dev/fits/2021-Q3/control_seed0.npz` | 792924 | `e61ffacc0f117461129610d329f7bdda10de7c9d200d47d0b86c758c982b07ed` |
| `experiments/robustness_dev/fits/2021-Q3/control_seed1.npz` | 792924 | `475239fe1b28400759e077387a248edfc64bf4c91ac7262c8814b566927f8a40` |
| `experiments/robustness_dev/fits/2021-Q3/control_seed2.npz` | 792924 | `105179f894dd53c3ae7c19d2150654280bf47adebc1fc5978d42a835cfb506d8` |
| `experiments/robustness_dev/fits/dev/aux_0.3_seed0.npz` | 730484 | `47244d79abafbbc46e8f1110ba74ef3b1f09a7b6c3b51dc2f87ae927ebfd4f50` |
| `experiments/robustness_dev/fits/dev/aux_0.3_seed1.npz` | 730484 | `f047ef7289a201c636320097ec16967ab77a99c6b704abe530f6ff51ce7729ea` |
| `experiments/robustness_dev/fits/dev/aux_0.3_seed2.npz` | 730484 | `657cf3acbe1e93f256f9c4980a6df420ee45e89e4832da10abef917b79da214f` |
| `experiments/robustness_dev/fits/dev/concat_blend_seed0.npz` | 730484 | `5a767682d476000c9723aac878f712076e998871c7a15c1f4f3f350b0a034d61` |
| `experiments/robustness_dev/fits/dev/concat_blend_seed1.npz` | 730484 | `61424e6b74f517f1efdd14fe5b9f0a689f93ed3bd2b8a26dbcdc536d85bfb6f9` |
| `experiments/robustness_dev/fits/dev/concat_blend_seed2.npz` | 730484 | `fb4eb095a80f678f7568d1ee905712ff143fcc0dd4ab0e7fcc3b0256b3eb0750` |
| `experiments/robustness_dev/fits/dev/concat_seed0.npz` | 730484 | `4ffbae3baf6a34e2707a249e9f7b7c365a0495c45c4a193e28187bb5f89b0e66` |
| `experiments/robustness_dev/fits/dev/concat_seed1.npz` | 730484 | `72bcfdffc9d1516fb280ea06adb0036867c18b53c95ba80312891f26f7696011` |
| `experiments/robustness_dev/fits/dev/concat_seed2.npz` | 730484 | `906362ba03ea0c5c65a7f68438dee3d0a6d00c249482f620c1d8a4e3b09da074` |
| `experiments/robustness_dev/fits/dev/control_blend_seed0.npz` | 730484 | `0c34431612c89d6609c9a9ac310874c19d30aa02c6202e1eee0eb8bd9d2dde06` |
| `experiments/robustness_dev/fits/dev/control_blend_seed1.npz` | 730484 | `160c06ec6adac81a6c767ad5418380f964ea38927f08613ae72c2f68fefc9401` |
| `experiments/robustness_dev/fits/dev/control_blend_seed2.npz` | 730484 | `7ac5fb396913e6e40495e05dfc03690dd50b34ae34f4886c43f268e43609add4` |
| `experiments/robustness_dev/fits/dev/control_seed0.npz` | 730484 | `215529df14b773af5210894eb5da170cfb271f91d3a885cc47aea501967277ae` |
| `experiments/robustness_dev/fits/dev/control_seed1.npz` | 730484 | `7a2d7727adbc085f2adc675dc1b024966928c7435835c6f0f23398f6a7e5729d` |
| `experiments/robustness_dev/fits/dev/control_seed2.npz` | 730484 | `730bcabef489aa8b181f38eed04d60ba1148df1d85059e8ba73541b2eee1bbd6` |

## Internal working document

| File | Bytes | SHA-256 |
|---|---:|---|
| `confirmation_prep/Synth Confirmation Readiness.docx` | 22046 | `a5d4446a5b8420896a72b82c943fcf3d4efc5d85578bd9e3834ff0bff3db97e0` |
| `confirmation_prep/readiness_package_v2.md` | 66752 | `49bbbefd61c30465a6a07ec89baaa78dc5e8128295f2dd65237ef80685054d8e` |
