# PAPER protocol pins

| Protocol | Commit | SHA-256 of the file | Pinned | Approved by |
|---|---|---|---|---|
| `paper/protocols/PMDATA_PROTOCOL.md` | `a7b24eed326ed5a3219d869b395ff1d21ebdc2fd` | `71b81fd7b96534aeddc81b57bf5ce56d47b0bce40c3aca39c8affb7b5849ca86` | 2026-12-07 | owner (review answers O1-O5) |
| `paper/protocols/SWING_CAL_PROTOCOL.md` | `76b80077ffa7435c0b498308acba1a2c2fd80571` | `9959ea27c52bc38bf728ad29dd9645fdc201e05fe314cafd9a65b727f7368c2c` | 2026-12-07 | owner (review answers 1-5) |
| `paper/protocols/SUPP_BASELINES_PROTOCOL.md` | `b6015ea0aa89b4a6b3f48486525530cb566f3eca` | `124b1067c22bee1a6779f4ffa4173596357dd1cfbee4fcc7ea3c937d025687a1` | 2026-12-07 | owner (answers 1-6; supplementary, DECISIONS 6) |
| `paper/protocols/SUPP_BASELINES_PROTOCOL.md` amendment 1 | `a798e217e830e42306d1bd5013ed7f8fa651d5b2` | `65bd7b3c22a86c98942edad262101dcbe4f2643b7ca108e0ebc711ac6a82ec30` | 2026-12-07 | owner (replaces proof (c) by (c'); the failed (c) is commit 65f0699) |
| `paper/protocols/SUPP_BASELINES_PROTOCOL.md` amendment 2 | `803b509d7ded8ebb0a5d256f515b845008ed718d` | `06513715a7387a1e0bfadaad5e6f6acf7ce860991ce21e35c2248f0af0f1a7ba` | 2026-12-07 | owner ((c')(iii) numerically equivalent; the failed bit-identity check is commit 7b1d1fa) |

The pin is this record; no git tag is used. The PMData code SHA-256s are recorded below in a separate commit, after the
pre-fit checks pass and before the first fit (protocol §10).

## PMData code (recorded after the pre-fit checks passed, before the first fit)

Code commit `575cec23dd22c470d8c81a2bd9856d62f1c07999`. The runner refuses to start if any of these differ.

| File | SHA-256 |
|---|---|
| `paper/pmdata/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `paper/pmdata/calendar.py` | `7fad52719749d13a77592cc54602c08442ca50c5b792a525dd30db65af575490` |
| `paper/pmdata/folds.py` | `f9f3ee2c6c1a1fe304d12063c251eda1c754a88e69c09b71ba9bb68e909597aa` |
| `paper/pmdata/model_m1.py` | `7f9b0e3b1b5eac78395aafdec6ae350d40f78918a250607df8c0edee7c729389` |
| `paper/pmdata/score.py` | `38fd2d2b012517f517cce13e7bd9a7bacbd6dde5a27c17531e01fca5d239d84f` |
| `paper/pmdata/run_pmdata.py` | `39d0d36920efe6a4b118c7731f3174c1637eaecb068116fc170525624ac3dc9e` |
| `paper/pmdata/tests/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `paper/pmdata/tests/conftest.py` | `fffb19acf24e3a5dc92c3314056c7220461ad38d8aa7b1bf0775078a6c39a50d` |
| `paper/pmdata/tests/test_pmdata_checks.py` | `24b590ddbee84ea9f8f9f70073be585ab62027f4307fb431dd814f9f9fd63742` |

## SWING_CAL code (recorded after the pre-fit tests passed, before the first fit)

Code commit `5f53a7c510d7f9f74d294277c36f866f69894403`. The runner refuses to start if any of these differ.

| File | SHA-256 |
|---|---|
| `paper/swing_cal/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `paper/swing_cal/lib.py` | `30cdb14c2d83dc031ad2c29922575a89f10cfcdb8f531bc20ce6a6e282a0e0c7` |
| `paper/swing_cal/run_swing_cal.py` | `a729ac581fa3ba111b08d100a0521357de2af7199dc31ea6f759bb2c89ccdd6d` |
| `paper/swing_cal/tests/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `paper/swing_cal/tests/conftest.py` | `fffb19acf24e3a5dc92c3314056c7220461ad38d8aa7b1bf0775078a6c39a50d` |
| `paper/swing_cal/tests/test_swing_cal.py` | `02a442ce4203768a2eee380813e81f34d74a2949508eefed3ffa53f719d1d37a` |

## SUPP_BASELINES code and wheels (recorded after the pre-fit tests passed, before the first fit)

Code commit `a2e117b2190f0b1d115685eada6cb2598873fb1d` (protocol amendment 2). Both stage runners refuse to start if any of these differ.

| File | SHA-256 |
|---|---|
| `paper/supp_baselines/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `paper/supp_baselines/ablation.py` | `fdc0cae149f10d81d9bd09c36c2a84edc9fcd279e0ab4b1275a9121425653af8` |
| `paper/supp_baselines/common.py` | `d476f76ba75f0d5bfbd204fddd102aaa437a48f1eec16bba9ab342fdfa9a1a8a` |
| `paper/supp_baselines/features.py` | `2c0855412c1adccfd428eb100523386400957a01c41a1eaffe8888b96971090e` |
| `paper/supp_baselines/tabular.py` | `eb91b86c45de768f136b70b018fc0647c15ef06d654a13d04601eb22530c946c` |
| `paper/supp_baselines/stage1_v2.py` | `c517348bc41e117c177fe54ce8d00dc17c0c4ab0f16205dc5bac8d3d1f43ce1c` |
| `paper/supp_baselines/stage2_tab.py` | `8223ba623e75058b7d729e97697383373cd8f38ca3aec7bc2c950b1c942f8e12` |
| `paper/supp_baselines/tests/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `paper/supp_baselines/tests/conftest.py` | `fffb19acf24e3a5dc92c3314056c7220461ad38d8aa7b1bf0775078a6c39a50d` |
| `paper/supp_baselines/tests/test_v2_parts.py` | `d11ec371f37a781936ddc96224a6c9255bd353eb2c17d75e60ce4440d316d160` |
| `paper/supp_baselines/tests/test_tab_parts.py` | `7b544e98d37cafaff23bbeedb92fefb501e83cfe9857c820ae5914b0cb8c24b9` |

Wheels installed into the supplementary environment `/home/user/venvs/supp` (`--no-deps --no-index`; `.venv-v2` unmodified):

| Wheel | SHA-256 |
|---|---|
| `cloudpickle-3.1.3-py3-none-any.whl` | `1654f4f18e416447210a63c5c25a135d65a292156aa5fa519dfa4baf7726dddb` |
| `joblib-1.6.0-py3-none-any.whl` | `3dbbf9f6e4b592a2357b854608e980fe6390d131d7a82f011a377ef2ebef7aba` |
| `lightgbm-4.7.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | `d23e922acd891e77212e4d0fbcee9ba973c96dee479491341d05ba595357ebb7` |
| `narwhals-2.30.0-py3-none-any.whl` | `b46b33de7b34d75af41bfcb1e1c4cebf9f0426e2c5d1a72a88e57adae9ffefba` |
| `scikit_learn-1.9.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | `e5d7b18a5b9dca241a74695f3275fa4c895a9dadc72b3d8df5fa9d1083c9b83e` |
| `scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | `f55fa87b6c612ecd6b058f167c53231b1d14e412efe361d3d6e38b3631c73218` |
| `threadpoolctl-3.8.0-py3-none-any.whl` | `f1b49c82704d50f13ffae019c727b0fa4f6791a58f48f06a09c45face1be66da` |
