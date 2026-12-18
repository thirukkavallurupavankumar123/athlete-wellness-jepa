# Athlete wellness forecasting with a JEPA-based hybrid model

Code, locked protocols and aggregate results for the manuscript

> *Multimodal Athlete Wellness Forecasting Using a Joint-Embedding Predictive Architecture: A Temporal Evaluation
> Against Personal and Machine Learning Baselines.*

The study forecasts seven next-day wellness answers (readiness, fatigue, sleep duration, sleep quality, stress, muscle
soreness and mood) from a 7-day history of wellness reports, training load and reporting metadata. It compares a
JEPA-based hybrid forecasting model with personal baselines (the athlete's 7-day median and tuned personal baselines),
a supervised network with the same encoder architecture, Elastic Net and LightGBM, using temporal (forward-in-time)
evaluation on SoccerMon and PMData.

**No data are included.** This archive holds no raw SoccerMon or PMData files, no athlete or participant identifiers,
and no per-athlete or per-window predictions. Download the datasets from their official sources (below).

## Contents

| Folder | What it holds |
|---|---|
| `v2/` | The modelling procedure used for the paper's results: data handling, models, stage runners, locked protocols (`v2/protocols/`), decisions and aggregate results (`v2/results/`) |
| `v3/` | The later V3 check and its protocol and results |
| `paper/` | Analyses added for the paper (PMData, tuned personal baselines, Elastic Net, LightGBM, swing days and interval coverage, Table 5), their protocols and aggregate results, and the code that builds every figure and table (`paper/figures/`, `paper/tables/`, `paper/supplement/`) |
| `paper/manuscript/` | Traceability records only: `EVIDENCE_MATRIX.md` (claim → source), `NUMBER_AUDIT.md`, `LABELS.md` |
| `synth/`, `confirmation/`, `confirmation_prep/`, `retro/`, `retro_prep/`, `diagnostics/`, `experiments/` | The earlier development stages (V0/V1 models, the evaluation metric, the bootstrap, locked confirmation protocols, diagnostics). Later code imports from them |
| `devdata/` | Data loader with the date guard (refuses any date ≥ 2021-10-01 in development) |
| `analysis/` | Aggregate records of the frozen V0/V1 fits (seed scores, training histories, configurations). Checkpoints and files with athlete IDs are held back |
| `scripts/` | Environment set-up |
| `EXCLUDED_FILES.md` | Every file held back from the development repository, with its size, SHA-256 and the reason |

The metric is the equal-athlete standardised mean absolute error (`confirmation/metric.py`): absolute error divided by
the training-period SD of each answer, averaged within athlete, then over athletes with equal weight, then over the
seven answers. Seeds are scored separately and the scores averaged. Differences use a paired whole-athlete bootstrap
(`confirmation/bootstrap.py`).

## Data

| Dataset | Source | Licence |
|---|---|---|
| SoccerMon (subjective PmSys reports, 2020–2021) | Midoglu C. et al., *Sci Data* 11, 553 (2024), doi:10.1038/s41597-024-03386-x, and the data links in that article | CC BY 4.0 |
| PMData | Thambawita V. et al., MMSys 2020, doi:10.1145/3339825.3394926; <https://datasets.simula.no/pmdata/> | The dataset publication states CC BY-NC 4.0; the provider's web page states CC BY 4.0. Use it non-commercially, with attribution, to satisfy both |

Do not commit either dataset to a fork of this repository. `paper/REPRODUCE.md` gives the size and SHA-256 of the reduced
PMData zip used for the paper, and the commands check those values before running.

## Environments

Python 3.12, CPU only. See `paper/REPRODUCE.md` for the three environments and their pinned versions:

```bash
python3.12 -m venv .venv-v2
.venv-v2/bin/pip install -r v2/requirements.txt
```

The tabular baselines (Elastic Net, LightGBM) and the figures use separate environments whose package versions and wheel
hashes are listed in `paper/protocols/PINS.md` and `paper/REPRODUCE.md`. Always run Python with `-B`.

## Reproducing the paper's figures and tables

Steps that read only the committed aggregate results run directly from a clone of this repository. Some scripts read the
V3 files through the git ref `origin/v3-dev` (the development branch name). In this archive the V3 files are at the same
paths, so point that ref at the archive commit once after cloning:

```bash
git update-ref refs/remotes/origin/v3-dev HEAD
```

Then:

```bash
.venv-v2/bin/python -B -m paper.table5.build_table5
```

```bash
SOURCE_DATE_EPOCH=0 /path/to/fig-venv/bin/python -B -m paper.figures.make_figures
```

```bash
/path/to/fig-venv/bin/python -B paper/figures/verify_plotted.py
```

`build_table5` reproduces `paper/table5/` byte for byte. `make_figures` rebuilds Figures 1–5 and S1–S2 from the committed
results, and `verify_plotted.py` checks every plotted value against its source. The figure font rules are in
`paper/REPRODUCE.md`. Re-running the experiments themselves needs the downloaded data; the commands, gates and expected
outputs are in `paper/REPRODUCE.md` and in each protocol under `v2/protocols/` and `paper/protocols/`.

`paper/figures/make_tables.py` and `paper/figures/number_audit.py` also read the development repository's git history
(the commits that first recorded each protocol hash). That history is not part of this archive, so those two scripts do
not run here; their committed outputs (`paper/tables/`, `paper/supplement/`, `paper/manuscript/NUMBER_AUDIT.md`) are
included.

## Protocol pins

Each stage was run only after its protocol was committed and its hash recorded (`v2/protocols/PINS.md`,
`v3/protocols/PINS.md`, `paper/protocols/PINS.md`). The **commit** hashes in those files refer to the authors' private
development repository, whose history is not published. The **file** SHA-256 values still verify: every file in this
archive is a byte-identical copy of the development file at the same path (`.gitattributes` is `* -text`, so line
endings are never converted). Files that are pinned but held back are listed with their SHA-256 in `EXCLUDED_FILES.md`.

## Citation

See `CITATION.cff`. Please also cite the SoccerMon and PMData data descriptors.

## Licence

Code and documentation: MIT (`LICENSE`). The datasets keep their own licences and are not redistributed here.
