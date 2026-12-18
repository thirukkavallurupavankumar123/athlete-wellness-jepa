# Zenodo archive: preparation list

Archive the repository state at the final `paper-dev` commit, restricted to the items below. **Never include** raw
SoccerMon or PMData files, the PMData zip, unpacked PMData, per-window forecasts, fit caches, athlete or participant
identifiers, `data/`, `data_dev/` or `analysis/` raw exports.

## Include

| Group | Paths |
|---|---|
| Code (frozen and pinned) | `v2/` code (`v2/data`, `v2/models`, `v2/stage_*`, `v2/xteam`, `v2/q4_local` if present), `v3/` (branch `v3-dev`), `paper/pmdata/`, `paper/swing_cal/`, `paper/supp_baselines/`, `paper/table5/*.py`, `paper/figures/*.py`, `paper/audit/*.py`, `confirmation/`, `devdata/`, `scripts/` |
| Protocols and pins | `v2/protocols/` (incl. `PINS.md`, `FINAL.md`, `Q4_LOCAL_FREEZE.json`), `v3/protocols/`, `paper/protocols/` (incl. `PINS.md`) |
| Decisions | `v2/DECISIONS.md`, `v3/DECISIONS.md`, `paper/DECISIONS.md` |
| Aggregate results | `v2/results/*/` (REPORT.md, results.json, precheck/checks), `v3/results/v3/`, `paper/results/{pmdata,swing_cal,supp_baselines}/`, `paper/table5/*.json` |
| Paper assets | `paper/figures/out/` (EPS, 1000-dpi TIFF, PNG previews, `FIGURE_QA.json`, `PLOTTED_VALUES.json`, `PLOTTED_AUDIT.json`), `paper/figures/CAPTIONS.md`, `paper/figures/INDEX.md`, `paper/figures/registry.json`, `paper/tables/`, `paper/supplement/`, `paper/table5/*.md`, and the CSV versions of every table |
| Audits and traceability | `paper/audit/PMDATA_AUDIT.md`, `paper/audit/{MISSING_DATA.md, missing_data.csv}` (aggregate counts only), `paper/manuscript/{EVIDENCE_MATRIX.md, NUMBER_AUDIT.md, LABELS.md}`, `paper/REPRODUCE.md` |
| Environment records | `v2/requirements.txt`; wheel SHA-256 table in `paper/protocols/PINS.md` |

## Exclude (check before upload)

- Font files (`*.ttf`, `*.otf`, `*.pfb`, `*.afm`, the converted-font cache `~/.cache/synth-paper-fonts`): none is committed; do not add any. The EPS files embed only the glyph subsets they use (Courier 10 Pitch, Bitstream licence; see `paper/REPRODUCE.md`).
- Any file under `data/`, `data_dev/`, `analysis/` raw folders, `*.zip`, `*.npz`, fit caches, `.venv*`, `/home/user/venvs/`.
- Any file containing team-prefixed athlete IDs or PMData participant IDs (`p01`…`p16`): scan with
  `grep -rEl "Team[AB]-|\bp[0-9]{2}\b|\bpm[0-9]{2}\b" <archive dir>` before upload. Known benign hits: the percentile keys
  `p10`, `p50`, `p90` in `paper/manuscript/NUMBER_AUDIT.md` and `paper/results/swing_cal/` (statistics, not identifiers);
  inspect every hit.
- Individual (per-window or per-athlete) predictions: none are committed; do not add any.

## Licences

- SoccerMon and PMData are not redistributed. Cite the original releases; PMData is CC BY-NC 4.0.
