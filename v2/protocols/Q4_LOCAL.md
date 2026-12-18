# V2 protocol Q4_LOCAL: one-time retrospective 2021-Q4 scoring (LOCAL machine only)

**Status:** written and committed **before** any Q4_LOCAL code; its commit hash is recorded in `v2/protocols/PINS.md`
in the next commit. The runner, its tests and a freeze file (`v2/protocols/Q4_LOCAL_FREEZE.json`, SHA-256 of this
protocol and of the runner code) are committed afterwards. Changes only as logged amendments (§12), committed and
re-frozen **before** the run. **Runs once, on the local machine only** (CLAUDE.md rules 4–5). The cloud holds no data
dated ≥ 2021-10-01 and never runs it; the runner refuses there (§5).

## 1. Question and status of the evidence

How do the locked final V2 (**V2-INC**, `v2/protocols/FINAL.md`) and **V1 final** score on **2021-Q4**, trained on all
targets ≤ 2021-09-30 with the standard rules, compared with the 7-day median and the 7-day mean?

**Every result is labelled "retrospective".** 2021-Q4 is the V0 test period: it was seen for V0 (its locked test) and
for V1 (the retrospective Stage-2 scoring, `retro_prep/RETRO_PROTOCOL_v1.1.md`). V2's design was made without it, but
the project as a whole has seen it. Nothing here is a confirmatory test, and nothing is chosen or changed on it.

## 2. Fold

- **Training side:** targets ≤ **2021-09-30** (from 2020-01-01). **Evaluation block:** targets **2021-10-08 ..
  2021-12-31** (7-day purge 2021-10-01..10-07: S = 2021-10-08, training side ≤ S−8). This is the V0 / V1 test window.
- **Inner slice:** targets 2021-08-20..2021-09-30 (S−49..S−8); **inner fit:** targets ≤ 2021-08-12 (S−57).
- **Targets:** V1's eligible set (DECISIONS 2), H-day histories as in FINAL.md. Evaluation-window inputs are days
  u−H..u−1 (they may lie in 2021-10-01..12-30; inputs before the target day, as in every fold). Day u supplies only the
  target.
- **Normalizer:** `FoldScaler` on all calendar rows ≤ 2021-09-30. **Metric SDs and answer grids:** from the training
  side (targets ≤ 2021-09-30), as in every development fold (grids: integers for the six scales, 1/12 hour for
  sleep_duration; ties down; clipped).
- Built with the unchanged pinned `v2.data` code (`load_fold` with `Fold("2021-Q4", 2021-09-30, 2021-10-08,
  2021-12-31)`).

## 3. Arms

| Arm | Definition | Fits |
|---|---|---:|
| **V2-INC** | FINAL.md exactly: `recipe.fit_v1_final(fd, 14, seed)` with defaults, D0 readout, rounded | 3 |
| **V1 final** | FINAL.md §8: the same recipe at H = 7 (stage-T arm T-7, bit-identical to R0 V1 final), D0, rounded | 3 |
| 7-day median | stage DC C3 (observed values u−7..u−1, else athlete training mean, else population), rounded | – |
| 7-day mean | V1 7-day mean with its fallbacks, rounded / unrounded | – |

- Seeds **0, 1, 2** (each a separate fit, scored separately, metrics averaged; predictions never averaged); readout seed
  0; epochs and readout chosen on the inner slice above; refit on the whole training side. Determinism as FINAL.md §6.
- **No other arm** is fitted or scored. No configuration is new; nothing is selected.

## 4. Metrics and contrasts

- **Primary:** equal-athlete standardized MAE of **rounded** predictions (`confirmation.metric.score`).
  **Secondary:** equal-athlete standardized **RMSE** of unrounded predictions (`v2.stage_ri.frame.rmse_score`). Also
  the unrounded MAE.
- **Contrasts** (all **retrospective**; Δ = first − second, negative favours the first), each on both metrics:
  1. **V2-INC − V1 final**;
  2. **V2-INC − 7-day median**;
  3. **V1 final − 7-day median**.
- Per contrast: Δ (seed-mean of the per-seed scores; per-athlete composites averaged over seeds), paired whole-athlete
  bootstrap 95% percentile CI (2,000 draws, seed 1729, `confirmation.bootstrap` via `v2.stage_t.stats`), and the
  representation-level label (CI excludes 0 in the same direction on both metrics; on the secondary metric the median
  contrasts are labelled "median is not RMSE-optimal"). **No robust rule and no decision** are attached.
- Also reported (descriptive): scores per seed; per-target primary and secondary; athlete-bias share of MSE;
  within-athlete prediction SD ratio; swing vs stable (the three stage-T rules); selected epochs, readout stops and
  blend weights; window and athlete counts; the 7-day mean's scores.

## 5. Gate (checked before any data is read)

The runner refuses unless **all** hold:

1. The flag `--run-q4-local` is given.
2. `v2/protocols/Q4_LOCAL_FREEZE.json` exists, and the SHA-256 of this protocol and of every file it lists (the runner
   code) match it.
3. **FINAL.md code pin:** the SHA-256 of the 11 files pinned in FINAL.md §7 match.
4. **Run-once marker:** no folder under `v2/results/q4_local/` holds `Q4_SCORING_STARTED.json`. (`--resume RUN`
   continues an interrupted run in its own folder only, with the same freeze; finished fits are reused, never refitted;
   nothing can be changed.)
5. The full frozen calendar `analysis/pipeline_h7/athlete_days.csv` exists (local machine only) and its SHA-256 equals
   `9ea3cd718daa100589228e7b8276cd92f42c66fd3d648383df5df9dbfc61b6f2` (the value pinned in
   `confirmation_prep/inference_runs/dev_reproduction_001/run_metadata.json`).

Only after the gate does the runner raise the in-process date cutoff of `devdata.guard_dates` from 2021-10-01 to
**2022-01-01** (a runtime setting of this process only; no file changes). Every date read is still guarded; nothing
after 2021-12-31 is read.

## 6. Checks before scoring (STOP on any failure; nothing scored)

1. **Data equivalence:** the full calendar truncated to ≤ 2021-09-30 and prepared by `v2.data.calendar.prepare` equals
   the development calendar from `data_dev` (`v2.data.load`) exactly (every V2 column, every row).
2. **Window counts:** the evaluation block has **1,671 windows from 45 athletes** (the V0/V1 test set,
   `retro/run_historical_test.py`); the training side, inner fit and inner slice are non-empty. Keys and counts only.
3. **FINAL reproduction check (development data, before the marker):** V2-INC and V1 final refitted on the **2021-Q3**
   development fold (seed 0) through this runner reproduce the committed stage-RI scores
   (`v2/results/ri/results.json`, 2021-Q3, seed 0: D0 and V1 final, primary and secondary) within **1e-3** (the
   cloud-check tolerance; tiny cross-platform float differences are expected). Selected epochs and readout stops are
   reported next to the committed ones.
4. Guard denials 0; no non-finite loss.

Then the runner writes **`Q4_SCORING_STARTED.json`** (time, protocol and code hashes, environment) into its results
folder **before** the first 2021-Q4 fit, and fits and scores exactly once.

## 7. Order of the run

gate (§5) → raise cutoff → data equivalence and counts (§6.1–2) → FINAL reproduction check (§6.3) → marker → 6 fits
on the 2021-Q4 fold (2 arms × 3 seeds) → scoring and report → `Q4_SCORING_FINISHED.json`.

## 8. Outputs and privacy

- Fit caches (predictions per window) in `v2/_work/q4_local/<run>/` (git-ignored); never committed.
- `v2/results/q4_local/<run>/`: `REPORT.md`, `results.json`, `run_log.txt`, `checks.json`, the two markers. Aggregates
  only, no athlete IDs, no window keys. The user commits and pushes them from the local machine.

## 9. Environment and compute

- Python 3.12 with `v2/requirements.txt` (torch 2.8.0 CPU, numpy 2.3.5, pandas 3.0.1); versions recorded in the
  marker. `torch.set_num_threads(1)`, deterministic algorithms, CPU, 4 worker processes.
- 2 reproduction fits + 6 Q4 fits, a few minutes each.

## 10. Code (after this protocol is pinned; prepared and tested in the cloud without test data)

- `v2/q4_local/run_q4.py`: gate, cutoff raise, full-calendar loader (hash-checked, rows ≤ 2021-12-31), §6 checks, marker,
  fits through `recipe.fit_v1_final`, scoring with `v2.stage_ri.frame` and `v2.stage_t.stats`, report.
- Tests (cloud, development data only; no row dated ≥ 2021-10-01 is created): every gate refusal (flag, freeze,
  protocol hash, code pin, marker, missing / wrong calendar hash); the cutoff stays 2021-10-01 unless the gate passes; the
  loader and the data-equivalence check on the development calendar; the scoring and report path on a stand-in block
  (a development quarter with cached fits), with no athlete IDs in the outputs; the reproduction check function against
  the committed stage-RI values.
- `v2/protocols/Q4_LOCAL_FREEZE.json` written last, committed and pushed.

## 11. Limitations

- Retrospective: the period was seen for V0 and V1; results cannot be confirmatory and support no claim of tested
  generalization.
- One quarter; athlete-bootstrap CIs only; no robust rule.
- The cross-platform reproduction tolerance (1e-3) allows tiny numerical differences between the cloud and the local
  machine.

## 12. Amendments

None yet.
