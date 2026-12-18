# V2 protocol DC: fairness controls for V2-T14-MAE

**Status:** written and committed **before** any stage-DC code or fit. Its commit hash is recorded in
`v2/protocols/PINS.md` in the next commit. Changes are allowed only as logged amendments (§9), made before running.

**Stage DC is descriptive only.** It chooses nothing, promotes nothing, and is **not counted in the 15-configuration
cap** (DECISIONS 14, 18). The incumbent stays **V2-T14-MAE** (V2-T14 encoders + D2 readout, DECISIONS 18), whatever
DC shows.

## 1. Question

How much of V2-T14-MAE's gain over V1 final is the MAE readout, and how much is the 14-day history? Would the
comparators look as good under the same treatment?

- **C1:** V1 final's encoders (7-day history) + the D2 readout. Isolates the MAE-readout effect at 7 days.
- **C2:** supervised concat (frozen V0 configuration) with its readout retrained on MAE. Gives the strongest V1
  supervised control the same readout treatment.
- **C3:** the 7-day **median**. A trivial MAE-oriented baseline.
- **C4:** D0 (V2-T14) predictions rounded to the nearest valid response value. Checks whether "median-like"
  discreteness alone explains the gain.

## 2. Data and folds (unchanged)

- The four rolling quarters 2020-Q4..2021-Q3. Training side = targets ≤ S−8; 7-day purge; inner slice S−49..S−8;
  inner fit ≤ S−57.
- **Targets:** V1's eligible set (DECISIONS 2). Evaluation keys are identical to R0, T, A, B and D.
- **Metric:** equal-athlete standardised MAE with each quarter's training-side SDs. Primary population.
- **Seeds:** encoder (or concat) seeds 0, 1, 2, scored separately and averaged; predictions are never averaged.
  Readout seed 0.

## 3. Controls

### C1. V1-final encoders (H = 7) + D2 readout

- **Encoders:** the stage-T T-7 fits, rebuilt with the unchanged recipe
  (`fit_v1_final(fd, history=7, seed, in_sample=True)`) and the stage-D capture hook, exactly as stage D rebuilt T-14.
  Stage T's fidelity gate showed T-7 = R0 V1 final bit for bit (max prediction difference 0 on every quarter and seed).
- **Readout:** `v2.models.readout.gated_readout(sel, fin, sd, seed=0, loss="mae")`, the D2 readout with amendments
  E1–E4 unchanged (sigmoid gate, s initialised to 0, s without weight decay and with lr 3e-2; direct head 64→32→7 as
  D0's MLP; athlete-weighted MAE in training-SD units; stopping on the inner slice, patience 15, maximum 100; refit on
  the whole training side for the stop epoch).
- **Checks (before any C1 readout):** for all 12 fits, the rebuilt predictions must be bit-identical to the cached
  stage-T T-7 predictions **and** to the cached R0 V1-final (`aux_0.3`) predictions; the selection fields, inner score
  and encoder history must equal the T-7 cache.

### C2. Supervised concat (frozen V0 configuration), readout retrained on MAE

- **Network:** `synth_v0` `SupervisedFusion("concat")` with the frozen `MLPTrainingConfig` (checked against
  `analysis/supervised_attention_h7/training_config.json`), trained with athlete-weighted standardised MSE exactly as
  in R0: the selection network on the inner fit for its inner-slice best epoch, and the final network refit on the
  whole training side for that many epochs. Both are regenerated with the frozen, exactness-checked wrapper of
  `experiments/robustness_dev/run.py` (`_fusion_fixed_epochs`), as R0 did.
- **Its readout:** the network's output head (Linear 16→16, GELU, LayerNorm, Dropout, Linear 16→7) is set aside. The
  network below it (encoders, concat fusion, GRU) is frozen, and its 16D final GRU state is the representation.
- **New readout:** the D2 readout on that 16D state, with the same settings as C1 (E1–E4, MAE, athlete-weighted,
  training-SD units, inner-slice stopping, refit, readout seed 0). The direct head is 16→32→7. **Same selection rules**
  as every V2 readout: only the inner slice is used for stopping.
- **Checks (before any C2 readout):** for all 12 fits, the regenerated final network's evaluation predictions must be
  bit-identical to the cached R0 `concat` predictions, and the regenerated selection network's inner-slice score must
  equal the cached R0 `concat` inner score.
- **Import exception, logged:** C2 imports the frozen V1/V0 training code (`experiments.robustness_dev.run`,
  `synth_v0`) through `v2.r0.run_r0`, as R0 does. The user's rule 3 allows this for the R0 reference. C2 re-reads an R0
  comparator, so it is treated as part of that reference. No frozen file is modified.

### C3. 7-day median baseline

- Per target, the **median** of the observed raw values in u−7..u−1. If none is observed, the same fallback as the
  7-day mean: the athlete's training-side mean, else the population mean (`FoldScaler.fallback`).
- **Implementation:** raw values are recovered from the window's standardised wellness (`well_val`, `well_mask`, last
  7 days) and rounded to the 0.5 grid on which every raw response lies. A unit test checks that the **mean** of the
  same recovered values reproduces `baseline_raw` (the V1 7-day mean) to 1e-9 on every window of every quarter.
- No fitting; one prediction set per quarter (scored like the 7-day mean).

### C4. D0 predictions rounded to valid responses

- The cached V2-T14 (D0) evaluation predictions for each seed, each value rounded to the nearest **valid response
  value** of its target.
- **Valid values** come from each quarter's training-side targets only: the grid from the smallest to the largest
  observed value, with step equal to the smallest positive gap between observed values. This gives 1..10 in steps of 1
  for readiness, 1..5 for the five 1–5 scales, and a 0.5-hour grid for sleep_duration. Ties round to the lower value.
- Descriptive only; no fitting.

## 4. Comparators (none retrained)

| Comparator | Source |
|---|---|
| **V2-T14-MAE** (= stage-D D2) | `v2/_work/d/readouts` |
| V2-T14 (= D0) | stage-T T-14 fits |
| V1 final | R0 `aux_0.3` fits |
| supervised concat + blend | R0 `concat_blend` fits |
| 7-day mean | |

A check confirms that the reused V2-T14-MAE, V2-T14, V1 final and 7-day mean scores equal `v2/results/d/results.json`
exactly.

## 5. Reporting

- **Scores:** per quarter and the mean over quarters, seed means and per seed, for C1–C4 and every comparator.
- **Contrasts** (paired whole-athlete bootstrap, 2,000 draws, seed 1729; combined CI from one multiplicity matrix over
  the union of athletes, mean of the quarter means; per-quarter Δ and CI; count of quarters with Δ < 0). Every label
  is **descriptive**:
  - each of C1–C4 − V2-T14-MAE;
  - each of C1–C4 − V1 final;
  - also C2 − concat + blend, C3 − 7-day mean, C4 − V2-T14 (the effect of each treatment on its own base).
- **Decomposition** V1 final → C1 → V2-T14-MAE:
  - C1 − V1 final = the MAE-readout effect at 7 days;
  - V2-T14-MAE − C1 = the history effect (14 vs 7 days) under the MAE readout;
  - V2-T14-MAE − V1 final = the total. The two steps add up to the total exactly (same athletes, same quarters).
  - For reference: stage T's T-14 − T-7 under the incumbent readout (the history effect under the MSE readout + blend).
- **Per-target MAE / SD**, athlete-bias share of MSE, and the within-athlete SD ratio, for every arm.
- **C1 and C2 readout records:** stop epochs, inner scores, final α per target (mean over seeds and quarters).

## 6. Fits and compute

- C1: 12 encoder rebuilds (about 1.5 min each) + 12 readouts.
- C2: 12 concat selection + final network regenerations (about 1 min each) + 12 readouts.
- C3, C4: no fitting.
- Fit caches and latents go to `v2/_work/dc/` (git-ignored, never committed). Aggregates go to `v2/results/dc/`.

## 7. Stop conditions

- Any §3 check fails → **STOP**, report, change nothing.
- A non-finite loss, any guard denial, or evaluation keys that differ from stage T → **STOP**.

## 8. Code (after this protocol is pinned)

- `v2/stage_dc/run_dc.py` (C1 and C2 tasks, the checks, C3, C4, analysis, report) and `v2/tests/test_stage_dc.py`:
  - the C3 recovery test (§3) and a hand-computed median with fallback;
  - the C4 grid and rounding (ties down; values on the grid unchanged);
  - the 16D concat representation feeds the D2 readout (shapes, determinism);
  - the decomposition adds up exactly;
  - the analysis path on stand-in fits, with no athlete IDs in the outputs.
- Before the run: all `v2/tests` pass; `scripts/cloud_check.py` PASS; a mechanics-only smoke run (3 epochs, 2020-Q4,
  seed 0, scratch folder, not scored) with 0 guard denials.

## 9. Amendments

### F1. C3 value recovery snaps to a 1/12 grid (replaces "rounded to the 0.5 grid" in §3 C3; 2026-12-06, before any DC fit)

- **Reason:** the §3 unit test (the mean of the recovered values must reproduce the V1 7-day mean to 1e-9) failed.
  Six raw sleep_duration values in the development data are not on the 0.5 grid (7.75, 7.83, 8.33 and 8.67 hours).
  Every raw wellness value is a multiple of 1/12, so recovered values are snapped to the 1/12 grid instead.
- Found by the unit test on input values only; no target was scored and no fit had run.
- The unit test is unchanged in substance: the mean of the recovered values must reproduce `baseline_raw` to 1e-9 on
  every window of every quarter.
