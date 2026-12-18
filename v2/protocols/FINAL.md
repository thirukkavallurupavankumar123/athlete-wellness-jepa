# V2 protocol FINAL: the locked final V2 model ("V2-INC")

**Status:** written and committed before any further V2 fit. Its commit hash is recorded in `v2/protocols/PINS.md` in
the next commit. **From this commit on, nothing in the model, its training, its readout or its scoring may change.** There
is no further selection of any kind (DECISIONS 21). Changes would be a new model, not an amendment.

## 1. Identity

- **Name:** V2-INC (also "final V2").
- **Definition:** the V1 final recipe re-implemented in `v2/models` with a **14-day history** (stage-T arm T-14,
  DECISIONS 13), the **D0 readout** (32-unit MLP on L4 with a per-target 7-day blend, stage RI, DECISIONS 19), and
  predictions **rounded** to the nearest valid answer.
- **Selection history:** chosen by the pre-registered inner-slice rules of stages T (H = 14), A (null), B (null), D (D2
  promoted under the old frame), RI (D0 re-selected under the decision-19 frame), L (null), S (null). **14 of 15**
  configurations were scored on the four development quarters; the last is unused.
- **Development evidence (four rolling quarters 2020-Q4..2021-Q3; `v2/results/ri`, `v2/results/l`, `v2/results/s`):**

  | Metric | V2-INC | V1 final | 7-day median | 7-day mean |
  |---|---:|---:|---:|---:|
  | primary: rounded MAE | 0.4722 | 0.4770 | 0.4930 | 0.4986 |
  | secondary: unrounded RMSE | 0.7204 | 0.7267 | 0.7880 | 0.7493 |

  Confirmatory: V2-INC − 7-day median −0.0208 [−0.0290, −0.0135], 4/4, robust (stage RI). These numbers come from
  quarters used repeatedly for selection; they are development estimates, not test results.

## 2. Data and windows (unchanged V2 data layer)

- Source: SoccerMon development data through `devdata` (date guard; nothing dated ≥ 2021-10-01 in the cloud).
- **Targets:** V1's eligible set (DECISIONS 2): all seven answers observed on day u; ≥ 7 preceding calendar rows; ≥ 1
  wellness-observed day in u−7..u−1. Days before an athlete's first record are "not yet seen" (placeholder values, all
  masks and seen flags 0, not-yet-seen flag 1).
- **History:** H = **14** calendar days u−14..u−1. Inputs per day ([H, 27], `v1_front.to_inputs`): 3 training values +
  3 masks, 7 wellness values + 7 masks, 4 flags (training/wellness observed, training/wellness seen), 2 gaps
  log1p(days since, capped at 28)/log1p(28), not-yet-seen flag. No personal-baseline inputs.
- **Normalizer:** one `FoldScaler` per split, fitted on all training-side calendar rows (≤ the last training target
  date): per-feature mean and SD (SD < 1e-6 → 1). Missing values are 0 after standardization, with mask 0.
- **Splits for an evaluation block starting on S:** training side = targets ≤ S−8 (7-day purge S−7..S−1); inner slice =
  S−49..S−8 (last 42 days of the training side); inner fit = targets ≤ S−57. Training starts 2020-01-01.

## 3. Architecture (`v1_front.V1FinalArm("final")`, 73,351 trainable parameters)

- Registry: per modality Linear(6 or 14 → 32) → GELU → LayerNorm → Dropout 0.1 → Linear(32 → 64), plus a learned
  identity vector; absent modality → zero token.
- Fusion: one learned query, LayerNorm, 4-head cross-attention (dropout 0.1) over the present modality tokens, FFN
  64→128→64 (GELU, dropout 0.1), LayerNorms; empty days get a learned vector; + Linear(6→64) metadata projection;
  LayerNorm → daily state (64).
- GRU 64→64 over the 14 days, not-yet-seen prefix skipped (`temporal.run_gru`); **final state = context (L3)**.
- Predictor Linear 64→64 → GELU → LayerNorm → Dropout 0.1 → Linear 64→64 = **L4**.
- Aux head Linear 64→7 on the context (training only).
- EMA target: copy of the online wellness modality encoder, updated θ ← 0.99 θ + 0.01 θ_online after every step; never
  optimized, never used at inference.

## 4. Encoder training (V1 procedure, DECISIONS 5 and 6)

- **Loss:** V1 JEPA = alignment (athlete-weighted 1 − cos(L4, stopgrad EMA target of day-u wellness)) + variance
  penalty on L2-normalized L4 + variance penalty on the online wellness encoding of day u (threshold 0.5/√64,
  ε 1e-4), weights 1:1:1; **+ 0.3 ×** athlete-weighted MSE of the aux head on training-standardized targets.
  Athlete weights = inverse athlete frequency, mean 1.
- AdamW lr 1e-3, weight decay 1e-4; batch 128 (shuffled with a seeded generator); gradient clip 1.0.
- **Epoch count:** train on the inner fit; every 5 epochs a Ridge probe on L4 (standardized latents, athlete-weighted
  ridge with alphas {0.01, 0.1, 1, 10, 100, 1000} chosen per target on the inner slice by equal-athlete MAE / SD);
  patience 6 evaluations; maximum 100 epochs; the best probe epoch is the epoch count.
- **Refit:** a fresh encoder with the same seed trained on the whole training side for that epoch count (no checkpoint
  restore).

## 5. Readout (D0) and rounding

- Inputs: L4 of the selection encoder (inner fit → inner slice) for choices; L4 of the refit encoder for the final fit.
- MLP 64 → 32 → GELU → 7 on athlete-weighted-standardized latents; targets centred by the athlete-weighted mean and
  divided by the training-side SDs; athlete-weighted MSE; AdamW 1e-3 / 1e-4, batch 128, clip 1; **readout seed 0**.
- **Stopping epoch** chosen on the inner slice by the unrounded equal-athlete MAE (patience 15, max 100, best epoch).
- **Blend:** per target, ŷ = (1 − w) MLP + w × 7-day mean, w ∈ {0, 0.1, …, 1} chosen on the inner slice (first
  minimum on ties). 7-day mean = mean of observed values u−7..u−1, else athlete training mean, else population mean.
- **Refit:** the MLP on all training-side windows of the refit encoder for the chosen epoch count; the chosen blend
  weights applied.
- **Rounding (primary):** each prediction to the nearest value of its target's answer grid (training-side min..max;
  integers for the six scales, 1/12 hour for sleep_duration; ties to the lower value; outside the range to the nearest
  end), `v2.stage_ri.frame.round_to_answers`.

## 6. Seeds, scoring and determinism

- Encoder seeds **0, 1, 2**; each seed is a separate fit, **scored separately**, metrics averaged. Predictions are never
  averaged.
- `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, CPU.
- Primary: equal-athlete standardized MAE (`confirmation.metric.score`) of rounded predictions with training-side SDs.
  Secondary: equal-athlete standardized RMSE of unrounded predictions (`v2.stage_ri.frame.rmse_score`).
- Inference: `recipe.fit_v1_final(fd, 14, seed)` (defaults: `front="v1"`, `objective="v1"`, `layer="L4"`,
  `aggregation="final"`, no baseline), then `frame.round_to_answers` with the fold's `frame.answer_grids`.

## 7. Code pin

Locked code = this commit of `v2-dev`. SHA-256 of the files that define the model (checked before any later use):

| File | SHA-256 |
|---|---|
| `v2/models/v1_front.py` | `4bf9280f486e52de497312e2f5dc0b9d42d48264e2ed4af37e9c284bf32a8b49` |
| `v2/models/recipe.py` | `681b649e93f4412c2449846c49656d33bea530dcdb79785ceb77ad74b2c5a5d5` |
| `v2/models/readout.py` | `b8c10f8177f1c5eb5eb721e17a7f403e20b99e5b3c7803008e8c33584d889499` |
| `v2/models/losses.py` | `d4dc665e46096beeaffa684ee604b4e859844a455079c5eda8dcdc2990bf9974` |
| `v2/models/temporal.py` | `688da1b04e45d0ba12726f2e43a3b7c71118a84471bd22f356300d5e4af1376d` |
| `v2/data/__init__.py` | `fef2668116f6d8b00432b269eb53b29957f68bc93694501e0671b5b303b0116d` |
| `v2/data/calendar.py` | `f19d167500949ae7a8fdf181989f86726107a0f1147f6eda4641a104a27b4631` |
| `v2/data/folds.py` | `2741ee1aa82a3a2ffa9389127692addb992f72beba6ffc9b5667f41561db9a3a` |
| `v2/data/normalize.py` | `aef3da9f53d949bd40bc338f39f416e465e904d03726860c59ac030d129f3fa5` |
| `v2/data/windows.py` | `a6e703a7336df0249906383f886bda2c9f25c0f11b0ea4360d3ad5a1ec717cd8` |
| `v2/stage_ri/frame.py` | `368b7fd733b67ddb6ef867f922e87cb5c966d243b3c83084307c4852bea12b4c` |

`recipe.py` gained options in stages L and S; their defaults are proven bit-identical to the stage-T T-14 fit (stage-L and
stage-S checks: 2020-Q4 seed 0, predictions, selection fields and history identical). Any later run of V2-INC must
first reproduce that check (2020-Q4, seed 0) bit-for-bit, or STOP.

## 8. Comparators locked with it

- **V1 final:** the same recipe at H = 7 (stage-T arm T-7, bit-identical to R0 V1 final on all four quarters, stage-T
  fidelity gate), D0 readout, rounded.
- **7-day median** (stage DC, C3) and **7-day mean**, rounded (primary) and unrounded (secondary).

## 9. Later use

- **XTEAM** (`v2/protocols/XTEAM.md`) evaluates exactly this model on cross-team folds.
- The one-time final test runs on the **local machine only**, under its own protocol written and pinned before it runs
  (CLAUDE.md rule 5); it uses this model unchanged. No test-period data exists in the cloud.

## 10. Limitations

- Development numbers are optimistic: the four quarters were used across 14 scored configurations.
- The gain over V1 final is small (−0.0048 primary, −0.0063 secondary) and comes from the 14-day history; the JEPA
  objective adds nothing detectable (DECISIONS 20); the spec front end is not used (DECISIONS 21).
- Not evaluated: stage C (match context), stages E/F as separate stages; rest vs unreported training cannot be separated.
