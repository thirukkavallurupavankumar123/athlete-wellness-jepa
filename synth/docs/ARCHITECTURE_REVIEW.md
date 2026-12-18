# Architecture and scientific review

Local evidence paths in this snapshot refer to the sibling `../analysis/` directory. Generated datasets, predictions and tensor packs are kept outside the repository.

Decision: build a small, quality-aware **retrospective end-of-day forecast of next-day self-reported wellness**, using the full subjective roster. Keep cross-attention as the scalable fusion mechanism. Treat JEPA as an experimental representation-learning objective that must beat supervised controls; it is not yet evidence of an action-conditioned athlete world model.

## Primary target and permitted claim

| Candidate | Scientific interpretation | Local support | Leakage/selection risks | Difficulty and claim |
| --- | --- | --- | --- | --- |
| A: future wellness latent | Learn future self-reported recovery/readiness information from recorded history | 16,931 complete targets; 16,513 seven-day eligible windows before purge | Informative reporting; persistent athlete levels; date-only availability | Smallest supported problem; permits a wellness forecasting claim |
| B: future wellness + internal training response | Forecast wellness plus future perceived effort/response under a realized future activity | RPE/duration present on 14,197 training days, 12,471 same-day training/wellness days | Future RPE depends on future activity. Conditioning on future realized duration/RPE leaks unless explicitly a separate known-action protocol. Missing training also selects participation | Requires modeling action, nonparticipation and response timing; cannot cleanly claim response to training from current export |
| C: general multimodal future state | Predict a future latent covering self-report and measured movement/physiology | Only 840 same-day triple records, all 2020, 12 paired athletes; only42 with varying-positive HR | Availability can dominate target identity; sensors absent throughout 2021 test; no joint reference for all modalities | Premature. Equal output widths do not create semantic alignment or validate a general physiological state |

Choose **A**. Session duration/count represent reported exposure; session RPE already contains an athlete response. Without planned actions, activity types or report timestamps, the model is observational, not a simulator of interventions. Training days through t may be inputs at an end-of-day cutoff; no t+1 exposure or RPE is fed to the forecast.

## Smallest proposed backbone

```text
training values3 + validity masks3      [B,7,6]
  -> Linear6→16, GELU, LN16, Dropout.1, Linear16→16
wellness z-values7 + observed masks7    [B,7,14]
  -> Linear14→16, GELU, LN16, Dropout.1, Linear16→16
available tokens + keyed modality embeddings [B*7,K,16], K variable
  -> learned common state query [B*7,1,16]
  -> one pre-norm cross-attention block (2 heads, 8D/head, FFN32)
  -> add Linear6→16 daily reporting/gap metadata
  -> output LN16 -> daily z [B,7,16]
  -> GRU(input16, hidden16, layers1) -> h [B,16]
  -> predictor Linear16→16, GELU, LN16, Dropout.1, Linear16→16
  -> predicted wellness latent [B,16]

future standardized wellness7 + masks7 [B,14]
  -> frozen EMA copy of physiology-only WellnessEncoder -> target [B,16]
  -> stop-gradient
```

No athlete embedding or team embedding enters the model. IDs/team are used for joins, split manifests and diagnostics only. This avoids a direct identity shortcut, though past wellness can still reveal identity. The daily metadata remains available when a physiological modality is absent.

Training raw fields: reported session count, sum(duration), and sum(duration×RPE)/sum(duration) over valid pairs. For an observed all-zero-duration day use mean observed RPE rather than divide by zero. Local source multiplicity is retained. Three validity bits describe those aggregates. Availability and gaps are separate metadata, not extra independent physiology.

Wellness input order: readiness, fatigue, sleep duration, sleep quality, stress, soreness, mood. Standardize observed numeric values using training-only means/std, then fill missing standardized values with0 and keep masks0. LayerNorm operates across a token's **hidden16 dimension**; it does not replace feature standardization across the training population. Never standardize masks or interpret them as physiological values.

Daily metadata6: `training_observed`, `wellness_observed`, `training_seen`, `wellness_seen`, `g_training`, `g_wellness`. Seen means at least one report up to and including day d. Gaps are days since the last report at or before d, capped28 and transformed `log1p(gap)/log1p(28)`; never-seen uses gap28 with seen0. Fixed bounded gap scaling is distinct from training-estimated physiological standardization.

## Capacity justification and parameter counts

Only seven wellness values and three daily training summaries are present. The proposed primary temporal training cohort has 11,775 overlapping windows from45 athletes; correlated windows are not 11,775 independent athletes. Increasing encoder width should be earned on validation, not chosen by future imagined modalities.

| Encoder hidden width | Training6→hidden→16 incl. LN | Wellness14→hidden→16 incl. LN | Decision |
| --- | --- | --- | --- |
| 16 | 416 | 544 | Primary |
| 32 | 816 | 1,072 | Capacity ablation only |
| 64 | 1,616 | 2,128 | Defer unless smaller encoders underfit validation |

Each has GELU, LayerNorm(hidden), dropout0.1 and a final linear projection. d_model16, two attention heads, one block, FFN32, one GRU layer with hidden16, predictor16→16→16. No within-GRU dropout is needed for a one-layer GRU. This is a reasonable minimal hypothesis, not a width statistically derived as optimal.

| Component | Trainable parameters |
| --- | --- |
| Training encoder | 416 |
| Wellness encoder | 544 |
| Fusion including query16, modality embeddings32, empty16, MHA1,088, FFN1,072, four LN128 | 2,352 |
| Metadata projection6→16 | 112 |
| GRU16→16, biases included | 1,632 |
| Predictor16→16→16 including LN | 576 |
| Total online | **5,632** |
| Frozen EMA encoder | **544 additional** |

Counts assume two registered modalities and shared q/kv/FFN/output norms. An added modality adds its specialized encoder/projector and16 embedding parameters; shared attention/GRU dimensions remain fixed. Existing online attention JEPA is80,832 parameters, about14.4× larger. Absolute counts should be asserted from PyTorch once available; the audit counts are analytic.

## Cross-attention's role

Let `tokens` be already identity-tagged `[M,K,16]`, and `present[M,K]`, M=B×H. Use a shared learned query q (not athlete-ID-specific):

```text
x = q + MHA(LN_q(q), LN_kv(tokens), LN_kv(tokens), key_padding_mask=~present)
x = x + FFN(LN_ffn(x))                 # 16→32→16, GELU, dropout .1
z = LN_out(x.squeeze(1) + metadata_projection(meta6))
```

For an all-absent row, skip attention/FFN and set `z=LN_out(EMPTY_DAY16+metadata_projection(meta6))`. Do not softmax an all-masked set. An implementation may process only nonempty rows to avoid NaNs; attention logging for empty rows must be masked. Residuals are explicit and LayerNorm is pre-attention/pre-FFN plus final output. There is one learned query and one attention block; extra state tokens/transformer depth are unjustified here.

Mean pooling is cheap and naturally accepts K but assumes interchangeable contribution. Gating gives learned weights with simple metadata control. Concatenation preserves all two-modality information cheaply but fixes input width when a modality is added. Attention provides a stable set-to-state interface for the longer-term architecture. With only two modalities and one token each, it may not improve prediction; retain it and require concatenation as an ablation. With one available modality, attention weight is trivially1; attention shares are not causal explanations.

For the concat ablation, concatenate masked16D tokens + two presence flags + meta6 (40 inputs), then Linear40→32/GELU/LN32/Dropout.1/Linear32→16/LN16, with an equivalent empty-day policy. Its fusion/metadata package has 1,984 parameters including two modality embeddings and empty16; online total 5,152 plus frozen EMA544. Report a capacity-matched sensitivity, since the fusion architectures have different capacity. Also compare raw tabular concatenation as a supervised baseline.

## Missingness is part of the interface

No-training-happened and no-training-report are different states. The native source has no explicit rest-day indicator. An absent JSON record is **unknown exposure**, even if a session occurred yesterday or the supplied daily load is0. Training observed means a report exists, not that any training actually occurred. Keep true zeros on reported sessions and validity bits. A future confirmed rest record can be present with count/duration0 and an unavailable RPE, but that semantic extension is not synthesized in this copy.

| Daily reports | Physiological attention | Temporal behavior |
| --- | --- | --- |
| Training only | Training token; wellness masked | Include daily state, both gaps/seen flags visible |
| Wellness only | Wellness token; training masked | Same |
| Both | Both tokens | Same |
| Neither | EMPTY_DAY + metadata projection | GRU advances one calendar step |

Skipping empty temporal steps would compress elapsed days and break calendar forecasting. A fixed empty token alone preserves step count but loses variable report-gap state; the metadata-conditioned empty token solves this without imputation or a continuous-time recurrent model.

Keep an H-day calendar history after first recorded source evidence. Pre-start padding is unnecessary for primary V0 and must not masquerade as real unknown days. Full-sparse deployment coverage can be reported separately; the primary research cohort needs at least one prior wellness report. Do not require a training report merely to score wellness-only observations or to compare training ablations fairly.

## JEPA gradient and stability design

The existing static gradient path is largely correct: online encoders→attention→GRU→predictor are trainable; deepcopy target is frozen, evaluated without dropout, excluded from optimizer and updated after each optimizer step. Preserve those properties while changing the input contract and widths. The EMA starts exactly equal to the online wellness encoder. Use momentum0.99 initially; a scheduled0.99→0.999 is an explicitly budgeted validation ablation, not automatically superior with few optimizer updates.

Primary proposed loss:

```text
L = mean(1 - cosine(pred, stopgrad(target)))
    + V(pred) + V(online_wellness_encoder(future_training_observation))
V(z) = mean_j relu(0.5/sqrt(16) - sqrt(var_batch(normalize(z)_j, correction=0)+1e-4))
```

The second online-encoder call is used only in training regularization, with normal online gradients; the future observation never enters the context/predictor at inference. It is not optimizer training of the frozen EMA branch. Use equal-athlete minibatch sampling and guard tiny batches. Log alignment and regularization losses separately. The coefficient1 and gamma0.5 are conservative predeclared starting hypotheses, not validated hyperparameters. Tune at most coefficient0.1/1 on validation; keep coefficient0 as a collapse-control ablation. Prevent raw norm inflation by applying V after L2 normalization. Reject near-zero norms explicitly.

Cosine is simple and dimension-compatible. MSE of unit-normalized vectors is exactly twice cosine loss, so it is not an independent cure for collapse. Raw MSE introduces arbitrary scale sensitivity; SmoothL1 makes per-coordinate residuals robust but does not remove the constant-vector solution. Variance protection is warranted because the target is a tiny trainable tabular encoder with no demonstrated JEPA inductive bias. Do not assume a constant EMA solution is excluded.

Do **not** enforce strong covariance whitening by default: seven target variables are legitimately correlated and a16D nonlinear representation need not be isotropic to be useful. Log covariance eigenspectrum, effective rank and per-dimension variance; test a small covariance penalty only if redundant dimensions accompany poor probes. A noncollapsed representation can still encode athlete identity or arbitrary noise. Useful frozen per-variable/delta probes are the decisive check.

[I-JEPA](https://arxiv.org/abs/2301.08243) demonstrates an image-specific masking/context design; its success does not validate this seven-variable problem. [VICReg](https://arxiv.org/abs/2105.04906) motivates variance/decorrelation controls, but does not prove this proposed combination useful. These are design precedents, not SoccerMon results.

## Normalization, timing and scalability

Fit means/std only on unique observed training-calendar rows, not repeated windows. Use session-derived values only on valid reported days and wellness values only where observed. Std below1e-6 maps to1 with an explicit constant-feature warning. Missing z-values become0 **after** standardization; true numeric0 standardizes as an observed value with mask1. Masks/availability bits stay0/1. The target encoder uses the same training feature statistics as the context wellness encoder and no reporting-gap input.

Register encoders by stable modality name through `nn.ModuleDict`, with specialized raw adapters and a projection to16. Forward accepts a dictionary of modality payloads, masks and quality; token identity embeddings follow registry keys, not positions in the list of available tokens. Collate either pads token sets or constructs the full registered K with masks. Fusion is independent of K; temporal input is always one16D daily state. Text/CNN/vision encoders can later supply specialized tokens, but their equal widths do not align meaning. Require paired joint learning or a defined cross-modal objective before treating those vectors as comparable.

Adding modalities preserves the backbone **interface**, not a guarantee that no retraining or distribution adaptation is required. SoccerMon provides no evidence of generalization across sports. A shared interface is an engineering property; scientific transfer needs new sport-specific held-out data.
