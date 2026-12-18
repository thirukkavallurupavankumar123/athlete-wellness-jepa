# v2/models

Model code for SYNTH V2. It is written from scratch; frozen V1 code is imported only by
`v2/tests/test_models_v1_fidelity.py`, to prove equivalence. No scoring happens in this folder.

| File | Contents | Used by |
|---|---|---|
| `v1_front.py` | V1 64D JEPA front end (registry, cross-attention fusion, GRU, predictor, EMA target) + aux head, generalised to H = 7..28 days with a not-yet-seen (NYS) channel; `to_inputs` (WindowSet → `[N,H,27]`) | stage T |
| `recipe.py` | V1 final recipe: aux_0.3 encoder training, inner-slice epoch selection, refit, MLP-on-L4 readout + per-target 7-day blend (`fit_v1_final`) | stage T |
| `readout.py` | athlete weights, standardizer, Ridge probe, 32-unit MLP readout, blend-weight selection | stage T |
| `losses.py` | V1 JEPA loss (default, DECISIONS 6), aux MSE; forecast MAE and hybrid (stage L only) | T, L |
| `temporal.py` | `run_gru` (skips the NYS prefix), aggregation modules `final`, `attention` (multi-scale), `means` (masked window means + short−long contrasts) | T variants, D+ |
| `blocks.py` | V2 spec blocks: FeatureBlock, ModalityEncoder, MetadataEncoder, FiLM, GatedFusion, ProjectedResidualPredictor, gated / plain residual decoders | D+ |
| `v2_model.py` | `V2Model` assembled from the spec blocks; `batch` (WindowSet → tensors) | D+ |

## Fidelity to V1 (stage T engine)

At H = 7, with the same seed, these are **bit-identical** to the frozen V1 code (`experiments.improve`, `diagnostics.lib`,
`synth_v0.calendar_baselines`):

- `V1FinalArm("final")`: initial state dict for seeds 0/1/2, forward L3/L4;
- the training trajectory (parameters, probe history, best epoch);
- the Ridge probe, Standardizer, MLP readout and blend selection;
- the whole selection → refit → readout → blend chain on a reduced 2020-Q4 fold.

The stage-T fidelity gate (DECISIONS 12) then checks full-size scores against R0.

How the code generalises beyond H = 7:

- **NYS positions.** These are a prefix of the window, and the GRU starts at the first real day (exactly the GRU run
  on the shorter real sequence). At H = 7, V1 eligibility guarantees there are no NYS days, and V1's own GRU call is
  used unchanged.
- **Aggregation modules.** These are created after every V1 module, so V1's initial values do not change. Their output
  projections are zero-initialised, so at init the context equals the GRU final state.
- **Missing features within a present modality.** The V1 front end reads a missing feature as value 0 + mask 0, as V1
  did. The data layer guarantees the 0. The V2 spec blocks instead replace it with a learned missing token.

## Aggregation modules (`temporal.py`)

- `final`: GRU final state h_last (V1).
- `attention`: nested slices of the last 3/7/14/28 days of the GRU states.
  - Keys: tanh(Linear 64→16). One zero-initialised query per slice, so weights start uniform.
  - Concat 4×64 → Linear 256→64 (zero-init); context = h_last + projection.
  - Excludes NYS days and includes real missing days.
- `means`: masked means of the **daily fused states** over the observed, non-NYS days of each slice.
  - Features: `[m28, m3−m28, m7−m28, m14−m28]` plus the 4 observed fractions → Linear 260→64 (zero-init);
    context = h_last + projection.
  - Raw means and contrasts span the same space under a linear map, so this is one module, not two.

## Parameter counts (recomputed from the configs)

The tests recompute every count from layer arithmetic and pin it (`test_models_blocks.py::test_*parameter_counts*`).
"Online" means trainable parameters. The EMA target is stored but never optimised.

### V2 spec model (`V2Model`, stages D+)

Default configuration: attention aggregation, gated decoder, FiLM and fusion gate on.

| Block | Arithmetic | Parameters |
|---|---|---:|
| Training encoder | 3 features × 96 + (27·32+32) + (32·64+64) | 3,296 |
| Wellness encoder | 7 × 96 + (63·32+32) + (32·64+64) | 4,832 |
| Metadata encoder | 2 × (1·4+4) + (12·16+16) | 224 |
| FiLM (×2) | 2 × (16·128+128) | 4,352 |
| Gated fusion | gate (146·16+16)+(16·2+2) + interaction (146·64+64)+(64·64+64) | 15,954 |
| GRU | 3 × (64·64+64·64+64+64) | 24,960 |
| Multi-scale attention | (64·16+16) + 4·16 + (256·64+64) | 17,552 |
| Projected residual predictor | (64·64+64) + (64·128+128) + (128·64+64) | 20,736 |
| Gated residual decoder | (64·32+32) + (32·7+7) + 7 α | 2,318 |
| **Online total** | | **94,224** |
| EMA target (copy of wellness encoder) | | 4,832 |
| **Stored total** | | **99,056** |

Feature block: 1→8 (16) + 8→8 (72) + missing token (8) = 96 per feature.

| Configuration | Online | Stored | vs the spec's 94,217 |
|---|---:|---:|---|
| default (attention, gated decoder) | 94,224 | 99,056 | +7 |
| plain decoder | **94,217** | 99,049 | equal |
| means aggregation (16,704 instead of 17,552) | 93,376 | 98,208 | −841 |
| final-state aggregation (no module) | 76,672 | 81,504 | −17,545 |
| no FiLM (−4,352) | 89,872 | 94,704 | −4,345 |
| no fusion gate (−2,386) | 91,838 | 96,670 | −2,379 |

The spec total of 94,217 is reproduced exactly by the plain-decoder configuration. The differences:

1. **Gated decoder, +7.** The default decoder is `y = b + α_k (direct − b)`, with one α per target initialised to 0, so the
   forecast starts exactly at the 7-day mean. The spec's plain residual decoder (`y = b + MLP`, zero-init output layer)
   has no α. Gated is the default (DECISIONS standing items); plain is a stage-D arm.
2. **Means aggregation** (not in the spec): 260·64+64 = 16,704 instead of the attention module's 17,552.
3. **Ablation configurations** remove whole blocks, as listed above.

### V1 arm (`V1FinalArm`, stage T)

This is the V1 architecture, not the spec model, so the spec counts do not apply.

| Block | Parameters |
|---|---:|
| Registry (2 modality MLPs with LayerNorm, 2 identity vectors) | 5,184 |
| Cross-attention fusion (4-head MHA, FFN, 4 LayerNorms, empty-day, query, metadata projection) | 34,304 |
| GRU | 24,960 |
| Predictor (Linear, GELU, LayerNorm, Linear) | 8,448 |
| Aux head 64→7 | 455 |
| **Online, `final`** | **73,351** |
| Online, `attention` (+17,552) | 90,903 |
| Online, `means` (+16,704) | 90,055 |
| EMA target (V1 wellness encoder 14→32→64 with LayerNorm) | 2,656 |
