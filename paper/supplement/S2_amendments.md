# Supplement S2. Amendments 1 and 2 of the supplementary study

| Amendment | Pin commit | Failed proof recorded in | Text (verbatim, protocol §13) |
|---|---|---|---|
| 1 | a798e21 | 65f0699 | **2026-12-07, owner-approved, before any fit.** Proof (c) of §7 failed as a pre-fit check (commit 65f0699): the training-encoder weights receive exactly-zero gradients and are shrunk by AdamW's decoupled weight decay; they do not stay at their initial values. It is replaced by (c′) (i)-(iii). Proof (a) is bit-identity in eval mode only, and arm 4 is reported as distributionally (not draw-) equivalent to a K=1 model in training. No model or arm changes. |
| 2 | 803b509 | 7b1d1fa | **2026-12-07, owner-approved, before any fit.** (c′)(iii) failed as a bit-identity check (commit 7b1d1fa): in 622 of 2,090 steps the clipping norm with and without the zero-gradient parameters differed by 1-2 float32 ulps (relative ≤ 2.0e-7; the clip factor differed in 9 of the 48 clipped steps). (i) passed exactly; (ii) was not evaluated. (iii) becomes "numerically equivalent" (relative differences ≤ 1e-6, §7); (i) and (ii) stay exact, and (ii) must pass before any fit. No model or arm changes. |

Amended pre-fit test as run: (c') summary: {'enc_steps': [1350, 740], 'readout_clips': 2325, 'fail_i': 0, 'fail_iii': 0, 'fail_ret': 0, 'max_rel_norm': 2.026242268872623e-07, 'max_rel_factor_clipped': 1.2313023657504874e-07, 'clipped_steps': 48, 'norm_not_bit_identical': 622} {'draws': 6, 'identical': True}
Both amendments were owner-approved before any fit; no model or arm changed.
