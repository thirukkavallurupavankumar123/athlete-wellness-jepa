# Step 1: set-up (no training)

## Environment

- `.venv-v2`: Python 3.12.3, torch 2.8.0+cpu, numpy 2.3.5, pandas 3.0.1, pytest 8.4.2 (pinned in `v2/requirements.txt`).
- `scripts/cloud_check.py` **PASS** in both `.venv` and `.venv-v2`: max |difference| 4.72e-07, tolerance 1e-3, 0 guard denials (`step1_cloud_check.txt`).

## V2 data module (`v2/data`)

The module implements DECISIONS 1–3, 7 and 8:
- target set = V1's eligible set;
- 28-day histories, with positions before the first record marked "not yet seen";
- a 7-day purge that does not depend on the history length;
- gaps computed as log1p(integer days-since, capped at 28);
- personal baseline = masked mean and SD over u−28..u−1, fallback to population values below 7 observed days, the observed-day count kept
  as an input, SD floor 0.25;
- normaliser, target SDs and 7-day-mean fallbacks fitted on the training side only.

| Split | Train | Inner fit | Inner slice | Eval | Eval athletes | Train / eval windows reaching before the first record |
|---|---:|---:|---:|---:|---:|---:|
| 2020-Q4 | 4,672 | 3,362 | 1,114 | 1,950 | 35 | 561 / 4 |
| 2021-Q1 | 6,759 | 5,824 | 759 | 2,556 | 41 | 565 / 54 |
| 2021-Q2 | 9,150 | 7,657 | 1,278 | 2,397 | 42 | 619 / 28 |
| 2021-Q3 | 11,563 | 10,261 | 1,110 | 2,830 | 47 | 633 / 69 |
| dev | 11,775 | 10,453 | 1,128 | 2,607 | 47 | 647 / 59 |

## Tests

17 pass (`step1_tests.txt`).

**Synthetic data:**
- date guard on the calendar and on the folds;
- fold definitions and the purge check;
- the V1 eligibility rules;
- no leakage from day u (changing day u and every later day leaves all inputs, personal stats and the baseline identical);
- a reported zero-duration day vs a day with no session record;
- all-missing days (masks 0, seen flags 1, gaps counting up and capped);
- "not yet seen" prefix positions, with no crossing between athletes;
- personal-baseline fallback, SD floor and counts.

**Against frozen V1 builders, development data, all 5 splits:**
- seen flags and integer gaps equal V1's, and log1p(days)/log1p(28) equals V1's bounded gap;
- target keys and order are identical, and the counts equal robustness_dev EXPECTED;
- the inner masks are identical;
- normaliser and target SDs within 1e-12;
- the 7-day mean with fallbacks within 1e-12;
- the last 7 history days reproduce V1's `[N,7,26]` inputs (float32, 1e-6);
- 28-day histories reach before the first record in exactly the windows counted in AUDIT §8;
- no V1 imports in `v2/data`.
