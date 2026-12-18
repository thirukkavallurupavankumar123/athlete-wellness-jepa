"""Verbatim extraction of frozen definitions (package decision A placeholders).

READ-ONLY. Opens frozen source files in text mode only to quote exact line
ranges, and hashes each file with SHA-256. Writes only to the output path.

Usage: python -I -B extract_definitions.py <synth_root> <out.md>
"""
import hashlib, os, sys, datetime

S = "synth/synth_v0/"
SECTIONS = [
 ("a. Historical primary-history wellness eligibility rule (H=7 windows)",
  "A window exists for target day D of athlete a when ALL of the following hold "
  "(quoted below): (1) D has a complete seven-variable wellness report "
  "(`wellness_complete`); (2) D has at least H=7 preceding rows in the athlete's "
  "calendar, which starts at the athlete's first evidence date (`candidates >= H`), "
  "so D-7..D-1 are exactly the seven preceding calendar days; (3) the development "
  "windows are restricted to `cohort_inclusive`, i.e. `n_wellness_days > 0`: at "
  "least ONE of D-7..D-1 has at least one usable wellness variable "
  "(`wellness_observed` = any of the seven `obs_*` masks). Nothing is required of "
  "training history (training-present is a reporting cohort only). The split label "
  "comes from the target date with a 7-day purge at the start of validation/test. "
  "Stage-2 reads exactly these frozen manifests (11,775 train / 2,607 validation "
  "windows) and re-checks that the history is the seven causal calendar days.",
  [(S + "calendar_pipeline.py", 204, 235),
   (S + "calendar_pipeline.py", 128, 135),
   (S + "calendar_pipeline.py", 193, 201),
   (S + "calendar_pipeline.py", 260, 264),
   ("synth/run_calendar_baselines.py", 85, 92),
   ("synth/synth_v1/stage2/data.py", 39, 42),
   ("synth/synth_v1/stage2/data.py", 46, 60)]),
 ("b. Metadata builder: training_seen, wellness_seen, bounded gaps, G_cap, start of history",
  "G_cap = `days_since_cap` = **28** days. For each modality m, `last` is the most "
  "recent date at or before day t (inclusive of t itself) on which m was observed, "
  "forward-filled within athlete. `m_seen = last.notna()`. The gap is `t - last` in "
  "days, so it is **0 on a day with an observation of m**; when m has never been "
  "observed the gap is NaN and is filled with G_cap, then clipped to G_cap. The model "
  "input is `bounded_log_gap_m = log1p(min(gap, 28)) / log1p(28)` in [0, 1]. "
  "Start of history: each athlete's calendar starts at the first evidence date "
  "(first session record OR first non-blank wellness report, whichever modality "
  "comes first) and runs to the export end. Before the first observation of a "
  "modality, `m_seen = False` and the bounded gap is 1.0 (gap = 28). "
  "Note for the package's run-in rule A: the frozen code uses L <= t "
  "(same-day observation gives gap 0), not L < t.",
  [(S + "calendar_pipeline.py", 31, 41),
   (S + "calendar_pipeline.py", 67, 72),
   (S + "calendar_pipeline.py", 115, 122),
   (S + "calendar_pipeline.py", 128, 142),
   (S + "soccermon.py", 25, 34),
   (S + "calendar_features.py", 96, 104)]),
 ("c. Persistence baseline and its no-observation fallback",
  "Per variable, persistence predicts the LAST OBSERVED raw value of that variable "
  "inside the H7 history D-7..D-1 (most recent day first). If the variable has no "
  "observation in D-7..D-1, it predicts the athlete's training-period mean of that "
  "variable (`own`), and if the athlete has no training-period mean (absent from the "
  "fit rows), the training-period population mean. The athlete and population means "
  "come from `MeanReference.fit` on calendar rows with date in 2020-01-01..2021-06-30.",
  [(S + "calendar_baselines.py", 26, 52),
   (S + "calendar_baselines.py", 55, 61),
   (S + "calendar_pipeline.py", 322, 327)]),
 ("d. 7-day rolling mean and fallback order",
  "Per variable, `rolling_mean_7d` is the mean of the finite raw values in the last "
  "k=7 history days (all of D-7..D-1). If the count is 0 it falls back to "
  "`filled_last` (the persistence prediction). With k = H = 7, count = 0 implies no "
  "observation in the window, so the effective fallback order is: 7-day mean -> "
  "athlete training-period mean -> training-period population mean.",
  [(S + "calendar_baselines.py", 55, 69)]),
 ("e. Event date vs availability/submission timestamp",
  "Windows and inputs are built by **EVENT DATE** only. Wellness dates are the row "
  "dates of the wide CSV matrices (DD.MM.YYYY); session dates are the `date` field "
  "of each session.json record, whose schema is exactly {date, duration, rpe, srpe}. "
  "No submission/availability timestamp is read anywhere in the adapter, and "
  "history rows are selected purely as the seven calendar dates preceding D.",
  [(S + "soccermon.py", 70, 73),
   (S + "soccermon.py", 89, 95),
   (S + "soccermon.py", 145, 159),
   (S + "soccermon.py", 167, 180),
   (S + "calendar_pipeline.py", 260, 262)]),
 ("f. Primary-metric implementation",
  "Aggregation order: per athlete and per variable, mean |prediction - truth| over "
  "that athlete's windows -> mean over athletes (equal weight) -> divide by the "
  "variable's frozen training SD -> mean over the 7 variables. (Division by a "
  "per-variable constant commutes with the athlete mean, so this equals the "
  "package's stated order.) Target SDs are `DayStandardizer.wellness_scale` = "
  "population SD (ddof=0, NaN-skipping) of each wellness variable over UNIQUE "
  "calendar rows with date in 2020-01-01..2021-06-30 (training_day_mask), not over "
  "repeated window copies; a constant SD (<1e-6) would be replaced by 1. Stage-2 "
  "asserts that the normalizer was fitted on 18,613 unique calendar rows of 46 "
  "athletes with permitted range ['2020-01-01','2021-06-30'] and no fold. "
  "Yes: SDs were fitted on training-period rows only.",
  [(S + "calendar_metrics.py", 19, 24),
   (S + "calendar_metrics.py", 27, 36),
   (S + "calendar_metrics.py", 50, 54),
   ("synth/synth_v1/stage1_metrics.py", 7, 25),
   ("synth/synth_v1/stage2/evaluation.py", 99, 104),
   (S + "calendar_features.py", 31, 46),
   (S + "calendar_features.py", 58, 62),
   (S + "calendar_features.py", 83, 89),
   (S + "calendar_pipeline.py", 322, 327),
   ("synth/synth_v1/stage2/data.py", 47, 50)]),
 ("Feature order (supporting item 8)",
  "Per day: training 6 (3 standardized values + 3 validity masks), wellness 14 "
  "(7 standardized values + 7 masks), metadata 6, i.e. 26 inputs per day x 7 days. "
  "Missing values are zero AFTER scaling, with the mask kept at 0.",
  [(S + "calendar_pipeline.py", 18, 22),
   (S + "supervised_gru.py", 41, 50),
   (S + "calendar_features.py", 91, 98)]),
]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main(root, out):
    root = os.path.abspath(root)
    cache, hashes = {}, {}
    lines = ["# Frozen definitions (verbatim)", "",
             f"Generated {datetime.datetime.now(datetime.timezone.utc).isoformat()} by "
             "confirmation_prep/extract_definitions.py (read-only). Every code block is an "
             "exact, unedited line range of the frozen file named above it. Line numbers are "
             "1-based and inclusive. Text outside code blocks is commentary, not a paraphrase "
             "used in place of the code.", ""]
    for title, note, refs in SECTIONS:
        lines += [f"## {title}", "", note, ""]
        for rel, a, b in refs:
            p = os.path.join(root, rel)
            if rel not in cache:
                with open(p, encoding="utf-8") as f:
                    cache[rel] = f.read().split("\n")
                hashes[rel] = sha256(p)
            src = cache[rel]
            if b > len(src):
                raise SystemExit(f"Line range outside file: {rel}:{a}-{b}")
            lines += [f"`{rel}:{a}-{b}` (sha256 `{hashes[rel]}`)", "", "```python"]
            lines += [f"{i:>4}  {src[i-1]}" for i in range(a, b + 1)]
            lines += ["```", ""]
    lines += ["## Quoted file hashes", "", "| File | SHA-256 |", "|---|---|"]
    lines += [f"| `{k}` | `{v}` |" for k, v in sorted(hashes.items())]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}: {sum(len(r) for _, _, r in SECTIONS)} quotes from {len(hashes)} files")


if __name__ == "__main__":
    main(*sys.argv[1:3])
