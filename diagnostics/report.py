"""Builds diagnostics/DIAGNOSTIC_REPORT.md and the SVG charts from diagnostics/results.json (numbers are never typed by hand).

The lead paragraph and the ranked hypotheses live in diagnostics/narrative.py; every number in them is pulled
from results.json through the helpers below.
Usage: .venv-mlp/Scripts/python.exe -B -s -m diagnostics.report
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from diagnostics import lib  # noqa: E402

OUT = Path(__file__).resolve().parent
WELLNESS = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]
STAGE_NAMES = {"L0": "L0 raw 7-day inputs (flattened)", "L1": "L1 per-day encoder outputs (training, wellness, metadata) x 7",
               "L2": "L2 fused daily states x 7", "L2b": "L2b fused state of D-1 only", "L3": "L3 GRU final hidden",
               "L4": "L4 predictor output", "L5": "L5 ceiling: EMA target latent of TRUE next-day wellness",
               "G3": "GRU run on D-3..D-1 only", "G1": "GRU run on D-1 only"}
LADDER = ["L0", "L1", "L2", "L2b", "L3", "L4", "L5"]


def load():
    return json.loads((OUT / "results.json").read_text(encoding="utf-8"))


def f(x, n=4):
    return f"{x:.{n}f}"


def cis(c, n=4):
    return f"[{c['lower']:+.{n}f}, {c['upper']:+.{n}f}]"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def ladder_section(R):
    L = ["## 1. Information ladder (main analysis)", "",
         "Probes refitted per stage on training-period targets only (recipe in section 0). Validation equal-athlete standardized MAE; "
         "seed means over the three encoder seeds (L0 has no encoder). Lower is better.", ""]
    rows = []
    for st in LADDER + ["G3", "G1"]:
        r = []
        for key in ("d64_ridge", "d64_mlp"):
            d = R["ladder"][key][st]
            r += [" / ".join(f(v) for v in d["per_seed"].values()), f"**{f(d['mean'])}**"]
        r += [f(R["ladder"]["d16_ridge"][st]["mean"]), f(R["ladder"]["d16_mlp"][st]["mean"])]
        rows.append([STAGE_NAMES[st]] + r)
    L += table(["Stage", "64D Ridge seeds 0/1/2", "64D Ridge mean", "64D MLP seeds 0/1/2", "64D MLP mean", "16D Ridge mean", "16D MLP mean"], rows)
    c = R["checks"]["L4_reproduction"]
    L += ["", f"Frozen Stage-2 readouts applied to the freshly extracted L4: 64D Ridge {f(c['d64']['ridge'], 6)} (ref 0.572210), "
          f"64D MLP {f(c['d64']['mlp'], 6)} (ref 0.561479), 16D Ridge {f(c['d16']['ridge'], 6)} (ref 0.589958), 16D MLP {f(c['d16']['mlp'], 6)} "
          f"(ref 0.581728); predictions bit-identical to the frozen inference layer: {c['d64']['identical_predictions'] and c['d16']['identical_predictions']}. "
          "These frozen readouts chose alpha/stopping on validation; the ladder's L4 row uses the inner-slice recipe, so the gap between the two "
          "is the optimism of validation-based readout selection.", "",
          "![Information ladder](ladder.svg)", "", "### Stage-to-stage jumps (Delta = later stage - earlier stage; negative = later stage better; paired athlete bootstrap, 2,000 draws, seed 1729)", ""]
    rows = []
    for jump in R["jumps"]["d64_ridge"]:
        rr = R["jumps"]["d64_ridge"][jump]; rm = R["jumps"]["d64_mlp"][jump]
        rows.append([jump, f"{rr['delta']:+.4f}", cis(rr["ci"]), f"{rm['delta']:+.4f}", cis(rm["ci"])])
    L += table(["Jump (64D)", "Ridge Delta", "Ridge 95% CI", "MLP Delta", "MLP 95% CI"], rows)
    L += ["", "### 64D minus 16D at each stage (same probe recipe)", ""]
    rows = [[st, f"{R['width_contrast'][f'ridge_{st}']['delta_64_minus_16']:+.4f}", cis(R["width_contrast"][f"ridge_{st}"]["ci"]),
             f"{R['width_contrast'][f'mlp_{st}']['delta_64_minus_16']:+.4f}", cis(R["width_contrast"][f"mlp_{st}"]["ci"])]
            for st in LADDER[1:] + ["G3", "G1"]]
    L += table(["Stage", "Ridge 64-16", "95% CI", "MLP 64-16", "95% CI"], rows)
    return L


def health_section(R):
    L = ["", "## 2. Representation health (validation representations; seed means)", "",
         "Effective rank = exp(entropy of the centered covariance spectrum). Near-dead = variance < 1e-4. Mean |corr| over live dimensions.", ""]
    rows = []
    for st in LADDER + ["G3", "G1"]:
        for w in ("64", "16") if st != "L0" else ("0",):
            h = R["health"].get(f"{st}_d{w}")
            if h:
                rows.append([st, "inputs" if w == "0" else f"{w}D", h["dims"], f(h["effective_rank"], 1), f(h["effective_rank_fraction"], 3),
                             f(h["top1_share"], 3), f(h["top3_share"], 3), f(h["top5_share"], 3), f(h["near_dead_dims"], 1), f(h["mean_abs_corr"], 3)])
    return L + table(["Stage", "Model", "Dims", "Eff. rank", "Eff. rank / dims", "Top-1 var", "Top-3 var", "Top-5 var", "Near-dead dims", "Mean |corr|"], rows)


def per_target_section(R):
    L = ["", "## 3. Per-target MAE / SD along the ladder (64D, seed means)", "",
         "Bold marks, for each target and probe family, the information step (L0->L3 or L3->L4) with the larger MAE increase, when "
         "positive (a real loss). 'L4 - L5' is the remaining gap to the target-latent ceiling (not a loss step; mostly next-day "
         "unpredictability).", ""]
    for fam in ("ridge", "mlp"):
        d = R["ladder"][f"d64_{fam}"]
        rows = []
        for i, v in enumerate(WELLNESS):
            vals = [d[st]["per_variable"][i] for st in ("L0", "L3", "L4", "L5")]
            steps = {"L0->L3": vals[1] - vals[0], "L3->L4": vals[2] - vals[1]}
            worst = max(steps, key=steps.get)
            marks = [f"**{steps[k]:+.4f}**" if k == worst and steps[k] > 0 else f"{steps[k]:+.4f}" for k in steps]
            rows.append([v] + [f(x) for x in vals] + marks + [f"{vals[2] - vals[3]:+.4f}"])
        L += [f"**{fam.upper()} probes**", ""] + table(["Target", "L0", "L3", "L4", "L5 ceiling", "L0->L3", "L3->L4", "L4 - L5"], rows) + [""]
    return L


def binned_table(rows):
    out = []
    for r in rows:
        out.append([r["bin"], r["windows"], r["athletes"], f(r["64D+MLP"]), f(r["7-day mean"]), f(r["concat"]),
                    f"{r['64D minus 7-day mean']:+.4f} {cis(r['ci vs 7-day mean'], 3)}", f"{r['64D minus concat']:+.4f} {cis(r['ci vs concat'], 3)}"])
    return table(["Bin", "Windows", "Athletes", "64D+MLP", "7-day mean", "concat", "64D - 7-day (95% CI)", "64D - concat (95% CI)"], out)


def anatomy_section(R):
    A = R["anatomy"]
    L = ["", "## 4. Error anatomy: frozen 64D + MLP (all 9 frozen fits, metrics averaged) vs 7-day mean and supervised concat", "",
         "### 4a. Athlete-level bias vs within-athlete error", "",
         "MSE decomposition in standardized units, per athlete and target: mean e^2 = bias^2 + within-athlete variance, averaged with equal "
         "athletes and targets. 'Oracle de-biased MAE' subtracts each athlete's own mean validation error (an in-sample oracle, for scale only).", ""]
    rows = [[m, f(b["bias_share_of_mse"], 3), cis(b["ci"], 3), f(b["mae"]), f(b["mae_after_oracle_athlete_debias"]),
             " / ".join(f(q, 2) for q in b["per_athlete_bias_share_quartiles"])] for m, b in A["bias"].items()]
    L += table(["Model", "Bias share of MSE", "95% CI", "MAE", "Oracle de-biased MAE", "Per-athlete share min/q1/med/q3/max"], rows)
    L += ["", f"### 4b. Error by tercile of swing = mean_v |truth - 7-day mean| / SD (thresholds {f(A['swing_thresholds'][0], 3)}, {f(A['swing_thresholds'][1], 3)})", ""]
    L += binned_table(A["swing_terciles"]) + ["", "![Error by swing tercile](swing.svg)", "", "### 4c. Dispersion and calibration (pooled validation windows; raw units)", "",
          "SD ratio = prediction SD / truth SD (pooled); within-athlete = after removing each athlete's mean. Calibration: OLS truth = a + b * prediction.", ""]
    rows = []
    for i, v in enumerate(WELLNESS):
        r = [v]
        for m in ("64D+MLP", "7-day mean", "concat"):
            d = A["dispersion"][m][i]
            r += [f"{f(d['sd_ratio'], 2)} / {f(d['within_athlete_sd_ratio'], 2)}", f"{f(d['calibration_slope'], 2)} ({f(d['calibration_intercept'], 2)}); within {f(d['within_athlete_calibration_slope'], 2)}"]
        rows.append(r)
    L += table(["Target", "64D SD ratio pooled / within", "64D slope (intercept); within-athlete slope", "7-day SD ratio", "7-day slope",
                "concat SD ratio", "concat slope"], rows)
    for key, title in (("by_n_wellness_days", "4d-i. By observed wellness days in D-7..D-1"), ("by_n_training_days", "4d-ii. By training days in D-7..D-1"),
                       ("by_gap_since_last_wellness", "4d-iii. By days since the last wellness report (as of D)"), ("by_weekday", "4e. By target day of week")):
        L += ["", f"### {title}", ""] + binned_table(A[key])
    return L


def ablation_section(R):
    L = ["", "## 5. Input ablation (inference only; frozen encoders and frozen readouts)", "",
         "Each group is replaced by its frozen 'missing' encoding (standardized value 0, mask 0, presence flag 0; metadata: never-seen state, "
         "seen flags 0 and bounded gaps 1). Delta = ablated - intact MAE; positive = the group carried information the pipeline uses.", ""]
    names = sorted({k.split("|", 1)[1] for k in R["ablation"]})
    rows = []
    for n in names:
        for key in ("d64_mlp", "d64_ridge", "d16_mlp"):
            a = R["ablation"][f"{key}|{n}"]
            rows.append([n, key.replace("_", " + ").replace("d64", "64D").replace("d16", "16D"), f"{a['delta']:+.4f}", cis(a["ci"])] +
                        [f"{a['delta_per_target'][v]:+.4f}" for v in WELLNESS])
    L += table(["Ablated group", "Pipeline", "Delta MAE", "95% CI"] + WELLNESS, rows)
    return L + ["", "![Ablation](ablation.svg)"]


def temporal_section(R):
    L = ["", "## 6. Temporal reach", ""]
    rows = []
    for key in ("d64_ridge", "d64_mlp", "d16_ridge", "d16_mlp"):
        d, j = R["ladder"][key], R["jumps"][key]
        rows.append([key, f(d["L2b"]["mean"]), f(d["G1"]["mean"]), f(d["G3"]["mean"]), f(d["L3"]["mean"]),
                     f"{-j['L3->G3']['delta']:+.4f} {cis({'lower': -j['L3->G3']['ci']['upper'], 'upper': -j['L3->G3']['ci']['lower']})}"])
    L += table(["Pipeline", "L2b (D-1 state)", "GRU on D-1", "GRU on D-3..D-1", "L3 GRU on D-7..D-1", "L3 - G3 (negative = D-7..D-4 adds information; 95% CI)"], rows)
    return L


def charts(R):
    ladder = R["ladder"]
    lib.svg_lines(OUT / "ladder.svg", "Information ladder (validation MAE, probes refitted per stage)", LADDER,
                  [("64D MLP probe", [ladder["d64_mlp"][s]["mean"] if s != "L5" else None for s in LADDER], "#c0392b"),
                   ("64D Ridge probe", [ladder["d64_ridge"][s]["mean"] if s != "L5" else None for s in LADDER], "#2471a3"),
                   ("16D MLP probe", [ladder["d16_mlp"][s]["mean"] if s != "L5" else None for s in LADDER], "#e6a09a"),
                   ("16D Ridge probe", [ladder["d16_ridge"][s]["mean"] if s != "L5" else None for s in LADDER], "#9cc3e0")],
                  [("concat", 0.563326, "#7d3c98"), ("7-day mean", 0.573332, "#1e8449")])
    t = R["anatomy"]["swing_terciles"]
    lib.svg_bars(OUT / "swing.svg", "Validation MAE by swing tercile", [r["bin"] for r in t],
                 [(m, [r[m] for r in t], c) for m, c in (("64D+MLP", "#c0392b"), ("7-day mean", "#1e8449"), ("concat", "#7d3c98"))], "MAE")
    names = sorted({k.split("|", 1)[1] for k in R["ablation"]})
    short = [n.split(" (")[0] for n in names]
    lib.svg_bars(OUT / "ablation.svg", "Ablation: change in validation MAE (64D)", short,
                 [(k, [R["ablation"][f"{k}|{n}"]["delta"] for n in names], c) for k, c in (("d64_mlp", "#c0392b"), ("d64_ridge", "#2471a3"))], "Delta MAE")


def render():
    from diagnostics import narrative
    R = load()
    charts(R)
    L = ["# Diagnostic report: where the frozen Stage-2 64D JEPA + MLP pipeline loses information", "",
         "*Diagnostics only, separate from the locked retrospective study (RETRO_PROTOCOL_v1.1). Development data only: probes fitted on "
         "training-period targets (<= 2021-06-30), evaluated on validation (2021-07-08..2021-09-30). The test period was not loaded. "
         "Nothing was fixed or retrained.*", "", "## Lead", ""] + narrative.lead(R) + ["", "## 0. Setup and checks", ""] + narrative.setup(R)
    L += ladder_section(R) + health_section(R) + per_target_section(R) + anatomy_section(R) + ablation_section(R) + temporal_section(R)
    L += ["", "## Ranked hypotheses (not implemented)", ""] + narrative.hypotheses(R) + [""]
    (OUT / "DIAGNOSTIC_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written", OUT / "DIAGNOSTIC_REPORT.md")


if __name__ == "__main__":
    render()
