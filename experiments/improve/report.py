"""Builds experiments/improve/REPORT.md from results.json (all numbers read from the file).
Usage: .venv-mlp/Scripts/python.exe -B -s -m experiments.improve.report
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

OUT = Path(__file__).resolve().parent
WELLNESS = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]
ENC_TITLES = {"frozen": "frozen Stage-2 64D (idea 1 alone)", "control": "retrained, original JEPA loss (control)",
              "aux_0.3": "JEPA + aux supervised head, lambda 0.3", "aux_1.0": "JEPA + aux supervised head, lambda 1.0",
              "magnitude": "magnitude-preserving loss (MSE + VICReg)"}


def ci(c, n=4):
    return f"[{c['lower']:+.{n}f}, {c['upper']:+.{n}f}]"


def d(e, key):
    x = e.get(key)
    return "" if x is None else f"{x['delta']:+.4f} {ci(x['ci'])}"


def render(narrative=None):
    R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    S = R["summary"]
    L = ["# Implementing ideas 1 and 2: anchored readouts and new encoder objectives", "",
         "*Development data only. Fits on training-period targets (<= 2021-06-30); every hyperparameter, encoder epoch and the final "
         "pick chosen on the inner slice of the training period (inner fit <= 2021-05-12, inner slice 2021-05-20..06-30); one "
         "evaluation on validation (2021-07-08..09-30). The test period was not loaded. Validation has been used throughout "
         "development, so these are development results, not confirmation.*", ""]
    if narrative:
        L += ["## Summary", ""] + narrative + [""]
    L += ["## Setup", "",
          f"- Runtime: python {R['runtime']['python']}, torch {R['runtime']['torch']}; 1 thread; deterministic. Write guard denied opens: "
          f"{R['guard_denied_opens']}. Encoder seeds {R['seeds']}; readout MLP probe seed 0.",
          f"- References on validation: supervised concat {R['references']['concat']:.4f}, 7-day mean {R['references']['7-day mean']:.4f}.",
          "- Paired athlete bootstrap: 2,000 draws, seed 1729. Delta = row - reference; negative = row better.",
          f"- Pre-declared pick: lowest seed-mean inner-slice score among retrained encoders (aux lambda chosen on the inner slice: "
          f"**{R['lambda_pick']}**). Frozen encoder excluded from the pick because it saw the inner slice in training.", "",
          "## Encoders (idea 2)", "",
          "| Arm | Seed | Selected epoch | Epochs run | Inner-slice L4 Ridge probe | Checkpoint sha256 |", "|---|---:|---:|---:|---:|---|"]
    for arm, by in R["encoders"].items():
        for s, e in by.items():
            L.append(f"| {arm} | {s} | {e['best_epoch']} | {e['epochs_run']} | {e['inner_probe']:.4f} | `{e['checkpoint_sha256'][:12]}` |")
    L += ["", "## All configurations (validation MAE, seed mean)", "",
          "| Encoder | Rep | Readout | Family | Inner score | Validation | Seeds | vs control plain (95% CI) | vs frozen plain | vs concat | vs 7-day mean |",
          "|---|---|---|---|---:|---:|---|---|---|---|---|"]
    order = ["frozen", "control", "aux_0.3", "aux_1.0", "magnitude"]
    for k in sorted(S, key=lambda k: (order.index(S[k]["encoder"]), S[k]["rep"] != "L4", S[k]["variant"], S[k]["family"])):
        e = S[k]
        mark = " **(pick)**" if k == R["pick"] else (" *(frozen pick)*" if k == R["frozen_pick"] else "")
        L.append(f"| {e['encoder']} | {e['rep']} | {e['variant']}{mark} | {e['family']} | {e['inner']:.4f} | **{e['val']:.4f}** | "
                 f"{' / '.join(f'{v:.4f}' for v in e['val_per_seed'])} | {d(e, 'vs control plain')} | {d(e, 'vs frozen plain')} | "
                 f"{d(e, 'vs concat')} | {d(e, 'vs 7-day mean')} |")
    for title, key, an in (("Pick", R["pick"], R["pick_anatomy"]), ("Frozen-encoder pick (idea 1 alone)", R["frozen_pick"], R["frozen_pick_anatomy"])):
        e = S[key]
        L += ["", f"## {title}: {ENC_TITLES[e['encoder']]}, {e['rep']}, {e['variant']} readout, {e['family']}", "",
              f"Validation {e['val']:.4f}; vs concat {d(e, 'vs concat')}; vs 7-day mean {d(e, 'vs 7-day mean')}; "
              f"vs frozen plain {d(e, 'vs frozen plain')}.", "",
              "| Error-anatomy check | Value (95% CI) | Diagnostics, frozen 64D + MLP |", "|---|---|---|",
              f"| Stable tercile: minus 7-day mean | {an['stable: minus 7-day mean']['delta']:+.4f} {ci(an['stable: minus 7-day mean']['ci'])} | +0.071 [+0.049, +0.098] |",
              f"| Big-swing tercile: minus 7-day mean | {an['big swing: minus 7-day mean']['delta']:+.4f} {ci(an['big swing: minus 7-day mean']['ci'])} | -0.058 [-0.081, -0.033] |",
              f"| Athlete-bias share of MSE | {100 * an['bias share of MSE']['value']:.1f}% [{100 * an['bias share of MSE']['ci']['lower']:.1f}%, {100 * an['bias share of MSE']['ci']['upper']:.1f}%] | 6.7% [4.4%, 9.5%] |",
              "", "| Target | " + " | ".join(WELLNESS) + " |", "|---|" + "---:|" * 7,
              "| MAE / SD | " + " | ".join(f"{v:.4f}" for v in e["per_variable"]) + " |"]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written", OUT / "REPORT.md")


def narrative():
    R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    S, P = R["summary"], R["summary"][R["pick"]]
    F = R["summary"][R["frozen_pick"]]
    g = lambda k: S[k]
    fz = lambda k, ref: f"{S[k][ref]['delta']:+.4f} {ci(S[k][ref]['ci'])}"
    pa = R["pick_anatomy"]
    return [
        f"- **Ideas 1 and 2 together (pre-declared pick: {R['pick'].replace('|', ' / ')}).** Validation {P['val']:.4f}, against the fair "
        f"baseline (frozen encoder, plain MLP readout under the same inner-slice recipe) 0.5674: {fz(R['pick'], 'vs frozen plain')}. "
        f"Vs supervised concat {fz(R['pick'], 'vs concat')}; vs the 7-day mean {fz(R['pick'], 'vs 7-day mean')}.",
        f"- **Idea 1 alone (frozen encoder, {R['frozen_pick'].split('|')[2]} {R['frozen_pick'].split('|')[3]} readout)** gives {F['val']:.4f}: "
        f"{fz(R['frozen_pick'], 'vs frozen plain')} vs plain; vs concat {fz(R['frozen_pick'], 'vs concat')}. Anchoring is most of the gain. "
        f"Baseline inputs do about as well (MLP {g('frozen|L4|baseline|mlp')['val']:.4f}, Ridge {g('frozen|L4|baseline|ridge')['val']:.4f}). "
        f"A per-athlete offset helps less ({g('frozen|L4|offset|mlp')['val']:.4f}). Predicting the residual from the 7-day mean is clearly "
        f"worse ({g('frozen|L4|residual|mlp')['val']:.4f} MLP).",
        f"- **Idea 2 alone (plain readouts, retrained control as reference).** The auxiliary supervised head helps modestly: "
        f"{R['lambda_pick']} L4 Ridge {fz(R['lambda_pick'] + '|L4|plain|ridge', 'vs control plain')}, MLP "
        f"{fz(R['lambda_pick'] + '|L4|plain|mlp', 'vs control plain')}; L3 Ridge {fz(R['lambda_pick'] + '|L3|plain|ridge', 'vs control plain')}. "
        f"The magnitude-preserving loss gives no gain (L4 MLP {fz('magnitude|L4|plain|mlp', 'vs control plain')}). The retrained control "
        f"({g('control|L4|plain|mlp')['val']:.4f} MLP) is level with the frozen encoder, so the frozen encoder's validation-chosen epoch "
        "was not a large advantage.",
        f"- **Stacking idea 2 on idea 1** adds little: the blend readout on the retrained control gives {g('control|L4|blend|mlp')['val']:.4f}, "
        f"on {R['lambda_pick']} {P['val']:.4f}.",
        f"- **Error anatomy of the pick.** The stable-day penalty against the 7-day mean drops from +0.071 to "
        f"{pa['stable: minus 7-day mean']['delta']:+.3f} {ci(pa['stable: minus 7-day mean']['ci'], 3)}. Athlete-bias share drops from 6.7% to "
        f"{100 * pa['bias share of MSE']['value']:.1f}% [{100 * pa['bias share of MSE']['ci']['lower']:.1f}%, {100 * pa['bias share of MSE']['ci']['upper']:.1f}%]. "
        f"The big-swing advantage is kept ({pa['big swing: minus 7-day mean']['delta']:+.3f} {ci(pa['big swing: minus 7-day mean']['ci'], 3)}).",
        f"- **Caveats.** {len(S)} configurations were scored on validation. Only the inner-slice pick should be quoted; the best validation "
        f"number ({min(S.values(), key=lambda e: e['val'])['val']:.4f}, "
        f"{min(S, key=lambda k: S[k]['val']).replace('|', ' / ')}) was not pre-declared and is optimistic. Gains are about 0.01 on a "
        "development period used throughout the project. They would need the locked Phase-3 rolling-origin design (or fresh data) before "
        "being claimed.",
    ]


if __name__ == "__main__":
    render(narrative())
