"""Fixed report template (PREREGISTRATION_v1 section 16). Exclusion counts precede every metric."""
COMPARISON_TITLES = {
    "A": "A (primary): 64D + Ridge vs matched 16D + Ridge",
    "B": "B: 64D + Ridge vs frozen 7-day rolling mean",
    "C": "C: 64D + MLP vs matched 16D + MLP",
    "D": "D: 64D + Ridge vs persistence",
    "E_concat": "E (exploratory): 64D + Ridge vs V0 supervised concat",
    "E_attention": "E (exploratory): 64D + Ridge vs V0 supervised attention",
}
FIT_ORDER_PREFIX = ("d16_ridge", "d64_ridge", "d16_mlp", "d64_mlp", "rolling", "persistence", "v0_")


def _table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.tolist()]) + " |")
    return lines


def _population(L, name, p):
    L += [f"### Population: {name}", "",
          f"Athletes {p['athletes']}, windows {p['windows']}, Monday-Sunday weeks {p['weeks']}, targets {p['first_target']} .. {p['last_target']}.", "",
          "#### Per-fit metric (equal-athlete standardized MAE)", "", "| Fit | Metric |", "|---|---:|"]
    for f in sorted(p["per_fit"], key=lambda f: (next((i for i, x in enumerate(FIT_ORDER_PREFIX) if f.startswith(x)), 99), f)):
        L.append(f"| {f} | {p['per_fit'][f]:.9f} |")
    L += ["", "#### Seed-aggregated metrics", "", "| Model | Metric |", "|---|---:|"]
    L += [f"| {m} | {v:.9f} |" for m, v in p["models"].items()]
    L += ["", f"#### Comparisons ({p['replicates']:,} draws, seed {p['seed']}; Delta < 0 favours the first-named model)", "",
          "| Comparison | Delta | Athlete 95% CI | Athlete half-width | Crossed 95% CI | Label | Interpretation |",
          "|---|---:|---|---:|---|---|---|"]
    for k, c in p["comparisons"].items():
        L.append(f"| {COMPARISON_TITLES.get(k, k)} | {c['delta']:+.6f} | [{c['athlete']['lower']:+.6f}, {c['athlete']['upper']:+.6f}] | "
                 f"{c['athlete']['half_width']:.6f} | [{c['crossed']['lower']:+.6f}, {c['crossed']['upper']:+.6f}] | {c['label']} | {c['interpretation']} |")
    d = p["crossed_diagnostics"]
    L += ["", f"Crossed bootstrap: fraction of draws with >= 1 athlete dropout {d['fraction_draws_with_athlete_dropout']:.4f}; "
          f"draws with no athlete remaining {d['draws_with_no_athlete_remaining']}.", "",
          "#### Per-variable equal-athlete MAE / SD (descriptive)", ""]
    vars_ = list(next(iter(p["per_variable"].values())).keys())
    L += ["| Model | " + " | ".join(vars_) + " |", "|---|" + "---:|" * len(vars_)]
    for m, v in p["per_variable"].items():
        L.append(f"| {m} | " + " | ".join(f"{v[x]:.4f}" for x in vars_) + " |")
    ad = sorted(p["athlete_delta_A"].values())
    if ad:
        q = lambda f: ad[min(len(ad) - 1, int(round(f * (len(ad) - 1))))]
        L += ["", f"Athlete-level Delta_A distribution (descriptive): min {ad[0]:+.4f}, quartiles {q(.25):+.4f} / {q(.5):+.4f} / {q(.75):+.4f}, "
              f"max {ad[-1]:+.4f}; athletes with Delta_A < 0: {sum(x < 0 for x in ad)} of {len(ad)}.", ""]


def render(results, title="SYNTH confirmation analysis report", banner=None):
    L = [f"# {title}", ""]
    if banner:
        L += [f"**{banner}**", ""]
    L += ["## 1. Data freeze and annex identity", ""]
    L += [f"- {k}: {v}" for k, v in results["identity"].items()] or ["- (none supplied)"]
    L += ["", "## 2. Duplicate resolution (data manager, key counts only)", ""]
    L += [f"- {k}: {v}" for k, v in results["duplicate_resolution"].items()] or ["- (none supplied)"]
    ex = results["exclusions"]
    L += ["", "## 3. Exclusion counts (reported before any metric)", "", "| Code | Targets |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in ex["per_code"].items()]
    L += ["", f"Athletes removed (X6): {ex['athletes_removed_X6']}. Athletes excluded from primary (X5): {ex['athletes_excluded_X5']}.", "",
          "Per athlete:", ""] + _table(ex["per_athlete"]) + ["", "Per Monday-Sunday target week:", ""] + _table(ex["per_week"])
    L += ["", "## 4-8. Analysis populations, metrics, comparisons, labels", ""]
    for name, label in (("primary", "primary (>= 14 eligible targets)"), ("ge1", ">= 1 eligible target (descriptive sensitivity, D9)")):
        p = results["populations"].get(name)
        if p is None:
            L += [f"### Population: {label}", "", "No eligible targets.", ""]
        else:
            _population(L, label, p)
    s = results["secondary_availability_cutoff"]
    L += ["## 9. Secondary: availability-time cutoff (descriptive, outside the hierarchy)", "", f"Status: **{s['status']}**."]
    if "reason" in s:
        L.append(f"Reason: {s['reason']}.")
    if "result" in s:
        _population(L, "secondary (availability cutoff)", s["result"])
    L += ["", "## 10. Notes", "", "- The athlete interval alone sets the primary label; the crossed interval only adds the qualifier.",
          "- Seeds are fixed models; metrics are averaged, predictions are never ensembled.", ""]
    return "\n".join(L) + "\n"
