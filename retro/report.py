"""Fixed report template (RETRO_PROTOCOL_v1.1 section 9, step 2c).

Section A: development-validation evidence. Section B: previously exposed test evidence.
Section C: statement that independent confirmation is unavailable.
check_wording() refuses the reserved words: "confirmed" and "untouched" anywhere, "independent" anywhere
except the fixed section-C statement.
"""
import re

from . import labels as lb

TITLE = "SYNTH retrospective evidence on the previously exposed V0 test period"
BANNER = ("Retrospective evidence on a previously exposed test period (2021-10-08..2021-12-31, evaluated once at V0). "
          "This is not confirmation.")
SECTION_C = ("Independent confirmation is unavailable: SoccerMon 2020-2021 is the only data available, its last test "
             "period was exposed at V0, and fresh-data acquisition is permanently out of scope. No result in this "
             "report is confirmation evidence.")
V0_KNOWN = [("supervised concat", 0.585765), ("supervised attention", 0.589111), ("supervised GRU", 0.591781),
            ("7-day rolling mean", 0.598357), ("supervised MLP", 0.605899), ("V0 16D JEPA + Ridge", 0.615212),
            ("persistence", 0.617890), ("supervised attention, wellness-only", 0.595419)]
TITLES = {"A": "A (primary): 64D + Ridge vs 16D + Ridge", "C": "C: 64D + MLP vs 16D + MLP",
          "B": "B: 64D + Ridge vs 7-day rolling mean", "D": "D: 64D + Ridge vs persistence",
          "E_ridge_concat": "E: 64D + Ridge vs V0 concat", "E_ridge_attention": "E: 64D + Ridge vs V0 attention",
          "E_ridge_gru": "E: 64D + Ridge vs V0 GRU", "E_mlp_concat": "E: 64D + MLP vs V0 concat",
          "E_mlp_attention": "E: 64D + MLP vs V0 attention", "E_mlp_gru": "E: 64D + MLP vs V0 GRU"}


class WordingError(ValueError):
    pass


def check_wording(text):
    if re.search(r"confirmed", text, re.I):
        raise WordingError("reserved word 'confirmed' in report")
    if re.search(r"untouched", text, re.I):
        raise WordingError("reserved word 'untouched' in report")
    for line in text.splitlines():
        if re.search(r"independent", line, re.I) and line.strip() != SECTION_C:
            raise WordingError(f"'independent' outside the fixed section-C statement: {line[:80]}")
    return text


def _ci(c):
    return f"[{c['lower']:+.6f}, {c['upper']:+.6f}]"


def _population(L, title, p):
    L += [f"### {title}", "",
          f"Athletes {p['athletes']}, windows {p['windows']}, Monday-Sunday weeks {p['weeks']}, targets {p['first_target']}..{p['last_target']}."]
    if "excluded_lt14" in p:
        L.append(f"Excluded (< 14 eligible windows): {p['excluded_lt14']['athletes']} athletes, {p['excluded_lt14']['windows']} windows.")
    L += ["", "#### Per-fit metrics (each frozen fit scored separately)", "", "| Fit | Metric |", "|---|---:|"]
    L += [f"| {f} | {v:.9f} |" for f, v in sorted(p["per_fit"].items())]
    L += ["", "#### Seed-aggregated metrics", "", "| Model | Metric |", "|---|---:|"]
    L += [f"| {m} | {v:.9f} |" for m, v in p["models"].items()]
    L += ["", f"#### Contrasts ({p['replicates']:,} draws, seed {p['seed']}; Delta = first - second, negative favours the 64D model)", "",
          "| Contrast | Delta | % vs comparator | Athlete 95% CI | Athlete half-width (h = 0.009) | Crossed 95% CI | Crossed half-width | Label |",
          "|---|---:|---:|---|---:|---|---:|---|"]
    for k, c in p["contrasts"].items():
        L.append(f"| {TITLES.get(k, k)} | {c['delta']:+.6f} | {c['pct_change_vs_comparator']:+.2f}% | {_ci(c['athlete_ci'])} | "
                 f"{c['athlete_half_width']:.6f} | {_ci(c['crossed_ci'])} | {c['crossed_half_width']:.6f} | {c['label']} |")
    L += ["", "#### Retention ratio (Delta_test / Delta_dev)", ""]
    for k in ("A", "C"):
        c = p["contrasts"].get(k)
        if c:
            r = c["retention_ratio"]
            L.append(f"- {k}: Delta_test {c['delta']:+.6f}, Delta_dev {c['delta_dev']:+.6f}, retention ratio "
                     f"{'n/a' if r is None else f'{r:.4f}'}.")
            statement = c["reproduction_statement"]
            if statement:
                L.append(f"- {k}: {statement if statement.endswith('.') else statement + '.'}")
    L += ["", "#### Per-athlete distribution of Delta (seed-aggregated athlete composites)", "",
          "| Contrast | n | min | q25 | median | q75 | max | athletes with Delta < 0 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, c in p["contrasts"].items():
        q = c["per_athlete_delta"]
        L.append(f"| {k} | {q['n']} | {q['min']:+.4f} | {q['q25']:+.4f} | {q['median']:+.4f} | {q['q75']:+.4f} | {q['max']:+.4f} | {q['count_negative']} |")
    vars_ = list(next(iter(p["per_variable"].values())).keys())
    L += ["", "#### Per-variable equal-athlete MAE / SD", "", "| Model | " + " | ".join(vars_) + " |", "|---|" + "---:|" * len(vars_)]
    for m, v in p["per_variable"].items():
        L.append(f"| {m} | " + " | ".join(f"{v[x]:.4f}" for x in vars_) + " |")
    d = p["crossed_diagnostics"]
    L += ["", f"Crossed bootstrap: fraction of draws with athlete dropout {d['fraction_draws_with_athlete_dropout']:.4f}; "
          f"draws with no athlete remaining {d['draws_with_no_athlete_remaining']}.", ""]


def render(results):
    """results: {'dev': {...}, 'pipeline_check': {...}, 'windows': {...}, 'populations': {...}, 'consistency': {...}}"""
    L = [f"# {TITLE}", "", f"**{BANNER}**", "",
         "## A. Development-validation evidence (Stage 2, validation 2021-07-08..2021-09-30, training + wellness, seed means)", "",
         "| Readout | 16D | 64D | Delta_dev (64D - 16D) | % |", "|---|---:|---:|---:|---:|"]
    for k, name in (("A", "Ridge"), ("C", "MLP")):
        d = lb.DEV[k]
        L.append(f"| {name} | {d['d16']:.6f} | {d['d64']:.6f} | {d['d64'] - d['d16']:+.6f} | {100 * (d['d64'] - d['d16']) / d['d16']:+.2f}% |")
    L += ["", "## B. Previously exposed test evidence (2021-10-08..2021-12-31)", "",
          "### B.0 Exposure", "", "Known V0 test results (seed means) before this analysis:", "",
          "| V0 model | Metric |", "|---|---:|"] + [f"| {n} | {v:.6f} |" for n, v in V0_KNOWN]
    L += ["", "The Stage-2 16D + Ridge fits are byte-identical to the V0 16D JEPA + Ridge checkpoints and probes, so the "
          "16D + Ridge arm of contrast A was already scored on this period at V0.", ""]
    pc = results["pipeline_check"]
    L += ["### B.1 Pipeline check (2a)", "", f"Status: **{'PASSED' if pc['passed'] else 'FAILED'}** (tolerance {pc['tolerance']}).",
          f"Windows {pc['windows']}, athletes {pc['athletes']}; keys equal the V0 test manifest: {pc['keys_equal_v0_manifest']}.", "",
          "| Fit / model | Re-scored | Saved / listed | abs diff | pass |", "|---|---:|---:|---:|---|"]
    for r in pc["rows"]:
        L.append(f"| {r['name']} | {r['new']:.9f} | {r['reference']:.9f} | {r['abs_diff']:.1e} | {'yes' if r['pass'] else 'NO'} |")
    cons = results.get("consistency", {})
    if cons:
        L += ["", f"Consistency: Stage-2 16D + Ridge vs V0 jepa_both, max abs metric difference {cons['max_abs_diff']:.1e} "
              f"({'within' if cons['pass'] else 'OUTSIDE'} 1e-6)."]
    w = results["windows"]
    L += ["", "### B.2 Windows and exclusions", "", f"Candidate test-period calendar rows {w['candidate_calendar_rows']} "
          f"over {w['athletes_with_calendar_rows']} athletes.", "", "| Reason | Targets |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in w["by_reason"].items()]
    for key, title in (("primary_ge1", "B.3 Primary population: all athletes with >= 1 eligible window"),
                       ("sensitivity_ge14", "B.4 Sensitivity population: athletes with >= 14 eligible windows")):
        L.append("")
        _population(L, title, results["populations"][key])
    L += ["## C. Confirmation status", "", SECTION_C, "",
          "Notes: seeds are fixed models; metrics are averaged, predictions never. The athlete interval alone sets each label; "
          "the crossed interval only adds the qualifier. Labels are mechanical (RETRO_PROTOCOL_v1.1 section 6).", ""]
    return check_wording("\n".join(L) + "\n")
