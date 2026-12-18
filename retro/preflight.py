"""Step-2 preflight for RETRO_PROTOCOL_v1. No predictions, no metrics, no wellness values.

1. Hash-verify every frozen artifact needed in Phase 2 against confirmation_prep/frozen_manifest.json, and
   the confirmation/ harness against FREEZE_v1.2.json.
2. Locate the V0 historical checkpoints (JEPA + supervised controls), the frozen V0 baseline state and the
   saved V0 test records; hash them against the V0 run's own manifests. Decide contrast-E feasibility.
3. Presence/keys only: rebuild the frozen window manifest with the frozen builder on value-free
   placeholders (only the *_observed / *_valid / obs_* / complete flags of athlete_days.csv are read) and
   check it against the saved manifests; count V0 test windows/athletes; per-reason exclusion counts;
   rolling-origin block inclusion table; cross-team counts.

Writes retro_prep/preflight_manifest.json (aggregate counts and hashes only, no athlete IDs).
Usage: .venv-mlp/Scripts/python.exe -B -s -m retro.preflight
"""
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from confirmation._frozen import ROOT, WELLNESS  # noqa: E402  (verifies pinned frozen files, sets sys.path)

ANALYSIS = ROOT / "analysis"
FINAL = ANALYSIS / "final_test_h7"
PIPELINE = ANALYSIS / "pipeline_h7"
OUT = ROOT / "retro_prep" / "preflight_manifest.json"

EXPECTED = {"test_windows": 1671, "test_athletes": 45, "val_windows": 2607, "val_athletes": 47}
TEST_START, TEST_END = "2021-10-08", "2021-12-31"
# V0 test records read for hashing/keys only (no metric column is parsed here).
V0_RECORDS = ["test_metrics.csv", "per_variable_test_metrics.csv", "seed_test_summary.csv",
              "checkpoint_manifest.json", "model_manifest.json", "final_protocol.json", "test_window_manifest.csv"]
# Fits whose saved V0 test values Phase 2a must reproduce (name, seeds).
V0_REQUIRED_ROWS = [(m, s) for m in ("jepa_both", "concat_both", "attention_both", "gru_both", "mlp_both",
                                     "attention_wellness_only") for s in ("0", "1", "2")] + \
                   [("rolling_mean_7d", ""), ("persistence", "")]
E_MODELS = ("concat_both", "attention_both", "gru_both")
QUARTERS = {"2020-Q3": ("2020-07-01", "2020-09-30"), "2020-Q4": ("2020-10-01", "2020-12-31"),
            "2021-Q1": ("2021-01-01", "2021-03-31"), "2021-Q2": ("2021-04-01", "2021-06-30"),
            "2021-Q3": ("2021-07-01", "2021-09-30"), "2021-Q4": ("2021-10-01", "2021-12-31")}
PURGE_DAYS, INNER_VAL_WEEKS_ROLLING, INNER_VAL_WEEKS_TEAM = 7, 6, 12
MIN_TARGETS, MIN_ATHLETES, MIN_TRAIN_WINDOWS = 14, 20, 3000
PRESENCE_COLUMNS = ["day_index", "athlete_id", "date", "team", "source_record_count", "session_count_valid",
                    "duration_valid", "rpe_valid", *[f"obs_{v}" for v in WELLNESS], "wellness_reported",
                    "training_observed", "wellness_observed", "wellness_complete", "both_missing"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")


# ------------------------------------------------------------------ 1. frozen Stage-2 artifacts
def verify_frozen_manifest():
    slots = json.loads((ROOT / "confirmation_prep" / "frozen_manifest.json").read_text())["slots"]
    out, ok = {}, True
    for slot, entries in slots.items():
        out[slot] = []
        for e in entries:
            actual = sha256(ROOT / e["path"])
            out[slot].append({"path": e["path"], "sha256": actual, "match": actual == e["sha256"]})
            ok &= actual == e["sha256"]
    return {"all_match": ok, "slots_verified": len(out), "files_verified": sum(len(v) for v in out.values()), "slots": out}


def verify_harness():
    freeze = json.loads((ROOT / "confirmation_prep" / "FREEZE_v1.2.json").read_text())
    pins = {**freeze["sha256"], **freeze["harness_sha256"]}
    bad = sorted(p for p, h in pins.items() if sha256(ROOT / p) != h)
    return {"freeze": "confirmation_prep/FREEZE_v1.2.json", "files": len(pins), "mismatches": bad, "all_match": not bad}


# ------------------------------------------------------------------ 2. V0 checkpoints and records
def verify_v0():
    verification = json.loads((FINAL / "verification.json").read_text())
    listed = verification["artifact_sha256"]
    records = {}
    for name in V0_RECORDS:
        actual = sha256(FINAL / name)
        records[name] = {"sha256": actual, "matches_v0_verification": listed.get(name) == actual}
    lock = ANALYSIS / "LOCKED_FINAL_TEST_H7.json"
    lock_ok = verification["global_run_lock_sha256"] == sha256(lock)
    ver_sha = sha256(FINAL / "verification.json")
    # Keys/counts only: (model_name, seed, cohort, variable, windows, athletes).
    with open(FINAL / "test_metrics.csv", newline="") as f:
        rd = csv.DictReader(f)
        rows = [(r["model_name"], r["seed"], r["cohort"], r["variable"], r["windows"], r["athletes"]) for r in rd]
    present = {(m, s) for m, s, c, v, _, _ in rows if c == "inclusive" and v == "ALL"}
    missing_rows = [f"{m}/{s or '-'}" for m, s in V0_REQUIRED_ROWS if (m, s) not in present]
    counts = sorted({(w, a) for *_, w, a in rows})
    # Checkpoints and JEPA probes vs the V0 run's checkpoint manifest and LOCK file.
    cm = json.loads((FINAL / "checkpoint_manifest.json").read_text())
    locked = json.loads(lock.read_text())["checkpoint_sha256"]
    ckpts, ok_by_model = [], {}
    for r in cm:
        path = Path(r["path"])
        actual = sha256(path) if path.is_file() else None
        entry = {"name": r["name"], "seed": r["seed"], "path": rel(path), "sha256": actual,
                 "match": actual == r["sha256"] and r["sha256"] in locked}
        if "probe_path" in r:
            pa = sha256(r["probe_path"]) if Path(r["probe_path"]).is_file() else None
            entry.update(probe_path=rel(r["probe_path"]), probe_sha256=pa)
            entry["match"] &= pa == r["probe_sha256"]
        ckpts.append(entry)
        ok_by_model.setdefault(r["name"], []).append(entry["match"])
    # Frozen V0 baseline state used by the V0 run.
    mm = json.loads((FINAL / "model_manifest.json").read_text())
    base = {}
    for m in mm:
        if m.get("stage") == "baselines" and m["name"] in ("rolling_mean_7d", "persistence"):
            for p, h in m["artifacts"].items():
                base[rel(p)] = {"sha256": sha256(p), "match": sha256(p) == h}
    # Identity of V0 jepa_both with the Stage-2 16D reference (encoders + Ridge readouts).
    slots = json.loads((ROOT / "confirmation_prep" / "frozen_manifest.json").read_text())["slots"]
    identity = {}
    for e in ckpts:
        if e["name"] == "jepa_both":
            s = e["seed"]
            identity[f"seed_{s}"] = {"encoder_identical_to_enc16_s%d" % s: e["sha256"] == slots[f"enc16_s{s}"][0]["sha256"],
                                     "probe_identical_to_ridge16_s%d" % s: e["probe_sha256"] == slots[f"ridge16_s{s}"][0]["sha256"]}
    e_ok = {m: bool(ok_by_model.get(m)) and all(ok_by_model[m]) and len(ok_by_model[m]) == 3 for m in E_MODELS}
    return {"records": records, "verification_json_sha256": ver_sha, "run_lock_sha256_matches": lock_ok,
            "test_metrics_required_rows_missing": missing_rows, "test_metrics_window_athlete_counts": counts,
            "checkpoints": ckpts, "checkpoints_all_match": all(e["match"] for e in ckpts),
            "baseline_state": base, "baseline_state_all_match": all(v["match"] for v in base.values()),
            "jepa_both_vs_stage2_16d": identity,
            "contrast_E": {"per_model_verified": e_ok, "feasible": all(e_ok.values()),
                           "reason": "all 9 concat/attention/GRU 'both' checkpoints found and hash-verified against the V0 "
                                     "checkpoint manifest and run lock" if all(e_ok.values()) else
                                     f"unverified checkpoints: {[m for m, v in e_ok.items() if not v]}"}}


# ------------------------------------------------------------------ 3. presence-only counts
def presence_day():
    """athlete_days.csv restricted to key/presence columns; values replaced by placeholders."""
    import numpy as np
    import pandas as pd
    from synth_v0.calendar_pipeline import TRAINING_VALUES, TRAINING_MASKS
    day = pd.read_csv(PIPELINE / "athlete_days.csv", usecols=PRESENCE_COLUMNS, parse_dates=["date"])[PRESENCE_COLUMNS]
    for col, mask in zip(TRAINING_VALUES, TRAINING_MASKS):
        day[col] = np.where(day[mask], 1.0, np.nan)
    for v in WELLNESS:
        day[v] = np.where(day[f"obs_{v}"], 3.0, np.nan)
    return day


def windows_from_presence():
    import pandas as pd
    from synth_v0.calendar_pipeline import CalendarConfig, build_window_manifest
    day = presence_day()
    cfg = CalendarConfig()
    rebuilt = build_window_manifest(day, cfg)
    cols = ["window_id", "split", "cohort_inclusive"]
    saved = pd.read_csv(PIPELINE / "window_manifest.csv", usecols=cols)[cols]
    same = (len(saved) == len(rebuilt) and
            saved.window_id.tolist() == rebuilt.window_id.tolist() and
            saved.split.tolist() == rebuilt.split.tolist() and
            saved.cohort_inclusive.tolist() == rebuilt.cohort_inclusive.tolist())
    v0_keys = pd.read_csv(FINAL / "test_window_manifest.csv", usecols=["window_id"]).window_id.tolist()
    test = rebuilt[rebuilt.split.eq("test") & rebuilt.cohort_inclusive]
    return day, rebuilt, {"rebuilt_equals_saved_window_manifest": bool(same),
                          "test_keys_equal_v0_test_window_manifest": test.window_id.tolist() == v0_keys}


def exclusion_counts(day, w):
    """V0 test-period candidate targets (calendar rows dated 2021-10-08..12-31), one reason each."""
    import pandas as pd
    cand = day[day.date.between(TEST_START, TEST_END)][["athlete_id", "date", "wellness_complete"]]
    wk = w[["athlete_id", "target_date", "cohort_inclusive"]].rename(columns={"target_date": "date"})
    c = cand.merge(wk, on=["athlete_id", "date"], how="left")
    reason = pd.Series("eligible", index=c.index)
    reason[c.cohort_inclusive.eq(False)] = "X3 history wellness rule fails (no usable wellness in D-7..D-1)"
    reason[c.wellness_complete & c.cohort_inclusive.isna()] = "X1 no frozen window (< 7 calendar rows before D)"
    reason[~c.wellness_complete] = "X2 target report incomplete or absent"
    c["reason"] = reason
    elig = c[c.reason.eq("eligible")]
    per_ath = elig.groupby("athlete_id").size()
    return {"candidate_calendar_rows": int(len(c)), "athletes_with_calendar_rows": int(c.athlete_id.nunique()),
            "by_reason": {k: int(v) for k, v in c.reason.value_counts().sort_index().items()},
            "primary_ge1": {"athletes": int(per_ath.size), "windows": int(per_ath.sum())},
            "sensitivity_ge14": {"athletes": int((per_ath >= MIN_TARGETS).sum()),
                                 "windows": int(per_ath[per_ath >= MIN_TARGETS].sum()),
                                 "athletes_excluded_lt14": int((per_ath < MIN_TARGETS).sum()),
                                 "windows_excluded_lt14": int(per_ath[per_ath < MIN_TARGETS].sum())},
            "eligible_targets_per_athlete": {"min": int(per_ath.min()), "median": float(per_ath.median()),
                                             "max": int(per_ath.max())}}


def inclusion_table(w):
    import pandas as pd
    e = w[w.cohort_inclusive][["athlete_id", "team", "target_date"]]
    rows = []
    for q, (s, end) in QUARTERS.items():
        s, end = pd.Timestamp(s), pd.Timestamp(end)
        ev = e[e.target_date.between(s, end)]
        per = ev.groupby("athlete_id").size()
        train_end = s - pd.Timedelta(days=PURGE_DAYS + 1)
        tr = e[e.target_date <= train_end]
        iv_start = train_end - pd.Timedelta(days=7 * INNER_VAL_WEEKS_ROLLING - 1)
        it_end = iv_start - pd.Timedelta(days=PURGE_DAYS + 1)
        n_ge14, n_tr = int((per >= MIN_TARGETS).sum()), int(len(tr))
        rows.append({"block": q, "eval_targets": f"{s.date()}..{end.date()}",
                     "eval_athletes_ge14": n_ge14, "eval_windows_all": int(len(ev)),
                     "eval_windows_athletes_ge14": int(per[per >= MIN_TARGETS].sum()),
                     "training_side_targets": f"..{train_end.date()}" if len(tr) else "(none)",
                     "training_side_first_target": str(tr.target_date.min().date()) if len(tr) else None,
                     "training_side_windows": n_tr,
                     "inner_val_targets": f"{iv_start.date()}..{train_end.date()}",
                     "inner_val_windows": int(tr.target_date.between(iv_start, train_end).sum()),
                     "inner_train_windows": int((tr.target_date <= it_end).sum()),
                     "criterion_athletes_ge14_ge20": n_ge14 >= MIN_ATHLETES,
                     "criterion_training_windows_ge3000": n_tr >= MIN_TRAIN_WINDOWS,
                     "included": n_ge14 >= MIN_ATHLETES and n_tr >= MIN_TRAIN_WINDOWS})
    teams = {}
    for t, g in e.groupby("team"):
        per = g.groupby("athlete_id").size()
        last = g.target_date.max()
        iv_start = last - pd.Timedelta(days=7 * INNER_VAL_WEEKS_TEAM - 1)
        it_end = iv_start - pd.Timedelta(days=PURGE_DAYS + 1)
        teams[t] = {"eligible_windows": int(len(g)), "athletes": int(per.size), "athletes_ge14": int((per >= MIN_TARGETS).sum()),
                    "targets": f"{g.target_date.min().date()}..{last.date()}",
                    "inner_val_targets": f"{iv_start.date()}..{last.date()}",
                    "inner_val_windows": int(g.target_date.between(iv_start, last).sum()),
                    "inner_train_windows": int((g.target_date <= it_end).sum())}
    return rows, teams


def main():
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    frozen = verify_frozen_manifest()
    harness = verify_harness()
    v0 = verify_v0()
    day, w, identity = windows_from_presence()
    test = w[w.split.eq("test") & w.cohort_inclusive]
    val = w[w.split.eq("val") & w.cohort_inclusive]
    counts = {"test_windows": int(len(test)), "test_athletes": int(test.athlete_id.nunique()),
              "test_first_target": str(test.target_date.min().date()), "test_last_target": str(test.target_date.max().date()),
              "val_windows": int(len(val)), "val_athletes": int(val.athlete_id.nunique()), **identity}
    excl = exclusion_counts(day, w)
    table, teams = inclusion_table(w)
    count_ok = all(counts[k] == v for k, v in EXPECTED.items()) and counts["test_first_target"] == TEST_START \
        and counts["test_last_target"] == TEST_END and all(identity.values()) \
        and excl["primary_ge1"] == {"athletes": EXPECTED["test_athletes"], "windows": EXPECTED["test_windows"]}
    checks = {"frozen_manifest_hashes": frozen["all_match"], "harness_hashes": harness["all_match"],
              "v0_records_match_v0_verification": all(r["matches_v0_verification"] for r in v0["records"].values()),
              "v0_run_lock": v0["run_lock_sha256_matches"], "v0_required_metric_rows_present": not v0["test_metrics_required_rows_missing"],
              "v0_checkpoints": v0["checkpoints_all_match"], "v0_baseline_state": v0["baseline_state_all_match"],
              "counts_as_expected": count_ok}
    result = {"protocol": "RETRO_PROTOCOL_v1 step 2 preflight", "started_utc": started,
              "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "status": "PASSED" if all(checks.values()) else "FAILED", "checks": checks, "expected": EXPECTED,
              "counts": counts, "test_exclusions": excl, "rolling_origin_inclusion": table, "cross_team": teams,
              "frozen_stage2": frozen, "harness": harness, "v0": v0,
              "data_read": "athlete_days.csv presence/flag columns only (no wellness or training values); window "
                           "manifests by key/split/cohort columns; test_metrics.csv by key and count columns only",
              "predictions_or_metrics_generated": False}
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": checks, "counts": counts, "exclusions": excl,
                      "contrast_E": v0["contrast_E"], "jepa_identity": v0["jepa_both_vs_stage2_16d"]}, indent=1))
    for r in table:
        print(r)
    print(json.dumps(teams, indent=1))
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
