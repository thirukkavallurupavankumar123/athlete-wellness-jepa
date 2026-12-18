"""Rolling-mean / persistence fallback provenance check (package item 22).

READ-ONLY. Never overwrites saved state, never fits a model, never runs
inference. Uses only:
  - analysis/pipeline_h7/athlete_days.csv, rows with date in 2020-01-01..2021-06-30.
    Rows are filtered on the date string BEFORE any other field is parsed;
    later rows (validation, purge, consumed test) are counted and discarded unparsed.
  - analysis/baselines_h7/athlete_training_means.csv   (saved athlete fallback state)
  - analysis/jepa_attention_h7/normalization.json        (saved training-day means/SDs)
  - analysis/baselines_h7/validation_tensors.npz + validation_predictions.csv
    (validation period only; guarded to targets 2021-07-08..2021-09-30) for a
    lookup-only check that saved fallback predictions equal the saved state.

Usage: python -I -B baseline_provenance.py <synth_root> <out.json>
"""
import csv, hashlib, json, os, sys
import numpy as np
import pandas as pd

WELLNESS = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]
TV = ["session_count", "reported_duration_min", "duration_weighted_rpe"]
TM = ["session_count_valid", "duration_valid", "rpe_valid"]
WM = [f"obs_{v}" for v in WELLNESS]
TRAIN_START, TRAIN_END = "2020-01-01", "2021-06-30"
VAL_START, VAL_END, TEST_START = "2021-07-08", "2021-09-30", "2021-10-01"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(root, out):
    R = lambda *p: os.path.join(root, *p)
    res = {"inputs": {}}
    for rel in ["analysis/pipeline_h7/athlete_days.csv", "analysis/pipeline_h7/verification.json",
                "analysis/baselines_h7/athlete_training_means.csv", "analysis/baselines_h7/verification.json",
                "analysis/jepa_attention_h7/normalization.json", "analysis/baselines_h7/validation_tensors.npz",
                "analysis/baselines_h7/validation_predictions.csv", "synth/configs/v1/stage2_inputs.json"]:
        res["inputs"][rel] = sha256(R(rel))
    pv = json.load(open(R("analysis/pipeline_h7/verification.json")))
    bv = json.load(open(R("analysis/baselines_h7/verification.json")))
    lock = {os.path.relpath(k, root).replace(os.sep, "/") if k[1:2] == ":" else k: v
            for k, v in json.load(open(R("synth/configs/v1/stage2_inputs.json"))).items()}
    res["hash_chain"] = {
        "athlete_days_matches_pipeline_verification": pv["artifact_sha256"]["athlete_days.csv"] == res["inputs"]["analysis/pipeline_h7/athlete_days.csv"],
        "athlete_means_matches_hash_recorded_at_creation": bv["artifact_sha256"]["athlete_training_means.csv"] == res["inputs"]["analysis/baselines_h7/athlete_training_means.csv"],
        "normalization_matches_baselines_verification": bv["artifact_sha256"]["normalization.json"] == res["inputs"]["analysis/jepa_attention_h7/normalization.json"],
        "baselines_verification_pinned_by_stage2_inputs_lock": lock.get("analysis/baselines_h7/verification.json") == res["inputs"]["analysis/baselines_h7/verification.json"],
        "stage2_inputs_lock_pinned_by_stage2_provenance": json.load(open(R("analysis/v1/stage2_capacity/run_002/provenance.json")))["sources"].get(
            R("synth", "configs", "v1", "stage2_inputs.json").replace("/", os.sep)) == res["inputs"]["synth/configs/v1/stage2_inputs.json"],
    }

    # --- training-period rows only (filter on date string first) ---
    kept, dropped_after, dropped_before, max_kept = [], 0, 0, ""
    with open(R("analysis/pipeline_h7/athlete_days.csv"), newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        header = next(rd)
        di = header.index("date")
        need = ["athlete_id", "date", *TV, *WELLNESS, *TM, *WM]
        idx = [header.index(c) for c in need]
        for row in rd:
            d = row[di]
            if d > TRAIN_END:
                dropped_after += 1
                continue
            if d < TRAIN_START:
                dropped_before += 1
                continue
            kept.append([row[i] for i in idx])
            max_kept = max(max_kept, d)
    assert max_kept <= TRAIN_END, "guard: a post-training row was kept"
    fr = pd.DataFrame(kept, columns=need)
    for c in [*TV, *WELLNESS]:
        fr[c] = pd.to_numeric(fr[c].replace("", np.nan), errors="raise").astype(float)
    for c in [*TM, *WM]:
        assert fr[c].isin(["True", "False"]).all()
        fr[c] = fr[c].eq("True")
    fr["date"] = pd.to_datetime(fr["date"], format="%Y-%m-%d")
    res["training_rows"] = {"kept_rows": len(fr), "athletes": int(fr.athlete_id.nunique()),
                            "first_date": str(fr.date.min().date()), "last_date": str(fr.date.max().date()),
                            "rows_after_2021_06_30_discarded_unparsed": dropped_after,
                            "rows_before_2020_01_01": dropped_before}

    # fingerprint used by DayStandardizer.fit (calendar_features.py:48-49)
    VALUES, MASKS = [*TV, *WELLNESS], [*TM, *WM]
    fp = fr[["athlete_id", "date", *VALUES, *MASKS]].to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8")
    norm = json.load(open(R("analysis/jepa_attention_h7/normalization.json")))
    res["normalizer_fit_rows"] = {"recomputed_fit_rows_sha256": hashlib.sha256(fp).hexdigest(),
                                  "saved_fit_rows_sha256": norm["fit_rows_sha256"],
                                  "row_count_matches": len(fr) == norm["unique_calendar_rows"],
                                  "athlete_set_matches": sorted(fr.athlete_id.unique()) == norm["fit_athlete_ids"]}
    res["normalizer_fit_rows"]["fingerprint_matches"] = res["normalizer_fit_rows"]["recomputed_fit_rows_sha256"] == norm["fit_rows_sha256"]

    # MeanReference.fit equivalent (calendar_baselines.py:33-38), recomputed for comparison only
    pop = fr[WELLNESS].mean().to_numpy(float)
    ath = fr.groupby("athlete_id")[WELLNESS].mean()
    saved = pd.read_csv(R("analysis/baselines_h7/athlete_training_means.csv"), index_col=0, float_precision="round_trip")
    assert list(saved.columns) == WELLNESS
    same_ids = sorted(saved.index) == sorted(ath.index)
    diff = np.abs(saved.sort_index().to_numpy(float) - ath.sort_index().to_numpy(float)) if same_ids else None
    norm_means = np.array([norm["features"][v]["mean"] for v in WELLNESS])
    res["athlete_fallback"] = {"saved_athletes": len(saved), "recomputed_athletes": len(ath), "same_athlete_set": same_ids,
                               "max_abs_diff": float(np.nanmax(diff)) if same_ids else None,
                               "nan_pattern_equal": bool(np.array_equal(np.isnan(saved.sort_index().to_numpy(float)), np.isnan(ath.sort_index().to_numpy(float)))) if same_ids else None,
                               "exact_equal": bool(np.array_equal(saved.sort_index().to_numpy(float), ath.sort_index().to_numpy(float), equal_nan=True)) if same_ids else None}
    res["population_fallback"] = {"saved_as_separate_artifact": False,
                                  "recomputed_population_mean": dict(zip(WELLNESS, pop.tolist())),
                                  "normalizer_wellness_means": dict(zip(WELLNESS, norm_means.tolist())),
                                  "max_abs_diff_vs_normalizer_means": float(np.max(np.abs(pop - norm_means)))}

    # --- lookup-only check on saved validation predictions (validation period only) ---
    with np.load(R("analysis/baselines_h7/validation_tensors.npz"), allow_pickle=False) as z:
        hist, aid, tdate, wid = z["history_raw"].copy(), z["athlete_id"].copy(), z["target_date"].astype("datetime64[D]"), z["window_id"].copy()
    assert (tdate >= np.datetime64(VAL_START)).all() and (tdate <= np.datetime64(VAL_END)).all(), "guard: non-validation target"
    assert not (tdate >= np.datetime64(TEST_START)).any()
    vp = pd.read_csv(R("analysis/baselines_h7/validation_predictions.csv"), float_precision="round_trip")
    vd = pd.to_datetime(vp.target_date)
    assert vd.min() >= pd.Timestamp(VAL_START) and vd.max() <= pd.Timestamp(VAL_END), "guard: non-validation prediction row"
    pop_saved = norm_means  # population fallback as saved (normalizer); equals recomputed pop to max_abs_diff above
    own = saved.reindex(aid).to_numpy(float)
    has_mean = ~np.isnan(own).all(1)
    fallback = np.where(np.isnan(own), pop_saved[None, :], own)
    none_in_window = ~np.isfinite(hist).any(1)  # [N,7]
    check = {}
    for model in ["persistence", "rolling_mean_7d"]:
        m = vp[vp.model == model].set_index("window_id").loc[wid]
        pred = m[[f"prediction_{v}" for v in WELLNESS]].to_numpy(float)
        sel = none_in_window
        d = np.abs(pred[sel] - fallback[sel])
        check[model] = {"cells_with_no_observation_in_D-7..D-1": int(sel.sum()),
                        "cells_where_athlete_mean_used": int((sel & has_mean[:, None]).sum()),
                        "cells_where_population_mean_used": int((sel & ~has_mean[:, None]).sum()),
                        "max_abs_diff_saved_prediction_vs_saved_fallback": float(d.max()) if d.size else None}
    res["validation_lookup_check"] = check
    res["validation_athletes"] = int(len(np.unique(aid)))
    res["validation_athletes_without_training_mean"] = sorted(set(np.unique(aid)) - set(saved.index))
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ["hash_chain", "training_rows", "normalizer_fit_rows", "athlete_fallback", "validation_lookup_check", "validation_athletes_without_training_mean"]}, indent=1))
    print("population max_abs_diff_vs_normalizer_means", res["population_fallback"]["max_abs_diff_vs_normalizer_means"])


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), sys.argv[2])
