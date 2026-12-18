"""LOCAL-ONLY builder of data_dev/ (needs the full SoccerMon export and frozen pipeline outputs, which are not in this repo).

Keeps only records with event date <= 2021-09-30:
  data_dev/subjective/subjective/...  raw SoccerMon subjective files, filtered line by line (kept lines byte-identical;
                                      session.json re-serialized with its original json formatting)
  data_dev/pipeline_h7/               frozen derived calendar (athlete_days.csv) and window manifest, rows <= 2021-09-30;
                                      pipeline_contract.json and athletes.csv copied (no dated rows)
  data_dev/packs/                     frozen train/validation tensor packs + manifests (already <= 2021-09-30; copied)
Then verifies with the frozen builders that BOTH the filtered raw export and the filtered calendar reproduce the
frozen training pack (11,775 windows) and validation pack (2,607 windows, 47 athletes) exactly, and writes
data_dev/MANIFEST.json with SHA-256 and row counts before and after filtering.

Usage (on the original machine): python -B -s devdata/build_data_dev.py <workspace root, e.g. F:/synth>
"""
import csv
import datetime
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "synth")]

CUT_DMY = datetime.date(2021, 9, 30)
CUT_ISO = "2021-09-30"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dmy(s):
    d, m, y = s.split(".")
    return datetime.date(int(y), int(m), int(d))


def filter_wide(data):
    lines = data.splitlines(keepends=True)
    keep = [lines[0]] + [l for l in lines[1:] if l.strip() and dmy(l.split(b",", 1)[0].decode()) <= CUT_DMY]
    return b"".join(keep), len(lines) - 1, len(keep) - 1


def filter_long(data):
    lines = data.splitlines(keepends=True)
    whole = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    if len(whole) != len(lines):
        raise ValueError("multi-line CSV records; line filter unsafe")
    header = next(csv.reader([lines[0].decode("utf-8-sig")]))
    ti = header.index("timestamp")
    keep = [lines[0]] + [l for l in lines[1:] if dmy(next(csv.reader([l.decode("utf-8")]))[ti]) <= CUT_DMY]
    return b"".join(keep), len(lines) - 1, len(keep) - 1


def filter_sessions(data):
    text = data.decode("utf-8-sig")
    obj = json.loads(text)
    if json.dumps(obj) != text:
        raise ValueError("session.json formatting would change")
    before = sum(len(v) for v in obj.values())
    out = {a: [r for r in recs if dmy(r["date"]) <= CUT_DMY] for a, recs in obj.items()}
    return json.dumps(out).encode("utf-8"), before, sum(len(v) for v in out.values())


def filter_dated_csv(data, column):
    lines = data.splitlines(keepends=True)
    header = lines[0].decode().rstrip("\r\n").split(",")
    di = header.index(column)
    keep = [lines[0]] + [l for l in lines[1:] if l.split(b",", di + 1)[di].decode()[:10] <= CUT_ISO]
    return b"".join(keep), len(lines) - 1, len(keep) - 1


def main(workspace):
    ws = Path(workspace).resolve()
    out = REPO / "data_dev"
    if out.exists():
        shutil.rmtree(out)
    manifest = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "rule": "keep event dates <= 2021-09-30",
                "files": {}}

    def record(rel_out, src, before_bytes, after_bytes, n_before, n_after, unit):
        manifest["files"][rel_out] = {"source": src, "source_sha256": sha(before_bytes), "source_bytes": len(before_bytes),
                                      "sha256": sha(after_bytes), "bytes": len(after_bytes), "rows_before": n_before,
                                      "rows_after": n_after, "rows_removed": n_before - n_after, "row_unit": unit}

    raw_src = ws / "data" / "subjective" / "subjective"
    src_manifest = json.loads((ws / "analysis" / "pipeline_h7" / "source_manifest.json").read_text())
    pinned = {e["path"]: e["sha256"] for e in src_manifest["sources"]}
    for p in sorted(raw_src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(raw_src).as_posix()
        data = p.read_bytes()
        if rel in pinned and sha(data) != pinned[rel]:
            raise RuntimeError(f"raw source differs from the frozen pipeline source manifest: {rel}")
        if rel.endswith("session.json"):
            new, a, b = filter_sessions(data); unit = "session records"
        elif rel.split("/")[0] in ("wellness", "training-load"):
            new, a, b = filter_wide(data); unit = "calendar date rows"
        else:
            new, a, b = filter_long(data); unit = "records"
        dst = out / "subjective" / "subjective" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(new)
        record(f"data_dev/subjective/subjective/{rel}", f"data/subjective/subjective/{rel}", data, new, a, b, unit)
    pipe = ws / "analysis" / "pipeline_h7"
    for name, col in (("athlete_days.csv", "date"), ("window_manifest.csv", "target_date")):
        data = (pipe / name).read_bytes()
        new, a, b = filter_dated_csv(data, col)
        (out / "pipeline_h7").mkdir(parents=True, exist_ok=True)
        (out / "pipeline_h7" / name).write_bytes(new)
        record(f"data_dev/pipeline_h7/{name}", f"analysis/pipeline_h7/{name}", data, new, a, b, "rows")
    for name in ("pipeline_contract.json", "athletes.csv"):
        data = (pipe / name).read_bytes()
        (out / "pipeline_h7" / name).write_bytes(data)
        n = max(len(data.splitlines()) - 1, 0) if name.endswith(".csv") else 0
        record(f"data_dev/pipeline_h7/{name}", f"analysis/pipeline_h7/{name}", data, data, n, n, "copied unchanged (no dated rows)")
    import numpy as np
    (out / "packs").mkdir(parents=True, exist_ok=True)
    for name in ("train_tensors.npz", "validation_tensors.npz", "train_window_manifest.csv", "validation_window_manifest.csv"):
        data = (ws / "analysis" / "baselines_h7" / name).read_bytes()
        (out / "packs" / name).write_bytes(data)
        if name.endswith(".npz"):
            with np.load(out / "packs" / name, allow_pickle=False) as z:
                n, mx = len(z["window_id"]), str(z["target_date"].astype("datetime64[D]").max())
        else:
            import pandas as pd
            m = pd.read_csv(out / "packs" / name, usecols=["target_date"])
            n, mx = len(m), str(m.target_date.max())[:10]
        if mx > CUT_ISO:
            raise RuntimeError(f"{name} contains dates after 2021-09-30")
        record(f"data_dev/packs/{name}", f"analysis/baselines_h7/{name}", data, data, n, n, f"windows (copied unchanged; max target {mx})")
    manifest["verification"] = verify(out)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest["verification"], indent=1))


def verify(out):
    """Frozen builders on (a) the filtered raw export and (b) the filtered frozen calendar must reproduce the packs."""
    import numpy as np
    import pandas as pd
    import devdata
    from synth_v0.soccermon import load_native_subjective
    from synth_v0.calendar_pipeline import CalendarConfig, build_calendar_days, build_window_manifest
    from synth_v0.calendar_features import CalendarWindows, gather_windows
    scaler = devdata.frozen_scaler()
    cfg = CalendarConfig()
    packs = {}
    for name in ("train", "validation"):
        with np.load(out / "packs" / f"{name}_tensors.npz", allow_pickle=False) as z:
            packs[name] = {k: z[k].copy() for k in z.files}

    def compare(day, label):
        m = build_window_manifest(day, cfg)
        res = {}
        for name, split in (("train", "train"), ("validation", "val")):
            sel = m[m.cohort_inclusive & m.split.eq(split)].reset_index(drop=True)
            w = gather_windows(day, sel, scaler, cfg)
            devdata.guard_dates(w.target_date, f"{label} {name}")
            same = all(np.array_equal(getattr(w, k), packs[name][k], equal_nan=np.issubdtype(packs[name][k].dtype, np.floating))
                       for k in CalendarWindows.__dataclass_fields__)
            res[name] = {"windows": int(len(w.window_id)), "athletes": int(len(np.unique(w.athlete_id))), "equals_frozen_pack": bool(same)}
        return res
    source = load_native_subjective(out / "subjective" / "subjective")
    day_mem, _, _ = build_calendar_days(source, cfg)
    devdata.guard_dates(day_mem.date.to_numpy(), "raw calendar")
    # The frozen pipeline serializes the calendar to CSV (prepare_soccermon.py:77) and every downstream stage reads it
    # back (run_calendar_baselines.py:47); the frozen packs therefore carry that float round trip. Reproduce it exactly.
    buf = io.StringIO()
    day_mem.to_csv(buf, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    day_raw = pd.read_csv(io.StringIO(buf.getvalue()), parse_dates=["date"])
    raw = compare(day_raw, "raw")
    in_memory = compare(day_mem, "raw-in-memory")
    devdata._ACTIVE = False
    devdata.activate()
    day_cal, _ = devdata.load_calendar()
    cal = compare(day_cal, "calendar")
    cols = [c for c in day_cal.columns if c != "day_index"]
    a = day_raw[cols].reset_index(drop=True)
    b = day_cal[cols].reset_index(drop=True)
    same_cal = a.shape == b.shape and all(a[c].equals(b[c]) or np.allclose(a[c], b[c], equal_nan=True, rtol=0, atol=0)
                                          for c in cols if a[c].dtype.kind in "fiub") and \
        all(a[c].equals(b[c]) for c in cols if a[c].dtype.kind not in "fiub")
    ok = all(v["equals_frozen_pack"] for r in (raw, cal) for v in r.values()) and raw["train"]["windows"] == 11775 \
        and raw["validation"]["windows"] == 2607 and raw["validation"]["athletes"] == 47
    if not ok:
        raise RuntimeError(f"data_dev does not reproduce the frozen packs: {raw} {cal}")
    num = [c for c in cols if day_mem[c].dtype.kind == "f"]
    max_rt = float(np.nanmax(np.abs(day_mem[num].to_numpy(float) - day_raw[num].to_numpy(float))))
    return {"from_filtered_raw_export_via_frozen_csv_step": raw, "from_filtered_frozen_calendar": cal,
            "raw_export_without_csv_step": {**in_memory, "note": "same windows/keys; only float round-trip differences",
                                            "max_abs_csv_round_trip_difference": max_rt},
            "raw_rebuilt_calendar_equals_filtered_frozen_calendar_except_day_index": bool(same_cal),
            "max_calendar_date": str(day_raw.date.max().date()), "passed": True}


if __name__ == "__main__":
    main(sys.argv[1])
