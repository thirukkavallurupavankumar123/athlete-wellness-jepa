"""
SYNTH frozen confirmation manifest builder (Track A, item 8).

STRICTLY READ-ONLY. Opens each file in 'rb' mode only to hash it. Never
loads a model, never writes inside the artifact tree, never refits anything.

Usage:
    python -I build_manifest.py <synth_root> <required_map.json> <out_manifest.json>

required_map.json maps each required manifest slot to one or more paths
relative to <synth_root>, e.g.
{
  "enc16_s0": ["stage2/16d/seed0/best.pt"], ...
  "ridge64_s2": ["stage2/64d/seed2/ridge.joblib"],
  "mlp16_s1_p2": ["stage2/16d/seed1/mlp_p2.pt"],
  "input_normalizer": ["v0/normalizer.json"], ...
}
Slots that are missing or listed with no path -> readiness FAIL (STOP).
"""
import hashlib, json, os, platform, sys, datetime

REQUIRED = (
    [f"enc{d}_s{s}" for d in (16, 64) for s in (0, 1, 2)] +
    [f"ridge{d}_s{s}" for d in (16, 64) for s in (0, 1, 2)] +
    [f"mlp{d}_s{s}_p{p}" for d in (16, 64) for s in (0, 1, 2) for p in (0, 1, 2)] +
    ["input_normalizer", "target_sds", "latent_probe_transforms",
     "ridge_alphas", "selected_epochs", "config16", "config64",
     "feature_order", "missingness_rules", "window_builder_source",
     "metadata_builder_source", "metric_source", "persistence_source",
     "rolling_mean_source", "rolling_mean_fallback_state", "environment_lock"]
)


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def main(root, req_path, out_path):
    root = os.path.abspath(root)
    out_abs = os.path.abspath(out_path)
    allowed = os.path.normcase(os.path.join(root, "confirmation_prep") + os.sep)
    if not os.path.normcase(out_abs).startswith(allowed):
        sys.exit("Refusing to write the manifest outside confirmation_prep/.")
    with open(req_path) as f:
        req = json.load(f)
    slots, failures = {}, []
    for slot in REQUIRED:
        paths = req.get(slot) or []
        if not paths:
            failures.append(f"{slot}: not mapped")
            continue
        entries = []
        for rel in paths:
            p = os.path.join(root, rel)
            if not os.path.isfile(p):
                failures.append(f"{slot}: missing file {rel}")
                continue
            st = os.stat(p)
            entries.append(dict(path=rel, bytes=st.st_size,
                                mtime_utc=datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).isoformat(),
                                sha256=sha256(p)))
        slots[slot] = entries
    manifest = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        root=root, python=sys.version, platform=platform.platform(),
        slots=slots, readiness="PASS" if not failures else "FAIL",
        failures=failures,
    )
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=1)
    print(manifest["readiness"], f"{len(slots)} slots hashed, {len(failures)} failures")
    for x in failures:
        print("  STOP:", x)


if __name__ == "__main__":
    main(*sys.argv[1:4])
