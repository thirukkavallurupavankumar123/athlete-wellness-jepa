"""Read-only SHA-256 snapshot of the frozen artifact/source tree.

Usage: python -I -B snapshot.py <synth_root> <out.json>

Scope (repo-relative): analysis/ (V0, Stage-1, Stage-2, Stage-3A outputs),
synth/ (source, configs, .git), data/subjective/, data/convert_parquet_to_csv.py,
and the three pre-existing confirmation_prep inputs.

Excluded by design and never opened:
  - analysis/final_test_h7/ and analysis-root files whose name contains
    "final_test" or "LOCKED_FINAL_TEST" (consumed final test; not read at all)
  - data/objective-TeamB-2020/ (200 GB raw sensor data, not used in this pass)
"""
import hashlib, json, os, sys, datetime

INCLUDE_DIRS = ["analysis", "synth", os.path.join("data", "subjective")]
INCLUDE_FILES = [os.path.join("data", "convert_parquet_to_csv.py"),
                 os.path.join("confirmation_prep", "build_manifest.py"),
                 os.path.join("confirmation_prep", "precision_design.py"),
                 os.path.join("confirmation_prep", "Synth Confirmation Readiness.docx")]
EXCLUDE_DIR_PREFIXES = [os.path.join("analysis", "final_test_h7")]


def excluded(rel):
    if any(rel == p or rel.startswith(p + os.sep) for p in EXCLUDE_DIR_PREFIXES):
        return True
    name = os.path.basename(rel).lower()
    return "final_test" in name or "locked_final_test" in name


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def main(root, out):
    root = os.path.abspath(root)
    files, skipped = {}, []
    rels = list(INCLUDE_FILES)
    for d in INCLUDE_DIRS:
        for dp, dns, fns in os.walk(os.path.join(root, d)):
            dns.sort()
            for fn in sorted(fns):
                rels.append(os.path.relpath(os.path.join(dp, fn), root))
    for rel in sorted(set(rels)):
        if excluded(rel):
            skipped.append(rel.replace(os.sep, "/"))
            continue
        p = os.path.join(root, rel)
        files[rel.replace(os.sep, "/")] = dict(bytes=os.path.getsize(p), sha256=sha256(p))
    snap = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                root=root, n_files=len(files), excluded_unopened=skipped, files=files)
    with open(out, "w") as f:
        json.dump(snap, f, indent=1)
    print(f"{len(files)} files hashed, {len(skipped)} excluded (unopened)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
