"""Read-only before/after snapshot for the retrospective phase.

Reuses confirmation_prep/snapshot.py (sha256, the unopened-final-test exclusion rule) and
confirmation_prep/env_tree_snapshot.py by import; neither file is copied or modified.

Scope: synth/, confirmation/, confirmation_prep/, analysis/, data/subjective/, data/convert_parquet_to_csv.py.
Files excluded by the frozen rule (analysis/final_test_h7/, names containing "final_test") are listed,
never opened; the V0 test records needed in Phase 2 are hashed separately by retro/preflight.py.

Usage (locked env, no bytecode):
  python -B -s -m retro.snapshot tree <out.json>
  python -B -s -m retro.snapshot env <out.json>
  python -B -s -m retro.snapshot diff <pre_tree> <post_tree> <pre_env> <post_env> <out.json>
"""
import datetime
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["synth", "confirmation", "confirmation_prep", "analysis", os.path.join("data", "subjective")]
INCLUDE_FILES = [os.path.join("data", "convert_parquet_to_csv.py")]
ENV_ROOTS = [str(ROOT / ".venv-mlp"),
             os.path.expanduser(r"~\.cache\codex-runtimes\codex-primary-runtime\dependencies\python")]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_frozen_prep_{name}", ROOT / "confirmation_prep" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tree(out):
    snap_mod = _load("snapshot")
    files, skipped = {}, []
    rels = list(INCLUDE_FILES)
    for d in INCLUDE_DIRS:
        for dp, dns, fns in os.walk(ROOT / d):
            dns.sort()
            rels += [os.path.relpath(os.path.join(dp, fn), ROOT) for fn in sorted(fns)]
    for rel in sorted(set(rels)):
        key = rel.replace(os.sep, "/")
        if snap_mod.excluded(rel):
            skipped.append(key)
            continue
        p = ROOT / rel
        files[key] = {"bytes": p.stat().st_size, "sha256": snap_mod.sha256(p)}
    snap = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "root": str(ROOT),
            "scope": INCLUDE_DIRS + INCLUDE_FILES, "n_files": len(files), "excluded_unopened": skipped, "files": files}
    Path(out).write_text(json.dumps(snap, indent=1), encoding="utf-8")
    print(f"{len(files)} files hashed, {len(skipped)} excluded (unopened)")


def env(out):
    _load("env_tree_snapshot").main(out, ENV_ROOTS)


def diff(pre_tree, post_tree, pre_env, post_env, out):
    a = json.loads(Path(pre_tree).read_text())["files"]
    b = json.loads(Path(post_tree).read_text())["files"]
    ea = json.loads(Path(pre_env).read_text())["roots"]
    eb = json.loads(Path(post_env).read_text())["roots"]
    result = {"pre": str(pre_tree), "post": str(post_tree),
              "changed": sorted(k for k in a if k in b and a[k]["sha256"] != b[k]["sha256"]),
              "added": sorted(set(b) - set(a)), "removed": sorted(set(a) - set(b)),
              "env_trees_identical": ea == eb}
    result["violation"] = bool(result["changed"] or result["added"] or result["removed"] or not result["env_trees_identical"])
    Path(out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in result.items() if k not in ("pre", "post")}))
    return result


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"tree": tree, "env": env, "diff": diff}[cmd](*args)
