"""Read-only before/after snapshot for the diagnostics task (reuses the frozen hashing helpers by import).

Scope: synth/, confirmation/, confirmation_prep/, analysis/, data/subjective/, retro/, retro_prep/ (all read-only
for this task) + the environment trees. Files under the frozen unopened-final-test rule are listed, never opened.
Usage: python -B -s -m diagnostics.snapshot tree|env <out.json>;  ... diff <pre> <post> <pre_env> <post_env> <out>
"""
import datetime
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from retro import snapshot as rs  # noqa: E402  (read-only reuse; nothing in retro/ is modified)

SCOPE = ["synth", "confirmation", "confirmation_prep", "analysis", os.path.join("data", "subjective"), "retro", "retro_prep"]


def tree(out):
    snap_mod = rs._load("snapshot")
    files, skipped = {}, []
    rels = list(rs.INCLUDE_FILES)
    for d in SCOPE:
        for dp, dns, fns in os.walk(rs.ROOT / d):
            dns.sort()
            rels += [os.path.relpath(os.path.join(dp, fn), rs.ROOT) for fn in sorted(fns)]
    for rel in sorted(set(rels)):
        key = rel.replace(os.sep, "/")
        if snap_mod.excluded(rel):
            skipped.append(key)
            continue
        p = rs.ROOT / rel
        files[key] = {"bytes": p.stat().st_size, "sha256": snap_mod.sha256(p)}
    Path(out).write_text(json.dumps({"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                     "scope": SCOPE + rs.INCLUDE_FILES, "n_files": len(files),
                                     "excluded_unopened": skipped, "files": files}, indent=1), encoding="utf-8")
    print(f"{len(files)} files hashed, {len(skipped)} excluded (unopened)")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"tree": tree, "env": rs.env, "diff": rs.diff}[cmd](*args)
