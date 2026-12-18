"""Compare captured env locks with every recorded version in run outputs (read-only).

Scans JSON under analysis/ (excluding the consumed final test, never opened) and synth/configs/,
plus synth/requirements*.txt. Writes confirmation_prep/env_lock/discrepancies.json/.md.

Usage: python -I -B env_compare.py <synth_root>
"""
import json, os, re, sys

KEYS = {"python": "python", "torch": "torch", "pytorch": "torch", "numpy": "numpy", "pandas": "pandas",
        "scipy": "scipy", "scikit-learn": "scikit-learn", "sklearn": "scikit-learn", "pytest": "pytest"}
VER = re.compile(r"^\d+\.\d+(\.\d+)?([+.\w-]*)?$")


def is_excluded(rel):
    r = rel.replace(os.sep, "/").lower()
    return "final_test" in r or "locked_final_test" in r


def walk(x, path, out):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, str) and k.lower() in KEYS and VER.match(v.strip()):
                out.append((path + "/" + k, KEYS[k.lower()], v.strip()))
            else:
                walk(v, path + "/" + k, out)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            walk(v, f"{path}[{i}]", out)


def main(root):
    root = os.path.abspath(root)
    lock = {}
    for env in ("main_codex_runtime", "venv_mlp"):
        rec = json.load(open(os.path.join(root, "confirmation_prep", "env_lock", f"{env}.json"), encoding="utf-8"))
        vers = {"python": rec["python"]["version"]}
        for d in rec["distributions"]:
            vers.setdefault((d["name"] or "").lower(), d["version"])
        vers["torch_runtime"] = rec["torch"].get("version")
        lock[env] = vers
    records = []
    for top in ("analysis", os.path.join("synth", "configs")):
        for dp, dns, fns in os.walk(os.path.join(root, top)):
            if is_excluded(os.path.relpath(dp, root)):
                dns[:] = []
                continue
            for fn in fns:
                rel = os.path.relpath(os.path.join(dp, fn), root)
                if not fn.endswith(".json") or is_excluded(rel):
                    continue
                try:
                    data = json.load(open(os.path.join(root, rel), encoding="utf-8"))
                except Exception:
                    continue
                found = []
                walk(data, "", found)
                for p, pkg, v in found:
                    records.append({"file": rel.replace(os.sep, "/"), "key": p, "package": pkg, "recorded": v})
    for fn in sorted(os.listdir(os.path.join(root, "synth"))):
        if fn.startswith("requirements") and fn.endswith(".txt"):
            for line in open(os.path.join(root, "synth", fn), encoding="utf-8"):
                m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*(==|>=|<=|~=)\s*([\w.+-]+)", line)
                if m:
                    records.append({"file": f"synth/{fn}", "key": line.strip(), "package": m.group(1).lower(),
                                    "recorded": m.group(2) + m.group(3)})

    def cmp(rec_v, cur):
        if cur is None:
            return "ABSENT"
        if rec_v.startswith("=="):
            rec_v = rec_v[2:]
        elif rec_v.startswith(">="):
            from itertools import zip_longest
            a = [int(x) for x in re.findall(r"\d+", rec_v[2:])]
            b = [int(x) for x in re.findall(r"\d+", cur)][:len(a)]
            return "MATCH(>=)" if b >= a else "DISCREPANCY"
        base = lambda s: s.split("+")[0]
        if rec_v == cur:
            return "MATCH"
        if base(rec_v) == base(cur):
            return "MATCH(local-tag differs)"
        return "DISCREPANCY"

    rows = []
    for r in records:
        for env, vers in lock.items():
            cur = vers.get("torch_runtime") if r["package"] == "torch" and vers.get("torch_runtime") else vers.get(r["package"])
            rows.append({**r, "env": env, "current": cur, "status": cmp(r["recorded"], cur)})
    disc = [x for x in rows if x["status"] not in ("MATCH", "MATCH(>=)")]
    out = {"locks": {e: {k: lock[e].get(k) for k in ("python", "torch_runtime", "numpy", "pandas", "scipy", "scikit-learn", "pytest", "pip")} for e in lock},
           "records_scanned": len(records), "comparisons": rows, "non_matches": disc}
    d = os.path.join(root, "confirmation_prep", "env_lock")
    json.dump(out, open(os.path.join(d, "discrepancies.json"), "w"), indent=1)
    L = ["# Environment lock vs recorded versions", "", "| Env | python | torch | numpy | pandas | scipy | scikit-learn | pytest |", "|---|---|---|---|---|---|---|---|"]
    for e, v in out["locks"].items():
        L.append(f"| {e} | " + " | ".join(str(v.get(k)) for k in ("python", "torch_runtime", "numpy", "pandas", "scipy", "scikit-learn", "pytest")) + " |")
    L += ["", f"{len(records)} version records scanned (consumed-test files excluded, unopened).", "",
          "## Non-matching comparisons", "", "| Record file | Key | Recorded | Env | Current | Status |", "|---|---|---|---|---|---|"]
    for x in disc:
        L.append(f"| `{x['file']}` | `{x['key']}` | {x['recorded']} | {x['env']} | {x['current']} | {x['status']} |")
    open(os.path.join(d, "discrepancies.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print(json.dumps(out["locks"], indent=1))
    print(len(records), "records;", len(disc), "non-matching comparisons")
    from collections import Counter
    print(Counter((x["env"], x["package"], x["recorded"], x["current"], x["status"]) for x in disc))


if __name__ == "__main__":
    main(sys.argv[1])
