"""Read-only path/size/mtime listing of interpreter trees (detects installs/upgrades/removals).

Usage: python -I -B env_tree_snapshot.py <out.json> <root> [<root> ...]
"""
import hashlib, json, os, sys, datetime


def main(out, roots):
    snap = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "roots": {}}
    for r in roots:
        r = os.path.abspath(r)
        h, n = hashlib.sha256(), 0
        for dp, dns, fns in os.walk(r):
            dns.sort()
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                h.update(f"{os.path.relpath(p, r)}|{st.st_size}|{st.st_mtime_ns}\n".encode())
                n += 1
        snap["roots"][r] = {"files": n, "listing_sha256": h.hexdigest()}
    with open(out, "w") as f:
        json.dump(snap, f, indent=1)
    print(json.dumps(snap["roots"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
