"""Read-only environment lock capture. Run INSIDE the interpreter being locked:

    <python> -I -B env_capture.py <env_name> <out_dir>

Records python version, every visible distribution (importlib.metadata), pip freeze --all,
torch.__version__ + torch.__config__.show(), numpy.show_config(), OS and CPU info.
Installs, upgrades or removes nothing; pip is invoked only as `pip freeze --all`.
"""
import contextlib, importlib.metadata as md, io, json, os, platform, subprocess, sys, datetime


def main(name, outdir):
    rec = {"env": name, "captured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "python": {"version": platform.python_version(), "full": sys.version, "executable": sys.executable,
                      "prefix": sys.prefix, "base_prefix": sys.base_prefix, "path": sys.path,
                      "implementation": platform.python_implementation()}}
    dists = []
    for d in md.distributions():
        try:
            loc = str(d.locate_file(""))
        except Exception as e:  # pragma: no cover
            loc = f"<unknown: {e}>"
        dists.append({"name": d.metadata["Name"], "version": d.version, "location": loc})
    dists.sort(key=lambda x: ((x["name"] or "").lower(), x["location"]))
    rec["distributions"] = dists
    envv = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "freeze", "--all"], capture_output=True, text=True, env=envv)
    rec["pip_freeze_all"] = {"returncode": p.returncode, "stdout": p.stdout.splitlines(), "stderr": p.stderr.strip()}
    try:
        import torch
        rec["torch"] = {"version": torch.__version__, "config_show": torch.__config__.show(),
                        "parallel_info": torch.__config__.parallel_info(), "file": torch.__file__}
    except Exception as e:
        rec["torch"] = {"import_error": repr(e)}
    try:
        import numpy
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            numpy.show_config()
        rec["numpy"] = {"version": numpy.__version__, "show_config": buf.getvalue(), "file": numpy.__file__}
    except Exception as e:
        rec["numpy"] = {"import_error": repr(e)}
    try:
        import pandas
        rec["pandas"] = {"version": pandas.__version__, "file": pandas.__file__}
    except Exception as e:
        rec["pandas"] = {"import_error": repr(e)}
    u = platform.uname()
    rec["os_cpu"] = {"platform": platform.platform(), "system": u.system, "release": u.release, "version": u.version,
                     "machine": u.machine, "processor": u.processor, "cpu_count": os.cpu_count(),
                     "PROCESSOR_IDENTIFIER": os.environ.get("PROCESSOR_IDENTIFIER"),
                     "NUMBER_OF_PROCESSORS": os.environ.get("NUMBER_OF_PROCESSORS")}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    L = [f"# Environment lock: {name}", f"captured_utc: {rec['captured_utc']}", "", "## Python", json.dumps(rec["python"], indent=1), "",
         "## OS / CPU", json.dumps(rec["os_cpu"], indent=1), "", f"## importlib.metadata distributions ({len(dists)})"]
    L += [f"{x['name']}=={x['version']}    [{x['location']}]" for x in dists]
    L += ["", f"## pip freeze --all (returncode {p.returncode})", *rec["pip_freeze_all"]["stdout"]]
    if rec["pip_freeze_all"]["stderr"]:
        L += ["", "pip stderr:", rec["pip_freeze_all"]["stderr"]]
    t = rec["torch"]
    L += ["", "## torch", t.get("version", t.get("import_error", "")), t.get("config_show", ""), t.get("parallel_info", "")]
    n = rec["numpy"]
    L += ["## numpy", n.get("version", n.get("import_error", "")), n.get("show_config", "")]
    L += ["## pandas", rec["pandas"].get("version", rec["pandas"].get("import_error", ""))]
    with open(os.path.join(outdir, f"{name}.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print(name, platform.python_version(), len(dists), "dists; pip rc", p.returncode,
          "torch", rec["torch"].get("version"), "numpy", rec["numpy"].get("version"), "pandas", rec["pandas"].get("version"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
