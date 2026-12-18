"""Figures 1-5 and supplementary figures S1-S2 for SMHS (corrections of paper/manuscript/CORRECTION_PROMPT.md step 3).

- Font: one approved family for every figure, resolved and verified by paper/figures/fonts.py (owner preference Arial >
  Times > Courier; never Liberation / DejaVu). Every text element is 7 pt at the final width (85 or 175 mm).
- Outputs per figure (paper/figures/out/): EPS with TrueType (Type 42) fonts embedded, TIFF at 1000 dpi (RGB, LZW),
  PNG preview at 300 dpi (review only). Titles, footnotes and keys are in paper/figures/CAPTIONS.md, not in the artwork.
- Every plotted number is read from a committed file through paper/figures/src.py (recorded in registry.json). Fold
  geometry (dates, purge, inner slice) is read from the pinned fold code, not typed.
- save() checks each figure before writing: exact width, every text >= 7 pt, every glyph present in the font, no text
  outside the canvas, no two text boxes overlapping; then that the EPS embeds only the approved family. Results go to
  paper/figures/out/FIGURE_QA.json.

Usage:  /home/user/venvs/fig/bin/python -B -m paper.figures.make_figures
"""
import io
import json
import os
import re
import warnings

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")          # no creation date in EPS / PNG

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from paper.figures import contrasts as CT  # noqa: E402
from paper.figures import fonts  # noqa: E402
from paper.figures import src as S  # noqa: E402

OUT = S.ROOT / "paper/figures/out"
SCRIPT = "paper/figures/make_figures.py"
MM = 1 / 25.4
W1, W2 = 85 * MM, 175 * MM
PT = 7                      # every text element
TIFF_DPI, PNG_DPI = 1000, 300
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
FONT = fonts.resolve()
plt.rcParams.update({"font.family": FONT["family"], "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT,
                     "xtick.labelsize": PT, "ytick.labelsize": PT, "legend.fontsize": PT, "figure.titlesize": PT,
                     "legend.title_fontsize": PT, "ps.fonttype": 42, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.unicode_minus": True, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
                     "legend.handlelength": 1.6, "legend.borderaxespad": 0.2, "savefig.facecolor": "white"})
CMAP = set(__import__("matplotlib.ft2font", fromlist=["FT2Font"]).FT2Font(FONT["files"]["Regular"]["path"]).get_charmap())
QA = {}


# ---------------------------------------------------------------- checks and output
def texts(fig):
    """Every text that is drawn: tick labels only for ticks inside the view (matplotlib keeps others undrawn)."""
    drawn, allticks = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                allticks.update({id(tk.label1), id(tk.label2)})
            if ax.get_visible() and ax.axison:
                for tk in axis._update_ticks():
                    drawn.update({id(t) for t in (tk.label1, tk.label2) if t.get_visible()})
    return [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()
            and (t.axes is None or t.axes.get_visible()) and (id(t) not in allticks or id(t) in drawn)]


def qa(fig, name, width):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    if abs(W - width) > 1e-9:
        raise RuntimeError(f"{name}: width {W / MM:.2f} mm, expected {width / MM:.0f} mm")
    fb = fig.bbox
    ts = texts(fig)
    small = [(t.get_text(), t.get_fontsize()) for t in ts if t.get_fontsize() < PT - 1e-9]
    missing = sorted({c for t in ts for c in t.get_text() if c not in "\n" and ord(c) not in CMAP})
    badtick = []
    for ax in fig.axes:
        if not (ax.get_visible() and ax.axison):
            continue
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis._update_ticks():
                lab = tk.label1.get_text().replace("−", "-")
                if re.fullmatch(r"-?\d+(\.\d+)?", lab):
                    d = len(lab.split(".")[1]) if "." in lab else 0
                    if abs(float(lab) - tk.get_loc()) > 0.5 * 10 ** -d * 1e-6 + 1e-12:
                        badtick.append((lab, float(tk.get_loc())))
    boxes = [(t, t.get_window_extent(r)) for t in ts]
    clipped = [t.get_text() for t, b in boxes if b.x0 < fb.x0 - 0.5 or b.y0 < fb.y0 - 0.5 or b.x1 > fb.x1 + 0.5
               or b.y1 > fb.y1 + 0.5]
    panels = [ax for ax in fig.axes if ax.get_visible() and ax.axison]
    intrude = []
    for t, b in boxes:
        for ax in panels:
            if ax is t.axes:
                continue
            pb = ax.bbox
            if min(b.x1, pb.x1) - max(b.x0, pb.x0) > 0.5 and min(b.y1, pb.y1) - max(b.y0, pb.y0) > 0.5:
                intrude.append(t.get_text())
    over = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 0.5 and h > 0.5:
                over.append((boxes[i][0].get_text(), boxes[j][0].get_text()))
    res = {"width_mm": round(W / MM, 2), "height_mm": round(H / MM, 2), "texts": len(ts),
           "min_font_pt": min(t.get_fontsize() for t in ts), "max_font_pt": max(t.get_fontsize() for t in ts),
           "below_7pt": small, "missing_glyphs": missing, "outside_canvas": clipped, "overlapping_text_pairs": over,
           "families": sorted({t.get_fontfamily()[0] for t in ts}), "inexact_tick_labels": badtick,
           "text_inside_other_panel": intrude}
    bad = small or missing or clipped or over or badtick or intrude or res["families"] != [FONT["family"]]
    if bad:
        raise RuntimeError(f"{name} QA failed: " + json.dumps({k: v for k, v in res.items() if v}, ensure_ascii=False)[:2000])
    return res


def save(fig, name, width):
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # e.g. "Glyph ... missing from font": never silently substituted
        res = qa(fig, name, width)
        OUT.mkdir(parents=True, exist_ok=True)
        eps = OUT / f"{name}.eps"
        fig.savefig(eps, format="eps", metadata={"Creator": SCRIPT})
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=TIFF_DPI)
        im = Image.open(buf).convert("RGB")
        im.save(OUT / f"{name}.tiff", compression="tiff_lzw", dpi=(TIFF_DPI, TIFF_DPI))
        fig.savefig(OUT / f"{name}.png", dpi=PNG_DPI, metadata={"Software": SCRIPT})
    txt = eps.read_bytes().decode("latin-1")
    names = sorted(set(re.findall(r"/FontName /(\S+) def", txt)))
    bbox = re.search(r"^%%BoundingBox: (\d+) (\d+) (\d+) (\d+)", txt, re.M)
    if not names or any(not n.startswith(FONT["family"].replace(" ", "")) for n in names) or "/sfnts" not in txt:
        raise RuntimeError(f"{name}.eps: fonts {names} are not the embedded approved family")
    if not txt.startswith("%!PS-Adobe-3.0 EPSF-3.0"):
        raise RuntimeError(f"{name}.eps: not an EPSF-3.0 file")
    res.update({"eps_fonts_embedded": names, "eps_font_type": "Type 42 (TrueType outlines in sfnts)",
                "eps_boundingbox_pt": [int(x) for x in bbox.groups()],
                "tiff_px": list(im.size), "tiff_dpi": TIFF_DPI, "tiff_mode": im.mode, "png_dpi": PNG_DPI})
    QA[name] = res
    plt.close(fig)


def nice_ticks(axis, max_n=5):
    """Ticks at a step that is exact at its printed precision (never rounded labels); call after the limits are set."""
    lo, hi = sorted(axis.get_view_interval())
    for step in (0.001, 0.002, 0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0):
        n = int(np.floor(hi / step + 1e-9) - np.ceil(lo / step - 1e-9)) + 1
        if n <= max_n:
            break
    dec = len(f"{step:.6f}".rstrip("0").split(".")[1])
    axis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p, d=dec: f"{v:.{d}f}".replace("-", "−")))


def letter(fig, x_mm, y_mm, s):
    """Panel letter at (x, y) mm from the figure's top-left corner."""
    W, H = fig.get_size_inches() / MM
    fig.text(x_mm / W, 1 - y_mm / H, s, fontweight="bold", va="top", ha="left")


def axes_mm(fig, x, y, w, h):
    """Axes from mm measured from the figure's top-left corner."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


# ---------------------------------------------------------------- Figure 1: study design
def _d(s):
    return np.datetime64(s, "D")


def _segments(train_start, train_end, eval_start, eval_end, inner_days, inner_gap):
    """(start, end, kind) day intervals of one fold, exactly as v2/data/folds.py and paper/pmdata/folds.py."""
    one = np.timedelta64(1, "D")
    inner_start = train_end - np.timedelta64(inner_days - 1, "D")
    inner_fit_end = inner_start - np.timedelta64(inner_gap, "D")
    return [(train_start, inner_fit_end, "fit"), (inner_start, train_end, "slice"),
            (train_end + one, eval_start - one, "purge"), (eval_start, eval_end, "eval")]


SEG = {"fit": dict(color=OI["sky"], lw=0), "slice": dict(color=OI["blue"], lw=0),
       "purge": dict(fc="white", ec=OI["black"], lw=0.4, hatch="//////"), "eval": dict(color=OI["orange"], lw=0)}


def _timeline(ax, rows, x0, x1, ticks):
    for y, segs in enumerate(rows):
        for a, b, kind in segs:
            s, e = mdates.date2num(a), mdates.date2num(b + np.timedelta64(1, "D"))
            ax.add_patch(Rectangle((s, len(rows) - 1 - y - 0.32), e - s, 0.64, **SEG[kind]))
    ax.set_xlim(mdates.date2num(x0), mdates.date2num(x1 + np.timedelta64(1, "D")))
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([mdates.date2num(_d(t)) for t in ticks])
    ax.set_xticklabels([t[:7] for t in ticks])
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)


def fig1():
    S.start("Figure 1", SCRIPT)
    v2f, pmf, rp = "v2/data/folds.py", "paper/pmdata/folds.py", "paper/pmdata/run_pmdata.py"
    t0 = _d(S.grab(v2f, r'TRAIN_START = np\.datetime64\("([0-9-]+)"\)', label="TRAIN_START"))
    purge = S.grab(v2f, r"^PURGE_DAYS = (\d+)", cast=int, label="PURGE_DAYS")
    inner = S.grab(v2f, r"^INNER_DAYS = (\d+)", cast=int, label="INNER_DAYS")
    gap = S.grab(v2f, r"^INNER_GAP = (\d+)", cast=int, label="INNER_GAP")
    rows = []
    for q in S.QUARTERS:
        s = _d(S.grab(v2f, rf'"{q}": \("([0-9-]+)", "[0-9-]+"\)', label=f"BLOCKS {q} start"))
        e = _d(S.grab(v2f, rf'"{q}": \("[0-9-]+", "([0-9-]+)"\)', label=f"BLOCKS {q} end"))
        rows.append(_segments(t0, s - np.timedelta64(purge + 1, "D"), s, e, inner, gap))
    pm_purge, pm_gap, pm_inner = (S.grab(pmf, r"^PURGE_DAYS, INNER_GAP, PM_INNER_DAYS, H = (\d+), (\d+), (\d+), \d+", g, int,
                                         f"PMData {k}") for g, k in ((1, "PURGE_DAYS"), (2, "INNER_GAP"), (3, "PM_INNER_DAYS")))
    pm_off = S.grab(rp, r'F\.PMFold\(n, "A", np\.datetime64\(s\) - np\.timedelta64\((\d+), "D"\)', cast=int,
                    label="fold A train_end = start - 8 days")
    if pm_off != pm_purge + 1:
        raise RuntimeError("PMData fold A purge differs from PURGE_DAYS")
    pa = "paper/audit/PMDATA_AUDIT.md"
    pm_start = _d(S.grab(pa, r"16 participants, (\d{4}-\d\d-\d\d)\.\.\d{4}-\d\d-\d\d", label="§2 study period start"))
    pm_end = _d(S.grab(pa, r"16 participants, \d{4}-\d\d-\d\d\.\.(\d{4}-\d\d-\d\d)", label="§2 study period end"))
    pm_rows = []
    for m in S.MONTHS:
        s = _d(S.grab(rp, rf'"{m}": \("([0-9-]+)", "[0-9-]+"\)', label=f"MONTHS {m} start"))
        e = _d(S.grab(rp, rf'"{m}": \("[0-9-]+", "([0-9-]+)"\)', label=f"MONTHS {m} end"))
        pm_rows.append(_segments(pm_start, s - np.timedelta64(pm_off, "D"), s, e, pm_inner, pm_gap))

    fig = plt.figure(figsize=(W2, 104 * MM))
    # a: SoccerMon rolling quarters
    ax = axes_mm(fig, 24, 6, 146, 27)
    _timeline(ax, rows, t0, _d("2021-09-30"),
              ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01", "2021-01-01", "2021-04-01", "2021-07-01"])
    ax.set_yticks(range(4)); ax.set_yticklabels(list(S.QUARTERS)[::-1])
    ax.set_ylabel("SoccerMon", labelpad=3)
    letter(fig, 1, 2, "a")
    hs = [Patch(**SEG["fit"]), Patch(**SEG["slice"]), Patch(**SEG["purge"]), Patch(**SEG["eval"])]
    fig.legend(hs, ["inner fit", "inner slice (selection)", "7-day purge", "evaluation (scoring)"], ncol=4,
               loc="upper left", bbox_to_anchor=(24 * MM / W2, 1 - 41 * MM / (104 * MM)), frameon=False,
               handlelength=2.2, columnspacing=1.6)
    # b: PMData monthly folds (design A)
    ax2 = axes_mm(fig, 24, 56, 80, 20)
    _timeline(ax2, pm_rows, pm_start, pm_end, ["2019-11-01", "2019-12-01", "2020-01-01", "2020-02-01", "2020-03-01"])
    ax2.set_yticks(range(3)); ax2.set_yticklabels([m.replace("A-", "") for m in S.MONTHS][::-1])
    ax2.set_ylabel("PMData", labelpad=3)
    letter(fig, 1, 52, "b")
    # c: aggregate counts, person-days to evaluation windows (descriptive audit, DECISIONS 9)
    ax3 = axes_mm(fig, 116, 50, 59, 52); ax3.axis("off"); ax3.set_xlim(0, 59); ax3.set_ylim(0, 52)
    letter(fig, 110, 52, "c")
    sm = lambda k: S.md("SoccerMon", "development calendar", "SoccerMon adapter", "readiness", k)  # noqa: E731
    pm = lambda k: S.md("PMData", "study calendar", "R1", "readiness", k)  # noqa: E731
    sm_ev = sum(S.grab("v2/results/STEP1.md", rf"^\| {q} \| [0-9,]+ \| [0-9,]+ \| [0-9,]+ \| ([0-9,]+) \|", cast=int,
                       label=f"split table {q} eval") for q in S.QUARTERS)
    if sm_ev != sm("evaluation_windows") or S.get(S.PM, "results", "A-R1", "eval_targets") != pm("evaluation_windows"):
        raise RuntimeError("Figure 1: evaluation windows differ between the audit and the committed results")
    stages = [("person-days", "calendar_rows"), ("report days", "report_days"), ("complete days", "complete_days"),
              ("eligible targets", "eligible_targets"), ("eval. windows", "evaluation_windows")]
    xs = {"SoccerMon": 35, "PMData": 50.5}
    ax3.text(xs["SoccerMon"], 51, "SoccerMon", ha="center", va="top")
    ax3.text(xs["PMData"], 51, "PMData", ha="center", va="top")
    for i, (lab, key) in enumerate(stages):
        y = 42 - 9.5 * i
        ax3.text(0, y, lab, va="center")
        for ds, get in (("SoccerMon", sm), ("PMData", pm)):
            v = get(key)
            x = xs[ds]
            ax3.add_patch(FancyBboxPatch((x - 6.6, y - 2.4), 13.2, 4.8, boxstyle="round,pad=0.25", fc="#F2F2F2",
                                         ec=OI["grey"], lw=0.4))
            ax3.text(x, y, f"{v:,}", ha="center", va="center")
            if i < len(stages) - 1:
                ax3.annotate("", (x, y - 6.9), (x, y - 2.8), arrowprops={"arrowstyle": "-|>", "lw": 0.5,
                                                                        "color": OI["grey"], "mutation_scale": 6})
    save(fig, "Figure1", W2)


# ---------------------------------------------------------------- Figure 2: all methods, both datasets, both metrics
def methods():
    sm = {"V2-INC": ("ri", "D0"), "V1 final": ("ri", "v1_final"), "7-day median": ("ri", "median"), "7-day mean": ("ri", "r7"),
          "V3": ("v3", "V3"), "BPB": ("sb", "BPB"), "Elastic Net": ("sb", "EN"), "LightGBM": ("sb", "LGBM"),
          "Wellness-only": ("sb", "WO")}
    pm = {"M0 (V2 recipe)": ("pm", "M0"), "M1 (+Fitbit)": ("pm", "M1"), "7-day median": ("pm", "median"),
          "7-day mean": ("pm", "mean"), "Persistence": ("pm", "persistence"), "BPB": ("sbp", "BPB"),
          "Elastic Net": ("sbp", "EN"), "LightGBM": ("sbp", "LGBM"), "Wellness-only": ("sbp", "WO")}
    return sm, pm


def score(src, arm, metric):
    """(mean, per-seed list) for one method and metric."""
    if src == "ri":
        e = S.get(S.RI, "mean_over_quarters", arm)
        return e[metric], e[f"{metric}_per_seed"]
    if src == "v3":
        e = S.get(S.V3, "mean_over_quarters", arm)
        return e[metric], e[f"{metric}_per_seed"]
    if src == "sb":
        e = S.get(S.SB, "results", "soccermon", "scores", arm)
        per = [sum(e["quarters"][q][metric][s] for q in S.QUARTERS) / 4 for s in range(len(e["quarters"][S.QUARTERS[0]][metric]))]
        return e[f"{metric}_mean"], per
    if src == "sbp":
        e = S.get(S.SB, "results", "pmdata", "scores", arm, "pooled", metric)
        return e["mean"], e["per_seed"]
    e = S.get(S.PM, "results", "A-R1", "scores", arm, "pooled", metric)
    return e["mean"], e["per_seed"] or [e["mean"]]


PLOTTED = {}            # figure -> list of (label, value) actually drawn, for the plotted-value audit


def fig2():
    S.start("Figure 2", SCRIPT)
    sm, pm = methods()
    H = 112
    fig = plt.figure(figsize=(W2, H * MM))
    pv = PLOTTED.setdefault("Figure 2", [])
    for r, (ds, ms) in enumerate((("SoccerMon", sm), ("PMData", pm))):
        names = list(ms)
        for c, (m, xl) in enumerate((("primary", "Rounded MAE (SD units)"), ("secondary", "RMSE (SD units)"))):
            ax = axes_mm(fig, 34 + c * 74, 4 + r * 50, 62, 38)
            for i, nm in enumerate(names):
                y = len(names) - 1 - i
                mean, per = score(*ms[nm], m)
                ax.plot(per, [y] * len(per), "o", ms=2.4, color=OI["sky"], mec="none")
                ax.plot([mean], [y], "D", ms=4, color=OI["blue"], mfc="white", mew=1)
                pv.append((f"{ds} {nm} {m} mean", mean))
                pv += [(f"{ds} {nm} {m} seed {k}", v) for k, v in enumerate(per)]
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names[::-1] if c == 0 else [])
            ax.set_ylim(-0.6, len(names) - 0.4)
            ax.set_xlabel(xl, labelpad=2)
            ax.margins(x=0.08)
            ax.autoscale_view()
            nice_ticks(ax.xaxis, 4)
            ax.grid(axis="x", lw=0.3, color="#DDDDDD")
            if c == 0:
                ax.set_ylabel(ds, labelpad=4)
            letter(fig, 1 + c * 99, 1 + r * 50, "abcd"[2 * r + c])
    hs = [Line2D([], [], ls="", marker="D", ms=4, color=OI["blue"], mfc="white", mew=1),
          Line2D([], [], ls="", marker="o", ms=2.4, color=OI["sky"], mec="none")]
    fig.legend(hs, ["mean of seeds", "individual seed"], ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    save(fig, "Figure2", W2)


# ---------------------------------------------------------------- Figure 3: error vs personal-baseline window
def fig3():
    S.start("Figure 3", SCRIPT)
    H = 93
    fig = plt.figure(figsize=(W2, H * MM))
    pv = PLOTTED.setdefault("Figure 3", [])
    refs = (("V2", OI["blue"], "--"), ("EN", OI["purple"], ":"), ("BPB", OI["black"], "-."))
    for c, ds in enumerate(("soccermon", "pmdata")):
        for r, (m, yl) in enumerate((("primary", "Rounded MAE (SD units)"), ("secondary", "RMSE (SD units)"))):
            def val(arm):
                if ds == "soccermon":
                    return S.get(S.SB, "results", "soccermon", "scores", arm, f"{m}_mean")
                return S.get(S.SB, "results", "pmdata", "scores", arm, "pooled", m, "mean")
            x0 = 20 + c * 86
            a1 = axes_mm(fig, x0, 6 + r * 41, 32, 29)
            a2 = axes_mm(fig, x0 + 35, 6 + r * 41, 32, 29)
            med = [val(f"med{k}") for k in (3, 7, 14, 28)]
            ewm = [val(f"ewm{k}") for k in (3, 7, 14)]
            a1.plot([3, 7, 14, 28], med, "-o", color=OI["orange"], ms=3)
            a2.plot([3, 7, 14], ewm, "-s", color=OI["green"], ms=3)
            name = {"soccermon": "SoccerMon", "pmdata": "PMData"}[ds]
            pv += [(f"{name} {m} med{k}", v) for k, v in zip((3, 7, 14, 28), med)]
            pv += [(f"{name} {m} ewm{k}", v) for k, v in zip((3, 7, 14), ewm)]
            vals = med + ewm
            for arm, col, ls in refs:
                v = val(arm)
                vals.append(v)
                pv.append((f"{name} {m} {arm}", v))
                for a in (a1, a2):
                    a.axhline(v, color=col, ls=ls, lw=1)
            lo, hi = min(vals), max(vals)
            pad = 0.06 * (hi - lo)
            for a, xs, xl in ((a1, [3, 7, 14, 28], "window (days)"), (a2, [3, 7, 14], "half-life (days)")):
                a.set_xscale("log", base=2)
                a.set_xlim(2.4, 36 if a is a1 else 17.5)
                a.set_xticks(xs); a.set_xticklabels([str(x) for x in xs])
                a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                a.set_ylim(lo - pad, hi + pad)
                nice_ticks(a.yaxis, 4)
                a.set_xlabel(xl, labelpad=1.5)
                a.grid(lw=0.3, color="#DDDDDD")
            a2.set_yticklabels([])
            a1.set_ylabel(yl, labelpad=2)
            letter(fig, x0 - 19, 2 + r * 41, "abcd"[r * 2 + c])
            if r == 0:
                W = fig.get_size_inches()[0] / MM
                fig.text((x0 + 33.5) / W, 1 - 1.2 / H, name, ha="center", va="top")
    hs = [Line2D([], [], color=OI["orange"], marker="o", ms=3), Line2D([], [], color=OI["green"], marker="s", ms=3)] + \
         [Line2D([], [], color=c, ls=ls) for _, c, ls in refs]
    fig.legend(hs, ["rolling median", "EWM", "V2 / M0", "Elastic Net", "BPB"], ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False, columnspacing=1.8)
    save(fig, "Figure3", W2)


# ---------------------------------------------------------------- Figure 4: forest plot of pre-specified contrasts
CODES = {"pinned before run": "B", "pinned after freeze": "F", "retrospective": "R",
         "pre-specified contrast": "P", "pre-specified contrast (sensitivity)": "Ps",
         "pre-specified contrast (pre-registered; no promotion)": "Pr", "pre-specified contrast, supplementary": "PS",
         "development quarters reused": "D", "unseen athletes": "U", "independent dataset, recipe refitted": "I",
         "independent dataset relative to SoccerMon, recipe refitted, previously evaluated fold A reused": "I*"}
SECTIONS = {"V2 confirmatory (stage RI)": "Stage RI (V2 confirmatory)", "V2 stage L (pre-registered)": "Stage L (pre-registered)",
            "XTEAM": "Cross-team (XTEAM)", "V3 replacement rule": "V3 replacement rule"}
SHORT = {"Supervised-only (L2) − JEPA (L0 = V2-INC)": "L2 − L0 (supervised − JEPA)",
         "V2-INC − 7-day median": "RI V2-INC − 7-day median"}


def verdict_class(v):
    if "not robust" in v:
        return "not robust"
    if "robust" in v:
        return "robust"
    if "inconclusive" in v:
        return "inconclusive"
    if v == "descriptive":
        return "descriptive"
    raise RuntimeError(f"unknown verdict {v!r}")


VMARK = {"robust": dict(marker="o", mfc=OI["black"], mec=OI["black"]),
         "not robust": dict(marker="X", mfc=OI["black"], mec=OI["black"]),
         "inconclusive": dict(marker="o", mfc="white", mec=OI["black"]),
         "descriptive": dict(marker="_", mfc=OI["black"], mec=OI["black"])}


def fig4_rows():
    rows = CT.catalogue()
    keys = []
    for r in rows:
        k = (r["family"], r["dataset"], r["name"])
        if k not in keys:
            keys.append(k)
    supp = [k for k in keys if k[0] == "SUPP_BASELINES"]
    keys = [k for k in keys if k[0] != "SUPP_BASELINES"] + \
        [k for k in supp if not k[1].startswith("PMData")] + [k for k in supp if k[1].startswith("PMData")]
    out, prev = [], None
    for k in keys:
        fam, ds, nm = k
        if fam == "PMDATA":
            sec = "PMData, rule R0 (sensitivity)" if "R0" in ds else "PMData, rule R1"
            lab = nm
        elif fam == "SUPP_BASELINES":
            sec, lab = f"Supplementary, {'PMData' if ds.startswith('PMData') else 'SoccerMon'}", nm
        else:
            sec, lab = SECTIONS[fam], SHORT.get(nm, nm)
        if sec != prev:
            out.append(("header", sec, None))
            prev = sec
        out.append(("row", lab, [r for r in rows if (r["family"], r["dataset"], r["name"]) == k]))
    return out


def fig4():
    S.start("Figure 4", SCRIPT)
    items = fig4_rows()
    a1 = CT.swing_a1()
    pitch = 4.1
    n = len(items)
    top, ph = 12, n * pitch
    H = top + ph + 9 + 3 * pitch + 12
    fig = plt.figure(figsize=(W2, H * MM))
    L, PW = 50, 92
    ax = axes_mm(fig, L, top, PW, ph)
    axv = axes_mm(fig, L + PW + 4, top, 8, ph)
    axc = axes_mm(fig, L + PW + 16, top, 175 - (L + PW + 16), ph)
    axl = axes_mm(fig, 0, top, L - 2, ph)
    for a in (axv, axc, axl):
        a.axis("off")
    for a in (ax, axv, axc, axl):
        a.set_ylim(-0.5, n - 0.5)
    axl.set_xlim(0, 1); axc.set_xlim(0, 1); axv.set_xlim(-1, 1)
    pv = PLOTTED.setdefault("Figure 4", [])
    for i, (kind, lab, rs) in enumerate(items):
        y = n - 1 - i
        if kind == "header":
            axl.text(0.02, y, lab, fontweight="bold", va="center")
            ax.axhline(y, color="#E6E6E6", lw=3.2, zorder=0)
            continue
        axl.text(0.06, y, lab, va="center")
        prim = next(r for r in rs if r["metric"] == "primary")
        for r in rs:
            off, col, mk = (0.17, OI["blue"], "o") if r["metric"] == "primary" else (-0.17, OI["verm"], "s")
            ax.plot(r["ci"], [y + off] * 2, color=col, lw=0.9)
            ax.plot([r["estimate"]], [y + off], mk, color=col, ms=3.4, mfc=col if r["metric"] == "primary" else "white", mew=0.8)
            pv.append((f"{lab} {r['metric']} estimate", r["estimate"]))
            pv += [(f"{lab} {r['metric']} CI {j}", v) for j, v in enumerate(r["ci"])]
        axv.plot([0], [y], ls="", ms=4, **VMARK[verdict_class(prim["verdict"])])
        axc.text(0.02, y, "·".join(CODES[x] for x in prim["labels"]), va="center")
    ax.axvline(0, color=OI["black"], lw=0.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.set_xlabel("Difference, first − second (SD units)", labelpad=2)
    W = 175
    fig.text((L + PW + 8) / W, 1 - (top - 1.5) / H, "verdict", ha="center", va="bottom")
    fig.text((L + PW + 16.5) / W, 1 - (top - 1.5) / H, "labels", ha="left", va="bottom")
    hs = [Line2D([], [], color=OI["blue"], marker="o", ms=3.4), Line2D([], [], color=OI["verm"], marker="s", ms=3.4, mfc="white")]
    fig.legend(hs, ["rounded MAE (primary)", "RMSE (secondary)"], ncol=2, loc="lower left",
               bbox_to_anchor=(L / W, 1 - (top - 1.5) / H), frameon=False, borderaxespad=0)
    # SWING_CAL A1 (AUROC difference; separate scale)
    yb = top + ph + 9
    bx = axes_mm(fig, L, yb, PW, 3 * pitch)
    bl = axes_mm(fig, 0, yb, L - 2, 3 * pitch); bl.axis("off"); bl.set_xlim(0, 1); bl.set_ylim(-1.5, 1.5)
    bv = axes_mm(fig, L + PW + 4, yb, 8, 3 * pitch); bv.axis("off"); bv.set_xlim(-1, 1); bv.set_ylim(-1.5, 1.5)
    bc = axes_mm(fig, L + PW + 16, yb, 175 - (L + PW + 16), 3 * pitch); bc.axis("off"); bc.set_xlim(0, 1); bc.set_ylim(-1.5, 1.5)
    bl.text(0.02, 0.75, "SWING_CAL", fontweight="bold", va="center")
    bl.text(0.06, -0.5, "A1 V2 − SD7 swing AUROC", va="center")
    bx.plot(a1["ci"], [-0.5, -0.5], color=OI["green"], lw=0.9)
    bx.plot([a1["estimate"]], [-0.5], "D", color=OI["green"], ms=3.4)
    pv += [("A1 estimate", a1["estimate"])] + [(f"A1 CI {j}", v) for j, v in enumerate(a1["ci"])]
    bx.axvline(0, color=OI["black"], lw=0.5); bx.set_yticks([]); bx.set_ylim(-1.5, 1.5); bx.spines["left"].set_visible(False)
    bx.axhline(0.75, color="#E6E6E6", lw=3.2, zorder=0)
    bx.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
    bx.set_xlabel("AUROC difference", labelpad=2)
    bv.plot([0], [-0.5], ls="", ms=4, **VMARK[verdict_class(a1["verdict"])])
    bc.text(0.02, -0.5, "·".join(CODES[x] for x in a1["labels"]), va="center")
    save(fig, "Figure4", W2)


# ---------------------------------------------------------------- Figure 5: terciles, swing AUROC, coverage
def fig5():
    S.start("Figure 5", SCRIPT)
    H = 83
    fig = plt.figure(figsize=(W2, H * MM))
    pv = PLOTTED.setdefault("Figure 5", [])
    ax = axes_mm(fig, 12, 5, 42, 54)
    arms = (("L0", "V2-INC", OI["blue"]), ("v1_final", "V1 final", OI["sky"]), ("median", "7-day median", OI["orange"]),
            ("r7", "7-day mean", OI["yellow"]))
    terc = ("stable", "middle", "big swing")
    for j, (k, nm, col) in enumerate(arms):
        v = S.get(S.L, "swing_mean_over_quarters", "tercile_rule", k)
        ax.bar([i + (j - 1.5) * 0.2 for i in range(3)], [v[t]["mae"] for t in terc], 0.2, color=col, label=nm, ec="none")
        pv += [(f"a {nm} {t}", v[t]["mae"]) for t in terc]
    ax.set_xticks(range(3)); ax.set_xticklabels(["stable", "middle", "big\nswing"])
    ax.set_xlabel("deviation tercile", labelpad=2); ax.set_ylabel("Rounded MAE (SD units)", labelpad=2)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.2, -0.27), ncol=2, columnspacing=0.8, handlelength=1.0)
    letter(fig, 1, 2, "a")
    ax = axes_mm(fig, 86, 5, 38, 54)
    pa = S.get(S.SW, "results", "a", "within_athlete", "per_answer")
    for i, a in enumerate(S.ANSWERS):
        for nm, off, col, mk in (("S1_V2", 0.17, OI["blue"], "o"), ("S2_SD7", -0.17, OI["orange"], "s")):
            e = pa[a][nm]
            if e["value"] is None:          # no quarter met the inclusion rule (committed as None)
                if nm == "S2_SD7" or pa[a]["S2_SD7"]["value"] is not None:
                    ax.text(0.515, 6 - i, "not estimable", va="center", color="#555555")
                continue
            ax.plot(e["ci"], [6 - i + off] * 2, color=col, lw=0.8); ax.plot([e["value"]], [6 - i + off], mk, color=col, ms=2.8)
            pv += [(f"b {a} {nm}", e["value"])] + [(f"b {a} {nm} CI {j}", v) for j, v in enumerate(e["ci"])]
    w = S.get(S.SW, "results", "a", "within_athlete")
    for nm, off, col, mk, lab in (("S1_V2", 0.17, OI["blue"], "o", "V2"), ("S2_SD7", -0.17, OI["orange"], "s", "SD7 score")):
        ax.plot(w[nm]["ci"], [-1.3 + off] * 2, color=col, lw=1.2); ax.plot([w[nm]["pooled"]], [-1.3 + off], mk, color=col, ms=3.5, label=lab)
        pv += [(f"b pooled {nm}", w[nm]["pooled"])] + [(f"b pooled {nm} CI {j}", v) for j, v in enumerate(w[nm]["ci"])]
    ax.axvline(0.5, color=OI["black"], lw=0.5, ls=":")
    ax.set_yticks(list(range(7)) + [-1.3]); ax.set_yticklabels([S.ANSWER_NAMES[a] for a in S.ANSWERS[::-1]] + ["pooled"])
    ax.set_ylim(-1.9, 6.6)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    ax.set_xlabel("swing AUROC", labelpad=2)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.05, -0.17), ncol=2, columnspacing=0.8, handlelength=1.2)
    letter(fig, 60, 2, "b")
    ax = axes_mm(fig, 141, 5, 32, 54)
    for j, lev in enumerate(("80%", "90%")):
        b = S.get(S.SW, "results", "b", "levels", lev)
        sp = b["spread_all_answers"]
        x = j
        ax.add_patch(Rectangle((x - 0.18, sp["p25"]), 0.36, sp["p75"] - sp["p25"], fc=OI["sky"], ec=OI["blue"], lw=0.6))
        ax.plot([x - 0.18, x + 0.18], [sp["p50"]] * 2, color=OI["blue"], lw=1)
        ax.plot([x, x], [sp["p10"], sp["p25"]], color=OI["blue"], lw=0.6); ax.plot([x, x], [sp["p75"], sp["p90"]], color=OI["blue"], lw=0.6)
        ax.plot([x], [sp["min"]], "v", color=OI["blue"], ms=3)
        ax.errorbar([x + 0.3], [b["window_level"]], yerr=[[b["window_level"] - b["window_level_ci"][0]],
                    [b["window_level_ci"][1] - b["window_level"]]], fmt="D", color=OI["verm"], ms=3, lw=0.8, capsize=1.5)
        ax.plot([x - 0.3, x + 0.42], [b["nominal"]] * 2, color=OI["black"], lw=0.6, ls="--")
        pv += [(f"c {lev} {k}", sp[k]) for k in ("min", "p10", "p25", "p50", "p75", "p90")]
        pv += [(f"c {lev} window level", b["window_level"])] + [(f"c {lev} window CI {k}", v) for k, v in enumerate(b["window_level_ci"])]
        pv.append((f"c {lev} nominal", b["nominal"]))
    ax.set_xlim(-0.45, 1.55)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["80%", "90%"]); ax.set_xlabel("nominal level", labelpad=2)
    ax.set_ylabel("coverage", labelpad=2)
    hs = [Patch(fc=OI["sky"], ec=OI["blue"], lw=0.6),
          Line2D([], [], ls="", marker="v", color=OI["blue"], ms=3),
          Line2D([], [], ls="", marker="D", color=OI["verm"], ms=3),
          Line2D([], [], color=OI["black"], lw=0.6, ls="--")]
    ax.legend(hs, ["athletes", "minimum", "window level", "nominal"], frameon=False, loc="upper left",
              bbox_to_anchor=(-0.45, -0.17), ncol=2, columnspacing=0.6, handlelength=1.2)
    letter(fig, 128, 2, "c")
    save(fig, "Figure5", W2)


# ---------------------------------------------------------------- supplementary figures
S1_TITLES = {
    ("V2 confirmatory (stage RI)", "V2-INC − 7-day median"): ("RI, SoccerMon", "V2-INC − 7-day median"),
    ("V2 stage L (pre-registered)", "Supervised-only (L2) − JEPA (L0 = V2-INC)"): ("L, SoccerMon", "L2 − L0"),
    ("V3 replacement rule", "V3 − V2 final"): ("V3 rule, SoccerMon", "V3 − V2 final"),
}


def s1_title(r):
    if (r["family"], r["name"]) in S1_TITLES:
        return S1_TITLES[(r["family"], r["name"])]
    if r["family"] == "XTEAM":
        code, rest = r["name"].split(" ", 1)
        return (f"XTEAM {code}", rest)
    if r["family"] == "PMDATA":
        code, rest = r["name"].split(" ", 1)
        return (f"PMData {'R0' if 'R0' in r['dataset'] else 'R1'}, {code}", rest)
    code, rest = r["name"].split(" ", 1)
    return (f"{code}, {'PMData' if r['dataset'].startswith('PMData') else 'SoccerMon'}", rest)


def figS1():
    S.start("Supplementary Figure S1", SCRIPT)
    rows = [r for r in CT.catalogue() if r["metric"] == "primary" and r["per_unit"]]
    grid = [[r for r in rows if r["family"] in ("V2 confirmatory (stage RI)", "V2 stage L (pre-registered)", "V3 replacement rule")],
            [r for r in rows if r["family"] == "XTEAM"],
            [r for r in rows if r["family"] == "PMDATA" and "R1" in r["dataset"]],
            [r for r in rows if r["family"] == "PMDATA" and "R0" in r["dataset"]],
            [r for r in rows if r["family"] == "SUPP_BASELINES" and r["dataset"] == "SoccerMon"],
            [r for r in rows if r["family"] == "SUPP_BASELINES" and r["dataset"].startswith("PMData")]]
    if sum(len(g) for g in grid) != len(rows):
        raise RuntimeError("Figure S1: a contrast is not placed")
    def units_of(r):
        u = list(S.QUARTERS) if r["unit"] == "quarters" else (list(S.MONTHS) if r["unit"] == "months" else list(r["per_unit"]))
        return [x for x in u if x in r["per_unit"]] or list(r["per_unit"])
    heights = [len(units_of(g[0])) * 3.6 + 2 for g in grid]
    gap = 16
    H = sum(heights) + gap * len(grid) + 8
    fig = plt.figure(figsize=(W2, H * MM))
    pv = PLOTTED.setdefault("Supplementary Figure S1", [])
    y = 10
    for gi, (g, h) in enumerate(zip(grid, heights)):
        units = units_of(g[0])
        lab = [re.sub(r"^A-(Jan|Feb|Mar)$", r"\1", u) for u in units]
        if g[0]["family"] == "PMDATA" or g[0]["dataset"].startswith("PMData"):
            if lab != ["Jan", "Feb", "Mar"]:
                raise RuntimeError(f"Figure S1: unexpected PMData units {units}")
        lw = 24 if g[0]["family"] == "XTEAM" else 15
        k = len(g)
        pw = (175 - lw - 3 - (k - 1) * 5) / k
        axs = []
        for j, r in enumerate(g):
            if units_of(r) != units:
                raise RuntimeError("Figure S1: units differ within a row")
            a = axes_mm(fig, lw + j * (pw + 5), y, pw, h)
            for i, u in enumerate(units):
                d, c = r["per_unit"][u]
                a.plot(c, [i, i], color=OI["blue"], lw=0.8); a.plot([d], [i], "o", color=OI["blue"], ms=2.5)
                pv += [(f"{r['name']} {r['dataset']} {u} estimate", d)] + [(f"{r['name']} {r['dataset']} {u} CI {k}", v)
                                                                           for k, v in enumerate(c)]
            a.axvline(0, color=OI["black"], lw=0.5)
            a.set_yticks(range(len(units))); a.set_yticklabels(lab if j == 0 else [])
            a.set_ylim(len(units) - 0.5, -0.5)
            t1, t2 = s1_title(r)
            a.set_title(f"{t1}\n{t2}", loc="left", pad=2, linespacing=1.1)
            axs.append(a)
        lo = min(min(r["per_unit"][u][1][0] for u in units) for r in g)
        hi = max(max(r["per_unit"][u][1][1] for u in units) for r in g)
        lo, hi = min(lo, 0), max(hi, 0)
        pad = 0.05 * (hi - lo)
        for a in axs:
            a.set_xlim(lo - pad, hi + pad)
            nice_ticks(a.xaxis, 3)
        y += h + gap
    fig.text(0.5, 1.5 / H, "Difference, first − second (SD units; rounded MAE); 95% CI per unit", ha="center", va="bottom")
    save(fig, "FigureS1_per_quarter_month", W2)


def _spread(ys, min_gap):
    """End-label positions: the targets ys moved apart by at least min_gap (order kept)."""
    order = np.argsort(ys)
    out = np.array(ys, float)[order]
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + min_gap)
    shift = (np.mean(np.array(ys)[order]) - np.mean(out))
    out += shift
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + min_gap)
    res = np.empty_like(out)
    res[order] = out
    return res


def figS2():
    S.start("Supplementary Figure S2", SCRIPT)
    h = S.get(S.SB, "history_length", "scores")
    H = 74
    fig = plt.figure(figsize=(W2, H * MM))
    pv = PLOTTED.setdefault("Supplementary Figure S2", [])
    fr = ("0.25", "0.50", "0.75", "1.00")
    qcol = dict(zip(S.QUARTERS, (OI["orange"], OI["sky"], OI["green"], OI["verm"])))
    for c, (m, yl) in enumerate((("primary", "Rounded MAE (SD units)"), ("secondary", "RMSE (SD units)"))):
        ax = axes_mm(fig, 18 + c * 88, 4, 67, 52)
        ends = {}
        for model, ls, mk in (("V2", "-", "o"), ("LGBM", "--", "s")):
            for q in S.QUARTERS:
                e = h[f"{q} {model}"]
                ys = [sum(e[x][m]) / len(e[x][m]) for x in fr]
                ax.plot([float(x) * 100 for x in fr], ys, ls=ls, marker=mk, color=qcol[q], ms=2.6, lw=0.9)
                pv += [(f"{m} {q} {model} {x}", v) for x, v in zip(fr, ys)]
                ends.setdefault(q, []).append(ys[-1])
        lo, hi = ax.get_ylim()
        targets = [float(np.mean(ends[q])) for q in S.QUARTERS]
        lab_y = _spread(targets, 0.085 * (hi - lo))
        for q, t, ly in zip(S.QUARTERS, targets, lab_y):
            ax.annotate(q, (101.5, t), (105, ly), va="center", ha="left", color=qcol[q], annotation_clip=False,
                        arrowprops={"arrowstyle": "-", "lw": 0.5, "color": qcol[q], "shrinkA": 0, "shrinkB": 1})
        ax.set_ylim(min(lo, min(lab_y) - 0.04 * (hi - lo)), max(hi, max(lab_y) + 0.04 * (hi - lo)))
        ax.set_xlim(20, 125)
        ax.spines["bottom"].set_bounds(20, 101.5)
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlabel("training history kept (%)", labelpad=2)
        ax.set_ylabel(yl, labelpad=2)
        nice_ticks(ax.yaxis, 5)
        ax.grid(lw=0.3, color="#DDDDDD")
        letter(fig, 1 + c * 88, 1.5, "ab"[c])
    hs = [Line2D([], [], color=OI["grey"], ls="-", marker="o", ms=2.6), Line2D([], [], color=OI["grey"], ls="--", marker="s", ms=2.6)]
    fig.legend(hs, ["V2", "LightGBM"], ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False)
    save(fig, "FigureS2_history_length", W2)


def main():
    for fn in (fig1, fig2, fig3, fig4, fig5, figS1, figS2):
        fn()
    S.save_registry(S.ROOT / "paper/figures/registry.json")
    meta = {"font": {k: v for k, v in FONT.items() if k != "matplotlib_resolves_to"},
            "text_size_pt": PT, "tiff_dpi": TIFF_DPI, "png_preview_dpi": PNG_DPI, "figures": QA}
    for f in meta["font"]["files"].values():
        f["path"] = os.path.basename(f["path"])            # cache location is machine-specific
    (OUT / "FIGURE_QA.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "PLOTTED_VALUES.json").write_text(json.dumps({k: [[a, float(b)] for a, b in v] for k, v in PLOTTED.items()},
                                                        indent=0, ensure_ascii=False), encoding="utf-8")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
