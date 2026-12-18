"""Approved figure font: resolution, verification and (for Bitstream Courier) a local TrueType build.

SMHS permits Arial, Courier, Times and Symbol. Owner preference (2026-12-08): 1 Arial, 2 Times / Times New Roman,
3 Courier. This module takes the first family that is legitimately installed and verifies the actual font file (its name
table / Type 1 FamilyName), never the name requested from matplotlib: fontconfig silently maps "Arial" to Liberation
Sans here, which is NOT accepted. Unapproved families (Liberation, DejaVu, ...) are refused.

Courier route: the Debian package xfonts-scalable ships Bitstream's four Courier Type 1 outline fonts ("Courier 10
Pitch") under a licence that grants permission "to use, copy, modify, sublicense, sell, and redistribute ... the 4 Courier
Type 1 outline fonts for any purpose and without restriction", provided the notice is kept. matplotlib cannot read Type 1
outlines, so build() converts them unchanged in shape (cubic -> quadratic within 0.5/1000 em) to TrueType in a cache
OUTSIDE the repository, with the Bitstream notice and permission text in the name table. No font file is committed.
"""
import hashlib
import os
import re
from pathlib import Path

PREFERENCE = (("Arial", ("Arial",)), ("Times", ("Times New Roman", "Times")),
              ("Courier", ("Courier New", "Courier", "Courier 10 Pitch")))
REFUSED = re.compile(r"liberation|dejavu|nimbus|freefont|free(sans|serif|mono)|carlito|caladea|stix|cm[a-z]+10", re.I)
T1_DIR = Path("/usr/share/fonts/X11/Type1")
T1_FILES = {"Regular": "c0419bt_", "Italic": "c0582bt_", "Bold": "c0583bt_", "Bold Italic": "c0611bt_"}
T1_LICENCE = Path("/usr/share/doc/xfonts-scalable/copyright")
LICENCE_KEY = "the 4 Courier Type 1 outline fonts"
CACHE = Path(os.environ.get("SYNTH_FONT_CACHE", str(Path.home() / ".cache" / "synth-paper-fonts")))


class FontRefused(RuntimeError):
    pass


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sfnt_family(path):
    from matplotlib.ft2font import FT2Font
    f = FT2Font(str(path))
    return f.family_name, f.style_name


def _installed(fm):
    """Approved families with real files: {family_name: {style: path}} verified from each file's own name table."""
    found = {}
    for e in fm.fontManager.ttflist:
        if not e.fname.lower().endswith((".ttf", ".otf")):
            continue
        try:
            fam, style = _sfnt_family(e.fname)
        except Exception:  # noqa: BLE001  (unreadable font files are skipped)
            continue
        if any(fam == n for _, names in PREFERENCE for n in names) and not REFUSED.search(Path(e.fname).name):
            found.setdefault(fam, {})[style] = e.fname
    return found


def _t1_family(pfb):
    afm = pfb.with_suffix(".afm")
    m = re.search(r"^FamilyName (.+)$", afm.read_text(encoding="latin-1"), re.M)
    return m.group(1).strip() if m else None


def build_courier():
    """Bitstream Courier 10 Pitch Type 1 -> TrueType (cache outside the repository). Returns {style: path}."""
    from fontTools import version as ft_version
    from fontTools.agl import toUnicode
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.t1Lib import T1Font
    lic = T1_LICENCE.read_text(encoding="utf-8", errors="replace") if T1_LICENCE.exists() else ""
    if LICENCE_KEY not in lic:
        raise FontRefused(f"Bitstream Courier licence text not found in {T1_LICENCE}; not using the Type 1 fonts")
    i, j = lic.index("(c) Copyright 1989"), lic.index("BITSTREAM CHARTER is a registered trademark")
    notice = " ".join(lic[i:j].split())
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for style, stem in T1_FILES.items():
        pfb = T1_DIR / f"{stem}.pfb"
        if not pfb.exists() or _t1_family(pfb) != "Courier 10 Pitch":
            raise FontRefused(f"{pfb} missing or not Bitstream Courier 10 Pitch")
        dst = CACHE / f"Courier10Pitch-{style.replace(' ', '')}-from-{sha256(pfb)[:12]}.ttf"
        out[style] = str(dst)
        if dst.exists():
            continue
        t1 = T1Font(str(pfb)); t1.parse()
        gs = t1.getGlyphSet()
        order = [".notdef"] + sorted(n for n in gs.keys() if n != ".notdef")
        glyphs, metrics, cmap = {}, {}, {}
        for n in order:
            g = gs[n]
            rec = DecomposingRecordingPen(gs)
            g.draw(rec)
            tp = TTGlyphPen(None)
            rec.replay(Cu2QuPen(tp, max_err=0.5, reverse_direction=True))
            glyphs[n] = tp.glyph()
            bp = BoundsPen(None); rec.replay(bp)
            metrics[n] = (int(round(g.width)), int(bp.bounds[0]) if bp.bounds else 0)
            u = toUnicode(n)
            if len(u) == 1 and n != ".notdef":
                cmap.setdefault(ord(u), n)
        fb = FontBuilder(1000, isTTF=True)
        fb.setupGlyphOrder(order)
        fb.setupCharacterMap(cmap)
        fb.setupGlyf(glyphs)
        fb.setupHorizontalMetrics(metrics)
        fb.setupHorizontalHeader(ascent=858, descent=-299)
        ps = f"Courier10Pitch-{style.replace(' ', '')}"
        fb.setupNameTable({"copyright": notice, "familyName": "Courier 10 Pitch", "styleName": style,
                           "uniqueFontIdentifier": f"{ps} (TrueType conversion of {pfb.name}, fontTools {ft_version})",
                           "fullName": f"Courier 10 Pitch {style}", "psName": ps, "version": "Version 1.0",
                           "trademark": "Courier 10 Pitch: Bitstream Inc.",
                           "licenseDescription": notice})
        fb.setupOS2(sTypoAscender=858, sTypoDescender=-299, usWinAscent=858, usWinDescent=299, fsType=0,
                    usWeightClass=700 if "Bold" in style else 400,
                    fsSelection=(0x20 if "Bold" in style else 0) | (0x01 if "Italic" in style else 0) or 0x40)
        fb.setupPost(isFixedPitch=1, italicAngle=-12 if "Italic" in style else 0)
        fb.font["head"].macStyle = (1 if "Bold" in style else 0) | (2 if "Italic" in style else 0)
        fb.save(str(dst))
    return out


def resolve():
    """Register and return the approved font: {family, files{style: path, sha256}, route, ...}. Refuses otherwise."""
    from fontTools import version as ft_version
    import matplotlib
    from matplotlib import font_manager as fm
    inst = _installed(fm)
    for pref, names in PREFERENCE:
        for n in names:
            if n in inst and "Regular" in inst[n]:
                files = inst[n]
                route = "installed system font"
                break
        else:
            continue
        break
    else:
        if not all((T1_DIR / f"{s}.pfb").exists() for s in T1_FILES.values()):
            raise FontRefused("no approved font (Arial, Times, Courier) is legitimately available")
        pref, n, files = "Courier", "Courier 10 Pitch", build_courier()
        route = ("Bitstream Courier 10 Pitch Type 1 outlines (Debian xfonts-scalable; Bitstream licence permits use, "
                 "modification and redistribution) converted to TrueType locally by paper/figures/fonts.py")
    for p in files.values():
        fm.fontManager.addfont(p)
        fam, style = _sfnt_family(p)
        if fam != n or REFUSED.search(Path(p).name):
            raise FontRefused(f"{p}: resolved family {fam!r} is not the approved {n!r}")
    hit = fm.findfont(fm.FontProperties(family=n), fallback_to_default=False)
    if _sfnt_family(hit)[0] != n:
        raise FontRefused(f"matplotlib resolves {n!r} to {hit}")
    return {"preference": pref, "family": n, "route": route,
            "files": {s: {"path": p, "sha256": sha256(p), "name_table_family": _sfnt_family(p)[0]} for s, p in sorted(files.items())},
            "source_type1": ({s: {"file": str(T1_DIR / f"{stem}.pfb"), "sha256": sha256(T1_DIR / f"{stem}.pfb")}
                              for s, stem in T1_FILES.items()} if pref == "Courier" and n == "Courier 10 Pitch" else None),
            "matplotlib": matplotlib.__version__, "fonttools": ft_version, "matplotlib_resolves_to": hit}
