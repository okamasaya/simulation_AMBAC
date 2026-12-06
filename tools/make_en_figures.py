"""English-label versions of the figures used by the dev.to articles (docs/Dev_Comminuty/).

The figure functions in sims/ draw Japanese labels (for Zenn and the papers).  This tool runs the
same figure functions from the saved results in data/ (no simulation is re-run), and just before each
figure is saved it replaces every Japanese text in it (titles, axis labels, legends, tick labels,
annotations) with English from tools/figure_text_en.py, then writes <name>_en.png next to the original.
The Japanese originals are not touched.

Numbers inside a label are matched as placeholders, so a label still translates when a re-run changes
its numbers.  If any Japanese text has no translation, the tool stops and lists it (nothing is saved
for that figure), so a new label can never slip into an English figure untranslated.

Usage (from the repository root):
    python tools/make_en_figures.py                # all figures, saved to images/ambac/*_en.png
    python tools/make_en_figures.py --collect      # only list the Japanese texts (to extend the table)
    python tools/make_en_figures.py bangai09_sense_delay   # one figure
"""
from __future__ import annotations

import argparse
import importlib
import os
import re
import textwrap
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.axis import Axis  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sims")); sys.path.insert(0, str(ROOT / "tools"))
IMG = ROOT / "images" / "ambac"

# figure name -> (script in sims/, function that draws it from data/)
FIGURES = {
    "bangai03_axel_arms": ("bangai03_axel_arms", "run_figure"),
    "bangai05_sensor_check": ("bangai05_sensor_check", "figure"),
    "bangai07_robust": ("bangai07_robust", "figure"),
    "bangai08_contact_blind": ("bangai08_contact_blind", "figure"),
    "bangai09_sense_delay": ("bangai09_sense_delay", "figure"),
    "bangai10_trinity": ("bangai10_trinity", "run_figure"),
    "bangai11_lifting_turn": ("bangai11_fiction", "cmd_figure"),
    "bangai11_dlive": ("bangai11_dlive", "cmd_figure"),
    "bangai11_dlive_story": ("bangai11_dlive", "cmd_story_figure"),
    "bangai11_dlive_canon": ("bangai11_dlive", "cmd_canon_figure"),
    "bangai11_dlive_post5": ("bangai11_dlive", "cmd_post5_figure"),
    "bangai12_hammer": ("bangai12_hammer", "figure_main"),
}

CJK = re.compile(r"[　-ヿ㐀-鿿＀-￯]")
NUM = re.compile(r"[-+−]?\d+(?:\.\d+)?")


def template(s: str):
    """'遅れ 100 ms' -> ('遅れ {} ms', ['100'])"""
    nums = NUM.findall(s)
    return NUM.sub("{}", s.replace("{", "{{").replace("}", "}}")), nums


def translate(s: str, table: dict):
    if not CJK.search(s):
        return s
    if s in table:                                    # exact text first
        return table[s]
    key, nums = template(s)
    if key in table:
        return table[key].format(*nums)
    return None


def texts(fig):
    return [t for t in fig.findobj(Text) if t.get_text()]


def fit_labels(fig):
    """English is longer than Japanese: wrap axes titles and axis labels that overrun their axes."""
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_window_extent(r)
        items = [(ax.title, box.width * 1.02), (ax.xaxis.label, box.width * 1.02), (ax.yaxis.label, box.height * 1.02)]
        for t, room in items:
            s = t.get_text()
            if not s or "\n" in s or "$" in s:
                continue
            w = t.get_window_extent(r)
            w = w.height if t is ax.yaxis.label else w.width
            if w > room:
                n = max(12, int(len(s) * room / w) - 1)
                t.set_text("\n".join(textwrap.wrap(s, n, break_on_hyphens=False)))


def run(names, collect=False, out=IMG):
    from figure_text_en import TABLE, TICKS
    found, missing = {}, {}
    orig_savefig = Figure.savefig

    orig_tight = Figure.tight_layout

    def to_english(fig, name=None):
        """Translate the Japanese texts in place; return those with no translation."""
        bad = []
        for t in texts(fig):
            s = t.get_text()
            if not CJK.search(s):
                continue
            if name:
                found.setdefault(name, []).append(s)
            e = translate(s, TABLE)
            if e is None:
                bad.append(s)
            elif not collect:
                t.set_text(e)
        if not collect:
            fit_labels(fig)
        return bad

    orig_ticklabels = Axis.set_ticklabels

    def set_ticklabels(self, labels, *a, **kw):       # tick labels are redrawn from these strings
        if not collect:
            labels = [TICKS.get(str(x)) or translate(str(x), TABLE) or str(x) for x in labels]
        return orig_ticklabels(self, labels, *a, **kw)

    def tight_layout(self, *a, **kw):                 # lay out with the English text, not the Japanese
        to_english(self)
        return orig_tight(self, *a, **kw)

    def savefig(self, fname, *a, **kw):
        name = Path(str(fname)).stem
        self.canvas.draw()                            # make the tick labels exist as texts
        bad = to_english(self, name)
        if collect:
            return
        if bad:
            missing[name] = bad
            print(f"  !! {name}: {len(bad)} untranslated text(s); not saved", flush=True)
            return
        dst = out / f"{name}_en.png"
        orig_savefig(self, dst, *a, **kw)
        print(f"  saved {dst.relative_to(ROOT)}", flush=True)

    Figure.savefig = savefig
    Figure.tight_layout = tight_layout
    Axis.set_ticklabels = set_ticklabels
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    rc_orig = plt.rcParams.__class__.__setitem__

    def rc_set(self, k, v):                           # the scripts ask for a CJK font; English needs none
        if k == "font.family":
            v = ["DejaVu Sans"]
        rc_orig(self, k, v)
    plt.rcParams.__class__.__setitem__ = rc_set
    try:
        done = set()
        for n in names:
            mod, fn = FIGURES[n]
            if (mod, fn) in done:
                continue
            done.add((mod, fn))
            print(f"{mod}.{fn}()", flush=True)
            cwd = os.getcwd(); os.chdir(ROOT / "sims")
            try:
                getattr(importlib.import_module(mod), fn)()
            finally:
                os.chdir(cwd); plt.close("all")
    finally:
        Figure.savefig = orig_savefig
        Figure.tight_layout = orig_tight
        Axis.set_ticklabels = orig_ticklabels
        plt.rcParams.__class__.__setitem__ = rc_orig
    return found, missing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    names = a.names or list(FIGURES)
    found, missing = run(names, collect=a.collect)
    if a.collect:
        seen = set()
        for name, ss in found.items():
            print(f"\n# {name}")
            for s in ss:
                k = template(s)[0]
                if k not in seen:
                    seen.add(k); print(repr(k))
    if missing:
        print("\nUntranslated (add to tools/figure_text_en.py):")
        for name, ss in missing.items():
            for s in ss:
                print(f"  {name}: {template(s)[0]!r}")
        sys.exit(1)
