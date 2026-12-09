"""Shared matplotlib style and colours for the paper figures.

Every driver keeps the same colour in every figure; drivers the GRU does not
use are grey. Forecast horizons use one ordinal violet ramp (light = short).
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, MUTED, GRID = "#1d1d1b", "#52514e", "#8a8984", "#e6e4df"

# GRU drivers (validated categorical slots 1-5, CVD-safe as adjacent stack) +
# a neutral dark grey for the climatology channels taken together
DRIVER = {"hp30": "#2a78d6", "e_kl": "#eb6834", "sme": "#1baf7a",
          "image_ie": "#eda100", "sym_h": "#e87ba4", "climatology": "#55544f"}
LABEL = {"hp30": "Hp30", "e_kl": "E$_{KL}$", "sme": "SME", "image_ie": "IMAGE IE",
         "sym_h": "SYM-H", "climatology": "climatology"}
OTHER = "#b3b1aa"            # candidate drivers the GRU does not use
HORIZON = {1.0: "#a397f0", 3.0: "#6250d6", 6.0: "#2e2380"}
ACTIVE = "#efe9dc"           # shading of observed LSTID activity
SEQ = LinearSegmentedColormap.from_list(   # sequential blue, near-zero = light
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def apply() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": MUTED,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlepad": 6,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.6,
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04, "figure.facecolor": "white",
    })


def title(ax, letter: str, text: str) -> None:
    """Panel title: bold letter, plain text, left-aligned."""
    ax.set_title(rf"$\bf{{({letter})}}$  {text}")


def odds_axis(ax, which: str = "y") -> None:
    """Relabel a log-odds (SHAP) axis as odds factors exp(phi): x2, x1/2, ...
    The data stay in log-odds, so stacked contributions still add. Call after
    the limits are final."""
    import numpy as np
    axis = ax.yaxis if which == "y" else ax.xaxis
    lo, hi = ax.get_ylim() if which == "y" else ax.get_xlim()
    for base in (2, 10, 100):
        k = np.arange(np.ceil(lo / np.log(base)), np.floor(hi / np.log(base)) + 1).astype(int)
        if len(k) <= 7:
            break

    def lab(n):
        v = base ** abs(n)
        return "×1" if n == 0 else (f"×{v:g}" if n > 0 else f"×1/{v:g}")
    axis.set_major_locator(mpl.ticker.FixedLocator(k * np.log(base)))
    axis.set_major_formatter(mpl.ticker.FixedFormatter([lab(n) for n in k]))
    axis.set_minor_locator(mpl.ticker.NullLocator())
