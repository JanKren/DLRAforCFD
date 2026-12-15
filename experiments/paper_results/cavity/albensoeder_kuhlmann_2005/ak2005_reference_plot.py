"""plot_paper_figures.py

Reproduce centerline benchmark figures from
    S. Albensoeder & H.C. Kuhlmann,
    "Accurate three-dimensional lid-driven cavity flow",
    J. Comput. Phys. 206 (2005) 536-558.

Tables 5 and 6 give v(x,0,0), p(x,0,0), u(0,y,0), p(0,y,0) on the
centerlines for Re=1000, Gamma=1 with rigid end-walls (Lambda in {1,2,3})
and periodic end-walls (Lambda=1, sampled in two planes z0=0 and
z1=z0+Lambda/6 to capture the Taylor-Goertler structure).

Run:
    python plot_paper_figures.py
or import and call ``fig_centerline_profiles()``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent
T5 = DATA_DIR / "albensoeder2005_table5_x_axis.csv"
T6 = DATA_DIR / "albensoeder2005_table6_y_axis.csv"

# ---------------------------------------------------------------------------
# Style: publication-ready, colour-blind safe, distinguishable in greyscale
# ---------------------------------------------------------------------------
CASES = [
    # key suffix in CSV    label               colour      linestyle  marker
    ("rigid_L1",          r"rigid, $\Lambda=1$", "#1f77b4", "-",       "o"),
    ("rigid_L2",          r"rigid, $\Lambda=2$", "#2ca02c", "-",       "s"),
    ("rigid_L3",          r"rigid, $\Lambda=3$", "#d62728", "-",       "^"),
    ("per_L1_z0",         r"periodic, $z_0=0$",  "#9467bd", "--",      "v"),
    ("per_L1_z1",         r"periodic, $z_1$",    "#8c564b", "--",      "D"),
]

RC = {
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def _load() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not (T5.exists() and T6.exists()):
        raise FileNotFoundError(
            f"Missing CSVs.\n  expected: {T5}\n            {T6}"
        )
    return pd.read_csv(T5), pd.read_csv(T6)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_centerline_profiles(savepath: str | Path | None = "fig_centerline_profiles.pdf",
                            show: bool = False) -> plt.Figure:
    """Velocity and pressure on the cavity centerlines, Re=1000, Gamma=1.

    Reproduces the benchmark data from Tables 5 and 6.
    Top row:    v(x,0,0)/Re,         u(0,y,0)/Re
    Bottom row: p(x,0,0)/Re^2,       p(0,y,0)/Re^2
    """
    t5, t6 = _load()

    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.4), sharex="col")

        # ---- top-left: v(x,0,0)/Re ----
        ax = axes[0, 0]
        for key, lbl, c, ls, mk in CASES:
            ax.plot(t5["x"], t5[f"v_Re_{key}"],
                    color=c, ls=ls, marker=mk, label=lbl)
        ax.axhline(0, color="k", lw=0.4, alpha=0.5)
        ax.set_ylabel(r"$v(x,0,0)\,/\,Re$")
        ax.set_title(r"(a) horizontal centerline")

        # ---- top-right: u(0,y,0)/Re ----
        ax = axes[0, 1]
        for key, lbl, c, ls, mk in CASES:
            ax.plot(t6["y"], t6[f"u_Re_{key}"],
                    color=c, ls=ls, marker=mk, label=lbl)
        ax.axhline(0, color="k", lw=0.4, alpha=0.5)
        ax.set_ylabel(r"$u(0,y,0)\,/\,Re$")
        ax.set_title(r"(b) vertical centerline")
        ax.legend(loc="lower right", frameon=False, ncol=1)

        # ---- bottom-left: p(x,0,0)/Re^2 ----
        ax = axes[1, 0]
        for key, lbl, c, ls, mk in CASES:
            ax.plot(t5["x"], t5[f"p_Re2_{key}"],
                    color=c, ls=ls, marker=mk, label=lbl)
        ax.axhline(0, color="k", lw=0.4, alpha=0.5)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$p(x,0,0)\,/\,Re^{2}$")

        # ---- bottom-right: p(0,y,0)/Re^2 ----
        ax = axes[1, 1]
        for key, lbl, c, ls, mk in CASES:
            ax.plot(t6["y"], t6[f"p_Re2_{key}"],
                    color=c, ls=ls, marker=mk, label=lbl)
        ax.axhline(0, color="k", lw=0.4, alpha=0.5)
        ax.set_xlabel(r"$y$")
        ax.set_ylabel(r"$p(0,y,0)\,/\,Re^{2}$")

        # Match x-limits to wall-to-wall
        for ax in axes[:, 0]:
            ax.set_xlim(-0.5, 0.5)
        for ax in axes[:, 1]:
            ax.set_xlim(-0.5, 0.5)

        fig.suptitle(
            r"Lid-driven cavity, $Re=1000$, $\Gamma=1$  "
            "(Albensoeder & Kuhlmann, JCP 2005, Tables 5 & 6)",
            y=0.995,
        )
        fig.tight_layout()

        if savepath is not None:
            fig.savefig(savepath)
            print(f"wrote {savepath}")
        if show:
            plt.show()

    return fig


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fig_centerline_profiles()
