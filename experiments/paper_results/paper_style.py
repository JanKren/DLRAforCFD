"""Shared figure style of the paper (introduced 2 December 2026).

Every figure is drawn at its printed size, the full text width of the
manuscript (6.5 in), so labels print at the sizes set here (7.5-8.5 pt, exponents
and subscripts about 5.6-6 pt).  Text and
mathematics use STIX, a serif font bundled with matplotlib that has every glyph
the labels need.  Each entity keeps one colour and marker in all figures, from
the colour-blind-safe Okabe-Ito palette.

Use:
    import paper_style
    paper_style.apply()
    fig, ax = plt.subplots(1, 2, figsize=paper_style.size(2.5))
"""
import matplotlib as mpl
from cycler import cycler

TEXT_WIDTH = 6.5  # inches, \textwidth of paper/dlr_cfd.tex

# Okabe-Ito palette
BLACK = '#000000'
ORANGE = '#E69F00'
SKY = '#56B4E9'
GREEN = '#009E73'
YELLOW = '#F0E442'
BLUE = '#0072B2'
VERMILION = '#D55E00'
PURPLE = '#CC79A7'
GRAY = '0.45'

# One colour and marker per entity, in every figure
FOM = BLACK
REFERENCE = BLACK  # external reference data (A&K): open black triangles
RANK_COLOR = {4: VERMILION, 8: BLUE, 12: PURPLE, 16: ORANGE, 24: GREEN, 32: SKY}
RANK_MARKER = {4: 'v', 8: 's', 12: 'P', 16: 'o', 24: 'D', 32: 'X'}
RE_COLOR = {100: BLUE, 400: GREEN, 1000: VERMILION}
TOL_COLOR = {'1e-4': ORANGE, '1e-6': GREEN, '1e-8': BLUE}
SCHEME_COLOR = {'strict': BLUE, 'midpoint': ORANGE, 'perk1': GREEN, 'projected datum': GRAY}
MODE_COLOR = {0: BLUE, 1: ORANGE, 2: GREEN}      # x, y, z modes or u, v, w components
FOM_GRID = {64: ('0.6', ':'), 96: ('0.5', '-.'), 128: ('0.35', '--'), 192: ('0.2', '-.'), 256: (BLACK, '-')}

RC = {
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 8.5,
    'axes.titlesize': 8.5,
    'axes.labelsize': 8.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
    'legend.handlelength': 2.2,
    'legend.borderpad': 0.3,
    'legend.labelspacing': 0.3,
    'legend.framealpha': 0.9,
    'lines.linewidth': 1.0,
    'lines.markersize': 3.5,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4,
    'axes.grid': True,
    'grid.linewidth': 0.4,
    'grid.alpha': 0.3,
    'axes.titlelocation': 'left',  # panel titles read "(a) ...", left-aligned
    'axes.titlepad': 3,
    'axes.prop_cycle': cycler(color=[BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, YELLOW, BLACK]),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42,
}


def apply():
    """Set the paper style for all following figures."""
    mpl.rcParams.update(RC)


def size(height, width=TEXT_WIDTH):
    """Figure size in inches at the printed width (default: the full text width)."""
    return (width, height)
