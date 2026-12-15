#!/usr/bin/env python3
"""Schematic of the points and fibers of the interpolatory projection.

    python3 plot_points_fibers.py            # writes paper/figures/points_fibers.pdf

A grid of N^3 cells with N = 10 and rank r = 3.  (a) The orthogonal
projection contracts the convection with dense bases and needs it in every
cell.  (b) The interpolatory projection needs it only at the r^3 points of
the selected indices S_1 x S_2 x S_3 and on r fibers along each direction.
With the two-stage selection of Section 2.3 every fiber along direction k
runs through a pair of selected indices of the two other directions, so the
fibers pass through selected points.  The indices are illustrative, not
taken from a run.  No data is read.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
FIG = os.environ.get('S5_FIGDIR', os.path.join(REPO, 'paper', 'figures'))

N = 10
S = ([2, 5, 8], [1, 4, 8], [2, 6, 8])          # selected indices per direction
FIBERS = {0: [(1, 2), (4, 8), (8, 6)],          # along x at (j, k) in S_2 x S_3
          1: [(2, 6), (5, 2), (8, 8)],          # along y at (i, k) in S_1 x S_3
          2: [(2, 4), (5, 8), (8, 1)]}          # along z at (i, j) in S_1 x S_2
FIBER_COLOR = {0: ps.BLUE, 1: ps.PURPLE, 2: ps.GREEN}
POINT_COLOR = ps.VERMILION
# The figure is drawn at its printed size, 0.8 of the text width (2026-12-13),
# so the labels print at the sizes below.
WIDTH = 0.8 * ps.TEXT_WIDTH
FS_TITLE, FS_LABEL, FS_LEGEND = 8.5, 8.5, 8.0


def cube(ax):
    """Edges of the cube [0, N]^3 and the axis labels."""
    c = [0, N]
    for a in c:
        for b in c:
            ax.plot([0, N], [a, a], [b, b], color='0.35', lw=0.5)
            ax.plot([a, a], [0, N], [b, b], color='0.35', lw=0.5)
            ax.plot([a, a], [b, b], [0, N], color='0.35', lw=0.5)
    ax.text(N / 2, -2.6, 0, '$x$', ha='center', va='center', fontsize=FS_LABEL)
    ax.text(N + 2.1, N / 2, 0, '$y$', ha='center', va='center', fontsize=FS_LABEL)
    ax.text(-1.0, -1.0, N / 2, '$z$', ha='center', va='center', fontsize=FS_LABEL)
    ax.set_xlim(0, N)
    ax.set_ylim(0, N)
    ax.set_zlim(0, N)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()


def cells(ax, c, alpha):
    X, Y, Z = np.meshgrid(c, c, c, indexing='ij')
    ax.scatter(X.ravel(), Y.ravel(), Z.ravel(), s=1.4, color='0.55', alpha=alpha,
               depthshade=False, linewidths=0)


def points(ax, alpha=1.0, s=11):
    P = np.array([(i, j, k) for i in S[0] for j in S[1] for k in S[2]]) + 0.5
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=s, color=POINT_COLOR, alpha=alpha,
               depthshade=False, edgecolors='white', linewidths=0.4, zorder=5)


def main():
    ps.apply()
    fig = plt.figure(figsize=ps.size(1.86, width=WIDTH))
    c = np.arange(N) + 0.5

    ax = fig.add_subplot(1, 3, 1, projection='3d')
    cube(ax)
    cells(ax, c, 0.45)
    ax.set_title('(a) orthogonal: every cell', fontsize=FS_TITLE, pad=-6, loc='center')

    ax = fig.add_subplot(1, 3, 2, projection='3d')
    cube(ax)
    cells(ax, c, 0.10)
    points(ax)
    ax.set_title('(b) interpolatory: $r^3$ points', fontsize=FS_TITLE, pad=-6, loc='center')

    ax = fig.add_subplot(1, 3, 3, projection='3d')
    cube(ax)
    cells(ax, c, 0.10)
    points(ax, alpha=0.35, s=7)
    for k, pairs in FIBERS.items():
        for (a, b) in pairs:
            ends = [[0, N], [a + 0.5] * 2, [b + 0.5] * 2]
            line = [c, np.full(N, a + 0.5), np.full(N, b + 0.5)]
            if k == 1:
                ends = [[a + 0.5] * 2, [0, N], [b + 0.5] * 2]
                line = [np.full(N, a + 0.5), c, np.full(N, b + 0.5)]
            if k == 2:
                ends = [[a + 0.5] * 2, [b + 0.5] * 2, [0, N]]
                line = [np.full(N, a + 0.5), np.full(N, b + 0.5), c]
            ax.plot(*ends, color=FIBER_COLOR[k], lw=1.0)
            ax.scatter(*line, s=2.8, color=FIBER_COLOR[k], depthshade=False, linewidths=0)
    ax.set_title('(c) interpolatory: $r$ fibers', fontsize=FS_TITLE, pad=-6, loc='center')

    handles = [plt.Line2D([], [], ls='none', marker='o', ms=2.5, color='0.55',
                          label='grid cell'),
               plt.Line2D([], [], ls='none', marker='o', ms=4, color=POINT_COLOR,
                          label=r'point of $S_1\times S_2\times S_3$')]
    for k, name in ((0, 'fiber along $x$'), (1, 'along $y$'), (2, 'along $z$')):
        handles.append(plt.Line2D([], [], color=FIBER_COLOR[k], lw=1.0, marker='o', ms=2,
                                  label=name))
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=FS_LEGEND, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handlelength=1.4, handletextpad=0.4,
               columnspacing=1.0)
    fig.subplots_adjust(left=0.045, right=1.0, top=0.955, bottom=0.115, wspace=0.0)
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, 'points_fibers.pdf')
    fig.savefig(out)
    fig.savefig(out.replace('.pdf', '.png'), dpi=200)
    print('wrote', out)


if __name__ == '__main__':
    main()
