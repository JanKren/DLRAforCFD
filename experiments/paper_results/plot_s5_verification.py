#!/usr/bin/env python3
"""Section 5, Figure 2 ("Verification"): four panels from the Section 5 campaign.

    nice -n 19 taskset -c 8-15 python3 plot_s5_verification.py

Reads only (never runs a solver).  Inputs, under S5_DATA (default
experiments/cavity3d/data/s5_2026-12-13, written by run_s5_campaign.sh at
commit a2d9baf); each run folder <group>/<run>/ holds <run>.log:

  R5/mms_space_N{16,24,32,48,64,96}   `benchmark_dlra mms N 100 8 0.5`, 1024 steps
        (dt = 4.88e-4): manufactured solution, FOM and DLRA r = 4, 8, 16 against
        the exact solution at T = 0.5 (one result line per solver);
  R5/mms_fom_N{64,96}_n2048           the FOM at 2048 steps (temporal part check);
  R5/mms_time_N32, R5/mms_stokes_time_N32   temporal study of the manufactured
        solution (Navier-Stokes, Stokes), 32..256 steps against 2048 (numbers
        only, not plotted);
  R5/perk_N32_r{8,16}/perk_convergence.tsv  `perk_perf 32 100 r`: momentum
        equations without pressure coupling, N = 32, T = 0.05, relative L2 error
        in u against PERK2 with the orthogonal projection at rank min(2r, 31) and
        T/2048; arms VDEIM(strict) = PERK2 interpolatory, ORTHO(strict) = PERK2
        orthogonal, ORTHO(perk1) = PERK1 orthogonal;
  R5/order_{fom,dl}_N24_{osc,const}[_r16]   `osc_order 24 100 1`: pressure-
        coupled solver, lid sin(2 pi t) (osc) or 1 (const) from rest, T = 1,
        relative L2 error of (u, v, w) against the same solver at dt_0/256;
  R4/stokes_N{32,64,128}_n{4,32}       Stokes manufactured solution: n4 = steps
        T/4..T/32 against T/256, n32 = T/32..T/256 against T/2048;
  R2/hosvd64_r{24,16}/data/akwp_diag_Re1000_N64_r*.csv   Re = 1000, N = 64
        cavity with the corrector diagnostic (columns: check_s5_diagnostics.py).

Panels (paper/figures/verification.pdf and .png):
  (a) manufactured solution in space: relative L2 error against the exact
      solution vs N at dt = 4.88e-4; velocity solid (FOM, DLRA r = 4, 8, 16),
      pressure against p(T - dt/2) dashed (FOM, DLRA r = 8, 16); guide N^-2;
  (b) order in time at r = 16: momentum only (Theorem 1), PERK2 interpolatory
      (solid), PERK2 orthogonal (dashed, open), PERK1 orthogonal (dotted), and
      the pressure-coupled solver with the oscillating lid (DLRA dash-dotted,
      FOM black); guides dt and dt^2.  The two experiments differ in N, T and
      norm (see above); both are relative L2 errors against a fine-step run;
  (c) stiffness: Stokes manufactured solution, DLRA r = 16 (PERK2) error vs
      step on N = 32, 64, 128 (the two sweeps joined; at T/32 the n32 value);
      vertical lines at the explicit RK2 limit dt_E = 2 / (12 nu / h^2) =
      Re h^2 / 6, h = 1/N (interval [-2, 0], spectral radius of nu times the
      7-point Laplacian bounded by 12 nu / h^2);
  (d) Lemma 2 along the Re = 1000, N = 64, r = 24 run: ||D Y*||, ||D Y^(1)||,
      ||D Y^(2)|| (thin lines) and the bound terms delta^2 ||D Y*||,
      delta ||D|| e_1, ||D|| e_2 (wide light bands, same colour per stage),
      volume-weighted l2, every step (r = 16 printed only).

Prints the observed orders and the other numbers quoted in the text
(collected with their sources in s5_numbers/verification.md).
"""
import csv
import math
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import paper_style
from paper_style import FOM, RANK_COLOR, RANK_MARKER, GRAY

paper_style.apply()

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
S5 = os.environ.get('S5_DATA', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 's5_2026-12-13'))
FIG = os.environ.get('S5_FIGDIR', os.environ.get('FIG_OUT', os.path.join(REPO, 'paper', 'figures')))
NS = (16, 24, 32, 48, 64, 96)
RE = 100
NUM = r'([-+]?\d+\.\d+e[-+]\d+|[-+]?\d+\.\d+|nan|inf)'


def run_log(group, run):
    path = os.path.join(S5, group, run, f'{run}.log')
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


# ------------------------------------------------------------------ parsers
def parse_single(path):
    """{label: errors} from the one-line-per-solver output of `mms`."""
    pat = re.compile(r'^\s+(FOM|DLRA r=\d+)\s+u ' + NUM + r'\s+v ' + NUM + r'\s+w ' + NUM +
                     r'\s+all ' + NUM + r'\s+max ' + NUM + r'\s+p ' + NUM +
                     r'\s+p\(T-dt/2\) ' + NUM + r'\s+div max ' + NUM + r' L2 ' + NUM +
                     r'\s+wall/int max ' + NUM + '/' + NUM)
    keys = ['u', 'v', 'w', 'all', 'max', 'p', 'ph', 'divmax', 'divl2', 'wall', 'int']
    out = {}
    with open(path) as f:
        for line in f:
            m = pat.match(line)
            if m:
                out[m.group(1)] = dict(zip(keys, map(float, m.groups()[1:])))
    return out


def parse_time(path):
    """{label: {'nref', 'ref', 'levels'}} from a temporal study of `mms`."""
    head = re.compile(r'^\s+(FOM|DLRA r=\d+), reference (\d+) steps')
    refl = re.compile(r'^\s+reference vs exact: all ' + NUM + r'\s+p ' + NUM + r'\s+p\(T-dt/2\) ' + NUM)
    lev = re.compile(r'^\s+n=(\d+)\s+dt=' + NUM + r'\s+vs ref: u ' + NUM + ' v ' + NUM + ' w ' + NUM +
                     ' all ' + NUM + ' p ' + NUM + r' p\(-dt/2\) ' + NUM + r'.*\| vs exact: all ' + NUM +
                     ' p ' + NUM + r' p\(T-dt/2\) ' + NUM + ' div ' + NUM)
    out, cur = {}, None
    with open(path) as f:
        for line in f:
            m = head.match(line)
            if m:
                cur = m.group(1)
                out[cur] = {'nref': int(m.group(2)), 'levels': []}
                continue
            m = refl.match(line)
            if m and cur:
                out[cur]['ref'] = dict(zip(['all', 'p', 'ph'], map(float, m.groups())))
                continue
            m = lev.match(line)
            if m and cur:
                g = m.groups()
                d = dict(zip(['dt', 'u', 'v', 'w', 'all', 'p', 'ph', 'x_all', 'x_p', 'x_ph', 'x_div'],
                             map(float, g[1:])))
                d['n'] = int(g[0])
                out[cur]['levels'].append(d)
    return out


def parse_osc(path):
    """{'FOM': [(dt, err)], 'DLRA': [(dt, err, vs FOM)], 'dl_vs_fom_ref': x} from `osc_order`."""
    out = {'FOM': [], 'DLRA': []}
    part = None
    with open(path) as f:
        for line in f:
            if 'FOM temporal order' in line:
                part = 'FOM'
            elif 'DLRA-PISO r=' in line:
                part = 'DLRA'
            m = re.match(r'^\s+dt=' + NUM + r'\s+error ' + NUM + r'(?:.*vs FOM at this dt ' + NUM + ')?', line)
            if m and part:
                g = [float(x) if x is not None else math.nan for x in m.groups()]
                out[part].append(tuple(g) if part == 'DLRA' else tuple(g[:2]))
            m = re.match(r'^\s+DLRA dt/\S+ vs FOM dt/\S+: ' + NUM, line)
            if m:
                out['dl_vs_fom_ref'] = float(m.group(1))
    return out


def read_perk(path):
    data = {}
    with open(path) as f:
        next(f)
        for line in f:
            m, dt, err, *_ = line.rstrip('\n').split('\t')
            data.setdefault(m, ([], []))
            data[m][0].append(float(dt))
            data[m][1].append(float(err))
    return {m: (np.array(d), np.array(e)) for m, (d, e) in data.items()}


def read_diag(path):
    rows = list(csv.DictReader(open(path)))
    keys = ('step', 't', 'divl2_pred', 'divl2_c1', 'divl2_c2', 'delta', 'Dnorm', 'e1', 'e2')
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


# ------------------------------------------------------------------ helpers
def local_orders(x, e):
    """Local slopes d log e / d log x between consecutive points."""
    return [math.log(e[i] / e[i + 1]) / math.log(x[i] / x[i + 1]) for i in range(len(x) - 1)]


def space_orders(N, e):
    """Observed spatial orders, -d log e / d log N."""
    return [-o for o in local_orders(N, e)]


def lsq_order(x, e, n=None):
    """Least-squares slope of log e against log x, over the n largest x."""
    x, e = np.asarray(x, float), np.asarray(e, float)
    i = np.argsort(-x)[:n] if n else np.arange(len(x))
    return float(np.polyfit(np.log(x[i]), np.log(e[i]), 1)[0])


def fmt(v):
    return ', '.join(f'{o:.2f}' for o in v)


def dt_explicit(N, Re=RE):
    """Largest stable step of explicit RK2 for the diffusion: [-2, 0] / (12 nu / h^2)."""
    h, nu = 1.0 / N, 1.0 / Re
    return 2.0 / (12.0 * nu / h ** 2)


def guide(ax, x, y, ls, text, at, offset, ha, va):
    """Grey order guide through the points (x, y), labelled next to point `at`."""
    ax.plot(x, y, ls=ls, color=GRAY, lw=0.8, zorder=1.5)
    ax.annotate(text, (x[at], y[at]), xytext=offset, textcoords='offset points',
                ha=ha, va=va, color=GRAY)


def draw(ax, x, y, color, ls, marker, open_marker=False, ms=None, zorder=2, label=None):
    """open_marker: True (white face) or 'ring' (transparent face, shows what is under it)."""
    mfc = {True: 'white', 'ring': 'none', False: color}[open_marker]
    # the line under the FOM's (zorder 2.6), the markers over it
    ax.loglog(x, y, ls=ls, color=color, zorder=zorder, label=label)
    if marker:
        ax.loglog(x, y, ls='none', marker=marker, ms=ms or plt.rcParams['lines.markersize'],
                  mfc=mfc, mec=color, zorder=zorder + 1)


# ------------------------------------------------------------------ panel (a)
def panel_space(ax):
    space = {N: parse_single(run_log('R5', f'mms_space_N{N}')) for N in NS}
    print('\n(a) manufactured solution in space, dt = 4.88e-4, T = 0.5 '
          '(R5/mms_space_N*/mms_space_N*.log)')
    for lab in ('FOM', 'DLRA r=4', 'DLRA r=8', 'DLRA r=16'):
        e = [space[N][lab] for N in NS]
        print(f'  {lab:10s} velocity  ' + ' '.join(f'{d["all"]:.3e}' for d in e)
              + f'   orders {fmt(space_orders(NS, [d["all"] for d in e]))}')
        print(f'  {"":10s} p(T-dt/2) ' + ' '.join(f'{d["ph"]:.3e}' for d in e)
              + f'   orders {fmt(space_orders(NS, [d["ph"] for d in e]))}')
        print(f'  {"":10s} wall max  ' + ' '.join(f'{d["wall"]:.3e}' for d in e)
              + f'   orders {fmt(space_orders(NS, [d["wall"] for d in e]))}')
        print(f'  {"":10s} max       ' + ' '.join(f'{d["max"]:.3e}' for d in e)
              + f'   orders {fmt(space_orders(NS, [d["max"] for d in e]))}')
        if lab != 'FOM':
            print(f'  {"":10s} vel/FOM-1 ' + ' '.join(
                f'{100 * (space[N][lab]["all"] / space[N]["FOM"]["all"] - 1):+.2f}%' for N in NS))
            print(f'  {"":10s} p/FOM-1   ' + ' '.join(
                f'{100 * (space[N][lab]["ph"] / space[N]["FOM"]["ph"] - 1):+.1f}%' for N in NS))
            print(f'  {"":10s} div max   ' + ' '.join(f'{d["divmax"]:.2e}' for d in e)
                  + '   div L2 ' + ' '.join(f'{d["divl2"]:.2e}' for d in e))
    for N in (64, 96):
        p = os.path.join(S5, 'R5', f'mms_fom_N{N}_n2048', f'mms_fom_N{N}_n2048.log')
        if os.path.exists(p):
            a, b = space[N]['FOM'], parse_single(p)['FOM']
            print(f'  FOM N={N} 1024 vs 2048 steps: velocity {a["all"]:.4e} / {b["all"]:.4e}, '
                  f'p(T-dt/2) {a["ph"]:.4e} / {b["ph"]:.4e}, p(T) {a["p"]:.4e} / {b["p"]:.4e}')

    solvers = [('FOM', FOM, None), ('DLRA r=4', RANK_COLOR[4], RANK_MARKER[4]),
               ('DLRA r=8', RANK_COLOR[8], RANK_MARKER[8]),
               ('DLRA r=16', RANK_COLOR[16], RANK_MARKER[16])]
    for lab, col, mk in solvers:
        x = list(NS)
        # FOM: black line without markers, drawn over the DLRA lines
        z = 2.6 if lab == 'FOM' else 2
        draw(ax, x, [space[N][lab]['all'] for N in NS], col, '-', mk, zorder=z)
        if lab != 'DLRA r=4':
            draw(ax, x, [space[N][lab]['ph'] for N in NS], col, '--', mk, open_marker=True, zorder=z)
    e0 = space[NS[0]]['FOM']['all']
    gx = np.array([NS[0], NS[-1]], float)
    gx = np.array([NS[0], 40, NS[-1]], float)
    guide(ax, gx, 0.35 * e0 * (NS[0] / gx) ** 2, ':', r'$N^{-2}$', 1, (-2, -2), 'right', 'top')
    ax.set_xticks(NS)
    ax.set_xticklabels([str(N) for N in NS])
    ax.minorticks_off()
    ax.set_xlabel('$N$')
    ax.set_ylabel(r'relative $L^2$ error')
    ax.set_title('(a) manufactured solution in space')
    handles = [Line2D([], [], color=c, marker=m, label=('FOM' if l == 'FOM' else f'DLRA $r={l[7:]}$'))
               for l, c, m in solvers]
    handles += [Line2D([], [], color='k', ls='-', label='velocity'),
                Line2D([], [], color='k', ls='--', label='pressure')]
    ax.set_ylim(2.5e-4, 0.45)
    ax.legend(handles=handles, loc='upper right', ncol=2, columnspacing=0.8, handlelength=1.8, fontsize=7)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 12)


# ------------------------------------------------------------------ panel (b)
def panel_time(ax):
    print('\n(b) temporal order')
    arms = [('VDEIM(strict)', '-', False, 'PERK2, interpolatory'),
            ('ORTHO(strict)', '--', True, 'PERK2, orthogonal'),
            ('ORTHO(perk1)', ':', True, 'PERK1, orthogonal')]
    perk = {}
    for r in (8, 16):
        p = os.path.join(S5, 'R5', f'perk_N32_r{r}', 'perk_convergence.tsv')
        perk[r] = read_perk(p)
        print(f'  momentum only, N=32, r={r}, T=0.05 ({os.path.relpath(p, S5)})')
        for key, *_ in arms:
            dt, err = perk[r][key]
            print(f'    {key:14s} LSQ order (4 coarsest) {lsq_order(dt, err, 4):.3f}  '
                  f'(all 6) {lsq_order(dt, err):.3f}  local {fmt(local_orders(dt, err))}  '
                  f'coarsest {err[np.argmax(dt)]:.4e}  finest {err[np.argmin(dt)]:.4e}')
        di, ei = perk[r]['VDEIM(strict)']
        do, eo = perk[r]['ORTHO(strict)']
        assert np.allclose(di, do)
        dev = np.abs(ei / eo - 1)
        print(f'    interpolatory vs orthogonal PERK2: |e_I/e_O - 1| per step '
              + ' '.join(f'{100 * v:.2f}%' for v in dev)
              + f'; max over the 4 coarsest {100 * dev[np.argsort(-di)[:4]].max():.2f}%')
        if 'PERK2(str-half)' in perk[r]:
            dt, err = perk[r]['PERK2(str-half)']
            print(f'    (W-projection arm PERK2(str-half): LSQ order {lsq_order(dt, err, 4):.3f}, '
                  f'coarsest {err[np.argmax(dt)]:.4e})')
    osc = {}
    for run in ('order_fom_N24_osc', 'order_fom_N24_const', 'order_dl_N24_osc_r16', 'order_dl_N24_const_r16'):
        osc[run] = parse_osc(run_log('R5', run))
        print(f'  coupled, {run} ({run}/{run}.log)')
        for part in ('FOM', 'DLRA'):
            L = osc[run][part]
            if not L:
                continue
            dt = [l[0] for l in L]
            e = [l[1] for l in L]
            print(f'    {part:4s} errors ' + ' '.join(f'{v:.3e}' for v in e)
                  + f'  local orders {fmt(local_orders(dt, e))}')
            if part == 'DLRA':
                print(f'         vs FOM at the same dt ' + ' '.join(f'{l[2]:.3e}' for l in L)
                      + f'; at dt/256 {osc[run].get("dl_vs_fom_ref", math.nan):.3e}')

    # momentum only, r = 16 (r = 8 coincides to plotting accuracy)
    c = RANK_COLOR[16]
    mk = RANK_MARKER[16]
    handles = []
    for key, ls, op, lab in arms:
        dt, err = perk[16][key]
        ring = key == 'ORTHO(strict)'   # a larger open ring around the filled marker it matches
        ms = 6.0 if ring else None
        draw(ax, dt, err, c, ls, mk, open_marker='ring' if ring else op, ms=ms, zorder=2.2 if op else 2)
        handles.append(Line2D([], [], color=c, ls=ls, marker=mk, mfc='none' if op else c,
                              ms=ms or plt.rcParams['lines.markersize'], label=lab))
    # pressure-coupled, oscillating lid, N = 24
    fo = osc['order_fom_N24_osc']['FOM']
    dl = osc['order_dl_N24_osc_r16']['DLRA']
    draw(ax, [l[0] for l in fo], [l[1] for l in fo], FOM, '-', None, zorder=2.6)
    draw(ax, [l[0] for l in dl], [l[1] for l in dl], c, '-.', 'D', ms=3.0)
    coupled = [Line2D([], [], color=c, ls='-.', marker='D', ms=3.0, label='DLRA'),
               Line2D([], [], color=FOM, ls='-', label='FOM')]
    # guides: dt^2 under PERK2 on the left, dt over PERK1 on the right (clear of the keys)
    dt, err = perk[16]['VDEIM(strict)']
    i0 = int(np.argmax(dt))
    d = np.sort(dt)[:3]
    guide(ax, d, 0.3 * err[i0] * (d / dt[i0]) ** 2, (0, (1, 1.5)), r'$\Delta t^2$', 1, (2, -2), 'left', 'top')
    dt1, err1 = perk[16]['ORTHO(perk1)']
    d = np.array([2.5e-3, dt1.max()])
    guide(ax, d, 2.6 * err1[i0] * (d / dt1[i0]), (0, (4, 2)), r'$\Delta t$', 1, (0, 2), 'center', 'bottom')
    ax.set_xlabel(r'$\Delta t$')
    ax.set_ylabel(r'relative $L^2$ error')
    ax.set_title(r'(b) order in time, $r=16$')
    ax.set_ylim(1e-9, 1.0)
    leg = ax.legend(handles=handles, loc='upper left', title='momentum only', alignment='left', fontsize=7,
                    title_fontsize=7, handlelength=1.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 300)
    ax.add_artist(leg)
    ax.legend(handles=coupled, loc='lower right', title='pressure-coupled', alignment='left', fontsize=7,
              title_fontsize=7, handlelength=1.8)


# ------------------------------------------------------------------ panel (c)
GRID_COLOR = {32: '#E69F00', 64: '#A87300', 128: '#5E3E00'}   # r = 16 orange, darker with N


def stokes_sweep(N, lab='DLRA r=16'):
    """Joined sweeps: steps T/4..T/16 from n4 (vs T/256), T/32..T/256 from n32 (vs T/2048)."""
    a = parse_time(run_log('R4', f'stokes_N{N}_n4'))[lab]
    b = parse_time(run_log('R4', f'stokes_N{N}_n32'))[lab]
    pts = {round(l['dt'], 12): l['all'] for l in a['levels']}
    over = {round(l['dt'], 12): l['all'] for l in b['levels']}
    joint = sorted(set(pts) & set(over))
    pts.update(over)
    dt = np.array(sorted(pts, reverse=True))
    return dt, np.array([pts[d] for d in dt]), a, b, joint


def panel_stiff(ax):
    print('\n(c) Stokes manufactured solution, step sweep (R4/stokes_N*_n{4,32})')
    for N in (32, 64, 128):
        dE = dt_explicit(N)
        for lab in ('FOM', 'DLRA r=8', 'DLRA r=16'):
            dt, e, a, b, joint = stokes_sweep(N, lab)
            loc = local_orders(dt, e)
            print(f'  N={N:3d} {lab:9s} errors ' + ' '.join(f'{v:.3e}' for v in e)
                  + f'  local orders {fmt(loc)}  LSQ (all) {lsq_order(dt, e):.3f}')
            if lab == 'DLRA r=16':
                above = dt > dE
                print(f'      explicit RK2 limit dt_E = h^2/(6 nu) = {dE:.4e}; largest step '
                      f'{dt.max():.4f} = {dt.max() / dE:.1f} dt_E; steps above dt_E: {above.sum()} of {len(dt)}; '
                      f'LSQ above {lsq_order(dt[above], e[above]) if above.sum() > 1 else math.nan:.3f}, '
                      f'below {lsq_order(dt[~above], e[~above]) if (~above).sum() > 1 else math.nan:.3f}')
                for d in joint:
                    ea = [l['all'] for l in a['levels'] if round(l['dt'], 12) == d][0]
                    eb = [l['all'] for l in b['levels'] if round(l['dt'], 12) == d][0]
                    print(f'      overlap at dt={d:.4e}: n4 sweep (ref {a["nref"]} steps) {ea:.3e}, '
                          f'n32 sweep (ref {b["nref"]} steps) {eb:.3e}')
                print(f'      vs exact at T: n4 {a["levels"][0]["x_all"]:.3e} .. reference {b["ref"]["all"]:.3e}; '
                      f'max div {max(l["x_div"] for l in a["levels"] + b["levels"]):.1e}')
    handles = []
    for N in (32, 64, 128):
        col = GRID_COLOR[N]
        dt, e, *_ = stokes_sweep(N)
        draw(ax, dt, e, col, '-', RANK_MARKER[16], zorder=2 + N / 1000)
        handles.append(Line2D([], [], color=col, marker=RANK_MARKER[16], label=f'$N={N}$'))
        dE = dt_explicit(N)
        ax.axvline(dE, color=col, ls=(0, (3, 2)), lw=0.8, zorder=1.2)
        ax.annotate(f'$N={N}$', (dE, 1.0), xycoords=('data', 'axes fraction'), xytext=(2, -3),
                    textcoords='offset points', ha='left', va='top', color=col, fontsize=7.5)
    dt, e, *_ = stokes_sweep(64)
    d = np.array([dt.min(), 3e-2, dt.max()])
    guide(ax, d, 0.2 * e[-1] * (d / dt[-1]) ** 2, (0, (1, 1.5)), r'$\Delta t^2$', 1, (3, -1), 'left', 'top')
    handles.append(Line2D([], [], color=GRAY, ls=(0, (3, 2)), lw=0.8, label='explicit RK2 limit'))
    ax.set_xlim(7e-4, 0.2)
    ax.set_xlabel(r'$\Delta t$')
    ax.set_ylabel(r'relative $L^2$ error')
    ax.set_title('(c) Stokes, beyond the explicit limit')
    ax.legend(handles=handles, loc='lower right', fontsize=7, handlelength=1.8)


# ------------------------------------------------------------------ panel (d)
def lemma2_numbers(r):
    p = os.path.join(S5, 'R2', f'hosvd64_r{r}', 'data', f'akwp_diag_Re1000_N64_r{r}.csv')
    D = read_diag(p)
    terms = {
        '||D Y*||': D['divl2_pred'], '||D Y1||': D['divl2_c1'], '||D Y2||': D['divl2_c2'],
        'delta^2 ||D Y*||': D['delta'] ** 2 * D['divl2_pred'],
        'delta ||D|| e1': D['delta'] * D['Dnorm'] * D['e1'],
        '||D|| e2': D['Dnorm'] * D['e2']}
    bound = terms['delta^2 ||D Y*||'] + terms['delta ||D|| e1'] + terms['||D|| e2']
    print(f'  r={r}: {len(D["t"])} steps, t up to {D["t"][-1]:.2f}, delta {D["delta"][0]:.4e}, '
          f'||D|| bound {D["Dnorm"][0]:.4e} ({os.path.relpath(p, S5)})')
    for k, v in terms.items():
        w = v[1:]
        print(f'    {k:17s} step 1 {v[0]:.2e} | steps >= 2: median {np.median(w):.2e}, '
              f'range {w.min():.2e} .. {w.max():.2e}')
    ratio = terms['||D Y2||'] / bound
    share = terms['||D|| e2'] / bound
    print(f'    ||D Y2|| / bound: max {ratio.max():.3f} (step {int(D["step"][np.argmax(ratio)])}), '
          f'median {np.median(ratio):.3f}, min {ratio.min():.3f}; '
          f'||D|| e2 / bound: min {share.min():.3f}, median {np.median(share):.3f}; '
          f'||D Y1||/||D Y*|| median {np.median(terms["||D Y1||"][1:] / terms["||D Y*||"][1:]):.3f}; '
          f'||D Y2||/||D Y1|| median {np.median(terms["||D Y2||"][1:] / terms["||D Y1||"][1:]):.3f}')
    return D, terms


def panel_lemma2(ax):
    print('\n(d) Lemma 2, Re = 1000, N = 64 (R2/hosvd64_r*/data/akwp_diag_*.csv)')
    lemma2_numbers(16)
    D, terms = lemma2_numbers(24)
    t = D['t']
    # measured divergences: thin lines; bound terms of Lemma 2: wide light bands
    curves = [('||D Y*||', paper_style.SKY, False, r'$\|\mathrm{\mathsf{D}}\mathbf{Y}^*\|$'),
              ('||D Y1||', paper_style.PURPLE, False, r'$\|\mathrm{\mathsf{D}}\mathbf{Y}^{(1)}\|$'),
              ('||D Y2||', RANK_COLOR[24], False, r'$\|\mathrm{\mathsf{D}}\mathbf{Y}^{(2)}\|$'),
              ('delta^2 ||D Y*||', paper_style.SKY, True, r'$\delta^2\|\mathrm{\mathsf{D}}\mathbf{Y}^*\|$'),
              ('delta ||D|| e1', paper_style.PURPLE, True, r'$\delta\|\mathrm{\mathsf{D}}\|e_1$'),
              ('||D|| e2', RANK_COLOR[24], True, r'$\|\mathrm{\mathsf{D}}\|e_2$')]
    for key, col, band, lab in curves:
        kw = dict(lw=3.0, alpha=0.35, solid_capstyle='butt', zorder=1.8) if band else \
            dict(lw=0.6 if key == '||D Y2||' else 0.5, zorder=2.5 if key == '||D Y2||' else 2.2)
        ax.semilogy(t, terms[key], color=col, label=lab, **kw)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(1e-9, 1.0)
    ax.set_xlabel('$t$')
    ax.set_ylabel(r'divergence (volume-weighted $L^2$)')
    ax.set_title(r'(d) divergence through the corrections, $r=24$')
    ax.legend(loc='upper right', ncol=2, columnspacing=0.8, handlelength=1.8, fontsize=7)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 100)


def print_mms_time():
    """Numbers only: temporal study of the manufactured solution, N = 32."""
    for run, name in (('mms_time_N32', 'Navier-Stokes'), ('mms_stokes_time_N32', 'Stokes')):
        data = parse_time(run_log('R5', run))
        print(f'\nmanufactured solution in time, {name}, N=32 (R5/{run}/{run}.log)')
        for lab, d in data.items():
            L = d['levels']
            dt = [l['dt'] for l in L]
            print(f'  {lab:9s} vs same solver at T/{d["nref"]}: velocity ' + ' '.join(f'{l["all"]:.3e}' for l in L)
                  + f'  orders {fmt(local_orders(dt, [l["all"] for l in L]))}'
                  + f'; p(T) orders {fmt(local_orders(dt, [l["p"] for l in L]))}')
            print(f'  {"":9s} vs exact: velocity ' + ' '.join(f'{l["x_all"]:.3e}' for l in L)
                  + f' (reference {d["ref"]["all"]:.3e}); p(T-dt/2) ' + ' '.join(f'{l["x_ph"]:.3e}' for l in L)
                  + f' (reference {d["ref"]["ph"]:.3e}); div max ' + ' '.join(f'{l["x_div"]:.1e}' for l in L))


def main():
    print(f'S5_DATA = {S5}')
    # printed at 0.8 of the text width (paper, 2026-12-13): drawn at that width and height
    fig, axes = plt.subplots(2, 2, figsize=paper_style.size(0.8 * 5.0, width=0.8 * paper_style.TEXT_WIDTH),
                             layout='constrained')
    panel_space(axes[0, 0])
    panel_time(axes[0, 1])
    panel_stiff(axes[1, 0])
    panel_lemma2(axes[1, 1])
    print_mms_time()
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, 'verification.pdf')
    fig.savefig(out)
    fig.savefig(out[:-4] + '.png', dpi=200)
    print(f'\nwrote {out} (+ .png)')


if __name__ == '__main__':
    main()
