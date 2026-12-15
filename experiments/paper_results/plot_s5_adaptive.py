#!/usr/bin/env python3
"""Section 5.6: rank adaptivity (Figure 10) and the oscillating lid, from group R7
of run_s5_campaign.sh.

    python3 plot_s5_adaptive.py

Inputs (S5_DATA/R7, default experiments/cavity3d/data/s5_2026-12-13/R7):
  adapt_Re<Re>_tol<tau>_s<seed>/ranks.tsv   rank-adaptive DLRA at N=64, r_max=48,
        every ten steps: the Tucker ranks (x, y, z) of u, v, w;
  adapt_*/data/fom_cache_*.bin              the FOM of the same run at its final
        time (T=10, 15, 30 at Re=100, 400, 1000), truncated here with the energy
        criterion of the solver (fom_rank_convergence.energy_ranks);
  adapt_*/<run>.log                         final ranks and the error against the FOM;
  osc_N64_Re100_Tp1/data/osc_*.tsv          oscillating lid, ranks 8-24 and the FOM.

Outputs: paper/figures/higher_re_ranks.pdf (+ .png), s5_numbers/adaptive.md.
"""
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fom_rank_convergence import energy_ranks, read_cache  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
R7 = os.path.join(os.environ.get('S5_DATA', os.path.join(REPO, 'experiments', 'cavity3d', 'data',
                                                          's5_2026-12-13')), 'R7')
OUT = os.path.join(os.environ.get('S5_FIGDIR', os.path.join(REPO, 'paper', 'figures')), 'higher_re_ranks.pdf')
NUM = os.path.join(os.environ.get('S5_NUMBERS', os.path.join(HERE, 's5_numbers')), 'adaptive.md')
WINDOW = {100: (8, 10), 400: (12, 15), 1000: (24, 30)}   # final windows of the old table


def tsv(run):
    A = np.genfromtxt(os.path.join(R7, run, 'ranks.tsv'), names=True, delimiter='\t')
    return A


def log_final(run):
    s = open(os.path.join(R7, run, run + '.log')).read()
    ranks = re.search(r'final rank r_u=\((\d+),(\d+),(\d+)\) r_v=\((\d+),(\d+),(\d+)\) r_w=\((\d+),(\d+),(\d+)\)', s)
    err = re.search(r'untruncated reference\)\s+=\s+([0-9.e+-]+)', s)
    return [int(x) for x in ranks.groups()], float(err.group(1))


def main():
    L = ['# Section 5.6 numbers (plot_s5_adaptive.py)', '']
    fom = {}
    for Re in (100, 400, 1000):
        run = f'adapt_Re{Re}_tol1e-4_s42'
        h, f = read_cache(glob.glob(os.path.join(R7, run, 'data', 'fom_cache_*.bin'))[0])
        fom[Re] = [energy_ranks(X, 1e-4) for X in f]
        L.append(f"FOM Re={Re} at T={h['time']:.0f}, tau=1e-4: u {tuple(fom[Re][0])} v {tuple(fom[Re][1])} "
                 f"w {tuple(fom[Re][2])}, v1/u1 {fom[Re][1][0] / fom[Re][0][0]:.2f}")
    L.append('')
    for run in sorted(os.listdir(R7)):
        if not run.startswith('adapt_'):
            continue
        Re = int(re.search(r'Re(\d+)', run).group(1))
        A = tsv(run)
        r, err = log_final(run)
        t = A['time']
        sp = t <= 0.625
        lo, hi = WINDOW[Re]
        fw = (t >= lo) & (t <= hi)
        def means(m):
            return ' '.join(c + '(' + ','.join(f"{np.mean(A[f'{c}_r{k}'][m]):.0f}" for k in range(3)) + ')'
                            for c in 'uvw')
        ratio_sp = np.max(A['v_r0'][sp] / A['u_r0'][sp])
        L.append(f"{run}: final u {tuple(r[0:3])} v {tuple(r[3:6])} w {tuple(r[6:9])}, error {err:.2e}; "
                 f"spin-up (t<=0.625) mean {means(sp)}, max v1/u1 {ratio_sp:.2f}, "
                 f"mean v1/u1 {np.mean(A['v_r0'][sp]) / np.mean(A['u_r0'][sp]):.2f}; "
                 f"final window [{lo},{hi}] mean {means(fw)}, "
                 f"v1/u1 {np.mean(A['v_r0'][fw]) / np.mean(A['u_r0'][fw]):.2f}; max mode-1 ranks "
                 + ' '.join(f"{c} {int(np.max(A[f'{c}_r0']))}" for c in 'uvw'))

    # oscillating lid: period means of |d| over the period's peak FOM velocity norm
    p = glob.glob(os.path.join(R7, 'osc_N64_Re100_Tp1', 'data', 'osc_*.tsv'))[0]
    A = np.loadtxt(p, comments='#')
    t = A[:, 0]
    L += ['', 'Oscillating lid N=64 Re=100 Tp=1: period mean of |d| / period peak |u_FOM|, periods 1-5', '']
    for i, r in enumerate((8, 12, 16, 24)):
        b = 4 + 8 * i
        d, uf = A[:, b + 6], A[:, b + 7]
        e = [np.mean(d[(t > k) & (t <= k + 1)]) / np.max(uf[(t > k) & (t <= k + 1)]) for k in range(5)]
        L.append(f"r={r}: " + ' '.join(f'{x:.2e}' for x in e))
    os.makedirs(os.path.dirname(NUM), exist_ok=True)
    open(NUM, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import paper_style as ps
    ps.apply()
    styles = {100: dict(color=ps.RE_COLOR[100], ls='-'), 400: dict(color=ps.RE_COLOR[400], ls='--'),
              1000: dict(color=ps.RE_COLOR[1000], ls='-.')}
    rmax = 48
    fig, axes = plt.subplots(1, 3, figsize=ps.size(2.7), sharey=True, layout="constrained")
    for ax, (c, title) in zip(axes, (('u', '(a) $u$ (lid-tangent)'), ('v', '(b) $v$ (spanwise)'),
                                    ('w', '(c) $w$ (lid-normal)'))):
        tmin, tend = np.inf, 0.0
        for Re in (100, 400, 1000):
            A = tsv(f'adapt_Re{Re}_tol1e-4_s42')
            tmin = min(tmin, np.min(A['time'][A['time'] > 0]))
            tend = max(tend, A['time'][-1])
            ax.plot(A['time'], A[f'{c}_r0'], label=f'Re$\\,={Re}$', lw=0.9, **styles[Re])
        ax.set_xscale('log')
        for Re in (100, 400, 1000):
            ax.plot(1.6 * tend, fom[Re]['uvw'.index(c)][0], marker='<', ms=4.5, ls='none',
                    color=styles[Re]['color'])
        ax.set_xlim(0.8 * tmin, 2.2 * tend)
        ax.axhline(rmax, color=ps.GRAY, ls=':', lw=0.8)
        ax.set_ylim(0, rmax + 4)
        ax.set_xlabel('time $t$')
        ax.set_title(title)
    axes[0].set_ylabel('Tucker rank (mode 1)')
    axes[-1].text(axes[-1].get_xlim()[1] * 0.98, rmax - 1, f'$r_{{\\max}}={rmax}$', ha='right', va='top',
                  fontsize=7, color=ps.GRAY)
    axes[0].plot([], [], marker='<', ms=4.5, color=ps.GRAY, ls='none', label='FOM, same $\\tau$')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=len(l), frameon=False)
    fig.savefig(OUT)
    fig.savefig(OUT.replace('.pdf', '.png'), dpi=200)


if __name__ == '__main__':
    main()
