#!/usr/bin/env python3
"""Section 5.5: Table 2 (accuracy and cost at Re=1000) and Figure 9 (whole-field
work-precision), from the cache of plot_s5_re1000.py (errors) and the timing
phase read by plot_s5_scaling.py (costs).

    python3 plot_s5_workprecision.py

Errors: whole velocity and v against the N=256 reference (the time mean of the
N=256 FOM over t = 10-17; coarser grids: 4-point Lagrange transfer), of the TIME
MEAN of each run over its window (plot_s5_re1000.TABLE), with the rms fluctuation
about it and the range of the single states (protocol of 13 December 2026); the
FOM (its window mean) against A&K at the centreline stations.  Costs:
seconds per unit simulated time, ms/step x N/0.3 / 1000 (dt = 0.3/N), from the
median of five 24-step akwp repetitions per arm on one idle core.

Panel (a) (added 2026-12-07) is the cost per unit simulated time against N:
the FOM measured at N = 64-256 and estimated beyond (N^4 log N from its measured
N=256 cost, as analyze_s5_fine.py); the DLRA at ranks 16 and 24 from the same
24-step repetitions, and rank 24 at N = 512 and 1024 from group R8 (time phase
of run_s5_fine.sh, median ms/step divided by the step dt of each timing log), at
|h nu lambda| = 0.92 and at the convective step dt = 0.3 h.

Outputs: paper/figures/work_precision_field_re1000.pdf (+ .png),
s5_numbers/workprecision.md (Table 2 as LaTeX, cost ratios, peak memory of the
timing runs) and s5_numbers/workprecision_costs.json (every plotted cost).
Without the run data the figure is redrawn from workprecision_costs.json, and
workprecision.md is left as it is.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_s5_re1000 as R  # noqa: E402
import plot_s5_scaling as S  # noqa: E402

GRIDS = (64, 96, 128, 192, 256)
OUT = os.path.join(str(R.FIGDIR), 'work_precision_field_re1000.pdf')
NUM = os.path.join(str(R.OUT), 'workprecision.md')
COSTS = os.path.join(str(R.OUT), 'workprecision_costs.json')
FINE_GRIDS = (512, 1024)


def cost(name, N):
    a = S.arm(name)
    return None if a is None else a['ms'] * N / 0.3 / 1000.0


def beyond(fom256):
    """Cost per unit simulated time on the grids beyond the FOM: rank 24 of group
    R8 at |h nu lambda| = 0.92 ('r24p') and at the convective step ('r24c'), and
    the FOM estimate N^4 log N from its measured N=256 cost ('fom_est')."""
    import analyze_s5_fine as F
    out = {}
    for N in FINE_GRIDS:
        d = {'fom_est': fom256 * (N / 256) ** 4 * math.log(N) / math.log(256)}
        for st in ('c', 'p', 'h'):
            t = F.timed_ms(os.path.join(F.R8_TIME, f'time_n{N}_r24{F.STEP[st][0]}'))
            if t:
                d['r24' + st] = t[0] / t[4] / 1e3   # median ms/step / dt of the log
        out[N] = d
    return out


def main():
    cache = json.load(open(R.CACHE))
    data = {}
    for N in GRIDS:
        fom = cache['fom'][R.FOM_OF_GRID[N]]
        d = {'fom': {'ak': fom['ak'], 'all': fom['ref256'][3], 'v': fom['ref256'][1],
                     'cost': cost(f'ak_fom_N{N}', N)}}
        for key, solver, arm in (('r16', 'DLRA r=16', f'ak_dlra_N{N}_r16'),
                                 ('r24', 'DLRA r=24', f'ak_dlra_N{N}_r24'),
                                 ('orth', 'orthogonal DLRA r=24', f'ak_base_N{N}_r24')):
            a, v = R.table_entry(cache, solver, N, 3), R.table_entry(cache, solver, N, 1)
            if a is None:
                continue
            d[key] = {'all': a, 'v': v, 'cost': cost(arm, N)}
        data[N] = d

    # costs: from the timing logs when they are there, else from the cache
    live = data[256]['fom']['cost'] is not None
    if live:
        fine = beyond(data[256]['fom']['cost'])
        costs = {str(N): {k: data[N][k]['cost'] for k in ('fom', 'r16', 'r24', 'orth') if k in data[N]}
                 for N in GRIDS}
        costs.update({str(N): fine[N] for N in FINE_GRIDS})
        os.makedirs(os.path.dirname(COSTS), exist_ok=True)
        json.dump(costs, open(COSTS, 'w'), indent=1)
    else:
        costs = json.load(open(COSTS))
        print(f'no timing logs: costs from {COSTS}; {NUM} is not rewritten')
        for N in GRIDS:
            for k, c in costs[str(N)].items():
                if k in data[N]:
                    data[N][k]['cost'] = c

    def rng(x):
        """'time-mean error (rms fluctuation)' in percent"""
        return R.mr(x)

    def c(x):
        return '---' if x is None else (f'{x:.0f}' if x >= 100 else f'{x:.1f}' if x >= 10 else f'{x:.2f}')
    L = [r'\begin{tabular}{r rrrrr rrr rrr}', r'\toprule',
         r' & \multicolumn{5}{c}{FOM} & \multicolumn{3}{c}{DLRA $r=16$} & \multicolumn{3}{c}{DLRA $r=24$} \\',
         r'\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}',
         r'$N$ & $u(z)$ & $w(x)$ & all & $v$ & cost & all & $v$ & cost & all & $v$ & cost \\', r'\midrule']
    for N in GRIDS:
        d = data[N]
        star = r'$^\ast$' if N == 256 else ''
        fa, fv = ('---', '---') if N == 256 else (f"{100 * d['fom']['all']:.2f}", f"{100 * d['fom']['v']:.2f}")
        row = [str(N), f"{100 * d['fom']['ak'][0]:.2f}", f"{100 * d['fom']['ak'][1]:.2f}", fa, fv,
               c(d['fom']['cost'])]
        for k in ('r16', 'r24'):
            row += [rng(d[k]['all']) + star, rng(d[k]['v']) + star, c(d[k]['cost'])]
        L.append(' & '.join(row) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    rep = ['# Table 2 and Figure 9 (plot_s5_workprecision.py)', '', '```latex'] + L + ['```', '']
    for N in GRIDS:
        d = data[N]
        f = d['fom']['cost']
        for k in ('r16', 'r24', 'orth'):
            if k in d and d[k]['cost'] and f:
                rep.append(f"N={N} {k}: cost {d[k]['cost']:.1f} s per unit time, FOM {f:.1f}, "
                           f"ratio DLRA/FOM {d[k]['cost'] / f:.2f}")
    rep += ['', 'Figure 9(a) beyond the FOM (group R8, rank 24; FOM: estimate):']
    for N in FINE_GRIDS:
        c = costs[str(N)]
        rep.append(f"N={N}: FOM estimate {c['fom_est']:.3g} s per unit time; rank 24 "
                   f"{c.get('r24p', float('nan')):.0f} s at |h nu lambda|=0.92, "
                   f"{c.get('r24h', float('nan')):.0f} s at |h nu lambda|=1.84 (N=1024: dt = 0.15 h), "
                   f"{c.get('r24c', float('nan')):.0f} s at dt=0.3h; FOM estimate / rank 24 at 0.92: "
                   f"{c['fom_est'] / c['r24p'] if c.get('r24p') else float('nan'):.0f}")
    rep += ['', 'Growth of the cost per unit time between successive grids (local exponent):']
    for k, lab in (('fom', 'FOM'), ('r16', 'DLRA r=16'), ('r24', 'DLRA r=24')):
        P = [(N, data[N][k]['cost']) for N in GRIDS if k in data[N] and data[N][k]['cost']]
        rep.append(f'{lab}: ' + ', '.join(f'{a}->{b}: x{cb / ca:.2f} (N^{math.log(cb / ca) / math.log(b / a):.2f})'
                                          for (a, ca), (b, cb) in zip(P, P[1:])))
    if live:
        rep += ['', 'Peak resident memory of the 24-step timing runs (time -v, the largest over the',
                'repetitions; it includes reading the dense start field, held in memory by akwp):']
        for N in GRIDS:
            mem = []
            for name in (f'ak_fom_N{N}', f'ak_dlra_N{N}_r16', f'ak_dlra_N{N}_r24', f'ak_base_N{N}_r24'):
                a = S.arm(name)
                if a and a.get('rss'):
                    mem.append(f"{name} {a['rss']:.0f} MiB")
            rep.append(f'N={N}: ' + ', '.join(mem))
        os.makedirs(os.path.dirname(NUM), exist_ok=True)
        open(NUM, 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import paper_style as ps
    ps.apply()
    fig, axs = plt.subplots(1, 3, figsize=ps.size(2.45), gridspec_kw=dict(wspace=0.36))
    cost_panel(axs[0], data, costs, ps)
    for ax, comp, title in ((axs[1], 'all', '(b) whole velocity'), (axs[2], 'v', '(c) spanwise component $v$')):
        pts = [(data[N]['fom']['cost'], 100 * data[N]['fom'][comp], N) for N in GRIDS[:-1]
               if data[N]['fom']['cost']]
        if pts:
            ax.loglog([p[0] for p in pts], [p[1] for p in pts], '-', color=ps.FOM, marker='s', ms=3,
                      label='FOM')
            for x, y, N in pts:
                ax.annotate(f'{N}', (x, y), textcoords='offset points', xytext=(4, 3), fontsize=7)
        for k, col, mk, ls, mfc, lab in (('r16', ps.RANK_COLOR[16], 'o', '-', None, 'DLRA $r=16$'),
                                          ('r24', ps.RANK_COLOR[24], 'D', '-', None, 'DLRA $r=24$'),
                                          ('orth', ps.RANK_COLOR[24], 'D', '--', 'white',
                                           'orthogonal DLRA $r=24$')):
            # marker at the error of the time mean, bar over the single states
            P = [(data[N][k]['cost'], 100 * data[N][k][comp]['mean'], 100 * data[N][k][comp]['lo'],
                  100 * data[N][k][comp]['hi'], N)
                 for N in GRIDS[:-1] if k in data[N] and data[N][k]['cost']]
            if not P:
                continue
            x = [p[0] for p in P]
            mid = [p[1] for p in P]
            ax.errorbar(x, mid, yerr=[[max(m - p[2], 0) for m, p in zip(mid, P)],
                                      [max(p[3] - m, 0) for m, p in zip(mid, P)]],
                        color=col, marker=mk, ls=ls, mfc=mfc or col, ms=3, capsize=1.5, label=lab)
        ax.set_xlabel('cost per unit time (s)')
        ax.set_ylabel(r'error against the $N=256$ FOM (%)')
        ax.set_xlim(3, 3500)        # room right of the N=192 label of the FOM (2026-12-15)
        ax.set_yticks([0.5, 1, 2, 5], ['0.5', '1', '2', '5'])
        ax.minorticks_off()
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.3)   # room above the N=64 label (2026-12-11)
        ax.set_title(title)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    fig.savefig(OUT)
    fig.savefig(OUT.replace('.pdf', '.png'), dpi=200)


def cost_panel(ax, data, costs, ps):
    """(a) cost per unit simulated time against N at Re = 1000."""
    fom = [(N, data[N]['fom']['cost']) for N in GRIDS if data[N]['fom']['cost']]
    est = [fom[-1]] + [(N, costs[str(N)]['fom_est']) for N in FINE_GRIDS]
    ax.loglog(*zip(*fom), '-', color=ps.FOM, marker='s', ms=3, label='FOM')
    ax.loglog(*zip(*est), ':', color=ps.FOM, marker='s', ms=3, mfc='white', markevery=[1, 2],
              label=r'FOM, estimate $\propto N^4\log N$')
    r16 = [(N, data[N]['r16']['cost']) for N in GRIDS if 'r16' in data[N] and data[N]['r16']['cost']]
    ax.loglog(*zip(*r16), '-', color=ps.RANK_COLOR[16], marker='o', ms=3, label='DLRA $r=16$')
    r24 = [(N, data[N]['r24']['cost']) for N in GRIDS if 'r24' in data[N] and data[N]['r24']['cost']]
    r24p = r24 + [(N, costs[str(N)]['r24p']) for N in FINE_GRIDS if 'r24p' in costs[str(N)]]
    ax.loglog(*zip(*r24p), '-', color=ps.RANK_COLOR[24], marker='D', ms=3, label='DLRA $r=24$')
    r24c = [r24[-1]] + [(N, costs[str(N)]['r24c']) for N in FINE_GRIDS if 'r24c' in costs[str(N)]]
    ax.loglog(*zip(*r24c), ':', color=ps.RANK_COLOR[24], marker='D', ms=3, mfc='white', markevery=[1, 2],
              label=r'DLRA $r=24$, $\Delta t=0.3\,\Delta x$')
    orth = [(N, data[N]['orth']['cost']) for N in GRIDS if 'orth' in data[N] and data[N]['orth']['cost']]
    ax.loglog(*zip(*orth), '--', color=ps.RANK_COLOR[24], marker='D', ms=3, mfc='white',
              label='orthogonal DLRA $r=24$')
    # guides through the N=256 points: N^2 (convective step) and N^3 (|h nu lambda| fixed)
    g = [256, 1024]
    c0 = data[256]['r24']['cost']
    for p, ls, txt in ((2, (0, (4, 2)), '$N^2$'), (3, '-', '$N^3$')):
        y = [c0 * 2.2 * (n / 256) ** p for n in g]
        ax.loglog(g, y, ls=ls, color=ps.GRAY, lw=0.6)
        ax.annotate(txt, (g[1], y[1]), textcoords='offset points', xytext=(-14, -1), fontsize=7, color=ps.GRAY,
                    ha='right', va='bottom')
    ax.axhline(86400, color=ps.GRAY, lw=0.5, ls='-.')
    ax.annotate('1 day', (64, 86400), textcoords='offset points', xytext=(1, 2), fontsize=7, color=ps.GRAY)
    ax.axvline(362, color=ps.GRAY, lw=0.6)
    ax.set_xticks([64, 128, 256, 512, 1024], ['64', '128', '256', '512', '1024'])
    ax.minorticks_off()
    ax.set_xlim(54, 1250)
    ax.set_xlabel('$N$')
    ax.set_ylabel('cost per unit time (s)')
    ax.set_title('(a) cost against the grid')


if __name__ == '__main__':
    main()
