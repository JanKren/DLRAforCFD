#!/usr/bin/env python3
"""Section 5.3, the price of interpolation: Figure 3, Table 1, Figure 5 and the
numbers of the Filippov checks, from the Section 5 campaign (run_s5_campaign.sh).

    nice -n 19 taskset -c 8-15 python3 plot_s5_price.py [--recompute]

Inputs (S5_DATA, default experiments/cavity3d/data/s5_2026-12-13):
  R2/ranks_N32_Re100, R2/df_ranks_N32_Re100   Re=100, N=32, T=2 rank sweeps from
        rest, interpolatory and orthogonal DLRA (the tables printed in the logs);
  R2/profiles_N32_Re100_r8                     Re=100, N=32, r=8, T=10 centreline
        profiles (data/dlra_Re100_N32_r8.csv: FOM and DLRA);
  R2/hosvd{64,96}_r{8,12,16,24,32}             Re=1000 interpolatory DLRA from the
        rank-r ST-HOSVD truncation of the steady FOM (Jan's seq{64,96} start
        field), T=23: a Tucker snapshot every 0.25 (snapshot k at t=0.25(k+1)),
        the dense field at whole times;
  R2/df{64,96}_r{...}                          the same with the orthogonal DLRA
        (DLRA_DENSE_ORTHO=3), T=15;
  refs/fomsync{64,96}                          the matched FOM from the same start
        at T=15: the reference at t=15 (truncated FOM, orthogonal DLRA) and before;
  refs/fomext{64,96}                           the same FOM through t=15-23, its field
        at whole times (13 December 2026): the reference of the interpolatory DLRA
        at the time of each state, and of its time mean over t=15-22;
  R3/exact64_r16, R3/hyst64_r16, R3/freeze64_r16   the Filippov checks, started
        from the r=16 state at t=15 (deterministic roundings, hysteresis 2 in
        the selections, frozen selections);
  R2/fom100_N32_T2 (or S5_RE100_FOM): the Re=100 FOM at T=2 (akwp fomfft), the truncation curve
        of Figure 3(a).

Metric: relative L2 error per velocity component on its own face array (the
solver's "field u v w" comparison), and of the whole velocity (all three
arrays together).  Protocol of the Section 5 review (13 December 2026): the
interpolatory DLRA is reported by the error of its TIME MEAN over t = 15-22
(29 Tucker states) against the FOM's mean over the same times, with the rms
fluctuation about the mean and the range of the single states (the bars of
Figure 9(a)); the orthogonal DLRA and the truncated FOM, which do not
fluctuate, at t = 15.

Outputs: paper/figures/price_of_interpolation.pdf (one figure since
2026-12-11: (a) the Re=1000 rank convergence, (b) the change per unit time,
(c) the amplification; the Re=100 panels and rank_convergence.pdf are no
longer drawn),
s5_numbers/price.json (cache of every computed error) and s5_numbers/price.md
(Table 1 as LaTeX, every number quoted in the text).
"""
import csv
import json
import math
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
S5 = os.environ.get('S5_DATA', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 's5_2026-12-13'))
FIG = os.environ.get('S5_FIGDIR', os.path.join(REPO, 'paper', 'figures'))
NUM = os.environ.get('S5_NUMBERS', os.path.join(HERE, 's5_numbers'))
ARCH = os.environ.get('S5_FOM_ARCHIVE', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 'ref_re1000_2026-12-02',
                                                     'dlra_re1000_fields_2026-12-02'))
CACHE = os.path.join(NUM, 'price.json')
RANKS = (8, 12, 16, 24, 32)
H = {64: 0.3 / 64, 96: 0.3 / 96}
T0 = 15.0                     # the window t = 15-22 of the time mean
sys.path.insert(0, HERE)
import s5_states as SS  # noqa: E402


# ---------------------------------------------------------------- reading
def read_bin(path):
    """MAC interior arrays u (N-1,N,N), v (N,N-1,N), w (N,N,N-1), C order."""
    with open(path, 'rb') as f:
        n, re_, _, _ = struct.unpack('<4i', f.read(16))
        shapes = ((n - 1, n, n), (n, n - 1, n), (n, n, n - 1))
        out = []
        for s in shapes:
            (cnt,) = struct.unpack('<Q', f.read(8))
            assert cnt == s[0] * s[1] * s[2], (path, cnt, s)
            out.append(np.frombuffer(f.read(8 * cnt), dtype='<f8').reshape(s))
    return out


def errs(field, ref):
    d = [float(np.sum((a - b) ** 2)) for a, b in zip(field, ref)]
    n = [float(np.sum(b ** 2)) for b in ref]
    return {'u': math.sqrt(d[0] / n[0]), 'v': math.sqrt(d[1] / n[1]),
            'w': math.sqrt(d[2] / n[2]), 'all': math.sqrt(sum(d) / sum(n))}


def change(a, b):
    """relative change of the whole velocity from state b to state a"""
    return math.sqrt(sum(float(np.sum((x - y) ** 2)) for x, y in zip(a, b))
                     / sum(float(np.sum(y ** 2)) for y in b))


def sthosvd(X, r):
    """rank-(r,r,r) ST-HOSVD in mode order x, y, z (the solver's truncation)"""
    core, Us = X, []
    for m in range(3):
        k = min(r, X.shape[m])
        mat = np.moveaxis(core, m, 0).reshape(core.shape[m], -1)
        U = np.linalg.svd(mat, full_matrices=False)[0][:, :k]
        core = np.moveaxis(np.tensordot(U.T, np.moveaxis(core, m, 0), axes=1), 0, m)
        Us.append(U)
    for m in range(3):
        core = np.moveaxis(np.tensordot(Us[m], np.moveaxis(core, m, 0), axes=1), 0, m)
    return core


def snaps(run):
    """{t: path} of a run's snapshots and its final field"""
    d = os.path.join(S5, run, 'data')
    out = {}
    log = open(os.path.join(S5, run, os.path.basename(run) + '.log')).read()
    for k, t in re.findall(r'snapshot (\d+) at t=([0-9.]+)', log):
        p = [f for f in os.listdir(d) if f.endswith(f'_snap{k}.bin')]
        if p:
            out[round(float(t))] = os.path.join(d, p[0])
    return out


def diag(run):
    p = [f for f in os.listdir(os.path.join(S5, run, 'data')) if f.startswith('akwp_diag')]
    if not p:
        return []
    rows = list(csv.DictReader(open(os.path.join(S5, run, 'data', p[0]))))

    def f(x):
        try:
            return float(x)
        except ValueError:
            return math.nan
    return [{k: f(v) for k, v in r.items()} for r in rows]


def ranks_table(run):
    out = {}
    for line in open(os.path.join(S5, run, os.path.basename(run) + '.log')):
        m = re.match(r'\s+(\d+)\s+([0-9.e+-]+)\s+([0-9.e+-]+)\s+([0-9.e+-]+)\s+([0-9.]+)\s+([0-9.e+-]+)\s+([0-9.]+)', line)
        if m:
            r = int(m.group(1))
            out[r] = dict(u=float(m.group(2)), v=float(m.group(3)), w=float(m.group(4)),
                          ke=float(m.group(5)), divmax=float(m.group(6)), time=float(m.group(7)))
    return out


# ---------------------------------------------------------------- compute
def compute():
    res = {'re100': {'dlra': ranks_table('R2/ranks_N32_Re100'),
                     'orth': ranks_table('R2/df_ranks_N32_Re100')}}
    p = os.environ.get('S5_RE100_FOM', os.path.join(S5, 'R2/fom100_N32_T2/data/akwp_fom_Re100_N32.bin'))
    if p and os.path.exists(p):
        ref = read_bin(p)
        res['re100']['trunc'] = {r: errs([sthosvd(X, r) for X in ref], ref)
                                 for r in (2, 4, 6, 8, 12, 16, 24)}
    import plot_s5_re1000 as RE   # the FOM windows (refs/fomext<N>), shared with Table 3
    foms = RE.Foms()

    def fom_at(N, t, ref):
        """the FOM at time t: refs/fomext<N> inside t = 15-23, else the T=15 field"""
        lo, hi = foms.get(f'ext{N}').states[0][0], foms.get(f'ext{N}').states[-1][0]
        return foms.get(f'ext{N}').at(t) if lo - SS.TOL <= t <= hi + SS.TOL else ref

    def window(run, N):
        """time mean over t = 15-22 against the FOM's mean over the same times"""
        st = SS.tk_states(os.path.join(S5, run, 'data'), T0, T0 + SS.WINDOW)
        if len(st) != 29:
            print(f'WARNING {run}: {len(st)} states in t = 15-22', flush=True)
        wx, wf, per = SS.WindowStats(), SS.WindowStats(), []
        for t, p in st:
            X = SS.read_dense_tk(p)[1]
            Fm = foms.at(f'ext{N}', t)
            per.append(errs(X, Fm))
            wx.add(X)
            wf.add(Fm)
        out = {'mean': errs(wx.mean(), wf.mean()), 'n': len(st), 't': [st[0][0], st[-1][0]],
               'rms': dict(zip(('u', 'v', 'w', 'all'), wx.rms())),
               'lo': {k: min(e[k] for e in per) for k in per[0]},
               'hi': {k: max(e[k] for e in per) for k in per[0]}}
        return out

    for N in (64, 96):
        ref = read_bin(os.path.join(S5, f'refs/fomsync{N}/data/akwp_fom_Re1000_N{N}.bin'))
        start = None
        R = res[f'N{N}'] = {}
        for r in RANKS:
            e = R[r] = {'trunc': errs([sthosvd(X, r) for X in ref], ref)}
            for arm, run in (('dlra', f'R2/hosvd{N}_r{r}'), ('orth', f'R2/df{N}_r{r}')):
                S = snaps(run)
                series = {}
                prev = None
                for t in sorted(S):
                    F = read_bin(S[t])
                    series[t] = errs(F, fom_at(N, t, ref))
                    if prev is not None:
                        series[t]['dt_change'] = change(F, prev)
                    prev = F
                e[arm] = {'series': series, 'T15': series[15]}
                if arm == 'dlra':
                    e[arm]['window'] = window(run, N)
                D = diag(run)
                if D:
                    inc = [max(x[f'inc_{c}'] for c in range(3)) / H[N] for x in D]
                    e[arm]['resid'] = {'t': [x['t'] for x in D][::5], 'r': inc[::5]}
                    kap = [max(x[f'kappa{s}_{c}'] for s in (1, 2) for c in range(3)) for x in D]
                    kap = [k for k in kap if not math.isnan(k)]
                    if kap:
                        e[arm]['kappa_max'] = max(kap)
                        e[arm]['kappa_med'] = float(np.median(kap))
                    ratio = []
                    for x in D:
                        for c in range(3):
                            for s in (1, 2):
                                a, b = x[f'nproj{s}_{c}'], x[f'nperp{s}_{c}']
                                if not (math.isnan(a) or math.isnan(b)) and b > 0:
                                    ratio.append((x['t'], c, a / b, x[f'kappa{s}_{c}'],
                                                  b / x[f'gnorm{s}_{c}']))
                    if ratio:
                        e[arm]['ratio'] = ratio
            if start is None:
                st = os.path.join(S5, f'R2/hosvd{N}_r{r}', 'command.txt')
                m = re.search(r'DLRA_AKWP_START=(\S+)', open(st).read())
                rel = m.group(1).split('dlra_re1000_fields_2026-12-02/')[-1]   # path inside Jan's archive
                start = read_bin(os.path.join(ARCH, rel))
                res[f'N{N}']['fom_drift'] = errs(start, ref)
    # Filippov checks: absolute times t = 15 + (snapshot time)
    fil = res['filippov'] = {}
    ref = read_bin(os.path.join(S5, 'refs/fomsync64/data/akwp_fom_Re1000_N64.bin'))
    for name, run, t0 in (('default', 'R2/hosvd64_r16', 0), ('exact', 'R3/exact64_r16', 15),
                          ('hyst', 'R3/hyst64_r16', 15)):
        S = snaps(run)
        ser, prev = {}, None
        for t in sorted(S):
            F = read_bin(S[t])
            ser[t + t0] = errs(F, fom_at(64, t + t0, ref))
            if prev is not None:
                ser[t + t0]['dt_change'] = change(F, prev)
            prev = F
        D = diag(run)
        sw = [sum(x[f'swV{s}_{c}'] + x[f'swU{s}_{c}'] for s in (1, 2) for c in range(3))
              for x in D if 16 <= x['t'] + t0 <= 23]
        kap = [max(x[f'kappa{s}_{c}'] for s in (1, 2) for c in range(3)) for x in D if 16 <= x['t'] + t0 <= 23]
        inc = [max(x[f'inc_{c}'] for c in range(3)) / H[64] for x in D if 16 <= x['t'] + t0 <= 23]
        fil[name] = {'series': ser, 'switch_mean': float(np.mean(sw)) if sw else None,
                     'kappa_max': max(kap) if kap else None,
                     'resid_med': float(np.median(inc)) if inc else None}
    D = diag('R3/freeze64_r16')
    fil['freeze'] = {'steps': len(D), 't': [x['t'] for x in D],
                     'kappa': [max(x[f'kappa1_{c}'] for c in range(3)) for x in D],
                     'div': [x['divl2_c2'] for x in D]}
    return res


def load(recompute):
    if not recompute and os.path.exists(CACHE):
        res = json.load(open(CACHE))
        # json keys are strings
        return res
    res = compute()
    os.makedirs(NUM, exist_ok=True)
    json.dump(res, open(CACHE, 'w'), default=float)
    return json.load(open(CACHE))


# ---------------------------------------------------------------- outputs
def band(series, t0, t1, key='u'):
    v = [series[str(t)][key] for t in range(t0, t1 + 1) if str(t) in series]
    return min(v), max(v)


def pct(x):
    x *= 100
    if x >= 10:
        return f'{x:.0f}'
    if x >= 1:
        return f'{x:.1f}'
    s = f'{x:.2g}'
    return s if 'e' not in s else f'{x:.6f}'.rstrip('0')


def sci(x):
    """a_{k} for a x 10^k, the notation of Table 2"""
    e = math.floor(math.log10(x))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f'${m:.1f}_{{{e}}}$'


def table1(res):
    lines = [r'\begin{tabular}{r r r r r r r r r r}', r'\toprule',
             r' & & \multicolumn{3}{c}{orthogonal DLRA} & \multicolumn{3}{c}{interpolatory DLRA} & & \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
             r'$N$ & $r$ & $u$ & $v$ & $w$ & $u$ & $v$ & $w$ & ratio $u$ & $\max\kappa_{\mathcal{Y}}$ \\',
             r'\midrule']
    for N in (64, 96):
        for r in RANKS:
            e = res[f'N{N}'][str(r)]
            o, d = e['orth']['T15'], e['dlra']['window']['mean']   # orthogonal at t=15, interpolatory: time mean
            row = [str(N) if r == RANKS[0] else '', str(r)] + [sci(o[k]) for k in 'uvw'] + [sci(d[k]) for k in 'uvw']
            row += [f"{d['u'] / o['u']:.1f}", f"{e['dlra'].get('kappa_max', math.nan):.0f}"]
            lines.append(' & '.join(row) + r' \\')
        lines.append(r'\midrule' if N == 64 else r'\bottomrule')
    lines.append(r'\end{tabular}')
    return '\n'.join(lines)


def figures(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, HERE)
    import paper_style as ps
    ps.apply()
    DL, OR, TR = ps.ORANGE, ps.BLACK, ps.GRAY


    # ---------------- one figure (Section 5.6): (a) rank convergence at
    # Re=1000, N=64 and 96; (b) change per unit time and (c) amplification
    # at N=64.  The Re=100 panels of the former rank_convergence.pdf are
    # no longer drawn (2026-12-11).
    fig, axs = plt.subplots(1, 3, figsize=ps.size(2.3), gridspec_kw=dict(wspace=0.42))
    ax = axs[0]
    for N, m in ((64, 'o'), (96, 's')):
        R = res[f'N{N}']
        ax.semilogy(RANKS, [R[str(r)]['trunc']['u'] for r in RANKS], ':', color=TR, marker=m, ms=2.5)
        ax.semilogy(RANKS, [R[str(r)]['orth']['T15']['u'] for r in RANKS], '--', color=OR, marker=m,
                    mfc='white')
        W = [R[str(r)]['dlra']['window'] for r in RANKS]
        y = [w['mean']['u'] for w in W]
        lo = [max(yy - w['lo']['u'], 0) for yy, w in zip(y, W)]
        hi = [max(w['hi']['u'] - yy, 0) for yy, w in zip(y, W)]
        ax.errorbar(RANKS, y, yerr=[lo, hi], color=DL, marker=m, ls='-', capsize=1.5, lw=1)
    ax.plot([], [], ':', color=TR, marker='.', label='truncated FOM')
    ax.plot([], [], '--', color=OR, marker='o', mfc='white', label='orthogonal')
    ax.plot([], [], '-', color=DL, marker='o', label='interpolatory')
    ax.plot([], [], 'k', marker='o', ls='none', mfc='0.8', label='$N=64$')
    ax.plot([], [], 'k', marker='s', ls='none', mfc='0.8', label='$N=96$')
    ax.legend(loc='lower left', fontsize=7)
    ax.set_xticks(RANKS)
    ax.set_xlabel('rank $r$')
    ax.set_ylabel(r'relative error in $u$')
    ax.set_title(r'(a) rank convergence')

    R = res['N64']
    ax = axs[1]
    for r in (12, 16, 24, 32):
        c = ps.RANK_COLOR[r]
        for arm, ls, mfc in (('dlra', '-', c), ('orth', '--', 'white')):
            s = R[str(r)][arm]['series']
            ts = sorted(int(t) for t in s if 'dt_change' in s[t])
            ax.semilogy(ts, [s[str(t)]['dt_change'] for t in ts], ls, color=c, marker=ps.RANK_MARKER[r],
                        mfc=mfc, ms=2.6, lw=0.9)
        ax.plot([], [], color=c, marker=ps.RANK_MARKER[r], ls='none', label=f'$r={r}$')
    # the FOM's mean drift (the caption explains it); the label sits below the
    # line before t = 9, where no curve comes near it
    ax.axhline(R['fom_drift']['all'] / 15, color=ps.GRAY, lw=0.7, ls=':')
    ax.text(1.4, R['fom_drift']['all'] / 15 / 1.15, 'FOM', fontsize=7,
            color=ps.GRAY, ha='left', va='top')
    ax.plot([], [], '-', color='k', label='interpolatory')
    ax.plot([], [], '--', color='k', label='orthogonal')
    ax.set_xlabel('$t$')
    ax.set_ylabel(r'$\|\mathbf{u}(t)-\mathbf{u}(t-1)\|\,/\,\|\mathbf{u}(t-1)\|$')
    ax.set_title('(b) change per unit time')
    ax.set_xlim(1, 23.5)
    # two columns, so that the legend fits within the axes: rows (r=12, r=24),
    # (r=16, r=32), (interpolatory, orthogonal)
    h, lab = ax.get_legend_handles_labels()
    order = [0, 1, 4, 2, 3, 5]
    ax.legend([h[i] for i in order], [lab[i] for i in order], fontsize=7, ncol=2,
              loc='upper center', columnspacing=1.0, handlelength=1.6, handletextpad=0.4,
              borderaxespad=0.3)
    ax.set_ylim(2e-6, 1e2)

    ax = axs[2]
    # median over each unit of time (line), quartiles (dark band) and extremes
    # (light band) of the samples (every tenth step, all components and stages);
    # Benjamin's suggestion of 2026-12-13 in place of the cloud of points
    for r in (16, 24):
        c = ps.RANK_COLOR[r]
        q = R[str(r)]['dlra'].get('ratio', [])
        for col, ls in ((3, '--'), (2, '-')):          # the bound kappa, the observed ratio
            tb = np.floor([x[0] for x in q]).astype(int)
            vals = np.array([x[col] for x in q])
            ts = sorted(set(tb))
            qs = np.array([np.percentile(vals[tb == t], [0, 25, 50, 75, 100]) for t in ts])
            tm = np.array(ts) + 0.5
            ax.fill_between(tm, qs[:, 1], qs[:, 3], color=c, alpha=0.3, lw=0)
            ax.semilogy(tm, qs[:, 2], ls, color=c, lw=1.0)
        ax.plot([], [], '-', color=c, lw=1.0, label=f'$r={r}$')
    ax.text(0.5, 0.88, r'bound $\kappa_{\mathcal{Y}}$ of Lemma 1', transform=ax.transAxes, ha='center', fontsize=7)
    ax.text(0.5, 0.04, 'observed ratio\n' + r'$\|\mathcal{G}-\mathcal{P}^{\angle}_{\mathcal{Y}}[\mathcal{G}]\|\,/\,\|\mathcal{G}-\mathcal{P}_{\mathcal{Y}}[\mathcal{G}]\|$', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=7)
    ax.set_xlabel('$t$')
    ax.set_title(r'(c) amplification')
    ax.set_ylim(0.12, 4e3)
    ax.set_xlim(0, 23.5)
    ax.legend(fontsize=7, loc='center right')
    out = os.path.join(FIG, 'price_of_interpolation.pdf')
    fig.savefig(out)
    fig.savefig(out.replace('.pdf', '.png'), dpi=200)
    plt.close(fig)


def report(res):
    L = ['# Section 5.3 numbers (plot_s5_price.py)', '', '## Table 1', '', '```latex', table1(res), '```', '']
    R1 = res['re100']
    L += ['## Re=100, N=32, T=2 (u, v, w; DLRA / orthogonal / ratio u)', '']
    for r in sorted(R1['dlra'], key=int):
        d, o = R1['dlra'][r], R1['orth'][r]
        t = R1.get('trunc', {}).get(r)
        L.append(f"r={r}: DLRA u {d['u']:.2e} v {d['v']:.2e} w {d['w']:.2e} maxdiv {d['divmax']:.1e} {d['time']}s | "
                 f"orth u {o['u']:.2e} v {o['v']:.2e} w {o['w']:.2e} | ratio u {d['u'] / o['u']:.1f}"
                 + (f" | trunc u {t['u']:.2e}" if t else ''))
    for N in (64, 96):
        R = res[f'N{N}']
        L += ['', f'## Re=1000, N={N}, FOM drift start->T15: ' +
              ' '.join(f"{k} {v:.2e}" for k, v in R['fom_drift'].items()), '']
        for r in RANKS:
            e = R[str(r)]
            d, o, tr = e['dlra'], e['orth'], e['trunc']
            s = d['series']
            ts = sorted(int(t) for t in s)
            last = [t for t in ts if t >= 15]
            bu = band(s, 15, max(ts)) if max(ts) > 15 else band(s, 10, 15)
            bv = band(s, 15, max(ts), 'v') if max(ts) > 15 else band(s, 10, 15, 'v')
            ch = [s[str(t)]['dt_change'] for t in ts if t >= 10 and 'dt_change' in s[str(t)]]
            cho = [o['series'][str(t)]['dt_change'] for t in range(10, 16) if 'dt_change' in o['series'].get(str(t), {})]
            wd = d['window']
            L.append(f"r={r}: DLRA time mean t={wd['t'][0]:.2f}-{wd['t'][1]:.2f} ({wd['n']} states) vs FOM mean: "
                     + ' '.join(f"{k} {wd['mean'][k]:.2e}" for k in ('u', 'v', 'w', 'all'))
                     + ' | rms ' + ' '.join(f"{k} {wd['rms'][k]:.2e}" for k in ('u', 'v', 'w', 'all'))
                     + ' | states ' + ' '.join(f"{k} {wd['lo'][k]:.2e}-{wd['hi'][k]:.2e}" for k in ('u', 'v', 'w', 'all'))
                     + f" | ratio u (mean / orth T15) {wd['mean']['u'] / o['T15']['u']:.2f}")
            L.append(f"      trunc u {tr['u']:.2e} v {tr['v']:.2e} w {tr['w']:.2e} all {tr['all']:.2e} | "
                     f"orth T15 u {o['T15']['u']:.2e} v {o['T15']['v']:.2e} w {o['T15']['w']:.2e} all {o['T15']['all']:.2e} | "
                     f"DLRA T15 u {d['T15']['u']:.2e} v {d['T15']['v']:.2e} w {d['T15']['w']:.2e} all {d['T15']['all']:.2e} | "
                     f"DLRA band u {bu[0]:.2e}-{bu[1]:.2e} v {bv[0]:.2e}-{bv[1]:.2e} | "
                     f"change/unit t DLRA {min(ch):.1e}-{max(ch):.1e} orth {min(cho):.1e}-{max(cho):.1e} | "
                     f"kappa max {d.get('kappa_max', math.nan):.0f} med {d.get('kappa_med', math.nan):.0f}")
            q = d.get('ratio')
            if q:
                rat = [x[2] for x in q]
                L.append(f"      observed ratio {min(rat):.2f}-{max(rat):.2f} (median {np.median(rat):.2f}), "
                         f"ratio/kappa max {max(x[2] / x[3] for x in q):.3f}, "
                         f"normal fraction ||G-PG||/||G|| {min(x[4] for x in q):.2e}-{max(x[4] for x in q):.2e}")
            for arm in ('dlra', 'orth'):
                rs = e[arm].get('resid')
                if rs:
                    tail = [v for t, v in zip(rs['t'], rs['r']) if t >= 10]
                    L.append(f"      residual {arm} t>=10: median {np.median(tail):.2e} min {min(tail):.2e} max {max(tail):.2e}")
    if 're100_profiles' in res:
        L += ['', f"Re=100 N=32 r=8 T=10 centreline error vs FOM: u {res['re100_profiles']['u']:.2e} w {res['re100_profiles']['w']:.2e}"]
    L += ['', '## Filippov checks (window t in [16, 23], N=64, r=16)', '']
    for name in ('default', 'exact', 'hyst'):
        f = res['filippov'][name]
        s = f['series']
        ts = [t for t in sorted(s, key=float) if 16 <= float(t) <= 23]
        u = [s[t]['u'] for t in ts]
        ch = [s[t]['dt_change'] for t in ts if 'dt_change' in s[t]]
        L.append(f"{name}: err u {min(u):.2e}-{max(u):.2e}, change/unit t {min(ch):.1e}-{max(ch):.1e}, "
                 f"switches/step {f['switch_mean']:.1f}, kappa max {f['kappa_max']:.0f}, residual median {f['resid_med']:.2e}")
    fz = res['filippov']['freeze']
    L.append(f"freeze: {fz['steps']} steps, t_end {fz['t'][-1]:.3f}; kappa_v at steps 1/40/55/60/62: "
             + ', '.join(f"{fz['kappa'][i]:.3g}" for i in (0, 39, 54, 59, 61))
             + f"; div after correction at steps 1/60/62/63: " + ', '.join(f"{fz['div'][i]:.2e}" for i in (0, 59, 61, 62)))
    open(os.path.join(NUM, 'price.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    res = load('--recompute' in sys.argv)
    figures(res)
    report(res)
