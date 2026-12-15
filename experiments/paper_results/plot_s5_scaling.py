#!/usr/bin/env python3
"""Section 5.4, cost and scaling: Figure 6 and the cost columns of Table 2 / Figure 9,
from the timing phases (groups R1 and R1S) of run_s5_campaign.sh.

    python3 plot_s5_scaling.py

Inputs (S5_DATA, default experiments/cavity3d/data/s5_2026-12-13), every run
pinned to one core, started only on an idle machine, repeated:
  R1S/mp_dlra_N<N>_r<r>/rep<k>.log, rss<k>.tsv  memprobe dlra (Re=100 from rest,
        200 steps): the time per step, stage profile and rounding retries over
        steps 100-199 (DLRA_PROFILE_SKIP=100);
  R1S/mem_dlra_N<N>_r<r>        the same runs, untimed, with freed blocks returned
        to the system at once (MALLOC_MMAP_THRESHOLD_ and MALLOC_TRIM_THRESHOLD_
        128 KiB): the DLRA memory is the largest VmRSS sample (every 10 ms) over
        steps 100-199.  With glibc's defaults the resident memory keeps the heap
        that earlier roundings left free until glibc trims it, at moments
        unrelated to the step (kept in the report as 'default allocator').  Steps 2-29 of the start
        from rest repeat 7-35% of the rank-24 phi-sum roundings at doubled
        width, unevenly in N, which is why the 30-step memprobe runs of R1
        (and the memory runs of R1M) are not used for the DLRA;
  R1S/ak_round_N<N>_r<r>        24 akwp steps from the prepared Re=1000 starts
        (N=128, 256, ranks 16-48), untimed: the width-check retries of the
        developed flow (whole run);
  R1M/mem_dlra_N<N>_r<r>        the superseded memory runs (200 steps for N<=256,
        60 above): only their retry counts over the whole run, start-up included;
  R1/mp_base_N<N>_r16           memprobe with the orthogonal DLRA (10 steps);
  mp_fomfft_N512                the spectral FOM at N=512 (memprobe, Lawson
        stepper, an estimate of the step cost beyond the akwp runs);
  ak_{fom,dlra,base}_N<N>[_r<r>]  24 steps of akwp at Re=1000 from the prepared
        starts: the cost per step of the Re=1000 runs, ms/step x N/0.3 / 1000
        is the cost per unit simulated time (dt = 0.3/N).
And (S5_FINE, default experiments/cavity3d/data/s5_fine_2026-12-13; group R8 of
run_s5_fine.sh) the complexity check beyond N = 4096:
  R8/probe/N<N>.log      scaling_probe at rank 16: one production step from a
        smooth synthetic field after one untimed step (FFTW planning, first-touch
        page faults), idle machine, pinned; RESULT step_s, plus user/system time;
  R8/probemem/N<N>.log   the same, untimed, with the 128 KiB malloc thresholds:
        the peak memory in use of the run (peak_mib).
Each arm's cost is the median over the repetitions of each run's own mean over steps
100-199 (R1S), median (other memprobe) or stepping time per step (akwp); the spread
over repetitions is reported.

Outputs: paper/figures/cavity_scaling.pdf (Figure 6) and s5_numbers/scaling.md.
"""
import glob
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
S5 = os.environ.get('S5_DATA', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 's5_2026-12-13'))
R1 = os.path.join(S5, 'R1')
R1S = os.path.join(S5, 'R1S')
# The memory runs of Figure 6(b) (R1S/mem_dlra_*), re-measured on 2026-12-15 after the fix of
# the corrector's retry (no copies of the term factors; s5_mem_2026-12-15/bin/solver.diff):
# S5_MEM, default the campaign itself
R1S_MEM = os.path.join(os.environ.get('S5_MEM', S5), 'R1S')
FINE = os.environ.get('S5_FINE', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 's5_fine_2026-12-13'))
FIG = os.path.join(os.environ.get('S5_FIGDIR', os.path.join(REPO, 'paper', 'figures')), 'cavity_scaling.pdf')
NUM = os.path.join(os.environ.get('S5_NUMBERS', os.path.join(HERE, 's5_numbers')), 'scaling.md')

GROUPS = [  # stage-profile rows -> the categories of Figure 6(d)
    ('convection at points and fibers', ('convection at points', 'convection on fibres')),
    ('selections, interpolatory assembly', ('QDEIM selection', 'V-DEIM selection', 'V-DEIM assembly')),
    (r'$\varphi$-sum rounding', ('phi-sum: rounding',)),
    ('pressure correction', ('joint rounding', 'pressure update')),
    ('transforms, sums, sources', ('transforms', 'term assembly', 'exact sources', 'pressure-gradient',
                                   'divergence terms')),
    ('other', ('unattributed',)),
]


def parse(path):
    s = open(path).read()
    out = {}
    m = re.search(r'ms/step: median ([0-9.]+)', s)
    if m:
        out['ms'] = float(m.group(1))
    m = re.search(r'stepping wall time [0-9.]+ s \(([0-9.]+) ms/step\)', s)
    if m:
        out['ms'] = float(m.group(1))
    m = re.search(r'stage profile: (\d+) steps after (\d+) warm-up, ([0-9.]+) ms/step', s)
    if m and int(m.group(2)) >= 100:   # R1S: the mean over steps 100-199
        out['ms'] = float(m.group(3))
        out['window'] = (int(m.group(2)), int(m.group(1)))
    m = re.search(r'Maximum resident set size \(kbytes\): (\d+)', s)
    if m:
        out['rss'] = int(m.group(1)) / 1024.0
        out['peak'] = out['rss']
    # six phase columns before c376698, seven since (the power step)
    m = re.search(r'^\s+phi\s+[0-9.]+(?:\s+[0-9.]+){6,7}\s+(\d+)\s*$', s, re.M)
    if m:
        out['phi_retries'] = int(m.group(1))
    m = re.search(r'^\s+fused\s+[0-9.]+(?:\s+[0-9.]+){6,7}\s+(\d+)\s*$', s, re.M)
    if m:
        out['fused_retries'] = int(m.group(1))
    prof = {}
    blk = s.split('stage profile:')
    if len(blk) > 1:
        for line in blk[1].splitlines()[2:]:
            m = re.match(r'\s+(?:(?:pred|corr)\s+)?(.+?)\s+([0-9.]+)\s+[0-9.]+%', line)
            if not m:
                if prof:
                    break
                continue
            prof[m.group(1).strip()] = float(m.group(2))
        out['prof'] = prof
    return out


def window_rss(log, tsv, out):
    """Largest VmRSS sample (MiB) over the profiled steps: the last
    n_steps x (mean ms/step) of the run, which ends with its last step."""
    rows = [l.split() for l in open(tsv) if l.strip()]
    if not rows or 'window' not in out:
        return None
    t = [float(a) for a, _ in rows]
    v = [int(b) / 1024.0 for _, b in rows]
    t0 = t[-1] - out['window'][1] * out['ms'] / 1000.0
    w = [x for tt, x in zip(t, v) if tt >= t0]
    return max(w) if w else None


def arm(name, base=None):
    base = base or R1
    reps = sorted(glob.glob(os.path.join(base, name, 'rep*.log')))
    rs = []
    for p in reps:
        out = parse(p)
        tsv = p.replace('rep', 'rss').replace('.log', '.tsv')
        if os.path.exists(tsv):
            w = window_rss(p, tsv, out)
            if w is not None:
                out['rss'] = w
        rs.append(out)
    rs = [r for r in rs if 'ms' in r]
    if not rs or not os.path.exists(os.path.join(base, name, 'DONE')):
        return None
    ms = [r['ms'] for r in rs]
    med = st.median(ms)
    best = min(rs, key=lambda r: abs(r['ms'] - med))
    return {'ms': med, 'min': min(ms), 'max': max(ms), 'n': len(ms),
            'rss': max(r.get('rss', 0) for r in rs), 'peak': max(r.get('peak', 0) for r in rs),
            'phi_retries': best.get('phi_retries'), 'fused_retries': best.get('fused_retries'),
            'prof': best.get('prof', {})}


def mem_arm(N, r):
    """R1S/mem_dlra_N<N>_r<r>: largest VmRSS (MiB) over steps 100-199 with freed
    blocks returned at once, the run's overall peak and its window retries."""
    d = os.path.join(R1S_MEM, f'mem_dlra_N{N}_r{r}')
    log = os.path.join(d, f'mem_dlra_N{N}_r{r}.log')
    if not os.path.exists(os.path.join(d, 'DONE')):
        return None
    out = parse(log)
    w = window_rss(log, os.path.join(d, 'rss.tsv'), out)
    return None if w is None else {'rss': w, 'peak': out.get('peak'), 'phi_retries': out.get('phi_retries')}


def round_counts(log):
    """Calls and width-check retries per rounding site from the profile printed
    at exit (DLRA_ROUND_PROFILE=1): {site: (calls, retries)}."""
    if not os.path.exists(log):
        return None
    s = open(log).read()
    if 'round_tucker_sum profile' not in s:
        return None
    blk = s.split('round_tucker_sum profile')[1]
    return {m.group(1): (int(m.group(2)), int(m.group(3)))
            for m in re.finditer(r'^\s+(fused|phi|poisson|other)\s+(\d+)\s+(\d+)\s', blk, re.M)}


def groups(prof):
    out = {g: 0.0 for g, _ in GROUPS}
    for k, v in prof.items():
        for g, keys in GROUPS:
            if any(x in k for x in keys):
                out[g] += v
                break
        else:
            out['other'] += v
    return out


def probe_points():
    """R8 scaling_probe: {N: dict(ms, rss, user, sys, retries)} (time from probe/,
    memory from probemem/); empty when the runs are absent."""
    out = {}
    for p in glob.glob(os.path.join(FINE, 'R8', 'probe', 'N*.log')):
        t = open(p, errors='replace').read()
        m = re.search(r'RESULT N=(\d+) r=16 setup_s=[\d.]+ step_s=([\d.]+)', t)
        if not m:
            continue
        N = int(m.group(1))
        d = dict(ms=1e3 * float(m.group(2)), rss=None)
        u = re.search(r'User time \(seconds\): ([\d.]+)', t)
        sy = re.search(r'System time \(seconds\): ([\d.]+)', t)
        rt = re.search(r'step 2: .*phi (\d+)/(\d+), fused (\d+)/(\d+)', t)
        d['user'] = float(u.group(1)) if u else None
        d['sys'] = float(sy.group(1)) if sy else None
        d['retries'] = rt.groups() if rt else None
        q = os.path.join(FINE, 'R8', 'probemem', f'N{N}.log')
        if os.path.exists(q):
            mm = re.search(r'RESULT N=\d+ .*peak_mib=([\d.]+)', open(q, errors='replace').read())
            if mm:
                d['rss'] = float(mm.group(1))
        out[N] = d
    return dict(sorted(out.items()))


def main():
    NS = (64, 128, 256, 512, 1024, 2048, 4096)
    P = probe_points()
    D = {r: {N: arm(f'mp_dlra_N{N}_r{r}', R1S) for N in NS} for r in (8, 16, 24)}
    RR = {r: arm(f'mp_dlra_N1024_r{r}', R1S) for r in (8, 12, 16, 24, 32, 48)}
    for a, (N, r) in [(D[r][N], (N, r)) for r in D for N in NS] + [(RR[r], (1024, r)) for r in RR]:
        m = mem_arm(N, r)        # Figure 6(b): memory in use, not the allocator's history
        if a is not None:
            a['rss_default'] = a['rss']
            a['mem'] = m
            if m is not None:
                a['rss'] = m['rss']
    B = {N: arm(f'mp_base_N{N}_r16') for N in (64, 128, 256)}
    F = {N: arm(f'ak_fom_N{N}') for N in (64, 96, 128, 192, 256)}
    F512 = arm('mp_fomfft_N512')
    AK = {(N, r): arm(f'ak_dlra_N{N}_r{r}') for N in (64, 96, 128, 192, 256) for r in (16, 24)}
    AB = {N: arm(f'ak_base_N{N}_r24') for N in (64, 96, 128)}

    L = ['# Section 5.4 timings (plot_s5_scaling.py)', '',
         'ms/step [min-max over repetitions], memory MiB; DLRA (R1S): mean over steps 100-199,',
         'largest VmRSS over those steps, overall peak of the run, width-check retries of the',
         'phi-sum (6 per step) and corrector (2 per step) roundings over steps 100-199', '']

    def fmt(a):
        return '---' if a is None else f"{a['ms']:.1f} [{a['min']:.1f}-{a['max']:.1f}, n={a['n']}] {a['rss']:.0f} MiB"

    def extra(a):
        if a is None or a.get('phi_retries') is None:
            return ''
        m = a.get('mem')
        return ((' (memory run: ' + (f"overall peak {m['peak']:.0f} MiB" if m else 'missing') + ';'
                 f" default allocator: window {a['rss_default']:.0f}, overall peak {a['peak']:.0f} MiB;"
                 f" retries phi {a['phi_retries']}/600, corrector {a['fused_retries']}/200)"))
    for r in (8, 16, 24):
        for N in NS:
            L.append(f'DLRA r={r} N={N}: {fmt(D[r][N])}{extra(D[r][N])}')
    for r in RR:
        L.append(f'DLRA N=1024 r={r}: {fmt(RR[r])}{extra(RR[r])}')
    for N in B:
        L.append(f'orthogonal r=16 N={N}: {fmt(B[N])}')
    for N in F:
        L.append(f'FOM akwp N={N}: {fmt(F[N])}')
    L.append(f'FOM memprobe (Lawson) N=512: {fmt(F512)}')
    if P:
        L += ['', '## complexity check beyond N=4096 (R8 scaling_probe, rank 16, one step)', '']
        for N, d in P.items():
            L.append(f"N={N}: {d['ms'] / 1e3:.3f} s/step, memory in use (peak of the run) "
                     + ('---' if d['rss'] is None else f"{d['rss']:.0f} MiB")
                     + f", process user {d['user']} s, system {d['sys']} s, step-2 retries "
                     + f"(phi, calls, fused, calls) {d['retries']}")
    def rc(c):
        return '---' if not c else ', '.join(f'{k} {v[1]}/{v[0]} ({100 * v[1] / v[0]:.0f}%)'
                                            for k, v in c.items() if k in ('phi', 'fused'))
    L += ['', '## width-check retries / calls, developed flow (R1S/ak_round: 24 akwp steps, '
          'Re=1000, from the prepared starts)', '']
    for N in (128, 256):
        for r in (16, 24, 32, 48):
            L.append(f'N={N} r={r}: ' + rc(round_counts(os.path.join(R1S, f'ak_round_N{N}_r{r}',
                                                                      f'ak_round_N{N}_r{r}.log'))))
    L += ['', '## width-check retries / calls over whole runs from rest, start-up included '
          '(R1M: 200 steps for N<=256, 60 above)', '']
    for r in (8, 16, 24):
        for N in NS:
            L.append(f'r={r} N={N}: ' + rc(round_counts(os.path.join(S5, 'R1M', f'mem_dlra_N{N}_r{r}',
                                                                   f'mem_dlra_N{N}_r{r}.log'))))
    L += ['', '## cost per unit simulated time (s), Re=1000, ms/step x N/0.3/1000', '']
    for N in (64, 96, 128, 192, 256):
        c = lambda a: '---' if a is None else f"{a['ms'] * N / 0.3 / 1000:.1f}"
        L.append(f"N={N}: FOM {c(F[N])} | DLRA r16 {c(AK[(N, 16)])} r24 {c(AK[(N, 24)])} | "
                 f"orthogonal r24 {c(AB.get(N))} | FOM/DLRA r24 "
                 + ('---' if F[N] is None or AK[(N, 24)] is None else f"{F[N]['ms'] / AK[(N, 24)]['ms']:.2f}"))
    L += ['', '## stage shares, r=16 (% of the profiled step)', '']
    for N in NS:
        a = D[16][N]
        if a and a['prof']:
            g = groups(a['prof'])
            tot = sum(g.values())
            L.append(f'N={N}: ' + '; '.join(f'{k} {100 * v / tot:.0f}%' for k, v in g.items()))
    # growth exponents between successive grids
    L += ['', '## local exponents d log(ms) / d log N', '']
    for r in (8, 16, 24):
        e = []
        for a, b in zip(NS, NS[1:]):
            if D[r][a] and D[r][b]:
                import math
                e.append(f'{a}-{b}: {math.log(D[r][b]["ms"] / D[r][a]["ms"]) / math.log(b / a):.2f}')
        L.append(f'r={r}: ' + ', '.join(e))
    os.makedirs(os.path.dirname(NUM), exist_ok=True)
    open(NUM, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, HERE)
    import paper_style as ps
    ps.apply()
    # printed at 0.8 of the text width (paper, 2026-12-13): drawn at that width and at the
    # printed height of the former full-width drawing, so that labels print at their size
    fig, axs = plt.subplots(2, 2, figsize=ps.size(0.8 * 4.7, width=0.8 * ps.TEXT_WIDTH),
                            gridspec_kw=dict(wspace=0.34, hspace=0.46))
    axs = axs.ravel()
    for k, (key, ylab, title) in enumerate((('ms', 'time per step (s)', '(a) time per step'),
                                            ('rss', 'memory (MiB)', '(b) memory'))):
        ax = axs[k]
        sc = 1e-3 if key == 'ms' else 1.0
        for r in (8, 16, 24):
            pts = [(N, D[r][N][key] * sc) for N in NS if D[r][N]]
            if pts:
                ax.loglog(*zip(*pts), '-', color=ps.RANK_COLOR[r], marker=ps.RANK_MARKER[r],
                          label=f'interpolatory, $r={r}$')
        pts = [(N, B[N][key] * sc) for N in B if B[N]]
        if pts:
            ax.loglog(*zip(*pts), '--', color=ps.RANK_COLOR[16], marker='o', mfc='white',
                      label='orthogonal, $r=16$')
        pts = [(N, F[N][key] * sc) for N in F if F[N]]
        if pts:
            ax.loglog(*zip(*pts), '-', color=ps.FOM, marker='s', ms=2.5, label='FOM')
        pts = [(N, d[key] * sc) for N, d in P.items() if d.get(key) is not None]
        if pts:
            ax.loglog(*zip(*pts), ':', color=ps.RANK_COLOR[16], marker='D', ms=2.5, mfc='white',
                      label='one step, $r=16$, smooth field')
        x = np.array([256, max([4096] + list(P))])
        if D[16][256]:
            y0 = D[16][256][key] * sc
            ax.loglog(x, y0 * 0.45 * x / 256, color=ps.GRAY, lw=0.6)
            xt = 1500 if not P else 30000
            ax.text(xt, y0 * 0.45 * xt / 256 * 0.45, r'$\propto N$', fontsize=7, color=ps.GRAY)
        if F[256]:
            # FOM guide: time N^3 log N (fast transforms on N^3 cells), memory N^3
            xf = np.array([192.0, 512.0])
            g = (xf / 256) ** 3 * (np.log(xf) / np.log(256) if key == 'ms' else 1.0)
            yf = F[256][key] * sc * 0.3
            ax.loglog(xf, yf * g, color=ps.GRAY, lw=0.6, ls='-.')
            ax.text(560, yf * (512 / 256) ** 3 * 0.75, r'$\propto N^3\log N$' if key == 'ms' else r'$\propto N^3$',
                    fontsize=7, color=ps.GRAY, ha='left', va='top')
        ax.set_xlabel('$N$')
        ax.set_ylabel(ylab)
        ax.set_title(title)
        if P:
            ax.set_xticks([64, 512, 4096, 32768, 262144], ['64', '512', '4096', '32768', '262144'])
        else:
            ax.set_xticks([64, 256, 1024, 4096], ['64', '256', '1024', '4096'])
        ax.minorticks_off()
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 0.9), ncol=3 if P else 5,
               frameon=False, handlelength=2.0, columnspacing=1.2)
    yt = [10, 100, 1000, 10000, 100000] if P else [10, 30, 100, 300, 1000, 3000, 10000]
    lo, hi = axs[1].get_ylim()
    yt = [y for y in yt if lo <= y <= hi]
    axs[1].set_yticks(yt, [f'{y:g}' for y in yt])
    axs[1].minorticks_off()

    ax = axs[2]
    pts = [(r, RR[r]['ms'] * 1e-3) for r in RR if RR[r]]
    if pts:
        ax.loglog(*zip(*pts), '-', color=ps.BLACK, marker='o', ms=2.5)
        # guides: linear at low rank (sketch width set by the oversampling),
        # r^4 at high rank (core projections r s^3 with s ~ r), through r=8 and r=24
        y8 = RR[8]['ms'] * 1e-3 if RR[8] else pts[0][1]
        ax.loglog(np.array([8, 24]), y8 * np.array([1, 3]), color=ps.GRAY, lw=0.6, ls='--')
        ax.text(10, y8 * 10 / 8 * 1.45, r'$\propto r$', fontsize=7, color=ps.GRAY)
        y24 = RR[24]['ms'] * 1e-3 if RR[24] else pts[-1][1]
        rr = np.array([20, 48])
        ax.loglog(rr, y24 * (rr / 24) ** 4, color=ps.GRAY, lw=0.6)
        ax.text(30, y24 * (30 / 24) ** 4 * 2.2, r'$\propto r^4$', fontsize=7, color=ps.GRAY, ha='right')
    ax.set_xlabel('rank $r$')
    ax.set_ylabel('time per step (s)')
    ax.set_title(r'(c) $N=1024$')
    ax.set_xticks([8, 16, 32, 48], ['8', '16', '32', '48'])
    ax.minorticks_off()

    ax = axs[3]
    cols = [ps.ORANGE, ps.VERMILION, ps.BLUE, ps.SKY, ps.GREEN, '0.8']
    xs = [N for N in NS if D[16][N] and D[16][N]['prof']]
    bottom = np.zeros(len(xs))
    for (g, _), c in zip(GROUPS, cols):
        v = []
        for N in xs:
            gg = groups(D[16][N]['prof'])
            v.append(100 * gg[g] / sum(gg.values()))
        ax.bar(range(len(xs)), v, bottom=bottom, color=c, width=0.75, label=g)
        bottom += np.array(v)
    ax.set_xticks(range(len(xs)), [str(N) for N in xs], rotation=90)
    ax.set_xlabel('$N$')
    ax.set_ylabel('share of a step (%)')
    ax.set_ylim(0, 100)
    ax.set_title(r'(d) stages, $r=16$')
    # 7 pt: at 8 pt the four-digit labels (16 pt wide, bars 16.7 pt apart) touch
    # (2026-12-15; the figure of the 13 December run was patched to this size)
    ax.set_xticks(range(len(xs)), [str(N) for N in xs], rotation=0, fontsize=7)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False)
    fig.savefig(FIG)
    fig.savefig(FIG.replace('.pdf', '.png'), dpi=200)


if __name__ == '__main__':
    main()
