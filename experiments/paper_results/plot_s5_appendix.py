#!/usr/bin/env python3
"""Appendix A (parameter and stability checks): every number of the appendix
and Figure fig:diagnostics, from group RA of the Section 5 campaign
(run_s5_campaign.sh, SETS=RA; the timings from its timing phase).

    <home>/miniforge3/envs/research/bin/python3 plot_s5_appendix.py

Inputs (S5_DATA, default experiments/cavity3d/data/s5_2026-12-13):
  RA/ranks32_s{1,2,3}_{base,quad5e-8,d1e-3,d1e-4,L20}
        Re=100, N=32, T=2 rank sweeps (ranks 8-24) from rest, start-up seeds
        1-3: defaults; quadrature tolerance 5e-8 with q>=5 (the old default);
        exponential sum with delta=1e-3, 1e-4; L=20 fixed;
  RA/delta64_r{16,24}_d{1e-3,1e-4}, R2/hosvd64_r{16,24}
        Re=1000, N=64 from the rank-r truncation of the steady FOM (the R2
        start), T=23 (r=16) and 15 (r=24), one dense snapshot per time unit (R2
        since 13 December: every 0.25, dense at whole times; the time of a
        snapshot is read from its header), with delta=1e-3, 1e-4 and the default
        1e-2 (R2), against refs/fomsync64 at T=15 and refs/fomext64 (the FOM at
        the same time) on t = 15-23;
  R2/hosvd64_r{16,24} data/akwp_diag_*.csv (DLRA_CORR_DIAG): the divergence
        entering each correction (din1, din2) and that of the unrounded
        correction (dX1);
  RA/shadow64_r{16,24}_{base,of10,sep}[_L30]
        the in-solver shadow check (DLRA_SHADOW_EVERY=10) at Re=1000, N=64,
        T=5 from the R2 start: defaults, correction oversampling 10, separate
        roundings of p', u, v, w; _L30 with the L=30 exponential sum, so that
        the deviation from the exact-inverse reference is the rounding's own;
        the rounding profile (DLRA_ROUND_PROFILE) counts calls and
        width-check retries;
  RA/diag32_Re100_r8_T10   diag 32 100 8 10: kinetic energy of the DLRA and
        of the matched FOM every 26 steps, core slice norms at T=10;
  RA/qf32_Re100_r8_T10     akwp dlra 32 8 100, T=10, DLRA_PROJ_DIAG: both
        inverse families per step, stage and component (max over the modes),
        and the final field (core singular values);
  RA/diag64_Re1000_r8_T2, RA/div64_Re1000_r8_T2   the Re=1000 transient at
        N=64, r=8, T=2 from rest (kinetic energy vs the FOM; divergence);
  RA/fomsens32_Re1000      fomsens 32 1000 1e-10;
  RA/mp_{joint,sep,of10}_N{1024,4096}_r16   memprobe timings (pinned, three
        repeats each) with the stage and rounding profiles;
  preflight check.log      test_joint_rounding (make check of the frozen binary).

Outputs: paper/figures/diagnostics.pdf and .png (Figure fig:diagnostics),
s5_numbers/appendix_numbers.txt (every number below, with its source).
"""
import csv
import glob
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
OUTTXT = os.path.join(NUM, 'appendix_numbers.txt')
SEEDS = (1, 2, 3)
RANKS32 = (8, 12, 16, 24)
LINES = []


def out(s=''):
    print(s)
    LINES.append(s)


def runlog(run):
    """the log of run folder S5/run (its <name>.log)"""
    p = os.path.join(S5, run, os.path.basename(run) + '.log')
    if not os.path.exists(p):
        return None
    return p


def done(run):
    return os.path.exists(os.path.join(S5, run, 'DONE'))


def q(a, p):
    return float(np.quantile(np.asarray(a, float), p))


# ---------------------------------------------------------------- fields
def read_bin(path):
    """MAC interior arrays u (N-1,N,N), v (N,N-1,N), w (N,N,N-1), C order."""
    with open(path, 'rb') as f:
        n, _, _, _ = struct.unpack('<4i', f.read(16))
        shapes = ((n - 1, n, n), (n, n - 1, n), (n, n, n - 1))
        res = []
        for s in shapes:
            (cnt,) = struct.unpack('<Q', f.read(8))
            assert cnt == s[0] * s[1] * s[2], (path, cnt, s)
            res.append(np.frombuffer(f.read(8 * cnt), dtype='<f8').reshape(s))
    return res


def errs(field, ref):
    d = [float(np.sum((a - b) ** 2)) for a, b in zip(field, ref)]
    n = [float(np.sum(b ** 2)) for b in ref]
    return {'u': math.sqrt(d[0] / n[0]), 'v': math.sqrt(d[1] / n[1]),
            'w': math.sqrt(d[2] / n[2])}


# ---------------------------------------------------------------- parsers
RANKROW = re.compile(r'^\s+(\d+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.]+)\s+([\d.e+-]+)\s+([\d.]+)\s+([\d.e+-]+)\s*$')


def parse_ranks(path):
    """{r: (err_u, err_v, err_w, maxdiv)} and L of a `ranks` log"""
    rows, L = {}, None
    for line in open(path):
        m = re.search(r'Poisson exp-sum: L = (\d+)', line)
        if m and L is None:
            L = int(m.group(1))
        m = RANKROW.match(line)
        if m:
            rows[int(m.group(1))] = tuple(float(m.group(i)) for i in (2, 3, 4, 6))
    return rows, L


SHP = re.compile(r'([uvw]): run ([\d.e+-]+|nan|-nan) s2r ([\d.e+-]+|nan|-nan) natural ([\d.e+-]+|nan|-nan) \(trunc ([\d.e+-]+)\)')
SHPHI = re.compile(r'\[shadow phi #(\d+)\] J=(\d+) \|sL\|max=([\d.]+) nodes=(\d+): \|R-Z\|/\|HOSVD_r\(Z\)-Z\| = ([\d.naif-]+) \(trunc err ([\d.e+-]+)\)')


def parse_shadow(path):
    """correction shadow (per component: run, s2r, trunc), phi shadow ratios,
    rounding profile {site: (calls, retries)}, number of steps, L"""
    corr = {'run': [], 's2r': [], 'trunc': [], 'idx': []}
    phi, nodes = [], []
    prof, steps, L, inprof = {}, None, None, False
    for line in open(path):
        if '[shadow poisson' in line:
            k = int(re.search(r'#(\d+)', line).group(1))
            for m in SHP.finditer(line):
                corr['run'].append(float(m.group(2)))
                corr['s2r'].append(float(m.group(3)))
                corr['trunc'].append(float(m.group(5)))
                corr['idx'].append(k)
            continue
        m = SHPHI.search(line)
        if m:
            phi.append(float(m.group(5)))
            nodes.append(int(m.group(4)))
            continue
        m = re.search(r'dt=[\d.e+-]+, T=[\d.]+, (\d+) steps', line)
        if m:
            steps = int(m.group(1))
        m = re.search(r'Poisson exp-sum: L = (\d+)', line)
        if m and L is None:
            L = int(m.group(1))
        if 'round_tucker_sum profile' in line:
            inprof = True
            continue
        if inprof:
            m = re.match(r'^\s+(other|poisson|fused|phi)\s+(\d+)\s+(\d+)\s', line)
            if m:
                prof[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return corr, phi, nodes, prof, steps, L


def parse_diag(path):
    """table rows (step, t, KE_face, deim_qf x3), fom rows (step, t, ke_d,
    ke_f, rel, div_d, div_f), summary line, core slice norms {comp: [m0,m1,m2]}"""
    tab, fom, cores, summary = [], [], {}, ''
    for line in open(path):
        s = line.split()
        if len(s) == 11 and s[0].isdigit():
            try:
                tab.append([float(x) for x in s])
            except ValueError:
                pass
            continue
        if len(s) == 8 and s[0] == 'fom':
            fom.append([float(x) for x in s[1:]])
            continue
        if 'summary:' in line or 'corrected DLRA field' in line:
            summary += line.strip() + ' '
        m = re.match(r'^\s+([uvw]): (mode-0=.*)$', line)
        if m:
            modes = re.findall(r'mode-\d=\[([^\]]*)\]', m.group(2))
            cores[m.group(1)] = [[float(x) for x in md.split(',')] for md in modes]
    return np.array(tab), np.array(fom), summary.strip(), cores


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                vals.append(float('nan'))
        cols[k] = np.array(vals)
    return cols


STAGE = re.compile(r'^\s{2}((?:pred|corr)\s.+?)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s*$')


def parse_memprobe(path):
    """mean ms/step over the profiled steps (median of all timed steps when
    there is no profile), {stage: ms/step}, {site: (calls/step, retries, ms)}"""
    med, mean, stages, rp, inrp = None, None, {}, {}, False
    for line in open(path):
        m = re.search(r'ms/step: median ([\d.]+)', line)
        if m:
            med = float(m.group(1))
        m = re.search(r'stage profile: \d+ steps after \d+ warm-up, ([\d.]+) ms/step', line)
        if m:
            mean = float(m.group(1))
        m = STAGE.match(line)
        if m:
            stages[m.group(1).strip()] = float(m.group(2))
        if 'rounding phases (ms/step)' in line:
            inrp = True
            continue
        if inrp:
            m = re.match(r'^\s+(other|poisson|fused|phi)\s+([\d.]+)((?:\s+[\d.]+){6})\s+(\d+)\s*$', line)
            if m:
                rp[m.group(1)] = (float(m.group(2)), int(m.group(4)),
                                  sum(float(x) for x in m.group(3).split()))
            elif line.strip() == '' and rp:
                inrp = False
    return (mean if mean is not None else med), stages, rp


# ---------------------------------------------------------------- 1, 2: quadrature, exp sum
def quadrature_and_expsum():
    out('## Quadrature tolerance and exponential-sum accuracy, Re=100, N=32, T=2 (ranks 8-24)')
    arms = ('base', 'quad5e-8', 'd1e-3', 'd1e-4', 'L20')
    data = {}
    for a in arms:
        for s in SEEDS:
            run = f'RA/ranks32_s{s}_{a}'
            p = runlog(run)
            if p is None or not done(run):
                out(f'  missing {run}')
                continue
            data[a, s] = parse_ranks(p)
    if not data:
        return
    for a in arms:
        Ls = sorted({data[a, s][1] for s in SEEDS if (a, s) in data})
        out(f'  arm {a}: L = {Ls}')
    out('  u-error per rank: seeds 1/2/3, then max over seeds of |arm/base - 1|, base seed spread (max/min - 1)')
    for r in RANKS32:
        for comp, ci in (('u', 0), ('v', 1), ('w', 2), ('maxdiv', 3)):
            base = [data['base', s][0][r][ci] for s in SEEDS if ('base', s) in data]
            spread = max(base) / min(base) - 1 if base else float('nan')
            parts = []
            for a in arms:
                vals = [data[a, s][0][r][ci] for s in SEEDS if (a, s) in data]
                dev = max(abs(data[a, s][0][r][ci] / data['base', s][0][r][ci] - 1)
                          for s in SEEDS if (a, s) in data and ('base', s) in data)
                parts.append(f'{a} ' + '/'.join(f'{v:.3e}' for v in vals) + (f' (dev {dev:.1%})' if a != 'base' else ''))
            out(f'  r={r:2d} {comp:6s} seed spread {spread:6.1%} | ' + ' | '.join(parts))
    # the largest deviation of each arm, per rank, relative to the seed spread
    out('  summary (u, v, w): max over seeds and components of |arm/base - 1| vs the seed spread of the base arm')
    for r in RANKS32:
        sp = max(max(data['base', s][0][r][ci] for s in SEEDS) / min(data['base', s][0][r][ci] for s in SEEDS) - 1
                 for ci in range(3))
        line = f'  r={r:2d} base spread {sp:.1%}:'
        for a in arms[1:]:
            dev = max(abs(data[a, s][0][r][ci] / data['base', s][0][r][ci] - 1) for s in SEEDS for ci in range(3))
            line += f'  {a} {dev:.1%}'
        out(line)
    out('  compact: per rank and component, [min, max] over the three seeds; each arm then the ratio')
    out('  arm/base per seed (s1, s2, s3); the R2 run (seed 42, defaults) for comparison')
    r2 = parse_ranks(runlog('R2/ranks_N32_Re100'))[0] if done('R2/ranks_N32_Re100') else {}
    for r in RANKS32:
        for comp, ci in (('u', 0), ('v', 1), ('w', 2)):
            rng = lambda a: [data[a, s][0][r][ci] for s in SEEDS]
            b = rng('base')
            line = f'  r={r:2d} {comp}: base [{min(b):.2e}, {max(b):.2e}]'
            if r in r2:
                line += f' (seed 42: {r2[r][ci]:.2e})'
            for a in arms[1:]:
                x = rng(a)
                line += f' | {a} [{min(x):.2e}, {max(x):.2e}] ' + '/'.join(f'{xi / bi:.2f}' for xi, bi in zip(x, b))
            out(line)
    out()


def delta64():
    out('## Exponential-sum accuracy, Re=1000, N=64 (R2 start), errors against the FOM at the same time '
        '(refs/fomext64 on t = 15-23, refs/fomsync64 at T=15 before)')
    ref = read_bin(os.path.join(S5, 'refs', 'fomsync64', 'data', 'akwp_fom_Re1000_N64.bin'))
    ext = {}
    for p in glob.glob(os.path.join(S5, 'refs', 'fomext64', 'data', 'akwp_fom_Re1000_N64_snap*.bin')):
        with open(p, 'rb') as f:
            steps = struct.unpack('<4i', f.read(16))[2]
        ext[round(steps * 0.3 / 64)] = p

    def fom_at(t, ref):
        return read_bin(ext[t]) if t in ext else ref
    for r, tend in ((16, 23), (24, 15)):
        for name, run in (('delta=1e-2 (default)', f'R2/hosvd64_r{r}'),
                          ('delta=1e-3', f'RA/delta64_r{r}_d1e-3'),
                          ('delta=1e-4', f'RA/delta64_r{r}_d1e-4')):
            if not done(run):
                out(f'  missing {run}')
                continue
            L = None
            for line in open(runlog(run)):
                m = re.search(r'Poisson exp-sum: L = (\d+)', line)
                if m:
                    L = int(m.group(1))
                    break
            snaps = {}
            # snapshot k at the time its log prints (the DLRA field header carries no step count)
            for k, ts in re.findall(r'snapshot (\d+) at t=([0-9.]+)', open(runlog(run), errors='replace').read()):
                t = float(ts)
                p = os.path.join(S5, run, 'data', f'akwp_dlra_Re1000_N64_r{r}_snap{k}.bin')
                if abs(t - round(t)) < 0.02 and round(t) <= tend and os.path.exists(p):
                    snaps[round(t)] = errs(read_bin(p), fom_at(round(t), ref))
            e15 = snaps.get(15)
            band = [snaps[t] for t in sorted(snaps) if t >= 15]
            line = f'  r={r} {name:22s} L={L}: T=15 u {e15["u"]:.3e} v {e15["v"]:.3e} w {e15["w"]:.3e}'
            if len(band) > 1:
                line += ('  | t=15..%d band u %.2e-%.2e v %.2e-%.2e w %.2e-%.2e'
                         % (max(snaps), min(b['u'] for b in band), max(b['u'] for b in band),
                            min(b['v'] for b in band), max(b['v'] for b in band),
                            min(b['w'] for b in band), max(b['w'] for b in band)))
            out(line)
    out()


def corr_terms():
    out('## Divergence entering the corrections (R2/hosvd64_r16, r24; DLRA_CORR_DIAG, every step)')
    for r in (24, 16):
        p = glob.glob(os.path.join(S5, 'R2', f'hosvd64_r{r}', 'data', 'akwp_diag_*.csv'))[0]
        c = read_csv(p)
        m = np.isfinite(c['din1']) & np.isfinite(c['din2'])
        ratio = c['din2'][m] / c['din1'][m]
        inex = c['dX1'][m] / c['din2'][m]
        rnd = c['dE1'][m] / c['din2'][m]
        out(f'  r={r}: {m.sum()} steps, delta(theta) {c["delta"][0]:.3e}; ||D Y1||/||D Y*||: median {np.median(ratio):.3f} '
            f'[5%-95% {q(ratio, .05):.3f}-{q(ratio, .95):.3f}]; inexact inverse ||D X1||/||D Y1|| median {np.median(inex):.4f} '
            f'(95% {q(inex, .95):.4f}); rounding ||D E1||/||D Y1|| median {np.median(rnd):.3f}; '
            f'||D X1||/||D Y*|| median {np.median(c["dX1"][m] / c["din1"][m]):.2e}')
    out()


# ---------------------------------------------------------------- 3, 4: roundings
def roundings():
    out('## Randomized rounding: in-solver shadow check, Re=1000, N=64, T=5 from the R2 start, every 10th rounding')
    out('  correction: |kept - T_r(exact sum)| / truncation error, per component (u, v, w pooled);')
    out('  s2r: the same for T_r(u* - dt grad T_r(dp)) (dp truncated before the gradient);')
    out('  phi: |rounded - Z| / |dense HOSVD_r(Z) - Z| (truncated HOSVD of the dense sum)')
    out('  The exact sum uses the exact inverse (dense DCT solve), so at the default L the deviation')
    out('  also carries the exponential-sum error delta; the _L30 arms use the L=30 sum of the')
    out('  shadow\'s own natural solve (DLRA_POISSON_SKETCH_L=30), whose error is ~1e-6 of the')
    out('  truncation error, and so isolate the rounding.  Check #0 (the first correction after')
    out('  the start, whose truncation error is 1e-6 of the field) is reported separately.')
    res = {}
    for r in (16, 24):
        for arm in ('base', 'of10', 'sep', 'L30', 'of10_L30', 'sep_L30'):
            run = f'RA/shadow64_r{r}_{arm}'
            if not done(run):
                out(f'  missing {run}')
                continue
            corr, phi, nodes, prof, steps, L = parse_shadow(runlog(run))
            res[r, arm] = (corr, phi, prof, steps)
            idx = np.array(corr['idx'])
            run_ = np.array(corr['run'])[idx > 0]
            s2r = np.array(corr['s2r'])[idx > 0]
            first = np.array(corr['run'])[idx == 0]
            line = (f'  r={r} {arm:8s} (L={L}): {len(run_) // 3} correction checks after #0, kept vs exact median {np.median(run_):.2e} '
                    f'95% {q(run_, .95):.2e} max {run_.max():.2e} (check #0: {", ".join(f"{x:.2g}" for x in first)})')
            if arm in ('base', 'L30'):
                line += f'; s2r median {np.median(s2r):.2e} 95% {q(s2r, .95):.2e} max {s2r.max():.2e}'
            if phi:
                ph = np.array(phi)
                line += (f'; phi {len(ph)} checks median {np.median(ph):.4f} 95% {q(ph, .95):.4f} max {ph.max():.4f}'
                         f' (nodes {min(nodes)}-{max(nodes)})')
            out(line)
            # width-check retries of the velocity roundings
            J = 2 * steps
            fc, fr = prof.get('fused', (0, 0))
            if arm.startswith('sep'):
                nround = fc   # each component rounding is a call; retries are doublings
                out(f'        {steps} steps, {J} corrections; fused calls {fc} (3 per correction), retries {fr}: '
                    f'{fr / (3 * J):.1%} of the velocity roundings widened; poisson {prof.get("poisson")}; phi {prof.get("phi")}')
            else:
                A = fc - J      # component re-roundings after a failed shared check
                out(f'        {steps} steps, {J} corrections; fused calls {fc}, retries {fr}: {A} velocity roundings '
                    f're-rounded = {A / (3 * J):.1%} of the {3 * J} velocity roundings ({A / J:.1%} per correction), '
                    f'{fr - A} further doublings; phi {prof.get("phi")}')
    for r in (16, 24):
        for sh, sp in (('base', 'sep'), ('L30', 'sep_L30')):
            if (r, sh) in res and (r, sp) in res:
                ca, cb = res[r, sh][0], res[r, sp][0]
                a = np.array(ca['run'])[np.array(ca['idx']) > 0]
                b = np.array(cb['run'])[np.array(cb['idx']) > 0]
                out(f'  r={r} shared ({sh}) vs separate ({sp}): median {np.median(a):.2e} vs {np.median(b):.2e}, '
                    f'95% {q(a, .95):.2e} vs {q(b, .95):.2e}, max {a.max():.2e} vs {b.max():.2e}')
    out()
    out('## test_joint_rounding (make check of the frozen binary, check.log)')
    p = os.path.join(S5, 'check.log')
    if os.path.exists(p):
        txt = open(p).read()
        i = txt.find('=== test_joint_rounding ===')
        if i >= 0:
            block = txt[i:].split('\n=== ')[0]
            for line in block.splitlines()[:30]:
                out('  ' + line)
    out()


def timings():
    out('## Timings (memprobe, Re=100 from rest, 30 steps, profile over steps 6-30; pinned to one core, 3 repeats)')
    out('  step = mean ms/step over the profiled steps (it includes the width-check retries; the median of memprobe does not)')
    res = {}
    for name in ('mp_joint_N1024_r16', 'mp_sep_N1024_r16', 'mp_of10_N1024_r16',
                 'mp_joint_N4096_r16', 'mp_of10_N4096_r16'):
        reps = sorted(glob.glob(os.path.join(S5, 'RA', name, 'rep*.log')))
        if not reps:
            out(f'  missing RA/{name}')
            continue
        meds, rounds, corrs, retr = [], [], [], []
        for p in reps:
            med, st, rp = parse_memprobe(p)
            if med is None:
                continue
            meds.append(med)
            rk = [k for k in st if k.startswith('corr') and 'rounding' in k]
            rounds.append(sum(st[k] for k in rk))
            corrs.append(sum(v for k, v in st.items() if k.startswith('corr')))
            retr.append({k: v for k, v in rp.items()})
        res[name] = (meds, rounds, corrs, retr)
        out(f'  {name}: ms/step (mean over steps 6-30) median of reps {np.median(meds):.2f} (reps {", ".join(f"{m:.2f}" for m in meds)}); '
            f'corrector {np.median(corrs):.2f} ms/step, of which roundings {np.median(rounds):.2f} '
            f'({", ".join(sorted(k for k in st if k.startswith("corr") and "rounding" in k))}); '
            f'rounding profile (calls/step, retries over 25 steps) {retr[0] if retr else {}}')
    if 'mp_joint_N1024_r16' in res and 'mp_sep_N1024_r16' in res:
        j, s = res['mp_joint_N1024_r16'], res['mp_sep_N1024_r16']
        out(f'  N=1024, r=16: separate/shared roundings of a correction {np.median(s[1]) / np.median(j[1]):.2f}x, '
            f'corrector {np.median(s[2]) / np.median(j[2]):.2f}x, step {np.median(s[0]) / np.median(j[0]):.2f}x')
    for N in (1024, 4096):
        a, b = res.get(f'mp_joint_N{N}_r16'), res.get(f'mp_of10_N{N}_r16')
        if a and b:
            out(f'  N={N}, r=16: oversampling 10 / 20 for the corrections: step {np.median(b[0]) / np.median(a[0]):.3f}x, '
                f'corrector {np.median(b[2]) / np.median(a[2]):.3f}x, roundings {np.median(b[1]) / np.median(a[1]):.3f}x')
    out()


# ---------------------------------------------------------------- 5: conditioning, figure
def conditioning():
    out('## Conditioning of the interpolatory projection, Re=100, N=32, r=8, T=10')
    tab, fom, summary, cores = parse_diag(runlog('RA/diag32_Re100_r8_T10'))
    t, ked, kef, rel = fom[:, 1], fom[:, 2], fom[:, 3], fom[:, 4]
    steps = int(tab[-1, 0])
    out(f'  diag: {steps} steps, {len(fom)} samples (every {int(fom[2, 0] - fom[1, 0])} steps); {summary}')
    out(f'  KE (FOM formula on both): max |rel. diff| {np.max(np.abs(rel)):.3%} over the run '
        f'(at t={t[np.argmax(np.abs(rel))]:.3f}), {np.max(np.abs(rel[t >= 1])):.3%} for t>=1; final {rel[-1]:+.3%} '
        f'(DLRA {ked[-1]:.6e}, FOM {kef[-1]:.6e})')
    qf = tab[:, 8:11]
    out(f'  Frobenius ||(S_k^T U_k)^-1||_F of u, per mode (diag, sampled): range [{qf.min():.2f}, {qf.max():.2f}]; '
        f'per mode ' + ', '.join(f'k={k}: [{qf[:, k].min():.2f}, {qf[:, k].max():.2f}]' for k in range(3)))
    c = read_csv(glob.glob(os.path.join(S5, 'RA', 'qf32_Re100_r8_T10', 'data', 'akwp_diag_*.csv'))[0])
    U = np.stack([c[f'normU{s}_{k}'] for k in range(3) for s in (1, 2)])
    V = np.stack([c[f'normV{s}_{k}'] for k in range(3) for s in (1, 2)])
    C = np.stack([c[f'comb{s}_{k}'] for k in range(3) for s in (1, 2)])
    K = np.stack([c[f'kappa{s}_{k}'] for k in range(3) for s in (1, 2)])
    tt = c['t']
    late = tt >= 1.0
    out(f'  akwp (every step, both stages, all components, max over the modes): {len(tt)} steps')
    out(f'    ||(S_k^T U_k)^-1||_2 in [{np.nanmin(U):.2f}, {np.nanmax(U):.2f}] ([{np.nanmin(U[:, late]):.2f}, {np.nanmax(U[:, late]):.2f}] after t=1)')
    out(f'    ||(V_k^T S_Vk)^-1||_2 in [{np.nanmin(V):.1f}, {np.nanmax(V):.1f}] ([{np.nanmin(V[:, late]):.1f}, {np.nanmax(V[:, late]):.1f}] after t=1)')
    out(f'    max_k product in [{np.nanmin(C):.1f}, {np.nanmax(C):.1f}]; kappa_Y in [{np.nanmin(K):.1f}, {np.nanmax(K):.1f}]')
    for k, nm in enumerate('uvw'):
        out(f'    {nm}: first [{np.nanmin(U[2*k:2*k+2]):.2f}, {np.nanmax(U[2*k:2*k+2]):.2f}], '
            f'second [{np.nanmin(V[2*k:2*k+2]):.1f}, {np.nanmax(V[2*k:2*k+2]):.1f}]')
    # drift: first and last unit of time
    for nm, A in (('first', U), ('second', V)):
        a = np.nanmax(A[:, (tt >= 1) & (tt < 2)])
        b = np.nanmax(A[:, tt >= 9])
        out(f'    {nm} family max over t in [1,2): {a:.2f}; over t in [9,10]: {b:.2f}')
    nk, rk = 32, 8
    bound = math.sqrt(nk - rk + 1) * math.sqrt(4 ** rk + 6 * rk - 1) / 3
    out(f'  QDEIM worst-case bound sqrt(N-r+1) sqrt(4^r+6r-1)/3 at N=32, r=8: {bound:.1f}')
    # core singular values at T=10 from the final dense rank-8 field
    fld = read_bin(os.path.join(S5, 'RA', 'qf32_Re100_r8_T10', 'data', 'akwp_dlra_Re100_N32_r8.bin'))
    out('  multilinear singular values of the final DLRA field (rank 8), log10(s_1/s_8) per mode (x lid-tangent, y spanwise, z lid-normal):')
    decay = {}
    for nm, X in zip('uvw', fld):
        row = []
        for k in range(3):
            Xk = np.moveaxis(X, k, 0).reshape(X.shape[k], -1)
            s = np.linalg.svd(Xk, compute_uv=False)
            row.append(math.log10(s[0] / s[7]))
            decay[nm, k] = (s[0] / s[7], s[8] / s[0] if len(s) > 8 else 0.0)
        out(f'    {nm}: ' + ', '.join(f'mode {k} {row[k]:.2f}' for k in range(3))
            + '  (s_9/s_1: ' + ', '.join(f'{decay[nm, k][1]:.1e}' for k in range(3)) + ')')
    if cores:
        out('  core slice norms (diag driver), log10(first/last):')
        for nm in 'uvw':
            out(f'    {nm}: ' + ', '.join(f'mode {k} {math.log10(cores[nm][k][0] / cores[nm][k][-1]):.2f}' for k in range(3)))
    # cross-check: same trajectory in diag and akwp
    for line in open(runlog('RA/qf32_Re100_r8_T10')):
        m = re.search(r'final KE=([\d.e+-]+)', line)
        if m:
            out(f'  akwp final KE {float(m.group(1)):.8e} (diag DLRA {ked[-1]:.8e})')
    out()
    return t, ked, kef, rel, tt, U, V, bound


def figure(t, ked, kef, rel, tt, U, V, bound):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, HERE)
    import paper_style as ps
    ps.apply()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=ps.size(2.25), layout='constrained')
    a1.plot(t, kef, '-', color=ps.FOM, label='FOM')
    a1.plot(t, ked, '--', color=ps.RANK_COLOR[8], label='DLRA, $r=8$')
    a1.set_xlabel('$t$')
    a1.set_ylabel('kinetic energy')
    a1.set_title('(a) kinetic energy')
    a1.set_xlim(0, 10)
    a1.set_ylim(0, 1.12 * max(kef.max(), ked.max()))
    a1.legend(loc='lower right')
    a2.plot(t[1:], 100 * rel[1:], '-', color=ps.RANK_COLOR[8], marker='s', markersize=2.2)
    a2.axhline(0, color=ps.GRAY, linewidth=0.6)
    a2.set_xlabel('$t$')
    a2.set_ylabel('DLRA $-$ FOM (% of FOM)')
    a2.set_title('(b) kinetic-energy difference')
    a2.set_xlim(0, 10)
    a2.set_ylim(-0.3, 0.3)
    for k, nm in enumerate('uvw'):
        col = ps.MODE_COLOR[k]
        a3.plot(tt, np.nanmax(U[2 * k:2 * k + 2], axis=0), '-', color=col, linewidth=0.7)
        a3.plot(tt, np.nanmax(V[2 * k:2 * k + 2], axis=0), '-', color=col, linewidth=0.7, alpha=0.55)
    a3.axhline(bound, color=ps.GRAY, linestyle=':', linewidth=0.8)
    a3.text(9.9, bound * 0.78, 'QDEIM bound, first family', ha='right', va='top', fontsize=7, color=ps.GRAY)
    a3.set_yscale('log')
    a3.set_ylim(1, 1e3)
    a3.set_xlim(0, 10)
    a3.set_xlabel('$t$')
    a3.set_ylabel('spectral norm')
    a3.set_title('(c) conditioning of the projection')
    a3.text(9.9, 6.6, r'$\|(S_k^\top U_k)^{-1}\|_2$', ha='right', va='bottom', fontsize=7.5)
    a3.text(9.9, 44, r'$\|(V_k^\top S_{V_k})^{-1}\|_2$', ha='right', va='bottom', fontsize=7.5)
    from matplotlib.lines import Line2D
    a3.legend([Line2D([], [], color=ps.MODE_COLOR[k]) for k in range(3)], ['$u$', '$v$', '$w$'],
              loc='lower left', ncol=3, columnspacing=0.8, handlelength=1.4)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, 'diagnostics.pdf'))
    fig.savefig(os.path.join(FIG, 'diagnostics.png'), dpi=200)
    plt.close(fig)
    out('  Figure: diagnostics.pdf (+ .png)')   # no machine path in the record
    out()


# ---------------------------------------------------------------- 6: central scheme
def central():
    out('## Sensitivity of the central scheme')
    out(f'  cell Reynolds number U h / nu: N=64, Re=1000: {1000 / 64:.1f}; N=32: {1000 / 32:.1f}')
    rows = []
    for line in open(runlog('RA/fomsens32_Re1000')):
        s = line.replace('|', ' ').split()
        if len(s) == 9:
            try:
                rows.append([float(x) for x in s])
            except ValueError:
                pass
    rows = np.array(rows)
    last = rows[-1]
    i25 = np.argmin(np.abs(rows[:, 0] - 0.25))
    out(f'  fomsens 32 1000 1e-10: perturbation at T={last[0]:.3f}: u {last[6]:.2e} v {last[7]:.2e} w {last[8]:.2e}; '
        f'at t={rows[i25, 0]:.3f}: u {rows[i25, 6]:.2e} v {rows[i25, 7]:.2e} w {rows[i25, 8]:.2e}; '
        f'max over the run: u {rows[:, 6].max():.2e} v {rows[:, 7].max():.2e} (t={rows[np.argmax(rows[:, 7]), 0]:.2f}) w {rows[:, 8].max():.2e}; '
        f'two implementations (A vs B) at T: {last[3]:.1e}/{last[4]:.1e}/{last[5]:.1e}')
    tab, fom, summary, _ = parse_diag(runlog('RA/diag64_Re1000_r8_T2'))
    rel = fom[:, 4]
    out(f'  diag 64 1000 8 2: {int(tab[-1, 0])} steps; KE (FOM formula) max |rel. diff| {np.max(np.abs(rel)):.3%} '
        f'(at t={fom[np.argmax(np.abs(rel)), 1]:.3f}), final {rel[-1]:+.3%}; {summary}')
    c = read_csv(glob.glob(os.path.join(S5, 'RA', 'div64_Re1000_r8_T2', 'data', 'akwp_diag_*.csv'))[0])
    out(f'  akwp dlra 64 8 1000, T=2 ({len(c["t"])} steps): after the second correction max|div| L/U max {np.nanmax(c["divmax_c2"]):.3f} '
        f'(median {np.nanmedian(c["divmax_c2"]):.3f}), max|div| h/U max {np.nanmax(c["divmax_c2"]) / 64:.2e}, '
        f'volume-weighted L2 max {np.nanmax(c["divl2_c2"]):.2e}; predictor max|div| max {np.nanmax(c["divmax_pred"]):.2f}, '
        f'L2 max {np.nanmax(c["divl2_pred"]):.2e}; after the first correction L2 max {np.nanmax(c["divl2_c1"]):.2e}')
    U = np.stack([c[f'normU{s}_{k}'] for k in range(3) for s in (1, 2)])
    V = np.stack([c[f'normV{s}_{k}'] for k in range(3) for s in (1, 2)])
    out(f'    same run: ||(S^T U)^-1||_2 in [{np.nanmin(U):.2f}, {np.nanmax(U):.2f}], ||(V^T S_V)^-1||_2 in [{np.nanmin(V):.1f}, {np.nanmax(V):.1f}]')
    out()


def main():
    out(f'# Appendix A numbers (plot_s5_appendix.py), data {S5}')
    out()
    quadrature_and_expsum()
    delta64()
    corr_terms()
    roundings()
    timings()
    f = conditioning()
    figure(*f)
    central()
    os.makedirs(NUM, exist_ok=True)
    with open(OUTTXT, 'w') as fh:
        fh.write('\n'.join(LINES) + '\n')
    print(f'wrote {OUTTXT}')


if __name__ == '__main__':
    main()
