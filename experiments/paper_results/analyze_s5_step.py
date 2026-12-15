#!/usr/bin/env python3
"""Step test of the fluctuation: group R9 of run_s5_campaign.sh (added 2026-12-07).

The Re=1000, N=64 interpolatory DLRA at ranks 16 and 24 is restarted from its
t=15 state of R2 with the step 0.3h/k, k = 1, 2, 4, 8, and run to t=23.  The
question (internal referee report of 2 December, M3(b)): does the fluctuation of
the rank-starved trajectory shrink with the step, or not?
  - It shrinks in proportion to the step: the fluctuation belongs to the time
    discretization, for example an explicit scheme chattering about a state of
    the Filippov solution on a switching set.
  - It does not change: it belongs to the projected dynamics (Section 2.4).

    python3 analyze_s5_step.py

Inputs (S5_STEP, default experiments/cavity3d/data/s5_step_2026-12-07, the run
directory of R9, which links bin/, R2/ and refs/ of the campaign s5_2026-12-02 so
that the campaign's frozen driver.log stays as it is):
  R9/step64_r{16,24}_k{1,2,4,8}   a snapshot per unit time (snapshot j is the
                                   state at t = 15 + j + 1) and akwp_diag csv
  R9/fomsync64_k8                 the FOM from the R2 start at k=8 to T=15
  refs/fomsync64                  the FOM at the default step, T=15: the
                                   reference of every error here (Section 5.3)
Output: s5_numbers/step.md.  Metrics as in plot_s5_price.py: relative L2 error
per component and of the whole velocity against the reference, and the change
of the whole velocity over one unit of time.
"""
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import plot_s5_price as P  # noqa: E402  (read_bin, errs, change, snaps, diag)

P.S5 = os.environ.get('S5_STEP', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 's5_step_2026-12-07'))

KS = (1, 2, 4, 8)
RANKS = (16, 24)
T0 = 15                       # the restart time
BAND = range(16, 24)          # t = 16 ... 23, as the Filippov checks of Section 5.3
NUM = os.path.join(os.environ.get('S5_NUMBERS', os.path.join(HERE, 's5_numbers')), 'step.md')
REF = os.path.join(P.S5, 'refs', 'fomsync64', 'data', 'akwp_fom_Re1000_N64.bin')


def run(r, k):
    return f'R9/step64_r{r}_k{k}'


def done(name):
    return os.path.exists(os.path.join(P.S5, name, 'DONE'))


def log_dt(name):
    txt = open(os.path.join(P.S5, name, os.path.basename(name) + '.log'), errors='replace').read()
    m = re.search(r'\bdt=([0-9.eE+-]+)', txt)
    return float(m.group(1)) if m else math.nan


def series(name, ref):
    """{t: errors (+ 'change' from t-1)} and {t: snapshot path}, absolute t."""
    S = P.snaps(name)
    out, paths, prev = {}, {}, None
    for t in sorted(S):
        F = P.read_bin(S[t])
        e = P.errs(F, ref)
        if prev is not None:
            e['change'] = P.change(F, prev)
        out[t + T0], paths[t + T0], prev = e, S[t], F
    return out, paths


def selections(name):
    """mean selection changes per step (both stages, all modes and components)
    and the largest kappa_Y, over t = 16 ... 23"""
    D = [x for x in P.diag(name) if BAND.start <= x['t'] + T0 <= BAND.stop - 1]
    if not D:
        return math.nan, math.nan
    sw = [sum(x[f'swV{s}_{c}'] + x[f'swU{s}_{c}'] for s in (1, 2) for c in range(3)) for x in D]
    kap = [max(x[f'kappa{s}_{c}'] for s in (1, 2) for c in range(3)) for x in D]
    return float(np.mean(sw)), float(max(kap))


def rng(v, f='.2e'):
    v = [x for x in v if x == x]
    return '---' if not v else f'{min(v):{f}}--{max(v):{f}}'


def main():
    if not os.path.exists(REF):
        sys.exit(f'{REF} missing: set S5_STEP to the run directory of R9')
    ref = P.read_bin(REF)
    L = ['# Step test of the fluctuation (group R9, analyze_s5_step.py)', '',
         'Re=1000, N=64, interpolatory DLRA restarted from its t=15 state of R2 with the step 0.3h/k;',
         f'errors against the FOM at T=15 (refs/fomsync64), states t = {BAND.start}..{BAND.stop - 1}.', '',
         '| r | k | dt | u error | v error | change per unit time | median change | selection changes per step | per unit time | max kappa |',
         '|---|---|---|---|---|---|---|---|---|---|']
    med, snaps = {}, {}
    for r in RANKS:
        for k in KS:
            name = run(r, k)
            if not done(name):
                L.append(f'| {r} | {k} | not run | | | | | | | |')
                continue
            dt = log_dt(name)
            ser, paths = series(name, ref)
            snaps[r, k] = paths
            b = [ser[t] for t in BAND if t in ser]
            ch = [x['change'] for x in b if 'change' in x]
            med[r, k] = float(np.median(ch)) if ch else math.nan
            sw, kap = selections(name)
            L.append(f"| {r} | {k} | {dt:.4e} | {rng([x['u'] for x in b])} | {rng([x['v'] for x in b])} "
                     f"| {rng(ch)} | {med[r, k]:.2e} | {sw:.1f} | {sw / dt:.0f} | {kap:.0f} |")
    L += ['', 'For comparison: the FOM drifts by 2.5e-05 per unit time (start to T=15, Section 5.3).', '',
          '## Dependence on the step', '',
          'Local exponent p of the median change per unit time, change(k) / change(2k) = 2^p:',
          'p near 1: the fluctuation shrinks with the step; p near 0: it does not depend on it.', '']
    for r in RANKS:
        e = []
        for k in KS[:-1]:
            a, b = med.get((r, k)), med.get((r, 2 * k))
            if a and b and a == a and b == b:
                e.append(f'k={k}->{2 * k}: p={math.log2(a / b):.2f}')
        L.append(f'- rank {r}: ' + (', '.join(e) if e else 'not available'))
    L += ['', '## Run against run at the same time (whole velocity, relative to the finer step)', '',
          'If the trajectories converge in the step, these differences fall with k; if the',
          'fluctuation is chaotic, they stay at the size of the fluctuation.', '']
    for r in RANKS:
        for k in KS[:-1]:
            if (r, k) in snaps and (r, 2 * k) in snaps:
                d = [P.change(P.read_bin(snaps[r, k][t]), P.read_bin(snaps[r, 2 * k][t]))
                     for t in BAND if t in snaps[r, k] and t in snaps[r, 2 * k]]
                L.append(f'- rank {r}, k={k} against k={2 * k}: {rng(d)} (median {np.median(d):.2e})')
    L += ['', '## The reference', '']
    fk = os.path.join(P.S5, 'R9', 'fomsync64_k8', 'data', 'akwp_fom_Re1000_N64.bin')
    if done('R9/fomsync64_k8') and os.path.exists(fk):
        e = P.errs(P.read_bin(fk), ref)
        L.append(f"FOM at T=15 with k=8 against the default step: u {e['u']:.2e}, v {e['v']:.2e}, "
                 f"all {e['all']:.2e}")
    else:
        L.append('R9/fomsync64_k8 not run')
    os.makedirs(os.path.dirname(NUM), exist_ok=True)
    open(NUM, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
