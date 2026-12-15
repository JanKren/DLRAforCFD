#!/usr/bin/env python3
"""Section 5.5 beyond the FOM: group R8 of the s5 campaign (run_s5_fine.sh).

Reads the akfine runs (N = 512, 1024; ranks 24, 32, 48; from the steady N=256 FOM)
and the scaling probe, and writes s5_numbers/fine.md.  Protocol of the Section 5
review (13 December 2026): a Tucker snapshot every 0.25 time unit (snapshot k at
t = 0.25 (k+1), the time in its header), sampled over t = 10-17 (29 states); a
run is reported by its TIME MEAN over the window and the RMS FLUCTUATION about it,
both from the Gram matrix of the 29 Tucker states (no field is formed):
  - centreline errors against Albensoeder & Kuhlmann of the time mean (the mean
    of the centrelines) and their range over the states, next to the FOM's;
  - the whole-field difference between runs: of their time means and of their
    states at the same time; and the change per unit time of each run;
  - kinetic energy against the FOM sequence N = 128, 192, 256 (same formula)
    and its Richardson extrapolation;
  - L2 divergence (from the run's .tsv) and, for the last snapshot, the maximum
    divergence and its cell, by streaming x-slices of the Tucker divergence;
  - cost per unit simulated time (time phase: median of the repeats' ms/step
    divided by the step dt that each timing log prints, so the runs at the
    reduced step take 2 (N=512) or 4 (N=1024) times the steps per unit time of
    dt = 0.3 h) and resident memory; the FOM cost per unit time is extrapolated
    from the measured N = 256 value as N^4 log N (stated as an estimate);
  - the probe: time and memory of one step at rank 16, N = 512 ... 524288.

Inputs: S5_FINE (default experiments/cavity3d/data/s5_fine_2026-12-13), S5_FOM_ARCHIVE
or REF (Jan's continuation archive), S5_NUMBERS (output folder, default s5_numbers/).
Nothing here forms an array of the size of the fine grids.
"""
import glob
import math
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from analyze_track_a import load_ak, rel_l2   # noqa: E402
from analyze_akwp import read_profiles         # noqa: E402

# the FOM fields of Jan's continuation archive: S5_FOM_ARCHIVE (as reproduce_paper.py
# sets it) or REF (as run_s5_campaign.sh names the continuation folder)
_ARCH = os.environ.get('S5_FOM_ARCHIVE', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 'ref_re1000_2026-12-02',
                                                       'dlra_re1000_fields_2026-12-02'))
REF = os.environ.get('REF', os.path.join(_ARCH, 'track_n_continuation_2026-09-24'))
NUM = os.path.join(os.environ.get('S5_NUMBERS', os.path.join(HERE, 's5_numbers')), 'fine.md')
# R8 has its own output directory (run_s5_fine.sh), so that its frozen binary
# never mixes with the campaign's OUT/bin
FINE = os.environ.get('S5_FINE', os.path.join(REPO, 'experiments', 'cavity3d', 'data', 's5_fine_2026-12-13'))
R8 = os.path.join(FINE, 'R8')
# The time phase of R8, repeated on 2026-12-15 on an idle machine (the first overlapped other
# use of the computer): S5_FINE_TIME, default the fine-grid directory itself
R8_TIME = os.path.join(os.environ.get('S5_FINE_TIME', FINE), 'R8')
RE = 1000
GRIDS = (512, 1024)
# Runs (N, r, step): step 'c' is the convective step dt = 0.3 h of the first runs
# (|h nu lambda| = 3.6 N/Re: 1.84 at N=512, 3.69 at 1024); step 'p' keeps |h nu
# lambda| at its N=256 value 0.92 (PAR=0.0768: dt = 0.15 h at N=512, 0.075 h at
# 1024).  Rank 48 at N=512 with the convective step was added after ranks 24 and
# 32 had kept moving by 1-1.5% per unit time; the step test (diag: N=512, r=24,
# dt = 0.15 h to T=8) then showed that the step, not the rank, causes it.
# Step 'h' (added 2026-12-13, Section 5 review): N=1024, r=24 at |h nu lambda| = 1.84
# (PAR=0.1536, dt = 0.15 h), half the convective step: does the step have to shrink
# like dx^2 (0.92 at N=1024), or is half the convective step enough, as at N=512?
STEP = {'c': ('', 'dt=0.3h'), 'p': ('_par0.0768', '|h nu lambda|=0.92'), 'h': ('_par0.1536', '|h nu lambda|=1.84')}
PARF = {'c': None, 'p': 0.0768, 'h': 0.1536}
RUNS = ((512, 24, 'c'), (512, 32, 'c'), (512, 48, 'c'), (1024, 24, 'c'), (1024, 32, 'c'),
        (512, 24, 'p'), (512, 32, 'p'), (1024, 24, 'p'), (1024, 24, 'h'))
PAIRS = (((512, 24, 'c'), (512, 32, 'c')), ((512, 24, 'c'), (512, 48, 'c')),
         ((512, 32, 'c'), (512, 48, 'c')), ((1024, 24, 'c'), (1024, 32, 'c')),
         ((512, 24, 'p'), (512, 32, 'p')),
         ((512, 24, 'c'), (512, 24, 'p')), ((1024, 24, 'c'), (1024, 24, 'p')),
         ((1024, 24, 'h'), (1024, 24, 'p')), ((1024, 24, 'c'), (1024, 24, 'h')),
         ((512, 32, 'c'), (512, 32, 'p')), ((512, 48, 'c'), (512, 32, 'p')))


def rundir(key):
    N, r, st = key
    return os.path.join(R8, f'n{N}_r{r}{STEP[st][0]}')


def label(key):
    N, r, st = key
    return f'N={N} r={r} {STEP[st][1]}'


T0, T1, TOL = 10.0, 17.0, 0.02   # the window: 29 states, t = 10-17 (as at N = 256)


def in_band(t):
    return T0 - TOL <= t <= T1 + TOL


# ------------------------------------------------------------------ Tucker I/O
def read_tk(path):
    """Snapshot of akfine: header int[4] {N, Re, r, k}, double t, then u, v, w, p."""
    with open(path, 'rb') as f:
        N, Re, r, k = struct.unpack('4i', f.read(16))
        t, = struct.unpack('d', f.read(8))
        out = []
        for _ in range(4):
            n = struct.unpack('3i', f.read(12))
            rr = struct.unpack('3i', f.read(12))
            core = np.frombuffer(f.read(8 * rr[0] * rr[1] * rr[2]), dtype='<f8')
            core = core.reshape(rr, order='F')
            U = [np.frombuffer(f.read(8 * n[d] * rr[d]), dtype='<f8').reshape((n[d], rr[d]), order='F')
                 for d in range(3)]
            out.append((core, U))
    return dict(N=N, t=t, k=k, u=out[0], v=out[1], w=out[2], p=out[3])


def inner(A, B):
    """<A, B> of two Tucker tensors of the same shape."""
    (CA, UA), (CB, UB) = A, B
    G = [UA[d].T @ UB[d] for d in range(3)]
    T = np.einsum('def,ad->aef', CB, G[0])
    T = np.einsum('aef,be->abf', T, G[1])
    T = np.einsum('abf,cf->abc', T, G[2])
    return float(np.sum(CA * T))


def rel_diff(A, B):
    """||A - B|| / ||B||, from inner products (fine for differences above ~1e-6)."""
    aa, bb, ab = inner(A, A), inner(B, B), inner(A, B)
    return math.sqrt(max(aa + bb - 2 * ab, 0.0) / bb), aa + bb - 2 * ab, bb


def orth(A):
    """the same Tucker tensor with orthonormal factors (QR of each factor)."""
    C, U = A
    Q, R = zip(*[np.linalg.qr(u) for u in U])
    return np.einsum('abc,ia,jb,kc->ijk', C, *R, optimize=True), list(Q)


def hosvd_trunc(A, r):
    """HOSVD truncation to rank r per mode of a Tucker tensor with orthonormal factors."""
    C, U = A
    W = [np.linalg.svd(np.moveaxis(C, d, 0).reshape(C.shape[d], -1), full_matrices=False)[0][:, :r]
         for d in range(3)]
    return np.einsum('abc,ai,bj,ck->ijk', C, *W, optimize=True), [U[d] @ W[d] for d in range(3)]


def tucker_svals(A):
    """singular values of the three mode unfoldings (orthonormal factors: those of the
    core), each relative to its largest."""
    C = A[0]
    out = []
    for d in range(3):
        s = np.linalg.svd(np.moveaxis(C, d, 0).reshape(C.shape[d], -1), compute_uv=False)
        out.append(s / s[0])
    return out


def dense_svals(a):
    """the same for a dense array, from the Gram matrix of each unfolding."""
    out = []
    for d in range(3):
        M = np.moveaxis(a, d, 0).reshape(a.shape[d], -1)
        w = np.sort(np.linalg.eigvalsh(M @ M.T))[::-1].clip(0)
        out.append(np.sqrt(w / w[0]))
    return out


def max_divergence(s):
    """max |D_h u| over the cells and its cell, streaming x-slices (N^2 per slice)."""
    N = s['N']
    h = 1.0 / N
    terms = []
    for c, key in enumerate('uvw'):
        C, U = s[key]
        U = [u.copy() for u in U]
        F = U[c]                                    # faces (N-1) -> cells (N)
        D = np.zeros((N, F.shape[1]))
        D[:-1] += F
        D[1:] -= F
        U[c] = D / h
        terms.append((C, U))
    best, where = 0.0, None
    for i in range(N):
        sl = np.zeros((N, N))
        for C, U in terms:
            M = np.einsum('a,abc->bc', U[0][i], C)
            sl += U[1] @ M @ U[2].T
        j, k = np.unravel_index(np.argmax(np.abs(sl)), sl.shape)
        if abs(sl[j, k]) > best:
            best, where = abs(sl[j, k]), (i, j, k)
    return best, where


# ------------------------------------------------------------------ FOM fields
def read_bin(path):
    with open(path, 'rb') as f:
        N, Re, _, _ = struct.unpack('4i', f.read(16))
        comps = []
        for c in range(3):
            n, = struct.unpack('Q', f.read(8))
            a = np.frombuffer(f.read(8 * n), dtype='<f8')
            shape = tuple(N - (d == c) for d in range(3))
            comps.append(a.reshape(shape))
    return N, comps


def ke_dense(N, comps):
    """FOMSolver::kinetic_energy: cell-centre averages of the faces, walls zero."""
    s = 0.0
    for c, a in enumerate(comps):
        pad = [(0, 0)] * 3
        pad[c] = (1, 1)
        b = np.pad(a, pad)
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[c] = slice(0, N)
        sl1[c] = slice(1, N + 1)
        m = 0.5 * (b[tuple(sl0)] + b[tuple(sl1)])
        s += float(np.sum(m * m))
    return 0.5 * s / N ** 3


def ke_tucker(s):
    h = 1.0 / s['N']
    tot = 0.0
    for c, key in enumerate('uvw'):
        C, U = s[key]
        U = [u for u in U]
        F = U[c]
        A = np.zeros((F.shape[0] + 1, F.shape[1]))
        A[:-1] += 0.5 * F
        A[1:] += 0.5 * F
        U = list(U)
        U[c] = A
        tot += inner((C, U), (C, U))
    return 0.5 * tot * h ** 3


# ------------------------------------------------------------------ helpers
def read_tsv(path):
    rows = []
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        x = line.split()
        rows.append(dict(k=int(x[0]), t=float(x[1]), ke=float(x[2]), div=float(x[3]),
                         ms=float(x[4]), rss=float(x[5]), ranks=list(map(int, x[6:18]))))
    return rows


def timed_ms(d):
    """(median ms/step, min, max, repeats, dt) of a time-phase directory; dt is
    the step its logs print (all repeats must agree)."""
    vals, dts = [], set()
    for lg in sorted(glob.glob(os.path.join(d, 'rep*.log'))):
        txt = open(lg, errors='replace').read()
        m = re.search(r'stepping wall time [\d.]+ s \(([\d.]+) ms/step', txt)
        if m:
            vals.append(float(m.group(1)))
            dts.add(float(re.search(r'\bdt=([\d.eE+-]+)', txt).group(1)))
    if not vals:
        return None
    assert len(dts) == 1, (d, dts)
    return float(np.median(vals)), min(vals), max(vals), len(vals), dts.pop()


class Run:
    """The sampled states of one R8 run: paths, times, Gram matrix of the velocity
    (per component), centreline profiles."""
    def __init__(self, key):
        self.key = key
        N, r = key[0], key[1]
        d = os.path.join(rundir(key), 'data')
        # one state per sample time 0.25 k: akfine also writes the state one step
        # after its last snapshot, of which the one closer to t = 17 is kept
        best = {}
        for p in glob.glob(os.path.join(d, f'akfine_Re{RE}_N{N}_r{r}_snap*.tk')):
            with open(p, 'rb') as f:
                f.read(16)
                t, = struct.unpack('d', f.read(8))
            if in_band(t):
                q = round(4 * t)
                if q not in best or abs(t - q / 4) < abs(best[q][0] - q / 4):
                    best[q] = (t, p)
        self.states = sorted(best.values())
        self.t = [t for t, _ in self.states]
        self._tk = {}
        self._gram = None

    def tk(self, i):
        if i not in self._tk:
            if len(self._tk) > 64:
                self._tk.pop(next(iter(self._tk)))
            self._tk[i] = read_tk(self.states[i][1])
        return self._tk[i]

    def gram(self):
        """G[c][i, j] = <X_i, X_j> for the velocity components c = u, v, w."""
        if self._gram is None:
            n = len(self.states)
            G = np.zeros((3, n, n))
            for i in range(n):
                for j in range(i, n):
                    a, b = self.tk(i), self.tk(j)
                    for c, key in enumerate('uvw'):
                        G[c, i, j] = G[c, j, i] = inner(a[key], b[key])
            self._gram = G
        return self._gram

    def profiles(self):
        out = []
        for t, p in self.states:
            u, w = read_profiles(p.replace('.tk', '.csv'), dlra=True)
            out.append((t, u, w))
        return out


def cross(A, B):
    """C[c][i, j] = <A_i, B_j>"""
    C = np.zeros((3, len(A.states), len(B.states)))
    for i in range(len(A.states)):
        for j in range(len(B.states)):
            a, b = A.tk(i), B.tk(j)
            for c, key in enumerate('uvw'):
                C[c, i, j] = inner(a[key], b[key])
    return C


def mean_rms(G):
    """|Xbar|^2 and the rms fluctuation about Xbar relative to |Xbar|, per component
    and whole: mean_t |X_t - Xbar|^2 = mean_t G_tt - mean_st G_st."""
    n = G.shape[1]
    mm = G.sum(axis=(1, 2)) / n ** 2
    var = np.maximum(np.trace(G, axis1=1, axis2=2) / n - mm, 0.0)
    return mm, [math.sqrt(v / m) for v, m in zip(var, mm)] + [math.sqrt(var.sum() / mm.sum())]


def mean_diff(A, B):
    """|Abar - Bbar| / |Bbar| per component and whole, from the Gram matrices."""
    GA, GB, C = A.gram(), B.gram(), cross(A, B)
    na, nb = GA.shape[1], GB.shape[1]
    aa, bb = GA.sum(axis=(1, 2)) / na ** 2, GB.sum(axis=(1, 2)) / nb ** 2
    ab = C.sum(axis=(1, 2)) / (na * nb)
    d = np.maximum(aa + bb - 2 * ab, 0.0)
    return [math.sqrt(x / y) for x, y in zip(d, bb)] + [math.sqrt(d.sum() / bb.sum())], C


def fom256_cost():
    """The measured cost of the FOM per unit simulated time at N=256 (median ms/step
    of the 24-step akwp repetitions, plot_s5_scaling.py) x N / 0.3 / 1000."""
    try:
        import plot_s5_scaling as S
        a = S.arm('ak_fom_N256')
        if a:
            return a['ms'] * 256 / 0.3 / 1000.0
    except Exception as e:          # noqa: BLE001
        print(f'fom256_cost: {e}')
    return 2601.7                   # the value of the 2 December campaign


def main():
    ak_u, ak_w = load_ak()
    L = ['# Section 5.5 beyond the FOM (group R8, run_s5_fine.sh)', '',
         f'Produced by experiments/paper_results/analyze_s5_fine.py from {os.path.relpath(R8, REPO) if os.path.abspath(R8).startswith(REPO + os.sep) else os.path.join(os.path.basename(FINE), "R8")}.', '',
         'Steps: dt=0.3h is the convective step (|h nu lambda| = 1.84 at N=512, 3.69 at N=1024); '
         '|h nu lambda|=0.92 is its N=256 value (dt = 0.15 h at N=512, 0.075 h at N=1024); '
         '|h nu lambda|=1.84 at N=1024 is dt = 0.15 h (added 2026-12-13).', '',
         'Window t = 10-17, 29 states per run (a Tucker snapshot every 0.25).  Time mean and rms '
         'fluctuation from the Gram matrix of the states; centreline of the time mean = mean of the '
         'centrelines.', '']

    def rng(v, f='.3f'):
        v = list(v)
        return f'{min(v):{f}}--{max(v):{f}}' if v else '--'

    runs = {key: Run(key) for key in RUNS if os.path.isdir(rundir(key))}
    for key, R in runs.items():
        if len(R.states) != 29:
            print(f'WARNING {label(key)}: {len(R.states)} states in t = 10-17', flush=True)

    # per run: A&K of the time mean, rms, change per unit time, KE, divergence
    L += ['## Summary over the window t = 10-17', '',
          '| N | r | step | states | u(z) vs A&K: mean (states) | w(x) vs A&K: mean (states) '
          '| rms fluctuation all / v (%) | change per unit time (%) | div L2 | KE mean |',
          '|---|---|---|---|---|---|---|---|---|---|']
    summ = {}
    for key, R in runs.items():
        N, r, st = key
        prof = R.profiles()
        eu = [100 * rel_l2(u, ak_u) for _, u, _ in prof]
        ew = [100 * rel_l2(w, ak_w) for _, _, w in prof]
        mu = 100 * rel_l2(np.mean([u for _, u, _ in prof], axis=0), ak_u)
        mw = 100 * rel_l2(np.mean([w for _, _, w in prof], axis=0), ak_w)
        G = R.gram()
        mm, rms = mean_rms(G)
        # change per unit time: states one unit (four samples) apart
        ch = []
        for i in range(4, len(R.states)):
            if abs(R.t[i] - R.t[i - 4] - 1) < 2 * TOL:
                dd = sum(G[c, i, i] + G[c, i - 4, i - 4] - 2 * G[c, i, i - 4] for c in range(3))
                ch.append(100 * math.sqrt(max(dd, 0) / sum(G[c, i, i] for c in range(3))))
        tsv = os.path.join(rundir(key), 'data', f'akfine_Re{RE}_N{N}_r{r}.tsv')
        ks = {int(re.search(r'_snap(\d+)\.tk$', p).group(1)) for _, p in R.states}
        rows = [x for x in read_tsv(tsv) if x['k'] in ks] if os.path.exists(tsv) else []
        summ[key] = dict(eu=eu, ew=ew, mu=mu, mw=mw, rms=rms, ch=ch, rows=rows)
        L.append(f'| {N} | {r} | {STEP[st][1]} | {len(R.states)} | {mu:.3f} ({rng(eu)}) | {mw:.3f} ({rng(ew)}) '
                 f'| {100 * rms[3]:.3f} / {100 * rms[1]:.3f} | {rng(ch, ".2f")} '
                 f'| {rng([x["div"] for x in rows], ".2g")} '
                 f'| {np.mean([x["ke"] for x in rows]) if rows else float("nan"):.6e} |')
    L += ['', 'rms fluctuation per component u / v / w / all (%):', '']
    for key in runs:
        L.append(f'- {label(key)}: ' + ' / '.join(f'{100 * x:.3f}' for x in summ[key]['rms']))
    L += ['', '## Per state, t: u(z)/w(x) against A&K (%), every unit of time', '']
    for key, R in runs.items():
        S = summ[key]
        L.append(f'- {label(key)}: ' + ', '.join(f'{t:.2f}: {a:.2f}/{b:.2f}' for t, a, b in zip(R.t, S['eu'], S['ew'])
                                                if abs(t - round(t)) < TOL))
    L += ['', '## Change per unit time, whole field (%): ||Y(t) - Y(t-1)|| / ||Y(t)||, t = 11-17', '']
    for key, R in runs.items():
        L.append(f'- {label(key)}: ' + ', '.join(f'{x:.2f}' for x in summ[key]['ch'][::4]))

    # run against run: time means, and states at the same time
    L += ['', '## Run against run, whole field (%), relative to the second run', '',
          '| first | second | time means: u / v / w / all | states at the same time: all (v) |',
          '|---|---|---|---|']
    for ka, kb in PAIRS:
        if ka not in runs or kb not in runs:
            continue
        A, B = runs[ka], runs[kb]
        dm, C = mean_diff(A, B)
        GA, GB = A.gram(), B.gram()
        per, perv = [], []
        for i, t in enumerate(A.t):
            j = int(np.argmin([abs(t - x) for x in B.t]))
            if abs(B.t[j] - t) > 2 * TOL:
                continue
            d = [GA[c, i, i] + GB[c, j, j] - 2 * C[c, i, j] for c in range(3)]
            n = [GB[c, j, j] for c in range(3)]
            per.append(100 * math.sqrt(max(sum(d), 0) / sum(n)))
            perv.append(100 * math.sqrt(max(d[1], 0) / n[1]))
        L.append(f'| {label(ka)} | {label(kb)} | ' + ' / '.join(f'{100 * x:.3f}' for x in dm)
                 + f' | {rng(per, ".2f")} ({rng(perv, ".2f")}) |')
    L += ['', 'For comparison at N=256: see re1000_tables.txt (rank 24 and 16 against the same-grid FOM).', '']

    # where ranks 24 and 32 differ at N=512, |h nu lambda| = 0.92: in the leading
    # modes (rank 32 truncated to rank 24 is as far from rank 24) or in the eight
    # added ones; and the trailing singular values of the runs against the FOM's
    k24, k32, k48 = (512, 24, 'p'), (512, 32, 'p'), (512, 48, 'c')
    if k24 in runs and k32 in runs and os.environ.get('S5_FINE_MODES', '1') == '1':
        A, B = runs[k32], runs[k24]
        L += ['## Where ranks 24 and 32 differ (N=512, |h nu lambda|=0.92, t = 10-17)', '',
              'T24 = HOSVD truncation to rank 24 per mode.  Singular values: of the mode unfoldings, '
              'relative to the largest, the largest of the three modes; per component u / v / w, '
              'ranges over the sampled states (every unit of time).', '']
        dif = []
        tails = {k24: {}, k32: {}, k48: {}}
        for i, t in enumerate(A.t):
            if abs(t - round(t)) > TOL:
                continue
            j = int(np.argmin([abs(t - x) for x in B.t]))
            a, b = A.tk(i), B.tk(j)
            dd = dt = bt = na = nb = 0.0
            for c in 'uvw':
                X, Y = orth(a[c]), orth(b[c])
                T = hosvd_trunc(X, 24)
                aa, bb, tt = inner(X, X), inner(Y, Y), inner(T, T)
                na += aa; nb += bb
                dd += max(aa + bb - 2 * inner(X, Y), 0.0)
                dt += max(tt + bb - 2 * inner(T, Y), 0.0)
                bt += max(aa - tt, 0.0)
            dif.append((100 * math.sqrt(dd / nb), 100 * math.sqrt(dt / nb), 100 * math.sqrt(bt / na)))
        for key in tails:
            if key not in runs:
                continue
            R = runs[key]
            for i, t in enumerate(R.t):
                if abs(t - round(t)) > TOL:
                    continue
                s = R.tk(i)
                for c in 'uvw':
                    sv = tucker_svals(orth(s[c]))
                    r = len(sv[0])
                    for j in (24, 28, 32, 48):
                        if j <= r:
                            tails[key].setdefault((c, j), []).append(max(x[j - 1] for x in sv))
        L += [f'- rank 32 against rank 24, states at the same time: {rng([x[0] for x in dif])}%; its truncation '
              f'T24 against rank 24: {rng([x[1] for x in dif])}%; rank 32 beyond T24: {rng([x[2] for x in dif])}% '
              f'of rank 32 ({len(dif)} states)']
        for key in tails:
            js = sorted({j for _, j in tails[key]})
            if js:
                L.append(f'- {label(key)}, singular value ' + '; '.join(
                    f'{j}: ' + ' / '.join(rng(tails[key][c, j], '.1e') for c in 'uvw') for j in js))
        for N, sub in ((128, 'seq128_T20'), (192, 'seq192_T20'), (256, 'seq256_T10')):
            p = os.path.join(REF, sub, 'data', f'akwp_fom_Re{RE}_N{N}.bin')
            if os.path.exists(p):
                _, comps = read_bin(p)
                sv = [dense_svals(a) for a in comps]
                L.append(f'- FOM N={N} (steady), singular value ' + '; '.join(
                    f'{j}: ' + ' / '.join(f'{max(x[j - 1] for x in s):.1e}' for s in sv)
                    for j in (24, 28, 32, 48)))
        L.append('')
    tsvs = {key: summ[key]['rows'] for key in runs}
    snaps = {key: {i: p for i, (t, p) in enumerate(runs[key].states)} for key in runs}

    # kinetic energy
    L += ['## Kinetic energy', '']
    fom_ke = {}
    for N, sub in ((128, 'seq128_T20'), (192, 'seq192_T20'), (256, 'seq256_T10')):
        p = os.path.join(REF, sub, 'data', f'akwp_fom_Re{RE}_N{N}.bin')
        if os.path.exists(p):
            n, comps = read_bin(p)
            fom_ke[N] = ke_dense(n, comps)
    for N, v in sorted(fom_ke.items()):
        L.append(f'- FOM N={N}: KE {v:.8e}')
    if len(fom_ke) == 3:
        (n1, k1), (n2, k2), (n3, k3) = sorted(fom_ke.items())
        # observed order from three non-uniformly spaced grids: solve k = a + b N^-p
        f = lambda p: (k1 - k2) / (n1 ** -p - n2 ** -p) - (k2 - k3) / (n2 ** -p - n3 ** -p)
        lo, hi = 0.5, 4.0
        if f(lo) * f(hi) < 0:
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
            p = 0.5 * (lo + hi)
        else:
            p = 2.0
        b = (k2 - k3) / (n2 ** -p - n3 ** -p)
        a = k3 - b * n3 ** -p
        L.append(f'- FOM fit KE(N) = a + b N^-p: p = {p:.2f}, a (N -> inf) = {a:.8e}; '
                 + ', '.join(f'fit at N={N}: {a + b * N ** -p:.8e}' for N in GRIDS))
    L.append('- DLRA: time mean of the KE over t = 10-17 (the .tsv of each run): ' + '; '.join(
        f'{label(k)} {np.mean([x["ke"] for x in tsvs[k]]):.8e}' for k in runs if tsvs[k]))
    L.append('')

    # divergence, memory
    L += ['## Divergence and memory', '',
          '| run | div L2 (t=10..17) | max div at the last state (cell) | resident MiB |',
          '|---|---|---|---|']
    for key in runs:
        rows = tsvs[key]
        if not rows:
            continue
        band = rows
        mx = ''
        if snaps[key] and os.environ.get('S5_FINE_MAXDIV', '1') == '1':
            s = read_tk(snaps[key][max(snaps[key])])
            v, where = max_divergence(s)
            mx = f'{v:.3g} at t={s["t"]:.2f}, cell {tuple(int(x) for x in where)}'
        allrows = read_tsv(os.path.join(rundir(key), 'data', f'akfine_Re{RE}_N{key[0]}_r{key[1]}.tsv'))
        L.append(f'| {label(key)} | {rng([x["div"] for x in band], ".3g")} | {mx} '
                 f'| {max(x["rss"] for x in allrows):.0f} |')
    L += ['', 'For comparison at N=256: re1000_tables.txt (divergence of the N=256 states).', '']

    # cost
    L += ['## Cost per unit simulated time', '']
    fom256 = fom256_cost()   # s per unit time, measured (Table 3, scaling.md)
    for N in GRIDS:
        est = fom256 * (N / 256) ** 4 * math.log(N) / math.log(256)
        L.append(f'- FOM N={N}: {est:.3g} s per unit time = {est / 86400:.2f} days (ESTIMATE, '
                 f'N^4 log N from the measured N=256 cost, its step dt = 0.3 h); its fields need about '
                 f'{4622 * (N / 256) ** 3 / 1024:.0f} GiB at the N=256 footprint per cell, '
                 f'the four fields alone {4 * 8 * N ** 3 / 2 ** 30:.0f} GiB')
        for key in [k for k in RUNS if k[0] == N]:
            st = key[2]
            rule = 0.3 / N if st == 'c' else min(0.3 / N, PARF[st] * RE / N ** 2)
            t = timed_ms(os.path.join(R8_TIME, f'time_n{N}_r{key[1]}{STEP[st][0]}'))
            if t:
                ms, lo, hi, n, dt = t   # dt from the logs, checked against the step rule
                assert abs(dt / rule - 1) < 1e-3, (key, dt, rule)
                L.append(f'- DLRA {label(key)}: {ms:.1f} ms/step [{lo:.1f}-{hi:.1f}, n={n}] '
                         f'-> {ms / dt / 1e3:.0f} s per unit time (dt = {dt:.4e})')
    L.append('')

    # probe
    L += ['## One step far beyond Figure 6 (scaling_probe, rank 16, Re=100)', '',
          '| N | cells | step (s) | resident MiB | peak MiB | four FOM fields |', '|---|---|---|---|---|---|']
    for p in sorted(glob.glob(os.path.join(R8, 'probe', 'N*.log')), key=lambda q: int(re.search(r'N(\d+)', q).group(1))):
        m = re.search(r'RESULT N=(\d+) r=\d+ setup_s=([\d.]+) step_s=([\d.]+) rss_mib=([\d.]+) peak_mib=([\d.]+)',
                      open(p, errors='replace').read())
        if m:
            N = int(m.group(1))
            L.append(f'| {N} | {float(N) ** 3:.2e} | {float(m.group(3)):.3f} | {float(m.group(4)):.0f} '
                     f'| {float(m.group(5)):.0f} | {4 * 8 * float(N) ** 3 / 2 ** 30:.3g} GiB |')
    os.makedirs(os.path.dirname(NUM), exist_ok=True)
    open(NUM, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
