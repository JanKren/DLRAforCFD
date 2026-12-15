#!/usr/bin/env python3
"""Re = 1000 accuracy floats of Section 5 from the campaign of 13 December 2026.

Writes (never runs a solver; it only reads saved fields and logs)
  paper/figures/centerline_re1000_ak.{pdf,png}                 Figure 7 (a-d)
  paper/figures/cavity_spatial[_row]_re1000_N192_r16.{pdf,png,json}  Figure 7 (e-g)
  s5_numbers/re1000_states.json   per-state and per-run metrics (cache)
  s5_numbers/re1000_tables.txt    the printed tables (also on stdout)

Protocol (Section 5 review, 13 December 2026; s5_states.py): every accuracy run
at Re = 1000 is sampled every 0.25 time unit over a window of seven units
(29 Tucker snapshots), and reported by the TIME MEAN of its velocity over the
window, the error of that mean, and the RMS FLUCTUATION about it; the single
states give the range (the bar on the figures).  Windows and references:

    run                       window   same-grid FOM (at the time of each state)
    R2/hosvd{64,96}_r{16,24}  15-22    refs/fomext{64,96}   (from the same start)
    R6/seq{128,192}_r{16,24}  20-27    refs/fomext{128,192}
    R6/seq256_r{16,24}        10-17    refs/fomext256
    R6/rest<N>_r{16,24}       50-57    steady FOM: track_n steady_p20 (N=64-128),
                                       the window mean of fomext<N> (N=192, 256)
    R2/df{64,96}_r24, R6/df128_r24  the orthogonal DLRA, one state at t=15 / 20
                                    (it settles), dense snapshots

The FOM writes its field at whole times; in between it is interpolated
linearly in time (it drifts by at most 1e-4 per unit).  The mean of the FOM over
the same sample times is the reference of a run's time mean.

Metrics
  * Whole-field error against the N=256 reference: the time mean of the N=256
    FOM over t = 10-17 (refs/fomext256), transferred to coarse grids by the
    4-point Lagrange interpolation of field_workprecision.py (wall values as data
    points, u = 1 on the lid).  Relative L2 over the interior MAC arrays per
    component and of the whole velocity, sqrt(sum_c |X_c-R_c|^2 / sum_c |R_c|^2).
  * Same-grid FOM: the same norm against the FOM at the same time (states) or
    against the FOM's mean over the same times (time mean).
  * RMS fluctuation: sqrt(mean_t |X_t - Xbar|^2) / |Xbar|, per component and whole.
  * Centreline: u(z) on the x-face i=N/2 and the y-cell j=N/2, w(x) on the
    z-face k=N/2 and j=N/2, linearly interpolated between the cell centres and
    the wall/lid values to the 17 stations of A&K (extract_u/w_centerline of
    benchmark_dlra.cpp).  Error: relative l2 over the stations against A&K, with
    z = 1/2 - x_AK, x = y_AK + 1/2, u = v_AK/Re, w = -u_AK/Re.  The centreline of
    the time mean is the mean of the centrelines.
  * Change per unit time: |X(t) - X(t-1)| / |X(t)| inside the window.
  * Divergence: MAC divergence of the stored field (wall-normal faces zero),
    volume-weighted L2 sqrt(h^3 sum div^2) and max |div|, in U_lid/L.

Inputs (read-only; environment variables override the defaults)
  S5_DATA         the campaign, default experiments/cavity3d/data/s5_2026-12-13
  S5_FOM_ARCHIVE  Jan's FOM archive (track_n_continuation_2026-09-24/steady_p20)
  S5_FINE         group R8 (run_s5_fine.sh), default .../s5_fine_2026-12-13:
                  R8/n<N>_r<r>_par0.0768/data/akfine_*.tk, Figure 7 (c, d)
  cavity/albensoeder_kuhlmann_2005/*.csv   A&K, Tables 5 and 6 (rigid, Lambda=1)
  S5_NUMBERS, S5_FIGDIR  output folders (default s5_numbers/, paper/figures/)

Run (on the analysis cores, one thread):
  nice -n 19 taskset -c 8-15 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
      python3 plot_s5_re1000.py [--no-figures] [--recompute]
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s5_states as SS  # noqa: E402

REPO = HERE.parents[1]
DATA = REPO / 'experiments/cavity3d/data'
S5 = Path(os.environ.get('S5_DATA', DATA / 's5_2026-12-13'))
ARCH = Path(os.environ.get('S5_FOM_ARCHIVE', DATA / 'ref_re1000_2026-12-02/dlra_re1000_fields_2026-12-02'))
TN = ARCH / 'track_n_continuation_2026-09-24'
AKDIR = HERE / 'cavity' / 'albensoeder_kuhlmann_2005'
OUT = Path(os.environ.get('S5_NUMBERS', HERE / 's5_numbers'))
FIGDIR = Path(os.environ.get('S5_FIGDIR', REPO / 'paper' / 'figures'))
# Group R8 (run_s5_fine.sh): the DLRA beyond the FOM, N = 512 and 1024, from the
# steady N=256 FOM refined factor by factor (akfine), at the step that keeps
# |h nu lambda| = 0.92 (directory suffix _par0.0768); window t = 10-17.
FINE = Path(os.environ.get('S5_FINE', DATA / 's5_fine_2026-12-13'))
FINE_GRIDS, FINE_RANKS, FINE_T0, FINE_SFX = (512, 1024), (24, 32), 10.0, '_par0.0768'
CACHE = OUT / 're1000_states.json'
GRIDS = (64, 96, 128, 192, 256)

# FOM references.  'ext<N>': the FOM through the window of grid N, from the same
# prepared state as the DLRA (campaign phase fomext); 'steady<N>': the steady FOM
# of track n (rest to T=30, +20 units), the reference of the runs from rest.
WIN0 = {64: 15.0, 96: 15.0, 128: 20.0, 192: 20.0, 256: 10.0}
FOM = {f'ext{N}': ('ext', N, WIN0[N]) for N in GRIDS}
FOM.update({f'steady{N}': ('file', N, TN / f'steady_p20/data/akwp_fom_Re1000_N{N}.bin') for N in (64, 96, 128)})
FOM_OF_GRID = {N: f'ext{N}' for N in GRIDS}   # the FOM of each grid: its window mean
REF = 'ext256'                                  # its mean over t = 10-17 is the reference
REST_FOM = {64: 'steady64', 96: 'steady96', 128: 'steady128', 192: 'ext192', 256: 'ext256'}
# old references, compared once (checks)
OLD = {'sync64': S5 / 'refs/fomsync64/data/akwp_fom_Re1000_N64.bin',
       'sync96': S5 / 'refs/fomsync96/data/akwp_fom_Re1000_N96.bin',
       'seq256_T10': TN / 'seq256_T10/data/akwp_fom_Re1000_N256.bin'}

# run -> (N, r, method, window start, same-grid FOM)
RUNS = {}
for _N in (64, 96):
    for _r in (16, 24):
        RUNS[f'R2/hosvd{_N}_r{_r}'] = (_N, _r, 'DLRA', 15.0, f'ext{_N}')
for _N in (128, 192, 256):
    for _r in (16, 24):
        RUNS[f'R6/seq{_N}_r{_r}'] = (_N, _r, 'DLRA', WIN0[_N], f'ext{_N}')
for _N in GRIDS:
    for _r in (16, 24):
        RUNS[f'R6/rest{_N}_r{_r}'] = (_N, _r, 'DLRA from rest', 50.0, REST_FOM[_N])
RUNS['R2/df64_r24'] = (64, 24, 'orthogonal DLRA', 15.0, 'ext64')
RUNS['R2/df96_r24'] = (96, 24, 'orthogonal DLRA', 15.0, 'ext96')
RUNS['R6/df128_r24'] = (128, 24, 'orthogonal DLRA', 20.0, 'ext128')

# The runs of Table 3 (the prepared starts) and of the from-rest comparison
TABLE = {
    'DLRA r=16': {N: (f'R2/hosvd{N}_r16' if N < 128 else f'R6/seq{N}_r16') for N in GRIDS},
    'DLRA r=24': {N: (f'R2/hosvd{N}_r24' if N < 128 else f'R6/seq{N}_r24') for N in GRIDS},
    'orthogonal DLRA r=24': {64: 'R2/df64_r24', 96: 'R2/df96_r24', 128: 'R6/df128_r24'},
}
# Figure 7 (a, b): the time-mean centrelines of rank 16 on three grids
FIG7_RUN = {64: 'R2/hosvd64_r16', 128: 'R6/seq128_r16', 256: 'R6/seq256_r16'}
# Figure 7 (e-g): N=192, r=16, the state at t=20 against the FOM at t=20
FIG8 = ('R6/seq192_r16', 20.0, 'ext192')

# A&K stations (benchmark_dlra.cpp, Ghia::y_coords / x_coords)
ZS = np.array([0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5000,
               0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0000])
XS = np.array([0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5000,
               0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000])


# ---------------------------------------------------------------- reading
read_field = SS.read_bin


def load_ak():
    """A&K (2005) Tables 5/6, rigid end walls, Lambda=1, in our frame (as
    analyze_track_a.load_ak): our z = 1/2 - x_AK, u = v_AK/Re; our x = y_AK + 1/2,
    w = -u_AK/Re.  Returned at ascending stations, which are ZS and XS."""
    import csv

    def col(fn, xc, vc):
        rows = list(csv.DictReader(open(AKDIR / fn)))
        return np.array([[float(r[xc]), float(r[vc])] for r in rows])
    t5 = col('albensoeder2005_table5_x_axis.csv', 'x', 'v_Re_rigid_L1')
    t6 = col('albensoeder2005_table6_y_axis.csv', 'y', 'u_Re_rigid_L1')
    z, u = 0.5 - t5[:, 0], t5[:, 1]
    x, w = t6[:, 0] + 0.5, -t6[:, 1]
    iz, ix = np.argsort(z), np.argsort(x)
    assert np.allclose(z[iz], ZS, atol=6e-5) and np.allclose(x[ix], XS, atol=6e-5)
    return u[iz], w[ix]


def dense_snapshot(run, t):
    """(t, path) of the dense snapshot of a run at time t (orthogonal DLRA runs:
    snapshot k at t = k+1, the time read from the run's log)."""
    d = S5 / run
    log = (d / f'{d.name}.log').read_text(errors='replace')
    N, r = RUNS[run][:2]
    for k, tt in re.findall(r'snapshot (\d+) at t=([0-9.]+)', log):
        if abs(float(tt) - t) < SS.TOL:
            return float(tt), d / 'data' / f'akwp_dlra_Re1000_N{N}_r{r}_snap{k}.bin'
    raise FileNotFoundError(f'{run}: no snapshot at t={t}')


def run_states(run):
    """[(t, path)] of the sampled states of a run."""
    N, r, method, t0, _ = RUNS[run]
    if method == 'orthogonal DLRA':
        return [dense_snapshot(run, t0)]
    st = SS.tk_states(S5 / run / 'data', t0, t0 + SS.WINDOW)
    if len(st) != 29:
        print(f'  WARNING {run}: {len(st)} states in t = {t0:g}-{t0 + SS.WINDOW:g} (29 expected)', flush=True)
    return st


def read_state(path):
    path = Path(path)
    if path.suffix == '.tk':
        return SS.read_dense_tk(path)[1]
    return read_field(path)[1]


# ---------------------------------------------------------------- metrics
def coords(N, face):
    """Interior coordinates plus the two wall points (field_workprecision.py)."""
    inner = np.arange(1, N) / N if face else (np.arange(N) + 0.5) / N
    return np.concatenate([[0.0], inner, [1.0]])


def lagrange_matrix(xf, xc, m=4):
    """Rows interpolate data at xf (sorted) to the points xc, m-point stencils
    (field_workprecision.py)."""
    M = np.zeros((len(xc), len(xf)))
    for i, x in enumerate(xc):
        j = int(np.searchsorted(xf, x))
        lo = min(max(j - m // 2, 0), len(xf) - m)
        idx = np.arange(lo, lo + m)
        for a in idx:
            w = 1.0
            for b in idx:
                if b != a:
                    w *= (x - xf[b]) / (xf[a] - xf[b])
            M[i, a] = w
    return M


def transfer(comp, c, Nf, Nc):
    """Fine interior component c (N=Nf) -> coarse interior points (N=Nc)
    (field_workprecision.py)."""
    pad = np.pad(comp, 1, mode='constant')
    if c == 0:                      # u: the lid z = 1 moves with U = 1
        pad[:, :, -1] = 1.0
    out = pad
    for ax in range(3):
        face = (ax == c)
        xf = coords(Nf, face)
        xc = coords(Nc, face)[1:-1]
        M = lagrange_matrix(xf, xc)
        out = np.moveaxis(np.tensordot(M, np.moveaxis(out, ax, 0), axes=(1, 0)), 0, ax)
    return out


def field_err(X, R):
    """Relative L2 per component and of the whole velocity."""
    num = [float(np.sum((x - y) ** 2)) for x, y in zip(X, R)]
    den = [float(np.sum(y * y)) for y in R]
    return [float(np.sqrt(a / b)) for a, b in zip(num, den)] + [float(np.sqrt(sum(num) / sum(den)))]


def lines(X):
    """Centreline profiles with the wall points: (z, u(z)), (x, w(x))."""
    u, _, w = X
    N = u.shape[1]
    c = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
    ul = np.concatenate([[0.0], u[N // 2 - 1, N // 2, :], [1.0]])
    wl = np.concatenate([[0.0], w[:, N // 2, N // 2 - 1], [0.0]])
    return c, ul, wl


def stations(X):
    c, ul, wl = lines(X)
    return np.interp(ZS, c, ul), np.interp(XS, c, wl)


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def tk_lines(N, comps):
    """lines() from the factors: u at (N/2-1, N/2, :), w at (:, N/2, N/2-1)."""
    (Cu, Uu), _, (Cw, Uw) = comps[0], comps[1], comps[2]
    ul = Uu[2] @ np.einsum('a,b,abc->c', Uu[0][N // 2 - 1], Uu[1][N // 2], Cu)
    wl = Uw[0] @ np.einsum('b,c,abc->a', Uw[1][N // 2], Uw[2][N // 2 - 1], Cw)
    c = np.concatenate([[0.0], (np.arange(N) + 0.5) / N, [1.0]])
    return c, np.concatenate([[0.0], ul, [1.0]]), np.concatenate([[0.0], wl, [0.0]])



def kinetic_energy(X):
    N = X[0].shape[1]
    ke = 0.0
    for c, x in enumerate(X):
        pad = [(0, 0)] * 3
        pad[c] = (1, 1)
        f = np.pad(x, pad)
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[c], hi[c] = slice(None, -1), slice(1, None)
        ke += float(np.sum((0.5 * (f[tuple(lo)] + f[tuple(hi)])) ** 2))
    return 0.5 * ke / N ** 3


def divergence(X):
    N = X[0].shape[1]
    div = np.zeros((N, N, N))
    for c, x in enumerate(X):
        pad = [(0, 0)] * 3
        pad[c] = (1, 1)
        div += np.diff(np.pad(x, pad), axis=c) * N
    a = np.abs(div)
    return dict(l2=float(np.sqrt(np.sum(div ** 2) / N ** 3)), max=float(a.max()),
                mean_abs=float(a.mean()), median_abs=float(np.median(a)),
                net=float(div.sum() / N ** 3))



def stamp(p):
    s = Path(p).stat()
    return [s.st_size, int(s.st_mtime)]


class Foms:
    """The FOM references: series through a window (fields at whole times,
    linear in between), steady fields, and window means; the N=256 reference
    transferred to each coarse grid once."""
    def __init__(self):
        self.series, self.means, self.ref_on = {}, {}, {}

    def get(self, key):
        if key not in self.series:
            kind, N, x = FOM[key]
            if kind == 'ext':
                st = SS.fom_states(S5 / 'refs' / f'fomext{N}' / 'data', N)
                self.series[key] = SS.FomSeries([s for s in st if s[0] > x - 1 + SS.TOL])
            else:
                self.series[key] = SS.FomSeries([(0.0, x)])
        return self.series[key]

    def at(self, key, t):
        """The FOM at time t: interpolated in its window; a steady field, or the
        window mean of a series used as a steady reference (runs from rest)."""
        kind, N, t0 = FOM[key]
        if kind == 'ext' and not (t0 - SS.TOL <= t <= t0 + SS.WINDOW + SS.TOL):
            return self.mean(key)
        return self.get(key).at(t)

    def mean(self, key):
        """Mean over the 29 sample times of the window (the steady field itself)."""
        if key not in self.means:
            kind, N, t0 = FOM[key]
            if kind != 'ext':
                self.means[key] = self.get(key).at(0.0)
            else:
                ws = SS.WindowStats()
                for t in SS.window_times(t0):
                    ws.add(self.get(key).at(t))
                self.means[key] = ws.mean()
                self.means[key + ':rms'] = ws.rms()
        return self.means[key]

    def ref(self, N):
        if N not in self.ref_on:
            R = self.mean(REF)
            self.ref_on[N] = R if N == 256 else [transfer(R[c], c, 256, N) for c in range(3)]
        return self.ref_on[N]


def state_metrics(X, foms, ak, P=None):
    us, ws = stations(X)
    m = dict(ke=kinetic_energy(X), ref256=field_err(X, foms.ref(X[0].shape[1])),
             ak=[rel(us, ak[0]), rel(ws, ak[1])], st_u=us.tolist(), st_w=ws.tolist(),
             div=divergence(X))
    if P is not None:
        pu, pw = stations(P)
        m['pair'] = field_err(X, P)
        m['pair_st'] = [rel(us, pu), rel(ws, pw)]
    return m


def compute(recompute=False):
    cache = {} if recompute or not CACHE.exists() else json.loads(CACHE.read_text())
    if cache.get('protocol') != '2026-12-13':
        cache = {'protocol': '2026-12-13'}
    ak = load_ak()
    foms = Foms()
    fom_cache = cache.setdefault('fom', {})
    for key, (kind, N, x) in FOM.items():
        paths = [p for _, p in foms.get(key).states]
        st = [stamp(p) for p in paths]
        if fom_cache.get(key, {}).get('stamp') == st:
            continue
        print(f'  FOM {key}: {len(paths)} fields', flush=True)
        M = foms.mean(key)
        m = state_metrics(M, foms, ak)
        c, ul, wl = lines(M)
        m.update(stamp=st, paths=[str(p) for p in paths], N=N, kind=kind,
                 line=dict(c=c.tolist(), u=ul.tolist(), w=wl.tolist()))
        if kind == 'ext':
            m['window'] = [x, x + SS.WINDOW]
            m['rms'] = foms.means[key + ':rms']
            ts = [t for t, _ in foms.get(key).states]
            first, last = foms.get(key).at(x), foms.get(key).at(x + SS.WINDOW)
            m['drift'] = field_err(last, first)[3]        # change of the FOM over the window
            m['times'] = ts
        fom_cache[key] = m
        save(cache)
    if 'checks' not in cache:
        chk = {}
        for key, p in OLD.items():
            if not Path(p).exists():
                continue
            _, A = read_field(p)
            N = A[0].shape[1]
            t = {64: 15.0, 96: 15.0, 256: 10.0}[N]
            chk[key] = dict(vs_ext_same_time=field_err(foms.get(f'ext{N}').at(t), A),
                            vs_ext_mean=field_err(foms.mean(f'ext{N}'), A), t=t)
        cache['checks'] = chk
        save(cache)
    runs = cache.setdefault('runs', {})
    for run, (N, r, method, t0, fk) in RUNS.items():
        snaps = run_states(run)
        if not snaps:
            print(f'  {run}: no states', flush=True)
            continue
        ent = runs.get(run)
        if ent and ent.get('stamps') == [stamp(p) for _, p in snaps]:
            continue
        print(f'  {run}: {len(snaps)} states, t = {snaps[0][0]:.3f}-{snaps[-1][0]:.3f}', flush=True)
        wsX, wsF = SS.WindowStats(), SS.WindowStats()
        states, back = [], {}
        for t, p in snaps:
            X = read_state(p)
            F = foms.at(fk, t)
            m = state_metrics(X, foms, ak, F)
            m.update(t=t, path=str(Path(p).relative_to(S5)))
            prev = back.get(round(4 * (t - 1)))
            if prev is not None:
                m['dprev'] = field_err(X, prev)[3]
            back[round(4 * t)] = X
            back = {k: v for k, v in back.items() if k > round(4 * (t - 1)) - 1}
            states.append(m)
            wsX.add(X)
            wsF.add(F)
        Xm, Fm = wsX.mean(), wsF.mean()
        mean = state_metrics(Xm, foms, ak, Fm)
        c, ul, wl = lines(Xm)
        mean['line'] = dict(c=c.tolist(), u=ul.tolist(), w=wl.tolist())
        log = (S5 / run / f'{Path(run).name}.log').read_text(errors='replace')
        wall = re.search(r'stepping wall time ([\d.]+) s \(([\d.]+) ms/step\), final KE=(\S+), '
                         r'dKE/KE over the last 1% of steps (\S+), peak RSS ([\d.]+) MB', log)
        runs[run] = dict(N=N, r=r, method=method, pair=fk, window=[t0, t0 + SS.WINDOW], states=states,
                         mean=mean, rms=wsX.rms() if len(snaps) > 1 else None,
                         stamps=[stamp(p) for _, p in snaps],
                         command=(S5 / run / 'command.txt').read_text().strip().splitlines()[-1],
                         wall=list(wall.groups()) if wall else None)
        del wsX, wsF, back
        save(cache)
    return cache


def save(cache):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix('.tmp')
    tmp.write_text(json.dumps(cache, indent=1))
    tmp.replace(CACHE)


# ---------------------------------------------------------------- summaries
def pct(x):
    """Percent, two decimals from 0.1 % up, else two significant digits."""
    x = 100 * x
    if x >= 0.0995:
        return f'{x:.2f}'
    if x <= 0:
        return '0'
    d = max(2, 1 - int(np.floor(np.log10(x))))
    return f'{x:.{d}f}'


def rng(vals):
    vals = list(vals)
    if not vals:
        return '--'
    lo, hi = min(vals), max(vals)
    return pct(lo) if pct(lo) == pct(hi) else f'{pct(lo)}--{pct(hi)}'


def summary(cache, run, comp=3, which='ref256'):
    """Error of the time mean, rms fluctuation and range over the states of a
    run, for one component (0, 1, 2 = u, v, w; 3 = whole velocity) against the
    N=256 reference ('ref256') or the same-grid FOM ('pair')."""
    R = cache['runs'][run]
    v = [s[which][comp] for s in R['states']]
    return dict(mean=R['mean'][which][comp], rms=None if R['rms'] is None else R['rms'][comp],
                lo=min(v), hi=max(v), n=len(v))


def table_entry(cache, solver, N, comp=3, which='ref256'):
    run = TABLE[solver].get(N)
    if run is None or run not in cache['runs']:
        return None
    return summary(cache, run, comp, which)


def ak_summary(cache, run):
    R = cache['runs'][run]
    return dict(mean=R['mean']['ak'], lo=[min(s['ak'][k] for s in R['states']) for k in (0, 1)],
                hi=[max(s['ak'][k] for s in R['states']) for k in (0, 1)])


def mr(e):
    """'mean (rms)' in percent."""
    return f'{pct(e["mean"])}' + ('' if e['rms'] is None else f' ({pct(e["rms"])})')


def tables(cache):
    out = []
    P = out.append
    F = cache['fom']
    eu = {N: F[FOM_OF_GRID[N]]['ak'][0] for N in GRIDS}
    ew = {N: F[FOM_OF_GRID[N]]['ak'][1] for N in GRIDS}

    def order(e, N):
        i = GRIDS.index(N)
        if i == 0:
            return '---'
        M = GRIDS[i - 1]
        return f'${np.log(e[M] / e[N]) / np.log(N / M):.2f}$'

    P('% Table 3, accuracy columns (Re=1000).  FOM: centreline errors of its window mean against')
    P('% A&K (%), observed order between successive grids.  DLRA: error (%) of the time mean against')
    P('% the N=256 reference (time mean of the N=256 FOM over t=10-17, transferred; *: same grid),')
    P('% and in brackets the rms fluctuation about the time mean (%), whole velocity and v.')
    P(r'\begin{tabular}{r rrrr rr rr rr}')
    P(r'\toprule')
    P(r' & \multicolumn{4}{c}{FOM vs.\ A\&K} & \multicolumn{2}{c}{DLRA $r=16$}'
      r' & \multicolumn{2}{c}{DLRA $r=24$} & \multicolumn{2}{c}{orthogonal DLRA $r=24$} \\')
    P(r'\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}')
    P(r'$N$ & $u(z)$ & order & $w(x)$ & order & all & $v$ & all & $v$ & all & $v$ \\')
    P(r'\midrule')
    for N in GRIDS:
        cells = [f'{100 * eu[N]:.2f}', order(eu, N), f'{100 * ew[N]:.2f}', order(ew, N)]
        star = '$^\\ast$' if N == 256 else ''
        for solver in TABLE:
            a, v = table_entry(cache, solver, N, 3), table_entry(cache, solver, N, 1)
            cells += ['---', '---'] if a is None else [mr(a) + star, mr(v) + star]
        P(f'{N:>3} & ' + ' & '.join(cells) + r' \\')
    P(r'\bottomrule')
    P(r'\end{tabular}')
    P('')
    P('FOM, window mean of each grid: difference from the N=256 reference (%), all / u / v / w;')
    P('its own change over the window and rms about its window mean (%), all')
    for N in GRIDS:
        f = F[FOM_OF_GRID[N]]
        e = f['ref256']
        P(f'  N={N:>3} (t={f["window"][0]:g}-{f["window"][1]:g}): vs ref all {pct(e[3])}  u {pct(e[0])}  v {pct(e[1])}'
          f'  w {pct(e[2])} | drift over the window {pct(f["drift"])} | rms {pct(f["rms"][3])}'
          f' | A&K u {100 * f["ak"][0]:.3f} w {100 * f["ak"][1]:.3f} | KE {f["ke"]:.8e}')
    for N in (64, 96, 128):
        f = F[f'steady{N}']
        P(f'  steady FOM N={N} (track n): vs ref all {pct(f["ref256"][3])}; vs the window mean of ext{N}: see checks')
    for k, c in cache.get('checks', {}).items():
        P(f'  check {k}: vs the new FOM at t={c["t"]:g}: all {c["vs_ext_same_time"][3]:.2e}; '
          f'vs its window mean: all {c["vs_ext_mean"][3]:.2e}')
    P('')
    P('Per run: error of the time mean against the N=256 reference and against the same-grid FOM')
    P('(%, all / u / v / w), rms fluctuation (%, all / u / v / w), single states (ranges),')
    P('centreline of the time mean against A&K and range over the states (%), change per unit time,')
    P('KE of the mean, divergence of the states')
    for run, R in cache['runs'].items():
        S = R['states']
        m = R['mean']
        rm = R['rms']
        dp = [s['dprev'] for s in S if 'dprev' in s]
        P(f'  {run} ({R["method"]}, N={R["N"]}, r={R["r"]}, t={S[0]["t"]:.2f}-{S[-1]["t"]:.2f}, {len(S)} states; '
          f'same-grid FOM {R["pair"]})')
        P(f'      mean vs ref256: all {pct(m["ref256"][3])} u {pct(m["ref256"][0])} v {pct(m["ref256"][1])} '
          f'w {pct(m["ref256"][2])} | states {rng(s["ref256"][3] for s in S)} (v {rng(s["ref256"][1] for s in S)})')
        P(f'      mean vs FOM:    all {pct(m["pair"][3])} u {pct(m["pair"][0])} v {pct(m["pair"][1])} '
          f'w {pct(m["pair"][2])} | states {rng(s["pair"][3] for s in S)} (v {rng(s["pair"][1] for s in S)})')
        if rm:
            P(f'      rms fluctuation: all {pct(rm[3])} u {pct(rm[0])} v {pct(rm[1])} w {pct(rm[2])}')
        P(f'      A&K of the mean: u(z) {100 * m["ak"][0]:.3f} w(x) {100 * m["ak"][1]:.3f} | states '
          f'u {rng(s["ak"][0] for s in S)} w {rng(s["ak"][1] for s in S)} | vs FOM centreline: mean '
          f'{pct(m["pair_st"][0])}/{pct(m["pair_st"][1])}, states {rng(s["pair_st"][0] for s in S)}/'
          f'{rng(s["pair_st"][1] for s in S)}')
        P(f'      change per unit time {rng(dp)} | KE mean {m["ke"]:.8e}, states '
          f'{min(s["ke"] for s in S):.6e}--{max(s["ke"] for s in S):.6e} | div L2 '
          f'{min(s["div"]["l2"] for s in S):.2e}--{max(s["div"]["l2"] for s in S):.2e}, max '
          f'{min(s["div"]["max"] for s in S):.2e}--{max(s["div"]["max"] for s in S):.2e}'
          + (f' | wall {R["wall"][0]} s' if R.get('wall') else ''))
    P('')
    P('Prepared start against the start from rest: error of the time mean against the same-grid FOM')
    P('(%, all), rms (%), against the N=256 reference (%, all); the two time means against each other')
    for N in GRIDS:
        for r in (16, 24):
            a, b = TABLE[f'DLRA r={r}'][N], f'R6/rest{N}_r{r}'
            if a not in cache['runs'] or b not in cache['runs']:
                continue
            A, B = cache['runs'][a], cache['runs'][b]
            P(f'  N={N:>3} r={r}: prepared {pct(A["mean"]["pair"][3])} (rms {pct(A["rms"][3])}, ref '
              f'{pct(A["mean"]["ref256"][3])}) | from rest {pct(B["mean"]["pair"][3])} (rms {pct(B["rms"][3])}, '
              f'ref {pct(B["mean"]["ref256"][3])}, vs {B["pair"]}) | states from rest vs FOM '
              f'{rng(s["pair"][3] for s in B["states"])}')
    P('')
    P('Divergence, N=256 r=24 (sampled states; U_lid/L units):')
    for s in cache['runs']['R6/seq256_r24']['states']:
        d = s['div']
        P(f'  t={s["t"]:6.2f}  L2 {d["l2"]:.3e}  max {d["max"]:.3e}  mean|div| {d["mean_abs"]:.3e}'
          f'  net {d["net"]:.1e}  vs FOM all {100 * s["pair"][3]:.3f}%  KE {s["ke"]:.8e}')
    fk = cache['fom']['ext256']
    P(f'  FOM N=256 (window mean): KE {fk["ke"]:.8e}  div L2 {fk["div"]["l2"]:.2e} max {fk["div"]["max"]:.2e}')
    return '\n'.join(out)


def fine_ak(N, r, ak):
    """Figure 7 (c, d) beyond the FOM, group R8: {'mean': (e_u, e_w), 'states':
    [(t, (e_u, e_w))]} against A&K over t = 10-17, from the factors; None unless
    the 29 states are there."""
    d = FINE / 'R8' / f'n{N}_r{r}{FINE_SFX}' / 'data'
    st = SS.tk_states(d, FINE_T0, FINE_T0 + SS.WINDOW, prefix='akfine')
    if len(st) != 29:
        return None
    rows, su, sw = [], [], []
    for t, p in st:
        h, comps = SS.read_tk(p)
        c, ul, wl = tk_lines(h['N'], comps)
        us, ws = np.interp(ZS, c, ul), np.interp(XS, c, wl)
        su.append(us)
        sw.append(ws)
        rows.append((t, (rel(us, ak[0]), rel(ws, ak[1]))))
    return dict(mean=(rel(np.mean(su, axis=0), ak[0]), rel(np.mean(sw, axis=0), ak[1])), states=rows)


# ---------------------------------------------------------------- figures
def fig_centerline(cache, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import paper_style
    from paper_style import FOM_GRID, RANK_COLOR, RANK_MARKER, REFERENCE, GRAY, FOM as FOMC
    paper_style.apply()
    ak_u, ak_w = load_ak()
    F = cache['fom']
    grids = (64, 128, 256)
    style = {N: dict(color=FOM_GRID[N][0], linestyle=FOM_GRID[N][1]) for N in grids}
    ak_style = dict(linestyle='none', marker='^', color=REFERENCE, markersize=3.6,
                    markerfacecolor='none', markeredgewidth=0.7, zorder=5)
    c16 = RANK_COLOR[16]
    fig = plt.figure(figsize=paper_style.size(3.1), layout='constrained')
    sf_ab, sf_c = fig.subfigures(1, 2, width_ratios=[2, 1.0], wspace=0)
    ax1, ax2 = sf_ab.subplots(1, 2)
    ax3, ax4 = sf_c.subplots(2, 1, sharex=True)

    def prof(N):
        f = F[FOM_OF_GRID[N]]['line']
        d = cache['runs'][FIG7_RUN[N]]['mean']['line']
        return (np.array(f['c']), np.array(f['u']), np.array(f['w'])), (np.array(d['c']), np.array(d['u']), np.array(d['w']))

    P = {N: prof(N) for N in grids}

    def draw(ax, which, lw=1.5, label=True):
        # the FOM lines are drawn wide, the DLRA thin on top: where the two
        # coincide the FOM shows as a grey border of the orange line
        for N in grids:
            (c, u, w), _ = P[N]
            if which == 'u':
                ax.plot(u, c, lw=lw, label=f'FOM $N={N}$' if label else None, **style[N])
            else:
                ax.plot(c, w, lw=lw, label=f'FOM $N={N}$' if label else None, **style[N])
        for N in grids:
            _, (c, u, w) = P[N]
            st = dict(color=c16, linestyle=style[N]['linestyle'], lw=0.8)
            lab = f'DLRA $r=16$, $N={N}$' if label else None
            if which == 'u':
                ax.plot(u, c, label=lab, **st)
            else:
                ax.plot(c, w, label=lab, **st)
        if which == 'u':
            ax.plot(ak_u, ZS, label='A&K' if label else None, **ak_style)
        else:
            ax.plot(XS, ak_w, label='A&K' if label else None, **ak_style)

    draw(ax1, 'u')
    ax1.set_xlabel('$u$')
    ax1.set_ylabel('$z$')
    ax1.set_title('(a) $u(z)$ on $x=y=\\frac{1}{2}$')
    draw(ax2, 'w')
    ax2.set_xlabel('$x$')
    ax2.set_ylabel('$w$')
    ax2.set_title('(b) $w(x)$ on $y=z=\\frac{1}{2}$')

    def inset(ax, bounds, xlim, ylim, which):
        ins = ax.inset_axes(bounds)
        draw(ins, which, lw=1.9, label=False)
        ins.set_xlim(*xlim)
        ins.set_ylim(*ylim)
        ins.tick_params(labelsize=7, length=2, pad=1.5)
        ins.locator_params(nbins=3)
        ins.grid(True, linewidth=0.3, alpha=0.3)
        ax.add_patch(plt.Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0],
                                   fill=False, edgecolor=GRAY, linewidth=0.6))
        return ins
    # near-wall extrema: the minimum of u(z) above the floor, the minimum of w(x)
    # near the downstream wall
    inset(ax1, [0.47, 0.12, 0.48, 0.40], (-0.305, -0.17), (0.035, 0.185), 'u')
    inset(ax2, [0.14, 0.10, 0.44, 0.40], (0.84, 0.965), (-0.455, -0.19), 'w')

    handles, labels = ax2.get_legend_handles_labels()
    cols = [[i for i, l in enumerate(labels) if l.startswith(p)] for p in ('FOM', 'DLRA', 'A&K')]
    rows = max(len(c) for c in cols)
    blank = plt.Line2D([], [], linestyle='none')
    order = [i for c in cols for i in c + [None] * (rows - len(c))]
    sf_ab.legend([handles[i] if i is not None else blank for i in order],
                 [labels[i] if i is not None else '' for i in order],
                 loc='outside lower center', ncol=3, frameon=False)

    # (c, d) centreline errors vs N, u(z) and w(x) in separate panels.  The FOM
    # is drawn with large squares, rank 24 with small diamonds on top (it
    # coincides with the FOM up to N=128); rank 16 is shifted slightly to the
    # right so that its range bars stay clear of the other markers.  Rank 24
    # continues beyond the FOM (N = 512, 1024, group R8), with rank 32 at the
    # grids where it ran, shifted like rank 16.
    Ns = [64, 96, 128, 192, 256]
    Nf = np.array(Ns, float)
    fine = {(N, r): fine_ak(N, r, (ak_u, ak_w)) for N in FINE_GRIDS for r in FINE_RANKS}
    for (N, r), v in fine.items():
        if v:
            print(f'Figure 7 R8: N={N} r={r}: time mean u {pct(v["mean"][0])} w {pct(v["mean"][1])}; states u '
                  + rng([e[0] for _, e in v['states']]) + ', w ' + rng([e[1] for _, e in v['states']])
                  + ' % over t = 10-17')
    Nall = Ns + [N for N in FINE_GRIDS if fine[N, 24]]
    Nfa = np.array(Nall, float)
    for k, ax, title in ((0, ax3, '(c) $u(z)$ at the A&K stations'), (1, ax4, '(d) $w(x)$ at the A&K stations')):
        e = np.array([100 * F[FOM_OF_GRID[N]]['ak'][k] for N in Ns])
        guide = 0.5 * e[0] * (Nfa / Nfa[0]) ** -2
        ax.loglog(Nfa, guide, ':', color='0.6', lw=0.8, label=r'$\mathcal{O}(N^{-2})$')
        ax.loglog(Nf, e, 's-', color=FOMC, ms=4.2, label='FOM', zorder=3)
        allv = list(e) + list(guide)
        for solver, r, shift, ms in (('DLRA r=16', 16, 1.06, 3.2), ('DLRA r=24', 24, 1.0, 2.6)):
            col, mk = RANK_COLOR[r], RANK_MARKER[r]
            A = [ak_summary(cache, TABLE[solver][N]) for N in Ns]
            mid = [100 * a['mean'][k] for a in A]
            lo = [100 * a['lo'][k] for a in A]
            hi = [100 * a['hi'][k] for a in A]
            xs = list(Nf)
            if r == 24:     # continued beyond the FOM by R8
                for N in FINE_GRIDS:
                    if fine[N, 24]:
                        v = [100 * e[k] for _, e in fine[N, 24]['states']]
                        xs.append(N); mid.append(100 * fine[N, 24]['mean'][k]); lo.append(min(v)); hi.append(max(v))
            lo, hi, xs, mid = np.array(lo), np.array(hi), np.array(xs, float), np.array(mid)
            lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
            ax.errorbar(xs * shift, mid, yerr=[mid - lo, hi - mid], color=col, marker=mk, ms=ms, ls='-',
                        capsize=1.8, elinewidth=0.8, lw=0.9, label=f'DLRA $r={r}$', zorder=4 if r == 24 else 2)
            allv += list(lo) + list(hi)
        xs = [N for N in FINE_GRIDS if fine[N, 32]]
        if xs:
            v = [[100 * e[k] for _, e in fine[N, 32]['states']] for N in xs]
            mid = np.array([100 * fine[N, 32]['mean'][k] for N in xs])
            lo = np.minimum([min(a) for a in v], mid)
            hi = np.maximum([max(a) for a in v], mid)
            ax.errorbar(np.array(xs, float) * 1.06, mid, yerr=[mid - lo, hi - mid], color=RANK_COLOR[32],
                        marker=RANK_MARKER[32], ms=3.2, ls='-', capsize=1.8, elinewidth=0.8, lw=0.9,
                        label='DLRA $r=32$', zorder=3)
            allv += list(lo) + list(hi)
        if len(Nall) > len(Ns):     # the FOM's limit on this machine
            ax.axvline(256 * 1.41, color='0.75', lw=0.6, ls='-', zorder=0)
        lo, hi = 0.75 * min(allv), 1.35 * max(allv)
        ax.set_ylim(lo, hi)
        yt = [t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if lo <= t <= hi]
        ax.set_yticks(yt)
        ax.set_yticklabels([f'{t:g}' for t in yt])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_ylabel('rel. $L^2$ error (%)')
        ax.set_title(title)
    ax4.set_xlim(56, 1.2 * max(Nall))
    xt = [64, 128, 256, 512, 1024][:len(Nall) - 2] if len(Nall) > len(Ns) else Ns
    ax4.set_xticks(xt)
    ax4.set_xticklabels([str(N) for N in xt])
    ax4.xaxis.set_minor_locator(plt.NullLocator())
    ax4.set_xlabel('grid size $N$')
    h, l = ax3.get_legend_handles_labels()
    want = ['FOM', 'DLRA $r=16$', 'DLRA $r=24$'] + (['DLRA $r=32$'] if 'DLRA $r=32$' in l else []) \
        + [r'$\mathcal{O}(N^{-2})$']
    idx = [l.index(w) for w in want]
    sf_c.legend([h[i] for i in idx], [l[i] for i in idx], loc='outside lower center', ncol=2,
                frameon=False, handlelength=2.0, columnspacing=1.0)
    fig.savefig(path)
    fig.savefig(path.with_suffix('.png'), dpi=200)
    plt.close(fig)
    print(f'wrote {path} (+ .png)')


def centered(components):
    """MAC faces averaged to cell centres (plot_spatial_comparison.py)."""
    result = []
    for axis, field in enumerate(components):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        faces = np.pad(field, pad)
        low, high = [slice(None)] * 3, [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        result.append((faces[tuple(low)] + faces[tuple(high)]) / 2)
    return result


def plane(field, axis):
    n = field.shape[axis]
    return np.take(field, n // 2, axis=axis) if n % 2 else (
        np.take(field, n // 2 - 1, axis=axis) + np.take(field, n // 2, axis=axis)) / 2


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fig_spatial(path, mean=False):
    """Figure 7 (e-g) and its 2x3 parent: the layout of plot_spatial_comparison.py;
    the panel titles give the whole-volume relative L2 difference of the component
    on the MAC arrays.  The state at t (FIG8) against the FOM at t; with mean=True
    the time means over the window instead (files with the suffix _mean)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import paper_style
    paper_style.apply()
    run, t, fk = FIG8
    states = run_states(run)
    dt_, dpath = min(states, key=lambda s: abs(s[0] - t))
    assert abs(dt_ - t) < SS.TOL, (run, t, dt_)
    foms = Foms()
    ft, fpath = min(foms.get(fk).states, key=lambda s: abs(s[0] - t))
    assert abs(ft - t) < SS.TOL, (fk, t, ft)
    fh = read_field(fpath)[0]
    dh = SS.tk_header(dpath)
    if mean:
        wd, wf = SS.WindowStats(), SS.WindowStats()
        for ts, p in states:
            wd.add(read_state(p))
            wf.add(foms.at(fk, ts))
        dlra, fom = wd.mean(), wf.mean()
        path = path.with_name(path.stem + '_mean' + path.suffix)
    else:
        fom = read_field(fpath)[1]
        dlra = read_state(dpath)
    raw = field_err(dlra, fom)
    fc, dc = centered(fom), centered(dlra)
    cc = field_err(dc, fc)
    del fom, dlra
    fig, axes = plt.subplots(2, 3, figsize=paper_style.size(4.2), layout='constrained')
    rows = [(0, 1, 'x', 'u', '$y=0.5$'), (1, 0, 'y', 'v', '$x=0.5$')]
    for row, (component, axis, horizontal, symbol, section) in enumerate(rows):
        fp, dp = plane(fc[component], axis), plane(dc[component], axis)
        ep = dp - fp
        bound = max(float(np.abs(fp).max()), float(np.abs(dp).max()))
        error_bound = float(np.abs(ep).max())
        for col, (values, limit) in enumerate([(fp, bound), (dp, bound), (ep, error_bound)]):
            ax = axes[row, col]
            im = ax.imshow(values.T, origin='lower', extent=(0, 1, 0, 1), cmap='RdBu_r',
                           vmin=-limit, vmax=limit, interpolation='nearest')
            ax.grid(False)
            field = '$' + symbol + '(' + horizontal + ',z)$, ' + section
            title = ['FOM: ' + field, 'DLRA: ' + field,
                     'DLRA $-$ FOM\n(volume rel. $L^2$: %.1f%%)' % (100 * raw[component])][col]
            ax.set(xlabel='$' + horizontal + '$', ylabel='$z$' if col == 0 else '', title=title,
                   xticks=[0, .5, 1], yticks=[0, .5, 1], xticklabels=['0', '0.5', '1'],
                   yticklabels=['0', '0.5', '1'] if col == 0 else [])
            cb = fig.colorbar(im, cax=ax.inset_axes([1.04, 0, .06, 1]))
            cb.ax.grid(False)
            cb.locator = matplotlib.ticker.MaxNLocator(5)
            cb.update_ticks()
            cb.set_label(('$\\Delta ' + symbol + '/U_{\\rm lid}$') if col == 2 else ('$' + symbol + '/U_{\\rm lid}$'),
                         fontsize=9)
    fig.savefig(path)
    fig.savefig(path.with_suffix('.png'), dpi=180)
    plt.close(fig)

    # One row for the bottom of the centreline figure of the paper (panels e-g,
    # since 2026-12-11): the FOM field v, and the differences in u and in v.
    fv = plane(fc[1], 0)
    eu = plane(dc[0], 1) - plane(fc[0], 1)
    ev = plane(dc[1], 0) - fv
    panels = [(fv, 'y', '$v/U_{\\rm lid}$', '(e) FOM: $v(y,z)$ on $x=\\frac{1}{2}$'),
              (eu, 'x', '$\\Delta u/U_{\\rm lid}$',
               '(f) DLRA $-$ FOM: $u$ on $y=\\frac{1}{2}$ (%.1f%%)' % (100 * raw[0])),
              (ev, 'y', '$\\Delta v/U_{\\rm lid}$',
               '(g) DLRA $-$ FOM: $v$ on $x=\\frac{1}{2}$ (%.1f%%)' % (100 * raw[1]))]
    fig, axes = plt.subplots(1, 3, figsize=paper_style.size(2.05), layout='constrained')
    for col, (ax, (values, horizontal, label, title)) in enumerate(zip(axes, panels)):
        limit = float(np.abs(values).max())
        im = ax.imshow(values.T, origin='lower', extent=(0, 1, 0, 1), cmap='RdBu_r',
                       vmin=-limit, vmax=limit, interpolation='nearest')
        ax.grid(False)
        ax.set(xlabel='$' + horizontal + '$', ylabel='$z$' if col == 0 else '',
               xticks=[0, .5, 1], yticks=[0, .5, 1], xticklabels=['0', '0.5', '1'],
               yticklabels=['0', '0.5', '1'] if col == 0 else [])
        ax.set_title(title, loc='left', fontsize=8)
        cb = fig.colorbar(im, cax=ax.inset_axes([1.04, 0, .06, 1]))
        cb.ax.grid(False)
        cb.locator = matplotlib.ticker.MaxNLocator(5)
        cb.update_ticks()
        cb.set_label(label, fontsize=9)
    row = path.with_name(path.stem.replace('cavity_spatial', 'cavity_spatial_row') + '.pdf')
    fig.savefig(row)
    fig.savefig(row.with_suffix('.png'), dpi=180)
    plt.close(fig)
    rec = dict(
        fom=dict(path=str(Path(fpath).relative_to(S5.parent)), sha256=digest(fpath),
                 bytes=Path(fpath).stat().st_size, metadata=dict(zip(['N', 'Re', 'steps', 'rank'], fh))),
        dlra=dict(path=str(Path(dpath).relative_to(S5.parent)), sha256=digest(dpath),
                  bytes=Path(dpath).stat().st_size, metadata=dh),
        rank=16, rank_source=f'{run}/command.txt ({(S5 / run / "command.txt").read_text().split()[-5:]})',
        time=dt_, time_source=f'{Path(dpath).name}: t in its header',
        time_mean=bool(mean), window=[t, t + SS.WINDOW] if mean else None,
        reference_time=ft, reference_source=f'refs/fomext192 (FOM from the same prepared state), {Path(fpath).name}',
        lid_speed=1.0, normalization='relative L2 fractions',
        raw_mac_errors=dict(zip(['u', 'v', 'w', 'all'], raw)),
        cell_centered_errors=dict(zip(['u', 'v', 'w', 'all'], cc)),
        title_metric='raw_mac_errors', planes=dict(u='y=0.5', v='x=0.5'),
        interpolation='MAC faces averaged to cell centers; central adjacent planes averaged for even N; '
                      'no inter-grid interpolation',
        script='experiments/paper_results/plot_s5_re1000.py')
    path.with_suffix('.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(f'wrote {path} (+ .png, .json); MAC errors u {raw[0]:.4e} v {raw[1]:.4e} w {raw[2]:.4e} all {raw[3]:.4e}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--recompute', action='store_true', help='ignore the per-state cache')
    ap.add_argument('--no-figures', action='store_true')
    ap.add_argument('--only', choices=['fig7', 'fig8', 'tables'], default=None)
    ap.add_argument('--fig8-mean', action='store_true', help='also draw Figure 7 (e-g) for the time means')
    a = ap.parse_args()
    cache = compute(a.recompute)
    txt = tables(cache)
    print(txt)
    (OUT / 're1000_tables.txt').write_text(txt + '\n')
    if not a.no_figures:
        sys.path.insert(0, str(HERE))
        if a.only in (None, 'fig7'):
            fig_centerline(cache, FIGDIR / 'centerline_re1000_ak.pdf')
        if a.only in (None, 'fig8'):
            fig_spatial(FIGDIR / 'cavity_spatial_re1000_N192_r16.pdf')
            if a.fig8_mean:
                fig_spatial(FIGDIR / 'cavity_spatial_re1000_N192_r16.pdf', mean=True)


if __name__ == '__main__':
    main()
