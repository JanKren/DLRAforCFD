"""Sampled states of the Section 5 runs (protocol of the 13 December 2026 review).

Since the re-run of 2026-12-13 every accuracy run of the lid-driven cavity at
Re = 1000 writes a Tucker snapshot every 0.25 time unit over a window of seven
units (29 states), and the FOM is run through the same window from the same
prepared state (campaign phase ``fomext``), with its field once per time unit:

    run                                  window    FOM over the window
    R2/hosvd{64,96}_r*  (prepared)       15-22     refs/fomext{64,96}
    R6/seq{128,192}_r*  (prepared)       20-27     refs/fomext{128,192}
    R6/seq256_r*        (prepared)       10-17     refs/fomext256
    R6/rest{64..256}_r* (from rest)      50-57     the steady FOM of the grid
    R8 n{512,1024}_r*   (beyond the FOM) 10-17     none

A fluctuating trajectory is reported by its time mean over the window and the
rms fluctuation about that mean; the single states give the range.

File formats
  .tk  (akwp with DLRA_AKWP_SNAP_TK=1, and akfine): int32[4] {N, Re, r, k},
       float64 t, then u, v, w, p, each int32 n[3], int32 r[3], the core
       (column-major), the factors U0, U1, U2 (column-major).  Snapshot k is
       the state at the first step with t >= 0.25 (k + 1); t is in the header.
  .bin (dense): int32[4] {N, Re, steps, rank}, then per component a uint64
       count and the doubles; MAC interior arrays u (N-1,N,N), v (N,N-1,N),
       w (N,N,N-1), C order (x, y, z).  FOM snapshot k (DLRA_AKWP_SNAP=1) is the
       state at t = k + 1; its time is steps * dt.
"""
import glob
import os
import re
import struct

import numpy as np

WINDOW = 7.0          # time units sampled
STRIDE = 0.25         # time between two snapshots
TOL = 0.02            # matching tolerance on times (a step is at most 0.0047)


def step_dt(N, Re=1000):
    """The step rule of Section 5.1 at the default factors."""
    return min(0.2 * Re / N ** 2, 0.3 / N)


# ------------------------------------------------------------------ reading
def tk_header(path):
    with open(path, 'rb') as f:
        N, Re, r, k = struct.unpack('<4i', f.read(16))
        t, = struct.unpack('<d', f.read(8))
    return dict(N=N, Re=Re, r=r, k=k, t=t)


def read_tk(path, components=3):
    """(header, [(core, [U0, U1, U2])] for u, v, w (and p if components=4))."""
    with open(path, 'rb') as f:
        N, Re, r, k = struct.unpack('<4i', f.read(16))
        t, = struct.unpack('<d', f.read(8))
        out = []
        for _ in range(components):
            n = struct.unpack('<3i', f.read(12))
            rr = struct.unpack('<3i', f.read(12))
            C = np.frombuffer(f.read(8 * rr[0] * rr[1] * rr[2]), '<f8').reshape(rr, order='F')
            U = [np.frombuffer(f.read(8 * n[d] * rr[d]), '<f8').reshape((n[d], rr[d]), order='F')
                 for d in range(3)]
            out.append((C, U))
    return dict(N=N, Re=Re, r=r, k=k, t=t), out


def tk_dense(C, U):
    """C x1 U0 x2 U1 x3 U2 as a C-ordered array of shape (n0, n1, n2)."""
    T = np.tensordot(U[0], C, axes=(1, 0))          # (n0, r1, r2)
    T = np.tensordot(T, U[1], axes=(1, 1))          # (n0, r2, n1)
    T = np.tensordot(T, U[2], axes=(1, 1))          # (n0, n1, n2)
    return np.ascontiguousarray(T)


def read_dense_tk(path):
    """(t, [u, v, w]) of a Tucker snapshot, as dense MAC interior arrays."""
    h, comps = read_tk(path)
    return h['t'], [tk_dense(C, U) for C, U in comps]


def read_bin(path):
    """(header, [u, v, w]) of a dense field file."""
    with open(path, 'rb') as f:
        hdr = struct.unpack('<4i', f.read(16))
        N = hdr[0]
        comps = []
        for c in range(3):
            n = struct.unpack('<Q', f.read(8))[0]
            shape = [N, N, N]
            shape[c] = N - 1
            if n != np.prod(shape):
                raise ValueError(f'bad component size in {path}')
            comps.append(np.fromfile(f, '<f8', n).reshape(shape))
        if f.read(1):
            raise ValueError(f'trailing data in {path}')
    return hdr, comps


# ------------------------------------------------------------------ listing
def tk_states(datadir, t0, t1, prefix='akwp_dlra'):
    """[(t, path)] of the Tucker snapshots in a run's data folder with
    t0 - TOL <= t <= t1 + TOL, sorted by time; one per sample time 0.25 k (akfine
    also writes the state one step after its last snapshot: the closer one is kept)."""
    best = {}
    for p in glob.glob(os.path.join(datadir, f'{prefix}_*_snap*.tk')):
        t = tk_header(p)['t']
        if t0 - TOL <= t <= t1 + TOL:
            q = round(t / STRIDE)
            if q not in best or abs(t - q * STRIDE) < abs(best[q][0] - q * STRIDE):
                best[q] = (t, p)
    return sorted(best.values())


def fom_states(datadir, N):
    """[(t, path)] of the FOM snapshots of a fomext run (t = steps * dt)."""
    out = []
    for p in glob.glob(os.path.join(datadir, f'akwp_fom_Re1000_N{N}_snap*.bin')):
        with open(p, 'rb') as f:
            n, _, steps, _ = struct.unpack('<4i', f.read(16))
        assert n == N, p
        out.append((steps * step_dt(N), p))
    return sorted(out)


def window_times(t0, t1=None):
    t1 = t0 + WINDOW if t1 is None else t1
    n = int(round((t1 - t0) / STRIDE))
    return [t0 + STRIDE * i for i in range(n + 1)]


class FomSeries:
    """The FOM through a window: fields at whole times, linear in between.  With
    a single path it is a fixed (steady) reference."""
    def __init__(self, states):
        self.states = list(states)
        self.cache = {}

    def _field(self, i):
        if i not in self.cache:
            if len(self.cache) > 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = read_bin(self.states[i][1])[1]
        return self.cache[i]

    def at(self, t):
        ts = [s[0] for s in self.states]
        if len(ts) == 1:
            return self._field(0)
        if t < ts[0] - TOL or t > ts[-1] + TOL:
            raise ValueError(f'FOM window {ts[0]:.3f}-{ts[-1]:.3f} does not cover t={t:.3f}')
        j = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
        a = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
        a = float(np.clip(a, 0.0, 1.0))
        A, B = self._field(j - 1), self._field(j)
        if a < 1e-9:
            return A
        if a > 1 - 1e-9:
            return B
        return [(1 - a) * x + a * y for x, y in zip(A, B)]


# ------------------------------------------------------------------ statistics
class WindowStats:
    """Time mean and rms fluctuation of the sampled states of a run (dense
    fields, one pass): mean_t |X_t - Xbar|^2 = mean_t |X_t|^2 - |Xbar|^2."""
    def __init__(self):
        self.n = 0
        self.sum = None
        self.sq = np.zeros(3)

    def add(self, X):
        if self.sum is None:
            self.sum = [x.astype(np.float64, copy=True) for x in X]
        else:
            for s, x in zip(self.sum, X):
                s += x
        self.sq += [float(np.sum(x * x)) for x in X]
        self.n += 1

    def mean(self):
        return [s / self.n for s in self.sum]

    def rms(self):
        """rms fluctuation relative to the mean, per component and of the whole
        velocity: sqrt(mean_t |X_t - Xbar|^2) / |Xbar|."""
        m = self.mean()
        mm = np.array([float(np.sum(x * x)) for x in m])
        var = np.maximum(self.sq / self.n - mm, 0.0)
        return [float(np.sqrt(v / a)) for v, a in zip(var, mm)] + [float(np.sqrt(var.sum() / mm.sum()))]
