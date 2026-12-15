#!/usr/bin/env python3
"""Grid convergence of the rank structure: energy-tolerance ranks of the FOM.

Usage: OPENBLAS_NUM_THREADS=1 python3 fom_rank_convergence.py [CACHE_DIR]

Reads the converged full-order fields that the cavity benchmark caches
(experiments/cavity3d/data/fom_cache_Re*_N*.bin) and truncates each velocity
component with the same rule as TuckerTensor3D::truncate_adaptive_energy
(PSI-BOIL/Src/DLRA/tucker.h): modes x, y, z in that order, each on the core
already reduced in the earlier modes, keeping the smallest k with
sum_{i>k} s_i^2 / sum_i s_i^2 < tau^2.  No rank cap is applied, so the output
is the intrinsic rank of the discrete solution at tolerance tau.

Comparing the N=64 row with the rank-adaptive DLRA (analyze_aniso.py) tests
whether the adaptive scheme finds the rank of the flow; comparing N=64/96/128
at one Re tests whether that rank is a property of the flow or of the grid.
"""
import glob, os, re, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = (sys.argv[1] if len(sys.argv) > 1
             else os.path.join(HERE, '..', 'cavity3d', 'data'))
TAUS = (1e-4, 1e-6)

# struct FOMCacheHeader (benchmark_dlra.cpp), natural alignment: 96 bytes.
HEADER = np.dtype([('magic', '<u4'), ('version', '<u4'), ('N', '<i4'),
                   ('Re', '<i4'), ('nu', '<f8'), ('dt', '<f8'),
                   ('U_lid', '<f8'), ('n_steps_run', '<i4'), ('time', '<f8'),
                   ('final_KE', '<f8'), ('final_max_div', '<f8'),
                   ('sz_u', '<i4'), ('sz_v', '<i4'), ('sz_w', '<i4'),
                   ('complete', '<u4'), ('method', '<u4')], align=True)
assert HEADER.itemsize == 96


def read_cache(path):
    with open(path, 'rb') as f:
        h = np.frombuffer(f.read(HEADER.itemsize), HEADER)[0]
        # Reading a frozen field for analysis does not reuse it as a solver cache.
        # v3 adds method identity in the padding word, retaining the v2 layout.
        assert h['magic'] == 0xF0D7CACE and h['version'] in (2, 3), path
        N = int(h['N'])
        # Interior MAC faces, C order with k fastest (FOMSolver::u_int etc.).
        shapes = [(N - 1, N, N), (N, N - 1, N), (N, N, N - 1)]
        fields = [np.fromfile(f, '<f8', int(h[s])).reshape(shp)
                  for s, shp in zip(('sz_u', 'sz_v', 'sz_w'), shapes)]
    return h, fields


def energy_ranks(X, tau):
    """Sequential per-mode energy truncation, as truncate_adaptive_energy."""
    C = X
    ranks = []
    for mode in range(3):
        unf = np.moveaxis(C, mode, 0).reshape(C.shape[mode], -1)
        U, s, _ = np.linalg.svd(unf, full_matrices=False)
        e = s ** 2
        tail = np.cumsum(e[::-1])[::-1] / e.sum()   # tail[k] = sum_{i>=k}
        # smallest k >= 1 with sum_{i>=k} e_i / sum e < tau^2
        k = next((k for k in range(1, len(s)) if tail[k] < tau ** 2), len(s))
        ranks.append(k)
        C = np.moveaxis(np.tensordot(U[:, :k].T, np.moveaxis(C, mode, 0),
                                     axes=1), 0, mode)
    return ranks


def main():
    try:
        rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE,
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        rev = '?'
    print(f"# fom_rank_convergence.py  commit={rev}  numpy={np.__version__}")
    print(f"# cache dir: {os.path.abspath(CACHE_DIR)}")
    print("# ranks listed as (x, y, z) = (lid-tangent, spanwise, lid-normal)")
    paths = glob.glob(os.path.join(CACHE_DIR, 'fom_cache_Re*_N*.bin'))
    key = lambda p: tuple(int(v) for v in
                          re.search(r'Re(\d+)_N(\d+)', p).groups())
    for tau in TAUS:
        print(f"\n== tau = {tau:.0e}")
        print(f"{'Re':>5} {'N':>4} {'T':>6} {'steps':>6}  "
              f"{'u':>13} {'v':>13} {'w':>13}  v1/u1  w1/u1  y/x(u,v,w)")
        for p in sorted(paths, key=key):
            h, (u, v, w) = read_cache(p)
            if not h['complete']:
                print(f"# skip {os.path.basename(p)}: checkpoint, not converged")
                continue
            ru, rv, rw = (energy_ranks(X, tau) for X in (u, v, w))
            span = '/'.join(f"{r[1] / r[0]:.2f}" for r in (ru, rv, rw))
            fmt = lambda r: '(' + ','.join(f"{x:3d}" for x in r) + ')'
            print(f"{int(h['Re']):5d} {int(h['N']):4d} {h['time']:6.2f} "
                  f"{int(h['n_steps_run']):6d}  {fmt(ru)} {fmt(rv)} {fmt(rw)}"
                  f"  {rv[0] / ru[0]:5.2f}  {rw[0] / ru[0]:5.2f}  {span}")


if __name__ == '__main__':
    main()
