#!/usr/bin/env python3
"""Track A analysis — FOM validation against Albensoeder & Kuhlmann (2005) and
grid-convergence / GCI on the centreline u-minimum.

Reads the artifacts produced by experiments/run_track_a.sh:
  experiments/cavity3d/data/fom_Re{Re}_N{N}.csv        17-station profiles
  experiments/cavity3d/data/fom_cache_Re{Re}_N{N}.bin  full velocity fields

Two results the manuscript needs:

1. FOM vs A&K.  The manuscript (and the 2026-07-13 audit) report ~26% / ~35%
   disagreement at N=64 and conclude the dominant error is shared grid
   under-resolution.  Those numbers are the disagreement with GHIA's *2D* data,
   not with A&K: recomputed against A&K the FOM is 5.6% / 11.0% at N=64 and
   1.5% / 3.4% at N=128, converging at ~2nd order.  The 2D-vs-3D comparison
   asymptotes to ~24% / ~30% instead, because that residual is the physical
   end-wall effect, not a discretisation error.

2. GCI.  Observed order and Grid Convergence Index (Celik et al. 2008) on the
   minimum of u along the vertical centreline, value and location, taken from
   the full cached fields (the 17-station CSV is far too coarse to locate a
   minimum).

Usage:  python3 experiments/paper_results/analyze_track_a.py [repo_root]
"""
import csv
import os
import struct
import sys

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..')
DATA = os.path.join(ROOT, 'experiments', 'cavity3d', 'data')
AKDIR = os.path.join(ROOT, 'experiments', 'paper_results', 'cavity',
                     'albensoeder_kuhlmann_2005')


# ---------------------------------------------------------------------------
# Albensoeder & Kuhlmann (2005), Table 5/6, cubic cavity, rigid end walls.
#
# AK use [-1/2,1/2]^3 with the lid at x=-1/2 moving in +y; we use [0,1]^3 with
# the lid at z=1 moving in +x.  Mapping:  our_z = 1/2 - AK_x,  our_x = AK_y + 1/2.
# The tabulated columns are already normalised by Re, which equals our
# non-dimensional velocity since U_lid = L = 1 (AK's lid row is exactly 1.0).
#
# Sign convention: the repository README and plot_paper_figures.py disagreed on
# the secondary component.  Settled empirically against the N=128 FOM field --
# our_u = +AK_v gives 1.5% agreement vs 199% for the opposite sign, and
# our_w = -AK_u gives 3.4% vs 197%.  The plot script was right; the README's
# "AK u <-> our w" is missing the sign flip that the axis reversal implies.
# ---------------------------------------------------------------------------
def load_ak():
    def col(fn, xc, vc):
        rows = list(csv.DictReader(open(os.path.join(AKDIR, fn))))
        return np.array([[float(r[xc]), float(r[vc])] for r in rows])

    t5 = col('albensoeder2005_table5_x_axis.csv', 'x', 'v_Re_rigid_L1')
    t6 = col('albensoeder2005_table6_y_axis.csv', 'y', 'u_Re_rigid_L1')
    z, u = 0.5 - t5[:, 0], t5[:, 1]      # our u along the vertical centreline
    x, w = t6[:, 0] + 0.5, -t6[:, 1]     # our w along the horizontal centreline
    return u[np.argsort(z)], w[np.argsort(x)]


def rel_l2(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def profiles(Re, N, r=None):
    """Centreline profiles, sorted onto ascending stations.

    r=None reads the FOM-only sweep (paper_fom); r=<rank> reads the DLRA sweep
    (paper_dlra), whose CSV carries the same eight columns with the DLRA arm
    populated. Returns (u_fom, w_fom, u_ghia, w_ghia, u_dlra, w_dlra); the DLRA
    pair is None when the columns are zero-filled, i.e. the run had no DLRA arm.
    """
    fn = f'fom_Re{Re}_N{N}.csv' if r is None else f'dlra_Re{Re}_N{N}_r{r}.csv'
    d = np.genfromtxt(os.path.join(DATA, fn), delimiter=',', skip_header=2)
    z, ug, u, ud = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    x, wg, w, wd = d[:, 4], d[:, 5], d[:, 6], d[:, 7]
    iz, ix = np.argsort(z), np.argsort(x)
    has_dlra = np.abs(ud).max() > 0 or np.abs(wd).max() > 0
    return (u[iz], w[ix], ug[iz], wg[ix],
            ud[iz] if has_dlra else None, wd[ix] if has_dlra else None)


CLDIR = os.path.join(ROOT, 'experiments', 'paper_results', 'track_a_2026-08-27')


def centreline_u(Re, N):
    """Full u profile on the vertical centreline x=y=1/2.

    Prefers the small committed CSV so the analysis reproduces from a clean
    clone; falls back to the cached full field, which is authoritative but is
    128 MB in total and therefore gitignored.  Reading the cache also (re)writes
    the CSV, keeping the two in sync.
    """
    csvp = os.path.join(CLDIR, f'centreline_u_Re{Re}_N{N}.csv')
    binp = os.path.join(DATA, f'fom_cache_Re{Re}_N{N}.bin')
    if os.path.exists(binp):
        b = open(binp, 'rb').read()
        su = struct.unpack_from('<iii', b, 72)[0]
        u = np.frombuffer(b, np.float64, count=su, offset=96).reshape(N - 1, N, N)
        line = 0.5 * (u[N // 2 - 1, N // 2 - 1, :] + u[N // 2 - 1, N // 2, :])
        zc = (np.arange(N) + 0.5) / N
        if os.path.isdir(CLDIR):
            np.savetxt(csvp, np.column_stack([zc, line]), delimiter=',',
                       header=f'Re={Re} N={N}; u on the vertical centreline '
                              f'x=y=1/2\nz,u', comments='# ')
        return zc, line
    if os.path.exists(csvp):
        d = np.genfromtxt(csvp, delimiter=',', comments='#')
        return d[:, 0], d[:, 1]
    raise FileNotFoundError(
        f"need either {binp} (rerun experiments/run_track_a.sh) or {csvp}")


def centreline_umin(Re, N):
    """Minimum of u on x=y=1/2, parabola-refined for sub-cell accuracy."""
    zc, line = centreline_u(Re, N)
    k = int(np.argmin(line))
    y0, y1, y2 = line[k - 1], line[k], line[k + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return y1 - 0.25 * (y0 - y2) * off, zc[k] + off / N


def celik_gci(f1, f2, f3, r21, r32):
    """Celik et al. (2008) apparent order and GCI; index 1 is the finest grid."""
    e21, e32 = f2 - f1, f3 - f2
    s = np.sign(e32 / e21) if e21 != 0 else 1.0
    p = 2.0
    for _ in range(200):
        q = np.log((r21 ** p - s) / (r32 ** p - s))
        p = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
    fext = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    gci = 1.25 * abs(e21 / f1) / (r21 ** p - 1)
    return p, fext, 100 * gci


def main():
    ak_u, ak_w = load_ak()

    print("=" * 74)
    print("FOM vs Albensoeder & Kuhlmann (2005) — Re=1000, cubic cavity, rigid walls")
    print("=" * 74)
    print(f"{'N':>5}  {'u(z) vs A&K':>12}  {'w(x) vs A&K':>12}   "
          f"{'u(z) vs Ghia2D':>15}  {'w(x) vs Ghia2D':>15}")
    prev = None
    for N in (64, 96, 128):
        u, w, ug, wg, _, _ = profiles(1000, N)
        eu, ew = 100 * rel_l2(u, ak_u), 100 * rel_l2(w, ak_w)
        print(f"{N:>5}  {eu:>11.3f}%  {ew:>11.3f}%   "
              f"{100*rel_l2(u,ug):>14.3f}%  {100*rel_l2(w,wg):>14.3f}%")
        if prev:
            pN, pu, pw = prev
            ou = np.log(pu / eu) / np.log(N / pN)
            ow = np.log(pw / ew) / np.log(N / pN)
            print(f"{'':>5}  {'order ' + format(ou, '.2f'):>12}"
                  f"  {'order ' + format(ow, '.2f'):>12}")
        prev = (N, eu, ew)
    print("\n  The A&K columns converge at ~2nd order; the Ghia-2D columns asymptote")
    print("  to a nonzero floor, which is the physical 3D end-wall effect and not a")
    print("  discretisation error.  Comparing a 3D cavity to 2D data cannot converge.")

    # ---- DLRA arm, when Track B has produced it -----------------------------
    dl = []
    for N in (64, 96, 128):
        try:
            u, w, _, _, ud, wd = profiles(1000, N, r=8)
        except OSError:
            continue
        if ud is None:
            continue
        dl.append((N, 100 * rel_l2(ud, ak_u), 100 * rel_l2(wd, ak_w),
                   100 * rel_l2(u, ak_u), 100 * rel_l2(w, ak_w),
                   100 * rel_l2(ud, u), 100 * rel_l2(wd, w)))
    if dl:
        print()
        print("=" * 74)
        print("DLRA (r=8) vs A&K, with its own FOM alongside — Re=1000")
        print("=" * 74)
        print(f"{'N':>5}  {'DLRA vs A&K':>20}  {'FOM vs A&K':>20}  {'DLRA vs FOM':>20}")
        print(f"{'':>5}  {'u':>9} {'w':>10}  {'u':>9} {'w':>10}  {'u':>9} {'w':>10}")
        for N, du, dw, fu, fw, su, sw in dl:
            print(f"{N:>5}  {du:>8.3f}% {dw:>9.3f}%  {fu:>8.3f}% {fw:>9.3f}%  "
                  f"{su:>8.3f}% {sw:>9.3f}%")
        print("\n  The FOM column is the discretisation error, measured independently")
        print("  (Track A). The excess of the DLRA column over it is what rank-8")
        print("  truncation costs — separable here precisely because the FOM's own")
        print("  distance to the reference is known rather than assumed.")

    print()
    print("=" * 74)
    print("Grid convergence — minimum of u on the vertical centreline (Celik 2008)")
    print("=" * 74)
    for Re, grids in ((100, (32, 64, 128)), (1000, (64, 96, 128))):
        N3, N2, N1 = grids
        r21, r32 = N1 / N2, N2 / N3
        print(f"\nRe={Re}  grids {N3}/{N2}/{N1}  (r21={r21:.4f}, r32={r32:.4f})")
        for lab, idx in (("u_min value ", 0), ("z_min location", 1)):
            f3, f2, f1 = [centreline_umin(Re, n)[idx] for n in (N3, N2, N1)]
            p, fext, gci = celik_gci(f1, f2, f3, r21, r32)
            print(f"  {lab}: {f3:+.6f} -> {f2:+.6f} -> {f1:+.6f}")
            print(f"  {'':14s}  p={p:.2f}  Richardson={fext:+.6f}  GCI_fine={gci:.3f}%")
    print("\n  Observed orders of 1.3-1.7 sit below the formal 2nd order of the MAC")
    print("  discretisation; the lid-corner discontinuity is the standard cause and")
    print("  limits the attainable order for any functional near the lid.")


if __name__ == '__main__':
    main()
