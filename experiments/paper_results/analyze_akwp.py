#!/usr/bin/env python3
"""Work-precision against Albensoeder & Kuhlmann (2005), Re=1000 (Tier 1 item 2).

Reads the outputs of `benchmark_dlra akwp` from one directory:
  akwp_fomfft_Re1000_N<N>.csv / akwp_dlra_Re1000_N<N>_r<r>.csv   profiles
  akwp_fom_Re1000_N<N>.bin    / akwp_dlra_Re1000_N<N>_r<r>.bin    final fields
  *.log                                                         wall times
and prints, per run: relative L2 error of the centreline profiles against the
A&K samples (u(z), w(x)) -- for the FOM also against Ghia's 2D data, for the
DLRA also against the same-grid FOM at the same stations --, the full-field
error of each DLRA run against the same-grid FOM, and the stepping wall time.
--timing TDIR takes the per-step cost from pinned timing logs
(run_timing_pinned.sh: t_N<N>_<arm>_<k>.log, fastest repetition) and reports
it per unit of simulated time, ms/step x N/0.3 (dt = 0.3/N at Re=1000), the
cost axis that compares grids.  With --plot it draws error against that cost
(or the wall time without --timing), the work-precision figure.

  python3 analyze_akwp.py DIR [--timing TDIR] [--plot out.pdf]
"""
import argparse
import glob
import os
import re
import struct
import sys

import numpy as np

# analyze_track_a takes its repo root from sys.argv at import time; hide ours
# so that it uses its default (the repo containing this file).
_argv, sys.argv = sys.argv, sys.argv[:1]
from analyze_track_a import load_ak, rel_l2  # noqa: E402
sys.argv = _argv


def read_profiles(path, dlra):
    d = np.genfromtxt(path, delimiter=',', skip_header=2)
    z, x = d[:, 0], d[:, 4]
    u = d[:, 3] if dlra else d[:, 2]
    w = d[:, 7] if dlra else d[:, 6]
    return u[np.argsort(z)], w[np.argsort(x)]


def read_ghia(path):
    d = np.genfromtxt(path, delimiter=',', skip_header=2)
    return d[np.argsort(d[:, 0]), 1], d[np.argsort(d[:, 4]), 5]


def pinned_ms(tdir, N, arm):
    """Fastest repetition of a pinned timing arm, ms/step (nan if absent)."""
    best = float('nan')
    for lg in glob.glob(os.path.join(tdir, f't_N{N}_{arm}_*.log')):
        m = re.search(r'\(([\d.]+) ms/step\)', open(lg, errors='replace').read())
        if m and not float(m.group(1)) >= best:
            best = float(m.group(1))
    return best


def track_s_ms(tdir, N, arm):
    """Median ms/step of a track_s arm (run_timing_s.sh): akwp_N<N>_<arm>_rep<k>.log,
    or consist_N<N>_<arm>_rep<k>.log for the N=128 FOM and r=16, over the
    repetitions whose last attempt the driver logs mark OK (nan if absent).
    The *_disturbed<k>.log files are discarded attempts and never read."""
    import statistics
    last = {}
    for lg in sorted(glob.glob(os.path.join(tdir, 'driver*.log'))):
        for line in open(lg, errors='replace'):
            m = re.search(r'\] (\S+) rep (\d+) try (\d+) rc=\d+ (OK|DISTURBED)', line)
            if m:
                key = (m.group(1), int(m.group(2)))
                if key not in last or int(m.group(3)) >= last[key][0]:
                    last[key] = (int(m.group(3)), m.group(4))
    vals = []
    for stem in (f'akwp_N{N}_{arm}', f'consist_N{N}_{arm}'):
        for lg in glob.glob(os.path.join(tdir, f'{stem}_rep*.log')):
            k = re.search(r'_rep(\d+)\.log$', lg)
            if not k or last.get((stem, int(k.group(1))), (0, 'OK'))[1] != 'OK':
                continue
            t = re.search(r'\(([\d.]+) ms/step\)', open(lg, errors='replace').read())
            if t:
                vals.append(float(t.group(1)))
    return statistics.median(vals) if vals else float('nan')


def read_fields(path):
    with open(path, 'rb') as f:
        hdr = struct.unpack('<4i', f.read(16))
        comps = []
        for _ in range(3):
            n = struct.unpack('<Q', f.read(8))[0]
            comps.append(np.frombuffer(f.read(8 * n), dtype='<f8'))
    return hdr, comps


def wall_time(logdir, stem):
    """Stepping wall time from the run's log (the line report_end prints)."""
    for lg in glob.glob(os.path.join(logdir, '*.log')):
        txt = open(lg, errors='replace').read()
        if stem in txt:
            m = re.search(r'stepping wall time ([\d.]+) s', txt)
            if m:
                return float(m.group(1))
    return float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--logs', default=None, help='log directory (default: DIR)')
    ap.add_argument('--timing', default=None, help='pinned timing directory')
    ap.add_argument('--plot', default=None)
    a = ap.parse_args()
    logdir = a.logs or a.dir
    ak_u, ak_w = load_ak()

    rows, fom_prof = [], {}
    for p in sorted(glob.glob(os.path.join(a.dir, 'akwp_fomfft_Re1000_N*.csv'))):
        N = int(re.search(r'_N(\d+)\.csv', p).group(1))
        u, w = read_profiles(p, dlra=False)
        ug, wg = read_ghia(p)
        fom_prof[N] = (u, w)
        rows.append(dict(kind='FOM', N=N, r=None, eu=rel_l2(u, ak_u), ew=rel_l2(w, ak_w),
                         t=wall_time(logdir, f'akwp_fomfft_Re1000_N{N}.csv'), field=None,
                         extra=f'vs Ghia {100*rel_l2(u, ug):.2f}% / {100*rel_l2(w, wg):.2f}%',
                         ms=pinned_ms(a.timing, N, 'fom_etd2inc') if a.timing else float('nan')))
    for p in sorted(glob.glob(os.path.join(a.dir, 'akwp_dlra_Re1000_N*_r*.csv'))):
        N, r = map(int, re.search(r'_N(\d+)_r(\d+)\.csv', p).groups())
        u, w = read_profiles(p, dlra=True)
        field = None
        fb = os.path.join(a.dir, f'akwp_fom_Re1000_N{N}.bin')
        db = os.path.join(a.dir, f'akwp_dlra_Re1000_N{N}_r{r}.bin')
        if os.path.exists(fb) and os.path.exists(db):
            _, F = read_fields(fb)
            _, D = read_fields(db)
            field = [np.linalg.norm(d - f) / np.linalg.norm(f) for d, f in zip(D, F)]
        extra = ''
        if N in fom_prof:
            extra = (f'vs FOM at stations {100*rel_l2(u, fom_prof[N][0]):.3f}% / '
                     f'{100*rel_l2(w, fom_prof[N][1]):.3f}%')
        rows.append(dict(kind=f'DLRA r={r}', N=N, r=r, eu=rel_l2(u, ak_u), ew=rel_l2(w, ak_w),
                         t=wall_time(logdir, f'akwp_dlra_Re1000_N{N}_r{r}.csv'), field=field,
                         extra=extra,
                         ms=pinned_ms(a.timing, N, f'dlra_r{r}') if a.timing else float('nan')))

    print('Work-precision, Re=1000, cubic cavity, against Albensoeder & Kuhlmann (2005)')
    for rw in rows:
        rw['cost'] = rw['ms'] * rw['N'] / 0.3 / 1e3   # s per unit simulated time
    print(f"{'solver':<11} {'N':>4} {'u(z) vs AK':>11} {'w(x) vs AK':>11} {'wall (s)':>10}"
          f" {'ms/step':>8} {'s/unit t':>9}   field error vs same-grid FOM (u, v, w); stations")
    for rw in sorted(rows, key=lambda q: (q['kind'], q['N'])):
        fe = '' if rw['field'] is None else '  '.join(f'{e:.2e}' for e in rw['field'])
        print(f"{rw['kind']:<11} {rw['N']:>4} {100*rw['eu']:>10.2f}% {100*rw['ew']:>10.2f}% "
              f"{rw['t']:>10.1f} {rw['ms']:>8.0f} {rw['cost']:>9.0f}   {fe}  {rw['extra']}")

    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size': 11, 'font.family': 'serif', 'axes.grid': True,
                             'grid.alpha': 0.3, 'savefig.dpi': 300})
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
        for kind in sorted({q['kind'] for q in rows}):
            xkey = 'cost' if a.timing else 't'
            pts = sorted((q for q in rows if q['kind'] == kind), key=lambda q: q[xkey])
            t = [q[xkey] for q in pts]
            for i, key in enumerate(('eu', 'ew')):
                ax[i].loglog(t, [100 * q[key] for q in pts], 'o-', label=kind)
                for q in pts:
                    ax[i].annotate(str(q['N']), (q['t'], 100 * q[key]), fontsize=7,
                                   textcoords='offset points', xytext=(3, 3))
        for i, name in enumerate(('$u(z)$', '$w(x)$')):
            ax[i].set_xlabel('CPU s per unit simulated time (one core)' if a.timing
                             else 'wall time to $T$ (s, one core)')
            ax[i].set_ylabel(f'{name} error vs. A&K (%)')
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(a.plot)
        print(f'wrote {a.plot}')


if __name__ == '__main__':
    main()
