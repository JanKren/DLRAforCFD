#!/usr/bin/env python3
"""Compare the output of a check run with its record.

    compare.py RECORD RUN [--rtol R] [--atol A] [--report]

RECORD and RUN are logs or text tables. Lines that describe the build, the
machine or the start time are skipped, timings and memory are masked, and runs
of blanks count as one blank; everything else must agree. Words must be
identical. Numbers must be identical (exact mode, the default), or satisfy
|a - b| <= atol + rtol * max(|a|, |b|) when --rtol or --atol is given.

Exit status: 0 identical, 1 within the tolerance, 2 different or not
comparable. --report prints the largest relative difference.
"""
import argparse
import math
import re
import sys

# Lines that depend on the build, the machine or the clock.
SKIP = re.compile(r'^\s*((commit|built|compiler|host|started|argv|OpenBLAS|OpenMP)\s*:'
                  r'|OMP_NUM_THREADS=)')
# Timings, memory, and the cache file names of the development builds.
MASKS = [
    (re.compile(r'[-+0-9.eE]+(\s*)ms/step'), r'<t>\1ms/step'),
    (re.compile(r'wall time [-+0-9.eE]+ s'), 'wall time <t> s'),
    (re.compile(r'[-+0-9.eE]+ s wall time'), '<t> s wall time'),
    (re.compile(r'planning [-+0-9.eE]+ s'), 'planning <t> s'),
    (re.compile(r'peak RSS [-+0-9.eE]+ MB'), 'peak RSS <m> MB'),
    (re.compile(r'[-+0-9.eE]+(\s*)MiB'), r'<m>\1MiB'),
    (re.compile(r'start-up [-+0-9.eE]+ s'), 'start-up <t> s'),
    (re.compile(r"data/fom_cache_[^' ]*"), 'data/fom_cache_<name>'),
]
NUMBER = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')


def lines(path):
    out = []
    with open(path, encoding='utf-8', errors='replace') as stream:
        for raw in stream:
            line = raw.rstrip('\n')
            if SKIP.match(line):
                continue
            for pattern, repl in MASKS:
                line = pattern.sub(repl, line)
            out.append(' '.join(line.split()))
    return out


def split(line):
    return NUMBER.sub('#', line), [float(m.group(0)) for m in NUMBER.finditer(line)]


def compare(record, run, rtol, atol):
    a, b = lines(record), lines(run)
    if len(a) != len(b):
        return 2, f'{len(a)} lines in the record, {len(b)} in the run', None
    worst = None          # largest relative difference above atol
    exact = True
    for k, (la, lb) in enumerate(zip(a, b), 1):
        if la == lb:
            continue
        exact = False
        ta, na = split(la)
        tb, nb = split(lb)
        if ta != tb or len(na) != len(nb):
            return 2, f'line {k} differs in its words:\n  - {la}\n  + {lb}', worst
        for x, y in zip(na, nb):
            if x == y:
                continue
            if math.isnan(x) or math.isnan(y):
                return 2, f'line {k}: not a number\n  - {la}\n  + {lb}', worst
            if abs(x - y) <= atol:
                continue
            scale = max(abs(x), abs(y))
            rel = abs(x - y) / scale
            if worst is None or rel > worst[0]:
                worst = (rel, k, x, y)
            if abs(x - y) > atol + rtol * scale:
                return 2, f'line {k}: {x!r} against {y!r}\n  - {la}\n  + {lb}', worst
    if exact:
        return 0, 'identical', None
    if worst is None:
        return 1, f'within the tolerance, differences below {atol:g} only', None
    return 1, f'within the tolerance, largest relative difference {worst[0]:.1e}', worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('record')
    parser.add_argument('run')
    parser.add_argument('--rtol', type=float, default=0.0)
    parser.add_argument('--atol', type=float, default=0.0)
    parser.add_argument('--report', action='store_true')
    a = parser.parse_args()
    try:
        status, message, worst = compare(a.record, a.run, a.rtol, a.atol)
    except (OSError, ValueError) as error:   # a missing or unreadable file is a failure
        print(f'not comparable: {error}')
        sys.exit(2)
    print(message)
    if a.report and worst:
        print(f'  largest relative difference {worst[0]:.3e} at line {worst[1]}: {worst[2]!r} / {worst[3]!r}')
    sys.exit(status)


if __name__ == '__main__':
    main()
