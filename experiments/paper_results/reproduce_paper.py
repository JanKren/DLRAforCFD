#!/usr/bin/env python3
"""Rebuild publication figures and key result tables from a frozen input package.

    python3 reproduce_paper.py --data experiments/cavity3d/data --out <dir>
        [--check-only | --freeze-inputs]

Writes every figure of Section 5 and Appendix A to <dir>/figures and the
numbers behind the text and tables to <dir>/numbers (see result_manifest.json
for which script makes which float).

Default execution verifies every required file against publication_inputs.json
before writing output. --freeze-inputs is a maintainer operation after reviewing
new campaign results; it records actual reads and creates a new input manifest.
This command performs analysis only, never CFD simulations or publication.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'publication_inputs.json'
# The data root (--data) holds the Section 5 campaign of run_s5_campaign.sh and
# the FOM archive of track N, as in experiments/cavity3d/data/.
CAMPAIGN = 's5_2026-12-13'     # the re-run of the Section 5 review (13 December 2026)
ARCHIVE = 'ref_re1000_2026-12-02/dlra_re1000_fields_2026-12-02'
FINE = 's5_fine_2026-12-13'     # group R8 (run_s5_fine.sh): beyond the FOM's reach
FINE_TIME = 's5_fine_time_2026-12-15'   # R8 time phase, repeated on an idle machine
MEM = 's5_mem_2026-12-15'       # Figure 6(b) memory runs after the fix of the corrector's retry


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(data, manifest):
    problems = []
    for row in manifest['files']:
        rel = Path(row['path'])
        if rel.is_absolute() or '..' in rel.parts or str(rel) != row['path']:
            problems.append(f"noncanonical path: {row['path']}")
            continue
        path = data / rel
        if not path.resolve().is_relative_to(data.resolve()):
            problems.append(f"input escapes data root: {row['path']}")
            continue
        if not path.is_file():
            problems.append(f"missing: {row['path']}")
        elif path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
            problems.append(f"changed: {row['path']}")
    if problems:
        raise SystemExit('Publication data verification failed:\n' + '\n'.join(problems[:30]) +
                         f'\n{len(problems)} incompatible or missing inputs; no figures generated.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--freeze-inputs', action='store_true')
    a = parser.parse_args()
    if a.check_only and a.freeze_inputs:
        parser.error('--check-only cannot be combined with --freeze-inputs')
    data, out = a.data.resolve(), a.out.resolve()
    if not a.freeze_inputs:
        verify(data, json.loads(MANIFEST.read_text()))
    if a.check_only:
        print('All frozen publication inputs verified.')
        return
    out.mkdir(parents=True, exist_ok=True)
    fig = out / 'figures'
    fig.mkdir(exist_ok=True)
    s5, arch = data / CAMPAIGN, data / ARCHIVE
    env = os.environ.copy()
    env.update(PAPER_DATA=str(data), S5_DATA=str(s5), S5_FOM_ARCHIVE=str(arch), S5_FINE=str(data / FINE),
               S5_FINE_TIME=str(data / FINE_TIME), S5_MEM=str(data / MEM),
               S5_FIGDIR=str(fig), S5_NUMBERS=str(out / 'numbers'),
               DLRA_SCHEM_RE1000=str(arch / 'track_n_continuation_2026-09-24/steady_p20/data/akwp_fom_Re1000_N128.bin'),
               DLRA_SCHEM_OUT=str(fig / 'problem_schematics.pdf'),
               DLRA_SCHEM_PNG=str(out / 'problem_schematics_preview.png'),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MPLCONFIGDIR=str(out / 'matplotlib'))
    (out / 'numbers').mkdir(exist_ok=True)
    # One task per group of floats of Section 5 and Appendix A; the order matters
    # (plot_s5_workprecision.py reads the per-state errors plot_s5_re1000.py writes).
    tasks = [
        ('fibers', 'plot_points_fibers.py'),                         # fig:fibers (Introduction, no data)
        ('schematic', 'plot_problem_schematics.py'),                 # Figure fig:problems
        ('verification', 'plot_s5_verification.py'),                 # fig:verification
        ('price', 'plot_s5_price.py', '--recompute'),               # tab:price, fig:price
        ('scaling', 'plot_s5_scaling.py'),                           # fig:cavity-scaling
        # fig:centerline-ak: centerline_re1000_ak.pdf and, as its bottom row
        # (panels e-g), cavity_spatial_row_re1000_N192_r16.pdf.
        ('re1000', 'plot_s5_re1000.py', '--recompute'),
        ('fine', 'analyze_s5_fine.py'),                              # Section 5.5 beyond the FOM (R8)
        ('workprecision', 'plot_s5_workprecision.py'),               # tab:re1000, fig:work-precision-field
        ('adaptive', 'plot_s5_adaptive.py'),                         # fig:adaptive-re
    ]
    if (HERE / 'plot_s5_appendix.py').exists():
        tasks.append(('appendix', 'plot_s5_appendix.py'))           # tab:checks, Appendix A
    records = []
    for name, script, *args in tasks:
        record = out / (name + '.inputs.json')
        env['PAPER_INPUT_RECORD'] = str(record)
        print(f'Running {name}', flush=True)
        with (out / (name + '.txt')).open('w') as log:
            subprocess.run([sys.executable, str(HERE / 'publication_worker.py'), str(HERE / script), *args],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        records.extend(json.loads(record.read_text()))
    if a.freeze_inputs:
        paths = set(records)
        # Keep the provenance of every run that was read: its command.txt and log.
        for rel in list(paths):
            parts = Path(rel).parts
            if parts[0] in (CAMPAIGN, FINE, FINE_TIME, MEM) and len(parts) >= 3:
                run = data / parts[0] / parts[1] / parts[2]
                paths.update(str(p.relative_to(data)) for p in run.glob('command.txt'))
                paths.update(str(p.relative_to(data)) for p in run.glob('*.log'))
        for extra in [f'{CAMPAIGN}/driver.log', f'{CAMPAIGN}/MACHINE_STATE_run.txt', f'{FINE}/driver_fine.log',
                      f'{FINE_TIME}/driver_fine.log', f'{FINE_TIME}/loadavg.tsv', f'{FINE_TIME}/README.txt',
                      f'{MEM}/bin/solver.diff', f'{MEM}/bin/README.txt', f'{MEM}/steadymem.out',
                      f'{ARCHIVE}/SHA256SUMS', f'{ARCHIVE}/MANIFEST.md']:
            paths.add(extra)
        # the FOM over the sampling windows (campaign phase fomext): their commands and logs
        for ref in (data / CAMPAIGN / 'refs').glob('fomext*'):
            paths.update(str(p.relative_to(data)) for p in ref.glob('command.txt'))
            paths.update(str(p.relative_to(data)) for p in ref.glob('*.log'))
        # the machine record and source copies of the R8 build (run_s5_fine.sh build)
        paths.update(str(p.relative_to(data)) for p in (data / FINE / 'bin').rglob('*')
                     if p.is_file() and not p.name.startswith(('benchmark_dlra_', 'scaling_probe_')))
        paths = sorted(p for p in paths if (data / p).is_file())
        rows = [dict(path=p, bytes=(data / p).stat().st_size, sha256=sha256(data / p)) for p in paths]
        MANIFEST.write_text(json.dumps(dict(version=3, date=__import__('datetime').date.today().isoformat(),
                                            campaign=CAMPAIGN, fine=FINE,
                                            archive=ARCHIVE, files=rows), indent=2) + '\n')
        print(f'Froze {len(rows)} files, {sum(r["bytes"] for r in rows)/2**30:.2f} GiB', flush=True)
    print(f'Publication analysis complete: {out}', flush=True)


if __name__ == '__main__':
    main()
