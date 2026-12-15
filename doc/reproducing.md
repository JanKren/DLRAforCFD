# Reproducing the paper

## What is where

| | |
|---|---|
| branch `release` (this one) | the solver, documented, with checks |
| branch `paper-runs` | the sources of the builds behind the results, the campaign scripts that launched the runs, the text records of every run (logs and tables), and the scripts that regenerate the figures and tables |
| data archive | the records together with the solution fields and Tucker snapshots: 4373 files, 13.8 GiB; `experiments/paper_results/publication_inputs.json` on `paper-runs` lists each of them with its size and SHA-256 |

The data archive will be deposited on Zenodo under the Creative Commons
Attribution 4.0 license, with a persistent identifier, on acceptance of the
paper. Until then it is available from the corresponding author on request.

## Figures and tables from the archived runs

No simulation is needed. With Python 3, NumPy, SciPy and Matplotlib
(`experiments/paper_results/requirements-publication.txt`):

```sh
git clone --branch paper-runs https://github.com/JanKren/DLRAforCFD dlra-paper-runs
cd dlra-paper-runs
python3 -m pip install -r experiments/paper_results/requirements-publication.txt
cd experiments/cavity3d/data && unzip /path/to/the/archive.zip && cd -
python3 experiments/paper_results/reproduce_paper.py --data experiments/cavity3d/data --out /path/to/output
```

The script first checks every input against its recorded size and SHA-256 and
stops if one is missing or differs; `--check-only` verifies the data and
stops. It then writes the figures to `output/figures/` and the numbers behind
the text and the tables to `output/numbers/`. The table of
[experiments.md](experiments.md#the-papers-results) names the script behind
each figure and table.

## Repeating runs

Every log in the records starts with the provenance header of its run
([building.md](building.md#provenance-header)), and every run directory holds
a `command.txt` with its command line and environment. To repeat a run, build
this branch and give that command line in an empty directory, with the same
`DLRA_*` variables. Runs that start from a saved field (`DLRA_AKWP_START`,
`DLRA_AKFINE_SRC`) need that field from the archive.

The paper's runs used the builds listed in `BUILDS.md` on `paper-runs`. On
another machine than theirs, expect the differences described in
[KNOWN_ISSUES.md](../KNOWN_ISSUES.md). On one core, rank 24 on 1024³ cells
takes about 54 minutes per unit of simulated time (Section 5.5 of the paper).
