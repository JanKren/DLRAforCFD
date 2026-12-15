# DLRAforCFD: code and records of the paper's runs

This branch holds, as they were used, the code and the records behind the
results of

> Benjamin Carrel and Jan Kren, *Dynamical low-rank approximation for the 3D
> incompressible Navier–Stokes equations on staggered grids*, submitted to the
> Journal of Computational Physics (2026).

It was assembled on 2026-12-15 from the development repository: the sources of
the solver at commit `4fd954f`, the campaign scripts and the analysis
scripts at commit `dce5379`, and the text records of the data archive. For
the documented solver, with build instructions and checks, see the branch
`release`; it holds the same solver sources. Figure, table and section numbers
refer to the manuscript version of 2026-12-15.

## Contents

| path | what it is |
|---|---|
| `PSI-BOIL/Src/DLRA/` | the library headers as built for the runs (the library was developed in the source tree of PSI-BOIL; no other PSI-BOIL file is included) |
| `experiments/cavity3d/` | the benchmark program, the scaling probe, the unit tests and the Makefile of the development repository |
| `experiments/run_s5_rerun.sh`, `experiments/run_s5_campaign.sh`, `experiments/run_s5_fine.sh` | the scripts that built the solver and launched every run of the campaigns: the first calls the other two in order |
| `experiments/cavity3d/data/` | the records: the 1041 text files of the data archive (run logs, command lines, tables, driver logs, build and test logs), in the layout of the archive |
| `experiments/paper_results/reproduce_paper.py` | regenerates the figures, the tables and the numbers of the text from the archived data |
| `experiments/paper_results/result_manifest.json` | each figure and table with its runs, method, reference and analysis |
| `experiments/paper_results/publication_inputs.json` | the 4373 archived inputs of the analysis with size and SHA-256 |
| `experiments/paper_results/*.py` | the analysis and plotting scripts that `reproduce_paper.py` runs |
| `experiments/paper_results/s5_numbers/` | the numbers behind the text, as computed for this manuscript version |
| `experiments/paper_results/cavity/albensoeder_kuhlmann_2005/` | the reference data of Albensoeder and Kuhlmann (2005), Tables 5 and 6 |
| `BUILDS.md`, `builds/` | which build produced which result, and the sources of each build as a difference to the ones here |
| `OMITTED.tsv` | the 3332 binary files of the data archive (solution fields and Tucker snapshots), with size and SHA-256 |
| `SCRUBBED.tsv` | the files in which machine paths and names were replaced (below) |
| `MANIFEST.json` | the SHA-256 of every file here and the source commits |

## Campaigns

| campaign | driver | build | content | results |
|---|---|---|---|---|
| `s5_2026-12-13` | `run_s5_campaign.sh` | `c376698` | groups `refs`, `R1`–`R7`, `R1S`, `R1M`, `RA`: verification, cost, Re = 1000 up to 256³, interpolatory against orthogonal DLRA, rank adaptivity, the checks of Appendix A | Figures 5–10, Tables 3, 5 and A.1 |
| `s5_fine_2026-12-13` | `run_s5_fine.sh` | `c376698` | group `R8`: 512³ and 1024³ cells, the complexity check beyond 4096³ | Figures 6–8, Table 4, Section 5.5 |
| `s5_fine_time_2026-12-15` | `run_s5_fine.sh` (phase `time`) | `c376698`, the binaries of `s5_fine_2026-12-13` | the timings of group `R8` repeated on an idle machine | Figure 8, Table 4 |
| `s5_mem_2026-12-15` | `run_s5_campaign.sh` (phase `steadymem`) | `c376698-dirty` (the sources of `4fd954f`) | the memory of a step, measured again after the change of the retry in the pressure correction | Figure 6(b) |
| N (`ref_re1000_2026-12-02/…/track_n_continuation_2026-09-24`) | — | `bc9248d` | the steady Re = 1000 FOM fields that serve as starts and references | Figures 4, 7–9, Tables 3–5 |

The groups of the main campaign, the modes and switches of their runs, and the
analysis behind every figure and table are listed in `doc/experiments.md` on
the branch `release` and, run by run, in `result_manifest.json`. Each run
directory holds `command.txt` (environment and command line), the log, whose
provenance header names the build, and `data/`. `driver.log` and
`driver_fine.log` record the builds, the unit tests, the checksums of the
reference fields, and the start and end of every run.

## Reproducing the figures and tables

```sh
python3 -m pip install -r experiments/paper_results/requirements-publication.txt
cd experiments/cavity3d/data && unzip -o /path/to/the/archive.zip && cd -
python3 experiments/paper_results/reproduce_paper.py --data experiments/cavity3d/data --out /path/to/output
```

The archive adds the binary fields to the records here (its copies of the
records carry the original paths). `reproduce_paper.py` checks every input
against `publication_inputs.json` before it starts.

## What differs from the development repository

- In the records, drivers and scripts, machine paths and names are replaced by
  placeholders: `<repo>` for the development repository, `<home>` and
  `<winhome>` for home directories, `<workstation>` for the AMD Ryzen 9 9950X
  (WSL2) of the December campaigns and `<workstation-2>` for the Intel Xeon
  workstation of September. [SCRUBBED.tsv](SCRUBBED.tsv) lists the files
  concerned with their SHA-256 before and after (for a record, the one before is
  that of `publication_inputs.json` and of the data archive); nothing else in
  them was changed.
- The scripts read the data directory from environment variables
  (`PAPER_DATA`, `S5_DATA` and others); `reproduce_paper.py` sets them.
- The Makefile is that of the development repository: `make BLAS=openblas
  FFT=fftw benchmark_dlra scaling_probe` builds the paper's programs, but some
  other targets refer to files that are not included.

## Licence

MIT ([LICENSE](LICENSE)); notices in [NOTICE.md](NOTICE.md).
