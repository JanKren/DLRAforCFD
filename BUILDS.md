# Builds

Four binaries, built from three different sources of the development
repository, produced the paper's results. Each was made with

```sh
make BLAS=openblas FFT=fftw <programs>       # g++ -O3 -march=native, OpenBLAS, FFTW
```

and copied under a name that carries its commit. The Makefile writes the commit
into the binary, which prints it, the build time, the compiler and the command
line at the top of every log.

| build | programs | built | machine | runs |
|---|---|---|---|---|
| `c376698` | `benchmark_dlra` | 2026-12-13 19:16 | `<workstation>` | main campaign `s5_2026-12-13`, all groups; the same binary for the fine-grid campaign `s5_fine_2026-12-13`, group `R8`, and its timings repeated in `s5_fine_time_2026-12-15` |
| `c376698` | `scaling_probe` | 2026-12-14 05:15 | `<workstation>` | the complexity check beyond 4096³ (fine-grid campaign, group `R8`) |
| `c376698-dirty` | `benchmark_dlra` | 2026-12-15 11:19 | `<workstation>` | memory runs `s5_mem_2026-12-15` (the memory of a step, Figure 6(b)) |
| `bc9248d` | `benchmark_dlra` | 2026-09-24 18:56 | `<workstation-2>` | campaign N: the steady Re = 1000 FOM fields |

Machines:

- `<workstation>`: AMD Ryzen 9 9950X under WSL2 (Linux 6.18), 110 GiB of
  memory, GCC 13.3.0, OpenBLAS 0.3.30 (pthreads build, run with one thread),
  FFTW 3. Every timing of the paper was measured there, on one core.
- `<workstation-2>`: two Intel Xeon E5-2640 v4, openSUSE Leap 15.6, GCC 7.5.0,
  OpenBLAS 0.3.25, FFTW 3.3.9.

What each build is:

- `c376698`: the solver of the paper, built from a clean tree. For the main
  campaign `run_s5_campaign.sh` ran its unit tests (16, all
  passed) before the runs and froze the binary (`driver.log` and `check.log`
  in the records). For the fine-grid campaign `run_s5_fine.sh` found
  `benchmark_dlra` up to date and froze the same binary again, compiled
  `scaling_probe` from the same commit, ran `test_fine_start` (passed) and
  stored the sources (`driver_fine.log`, `s5_fine_2026-12-13/bin/src/`). The
  timings of `s5_fine_time_2026-12-15` repeat those of the fine-grid campaign
  on an idle machine with the same binaries.
- `c376698-dirty`: commit `c376698` with uncommitted changes, committed
  afterwards as `4fd954f`: the rounding of the pressure correction answers
  a failed check without copying the factors of its terms. The difference is
  stored in the records (`s5_mem_2026-12-15/bin/solver.diff`) and equals
  `git diff c376698 4fd954f` byte for byte.
- `bc9248d`: the full-order model of September 2026, with the components swept
  one after the other within a stage. The DLRA and the FOM of the later builds
  update the components synchronously by default; `DLRA_SYNC_STAGES=0`
  restores the sweep.

The sources here are those of `4fd954f`. They differ from `c376698` only
in the retry of the rounding in the pressure correction, and a run whose check
never fails gives the same bits with both. `builds/<build>.diff` is the
difference from the sources of a build to the ones here, for the files the
build compiles, and

```sh
builds/rebuild.sh c376698 /path/to/empty/dir
```

copies the sources here, applies the difference in reverse and builds. The
binaries themselves are not archived.

## The same numbers from the sources here

Checked on `<workstation-2>` on 2026-12-15, with GCC 7.5.0, OpenBLAS 0.3.25,
one thread and `DLRA_FFTW_PLAN=estimate`, by building each commit and running
the same short cases with both binaries:

- `c376698` against `4fd954f`: the six cases of the checks of the branch
  `release` (`diag`, `mms`, `oscillating`, `cavity_rank_adaptive`, the `akwp`
  pair and the start on a finer grid) give identical logs and tables, and
  identical saved fields byte for byte. With every rounding of the pressure
  correction forced to retry (`DLRA_FUSED_GAP_TOL=1e-3`, `akwp dlra 64 16 1000`,
  11 steps, 132 retries) the two fields differ by at most 6e-13 relative to
  their largest value, which is rounding.
- `bc9248d` against `4fd954f` with `DLRA_SYNC_STAGES=0`: `akwp fomfft 16 1000`
  to T = 0.5 writes byte-identical FOM fields.

"Identical" means that every printed number and every saved field agree to
the last bit; the provenance headers differ.
