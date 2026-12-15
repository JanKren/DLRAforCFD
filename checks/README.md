# Checks

```sh
checks/Allcheck BLAS=openblas               # build, unit tests, check cases
checks/Allcheck --no-build                  # run with the programs already built
CASES_SELECTED="cavity_diag cavity_akwp" checks/Allcheck --no-build
```

`Allcheck` passes its arguments to `make` and adds `FFT=fftw`. It prints one
line for the unit tests and one per case, and exits with status 0 when nothing
failed. Run output goes to `checks/run/`.

## Unit tests

`make check` in `benchmarks/cavity3d` runs 16 tests: Tucker operations
and mode products, the randomized rounding and the joint rounding of the
corrections, the interpolatory projector, the strict PERK2 step, the
φ-function quadrature, the convection on slices and at points and fibers
against the dense stencil, the fast sine and cosine transforms, the discrete
MAC identities, the low-rank Poisson solve (sketched and Krylov), the
rank-adaptive step, the identity of the FOM cache and the fine-grid start.

## Check cases

Six short runs, defined in [cases.sh](cases.sh), each in an empty directory:

| case | command | covers |
|---|---|---|
| `cavity_diag` | `benchmark_dlra diag 16 100 4 0.1` | the default DLRA at rank 4 and the matched spectral FOM, Re = 100 |
| `cavity_mms` | `benchmark_dlra mms 16 100 16 0.1` | the manufactured solution with exact forcing; the full-rank DLRA equals the FOM |
| `cavity_oscillating` | `benchmark_dlra oscillating 16 100 1 1` with `DLRA_RANKS=8` | the time-dependent lid source and the FOM in lockstep |
| `cavity_adaptive` | `benchmark_dlra cavity_rank_adaptive 100 16 1e-4 4 2 16`, 40 steps | the rank-adaptive scheme |
| `cavity_akwp` | `akwp fomfft 16 1000`, then `akwp dlra 16 8 1000`, T = 0.5 | the FOM field written by one process and the DLRA compared with it in another |
| `cavity_fine_start` | `akwp fomfft 16 1000`, then `akfine 16 32 8 1000`, T = 0.2 | the start on 32³ cells from the 16³ FOM field, without fine-grid arrays |

Each case compares its log and the text tables it writes with
`reference/<case>/`. Provenance lines (commit, build time, compiler, host,
start time, command line, BLAS threads), timings and memory are not compared.
The result is

- **identical to the record**: every remaining word and number agrees;
  "fields byte for byte" adds that the binary fields the case writes have the
  SHA-256 of `reference/<case>/SHA256SUMS`;
- **within the tolerance**: numbers differ by at most `ATOL + RTOL·|value|`
  (defaults 1e-12 and 1e-2), as expected with another compiler, BLAS or CPU;
- **FAIL**: a word, a line count or a number differs by more; the difference is
  written to `checks/run/<case>/difference.txt`.

`Allcheck` sets `DLRA_FFTW_PLAN=estimate`. By default the spectral FOM lets
FFTW choose its algorithms by timing them (`FFTW_MEASURE`), and the choice can
change the last bits from one run to the next: the divergence of the FOM in
`cavity_diag`, a number of order 1e-16, differed between two runs of the same
binary. With `FFTW_ESTIMATE` the choice is fixed. The library's own transforms
always use `FFTW_ESTIMATE`.

## The records

The records in `reference/` were written on 2026-12-15 by a build of these
sources on an Intel Xeon E5-2640 v4 workstation (openSUSE Leap 15.6, GCC 7.5.0,
OpenBLAS 0.3.25 with one thread, FFTW 3.3.9); their provenance headers are kept.
On that machine every case repeats its record exactly, fields included. The
paper's runs were made with GCC 13.3.0 and OpenBLAS 0.3.30 on another machine,
so there the comparison uses the tolerance.
