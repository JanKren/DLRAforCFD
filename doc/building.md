# Building

## Requirements

- GCC and GNU Make. The Makefile calls `g++` with its default language
  standard and `-O3 -march=native`. GCC 13.3.0 built the binaries of the
  December campaigns, GCC 7.5.0 those of the steady FOM fields and the check
  records. Other compilers are untested.
- BLAS and LAPACK (`dgemm`, `dgesvd`, `dgeqrf`, `dorgqr`, `dgeqp3`, `dsyev`,
  `dgetrf`, `dgetrs`, `dgttrf`, `dgttrs`).
- FFTW 3 (double precision). The library uses it for the fast sine and cosine
  transforms of the factors, the benchmark for the spectral full-order models.
  Without it (`FFT=none`) the library applies dense N × N transforms, which
  cost O(N² r) per factor instead of O(N r log N), and the spectral FOMs and
  most check cases are not available.
- Python 3 (standard library only) for `checks/compare.py`.

## Make options

| option | default | meaning |
|---|---|---|
| `BLAS=openblas` | system BLAS | link OpenBLAS from `OPENBLAS_DIR` (default `/usr/lib64/openblas-pthreads`, with an rpath) |
| `OPENBLAS_DIR=…` | | library directory of OpenBLAS |
| `FFT=none` | `fftw` | build without FFTW |
| `FFTW_LIBS=…` | `-lfftw3` | link line of FFTW; `-l:libfftw3.so.3` where only the runtime library is installed, `-L/path -lfftw3` elsewhere |
| `CXX=…` | `g++` | compiler |

Add `-B` when changing options: Make does not see a change of flags. The
binaries are built for the CPU they are built on (`-march=native`).

`dlra/fftw_decls.h` and `benchmarks/cavity3d/fftw_r2r.h` include `fftw3.h`
when it exists and otherwise declare the few FFTW functions that are used, so
the programs also build where the FFTW runtime library is installed without
its header.

```sh
make -C benchmarks/cavity3d BLAS=openblas            # benchmark_dlra, scaling_probe
make -C benchmarks/cavity3d BLAS=openblas check      # 16 unit tests
checks/Allcheck             BLAS=openblas            # all of the above and the check cases
```

## Threads and determinism

The programs are serial. Run them with `OPENBLAS_NUM_THREADS=1` (and
`OMP_NUM_THREADS=1`); the checks set both. With one thread a binary gives the
same numbers on every run, to the last bit, with one exception: the spectral
FOM lets FFTW choose its algorithms by timing them, which can change the last
bits of the FOM between runs. `DLRA_FFTW_PLAN=estimate` fixes the choice; the
checks set it. A different compiler, BLAS library or CPU changes the rounding,
and low-rank states can amplify such differences: truncation at a rank inside
a cluster of close singular values, or a near tie in the selection of points
and fibers, decides which directions are kept
([KNOWN_ISSUES.md](../KNOWN_ISSUES.md)).

## Provenance header

Every run starts with a header that identifies it:

```
--- run provenance ---------------------------------------
  commit      : <commit of this repository; "-dirty" with local changes>
  built       : <compile date and time>
  compiler    : gcc <version>
  host        : <machine>
  started     : <date and time>
  argv        : <command line>
  OMP_NUM_THREADS=1  OPENBLAS_NUM_THREADS=1
  OpenMP      : disabled (serial build)
  OpenBLAS    : <thread count measured at run time, when linked>
  FFT         : <whether FFTW is built in>
  lid datum   : exact source (default) or projected
  source      : exact, unprojected (default) or projected (DLRA_SOURCE_PROJ)
  stages      : synchronous (default) or component sweep
  convection  : points and fibres (default) or slices
  p forcing   : exact unprojected source (default)
  1D bases    : fast sine/cosine transforms (default with FFTW)
----------------------------------------------------------
```

Keep it with any result: it records the build, the switches and the threads.

## The machines of the paper's runs

The runs of the December campaigns, behind every figure and table, were made
on one core of an AMD Ryzen 9 9950X under WSL2 (GCC 13.3.0, OpenBLAS 0.3.30
with one thread). The steady FOM fields at Re = 1000 that serve as starts and
references were computed in September 2026 on an Intel Xeon E5-2640 v4
workstation (GCC 7.5.0, OpenBLAS 0.3.25, FFTW 3.3.9). `BUILDS.md` on the
branch `paper-runs` gives the details.
