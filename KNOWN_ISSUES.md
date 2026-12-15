# Known issues

- **Bitwise reproducibility is per build and machine.** With one thread a
  binary repeats its numbers to the last bit, provided the spectral FOM plans
  its transforms with `DLRA_FFTW_PLAN=estimate` (by default FFTW chooses its
  algorithms by timing them, which can change the last bits of the FOM between
  runs). Another compiler, BLAS library or CPU changes the rounding, and a
  low-rank state can amplify that: when the truncation rank falls inside a
  cluster of close singular values, or two candidates of the selection of
  points and fibers are nearly tied, round-off decides which directions are
  kept. The checks therefore compare exactly only on the machine of the records.
- **Builds are not portable.** The Makefile compiles with `-march=native`;
  build on the machine where you run.
- **Timings depend on the machine and the BLAS library.** The paper's timings
  were measured on one core of an AMD Ryzen 9 9950X under WSL2 with OpenBLAS and
  one thread. With reference (netlib) BLAS the dense full-order model is several
  times slower than with OpenBLAS, which changes every DLRA-to-FOM cost ratio.
- **The randomized rounding has an empirical acceptance test.** When an
  a-posteriori estimate says the bases of a rounding of Tucker sums are too
  narrow, the rounding takes a projected power step at the same width, at most
  two, and then returns even if the estimate is still above its threshold
  (`round_tucker_sum`, `tucker_sum_power_step` in `dlra/tucker.h`). The stage
  profile of `memprobe` (`DLRA_ROUND_PROFILE=1`) counts the retries.
- **Names and comments refer to the development.** The code calls the two
  pressure corrections PISO and SIMPLE (`PressureCorrectionSIMPLE`,
  `step_piso_tucker`), and comments speak of V-DEIM, slices, review items,
  campaign names and dates. They are kept so that the sources stay identical to
  the ones that produced the paper; [doc/method.md](doc/method.md) and
  [doc/experiments.md](doc/experiments.md) use the terms of the paper.
- **Development modes.** `benchmark_dlra` has more modes than the paper uses,
  and its usage text is out of date ([doc/experiments.md](doc/experiments.md)).
  Only the modes of the paper are covered by the checks.
- **Files in the working directory.** Modes write to `data/` and some reuse what
  they find there (FOM caches, prepared fields). Run each experiment in its own
  directory, as the checks do.
- **FFTW link line.** `-lfftw3` needs the development link of the library;
  where only `libfftw3.so.3` is installed, build with
  `FFTW_LIBS=-l:libfftw3.so.3`.
- **A unit test writes to `/tmp`.** `test_fom_cache` works in a directory it
  creates as `/tmp/dlra-cache-test-XXXXXX` and leaves it behind (a few kB).
- **Serial only.** The programs use one thread; parallel performance is outside
  the scope of the paper.
