# Notices

Copyright (c) 2026 Benjamin Carrel and Jan Kren.

Distributed under the MIT licence (`LICENSE`).

- **PSI-BOIL.** The library was developed in the source tree of the PSI-BOIL
  CFD framework by Bojan Ničeno and Yohei Sato, who are thanked for making it
  available. It contains and links no PSI-BOIL code.
- **FFTW 3** (<https://www.fftw.org>, GPL-2.0-or-later) is not included.
  `dlra/fftw_decls.h` and `benchmarks/cavity3d/fftw_r2r.h` declare the few FFTW 3
  functions and constants that the library and the spectral solvers use, for
  machines that have the library without its header. A binary linked with FFTW
  is subject to the FFTW licence when it is distributed.
- **BLAS and LAPACK** are not included.
- **Reference data.** `benchmarks/cavity3d/benchmark_dlra.cpp` contains the
  centreline values of U. Ghia, K. N. Ghia and C. T. Shin, J. Comput. Phys. 48
  (1982) 387–411, for the two-dimensional cavity; the `ghia` modes use them, the
  paper does not.
