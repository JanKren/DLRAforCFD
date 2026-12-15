# dlra — header-only Tucker DLRA library

All headers sit in this directory and include each other by bare name; compile
with `-I path/to/dlra`. The dependencies are BLAS, LAPACK and, for the fast
transforms, FFTW 3 (`-DDLRA_WITH_FFTW`).

| header | contents |
|---|---|
| `tucker.h` | Tucker tensors: HOSVD, mode products, fixed-rank and energy-based truncation, Kronecker exponentials, randomized rounding of sums of Tucker tensors |
| `deim.h` | QDEIM index selection; the interpolatory tangent projection from points and fibers; the orthogonal projection for comparison |
| `perk_integrator.h` | projected exponential Runge–Kutta methods (PERK1, PERK2 and comparison schemes); φ-function sums by quadrature on the factors |
| `fast_r2r.h`, `fftw_decls.h` | orthonormal sine and cosine transforms of the factors with FFTW, and the FFTW declarations for machines without its header |
| `poisson_lowrank.h` | the low-rank Poisson solver: exponential-sum inverse in the cosine basis, sketched solve, fused and joint velocity correction |
| `dlra_ns.h` | Navier–Stokes on the MAC grid: `DLRAMomentum` (synchronous component stages, convection at points and fibers, exact boundary source), the diffusion operators and the pressure correction |
| `dlra_adaptive.h` | the rank-adaptive step with the energy criterion |
| `dlra_heat.h` | passive scalar transport; not used in the paper, included because a unit test of the convection evaluation covers it |

Where each part of the method of the paper is: [../README.md](../README.md#where-the-mathematics-is-in-the-paper)
and [../doc/method.md](../doc/method.md).
