# DLRAforCFD

**Dynamical low-rank approximation of the three-dimensional incompressible
Navier–Stokes equations on staggered grids, in Tucker format.**

The three velocity components and the pressure of a staggered (MAC)
discretization are stored as Tucker tensors, a small core and one factor matrix
per direction, and advanced in that form. No step forms an array of the size
of the grid. This is the code behind

> Benjamin Carrel and Jan Kren, *Dynamical low-rank approximation for the 3D
> incompressible Navier–Stokes equations on staggered grids*, submitted to the
> Journal of Computational Physics (2026).

What it does:

- solves the lid-driven cubic cavity, with a steady or an oscillating lid, and
  a manufactured solution, on N³ MAC grids, at a fixed Tucker rank or
  rank-adaptively;
- projects the convection onto the tangent space of the Tucker manifold by
  interpolation, which needs the convection only at r³ points and on r grid
  lines (fibers) per direction;
- integrates the diffusion exactly with projected exponential Runge–Kutta
  methods (PERK1, PERK2), whose φ-functions act on the factors by quadrature;
- adds the boundary datum and the pressure forcing as exact low-rank sources;
- rounds each sum of Tucker tensors in one randomized step, checks the result
  a posteriori and answers a failed check with a projected power step;
- corrects the velocity twice per step with a low-rank Poisson solve (an
  exponential sum in the cosine basis), fused with the velocity correction;
- applies every one-dimensional operator by fast sine and cosine transforms, so
  that a step at fixed rank costs O(N log N);
- runs, next to the DLRA, the full-order model (FOM) with the same
  discretization and time integrator, spectral or dense, and reports the
  difference.

The library is header-only C++. It needs BLAS, LAPACK and FFTW 3. Without FFTW
it still builds, but applies the one-dimensional operators as dense N × N
matrices.

## Quick start

Requirements: GCC (7.5 and 13.3 built the paper's binaries; other compilers are
untested), GNU Make, BLAS and LAPACK, FFTW 3, and Python 3 for the checks.

```sh
make -C benchmarks/cavity3d BLAS=openblas

cd benchmarks/cavity3d
OPENBLAS_NUM_THREADS=1 ./benchmark_dlra diag 16 100 4 0.1
```

The last command runs the rank-4 DLRA on a 16³ cavity at Re = 100 for 0.1 time
units, from rest, next to the matched spectral FOM, and prints the energy, the
divergence, the conditioning of the interpolation and the difference between
the two. Library locations and other build options:
[doc/building.md](doc/building.md). The modes of the paper:
[doc/experiments.md](doc/experiments.md).

## Checks

```sh
checks/Allcheck BLAS=openblas
```

builds the programs and the 16 unit tests, runs the tests and six
short cases (about a minute in total), and compares every case with its
record ([checks/README.md](checks/README.md)). On the machine of the records
the comparison is exact, to the last printed digit and byte for byte in the
saved fields. Elsewhere the printed numbers are compared with a tolerance.

| case | shows |
|---|---|
| `cavity_diag` | the default DLRA at rank 4 against the matched FOM, Re = 100 |
| `cavity_mms` | the manufactured solution with exact low-rank forcing; at full rank the DLRA reproduces the FOM |
| `cavity_oscillating` | the oscillating lid at rank 8, against the FOM in lockstep |
| `cavity_adaptive` | the rank-adaptive DLRA |
| `cavity_akwp` | the Re = 1000 path of the paper: a spectral FOM field, then the DLRA compared with it |
| `cavity_fine_start` | the start on a finer grid from a coarse FOM field, without fine-grid arrays |

## Documentation

| | |
|---|---|
| [doc/building.md](doc/building.md) | requirements, build options, determinism, the provenance header of every run |
| [doc/method.md](doc/method.md) | the method of the paper in the code: one time step, the defaults, the variants and their switches |
| [doc/experiments.md](doc/experiments.md) | the benchmark modes and switches of the paper, and which runs produced each figure and table |
| [doc/reproducing.md](doc/reproducing.md) | regenerating the figures and tables from the archived runs, and repeating runs |
| [dlra/README.md](dlra/README.md) | the library headers |
| [checks/README.md](checks/README.md) | the checks and their records |
| [KNOWN_ISSUES.md](KNOWN_ISSUES.md) | limitations of the code and of this release |

## Where the mathematics is in the paper

Section, equation and algorithm numbers refer to the manuscript version of
2026-12-15.

| code | what it computes | paper |
|---|---|---|
| `benchmarks/cavity3d/benchmark_dlra.cpp`: `FOMSolver`; `fom_fft.h`: `FOMSolverFFT` | the full-order MAC model, dense and spectral | §2.1, Eqs. (1)–(2) |
| `dlra/tucker.h`: `TuckerTensor3D` | Tucker tensors, HOSVD, mode products, truncation | §2.2, Eq. (5) |
| `dlra/dlra_ns.h`: `DiffusionOperators`; `dlra/tucker.h`: `TuckerTensor3D::apply_kron_exp`; `dlra/fast_r2r.h`: `FastR2R` | the diffusion as a Kronecker sum and its exponential on the factors | §2.1–2.2, Eqs. (3), (4), (6) |
| `dlra/deim.h`: `ObliqueTuckerProjector::project_tucker_orthogonal_dense` | the orthogonal tangent projection (orthogonal DLRA, reference only) | §2.2, Eq. (8) |
| `dlra/deim.h`: `QDEIM`, `ObliqueTuckerProjector::project_tucker_interpolatory_points`; `dlra/perk_integrator.h`: `PERKIntegrator::update_projector` | the selection of points and fibers and the interpolatory projection | §2.3, Eqs. (9)–(11) |
| `dlra/dlra_ns.h`: `DLRAMomentum::eval_convection_cross`, `eval_convection_fibers` | the convection at the points and on the fibers | §4.1 |
| `dlra/perk_integrator.h`: `PERKIntegrator`; `dlra/dlra_ns.h`: `DLRAMomentum::predictor_sync` | PERK1 and PERK2 with synchronous component stages | §3.1, Eqs. (14)–(16) |
| `dlra/perk_integrator.h`: `PERKIntegrator::apply_phi_sum_quadrature`, `phi_quad_nodes` | the φ-functions by quadrature on the factors | §4.3, Eq. (24) |
| `dlra/tucker.h`: `round_tucker_sum`, `round_tucker_sum_stacks`, `sketch_too_narrow`, `tucker_sum_power_step` | the randomized rounding of sums of Tucker tensors, its residual check and the power step after a failed check | §4.2, Eq. (23) |
| `dlra/dlra_ns.h`: `PressureCorrectionSIMPLE::couple`, `correct`; `dlra/poisson_lowrank.h`: `LowRankPoissonSolver::solve_and_correct_joint`, `ExpSumQuadrature` | the two pressure corrections, the exponential-sum Poisson solve and the fused velocity correction | §3.2, Eq. (18), Lemma 2; §4.4 |
| `dlra/dlra_ns.h`: `DLRAMomentum::step_piso_tucker` → `step_simple_tucker` | one time step | §3.3, Algorithm 1, Eqs. (20)–(21) |
| `dlra/dlra_ns.h`: `DLRAMomentum::step_simple_tucker_adaptive`; `dlra/dlra_adaptive.h`: `step_momentum_adaptive` | the rank-adaptive variant | §3.4, Eq. (22) |
| `benchmarks/cavity3d/fine_start.h`: `prolong_component`; `benchmark_dlra.cpp`: `benchmark_akfine` | the start on a finer grid from a coarse field | §5.5 |
| `benchmarks/cavity3d/scaling_probe.cpp` | the cost of a step on grids far beyond the FOM | §5.3 |

The code still uses some names of its development: the two corrections run
in `PressureCorrectionSIMPLE` and `step_piso_tucker`, and comments speak of
V-DEIM and of slices. The paper calls them the pressure correction, the
interpolatory projection, and points and fibers.

## Repository layout

```
dlra/                  the header-only library (9 headers)
benchmarks/cavity3d/   the cavity benchmark (benchmark_dlra), the scaling probe, the FOMs, the unit tests
checks/                Allcheck, the check cases, the comparison script and the records
doc/                   documentation
```

## Relation to the code of the paper

The files in `dlra/` and `benchmarks/` are those of commit `4fd954f` of the
development repository, unchanged; the Makefile and the checks are new. The
paper's results come from two builds of that repository: commit `c376698` for
the main campaign, the runs on 512³ and 1024³ cells and the complexity check
beyond 4096³, and the sources of commit `4fd954f` for the memory
measurements. `4fd954f` changes only the retry of the rounding in the
pressure correction, which no longer copies the factors of the terms; a run
whose check never fails gives the same bits with both builds. The steady FOM
fields at Re = 1000 that serve as starts and references come from an earlier
build of the same FOM, commit `bc9248d`. `BUILDS.md` on the branch
`paper-runs` describes the three builds, and the check records here were
written by a build of these sources
([checks/README.md](checks/README.md#the-records)).

The branch `paper-runs` holds the sources of the builds, the campaign scripts
that launched the runs, the text records of every run, and the scripts that
regenerate the figures and tables. The solution fields are archived separately
([doc/reproducing.md](doc/reproducing.md)).

## Citing

Please cite the article above and this software ([CITATION.cff](CITATION.cff)).

## Licence

MIT ([LICENSE](LICENSE)). Third-party terms and attributions: [NOTICE.md](NOTICE.md).

Release 1.2.0 of 2026-12-15.
