# The method in the code

Section, equation and algorithm numbers refer to the manuscript version of
2026-12-15. Function names are given without line numbers.

## Data layout

Each velocity component lives on its own MAC lattice (u on the x-faces, v on
the y-faces, w on the z-faces) and is held as a `TuckerTensor3D`
(`dlra/tucker.h`): a core of size r₁×r₂×r₃ and three factor matrices. A
requested rank r is applied per mode as r_k = min(r, N_k), so "full rank" means
r_k = N_k. The pressure is held in the same format. The full-order models keep
the interior arrays `u_int`, `v_int`, `w_int` of `FOMSolver`
(`benchmarks/cavity3d/benchmark_dlra.cpp`).

The diffusion is a Kronecker sum of one-dimensional operators, one per
direction (Eq. (3)). On a uniform grid each of them is diagonalized by an
orthonormal sine or cosine transform (`FastR2R` in `dlra/fast_r2r.h`), applied
to a factor in O(N r log N) operations with FFTW. The exponential of the
diffusion is then a product of one-dimensional exponentials that acts on the
factors and keeps the rank (Eqs. (4), (6), `TuckerTensor3D::apply_kron_exp`).

## One time step

`DLRAMomentum::step_piso_tucker` calls `step_simple_tucker` (`dlra/dlra_ns.h`),
which carries out Algorithm 1:

1. **Pressure forcing.** `compute_pressure_gradient_tucker` forms the gradient
   of the current pressure in Tucker format. It enters every stage as an exact
   low-rank source, next to the boundary datum (Eq. (20)).
2. **Predictor.** `DLRAMomentum::predictor_sync` runs PERK2 (Eq. (16)) for the
   three components with synchronous stages: every stage-1 right-hand side from
   the state at the start of the step, then every stage-2 right-hand side from
   the stage values. Per component and stage (`PERKIntegrator`,
   `dlra/perk_integrator.h`):
   - select the points and fibers from the current factors
     (`PERKIntegrator::update_projector`; `QDEIM` in `dlra/deim.h`): QDEIM on
     each factor gives the indices, and the fibers are chosen in two stages
     among the index pairs of the other two directions (§2.3);
   - evaluate the convection at the r₁r₂r₃ points and on the r_k fibers per
     direction (`DLRAMomentum::eval_convection_cross`,
     `eval_convection_fibers`, §4.1), with the stencil of the FOM;
   - assemble the interpolatory projection (Eq. (10)) from these samples
     (`ObliqueTuckerProjector::project_tucker_interpolatory_points`): a Tucker
     tensor of rank at most twice the working rank per mode;
   - apply e^{hL} to the state and the φ-functions to the projected convection
     and the sources by quadrature on the factors
     (`PERKIntegrator::apply_phi_sum_quadrature`, `phi_quad_nodes`, §4.3);
   - round the resulting sum of Tucker tensors to the working rank in one
     randomized step (`round_tucker_sum`, `round_tucker_sum_stacks` in
     `dlra/tucker.h`, §4.2); when the a-posteriori check finds the bases too
     narrow, a projected power step at the same width improves them
     (`tucker_sum_power_step`).
3. **Pressure correction.** `PressureCorrectionSIMPLE::couple` applies two
   corrections (`correct`, Eq. (18)). Each one forms the divergence of the
   velocity as three Tucker terms, solves the Poisson equation with an
   exponential sum in the cosine basis (`ExpSumQuadrature`,
   `LowRankPoissonSolver` in `dlra/poisson_lowrank.h`), and corrects the
   velocity and the pressure in one rounding with a shared sketch
   (`LowRankPoissonSolver::solve_and_correct_joint`, §4.4). Lemma 2 bounds the
   divergence after the two corrections.

The rank-adaptive step (`DLRAMomentum::step_simple_tucker_adaptive`,
`step_momentum_adaptive` in `dlra/dlra_adaptive.h`, §3.4) uses the same
predictor, with rounding by the energy criterion of Eq. (22) in place of a
fixed rank. The corrections keep the ranks of the velocity and truncate the
pressure by the same criterion.

## Defaults of the benchmark program

| quantity | default | where |
|---|---|---|
| time step | Δt = min(0.2 h²/ν, 0.3 h) | `cavity_dt`; `DLRA_DT_PARABOLIC=c` changes the factor 0.2, `=0` drops the parabolic bound |
| projection rank | twice the working rank per mode | the interpolatory projection, Eq. (10) |
| quadrature of the φ-functions | Gauss–Legendre, at least 3 nodes, the fewest that bring the remainder bound below 1e-5, at most 12, then graded panels | `PERKIntegrator::phi_quad_q`, `phi_quad_tol`; `DLRA_PHI_QUAD_Q`, `DLRA_PHI_QUAD_TOL` |
| oversampling of the rounding | 10 for the φ-sums, 20 for the corrections | `DLRA_PHI_OVERSAMPLING`, `DLRA_POISSON_OVERSAMPLING` |
| failed residual check of a rounding | a projected power step at the same width, checked again, at most two (§4.2); `DLRA_ROUND_RETRY=double` restores the former rule, a fresh sketch of twice the width | `sketch_too_narrow`, `round_retry_power`, `tucker_sum_power_step` |
| pressure corrections per step | two | `PressureCorrectionSIMPLE::set_piso`; `DLRA_PISO_CORRECTIONS` |
| random start-up perturbation | seed 42 | `DLRA_INIT_SEED`, `DLRA_SEED` |
| threads | one (serial build) | run with `OPENBLAS_NUM_THREADS=1` |

## Variants used in the paper

| variant | how it is selected |
|---|---|
| default DLRA (interpolatory projection, PERK2) | no switch |
| orthogonal DLRA (orthogonal projection of the convection on the whole grid, the reference of §5.6) | `DLRA_DENSE_ORTHO=3` |
| PERK1, PERK2 and the orthogonal projection, momentum only | arms of the mode `perk_perf` |
| frozen or hysteretic selection of points and fibers, exact rounding (checks of §5.6) | `DLRA_DEIM_FREEZE`, `DLRA_DEIM_HYST`, `DLRA_ROUND_EXACT` |
| rank-adaptive DLRA | mode `cavity_rank_adaptive` |
| start on a finer grid from a coarse field | mode `akfine` |
| matched FOM | the spectral FOM with the DLRA's integrator and splitting: `DLRA_REF=fft:etd2:inc`, the default of `akwp fomfft` |

## Full-order references

`FOMSolver` (dense) and `FOMSolverFFT` (spectral, `fom_fft.h`) share the
spatial discretization of the DLRA and its convective stencil: the point and
fiber evaluations and the full-grid evaluation of the FOM call the same
function. The spectral solver takes a scheme (`lawson`, `etd2`, `midpoint`)
and a pressure splitting (`inc`, `noninc`); `DLRA_REF=fft:<scheme>:<splitting>`
selects it as the reference. With `etd2:inc` it is the DLRA's own integrator at
full rank, so the difference to the DLRA is the low-rank error alone.
