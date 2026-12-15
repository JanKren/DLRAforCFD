# Benchmark modes and the paper's experiments

`benchmarks/cavity3d/benchmark_dlra <mode> [arguments]` runs one experiment.
Optional settings come from environment variables (`DLRA_*`), and every run
prints the ones that are set in its provenance header. Runs write their tables
and fields to `data/` in the working directory, and some modes reuse files
found there (FOM caches, prepared fields), so give each experiment its own
directory. Figure, table and section numbers refer to the manuscript version
of 2026-12-15.

## Modes used in the paper

| mode | arguments | what it runs |
|---|---|---|
| `akwp fomfft` | N Re | the spectral FOM from rest or from a saved field (`DLRA_AKWP_START`); writes its final field `data/akwp_fom_Re<Re>_N<N>.bin` and its centrelines |
| `akwp dlra` | N r Re | the DLRA from rest or from a saved field; compares with the FOM field of the same grid when it is present; snapshots every `DLRA_AKWP_SNAP` time units |
| `akfine` | Nc N r Re | the DLRA on N³ cells started from a coarse field on Nc³ cells (`DLRA_AKFINE_SRC`), without fine-grid arrays; Tucker snapshots and centrelines every `DLRA_AKWP_SNAP` |
| `memprobe` | `dlra`\|`fomfft` N [r] steps | time per step and peak resident memory of a single solver; stage profile with `DLRA_MEMPROBE_PROFILE`, `DLRA_PROFILE_SKIP`, `DLRA_ROUND_PROFILE` |
| `mms` | N Re r T | the manufactured solution with exact low-rank forcing, DLRA and FOM; spatial and temporal orders with `DLRA_MMS_TIME`, `DLRA_MMS_STEPS`, `DLRA_MMS_REF`, the Stokes test with `DLRA_MMS_STOKES` |
| `perk_perf` | N Re r | momentum-only comparison of the integrators (PERK1, PERK2; interpolatory and orthogonal projection) |
| `osc_order` | N Re Tp | temporal order of the pressure-coupled solver with an oscillating (or, with `DLRA_OSC_CONST=1`, steady) lid; `DLRA_OSC_LEVELS`, `DLRA_OSC_REFDIV`, `DLRA_OSC_FOM`, `DLRA_OSC_DLRA` |
| `ranks` | N Re | rank sweep at a fixed grid against a reference (`DLRA_RANKS`, `DLRA_REF`) |
| `paper_dlra` | Re r | grid sweep of the DLRA (`DLRA_GRIDS`) |
| `cavity_rank_adaptive` | Re N tol r_init r_min r_max | the rank-adaptive DLRA (`DLRA_ADAPT_TSV`, `DLRA_SEED`) |
| `oscillating` | N Re Tp periods | the oscillating lid, the DLRA at each rank of `DLRA_RANKS` in lockstep with the FOM |
| `diag` | N Re r T | the DLRA from rest next to the matched FOM, with energy, divergence and conditioning diagnostics |
| `fomsens` | see the source | sensitivity of the FOM to a perturbation of its start |
| `scaling_probe` (program) | N [r] [steps] [Re] | the cost of a step on grids far beyond the FOM |

`./benchmark_dlra` without arguments prints a usage text from the
development, which lists modes that the paper does not use and omits some
that it does. The table above is the reference.

## Switches used in the paper

| variable | effect |
|---|---|
| `DLRA_T_END` | integration time |
| `DLRA_DT_PARABOLIC` | factor c of the parabolic bound c h²/ν on the step (default 0.2; 0 drops the bound) |
| `DLRA_REF` | the reference: `fft:<scheme>:<splitting>`, scheme `lawson`, `etd2` or `midpoint`, splitting `inc` or `noninc` |
| `DLRA_AKWP_FOM` | integrator and splitting of `akwp fomfft` (default `etd2:inc`, the DLRA's) |
| `DLRA_AKWP_START`, `DLRA_AKWP_SNAP` | start `akwp` from a saved field; write the state every given time interval |
| `DLRA_AKWP_SNAP_TK`, `DLRA_AKWP_SNAP_DENSE`, `DLRA_AKWP_SNAP_FROM` | write each snapshot also as a Tucker state (`.tk`); write the dense field only at multiples of the given time; no snapshots before the given time (the sampling windows of the time means) |
| `DLRA_AKFINE_SRC`, `DLRA_AKFINE_WARMUP` | coarse start field of `akfine`; untimed steps before the timer starts |
| `DLRA_DENSE_ORTHO=3` | the orthogonal DLRA: orthogonal projection of the convection evaluated on the whole grid |
| `DLRA_DEIM_FREEZE`, `DLRA_DEIM_HYST`, `DLRA_ROUND_EXACT` | frozen or hysteretic selection of points and fibers; exact instead of randomized rounding |
| `DLRA_PROJ_DIAG`, `DLRA_NORMAL_DIAG`, `DLRA_DIV_DIAG`, `DLRA_CORR_DIAG` | per-step diagnostics of the projection (κ, normal components), of the divergence and of the corrections, written to `data/` |
| `DLRA_PHI_QUAD_Q`, `DLRA_PHI_QUAD_TOL` | nodes and tolerance of the φ-function quadrature |
| `DLRA_POISSON_DELTA`, `DLRA_POISSON_SKETCH_L`, `DLRA_FUSED_OVERSAMPLING`, `DLRA_JOINT_ROUNDING`, `DLRA_SHADOW_EVERY` | the parameter checks of Appendix A: exponential sum, sketch of the corrections, joint rounding, comparison with an exact solve |
| `DLRA_RANKS`, `DLRA_GRIDS`, `DLRA_INIT_SEED`, `DLRA_SEED` | ranks and grids of a sweep; seeds of the random start-up perturbation |

The source gives the full list, with a comment next to each `getenv` call.

## The paper's results

The runs were made from 13 to 15 December 2026, in the campaigns named as in
the records on the branch `paper-runs`. `experiments/run_s5_rerun.sh`
launched the first two in one call.

- **main campaign** `s5_2026-12-13` (driver `experiments/run_s5_campaign.sh`,
  build `c376698`), in groups:

  | group | content |
  |---|---|
  | `refs` | FOM references on 64³ and 96³ cells at Re = 1000, and the FOM through the sampling windows on 64³ to 256³ cells (`refs/fomext<N>`), so that each DLRA state is compared with the FOM at the same time |
  | `R1`, `R1S`, `R1M` | time per step and memory of the DLRA, the orthogonal DLRA and the FOM; stage profiles |
  | `R2` | Re = 1000 rank sweeps of the interpolatory and the orthogonal DLRA on 64³ and 96³ cells, with diagnostics |
  | `R3` | frozen and hysteretic selection, exact rounding |
  | `R4` | the Stokes test beyond the explicit step limit |
  | `R5` | the manufactured solution, the temporal orders of the integrators and of the pressure-coupled solver |
  | `R6` | Re = 1000 runs on 128³ to 256³ cells from coarser FOM fields, and runs from rest on 64³ to 256³ cells |
  | `R7` | the rank-adaptive DLRA at Re = 100, 400 and 1000 |
  | `RA` | the parameter checks of Appendix A |

  Every interpolatory Re = 1000 run is sampled every 0.25 time units over
  7 time units (29 states), for its time mean and the rms fluctuation about it.

- **fine-grid campaign** `s5_fine_2026-12-13` (driver
  `experiments/run_s5_fine.sh`, build `c376698`), group `R8`: the DLRA on
  512³ and 1024³ cells and the complexity check beyond 4096³. Its timings
  were repeated on an idle machine with the same binaries in
  `s5_fine_time_2026-12-15`.

- **memory runs** `s5_mem_2026-12-15` (build of the sources of `4fd954f`):
  the memory of a step in Fig. 6(b), measured again after the change of the
  retry in the pressure correction.

The steady Re = 1000 FOM fields that serve as starts and references (campaign
N, September 2026, build `bc9248d`) are part of the data archive.

| result | groups | modes | analysis script |
|---|---|---|---|
| Fig. 1 | — | schematic, no data | `plot_points_fibers.py` |
| Fig. 4 | N | a steady FOM field (streamlines of panel a) | `plot_problem_schematics.py` |
| Fig. 5 | R5, R4, R2 | `mms`, `perk_perf`, `osc_order`, `akwp dlra` with `DLRA_CORR_DIAG` | `plot_s5_verification.py` |
| Fig. 6 | R1S, R1, R1M, R8; memory runs | `memprobe`, `akwp`, `scaling_probe` | `plot_s5_scaling.py` |
| Fig. 7 | R6, R2, R8 | `akwp dlra`, `akfine` | `plot_s5_re1000.py` |
| Table 3, Fig. 8 | R6, R2, R1, R8 | `akwp`, `akfine` | `plot_s5_workprecision.py` |
| §5.5, Table 4 | R8 | `akfine` | `analyze_s5_fine.py` |
| Table 5, Fig. 9 | R2, R3 | `akwp dlra`, with `DLRA_DENSE_ORTHO=3` for the orthogonal DLRA | `plot_s5_price.py` |
| Fig. 10 | R7 | `cavity_rank_adaptive` | `plot_s5_adaptive.py` |
| App. A, Table A.1 | RA | `ranks`, `akwp`, `diag`, `fomsens`, `memprobe` | `plot_s5_appendix.py` |

Figures 2 and 3 and Tables 1 and 2 are drawings and formulas, without data.

The scripts are on the branch `paper-runs`, in `experiments/paper_results/`;
`reproduce_paper.py` there runs all of them on the archived data
([reproducing.md](reproducing.md)). `result_manifest.json` next to them gives
the exact runs behind every figure and table.
