# Section 5, Figure 2 (Verification): numbers (plot_s5_verification.py)

Campaign: `experiments/cavity3d/data/s5_2026-12-02` (= `$S5`), binary a2d9baf
(PERK2, synchronous stages, fibers, current defaults). Every number below is
printed by

    nice -n 19 taskset -c 8-15 python3 experiments/paper_results/plot_s5_verification.py

(environment with numpy and matplotlib; `S5_DATA` overrides the campaign
folder), unless it is marked "from the log". Figure: `paper/figures/verification.pdf` (+ `.png`).

Conventions: "relative L2 error" means the solver's `all` column, i.e. the
relative Euclidean error over the three MAC velocity arrays together. Observed
spatial orders are `-dlog e / dlog N` between consecutive grids. Temporal
orders are local `log2` ratios unless marked LSQ (least-squares slope).

---

## (a) Manufactured solution in space

Sources: `$S5/R5/mms_space_N{16,24,32,48,64,96}/mms_space_N*.log` (Re = 100,
T = 0.5, 1024 steps, dt = 4.88e-4 = T/1024), `$S5/R5/mms_fom_N{64,96}_n2048/*.log`.

FOM:

| N | velocity | p(T-dt/2) | wall-adjacent max | max |
|---|---|---|---|---|
| 16 | 3.822e-2 | 2.016e-2 | 1.030e-2 | 1.884e-2 |
| 24 | 1.723e-2 | 8.829e-3 | 4.890e-3 | 8.439e-3 |
| 32 | 9.732e-3 | 4.940e-3 | 2.840e-3 | 4.735e-3 |
| 48 | 4.338e-3 | 2.188e-3 | 1.310e-3 | 2.108e-3 |
| 64 | 2.442e-3 | 1.229e-3 | 7.470e-4 | 1.186e-3 |
| 96 | 1.086e-3 | 5.456e-4 | 3.380e-4 | 5.267e-4 |
| orders | 1.96, 1.99, 1.99, 2.00, 2.00 | 2.04, 2.02, 2.01, 2.00, 2.00 | 1.84, 1.89, 1.91, 1.95, 1.96 | 1.98, 2.01, 2.00, 2.00, 2.00 |

- FOM velocity falls from 3.8 % (N = 16) to 0.11 % (N = 96), orders 1.96–2.00.
  Pressure (against p(T − dt/2)) falls from 2.0 % to 0.055 %, orders 2.00–2.04.
  The wall-adjacent max error converges at orders 1.84–1.96. "max" and
  "wall max" are max-norm errors divided by max|u_exact|.
- The temporal part is negligible. With the FOM at 2048 steps instead of
  1024, the velocity error is unchanged to four digits: N = 64 2.4420e-3 /
  2.4420e-3, N = 96 1.0860e-3 / 1.0860e-3. The same holds for p(T − dt/2):
  1.2290e-3 / 1.2290e-3 and 5.4560e-4 / 5.4550e-4. Only the pressure against
  p(T) moves (1.247e-3 → 1.236e-3, 5.718e-4 → 5.548e-4). That is the half-step lag.

DLRA against the FOM (velocity error ratio − 1). Source: the same logs.

| N | r = 4 | r = 8 | r = 16 |
|---|---|---|---|
| 16 | +29 % | +0.16 % | +0.00 % (full rank) |
| 24 | +40 % | −0.41 % | +0.00 % |
| 32 | +86 % | −0.14 % | −0.11 % |
| 48 | +179 % | −0.74 % | −0.05 % |
| 64 | +336 % | +3.81 % | −0.70 % |
| 96 | +1973 % | +9.48 % | +0.00 % |

- r = 16 reproduces the FOM velocity error to within 0.7 % on every grid. The
  largest deviation is at N = 64, where the DLRA error is 0.70 % *below* the
  FOM's. Its spatial orders are 1.96–2.02. Its pressure is within 1.2 % of the
  FOM's (+1.2 % at N = 96), with orders 1.96–2.04.
- r = 8 is within 0.8 % of the FOM through N = 48, +3.8 % at N = 64 and +9.5 % at N = 96.
  Its pressure error does not converge:
  2.23e-2, 1.15e-2, 1.03e-2, 4.14e-3, **1.72e-2**, 5.98e-3. That is
  1.1–14× the FOM's, worst at N = 64.
- r = 4 has a velocity error floor and is not monotone in N:
  4.93e-2, 2.41e-2, 1.81e-2, 1.21e-2, 1.06e-2, **2.25e-2**. Its pressure error
  is 9–23 % and is not plotted.
- DLRA divergence at T, written as max|div u|·L/U (and volume-weighted L2/U):
  - r = 16: 6.9e-7–2.3e-6 for N ≥ 24 (L2 9.1e-8–3.7e-7). N = 16 is full rank: 1.5e-12.
  - r = 8: 4.6e-5–2.8e-4 (L2 1.1e-5–3.3e-5).
  - r = 4: 6.8e-4–9.2e-4.
  - FOM: ≤ 1.2e-14.

## Manufactured solution in time (numbers only, not in the figure)

Sources: `$S5/R5/mms_time_N32/mms_time_N32.log` (Navier–Stokes) and
`$S5/R5/mms_stokes_time_N32/mms_stokes_time_N32.log` (Stokes). N = 32,
T = 0.5, 32/64/128/256 steps, each against the same solver at T/2048.

| | NS velocity, steps 32..256 | NS orders | Stokes velocity | Stokes orders |
|---|---|---|---|---|
| FOM | 7.92e-5, 1.95e-5, 4.82e-6, 1.19e-6 | 2.02, 2.02, 2.02 | 6.47e-5, 1.58e-5, 3.89e-6, 9.56e-7 | 2.03, 2.02, 2.03 |
| DLRA r = 16 | 8.08e-4, 4.60e-4, 3.02e-4, 1.27e-4 | **0.81, 0.61, 1.24** | identical to FOM (4 digits) | 2.03, 2.02, 2.03 |
| DLRA r = 8 | 4.10e-3, 3.14e-3, 1.83e-3, 1.36e-3 | **0.38, 0.78, 0.43** | 6.47e-5, 1.58e-5, 4.11e-6, 1.65e-6 | 2.03, 1.94, 1.31 |

- The NS DLRA at N = 32 is **not second order against itself**, even at r = 16.
  Its self-convergence error is 10–100× the FOM's temporal error and falls at
  orders 0.6–1.2. This is the rank-dependent term, not a flat floor. Against
  the exact solution it is still negligible: r = 16 at 256 steps gives
  9.693e-3 vs 9.731e-3 for the FOM, a 0.4 % difference. Stokes r = 16 equals
  the FOM to four digits. Stokes r = 8 reaches a floor of 1.65e-6.
- Pressure: the projection pressure is first order against p(T), with orders
  1.04–1.10 for every solver and both problems. Against p(T − dt/2) the FOM NS
  error is 4.989e-3, 4.969e-3, 4.955e-3 and 4.947e-3 at 32..256 steps. The
  reference is 4.939e-3 and the spatial study gives 4.940e-3, so the error
  equals the spatial error to within 1.0 % at every step (Stokes: within 8 %
  at 32 steps, 0.4 % at 256).
- DLRA divergence at T: NS r = 16 1.3e-4 → 4.7e-6 (32 → 256 steps), r = 8
  2.9e-3 → 3.2e-4. Stokes r = 16 5.0e-9 → 4.5e-10.

## (b) Order in time

### Momentum only (Theorem 1)

Source: `$S5/R5/perk_N32_r{8,16}/perk_convergence.tsv` (in the run folder
itself, not in `data/`). `perk_perf 32 100 r` with `DLRA_PERK_LEGACY_DIV=256`:
N = 32, Re = 100, lid U = 1, start from rest (1e-8 random perturbation),
T = 0.05, steps T/8 … T/256. The error is relative L2 in u against PERK2 with
the orthogonal projection at rank min(2r, 31) (16 resp. 31) and dt = T/2048
(log: "Computing reference (PERK2-ortho, r=31, dt=2.441e-05, 2048 steps)").
Arms: `VDEIM(strict)` = PERK2 interpolatory, `ORTHO(strict)` = PERK2 with the
exact orthogonal projection of the dense convection (same stepper),
`ORTHO(perk1)` = PERK1 orthogonal.

| r | arm | LSQ order, 4 coarsest | LSQ, all 6 | local orders | coarsest | finest |
|---|---|---|---|---|---|---|
| 16 | PERK2 interpolatory | 2.031 | 1.984 | 2.05, 2.03, 2.02, 2.01, 1.75 | 4.293e-5 | 4.641e-8 |
| 16 | PERK2 orthogonal | 2.030 | 1.985 | 2.05, 2.03, 2.02, 2.01, 1.76 | 4.284e-5 | 4.618e-8 |
| 16 | PERK1 orthogonal | 1.014 | 1.009 | 1.02, 1.01, 1.01, 1.00, 1.00 | 2.638e-3 | 7.978e-5 |
| 8 | PERK2 interpolatory | 2.029 | 1.984 | 2.05, 2.03, 2.02, 1.99, 1.79 | 4.284e-5 | 4.594e-8 |
| 8 | PERK2 orthogonal | 2.030 | 1.985 | 2.05, 2.03, 2.02, 2.01, 1.76 | 4.284e-5 | 4.607e-8 |
| 8 | PERK1 orthogonal | 1.014 | 1.009 | 1.02, 1.01, 1.01, 1.00, 1.00 | 2.638e-3 | 7.978e-5 |

- Interpolatory vs orthogonal PERK2, |e_I/e_O − 1| per step from T/8 to T/256:
  - r = 16: 0.21, 0.05, 0.01, 0.01, 0.01, 0.50 %. That is ≤ 0.21 % over the
    four coarsest steps and ≤ 0.50 % over all six.
  - r = 8: 0.00, 0.06, 0.00, 0.07, **1.57**, 0.28 %. That is ≤ 0.07 % over
    the four coarsest and ≤ 1.6 % over all six.
- At the last halving (T/128 → T/256) the order drops to 1.75–1.79, with
  errors of 4.6e-8. The low-rank/reference term becomes visible only there.
- r = 8 coincides with r = 16 to plotting accuracy, so the figure shows r = 16 only.
- For reference, the W-projection orthogonal arm `PERK2(str-half)` (the arm of
  the old figure) gives LSQ 2.030 (r = 16) and 2.037 (r = 8), with coarsest
  errors 4.286e-5 and 4.352e-5.

### Pressure-coupled solver (replaces Table tab:coupled-order)

Sources: `$S5/R5/order_{fom,dl}_N24_{osc,const}[_r16]/*.log` (`osc_order 24 100 1`,
`DLRA_OSC_LEVELS=6 DLRA_OSC_REFDIV=256`). N = 24, Re = 100, start from rest,
T = Tp = 1. The lid is sin(2πt) (osc) or 1 (const). Steps are
dt_0 = T/80 = 1.25e-2 … T/2560. The error is the relative L2 error of (u,v,w)
against the same solver at dt_0/256 = T/20480. The DLRA is the PISO-coupled
DLRA (`step_piso_tucker`) at r = 16.

| case | errors, dt_0 … dt_0/32 | local orders |
|---|---|---|
| FOM, oscillating lid | 1.335e-3, 3.282e-4, 8.134e-5, 2.024e-5, 5.033e-6, 1.242e-6 | 2.02, 2.01, 2.01, 2.01, 2.02 |
| FOM, steady lid | 2.621e-5, 6.473e-6, 1.608e-6, 4.006e-7, 9.969e-8, 2.461e-8 | 2.02, 2.01, 2.01, 2.01, 2.02 |
| DLRA r = 16, oscillating lid | 1.335e-3, 3.281e-4, 8.129e-5, 2.027e-5, 5.189e-6, 1.726e-6 | 2.02, 2.01, 2.00, 1.97, **1.59** |
| DLRA r = 16, steady lid | 2.669e-5, 7.917e-6, 4.450e-6, 2.187e-6, 1.669e-6, 2.538e-6 | **1.75, 0.83, 1.02, 0.39, −0.60** |

- DLRA vs FOM at the same step:
  - Oscillating lid: 3.5e-6, 2.0e-6, 2.5e-6, 2.2e-6, 2.8e-6, 2.6e-6; at
    dt_0/256 2.77e-6.
  - Steady lid: 1.9e-6 … 5.6e-6; at dt_0/256 5.29e-6.
- The low-rank floor of the r = 16 DLRA is about 2–3e-6 (oscillating lid),
  the FOM difference. Its self-convergence error flattens at 1.7e-6. With the
  steady lid the whole temporal error (2.6e-5 at dt_0) is only ~10× the
  floor, so the floor dominates from the second halving on.
- The figure shows the oscillating-lid FOM and DLRA only. Its normalisation
  differs from the momentum-only curves in three ways:
  - all three components, not u alone;
  - T = 1 instead of 0.05;
  - N = 24 instead of 32.

  Both are relative L2 errors at the final time against a fine-step run of
  the same discretisation, plotted against the absolute Δt. The caption says so.

## (c) Stiffness: Stokes manufactured solution beyond the explicit limit

Sources: `$S5/R4/stokes_N{32,64,128}_n{4,32}/*.log` (`mms N 100 8 0.5` with
`DLRA_MMS_STOKES=1 DLRA_MMS_TIME=1 DLRA_MMS_REF=64`):
- n4: 4, 8, 16, 32 steps against 256 steps;
- n32: 32 … 256 steps against 2048 steps.

The figure joins the two sweeps (7 steps, T/4 … T/256) and uses the n32 value
at T/32. Mismatch at T/32 between the two references: N = 32 6.376e-5 vs
6.472e-5; N = 64 7.490e-5 vs 7.594e-5; N = 128 8.479e-5 vs 8.586e-5 (≤ 1.5 %).

Explicit limit: h = 1/N and ν = 1/Re (checked in `benchmark_dlra.cpp`:
`P.h = 1.0 / N`, `nu = 1.0 / Re`; log "cell Re" = max|u|·h/ν). The spectral
radius of ν times the 7-point MAC Laplacian is bounded by 12ν/h² (Gershgorin,
also for the ghost-cell wall rows). The real stability interval of explicit
RK2 is [−2, 0], so
dt_E = 2/(12ν/h²) = h²/(6ν) = Re/(6N²).

| N | dt_E | largest step (T/4 = 0.125) | steps above dt_E | local orders (DLRA r = 16) | LSQ, all 7 |
|---|---|---|---|---|---|
| 32 | 1.628e-2 | 7.7 dt_E | 3 of 7 | 1.97, 2.08, 2.05, 2.03, 2.02, 2.03 | 2.04 (above 2.02, below 2.03) |
| 64 | 4.069e-3 | 30.7 dt_E | 5 of 7 | 1.91, 2.10, 2.12, 2.09, 2.05, 2.04 | 2.07 (above 2.07, below 2.04) |
| 128 | 1.017e-3 | 122.9 dt_E | 7 of 7 (smallest 1.95e-3 = 1.9 dt_E) | 1.87, 2.06, 2.11, 2.12, 2.10, 2.07 | 2.07 |

- Errors (DLRA r = 16), T/4 → T/256:
  - N = 32: 4.44e-3 → 9.56e-7
  - N = 64: 5.35e-3 → 1.04e-6
  - N = 128: 5.63e-3 → 1.09e-6
- The FOM (exponential ETD2) is identical to r = 16 to all printed digits on
  every grid. r = 8 is identical except at N = 32, where the finest two steps
  reach a floor (1.65e-6, orders 1.94 and 1.31), and at N = 64, the finest
  step (1.11e-6, order 1.95).
- Nothing degrades across dt_E: the slope is 2 on both sides. The only local
  order below 1.9 is the first halving (T/4 → T/8): 1.97, 1.91, 1.87 for
  N = 32, 64, 128. That is far above the limit on every grid, slightly lower
  on finer grids, and pre-asymptotic. All later halvings give 2.02–2.12.
- DLRA divergence, max over the sweep: r = 16 5.3e-8 (N = 32), 2.8e-7 (N = 64),
  2.6e-6 (N = 128). Error against the exact solution at the coarsest step:
  6.9e-3 / 5.5e-3 / 5.6e-3, against spatial errors of 5.1e-3 / 1.3e-3 / 3.2e-4.

## (d) Lemma 2: divergence through the corrector

Sources: `$S5/R2/hosvd64_r{24,16}/data/akwp_diag_Re1000_N64_r{24,16}.csv`.
The run is `akwp dlra 64 r 1000` with `DLRA_CORR_DIAG=1 DLRA_DIV_DIAG=1`,
Re = 1000, N = 64, dt = 4.6875e-3, started from the rank-r ST-HOSVD of the
steady FOM field. It runs to T = 15 (r = 24, 3201 steps) and T = 23 (r = 16,
4907 steps).

All norms are volume-weighted (√(h³) × Euclidean), the same weight for every
term. δ = 7.546e-3 (exponential sum, L = 8) and ‖D_h‖ bound
= 2√3·64 = 221.7, both constant. Step 1 is listed separately: the predictor
starts from the truncated FOM field, so ‖DY*‖ = 0.116 there.

| term | r = 24 median (range), steps ≥ 2 | r = 24 step 1 | r = 16 median (range), steps ≥ 2 | r = 16 step 1 |
|---|---|---|---|---|
| ‖D Y*‖ | 8.9e-5 (3.2e-5 … 8.1e-3) | 1.16e-1 | 1.47e-3 (8.6e-4 … 8.8e-3) | 1.16e-1 |
| ‖D Y⁽¹⁾‖ | 1.43e-5 (9.4e-6 … 3.6e-5) | 2.40e-4 | 3.33e-4 (2.1e-4 … 1.1e-3) | 2.03e-3 |
| ‖D Y⁽²⁾‖ | 1.17e-5 (7.9e-6 … 2.4e-5) | 3.73e-5 | 2.79e-4 (1.8e-4 … 9.0e-4) | 1.47e-3 |
| δ²‖D Y*‖ | 5.1e-9 (1.9e-9 … 4.6e-7) | 6.6e-6 | 8.4e-8 (4.9e-8 … 5.0e-7) | 6.6e-6 |
| δ‖D‖e₁ | 3.4e-7 (1.9e-7 … 7.7e-7) | 1.2e-6 | 7.5e-6 (4.5e-6 … 3.0e-5) | 5.1e-5 |
| ‖D‖e₂ | 2.5e-5 (1.7e-5 … 5.2e-5) | 8.7e-5 | 6.6e-4 (4.4e-4 … 2.3e-3) | 4.0e-3 |

- ‖D Y⁽²⁾‖ / bound: max **0.498** (r = 24, step 387; median 0.457, min 0.388) and
  max **0.479** (r = 16, step 1794; median 0.418, min 0.335). The bound holds at
  every step (`check_s5_diagnostics.py`: OK for both).
- The last rounding sets the level. ‖D‖e₂ makes up 98.7 % of the bound
  (median), and at least 91.7 % (r = 24, step 1) or 98.2 % (r = 16). δ‖D‖e₁
  is about 75× smaller than ‖D‖e₂ and δ²‖DY*‖ about 5000× smaller (r = 24
  medians).
- The divergence after each correction is its rounding error. Medians:
  - ‖D E_j‖ / ‖D Y⁽ʲ⁾‖ = 1.000–1.001 for j = 1, 2 and both ranks;
  - the unrounded ‖D X₁‖ is ~1 % of ‖D Y⁽¹⁾‖;
  - ‖D X₁‖ / (δ‖D Y*‖) = 0.28;
  - ‖D E_j‖ / (‖D‖e_j) = 0.32–0.46, so the norm bound on ‖D_h‖ is pessimistic by 2–3.
- Hence ‖D Y⁽¹⁾‖/‖D Y*‖ is only 0.17 (r = 24) or 0.23 (r = 16) in median,
  and the second pass gains only 17 % / 15 % (‖D Y⁽²⁾‖/‖D Y⁽¹⁾‖ median 0.83 / 0.85).
  Both levels are set by rounding (median e₂/e₁ = 0.56 for r = 24, 0.66 for r = 16). See "Surprises" below.
- Median rounding errors: e₁ = 2.0e-7 and e₂ = 1.1e-7 (r = 24); 4.5e-6 and 3.0e-6 (r = 16).
- The figure shows r = 24 only. r = 16 is the same picture shifted up by
  about 25× and would overlap it.

---

## Draft caption (LaTeX)

```latex
\caption{Verification.  (a)~Manufactured solution, $\mathrm{Re}=100$, $T=0.5$,
$\dt=T/1024$: relative $L^2$ errors against the exact solution, velocity
(solid; FOM and DLRA at $r=4$, $8$, $16$) and pressure against $p(T-\dt/2)$
(dashed; FOM and DLRA at $r=8$, $16$).
(b)~Temporal convergence at $r=16$.  Momentum equations without pressure
coupling (Theorem~\ref{thm:perk}; $N=32$, $T=0.05$, steady lid from rest):
relative $L^2$ error in $u$ against PERK2 with the orthogonal projection at
rank~$31$ and $\dt=T/2048$, for PERK2 with the interpolatory (solid) and the
orthogonal projection (dashed, open markers) and PERK1 with the orthogonal
projection (dotted).  Pressure-coupled solver ($N=24$, $T=1$,
$U_{\rm lid}=\sin(2\pi t)$ from rest): relative $L^2$ velocity error against
the same solver at $T/20480$, DLRA (dash-dotted) and FOM (black).  Grey
guides: orders one and two.
(c)~Stokes manufactured solution, DLRA $r=16$ (the FOM coincides), $N=32$,
$64$, $128$: relative $L^2$ velocity error against the same solver at
$1/64$ of the coarsest step of two sweeps, $T/4,\dots,T/32$ and
$T/32,\dots,T/256$.  Dashed vertical lines: the step
$\dt_E=\mathrm{Re}\,h^2/6$ above which explicit second-order Runge--Kutta
would be unstable for the diffusion (spectral radius at most $12\nu/h^2$,
stability interval $[-2,0]$).
(d)~Lemma~\ref{lem:correction} along the cavity run at $\mathrm{Re}=1000$,
$N=64$, $r=24$ ($\dt=4.7\times10^{-3}$): divergence after the predictor and
after each correction (lines) and the three terms of~\eqref{eq:div-bound}
(bands), volume-weighted, at every step; $\delta=7.5\times10^{-3}$,
$\norm{D_h}_2\le2\sqrt3\,N$.}
\label{fig:verification}
```

---

## Changes against the old text (paper/dlr_cfd.tex, lines 1362–1459)

Unchanged (confirmed by the new campaign):
- FOM velocity 3.8 % → 0.11 % from N = 16 to 96, orders 1.96–2.00.
- FOM pressure 2.0 % → 0.055 %, orders 2.00–2.04.
- Wall-adjacent orders 1.84–1.96.
- FOM temporal order 2.02 (NS, N = 32).
- The pressure against p(T − dt/2) has the spatial error at every step
  (within 1.0 %).
- PERK2 order 2.03 with either projection (LSQ over the four coarsest
  steps: 2.029–2.031). PERK1 order 1.01 (1.014).
- Coarsest-step error 4.3e-5. Caption: reference at rank min(2r, N − 1) and
  dt_ref = T/2048, LSQ slopes 2.03, 2.03, 1.01 at both ranks.
- Coupled low-rank error 1.7e-6 (the finest self-convergence error is 1.73e-6).

Changed:

| old statement | new value | source |
|---|---|---|
| r = 16 reproduces the FOM velocity error "to within 0.5 % on every grid" | within **0.7 %** (N = 64: −0.70 %, the DLRA is lower) | R5/mms_space_N64 |
| "with divergence below 2×10⁻⁵" | below **2.3×10⁻⁶** (max norm, ·L/U; L2 ≤ 3.7e-7) | R5/mms_space_N* |
| r = 8 "within 2 % through N = 64 but 14 % above the FOM at N = 96" | within **0.8 % through N = 48**, **+3.8 % at N = 64**, **+9.5 % at N = 96** | R5/mms_space_N* |
| r = 4 "error floor of 1.3–1.8 %" | **1.1–2.3 %** for N ≥ 32 (1.81, 1.21, 1.06, 2.25 %), and it *rises* at N = 96 | R5/mms_space_N* |
| "at full rank (N = 16, r = 16) the DLRA agrees with the FOM to four digits and converges at orders 2.01–2.02" | **no N = 16 temporal run in this campaign.** Spatial study at N = 16, r = 16 (full rank): identical to the FOM to four digits. Temporal, N = 32: Stokes r = 16 identical to the FOM, orders 2.02–2.03; NS r = 16 orders **0.81, 0.61, 1.24** | R5/mms_space_N16, R5/mms_*time_N32 |
| "at lower ranks the temporal error reaches a rank-dependent floor" | NS, N = 32: at r = 8 *and* r = 16 the self-convergence error is dominated by a rank-dependent term that still decreases (orders 0.4–1.2), not a flat floor. Stokes r = 8 does reach a floor at 1.65e-6 | R5/mms_*time_N32 |
| fig:mms panel (b) (temporal MMS) | dropped from the figure. Panel (b) is now the momentum-only + coupled order panel | — |
| "interpolatory and orthogonal errors agree to within 0.3 %" | within **0.21 %** (r = 16) and **0.07 %** (r = 8) over the four coarsest steps; over all six steps 0.50 % and **1.6 %** (r = 8 at T/128) | R5/perk_N32_r*/perk_convergence.tsv |
| "at this short time the low-rank term … is below the temporal error at both ranks" | true up to T/128. At the last halving the local order drops to 1.75–1.79 (errors 4.6e-8), where the low-rank/reference term becomes visible | same |
| fig:perk-convergence: orthogonal arms = W-projection (`PERK2(str-half)`, …) | the new panel uses the same stepper with the exact orthogonal projection (`ORTHO(strict)`, `ORTHO(perk1)`). The W-arm gives the same orders (2.030 / 2.037) | same |
| Table: "FOM, steady lid, from rest 2.00–2.02 (N = 24 and 32)" | **2.01–2.02**, N = 24 only (no N = 32 run) | R5/order_fom_N24_const |
| Table: "FOM, oscillating lid, developed field 2.01–2.04" | **no run in this campaign** (no `DLRA_OSC_START`); drop it or rerun | — |
| Table: "FOM, oscillating lid, from rest 2.01–2.04" | **2.01–2.02** (N = 24) | R5/order_fom_N24_osc |
| Table: "DLRA r = 16 … 2.02, 2.01, 1.99, 1.92, 1.65" | **2.02, 2.01, 2.00, 1.97, 1.59** | R5/order_dl_N24_osc_r16 |
| (not in the old text) DLRA r = 16, steady lid | 1.75, 0.83, 1.02, 0.39, −0.60: the floor (~2e-6) dominates almost at once | R5/order_dl_N24_const_r16 |
| Text: "Tucker rank two … the exact convective term has multilinear rank up to (5,5,4)" | not checked by this campaign. The log prints the ranks of the exact sources: NS u (9,8,7), v (8,9,7), w (8,8,5) of 21 terms; Stokes (5,4,3), (4,5,3), (4,4,3) of 9 | R5/mms_space_N*.log |
| Lemma 2 discussion ("after two passes the divergence is set by the last rounding") | confirmed: ‖D‖e₂ is ≥ 92 % of the bound and ‖DY⁽²⁾‖ ≤ 0.50 of it. But the second pass reduces ‖DY‖ by only ~15–17 %, because the first pass's output is already its own rounding error | R2/hosvd64_r*/data/akwp_diag_*.csv |

## Surprises / caveats for the text

1. The NS manufactured solution at N = 32 is not temporally second order for
   the DLRA (r = 8: 0.4–0.8; r = 16: 0.6–1.2) against its own fine-step run.
   Stokes is, and so are the coupled cavity (oscillating lid) and the
   momentum-only test. The term is ≤ 1 % of the spatial error at T/256, so the
   spatial study is unaffected. A sentence such as "with convection, the
   rank-16 temporal error at N = 32 is dominated by a rank-dependent term that
   still decreases with the step" is needed if the MMS temporal study is quoted.
2. The second corrector pass gains little in the Re = 1000 runs (‖DY⁽²⁾‖ ≈
   0.83 ‖DY⁽¹⁾‖). This is consistent with Lemma 2: both are rounding-limited.
   It weakens the wording "the second pass removes the divergence left by the
   first rounding": it replaces it by its own rounding, of similar size.
3. r = 8 pressure in the MMS does not converge (1.72e-2 at N = 64), and r = 4
   velocity rises again at N = 96 (2.25e-2).
4. Old table rows "developed field" and N = 32 FOM have no counterpart in this
   campaign.
