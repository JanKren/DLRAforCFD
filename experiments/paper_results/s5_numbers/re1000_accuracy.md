# Re = 1000 accuracy: Figure 7, Figure 8, Table 2 (accuracy columns)

Produced by `experiments/paper_results/plot_s5_re1000.py` from the campaign
`experiments/cavity3d/data/s5_2026-12-02` (binary a2d9baf) and Jan's FOM archive
`experiments/cavity3d/data/ref_re1000_2026-12-02/dlra_re1000_fields_2026-12-02`
(below: `TN/` = its `track_n_continuation_2026-09-24/`, `S5/` = the campaign).
The script only reads saved fields and logs; it ran on cores 8-15 at nice 19.
It caches its per-state metrics in `s5_numbers/re1000_states.json` and prints the
full tables, including every snapshot, to `s5_numbers/re1000_tables.txt`.

Outputs:
- `paper/figures/centerline_re1000_ak.{pdf,png}` (Figure 7).
- `paper/figures/cavity_spatial_re1000_N192_r16.{pdf,png,json}` (Figure 8; the
  JSON is the new provenance record and replaces the one for the old figure).

## Conventions (as in the old paper unless stated)

- **Whole-field error** (Table 2):
  - The relative L2 error over the interior MAC arrays, against the N=256 FOM
    `TN/seq256_T10/data/akwp_fom_Re1000_N256.bin`. That FOM has run T=10 from
    the transferred N=192 field and is steady: dKE/KE is 8e-6 over the last 1%
    of steps.
  - On coarser grids the reference is transferred by the 4-point Lagrange
    interpolation of `field_workprecision.py`, which the script copies verbatim.
  - "all" is the whole velocity, sqrt(sum_c |e_c|^2 / sum_c |R_c|^2).
  - At N=256 the comparison is on the same grid (marked with an asterisk).
  - Check: the script reproduces the old paper's FOM column exactly (6.87, 3.20,
    1.75 and 0.54 for "all"; 7.92, 3.54, 1.81 and 0.48 for v).
- **Centreline error**:
  - Profiles: u(z) on the x-face i=N/2 and the y-cell j=N/2; w(x) on the z-face
    k=N/2 and j=N/2.
  - They are interpolated linearly to the 17 A&K stations, exactly as
    `extract_u/w_centerline` in `benchmark_dlra.cpp` does. They match the run CSVs
    to 5e-10.
  - The error is the relative l2 error over the 17 stations, against A&K
    (rigid end walls, Lambda=1). Conversion: z = 1/2 - x_AK, x = y_AK + 1/2,
    u = v_AK/Re, w = -u_AK/Re.
  - Alternatively the error is taken against the same-grid FOM's station values.
- **Same-grid FOM** (old `zk.paired_fom`):
  - hosvd64/df64 → `S5/refs/fomsync64` (T=15); hosvd96/df96 → `S5/refs/fomsync96`
    (T=15).
  - rest64/rest96 → `TN/steady_p20` (T=50).
  - seq128/df128 → `TN/seq128_T20`; seq192 → `TN/seq192_T20` (T=20).
  - seq256 → `TN/seq256_T10`.
  - **Missing:** the FOM fields at T=10 for N=128 and 192 are not in the archive
    (only the start fields are). So the rank-16 states at t=10 on those grids
    have no same-grid comparison. The old paper paired them with that T=10 FOM.
- **FOM check:** the a2d9baf synchronous FOMs `fomsync64/96` differ from the
  archived bc9248d FOMs `seq64/96_T15_ranks` by 8.4e-8 / 4.4e-8 (whole velocity;
  v 4.0e-7 / 2.2e-7). The FOM is unchanged.
- **Snapshots:**
  - Snapshot k is the state at t = k+1. The times come from each run's log
    ("snapshot k at t=…").
  - The final `.bin` lies 0–2 steps after the last snapshot (difference ≤ 1.2e-4).
    Only snapshots are used.
- **Divergence:**
  - The MAC divergence of the stored field, with the wall-normal faces zero.
  - Reported as the volume-weighted L2 norm and max |div|, in U_lid/L.
  - This is exactly `DLRA_DIV_DIAG`'s divl2_c2/divmax_c2. Checked on
    R2/hosvd64_r16 at the final step: 2.9818e-4 / 8.9962e-3 in both.

## Sampled-state windows (the old paper's band protocol, `track_zk/analysis/zk.py` BAND, same times)

| solver | N | states (run @ t); file `S5/<run>/data/akwp_dlra_Re1000_N<N>_r<r>_snap<t-1>.bin` |
|---|---|---|
| DLRA r=16 | 64 | R2/hosvd64_r16 @15; R6/rest64_r16 @50–57 (9 states) |
| DLRA r=16 | 96 | R2/hosvd96_r16 @15; R6/rest96_r16 @50–57 (9) |
| DLRA r=16 | 128 | R6/seq128_r16 @10, 20–27 (9; vs FOM: 20–27) |
| DLRA r=16 | 192 | R6/seq192_r16 @10, 20–27 (9; vs FOM: 20–27) |
| DLRA r=16 | 256 | R6/seq256_r16 @10–17 (8) |
| DLRA r=24 | 64 / 96 | R2/hosvd64_r24 @15 / R2/hosvd96_r24 @15 (settled) |
| DLRA r=24 | 128 | R6/seq128_r24 @20 (settled) |
| DLRA r=24 | 192 | R6/seq192_r24 @10–20 (11; vs the FOM at T=20 throughout, as before) |
| DLRA r=24 | 256 | R6/seq256_r24 @10–17 (8) |
| orthogonal DLRA r=24 | 64 / 96 / 128 | R2/df64_r24 @15 / R2/df96_r24 @15 / R6/df128_r24 @20 |

Not in any window:
- R6/rest64_r24 (rest → T=50). Its end state is 0.014% (whole field) from the
  steady FOM.
- R2/hosvd64_r16 and hosvd96_r16 beyond T=15 (they run to T=23).

## Table 2, accuracy columns

```latex
% FOM: centreline errors against A&K (%), observed order between successive grids.
% DLRA: whole-field relative L2 error (%) against the N=256 FOM (4-point Lagrange
% transfer; *: same grid), whole velocity ("all") and spanwise component v;
% ranges over the sampled states.
\begin{tabular}{r rrrr rr rr rr}
\toprule
 & \multicolumn{4}{c}{FOM vs.\ A\&K} & \multicolumn{2}{c}{DLRA $r=16$}
 & \multicolumn{2}{c}{DLRA $r=24$} & \multicolumn{2}{c}{orthogonal DLRA $r=24$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
$N$ & $u(z)$ & order & $w(x)$ & order & all & $v$ & all & $v$ & all & $v$ \\
\midrule
 64 & 5.20 & ---    & 9.37 & ---    & 6.83--6.89 & 8.13--8.28 & 6.88 & 7.92 & 6.88 & 7.93 \\
 96 & 2.51 & $1.79$ & 4.55 & $1.78$ & 3.26--3.33 & 3.92--4.41 & 3.22 & 3.54 & 3.22 & 3.55 \\
128 & 1.43 & $1.96$ & 2.72 & $1.78$ & 1.85--1.99 & 3.47--4.25 & 1.75 & 1.80 & 1.75 & 1.81 \\
192 & 0.70 & $1.78$ & 1.23 & $1.97$ & 0.98--1.38 & 3.48--4.65 & 0.54--0.58 & 0.53--0.65 & --- & --- \\
256 & 0.40 & $1.95$ & 0.74 & $1.74$ & 1.19--1.52$^\ast$ & 4.63--8.16$^\ast$ & 0.11--0.27$^\ast$ & 0.48--1.00$^\ast$ & --- & --- \\
\bottomrule
\end{tabular}
% {\footnotesize $^\ast$Against the FOM on the same grid.}
```

If the orthogonal columns go only to the work–precision figure, drop the last two
columns. They equal the DLRA r=24 columns to the digits shown.

FOM whole-field difference from the N=256 FOM (%), all / v (the work–precision
points):
- N=64: 6.87 / 7.92 (u 6.06, w 7.75)
- N=96: 3.20 / 3.54
- N=128: 1.75 / 1.81
- N=192: 0.54 / 0.48

Sources:
- `TN/steady_p20` (N=64, 96).
- `TN/seq128_T20`, `TN/seq192_T20`.
- `TN/seq256_T10` (the A&K numbers at N=256).

## Centreline accuracy of the DLRA (the text quotes these; old tab:ak-dlra)

Relative l2 error (%) at the 17 A&K stations. Ranges are over the sampled states.
Against the FOM, rank 16 at N=128/192 is compared only from t=20 on (8 states).

```latex
\begin{tabular}{l r r rr rr}
\toprule
 & & & \multicolumn{2}{c}{vs.\ A\&K} & \multicolumn{2}{c}{vs.\ FOM} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
method & $N$ & $r$ & $u(z)$ & $w(x)$ & $u(z)$ & $w(x)$ \\
\midrule
DLRA & 64 & 16 & 5.12--5.33 & 9.25--9.43 & 0.079--0.21 & 0.10--0.32 \\
DLRA & 96 & 16 & 2.43--2.74 & 4.57--5.19 & 0.19--0.39 & 0.21--0.92 \\
DLRA & 128 & 16 & 1.10--1.71 & 2.48--2.92 & 0.24--0.57 & 0.22--0.72 \\
DLRA & 192 & 16 & 0.62--1.09 & 1.25--1.56 & 0.31--0.83 & 0.47--0.90 \\
DLRA & 256 & 16 & 0.32--1.02 & 0.86--1.52 & 0.32--0.88 & 0.55--0.88 \\
DLRA & 64 & 24 & 5.21 & 9.39 & 0.0051 & 0.0099 \\
DLRA & 96 & 24 & 2.54 & 4.57 & 0.0037 & 0.0100 \\
DLRA & 128 & 24 & 1.43 & 2.73 & 0.0090 & 0.020 \\
DLRA & 192 & 24 & 0.68--0.75 & 1.19--1.30 & 0.013--0.059 & 0.024--0.088 \\
DLRA & 256 & 24 & 0.32--0.42 & 0.67--0.75 & 0.028--0.11 & 0.065--0.24 \\
orthogonal DLRA & 64 & 24 & 5.21 & 9.39 & 0.00039 & 0.0010 \\
orthogonal DLRA & 96 & 24 & 2.54 & 4.57 & 0.0014 & 0.0031 \\
orthogonal DLRA & 128 & 24 & 1.43 & 2.72 & 0.0021 & 0.0036 \\
\bottomrule
\end{tabular}
```

### Whole-field difference from the same-grid FOM (%)

Format: all / u / v / w, over the sampled states with a same-grid FOM.

- **DLRA r=16:**
  - N=64: 0.32–0.40 / 0.24–0.30 / 1.43–1.71 / 0.34–0.45.
  - N=96: 0.54–0.64 / 0.41–0.50 / 2.13–2.64 / 0.60–0.71.
  - N=128 (t=20–27): 0.62–0.99 / 0.48–0.77 / 3.10–3.92 / 0.63–1.12.
  - N=192 (t=20–27): 0.83–1.26 / 0.65–1.08 / 3.46–4.60 / 0.91–1.37.
  - N=256: 1.19–1.52 / 0.87–1.11 / 4.63–8.16 / 1.33–1.77.
- **DLRA r=24:**
  - N=64: 0.015 / 0.012 / 0.067 / 0.016.
  - N=96: 0.022 / 0.015 / 0.10 / 0.026.
  - N=128: 0.032 / 0.024 / 0.14 / 0.036.
  - N=192, t=10–20 vs the FOM at T=20: 0.056–0.096, v 0.20–0.41. At t=20 alone:
    0.061 / 0.040 / 0.20 / 0.076.
  - N=256: 0.11–0.27 / 0.080–0.19 / 0.48–1.00 / 0.13–0.32.
- **Orthogonal DLRA r=24:**
  - N=64: 0.0026 / 0.0017 / 0.013 / 0.0030.
  - N=96: 0.0060 / 0.0036 / 0.030 / 0.0071.
  - N=128: 0.010 / 0.0066 / 0.054 / 0.012.
  - The orthogonal DLRA is 3–6 times closer to the FOM than the DLRA at the same
    rank (e.g. 0.010% vs 0.032% at N=128).
  - Against the N=256 FOM, both are at the FOM's own discretization error.

### Same-horizon states (same start and same T as the FOM)

| state | u(z) / w(x) vs FOM | field all / v vs FOM | u(z) / w(x) vs A&K |
|---|---|---|---|
| rest64_r16 @50 | 0.19 / 0.13 | 0.37 / 1.53 | 5.21 / 9.28 |
| hosvd64_r16 @15 | 0.15 / 0.22 | 0.35 / 1.43 | 5.14 / 9.26 |
| seq128_r16 @20 | 0.24 / 0.28 | 0.70 / 3.12 | 1.24 / 2.71 |
| seq192_r16 @20 | 0.83 / 0.67 | 1.26 / 3.87 | 1.09 / 1.50 |
| seq256_r16 @10 | 0.88 / 0.86 | 1.52 / 8.16 | 1.02 / 1.52 |
| seq256_r24 @10 | 0.081 / 0.090 | 0.13 / 0.48 | 0.35 / 0.73 |

## Settling and fluctuation per run

The table gives, per run:
- the change of the whole velocity per time unit, |X(t)−X(t−1)|/|X(t)|, between
  successive snapshots;
- the kinetic energy;
- the whole-field difference from the same-grid FOM.

All three are taken over the sampled window.

| run | change per time unit | KE range (×1e-2) | vs same-grid FOM: all / v (%) | behaviour |
|---|---|---|---|---|
| hosvd64_r16 (t=2–23) | 3.0–4.0e-3 | 1.9821–1.9834 | 0.32–0.40 / 1.33–1.85 | fluctuates, no drift |
| rest64_r16 @50–57 | 3.5–4.4e-3 | 1.98251–1.98406 | 0.32–0.40 / 1.45–1.71 | fluctuates (FOM 1.98221) |
| hosvd96_r16 (t=2–23) | 3.7–7.0e-3 | 2.1096–2.1125 | 0.51–0.65 / 1.87–2.78 | fluctuates |
| rest96_r16 @50–57 | 4.6–6.1e-3 | 2.11130–2.11247 | 0.54–0.64 / 2.13–2.48 | fluctuates (FOM 2.11256) |
| seq128_r16 @20–27 | 6.4–9.6e-3 | 2.16440–2.16543 | 0.62–0.99 / 3.10–3.92 | fluctuates |
| seq192_r16 @20–27 | 7.7e-3–1.0e-2 | 2.20811–2.21149 | 0.83–1.26 / 3.46–4.60 | fluctuates |
| seq256_r16 @10–17 | 1.2–1.7e-2 | 2.22114–2.22530 | 1.19–1.52 / 4.63–8.16 | fluctuates (FOM 2.22349) |
| hosvd64_r24 | 6.4–8.7e-5 (t=10–15) | 1.98203 @15 | 0.015 / 0.067 | settled; still converging toward the FOM |
| hosvd96_r24 | 1.2–1.6e-4 | 2.11203 @15 | 0.022 / 0.10 | settled |
| rest64_r24 (t=45–50) | 1.0–2.2e-4 | 1.98241 @50 | 0.014–0.059 / 0.06–0.29 | settled |
| seq128_r24 | 2.0–2.7e-4 (t=15–20) | 2.16563 @20 | 0.032 / 0.14 at T=20 | follows the FOM's relaxation |
| seq192_r24 @10–20 | 5.6–8.5e-4 | 2.20651–2.20823 | 0.056–0.096 / 0.20–0.41 | relaxes with the FOM; 0.061 / 0.20 at T=20 |
| seq256_r24 @10–17 | 1.4–3.4e-3 | 2.22363–2.22436 | 0.11–0.27 / 0.48–1.00 | fluctuates: bump at t=12–13 (0.27 / 1.00), 0.11 / 0.50 at t=17 |
| df64_r24 / df96_r24 | 1.4e-5 / 1.2e-5 at t=15 | — | 0.0026 / 0.0060 | at the FOM's own drift |
| df128_r24 | 8e-5 at t=20 | 2.16573 | 0.010 / 0.054 | follows the FOM's relaxation |

How the change per time unit grows with N:
- **Rank 16** never settles. Its change per time unit grows with N: about 0.4%
  per unit at N=64, 0.6% at 96, 0.8% at 128, 0.9% at 192 and 1.4% at 256.
- **Rank 24** settles at N ≤ 128.
  - At N=192 it relaxes together with the FOM from the transferred start.
  - At N=256 it keeps moving by 0.14–0.34% per unit. Its distance from the steady
    FOM oscillates between 0.11% and 0.27%.

## Divergence at N=256, r=24

**Not in the run's output.** `R6/seq256_r24` ran without `DLRA_DIV_DIAG`:
- There is no `akwp_diag_*.csv`.
- The progress lines print `div=0.00e+00`, the unset `last_div_norm`.
- There is no 12-step continuation (old `div256_r24`).

So the old "over the last twelve steps" cannot be regenerated.

What follows is computed from the stored states. It is the same quantity as
divl2_c2/divmax_c2, since the snapshot is the field after the last correction.

| t (snapshot) | vel. error vs FOM | KE − KE_FOM | L2 div | max div | mean \|div\| | median \|div\| |
|---|---|---|---|---|---|---|
| 10 | 0.134% | +0.0063% | 3.39e-4 | 0.158 | 9.5e-5 | 3.6e-5 |
| 11 | 0.128% | +0.0181% | 3.84e-4 | 0.107 | 1.14e-4 | 3.8e-5 |
| 12 | 0.265% | +0.0391% | 3.96e-4 | 0.060 | 1.49e-4 | 5.4e-5 |
| 13 | 0.232% | +0.0247% | 3.34e-4 | 0.070 | 1.14e-4 | 4.0e-5 |
| 14 | 0.138% | +0.0212% | 3.37e-4 | 0.144 | 1.10e-4 | 3.7e-5 |
| 15 | 0.161% | +0.0206% | 3.38e-4 | 0.096 | 7.9e-5 | 1.7e-5 |
| 16 | 0.157% | +0.0165% | 4.19e-4 | 0.163 | 1.15e-4 | 3.2e-5 |
| **17** | **0.112%** | **+0.0191%** | **2.33e-4** | **0.084** | 8.2e-5 | 2.8e-5 |

Further properties of the divergence:
- The signed net flux is |net| ~ 1e-20 in every state.
- The max sits in the cells at the downstream lid corners: x ≈ 0.994, y ≈ 0.006
  or 0.994, z ≈ 0.994–0.998. That is, next to the lid edge where the lid meets the
  downstream wall and the end walls.
- Four cells away from the walls, the max is 6e-3 and the L2 norm 1.2e-4 (T=17).
- About 0.7% of the cells exceed 1e-3 (T=17).
- For comparison, rank 16 at N=256 has L2 0.9–2.1e-3 and max 0.29–0.93.
- The FOM N=256 has L2 3.5e-15.

## Numbers the text may quote (source: file @ snapshot time)

FOM and A&K:
- **FOM vs A&K:**
  - 5.20 / 9.37% at N=64 (`TN/steady_p20/data/akwp_fom_Re1000_N64.bin`).
  - 0.40 / 0.74% at N=256 (`TN/seq256_T10/data/akwp_fom_Re1000_N256.bin`).
  - Observed orders 1.74–1.97.
- **FOM whole field vs N=256:** 6.87% at N=64 down to 0.54% at N=192
  (`TN/seq192_T20`).

Rank 16:
- **N=192, whole field vs the N=256 FOM:** 0.98–1.38%, with 3.48–4.65% in v
  (`S5/R6/seq192_r16/data/…_snap{9,19..26}.bin`, t=10, 20–27).
- **N=256, same grid:** 1.19–1.52%, v 4.63–8.16%. The 8.16% is the t=10 state
  (`…N256_r16_snap9.bin`); the other seven states give 4.63–6.17%.
- **Centreline, N=192–256:**
  - vs A&K: u(z) 0.32–1.09%, w(x) 0.86–1.56%.
  - vs FOM: 0.31–0.88 / 0.47–0.90%.

Rank 24:
- **Tracks the FOM on every grid.**
  - N ≤ 128: equal to the FOM to the digits of Table 2. The same-grid difference is
    0.015–0.032% in the whole field and 0.07–0.14% in v
    (`R2/hosvd64_r24 @15`, `R2/hosvd96_r24 @15`, `R6/seq128_r24 @20`).
  - N=192: 0.54–0.58% vs N=256 (FOM 0.54%), v 0.53–0.65% (FOM 0.48%).
- **N=256, same grid:** 0.11–0.27% whole field, 0.48–1.00% in v
  (`R6/seq256_r24 snap9..16`).
  - At T=17: 0.112%, v 0.50%, KE +0.019%.
- **N=256 centreline vs A&K:** 0.32–0.42 / 0.67–0.75%, against the FOM's
  0.40 / 0.74%.
- **N=256 centreline vs FOM:** 0.028–0.11 / 0.065–0.24%.

Orthogonal DLRA, r=24:
- Whole field vs N=256: 6.88 / 3.22 / 1.75%, v 7.93 / 3.55 / 1.81% (N=64 / 96 / 128).
- Same-grid difference 0.0026 / 0.0060 / 0.010%, against 0.015 / 0.022 / 0.032%
  for the DLRA.
- Sources: `R2/df64_r24 @15`, `R2/df96_r24 @15`, `R6/df128_r24 @20`.

Figure 8 (`R6/seq192_r16 snap19`, t=20, vs `TN/seq192_T20`):
- Volume relative L2: u 1.08%, v 3.87%, w 1.37%, whole field 1.26%.
- Against the N=256 FOM: 1.38% whole field, 3.94% v.
- The state is the worst of the N=192 band in the whole field: 1.38 of 0.98–1.38%.

Figure 7 DLRA states, at the horizon of the same-grid FOM (the old choice):

| N | state | u(z) / w(x) vs A&K | note |
|---|---|---|---|
| 64 | rest64_r16 @50 | 5.21 / 9.28% | |
| 128 | seq128_r16 @20 | 1.24 / 2.71% | |
| 256 | seq256_r16 @10 | 1.02 / 1.52% | the band's largest A&K error; t=17 would give 0.32 / 1.20% |

To show another state, change `FIG7_STATE` in the script.

## What changed against the old paper (`paper/dlr_cfd.tex`, lines 1621–1816)

Unchanged (the FOM is bitwise the same):
- **tab:ak-convergence:** 5.20 / 2.51 / 1.43 / 0.70 / 0.40 and 9.37 / 4.55 /
  2.72 / 1.23 / 0.74, with orders 1.79, 1.96, 1.78, 1.95 and 1.78, 1.78, 1.97,
  1.74.
- **tab:field-wp, FOM columns:** 6.87 / 3.20 / 1.75 / 0.54 and 7.92 / 3.54 /
  1.81 / 0.48.

**tab:field-wp, DLRA columns:**

| N, r | old all / v | new all / v |
|---|---|---|
| 64, 16 | 6.84–6.88 / 8.10–8.34 | 6.83–6.89 / 8.13–8.28 |
| 96, 16 | 3.30–3.38 / 4.06–4.53 | 3.26–3.33 / 3.92–4.41 |
| 128, 16 | 1.84–2.01 / 3.43–4.63 | 1.85–1.99 / 3.47–4.25 |
| 192, 16 | 1.06–1.36 / 3.62–4.87 | 0.98–1.38 / 3.48–4.65 |
| 256, 16 | 1.23–1.62 / 4.71–5.88 | 1.19–1.52 / **4.63–8.16** (one state at t=10) |
| 64, 96, 128 at r=24 | 6.88 / 7.92, 3.22 / 3.54, 1.75 / 1.81 | unchanged (v at N=128: 1.80) |
| 192, 24 | 0.54–0.58 / 0.55–0.63 | 0.54–0.58 / 0.53–0.65 |
| 256, 24 | 0.09–0.20 / 0.41–0.81 | **0.11–0.27 / 0.48–1.00** |

**tab:ak-dlra, accuracy columns:**

| N, r | old vs A&K | new vs A&K | old vs FOM | new vs FOM |
|---|---|---|---|---|
| 64, 16 | 5.16–5.24 / 9.35–9.50 | 5.12–5.33 / 9.25–9.43 | 0.07–0.16 / 0.06–0.23 | 0.079–0.21 / 0.10–0.32 |
| 96, 16 | 2.52–2.75 / 4.57–5.05 | 2.43–2.74 / 4.57–5.19 | 0.26–0.40 / 0.29–0.75 | 0.19–0.39 / 0.21–0.92 |
| 128, 16 | 1.32–1.71 / 2.77–3.00 | 1.10–1.71 / 2.48–2.92 | 0.20–0.48 / 0.28–0.71 | 0.24–0.57 / 0.22–0.72 (t=20–27 only) |
| 192, 16 | 0.61–1.53 / 1.27–1.80 | 0.62–1.09 / 1.25–1.56 | 0.32–1.06 / 0.38–0.80 | 0.31–0.83 / 0.47–0.90 (t=20–27 only) |
| 256, 16 | 0.40–1.35 / 0.73–1.45 | 0.32–1.02 / 0.86–1.52 | 0.31–1.18 / 0.64–1.06 | 0.32–0.88 / 0.55–0.88 |
| 64, 24 | 5.21 / 9.38 | 5.21 / 9.39 | 0.005 / 0.011 | 0.0051 / 0.0099 |
| 96, 24 | 2.54 / 4.56 | 2.54 / 4.57 | 0.005 / 0.023 | 0.0037 / 0.0100 |
| 128, 24 | 1.43 / 2.73 | unchanged | 0.009 / 0.020 | unchanged |
| 192, 24 | 0.68–0.74 / 1.22–1.31 | 0.68–0.75 / 1.19–1.30 | 0.013–0.055 / 0.025–0.099 | 0.013–0.059 / 0.024–0.088 |
| 256, 24 | 0.37–0.43 / 0.67–0.77 | 0.32–0.42 / 0.67–0.75 | 0.027–0.052 / 0.050–0.168 | **0.028–0.11 / 0.065–0.24** |

**tab:final-diagnostics and the Divergence paragraph** (N=256, r=24):

| quantity (T=17) | old | new |
|---|---|---|
| velocity error | 0.111% | 0.112% |
| energy difference | +0.0396% | +0.0191% |
| L2 divergence | 4.13e-4 | 2.33e-4 |
| max divergence | 0.0666 | 0.084 |
| median \|div\| | 4.5e-5 | 2.8e-5 |
| mean \|div\| | 1.3–1.4e-4 | 0.8–1.5e-4 (t=10–17) |

- The "after 12 steps" row and "max 0.067–0.094 over the last twelve steps" have
  no counterpart: the diagnostic was not run.
- Over the snapshots t=10–17 the range is L2 2.3–4.2e-4 and max 0.060–0.163.

Text sentences that change:
- **"at N=192 its whole-field difference from the N=256 FOM is 1.06–1.36%, with
  3.62–4.87% in v":** now 0.98–1.38% and 3.48–4.65%.
- **"Rank 24 … at N=256 its whole-field error against the same-grid FOM is
  0.09–0.20%, with 0.41–0.81% in v":** now 0.11–0.27% and 0.48–1.00%.
  - The upper ends come from one excursion at t=12–13.
  - Without t=12–13 the range is 0.11–0.16% and 0.48–0.71%.
- **"external-reference centreline errors of 0.37–0.43% and 0.67–0.77%":** now
  0.32–0.42% and 0.67–0.75%.
- **Figure 8 titles:** 1.1% in u (old 1.0%) and 3.9% in v (old 4.8%).
- **Where the rank-starved state errs** (new difference panels):
  - Δv peaks along both end walls in the upper half (y ≈ 0.1 and 0.9,
    z ≈ 0.7–0.8) and near the two lower corners.
  - Δu forms a band through the lower core, along the primary vortex
    (x ≈ 0.5–0.7, z ≈ 0.2–0.5).
  - The old text said: "in v near the lower corners, where v peaks, and along the
    end walls". That still holds, but the largest Δv is now in the upper part of
    the end walls.
- **Figure 7:**
  - It has a fourth panel: (c) u(z) and (d) w(x) are separate.
  - The profiles are drawn from the full field, as continuous lines, rather than
    as polylines through the 17 stations.
  - Rank 24 now appears in the error panels.

## Draft captions

**Figure 7** (`centerline_re1000_ak.pdf`):

> Cubic-cavity centreline profiles at $\mathrm{Re}=1000$ compared with the steady
> 3D spectral solution of Albensoeder and Kuhlmann~\cite{AlbensoederKuhlmann2005}
> (A\&K, open triangles; Tables~5--6 of that reference). (a)~$u(z)$ along
> $x=y=\tfrac12$ and (b)~$w(x)$ along $y=z=\tfrac12$: FOM at $N=64$ (dotted), $128$
> (dashed) and $256$ (solid), from grey to black, and the DLRA with $r=16$ (orange,
> in the line style of its grid), one sampled state per grid, the one at the horizon of the
> same-grid FOM ($t=50$ from rest at $N=64$; $t=20$ and $t=10$ from the transferred
> start at $N=128$ and $256$). Insets magnify the near-wall extrema. (c)~$u(z)$ and
> (d)~$w(x)$: relative $L^2$ errors at the A\&K stations against the grid size for
> the FOM, the DLRA with $r=16$ and the DLRA with $r=24$; bars span the sampled DLRA
> states (Table~2) with markers at their midpoints, and the $r=16$ markers are
> shifted to the right for legibility.
> The coordinate conversion is $z=\tfrac12-x_{\rm AK}$, $x=y_{\rm AK}+\tfrac12$,
> $u=v_{\rm AK}/\mathrm{Re}$, $w=-u_{\rm AK}/\mathrm{Re}$.

**Figure 8** (`cavity_spatial_re1000_N192_r16.pdf`):

> Spatial comparison in the cubic cavity at $\mathrm{Re}=1000$, $N=192$, $r=16$:
> the DLRA state at $t=20$ against the same-grid FOM at $T=20$, both started from
> the same transferred coarse FOM field. Top row: $u(x,z)$ on $y=0.5$; bottom row:
> $v(y,z)$ on $x=0.5$. Columns show the FOM, the DLRA and their signed difference,
> normalized by $U_{\rm lid}$; each difference panel has its own scale, and its
> title gives the relative $L^2$ difference of that component over the whole
> volume. The state is one sample of a fluctuating, rank-starved trajectory: over
> $t=20$--$27$ its whole-field difference from this FOM varies between $0.83\%$ and
> $1.26\%$ ($3.5$--$4.6\%$ in $v$).
