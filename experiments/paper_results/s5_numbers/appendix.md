# Appendix A (`app:checks`) rerun with the final code, 3 December 2026

**Binary.** Every run uses the campaign's frozen binary
`experiments/cavity3d/data/s5_2026-12-02/bin/benchmark_dlra_a2d9baf`.
`git diff a2d9baf HEAD -- experiments/cavity3d PSI-BOIL/Src/DLRA` is empty, so
this is the solver at HEAD. Defaults throughout: fibers, exact pressure
forcing, fast transforms, synchronous stages, quadrature tolerance 1e-5,
exponential sum with delta <= 1e-2 (L = 7 at N = 32, 8 at N = 64), joint
rounding of the corrector with oversampling 20, phi oversampling 10, width-check
tolerance 1.

**Runs.** Group RA of `experiments/run_s5_campaign.sh` (`SETS=RA ... run`, and
`SETS=RA ... timing` for the pinned timings), one folder per run under
`experiments/cavity3d/data/s5_2026-12-02/RA/`. The defaults at N = 64,
Re = 1000 are the R2 runs `R2/hosvd64_r16` and `R2/hosvd64_r24` (their
diagnostics do not change the run; the preflight checks this bit for bit).

**Analysis.** `experiments/paper_results/plot_s5_appendix.py` (research env
python). It writes every number below to `s5_numbers/appendix_numbers.txt` and
redraws `paper/figures/diagnostics.pdf` (+ `.png`).

| run (RA/...) | what | command |
|---|---|---|
| `ranks32_s{1,2,3}_base` | Re=100, N=32, T=2, ranks 8-24, seeds 1-3, defaults | `DLRA_INIT_SEED=s DLRA_RANKS=8,12,16,24 ranks 32 100` |
| `ranks32_s*_quad5e-8` | same, old quadrature | `+ DLRA_PHI_QUAD_TOL=5e-8 DLRA_PHI_QUAD_Q=5` |
| `ranks32_s*_d1e-3`, `_d1e-4` | same, delta 1e-3 (L=9), 1e-4 (L=13) | `+ DLRA_POISSON_DELTA=...` |
| `ranks32_s*_L20` | same, L = 20 fixed | `+ DLRA_POISSON_SKETCH_L=20` |
| `delta64_r16_d{1e-3,1e-4}` | Re=1000, N=64, r=16 from the R2 start, T=23, snapshot per unit | `DLRA_POISSON_DELTA=... DLRA_AKWP_START=<seq64 start> DLRA_T_END=23 DLRA_AKWP_SNAP=1 akwp dlra 64 16 1000` |
| `delta64_r24_d{1e-3,1e-4}` | same, r=24, T=15 | `... akwp dlra 64 24 1000` |
| `shadow64_r{16,24}_base` | shadow check every 10th rounding, T=5 from the R2 start | `DLRA_SHADOW_EVERY=10 DLRA_ROUND_PROFILE=1 DLRA_AKWP_START=<seq64> DLRA_T_END=5 akwp dlra 64 r 1000` |
| `shadow64_r*_of10` | same, correction oversampling 10 | `+ DLRA_FUSED_OVERSAMPLING=10` |
| `shadow64_r*_sep` | same, four separate roundings | `+ DLRA_JOINT_ROUNDING=0` |
| `shadow64_r*_{L30,of10_L30,sep_L30}` | the three above with L = 30 | `+ DLRA_POISSON_SKETCH_L=30` |
| `diag32_Re100_r8_T10` | KE of DLRA and matched FOM, core slice norms | `diag 32 100 8 10` |
| `qf32_Re100_r8_T10` | both inverse families per step and stage | `DLRA_T_END=10 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1 akwp dlra 32 8 100` |
| `diag64_Re1000_r8_T2` | KE vs matched FOM, Re=1000 transient | `diag 64 1000 8 2` |
| `div64_Re1000_r8_T2` | corrected divergence per step | `DLRA_T_END=2 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1 akwp dlra 64 8 1000` |
| `fomsens32_Re1000` | FOM perturbation | `fomsens 32 1000 1e-10` |
| `mp_{joint,of10}_N{1024,4096}_r16`, `mp_sep_N1024_r16` | pinned timings, 3 repeats (timing phase) | `DLRA_MEMPROBE_PROFILE=1 DLRA_PROFILE_SKIP=5 DLRA_ROUND_PROFILE=1 [+ DLRA_JOINT_ROUNDING=0 / DLRA_FUSED_OVERSAMPLING=10] memprobe dlra N 16 30` |

Wall time of the accuracy part: about 25 min on 8 cores.

---

## 1. Quadrature tolerance

**Old claim.** "At N=32, three start-up seeds give the same errors at ranks 8
to 24 with the quadrature tolerance 1e-5 of Section 4.3 and with 5e-8 (q=5)."

**How it was produced.** `ranks 32 100` with `DLRA_INIT_SEED` and
`DLRA_PHI_QUAD_TOL=5e-8 DLRA_PHI_QUAD_Q=5` (the defaults before 2 December,
`perk_integrator.h`). Written in 6276854 (2 December) from the development
runs of 06dff84; no run folder in the repository.

**New values** (`RA/ranks32_s{1,2,3}_{base,quad5e-8}`; Re=100, N=32, T=2).
Medians over the three seeds, tolerance 5e-8 / default:

| rank | u | v | w | default: max/min over seeds (u, v, w) |
|---|---|---|---|---|
| 8 | 0.87 | 0.78 | 0.96 | 1.24, 3.06, 1.21 |
| 12 | 0.99 | 1.02 | 0.90 | 1.12, 1.07, 1.21 |
| 16 | 0.92 | 0.94 | 0.86 | 1.46, 1.10, 1.02 |
| 24 | 1.05 | 1.37 | 1.04 | 14.8, 4.96, 10.0 |

Per seed the ratios are 0.53-1.63. The default errors themselves vary between
seeds by factors up to 3.1 at ranks 8-16 and 15 at rank 24 (seed 3 at rank 24:
u 4.2e-7 against 2.8e-8 and 6.3e-8; the R2 sweep with the default seed 42 has
1.8e-8). Every median ratio is inside the seed variation of its rank and
component except rank 16, w (0.86 against a seed spread of 2 %; the seed-42
run has w 1.32e-5, below both arms). Verdict: "the same errors" holds as
"the same within the variation between seeds", not as equality.

**Draft.**
```latex
\paragraph{Quadrature tolerance}
At $\mathrm{Re}=100$, $N=32$, from rest to $T=2$, ranks $8$ to $24$ and
three start-up seeds, the tolerance $5\times10^{-8}$ with $q\ge5$ instead of
the $10^{-5}$ of Section~\ref{sec:quadrature} changes the medians over the
seeds of the $u$-, $v$- and $w$-errors by factors between $0.78$ and $1.37$,
whereas the errors with either tolerance vary between seeds by factors up to
$3.1$ at ranks $8$ to $16$ and $15$ at rank $24$.
```

## 2. Exponential-sum accuracy

**Old claims.** (i) "17-23% ... (medians over the Re=1000, N=64 runs at ranks
24 and 16 ...), and the inexact inverse contributes about 1% of it, so
delta=1e-2 stays below the rounding term." (ii) "At N=32, three start-up seeds
give the same errors at ranks 8 to 24, within their spread, with delta=1e-2,
1e-3 and 1e-4 and with L=20 fixed; at N=64, Re=1000, the errors at ranks 16
and 24 change by at most 30%, less than the spread between runs from different
starts (Section 5.2)."

**How it was produced.** (i) `DLRA_CORR_DIAG=1` columns `din1, din2, dX1` of
`R2/hosvd64_r{16,24}/data/akwp_diag_*.csv` (b55f7da, today). (ii) `ranks 32 100`
with `DLRA_POISSON_DELTA` / `DLRA_POISSON_SKETCH_L=20` and `akwp dlra 64 r 1000`
with `DLRA_POISSON_DELTA` (comment in `dlra_ns.h`: "Rank sweeps at N = 32
(three seeds) and N = 64, Re = 1000 are unchanged within the seed spread");
6276854, no run folder.

**New values.**
(i) unchanged: ||D_h Y^(1)|| / ||D_h Y*|| median 0.228 at r=16 (5-95 %:
0.167-0.292) and 0.167 at r=24 (0.113-0.259); the inexact-inverse part
||D_h X_1|| / ||D_h Y^(1)|| median 0.93 % and 1.24 %; the rounding part
||D_h E_1|| is 1.00 of ||D_h Y^(1)||. The measured delta of the L=8 sum is
7.5e-3. **The sentence stays.**

(ii) N=32, medians over the seeds, arm / default (default L=7):

| rank | delta=1e-3 (L=9) u v w | delta=1e-4 (L=13) u v w | L=20 u v w |
|---|---|---|---|
| 8 | 0.92 0.84 0.93 | 0.78 0.56 0.91 | 0.88 0.79 0.93 |
| 12 | 1.01 1.04 0.94 | 1.06 1.01 1.08 | 1.02 1.01 0.96 |
| 16 | 0.73 0.89 0.83 | 0.66 0.66 0.62 | 0.80 0.89 0.75 |
| 24 | 0.94 0.77 0.90 | 0.71 0.79 0.72 | 0.73 1.13 0.64 |

All within factors 0.56-1.13. At rank 16 all three are lower than the default
(by 11-38 %), and so is the tighter quadrature (by 6-14 %), which does not
change delta; the seed-42 default (u 7.0e-6, w 1.3e-5) lies within the range of
the other arms there. So the rank-16 shift is not a clean delta effect, but
"the same errors" is not literally true at rank 16.

N=64, Re=1000, errors at T=15 against `refs/fomsync64`:

| run | L | u | v | w | u band t=15..23 |
|---|---|---|---|---|---|
| r=16, delta=1e-2 (R2) | 8 | 2.88e-3 | 1.43e-2 | 3.75e-3 | 2.55-3.04e-3 |
| r=16, delta=1e-3 | 11 | 2.63e-3 | 1.56e-2 | 3.46e-3 | 2.42-2.77e-3 |
| r=16, delta=1e-4 | 15 | 2.47e-3 | 1.67e-2 | 3.56e-3 | 2.46-3.13e-3 |
| r=24, delta=1e-2 (R2) | 8 | 1.20e-4 | 6.65e-4 | 1.60e-4 | |
| r=24, delta=1e-3 | 11 | 9.90e-5 | 5.71e-4 | 1.35e-4 | |
| r=24, delta=1e-4 | 15 | 1.09e-4 | 5.56e-4 | 1.41e-4 | |

Largest change 18 % (r=24, u, delta=1e-3); at r=16 at most 17 % (v), and
the three rank-16 runs move through the same band of u-errors. Section 5.2 no
longer has "runs from different starts"; the comparison is now with the
rank-16 band of Section 5.2 (2.6-3.0e-3).

**Draft.**
```latex
\paragraph{Exponential-sum accuracy}
The divergence entering the second correction, which
Lemma~\ref{lem:correction} attributes to the first rounding and to the
inexact inverse, is $17$--$23\%$ of the divergence entering the first
(medians over the $\mathrm{Re}=1000$, $N=64$ runs at ranks $24$ and $16$ of
Figure~\ref{fig:verification}d), and the inexact inverse contributes about
$1\%$ of it, so $\delta=10^{-2}$ stays below the rounding term.  At $N=32$,
with the seeds and ranks of the previous paragraph, $\delta=10^{-3}$
($L=9$), $10^{-4}$ ($L=13$) and $L=20$ fixed, against $L=7$ for
$\delta=10^{-2}$, change the medians of the errors by factors between
$0.56$ and $1.13$; only at rank $16$ are all three lower, by $11$--$38\%$,
and there the tighter quadrature, which leaves $\delta$ unchanged, lowers
them too.  At $N=64$, $\mathrm{Re}=1000$, $\delta=10^{-3}$ and $10^{-4}$
($L=11$ and $15$, against $L=8$) change the errors at $T=15$ by at most
$18\%$ at ranks $16$ and $24$, and between $t=15$ and $23$ the three
rank-$16$ runs move through the same band of $u$-errors,
$2.4$--$3.1\times10^{-3}$ (Section~\ref{sec:cavity}).
```

## 3. Randomized rounding

**Old claim.** Shadow check every 10th correction at N=64, Re=1000, r=16 and
24: kept velocity a median 3e-4 of its truncation error from the dense
ST-HOSVD of the exact sum; phi-sums 1.00 of the dense truncation error in the
median, 1.005 at the 95th percentile; with o=10 for the corrections the median
grows to 5e-2 and 8-12 % of the corrections fail the check and are re-rounded
at twice the width, so the step is not cheaper.

**How it was produced.** `DLRA_SHADOW_EVERY=10` (`dlra_ns.h::shadow_poisson`,
`perk_integrator.h::shadow_phi`), `DLRA_FUSED_OVERSAMPLING=10`,
`DLRA_ROUND_PROFILE=1` (calls and retries); numbers from the comments in
`poisson_lowrank.h` (fused_oversampling) and `perk_integrator.h`
(phi_quad_oversampling), 06dff84; no run folder.

**What the shadow check measures.** Its reference is T_r(u* - dt grad p) with
p from the *exact* inverse (dense DCT solve), compared with the kept velocity
relative to the truncation error |T_r(exact sum) - exact sum|. At the default
L=8 the kept velocity therefore also carries the exponential-sum error delta.
The `_L30` arms use the L=30 sum (the shadow's own natural solve, whose
deviation is ~1e-6 of the truncation error), so their deviation is the
rounding's alone. The first check (#0, the first correction after the start)
is an outlier at the default L (up to 8.6, where the truncation error is 2.6e-6
of the field) and is excluded below; it is 4e-5 to 2e-3 in the L30 arms.
For the phi-sums, the reference is the truncated HOSVD (`TuckerTensor3D::hosvd`)
of the dense sum, not the sequentially truncated one.

**New values** (213 correction checks and 642 phi checks per run, u, v, w pooled):

| run | kept vs exact: median | 95 % | max | width-check retries (velocity roundings) |
|---|---|---|---|---|
| r=16, default (L=8) | 5.0e-3 | 1.0e-2 | 1.6e-2 | 0 of 6402 |
| r=16, L=30 | 1.3e-3 | 2.4e-3 | 4.5e-3 | 0 |
| r=16, o=10, L=30 | 8.7e-2 | 0.17 | 0.44 | 3 of 6402 |
| r=16, o=10, L=8 | 9.2e-2 | 0.18 | 0.38 | 1 |
| r=24, default (L=8) | 6.9e-3 | 2.3e-2 | 3.4e-2 | 0 |
| r=24, L=30 | 3.9e-3 | 7.5e-3 | 1.1e-2 | 0 |
| r=24, o=10, L=30 | 0.12 | 0.22 | 0.36 | 3 |
| r=24, o=10, L=8 | 0.11 | 0.20 | 0.30 | 4 |

phi-sums: |rounded - Z| / |HOSVD_r(Z) - Z| median 1.0000 (r=16) and 1.0001
(r=24), 95th percentile 1.0002 and 1.0005, max 1.0035; no width-check retry in
6402 phi roundings per run. q = 3 nodes throughout (|h L| <= 0.12 at Re=1000).

So: (a) the rounding deviation is 1.3-3.9e-3 in the median, not 3e-4 (an order
of magnitude larger than claimed, still far below the truncation error);
(b) phi-sums confirmed (1.0000-1.0001, 95 % <= 1.0005); (c) o=10 for the
corrections: median 0.09-0.12 (not 5e-2) and almost no width-check failures in
this flow (<= 4 of 6402 roundings, 0.06 %), so "8-12 % of the corrections fail
the check" is **not reproduced** at N=64, Re=1000. Whether o=10 saves time is
the timing below.

**Timing of o=10** (pinned to core 2, idle machine, 3 repeats each, spread
< 1 %; memprobe from rest at Re=100, mean over steps 6-30; `RA/mp_joint_*`,
`RA/mp_of10_*`):

| N, r=16 | o=20 (default) ms/step | o=10 ms/step | ratio | velocity roundings re-rounded with o=10 |
|---|---|---|---|---|
| 1024 | 116.0 | 108.2 | 0.93 | 0 of 150 |
| 4096 | 473.8 | 449.1 | 0.95 | 9 of 150 (6 %; at most 18 % of the corrections) |

With o=20 no rounding is re-rounded in any timing run. So o=10 makes the step
5-7 % **cheaper**, not "not cheaper"; the width check fails often only in the
start-up from rest on the finest grid (6 % of the velocity roundings at
N=4096), never more than 0.06 % in the developed flow. The reason to keep
o=20 is accuracy: with o=10 the kept velocity deviates 30-65 times more from
the dense truncation (median 0.09-0.12 against 1.3-3.9e-3 of the truncation
error).

**Draft.**
```latex
\paragraph{Randomized rounding}
We compare the roundings inside the solver with dense truncations of the
exact sums, at every $10$th rounding over five time units at $N=64$,
$\mathrm{Re}=1000$, $r=16$ and $24$, from the starts of
Table~\ref{tab:price}.  The rounded $\phifun$-sums reach $1.0000$--$1.0001$
of the error of the truncated HOSVD of the dense sum in the median and at
most $1.0005$ at the 95th percentile.  The velocity kept after a correction
deviates from the sequentially truncated HOSVD of the exact sum, with the
exact inverse Laplacian, by a median of $1.3\times10^{-3}$ ($r=16$) and
$3.9\times10^{-3}$ ($r=24$) of the truncation error it carries, and by at
most $1.1\times10^{-2}$; these runs use $L=30$, so that the deviation is the
rounding's own, and with $\delta=10^{-2}$ the inexact inverse raises the
medians to $5\times10^{-3}$ and $7\times10^{-3}$.  For the corrections, the
oversampling $o=10$ customary for Gaussian test
matrices~\cite{HalkoMartinsson2011} raises the median deviation to
$0.09$--$0.12$ of the truncation error, up to $0.44$.
Its width check rarely fails (in at most $0.06\%$ of the velocity
roundings here, and $6\%$ in the start-up from rest at $N=4096$), and it
makes a step $7\%$ cheaper at $N=1024$ and $5\%$ at $N=4096$, $r=16$; we
keep $o=20$, whose roundings are $30$ to $65$ times closer to the dense
truncation, for that accuracy.
```

## 4. Fused and shared correction roundings

**Old claim.** Truncating dp before the gradient leaves the corrected velocity
a median 2 %, up to 26 %, of its truncation error from the dense ST-HOSVD;
full-width shared and separate roundings agree to 1e-15; at the used widths
the deviations are statistically the same; at N=1024, r=16 the shared sketch
makes the four roundings 1.6x faster.

**How it was produced.** The `s2r` column of the same shadow check, i.e.
T_r(u* - dt grad dp_r) with dp_r the run's own pressure increment (now rank r,
`DLRA_POISSON_SKETCH_MULT=1` since 2 December; the "2 %, up to 26 %" dates
from a993d38, 24 September, when dp was kept at rank 2r and the sum used
L=30); `test_joint_rounding` (make check) for 1e-15; `DLRA_JOINT_ROUNDING=0`
for the separate roundings; the 1.6x from a memprobe stage profile (6276854,
no run folder).

**New values.**
- dp truncated to rank r before the gradient (`s2r`, L=30 arms): median 0.56
  (r=16) and 0.34 (r=24) of the truncation error, 95th percentile 0.82 and
  0.50, max 1.09 and 0.64 (default L: medians 0.58 and 0.35). **The old
  "2 %, up to 26 %" is an order of magnitude too small for the current
  rank-r pressure increment**; the fused correction matters more, not less.
- full-width sketches, shared vs separate, `test_joint_rounding` (N=24, r=4,
  L=20) in `check.log` of the campaign: 3.4e-15 (p'), 2.0-2.4e-15 (u, v, w).
- at the widths used (L=30 arms): median 1.34e-3 shared vs 1.21e-3 separate
  (r=16), 3.92e-3 vs 3.68e-3 (r=24); 95th percentiles 2.4e-3 vs 2.9e-3 and
  7.5e-3 vs 7.1e-3. Statistically the same (also at the default L: 5.0e-3 vs
  5.0e-3, 6.9e-3 vs 6.5e-3). The unit test gives the same picture over 8
  seeds at o = 5, 10, 20.

**Timing of the shared sketch** (pinned, 3 repeats, N=1024, r=16, memprobe
from rest; `RA/mp_joint_N1024_r16`, `RA/mp_sep_N1024_r16`): the four
roundings of a correction take 57.5 ms per step shared (sketch 25.3, QR /
projection / check / truncation 32.2) against 83.2 ms separate (p' 20.4,
u, v, w 62.8): **1.45x** (old: 1.6x). The whole corrector 64.2 vs 98.1 ms
(1.53x), the step 116.0 vs 150.5 ms (1.30x; the separate arm's repeats
spread 146.9-151.5 ms, the shared arm's 115.9-116.2 ms). No width-check
retry in either arm.

**Draft.**
```latex
\paragraph{Fused and shared correction roundings}
Truncating $\delta p$ to rank~$\mathbf r$ before taking its gradient, instead
of the fused correction of Section~\ref{sec:poisson}, leaves the corrected
velocity a median of $34\%$ ($r=24$) and $56\%$ ($r=16$), and up to
$109\%$, of its own truncation error away from the dense sequentially
truncated HOSVD of the exact sum (same checks as above).  With full-width
sketches, the shared and the separate roundings of a correction agree to
$3\times10^{-15}$; at the widths we use, their deviations from the dense
truncation are statistically the same (medians $1.3\times10^{-3}$ and
$1.2\times10^{-3}$ at $r=16$, $3.9\times10^{-3}$ and $3.7\times10^{-3}$ at
$r=24$), and at $N=1024$, $r=16$ the shared sketch makes the four roundings of a
correction $1.45$ times faster and the step $1.3$ times faster.
```

## 5. Conditioning of the interpolatory projection (and Figure fig:diagnostics)

**Old claims.** N=32, r=8, Re=100, T=10 (1067 steps): KE of the DLRA within
0.24 % of the FOM's, ends 0.17 % above; ||(S^T U)^-1||_2 in [3.0, 4.9],
||(V^T S_V)^-1||_2 in [17, 39] ([17, 26] after t=1), no upward drift, product
below 1.7e2; QDEIM bound ~4.3e2 two orders above; second family an order of
magnitude larger than the first; Re=1000 ranges [2.2, 8.9], [2.6, 11.0],
[24, 87], [36, 130] (from today's R2 runs); core singular values fall by
2.2-3.3 orders (lid-tangent, lid-normal) and 4.7-4.9 (spanwise).

**How it was produced.** `diag 32 100 8 10` (KE against the matched spectral
FOM every 26 steps, Frobenius norms of the first family of u per mode, core
slice norms at T) and `akwp dlra 32 8 100` with `DLRA_T_END=10
DLRA_PROJ_DIAG=1` (both families, spectral norm, per step) - track_zj (diag)
and track_zi `qf_re100_N32_r8` (families), binary 2bba99c, October.

**What is logged.** `DLRA_PROJ_DIAG` in the akwp driver writes, per step,
stage (1, 2) and component, the *largest over the three modes* of each
family (`normU{s}_{c}`, `normV{s}_{c}`), their largest product (`comb`) and
kappa_Y; per-mode values are not logged by any driver at every step. The
`diag` driver prints the per-mode Frobenius norms of the first family of u
only, every 26 steps. The figure therefore shows, per component, the
per-step maximum over modes and stages of both families (spectral norms, as
in the text), not per-mode curves.

**New values** (`RA/diag32_Re100_r8_T10`, `RA/qf32_Re100_r8_T10`; the two
drivers run the same trajectory: final KE 2.5066036e-2 vs 2.5066040e-2):
- KE (both by the FOM's formula on the face arrays): max |DLRA - FOM| / FOM
  0.240 % over the run (reached at t = 9.75), final +0.233 % (2.50660e-2 vs
  2.50078e-2). The difference grows slowly after t = 3 (panel b).
- ||(S_k^T U_k)^-1||_2 in [2.74, 5.36] over all components, both stages and
  every step; [2.74, 3.54] after t=1.
- ||(V_k^T S_Vk)^-1||_2 in [9.9, 36.9]; [11.9, 28.2] after t=1.
- no drift: per time unit from t=1 the first family peaks at 3.1-3.5 and the
  second at 22-28, with step medians 18-21 throughout.
- max_k product in [29.5, 153] (<= 80 after t=1); kappa_Y in [100, 284].
- QDEIM bound sqrt(N-r+1) sqrt(4^r+6r-1)/3 = 427 at N=32, r=8: 80x the
  largest and 120x the largest after t=1 ("two orders" -> "about two orders").
- second / first family: 4-10x (not "an order of magnitude"; at Re=1000 the
  R2 ranges [2.2, 8.9] vs [24, 87] give ~10x).
- Re=1000 ranges from R2 confirmed: N=64 first [2.20, 8.91], second
  [24.2, 86.8]; N=96 [2.64, 11.00], [36.1, 129.5].
- multilinear singular values of the final rank-8 field (dense SVD of the
  unfoldings; the diag driver's core slice norms agree to the printed
  digits): log10(s1/s8) = 2.22-3.32 in x (lid-tangent) and z (lid-normal),
  4.72-5.18 in y (spanwise).

**Draft.**
```latex
\paragraph{Conditioning of the interpolatory projection}
Figure~\ref{fig:diagnostics} follows the kinetic energy and the conditioning
of the interpolatory projection over a long integration at $N=32$, $r=8$,
$\mathrm{Re}=100$, $T=10$ ($1067$ steps), with the matched FOM run alongside.
Over the whole run, start-up included, the kinetic energy of the DLRA stays
within $0.24\%$ of the FOM's and ends $0.23\%$ above it.  Over all
components, both stages and every step, the two inverse families
of~\eqref{eq:kappa} stay at $\|(S_k^\top U_k)^{-1}\|_2\in[2.7,5.4]$ and
$\|(V_k^\top S_{V_k})^{-1}\|_2\in[9.9,37]$ ($[2.7,3.5]$ and $[12,28]$ after
$t=1$), without upward drift, and their product, which bounds the
amplification by block~$k$ of~\eqref{eq:PI}, stays below $1.6\times10^2$
($80$ after $t=1$).  The worst-case QDEIM bound on the first family,
$\sqrt{N_k-r_k+1}\,\sqrt{4^{r_k}+6r_k-1}/3\approx4.3\times10^2$ at $N=32$,
$r=8$~\cite[Theorem~2.1]{DrmacGugercin2016}, is about two orders of
magnitude above the observed values.  The second family is four to ten
times larger than the first, as item~3 of Lemma~\ref{lem:PI} leads one to
expect, and grows with the grid: over the $\mathrm{Re}=1000$ runs of
Table~\ref{tab:price} (ranks $8$--$32$, $15$ to $23$ time units), the first
family stays in $[2.2,8.9]$ at $N=64$ and $[2.6,11.0]$ at $N=96$, and the
second in $[24,87]$ and $[36,130]$.  It is the larger of the two
amplification factors and warrants attention on fine grids.  The
multilinear singular values of the state at $T=10$ fall by $2.2$ to $3.3$
orders of magnitude across the eight retained modes of each factor in the
lid-tangent and lid-normal directions and by $4.7$ to $5.2$ in the spanwise
one, so the working rank does not cut into a plateau of the spectrum.
```

**Draft caption.**
```latex
\caption{Energy and conditioning at $N=32$, $r=8$, $\mathrm{Re}=100$, from
rest to $T=10$ ($1067$ steps).  (a)~Kinetic energy of the FOM and of the
interpolatory DLRA, both evaluated on the face arrays by the same formula,
every $26$ steps.  (b)~Their difference relative to the FOM.
(c)~$\|(S_k^\top U_k)^{-1}\|_2$ (dark) and $\|(V_k^\top S_{V_k})^{-1}\|_2$
(light) at every step, for each velocity component the largest over the
three modes and the two stages; dotted: the worst-case QDEIM bound on the
first family~\cite[Theorem~2.1]{DrmacGugercin2016}.}
```

## 6. Sensitivity of the central scheme

**Old claims.** Cell Reynolds number ~15.6 at N=64, Re=1000. FOM perturbed by
1e-10 after the first step: at T=2 (N=32, cell Re ~31) 2e-11 in u, 3e-11 in w,
3e-10 in v, largest early (1e-7 at t=0.25). Over the first two time units at
N=64, r=8 (427 steps): DLRA KE difference below 0.85 %, maximum corrected
divergence 0.275 U_lid, volume-weighted L2 norm below 3.9e-3 U_lid.

**How it was produced.** `fomsens 32 1000 1e-10` (track_u_small, track_zj
small_u); `diag 64 1000 8 2` for the KE (track_zb, track_zk); `akwp dlra 64 8
1000` with `DLRA_T_END=2 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1`, columns
`divmax_c2`, `divl2_c2` (track_zi `qf_re1000_N64_r8`, track_zk summary).

**New values.**
- 1000/64 = 15.6, 1000/32 = 31.2: unchanged.
- `fomsens`: at T=2.006 u 1.85e-11, v 2.64e-10, w 2.73e-11; v 1.14e-7 at
  t=0.25 (its maximum): **unchanged to the printed digits** (the FOM code did
  not change). The two FOM implementations agree to 3.8e-15.
- `diag 64 1000 8 2` (427 steps, KE every 10 steps): max |DLRA - FOM| / FOM
  0.99 % (at t = 0.94), +0.32 % at T=2. Old: below 0.85 %.
- `akwp`, after the second correction: max |div| 0.307 U_lid/L (old 0.275),
  volume-weighted L2 at most 4.60e-3 U_lid (old 3.9e-3); both reached at the
  end of the interval (0.034 / 5.6e-4 over t < 0.5, 0.30 / 4.6e-3 over
  1.5 <= t <= 2), as the rank-8 truncation error grows in the transient.

**Draft.**
```latex
\paragraph{Sensitivity of the central scheme}
The central convection operates at cell Reynolds number $\approx15.6$ at
$N=64$, $\mathrm{Re}=1000$.  A pointwise perturbation of the FOM state by
$10^{-10}U_{\rm lid}$ after the first step decays: at $T=2$ on the $N=32$ grid
(cell Reynolds number $\approx31$) it is $2\times10^{-11}$ in $u$,
$3\times10^{-11}$ in $w$ and $3\times10^{-10}$ in the weak spanwise
component $v$, where it is largest early ($10^{-7}$ at $t=0.25$).  Over
the first two time units at $N=64$, $r=8$ ($427$ steps), the kinetic energy
of the DLRA stays within $1.0\%$ of the FOM's, and the maximum corrected
divergence grows to $0.31\,U_{\rm lid}$ and its volume-weighted $L^2$ norm to
$4.6\times10^{-3}\,U_{\rm lid}$ at the end of the interval.
```

## Consistency with Sections 4.2-4.4 (for the main session)

- Section 4.4 says delta "need only stay below the relative size of the second
  term, which is a few per cent in our runs (Appendix)". The appendix (and the
  R2 data) give 17-23 % for ||D_h Y^(1)|| / ||D_h Y*||, which is the rounding
  term (||D_h E_1|| = 1.00 ||D_h Y^(1)||). "A few per cent" matches only the
  `test_poisson_krylov` figure quoted in the `dlra_ns.h` comment (2-8 %).
  Suggest "about a fifth in our runs".
- Section 4.2: "o=20 for the corrections, for which o=10 fails the check too
  often to save time." In the developed Re=1000 flow o=10 almost never fails
  the check (<= 0.06 % of the velocity roundings), and o=10 makes the step
  5-7 % cheaper at N=1024 and 4096 (pinned timings above). The statement
  should become an accuracy argument, e.g. "$o=20$ for the corrections,
  whose rounding error is then $30$ to $65$ times smaller than with $o=10$,
  at $5$--$7\%$ of the step cost (Appendix)".
  The source comment of `fused_oversampling` in `poisson_lowrank.h` ("fails
  the width check in ~10 % of the corrections ... slower than 20 at N=4096")
  is likewise out of date; not changed (no solver edits).
- Section 4.2 says the appendix compares "both roundings with the dense
  sequentially truncated HOSVD": true for the corrections; the phi-sum check
  compares with the truncated HOSVD of the dense sum (`TuckerTensor3D::hosvd`).
  The draft above says so.
- Section 4.3: "|hL| <= 2.4 in the cavity ... so q=4, and q=3 for the half
  step" - at N=64, Re=1000 the shadow log reports |sL|max = 0.12 and 3 nodes
  for every phi-sum; consistent with "q >= 3", but q = 4 occurs only at the
  low-Re/fine-grid steps.
