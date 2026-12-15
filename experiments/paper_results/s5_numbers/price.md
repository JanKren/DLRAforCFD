# Section 5.3 numbers (plot_s5_price.py)

## Table 1

```latex
\begin{tabular}{r r r r r r r r r r}
\toprule
 & & \multicolumn{3}{c}{orthogonal DLRA} & \multicolumn{3}{c}{interpolatory DLRA} & & \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
$N$ & $r$ & $u$ & $v$ & $w$ & $u$ & $v$ & $w$ & ratio $u$ & $\max\kappa_{\mathcal{Y}}$ \\
\midrule
64 & 8 & $4.2_{-2}$ & $2.1_{-1}$ & $4.6_{-2}$ & $1.1_{-1}$ & $3.6_{-1}$ & $1.1_{-1}$ & 2.6 & 775 \\
 & 12 & $7.3_{-3}$ & $4.2_{-2}$ & $1.0_{-2}$ & $1.8_{-2}$ & $8.3_{-2}$ & $2.3_{-2}$ & 2.5 & 556 \\
 & 16 & $8.9_{-4}$ & $5.1_{-3}$ & $1.2_{-3}$ & $2.1_{-3}$ & $1.0_{-2}$ & $2.9_{-3}$ & 2.4 & 573 \\
 & 24 & $1.7_{-5}$ & $1.3_{-4}$ & $3.0_{-5}$ & $1.1_{-4}$ & $5.5_{-4}$ & $1.4_{-4}$ & 6.7 & 486 \\
 & 32 & $3.1_{-7}$ & $2.5_{-6}$ & $6.1_{-7}$ & $2.3_{-6}$ & $1.2_{-5}$ & $3.7_{-6}$ & 7.5 & 740 \\
\midrule
96 & 8 & $5.9_{-2}$ & $3.3_{-1}$ & $7.3_{-2}$ & $1.0_{-1}$ & $3.9_{-1}$ & $1.2_{-1}$ & 1.8 & 1467 \\
 & 12 & $9.6_{-3}$ & $6.3_{-2}$ & $1.4_{-2}$ & $4.6_{-2}$ & $1.6_{-1}$ & $4.8_{-2}$ & 4.7 & 1261 \\
 & 16 & $1.5_{-3}$ & $7.7_{-3}$ & $2.0_{-3}$ & $2.9_{-3}$ & $1.4_{-2}$ & $3.6_{-3}$ & 2.0 & 1128 \\
 & 24 & $3.6_{-5}$ & $3.0_{-4}$ & $7.1_{-5}$ & $1.5_{-4}$ & $1.0_{-3}$ & $2.7_{-4}$ & 4.2 & 839 \\
 & 32 & $9.0_{-7}$ & $7.3_{-6}$ & $1.9_{-6}$ & $4.2_{-6}$ & $3.0_{-5}$ & $7.2_{-6}$ & 4.7 & 918 \\
\bottomrule
\end{tabular}
```

## Re=100, N=32, T=2 (u, v, w; DLRA / orthogonal / ratio u)

r=2: DLRA u 2.02e-01 v 1.01e+00 w 3.74e-01 maxdiv 1.3e-01 0.59s | orth u 1.17e-01 v 1.00e+00 w 2.47e-01 | ratio u 1.7
r=4: DLRA u 1.47e-01 v 1.04e+00 w 1.27e-01 maxdiv 6.8e-02 0.87s | orth u 5.98e-02 v 8.05e-01 w 5.89e-02 | ratio u 2.5
r=6: DLRA u 2.44e-02 v 3.69e-01 w 6.38e-02 maxdiv 2.8e-02 1.29s | orth u 6.90e-03 v 8.48e-02 w 1.47e-02 | ratio u 3.5
r=8: DLRA u 3.07e-03 v 2.60e-02 w 7.35e-03 maxdiv 5.9e-03 1.76s | orth u 2.01e-03 v 2.13e-02 w 4.77e-03 | ratio u 1.5
r=12: DLRA u 1.83e-04 v 2.00e-03 w 4.17e-04 maxdiv 8.8e-04 3.34s | orth u 7.81e-05 v 1.14e-03 w 1.71e-04 | ratio u 2.3
r=16: DLRA u 6.99e-06 v 1.53e-04 w 1.32e-05 maxdiv 7.0e-05 5.71s | orth u 1.85e-06 v 3.02e-05 w 3.49e-06 | ratio u 3.8
r=24: DLRA u 1.82e-08 v 2.56e-07 w 3.08e-08 maxdiv 3.4e-08 11.87s | orth u 1.88e-09 v 1.05e-08 w 1.50e-09 | ratio u 9.7

## Re=1000, N=64, FOM drift start->T15: u 3.08e-04 v 1.42e-03 w 4.08e-04 all 3.75e-04

r=8: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 1.08e-01 v 3.59e-01 w 1.06e-01 all 1.11e-01 | rms u 7.39e-02 v 3.45e-01 w 8.74e-02 all 8.61e-02 | states u 1.00e-01-1.83e-01 v 4.46e-01-6.71e-01 w 1.18e-01-1.63e-01 all 1.19e-01-1.80e-01 | ratio u (mean / orth T15) 2.58
      trunc u 1.51e-02 v 4.73e-02 w 2.44e-02 all 2.01e-02 | orth T15 u 4.20e-02 v 2.11e-01 w 4.63e-02 all 4.76e-02 | DLRA T15 u 1.19e-01 v 4.50e-01 w 1.55e-01 all 1.41e-01 | DLRA band u 1.05e-01-1.83e-01 v 4.22e-01-6.60e-01 | change/unit t DLRA 8.0e-02-1.5e-01 orth 3.3e-03-1.0e-02 | kappa max 775 med 518
      residual dlra t>=10: median 9.83e-01 min 5.21e-01 max 2.75e+00
      residual orth t>=10: median 6.34e-02 min 3.09e-02 max 6.59e-01
r=12: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 1.83e-02 v 8.31e-02 w 2.29e-02 all 2.16e-02 | rms u 1.90e-02 v 9.71e-02 w 2.59e-02 all 2.37e-02 | states u 1.96e-02-3.08e-02 v 1.18e-01-1.40e-01 w 2.64e-02-4.48e-02 all 2.51e-02-3.90e-02 | ratio u (mean / orth T15) 2.50
      trunc u 2.39e-03 v 9.31e-03 w 5.11e-03 all 3.89e-03 | orth T15 u 7.30e-03 v 4.22e-02 w 1.05e-02 all 9.53e-03 | DLRA T15 u 3.08e-02 v 1.30e-01 w 3.33e-02 all 3.38e-02 | DLRA band u 1.99e-02-3.08e-02 v 1.02e-01-1.38e-01 | change/unit t DLRA 1.8e-02-4.2e-02 orth 6.1e-04-3.6e-03 | kappa max 556 med 418
      residual dlra t>=10: median 3.99e-01 min 2.17e-01 max 1.34e+00
      residual orth t>=10: median 1.11e-02 min 5.20e-03 max 2.39e-01
r=16: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 2.12e-03 v 1.01e-02 w 2.85e-03 all 2.61e-03 | rms u 1.82e-03 v 1.25e-02 w 2.71e-03 all 2.50e-03 | states u 2.55e-03-3.04e-03 v 1.36e-02-1.82e-02 w 3.42e-03-4.71e-03 all 3.22e-03-4.03e-03 | ratio u (mean / orth T15) 2.38
      trunc u 4.38e-04 v 2.00e-03 w 7.45e-04 all 6.15e-04 | orth T15 u 8.92e-04 v 5.08e-03 w 1.20e-03 all 1.13e-03 | DLRA T15 u 2.88e-03 v 1.43e-02 w 3.75e-03 all 3.51e-03 | DLRA band u 2.55e-03-3.04e-03 v 1.43e-02-1.82e-02 | change/unit t DLRA 3.2e-03-4.0e-03 orth 1.6e-05-2.4e-05 | kappa max 573 med 367
      observed ratio 1.68-8.85 (median 3.36), ratio/kappa max 0.025, normal fraction ||G-PG||/||G|| 1.82e-03-3.83e-02
      residual dlra t>=10: median 6.44e-02 min 3.64e-02 max 1.78e-01
      residual orth t>=10: median 1.10e-02 min 9.68e-03 max 1.83e-02
r=24: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 1.11e-04 v 5.46e-04 w 1.44e-04 all 1.35e-04 | rms u 4.08e-05 v 3.41e-04 w 5.74e-05 all 5.71e-05 | states u 1.09e-04-1.23e-04 v 5.73e-04-6.90e-04 w 1.40e-04-1.72e-04 all 1.33e-04-1.55e-04 | ratio u (mean / orth T15) 6.67
      trunc u 9.30e-06 v 7.86e-05 w 2.10e-05 all 1.69e-05 | orth T15 u 1.66e-05 v 1.27e-04 w 2.97e-05 all 2.57e-05 | DLRA T15 u 1.20e-04 v 6.65e-04 w 1.60e-04 all 1.50e-04 | DLRA band u 1.09e-04-1.20e-04 v 5.73e-04-6.89e-04 | change/unit t DLRA 6.4e-05-8.8e-05 orth 1.4e-05-2.2e-05 | kappa max 486 med 306
      observed ratio 1.94-9.86 (median 3.10), ratio/kappa max 0.039, normal fraction ||G-PG||/||G|| 8.55e-05-2.40e-03
      residual dlra t>=10: median 3.52e-03 min 2.04e-03 max 1.93e-02
      residual orth t>=10: median 4.63e-04 min 4.39e-04 max 7.30e-04
r=32: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 2.34e-06 v 1.23e-05 w 3.73e-06 all 3.20e-06 | rms u 1.33e-05 v 6.89e-05 w 1.35e-05 all 1.47e-05 | states u 2.60e-06-3.96e-06 v 1.41e-05-2.26e-05 w 3.66e-06-7.35e-06 all 3.34e-06-5.90e-06 | ratio u (mean / orth T15) 7.47
      trunc u 1.74e-07 v 1.59e-06 w 4.72e-07 all 3.64e-07 | orth T15 u 3.13e-07 v 2.46e-06 w 6.08e-07 all 5.12e-07 | DLRA T15 u 3.04e-06 v 1.82e-05 w 6.57e-06 all 5.14e-06 | DLRA band u 2.63e-06-3.62e-06 v 1.41e-05-2.06e-05 | change/unit t DLRA 5.3e-06-2.3e-05 orth 1.4e-05-2.2e-05 | kappa max 740 med 390
      residual dlra t>=10: median 1.41e-04 min 7.45e-05 max 5.96e-04
      residual orth t>=10: median 8.34e-05 min 5.91e-05 max 1.01e-04

## Re=1000, N=96, FOM drift start->T15: u 3.77e-04 v 1.64e-03 w 4.09e-04 all 4.15e-04

r=8: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 1.05e-01 v 3.90e-01 w 1.23e-01 all 1.18e-01 | rms u 8.30e-02 v 4.83e-01 w 1.02e-01 all 1.01e-01 | states u 1.05e-01-1.87e-01 v 4.19e-01-8.45e-01 w 1.21e-01-1.95e-01 all 1.18e-01-2.02e-01 | ratio u (mean / orth T15) 1.78
      trunc u 1.64e-02 v 4.66e-02 w 2.60e-02 all 2.14e-02 | orth T15 u 5.89e-02 v 3.29e-01 w 7.27e-02 all 7.11e-02 | DLRA T15 u 1.87e-01 v 7.96e-01 w 1.95e-01 all 2.02e-01 | DLRA band u 1.18e-01-1.87e-01 v 4.01e-01-8.45e-01 | change/unit t DLRA 9.8e-02-1.7e-01 orth 1.1e-02-2.6e-02 | kappa max 1467 med 975
      residual dlra t>=10: median 1.18e+00 min 6.07e-01 max 6.98e+00
      residual orth t>=10: median 1.56e-01 min 7.69e-02 max 1.39e+00
r=12: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 4.56e-02 v 1.61e-01 w 4.82e-02 all 4.86e-02 | rms u 5.24e-02 v 2.23e-01 w 5.59e-02 all 5.74e-02 | states u 3.91e-02-9.75e-02 v 1.87e-01-4.19e-01 w 3.63e-02-9.98e-02 all 4.17e-02-1.02e-01 | ratio u (mean / orth T15) 4.74
      trunc u 3.04e-03 v 1.02e-02 w 6.58e-03 all 4.97e-03 | orth T15 u 9.61e-03 v 6.29e-02 w 1.38e-02 all 1.28e-02 | DLRA T15 u 4.01e-02 v 1.87e-01 w 3.63e-02 all 4.17e-02 | DLRA band u 4.00e-02-9.09e-02 v 1.87e-01-3.61e-01 | change/unit t DLRA 4.1e-02-7.9e-02 orth 1.5e-03-3.2e-03 | kappa max 1261 med 810
      residual dlra t>=10: median 6.11e-01 min 3.46e-01 max 1.89e+00
      residual orth t>=10: median 1.13e-01 min 2.16e-02 max 6.00e-01
r=16: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 2.88e-03 v 1.41e-02 w 3.61e-03 all 3.43e-03 | rms u 3.45e-03 v 2.12e-02 w 5.25e-03 all 4.69e-03 | states u 4.06e-03-4.89e-03 v 2.35e-02-2.83e-02 w 5.45e-03-7.32e-03 all 5.23e-03-6.45e-03 | ratio u (mean / orth T15) 1.95
      trunc u 5.34e-04 v 2.33e-03 w 1.26e-03 all 9.45e-04 | orth T15 u 1.47e-03 v 7.67e-03 w 2.02e-03 all 1.85e-03 | DLRA T15 u 4.77e-03 v 2.64e-02 w 6.40e-03 all 5.98e-03 | DLRA band u 4.15e-03-4.80e-03 v 2.45e-02-2.78e-02 | change/unit t DLRA 4.7e-03-7.0e-03 orth 2.5e-05-1.3e-04 | kappa max 1128 med 669
      residual dlra t>=10: median 1.34e-01 min 6.55e-02 max 7.41e-01
      residual orth t>=10: median 1.70e-02 min 1.13e-02 max 2.61e-02
r=24: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 1.51e-04 v 1.01e-03 w 2.69e-04 all 2.27e-04 | rms u 6.62e-05 v 4.57e-04 w 1.23e-04 all 1.03e-04 | states u 1.50e-04-1.87e-04 v 9.54e-04-1.23e-03 w 2.58e-04-3.38e-04 all 2.21e-04-2.79e-04 | ratio u (mean / orth T15) 4.17
      trunc u 1.79e-05 v 1.37e-04 w 4.90e-05 all 3.69e-05 | orth T15 u 3.62e-05 v 3.01e-04 w 7.12e-05 all 6.01e-05 | DLRA T15 u 1.50e-04 v 1.01e-03 w 2.58e-04 all 2.21e-04 | DLRA band u 1.50e-04-1.87e-04 v 1.01e-03-1.23e-03 | change/unit t DLRA 1.2e-04-2.5e-04 orth 1.2e-05-2.1e-05 | kappa max 839 med 565
      residual dlra t>=10: median 4.32e-03 min 2.28e-03 max 1.28e-02
      residual orth t>=10: median 9.68e-04 min 9.07e-04 max 1.13e-03
r=32: DLRA time mean t=15.00-22.00 (29 states) vs FOM mean: u 4.22e-06 v 2.98e-05 w 7.16e-06 all 6.24e-06 | rms u 1.12e-05 v 6.41e-05 w 1.21e-05 all 1.28e-05 | states u 5.69e-06-8.46e-06 v 3.62e-05-5.47e-05 w 9.51e-06-1.19e-05 all 8.35e-06-1.10e-05 | ratio u (mean / orth T15) 4.67
      trunc u 4.54e-07 v 4.04e-06 w 1.39e-06 all 1.04e-06 | orth T15 u 9.04e-07 v 7.32e-06 w 1.94e-06 all 1.58e-06 | DLRA T15 u 7.72e-06 v 4.99e-05 w 1.09e-05 all 1.02e-05 | DLRA band u 5.25e-06-7.72e-06 v 3.67e-05-4.99e-05 | change/unit t DLRA 7.6e-06-2.3e-05 orth 1.2e-05-2.0e-05 | kappa max 918 med 520
      residual dlra t>=10: median 6.02e-04 min 2.15e-04 max 3.61e-03
      residual orth t>=10: median 1.12e-04 min 6.06e-05 max 2.90e-04

## Filippov checks (window t in [16, 23], N=64, r=16)

default: err u 2.55e-03-3.04e-03, change/unit t 3.2e-03-4.0e-03, switches/step 37.4, kappa max 539, residual median 7.05e-02
exact: err u 2.50e-03-3.32e-03, change/unit t 3.1e-03-4.0e-03, switches/step 38.3, kappa max 539, residual median 6.03e-02
hyst: err u 3.54e-03-5.52e-03, change/unit t 6.8e-03-1.1e-02, switches/step 4.3, kappa max 860, residual median 1.58e-01
freeze: 63 steps, t_end 0.295; kappa_v at steps 1/40/55/60/62: 354, 358, 1.24e+03, 7.76e+03, 4.92e+06; div after correction at steps 1/60/62/63: 2.77e-04, 3.81e-04, 2.62e-01, 5.22e+06
