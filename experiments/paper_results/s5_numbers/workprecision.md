# Table 2 and Figure 9 (plot_s5_workprecision.py)

```latex
\begin{tabular}{r rrrrr rrr rrr}
\toprule
 & \multicolumn{5}{c}{FOM} & \multicolumn{3}{c}{DLRA $r=16$} & \multicolumn{3}{c}{DLRA $r=24$} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}
$N$ & $u(z)$ & $w(x)$ & all & $v$ & cost & all & $v$ & cost & all & $v$ & cost \\
\midrule
64 & 5.22 & 9.39 & 6.89 & 7.94 & 6.83 & 6.86 (0.25) & 8.07 (1.25) & 5.99 & 6.89 (0.0057) & 7.93 (0.034) & 17.6 \\
96 & 2.54 & 4.58 & 3.23 & 3.57 & 39.7 & 3.26 (0.47) & 4.06 (2.12) & 9.77 & 3.23 (0.010) & 3.55 (0.046) & 28.6 \\
128 & 1.43 & 2.71 & 1.76 & 1.82 & 145 & 1.82 (0.63) & 2.71 (2.72) & 14.4 & 1.76 (0.018) & 1.82 (0.088) & 38.7 \\
192 & 0.70 & 1.22 & 0.55 & 0.48 & 784 & 0.91 (0.69) & 2.82 (2.98) & 24.4 & 0.55 (0.046) & 0.50 (0.20) & 65.8 \\
256 & 0.39 & 0.72 & --- & --- & 2625 & 0.82 (1.09)$^\ast$ & 2.81 (4.86)$^\ast$ & 36.8 & 0.066 (0.11)$^\ast$ & 0.31 (0.46)$^\ast$ & 93.3 \\
\bottomrule
\end{tabular}
```

N=64 r16: cost 6.0 s per unit time, FOM 6.8, ratio DLRA/FOM 0.88
N=64 r24: cost 17.6 s per unit time, FOM 6.8, ratio DLRA/FOM 2.58
N=64 orth: cost 40.9 s per unit time, FOM 6.8, ratio DLRA/FOM 5.99
N=96 r16: cost 9.8 s per unit time, FOM 39.7, ratio DLRA/FOM 0.25
N=96 r24: cost 28.6 s per unit time, FOM 39.7, ratio DLRA/FOM 0.72
N=96 orth: cost 175.9 s per unit time, FOM 39.7, ratio DLRA/FOM 4.43
N=128 r16: cost 14.4 s per unit time, FOM 144.7, ratio DLRA/FOM 0.10
N=128 r24: cost 38.7 s per unit time, FOM 144.7, ratio DLRA/FOM 0.27
N=128 orth: cost 667.3 s per unit time, FOM 144.7, ratio DLRA/FOM 4.61
N=192 r16: cost 24.4 s per unit time, FOM 784.1, ratio DLRA/FOM 0.03
N=192 r24: cost 65.8 s per unit time, FOM 784.1, ratio DLRA/FOM 0.08
N=256 r16: cost 36.8 s per unit time, FOM 2625.3, ratio DLRA/FOM 0.01
N=256 r24: cost 93.3 s per unit time, FOM 2625.3, ratio DLRA/FOM 0.04

Figure 9(a) beyond the FOM (group R8, rank 24; FOM: estimate):
N=512: FOM estimate 4.73e+04 s per unit time; rank 24 542 s at |h nu lambda|=0.92, nan s at |h nu lambda|=1.84 (N=1024: dt = 0.15 h), 281 s at dt=0.3h; FOM estimate / rank 24 at 0.92: 87
N=1024: FOM estimate 8.4e+05 s per unit time; rank 24 3216 s at |h nu lambda|=0.92, 1656 s at |h nu lambda|=1.84 (N=1024: dt = 0.15 h), 845 s at dt=0.3h; FOM estimate / rank 24 at 0.92: 261

Growth of the cost per unit time between successive grids (local exponent):
FOM: 64->96: x5.82 (N^4.34), 96->128: x3.64 (N^4.49), 128->192: x5.42 (N^4.17), 192->256: x3.35 (N^4.20)
DLRA r=16: 64->96: x1.63 (N^1.21), 96->128: x1.47 (N^1.34), 128->192: x1.70 (N^1.31), 192->256: x1.51 (N^1.43)
DLRA r=24: 64->96: x1.62 (N^1.19), 96->128: x1.36 (N^1.06), 128->192: x1.70 (N^1.31), 192->256: x1.42 (N^1.21)

Peak resident memory of the 24-step timing runs (time -v, the largest over the
repetitions; it includes reading the dense start field, held in memory by akwp):
N=64: ak_fom_N64 83 MiB, ak_dlra_N64_r16 44 MiB, ak_dlra_N64_r24 63 MiB, ak_base_N64_r24 62 MiB
N=96: ak_fom_N96 255 MiB, ak_dlra_N96_r16 99 MiB, ak_dlra_N96_r24 111 MiB, ak_base_N96_r24 146 MiB
N=128: ak_fom_N128 588 MiB, ak_dlra_N128_r16 204 MiB, ak_dlra_N128_r24 216 MiB, ak_base_N128_r24 299 MiB
N=192: ak_fom_N192 1957 MiB, ak_dlra_N192_r16 631 MiB, ak_dlra_N192_r24 650 MiB
N=256: ak_fom_N256 4622 MiB, ak_dlra_N256_r16 1542 MiB, ak_dlra_N256_r24 1562 MiB
