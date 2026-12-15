# 2026-12-15: memory runs of Figure 6(b) re-measured after the fix of the correction retry
# (StackMap: no N-sized copies of the term factors); built from c376698 + bin/solver.diff,
# make BLAS=openblas FFT=fftw; make check: all tests pass; fields agree with c376698 to 1e-14
# after ten steps with every correction rounding retried (N=64, r=16, DLRA_FUSED_GAP_TOL=1e-3).
Linux <workstation> 6.18.33.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC Thu Jun 18 21:54:43 UTC 2026 x86_64 x86_64 x86_64 GNU/Linux
2026-12-15T11:23:35+01:00
