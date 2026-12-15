DLRA_DIR = ../../PSI-BOIL/Src/DLRA
CXX      = g++
COMMIT  := $(shell git -C $(CURDIR) rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY   := $(shell git -C $(CURDIR) diff --quiet HEAD -- . $(DLRA_DIR) 2>/dev/null || echo -dirty)
CXXFLAGS = -O3 -march=native -I$(DLRA_DIR) \
           -DDLRA_BUILD_COMMIT='"$(COMMIT)$(DIRTY)"'

# BLAS selection.  This matters far more than it looks: on this workstation
# libblas.so.3 resolves to reference netlib BLAS, under which the BLAS-based
# FOM baseline is only 2.1x faster than the scalar one at N=128 — while the
# OpenBLAS installed on the same machine makes it 12.8x (1472 vs 18869 ms/step,
# single thread).  So the *linked BLAS*, not just the thread count, decides
# every speedup number the paper reports.  Always record which one was used;
# the provenance header does this at runtime (it reports OpenBLAS's measured
# thread count, or says the check was unavailable under reference BLAS).
#
#   make                  -> reference BLAS (system default)
#   make BLAS=openblas    -> OpenBLAS; MUST run with OPENBLAS_NUM_THREADS=1
#                            for any timing run, and the header verifies it.
BLAS ?= reference
ifeq ($(BLAS),openblas)
  OPENBLAS_DIR ?= /usr/lib64/openblas-pthreads
  LDFLAGS  = -L$(OPENBLAS_DIR) -l:libopenblas.so.0 -Wl,-rpath,$(OPENBLAS_DIR)
else
  LDFLAGS  = -llapack -lblas
endif

# Current paper: 3D lid-driven cavity (DEIM-path DLRA, phi-Krylov PERK2).
# The concluded projector investigation (Dirac-Frenkel, adaptive-proj,
# cross-validate, bench_cavity_compare) is archived under ../../archives/;
# the tangent-Stokes corrector test lives in ../paper2_corrector/.

TESTS = test_dlra test_interpolatory_projector test_perk2_strict_combined \
        test_nmode_blas test_round_tucker_sum test_poisson_sketch \
        test_phi_quadrature test_convection_slices test_mac_identities test_fom_cache \
        test_convection_fibers test_fast_transforms test_joint_rounding test_poisson_krylov \
        test_adaptive_step test_fine_start

all: benchmark_dlra

# FFTW (default since 2026-12-02): FFT=fftw links FFTW 3 and enables
#   - the fast sine/cosine transforms of the DLRA library (fast_r2r.h), which
#     keep the cost per step O(N r log N) and the memory O(N) -- without FFTW
#     the library falls back to dense N x N eigenvector matrices, O(N^2 r);
#   - the FFTW-based full-order solver, the O(n^3 log n) baseline and the
#     scheme-matched reference (DLRA_REF=fft:<scheme>:<inc|noninc>).
# -l:libfftw3.so.3 also links a runtime-only install (no header, no
# libfftw3.so symlink; fftw_decls.h supplies the declarations).  On a cluster
# load the fftw module and pass FFTW_LIBS=-lfftw3 (plus -L/-I); FFT=none
# builds without FFTW.
FFT ?= fftw
ifeq ($(FFT),fftw)
  FFTW_LIBS ?= -l:libfftw3.so.3
  CXXFLAGS += -DDLRA_WITH_FFTW
  LDFLAGS  += $(FFTW_LIBS)
endif

benchmark_dlra: benchmark_dlra.cpp fom_fft.h fftw_r2r.h $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

# Calibration + regression check for the intermediate-cap decision in
# LowRankPoissonSolver::solve_natural.  Deliberately NOT in TESTS: it is a
# timing sweep, so it needs a quiet machine and takes ~70 s at the defaults.
# Exit status is the number of rows where the rule disagrees with the clock.
poisson_cap_sweep: poisson_cap_sweep.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

# ---------------------------------------------------------------------------
# OpenMP build — ACCURACY RUNS ONLY, NEVER TIMING.
#
# FOMSolver::compute_convection / ::apply_exp and LowRankPoissonSolver::
# solve_full already carry `#pragma omp parallel for collapse(2|3)` over outer
# indices with the inner accumulation serial, so the arithmetic and its order
# are unchanged and results are bitwise identical to the serial build (verified
# by `make check-omp`, which byte-compares the FOM cache files).
#
# This is a SEPARATE binary on purpose.  Adding -fopenmp to the shared build is
# how the paper acquired thread-inflated baselines in the first place; keeping
# the timing binary strictly serial makes that mistake impossible rather than
# merely discouraged.  The binary prints "OpenMP: ENABLED" in its provenance
# header so any wall time taken from it is self-evidently invalid.
benchmark_dlra_omp: benchmark_dlra.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $< $(LDFLAGS)

# Prove the OpenMP build is bitwise identical to the serial one before trusting
# it with multi-day accuracy runs: same grid, both binaries, compare the raw
# cached velocity fields byte for byte.
check-omp: benchmark_dlra benchmark_dlra_omp
	@rm -rf .ompcheck && mkdir -p .ompcheck/serial/data .ompcheck/omp/data
	@echo "=== serial (1 thread) ==="
	@cd .ompcheck/serial && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
	  DLRA_GRIDS=16,32 ../../benchmark_dlra paper_fom 100 > run.log 2>&1
	@echo "=== openmp ($${OMP_THREADS:-8} threads) ==="
	@cd .ompcheck/omp && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$${OMP_THREADS:-8} \
	  DLRA_GRIDS=16,32 ../../benchmark_dlra_omp paper_fom 100 > run.log 2>&1
	@ok=1; for f in .ompcheck/serial/data/fom_cache_*.bin; do \
	  b=$$(basename $$f); \
	  if cmp -s $$f .ompcheck/omp/data/$$b; then echo "  $$b: BITWISE IDENTICAL"; \
	  else echo "  $$b: *** DIFFERS — do not use the OpenMP build ***"; ok=0; fi; done; \
	  [ $$ok = 1 ] && echo "check-omp: PASS" || { echo "check-omp: FAIL"; exit 1; }

# Anisotropy-campaign binary (M-f in docs/dev/PUBLICATION_PLAN.md).  Same
# source and flags as benchmark_dlra, different file name, so that rebuilding
# for an accuracy campaign can never replace the timing binary underneath a
# running timing arm (run_timing_when_quiet.sh hard-codes ./benchmark_dlra).
benchmark_dlra_aniso: benchmark_dlra.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

# cost of a step far beyond the grids of Figure 6 (complexity check)
scaling_probe: scaling_probe.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

# centerline-trajectory exporter (feeds plot_cav_traj.py)
cav_traj: cav_traj.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

# Regression tests: interpolatory V-DEIM projector (Eq. 34 / Algorithm 2) and
# the combined-Krylov ("lucky-Krylov") PERK2 numerical-equivalence check.
tests: $(TESTS)

test_fom_cache: benchmark_dlra.cpp fom_fft.h fftw_r2r.h
test_fine_start: benchmark_dlra.cpp fom_fft.h fftw_r2r.h fine_start.h

$(TESTS): %: %.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

check: tests
	@for t in $(TESTS); do echo "=== $$t ==="; \
	  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./$$t || exit 1; done

clean:
	rm -f benchmark_dlra benchmark_dlra_omp benchmark_dlra_aniso cav_traj poisson_cap_sweep scaling_probe $(TESTS)
	rm -rf .ompcheck

.PHONY: all tests check check-omp clean
