DLRA_DIR = ../../dlra
CXX      = g++
COMMIT  := $(shell git -C $(CURDIR) rev-parse --short HEAD 2>/dev/null || echo release-1.2.0)
DIRTY   := $(shell git -C $(CURDIR) rev-parse --git-dir >/dev/null 2>&1 && \
             { git -C $(CURDIR) diff --quiet HEAD -- . $(DLRA_DIR) || echo -dirty; })
CXXFLAGS = -O3 -march=native -I$(DLRA_DIR) -DDLRA_BUILD_COMMIT='"$(COMMIT)$(DIRTY)"'

# BLAS: the linked BLAS decides the speed of the dense full-order model, so
# timing runs should use OpenBLAS with OPENBLAS_NUM_THREADS=1.
#   make                  -> system BLAS/LAPACK (-lblas -llapack)
#   make BLAS=openblas    -> OpenBLAS; OPENBLAS_DIR is its library directory
BLAS ?= reference
ifeq ($(BLAS),openblas)
  OPENBLAS_DIR ?= /usr/lib64/openblas-pthreads
  LDFLAGS  = -L$(OPENBLAS_DIR) -l:libopenblas.so.0 -Wl,-rpath,$(OPENBLAS_DIR)
else
  LDFLAGS  = -llapack -lblas
endif

# FFT=fftw (the default) links FFTW 3 and enables the fast sine and cosine
# transforms of the library (dlra/fast_r2r.h), which keep the cost of a step
# O(N r log N), and the spectral full-order models (fom_fft.h). FFT=none builds
# without FFTW: the library then uses dense N x N transforms, and the
# spectral FOMs are left out. Where only the runtime library
# is installed, pass FFTW_LIBS=-l:libfftw3.so.3 (dlra/fftw_decls.h stands in
# for the missing header).
FFT ?= fftw
ifeq ($(FFT),fftw)
  FFTW_LIBS ?= -lfftw3
  CXXFLAGS += -DDLRA_WITH_FFTW
  LDFLAGS  += $(FFTW_LIBS)
endif

TESTS = test_adaptive_step test_convection_fibers test_convection_slices test_dlra \
        test_fast_transforms test_fine_start test_fom_cache test_interpolatory_projector \
        test_joint_rounding test_mac_identities test_nmode_blas test_perk2_strict_combined \
        test_phi_quadrature test_poisson_krylov test_poisson_sketch test_round_tucker_sum

all: benchmark_dlra scaling_probe

benchmark_dlra: benchmark_dlra.cpp fom_fft.h fftw_r2r.h fine_start.h $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

# cost of a step on grids far beyond the FOM (complexity check of the paper)
scaling_probe: scaling_probe.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

tests: $(TESTS)

test_fom_cache: benchmark_dlra.cpp fom_fft.h fftw_r2r.h
test_fine_start: benchmark_dlra.cpp fom_fft.h fftw_r2r.h fine_start.h

$(TESTS): %: %.cpp $(wildcard $(DLRA_DIR)/*.h)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

check: tests
	@for t in $(TESTS); do echo "=== $$t ==="; \
	  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./$$t || exit 1; done

clean:
	rm -f benchmark_dlra scaling_probe $(TESTS)

.PHONY: all tests check clean
