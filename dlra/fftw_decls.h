/*============================================================================
 * fftw_decls.h -- the FFTW 3 real-to-real interface used by the DLRA library
 * (fast_r2r.h) and by the spectral FOMs of the experiments (fftw_r2r.h).
 *
 * The runtime library is installed without its header on some machines; the
 * declarations below, unchanged since FFTW 3.0, then stand in for <fftw3.h>.
 * Link with -lfftw3 (or -l:libfftw3.so.3) and compile with -DDLRA_WITH_FFTW.
 *============================================================================*/
#pragma once
#include <cstddef>

#if __has_include(<fftw3.h>)
#include <fftw3.h>
#else
extern "C" {
typedef struct fftw_plan_s* fftw_plan;
typedef int fftw_r2r_kind;
fftw_plan fftw_plan_r2r_1d(int n, double* in, double* out, fftw_r2r_kind kind,
                           unsigned flags);
fftw_plan fftw_plan_r2r_3d(int n0, int n1, int n2, double* in, double* out,
                           fftw_r2r_kind kind0, fftw_r2r_kind kind1,
                           fftw_r2r_kind kind2, unsigned flags);
void fftw_execute_r2r(const fftw_plan p, double* in, double* out);
void fftw_destroy_plan(fftw_plan p);
void* fftw_malloc(size_t n);
void fftw_free(void* p);
}
enum { FFTW_REDFT00 = 3, FFTW_REDFT01 = 4, FFTW_REDFT10 = 5, FFTW_REDFT11 = 6,
       FFTW_RODFT00 = 7, FFTW_RODFT01 = 8, FFTW_RODFT10 = 9, FFTW_RODFT11 = 10 };
#define FFTW_MEASURE (0U)
#define FFTW_DESTROY_INPUT (1U << 0)
#define FFTW_UNALIGNED (1U << 1)
#define FFTW_PRESERVE_INPUT (1U << 4)
#define FFTW_PATIENT (1U << 5)
#define FFTW_ESTIMATE (1U << 6)
#endif
