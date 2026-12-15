/*============================================================================
 * tucker.h — Tucker Tensor for 3D DLRA in PSI-BOIL
 *============================================================================
 *
 * Tucker decomposition: X = C x_1 U1 x_2 U2 x_3 U3
 *
 * where C in R^{r1 x r2 x r3} is the core tensor and
 * U_k in R^{n_k x r_k} has orthonormal columns.
 *
 * The full tensor is: X[i,j,k] = sum_{a,b,c} C[a,b,c] U1[i,a] U2[j,b] U3[k,c]
 *
 * Memory layout:
 *   - Core C: column-major r1 x r2 x r3 (for LAPACK compatibility)
 *   - Factors U_k: column-major n_k x r_k
 *   - Full tensors: row-major n1 x n2 x n3 (matching PSI-BOIL's val[i][j][k])
 *
 * Uses LAPACK for SVD (dgesvd), QR (dgeqrf), and matrix multiply (dgemm).
 *============================================================================*/
#ifndef TUCKER_H
#define TUCKER_H

#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <vector>
#include <string>
#include <map>
#include <algorithm>
#include <iostream>
#include <random>

/* Fine-grained substep timers for hosvd_skip_mode.  Accumulated across calls
 * into a static singleton; reset between runs via reset(); used by the
 * 3r-aug / adaptive projector profiling benchmark mode. */
struct HosvdSkipTimings {
  uint64_t rng        = 0;  /* random Ω generation */
  uint64_t Y          = 0;  /* slab dgemm: Y = X · Ω */
  uint64_t qr_Y       = 0;  /* QR(Y) */
  uint64_t B          = 0;  /* slab dgemm: B = Q^T · X */
  uint64_t svd_B      = 0;  /* SVD(B) */
  uint64_t UB_apply   = 0;  /* U = Q · U_B */
  uint64_t core       = 0;  /* core construction (final mode products) */
  uint64_t small_path = 0;  /* small-matrix fallback path */
  uint64_t n_calls    = 0;
  uint64_t omega_misses = 0;  /* shape mismatch in Ω cache */
  uint64_t omega_hits   = 0;
  void reset() { *this = HosvdSkipTimings{}; }
};
inline HosvdSkipTimings& g_hosvd_skip_timings() {
  static HosvdSkipTimings t;
  return t;
}

/*----------------------------------------------------------------------------
 * LAPACK / BLAS prototypes (Fortran interface)
 *--------------------------------------------------------------------------*/
extern "C" {
  /* BLAS Level 3 */
  void dgemm_(const char *transa, const char *transb,
              const int *m, const int *n, const int *k,
              const double *alpha, const double *a, const int *lda,
              const double *b, const int *ldb,
              const double *beta, double *c, const int *ldc);

  /* SVD */
  void dgesvd_(const char *jobu, const char *jobvt,
               const int *m, const int *n,
               double *a, const int *lda,
               double *s,
               double *u, const int *ldu,
               double *vt, const int *ldvt,
               double *work, const int *lwork, int *info);

  /* QR factorization */
  void dgeqrf_(const int *m, const int *n,
               double *a, const int *lda,
               double *tau,
               double *work, const int *lwork, int *info);

  /* Generate Q from QR */
  void dorgqr_(const int *m, const int *n, const int *k,
               double *a, const int *lda,
               const double *tau,
               double *work, const int *lwork, int *info);

  /* Pivoted QR: dgeqp3 */
  void dgeqp3_(const int *m, const int *n,
               double *a, const int *lda,
               int *jpvt, double *tau,
               double *work, const int *lwork, int *info);

  /* Matrix exponential via Padé: we use dgpadm from Expokit,
     or compute ourselves. For simplicity, we precompute in the
     integrator and store as dense matrices. */

  /* Symmetric eigenvalue decomposition */
  void dsyev_(const char *jobz, const char *uplo,
              const int *n, double *a, const int *lda,
              double *w, double *work, const int *lwork, int *info);
  /* Cholesky and triangular solve (Cholesky QR of the Krylov blocks) */
  void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info);
  void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
              const int *m, const int *n, const double *alpha, const double *a,
              const int *lda, double *b, const int *ldb);

  /* LU factorization */
  void dgetrf_(const int *m, const int *n,
               double *a, const int *lda,
               int *ipiv, int *info);

  /* LU solve */
  void dgetrs_(const char *trans, const int *n, const int *nrhs,
               const double *a, const int *lda, const int *ipiv,
               double *b, const int *ldb, int *info);

  /* Tridiagonal LU factorization */
  void dgttrf_(const int *n, double *dl, double *d, double *du,
               double *du2, int *ipiv, int *info);

  /* Tridiagonal LU solve */
  void dgttrs_(const char *trans, const int *n, const int *nrhs,
               const double *dl, const double *d, const double *du,
               const double *du2, const int *ipiv,
               double *b, const int *ldb, int *info);
}

/*============================================================================
 * Dense matrix wrapper (column-major, LAPACK-compatible)
 *============================================================================*/
class DenseMat {
 public:
  int rows, cols;
  std::vector<double> data; /* column-major: A(i,j) = data[i + j*rows] */

  DenseMat() : rows(0), cols(0) {}
  DenseMat(int m, int n) : rows(m), cols(n), data(m * n, 0.0) {}
  DenseMat(int m, int n, double val) : rows(m), cols(n), data(m * n, val) {}

  /* Move semantics — eliminates copies in Tucker arithmetic hot path */
  DenseMat(DenseMat&& o) noexcept : rows(o.rows), cols(o.cols), data(std::move(o.data)) {
    o.rows = 0; o.cols = 0;
  }
  DenseMat& operator=(DenseMat&& o) noexcept {
    if (this != &o) { rows = o.rows; cols = o.cols; data = std::move(o.data); o.rows = 0; o.cols = 0; }
    return *this;
  }
  DenseMat(const DenseMat&) = default;
  DenseMat& operator=(const DenseMat&) = default;

  double& operator()(int i, int j) { return data[i + j * rows]; }
  const double& operator()(int i, int j) const { return data[i + j * rows]; }
  double* ptr() { return data.data(); }
  const double* ptr() const { return data.data(); }

  void resize(int m, int n) {
    rows = m; cols = n;
    data.assign(m * n, 0.0);
  }

  void set_zero() { std::fill(data.begin(), data.end(), 0.0); }

  void set_identity() {
    set_zero();
    int mn = std::min(rows, cols);
    for (int i = 0; i < mn; i++) (*this)(i, i) = 1.0;
  }

  double frobenius_norm() const {
    double s = 0.0;
    for (auto v : data) s += v * v;
    return std::sqrt(s);
  }

  /* C = alpha * A * B + beta * C */
  static void gemm(const DenseMat& A, const DenseMat& B, DenseMat& C,
                    double alpha = 1.0, double beta = 0.0,
                    bool transA = false, bool transB = false) {
    const char ta = transA ? 'T' : 'N';
    const char tb = transB ? 'T' : 'N';
    int m = transA ? A.cols : A.rows;
    int n = transB ? B.rows : B.cols;
    int k = transA ? A.rows : A.cols;
    C.resize(m, n);
    dgemm_(&ta, &tb, &m, &n, &k, &alpha,
            A.ptr(), &A.rows, B.ptr(), &B.rows,
            &beta, C.ptr(), &C.rows);
  }

  /* Thin SVD: A = U * diag(s) * Vt */
  void svd(DenseMat& U, std::vector<double>& s, DenseMat& Vt) const {
    int m = rows, n = cols;
    int mn = std::min(m, n);
    DenseMat Acopy = *this;
    U.resize(m, mn);
    Vt.resize(mn, n);
    s.resize(mn);
    int lwork = -1;
    double work_query;
    int info;
    dgesvd_("S", "S", &m, &n, Acopy.ptr(), &m,
            s.data(), U.ptr(), &m, Vt.ptr(), &mn,
            &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dgesvd_("S", "S", &m, &n, Acopy.ptr(), &m,
            s.data(), U.ptr(), &m, Vt.ptr(), &mn,
            work.data(), &lwork, &info);
  }

  /* Singular values only (dgesvd 'N','N'), descending. */
  std::vector<double> singular_values() const {
    int m = rows, n = cols;
    int mn = std::min(m, n);
    std::vector<double> s(mn);
    if (mn == 0) return s;
    DenseMat Acopy = *this;
    double dummy;
    int one = 1, lwork = -1, info;
    double work_query;
    dgesvd_("N", "N", &m, &n, Acopy.ptr(), &m, s.data(), &dummy, &one, &dummy, &one,
            &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dgesvd_("N", "N", &m, &n, Acopy.ptr(), &m, s.data(), &dummy, &one, &dummy, &one,
            work.data(), &lwork, &info);
    return s;
  }

  /* SVD computing only the thin left singular vectors and singular values.
   * Skips the Vt computation (and the corresponding LAPACK back-substitution),
   * saving ~30 % on dgesvd for short-wide matrices. */
  void svd_u_only(DenseMat& U, std::vector<double>& s) const {
    int m = rows, n = cols;
    int mn = std::min(m, n);
    DenseMat Acopy = *this;
    U.resize(m, mn);
    s.resize(mn);
    double Vt_dummy;
    int ldvt = 1;
    int lwork = -1;
    double work_query;
    int info;
    dgesvd_("S", "N", &m, &n, Acopy.ptr(), &m,
            s.data(), U.ptr(), &m, &Vt_dummy, &ldvt,
            &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dgesvd_("S", "N", &m, &n, Acopy.ptr(), &m,
            s.data(), U.ptr(), &m, &Vt_dummy, &ldvt,
            work.data(), &lwork, &info);
  }

  /*------------------------------------------------------------------------
   * Randomized SVD (Halko-Martinsson-Tropp 2011):
   *   1. Draw Gaussian Ω of size (n × k), k = target + oversampling
   *   2. Y = A * Ω  (m × k)
   *   3. QR of Y → Q  (m × k orthonormal)
   *   4. B = Q^T * A  (k × n)
   *   5. SVD of B → U_B * Σ * Vt
   *   6. U = Q * U_B
   *
   * Cost: O(m*n*k) vs O(m*n*min(m,n)) for full SVD.
   * Falls back to full SVD when target_rank >= min(m,n)/2.
   *----------------------------------------------------------------------*/
  void randomized_svd(int target_rank, DenseMat& U_out,
                      std::vector<double>& s_out, DenseMat& Vt_out,
                      int oversampling = 5) const {
    int m = rows, n = cols;
    int mn = std::min(m, n);
    int k = std::min(target_rank + oversampling, mn);

    /* Fall back to full SVD for small matrices or large target rank */
    if (k >= mn / 2 || mn <= 32) {
      svd(U_out, s_out, Vt_out);
      return;
    }

    /* 1. Random Gaussian matrix Ω (n × k) */
    static std::mt19937 rng(12345);
    std::normal_distribution<double> dist(0.0, 1.0);
    DenseMat Omega(n, k);
    for (int j = 0; j < k; j++)
      for (int i = 0; i < n; i++)
        Omega(i, j) = dist(rng);

    /* 2. Y = A * Ω  (m × k) */
    DenseMat Y;
    gemm(*this, Omega, Y);

    /* 3. QR of Y → Q (m × k) */
    DenseMat Q, R_dummy;
    Y.qr(Q, R_dummy);

    /* 4. B = Q^T * A  (k × n) */
    DenseMat B;
    gemm(Q, *this, B, 1.0, 0.0, true, false);

    /* 5. Full SVD of B (small: k × n) */
    DenseMat U_B;
    B.svd(U_B, s_out, Vt_out);

    /* 6. U = Q * U_B  (m × k) */
    gemm(Q, U_B, U_out);
  }

  /* Thin QR: A = Q * R, returns Q in-place, R separately */
  void qr(DenseMat& Q, DenseMat& R) const {
    int m = rows, n = cols;
    int mn = std::min(m, n);
    Q = *this;
    std::vector<double> tau(mn);
    int lwork = -1;
    double work_query;
    int info;
    dgeqrf_(&m, &n, Q.ptr(), &m, tau.data(), &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dgeqrf_(&m, &n, Q.ptr(), &m, tau.data(), work.data(), &lwork, &info);

    /* Extract R (upper triangle) */
    R.resize(mn, n);
    R.set_zero();
    for (int j = 0; j < n; j++)
      for (int i = 0; i <= std::min(j, mn - 1); i++)
        R(i, j) = Q(i, j);

    /* Generate Q */
    dorgqr_(&m, &mn, &mn, Q.ptr(), &m, tau.data(),
            work.data(), &lwork, &info);
    Q.cols = mn;
    Q.data.resize(m * mn);
  }

  /* Pivoted QR: A * P = Q * R, returns pivot indices (0-based) */
  void pivoted_qr(DenseMat& Q, DenseMat& R, std::vector<int>& piv) const {
    int m = rows, n = cols;
    int mn = std::min(m, n);
    DenseMat Acopy = *this;
    piv.assign(n, 0); /* jpvt=0 means all columns are free */
    std::vector<double> tau(mn);
    int lwork = -1;
    double work_query;
    int info;
    dgeqp3_(&m, &n, Acopy.ptr(), &m, piv.data(), tau.data(),
            &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dgeqp3_(&m, &n, Acopy.ptr(), &m, piv.data(), tau.data(),
            work.data(), &lwork, &info);

    /* Convert to 0-based */
    for (int j = 0; j < n; j++) piv[j]--;

    /* Extract R */
    R.resize(mn, n);
    R.set_zero();
    for (int j = 0; j < n; j++)
      for (int i = 0; i <= std::min(j, mn - 1); i++)
        R(i, j) = Acopy(i, j);

    /* Generate Q */
    Q = Acopy;
    dorgqr_(&m, &mn, &mn, Q.ptr(), &m, tau.data(),
            work.data(), &lwork, &info);
    Q.cols = mn;
    Q.data.resize(m * mn);
  }

  /* Solve A * X = B (in-place, B overwritten with X) */
  void lu_solve(DenseMat& B) const {
    assert(rows == cols);
    int n = rows;
    int nrhs = B.cols;
    DenseMat LU = *this;
    std::vector<int> ipiv(n);
    int info;
    dgetrf_(&n, &n, LU.ptr(), &n, ipiv.data(), &info);
    char trans = 'N';
    dgetrs_(&trans, &n, &nrhs, LU.ptr(), &n, ipiv.data(),
            B.ptr(), &B.rows, &info);
  }
};

/*============================================================================
 * Tridiagonal LU — precomputed factorization for O(n*r) solves.
 *
 * Exploits the tridiagonal structure of 1D Laplacians D2.
 * Factorize once via dgttrf, then solve repeatedly via dgttrs at O(n*r)
 * instead of O(n^3) dense LU per call.
 *============================================================================*/
class TridiagLU {
 public:
  int n;
  std::vector<double> dl, dd, du, du2;  /* factored diagonals */
  std::vector<int> ipiv;
  bool factored;

  TridiagLU() : n(0), factored(false) {}

  /* Extract diagonals from dense D2 and factorize. O(n). */
  void factorize_bands(const std::vector<double>& lo, const std::vector<double>& di,
                       const std::vector<double>& up) {
    n = (int)di.size();
    dl = lo; dd = di; du = up;
    du2.resize(n > 2 ? n - 2 : 0);
    ipiv.resize(n);
    int info;
    dgttrf_(&n, dl.data(), dd.data(), du.data(), du2.data(), ipiv.data(), &info);
    factored = (info == 0);
  }

  void factorize(const DenseMat& D2) {
    n = D2.rows;
    dl.resize(n - 1);
    dd.resize(n);
    du.resize(n - 1);
    du2.resize(n - 2);
    ipiv.resize(n);

    for (int i = 0; i < n; i++) dd[i] = D2(i, i);
    for (int i = 0; i < n - 1; i++) {
      dl[i] = D2(i + 1, i);
      du[i] = D2(i, i + 1);
    }

    int info;
    dgttrf_(&n, dl.data(), dd.data(), du.data(), du2.data(),
            ipiv.data(), &info);
    factored = (info == 0);
  }

  /* Solve D2 * X = B, overwriting B with X. O(n * nrhs). */
  void solve(DenseMat& B) const {
    assert(factored && B.rows == n);
    int nrhs = B.cols;
    int ldb = n;
    int info;
    char trans = 'N';
    /* dgttrs needs mutable copies of the factor arrays */
    std::vector<double> dl_t(dl), dd_t(dd), du_t(du), du2_t(du2);
    std::vector<int> ipiv_t(ipiv);
    dgttrs_(&trans, &n, &nrhs,
            dl_t.data(), dd_t.data(), du_t.data(), du2_t.data(),
            ipiv_t.data(), B.ptr(), &ldb, &info);
  }
};

class TuckerTensor3D;
/* Defined after the class; TuckerTensor3D::truncate forwards to it. */
inline TuckerTensor3D truncate_small_core_gram(const TuckerTensor3D& T, const int ranks[3],
                                               const DenseMat* evecs0);
inline bool truncate_svd_forced() {
  static const bool forced = [] {
    const char* e = std::getenv("DLRA_TRUNCATE_SVD");
    return e && std::atoi(e) != 0;
  }();
  return forced;
}

/*============================================================================
 * Tucker Tensor: X = C x_1 U[0] x_2 U[1] x_3 U[2]
 *============================================================================*/
class TuckerTensor3D {
 public:
  /* Core tensor C in R^{r1 x r2 x r3}, stored column-major as r1 x (r2*r3) */
  std::vector<double> core;
  int r[3]; /* multilinear rank */

  /* Factor matrices U[k] in R^{n_k x r_k}, column-major */
  DenseMat U[3];
  int n[3]; /* full tensor dimensions */

  /* Truncation SV logging (diagnostic) */
  static bool log_truncation;
  static int  truncation_call_id;

  TuckerTensor3D() {
    r[0] = r[1] = r[2] = 0;
    n[0] = n[1] = n[2] = 0;
  }

  TuckerTensor3D(int n1, int n2, int n3, int r1, int r2, int r3) {
    init(n1, n2, n3, r1, r2, r3);
  }

  /* Move semantics — eliminates copies in PERK2+PISO hot path */
  TuckerTensor3D(TuckerTensor3D&& o) noexcept
      : core(std::move(o.core)) {
    for (int k = 0; k < 3; k++) { r[k] = o.r[k]; n[k] = o.n[k]; U[k] = std::move(o.U[k]); o.r[k] = 0; o.n[k] = 0; }
  }
  TuckerTensor3D& operator=(TuckerTensor3D&& o) noexcept {
    if (this != &o) {
      core = std::move(o.core);
      for (int k = 0; k < 3; k++) { r[k] = o.r[k]; n[k] = o.n[k]; U[k] = std::move(o.U[k]); o.r[k] = 0; o.n[k] = 0; }
    }
    return *this;
  }
  TuckerTensor3D(const TuckerTensor3D&) = default;
  TuckerTensor3D& operator=(const TuckerTensor3D&) = default;

  void init(int n1, int n2, int n3, int r1, int r2, int r3) {
    n[0] = n1; n[1] = n2; n[2] = n3;
    r[0] = r1; r[1] = r2; r[2] = r3;
    core.assign(r1 * r2 * r3, 0.0);
    U[0].resize(n1, r1);
    U[1].resize(n2, r2);
    U[2].resize(n3, r3);
  }

  /* Core access: C(a, b, c) with column-major layout */
  double& C(int a, int b, int c) { return core[a + r[0] * (b + r[1] * c)]; }
  const double& C(int a, int b, int c) const { return core[a + r[0] * (b + r[1] * c)]; }

  /*------------------------------------------------------------------------
   * Reconstruct full tensor: X[i][j][k]
   * Output: flat array of size n1*n2*n3 in ROW-MAJOR order (i fastest in j,k)
   * Actually: i is outermost, k is innermost (C order, matching PSI-BOIL)
   *----------------------------------------------------------------------*/
  void to_full(double* X) const {
    /* X[i,j,k] = sum_{a,b,c} C[a,b,c] U0[i,a] U1[j,b] U2[k,c]
     *
     * Strategy: first contract mode-2 (k):
     *   T2[a,b,k] = sum_c C[a,b,c] U2[k,c]  for all k
     * Then contract mode-1 (j):
     *   T1[a,j,k] = sum_b T2[a,b,k] U1[j,b]  for all j,k
     * Then contract mode-0 (i):
     *   X[i,j,k] = sum_a T1[a,j,k] U0[i,a]   for all i,j,k
     */
    int n0 = n[0], n1 = n[1], n2 = n[2];
    int r0 = r[0], r1 = r[1], r2 = r[2];

    /* Contract mode 2: T2[a*r1, n2] = C_mat[a*r1, r2] * U2^T[r2, n2] */
    /* C_mat is core reshaped as (r0*r1) x r2 */
    /* T2 is (r0*r1) x n2 */
    std::vector<double> T2(r0 * r1 * n2);
    {
      int m = r0 * r1, k = r2, nn = n2;
      double alpha = 1.0, beta = 0.0;
      const char N = 'N', T = 'T';
      dgemm_(&N, &T, &m, &nn, &k, &alpha,
             core.data(), &m, U[2].ptr(), &nn,
             &beta, T2.data(), &m);
    }

    /* Contract mode 1: for each k2 in [0, n2):
     *   T1[:, :, k2] of shape (r0, n1) = T2_slice[r0, r1] * U1^T[r1, n1]
     * where T2_slice for k2 is T2[:, k2] reshaped as (r0, r1)
     */
    std::vector<double> T1(r0 * n1 * n2);
    for (int k2 = 0; k2 < n2; k2++) {
      int m = r0, k = r1, nn = n1;
      double alpha = 1.0, beta = 0.0;
      const char N = 'N', T = 'T';
      dgemm_(&N, &T, &m, &nn, &k, &alpha,
             T2.data() + k2 * r0 * r1, &m, U[1].ptr(), &nn,
             &beta, T1.data() + k2 * r0 * n1, &m);
    }

    /* Contract mode 0: for each (j, k) combo:
     *   X[:, j, k] of length n0 = U0[n0, r0] * T1_vec[r0]
     * or batch: X_mat[n0, n1*n2] = U0[n0, r0] * T1_mat[r0, n1*n2]
     */
    /* T1 is column-major (r0, n1*n2). We want X in row-major (i,j,k).
     * First compute X_col = U0 * T1 in column-major (n0, n1*n2).
     * Then permute to row-major. */
    std::vector<double> X_col(n0 * n1 * n2);
    {
      int m = n0, k = r0, nn = n1 * n2;
      double alpha = 1.0, beta = 0.0;
      const char N = 'N';
      dgemm_(&N, &N, &m, &nn, &k, &alpha,
             U[0].ptr(), &m, T1.data(), &r0,
             &beta, X_col.data(), &m);
    }

    /* X_col is column-major (n0, n1, n2): X_col[i + n0*(j + n1*k)]
     * PSI-BOIL wants row-major: X[i*n1*n2 + j*n2 + k]
     * But actually for PSI-BOIL's val[i][j][k], the memory layout is
     * val[0][0][0..nk-1] contiguous, so it's X[i][j][k] = X[i*nj*nk + j*nk + k].
     * We need to convert. */
    #pragma omp parallel for collapse(3) schedule(static)
    for (int i = 0; i < n0; i++)
      for (int j = 0; j < n1; j++)
        for (int k2 = 0; k2 < n2; k2++)
          X[i * n1 * n2 + j * n2 + k2] = X_col[i + n0 * (j + n1 * k2)];
  }

  /*------------------------------------------------------------------------
   * HOSVD: compute Tucker approximation of full tensor
   *----------------------------------------------------------------------*/
  /* Small random start in Tucker form, without an n^3 array: random
   * orthonormal factors (QR of uniform draws) and an r^3 core of iid entries
   * amp*(U(0,1) - 0.5).  Statistically this is the rank-r HOSVD of an n^3
   * field of the same iid entries (whose mode spectra are flat, so the kept
   * factors are random and the core entries keep the field's distribution),
   * which is what the solvers used to build densely.  Draws from rand(), so
   * srand() / DLRA_INIT_SEED still select the start. */
  static TuckerTensor3D random_start(int n1, int n2, int n3, int r1, int r2, int r3,
                                     double amp) {
    TuckerTensor3D T;
    T.init(n1, n2, n3, r1, r2, r3);
    for (int k = 0; k < 3; k++) {
      DenseMat G(T.n[k], T.r[k]), R;
      for (auto& v : G.data) v = (double)rand() / RAND_MAX - 0.5;
      G.qr(T.U[k], R);
    }
    for (auto& v : T.core) v = amp * ((double)rand() / RAND_MAX - 0.5);
    return T;
  }

  /* The zero tensor at multilinear rank (1,1,1), with orthonormal factors. */
  static TuckerTensor3D zero(int n1, int n2, int n3) {
    TuckerTensor3D T;
    T.init(n1, n2, n3, 1, 1, 1);
    for (int k = 0; k < 3; k++) T.U[k](0, 0) = 1.0;
    std::fill(T.core.begin(), T.core.end(), 0.0);
    return T;
  }

  static TuckerTensor3D hosvd(const double* X, int n1, int n2, int n3,
                               int r1, int r2, int r3) {
    TuckerTensor3D T;
    T.init(n1, n2, n3, r1, r2, r3);

    /* For each mode, unfold and compute leading left singular vectors */
    for (int mode = 0; mode < 3; mode++) {
      int nm = (mode == 0) ? n1 : (mode == 1) ? n2 : n3;
      int other = n1 * n2 * n3 / nm;
      int rk = (mode == 0) ? r1 : (mode == 1) ? r2 : r3;
      rk = std::min(rk, std::min(nm, other));

      /* Build mode-n unfolding: X_(mode) of size nm x other */
      DenseMat X_unf(nm, other);
      #pragma omp parallel for collapse(3) schedule(static)
      for (int i = 0; i < n1; i++)
        for (int j = 0; j < n2; j++)
          for (int k = 0; k < n3; k++) {
            double val = X[i * n2 * n3 + j * n3 + k];
            int row, col;
            if (mode == 0) {
              row = i;
              col = j * n3 + k;
            } else if (mode == 1) {
              row = j;
              col = k * n1 + i;
            } else {
              row = k;
              col = i * n2 + j;
            }
            X_unf(row, col) = val;
          }

      /* SVD of unfolding */
      DenseMat Uu;
      std::vector<double> s;
      DenseMat Vt;
      X_unf.svd(Uu, s, Vt);

      /* Take leading rk columns */
      T.U[mode].resize(nm, rk);
      for (int j = 0; j < rk; j++)
        for (int i = 0; i < nm; i++)
          T.U[mode](i, j) = Uu(i, j);

      if (mode == 0) T.r[0] = rk;
      else if (mode == 1) T.r[1] = rk;
      else T.r[2] = rk;
    }

    /* Core: C = X x_1 U0^T x_2 U1^T x_3 U2^T
     * Contract sequentially */
    r1 = T.r[0]; r2 = T.r[1]; r3 = T.r[2];

    /* Step 1: Y1 = X x_1 U0^T  →  Y1[a, j, k] = sum_i X[i,j,k] U0[i,a]
     * Y1 has shape r1 x n2 x n3 */
    std::vector<double> Y1(r1 * n2 * n3, 0.0);
    #pragma omp parallel for collapse(3) schedule(static)
    for (int a = 0; a < r1; a++)
      for (int j = 0; j < n2; j++)
        for (int k = 0; k < n3; k++) {
          double sum = 0.0;
          for (int i = 0; i < n1; i++)
            sum += T.U[0](i, a) * X[i * n2 * n3 + j * n3 + k];
          Y1[a * n2 * n3 + j * n3 + k] = sum;
        }

    /* Step 2: Y2 = Y1 x_2 U1^T  →  Y2[a, b, k] */
    std::vector<double> Y2(r1 * r2 * n3, 0.0);
    #pragma omp parallel for collapse(3) schedule(static)
    for (int a = 0; a < r1; a++)
      for (int b = 0; b < r2; b++)
        for (int k = 0; k < n3; k++) {
          double sum = 0.0;
          for (int j = 0; j < n2; j++)
            sum += T.U[1](j, b) * Y1[a * n2 * n3 + j * n3 + k];
          Y2[a * r2 * n3 + b * n3 + k] = sum;
        }

    /* Step 3: C = Y2 x_3 U2^T  →  C[a, b, c] */
    T.core.assign(r1 * r2 * r3, 0.0);
    for (int a = 0; a < r1; a++)
      for (int b = 0; b < r2; b++)
        for (int c = 0; c < r3; c++) {
          double sum = 0.0;
          for (int k = 0; k < n3; k++)
            sum += T.U[2](k, c) * Y2[a * r2 * n3 + b * n3 + k];
          T.C(a, b, c) = sum;
        }

    return T;
  }

  /*------------------------------------------------------------------------
   * Randomized HOSVD: uses randomized SVD for large mode unfoldings.
   *
   * For each mode unfolding of size nm × other:
   *   - If both nm > 32 AND other > 32 AND target_rank < nm/2:
   *     use randomized SVD (O(nm * other * target_rank))
   *   - Otherwise: use full SVD (small matrix, not worth randomizing)
   *
   * The core computation uses the same sequential contraction as hosvd.
   *----------------------------------------------------------------------*/
  static TuckerTensor3D hosvd_randomized(const double* X,
                                          int n1, int n2, int n3,
                                          int r1, int r2, int r3) {
    TuckerTensor3D T;
    T.init(n1, n2, n3, r1, r2, r3);

    for (int mode = 0; mode < 3; mode++) {
      int nm = (mode == 0) ? n1 : (mode == 1) ? n2 : n3;
      int other = n1 * n2 * n3 / nm;
      int rk = (mode == 0) ? r1 : (mode == 1) ? r2 : r3;
      rk = std::min(rk, std::min(nm, other));

      /* Build mode-n unfolding */
      DenseMat X_unf(nm, other);
      for (int i = 0; i < n1; i++)
        for (int j = 0; j < n2; j++)
          for (int k = 0; k < n3; k++) {
            double val = X[i * n2 * n3 + j * n3 + k];
            int row, col;
            if (mode == 0) { row = i; col = j * n3 + k; }
            else if (mode == 1) { row = j; col = k * n1 + i; }
            else { row = k; col = i * n2 + j; }
            X_unf(row, col) = val;
          }

      /* Randomized SVD */
      DenseMat Uu;
      std::vector<double> s;
      DenseMat Vt;
      X_unf.randomized_svd(rk, Uu, s, Vt);

      /* Take leading rk columns */
      T.U[mode].resize(nm, rk);
      for (int j = 0; j < rk; j++)
        for (int i = 0; i < nm; i++)
          T.U[mode](i, j) = Uu(i, j);

      if (mode == 0) T.r[0] = rk;
      else if (mode == 1) T.r[1] = rk;
      else T.r[2] = rk;
    }

    /* Core computation: same as hosvd */
    r1 = T.r[0]; r2 = T.r[1]; r3 = T.r[2];

    std::vector<double> Y1(r1 * n2 * n3, 0.0);
    for (int a = 0; a < r1; a++)
      for (int j = 0; j < n2; j++)
        for (int k = 0; k < n3; k++) {
          double sum = 0.0;
          for (int i = 0; i < n1; i++)
            sum += T.U[0](i, a) * X[i * n2 * n3 + j * n3 + k];
          Y1[a * n2 * n3 + j * n3 + k] = sum;
        }

    std::vector<double> Y2(r1 * r2 * n3, 0.0);
    for (int a = 0; a < r1; a++)
      for (int b = 0; b < r2; b++)
        for (int k = 0; k < n3; k++) {
          double sum = 0.0;
          for (int j = 0; j < n2; j++)
            sum += T.U[1](j, b) * Y1[a * n2 * n3 + j * n3 + k];
          Y2[a * r2 * n3 + b * n3 + k] = sum;
        }

    T.core.assign(r1 * r2 * r3, 0.0);
    for (int a = 0; a < r1; a++)
      for (int b = 0; b < r2; b++)
        for (int c = 0; c < r3; c++) {
          double sum = 0.0;
          for (int k = 0; k < n3; k++)
            sum += T.U[2](k, c) * Y2[a * r2 * n3 + b * n3 + k];
          T.C(a, b, c) = sum;
        }

    return T;
  }

  /*------------------------------------------------------------------------
   * Randomized HOSVD with one mode skipped (identity factor).
   *
   * For a tensor where one mode has size rm (small, e.g., DEIM rank),
   * we skip the SVD for that mode and use identity as its factor.
   * Only the two large modes get randomized SVDs.
   *
   * Uses slab-based randomized SVD: computes Y = X_mode · Ω by
   * iterating over rm slabs (the small skip dimension), applying
   * dgemm directly on the row-major tensor data without building
   * the explicit mode-k unfolding matrix. This avoids the
   * cache-thrashing scattered writes of the unfolding construction.
   *
   * Input X is row-major: X[i * n2*n3 + j*n3 + k].
   * skip_mode: which mode to skip (0, 1, or 2).
   *----------------------------------------------------------------------*/
  static TuckerTensor3D hosvd_skip_mode(const double* X,
                                         int n1, int n2, int n3,
                                         int r1, int r2, int r3,
                                         int skip_mode,
                                         bool compute_core = true) {
    using clk = std::chrono::high_resolution_clock;
    HosvdSkipTimings& HT = g_hosvd_skip_timings();
    HT.n_calls += 1;

    TuckerTensor3D T;
    int nn[3] = {n1, n2, n3};
    int rr[3] = {r1, r2, r3};
    /* Strides for row-major tensor */
    int stride[3] = {n2 * n3, n3, 1};

    /* Compute SVD factors for the two non-skipped modes via slab-based
     * randomized SVD.  Slabs iterate over the skip dimension (size rm). */
    int rm = nn[skip_mode];
    int sm_stride = stride[skip_mode];

    for (int mode = 0; mode < 3; mode++) {
      int nm = nn[mode];
      int rk = std::min(rr[mode], nm);

      if (mode == skip_mode) {
        T.U[mode].resize(nm, rk);
        T.U[mode].set_zero();
        for (int i = 0; i < rk; i++)
          T.U[mode](i, i) = 1.0;
        T.r[mode] = rk;
        T.n[mode] = nm;
        continue;
      }

      int other = (n1 * n2 * n3) / nm;
      rk = std::min(rk, std::min(nm, other));

      /* The third mode (neither skip nor current SVD target) */
      int t = 3 - mode - skip_mode;  /* the remaining mode index */
      int nt = nn[t];
      int m_stride = stride[mode];
      int t_stride = stride[t];

      /* Fall back to full SVD for tiny matrices */
      int k = std::min(rk + 5, std::min(nm, other));
      if (k >= nm / 2 || nm <= 32 || other <= 32) {
        auto t_sp0 = clk::now();
        /* Build unfolding explicitly (small tensor, cache doesn't matter) */
        DenseMat X_unf(nm, other);
        for (int i = 0; i < n1; i++)
          for (int j = 0; j < n2; j++)
            for (int kk = 0; kk < n3; kk++) {
              double val = X[i * n2 * n3 + j * n3 + kk];
              int row, col;
              if (mode == 0) { row = i; col = j * n3 + kk; }
              else if (mode == 1) { row = j; col = kk * n1 + i; }
              else { row = kk; col = i * n2 + j; }
              X_unf(row, col) = val;
            }
        DenseMat Uu; std::vector<double> s; DenseMat Vt;
        X_unf.randomized_svd(rk, Uu, s, Vt);
        T.U[mode].resize(nm, rk);
        for (int jj = 0; jj < rk; jj++)
          for (int ii = 0; ii < nm; ii++)
            T.U[mode](ii, jj) = Uu(ii, jj);
        T.r[mode] = rk;
        T.n[mode] = nm;
        HT.small_path += std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t_sp0).count();
        continue;
      }

      /* ─── Slab-based randomized SVD ───
       *
       * The mode-`mode` unfolding X_mode is (nm × other).
       * We decompose it into `rm` slabs (one per skip-mode index).
       *
       * Each slab sv contributes a (nm × nt) sub-matrix A_sv where:
       *   A_sv[i_m, i_t] = X[sv * sm_stride + i_m * m_stride + i_t * t_stride]
       *
       * The slab data pointer is &X[sv * sm_stride].
       * In BLAS terms, it's a strided matrix with:
       *   - "rows" = i_t (size nt, stride t_stride)
       *   - "cols" = i_m (size nm, stride m_stride)
       * In column-major: lda = m_stride (or t_stride), with 'T'/'N' flags.
       */

      auto t_rng0 = clk::now();
      /* Reuse Ω across calls — the randomized-SVD guarantees only require
       * Ω to be Gaussian and independent of X (not freshly resampled per
       * call).  Allocate at MAX (other, k) seen; use only the leading
       * `other` rows.  Avoids thrashing across velocity components with
       * different MAC-grid dims (127 vs 128).
       *
       * Static (not thread_local) — DLRA dispatch is serial; BLAS
       * threading is internal to dgemm/dgesvd. */
      static DenseMat Omega_cache;
      if (Omega_cache.rows < other || Omega_cache.cols != k) {
        HT.omega_misses += 1;
        static std::mt19937 rng_svd(12345);
        std::normal_distribution<double> dist(0.0, 1.0);
        int new_rows = std::max({Omega_cache.rows, other, 1});
        Omega_cache.resize(new_rows, k);
        for (int j = 0; j < k; j++)
          for (int i = 0; i < new_rows; i++)
            Omega_cache(i, j) = dist(rng_svd);
      } else {
        HT.omega_hits += 1;
      }
      /* Pass Omega_cache directly; downstream code uses Omega.rows as
       * the leading dim for the dgemm.  The effective logical rows is
       * `other`, but we read at most `other` from each column — extra
       * rows in the cache are harmless. */
      DenseMat& Omega = Omega_cache;
      auto t_rng1 = clk::now();
      HT.rng += std::chrono::duration_cast<std::chrono::nanoseconds>(t_rng1 - t_rng0).count();

      /* Y = X_mode · Ω  (nm × k)  via slab-by-slab dgemm */
      DenseMat Y(nm, k);
      Y.set_zero();
      double one = 1.0, zero = 0.0;

      /* Determine BLAS access for slab data.
       * Slab sv: A_sv[i_m, i_t] at ptr = X + sv*sm_stride.
       * If t_stride == 1: data is col-major (nt × nm) with lda = m_stride.
       *   A_sv_cm[i_t, i_m], so A_sv = A_sv_cm^T.
       *   Y += A_sv · Ω_sv = A_sv_cm^T · Ω_sv → dgemm('T', ...)
       * If m_stride == 1: data is col-major (nm × nt) with lda = t_stride.
       *   A_sv_cm[i_m, i_t], so A_sv = A_sv_cm.
       *   Y += A_sv · Ω_sv = A_sv_cm · Ω_sv → dgemm('N', ...)  */
      bool t_fast = (t_stride == 1) || (t_stride < m_stride);

      /* Ω_sv: for each slab sv, we need specific rows of Ω.
       * Column ordering of the mode-m unfolding determines which rows.
       *
       * mode-0: col = j*n3+k. Skip_mode=1: sv=j, t=2 (k). Ω_sv rows: sv*n3+0 .. sv*n3+n3-1 (contiguous!)
       * mode-0: col = j*n3+k. Skip_mode=2: sv=k, t=1 (j). Ω_sv rows: 0*n3+sv, 1*n3+sv, ... (strided by n3)
       * mode-1: col = k*n1+i. Skip_mode=0: sv=i, t=2 (k). Ω_sv rows: 0*n1+sv, 1*n1+sv, ... (strided by n1)
       * mode-1: col = k*n1+i. Skip_mode=2: sv=k, t=0 (i). Ω_sv rows: sv*n1+0 .. sv*n1+n1-1 (contiguous!)
       * mode-2: col = i*n2+j. Skip_mode=0: sv=i, t=1 (j). Ω_sv rows: sv*n2+0 .. sv*n2+n2-1 (contiguous!)
       * mode-2: col = i*n2+j. Skip_mode=1: sv=j, t=0 (i). Ω_sv rows: 0*n2+sv, 1*n2+sv, ... (strided by n2)
       *
       * Contiguous when skip_mode varies SLOWER than t in the column index.
       * This happens when skip_mode < t (in the unfolding column layout).
       * In the mode-m unfolding column index, the order depends on mode.
       */

      /* Determine if Ω_sv rows are contiguous or strided */
      bool omega_contiguous;
      int omega_sv_start_fn; /* for contiguous: start row = sv * nt */
      int omega_sv_stride;   /* for strided: rows at {sv + 0*rm, sv + 1*rm, ...} */

      /* The column index of mode-m unfolding encodes (skip, t) as:
       *   mode 0: col = j*n3+k → (mode1, mode2) order
       *   mode 1: col = k*n1+i → (mode2, mode0) order
       *   mode 2: col = i*n2+j → (mode0, mode1) order
       * In general: col = i_fast + n_fast * i_slow, where
       *   fast/slow depends on mode. */
      if ((mode == 0 && skip_mode == 1) || /* col = j*n3+k, skip j → sv=j, t=k: contiguous block sv*n3 */
          (mode == 1 && skip_mode == 2) || /* col = k*n1+i, skip k → sv=k, t=i: contiguous block sv*n1 */
          (mode == 2 && skip_mode == 0)) { /* col = i*n2+j, skip i → sv=i, t=j: contiguous block sv*n2 */
        omega_contiguous = true;
        omega_sv_start_fn = 1; /* start = sv * nt */
      } else {
        omega_contiguous = false;
        omega_sv_stride = rm; /* rows at sv, rm+sv, 2rm+sv, ... */
      }

      std::vector<double> Omega_sv_buf(nt * k);

      for (int sv = 0; sv < rm; sv++) {
        const double* slab_ptr = X + sv * sm_stride;

        /* Extract or point to Ω_sv.
         * Omega may have ALLOCATED rows > `other` (oversized cache);
         * its leading dim is Omega.rows. */
        const double* Omega_sv;
        int ldb_omega;
        if (omega_contiguous) {
          Omega_sv = Omega.ptr() + sv * nt;  /* &Omega(sv*nt, 0) */
          ldb_omega = Omega.rows;  /* actual leading dim of Omega */
        } else {
          /* Extract strided rows into buffer */
          for (int l = 0; l < k; l++)
            for (int it = 0; it < nt; it++)
              Omega_sv_buf[it + nt * l] = Omega(sv + it * rm, l);
          Omega_sv = Omega_sv_buf.data();
          ldb_omega = nt;
        }

        /* Y += A_sv · Ω_sv */
        if (t_fast) {
          /* A_sv is col-major (nt × nm) at slab_ptr with lda = m_stride.
           * A_sv_cm^T = A_sv → dgemm('T', 'N', nm, k, nt, ...) */
          dgemm_("T", "N", &nm, &k, &nt, &one,
                 slab_ptr, &m_stride, Omega_sv, &ldb_omega,
                 &one, Y.ptr(), &nm);
        } else {
          /* A_sv is col-major (nm × nt) at slab_ptr with lda = t_stride.
           * dgemm('N', 'N', nm, k, nt, ...) */
          dgemm_("N", "N", &nm, &k, &nt, &one,
                 slab_ptr, &t_stride, Omega_sv, &ldb_omega,
                 &one, Y.ptr(), &nm);
        }
      }

      auto t_Y_end = clk::now();
      HT.Y += std::chrono::duration_cast<std::chrono::nanoseconds>(t_Y_end - t_rng1).count();

      /* QR(Y) → Q (nm × k) */
      DenseMat Q, R_qr;
      Y.qr(Q, R_qr);
      auto t_qrY_end = clk::now();
      HT.qr_Y += std::chrono::duration_cast<std::chrono::nanoseconds>(t_qrY_end - t_Y_end).count();

      /* B = Q^T · X_mode  (k × other)  via slab-by-slab dgemm */
      DenseMat B(k, other);
      B.set_zero();
      std::vector<double> B_sv_buf(k * nt);

      for (int sv = 0; sv < rm; sv++) {
        const double* slab_ptr = X + sv * sm_stride;

        /* B_sv = Q^T · A_sv  (k × nt) */
        if (t_fast) {
          /* A_sv = col-major (nt × nm)^T at slab_ptr, lda = m_stride */
          dgemm_("T", "T", &k, &nt, &nm, &one,
                 Q.ptr(), &nm, slab_ptr, &m_stride,
                 &zero, B_sv_buf.data(), &k);
        } else {
          /* A_sv = col-major (nm × nt) at slab_ptr, lda = t_stride */
          dgemm_("T", "N", &k, &nt, &nm, &one,
                 Q.ptr(), &nm, slab_ptr, &t_stride,
                 &zero, B_sv_buf.data(), &k);
        }

        /* Scatter B_sv into correct columns of B */
        if (omega_contiguous) {
          /* Columns sv*nt .. (sv+1)*nt-1 */
          for (int it = 0; it < nt; it++)
            for (int p = 0; p < k; p++)
              B(p, sv * nt + it) = B_sv_buf[p + k * it];
        } else {
          /* Columns sv, rm+sv, 2rm+sv, ... */
          for (int it = 0; it < nt; it++)
            for (int p = 0; p < k; p++)
              B(p, sv + it * rm) = B_sv_buf[p + k * it];
        }
      }

      auto t_B_end = clk::now();
      HT.B += std::chrono::duration_cast<std::chrono::nanoseconds>(t_B_end - t_qrY_end).count();

      /* SVD(B) — only U_B is consumed downstream (U = Q · U_B); skip Vt. */
      DenseMat U_B; std::vector<double> s;
      B.svd_u_only(U_B, s);
      auto t_svdB_end = clk::now();
      HT.svd_B += std::chrono::duration_cast<std::chrono::nanoseconds>(t_svdB_end - t_B_end).count();

      /* U = Q · U_B */
      DenseMat U_full;
      DenseMat::gemm(Q, U_B, U_full);

      T.U[mode].resize(nm, rk);
      for (int jj = 0; jj < rk; jj++)
        for (int ii = 0; ii < nm; ii++)
          T.U[mode](ii, jj) = U_full(ii, jj);

      T.r[mode] = rk;
      T.n[mode] = nm;
      auto t_UB_end = clk::now();
      HT.UB_apply += std::chrono::duration_cast<std::chrono::nanoseconds>(t_UB_end - t_svdB_end).count();
    }

    /* Set n[] entries */
    T.n[0] = n1; T.n[1] = n2; T.n[2] = n3;
    r1 = T.r[0]; r2 = T.r[1]; r3 = T.r[2];

    if (!compute_core) {
      /* Factors-only mode: skip the O(n³·r) core construction below.
       * Caller is responsible for constructing the core analytically. */
      T.core.assign(r1 * r2 * r3, 0.0);
      return T;
    }

    auto t_core0 = clk::now();
    /* Core computation via BLAS: X ×₁ U₀ᵀ ×₂ U₁ᵀ ×₃ U₂ᵀ
     * For the skipped mode, U = I (no-op / memcpy).
     *
     * Data layouts: Y1, Y2 are row-major, which in LAPACK col-major
     * convention means the transpose. The dgemm calls exploit this. */
    double one = 1.0, zero = 0.0;
    int n2n3 = n2 * n3;

    /* Step 1: Y1(r1 × n2n3) = U₀ᵀ · X(n1 × n2n3)
     * Row-major (r1 × n2n3) = col-major (n2n3 × r1).
     * X row-major (n1 × n2n3) = col-major (n2n3 × n1). */
    std::vector<double> Y1(r1 * n2n3);
    if (skip_mode == 0) {
      std::copy(X, X + r1 * n2n3, Y1.begin());
    } else {
      dgemm_("N", "N", &n2n3, &r1, &n1, &one,
             X, &n2n3, T.U[0].ptr(), &n1,
             &zero, Y1.data(), &n2n3);
    }

    /* Step 2: Y2_a(r2 × n3) = U₁ᵀ · Y1_a(n2 × n3) for each slab a.
     * Y1_a at &Y1[a*n2n3], row-major (n2 × n3) = col-major (n3 × n2).
     * Y2_a at &Y2[a*r2*n3], row-major (r2 × n3) = col-major (n3 × r2). */
    int r2n3 = r2 * n3;
    std::vector<double> Y2(r1 * r2n3);
    if (skip_mode == 1) {
      for (int a = 0; a < r1; a++)
        for (int b = 0; b < r2; b++)
          for (int kk = 0; kk < n3; kk++)
            Y2[a * r2n3 + b * n3 + kk] = Y1[a * n2n3 + b * n3 + kk];
    } else {
      for (int a = 0; a < r1; a++)
        dgemm_("N", "N", &n3, &r2, &n2, &one,
               &Y1[a * n2n3], &n3, T.U[1].ptr(), &n2,
               &zero, &Y2[a * r2n3], &n3);
    }

    /* Step 3: core(r1 × r2 × r3) = Y2 ×₃ U₂ᵀ
     * For each slab a: core_a(r3 × r2) = U₂ᵀ · Y2_a_cm(n3 × r2).
     * Then copy into Tucker core layout: C(a,b,c) = core[a + r1*(b + r2*c)]. */
    T.core.assign(r1 * r2 * r3, 0.0);
    if (skip_mode == 2) {
      for (int a = 0; a < r1; a++)
        for (int b = 0; b < r2; b++)
          for (int c = 0; c < r3; c++)
            T.C(a, b, c) = Y2[a * r2n3 + b * n3 + c];
    } else {
      std::vector<double> core_buf(r3 * r2);
      for (int a = 0; a < r1; a++) {
        dgemm_("T", "N", &r3, &r2, &n3, &one,
               T.U[2].ptr(), &n3, &Y2[a * r2n3], &n3,
               &zero, core_buf.data(), &r3);
        for (int b = 0; b < r2; b++)
          for (int c = 0; c < r3; c++)
            T.C(a, b, c) = core_buf[c + r3 * b];
      }
    }
    HT.core += std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t_core0).count();

    return T;
  }

  /*------------------------------------------------------------------------
   * Frobenius norm (from core, since factors are orthonormal)
   *----------------------------------------------------------------------*/
  double frobenius_norm() const {
    double s = 0.0;
    for (auto v : core) s += v * v;
    return std::sqrt(s);
  }

  /*------------------------------------------------------------------------
   * Discrete integral / sum of all entries  <1, Y> = sum_{ijk} Y[i,j,k].
   *
   * Factor-level identity (factors need NOT be orthonormal):
   *   <1,Y> = sum_{abc} C(a,b,c) * s0[a] * s1[b] * s2[c],
   *   s_k[a] = sum_i U[k](i,a)   (per-mode column sums).
   * Cost O(sum_k n_k r_k + r0 r1 r2); never reconstructs n^3.  Grid-agnostic:
   * multiply by the cell volume dV at the call site for a physical integral.
   * Same algorithm as the inlined mean idiom in PressureCorrectionSIMPLE.
   *----------------------------------------------------------------------*/
  double integral() const {
    std::vector<double> s0(r[0], 0.0), s1(r[1], 0.0), s2(r[2], 0.0);
    for (int a = 0; a < r[0]; a++) { double s = 0.0; for (int i = 0; i < n[0]; i++) s += U[0](i, a); s0[a] = s; }
    for (int b = 0; b < r[1]; b++) { double s = 0.0; for (int j = 0; j < n[1]; j++) s += U[1](j, b); s1[b] = s; }
    for (int c = 0; c < r[2]; c++) { double s = 0.0; for (int k = 0; k < n[2]; k++) s += U[2](k, c); s2[c] = s; }
    double total = 0.0;
    for (int c = 0; c < r[2]; c++)
      for (int b = 0; b < r[1]; b++)
        for (int a = 0; a < r[0]; a++)
          total += C(a, b, c) * s0[a] * s1[b] * s2[c];
    return total;
  }

  /*------------------------------------------------------------------------
   * Frobenius inner product  <A,B> = sum_{ijk} A[ijk] B[ijk]  of two Tucker
   * tensors on the same grid.  Factors need NOT be orthonormal, and A, B may
   * have different ranks.
   *
   * Factor-level via per-mode Gram matrices  M_k = U_k(A)^T U_k(B)  (rA_k x rB_k):
   *   <A,B> = sum  C^A(a,b,c) M0(a,a') M1(b,b') M2(c,c') C^B(a',b',c').
   * Implemented by contracting a COPY of B's core with M0,M1,M2 (mapping it into
   * A's index space via nmode_product_inplace), then a plain core dot product.
   * Cost O(sum_k n_k rA_k rB_k + core work); never reconstructs n^3.
   * Sanity: inner_product(*this) == frobenius_norm()^2.
   *----------------------------------------------------------------------*/
  double inner_product(const TuckerTensor3D& B) const {
    assert(n[0] == B.n[0] && n[1] == B.n[1] && n[2] == B.n[2]);
    TuckerTensor3D Bc = B;                       /* copy: its core gets remapped */
    for (int k = 0; k < 3; k++) {
      DenseMat Mk;                               /* rA_k x rB_k = U_k(A)^T U_k(B) */
      DenseMat::gemm(U[k], B.U[k], Mk, 1.0, 0.0, /*transA=*/true, /*transB=*/false);
      Bc.nmode_product_inplace(Mk, k);           /* Bc.core -> A's index space */
    }
    double s = 0.0;
    for (size_t i = 0; i < core.size(); i++) s += core[i] * Bc.core[i];
    return s;
  }

  /*------------------------------------------------------------------------
   * For each mode k, compute σ_r/σ_1 of the mode-k unfolding of the core.
   *
   * Geometric meaning: this ratio measures how close Y is to the rank-
   * deficiency boundary ∂M_r in mode k.  Close to 1 → all r modes are
   * equally important (rank-tight); close to 0 → spectrum has decayed
   * (rank-generous, manifold is locally smooth in that mode).
   *
   * Cost: 3 × O(r⁴) — negligible (r ≤ 32 in practice).  Reuses the same
   * unfolding pattern as `truncate()`.  Uses svd_u_only (skip Vt).
   *
   * `out` is a 3-element array; out[k] = σ_r,k / σ_1,k for mode k.
   * Returns 0 for a degenerate mode (rank 0 or 1, or σ_1 = 0).
   *----------------------------------------------------------------------*/
  void singular_ratio_per_mode(double out[3]) const {
    for (int mode = 0; mode < 3; mode++) {
      out[mode] = 0.0;
      int rm = r[mode];
      if (rm < 2) continue;

      int other = 1;
      for (int k = 0; k < 3; k++)
        if (k != mode) other *= r[k];
      if (other < 1) continue;

      /* Build unfolding of core (same pattern as truncate). */
      DenseMat C_unf(rm, other);
      for (int a = 0; a < r[0]; a++)
        for (int b = 0; b < r[1]; b++)
          for (int c = 0; c < r[2]; c++) {
            int row, col;
            if (mode == 0)      { row = a; col = b + r[1] * c; }
            else if (mode == 1) { row = b; col = c + r[2] * a; }
            else                { row = c; col = a + r[0] * b; }
            C_unf(row, col) = C(a, b, c);
          }

      DenseMat Uc;
      std::vector<double> s;
      C_unf.svd_u_only(Uc, s);
      if (s.empty() || s[0] <= 0.0) continue;
      double s_min = s.back();
      out[mode] = s_min / s[0];
    }
  }

  /*------------------------------------------------------------------------
   * Tucker addition: result = this + other
   * Concatenates factors and builds block-diagonal core.
   * Result has summed ranks (r1_a + r1_b, ...).
   *----------------------------------------------------------------------*/
  TuckerTensor3D add(const TuckerTensor3D& B) const {
    const TuckerTensor3D& A = *this;
    assert(A.n[0] == B.n[0] && A.n[1] == B.n[1] && A.n[2] == B.n[2]);

    int rA[3] = {A.r[0], A.r[1], A.r[2]};
    int rB[3] = {B.r[0], B.r[1], B.r[2]};
    int rS[3] = {rA[0]+rB[0], rA[1]+rB[1], rA[2]+rB[2]};

    TuckerTensor3D S;
    S.init(A.n[0], A.n[1], A.n[2], rS[0], rS[1], rS[2]);

    /* Concatenate factors */
    for (int mode = 0; mode < 3; mode++) {
      for (int j = 0; j < rA[mode]; j++)
        for (int i = 0; i < A.n[mode]; i++)
          S.U[mode](i, j) = A.U[mode](i, j);
      for (int j = 0; j < rB[mode]; j++)
        for (int i = 0; i < B.n[mode]; i++)
          S.U[mode](i, rA[mode] + j) = B.U[mode](i, j);
    }

    /* Block-diagonal core */
    std::fill(S.core.begin(), S.core.end(), 0.0);
    for (int a = 0; a < rA[0]; a++)
      for (int b = 0; b < rA[1]; b++)
        for (int c = 0; c < rA[2]; c++)
          S.C(a, b, c) = A.C(a, b, c);
    for (int a = 0; a < rB[0]; a++)
      for (int b = 0; b < rB[1]; b++)
        for (int c = 0; c < rB[2]; c++)
          S.C(rA[0]+a, rA[1]+b, rA[2]+c) = B.C(a, b, c);

    /* Re-orthogonalize factors via QR, absorb R into core */
    S.reorthogonalize();

    return S;
  }

  /*------------------------------------------------------------------------
   * Tucker subtraction: result = this − B
   * Concatenates factors and builds a block-diagonal core with B's block
   * negated in place — avoids the extra full tensor copy that
   * `A.add(B.scaled(-1.0))` incurs.
   *----------------------------------------------------------------------*/
  TuckerTensor3D subtract(const TuckerTensor3D& B) const {
    const TuckerTensor3D& A = *this;
    assert(A.n[0] == B.n[0] && A.n[1] == B.n[1] && A.n[2] == B.n[2]);

    int rA[3] = {A.r[0], A.r[1], A.r[2]};
    int rB[3] = {B.r[0], B.r[1], B.r[2]};
    int rS[3] = {rA[0]+rB[0], rA[1]+rB[1], rA[2]+rB[2]};

    TuckerTensor3D S;
    S.init(A.n[0], A.n[1], A.n[2], rS[0], rS[1], rS[2]);

    for (int mode = 0; mode < 3; mode++) {
      for (int j = 0; j < rA[mode]; j++)
        for (int i = 0; i < A.n[mode]; i++)
          S.U[mode](i, j) = A.U[mode](i, j);
      for (int j = 0; j < rB[mode]; j++)
        for (int i = 0; i < B.n[mode]; i++)
          S.U[mode](i, rA[mode] + j) = B.U[mode](i, j);
    }

    std::fill(S.core.begin(), S.core.end(), 0.0);
    for (int a = 0; a < rA[0]; a++)
      for (int b = 0; b < rA[1]; b++)
        for (int c = 0; c < rA[2]; c++)
          S.C(a, b, c) = A.C(a, b, c);
    for (int a = 0; a < rB[0]; a++)
      for (int b = 0; b < rB[1]; b++)
        for (int c = 0; c < rB[2]; c++)
          S.C(rA[0]+a, rA[1]+b, rA[2]+c) = -B.C(a, b, c);

    S.reorthogonalize();
    return S;
  }

  /*------------------------------------------------------------------------
   * Scale: multiply core by scalar
   *----------------------------------------------------------------------*/
  void scale(double alpha) {
    for (auto& v : core) v *= alpha;
  }

  TuckerTensor3D scaled(double alpha) const {
    TuckerTensor3D T = *this;
    T.scale(alpha);
    return T;
  }

  /*------------------------------------------------------------------------
   * Re-orthogonalize factors via QR decomposition.
   * Absorbs the R matrices into the core tensor.
   *----------------------------------------------------------------------*/
  void reorthogonalize() {
    for (int mode = 0; mode < 3; mode++) {
      DenseMat Q, R;
      U[mode].qr(Q, R);

      int r_new = Q.cols;
      /* Contract R into core along this mode */
      /* New core = C x_mode R (n-mode product with R) */
      nmode_product_inplace(R, mode);

      U[mode] = Q;
      r[mode] = r_new;
    }
  }

  /*------------------------------------------------------------------------
   * n-mode product: replace core with C x_mode M
   * M has size (p x r[mode]), result core has r[mode] -> p
   *
   * The core is column-major, core[a + r0*(b + r1*c)], so each mode is a
   * contiguous stride pattern that dgemm can address without any copy:
   *   mode 0: core is col-major r0 x (r1*r2)          -> Y = M * C
   *   mode 1: r2 blocks of col-major r0 x r1          -> batched Y = C_c * M^T
   *   mode 2: core is col-major (r0*r1) x r2          -> Y = C * M^T
   * Same layout trick as FOMSolverOptimized::apply_mode_multiply, transposed
   * because that routine operates on row-major full tensors.
   *----------------------------------------------------------------------*/
  void nmode_product_inplace(const DenseMat& M, int mode) {
    int r0 = r[0], r1 = r[1], r2 = r[2];
    int p = M.rows;
    int rm = r[mode];
    assert(M.cols == rm);

    const double alpha = 1.0, beta = 0.0;
    const char N = 'N', T = 'T';
    std::vector<double> new_core;

    if (mode == 0) {
      /* C_new[a', b, c] = sum_a M[a', a] * C[a, b, c] */
      new_core.assign((size_t)p * r1 * r2, 0.0);
      int nn = r1 * r2;
      if (nn > 0 && p > 0 && rm > 0)
        dgemm_(&N, &N, &p, &nn, &rm, &alpha,
               M.ptr(), &M.rows, core.data(), &r0,
               &beta, new_core.data(), &p);
      r[0] = p;
    } else if (mode == 1) {
      /* C_new[a, b', c] = sum_b M[b', b] * C[a, b, c].
       * Mode 1 is interior, so one dgemm per mode-2 slice. */
      new_core.assign((size_t)r0 * p * r2, 0.0);
      if (r0 > 0 && p > 0 && rm > 0)
        for (int c = 0; c < r2; c++)
          dgemm_(&N, &T, &r0, &p, &rm, &alpha,
                 core.data() + (size_t)c * r0 * r1, &r0, M.ptr(), &M.rows,
                 &beta, new_core.data() + (size_t)c * r0 * p, &r0);
      r[1] = p;
    } else {
      /* C_new[a, b, c'] = sum_c M[c', c] * C[a, b, c] */
      new_core.assign((size_t)r0 * r1 * p, 0.0);
      int mm = r0 * r1;
      if (mm > 0 && p > 0 && rm > 0)
        dgemm_(&N, &T, &mm, &p, &rm, &alpha,
               core.data(), &mm, M.ptr(), &M.rows,
               &beta, new_core.data(), &mm);
      r[2] = p;
    }

    core.swap(new_core);
  }

  /*------------------------------------------------------------------------
   * Tucker truncation: reduce ranks via sequential SVD on the core
   *----------------------------------------------------------------------*/
  TuckerTensor3D truncate(int r1_new, int r2_new, int r3_new) const {
    int rnew[3] = {
      std::min(r1_new, r[0]),
      std::min(r2_new, r[1]),
      std::min(r3_new, r[2])
    };
    /* Default: the same sequentially truncated HOSVD with the mode SVDs done
     * through a QR of the tall transposed unfolding (truncate_small_core_gram,
     * core_mode_left_svecs), several times cheaper than dgesvd with both
     * singular-vector sets on the (2r)^3..(4r)^3 cores of add-then-truncate
     * (2026-09-24: 327 of 863 ms/step at N=64, r=16), and as accurate.
     * DLRA_TRUNCATE_SVD=1, or the truncation log, selects the SVD path. */
    if (!log_truncation && !truncate_svd_forced())
      return truncate_small_core_gram(*this, rnew, nullptr);
    TuckerTensor3D T = *this;

    for (int mode = 0; mode < 3; mode++) {
      if (rnew[mode] >= T.r[mode]) continue;

      /* Unfold core along mode, SVD, keep top rnew[mode] */
      int rm = T.r[mode];
      int other = 1;
      for (int k = 0; k < 3; k++)
        if (k != mode) other *= T.r[k];

      /* Build unfolding of core */
      DenseMat C_unf(rm, other);
      for (int a = 0; a < T.r[0]; a++)
        for (int b = 0; b < T.r[1]; b++)
          for (int c = 0; c < T.r[2]; c++) {
            int row, col;
            if (mode == 0) {
              row = a;
              col = b + T.r[1] * c;
            } else if (mode == 1) {
              row = b;
              col = c + T.r[2] * a;
            } else {
              row = c;
              col = a + T.r[0] * b;
            }
            C_unf(row, col) = T.C(a, b, c);
          }

      DenseMat Uc;
      std::vector<double> s;
      DenseMat Vt;
      C_unf.svd(Uc, s, Vt);

      if (log_truncation) {
        printf("  TRUNC [#%d] mode-%d: kept %d/%d  σ =",
               truncation_call_id, mode, rnew[mode], (int)s.size());
        for (size_t i = 0; i < s.size(); i++) {
          printf(" %.3e", s[i]);
          if ((int)i == rnew[mode] - 1 && rnew[mode] < (int)s.size())
            printf(" |");
        }
        printf("\n");
        if (mode == 2) truncation_call_id++;
      }

      /* Rotation matrix: keep top rnew[mode] columns */
      DenseMat R(rm, rnew[mode]);
      for (int j = 0; j < rnew[mode]; j++)
        for (int i = 0; i < rm; i++)
          R(i, j) = Uc(i, j);

      /* New core: truncated_unfolding = diag(s[:rn]) * Vt[:rn, :]
       * Then fold back */
      int rn = rnew[mode];
      DenseMat C_trunc(rn, other);
      for (int j = 0; j < other; j++)
        for (int i = 0; i < rn; i++)
          C_trunc(i, j) = s[i] * Vt(i, j);

      /* Fold back into core tensor */
      int r_temp[3] = {T.r[0], T.r[1], T.r[2]};
      r_temp[mode] = rn;
      std::vector<double> new_core(r_temp[0] * r_temp[1] * r_temp[2], 0.0);

      for (int ii = 0; ii < r_temp[0]; ii++)
        for (int jj = 0; jj < r_temp[1]; jj++)
          for (int kk = 0; kk < r_temp[2]; kk++) {
            int row, col;
            if (mode == 0) {
              row = ii;
              col = jj + r_temp[1] * kk;
            } else if (mode == 1) {
              row = jj;
              col = kk + r_temp[2] * ii;
            } else {
              row = kk;
              col = ii + r_temp[0] * jj;
            }
            new_core[ii + r_temp[0] * (jj + r_temp[1] * kk)] = C_trunc(row, col);
          }

      T.core = new_core;
      T.r[0] = r_temp[0]; T.r[1] = r_temp[1]; T.r[2] = r_temp[2];

      /* Absorb rotation into factor: U_new = U_old * R */
      DenseMat U_new;
      DenseMat::gemm(T.U[mode], R, U_new);
      T.U[mode] = U_new;
    }

    return T;
  }

  /*------------------------------------------------------------------------
   * Rank-adaptive Tucker truncation: keep σ_i while σ_i/σ_1 > tol
   *
   * Same sequential SVD as truncate(), but the rank per mode is determined
   * from the singular value decay rather than prescribed.
   *   r_min : minimum rank per mode (prevents collapse, default 1)
   *   r_max : maximum rank per mode (0 = no cap beyond current rank)
   *----------------------------------------------------------------------*/
  TuckerTensor3D truncate_adaptive(double tol, int r_min = 1, int r_max = 0) const {
    TuckerTensor3D T = *this;

    for (int mode = 0; mode < 3; mode++) {
      int rm = T.r[mode];
      if (rm <= r_min) continue;

      int other = 1;
      for (int k = 0; k < 3; k++)
        if (k != mode) other *= T.r[k];

      /* Build unfolding of core */
      DenseMat C_unf(rm, other);
      for (int a = 0; a < T.r[0]; a++)
        for (int b = 0; b < T.r[1]; b++)
          for (int c = 0; c < T.r[2]; c++) {
            int row, col;
            if (mode == 0) {
              row = a;
              col = b + T.r[1] * c;
            } else if (mode == 1) {
              row = b;
              col = c + T.r[2] * a;
            } else {
              row = c;
              col = a + T.r[0] * b;
            }
            C_unf(row, col) = T.C(a, b, c);
          }

      DenseMat Uc;
      std::vector<double> s;
      DenseMat Vt;
      C_unf.svd(Uc, s, Vt);

      /* Determine adaptive rank: keep σ_i where σ_i/σ_1 > tol */
      int rn = 1;
      if (s[0] > 0) {
        for (int i = 1; i < (int)s.size(); i++) {
          if (s[i] / s[0] > tol) rn = i + 1;
          else break;
        }
      }
      rn = std::max(rn, r_min);
      int cap = (r_max > 0) ? std::min(r_max, rm) : rm;
      rn = std::min(rn, cap);

      if (rn >= rm) continue;

      /* Rotation matrix: keep top rn columns */
      DenseMat R(rm, rn);
      for (int j = 0; j < rn; j++)
        for (int i = 0; i < rm; i++)
          R(i, j) = Uc(i, j);

      /* Truncated core */
      DenseMat C_trunc(rn, other);
      for (int j = 0; j < other; j++)
        for (int i = 0; i < rn; i++)
          C_trunc(i, j) = s[i] * Vt(i, j);

      /* Fold back */
      int r_temp[3] = {T.r[0], T.r[1], T.r[2]};
      r_temp[mode] = rn;
      std::vector<double> new_core(r_temp[0] * r_temp[1] * r_temp[2], 0.0);

      for (int ii = 0; ii < r_temp[0]; ii++)
        for (int jj = 0; jj < r_temp[1]; jj++)
          for (int kk = 0; kk < r_temp[2]; kk++) {
            int row, col;
            if (mode == 0) {
              row = ii;
              col = jj + r_temp[1] * kk;
            } else if (mode == 1) {
              row = jj;
              col = kk + r_temp[2] * ii;
            } else {
              row = kk;
              col = ii + r_temp[0] * jj;
            }
            new_core[ii + r_temp[0] * (jj + r_temp[1] * kk)] = C_trunc(row, col);
          }

      T.core = new_core;
      T.r[0] = r_temp[0]; T.r[1] = r_temp[1]; T.r[2] = r_temp[2];

      DenseMat U_new;
      DenseMat::gemm(T.U[mode], R, U_new);
      T.U[mode] = U_new;
    }

    return T;
  }

  /* truncate_adaptive_combined: archived — see end of file under
     #ifdef DLRA_ARCHIVE_COMBINED */

  /*------------------------------------------------------------------------
   * Adaptive truncation with ENERGY criterion (Frobenius-norm based).
   * Per mode: keep smallest k such that Σ_{i>k} σ_i² / Σ_i σ_i² < tol².
   * This keeps modes capturing at least (1-tol²) of the mode energy.
   *----------------------------------------------------------------------*/
  TuckerTensor3D truncate_adaptive_energy(double tol, int r_min = 1, int r_max = 0) const {
    TuckerTensor3D T = *this;
    double tol2 = tol * tol;

    for (int mode = 0; mode < 3; mode++) {
      int rm = T.r[mode];
      if (rm <= r_min) continue;

      int other = 1;
      for (int k = 0; k < 3; k++)
        if (k != mode) other *= T.r[k];

      /* Build unfolding of core */
      DenseMat C_unf(rm, other);
      for (int a = 0; a < T.r[0]; a++)
        for (int b = 0; b < T.r[1]; b++)
          for (int c = 0; c < T.r[2]; c++) {
            int row, col;
            if (mode == 0) {
              row = a;
              col = b + T.r[1] * c;
            } else if (mode == 1) {
              row = b;
              col = c + T.r[2] * a;
            } else {
              row = c;
              col = a + T.r[0] * b;
            }
            C_unf(row, col) = T.C(a, b, c);
          }

      DenseMat Uc;
      std::vector<double> s;
      DenseMat Vt;
      C_unf.svd(Uc, s, Vt);

      /* Compute total energy and find truncation rank */
      double total_energy = 0;
      for (int i = 0; i < (int)s.size(); i++) total_energy += s[i] * s[i];

      int rn = rm; /* default: keep all */
      if (total_energy > 0) {
        double tail_energy = 0;
        for (int i = (int)s.size() - 1; i >= 1; i--) {
          tail_energy += s[i] * s[i];
          if (tail_energy / total_energy < tol2)
            rn = i;
          else
            break;
        }
      }
      rn = std::max(rn, r_min);
      int cap = (r_max > 0) ? std::min(r_max, rm) : rm;
      rn = std::min(rn, cap);

      if (rn >= rm) continue;

      /* Rotation matrix: keep top rn columns */
      DenseMat R(rm, rn);
      for (int j = 0; j < rn; j++)
        for (int i = 0; i < rm; i++)
          R(i, j) = Uc(i, j);

      /* Truncated core */
      DenseMat C_trunc(rn, other);
      for (int j = 0; j < other; j++)
        for (int i = 0; i < rn; i++)
          C_trunc(i, j) = s[i] * Vt(i, j);

      /* Fold back */
      int r_temp[3] = {T.r[0], T.r[1], T.r[2]};
      r_temp[mode] = rn;
      std::vector<double> new_core(r_temp[0] * r_temp[1] * r_temp[2], 0.0);

      for (int ii = 0; ii < r_temp[0]; ii++)
        for (int jj = 0; jj < r_temp[1]; jj++)
          for (int kk = 0; kk < r_temp[2]; kk++) {
            int row, col;
            if (mode == 0) {
              row = ii;
              col = jj + r_temp[1] * kk;
            } else if (mode == 1) {
              row = jj;
              col = kk + r_temp[2] * ii;
            } else {
              row = kk;
              col = ii + r_temp[0] * jj;
            }
            new_core[ii + r_temp[0] * (jj + r_temp[1] * kk)] = C_trunc(row, col);
          }

      T.core = new_core;
      T.r[0] = r_temp[0]; T.r[1] = r_temp[1]; T.r[2] = r_temp[2];

      DenseMat U_new;
      DenseMat::gemm(T.U[mode], R, U_new);
      T.U[mode] = U_new;
    }

    return T;
  }

  /*------------------------------------------------------------------------
   * Print core SVD singular values for diagnostics.
   * Returns the mode-0 unfolding SVs (for external use).
   *----------------------------------------------------------------------*/
  std::vector<double> core_svs(int mode) const {
    int rm = r[mode];
    int other = 1;
    for (int k = 0; k < 3; k++)
      if (k != mode) other *= r[k];

    DenseMat C_unf(rm, other);
    for (int a = 0; a < r[0]; a++)
      for (int b = 0; b < r[1]; b++)
        for (int c = 0; c < r[2]; c++) {
          int row, col;
          if (mode == 0) { row = a; col = b + r[1] * c; }
          else if (mode == 1) { row = b; col = c + r[2] * a; }
          else { row = c; col = a + r[0] * b; }
          C_unf(row, col) = C(a, b, c);
        }

    return C_unf.singular_values();
  }

  /*------------------------------------------------------------------------
   * Extract a 2D slice at a given index along a mode.
   *
   * Mode 0: T[idx, :, :] → (n1 x n2) array, row-major
   * Mode 1: T[:, idx, :] → (n0 x n2) array, row-major
   * Mode 2: T[:, :, idx] → (n0 x n1) array, row-major
   *
   * Algorithm:
   *   1. Extract row `idx` of U[mode] → vector u ∈ R^{r_mode}
   *   2. Contract with core: M[b,c] = Σ_a C[...] u[a]
   *   3. Expand with remaining two factors
   *
   * Cost: O(r³ + n_j·n_k·r), vastly cheaper than to_full O(n³).
   *----------------------------------------------------------------------*/
  void extract_slice(int mode, int idx, double* slice) const {
    int r0 = r[0], r1 = r[1], r2 = r[2];

    if (mode == 0) {
      /* T[idx, j, k] = Σ_{a,b,c} C[a,b,c] U0[idx,a] U1[j,b] U2[k,c]
       * Step 1: M[b,c] = Σ_a C[a,b,c] · U0[idx,a]   — r1×r2 (core contraction)
       * Step 2: temp[j,c] = Σ_b U1[j,b] · M[b,c]     — n1×r2 (dgemm)
       * Step 3: slice[j*n2+k] = Σ_c temp[j,c]·U2[k,c] — n1×n2 (dgemm) */
      std::vector<double> M(r1 * r2, 0.0);
      for (int c = 0; c < r2; c++)
        for (int b = 0; b < r1; b++)
          for (int a = 0; a < r0; a++)
            M[b + r1 * c] += C(a, b, c) * U[0](idx, a);

      /* temp = U[1] × M  via dgemm: (n1 × r1) · (r1 × r2) → (n1 × r2) */
      int n1 = n[1], n2 = n[2];
      std::vector<double> temp(n1 * r2);
      double one = 1.0, zero = 0.0;
      dgemm_("N", "N", &n1, &r2, &r1, &one,
             U[1].ptr(), &n1, M.data(), &r1,
             &zero, temp.data(), &n1);

      /* slice = U[2] × tempᵀ via dgemm: (n2 × r2) · (r2 × n1) → (n2 × n1)
       * Column-major C[k + n2*j] = row-major slice[j*n2 + k]. */
      dgemm_("N", "T", &n2, &n1, &r2, &one,
             U[2].ptr(), &n2, temp.data(), &n1,
             &zero, slice, &n2);

    } else if (mode == 1) {
      /* T[i, idx, k] = Σ_{a,b,c} C[a,b,c] U0[i,a] U1[idx,b] U2[k,c]
       * Step 1: M[a,c] = Σ_b C[a,b,c] · U1[idx,b]
       * Step 2: temp = U[0] × M
       * Step 3: slice = U[2] × tempᵀ */
      std::vector<double> M(r0 * r2, 0.0);
      for (int c = 0; c < r2; c++)
        for (int a = 0; a < r0; a++)
          for (int b = 0; b < r1; b++)
            M[a + r0 * c] += C(a, b, c) * U[1](idx, b);

      int n0 = n[0], n2 = n[2];
      std::vector<double> temp(n0 * r2);
      double one = 1.0, zero = 0.0;
      dgemm_("N", "N", &n0, &r2, &r0, &one,
             U[0].ptr(), &n0, M.data(), &r0,
             &zero, temp.data(), &n0);

      dgemm_("N", "T", &n2, &n0, &r2, &one,
             U[2].ptr(), &n2, temp.data(), &n0,
             &zero, slice, &n2);

    } else {
      /* T[i, j, idx] = Σ_{a,b,c} C[a,b,c] U0[i,a] U1[j,b] U2[idx,c]
       * Step 1: M[a,b] = Σ_c C[a,b,c] · U2[idx,c]
       * Step 2: temp = U[0] × M
       * Step 3: slice = U[1] × tempᵀ */
      std::vector<double> M(r0 * r1, 0.0);
      for (int b = 0; b < r1; b++)
        for (int a = 0; a < r0; a++)
          for (int c = 0; c < r2; c++)
            M[a + r0 * b] += C(a, b, c) * U[2](idx, c);

      int n0 = n[0], n1 = n[1];
      std::vector<double> temp(n0 * r1);
      double one = 1.0, zero = 0.0;
      dgemm_("N", "N", &n0, &r1, &r0, &one,
             U[0].ptr(), &n0, M.data(), &r0,
             &zero, temp.data(), &n0);

      dgemm_("N", "T", &n1, &n0, &r1, &one,
             U[1].ptr(), &n1, temp.data(), &n0,
             &zero, slice, &n1);
    }
  }

  /*------------------------------------------------------------------------
   * Apply Kronecker-product exponential (rank-preserving):
   *   exp(dt*L) = exp(A0) ⊗ exp(A1) ⊗ exp(A2)
   *
   * Result: C x_1 (expA0 * U0) x_2 (expA1 * U1) x_3 (expA2 * U2)
   * with re-orthogonalization.
   *----------------------------------------------------------------------*/
  TuckerTensor3D apply_kron_exp(const DenseMat& expA0,
                                 const DenseMat& expA1,
                                 const DenseMat& expA2) const {
    TuckerTensor3D T = *this;

    /* Multiply factors */
    for (int mode = 0; mode < 3; mode++) {
      const DenseMat& E = (mode == 0) ? expA0 : (mode == 1) ? expA1 : expA2;
      DenseMat U_new;
      DenseMat::gemm(E, T.U[mode], U_new);
      T.U[mode] = U_new;
    }

    /* Re-orthogonalize */
    T.reorthogonalize();
    return T;
  }
};

/* Static member definitions */
bool TuckerTensor3D::log_truncation = false;
int  TuckerTensor3D::truncation_call_id = 0;

/* Opt-in phase profile of project_tucker_sum / round_tucker_sum
 * (DLRA_ROUND_PROFILE=1): wall time per phase and per call site, printed at
 * exit.  Callers name their site with a RoundSite guard. */
struct RoundProfile {
  enum Site { OTHER, POISSON, FUSED, PHI, NSITE };
  enum Phase { SKETCH, QR, PROBE, PROJECT, GUARD, TRUNC, POWER, NPHASE };
  double t[NSITE][NPHASE] = {};
  long calls[NSITE] = {}, retries[NSITE] = {};
  int site = OTHER;
  bool enabled = false;
  RoundProfile() {
    const char* e = std::getenv("DLRA_ROUND_PROFILE");
    enabled = e && std::atoi(e) != 0;
  }
  void print() const {
    static const char* sn[NSITE] = {"other", "poisson", "fused", "phi"};
    static const char* pn[NPHASE] = {"sketch", "qr", "probe", "project", "guard", "trunc", "power"};
    printf("\n  round_tucker_sum profile (ms, all calls)\n  %-8s %6s %6s", "site", "calls", "retry");
    for (int q = 0; q < NPHASE; q++) printf(" %9s", pn[q]);
    printf(" %9s\n", "total");
    for (int s = 0; s < NSITE; s++) {
      if (!calls[s]) continue;
      double tot = 0;
      printf("  %-8s %6ld %6ld", sn[s], calls[s], retries[s]);
      for (int q = 0; q < NPHASE; q++) { printf(" %9.1f", t[s][q]); tot += t[s][q]; }
      printf(" %9.1f\n", tot);
    }
  }
};
inline RoundProfile& g_round_profile() {
  static RoundProfile p;
  static bool registered = false;
  if (p.enabled && !registered) {
    registered = true;
    std::atexit([] { g_round_profile().print(); });
  }
  return p;
}
struct RoundSite {
  int prev;
  explicit RoundSite(int s) : prev(g_round_profile().site) { g_round_profile().site = s; }
  ~RoundSite() { g_round_profile().site = prev; }
};
struct RoundPhaseTimer {
  bool on;
  int phase;
  std::chrono::steady_clock::time_point t0;
  explicit RoundPhaseTimer(int ph) : on(g_round_profile().enabled), phase(ph) {
    if (on) t0 = std::chrono::steady_clock::now();
  }
  ~RoundPhaseTimer() {
    if (!on) return;
    RoundProfile& p = g_round_profile();
    p.t[p.site][phase] += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
  }
};

/* Named stage profiler (2026-12-02): wall time and call count per named
 * scope, enabled by the driver (benchmark_dlra memprobe with
 * DLRA_MEMPROBE_PROFILE).  Scopes are disjoint, so their times add up. */
struct NamedProfiler {
  bool on = false;
  std::vector<std::string> order;
  std::map<std::string, std::pair<double, long>> acc;   /* ms, calls */
  void reset() { order.clear(); acc.clear(); }
};
inline NamedProfiler& g_nprof() { static NamedProfiler p; return p; }
struct NProf {
  const char* name;
  bool on;
  std::chrono::steady_clock::time_point t0;
  explicit NProf(const char* n) : name(n), on(g_nprof().on) {
    if (on) t0 = std::chrono::steady_clock::now();
  }
  ~NProf() {
    if (!on) return;
    NamedProfiler& p = g_nprof();
    auto it = p.acc.find(name);
    if (it == p.acc.end()) { p.order.push_back(name); it = p.acc.emplace(name, std::make_pair(0.0, 0L)).first; }
    it->second.first += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    it->second.second++;
  }
};

/*============================================================================
 * One-pass rounding of a SUM of Tucker tensors (randomized range finder).
 *
 *   S = sum_g sum_l coef_g[l] * ( C_g ; A_g,0[l], A_g,1[l], A_g,2[l] )
 *
 * Several stages of the DLRA step build exactly such a sum and immediately
 * truncate it: the exp-sum Poisson solve (L terms sharing the RHS core), a
 * quadrature of the phi-functions (one term per node, each an exact
 * factor-wise exponential), and every "add then truncate".  Adding the terms
 * one at a time with add() costs a QR, a core contraction and — once the rank
 * is capped — three core SVDs per term on cores of the accumulated rank;
 * densifying costs O(N^3).  Here the sum is never assembled:
 *
 *   1. Range finder per mode k:  Y_k = S_(k) (Om_m2 (.) Om_m1), Gaussian
 *      Om_m (n_m x l_k), (.) the Khatri-Rao product.  For one term
 *        Y_k += coef * A_k * [ C_(k) (W_m2 (.) W_m1) ],   W_m = A_m^T Om_m,
 *      i.e. two small GEMMs through the factors and one with the core
 *      unfolding.  Q_k = orth(Y_k), n_k x l_k.
 *   2. Exact projection of S onto span(Q_0) (x) span(Q_1) (x) span(Q_2):
 *        G = sum coef * C x_0 (Q_0^T A_0) x_1 (Q_1^T A_1) x_2 (Q_2^T A_2).
 *   3. Deterministic truncation of {G; Q} (Q is orthonormal) by the existing
 *      truncate() / truncate_adaptive_energy().
 *
 * Cost per term O(sum_k n_k r_k l_k + r^3 l + l^3 r); no O(N^3) array and no
 * per-term SVD.  With oversampling l - s >= 20 the result is indistinguishable
 * from the deterministic truncation of the assembled sum (1e-7 of the
 * truncation error, against 0.14-0.18 at the p = 5 of hosvd_randomized;
 * docs/reports/cavity3d/2026-09-23_cost_methodology, sec. 4c).  Deterministic
 * for a fixed seed.  Regression test: experiments/cavity3d/test_round_tucker_sum.
 *============================================================================*/
struct TuckerSumGroup {
  std::vector<double> core;    /* r0 x r1 x r2, TuckerTensor3D layout */
  int r[3] = {0, 0, 0};
  std::vector<double> coef;    /* one per term */
  std::vector<DenseMat> A[3];  /* A[k][l]: n_k x r_k, not necessarily orthonormal */

  int size() const { return (int)coef.size(); }

  /* Empty group whose terms all share `core`; add terms with push(). */
  static TuckerSumGroup shared_core(const std::vector<double>& c, const int rr[3]) {
    TuckerSumGroup g;
    g.core = c;
    for (int k = 0; k < 3; k++) g.r[k] = rr[k];
    return g;
  }
  /* A single Tucker tensor as a one-term group. */
  static TuckerSumGroup single(const TuckerTensor3D& T, double c = 1.0) {
    TuckerSumGroup g = shared_core(T.core, T.r);
    g.push(c, T.U[0], T.U[1], T.U[2]);
    return g;
  }
  void push(double c, const DenseMat& A0, const DenseMat& A1, const DenseMat& A2) {
    assert(A0.cols == r[0] && A1.cols == r[1] && A2.cols == r[2]);
    coef.push_back(c);
    A[0].push_back(A0); A[1].push_back(A1); A[2].push_back(A2);
  }
};

/* Steps 1-2: the exact projection of S onto randomized ranges of width
 * sketch[k] (clipped to n_k).  Returns {G; Q_0, Q_1, Q_2} with orthonormal Q.
 * If resid_est is given, it receives per mode an unbiased estimate of the
 * energy the range misses, ||(I - Q_k Q_k^T) S_(k)||_F, from `probes` fresh
 * Khatri-Rao Gaussian probes (Halko-Martinsson-Tropp 2011, sec. 4.3; for
 * independent standard Gaussians E[(w2 (.) w1)(w2 (.) w1)^T] = I). */
/* Gaussian test matrices shared by the sketches of the three modes (since
 * 2026-12-02): Omega_m is n_m x (Lw_m + probes) with Lw_m the largest width
 * l_k over the modes k != m; the sketch of mode k uses its columns [0, l_k)
 * and, for the width check, the probe columns [Lw_m, Lw_m + probes).  Each
 * mode's range finder sees Gaussian Khatri-Rao test vectors, as before; the
 * products S_m^T Omega_m are then taken once per mode instead of twice. */
inline void tucker_sum_test_matrices(const int n[3], const int l[3], int probes, uint64_t seed,
                                     DenseMat Om[3], int Lw[3]) {
  for (int m = 0; m < 3; m++) {
    Lw[m] = 0;
    for (int k = 0; k < 3; k++) if (k != m) Lw[m] = std::max(Lw[m], l[k]);
    std::mt19937_64 gen(seed + 0x9E3779B97F4A7C15ull * (uint64_t)(m + 1));
    std::mt19937_64 pg(seed ^ (0xC0FFEE123ull + 0x9E3779B97F4A7C15ull * (uint64_t)(m + 7)));
    std::normal_distribution<double> nd(0.0, 1.0);
    Om[m] = DenseMat(n[m], Lw[m] + probes);
    const size_t nr = (size_t)n[m] * Lw[m];
    for (size_t i = 0; i < nr; i++) Om[m].data[i] = nd(gen);
    for (size_t i = nr; i < Om[m].data.size(); i++) Om[m].data[i] = nd(pg);
  }
}
/* the columns [0, l) and, if wp > 0, [Lw, Lw + wp) of Om */
inline DenseMat tucker_sum_test_cols(const DenseMat& Om, int Lw, int l, int wp) {
  DenseMat S(Om.rows, l + wp);
  std::copy(Om.data.begin(), Om.data.begin() + (size_t)Om.rows * l, S.data.begin());
  if (wp > 0)
    std::copy(Om.data.begin() + (size_t)Om.rows * Lw, Om.data.begin() + (size_t)Om.rows * (Lw + wp),
              S.data.begin() + (size_t)Om.rows * l);
  return S;
}

/* Term-by-term implementation of project_tucker_sum, as first written
 * (aff1cfc / 78e04e0).  Kept as the oracle of test_round_tucker_sum: the
 * batched version below must reproduce it to round-off. */
inline TuckerTensor3D project_tucker_sum_reference(const std::vector<TuckerSumGroup>& groups,
                                         const int sketch[3],
                                         uint64_t seed = 0x5EEDu,
                                         double* resid_est = nullptr, int probes = 8) {
  int n[3] = {0, 0, 0};
  for (const auto& g : groups)
    if (g.size() > 0) { for (int k = 0; k < 3; k++) n[k] = g.A[k][0].rows; break; }
  assert(n[0] > 0 && n[1] > 0 && n[2] > 0);
  int l[3];
  for (int k = 0; k < 3; k++) l[k] = std::max(1, std::min(sketch[k], n[k]));

  /* C += alpha * A * B without DenseMat::gemm's zero-filling resize. */
  auto gemm_acc = [](const DenseMat& A, const DenseMat& B, DenseMat& C, double alpha) {
    const char N = 'N';
    const double one = 1.0;
    int m = A.rows, nn = B.cols, kk = A.cols;
    if (m > 0 && nn > 0 && kk > 0)
      dgemm_(&N, &N, &m, &nn, &kk, &alpha, A.ptr(), &A.rows, B.ptr(), &B.rows,
             &one, C.ptr(), &C.rows);
  };

  /* Y = S_(k) (Om2 (.) Om1), term by term through the factors. */
  auto sketch_mode = [&](int k, const DenseMat& Om1, const DenseMat& Om2) {
    const int m1 = (k == 0) ? 1 : 0, m2 = (k == 2) ? 1 : 2;   /* m1 < m2 */
    const int w = Om1.cols;
    DenseMat Y(n[k], w);
    for (const auto& g : groups) {
      if (g.size() == 0) continue;
      const int rk = g.r[k], ra = g.r[m1], rb = g.r[m2];
      if (rk == 0 || ra == 0 || rb == 0) continue;
      /* Mode-k unfolding, rk x (ra*rb), column index a + ra*b (m1 fastest). */
      DenseMat Ck(rk, ra * rb);
      for (int c = 0; c < g.r[2]; c++)
        for (int b = 0; b < g.r[1]; b++)
          for (int a = 0; a < g.r[0]; a++) {
            const double v = g.core[a + g.r[0] * (b + g.r[1] * c)];
            if (k == 0)      Ck(a, b + g.r[1] * c) = v;
            else if (k == 1) Ck(b, a + g.r[0] * c) = v;
            else             Ck(c, a + g.r[0] * b) = v;
          }
      DenseMat W1, W2, KR(ra * rb, w), T;
      for (int t = 0; t < g.size(); t++) {
        if (g.coef[t] == 0.0) continue;
        DenseMat::gemm(g.A[m1][t], Om1, W1, 1.0, 0.0, true, false);   /* ra x w */
        DenseMat::gemm(g.A[m2][t], Om2, W2, 1.0, 0.0, true, false);   /* rb x w */
        for (int j = 0; j < w; j++)
          for (int b = 0; b < rb; b++) {
            const double w2 = W2(b, j);
            for (int a = 0; a < ra; a++) KR(a + ra * b, j) = W1(a, j) * w2;
          }
        DenseMat::gemm(Ck, KR, T);                                      /* rk x w */
        gemm_acc(g.A[k][t], T, Y, g.coef[t]);                           /* n_k x w */
      }
    }
    return Y;
  };

  TuckerTensor3D out;
  for (int k = 0; k < 3; k++) out.n[k] = n[k];

  /* ---- 1. range finder, mode by mode, test matrices shared by the modes ---- */
  DenseMat Om[3];
  int Lw[3];
  tucker_sum_test_matrices(n, l, probes, seed, Om, Lw);
  for (int k = 0; k < 3; k++) {
    const int m1 = (k == 0) ? 1 : 0, m2 = (k == 2) ? 1 : 2;
    DenseMat Om1 = tucker_sum_test_cols(Om[m1], Lw[m1], l[k], 0);
    DenseMat Om2 = tucker_sum_test_cols(Om[m2], Lw[m2], l[k], 0);
    DenseMat Y;
    Y = sketch_mode(k, Om1, Om2);
    DenseMat R;
    Y.qr(out.U[k], R);
    out.r[k] = out.U[k].cols;

    if (resid_est) {
      resid_est[k] = 0.0;
      if (l[k] < n[k] && probes > 0) {
        DenseMat P1 = tucker_sum_test_cols(Om[m1], Lw[m1], 0, probes);
        DenseMat P2 = tucker_sum_test_cols(Om[m2], Lw[m2], 0, probes);
        DenseMat Yp = sketch_mode(k, P1, P2), QtY, QQtY;
        DenseMat::gemm(out.U[k], Yp, QtY, 1.0, 0.0, true, false);
        DenseMat::gemm(out.U[k], QtY, QQtY);
        double s2 = 0.0;
        for (size_t i = 0; i < Yp.data.size(); i++) {
          const double d = Yp.data[i] - QQtY.data[i];
          s2 += d * d;
        }
        resid_est[k] = std::sqrt(s2 / probes);
      }
    }
  }

  /* ---- 2. exact projection onto span(Q_0) x span(Q_1) x span(Q_2) ---- */
  out.core.assign((size_t)out.r[0] * out.r[1] * out.r[2], 0.0);
  for (const auto& g : groups) {
    if (g.size() == 0 || g.r[0] == 0 || g.r[1] == 0 || g.r[2] == 0) continue;
    for (int t = 0; t < g.size(); t++) {
      if (g.coef[t] == 0.0) continue;
      TuckerTensor3D tmp;
      tmp.core = g.core;
      for (int k = 0; k < 3; k++) tmp.r[k] = g.r[k];
      for (int k = 0; k < 3; k++) {
        DenseMat P;                                                     /* l_k x r_k */
        DenseMat::gemm(out.U[k], g.A[k][t], P, 1.0, 0.0, true, false);
        tmp.nmode_product_inplace(P, k);
      }
      const double c = g.coef[t];
      for (size_t i = 0; i < out.core.size(); i++) out.core[i] += c * tmp.core[i];
    }
  }
  return out;
}

/* C = alpha op(A) op(B) + beta C, skipping empty products. */
inline void tsum_dgemm(char ta, char tb, int m, int nn, int kk, double alpha,
                       const double* A, int lda, const double* B, int ldb,
                       double beta, double* C, int ldc) {
  if (m > 0 && nn > 0 && kk > 0)
    dgemm_(&ta, &tb, &m, &nn, &kk, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);
}

/* The active terms of one group with their factors stacked side by side,
 * S_k = [A_k,t1 | A_k,t2 | ...]  (n_k x T r_k), so that every per-term
 * product through a factor becomes one GEMM for the whole group. */
struct TuckerSumStack {
  const TuckerSumGroup* g = nullptr;
  std::vector<int> act;   /* terms with a nonzero coefficient */
  DenseMat S[3];
  DenseMat Ck[3];         /* mode-k unfolding of the core, r_k x (r_m1 r_m2), m1 < m2, m1 fastest */
  /* Optional (since 2026-12-02): three n_k x d_k matrices; the factors are then
   * outer[k] * S[k], S[k] being d_k x T r_k (Krylov corrector).  Every product
   * with an N-sized object goes through outer[k] once. */
  const DenseMat* outer = nullptr;
};

/* the mode-k unfoldings Ck of a stack's core */
inline void tucker_sum_stack_unfold(TuckerSumStack& s) {
  const TuckerSumGroup& g = *s.g;
  for (int k = 0; k < 3; k++)
    s.Ck[k] = DenseMat(g.r[k], g.r[(k == 0) ? 1 : 0] * g.r[(k == 2) ? 1 : 2]);
  for (int c = 0; c < g.r[2]; c++)
    for (int b = 0; b < g.r[1]; b++)
      for (int a = 0; a < g.r[0]; a++) {
        const double v = g.core[a + g.r[0] * (b + g.r[1] * c)];
        s.Ck[0](a, b + g.r[1] * c) = v;
        s.Ck[1](b, a + g.r[0] * c) = v;
        s.Ck[2](c, a + g.r[0] * b) = v;
      }
}

inline std::vector<TuckerSumStack> tucker_sum_stacks(const std::vector<TuckerSumGroup>& groups) {
  std::vector<TuckerSumStack> st;
  st.reserve(groups.size());
  for (const auto& g : groups) {
    if (g.size() == 0 || g.r[0] == 0 || g.r[1] == 0 || g.r[2] == 0) continue;
    TuckerSumStack s;
    s.g = &g;
    for (int t = 0; t < g.size(); t++) if (g.coef[t] != 0.0) s.act.push_back(t);
    if (s.act.empty()) continue;
    const int T = (int)s.act.size();
    for (int k = 0; k < 3; k++) {
      const int nk = g.A[k][s.act[0]].rows;
      s.S[k] = DenseMat(nk, T * g.r[k]);
      for (int tt = 0; tt < T; tt++)
        std::copy(g.A[k][s.act[tt]].data.begin(), g.A[k][s.act[tt]].data.end(),
                  s.S[k].data.begin() + (size_t)tt * nk * g.r[k]);
      s.Ck[k] = DenseMat(g.r[k], g.r[(k == 0) ? 1 : 0] * g.r[(k == 2) ? 1 : 2]);
    }
    for (int c = 0; c < g.r[2]; c++)
      for (int b = 0; b < g.r[1]; b++)
        for (int a = 0; a < g.r[0]; a++) {
          const double v = g.core[a + g.r[0] * (b + g.r[1] * c)];
          s.Ck[0](a, b + g.r[1] * c) = v;
          s.Ck[1](b, a + g.r[0] * c) = v;
          s.Ck[2](c, a + g.r[0] * b) = v;
        }
    st.push_back(std::move(s));
  }
  return st;
}

/* Y = S_(k) (Om2 (.) Om1) for all terms of all stacks:
 *   W1 = S_m1^T Om1, W2 = S_m2^T Om2                  (T r_m x w, one GEMM each)
 *   KR_t = W1_t (.) W2_t,  T_t = C_(k) KR_t           (one GEMM for all t)
 *   Y += S_k [coef_t T_t]_t                           (one GEMM)
 * processed in chunks of terms so that KR stays below ~4M doubles. */
inline DenseMat tucker_sum_sketch_mode(const std::vector<TuckerSumStack>& st, int k, int nk,
                                       const DenseMat& Om1, const DenseMat& Om2) {
  const int m1 = (k == 0) ? 1 : 0, m2 = (k == 2) ? 1 : 2;
  const int w = Om1.cols;
  DenseMat Y(nk, w);   /* nk = n_k: an all-zero sum has no stacks */
  std::vector<double> W1, W2, KR, Tall, Zs;
  for (const auto& s : st) {
    const TuckerSumGroup& g = *s.g;
    const int T = (int)s.act.size();
    const int rk = g.r[k], ra = g.r[m1], rb = g.r[m2];
    const int n1 = s.S[m1].rows, n2 = s.S[m2].rows;
    W1.resize((size_t)T * ra * w);
    W2.resize((size_t)T * rb * w);
    tsum_dgemm('T', 'N', T * ra, w, n1, 1.0, s.S[m1].ptr(), n1, Om1.ptr(), n1, 0.0, W1.data(), T * ra);
    tsum_dgemm('T', 'N', T * rb, w, n2, 1.0, s.S[m2].ptr(), n2, Om2.ptr(), n2, 0.0, W2.data(), T * rb);
    const int chunk = std::max(1, std::min(T, (int)(4000000 / std::max(1, ra * rb * w))));
    for (int t0 = 0; t0 < T; t0 += chunk) {
      const int tc = std::min(chunk, T - t0);
      KR.resize((size_t)ra * rb * tc * w);
      for (int tt = 0; tt < tc; tt++) {
        const int t = t0 + tt;
        for (int j = 0; j < w; j++) {
          double* kr = KR.data() + ((size_t)tt * w + j) * ra * rb;
          const double* w1 = W1.data() + (size_t)j * T * ra + (size_t)t * ra;
          const double* w2 = W2.data() + (size_t)j * T * rb + (size_t)t * rb;
          for (int b = 0; b < rb; b++) {
            const double v2 = w2[b];
            for (int a = 0; a < ra; a++) kr[a + ra * b] = w1[a] * v2;
          }
        }
      }
      Tall.resize((size_t)rk * tc * w);                                /* rk x tc w */
      tsum_dgemm('N', 'N', rk, tc * w, ra * rb, 1.0, s.Ck[k].ptr(), rk, KR.data(), ra * rb,
                 0.0, Tall.data(), rk);
      Zs.resize((size_t)tc * rk * w);                                  /* tc rk x w */
      for (int tt = 0; tt < tc; tt++) {
        const double c = g.coef[s.act[t0 + tt]];
        for (int j = 0; j < w; j++)
          for (int i = 0; i < rk; i++)
            Zs[(size_t)j * tc * rk + (size_t)tt * rk + i] = c * Tall[((size_t)tt * w + j) * rk + i];
      }
      tsum_dgemm('N', 'N', nk, w, tc * rk, 1.0, s.S[k].ptr() + (size_t)t0 * rk * nk, nk,
                 Zs.data(), tc * rk, 1.0, Y.ptr(), nk);
    }
  }
  return Y;
}

/* A map applied on the fly to all stacks of one call (2026-12-15): their
 * coefficients times coef, and on mode `mode` the factor D F instead of F, with
 * (D F)(i, :) = scale[i] F(i+1, :), i = 0 .. n - 2 (n the rows of F): the face
 * values of a cell-centred factor, i.e. the gradient of the joint corrector.
 * tucker_sum_project_onto and tucker_sum_power_step apply D to their small
 * products with the factors (through D^T Q and D (F E)), so that the
 * corrector's retry neither forms nor copies the mapped factors; before, the
 * retry built them three times (full term factors, mapped groups, stacks),
 * which doubled the peak memory of a step with a retried correction rounding
 * (632 against about 310 MiB at N = 4096, r = 24). */
struct StackMap {
  int mode = -1;
  const double* scale = nullptr;
  double coef = 1.0;
};

/* D^T Q for StackMap D: row 0 zero, row i = g[i-1] Q(i-1, :), i = 1 .. Q.rows. */
inline DenseMat stack_map_transpose(const double* g, const DenseMat& Q) {
  DenseMat R(Q.rows + 1, Q.cols);
  for (int a = 0; a < Q.cols; a++)
    for (int i = 1; i <= Q.rows; i++) R(i, a) = g[i - 1] * Q(i - 1, a);
  return R;
}

/* core += alpha * (sum of the stacks) x_0 B_0^T x_1 B_1^T x_2 B_2^T, with
 * B_k = out.U[k] (n_k x l_k; orthonormal for a projection, but any matrix
 * works) and out.core of size l_0 l_1 l_2 (zero it first for a plain
 * projection):
 *   P_k = B_k^T S_k                                   (l_k x T r_k, one GEMM per mode)
 *   Z_t = P_0,t C_(0)                                 (l0 x r1 r2)
 *   X_t(:,:,c) = Z_t(:,:,c) P_1,t^T                   (l0 x l1)
 *   core += [X_t]_t [alpha coef_t P_2,t]_t^T          (l0 l1 x l2, one GEMM per chunk)
 * With a StackMap, B_k is replaced by D^T B_k on the mapped mode and alpha by
 * alpha * map->coef. */
inline void tucker_sum_project_onto(const std::vector<TuckerSumStack>& st, TuckerTensor3D& out,
                                    double alpha = 1.0, const StackMap* map = nullptr) {
  const int l0 = out.U[0].cols, l1 = out.U[1].cols, l2 = out.U[2].cols;
  assert(out.core.size() == (size_t)l0 * l1 * l2);
  std::vector<double> P[3], Z, X;
  DenseMat Bmap;
  if (map && map->mode >= 0) Bmap = stack_map_transpose(map->scale, out.U[map->mode]);
  auto Bmat = [&](int k) -> const DenseMat& {
    return (map && k == map->mode) ? Bmap : out.U[k];
  };
  if (map) alpha *= map->coef;
  /* factored stacks: B_k^T outer_k once per distinct outer (the stacks of one
   * sum share it) */
  std::vector<const DenseMat*> outs;
  std::vector<std::vector<double>> bto;              /* [3 i + k], l_k x d_k */
  auto bto_index = [&](const DenseMat* o) {
    for (size_t i = 0; i < outs.size(); i++) if (outs[i] == o) return (int)i;
    outs.push_back(o);
    for (int k = 0; k < 3; k++) {
      const int lk = out.U[k].cols, dk = o[k].cols;
      assert(Bmat(k).rows == o[k].rows);
      std::vector<double> B((size_t)lk * dk);
      tsum_dgemm('T', 'N', lk, dk, o[k].rows, 1.0, Bmat(k).ptr(), o[k].rows, o[k].ptr(),
                 o[k].rows, 0.0, B.data(), lk);
      bto.push_back(std::move(B));
    }
    return (int)outs.size() - 1;
  };
  for (const auto& s : st) {
    const TuckerSumGroup& g = *s.g;
    const int T = (int)s.act.size();
    const int r0 = g.r[0], r1 = g.r[1], r2 = g.r[2];
    for (int k = 0; k < 3; k++) {
      const int nk = s.S[k].rows, lk = out.U[k].cols;
      P[k].resize((size_t)lk * T * g.r[k]);
      if (s.outer) {                       /* (B^T outer) S, B^T outer shared */
        assert(s.outer[k].cols == nk);
        const std::vector<double>& BtO = bto[3 * bto_index(s.outer) + k];
        tsum_dgemm('N', 'N', lk, T * g.r[k], nk, 1.0, BtO.data(), lk, s.S[k].ptr(), nk,
                   0.0, P[k].data(), lk);
      } else {
        assert(Bmat(k).rows == nk);
        tsum_dgemm('T', 'N', lk, T * g.r[k], nk, 1.0, Bmat(k).ptr(), nk, s.S[k].ptr(), nk,
                   0.0, P[k].data(), lk);
      }
    }
    for (int tt = 0; tt < T; tt++) {
      const double c = alpha * g.coef[s.act[tt]];
      for (size_t i = 0; i < (size_t)l2 * r2; i++) P[2][(size_t)tt * l2 * r2 + i] *= c;
    }
    Z.resize((size_t)l0 * r1 * r2);
    const int chunk = std::max(1, std::min(T, (int)(4000000 / std::max(1, l0 * l1 * r2))));
    for (int t0 = 0; t0 < T; t0 += chunk) {
      const int tc = std::min(chunk, T - t0);
      X.resize((size_t)l0 * l1 * r2 * tc);
      for (int tt = 0; tt < tc; tt++) {
        const int t = t0 + tt;
        tsum_dgemm('N', 'N', l0, r1 * r2, r0, 1.0, P[0].data() + (size_t)t * r0 * l0, l0,
                   g.core.data(), r0, 0.0, Z.data(), l0);
        for (int c = 0; c < r2; c++)
          tsum_dgemm('N', 'T', l0, l1, r1, 1.0, Z.data() + (size_t)c * l0 * r1, l0,
                     P[1].data() + (size_t)t * r1 * l1, l1, 0.0,
                     X.data() + ((size_t)tt * r2 + c) * l0 * l1, l0);
      }
      tsum_dgemm('N', 'T', l0 * l1, l2, tc * r2, 1.0, X.data(), l0 * l1,
                 P[2].data() + (size_t)t0 * r2 * l2, l2, 1.0, out.core.data(), l0 * l1);
    }
  }
}

/* Orthonormal basis of the range columns of a sketch Yall (n x (l + probes),
 * probes last) and, if probes > 0, the Halko-Martinsson-Tropp estimate of the
 * energy the basis misses, ||(I - Q Q^T) Yp||_F / sqrt(probes). */
inline double tucker_sum_range(const DenseMat& Yall, int l, int probes, DenseMat& Q) {
  const int n = Yall.rows;
  DenseMat Y(n, l), R;
  std::copy(Yall.data.begin(), Yall.data.begin() + (size_t)n * l, Y.data.begin());
  { RoundPhaseTimer pt(RoundProfile::QR); Y.qr(Q, R); }
  if (probes <= 0) return 0.0;
  RoundPhaseTimer pt(RoundProfile::PROBE);
  const int q = Q.cols;
  const double* Yp = Yall.ptr() + (size_t)n * l;
  std::vector<double> QtY((size_t)q * probes), res(Yp, Yp + (size_t)n * probes);
  tsum_dgemm('T', 'N', q, probes, n, 1.0, Q.ptr(), n, Yp, n, 0.0, QtY.data(), q);
  tsum_dgemm('N', 'N', n, probes, q, -1.0, Q.ptr(), n, QtY.data(), q, 1.0, res.data(), n);
  double s2 = 0.0;
  for (double d : res) s2 += d * d;
  return std::sqrt(s2 / probes);
}

/* Randomized projection of a Tucker sum: Gaussian Khatri-Rao range finder of
 * width sketch[k] per mode (tucker_sum_sketch_mode), then the exact projection
 * onto the ranges (tucker_sum_project_onto).  Returns {G; Q_0, Q_1, Q_2}. */
inline TuckerTensor3D project_tucker_sum_stacks(const std::vector<TuckerSumStack>& st,
                                                const int n[3], const int sketch[3],
                                                uint64_t seed = 0x5EEDu,
                                                double* resid_est = nullptr, int probes = 8,
                                                DenseMat* probe_cols = nullptr);

inline TuckerTensor3D project_tucker_sum(const std::vector<TuckerSumGroup>& groups,
                                         const int sketch[3],
                                         uint64_t seed = 0x5EEDu,
                                         double* resid_est = nullptr, int probes = 8) {
  int n[3] = {0, 0, 0};
  for (const auto& g : groups)
    if (g.size() > 0) { for (int k = 0; k < 3; k++) n[k] = g.A[k][0].rows; break; }
  assert(n[0] > 0 && n[1] > 0 && n[2] > 0);
  const std::vector<TuckerSumStack> st = tucker_sum_stacks(groups);
  return project_tucker_sum_stacks(st, n, sketch, seed, resid_est, probes);
}

/* project_tucker_sum on prebuilt stacks (all factors of mode k with n_k rows) */
inline TuckerTensor3D project_tucker_sum_stacks(const std::vector<TuckerSumStack>& st,
                                                const int n[3], const int sketch[3],
                                                uint64_t seed, double* resid_est, int probes,
                                                DenseMat* probe_cols) {
  int l[3];
  for (int k = 0; k < 3; k++) l[k] = std::max(1, std::min(sketch[k], n[k]));

  TuckerTensor3D out;
  for (int k = 0; k < 3; k++) out.n[k] = n[k];

  /* ---- 1. range finder: test matrices shared by the modes, the products
   * W_m = S_m^T Omega_m taken once per stack and mode; the probes of the
   * width estimate ride along as extra columns ---- */
  DenseMat Om[3];
  int Lw[3], wp[3];
  for (int k = 0; k < 3; k++) wp[k] = (resid_est && l[k] < n[k] && probes > 0) ? probes : 0;
  const int pw = std::max(wp[0], std::max(wp[1], wp[2]));
  tucker_sum_test_matrices(n, l, pw, seed, Om, Lw);
  DenseMat Yall[3];
  {
    RoundPhaseTimer pt(RoundProfile::SKETCH);
    std::vector<std::vector<double>> W(3 * st.size());
    /* factored stacks: outer^T Omega once per distinct outer and mode */
    std::vector<const DenseMat*> outs;
    std::vector<DenseMat> OtOm;                       /* [3 i + m] */
    auto outer_index = [&](const DenseMat* o) {
      for (size_t i = 0; i < outs.size(); i++) if (outs[i] == o) return (int)i;
      outs.push_back(o);
      for (int m = 0; m < 3; m++) {
        DenseMat G(o[m].cols, Om[m].cols);
        tsum_dgemm('T', 'N', o[m].cols, Om[m].cols, n[m], 1.0, o[m].ptr(), n[m], Om[m].ptr(), n[m],
                   0.0, G.ptr(), o[m].cols);
        OtOm.push_back(std::move(G));
      }
      return (int)outs.size() - 1;
    };
    for (size_t q = 0; q < st.size(); q++)
      for (int m = 0; m < 3; m++) {
        const int Tr = (int)st[q].act.size() * st[q].g->r[m];
        const int sr = st[q].S[m].rows;
        const DenseMat& R = st[q].outer ? OtOm[3 * outer_index(st[q].outer) + m] : Om[m];
        W[3 * q + m].resize((size_t)Tr * Om[m].cols);
        tsum_dgemm('T', 'N', Tr, Om[m].cols, sr, 1.0, st[q].S[m].ptr(), sr, R.ptr(), sr,
                   0.0, W[3 * q + m].data(), Tr);
      }
    std::vector<double> KR, Tall, Zs;
    for (int k = 0; k < 3; k++) {
      const int m1 = (k == 0) ? 1 : 0, m2 = (k == 2) ? 1 : 2;
      const int w = l[k] + wp[k];
      std::vector<int> c1(w), c2(w);
      for (int j = 0; j < w; j++) {
        c1[j] = j < l[k] ? j : Lw[m1] + (j - l[k]);
        c2[j] = j < l[k] ? j : Lw[m2] + (j - l[k]);
      }
      Yall[k] = DenseMat(n[k], w);
      std::vector<DenseMat> Ysm(outs.size());           /* per outer: d x w */
      for (size_t i = 0; i < outs.size(); i++) Ysm[i] = DenseMat(outs[i][k].cols, w);
      for (size_t q = 0; q < st.size(); q++) {
        const TuckerSumStack& s = st[q];
        const TuckerSumGroup& g = *s.g;
        const int T = (int)s.act.size();
        const int rk = g.r[k], ra = g.r[m1], rb = g.r[m2];
        const double* W1 = W[3 * q + m1].data();
        const double* W2 = W[3 * q + m2].data();
        const int chunk = std::max(1, std::min(T, (int)(4000000 / std::max(1, ra * rb * w))));
        for (int t0 = 0; t0 < T; t0 += chunk) {
          const int tc = std::min(chunk, T - t0);
          KR.resize((size_t)ra * rb * tc * w);
          for (int tt = 0; tt < tc; tt++) {
            const int t = t0 + tt;
            for (int j = 0; j < w; j++) {
              double* kr = KR.data() + ((size_t)tt * w + j) * ra * rb;
              const double* w1 = W1 + (size_t)c1[j] * T * ra + (size_t)t * ra;
              const double* w2 = W2 + (size_t)c2[j] * T * rb + (size_t)t * rb;
              for (int b = 0; b < rb; b++) {
                const double v2 = w2[b];
                for (int a = 0; a < ra; a++) kr[a + ra * b] = w1[a] * v2;
              }
            }
          }
          Tall.resize((size_t)rk * tc * w);
          tsum_dgemm('N', 'N', rk, tc * w, ra * rb, 1.0, s.Ck[k].ptr(), rk, KR.data(), ra * rb,
                     0.0, Tall.data(), rk);
          Zs.resize((size_t)tc * rk * w);
          for (int tt = 0; tt < tc; tt++) {
            const double c = g.coef[s.act[t0 + tt]];
            for (int j = 0; j < w; j++)
              for (int i = 0; i < rk; i++)
                Zs[(size_t)j * tc * rk + (size_t)tt * rk + i] = c * Tall[((size_t)tt * w + j) * rk + i];
          }
          const int sr = s.S[k].rows;
          DenseMat& Yt = s.outer ? Ysm[outer_index(s.outer)] : Yall[k];
          tsum_dgemm('N', 'N', sr, w, tc * rk, 1.0, s.S[k].ptr() + (size_t)t0 * rk * sr, sr,
                     Zs.data(), tc * rk, 1.0, Yt.ptr(), sr);
        }
      }
      for (size_t i = 0; i < outs.size(); i++)
        tsum_dgemm('N', 'N', n[k], w, outs[i][k].cols, 1.0, outs[i][k].ptr(), n[k], Ysm[i].ptr(),
                   outs[i][k].cols, 1.0, Yall[k].ptr(), n[k]);
    }
  }
  for (int k = 0; k < 3; k++) {
    const double e = tucker_sum_range(Yall[k], l[k], wp[k], out.U[k]);
    out.r[k] = out.U[k].cols;
    if (resid_est) resid_est[k] = e;
    /* the probe sketches, kept for a later estimate against other bases
     * (projected power step of round_tucker_sum_stacks) */
    if (probe_cols) {
      probe_cols[k] = DenseMat(n[k], wp[k]);
      std::copy(Yall[k].data.begin() + (size_t)n[k] * l[k],
                Yall[k].data.begin() + (size_t)n[k] * (l[k] + wp[k]), probe_cols[k].data.begin());
    }
  }

  /* ---- 2. exact projection onto span(Q_0) x span(Q_1) x span(Q_2) ---- */
  RoundPhaseTimer pt_project(RoundProfile::PROJECT);
  out.core.assign((size_t)out.r[0] * out.r[1] * out.r[2], 0.0);
  tucker_sum_project_onto(st, out);
  return out;
}

/* Y = X x_mode op(M), op(M) p x d[mode]; X and Y in TuckerTensor3D layout
 * (first index fastest), Y of dims d with d[mode] replaced by p.  transM:
 * op(M) = M^T with M stored d[mode] x p (leading dimension ldm). */
inline void tsum_mode_apply(const double* X, const int d[3], int mode, const double* M, int ldm,
                            bool transM, int p, double* Y) {
  const char tm = transM ? 'T' : 'N', tmT = transM ? 'N' : 'T';
  if (mode == 0) {
    tsum_dgemm(tm, 'N', p, d[1] * d[2], d[0], 1.0, M, ldm, X, d[0], 0.0, Y, p);
  } else if (mode == 1) {
    for (int c = 0; c < d[2]; c++)
      tsum_dgemm('N', tmT, d[0], p, d[1], 1.0, X + (size_t)c * d[0] * d[1], d[0], M, ldm, 0.0,
                 Y + (size_t)c * d[0] * p, d[0]);
  } else {
    tsum_dgemm('N', tmT, d[0] * d[1], p, d[2], 1.0, X, d[0] * d[1], M, ldm, 0.0, Y, d[0] * d[1]);
  }
}

/* The answer to a failed width check, in round_tucker_sum_stacks and in the
 * joint corrector rounding (LowRankPoissonSolver::solve_and_correct_joint):
 * true (default since 2026-12-13): a projected power step at the same width,
 * tucker_sum_power_step; DLRA_ROUND_RETRY=double: the former rule, a fresh
 * sketch of twice the width (the joint corrector: of width r + 2 rho), kept to
 * reproduce runs made before 2026-12-13.  Measured on the phi-sums of the
 * Re=1000 flow at N=128 and 256, rank 48: a power step costs about one
 * sketch and projection at the same width (a retry at twice the width about
 * 3.7), and leaves the truncation error of every failing sum within 0.1% of
 * that of the deterministic ST-HOSVD, as the doubling does. */
inline bool round_retry_power() {
  static const bool power = [] {
    const char* e = std::getenv("DLRA_ROUND_RETRY");
    return !(e && std::strcmp(e, "double") == 0);
  }();
  return power;
}

/* Projected power step (2026-12-13).  Given T = {B; Q_0, Q_1,
 * Q_2}, the exact projection of the sum onto the ranges Q_k
 * (project_tucker_sum_stacks), replace each Q_k by an orthonormal basis of
 *   Y_k = Z_(k) B_(k)^T = Z_(k) Z_(k)^T Q_k,     Z = S x_l Q_l^T x_m Q_m^T,
 * one power iteration on the mode-k unfolding of the sum projected onto the
 * other two ranges, and project the sum again onto the new ranges.  The width
 * does not change.  With P_j,t = Q_j^T A_j,t, per term t:
 *   G_t = B x_l P_l,t^T x_m P_m,t^T                  (l_k x r_l x r_m)
 *   E_t = C_(k) G_t,(k)^T                             (r_k x l_k)
 *   Y_k += coef_t A_k,t E_t                           (one GEMM per stack and mode)
 * B x_2 P_2,t^T serves modes 0 and 1.  Per term about two to three exact
 * projections, plus the N-sized products Q^T A and A E.  If probe_cols holds
 * the probe sketches of the first pass, resid_est receives the estimate of the
 * energy the new ranges miss, as in tucker_sum_range.  With a StackMap, the
 * stacks of st enter mapped (D on mode map->mode, coefficients times map->coef)
 * and those of *plain as they are: the sum is then map(st) + plain. */
inline void tucker_sum_power_step(const std::vector<TuckerSumStack>& st, TuckerTensor3D& T,
                                  const DenseMat* probe_cols = nullptr,
                                  double* resid_est = nullptr, const StackMap* map = nullptr,
                                  const std::vector<TuckerSumStack>* plain = nullptr) {
  const int l[3] = {T.r[0], T.r[1], T.r[2]};
  const int n[3] = {T.n[0], T.n[1], T.n[2]};
  const int mm = map ? map->mode : -1;               /* the mapped mode of st */
  DenseMat Y[3];
  {
    RoundPhaseTimer pt(RoundProfile::POWER);
    for (int k = 0; k < 3; k++) Y[k] = DenseMat(n[k], l[k]);
    DenseMat Qmap;                                    /* D^T Q on the mapped mode */
    if (mm >= 0) Qmap = stack_map_transpose(map->scale, T.U[mm]);
    auto Qmat = [&](int k, bool mapped) -> const DenseMat& {
      return (mapped && k == mm) ? Qmap : T.U[k];
    };
    /* factored stacks: Q_k^T outer_k once per distinct outer, and the
     * products with the term factors accumulated in the outer's coordinates */
    std::vector<std::pair<const DenseMat*, bool>> outs;
    std::vector<DenseMat> QtO, Yd;                    /* [3 i + k] */
    auto outer_index = [&](const DenseMat* o, bool mapped) {
      for (size_t i = 0; i < outs.size(); i++)
        if (outs[i].first == o && outs[i].second == mapped) return (int)i;
      outs.emplace_back(o, mapped);
      for (int k = 0; k < 3; k++) {
        const DenseMat& Qk = Qmat(k, mapped);
        assert(Qk.rows == o[k].rows);
        DenseMat B(l[k], o[k].cols);
        tsum_dgemm('T', 'N', l[k], o[k].cols, o[k].rows, 1.0, Qk.ptr(), o[k].rows, o[k].ptr(),
                   o[k].rows, 0.0, B.ptr(), l[k]);
        QtO.push_back(std::move(B));
        Yd.push_back(DenseMat(o[k].cols, l[k]));
      }
      return (int)outs.size() - 1;
    };
    const double* B = T.core.data();
    const int dB[3] = {l[0], l[1], l[2]};
    std::vector<double> P[3], E[3], B2, B0, G;
    DenseMat W;                                       /* S_k E_k before D, mapped mode */
    auto one_stack = [&](const TuckerSumStack& s, bool mapped) {
      const TuckerSumGroup& g = *s.g;
      const int Tn = (int)s.act.size();
      const int r0 = g.r[0], r1 = g.r[1], r2 = g.r[2];
      const int rr[3] = {r0, r1, r2};
      for (int k = 0; k < 3; k++) {                    /* P_k = Q_k^T S_k, l_k x Tn r_k */
        const int sr = s.S[k].rows;
        P[k].resize((size_t)l[k] * Tn * rr[k]);
        if (s.outer)
          tsum_dgemm('N', 'N', l[k], Tn * rr[k], sr, 1.0,
                     QtO[3 * outer_index(s.outer, mapped) + k].ptr(), l[k], s.S[k].ptr(), sr,
                     0.0, P[k].data(), l[k]);
        else
          tsum_dgemm('T', 'N', l[k], Tn * rr[k], sr, 1.0, Qmat(k, mapped).ptr(), sr, s.S[k].ptr(),
                     sr, 0.0, P[k].data(), l[k]);
        E[k].assign((size_t)Tn * rr[k] * l[k], 0.0);   /* (Tn r_k) x l_k, block t = coef_t E_t */
      }
      B2.resize((size_t)l[0] * l[1] * r2);
      B0.resize((size_t)r0 * l[1] * l[2]);
      G.resize(std::max(std::max((size_t)l[0] * r1 * r2, (size_t)r0 * l[1] * r2),
                        (size_t)r0 * r1 * l[2]));
      const int dB2[3] = {l[0], l[1], r2}, dB0[3] = {r0, l[1], l[2]};
      for (int t = 0; t < Tn; t++) {
        const double c = g.coef[s.act[t]] * (mapped ? map->coef : 1.0);
        const double* P0 = P[0].data() + (size_t)t * r0 * l[0];   /* l0 x r0 */
        const double* P1 = P[1].data() + (size_t)t * r1 * l[1];
        const double* P2 = P[2].data() + (size_t)t * r2 * l[2];
        tsum_mode_apply(B, dB, 2, P2, l[2], true, r2, B2.data());        /* l0 x l1 x r2 */
        /* mode 0: G = B2 x_1 P1^T (l0 x r1 x r2), E_0 = C_(0) G_(0)^T */
        tsum_mode_apply(B2.data(), dB2, 1, P1, l[1], true, r1, G.data());
        tsum_dgemm('N', 'T', r0, l[0], r1 * r2, c, s.Ck[0].ptr(), r0, G.data(), l[0], 0.0,
                   E[0].data() + (size_t)t * r0, Tn * r0);
        /* mode 1: G = B2 x_0 P0^T (r0 x l1 x r2), E_1 = sum_c C_(1)[:, c block] G(:, :, c) */
        tsum_mode_apply(B2.data(), dB2, 0, P0, l[0], true, r0, G.data());
        for (int cc = 0; cc < r2; cc++)
          tsum_dgemm('N', 'N', r1, l[1], r0, c, s.Ck[1].ptr() + (size_t)cc * r0 * r1, r1,
                     G.data() + (size_t)cc * r0 * l[1], r0, cc == 0 ? 0.0 : 1.0,
                     E[1].data() + (size_t)t * r1, Tn * r1);
        /* mode 2: G = B x_0 P0^T x_1 P1^T (r0 x r1 x l2), E_2 = C_(2) G */
        tsum_mode_apply(B, dB, 0, P0, l[0], true, r0, B0.data());        /* r0 x l1 x l2 */
        tsum_mode_apply(B0.data(), dB0, 1, P1, l[1], true, r1, G.data());
        tsum_dgemm('N', 'N', r2, l[2], r0 * r1, c, s.Ck[2].ptr(), r2, G.data(), r0 * r1, 0.0,
                   E[2].data() + (size_t)t * r2, Tn * r2);
      }
      for (int k = 0; k < 3; k++) {                    /* Y_k += S_k E_k */
        const int sr = s.S[k].rows;
        if (!s.outer && mapped && k == mm) {           /* Y_k += D (S_k E_k) */
          W = DenseMat(sr, l[k]);
          tsum_dgemm('N', 'N', sr, l[k], Tn * rr[k], 1.0, s.S[k].ptr(), sr, E[k].data(),
                     Tn * rr[k], 0.0, W.ptr(), sr);
          assert(sr == n[k] + 1);
          for (int a = 0; a < l[k]; a++)
            for (int i = 0; i < n[k]; i++) Y[k](i, a) += map->scale[i] * W(i + 1, a);
          continue;
        }
        DenseMat& Yt = s.outer ? Yd[3 * outer_index(s.outer, mapped) + k] : Y[k];
        tsum_dgemm('N', 'N', sr, l[k], Tn * rr[k], 1.0, s.S[k].ptr(), sr, E[k].data(), Tn * rr[k],
                   1.0, Yt.ptr(), sr);
      }
    };
    for (const auto& s : st) one_stack(s, map != nullptr);
    if (plain)
      for (const auto& s : *plain) one_stack(s, false);
    for (size_t i = 0; i < outs.size(); i++)
      for (int k = 0; k < 3; k++) {
        const DenseMat& o = outs[i].first[k];
        if (!(outs[i].second && k == mm)) {
          tsum_dgemm('N', 'N', n[k], l[k], o.cols, 1.0, o.ptr(), n[k],
                     Yd[3 * i + k].ptr(), o.cols, 1.0, Y[k].ptr(), n[k]);
          continue;
        }
        W = DenseMat(o.rows, l[k]);                    /* Y_k += D (outer_k Yd) */
        tsum_dgemm('N', 'N', o.rows, l[k], o.cols, 1.0, o.ptr(), o.rows,
                   Yd[3 * i + k].ptr(), o.cols, 0.0, W.ptr(), o.rows);
        assert(o.rows == n[k] + 1);
        for (int a = 0; a < l[k]; a++)
          for (int r = 0; r < n[k]; r++) Y[k](r, a) += map->scale[r] * W(r + 1, a);
      }
  }
  for (int k = 0; k < 3; k++) {
    if (l[k] >= n[k]) continue;                        /* full range: nothing to improve */
    DenseMat R;
    { RoundPhaseTimer pt(RoundProfile::QR); Y[k].qr(T.U[k], R); }
    if (resid_est && probe_cols && probe_cols[k].cols > 0) {
      RoundPhaseTimer pt(RoundProfile::PROBE);
      const int q = T.U[k].cols, pr = probe_cols[k].cols;
      std::vector<double> QtY((size_t)q * pr), res(probe_cols[k].data);
      tsum_dgemm('T', 'N', q, pr, n[k], 1.0, T.U[k].ptr(), n[k], probe_cols[k].ptr(), n[k], 0.0,
                 QtY.data(), q);
      tsum_dgemm('N', 'N', n[k], pr, q, -1.0, T.U[k].ptr(), n[k], QtY.data(), q, 1.0, res.data(),
                 n[k]);
      double s2 = 0.0;
      for (double d : res) s2 += d * d;
      resid_est[k] = std::sqrt(s2 / pr);
    }
  }
  RoundPhaseTimer pt_project(RoundProfile::PROJECT);
  T.core.assign((size_t)l[0] * l[1] * l[2], 0.0);
  tucker_sum_project_onto(st, T, 1.0, map);
  if (plain) tucker_sum_project_onto(*plain, T);
}

/* A-posteriori width check (Halko-Martinsson-Tropp's estimator): the sketch is
 * too narrow for these data if, in some mode with l_k < n_k, the estimated
 * energy the range misses exceeds gap_tol times the energy the truncation to
 * target[k] discards anyway, sqrt(sum_{j >= target} sigma_j^2) of T's core
 * unfolding. This is an empirical structured-probe check, not a bound on
 * loss against exact rounding. Rapid spectral decay tends to pass it; a
 * flat spectrum, such as the random start-up field, can trigger widening. */
inline bool sketch_too_narrow(const TuckerTensor3D& T, const int target[3],
                              const double resid_est[3], double gap_tol = 0.1) {
  for (int k = 0; k < 3; k++) {
    if (T.r[k] >= T.n[k]) continue;
    std::vector<double> s = T.core_svs(k);
    double tail2 = 0.0, all2 = 0.0;
    for (size_t j = 0; j < s.size(); j++) {
      all2 += s[j] * s[j];
      if ((int)j >= target[k]) tail2 += s[j] * s[j];
    }
    const double floor = 1e-12 * std::sqrt(all2);
    if (resid_est[k] > gap_tol * std::max(std::sqrt(tail2), floor)) return true;
  }
  return false;
}

/* Mode-k Gram matrix C_(k) C_(k)^T of a core in TuckerTensor3D layout
 * (a fastest), without forming the unfolding, and its eigen-decomposition in
 * descending order: evals = sigma^2 of the mode-k unfolding (clamped at 0),
 * evecs the left singular vectors.  sigma^2 is accurate to ~eps*sigma_max^2,
 * which is ample for the width test and for choosing the kept subspace of an
 * already sketched (hence approximate) core. */
inline void core_mode_gram_eig(const std::vector<double>& core, const int r[3], int k,
                               std::vector<double>& evals, DenseMat* evecs) {
  const int m = r[k];
  DenseMat G(m, m);
  const double one = 1.0, zero = 0.0;
  if (k == 0) {
    const char N = 'N', T = 'T';
    int nn = r[1] * r[2];
    dgemm_(&N, &T, &m, &m, &nn, &one, core.data(), &r[0], core.data(), &r[0], &zero, G.ptr(), &m);
  } else if (k == 2) {
    const char N = 'N', T = 'T';
    int kk = r[0] * r[1];
    dgemm_(&T, &N, &m, &m, &kk, &one, core.data(), &kk, core.data(), &kk, &zero, G.ptr(), &m);
  } else {
    const char N = 'N', T = 'T';
    for (int c = 0; c < r[2]; c++) {
      const double beta = (c == 0) ? 0.0 : 1.0;
      const double* Cc = core.data() + (size_t)c * r[0] * r[1];
      dgemm_(&T, &N, &m, &m, &r[0], &one, Cc, &r[0], Cc, &r[0], &beta, G.ptr(), &m);
    }
  }
  std::vector<double> w(m);
  int lwork = -1, info;
  double q;
  const char jobz = evecs ? 'V' : 'N', uplo = 'U';
  dsyev_(&jobz, &uplo, &m, G.ptr(), &m, w.data(), &q, &lwork, &info);
  lwork = std::max(1, (int)q);
  std::vector<double> work(lwork);
  dsyev_(&jobz, &uplo, &m, G.ptr(), &m, w.data(), work.data(), &lwork, &info);
  evals.resize(m);
  for (int j = 0; j < m; j++) evals[j] = std::max(0.0, w[m - 1 - j]);
  if (evecs) {
    *evecs = DenseMat(m, m);
    for (int j = 0; j < m; j++)
      std::copy(G.data.begin() + (size_t)(m - 1 - j) * m,
                G.data.begin() + (size_t)(m - j) * m,
                evecs->data.begin() + (size_t)j * m);
  }
}

/* sketch_too_narrow on squared mode singular values from core_mode_gram_eig. */
inline bool sketch_too_narrow_sq(const TuckerTensor3D& T, const std::vector<double> ev[3],
                                 const int target[3], const double resid_est[3],
                                 double gap_tol) {
  for (int k = 0; k < 3; k++) {
    if (T.r[k] >= T.n[k]) continue;
    double tail2 = 0.0, all2 = 0.0;
    for (size_t j = 0; j < ev[k].size(); j++) {
      all2 += ev[k][j];
      if ((int)j >= target[k]) tail2 += ev[k][j];
    }
    const double floor = 1e-12 * std::sqrt(all2);
    if (resid_est[k] > gap_tol * std::max(std::sqrt(tail2), floor)) return true;
  }
  return false;
}

/* Leading left singular vectors of the mode-k unfolding of a core (layout
 * a fastest), through a QR of the tall transposed unfolding C_(k)^T = Q R
 * (r_m1 r_m2 x r_k) and an SVD of the small R^T: C_(k) = R^T Q^T, so its left
 * singular vectors are those of R^T.  Backward stable like dgesvd on C_(k)
 * (no squaring, unlike a Gram matrix), at ~2 r^4 flops instead of the cost
 * of forming both singular-vector sets of an r x r^2 matrix. */
inline DenseMat core_mode_left_svecs(const std::vector<double>& core, const int r[3], int k,
                                     int keep) {
  const int m = r[k];
  const int m1 = (k == 0) ? 1 : 0, m2 = (k == 2) ? 1 : 2;
  const int nc = r[m1] * r[m2];
  DenseMat U(m, keep);
  if (nc < m) {                       /* short unfolding: plain SVD */
    DenseMat Ck(m, nc);
    for (int c = 0; c < r[2]; c++)
      for (int b = 0; b < r[1]; b++)
        for (int a = 0; a < r[0]; a++) {
          const int idx[3] = {a, b, c};
          Ck(idx[k], idx[m1] + r[m1] * idx[m2]) = core[a + r[0] * (b + r[1] * c)];
        }
    DenseMat Uc;
    std::vector<double> sv;
    Ck.svd_u_only(Uc, sv);
    for (int j = 0; j < keep; j++)
      for (int i = 0; i < m; i++) U(i, j) = (j < Uc.cols) ? Uc(i, j) : 0.0;
    return U;
  }
  DenseMat A(nc, m);                  /* C_(k)^T */
  for (int c = 0; c < r[2]; c++)
    for (int b = 0; b < r[1]; b++)
      for (int a = 0; a < r[0]; a++) {
        const int idx[3] = {a, b, c};
        A(idx[m1] + r[m1] * idx[m2], idx[k]) = core[a + r[0] * (b + r[1] * c)];
      }
  std::vector<double> tau(m);
  int lwork = -1, info, ncc = nc, mm = m;
  double q;
  dgeqrf_(&ncc, &mm, A.ptr(), &ncc, tau.data(), &q, &lwork, &info);
  lwork = std::max(1, (int)q);
  std::vector<double> work(lwork);
  dgeqrf_(&ncc, &mm, A.ptr(), &ncc, tau.data(), work.data(), &lwork, &info);
  DenseMat Rt(m, m);                  /* R^T, lower triangular */
  for (int j = 0; j < m; j++)
    for (int i = 0; i <= j; i++) Rt(j, i) = A(i, j);
  DenseMat Uc;
  std::vector<double> sv;
  Rt.svd_u_only(Uc, sv);
  for (int j = 0; j < keep; j++)
    for (int i = 0; i < m; i++) U(i, j) = Uc(i, j);
  return U;
}

/* Sequentially truncated HOSVD with the mode order and semantics of the SVD
 * path of TuckerTensor3D::truncate(), the mode decompositions done by
 * core_mode_left_svecs.  Assumes orthonormal factors, as truncate() does.
 * (evecs0 is accepted for interface compatibility and ignored: the width
 * test's Gram eigenvectors are not accurate enough for a general truncate.) */
inline TuckerTensor3D truncate_small_core_gram(const TuckerTensor3D& T, const int ranks[3],
                                               const DenseMat* evecs0) {
  (void)evecs0;
  TuckerTensor3D out;
  for (int k = 0; k < 3; k++) out.n[k] = T.n[k];
  std::vector<double> core = T.core;
  int r[3] = {T.r[0], T.r[1], T.r[2]};
  DenseMat Uk[3];
  const char N = 'N', Tr = 'T';
  const double one = 1.0, zero = 0.0;
  for (int k = 0; k < 3; k++) {
    const int keep = std::min(ranks[k], r[k]);
    if (keep >= r[k]) { Uk[k] = DenseMat(); continue; }
    DenseMat W = core_mode_left_svecs(core, r, k, keep);
    int nr[3] = {r[0], r[1], r[2]};
    nr[k] = keep;
    std::vector<double> nc((size_t)nr[0] * nr[1] * nr[2]);
    if (k == 0) {
      int nn = r[1] * r[2];
      dgemm_(&Tr, &N, &keep, &nn, &r[0], &one, W.ptr(), &r[0], core.data(), &r[0], &zero, nc.data(), &keep);
    } else if (k == 2) {
      int mm = r[0] * r[1];
      dgemm_(&N, &N, &mm, &keep, &r[2], &one, core.data(), &mm, W.ptr(), &r[2], &zero, nc.data(), &mm);
    } else {
      for (int c = 0; c < r[2]; c++)
        dgemm_(&N, &N, &r[0], &keep, &r[1], &one, core.data() + (size_t)c * r[0] * r[1], &r[0],
               W.ptr(), &r[1], &zero, nc.data() + (size_t)c * r[0] * keep, &r[0]);
    }
    core.swap(nc);
    r[k] = keep;
    Uk[k] = std::move(W);
  }
  out.core = std::move(core);
  for (int k = 0; k < 3; k++) {
    out.r[k] = r[k];
    if (Uk[k].rows == 0) { out.U[k] = T.U[k]; continue; }
    int nk = T.n[k], rk_old = T.r[k], rk = r[k];
    out.U[k] = DenseMat(nk, rk);
    dgemm_(&N, &N, &nk, &rk, &rk_old, &one, T.U[k].ptr(), &nk, Uk[k].ptr(), &rk_old, &zero,
           out.U[k].ptr(), &nk);
  }
  return out;
}

/* Round S to multilinear rank `ranks` (deterministic truncate() of the
 * projection; oversampling p = sketch width - rank).  If the a-posteriori
 * estimate says the range misses more than gap_tol times the energy the
 * truncation discards (sketch_too_narrow), the sketch is doubled, up to twice.
 * This structured-probe estimate is an empirical acceptance criterion, not
 * a certified bound against the optimal rank approximation. The routine can
 * return after two widenings without satisfying the criterion. A retry costs
 * (2^j)^3 of the exact projection; callers allowing a looser estimate (the
 * incremental pressure, see LowRankPoissonSolver::solve_sketched) pass 1. */
inline TuckerTensor3D round_tucker_sum_stacks(const std::vector<TuckerSumStack>& st,
                                              const int n[3], const int ranks[3],
                                              int oversampling = 20, uint64_t seed = 0x5EEDu,
                                              double gap_tol = 0.1);

/* The stacked factor blocks are built once and reused by the retries. */
inline TuckerTensor3D round_tucker_sum(const std::vector<TuckerSumGroup>& groups,
                                       const int ranks[3], int oversampling = 20,
                                       uint64_t seed = 0x5EEDu,
                                       double gap_tol = 0.1) {
  int n[3] = {0, 0, 0};
  for (const auto& g : groups)
    if (g.size() > 0) { for (int k = 0; k < 3; k++) n[k] = g.A[k][0].rows; break; }
  const std::vector<TuckerSumStack> st = tucker_sum_stacks(groups);
  return round_tucker_sum_stacks(st, n, ranks, oversampling, seed, gap_tol);
}

inline TuckerTensor3D round_tucker_sum_stacks(const std::vector<TuckerSumStack>& st,
                                              const int n[3], const int ranks[3],
                                              int oversampling, uint64_t seed,
                                              double gap_tol) {
  int sketch[3] = {ranks[0] + oversampling, ranks[1] + oversampling,
                   ranks[2] + oversampling};
  /* DLRA_ROUND_EXACT=1: sketch the full dimension, so the projection is the
   * identity and the sum is formed exactly; what remains is the deterministic
   * truncation.  A diagnostic switch (cost O(n^3) per term), used to test
   * whether a behaviour comes from the randomized sketch. */
  static const bool round_exact = [] {
    const char* e = std::getenv("DLRA_ROUND_EXACT");
    return e && std::atoi(e) != 0;
  }();
  if (round_exact)
    for (int k = 0; k < 3; k++) sketch[k] = n[k];
  /* A failed width check is answered by a projected power step at the same
   * width (tucker_sum_power_step), at most twice (round_retry_power(), the
   * default since 2026-12-13; DLRA_ROUND_RETRY=double restores the fresh
   * sketch of twice the width).  DLRA_ROUND_POWER=1 (experimental): one
   * projected power step on every sum, before the check. */
  const bool retry_power = round_retry_power();
  static const bool power_always = [] {
    const char* e = std::getenv("DLRA_ROUND_POWER");
    return e && std::atoi(e) != 0;
  }();
  double est[3];
  DenseMat Yp[3];
  RoundProfile& rp = g_round_profile();
  if (rp.enabled) rp.calls[rp.site]++;
  TuckerTensor3D T = project_tucker_sum_stacks(st, n, sketch, seed, est, 8,
                                               (retry_power || power_always) ? Yp : nullptr);
  if (round_exact) {
    RoundPhaseTimer pt(RoundProfile::TRUNC);
    return truncate_small_core_gram(T, ranks, nullptr);
  }
  if (power_always) tucker_sum_power_step(st, T, Yp, est);
  std::vector<double> ev[3];
  DenseMat V0;
  auto narrow = [&]() {
    RoundPhaseTimer pt(RoundProfile::GUARD);
    for (int k = 0; k < 3; k++) core_mode_gram_eig(T.core, T.r, k, ev[k], k == 0 ? &V0 : nullptr);
    return sketch_too_narrow_sq(T, ev, ranks, est, gap_tol);
  };
  for (int retry = 0; retry < 2 && narrow(); retry++) {
    if (rp.enabled) rp.retries[rp.site]++;
    if (retry_power) {
      tucker_sum_power_step(st, T, Yp, est);
      V0 = DenseMat();
      continue;
    }
    for (int k = 0; k < 3; k++) sketch[k] = std::min(2 * sketch[k], T.n[k]);
    T = project_tucker_sum_stacks(st, n, sketch, seed + 0xA5A5A5A5ull * (retry + 1), est);
    V0 = DenseMat();
  }
  RoundPhaseTimer pt(RoundProfile::TRUNC);
  return truncate_small_core_gram(T, ranks, nullptr);
}

/* Rank-adaptive rounding T_tau of a stacked sum (2026-12-02), the rounding of
 * the rank-adaptive variant (PERKIntegrator::adapt_tol).  Per mode, the
 * smallest rank s_k in [r_min, cap_k] with
 *     sum_{j >= s_k} sigma_j^2 + e_k^2  <  tol^2 (sum_j sigma_j^2 + e_k^2),
 * the energy criterion of truncate_adaptive_energy on the mode-k singular
 * values sigma_j of the projected sum, with the probe estimate e_k of the
 * energy the sketch missed counted in the tail.  The sketch of mode k starts
 * at width start_k + oversampling; when the selected rank exceeds start_k
 * (the margin is used up) or the criterion cannot be met inside the sketch,
 * that width is doubled, up to cap_k + oversampling, so the accepted rank
 * never relies on the oversampling columns. */
inline TuckerTensor3D round_tucker_sum_stacks_energy(const std::vector<TuckerSumStack>& st,
                                                     const int n[3], double tol, int r_min,
                                                     const int cap[3], const int start[3],
                                                     int oversampling, uint64_t seed) {
  int t[3], sketch[3];
  for (int k = 0; k < 3; k++) {
    t[k] = std::max(1, std::min(cap[k], start[k]));
    sketch[k] = std::min(n[k], t[k] + oversampling);
  }
  RoundProfile& rp = g_round_profile();
  if (rp.enabled) rp.calls[rp.site]++;
  double est[3];
  TuckerTensor3D T = project_tucker_sum_stacks(st, n, sketch, seed, est);
  int keep[3];
  for (int pass = 0;; pass++) {
    bool widen = false;
    {
      RoundPhaseTimer pt(RoundProfile::GUARD);
      for (int k = 0; k < 3; k++) {
        std::vector<double> ev;
        core_mode_gram_eig(T.core, T.r, k, ev, nullptr);
        const int m = T.r[k];
        const double miss = est[k] * est[k];
        double all2 = miss;
        for (double e : ev) all2 += e;
        int s = m;
        bool met = false;
        if (all2 <= 0.0) {
          s = std::min(r_min, m);
          met = true;
        } else {
          const double thr = tol * tol * all2;
          double tail = miss;
          if (tail < thr) {
            met = true;
            for (int j = m - 1; j >= 1; j--) {
              if (tail + ev[j] < thr) { tail += ev[j]; s = j; }
              else break;
            }
          }
        }
        s = std::max(s, std::min(r_min, m));
        s = std::min(s, std::min(cap[k], m));
        keep[k] = std::max(1, s);
        const bool room = sketch[k] < n[k] && t[k] < cap[k];
        if (room && (!met || keep[k] > t[k])) {
          t[k] = std::min(cap[k], 2 * t[k]);
          widen = true;
        }
      }
    }
    if (!widen || pass >= 8) break;
    if (rp.enabled) rp.retries[rp.site]++;
    for (int k = 0; k < 3; k++) sketch[k] = std::min(n[k], t[k] + oversampling);
    T = project_tucker_sum_stacks(st, n, sketch, seed + 0xA5A5A5A5ull * (pass + 1), est);
  }
  RoundPhaseTimer pt(RoundProfile::TRUNC);
  return truncate_small_core_gram(T, keep, nullptr);
}

/* Round S by the energy criterion of truncate_adaptive_energy (tol, r_min,
 * r_max); the sketch is sized for the cap, so r_max must be given. */
inline TuckerTensor3D round_tucker_sum_energy(const std::vector<TuckerSumGroup>& groups,
                                              double tol, int r_min, int r_max,
                                              int oversampling = 20,
                                              uint64_t seed = 0x5EEDu) {
  assert(r_max > 0);
  int sketch[3] = {r_max + oversampling, r_max + oversampling, r_max + oversampling};
  const int cap[3] = {r_max, r_max, r_max};
  double est[3];
  TuckerTensor3D T = project_tucker_sum(groups, sketch, seed, est);
  for (int retry = 0; retry < 2 && sketch_too_narrow(T, cap, est); retry++) {
    for (int k = 0; k < 3; k++) sketch[k] = std::min(2 * sketch[k], T.n[k]);
    T = project_tucker_sum(groups, sketch, seed + 0xA5A5A5A5ull * (retry + 1), est);
  }
  return T.truncate_adaptive_energy(tol, r_min, r_max);
}

/*============================================================================
 * ARCHIVED: Combined rel+abs truncation.
 * Investigated but found to be either too aggressive (same tol for both)
 * or requiring problem-specific tol_abs tuning. Energy-based truncation
 * is preferred. Define DLRA_ARCHIVE_COMBINED to enable.
 *============================================================================*/
#ifdef DLRA_ARCHIVE_COMBINED
/* See truncate_adaptive_combined and step_momentum_D_combined in
   dlra_adaptive.h for the full implementation. */
#endif

#endif /* TUCKER_H */
