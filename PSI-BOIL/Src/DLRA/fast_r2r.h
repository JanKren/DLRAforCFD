/*============================================================================
 * fast_r2r.h -- orthonormal sine and cosine transforms of Tucker factors.
 *
 * On a uniform grid, every one-dimensional operator the DLRA applies to a
 * factor is diagonalized by one of three orthonormal transforms with known
 * eigenvalues:
 *
 *   DST1  (n points)  rows  sqrt(2/(n+1)) sin(pi (k+1)(j+1)/(n+1))
 *         Laplacian (1/h^2) tridiag(1,-2,1), Dirichlet at the neighbouring
 *         nodes: face-centred velocity normal to the walls, the MAC gradient
 *         target of the fused correction;
 *   DST2  (n points)  rows ~ sin(pi (k+1)(j+1/2)/n)
 *         end diagonals -3/h^2 (reflected ghost, Dirichlet at the cell faces):
 *         cell-centred velocity tangential to the walls, cell-centred scalar;
 *   DCT2  (n points)  rows ~ cos(pi k (j+1/2)/n)
 *         end diagonals -1/h^2 (homogeneous Neumann): the pressure.
 *
 * The eigenvalues are -(4/h^2) sin^2(theta_k/2) with theta_k = pi(k+1)/(n+1),
 * pi(k+1)/n and pi k/n.  Applied with FFTW r2r transforms, a factor N x r costs
 * O(N r log N) instead of O(N^2 r) for the dense eigenvector matrix, with no
 * N x N storage and no O(N^3) eigendecomposition at set-up.
 *
 * forward(T, U) returns T U, backward(T, W) returns T^T W, with T orthonormal
 * (T T^T = I) and its row k the eigenvector of eigenvalue lam[k].  Without
 * FFTW (DLRA_WITH_FFTW undefined) or with DLRA_FAST_TRANSFORMS=0 the callers
 * keep their dense matrices.
 *============================================================================*/
#pragma once
#include "tucker.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>
#include <vector>
#ifdef DLRA_WITH_FFTW
#include "fftw_decls.h"
#endif

enum class R2RKind { None, DST1, DST2, DCT2 };

/* DLRA_FAST_TRANSFORMS=0 forces the dense eigenvector matrices (A/B checks). */
inline bool dlra_fast_transforms() {
#ifdef DLRA_WITH_FFTW
  static const bool on = [] {
    const char* e = std::getenv("DLRA_FAST_TRANSFORMS");
    return !(e && std::atoi(e) == 0);
  }();
  return on;
#else
  return false;
#endif
}

/* A tridiagonal 1D operator by its bands (sub-, main and super-diagonal). */
struct Tridiag {
  std::vector<double> lo, di, up;
  int n() const { return (int)di.size(); }
  static Tridiag from_dense(const DenseMat& D) {
    Tridiag T;
    const int n = D.rows;
    T.di.resize(n);
    T.lo.assign(n > 0 ? n - 1 : 0, 0.0);
    T.up.assign(n > 0 ? n - 1 : 0, 0.0);
    for (int i = 0; i < n; i++) {
      T.di[i] = D(i, i);
      if (i + 1 < n) { T.lo[i] = D(i + 1, i); T.up[i] = D(i, i + 1); }
    }
    return T;
  }
  DenseMat dense() const {
    const int n = this->n();
    DenseMat D(n, n);
    for (int i = 0; i < n; i++) {
      D(i, i) = di[i];
      if (i + 1 < n) { D(i + 1, i) = lo[i]; D(i, i + 1) = up[i]; }
    }
    return D;
  }
  static bool is_tridiagonal(const DenseMat& D) {
    for (int j = 0; j < D.cols; j++)
      for (int i = 0; i < D.rows; i++)
        if ((i - j > 1 || j - i > 1) && D(i, j) != 0.0) return false;
    return true;
  }
};

/* Classify the bands a * tridiag(1, -2, 1) with end diagonals c*a, as below. */
inline R2RKind detect_laplacian_kind_bands(const Tridiag& T, double* a_out = nullptr,
                                           double tol = 1e-12) {
  const int n = T.n();
  if (n < 2) return R2RKind::None;
  const double a = T.up[0];
  if (!(a > 0.0)) return R2RKind::None;
  for (int i = 0; i + 1 < n; i++)
    if (std::fabs(T.up[i] - a) > tol * a || std::fabs(T.lo[i] - a) > tol * a) return R2RKind::None;
  for (int i = 1; i + 1 < n; i++)
    if (std::fabs(T.di[i] + 2.0 * a) > tol * a) return R2RKind::None;
  const double c0 = T.di[0] / a, c1 = T.di[n - 1] / a;
  auto is = [&](double c, double v) { return std::fabs(c - v) <= tol * 4.0; };
  if (a_out) *a_out = a;
  if (is(c0, -2.0) && is(c1, -2.0)) return R2RKind::DST1;
  if (is(c0, -3.0) && is(c1, -3.0)) return R2RKind::DST2;
  if (is(c0, -1.0) && is(c1, -1.0)) return R2RKind::DCT2;
  return R2RKind::None;
}

/* Classify a 1D Laplacian a * tridiag(1, -2, 1) with end diagonals c*a,
 * c = -2 (DST1), -3 (DST2) or -1 (DCT2).  Anything else -> None. */
inline R2RKind detect_laplacian_kind(const DenseMat& D, double* a_out = nullptr,
                                     double tol = 1e-12) {
  const int n = D.rows;
  if (n < 2 || D.cols != n) return R2RKind::None;
  const double a = D(0, 1);
  if (!(a > 0.0)) return R2RKind::None;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      const int d = i - j;
      if (d > 1 || d < -1) { if (D(i, j) != 0.0) return R2RKind::None; }
      else if (d != 0) { if (std::fabs(D(i, j) - a) > tol * a) return R2RKind::None; }
      else if (i > 0 && i < n - 1 && std::fabs(D(i, i) + 2.0 * a) > tol * a)
        return R2RKind::None;
    }
  const double c0 = D(0, 0) / a, c1 = D(n - 1, n - 1) / a;
  auto is = [&](double c, double v) { return std::fabs(c - v) <= tol * 4.0; };
  if (a_out) *a_out = a;
  if (is(c0, -2.0) && is(c1, -2.0)) return R2RKind::DST1;
  if (is(c0, -3.0) && is(c1, -3.0)) return R2RKind::DST2;
  if (is(c0, -1.0) && is(c1, -1.0)) return R2RKind::DCT2;
  return R2RKind::None;
}

/* Eigenvalues of the classified Laplacian (off-diagonal a = 1/h^2), in the
 * row order of the transform. */
inline std::vector<double> laplacian_eigenvalues(R2RKind kind, int n, double a) {
  std::vector<double> lam(n);
  for (int k = 0; k < n; k++) {
    const double th = (kind == R2RKind::DST1) ? M_PI * (k + 1) / (n + 1)
                    : (kind == R2RKind::DST2) ? M_PI * (k + 1) / n
                                              : M_PI * k / n;
    const double s = std::sin(0.5 * th);
    lam[k] = -4.0 * a * s * s;
  }
  return lam;
}

class FastR2R {
 public:
  static bool available() { return dlra_fast_transforms(); }

#ifdef DLRA_WITH_FFTW
  /* out = T in (column by column) */
  static void forward(R2RKind kind, const DenseMat& in, DenseMat& out) {
    const int n = in.rows, m = in.cols;
    out = in;
    if (n == 0 || m == 0) return;
    const int fk = (kind == R2RKind::DST1) ? FFTW_RODFT00
                 : (kind == R2RKind::DST2) ? FFTW_RODFT10 : FFTW_REDFT10;
    fftw_plan p = plan(fk, n);
    for (int j = 0; j < m; j++) {
      double* col = out.ptr() + (size_t)j * n;
      fftw_execute_r2r(p, col, col);
    }
    std::vector<double> d = row_scale(kind, n);
    for (int j = 0; j < m; j++) {
      double* col = out.ptr() + (size_t)j * n;
      for (int i = 0; i < n; i++) col[i] *= d[i];
    }
  }

  /* out = T^T in (column by column) */
  static void backward(R2RKind kind, const DenseMat& in, DenseMat& out) {
    if (kind == R2RKind::DST1) { forward(kind, in, out); return; }   /* T = T^T */
    const int n = in.rows, m = in.cols;
    out = in;
    if (n == 0 || m == 0) return;
    /* T^T y = F^T (d o y);  F^T X = RODFT01 / REDFT01 of X with the entry of
     * the half-weighted row (last for DST2, first for DCT2) doubled. */
    std::vector<double> d = row_scale(kind, n);
    if (kind == R2RKind::DST2) d[n - 1] *= 2.0; else d[0] *= 2.0;
    const int fk = (kind == R2RKind::DST2) ? FFTW_RODFT01 : FFTW_REDFT01;
    fftw_plan p = plan(fk, n);
    for (int j = 0; j < m; j++) {
      double* col = out.ptr() + (size_t)j * n;
      for (int i = 0; i < n; i++) col[i] *= d[i];
      fftw_execute_r2r(p, col, col);
    }
  }
#else
  static void forward(R2RKind, const DenseMat&, DenseMat&) { std::abort(); }
  static void backward(R2RKind, const DenseMat&, DenseMat&) { std::abort(); }
#endif

  /* Dense T (validation and the full-grid reference paths). */
  static DenseMat dense(R2RKind kind, int n) {
    DenseMat T(n, n);
    for (int k = 0; k < n; k++)
      for (int j = 0; j < n; j++) {
        double v;
        if (kind == R2RKind::DST1)
          v = std::sqrt(2.0 / (n + 1)) * std::sin(M_PI * (k + 1) * (j + 1) / (n + 1));
        else if (kind == R2RKind::DST2)
          v = std::sqrt((k == n - 1 ? 1.0 : 2.0) / n) * std::sin(M_PI * (k + 1) * (j + 0.5) / n);
        else
          v = std::sqrt((k == 0 ? 1.0 : 2.0) / n) * std::cos(M_PI * k * (j + 0.5) / n);
        T(k, j) = v;
      }
    return T;
  }

 private:
  /* Row scaling d with T = diag(d) F, F the unnormalized FFTW transform. */
  static std::vector<double> row_scale(R2RKind kind, int n) {
    std::vector<double> d(n);
    if (kind == R2RKind::DST1) {
      const double s = 1.0 / std::sqrt(2.0 * (n + 1));
      for (int i = 0; i < n; i++) d[i] = s;
    } else {
      const double s = 1.0 / std::sqrt(2.0 * n), s_half = 1.0 / std::sqrt(4.0 * n);
      for (int i = 0; i < n; i++) d[i] = s;
      if (kind == R2RKind::DST2) d[n - 1] = s_half; else d[0] = s_half;
    }
    return d;
  }

#ifdef DLRA_WITH_FFTW
  /* In-place, unaligned 1D plans, created once per (kind, n) and kept. */
  static fftw_plan plan(int fk, int n) {
    static std::map<std::pair<int, int>, std::pair<fftw_plan, double*>> cache;
    auto key = std::make_pair(fk, n);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second.first;
    double* buf = static_cast<double*>(fftw_malloc(sizeof(double) * (size_t)n));
    fftw_plan p = fftw_plan_r2r_1d(n, buf, buf, (fftw_r2r_kind)fk,
                                   FFTW_ESTIMATE | FFTW_UNALIGNED);
    if (!p) std::abort();
    cache.emplace(key, std::make_pair(p, buf));
    return p;
  }
#endif
};
