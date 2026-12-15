/*============================================================================
 * fine_start.h -- fine-grid continuation without fine-grid arrays
 *
 * Helpers of the `akfine` mode of benchmark_dlra (2026-12-03), which starts
 * the DLRA on a grid beyond the FOM's reach from a coarse steady field:
 *   prolong_factor      spectral prolongation of the columns of a Tucker
 *                       factor between cavity grids, the 1D form of
 *                       mac_interpolate_component (sine-series zero padding),
 *                       so prolonging the three factors of a Tucker tensor
 *                       equals interpolating the tensor;
 *   prolong_component   the same for a MAC velocity component, then QR of the
 *                       new factors absorbed into the core;
 *   tucker_fiber        one fiber of a Tucker tensor, O(r^3 + n r);
 *   mac_kinetic_energy  FOMSolver::kinetic_energy (cell-centre averages of
 *                       the faces, wall faces zero), from the factors;
 *   write_tucker        binary record of a Tucker tensor.
 * None of them forms an array of the size of the grid.  Requires FFTW
 * (DLRA_WITH_FFTW).
 *============================================================================*/
#pragma once
#include <cmath>
#include <cstdio>
#include <vector>
#include "fftw_r2r.h"
#include "tucker.h"

/* Columns of U, sampled on the coarse grid of Ns cells per direction, onto
 * the grid of Nd cells.  same = 1: the component's own direction (its
 * Ns-1 interior faces, sine series sin(pi m x) sampled by DST-I); same = 0:
 * the Ns cell centres (DST-II forward, DST-III back).  The coefficient
 * scaling is that of mac_interpolate_component. */
inline DenseMat prolong_factor(int same, int Ns, int Nd, const DenseMat& U) {
  const int ds = Ns - same, dd = Nd - same, r = U.cols;
  DenseMat out(dd, r);
  if (r == 0) return out;
  std::vector<double> f(dd, 0.0);
  for (int k = 0; k < std::min(ds, dd); k++) {
    const int m = k + 1;
    double from = 1.0 / Ns, to = 0.5;
    if (!same && m == Ns) from = 0.5 / Ns;
    if (!same && m == Nd) to = 1.0;
    f[k] = from * to;
  }
  double* a = static_cast<double*>(fftw_malloc(sizeof(double) * (size_t)ds));
  double* b = static_cast<double*>(fftw_malloc(sizeof(double) * (size_t)dd));
  fftw_plan pf = fftw_plan_r2r_1d(ds, a, a, same ? FFTW_RODFT00 : FFTW_RODFT10,
                                  FFTW_ESTIMATE);
  fftw_plan pb = fftw_plan_r2r_1d(dd, b, b, same ? FFTW_RODFT00 : FFTW_RODFT01,
                                  FFTW_ESTIMATE);
  for (int j = 0; j < r; j++) {
    for (int i = 0; i < ds; i++) a[i] = U.data[i + (size_t)j * ds];
    fftw_execute_r2r(pf, a, a);
    for (int k = 0; k < dd; k++) b[k] = (k < ds) ? a[k] * f[k] : 0.0;
    fftw_execute_r2r(pb, b, b);
    for (int i = 0; i < dd; i++) out.data[i + (size_t)j * dd] = b[i];
  }
  fftw_destroy_plan(pf);
  fftw_destroy_plan(pb);
  fftw_free(a);
  fftw_free(b);
  return out;
}

/* MAC velocity component c (0 = u on x-faces, ...) of a Tucker tensor on the
 * Ns grid, prolonged to the Nd grid; the factors are re-orthonormalized. */
inline TuckerTensor3D prolong_component(int c, int Ns, int Nd, const TuckerTensor3D& T) {
  TuckerTensor3D out = T;
  for (int d = 0; d < 3; d++) {
    out.U[d] = prolong_factor(d == c ? 1 : 0, Ns, Nd, T.U[d]);
    out.n[d] = Nd - (d == c ? 1 : 0);
  }
  out.reorthogonalize();
  return out;
}

/* The fiber of T along `mode` at the indices i1, i2 of the two other modes
 * (in increasing mode order): U_mode * (C x_other1 U(i1,:) x_other2 U(i2,:)). */
inline std::vector<double> tucker_fiber(const TuckerTensor3D& T, int mode, int i1, int i2) {
  const int o1 = (mode == 0) ? 1 : 0, o2 = (mode == 2) ? 1 : 2;
  std::vector<double> m(T.r[mode], 0.0);
  for (int a = 0; a < T.r[0]; a++)
    for (int b = 0; b < T.r[1]; b++)
      for (int c = 0; c < T.r[2]; c++) {
        const int idx[3] = {a, b, c};
        const double w = T.U[o1](i1, idx[o1]) * T.U[o2](i2, idx[o2]);
        m[idx[mode]] += T.C(a, b, c) * w;
      }
  const int n = T.n[mode];
  std::vector<double> fib(n, 0.0);
  for (int q = 0; q < T.r[mode]; q++)
    for (int i = 0; i < n; i++) fib[i] += T.U[mode](i, q) * m[q];
  return fib;
}

/* ||T||_F^2 with the mode-`avg` factor replaced by the cell-centre average of
 * the faces (wall faces zero) when avg >= 0; general factors (no
 * orthonormality assumed): sum C C' G0 G1 G2 with G_k = A_k^T A_k. */
inline double tucker_sq_norm_avg(const TuckerTensor3D& T, int avg) {
  DenseMat G[3];
  for (int k = 0; k < 3; k++) {
    const int n = T.n[k], r = T.r[k];
    DenseMat A;
    if (k == avg) {
      A = DenseMat(n + 1, r);
      for (int q = 0; q < r; q++)
        for (int i = 0; i <= n; i++) {
          const double lo = (i >= 1) ? T.U[k](i - 1, q) : 0.0;
          const double hi = (i < n) ? T.U[k](i, q) : 0.0;
          A(i, q) = 0.5 * (lo + hi);
        }
    } else {
      A = T.U[k];
    }
    G[k] = DenseMat(r, r);
    for (int p = 0; p < r; p++)
      for (int q = 0; q < r; q++) {
        double s = 0.0;
        for (int i = 0; i < A.rows; i++) s += A(i, p) * A(i, q);
        G[k](p, q) = s;
      }
  }
  double s = 0.0;
  const int r0 = T.r[0], r1 = T.r[1], r2 = T.r[2];
  /* M = C x0 G0 x1 G1 x2 G2, then <C, M> */
  std::vector<double> t1(T.core.size()), t2(T.core.size());
  for (int a = 0; a < r0; a++) for (int b = 0; b < r1; b++) for (int c = 0; c < r2; c++) {
    double v = 0.0;
    for (int a2 = 0; a2 < r0; a2++) v += G[0](a, a2) * T.C(a2, b, c);
    t1[a + r0 * (b + r1 * c)] = v;
  }
  for (int a = 0; a < r0; a++) for (int b = 0; b < r1; b++) for (int c = 0; c < r2; c++) {
    double v = 0.0;
    for (int b2 = 0; b2 < r1; b2++) v += G[1](b, b2) * t1[a + r0 * (b2 + r1 * c)];
    t2[a + r0 * (b + r1 * c)] = v;
  }
  for (int a = 0; a < r0; a++) for (int b = 0; b < r1; b++) for (int c = 0; c < r2; c++) {
    double v = 0.0;
    for (int c2 = 0; c2 < r2; c2++) v += G[2](c, c2) * t2[a + r0 * (b + r1 * c2)];
    s += T.C(a, b, c) * v;
  }
  return s;
}

/* FOMSolver::kinetic_energy of the MAC velocity (u, v, w), h the spacing. */
inline double mac_kinetic_energy(const TuckerTensor3D Y[3], double h) {
  double s = 0.0;
  for (int c = 0; c < 3; c++) s += tucker_sq_norm_avg(Y[c], c);
  return 0.5 * s * h * h * h;
}

/* Binary record: int n[3], int r[3], core (r0 r1 r2, column-major), then the
 * factors U0, U1, U2 (column-major). */
inline void write_tucker(FILE* f, const TuckerTensor3D& T) {
  fwrite(T.n, sizeof(int), 3, f);
  fwrite(T.r, sizeof(int), 3, f);
  fwrite(T.core.data(), sizeof(double), T.core.size(), f);
  for (int k = 0; k < 3; k++) fwrite(T.U[k].data.data(), sizeof(double), T.U[k].data.size(), f);
}
