/*============================================================================
 * test_convection_fibers.cpp — fibre sampling of the V-DEIM projection and
 * the orthogonal projection of a Tucker forcing from its factors
 *============================================================================
 *
 * 1. Values.  DLRAMomentum::conv_cross / conv_fibers (dlra_ns.h) evaluate the
 *    convection at an index cross product and on whole fibres, from Tucker
 *    factors only.  For random full-rank fields on non-cubic grids with
 *    unequal spacings, they must reproduce the dense evaluation
 *    (eval_convection_full, itself guarded against the FOM stencil by
 *    test_convection_slices) to round-off, at index sets that include the
 *    wall-adjacent cells, with the lid datum exact and projected.
 *
 * 2. Projection.  ObliqueTuckerProjector::project_tucker_interpolatory_points
 *    (fibres) and project_tucker_interpolatory (DEIM slices) read the same
 *    entries of Z and share vdeim_assemble, so on a low-rank velocity state
 *    they must give the same P_Y[G(Y)] to round-off.
 *
 * 3. Forcing.  project_tucker_orthogonal_factored (from the Tucker factors of
 *    F) must equal project_tucker_orthogonal_dense (the Dirac-Frenkel
 *    projector of the dense F, validated against the Python toolbox in
 *    test_dirac_frenkel), lie in the tangent space and be idempotent.
 *============================================================================*/
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>
#include "dlra_ns.h"

static std::mt19937 gen(20261201);

static double rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); i++) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
  return std::sqrt(d / (n + 1e-300));
}

static TuckerTensor3D random_tucker(int n0, int n1, int n2, int r0, int r1, int r2) {
  std::normal_distribution<double> N01(0.0, 1.0);
  TuckerTensor3D T(n0, n1, n2, r0, r1, r2);
  for (double& x : T.core) x = N01(gen);
  for (int k = 0; k < 3; k++) {
    for (double& x : T.U[k].data) x = N01(gen);
    DenseMat Q, R;
    T.U[k].qr(Q, R);
    T.U[k] = Q;
  }
  return T;
}

static std::vector<double> full(const TuckerTensor3D& T) {
  std::vector<double> f((size_t)T.n[0] * T.n[1] * T.n[2]);
  T.to_full(f.data());
  return f;
}

/* index set of size m in [0, n) that always contains 0 and n-1 */
static std::vector<int> index_set(int n, int m) {
  std::vector<int> all(n);
  for (int i = 0; i < n; i++) all[i] = i;
  std::shuffle(all.begin() + 1, all.end() - 1, gen);
  std::vector<int> s = {0, n - 1};
  for (int i = 1; i < n - 1 && (int)s.size() < m; i++) s.push_back(all[i]);
  return s;
}

/* ---------------------------------------------------------------- 1. values */
static int test_values(int nx, int ny, int nz, double dx, double dy, double dz, bool lid_exact) {
  setenv("DLRA_LID_EXACT", lid_exact ? "1" : "0", 1);
  DLRAMomentum dlra;
  dlra.init(nx, ny, nz, dx, dy, dz, 3.7e-3, 1e-3, 2, 2, 2, 1.3);
  const int dims[3][3] = {{nx - 1, ny, nz}, {nx, ny - 1, nz}, {nx, ny, nz - 1}};
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  TuckerTensor3D Y[3];
  for (int c = 0; c < 3; c++) {
    const int* n = dims[c];
    std::vector<double> f((size_t)n[0] * n[1] * n[2]);
    for (double& x : f) x = U(gen);
    Y[c] = TuckerTensor3D::hosvd(f.data(), n[0], n[1], n[2], n[0], n[1], n[2]);
  }
  int fails = 0;
  for (int c = 0; c < 3; c++) {
    const int* n = dims[c];
    std::vector<double> dense((size_t)n[0] * n[1] * n[2]);
    /* the dense evaluation adds the lid forcing for the projected datum
     * (DLRA_LID_EXACT=0), as the slices and the samplers do */
    dlra.eval_convection_full(c, Y, dense.data());
    auto at = [&](int i, int j, int k) { return dense[((size_t)i * n[1] + j) * n[2] + k]; };

    /* cross product */
    std::vector<int> I[3];
    for (int d = 0; d < 3; d++) I[d] = index_set(n[d], std::min(n[d], 5));
    std::vector<double> got(I[0].size() * I[1].size() * I[2].size()), want(got.size());
    dlra.eval_convection_cross(c, Y, I[0], I[1], I[2], got.data());
    for (size_t a2 = 0; a2 < I[2].size(); a2++)
      for (size_t a1 = 0; a1 < I[1].size(); a1++)
        for (size_t a0 = 0; a0 < I[0].size(); a0++)
          want[a0 + I[0].size() * (a1 + I[1].size() * a2)] = at(I[0][a0], I[1][a1], I[2][a2]);
    double e_cross = rel_diff(got, want);

    /* fibres along every mode, at pairs that include the corners */
    double e_fib[3];
    for (int k = 0; k < 3; k++) {
      const int A = (k == 0) ? 1 : 0, B = (k == 2) ? 1 : 2;
      std::vector<int> jA, jB;
      std::vector<int> sA = index_set(n[A], std::min(n[A], 4)), sB = index_set(n[B], std::min(n[B], 4));
      for (int a : sA) for (int b : sB) { jA.push_back(a); jB.push_back(b); }
      const int np = (int)jA.size();
      std::vector<double> gf((size_t)n[k] * np), wf(gf.size());
      dlra.eval_convection_fibers(c, Y, k, np, jA.data(), jB.data(), gf.data());
      for (int j = 0; j < np; j++)
        for (int t = 0; t < n[k]; t++) {
          int ijk[3];
          ijk[k] = t; ijk[A] = jA[j]; ijk[B] = jB[j];
          wf[(size_t)n[k] * j + t] = at(ijk[0], ijk[1], ijk[2]);
        }
      e_fib[k] = rel_diff(gf, wf);
    }
    bool ok = e_cross < 1e-13 && e_fib[0] < 1e-13 && e_fib[1] < 1e-13 && e_fib[2] < 1e-13;
    printf("  (%2d,%2d,%2d) %c lid %-9s: cross %.1e  fibres mode0 %.1e mode1 %.1e mode2 %.1e  %s\n",
           nx, ny, nz, "uvw"[c], lid_exact ? "exact" : "projected", e_cross,
           e_fib[0], e_fib[1], e_fib[2], ok ? "PASS" : "FAIL");
    fails += !ok;
  }
  unsetenv("DLRA_LID_EXACT");
  return fails;
}

/* ------------------------------------------------------------ 2. projection */
static int test_projection(int nx, int ny, int nz, int r) {
  const double h = 1.0 / nx;
  DLRAMomentum dlra;
  dlra.init(nx, ny, nz, h, h, h, 1e-2, 1e-3, r, r, r, 1.0);
  const int dims[3][3] = {{nx - 1, ny, nz}, {nx, ny - 1, nz}, {nx, ny, nz - 1}};
  TuckerTensor3D Y[3];
  for (int c = 0; c < 3; c++)
    Y[c] = random_tucker(dims[c][0], dims[c][1], dims[c][2], r, r, r);
  int fails = 0;
  for (int c = 0; c < 3; c++) {
    const int* n = dims[c];
    ObliqueTuckerProjector P;
    DenseMat Uf[3] = {Y[c].U[0], Y[c].U[1], Y[c].U[2]};
    P.build(Uf);
    auto slice_cb = [&](int mode, int idx, double* sl) {
      if (c == 0) dlra.eval_convection_slice_u(Y, mode, idx, sl);
      else if (c == 1) dlra.eval_convection_slice_v(Y, mode, idx, sl);
      else dlra.eval_convection_slice_w(Y, mode, idx, sl);
    };
    TuckerTensor3D Ps = P.project_tucker_interpolatory(Y[c], slice_cb, n[0], n[1], n[2], 2 * r, 2 * r, 2 * r);
    ObliqueTuckerProjector::PointSampler smp;
    smp.cross = [&](const std::vector<int>& I0, const std::vector<int>& I1,
                    const std::vector<int>& I2, double* out) {
      dlra.eval_convection_cross(c, Y, I0, I1, I2, out);
    };
    smp.fibers = [&](int k, int np, const int* jA, const int* jB, double* out) {
      dlra.eval_convection_fibers(c, Y, k, np, jA, jB, out);
    };
    TuckerTensor3D Pf = P.project_tucker_interpolatory_points(Y[c], smp, n[0], n[1], n[2], 2 * r, 2 * r, 2 * r);
    double e = rel_diff(full(Pf), full(Ps));
    bool ok = e < 1e-12;
    printf("  (%2d,%2d,%2d) r=%d %c: |P_fibres - P_slices| / |P_slices| %.1e  %s\n",
           nx, ny, nz, r, "uvw"[c], e, ok ? "PASS" : "FAIL");
    fails += !ok;
  }
  return fails;
}

/* --------------------------------------------------------------- 3. forcing */
static int test_forcing(int n0, int n1, int n2, int r, int s) {
  TuckerTensor3D Y = random_tucker(n0, n1, n2, r, r + 1, r - 1);
  TuckerTensor3D F = random_tucker(n0, n1, n2, s, s, s + 1);
  const int t0 = 2 * Y.r[0], t1 = 2 * Y.r[1], t2 = 2 * Y.r[2];
  std::vector<double> Ff = full(F);
  TuckerTensor3D Pd = ObliqueTuckerProjector::project_tucker_orthogonal_dense(Y, Ff.data(), n0, n1, n2, t0, t1, t2);
  TuckerTensor3D Pf = ObliqueTuckerProjector::project_tucker_orthogonal_factored(Y, F, t0, t1, t2);
  std::vector<double> pd = full(Pd), pf = full(Pf);
  double e_eq = rel_diff(pf, pd);
  /* range: P_dense applied to the factored result returns it */
  TuckerTensor3D PPf = ObliqueTuckerProjector::project_tucker_orthogonal_dense(Y, pf.data(), n0, n1, n2, t0, t1, t2);
  double e_range = rel_diff(full(PPf), pf);
  /* idempotence of the factored map */
  TuckerTensor3D PfPf = ObliqueTuckerProjector::project_tucker_orthogonal_factored(Y, Pf, t0, t1, t2);
  double e_idem = rel_diff(full(PfPf), pf);
  /* the sum with another tangent vector has rank <= 2r: truncation exact */
  TuckerTensor3D G = ObliqueTuckerProjector::project_tucker_orthogonal_factored(
      Y, random_tucker(n0, n1, n2, s + 2, s, s), t0, t1, t2);
  TuckerTensor3D Sum = G.add(Pf);
  std::vector<double> sum_full = full(Sum);
  double e_trunc = rel_diff(full(Sum.truncate(t0, t1, t2)), sum_full);
  bool ok = e_eq < 1e-12 && e_range < 1e-12 && e_idem < 1e-12 && e_trunc < 1e-12;
  printf("  (%2d,%2d,%2d) r=(%d,%d,%d) s=%d: factored vs dense %.1e  range %.1e  idempotent %.1e"
         "  2r-truncation of a tangent sum %.1e  %s\n",
         n0, n1, n2, Y.r[0], Y.r[1], Y.r[2], s, e_eq, e_range, e_idem, e_trunc, ok ? "PASS" : "FAIL");
  return !ok;
}

int main() {
  int fails = 0;
  printf("1. convection at index cross products and on fibres vs the dense stencil\n");
  fails += test_values(7, 9, 6, 0.13, 0.11, 0.17, true);
  fails += test_values(12, 10, 11, 0.09, 0.1, 0.08, false);
  fails += test_values(5, 6, 4, 0.2, 0.15, 0.25, true);
  printf("2. V-DEIM projection: fibre sampling vs DEIM slices\n");
  fails += test_projection(14, 12, 16, 4);
  fails += test_projection(24, 24, 24, 6);
  printf("3. orthogonal tangent projection of a Tucker forcing from its factors\n");
  fails += test_forcing(13, 11, 15, 4, 3);
  fails += test_forcing(20, 17, 18, 5, 5);
  fails += test_forcing(9, 10, 8, 3, 6);
  printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
  return fails != 0;
}
