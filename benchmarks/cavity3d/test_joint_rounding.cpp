/*============================================================================
 * test_joint_rounding.cpp — p' and the fused correction from one shared sketch
 *============================================================================
 *
 * Usage: ./test_joint_rounding [N=24] [r=4] [N_time=0] [r_time=16]
 *        (make check runs the defaults; N_time > 0 adds a timing comparison)
 *
 * LowRankPoissonSolver::solve_and_correct_joint rounds the four sums of the
 * corrector -- p' and u_c = u*_c - dt G_c p', c = x, y, z -- from one set of
 * shared Gaussian test matrices, instead of solve_sketched followed by
 * correct_velocity_sketched (four independent sketches).  Checks:
 *
 *   1. algebra: with sketches as wide as the dimensions both paths are exact
 *      projections followed by the same deterministic truncation, so they
 *      must agree to round-off (shared columns, D_c maps, coefficients and
 *      the u* term all enter);
 *   2. accuracy: at oversampling 5, 10 and 20, over 8 seeds, the deviation of
 *      each path from the exact rounding, relative to the truncation error
 *      that rounding commits anyway, is small and of the same size for both;
 *   3. (N_time > 0) time per call of both paths.
 *============================================================================*/
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <algorithm>
#include "tucker.h"
#include "poisson_lowrank.h"

static TuckerTensor3D smooth_component(int n0, int n1, int n2, int r, unsigned seed) {
  TuckerTensor3D T;
  T.init(n0, n1, n2, r, r, r);
  const int n[3] = {n0, n1, n2};
  for (int k = 0; k < 3; k++)
    for (int j = 0; j < r; j++)
      for (int i = 0; i < n[k]; i++)
        T.U[k](i, j) = std::sin(M_PI * (j + 1) * (i + 0.5) / n[k] + 0.7 * j + 0.3 * k + 0.1 * seed);
  std::mt19937 g(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int c = 0; c < r; c++)
    for (int b = 0; b < r; b++)
      for (int a = 0; a < r; a++)
        T.C(a, b, c) = nd(g) * std::pow(0.5, 0.5 * (a + b + c));
  T.reorthogonalize();
  return T;
}

static std::vector<double> dense(const TuckerTensor3D& T) {
  std::vector<double> X((size_t)T.n[0] * T.n[1] * T.n[2]);
  T.to_full(X.data());
  return X;
}
static double dist(const TuckerTensor3D& A, const TuckerTensor3D& B) {
  const std::vector<double> a = dense(A), b = dense(B);
  double s = 0.0;
  for (size_t i = 0; i < a.size(); i++) s += (a[i] - b[i]) * (a[i] - b[i]);
  return std::sqrt(s);
}

struct Setup {
  int n, r;
  double h, dt;
  LowRankPoissonSolver ps;
  TuckerTensor3D star[3], terms[3];
  int s[3];
  Setup(int n_, int r_) : n(n_), r(r_), h(1.0 / n_), dt(0.5 / n_) {
    ps.init(n, n, n, h, h, h, 20);
    ps.init_sketch(20);
    ps.init_fused();
    if (std::getenv("JOINT_FORCE_FALLBACK")) ps.fused_gap_tol = 1e-12;   /* every velocity target re-rounded */
    star[0] = smooth_component(n - 1, n, n, r, 1);
    star[1] = smooth_component(n, n - 1, n, r, 2);
    star[2] = smooth_component(n, n, n - 1, r, 3);
    divergence_terms_tucker(star[0], star[1], star[2], h, h, h, terms);
    for (int k = 0; k < 3; k++)
      s[k] = 2 * std::max(std::max(terms[0].r[k], terms[1].r[k]), terms[2].r[k]);
  }
  void separate(int os_p, int os_f, uint64_t seed, TuckerTensor3D& p, TuckerTensor3D u[3]) {
    ps.sketch_seed = seed; ps.sketch_calls = 0;
    p = ps.solve_sketched(terms, 3, 1.0 / dt, s, os_p);
    const TuckerTensor3D* const st[3] = {&star[0], &star[1], &star[2]};
    ps.correct_velocity_sketched(terms, 3, 1.0 / dt, st, -dt, u, os_f);
  }
  void joint(int os_p, int os_f, uint64_t seed, TuckerTensor3D& p, TuckerTensor3D u[3]) {
    ps.sketch_seed = seed; ps.sketch_calls = 0;
    const TuckerTensor3D* const st[3] = {&star[0], &star[1], &star[2]};
    ps.solve_and_correct_joint(terms, 3, 1.0 / dt, s, os_p, st, -dt, os_f, p, u);
  }
  /* truncation error of the exact rounding of each target: the exact sum is
   * the projection onto full-width ranges (spectral coordinates, isometric) */
  void trunc_errors(double err[4]) {
    std::vector<TuckerTensor3D> fh;
    for (int t = 0; t < 3; t++) fh.push_back(ps.tucker_dct(terms[t]));
    auto one = [&](const std::vector<TuckerSumGroup>& g, const int ranks[3]) {
      int full[3];
      for (int k = 0; k < 3; k++) full[k] = g[0].A[k][0].rows;
      const TuckerTensor3D X = project_tucker_sum(g, full, 7);
      const TuckerTensor3D R = truncate_small_core_gram(X, ranks, nullptr);
      return dist(X, R);
    };
    err[0] = one(ps.pressure_groups(fh, 1.0 / dt), s);
    for (int c = 0; c < 3; c++) err[1 + c] = one(ps.fused_groups(c, fh, 1.0 / dt, star[c], -dt), star[c].r);
  }
};

int main(int argc, char** argv) {
  const int N = (argc > 1) ? std::atoi(argv[1]) : 24;
  const int r = (argc > 2) ? std::atoi(argv[2]) : 4;
  const int Nt = (argc > 3) ? std::atoi(argv[3]) : 0;
  const int rt = (argc > 4) ? std::atoi(argv[4]) : 16;
  int fails = 0;
  const char* name[4] = {"p'", "u ", "v ", "w "};

  Setup S(N, r);
  std::printf("N=%d r=%d, ranks of p' = (%d,%d,%d), L=%d\n", N, r, S.s[0], S.s[1], S.s[2], S.ps.sketch_L);

  /* 1. full-width sketches: both paths exact -> identical */
  TuckerTensor3D pe, ue[3], pj, uj[3];
  S.separate(100000, 100000, 11, pe, ue);
  S.joint(100000, 100000, 12, pj, uj);
  std::printf("1. full-width sketches, |joint - separate| / |separate|\n");
  {
    const TuckerTensor3D* a[4] = {&pj, &uj[0], &uj[1], &uj[2]};
    const TuckerTensor3D* b[4] = {&pe, &ue[0], &ue[1], &ue[2]};
    for (int q = 0; q < 4; q++) {
      const double e = dist(*a[q], *b[q]) / b[q]->frobenius_norm();
      const bool ok = e < 1e-10;
      std::printf("   %s  %.2e  %s\n", name[q], e, ok ? "ok" : "FAIL");
      if (!ok) fails++;
    }
  }

  /* 2. deviation from the exact rounding / truncation error */
  double terr[4];
  S.trunc_errors(terr);
  std::printf("2. |method - exact rounding| / truncation error, median and max over 8 seeds\n");
  std::printf("   truncation errors: p' %.2e  u %.2e  v %.2e  w %.2e\n", terr[0], terr[1], terr[2], terr[3]);
  for (int os : {5, 10, 20}) {
    std::vector<double> dsep[4], djnt[4];
    for (uint64_t seed = 1; seed <= 8; seed++) {
      TuckerTensor3D p, u[3];
      S.separate(os, os, 1000 + seed, p, u);
      dsep[0].push_back(dist(p, pe) / terr[0]);
      for (int c = 0; c < 3; c++) dsep[1 + c].push_back(dist(u[c], ue[c]) / terr[1 + c]);
      S.joint(os, os, 2000 + seed, p, u);
      djnt[0].push_back(dist(p, pe) / terr[0]);
      for (int c = 0; c < 3; c++) djnt[1 + c].push_back(dist(u[c], ue[c]) / terr[1 + c]);
    }
    for (int q = 0; q < 4; q++) {
      auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return 0.5 * (v[3] + v[4]); };
      auto mx = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
      const double ms = med(dsep[q]), mj = med(djnt[q]), xs = mx(dsep[q]), xj = mx(djnt[q]);
      /* same quality: the joint median within 3x the separate one (or both tiny) */
      const bool ok = mj <= 3.0 * ms + 1e-3 && xj < 1.0;
      std::printf("   os=%2d %s  separate %.2e (max %.2e)   joint %.2e (max %.2e)  %s\n",
                  os, name[q], ms, xs, mj, xj, ok ? "ok" : "FAIL");
      if (!ok) fails++;
    }
  }

  /* 4. Krylov correctors (solve_and_correct_krylov): with a basis that spans
   * every mode the hybrid IS the exponential sum (same nodes, applied to the
   * whole spectrum), so at full sketch width it must equal the joint
   * rounding to round-off; the plain Galerkin solve differs from it by the
   * sum's own error.  With a partial basis both are compared with the exact
   * rounding of the exponential-sum correction, in units of its truncation
   * error. */
  {
    std::printf("4. Krylov correctors\n");
    const int jfull = 0;                                    /* identity basis: no projection */
    TuckerTensor3D ph, uh[3], pk, uk[3];
    S.ps.sketch_seed = 21; S.ps.sketch_calls = 0;
    const TuckerTensor3D* const stp[3] = {&S.star[0], &S.star[1], &S.star[2]};
    S.ps.solve_and_correct_krylov(S.terms, 3, 1.0 / S.dt, S.s, 100000, stp, -S.dt, 100000, ph, uh, jfull, true);
    S.ps.solve_and_correct_krylov(S.terms, 3, 1.0 / S.dt, S.s, 100000, stp, -S.dt, 100000, pk, uk, jfull, false);
    const TuckerTensor3D* a[4] = {&ph, &uh[0], &uh[1], &uh[2]};
    const TuckerTensor3D* b[4] = {&pe, &ue[0], &ue[1], &ue[2]};
    const TuckerTensor3D* c[4] = {&pk, &uk[0], &uk[1], &uk[2]};
    for (int q = 0; q < 4; q++) {
      const double e = dist(*a[q], *b[q]) / b[q]->frobenius_norm();
      const double ek = dist(*c[q], *b[q]) / b[q]->frobenius_norm();
      const bool ok = e < 1e-10 && ek < 1e-2;
      std::printf("   identity basis %s  |hybrid - expsum| %.2e   |plain (exact solve) - expsum| %.2e  %s\n",
                  name[q], e, ek, ok ? "ok" : "FAIL");
      if (!ok) fails++;
    }
    for (int j : {2, 3}) {
      std::vector<double> dh[4], dk[4];
      for (uint64_t seed = 1; seed <= 4; seed++) {
        TuckerTensor3D p, u[3];
        S.ps.sketch_seed = 3000 + seed; S.ps.sketch_calls = 0;
        S.ps.solve_and_correct_krylov(S.terms, 3, 1.0 / S.dt, S.s, 20, stp, -S.dt, 20, p, u, j, true);
        dh[0].push_back(dist(p, pe) / terr[0]);
        for (int cc = 0; cc < 3; cc++) dh[1 + cc].push_back(dist(u[cc], ue[cc]) / terr[1 + cc]);
        S.ps.solve_and_correct_krylov(S.terms, 3, 1.0 / S.dt, S.s, 20, stp, -S.dt, 20, p, u, j, false);
        dk[0].push_back(dist(p, pe) / terr[0]);
        for (int cc = 0; cc < 3; cc++) dk[1 + cc].push_back(dist(u[cc], ue[cc]) / terr[1 + cc]);
      }
      for (int q = 0; q < 4; q++) {
        const double mh = *std::max_element(dh[q].begin(), dh[q].end());
        const double mk = *std::max_element(dk[q].begin(), dk[q].end());
        std::printf("   %d blocks %s  max |method - exact expsum rounding| / trunc. error: hybrid %.2e  plain %.2e\n",
                    j, name[q], mh, mk);
      }
    }
  }

  /* 3. timing */
  if (Nt > 0) {
    Setup T(Nt, rt);
    std::printf("3. time per corrector rounding, N=%d r=%d (p' + u, v, w)\n", Nt, rt);
    for (int pass = 0; pass < 2; pass++) {
      const int osp = pass == 0 ? 20 : 10, osf = pass == 0 ? std::max(20, 2 * rt) : 10;
      TuckerTensor3D p, u[3];
      double ts = 1e30, tj = 1e30;
      for (int rep = 0; rep < 3; rep++) {
        auto t0 = std::chrono::steady_clock::now();
        T.separate(osp, osf, 5 + rep, p, u);
        auto t1 = std::chrono::steady_clock::now();
        T.joint(osp, osf, 5 + rep, p, u);
        auto t2 = std::chrono::steady_clock::now();
        ts = std::min(ts, std::chrono::duration<double, std::milli>(t1 - t0).count());
        tj = std::min(tj, std::chrono::duration<double, std::milli>(t2 - t1).count());
      }
      std::printf("   oversampling p'=%d, u=%d:  separate %8.1f ms   joint %8.1f ms   (%.2fx)\n",
                  osp, osf, ts, tj, ts / tj);
    }
  }

  std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
  return fails != 0;
}
