/*============================================================================
 * test_poisson_sketch.cpp — A/B of the PISO pressure solve: natural vs sketch
 *============================================================================
 *
 * Usage: ./test_poisson_sketch [N=32] [r=8] [L_sketch=production L] [s_mult=2]
 *        (make check runs the defaults)
 *
 * The PISO correction keeps only  T_r(u* - dt grad p)  per velocity component.
 * This test solves the pressure equation for a smooth rank-r predictor three
 * ways and compares what the step keeps:
 *
 *   exact    LowRankPoissonSolver::solve_full (dense DCT, the discrete truth)
 *   natural  solve_natural on the merged divergence (the production path of
 *            every 2026-09 result: L-term accumulation, per-term SVD)
 *   sketch   solve_sketched on the three unmerged divergence terms, one-pass
 *            rounding, pressure rank 2r, the production exp-sum length
 *
 * Checks (sketch):  the kept velocity deviates from the exact-pressure one by
 * at most 1e-2 of the truncation error that step discards anyway -- or, where
 * the truncation error is so small that even solve_natural exceeds that (the
 * exp-sum's own 1/lambda error then dominates, e.g. r = 16), by at most 1.25x
 * solve_natural's deviation; and the divergence left after correction +
 * truncation is within 1 % of the exact pressure's.  Timings informational.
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
        T.C(a, b, c) = nd(g) * std::pow(0.5, a + b + c);
  T.reorthogonalize();
  return T;
}

static std::vector<double> dense(const TuckerTensor3D& T) {
  std::vector<double> X((size_t)T.n[0] * T.n[1] * T.n[2]);
  T.to_full(X.data());
  return X;
}
static double dnorm(const std::vector<double>& a, const std::vector<double>* b = nullptr) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); i++) { double d = a[i] - (b ? (*b)[i] : 0.0); s += d * d; }
  return std::sqrt(s);
}

struct Kept {
  std::vector<double> keep[3];    /* dense T_r(u* - dt grad p) per component */
  std::vector<double> full[3];    /* dense u* - dt grad p, before truncation */
  double div_after;               /* |div T_r(.)| of the kept field */
};

static Kept correct_with(const TuckerTensor3D& p, const TuckerTensor3D Y[3], double dt,
                         double h, int r) {
  TuckerTensor3D g[3];
  compute_pressure_gradient_tucker(p, h, h, h, g[0], g[1], g[2]);
  Kept K;
  TuckerTensor3D kept[3];
  for (int c = 0; c < 3; c++) {
    TuckerTensor3D full = Y[c].add(g[c].scaled(-dt));
    K.full[c] = dense(full);
    kept[c] = full.truncate(r, r, r);
    K.keep[c] = dense(kept[c]);
  }
  K.div_after = compute_divergence_tucker(kept[0], kept[1], kept[2], h, h, h).frobenius_norm();
  return K;
}

int main(int argc, char** argv) {
  const int N = (argc > 1) ? std::atoi(argv[1]) : 32;
  const int r = (argc > 2) ? std::atoi(argv[2]) : 8;
  const double h = 1.0 / N, dt = 0.3 / N;
  std::printf("test_poisson_sketch: N=%d r=%d dt=%.3e\n", N, r, dt);

  TuckerTensor3D Y[3] = {smooth_component(N - 1, N, N, r, 1),
                         smooth_component(N, N - 1, N, r, 2),
                         smooth_component(N, N, N - 1, r, 3)};
  LowRankPoissonSolver P;
  const int L = N >= 128 ? 50 : 30;                      /* the production L */
  P.init(N, N, N, h, h, h, L);
  const int Ls = (argc > 3) ? std::atoi(argv[3]) : L;
  const int smult = (argc > 4) ? std::atoi(argv[4]) : 2;
  P.init_sketch(Ls);
  std::printf("  exp-sum L: natural %d, sketch %d; sketch pressure rank %d x r\n", L, Ls, smult);

  TuckerTensor3D terms[3];
  divergence_terms_tucker(Y[0], Y[1], Y[2], h, h, h, terms);
  TuckerTensor3D merged = compute_divergence_tucker(Y[0], Y[1], Y[2], h, h, h);
  const double div_before = merged.frobenius_norm();

  /* exact */
  std::vector<double> rhs = dense(merged), pex(rhs.size());
  for (auto& v : rhs) v /= dt;
  P.solve_full(rhs.data(), pex.data());
  TuckerTensor3D p_exact = TuckerTensor3D::hosvd(pex.data(), N, N, N, N, N, N);

  using clk = std::chrono::steady_clock;
  auto t0 = clk::now();
  TuckerTensor3D p_nat = P.solve_natural(merged.scaled(1.0 / dt));
  const double t_nat = std::chrono::duration<double>(clk::now() - t0).count();
  const int s[3] = {smult * r, smult * r, smult * r};
  t0 = clk::now();
  TuckerTensor3D p_sk = P.solve_sketched(terms, 3, 1.0 / dt, s);
  const double t_sk = std::chrono::duration<double>(clk::now() - t0).count();

  Kept Kx = correct_with(p_exact, Y, dt, h, r);
  Kept Kn = correct_with(p_nat, Y, dt, h, r);
  Kept Ks = correct_with(p_sk, Y, dt, h, r);

  /* fused: T_r(u* - dt grad p') rounded directly, no intermediate pressure rank */
  const TuckerTensor3D* const star[3] = {&Y[0], &Y[1], &Y[2]};
  TuckerTensor3D Fz[3];
  t0 = clk::now();
  P.correct_velocity_sketched(terms, 3, 1.0 / dt, star, -dt, Fz);
  const double t_fz = std::chrono::duration<double>(clk::now() - t0).count();
  std::vector<double> Kf[3];
  for (int c = 0; c < 3; c++) Kf[c] = dense(Fz[c]);
  const double div_fz = compute_divergence_tucker(Fz[0], Fz[1], Fz[2], h, h, h).frobenius_norm();
  std::printf("  fused velocity correction (3 components): %.1f ms\n", 1e3 * t_fz);

  const double pn = dnorm(pex);
  std::printf("  pressure:  natural rank (%d,%d,%d)  |p-p*|/|p*| = %.2e   %8.1f ms\n",
              p_nat.r[0], p_nat.r[1], p_nat.r[2], dnorm(dense(p_nat), &pex) / pn, 1e3 * t_nat);
  std::printf("             sketch  rank (%d,%d,%d)  |p-p*|/|p*| = %.2e   %8.1f ms   (%.0fx)\n",
              p_sk.r[0], p_sk.r[1], p_sk.r[2], dnorm(dense(p_sk), &pex) / pn, 1e3 * t_sk,
              t_nat / t_sk);

  int fails = 0;
  const char* name[3] = {"u", "v", "w"};
  for (int c = 0; c < 3; c++) {
    const double terr = dnorm(Kx.full[c], &Kx.keep[c]);   /* what the exact step discards */
    const double dn = dnorm(Kn.keep[c], &Kx.keep[c]) / terr;
    const double ds = dnorm(Ks.keep[c], &Kx.keep[c]) / terr;
    const double df = dnorm(Kf[c], &Kx.keep[c]) / terr;
    const bool ok = ds < 1e-2 || ds <= 1.25 * dn;
    const bool okf = df < 1e-2 || df <= 1.25 * dn;
    fails += !ok + !okf;
    std::printf("  %s kept T_r(u*-dt grad p): truncation err %.2e | deviation/trunc-err "
                "natural %.2e  sketch(2r) %.2e %s  fused %.2e %s\n",
                name[c], terr / dnorm(Kx.keep[c]), dn, ds, ok ? "ok" : "FAIL", df,
                okf ? "ok" : "FAIL");
  }
  const double rel = std::fabs(Ks.div_after - Kx.div_after) / Kx.div_after;
  const bool ok = rel < 1e-2;
  fails += !ok;
  std::printf("  |div| before %.3e -> after correction+truncation: exact %.4e  natural %.4e  "
              "sketch %.4e  fused %.4e  (sketch vs exact %.1e) %s\n",
              div_before, Kx.div_after, Kn.div_after, Ks.div_after, div_fz, rel, ok ? "ok" : "FAIL");
  const double relf = std::fabs(div_fz - Kx.div_after) / Kx.div_after;
  fails += !(relf < 1e-2);

  if (fails) { std::printf("FAIL: %d check(s)\n", fails); return 1; }
  std::printf("PASS\n");
  return 0;
}
