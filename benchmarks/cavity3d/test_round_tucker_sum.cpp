/*============================================================================
 * test_round_tucker_sum.cpp — one-pass rounding of a sum of Tucker tensors
 *============================================================================
 *
 * Regression guard for project_tucker_sum / round_tucker_sum /
 * round_tucker_sum_energy (tucker.h).  The oracle is what production does
 * today: assemble the sum exactly with add() (concatenate + QR, no loss) and
 * truncate it with the deterministic sequential HOSVD truncate().
 *
 *   1. exactness     sketch wider than the true rank  -> the sum itself
 *   2. quasi-optimal exp-sum-shaped sum (the Poisson structure: one shared
 *                    core, factors row-scaled by exp(-alpha_l x)), rank cut:
 *                    error against the exact sum within 0.1 % of the
 *                    deterministic truncation at p = 20, on a rough (stress)
 *                    and a smooth (realistic) spectrum, with a p sweep that
 *                    documents why p = 5 (hosvd_randomized) is not enough
 *   3. grouping      a shared-core group == the same terms as single groups
 *   4. determinism   same seed -> bitwise identical; other seed -> same quality
 *   5. degenerate    n_k < sketch width, zero coefficients, all-zero sum
 *   6. energy        round_tucker_sum_energy picks the ranks of
 *                    truncate_adaptive_energy on the assembled sum
 *   7. accuracy vs the dense sum, next to dense HOSVD and the production-style
 *                    sequential add + capped truncate; timing (informational)
 *   8. batched       project_tucker_sum == project_tucker_sum_reference (the
 *                    term-by-term original) to round-off, probes included
 *   9. power step    tucker_sum_power_step == the same products on the dense
 *                    sum (ranges and core), factored (outer) stacks == plain
 *
 * Errors are measured on dense reconstructions (small grids), never through
 * norm identities that lose half the digits to cancellation.
 *============================================================================*/
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <algorithm>
#include "tucker.h"

static std::mt19937 gen(20260923);
static std::normal_distribution<double> nd(0.0, 1.0);

static DenseMat rand_mat(int n, int r) {
  DenseMat M(n, r);
  for (auto& v : M.data) v = nd(gen);
  return M;
}
static std::vector<double> rand_core(const int r[3]) {
  std::vector<double> c((size_t)r[0] * r[1] * r[2]);
  for (auto& v : c) v = nd(gen);
  return c;
}

/* Dense S = sum of all terms (to_full is a plain contraction: factors need
 * not be orthonormal). */
static std::vector<double> dense_sum(const std::vector<TuckerSumGroup>& groups, const int n[3]) {
  std::vector<double> S((size_t)n[0] * n[1] * n[2], 0.0), tmp(S.size());
  for (const auto& g : groups)
    for (int t = 0; t < g.size(); t++) {
      TuckerTensor3D T;
      T.core = g.core;
      for (int k = 0; k < 3; k++) { T.r[k] = g.r[k]; T.n[k] = n[k]; T.U[k] = g.A[k][t]; }
      T.to_full(tmp.data());
      for (size_t i = 0; i < S.size(); i++) S[i] += g.coef[t] * tmp[i];
    }
  return S;
}
static std::vector<double> dense(const TuckerTensor3D& T) {
  std::vector<double> X((size_t)T.n[0] * T.n[1] * T.n[2]);
  T.to_full(X.data());
  return X;
}
static double diff_norm(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); i++) { double d = a[i] - b[i]; s += d * d; }
  return std::sqrt(s);
}
static double norm(const std::vector<double>& a) {
  double s = 0.0;
  for (double v : a) s += v * v;
  return std::sqrt(s);
}

/* The oracle: exact assembly by add() (lossless), orthonormal factors. */
static TuckerTensor3D assemble(const std::vector<TuckerSumGroup>& groups, const int n[3]) {
  TuckerTensor3D acc;
  bool first = true;
  for (const auto& g : groups)
    for (int t = 0; t < g.size(); t++) {
      TuckerTensor3D T;
      T.core = g.core;
      for (auto& v : T.core) v *= g.coef[t];
      for (int k = 0; k < 3; k++) { T.r[k] = g.r[k]; T.n[k] = n[k]; T.U[k] = g.A[k][t]; }
      if (first) { T.reorthogonalize(); acc = T; first = false; }
      else acc = acc.add(T);
    }
  return acc;
}

/* The Poisson structure: one core, L terms with factors exp(-alpha_l x_i) B_k. */
static TuckerSumGroup expsum_group(const int n[3], const int q[3], int L,
                                   double amin, double amax) {
  TuckerSumGroup g = TuckerSumGroup::shared_core(rand_core(q), q);
  DenseMat B[3] = {rand_mat(n[0], q[0]), rand_mat(n[1], q[1]), rand_mat(n[2], q[2])};
  for (int l = 0; l < L; l++) {
    double a = amin * std::pow(amax / amin, (L > 1) ? (double)l / (L - 1) : 0.0);
    DenseMat A[3];
    for (int k = 0; k < 3; k++) {
      A[k] = B[k];
      for (int j = 0; j < q[k]; j++)
        for (int i = 0; i < n[k]; i++) {
          double x = (double)i / (n[k] - 1);            /* "eigenvalue" in [0,1] */
          A[k](i, j) *= std::exp(-a * x * x * 40.0);
        }
    }
    g.push(-a * std::exp(-0.3 * l), A[0], A[1], A[2]);   /* signed, decaying weights */
  }
  return g;
}

/* Same structure with SMOOTH factors and a decaying core, as in the solver
 * (DCT-space factors of a smooth field): the realistic, fast-decaying case. */
static TuckerSumGroup smooth_expsum_group(const int n[3], const int q[3], int L,
                                          double amin, double amax) {
  std::vector<double> c((size_t)q[0] * q[1] * q[2]);
  for (int k3 = 0; k3 < q[2]; k3++)
    for (int k2 = 0; k2 < q[1]; k2++)
      for (int k1 = 0; k1 < q[0]; k1++)
        c[k1 + q[0] * (k2 + q[1] * k3)] = nd(gen) * std::pow(0.35, k1 + k2 + k3);
  TuckerSumGroup g = TuckerSumGroup::shared_core(c, q);
  DenseMat B[3];
  for (int k = 0; k < 3; k++) {
    B[k] = DenseMat(n[k], q[k]);
    for (int j = 0; j < q[k]; j++)
      for (int i = 0; i < n[k]; i++)
        B[k](i, j) = std::cos(M_PI * (j + 0.5) * (i + 0.5) / n[k] + 0.3 * j);
  }
  for (int l = 0; l < L; l++) {
    double a = amin * std::pow(amax / amin, (L > 1) ? (double)l / (L - 1) : 0.0);
    DenseMat A[3];
    for (int k = 0; k < 3; k++) {
      A[k] = B[k];
      for (int j = 0; j < q[k]; j++)
        for (int i = 0; i < n[k]; i++) {
          double x = (double)i / (n[k] - 1);
          A[k](i, j) *= std::exp(-a * x * x);
        }
    }
    g.push(-a * std::exp(-0.3 * l), A[0], A[1], A[2]);
  }
  return g;
}

static int fails = 0;
static void check(bool ok, const char* what, double val, double tol) {
  std::printf("  %-58s %.3e  (tol %.4g)  %s\n", what, val, tol, ok ? "ok" : "FAIL");
  if (!ok) fails++;
}

int main() {
  /* ---------- 1. exactness ---------- */
  {
    std::printf("[1] exactness: sketch covers the true rank\n");
    const int n[3] = {40, 37, 43};
    const int ra[3] = {3, 2, 4}, rb[3] = {2, 3, 1};
    std::vector<TuckerSumGroup> groups;
    TuckerSumGroup g1 = TuckerSumGroup::shared_core(rand_core(ra), ra);
    g1.push(1.3, rand_mat(n[0], 3), rand_mat(n[1], 2), rand_mat(n[2], 4));
    TuckerSumGroup g2 = TuckerSumGroup::shared_core(rand_core(rb), rb);
    g2.push(-0.7, rand_mat(n[0], 2), rand_mat(n[1], 3), rand_mat(n[2], 1));
    g2.push(2.1, rand_mat(n[0], 2), rand_mat(n[1], 3), rand_mat(n[2], 1));
    groups.push_back(g1); groups.push_back(g2);
    const int total[3] = {3 + 2 * 2, 2 + 3 * 2, 4 + 1 * 2};
    auto S = dense_sum(groups, n);
    auto R = round_tucker_sum(groups, total);
    check(R.r[0] == total[0] && R.r[1] == total[1] && R.r[2] == total[2],
          "output rank equals the requested rank", 0.0, 0.0);
    double e = diff_norm(dense(R), S) / norm(S);
    check(e < 1e-12, "|R - S| / |S|", e, 1e-12);
  }

  /* ---------- 2. quasi-optimality ---------- */
  /* The property that matters to the solver is the ERROR against the exact
   * sum: |R - S| <= (1 + eps) |T_det - S|.  How far R lies from the one
   * particular deterministic answer T_det is informational: two quasi-optimal
   * truncations of a heavy-tailed sum may differ by a fraction of the
   * truncation error while being equally accurate. */
  for (int smooth = 0; smooth < 2; smooth++) {
    const int n[3] = {48, 40, 56}, q[3] = {6, 6, 6}, r8[3] = {8, 8, 8};
    std::vector<TuckerSumGroup> groups;
    if (smooth) groups.push_back(smooth_expsum_group(n, q, 30, 0.05, 200.0));
    else        groups.push_back(expsum_group(n, q, 30, 0.05, 200.0));
    TuckerSumGroup extra = TuckerSumGroup::shared_core(rand_core(r8), r8);
    extra.push(smooth ? 1e-3 : 0.3, rand_mat(n[0], 8), rand_mat(n[1], 8), rand_mat(n[2], 8));
    groups.push_back(extra);
    const int s[3] = {10, 10, 10};
    auto S = dense_sum(groups, n);
    auto Tdet = dense(assemble(groups, n).truncate(s[0], s[1], s[2]));
    double terr = diff_norm(S, Tdet);
    std::printf("[2%s] %s exp-sum-shaped sum (L=30, q=6) + a rank-8 term, cut to 10: "
                "|S - T_det|/|S| = %.3e\n", smooth ? "b" : "a",
                smooth ? "SMOOTH (realistic)" : "ROUGH (stress)", terr / norm(S));
    for (int p : {2, 5, 10, 20}) {
      double worst_dev = 0.0, worst_q = 0.0;
      for (uint64_t seed = 1; seed <= 10; seed++) {
        auto R = dense(round_tucker_sum(groups, s, p, seed));
        worst_dev = std::max(worst_dev, diff_norm(R, Tdet) / terr);
        worst_q = std::max(worst_q, diff_norm(R, S) / terr - 1.0);
      }
      char buf[112];
      std::snprintf(buf, sizeof buf, "p=%2d: max_seeds |R-S|/|T_det-S| - 1  (|R-T_det|/terr %.1e)",
                    p, worst_dev);
      if (p == 20) check(worst_q < 1e-3, buf, worst_q, 1e-3);
      else std::printf("  %-58s %.3e  (informational)\n", buf, worst_q);
      if (p == 20 && smooth) check(worst_dev < 1e-3, "p=20, smooth: |R - T_det| / |S - T_det|", worst_dev, 1e-3);
    }
  }

  /* ---------- 3. grouping ---------- */
  {
    std::printf("[3] a shared-core group equals the same terms as single groups\n");
    const int n[3] = {30, 26, 34}, q[3] = {4, 5, 3};
    TuckerSumGroup g = expsum_group(n, q, 12, 0.1, 50.0);
    std::vector<TuckerSumGroup> as_group = {g}, as_singles;
    for (int t = 0; t < g.size(); t++) {
      TuckerSumGroup h = TuckerSumGroup::shared_core(g.core, g.r);
      h.push(g.coef[t], g.A[0][t], g.A[1][t], g.A[2][t]);
      as_singles.push_back(h);
    }
    const int s[3] = {6, 6, 6};
    auto A = dense(round_tucker_sum(as_group, s));
    auto B = dense(round_tucker_sum(as_singles, s));
    double e = diff_norm(A, B) / norm(A);
    check(e < 1e-13, "|R(group) - R(singles)| / |R|", e, 1e-13);
  }

  /* ---------- 4. determinism ---------- */
  {
    std::printf("[4] determinism\n");
    const int n[3] = {36, 36, 36}, q[3] = {5, 5, 5};
    std::vector<TuckerSumGroup> groups = {expsum_group(n, q, 20, 0.05, 100.0)};
    const int s[3] = {8, 8, 8};
    auto R1 = round_tucker_sum(groups, s, 20, 777);
    auto R2 = round_tucker_sum(groups, s, 20, 777);
    bool same = R1.core == R2.core;
    for (int k = 0; k < 3; k++) same = same && (R1.U[k].data == R2.U[k].data);
    check(same, "same seed -> bitwise identical core and factors", same ? 0.0 : 1.0, 0.0);
    auto S = dense_sum(groups, n);
    auto Tdet = dense(assemble(groups, n).truncate(s[0], s[1], s[2]));
    auto R3 = dense(round_tucker_sum(groups, s, 20, 778));
    double dev = diff_norm(R3, Tdet) / diff_norm(S, Tdet);
    check(dev < 1e-3, "other seed: |R - T_det| / |S - T_det|", dev, 1e-3);
  }

  /* ---------- 5. degenerate inputs ---------- */
  {
    std::printf("[5] degenerate inputs\n");
    const int n[3] = {5, 7, 6}, q[3] = {3, 4, 2};
    std::vector<TuckerSumGroup> groups = {expsum_group(n, q, 6, 0.1, 10.0)};
    groups[0].coef[2] = 0.0;                               /* a skipped term */
    const int big[3] = {9, 9, 9};                          /* > n in every mode */
    auto S = dense_sum(groups, n);
    auto R = round_tucker_sum(groups, big);
    check(R.r[0] == 5 && R.r[1] == 7 && R.r[2] == 6, "requested rank clipped to n", 0.0, 0.0);
    double e = diff_norm(dense(R), S) / norm(S);
    check(e < 1e-12, "full-width sketch reproduces S", e, 1e-12);
    for (auto& c : groups[0].coef) c = 0.0;
    auto Z = round_tucker_sum(groups, big);
    double zn = Z.frobenius_norm();
    check(zn == 0.0 && std::isfinite(zn), "all-zero sum -> exact zero, no NaN", zn, 0.0);
  }

  /* ---------- 6. energy criterion ---------- */
  {
    std::printf("[6] round_tucker_sum_energy vs truncate_adaptive_energy on the assembled sum\n");
    const int n[3] = {44, 40, 48}, q[3] = {6, 6, 6};
    std::vector<TuckerSumGroup> groups = {expsum_group(n, q, 30, 0.05, 200.0)};
    auto S = dense_sum(groups, n);
    for (double tol : {1e-2, 1e-4, 1e-6}) {
      auto D = assemble(groups, n).truncate_adaptive_energy(tol, 2, 30);
      auto R = round_tucker_sum_energy(groups, tol, 2, 30);
      bool same_rank = (D.r[0] == R.r[0] && D.r[1] == R.r[1] && D.r[2] == R.r[2]);
      char buf[96];
      std::snprintf(buf, sizeof buf, "tol=%.0e: ranks (%d,%d,%d) vs (%d,%d,%d)", tol,
                    R.r[0], R.r[1], R.r[2], D.r[0], D.r[1], D.r[2]);
      check(same_rank, buf, 0.0, 0.0);
      auto Dd = dense(D);
      double terr = diff_norm(S, Dd);
      double dev = diff_norm(dense(R), Dd) / std::max(terr, 1e-300);
      std::snprintf(buf, sizeof buf, "tol=%.0e: |R - T_det| / |S - T_det|", tol);
      check(dev < 1e-3, buf, dev, 1e-3);
    }
  }

  /* ---------- 7. against production-style accumulation ---------- */
  /* Production (poisson_lowrank.h solve()) adds one term at a time and
   * truncates the accumulator to a cap of 2q whenever it is exceeded.  The
   * intermediate truncations discard what later terms would have needed, so
   * it is not the reference; the dense sum is. */
  auto sequential = [](const TuckerSumGroup& g, const int n[3], int cap, const int s[3]) {
    TuckerTensor3D acc;
    for (int t = 0; t < g.size(); t++) {
      TuckerTensor3D T;
      T.core = g.core;
      for (auto& v : T.core) v *= g.coef[t];
      for (int k = 0; k < 3; k++) { T.r[k] = g.r[k]; T.n[k] = n[k]; T.U[k] = g.A[k][t]; }
      if (t == 0) { T.reorthogonalize(); acc = T; }
      else {
        acc = acc.add(T);
        if (acc.r[0] > cap || acc.r[1] > cap || acc.r[2] > cap) acc = acc.truncate(cap, cap, cap);
      }
    }
    return acc.truncate(s[0], s[1], s[2]);
  };
  for (int smooth = 0; smooth < 2; smooth++) {
    const int n[3] = {64, 64, 64}, q[3] = {24, 24, 24};
    std::vector<TuckerSumGroup> groups = {smooth ? smooth_expsum_group(n, q, 30, 0.02, 400.0)
                                                 : expsum_group(n, q, 30, 0.02, 400.0)};
    const int s[3] = {16, 16, 16};
    auto S = dense_sum(groups, n);
    double nS = norm(S);
    auto Hd = dense(TuckerTensor3D::hosvd(S.data(), n[0], n[1], n[2], s[0], s[1], s[2]));
    double e_h = diff_norm(Hd, S) / nS;
    double e_r = diff_norm(dense(round_tucker_sum(groups, s)), S) / nS;
    double e_d = diff_norm(dense(sequential(groups[0], n, 2 * q[0], s)), S) / nS;
    std::printf("[7%s] %s L=30 exp-sum, q=24, n=64, rank 16: error vs dense sum\n",
                smooth ? "b" : "a", smooth ? "SMOOTH" : "ROUGH");
    std::printf("  dense HOSVD %.4e   round_tucker_sum %.4e   sequential add+cap(2q) %.4e\n",
                e_h, e_r, e_d);
    /* SMOOTH is the solver's regime (fast decay): must match dense HOSVD.
     * ROUGH has a flat spectrum -- the rank-16 cut discards ~44 % of the
     * norm -- where a one-pass sketch of fixed width trailed a dense HOSVD by
     * 1.4 %; round_tucker_sum now detects the undecayed spectrum at the sketch
     * edge (sketch_too_narrow) and answers with a projected power step at the
     * same width (until 2026-12-13: a sketch of twice the width), which
     * closes the gap up to the ST-HOSVD vs HOSVD difference. */
    const double tol = smooth ? 1.001 : 1.01;
    check(e_r <= tol * e_h, "round_tucker_sum error / dense-HOSVD error", e_r / e_h, tol);
  }
  {
    std::printf("[7c] timing: L=30 exp-sum, q=24, n=128, rank 16\n");
    const int n[3] = {128, 128, 128}, q[3] = {24, 24, 24};
    std::vector<TuckerSumGroup> groups = {smooth_expsum_group(n, q, 30, 0.02, 400.0)};
    const int s[3] = {16, 16, 16};
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    auto R = round_tucker_sum(groups, s);
    double t_new = std::chrono::duration<double>(clk::now() - t0).count();
    t0 = clk::now();
    auto D = sequential(groups[0], n, 2 * q[0], s);
    double t_old = std::chrono::duration<double>(clk::now() - t0).count();
    std::printf("  round_tucker_sum %.1f ms   sequential add + cap 2q %.1f ms   speed-up %.0fx"
                "  (informational)\n", 1e3 * t_new, 1e3 * t_old, t_old / t_new);
    (void)R; (void)D;
  }

  /* ---------- 8. batched implementation == term-by-term reference ----------
   * project_tucker_sum stacks each group's factors and does every per-term
   * product as one GEMM (2026-09-24); project_tucker_sum_reference is the
   * original term-by-term code.  Same random streams, so the projections and
   * the probe estimates must agree to round-off -- on several groups of
   * different ranks, zero coefficients mixed in, non-cubic n, with and
   * without probes, with a sketch clipped at n. */
  {
    std::printf("\n[8] batched projection vs term-by-term reference\n");
    const int n[3] = {37, 29, 33};
    const int qa[3] = {5, 4, 6}, qb[3] = {3, 7, 2};
    std::vector<TuckerSumGroup> groups;
    groups.push_back(expsum_group(n, qa, 12, 0.05, 3.0));
    groups.push_back(expsum_group(n, qb, 7, 0.1, 1.0));
    groups[1].coef[3] = 0.0;
    groups.push_back(TuckerSumGroup::single(assemble({expsum_group(n, qb, 2, 0.2, 0.4)}, n), 0.7));
    const int sk_list[2][3] = {{14, 12, 13}, {40, 12, 33}};
    for (const auto& sk : sk_list) {
      for (int with_probe = 0; with_probe < 2; with_probe++) {
        double e_new[3] = {0, 0, 0}, e_ref[3] = {0, 0, 0};
        TuckerTensor3D A = project_tucker_sum(groups, sk, 0xABCDu, with_probe ? e_new : nullptr);
        TuckerTensor3D B = project_tucker_sum_reference(groups, sk, 0xABCDu, with_probe ? e_ref : nullptr);
        double d = diff_norm(dense(A), dense(B)) / norm(dense(B));
        double de = 0.0;
        for (int k = 0; k < 3; k++)
          de = std::max(de, std::fabs(e_new[k] - e_ref[k]) / std::max(e_ref[k], 1e-300));
        char buf[160];
        std::snprintf(buf, sizeof buf, "sketch (%d,%d,%d)%s: |batched - reference| / |reference|",
                      sk[0], sk[1], sk[2], with_probe ? " +probes" : "");
        check(d < 1e-13, buf, d, 1e-13);
        if (with_probe) check(de < 1e-10, "   probe estimates, max relative difference", de, 1e-10);
      }
    }
  }

  /* ---------- 9. projected power step (2026-12-13) ----------
   * tucker_sum_power_step replaces each Q_k by orth(Z_(k) Z_(k)^T Q_k),
   * Z = S x_l Q_l^T x_m Q_m^T, and projects the sum again.  Oracle: the same
   * products on the dense sum.  Checked: the new ranges (as projectors), the
   * new core (the exact projection), and the factored stacks (outer) against
   * the plain ones. */
  {
    std::printf("\n[9] projected power step vs a dense computation\n");
    const int n[3] = {37, 29, 33};
    const int qa[3] = {5, 4, 6}, qb[3] = {3, 7, 2};
    std::vector<TuckerSumGroup> groups;
    groups.push_back(expsum_group(n, qa, 12, 0.05, 3.0));
    groups.push_back(expsum_group(n, qb, 7, 0.1, 1.0));
    groups[1].coef[3] = 0.0;
    /* dense sum, first index fastest (the layout of tsum_mode_apply) */
    auto dense_ff = [&](const std::vector<TuckerSumGroup>& gs) {
      std::vector<double> X((size_t)n[0] * n[1] * n[2], 0.0);
      for (const auto& g : gs)
        for (int t = 0; t < g.size(); t++) {
          const int d0[3] = {g.r[0], g.r[1], g.r[2]}, d1[3] = {n[0], g.r[1], g.r[2]},
                    d2[3] = {n[0], n[1], g.r[2]};
          std::vector<double> T1((size_t)n[0] * g.r[1] * g.r[2]), T2((size_t)n[0] * n[1] * g.r[2]),
              T3(X.size());
          tsum_mode_apply(g.core.data(), d0, 0, g.A[0][t].ptr(), n[0], false, n[0], T1.data());
          tsum_mode_apply(T1.data(), d1, 1, g.A[1][t].ptr(), n[1], false, n[1], T2.data());
          tsum_mode_apply(T2.data(), d2, 2, g.A[2][t].ptr(), n[2], false, n[2], T3.data());
          for (size_t i = 0; i < X.size(); i++) X[i] += g.coef[t] * T3[i];
        }
      return X;
    };
    /* X x_k M^T, M n_k x p (dims d updated) */
    auto apply_t = [](const std::vector<double>& X, int d[3], int k, const DenseMat& M) {
      std::vector<double> Y((size_t)X.size() / d[k] * M.cols);
      tsum_mode_apply(X.data(), d, k, M.ptr(), M.rows, true, M.cols, Y.data());
      d[k] = M.cols;
      return Y;
    };
    /* mode-k unfolding of a first-index-fastest array */
    auto unfold = [](const std::vector<double>& X, const int d[3], int k) {
      const int l = k == 0 ? 1 : 0, m = k == 2 ? 1 : 2;
      DenseMat U(d[k], d[l] * d[m]);
      for (int c = 0; c < d[2]; c++)
        for (int b = 0; b < d[1]; b++)
          for (int a = 0; a < d[0]; a++) {
            const int id[3] = {a, b, c};
            U(id[k], id[l] + d[l] * id[m]) = X[a + (size_t)d[0] * (b + (size_t)d[1] * c)];
          }
      return U;
    };
    auto proj_diff = [](const DenseMat& A, const DenseMat& B) {   /* |A A^T - B B^T|_F */
      DenseMat PA, PB;
      DenseMat::gemm(A, A, PA, 1.0, 0.0, false, true);
      DenseMat::gemm(B, B, PB, 1.0, 0.0, false, true);
      double s = 0.0;
      for (size_t i = 0; i < PA.data.size(); i++) { const double e = PA.data[i] - PB.data[i]; s += e * e; }
      return std::sqrt(s);
    };
    const std::vector<double> S = dense_ff(groups);
    const int sk[3] = {14, 12, 13};
    const TuckerTensor3D T0 = project_tucker_sum(groups, sk, 0x1234u);
    /* dense oracle of the new ranges */
    DenseMat Qd[3];
    for (int k = 0; k < 3; k++) {
      const int l = k == 0 ? 1 : 0, m = k == 2 ? 1 : 2;
      int dz[3] = {n[0], n[1], n[2]};
      std::vector<double> Z = apply_t(S, dz, l, T0.U[l]);
      Z = apply_t(Z, dz, m, T0.U[m]);
      int dw[3] = {dz[0], dz[1], dz[2]};
      const std::vector<double> W = apply_t(Z, dw, k, T0.U[k]);
      DenseMat Y, R;
      DenseMat::gemm(unfold(Z, dz, k), unfold(W, dw, k), Y, 1.0, 0.0, false, true);
      Y.qr(Qd[k], R);
    }
    const std::vector<TuckerSumStack> st = tucker_sum_stacks(groups);
    TuckerTensor3D P = T0;
    tucker_sum_power_step(st, P);
    double dq = 0.0;
    for (int k = 0; k < 3; k++) dq = std::max(dq, proj_diff(P.U[k], Qd[k]) / std::sqrt((double)sk[k]));
    check(dq < 1e-10, "new ranges: |Q Q^T - Q_dense Q_dense^T|_F / sqrt(l)", dq, 1e-10);
    int db[3] = {n[0], n[1], n[2]};
    std::vector<double> B = apply_t(S, db, 0, P.U[0]);
    B = apply_t(B, db, 1, P.U[1]);
    B = apply_t(B, db, 2, P.U[2]);
    check(diff_norm(B, P.core) / norm(B) < 1e-12, "new core == exact projection of the sum",
          diff_norm(B, P.core) / norm(B), 1e-12);
    /* factored stacks: factors O_k G (O_k n_k x d_k) given as outer + S = G */
    {
      const int dd[3] = {20, 18, 22};          /* wider than the sketch: full-rank ranges */
      DenseMat O[3];
      for (int k = 0; k < 3; k++) O[k] = rand_mat(n[k], dd[k]);
      std::vector<TuckerSumGroup> gp, gf;
      for (const auto& g : groups) {
        TuckerSumGroup hp = TuckerSumGroup::shared_core(g.core, g.r), hf = hp;
        for (int t = 0; t < g.size(); t++) {
          DenseMat G[3], A[3];
          for (int k = 0; k < 3; k++) {
            G[k] = rand_mat(dd[k], g.r[k]);
            DenseMat::gemm(O[k], G[k], A[k]);
          }
          hp.push(g.coef[t], A[0], A[1], A[2]);
          hf.push(g.coef[t], G[0], G[1], G[2]);
        }
        gp.push_back(std::move(hp));
        gf.push_back(std::move(hf));
      }
      const std::vector<TuckerSumStack> sp = tucker_sum_stacks(gp);
      std::vector<TuckerSumStack> sf = tucker_sum_stacks(gf);
      for (auto& s : sf) s.outer = O;
      const TuckerTensor3D T1 = project_tucker_sum(gp, sk, 0x77u);
      TuckerTensor3D Pp = T1, Pf = T1;
      tucker_sum_power_step(sp, Pp);
      tucker_sum_power_step(sf, Pf);
      double dqf = 0.0;
      for (int k = 0; k < 3; k++) dqf = std::max(dqf, proj_diff(Pp.U[k], Pf.U[k]) / std::sqrt((double)sk[k]));
      check(dqf < 1e-10, "factored (outer) stacks: same ranges as plain", dqf, 1e-10);
      check(diff_norm(Pp.core, Pf.core) / norm(Pp.core) < 1e-12, "factored (outer) stacks: same core",
            diff_norm(Pp.core, Pf.core) / norm(Pp.core), 1e-12);
    }
  }

  if (fails) { std::printf("FAIL: %d check(s)\n", fails); return 1; }
  std::printf("PASS\n");
  return 0;
}
