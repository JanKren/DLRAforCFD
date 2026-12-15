/*============================================================================
 * test_phi_quadrature.cpp — A/B of the PERK2 diffusion phi-sum:
 *                           extended Krylov (production) vs quadrature
 *============================================================================
 *
 * Usage: ./test_phi_quadrature [N=32] [r=8]        (make check runs defaults)
 *
 * On the u-component Laplacians of the cavity (Dirichlet in x, ghost in y,z)
 * at the paper's step dt = min(0.2 h^2/nu, 0.3 h), nu = 0.01, both PERK2 stage
 * signatures of step_perk2_deim_tucker_strict_combined are evaluated by
 *
 *   krylov      build_combined_blocks + build_extended_blocks(depth 2) +
 *               apply_phi_sum (the production path)
 *   quadrature  PERKIntegrator::apply_phi_sum_quadrature
 *
 * and compared with the exact phi-sum, evaluated densely in the eigenbasis
 * of the Laplacians (V orthogonal, so errors are measured there without an
 * n^4 back-transform).  Metric: error against the exact sum divided by the
 * error of the dense HOSVD truncation to the same rank (quasi-optimality; the
 * output is truncated to rank r by construction).  Also: one stiff step
 * (20 dt, graded quadrature), and the forcing projection by
 * project_tucker_complement against project_tucker_tensor (same operator).
 *
 * Found with this test (2026-09-23): on these smooth fields the production
 * extended Krylov basis stops growing at N >= 64 -- dims 28 (stage 1) and
 * 40-44 (stage 2) of n = 64-128 -- because orthog_and_append keeps a new
 * block only up to its FIRST small R-diagonal entry, against an absolute
 * tolerance 1e-12 |D|_F that the tiny D^{-1} X columns fall under.  The
 * phi-functions are then evaluated in a non-invariant subspace and the
 * stage-2 sum lands 3.5-3.9x farther from the exact one than the optimal
 * truncation (N=32, where the basis saturates, is exact).  The quadrature
 * path is exact (ratio 1.000) at every N and step size tested.  Hard checks
 * cover quadrature only; the Krylov numbers are printed.
 *============================================================================*/
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include "dlra_ns.h"

using clk = std::chrono::steady_clock;

static TuckerTensor3D smooth_tucker(const int n[3], const int r[3], unsigned seed, double decay) {
  TuckerTensor3D T;
  T.init(n[0], n[1], n[2], r[0], r[1], r[2]);
  for (int k = 0; k < 3; k++)
    for (int j = 0; j < r[k]; j++)
      for (int i = 0; i < n[k]; i++)
        T.U[k](i, j) = std::sin(M_PI * (j + 1) * (i + 0.5) / n[k] + 0.37 * j + 0.2 * k + 0.1 * seed);
  std::mt19937 g(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int c = 0; c < r[2]; c++)
    for (int b = 0; b < r[1]; b++)
      for (int a = 0; a < r[0]; a++)
        T.C(a, b, c) = nd(g) * std::pow(decay, a + b + c);
  T.reorthogonalize();
  return T;
}

/* Dense tensor in eigen-coordinates: T x_k V_k^T. */
static std::vector<double> to_eig(const TuckerTensor3D& T, const PERKIntegrator& P) {
  TuckerTensor3D E = T;
  for (int k = 0; k < 3; k++) P.eig_forward(k, T.U[k], E.U[k]);   /* fast or dense basis */
  std::vector<double> X((size_t)T.n[0] * T.n[1] * T.n[2]);
  E.to_full(X.data());
  return X;
}
static double maxabs(const std::vector<double>& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::fabs(x));
  return m;
}
static double dnorm(const std::vector<double>& a, const std::vector<double>* b = nullptr) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); i++) { double d = a[i] - (b ? (*b)[i] : 0.0); s += d * d; }
  return std::sqrt(s);
}

static int fails = 0;
static void check(bool ok, const char* what, double v, double tol) {
  std::printf("    %-62s %.3e (tol %.3g) %s\n", what, v, tol, ok ? "ok" : "FAIL");
  if (!ok) fails++;
}

int main(int argc, char** argv) {
  const int N = (argc > 1) ? std::atoi(argv[1]) : 32;
  const int r = (argc > 2) ? std::atoi(argv[2]) : 8;
  const double h = 1.0 / N, nu = 0.01;
  const double dt0 = std::min(0.2 * h * h / nu, 0.3 * h);
  std::printf("test_phi_quadrature: N=%d r=%d nu=%.3g dt=%.3e\n", N, r, nu, dt0);

  DiffusionOperators ops;
  ops.init_uniform(N, N, N, h, h, h);
  DenseMat D2[3] = {ops.D2[0][0], ops.D2[0][1], ops.D2[0][2]};   /* u-component */
  int n[3] = {N - 1, N, N}, rr[3] = {r, r, r};
  PERKIntegrator P;
  P.init(D2, n, rr, dt0, nu);
  P.ensure_d2_eig();

  const int r2[3] = {2 * r, 2 * r, 2 * r};
  TuckerTensor3D Y = smooth_tucker(n, rr, 1, 0.5);
  TuckerTensor3D G1 = smooth_tucker(n, r2, 2, 0.6);
  TuckerTensor3D G2 = G1.add(smooth_tucker(n, r2, 3, 0.6).scaled(0.05)).truncate(2 * r, 2 * r, 2 * r);

  for (double mult : {1.0, 20.0}) {
    const double dt = dt0 * mult, c2 = 0.5;
    for (int stage = 1; stage <= 2; stage++) {
      const double s = (stage == 1 ? c2 : 1.0) * dt * nu;
      TuckerTensor3D tens1[2] = {Y, G1};
      int ord1[2] = {0, 1};
      double coef1[2] = {1.0, c2 * dt};
      TuckerTensor3D tens2[4] = {Y, G1, G1, G2};
      int ord2[4] = {0, 1, 2, 2};
      double coef2[4] = {1.0, dt, -dt / c2, dt / c2};
      const TuckerTensor3D* tens = stage == 1 ? tens1 : tens2;
      const int* ord = stage == 1 ? ord1 : ord2;
      const double* coef = stage == 1 ? coef1 : coef2;
      const int J = stage == 1 ? 2 : 4;

      /* exact, dense, in eigen-coordinates */
      std::vector<double> Z((size_t)n[0] * n[1] * n[2], 0.0);
      for (int j = 0; j < J; j++) {
        std::vector<double> X = to_eig(tens[j], P);
        for (int i0 = 0; i0 < n[0]; i0++)
          for (int i1 = 0; i1 < n[1]; i1++)
            for (int i2 = 0; i2 < n[2]; i2++) {
              double z = s * (P.d2_eig[0].lam[i0] + P.d2_eig[1].lam[i1] + P.d2_eig[2].lam[i2]);
              size_t idx = ((size_t)i0 * n[1] + i1) * n[2] + i2;
              Z[idx] += coef[j] * KrylovPhiApplicator::eval_phi(z, ord[j]) * X[idx];
            }
      }
      TuckerTensor3D H = TuckerTensor3D::hosvd(Z.data(), n[0], n[1], n[2], r, r, r);
      std::vector<double> Hd(Z.size());
      H.to_full(Hd.data());
      const double e_h = dnorm(Hd, &Z);

      /* krylov (production) */
      auto t0 = clk::now();
      DenseMat blocks[3];
      PERKIntegrator::build_combined_blocks(tens, stage == 1 ? 2 : 3, blocks);
      KrylovPhiApplicator K;
      K.build_extended_blocks(P.D2s(), blocks, 2);
      TuckerTensor3D Rk = K.apply_phi_sum(s, tens, ord, coef, J, r, r, r);
      const double t_k = std::chrono::duration<double>(clk::now() - t0).count();
      /* quadrature */
      t0 = clk::now();
      TuckerTensor3D Rq = P.apply_phi_sum_quadrature(s, tens, ord, coef, J, r, r, r);
      const double t_q = std::chrono::duration<double>(clk::now() - t0).count();

      std::vector<double> Rkd = to_eig(Rk, P), Rqd = to_eig(Rq, P);
      const double qk = dnorm(Rkd, &Z) / e_h, qq = dnorm(Rqd, &Z) / e_h;
      const double dev = dnorm(Rqd, &Rkd) / e_h;
      std::printf("  dt x%-3.0f stage %d  |sL|max=%.2f  trunc err %.2e  krylov %7.1f ms  "
                  "quadrature %6.1f ms (%.0fx)\n", mult, stage,
                  s * (maxabs(P.d2_eig[0].lam) + maxabs(P.d2_eig[1].lam) +
                       maxabs(P.d2_eig[2].lam)),
                  e_h / dnorm(Z), 1e3 * t_k, 1e3 * t_q, t_k / t_q);
      std::printf("    error / dense-HOSVD error: krylov %.6f  quadrature %.6f   "
                  "(krylov basis dims %d,%d,%d of %d,%d,%d; |R_q - R_k|/trunc %.1e)\n",
                  qk, qq, K.modes[0].dim, K.modes[1].dim, K.modes[2].dim, n[0], n[1], n[2], dev);
      check(qq <= 1.0 + 1e-3, "quadrature: |R - Z| / |HOSVD_r(Z) - Z|", qq, 1.0 + 1e-3);
      check(qq <= qk + 1e-3, "quadrature not less accurate than krylov (ratio diff)", qq - qk, 1e-3);
    }
  }

  /* forcing projection: complement form vs 7-term inclusion-exclusion */
  {
    P.update_projector(Y);
    TuckerTensor3D F = smooth_tucker(n, rr, 7, 0.5);
    auto t0 = clk::now();
    TuckerTensor3D A = P.proj.project_tucker_tensor(F, 2 * r, 2 * r, 2 * r);
    const double t_ie = std::chrono::duration<double>(clk::now() - t0).count();
    t0 = clk::now();
    TuckerTensor3D B = P.proj.project_tucker_complement(F, 2 * r, 2 * r, 2 * r);
    const double t_c = std::chrono::duration<double>(clk::now() - t0).count();
    std::vector<double> Ad(Y.n[0] * Y.n[1] * Y.n[2]), Bd(Ad.size());
    A.to_full(Ad.data()); B.to_full(Bd.data());
    const double e = dnorm(Bd, &Ad) / dnorm(Ad);
    std::printf("  forcing projection: 7-term %.1f ms, complement %.1f ms (%.0fx)\n",
                1e3 * t_ie, 1e3 * t_c, t_ie / t_c);
    check(e < 1e-10, "|P_complement F - P_7term F| / |P_7term F|", e, 1e-10);
  }

  if (fails) { std::printf("FAIL: %d check(s)\n", fails); return 1; }
  std::printf("PASS\n");
  return 0;
}
