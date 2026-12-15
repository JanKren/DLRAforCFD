/*============================================================================
 * test_adaptive_step.cpp — the rank-adaptive variant (2026-12-02)
 *============================================================================
 *
 * The rank-adaptive step is the fixed-rank step with every rounding of the
 * predictor to the working rank replaced by the energy rounding T_tau
 * (round_tucker_sum_stacks_energy, PERKIntegrator::adapt_tol).
 *
 * 1. Energy rounding.  On sums of Tucker tensors with decaying spectra, the
 *    ranks it selects agree (to one) with the energy truncation
 *    truncate_adaptive_energy of the exactly assembled sum, its error is
 *    within a factor 1.5 of that truncation's, and a start far below the
 *    needed rank is widened to it.
 *
 * 2. Fixed-rank limit.  With r_min = r_max = r and a tolerance below round-
 *    off, the rounding keeps rank r and the adaptive step is the fixed-rank
 *    step: velocities agree to round-off over a few steps.
 *
 * 3. Sampling.  Adaptive steps with points and fibres and with DEIM slices
 *    (DLRA_CONV_SAMPLING=slices) agree to round-off, with the same ranks.
 *============================================================================*/
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>
#include "dlra_ns.h"

static std::mt19937 gen(20261202);
static std::normal_distribution<double> nd(0.0, 1.0);

static double rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); i++) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
  return std::sqrt(d / (n + 1e-300));
}
static std::vector<double> full(const TuckerTensor3D& T) {
  std::vector<double> f((size_t)T.n[0] * T.n[1] * T.n[2]);
  T.to_full(f.data());
  return f;
}

/* smooth factors, geometrically decaying core: the spectra of the solver's sums */
static TuckerSumGroup smooth_group(const int n[3], const int q[3], int L, double decay) {
  std::vector<double> c((size_t)q[0] * q[1] * q[2]);
  for (int k3 = 0; k3 < q[2]; k3++)
    for (int k2 = 0; k2 < q[1]; k2++)
      for (int k1 = 0; k1 < q[0]; k1++)
        c[k1 + q[0] * (k2 + q[1] * k3)] = nd(gen) * std::pow(decay, k1 + 1.3 * k2 + 0.8 * k3);
  TuckerSumGroup g = TuckerSumGroup::shared_core(c, q);
  DenseMat B[3];
  for (int k = 0; k < 3; k++) {
    B[k] = DenseMat(n[k], q[k]);
    for (int j = 0; j < q[k]; j++)
      for (int i = 0; i < n[k]; i++)
        B[k](i, j) = std::cos(M_PI * (j + 0.5) * (i + 0.5) / n[k] + 0.3 * j) + 0.01 * nd(gen);
  }
  for (int l = 0; l < L; l++) {
    const double a = 0.2 * std::pow(40.0, (L > 1) ? (double)l / (L - 1) : 0.0);
    DenseMat A[3];
    for (int k = 0; k < 3; k++) {
      A[k] = B[k];
      for (int j = 0; j < q[k]; j++)
        for (int i = 0; i < n[k]; i++) {
          const double x = (double)i / (n[k] - 1);
          A[k](i, j) *= std::exp(-a * x * x);
        }
    }
    g.push(std::exp(-0.4 * l), A[0], A[1], A[2]);
  }
  return g;
}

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

/* ------------------------------------------------------- 1. energy rounding */
static int test_energy_rounding(int start_r) {
  const int n[3] = {48, 40, 56}, q[3] = {14, 12, 16};
  std::vector<TuckerSumGroup> groups = {smooth_group(n, q, 9, 0.45), smooth_group(n, q, 5, 0.55)};
  TuckerTensor3D exact = assemble(groups, n);
  std::vector<double> X = full(exact);
  const std::vector<TuckerSumStack> st = tucker_sum_stacks(groups);
  int fails = 0;
  for (double tol : {1e-2, 1e-4, 1e-6}) {
    TuckerTensor3D D = exact.truncate_adaptive_energy(tol, 1, 40);
    const int cap[3] = {40, 40, 40}, start[3] = {start_r, start_r, start_r};
    TuckerTensor3D R = round_tucker_sum_stacks_energy(st, n, tol, 1, cap, start, 10, 0x5EEDu);
    const double eD = rel_diff(full(D), X), eR = rel_diff(full(R), X);
    bool ok = eR <= 1.5 * eD + 1e-14;
    for (int k = 0; k < 3; k++) ok = ok && std::abs(R.r[k] - D.r[k]) <= 1;
    printf("  tol %.0e start %2d: ranks dense (%d,%d,%d) rounded (%d,%d,%d); error dense %.2e"
           " rounded %.2e  %s\n", tol, start_r, D.r[0], D.r[1], D.r[2], R.r[0], R.r[1], R.r[2],
           eD, eR, ok ? "PASS" : "FAIL");
    fails += !ok;
  }
  return fails;
}

/* ------------------------------------------------------------- 2./3. steps */
static void make(DLRAMomentum& d, int N, int r, bool slices) {
  const double h = 1.0 / N, nu = 1e-2, dt = std::min(0.2 * h * h / nu, 0.3 * h);
  srand(11);
  d.init(N, N, N, h, h, h, nu, dt, r, r, r, 1.0);
  d.init_pressure(PressureCorrectionSIMPLE::PISO, r, r, r, 30);
  d.pv_coupling.set_piso();
  for (int c = 0; c < 3; c++) d.perk[c].conv_fibers = !slices;   /* = DLRA_CONV_SAMPLING */
}
static double vel_diff(const DLRAMomentum& a, const DLRAMomentum& b) {
  double s = 0.0;
  for (int c = 0; c < 3; c++) s = std::max(s, rel_diff(full(a.Y[c]), full(b.Y[c])));
  return s;
}

static int test_fixed_rank_limit(int N, int r, int steps) {
  DLRAMomentum f, a;
  make(f, N, r, false);
  make(a, N, r, false);
  double e = 0.0;
  for (int s = 0; s < steps; s++) {
    f.step_piso_tucker();
    a.step_simple_tucker_adaptive(1e-15, r, r);
    e = std::max(e, vel_diff(a, f));
  }
  bool ok = e < 1e-10;
  for (int c = 0; c < 3; c++)
    for (int k = 0; k < 3; k++) ok = ok && a.Y[c].r[k] == f.Y[c].r[k];
  printf("  N=%d r=%d, %d steps: max |u_adaptive - u_fixed| / |u_fixed| %.1e  %s\n", N, r, steps, e,
         ok ? "PASS" : "FAIL");
  return !ok;
}

static int test_sampling(int N, int r0, double tol, int steps) {
  DLRAMomentum fib, sli;
  make(fib, N, r0, false);
  make(sli, N, r0, true);
  double e = 0.0;
  bool same = true;
  for (int s = 0; s < steps; s++) {
    fib.step_simple_tucker_adaptive(tol, 2, 16);
    sli.step_simple_tucker_adaptive(tol, 2, 16);
    e = std::max(e, vel_diff(fib, sli));
    for (int c = 0; c < 3; c++)
      for (int k = 0; k < 3; k++) same = same && fib.Y[c].r[k] == sli.Y[c].r[k];
  }
  const bool ok = e < 1e-10 && same;
  printf("  N=%d tol %.0e, %d steps: |u_fibres - u_slices| / |u_slices| %.1e, ranks u (%d,%d,%d)"
         " v (%d,%d,%d) w (%d,%d,%d), equal: %s  %s\n", N, tol, steps, e,
         fib.Y[0].r[0], fib.Y[0].r[1], fib.Y[0].r[2], fib.Y[1].r[0], fib.Y[1].r[1], fib.Y[1].r[2],
         fib.Y[2].r[0], fib.Y[2].r[1], fib.Y[2].r[2], same ? "yes" : "no", ok ? "PASS" : "FAIL");
  return !ok;
}

int main() {
  int fails = 0;
  printf("1. energy rounding of a Tucker sum vs energy truncation of the assembled sum\n");
  fails += test_energy_rounding(12);
  fails += test_energy_rounding(2);
  printf("2. fixed-rank limit (tol below round-off, r_min = r_max = r)\n");
  fails += test_fixed_rank_limit(16, 4, 4);
  fails += test_fixed_rank_limit(20, 6, 3);
  printf("3. adaptive steps: points and fibres vs DEIM slices\n");
  fails += test_sampling(20, 4, 1e-4, 4);
  printf(fails ? "\nFAILED: %d\n" : "\nALL PASS\n", fails);
  return fails ? 1 : 0;
}
