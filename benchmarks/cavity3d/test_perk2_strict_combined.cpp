/* Numerical-equivalence + wall-time validation for step_perk2_strict_combined.
 *
 * Compares the existing separate-φ step_perk2_strict against the new
 * combined-Krylov + linear-integrand step_perk2_strict_combined on a
 * synthetic stiff linear ODE (Y' = ν L Y + F, with F a fixed forcing
 * Tucker — the simplest setting that exercises both stages).  Both
 * methods should produce numerically equivalent results (identical PERK2
 * order conditions, just rearranged); the combined method should be
 * faster.
 *
 * Run: ./test_perk2_strict_combined [N=24] [r=4] [steps=20] [krylov_m=1]
 */

#include "perk_integrator.h"
#include "tucker.h"
#include <cstdio>
#include <chrono>
#include <vector>
#include <random>
#include <cmath>

using clk = std::chrono::high_resolution_clock;

/* Build the standard 1D second-difference Laplacian (negated, Dirichlet). */
static DenseMat build_laplacian(int N) {
  DenseMat A(N, N);
  for (int i = 0; i < N; i++) {
    A(i, i) = -2.0;
    if (i > 0)     A(i, i - 1) = 1.0;
    if (i + 1 < N) A(i, i + 1) = 1.0;
  }
  return A;
}

static TuckerTensor3D random_orthonormal_tucker(int N, int r,
                                                std::mt19937_64& rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  TuckerTensor3D T;
  T.n[0] = T.n[1] = T.n[2] = N;
  T.r[0] = T.r[1] = T.r[2] = r;
  T.core.resize(r * r * r);
  for (int i = 0; i < r * r * r; i++) T.core[i] = nd(rng);
  for (int k = 0; k < 3; k++) {
    DenseMat U(N, r);
    for (int j = 0; j < r; j++)
      for (int i = 0; i < N; i++)
        U(i, j) = nd(rng);
    DenseMat Q, R;
    U.qr(Q, R);
    /* qr returns reduced Q of shape (N, min(N, r)) */
    T.U[k] = Q;
  }
  return T;
}

static double rel_frobenius_error(const TuckerTensor3D& A,
                                   const TuckerTensor3D& B) {
  int total = A.n[0] * A.n[1] * A.n[2];
  std::vector<double> Af(total), Bf(total);
  A.to_full(Af.data());
  B.to_full(Bf.data());
  double diff_sq = 0.0, ref_sq = 0.0;
  for (int i = 0; i < total; i++) {
    double d = Af[i] - Bf[i];
    diff_sq += d * d;
    ref_sq  += Bf[i] * Bf[i];
  }
  return std::sqrt(diff_sq / std::max(ref_sq, 1e-300));
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);

  int N        = (argc > 1) ? std::atoi(argv[1]) : 24;
  int r        = (argc > 2) ? std::atoi(argv[2]) : 4;
  int n_steps  = (argc > 3) ? std::atoi(argv[3]) : 20;
  int krylov_m = (argc > 4) ? std::atoi(argv[4]) : 1;

  printf("=== step_perk2_strict_combined validation ===\n");
  printf("N=%d, r=%d, steps=%d, krylov_m=%d\n\n", N, r, n_steps, krylov_m);

  /* Build operator and initial condition. */
  DenseMat A = build_laplacian(N);
  DenseMat D2_arr[3] = {A, A, A};

  std::mt19937_64 rng(12345);
  TuckerTensor3D Y0 = random_orthonormal_tucker(N, r, rng);

  /* A fixed forcing tensor F (full grid).  G(Y) = F (constant) — keeps
   * stage 1 and 2 forcing terms distinct so phi_2 contributes
   * non-trivially. */
  TuckerTensor3D F = random_orthonormal_tucker(N, r, rng);
  std::vector<double> F_full(N * N * N);
  F.to_full(F_full.data());

  auto eval_G = [&](const TuckerTensor3D& /*Y*/, double* out) {
    /* G(Y) = F (constant — purely stiff regime test) */
    for (int i = 0; i < N * N * N; i++) out[i] = F_full[i];
  };

  /* Configure two integrators with identical parameters. */
  int n_dims[3] = {N, N, N};
  int r_dims[3] = {r, r, r};
  double dt_init = 1.0e-3;
  double nu = 1.0e-2;
  auto setup_integrator = [&]() {
    PERKIntegrator perk;
    perk.use_krylov_exp = true;
    perk.krylov_exp_depth = krylov_m;
    perk.init(D2_arr, n_dims, r_dims, dt_init, nu);
    return perk;
  };

  PERKIntegrator perk_a = setup_integrator();
  PERKIntegrator perk_b = setup_integrator();

  /* Warm-up + measured runs.  Time over n_steps PERK2-strict steps each. */
  TuckerTensor3D Ya = Y0;
  TuckerTensor3D Yb = Y0;
  double dt = dt_init;

  /* warmup */
  Ya = perk_a.step_perk2_strict(Ya, eval_G, dt, krylov_m);
  Yb = perk_b.step_perk2_strict_combined(Yb, eval_G, dt, krylov_m);
  Ya = Y0;
  Yb = Y0;

  /* Single-step error first — diagnoses whether the difference is per-step
   * Krylov approximation noise (which compounds) or a structural bug. */
  TuckerTensor3D Ya_one = perk_a.step_perk2_strict(Y0, eval_G, dt, krylov_m);
  TuckerTensor3D Yb_one = perk_b.step_perk2_strict_combined(Y0, eval_G, dt, krylov_m);
  double err_one = rel_frobenius_error(Ya_one, Yb_one);
  printf("Single step (krylov_m=%d):\n", krylov_m);
  printf("  rel Frob err sep vs combined: %.3e\n\n", err_one);

  /* Convergence study: as krylov_m grows, both methods should converge
   * to the same dense-operator answer (full eigenbasis). */
  printf("Single-step convergence in krylov_m:\n");
  printf("  %-10s %s\n", "krylov_m", "rel err sep vs combined");
  for (int km : {1, 2, 4, 8}) {
    PERKIntegrator pa = setup_integrator();
    PERKIntegrator pb = setup_integrator();
    TuckerTensor3D Y_a = pa.step_perk2_strict(Y0, eval_G, dt, km);
    TuckerTensor3D Y_b = pb.step_perk2_strict_combined(Y0, eval_G, dt, km);
    double e = rel_frobenius_error(Y_a, Y_b);
    printf("  %-10d %.3e\n", km, e);
  }

  /* Multi-step timing run (separate from convergence study). */
  auto t0 = clk::now();
  for (int s = 0; s < n_steps; s++)
    Ya = perk_a.step_perk2_strict(Ya, eval_G, dt, krylov_m);
  auto t_sep = clk::now() - t0;

  t0 = clk::now();
  for (int s = 0; s < n_steps; s++)
    Yb = perk_b.step_perk2_strict_combined(Yb, eval_G, dt, krylov_m);
  auto t_combined = clk::now() - t0;

  double ms_sep = std::chrono::duration<double, std::milli>(t_sep).count();
  double ms_comb = std::chrono::duration<double, std::milli>(t_combined).count();

  double rel_err = rel_frobenius_error(Ya, Yb);

  printf("\nAfter %d steps (dt=%.1e, krylov_m=%d):\n", n_steps, dt, krylov_m);
  printf("  separate-φ  : %8.2f ms total  (%6.3f ms/step)\n",
         ms_sep, ms_sep / n_steps);
  printf("  combined-φ  : %8.2f ms total  (%6.3f ms/step)\n",
         ms_comb, ms_comb / n_steps);
  printf("  speedup     : %.2fx\n", ms_sep / ms_comb);
  printf("  rel Frob err: %.3e\n", rel_err);

  return 0;
}
