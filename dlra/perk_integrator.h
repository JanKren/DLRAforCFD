/*============================================================================
 * perk_integrator.h — PERK-DEIM Integrator for 3D Tucker DLRA
 *============================================================================
 *
 * Projected Exponential Runge-Kutta with DEIM (PERK-DEIM):
 *
 *   PERK1 (exponential Euler):
 *     u* = exp(hL) u + h exp(hL) P_Y[G(u)]
 *
 *   PERK2 (exponential midpoint, second-order):
 *     G1 = P_Y[G(u^n)]
 *     u_half = exp(h/2 L) u + h/2 exp(h/2 L) G1
 *     G2 = P_Y_half[G(u_half)]
 *     u* = exp(hL) u + h exp(h/2 L) G2
 *
 * The diffusion operator L has Kronecker-sum structure:
 *   L = nu * (D2x ⊗ I ⊗ I + I ⊗ D2y ⊗ I + I ⊗ I ⊗ D2z)
 *
 * so exp(dt * L) = exp(dt*nu*D2x) ⊗ exp(dt*nu*D2y) ⊗ exp(dt*nu*D2z)
 *
 * This is RANK-PRESERVING in Tucker format.
 *============================================================================*/
#ifndef PERK_INTEGRATOR_H
#define PERK_INTEGRATOR_H

#include <cstring>
#include "tucker.h"
#include "deim.h"
#include "fast_r2r.h"
#include <functional>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>

/* 2026-06 projector audit instrumentation: optional override of the
 * Augmented3r (inclusion-exclusion) intermediate truncation-rank multiple.
 * Default 2 reproduces the historical HEAD behaviour (proj_r = 2r for all
 * projector kinds); DLRA_AUG_TRUNC_MULT=3 gives the 3r-aug path its full
 * natural rank 3r.  Applies only to the Augmented3r dispatch branch. */
inline int dlra_aug_trunc_mult() {
  static int v = 0;
  if (v == 0) {
    const char* e = std::getenv("DLRA_AUG_TRUNC_MULT");
    v = (e && std::atoi(e) >= 1) ? std::atoi(e) : 2;
  }
  return v;
}

/*============================================================================
 * Profiling: global timing accumulators for the DLRA pipeline.
 * Enable with StepTimings::enabled = true before the time loop.
 *============================================================================*/
struct StepTimings {
  double deim_build;     /* QDEIM pivoted QR */
  double conv_slices;    /* convection slice evaluation */
  double deim_project;   /* Tucker-native DEIM projection */
  double diffusion_exp;  /* Kronecker-product exponential */
  double krylov_build;   /* Krylov basis construction (combined approach) */
  double tucker_arith;   /* Tucker add + truncate */
  double poisson;        /* low-rank Poisson solve */
  double pressure_grad;  /* pressure gradient computation */
  double vel_correct;    /* velocity correction + truncation */
  double ortho_conv;     /* dense orthogonal RHS eval+projection (O(n^3) path) */
  double sy_total;       /* tangent-Stokes corrector: whole correct_tangent_stokes */
  double sy_projection;  /* tangent-Stokes: S_Y oblique projections (nested in sy_total) */
  double sy_precond;     /* tangent-Stokes: Lambda^-1 Poisson preconditioner (nested in sy_total) */

  bool enabled;
  int n_steps;

  StepTimings() { reset(); }

  void reset() {
    deim_build = conv_slices = deim_project = diffusion_exp = 0.0;
    krylov_build = tucker_arith = poisson = pressure_grad = vel_correct = 0.0;
    ortho_conv = 0.0;
    sy_total = sy_projection = sy_precond = 0.0;
    enabled = false;
    n_steps = 0;
  }

  /* Note: conv_slices fires INSIDE deim_project (nested timers).
   * The total subtracts conv_slices from deim_project to avoid double-counting.
   * "DEIM projection" in the print output is pure projection algebra only. */
  double total() const {
    /* deim_project includes conv_slices; subtract to get non-overlapping sum */
    double deim_pure = std::max(deim_project - conv_slices, 0.0);
    return deim_build + conv_slices + deim_pure + diffusion_exp
         + krylov_build + tucker_arith + poisson + pressure_grad + vel_correct
         + ortho_conv + sy_total;  /* sy_projection/sy_precond are nested in sy_total */
  }

  void print(const char* label = "DLRA") const {
    double t = total();
    if (t <= 0 || n_steps <= 0) return;
    double ms = 1000.0;
    double deim_pure = std::max(deim_project - conv_slices, 0.0);
    printf("\n  %-24s %10s %10s %8s\n", label, "Total(ms)", "Per-step", "Frac");
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "DEIM build (QDEIM)",
           deim_build*ms, deim_build*ms/n_steps, 100*deim_build/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Convection slices",
           conv_slices*ms, conv_slices*ms/n_steps, 100*conv_slices/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "DEIM projection",
           deim_pure*ms, deim_pure*ms/n_steps, 100*deim_pure/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Diffusion exponential",
           diffusion_exp*ms, diffusion_exp*ms/n_steps, 100*diffusion_exp/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Krylov build (combined)",
           krylov_build*ms, krylov_build*ms/n_steps, 100*krylov_build/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Tucker add+truncate",
           tucker_arith*ms, tucker_arith*ms/n_steps, 100*tucker_arith/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Poisson solve",
           poisson*ms, poisson*ms/n_steps, 100*poisson/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Pressure gradient",
           pressure_grad*ms, pressure_grad*ms/n_steps, 100*pressure_grad/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Velocity correction",
           vel_correct*ms, vel_correct*ms/n_steps, 100*vel_correct/t);
    printf("  %-24s %10.2f %10.2f %7.0f%%\n", "Ortho RHS eval+proj",
           ortho_conv*ms, ortho_conv*ms/n_steps, 100*ortho_conv/t);
    if (sy_total > 0) {
      double sy_resid = std::max(sy_total - sy_projection - sy_precond, 0.0);
      printf("  %-24s %10.2f %10.2f %7.0f%%\n", "TS corrector (total)",
             sy_total*ms, sy_total*ms/n_steps, 100*sy_total/t);
      printf("  %-24s %10.2f %10.2f %7.0f%%\n", "  TS S_Y projection",
             sy_projection*ms, sy_projection*ms/n_steps, 100*sy_projection/t);
      printf("  %-24s %10.2f %10.2f %7.0f%%\n", "  TS precond (Poisson)",
             sy_precond*ms, sy_precond*ms/n_steps, 100*sy_precond/t);
      printf("  %-24s %10.2f %10.2f %7.0f%%\n", "  TS residual (orth+g+d)",
             sy_resid*ms, sy_resid*ms/n_steps, 100*sy_resid/t);
    }
    printf("  %-24s %10.2f %10.2f\n", "TOTAL",
           t*ms, t*ms/n_steps);
  }
};

/* Global instance — zero overhead when disabled */
inline StepTimings& g_timings() {
  static StepTimings t;
  return t;
}

/* σ-ratio diagnostic CSV.  When non-null, the cavity step writes a row per
 * component per call: step, comp, mode-0 ratio, mode-1 ratio, mode-2 ratio.
 * Used by the `sigma_ratio_trajectory` benchmark to determine the adaptive-
 * projector threshold (Phase 1 of the rank-based projector plan). */
inline FILE*& g_sigma_ratio_csv() {
  static FILE* f = nullptr;
  return f;
}

/* Helper: RAII timer that accumulates into a target */
struct ScopedTimer {
  double& target;
  std::chrono::high_resolution_clock::time_point start;
  bool active;
  ScopedTimer(double& t, bool enabled)
      : target(t), active(enabled) {
    if (active) start = std::chrono::high_resolution_clock::now();
  }
  ~ScopedTimer() {
    if (active) {
      auto end = std::chrono::high_resolution_clock::now();
      target += std::chrono::duration<double>(end - start).count();
    }
  }
};

/*============================================================================
 * Matrix exponential via eigendecomposition (for symmetric matrices)
 *
 * Since all our diffusion operators (1D Laplacians) are symmetric,
 * we use: exp(A) = V * diag(exp(lambda_i)) * V^T
 *
 * This is exact up to machine precision and requires only LAPACK dsyev.
 * For non-symmetric A, falls back to scaling-and-squaring with Padé [13/13].
 *============================================================================*/
class MatrixExponential {
 public:
  static DenseMat compute(const DenseMat& A) {
    int n = A.rows;
    assert(A.cols == n);

    /* Check symmetry */
    bool is_symmetric = true;
    for (int i = 0; i < n && is_symmetric; i++)
      for (int j = i+1; j < n && is_symmetric; j++)
        if (std::fabs(A(i,j) - A(j,i)) > 1e-14 * (std::fabs(A(i,j)) + 1.0))
          is_symmetric = false;

    if (is_symmetric)
      return compute_symmetric(A);
    else
      return compute_general(A);
  }

  /*------------------------------------------------------------------------
   * Symmetric case: exp(A) = V diag(exp(lambda)) V^T via LAPACK dsyev
   *----------------------------------------------------------------------*/
  static DenseMat compute_symmetric(const DenseMat& A) {
    int n = A.rows;
    DenseMat V = A; /* dsyev overwrites with eigenvectors */
    std::vector<double> lambda(n);

    int lwork = -1;
    double work_query;
    int info;
    char jobz = 'V', uplo = 'U';
    dsyev_(&jobz, &uplo, &n, V.ptr(), &n, lambda.data(),
           &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &n, V.ptr(), &n, lambda.data(),
           work.data(), &lwork, &info);

    /* exp(A) = V * diag(exp(lambda)) * V^T */
    /* = sum_i exp(lambda_i) * v_i * v_i^T */
    DenseMat expA(n, n, 0.0);
    for (int k = 0; k < n; k++) {
      double el = std::exp(lambda[k]);
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
          expA(i, j) += el * V(i, k) * V(j, k);
    }
    return expA;
  }

  /*------------------------------------------------------------------------
   * General case: scaling-and-squaring with Padé [13/13]
   * (Higham, "The Scaling and Squaring Method for the Matrix Exponential
   * Revisited", SIAM J. Matrix Anal. Appl. 26(4), 2005)
   *----------------------------------------------------------------------*/
  static DenseMat compute_general(const DenseMat& A) {
    int n = A.rows;

    /* 1-norm */
    double norm_A = 0.0;
    for (int j = 0; j < n; j++) {
      double col_sum = 0.0;
      for (int i = 0; i < n; i++) col_sum += std::fabs(A(i,j));
      norm_A = std::max(norm_A, col_sum);
    }

    /* Scaling */
    int s = std::max(0, (int)std::ceil(std::log2(norm_A / 5.37)));
    double scale = 1.0 / std::pow(2.0, s);

    DenseMat As(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        As(i, j) = A(i, j) * scale;

    /* Padé [13/13] coefficients (Higham, Table 10.2) */
    static const double b[] = {
      64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
      1187353796428800.0, 129060195264000.0, 10559470521600.0,
      670442572800.0, 33522128640.0, 1323241920.0,
      40840800.0, 960960.0, 16380.0, 182.0, 1.0
    };

    /* Powers of As */
    DenseMat A2, A4, A6;
    DenseMat::gemm(As, As, A2);
    DenseMat::gemm(A2, A2, A4);
    DenseMat::gemm(A4, A2, A6);

    /* U = As * (b[13]*A6 + b[11]*A4 + b[9]*A2 + b[7]*I) * A6
     *   + As * (b[5]*A4 + b[3]*A2 + b[1]*I)
     * V = (b[12]*A6 + b[10]*A4 + b[8]*A2 + b[6]*I) * A6
     *   + (b[4]*A4 + b[2]*A2 + b[0]*I)
     */

    /* W1 = b[13]*A6 + b[11]*A4 + b[9]*A2 + b[7]*I */
    DenseMat W1(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        W1(i,j) = b[13]*A6(i,j) + b[11]*A4(i,j) + b[9]*A2(i,j)
                 + ((i==j) ? b[7] : 0.0);
    /* W1 = W1 * A6 */
    DenseMat W1A6;
    DenseMat::gemm(W1, A6, W1A6);

    /* W2 = b[5]*A4 + b[3]*A2 + b[1]*I */
    DenseMat W2(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        W2(i,j) = b[5]*A4(i,j) + b[3]*A2(i,j)
                 + ((i==j) ? b[1] : 0.0);

    /* U_part = W1A6 + W2 */
    DenseMat U_part(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        U_part(i,j) = W1A6(i,j) + W2(i,j);

    /* U = As * U_part */
    DenseMat U_mat;
    DenseMat::gemm(As, U_part, U_mat);

    /* W3 = b[12]*A6 + b[10]*A4 + b[8]*A2 + b[6]*I */
    DenseMat W3(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        W3(i,j) = b[12]*A6(i,j) + b[10]*A4(i,j) + b[8]*A2(i,j)
                 + ((i==j) ? b[6] : 0.0);
    DenseMat W3A6;
    DenseMat::gemm(W3, A6, W3A6);

    /* W4 = b[4]*A4 + b[2]*A2 + b[0]*I */
    DenseMat W4(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        W4(i,j) = b[4]*A4(i,j) + b[2]*A2(i,j)
                 + ((i==j) ? b[0] : 0.0);

    /* V = W3A6 + W4 */
    DenseMat V_mat(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        V_mat(i,j) = W3A6(i,j) + W4(i,j);

    /* Numerator = V + U, Denominator = V - U */
    DenseMat num(n, n), den(n, n);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        num(i,j) = V_mat(i,j) + U_mat(i,j);
        den(i,j) = V_mat(i,j) - U_mat(i,j);
      }

    /* Solve: den * expA = num */
    den.lu_solve(num);
    DenseMat expA = num;

    /* Squaring */
    for (int i = 0; i < s; i++) {
      DenseMat tmp;
      DenseMat::gemm(expA, expA, tmp);
      expA = tmp;
    }

    return expA;
  }
};

/*============================================================================
 * KrylovPhiApplicator — Krylov subspace evaluation of φ-functions
 *
 * Applies φ_k(h·L) to a Tucker tensor G, where:
 *   L = ν(D₂ₓ ⊗ I ⊗ I + I ⊗ D₂ᵧ ⊗ I + I ⊗ I ⊗ D₂ᵤ)
 *
 * Key insight: φ_k of a Kronecker sum does NOT factorize as a Kronecker
 * product of 1D φ_k's (unlike exp). We use Krylov projection:
 *
 *   1. Build block Krylov space K_m(D₂_k, U_k) for each mode k
 *   2. Project D₂_k onto Krylov space → small matrix H_k
 *   3. Diagonalize H_k → apply φ_k entry-wise on Kronecker-sum eigenvalues
 *   4. HOSVD truncation in reduced space → map back to full space
 *
 * Cost: O(m·n²·r) per mode (Krylov basis) + O((mr)³) reduced problem
 * vs. O(n³) for dense approach (reconstructing full eigendecomposition)
 *
 * Reference: Carrel & Vandereycken, "Projected exponential methods for
 * stiff dynamical low-rank approximation problems", Section 4.
 *============================================================================*/
class KrylovPhiApplicator {
 public:
  struct ModeKrylov {
    DenseMat Q;                  /* n_k × dim_k, orthonormal Krylov basis */
    DenseMat P;                  /* dim_k × dim_k, eigenvectors of H_k */
    std::vector<double> evals;   /* dim_k eigenvalues of Q^T D₂_k Q */
    int dim;                     /* actual Krylov dimension */
  };

  ModeKrylov modes[3];

  /*------------------------------------------------------------------------
   * Build block Krylov bases for all 3 modes.
   *
   * D2[k] : 1D Laplacian for mode k (symmetric, n_k × n_k)
   * G     : Tucker tensor whose factors define the starting blocks
   * depth : Krylov depth (basis has up to depth × r_k columns per mode)
   *----------------------------------------------------------------------*/
  void build(const DenseMat D2[3], const TuckerTensor3D& G, int depth = 5) {
    for (int k = 0; k < 3; k++)
      build_mode(D2[k], G.U[k], depth, modes[k]);
  }

  /*------------------------------------------------------------------------
   * Apply φ_order(scaling · L) to Tucker tensor G.
   *
   * scaling : h·ν (or h/2·ν for half step)
   * G       : input Tucker tensor (must match the one used in build())
   * phi_order : 0 → exp, 1 → φ₁, 2 → φ₂
   * r0,r1,r2 : target output ranks
   *----------------------------------------------------------------------*/
  TuckerTensor3D apply_phi(double scaling,
                            const TuckerTensor3D& G,
                            int phi_order,
                            int r0, int r1, int r2) const {
    int d[3];
    for (int k = 0; k < 3; k++) d[k] = modes[k].dim;

    /* Step 1: Project G into Krylov eigenbasis.
     * General form: alpha_k = Q_k^T G.U[k],  eig_factor_k = P_k^T alpha_k.
     * For polynomial Krylov where U is the first block: alpha = [I; 0],
     * so P^T [I; 0] = first r rows of P^T. Extended Krylov needs general form. */
    DenseMat eig_factor[3];
    for (int k = 0; k < 3; k++) {
      DenseMat alpha;
      DenseMat::gemm(modes[k].Q, G.U[k], alpha, 1.0, 0.0, true, false);
      DenseMat::gemm(modes[k].P, alpha, eig_factor[k], 1.0, 0.0, true, false);
    }

    /* Step 2: Reconstruct full tensor in eigenbasis.
     * Create a temporary Tucker with eigenbasis factors and call to_full. */
    TuckerTensor3D temp;
    temp.n[0] = d[0]; temp.n[1] = d[1]; temp.n[2] = d[2];
    temp.r[0] = G.r[0]; temp.r[1] = G.r[1]; temp.r[2] = G.r[2];
    temp.core = G.core;
    for (int k = 0; k < 3; k++) temp.U[k] = eig_factor[k];

    std::vector<double> T_eig(d[0] * d[1] * d[2]);
    temp.to_full(T_eig.data());

    /* Step 3: Apply φ entry-wise using Kronecker-sum eigenvalues.
     * z = scaling · (γ₀ᵢ + γ₁ⱼ + γ₂ₖ) */
    for (int i = 0; i < d[0]; i++)
      for (int j = 0; j < d[1]; j++)
        for (int kk = 0; kk < d[2]; kk++) {
          double z = scaling * (modes[0].evals[i]
                              + modes[1].evals[j]
                              + modes[2].evals[kk]);
          T_eig[i * d[1] * d[2] + j * d[2] + kk] *= eval_phi(z, phi_order);
        }

    /* Step 4: HOSVD truncation in eigenbasis.
     * φ of a Kronecker sum is NOT rank-preserving (unlike exp), so we
     * keep the full Krylov rank here and let the caller truncate. */
    TuckerTensor3D T_red = TuckerTensor3D::hosvd(
        T_eig.data(), d[0], d[1], d[2],
        std::min(r0, d[0]), std::min(r1, d[1]), std::min(r2, d[2]));

    /* Step 5: Map back to physical space.
     * Result factor = Q_k · P_k · T_red.U[k] */
    for (int k = 0; k < 3; k++) {
      DenseMat PU;
      DenseMat::gemm(modes[k].P, T_red.U[k], PU);
      DenseMat QP;
      DenseMat::gemm(modes[k].Q, PU, QP);
      T_red.U[k] = QP;
      T_red.n[k] = G.n[k];
    }

    return T_red;
  }

  /*------------------------------------------------------------------------
   * Apply exp(scaling · D₂_k) · U_k via Krylov for one mode.
   * Rank-preserving: output is n_k × r_k, same as U_k.
   * Cost: O(m·n·r) (with tridiagonal D₂) vs O(n²·r) for precomputed exp.
   *----------------------------------------------------------------------*/
  static DenseMat apply_exp_mode(const DenseMat& D2, const DenseMat& U,
                                  double scaling, int depth) {
    ModeKrylov mode;
    build_mode(D2, U, depth, mode);
    int dk = mode.dim, rk = U.cols;

    /* P^T · [I_rk; 0] gives first rk columns of P^T */
    DenseMat PtI(dk, rk);
    for (int j = 0; j < rk; j++)
      for (int i = 0; i < dk; i++)
        PtI(i, j) = mode.P(j, i);

    /* Apply exp(scaling · λ_i) row-wise */
    for (int j = 0; j < rk; j++)
      for (int i = 0; i < dk; i++)
        PtI(i, j) *= std::exp(scaling * mode.evals[i]);

    /* Result = Q · P · PtI */
    DenseMat PU;
    DenseMat::gemm(mode.P, PtI, PU);
    DenseMat result;
    DenseMat::gemm(mode.Q, PU, result);
    return result;
  }

  /*------------------------------------------------------------------------
   * Build block Krylov basis for one mode.
   *
   * D2   : 1D Laplacian (symmetric, n × n)
   * U    : starting block (n × r, orthonormal columns from Tucker factor)
   * depth: number of Krylov iterations
   * mode : output — Q (basis), P (eigenvectors), evals, dim
   *----------------------------------------------------------------------*/
  static void build_mode(const DenseMat& D2, const DenseMat& U_start,
                          int depth, ModeKrylov& mode) {
    int n = D2.rows;
    int r = U_start.cols;
    int max_dim = std::min(depth * r, n);

    /* Preallocate Q with max_dim columns */
    DenseMat Q(n, max_dim);

    /* First block = U_start (already orthonormal from Tucker) */
    for (int j = 0; j < r; j++)
      for (int i = 0; i < n; i++)
        Q(i, j) = U_start(i, j);
    int dim = r;

    for (int block = 1; block < depth && dim + r <= max_dim; block++) {
      /* Extract last r columns */
      DenseMat last_r(n, r);
      for (int j = 0; j < r; j++)
        for (int i = 0; i < n; i++)
          last_r(i, j) = Q(i, dim - r + j);

      /* W = D2 · last_r */
      DenseMat W;
      DenseMat::gemm(D2, last_r, W);

      /* Orthogonalize W against Q[:, 0:dim] (double pass for stability) */
      DenseMat Q_active(n, dim);
      for (int j = 0; j < dim; j++)
        for (int i = 0; i < n; i++)
          Q_active(i, j) = Q(i, j);

      for (int pass = 0; pass < 2; pass++) {
        DenseMat coeff;
        DenseMat::gemm(Q_active, W, coeff, 1.0, 0.0, true, false);
        DenseMat proj;
        DenseMat::gemm(Q_active, coeff, proj);
        for (int j = 0; j < r; j++)
          for (int i = 0; i < n; i++)
            W(i, j) -= proj(i, j);
      }

      /* QR of W */
      DenseMat Q_new, R_new;
      W.qr(Q_new, R_new);

      /* Check rank deficiency */
      double tol = 1e-12 * D2.frobenius_norm();
      int add = 0;
      for (int j = 0; j < std::min(r, Q_new.cols); j++) {
        if (std::fabs(R_new(j, j)) > tol)
          add++;
        else
          break;
      }
      if (add == 0) break;

      add = std::min(add, max_dim - dim);
      for (int j = 0; j < add; j++)
        for (int i = 0; i < n; i++)
          Q(i, dim + j) = Q_new(i, j);
      dim += add;
    }

    /* Trim Q to actual dimension */
    mode.Q.resize(n, dim);
    for (int j = 0; j < dim; j++)
      for (int i = 0; i < n; i++)
        mode.Q(i, j) = Q(i, j);

    /* Project D2: H = Q^T D2 Q (symmetric, dim × dim) */
    DenseMat D2Q;
    DenseMat::gemm(D2, mode.Q, D2Q);
    DenseMat H;
    DenseMat::gemm(mode.Q, D2Q, H, 1.0, 0.0, true, false);

    /* Eigendecompose H (symmetric) via LAPACK dsyev */
    mode.P = H;
    mode.evals.resize(dim);
    int lwork = -1;
    double work_query;
    int info;
    char jobz = 'V', uplo = 'U';
    dsyev_(&jobz, &uplo, &dim, mode.P.ptr(), &dim, mode.evals.data(),
           &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &dim, mode.P.ptr(), &dim, mode.evals.data(),
           work.data(), &lwork, &info);

    mode.dim = dim;
  }

  /*------------------------------------------------------------------------
   * Helper: orthogonalize W against Q[:, 0:dim], QR, append to Q.
   * Returns number of columns added.
   *----------------------------------------------------------------------*/
  static int orthog_and_append(DenseMat& Q, int dim, const DenseMat& W_in,
                                int n, double tol) {
    DenseMat W = W_in;
    int ncols = W.cols;

    DenseMat Q_active(n, dim);
    for (int j = 0; j < dim; j++)
      for (int i = 0; i < n; i++)
        Q_active(i, j) = Q(i, j);

    for (int pass = 0; pass < 2; pass++) {
      DenseMat coeff;
      DenseMat::gemm(Q_active, W, coeff, 1.0, 0.0, true, false);
      DenseMat proj;
      DenseMat::gemm(Q_active, coeff, proj);
      for (int j = 0; j < ncols; j++)
        for (int i = 0; i < n; i++)
          W(i, j) -= proj(i, j);
    }

    DenseMat Q_new, R_new;
    W.qr(Q_new, R_new);

    int add = 0;
    for (int j = 0; j < std::min(ncols, Q_new.cols); j++) {
      if (std::fabs(R_new(j, j)) > tol) add++;
      else break;
    }

    /* Clamp to available columns in Q to prevent out-of-bounds write */
    if (dim + add > Q.cols)
      add = std::max(0, Q.cols - dim);

    for (int j = 0; j < add; j++)
      for (int i = 0; i < n; i++)
        Q(i, dim + j) = Q_new(i, j);

    return add;
  }

  /*------------------------------------------------------------------------
   * Finalize Krylov basis: project D₂ onto Q, eigendecompose.
   *----------------------------------------------------------------------*/
  static void finalize_basis(const DenseMat& D2, const DenseMat& Q_full,
                              int dim, ModeKrylov& mode) {
    int n = D2.rows;
    mode.Q.resize(n, dim);
    for (int j = 0; j < dim; j++)
      for (int i = 0; i < n; i++)
        mode.Q(i, j) = Q_full(i, j);

    DenseMat D2Q;
    DenseMat::gemm(D2, mode.Q, D2Q);
    DenseMat H;
    DenseMat::gemm(mode.Q, D2Q, H, 1.0, 0.0, true, false);

    mode.P = H;
    mode.evals.resize(dim);
    int lwork = -1;
    double work_query;
    int info;
    char jobz = 'V', uplo = 'U';
    dsyev_(&jobz, &uplo, &dim, mode.P.ptr(), &dim, mode.evals.data(),
           &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &dim, mode.P.ptr(), &dim, mode.evals.data(),
           work.data(), &lwork, &info);
    mode.dim = dim;
  }

  /*------------------------------------------------------------------------
   * Build EXTENDED block Krylov basis for one mode.
   *
   * Extended Krylov: K_ext(A, X) = K_poly(A, X) ∪ K_inv(A, X)
   *   Polynomial part: {X, AX, A²X, ...}
   *   Inverted part:   {A⁻¹X, A⁻²X, ...}
   *
   * With depth augmentation steps:
   *   depth=0: [X, A⁻¹X]                     → up to 2r cols
   *   depth=1: [X, AX, A⁻¹X, A⁻²X]          → up to 4r cols
   *   depth=2: [X, AX, A²X, A⁻¹X, A⁻²X, A⁻³X] → up to 6r cols
   *
   * For tridiagonal D₂, each D₂⁻¹·V costs O(n·r) via LU.
   * Recommended: depth = 1 or 2 (extended Krylov converges fast).
   *----------------------------------------------------------------------*/
  static void build_mode_extended(const DenseMat& D2, const DenseMat& U_start,
                                   int depth, ModeKrylov& mode) {
    int n = D2.rows;
    int r = U_start.cols;
    int max_dim = std::min((2 + 2 * depth) * r, n);

    DenseMat Q(n, max_dim);

    /* First block = U_start */
    for (int j = 0; j < r; j++)
      for (int i = 0; i < n; i++)
        Q(i, j) = U_start(i, j);
    int dim = r;

    double tol = 1e-12 * D2.frobenius_norm();

    /* Compute D₂⁻¹ · U_start for inverted starting block */
    DenseMat inv_block = U_start;
    D2.lu_solve(inv_block);

    int added = orthog_and_append(Q, dim, inv_block, n, tol);

    /* Track last orthogonalized blocks for next iteration */
    DenseMat last_poly = U_start;
    DenseMat last_inv(n, std::max(added, 1));
    for (int j = 0; j < added; j++)
      for (int i = 0; i < n; i++)
        last_inv(i, j) = Q(i, dim + j);
    if (added > 0) last_inv.cols = added;
    dim += added;

    /* Alternate polynomial and inverted augmentations */
    for (int block = 0; block < depth; block++) {
      if (dim + r > max_dim) break;

      /* Polynomial: D₂ · last_poly */
      {
        DenseMat W;
        DenseMat::gemm(D2, last_poly, W);
        int a = orthog_and_append(Q, dim, W, n, tol);
        if (a > 0) {
          last_poly.resize(n, a);
          for (int j = 0; j < a; j++)
            for (int i = 0; i < n; i++)
              last_poly(i, j) = Q(i, dim + j);
          dim += a;
        }
      }

      if (dim + r > max_dim) break;

      /* Inverted: D₂⁻¹ · last_inv */
      {
        DenseMat W = last_inv;
        D2.lu_solve(W);
        int a = orthog_and_append(Q, dim, W, n, tol);
        if (a > 0) {
          last_inv.resize(n, a);
          for (int j = 0; j < a; j++)
            for (int i = 0; i < n; i++)
              last_inv(i, j) = Q(i, dim + j);
          dim += a;
        }
      }
    }

    finalize_basis(D2, Q, dim, mode);
  }

  /*------------------------------------------------------------------------
   * Build extended Krylov bases for all 3 modes.
   *----------------------------------------------------------------------*/
  void build_extended(const DenseMat D2[3], const TuckerTensor3D& G,
                       int depth = 1) {
    for (int k = 0; k < 3; k++)
      build_mode_extended(D2[k], G.U[k], depth, modes[k]);
  }

  /*------------------------------------------------------------------------
   * Build extended Krylov bases for all 3 modes from caller-supplied
   * orthonormal block seeds (one DenseMat per mode).
   *
   * Used by the combined-Krylov PERK paths: the caller stacks factors
   * from multiple Tucker tensors via build_combined_blocks() (which
   * QR-orthogonalizes the concatenation), then this helper grows the
   * extended Krylov basis from the resulting orthonormal seed.
   *
   * Mirrors the existing build_adaptive(DenseMat[3]) overload, but with
   * fixed extended-Krylov depth instead of adaptive growth.
   *----------------------------------------------------------------------*/
  void build_extended_blocks(const DenseMat D2[3],
                              const DenseMat U_blocks[3],
                              int depth = 1) {
    for (int k = 0; k < 3; k++)
      build_mode_extended(D2[k], U_blocks[k], depth, modes[k]);
  }

  /*------------------------------------------------------------------------
   * Build ADAPTIVE extended Krylov basis for one mode.
   *
   * Port of AdaptiveExtendedKrylov::build() from bench_exp.cpp, adapted
   * to work with DenseMat instead of TridiagD2.
   *
   * D2        : 1D Laplacian (symmetric, n x n) — DenseMat
   * U_start   : starting block (n x r), may have more columns than just
   *             one Tucker factor (e.g., concatenation [Y.U[k] | G.U[k]])
   * scaling   : h*nu (the scaling for exp(scaling*D2))
   * mode      : output ModeKrylov
   * max_depth : max adaptive Krylov depth (default 10)
   * tol       : convergence tolerance (default 1e-8)
   *----------------------------------------------------------------------*/
  static void build_mode_adaptive(const DenseMat& D2, const DenseMat& U_start,
                                    double scaling, ModeKrylov& mode,
                                    int max_depth = 10, double tol = 1e-8) {
    int n = D2.rows;
    int r = U_start.cols;
    int max_dim = std::min((2 + 2 * max_depth) * r, n);

    /* Preallocate Q with max_dim columns */
    DenseMat Q(n, max_dim);
    int dim = 0;

    /* Use a relative tolerance for orthogonalization */
    double orth_tol = 1e-14 * std::sqrt((double)n);

    /* Persistent storage for incremental H and alpha.
     * H stored with leading dimension max_dim for easy submatrix access. */
    std::vector<double> H(max_dim * max_dim, 0.0);
    /* alpha = Q^T * U_start, stored with leading dimension max_dim */
    std::vector<double> alpha(max_dim * r, 0.0);
    /* c_old for convergence checking */
    std::vector<double> c_old;

    /* --- Initial block: copy U_start into Q --- */
    for (int j = 0; j < r; j++)
      for (int i = 0; i < n; i++)
        Q(i, j) = U_start(i, j);
    dim = r;

    /* Inverted block: D2^{-1} * U_start */
    DenseMat inv_block = U_start;
    D2.lu_solve(inv_block);

    /* Orthogonalize inv_block against Q[:, 0:dim] and append */
    int added = orthog_and_append(Q, dim, inv_block, n, orth_tol);

    /* Track last blocks for iteration */
    DenseMat last_poly(n, r);
    for (int j = 0; j < r; j++)
      for (int i = 0; i < n; i++)
        last_poly(i, j) = U_start(i, j);

    DenseMat last_inv(n, std::max(added, 1));
    for (int j = 0; j < added; j++)
      for (int i = 0; i < n; i++)
        last_inv(i, j) = Q(i, dim + j);
    if (added > 0) last_inv.cols = added;
    dim += added;

    /* --- Incremental H update for initial block --- */
    {
      DenseMat Q_act(n, dim);
      for (int j = 0; j < dim; j++)
        for (int i = 0; i < n; i++)
          Q_act(i, j) = Q(i, j);

      DenseMat D2Q;
      DenseMat::gemm(D2, Q_act, D2Q);
      DenseMat H_dense;
      DenseMat::gemm(Q_act, D2Q, H_dense, 1.0, 0.0, true, false);

      for (int j = 0; j < dim; j++)
        for (int i = 0; i < dim; i++)
          H[i + j * max_dim] = H_dense(i, j);
    }

    /* alpha = Q[:, 0:dim]^T * U_start */
    {
      DenseMat Q_act(n, dim);
      for (int j = 0; j < dim; j++)
        for (int i = 0; i < n; i++)
          Q_act(i, j) = Q(i, j);

      DenseMat alpha_dense;
      DenseMat::gemm(Q_act, U_start, alpha_dense, 1.0, 0.0, true, false);
      for (int j = 0; j < r; j++)
        for (int i = 0; i < dim; i++)
          alpha[i + j * max_dim] = alpha_dense(i, j);
    }

    /* First convergence check */
    std::vector<double> P_tmp;
    std::vector<double> evals_tmp;
    double rel_change = adaptive_check_convergence_(
        H.data(), max_dim, dim, r, alpha.data(), max_dim, scaling,
        c_old, P_tmp, evals_tmp);
    if (rel_change < tol) {
      adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
      return;
    }

    /* --- Alternating poly/inv augmentations --- */
    for (int blk = 0; blk < max_depth && dim < max_dim; blk++) {
      /* Polynomial augmentation: D2 * last_poly */
      {
        int dim_before = dim;
        DenseMat Wp;
        DenseMat::gemm(D2, last_poly, Wp);
        int a = orthog_and_append(Q, dim, Wp, n, orth_tol);
        if (a > 0) {
          last_poly.resize(n, a);
          for (int j = 0; j < a; j++)
            for (int i = 0; i < n; i++)
              last_poly(i, j) = Q(i, dim + j);
          dim += a;

          adaptive_update_H_(D2, Q, H.data(), max_dim, dim_before, dim, n);

          /* Update alpha rows dim_before..dim-1 */
          {
            DenseMat Q_new(n, a);
            for (int j = 0; j < a; j++)
              for (int i = 0; i < n; i++)
                Q_new(i, j) = Q(i, dim_before + j);
            DenseMat anew;
            DenseMat::gemm(Q_new, U_start, anew, 1.0, 0.0, true, false);
            for (int j = 0; j < r; j++)
              for (int i = 0; i < a; i++)
                alpha[(dim_before + i) + j * max_dim] = anew(i, j);
          }

          rel_change = adaptive_check_convergence_(
              H.data(), max_dim, dim, r, alpha.data(), max_dim, scaling,
              c_old, P_tmp, evals_tmp);
          if (rel_change < tol) {
            adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
            return;
          }
        }
      }

      if (dim >= max_dim) break;

      /* Inverted augmentation: D2^{-1} * last_inv */
      {
        int dim_before = dim;
        DenseMat Wi = last_inv;
        D2.lu_solve(Wi);
        int a = orthog_and_append(Q, dim, Wi, n, orth_tol);
        if (a > 0) {
          last_inv.resize(n, a);
          for (int j = 0; j < a; j++)
            for (int i = 0; i < n; i++)
              last_inv(i, j) = Q(i, dim + j);
          dim += a;

          adaptive_update_H_(D2, Q, H.data(), max_dim, dim_before, dim, n);

          {
            DenseMat Q_new(n, a);
            for (int j = 0; j < a; j++)
              for (int i = 0; i < n; i++)
                Q_new(i, j) = Q(i, dim_before + j);
            DenseMat anew;
            DenseMat::gemm(Q_new, U_start, anew, 1.0, 0.0, true, false);
            for (int j = 0; j < r; j++)
              for (int i = 0; i < a; i++)
                alpha[(dim_before + i) + j * max_dim] = anew(i, j);
          }

          rel_change = adaptive_check_convergence_(
              H.data(), max_dim, dim, r, alpha.data(), max_dim, scaling,
              c_old, P_tmp, evals_tmp);
          if (rel_change < tol) {
            adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
            return;
          }
        }
      }
    }

    /* max_depth reached without convergence — finalize with current state */
    adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
  }

  /*------------------------------------------------------------------------
   * Build adaptive Krylov bases for all 3 modes.
   *----------------------------------------------------------------------*/
  void build_adaptive(const DenseMat D2[3], const DenseMat U_blocks[3],
                       double scaling, int max_depth = 10, double tol = 1e-8) {
    for (int k = 0; k < 3; k++)
      build_mode_adaptive(D2[k], U_blocks[k], scaling, modes[k],
                           max_depth, tol);
  }

  /*------------------------------------------------------------------------
   * Build ADAPTIVE extended Krylov basis for one mode (TridiagLU variant).
   *
   * Identical to build_mode_adaptive but uses precomputed TridiagLU
   * factorization for O(n*r) solves instead of O(n^3) dense LU.
   *----------------------------------------------------------------------*/
  static void build_mode_adaptive(const DenseMat& D2, const TridiagLU& D2_lu,
                                    const DenseMat& U_start,
                                    double scaling, ModeKrylov& mode,
                                    int max_depth = 10, double tol = 1e-8) {
    int n = D2.rows;
    int r = U_start.cols;
    int max_dim = std::min((2 + 2 * max_depth) * r, n);

    /* Preallocate Q with max_dim columns */
    DenseMat Q(n, max_dim);
    int dim = 0;

    /* Use a relative tolerance for orthogonalization */
    double orth_tol = 1e-14 * std::sqrt((double)n);

    /* Persistent storage for incremental H and alpha. */
    std::vector<double> H(max_dim * max_dim, 0.0);
    std::vector<double> alpha(max_dim * r, 0.0);
    std::vector<double> c_old;

    /* --- Initial block: copy U_start into Q --- */
    for (int j = 0; j < r; j++)
      for (int i = 0; i < n; i++)
        Q(i, j) = U_start(i, j);
    dim = r;

    /* Inverted block: D2^{-1} * U_start via TridiagLU */
    DenseMat inv_block = U_start;
    D2_lu.solve(inv_block);

    int added = orthog_and_append(Q, dim, inv_block, n, orth_tol);

    DenseMat last_poly(n, r);
    for (int j = 0; j < r; j++)
      for (int i = 0; i < n; i++)
        last_poly(i, j) = U_start(i, j);

    DenseMat last_inv(n, std::max(added, 1));
    for (int j = 0; j < added; j++)
      for (int i = 0; i < n; i++)
        last_inv(i, j) = Q(i, dim + j);
    if (added > 0) last_inv.cols = added;
    dim += added;

    /* --- Incremental H update for initial block --- */
    {
      DenseMat Q_act(n, dim);
      for (int j = 0; j < dim; j++)
        for (int i = 0; i < n; i++)
          Q_act(i, j) = Q(i, j);

      DenseMat D2Q;
      DenseMat::gemm(D2, Q_act, D2Q);
      DenseMat H_dense;
      DenseMat::gemm(Q_act, D2Q, H_dense, 1.0, 0.0, true, false);

      for (int j = 0; j < dim; j++)
        for (int i = 0; i < dim; i++)
          H[i + j * max_dim] = H_dense(i, j);
    }

    /* alpha = Q[:, 0:dim]^T * U_start */
    {
      DenseMat Q_act(n, dim);
      for (int j = 0; j < dim; j++)
        for (int i = 0; i < n; i++)
          Q_act(i, j) = Q(i, j);

      DenseMat alpha_dense;
      DenseMat::gemm(Q_act, U_start, alpha_dense, 1.0, 0.0, true, false);
      for (int j = 0; j < r; j++)
        for (int i = 0; i < dim; i++)
          alpha[i + j * max_dim] = alpha_dense(i, j);
    }

    /* First convergence check */
    std::vector<double> P_tmp;
    std::vector<double> evals_tmp;
    double rel_change = adaptive_check_convergence_(
        H.data(), max_dim, dim, r, alpha.data(), max_dim, scaling,
        c_old, P_tmp, evals_tmp);

    if (rel_change < tol) {
      adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
      return;
    }

    /* --- Alternating poly/inv augmentations --- */
    for (int blk = 0; blk < max_depth && dim < max_dim; blk++) {
      /* Polynomial augmentation: D2 * last_poly */
      {
        int dim_before = dim;
        DenseMat Wp;
        DenseMat::gemm(D2, last_poly, Wp);
        int a = orthog_and_append(Q, dim, Wp, n, orth_tol);
        if (a > 0) {
          last_poly.resize(n, a);
          for (int j = 0; j < a; j++)
            for (int i = 0; i < n; i++)
              last_poly(i, j) = Q(i, dim + j);
          dim += a;

          adaptive_update_H_(D2, Q, H.data(), max_dim, dim_before, dim, n);

          {
            DenseMat Q_new(n, a);
            for (int j = 0; j < a; j++)
              for (int i = 0; i < n; i++)
                Q_new(i, j) = Q(i, dim_before + j);
            DenseMat anew;
            DenseMat::gemm(Q_new, U_start, anew, 1.0, 0.0, true, false);
            for (int j = 0; j < r; j++)
              for (int i = 0; i < a; i++)
                alpha[(dim_before + i) + j * max_dim] = anew(i, j);
          }

          rel_change = adaptive_check_convergence_(
              H.data(), max_dim, dim, r, alpha.data(), max_dim, scaling,
              c_old, P_tmp, evals_tmp);
          if (rel_change < tol) {
            adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
            return;
          }
        }
      }

      if (dim >= max_dim) break;

      /* Inverted augmentation: D2^{-1} * last_inv via TridiagLU */
      {
        int dim_before = dim;
        DenseMat Wi = last_inv;
        D2_lu.solve(Wi);
        int a = orthog_and_append(Q, dim, Wi, n, orth_tol);
        if (a > 0) {
          last_inv.resize(n, a);
          for (int j = 0; j < a; j++)
            for (int i = 0; i < n; i++)
              last_inv(i, j) = Q(i, dim + j);
          dim += a;

          adaptive_update_H_(D2, Q, H.data(), max_dim, dim_before, dim, n);

          {
            DenseMat Q_new(n, a);
            for (int j = 0; j < a; j++)
              for (int i = 0; i < n; i++)
                Q_new(i, j) = Q(i, dim_before + j);
            DenseMat anew;
            DenseMat::gemm(Q_new, U_start, anew, 1.0, 0.0, true, false);
            for (int j = 0; j < r; j++)
              for (int i = 0; i < a; i++)
                alpha[(dim_before + i) + j * max_dim] = anew(i, j);
          }

          rel_change = adaptive_check_convergence_(
              H.data(), max_dim, dim, r, alpha.data(), max_dim, scaling,
              c_old, P_tmp, evals_tmp);
          if (rel_change < tol) {
            adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
            return;
          }
        }
      }
    }

    /* max_depth reached without convergence */
    adaptive_finalize_(Q, dim, P_tmp, evals_tmp, mode, n);
  }

  /*------------------------------------------------------------------------
   * Build adaptive Krylov bases for all 3 modes (TridiagLU variant).
   *----------------------------------------------------------------------*/
  void build_adaptive(const DenseMat D2[3], const TridiagLU D2_lu[3],
                       const DenseMat U_blocks[3], double scaling,
                       int max_depth = 10, double tol = 1e-8) {
    for (int k = 0; k < 3; k++)
      build_mode_adaptive(D2[k], D2_lu[k], U_blocks[k], scaling, modes[k],
                           max_depth, tol);
  }

  /*------------------------------------------------------------------------
   * Apply weighted sum of phi-functions to multiple Tucker tensors in the
   * combined Krylov eigenbasis (Approach B).
   *
   * Evaluates: result = sum_{j=0}^{J-1} coeff[j] * phi_{order[j]}(scaling*L) * G[j]
   *
   * where L is the 3D Kronecker-sum Laplacian.
   *
   * tensors      : array of J Tucker tensors
   * phi_orders   : array of J phi orders (0=exp, 1=phi1, 2=phi2)
   * coefficients : array of J scalar coefficients
   * num_terms    : J
   * r0,r1,r2    : target output ranks
   *----------------------------------------------------------------------*/
  TuckerTensor3D apply_phi_sum(
      double scaling,
      const TuckerTensor3D* tensors,
      const int* phi_orders,
      const double* coefficients,
      int num_terms,
      int r0, int r1, int r2) const {

    int d[3];
    for (int k = 0; k < 3; k++) d[k] = modes[k].dim;

    /* Step 1: For each tensor j and mode k, project factors into eigenbasis.
     * eig_factor[j][k] = P_k^T * Q_k^T * tensors[j].U[k] */
    std::vector<DenseMat> eig_factors(num_terms * 3);
    for (int j = 0; j < num_terms; j++) {
      for (int k = 0; k < 3; k++) {
        DenseMat alpha_jk;
        DenseMat::gemm(modes[k].Q, tensors[j].U[k], alpha_jk,
                        1.0, 0.0, true, false);
        DenseMat::gemm(modes[k].P, alpha_jk, eig_factors[j * 3 + k],
                        1.0, 0.0, true, false);
      }
    }

    /* Step 2+3: For each tensor, reconstruct in eigenbasis and apply
     * weighted phi element-wise, accumulating into a single dense array. */
    std::vector<double> result_eig(d[0] * d[1] * d[2], 0.0);

    for (int j = 0; j < num_terms; j++) {
      /* Create temporary Tucker in eigenbasis */
      TuckerTensor3D temp;
      temp.n[0] = d[0]; temp.n[1] = d[1]; temp.n[2] = d[2];
      temp.r[0] = tensors[j].r[0];
      temp.r[1] = tensors[j].r[1];
      temp.r[2] = tensors[j].r[2];
      temp.core = tensors[j].core;
      for (int k = 0; k < 3; k++)
        temp.U[k] = eig_factors[j * 3 + k];

      /* Reconstruct full tensor in eigenbasis */
      std::vector<double> T_eig(d[0] * d[1] * d[2]);
      temp.to_full(T_eig.data());

      /* Apply coeff[j] * phi_{order[j]}(scaling * (lam_x,i + lam_y,j + lam_z,k))
       * and accumulate into result_eig */
      double c = coefficients[j];
      int phi_ord = phi_orders[j];

      for (int i0 = 0; i0 < d[0]; i0++)
        for (int i1 = 0; i1 < d[1]; i1++)
          for (int i2 = 0; i2 < d[2]; i2++) {
            double z = scaling * (modes[0].evals[i0]
                                + modes[1].evals[i1]
                                + modes[2].evals[i2]);
            int idx = i0 * d[1] * d[2] + i1 * d[2] + i2;
            result_eig[idx] += c * eval_phi(z, phi_ord) * T_eig[idx];
          }
    }

    /* Step 4: HOSVD truncation of the accumulated result */
    TuckerTensor3D T_red = TuckerTensor3D::hosvd(
        result_eig.data(), d[0], d[1], d[2],
        std::min(r0, d[0]), std::min(r1, d[1]), std::min(r2, d[2]));

    /* Step 5: Map back to physical space: factor_k = Q_k * P_k * T_red.U[k] */
    for (int k = 0; k < 3; k++) {
      DenseMat PU;
      DenseMat::gemm(modes[k].P, T_red.U[k], PU);
      DenseMat QP;
      DenseMat::gemm(modes[k].Q, PU, QP);
      T_red.U[k] = QP;
      T_red.n[k] = tensors[0].n[k];
    }

    return T_red;
  }

  /*------------------------------------------------------------------------
   * Factorized phi-sum: no full tensor reconstruction.
   *
   * Uses Gauss-Legendre quadrature to exploit the factorization of
   * exp((1-t)*z) over Kronecker-sum eigenvalues:
   *   exp((1-t)*scaling*(lam_0_i + lam_1_j + lam_2_k))
   *     = exp((1-t)*scaling*lam_0_i) * exp(...lam_1_j) * exp(...lam_2_k)
   *
   * Each quadrature point produces a rank-preserving Tucker operation
   * (diagonal scaling of mode factors). Multiple terms are accumulated
   * via TuckerTensor3D::add() and HOSVD truncated.
   *
   * Cost: O(L * J * (dk*rk + r^3)) instead of O(d0*d1*d2) dense.
   *----------------------------------------------------------------------*/
  TuckerTensor3D apply_phi_sum_factorized(
      double scaling,
      const TuckerTensor3D* tensors,
      const int* phi_orders,
      const double* coefficients,
      int num_terms,
      int r0, int r1, int r2) const {

    int d[3];
    for (int k = 0; k < 3; k++) d[k] = modes[k].dim;

    /* Step 1: Project each tensor into Krylov eigenbasis.
     * eig_factor[j][k] = P_k^T * Q_k^T * tensors[j].U[k]
     * These are d_k × r_j_k matrices. */
    std::vector<DenseMat> eig_factors(num_terms * 3);
    for (int j = 0; j < num_terms; j++) {
      for (int k = 0; k < 3; k++) {
        DenseMat alpha_jk;
        DenseMat::gemm(modes[k].Q, tensors[j].U[k], alpha_jk,
                        1.0, 0.0, true, false);
        DenseMat::gemm(modes[k].P, alpha_jk, eig_factors[j * 3 + k],
                        1.0, 0.0, true, false);
      }
    }

    /* Step 2: Reconstruct, scale, and sum in the full d₀×d₁×d₂ eigenbasis.
     *
     * Since d_k ≈ 4-6r (Krylov dimension), the full eigenbasis tensor
     * is small (e.g., 16³ = 4K entries at r=4).  We:
     *   a) Reconstruct each tensor j in the eigenbasis via to_full()
     *   b) Scale pointwise by coeff_j · φ_{k_j}(scaling · (λ_a + μ_b + ν_c))
     *   c) Sum all J tensors in the dense d₀×d₁×d₂ space
     *   d) One HOSVD truncation
     *
     * This avoids creating 8 separate Tucker terms per φ-function
     * (rank 9r or 17r) — instead, the result is computed directly
     * in the compact eigenbasis. */
    int total_eig = d[0] * d[1] * d[2];
    std::vector<double> full_sum(total_eig, 0.0);

    for (int j = 0; j < num_terms; j++) {
      int phi_ord = phi_orders[j];
      double coeff = coefficients[j];

      /* Build Tucker tensor in eigenbasis */
      TuckerTensor3D T_eig;
      T_eig.init(d[0], d[1], d[2],
                  tensors[j].r[0], tensors[j].r[1], tensors[j].r[2]);
      T_eig.core = tensors[j].core;
      for (int k = 0; k < 3; k++)
        T_eig.U[k] = eig_factors[j * 3 + k];

      /* Reconstruct full d₀×d₁×d₂ tensor */
      std::vector<double> T_full(total_eig);
      T_eig.to_full(T_full.data());

      /* Scale pointwise by coeff · φ(scaling·(λ₀+λ₁+λ₂)) and accumulate */
      for (int i0 = 0; i0 < d[0]; i0++)
        for (int i1 = 0; i1 < d[1]; i1++)
          for (int i2 = 0; i2 < d[2]; i2++) {
            double z = scaling * (modes[0].evals[i0]
                                + modes[1].evals[i1]
                                + modes[2].evals[i2]);
            int idx = i0 * d[1] * d[2] + i1 * d[2] + i2;
            full_sum[idx] += coeff * T_full[idx] * eval_phi(z, phi_ord);
          }
    }

    /* Step 3: HOSVD truncation of the d₀×d₁×d₂ summed tensor.
     * Core size is at most d₀×d₁×d₂ (e.g., 16³ = 4K at r=4),
     * much smaller than (9r)³ = 46K from the old approach. */
    TuckerTensor3D T_red = TuckerTensor3D::hosvd_randomized(
        full_sum.data(), d[0], d[1], d[2],
        std::min(r0, d[0]), std::min(r1, d[1]), std::min(r2, d[2]));

    /* Step 4: Map back to physical space: factor_k = Q_k * P_k * T_red.U[k] */
    for (int k = 0; k < 3; k++) {
      DenseMat PU;
      DenseMat::gemm(modes[k].P, T_red.U[k], PU);
      DenseMat QP;
      DenseMat::gemm(modes[k].Q, PU, QP);
      T_red.U[k] = QP;
      T_red.n[k] = tensors[0].n[k];
    }

    return T_red;
  }

  /*------------------------------------------------------------------------
   * Evaluate φ-functions at scalar z.
   *
   * φ₀(z) = e^z
   * φ₁(z) = (e^z − 1) / z
   * φ₂(z) = (e^z − 1 − z) / z²
   *
   * Uses Taylor series for small |z| to avoid catastrophic cancellation.
   *----------------------------------------------------------------------*/
  static double eval_phi(double z, int order) {
    if (order == 0) return std::exp(z);

    if (std::fabs(z) < 1e-8) {
      /* Taylor: φ₁(z) = 1 + z/2 + z²/6 + z³/24 + z⁴/120 */
      if (order == 1)
        return 1.0 + z*(0.5 + z*(1.0/6.0 + z*(1.0/24.0 + z/120.0)));
      /* Taylor: φ₂(z) = 1/2 + z/6 + z²/24 + z³/120 + z⁴/720 */
      if (order == 2)
        return 0.5 + z*(1.0/6.0 + z*(1.0/24.0 + z*(1.0/120.0 + z/720.0)));
    }

    double ez = std::exp(z);
    if (order == 1) return (ez - 1.0) / z;
    if (order == 2) return (ez - 1.0 - z) / (z * z);

    return 0.0;
  }

 private:
  /*------------------------------------------------------------------------
   * Helper: incrementally update H = Q^T D2 Q for new columns
   * dim_old..dim_new-1. H stored with leading dimension ldh.
   *----------------------------------------------------------------------*/
  static void adaptive_update_H_(const DenseMat& D2, const DenseMat& Q,
                                   double* H, int ldh,
                                   int dim_old, int dim_new, int n) {
    int a = dim_new - dim_old;
    if (a <= 0) return;

    /* Extract Q_new (columns dim_old..dim_new-1) */
    DenseMat Q_new(n, a);
    for (int j = 0; j < a; j++)
      for (int i = 0; i < n; i++)
        Q_new(i, j) = Q(i, dim_old + j);

    /* D2 * Q_new */
    DenseMat D2Q_new;
    DenseMat::gemm(D2, Q_new, D2Q_new);

    /* Cross block: Q_old^T * D2Q_new (dim_old x a) */
    if (dim_old > 0) {
      DenseMat Q_old(n, dim_old);
      for (int j = 0; j < dim_old; j++)
        for (int i = 0; i < n; i++)
          Q_old(i, j) = Q(i, j);

      DenseMat H_cross;
      DenseMat::gemm(Q_old, D2Q_new, H_cross, 1.0, 0.0, true, false);
      for (int j = 0; j < a; j++)
        for (int i = 0; i < dim_old; i++) {
          H[i + (dim_old + j) * ldh] = H_cross(i, j);
          H[(dim_old + j) + i * ldh] = H_cross(i, j);  /* symmetry */
        }
    }

    /* Diagonal block: Q_new^T * D2Q_new (a x a) */
    DenseMat H_diag;
    DenseMat::gemm(Q_new, D2Q_new, H_diag, 1.0, 0.0, true, false);
    for (int j = 0; j < a; j++)
      for (int i = 0; i < a; i++)
        H[(dim_old + i) + (dim_old + j) * ldh] = H_diag(i, j);
  }

  /*------------------------------------------------------------------------
   * Helper: eigendecompose H[0:dim, 0:dim] and compute approximation
   * coefficients c = P diag(exp(s*lam)) P^T alpha in the small space.
   *
   * Returns relative change ||c_new - c_old_padded|| / ||c_new||.
   * Updates P_out, evals_out, and c_old in place.
   *----------------------------------------------------------------------*/
  static double adaptive_check_convergence_(
      const double* H, int ldh, int cur_dim, int r,
      const double* alpha, int lda, double scaling,
      std::vector<double>& c_old,
      std::vector<double>& P_out,
      std::vector<double>& evals_out) {

    /* 1. Copy H submatrix into contiguous P buffer */
    P_out.resize(cur_dim * cur_dim);
    evals_out.resize(cur_dim);
    for (int j = 0; j < cur_dim; j++)
      for (int i = 0; i < cur_dim; i++)
        P_out[i + j * cur_dim] = H[i + j * ldh];

    /* 2. Eigendecompose */
    int lwork = -1;
    double work_query;
    int info;
    char jobz = 'V', uplo = 'U';
    dsyev_(&jobz, &uplo, &cur_dim, P_out.data(), &cur_dim, evals_out.data(),
           &work_query, &lwork, &info);
    lwork = (int)work_query;
    std::vector<double> work(lwork);
    dsyev_(&jobz, &uplo, &cur_dim, P_out.data(), &cur_dim, evals_out.data(),
           work.data(), &lwork, &info);

    /* 3. Extract alpha[0:dim, :] into contiguous buffer */
    std::vector<double> alpha_c(cur_dim * r);
    for (int j = 0; j < r; j++)
      for (int i = 0; i < cur_dim; i++)
        alpha_c[i + j * cur_dim] = alpha[i + j * lda];

    /* 4. beta = P^T * alpha */
    std::vector<double> beta(cur_dim * r);
    {
      double one = 1.0, zero = 0.0;
      char trT = 'T', trN = 'N';
      dgemm_(&trT, &trN, &cur_dim, &r, &cur_dim, &one,
             P_out.data(), &cur_dim, alpha_c.data(), &cur_dim,
             &zero, beta.data(), &cur_dim);
    }

    /* 5. Scale by exp(scaling * lam_i) */
    for (int i = 0; i < cur_dim; i++) {
      double e = std::exp(scaling * evals_out[i]);
      for (int j = 0; j < r; j++)
        beta[i + j * cur_dim] *= e;
    }

    /* 6. c_new = P * beta */
    std::vector<double> c_new(cur_dim * r);
    {
      double one = 1.0, zero = 0.0;
      char trN = 'N';
      dgemm_(&trN, &trN, &cur_dim, &r, &cur_dim, &one,
             P_out.data(), &cur_dim, beta.data(), &cur_dim,
             &zero, c_new.data(), &cur_dim);
    }

    /* 7. Relative change vs c_old (padded with zeros) */
    int dim_old = c_old.empty() ? 0 : (int)(c_old.size() / r);
    double delta_sq = 0.0, norm_sq = 0.0;

    for (int j = 0; j < r; j++) {
      for (int i = 0; i < dim_old; i++) {
        double d = c_new[i + j * cur_dim] - c_old[i + j * dim_old];
        delta_sq += d * d;
      }
      for (int i = dim_old; i < cur_dim; i++) {
        delta_sq += c_new[i + j * cur_dim] * c_new[i + j * cur_dim];
      }
    }
    for (int i = 0; i < cur_dim * r; i++)
      norm_sq += c_new[i] * c_new[i];

    c_old = c_new;
    return std::sqrt(delta_sq / (norm_sq + 1e-30));
  }

  /*------------------------------------------------------------------------
   * Helper: finalize ModeKrylov from adaptive build results.
   *----------------------------------------------------------------------*/
  static void adaptive_finalize_(const DenseMat& Q_full, int dim,
                                  const std::vector<double>& P_vec,
                                  const std::vector<double>& evals_vec,
                                  ModeKrylov& mode, int n) {
    mode.Q.resize(n, dim);
    for (int j = 0; j < dim; j++)
      for (int i = 0; i < n; i++)
        mode.Q(i, j) = Q_full(i, j);

    mode.P.resize(dim, dim);
    for (int j = 0; j < dim; j++)
      for (int i = 0; i < dim; i++)
        mode.P(i, j) = P_vec[i + j * dim];

    mode.evals.resize(dim);
    for (int i = 0; i < dim; i++)
      mode.evals[i] = evals_vec[i];

    mode.dim = dim;
  }
};

/*============================================================================
 * OrthogonalTuckerProjector — orthogonal tangent space projection for Tucker
 *
 * For Y = C ×₁ U₁ ×₂ U₂ ×₃ U₃, the orthogonal projection of Z onto the
 * tangent space T_Y M_r uses inclusion-exclusion:
 *
 *   P_Y[Z] = P₀Z + P₁Z + P₂Z - P₀P₁Z - P₀P₂Z - P₁P₂Z + P₀P₁P₂Z
 *
 * where P_k(Z) = Z ×_k (U_k U_k^T) is the mode-k orthogonal projector.
 *
 * Unlike the oblique DEIM projector, this requires Z on the full grid.
 * Cost: O(r · n³) for each of the 7 terms.
 *============================================================================*/
class OrthogonalTuckerProjector {
 public:
  DenseMat U[3];
  int n[3], r[3];

  void build(const DenseMat U_factors[3]) {
    for (int k = 0; k < 3; k++) {
      U[k] = U_factors[k];
      n[k] = U_factors[k].rows;
      r[k] = U_factors[k].cols;
    }
  }

  /*------------------------------------------------------------------------
   * Apply mode-k orthogonal projection: out = Z ×_k (U_k U_k^T)
   * Z, out: flat row-major n[0] × n[1] × n[2]
   *----------------------------------------------------------------------*/
  void apply_mode_proj(const double* Z, double* out, int mode) const {
    int n0 = n[0], n1 = n[1], n2 = n[2];
    int nk = n[mode], rk = r[mode];
    int other = n0 * n1 * n2 / nk;

    /* Build mode-k unfolding as DenseMat (column-major) */
    DenseMat Z_unf(nk, other);
    for (int i = 0; i < n0; i++)
      for (int j = 0; j < n1; j++)
        for (int kk = 0; kk < n2; kk++) {
          int row, col;
          if (mode == 0)      { row = i;  col = j * n2 + kk; }
          else if (mode == 1) { row = j;  col = kk * n0 + i; }
          else                { row = kk; col = i * n1 + j; }
          Z_unf(row, col) = Z[i * n1 * n2 + j * n2 + kk];
        }

    /* Project: U_k U_k^T Z_(k) via two gemm calls */
    DenseMat UtZ;
    DenseMat::gemm(U[mode], Z_unf, UtZ, 1.0, 0.0, true, false);
    DenseMat PZ;
    DenseMat::gemm(U[mode], UtZ, PZ);

    /* Fold back to row-major */
    for (int i = 0; i < n0; i++)
      for (int j = 0; j < n1; j++)
        for (int kk = 0; kk < n2; kk++) {
          int row, col;
          if (mode == 0)      { row = i;  col = j * n2 + kk; }
          else if (mode == 1) { row = j;  col = kk * n0 + i; }
          else                { row = kk; col = i * n1 + j; }
          out[i * n1 * n2 + j * n2 + kk] = PZ(row, col);
        }
  }

  /*------------------------------------------------------------------------
   * Full orthogonal tangent space projection (7-term inclusion-exclusion)
   *----------------------------------------------------------------------*/
  void project(const double* Z, double* out) const {
    int total = n[0] * n[1] * n[2];

    /* Single projections */
    std::vector<double> P0Z(total), P1Z(total), P2Z(total);
    apply_mode_proj(Z, P0Z.data(), 0);
    apply_mode_proj(Z, P1Z.data(), 1);
    apply_mode_proj(Z, P2Z.data(), 2);

    /* Double projections */
    std::vector<double> P01Z(total), P02Z(total), P12Z(total);
    apply_mode_proj(P0Z.data(), P01Z.data(), 1);
    apply_mode_proj(P0Z.data(), P02Z.data(), 2);
    apply_mode_proj(P1Z.data(), P12Z.data(), 2);

    /* Triple projection */
    std::vector<double> P012Z(total);
    apply_mode_proj(P01Z.data(), P012Z.data(), 2);

    /* Combine: inclusion-exclusion */
    for (int i = 0; i < total; i++)
      out[i] = P0Z[i] + P1Z[i] + P2Z[i]
             - P01Z[i] - P02Z[i] - P12Z[i]
             + P012Z[i];
  }
};

/*============================================================================
 * PERK-DEIM Integrator
 *
 * Handles one velocity component. The caller manages all three (u, v, w).
 *============================================================================*/
class PERKIntegrator {
 public:
  /* Precomputed matrix exponentials (only used when use_krylov_exp = false) */
  /* Dense exp(dt nu D2_k) and exp(dt/2 nu D2_k), built on first use by
   * apply_exp (the non-default steppers); the default strict step never
   * needs them, and building them costs O(n^3) and n^2 memory per direction. */
  mutable DenseMat expD[3];
  mutable DenseMat expD_half[3];
  mutable bool exp_ready = false;

  /* DEIM projector — rebuilt every stage (canonical PERK-DEIM algorithm) */
  ObliqueTuckerProjector proj;

  /* Grid dimensions of the INTERIOR velocity */
  int n[3];
  int ranks[3];

  /* Stored for Krylov evaluation */
  /* 1D Laplacians per direction.  Tridiagonal operators are kept as their
   * three bands (O(n) memory); the dense n x n matrices are rebuilt by D2s()
   * only for the non-default Krylov and dense-exponential steppers. */
  mutable DenseMat D2_store[3];
  mutable bool d2_dense_ready = true;
  std::vector<double> d2_lo[3], d2_di[3], d2_up[3];
  R2RKind d2_kind[3] = {R2RKind::None, R2RKind::None, R2RKind::None};
  double d2_a[3] = {0.0, 0.0, 0.0};

  const DenseMat* D2s() const {
    if (!d2_dense_ready) {
      for (int k = 0; k < 3; k++) {
        const int n = (int)d2_di[k].size();
        D2_store[k].resize(n, n);
        for (int i = 0; i < n; i++) {
          D2_store[k](i, i) = d2_di[k][i];
          if (i + 1 < n) { D2_store[k](i + 1, i) = d2_lo[k][i]; D2_store[k](i, i + 1) = d2_up[k][i]; }
        }
      }
      d2_dense_ready = true;
    }
    return D2_store;
  }
  TridiagLU D2_lu[3];    /* precomputed tridiagonal LU for O(n*r) solves */
  double nu_store;
  double dt_store;
  bool use_krylov_exp;    /* use Krylov for exp instead of precomputed */
  int krylov_exp_depth;   /* Krylov depth for exp application */

  /* Projector selector — four-way choice between V-DEIM 2r (default,
   * canonical post-2026-05-07), 3r-augmented (legacy inclusion-exclusion,
   * restored 2026-05-12), Dirac-Frenkel 2r orthogonal (Koch-Lubich 2010
   * Thm 2.2, added 2026-05-13), and Adaptive (rank-based σ-ratio selector
   * between VDeim2r and Augmented3r, added 2026-05-14). */
  ProjectorKind projector_kind;

  /*----- Adaptive projector state (used only when projector_kind == Adaptive)
   *
   * Defaults set from Phase 1 measurement at Re=100 cavity (Phase 1 report
   * data/sigma_ratio_steady_state.csv).  Decision rule:
   *   if max_k σ_r,k/σ_1,k of Y.core > threshold_up  → switch to Augmented3r
   *   if max_k σ_r,k/σ_1,k of Y.core < threshold_down → switch to VDeim2r
   * Hysteresis between threshold_down and threshold_up prevents thrashing.
   * EMA smoothing damps per-step fluctuations.  First adaptive_cold_steps
   * default to Augmented3r (safer when Y has no developed structure yet).
   */
  double sigma_ratio_threshold_up   = 2.22e-2;
  double sigma_ratio_threshold_down = 5.76e-3;
  double sigma_ratio_ema_alpha      = 0.2;
  int    adaptive_cold_steps        = 20;

  ProjectorKind adaptive_effective_kind = ProjectorKind::Augmented3r;
  double sigma_ratio_smoothed           = 1.0;
  int    adaptive_step_count            = 0;

  /* Per-step decision: compute the current σ-ratio of Y, EMA-smooth, and
   * apply the hysteresis rule to update adaptive_effective_kind.  Called
   * from the cavity step entry BEFORE dispatch — must be called once per
   * PERK step (not per stage), so both PERK2 stages see the same projector. */
  void update_adaptive_projector(const TuckerTensor3D& Y) {
    double ratios[3];
    Y.singular_ratio_per_mode(ratios);
    double cur = std::max({ratios[0], ratios[1], ratios[2]});

    /* EMA smoothing */
    if (adaptive_step_count == 0)
      sigma_ratio_smoothed = cur;
    else
      sigma_ratio_smoothed = (1.0 - sigma_ratio_ema_alpha) * sigma_ratio_smoothed
                           + sigma_ratio_ema_alpha * cur;

    ProjectorKind prev = adaptive_effective_kind;
    if (adaptive_step_count < adaptive_cold_steps) {
      adaptive_effective_kind = ProjectorKind::Augmented3r;
    } else {
      if (adaptive_effective_kind == ProjectorKind::Augmented3r &&
          sigma_ratio_smoothed < sigma_ratio_threshold_down) {
        adaptive_effective_kind = ProjectorKind::VDeim2r;
      } else if (adaptive_effective_kind == ProjectorKind::VDeim2r &&
                 sigma_ratio_smoothed > sigma_ratio_threshold_up) {
        adaptive_effective_kind = ProjectorKind::Augmented3r;
      }
    }

    /* Counters (global DlraTimings) */
    auto& T = g_dlra_timings();
    if (adaptive_effective_kind == ProjectorKind::VDeim2r) T.n_steps_vdeim++;
    else if (adaptive_effective_kind == ProjectorKind::Augmented3r) T.n_steps_3r_aug++;
    if (prev != adaptive_effective_kind && adaptive_step_count > 0)
      T.n_adaptive_flips++;

    adaptive_step_count++;
  }

  /* Effective projector kind to use this step.  Returns the live projector
   * kind, substituting adaptive_effective_kind when projector_kind == Adaptive. */
  ProjectorKind effective_projector_kind() const {
    return (projector_kind == ProjectorKind::Adaptive)
             ? adaptive_effective_kind
             : projector_kind;
  }

  PERKIntegrator() : nu_store(0), dt_store(0),
                     use_krylov_exp(false), krylov_exp_depth(5),
                     projector_kind(ProjectorKind::VDeim2r) {
    /* 2026-06 audit instrumentation: cold-start ablation knob. */
    if (const char* e = std::getenv("DLRA_ADAPTIVE_COLD_STEPS"))
      adaptive_cold_steps = std::atoi(e);
    read_phi_env();
  }

  /*------------------------------------------------------------------------
   * Initialize: precompute matrix exponentials for diffusion.
   *
   * D2[k] : 1D Laplacian matrix for direction k, size n[k] x n[k]
   * dt, nu: time step and viscosity
   *----------------------------------------------------------------------*/
  void init(const DenseMat D2[3], int n_dims[3], int r_dims[3],
            double dt, double nu) {
    for (int k = 0; k < 3; k++) {
      n[k] = n_dims[k];
      ranks[k] = r_dims[k];
    }

    /* Tridiagonal Laplacians are kept as bands (init_tridiag); others (the
     * periodic circulants) dense. */
    bool tri = true;
    for (int k = 0; k < 3; k++) tri = tri && Tridiag::is_tridiagonal(D2[k]);
    if (tri) {
      Tridiag T[3] = {Tridiag::from_dense(D2[0]), Tridiag::from_dense(D2[1]),
                      Tridiag::from_dense(D2[2])};
      init_tridiag(T, n_dims, r_dims, dt, nu);
      return;
    }
    for (int k = 0; k < 3; k++) {
      Tridiag T = Tridiag::from_dense(D2[k]);
      d2_lo[k] = T.lo; d2_di[k] = T.di; d2_up[k] = T.up;
      d2_kind[k] = R2RKind::None;
      D2_store[k] = D2[k];
      D2_lu[k].factorize(D2[k]);
    }
    d2_dense_ready = true;
    nu_store = nu;
    dt_store = dt;

    exp_ready = false;   /* dense exponentials: built by apply_exp on demand */
    d2_eig_ready = false;
  }

  /* Same as init for tridiagonal Laplacians given by their bands: O(n)
   * memory, no n x n matrix unless a non-default stepper asks D2s(). */
  void init_tridiag(const Tridiag T[3], int n_dims[3], int r_dims[3],
                    double dt, double nu) {
    for (int k = 0; k < 3; k++) {
      n[k] = n_dims[k];
      ranks[k] = r_dims[k];
      d2_lo[k] = T[k].lo; d2_di[k] = T[k].di; d2_up[k] = T[k].up;
      d2_kind[k] = detect_laplacian_kind_bands(T[k], &d2_a[k]);
      D2_lu[k].factorize_bands(T[k].lo, T[k].di, T[k].up);
      D2_store[k] = DenseMat();
    }
    d2_dense_ready = false;
    nu_store = nu;
    dt_store = dt;
    exp_ready = false;
    d2_eig_ready = false;
  }

  void build_dense_exps() const {
    for (int k = 0; k < 3; k++) {
      const DenseMat& D = D2s()[k];
      DenseMat dtL(D.rows, D.cols);
      for (int j = 0; j < D.cols; j++)
        for (int i = 0; i < D.rows; i++)
          dtL(i, j) = dt_store * nu_store * D(i, j);
      expD[k] = MatrixExponential::compute(dtL);
      DenseMat dtL_half(D.rows, D.cols);
      for (int j = 0; j < D.cols; j++)
        for (int i = 0; i < D.rows; i++)
          dtL_half(i, j) = 0.5 * dt_store * nu_store * D(i, j);
      expD_half[k] = MatrixExponential::compute(dtL_half);
    }
    exp_ready = true;
  }

  /*------------------------------------------------------------------------
   * Apply exponential diffusion (rank-preserving in Tucker).
   * Dispatches to precomputed dense exp or Krylov-based exp.
   *----------------------------------------------------------------------*/
  TuckerTensor3D apply_exp(const TuckerTensor3D& T, bool half = false) const {
    if (!use_krylov_exp) {
      /* Dense precomputed: exp(hD₂ₖ) stored as n×n matrix */
      if (!exp_ready) build_dense_exps();
      if (half)
        return T.apply_kron_exp(expD_half[0], expD_half[1], expD_half[2]);
      else
        return T.apply_kron_exp(expD[0], expD[1], expD[2]);
    }

    /* Krylov-based: compute exp(hD₂ₖ)·Uₖ per mode via block Krylov.
     * Cost: O(m·n·r) per mode (with tridiagonal D₂) vs O(n²·r) for
     * precomputed exp.
     * Rank-preserving: exp of Kronecker sum = Kronecker product of exp. */
    double scaling = (half ? 0.5 : 1.0) * dt_store * nu_store;
    TuckerTensor3D result = T;
    for (int k = 0; k < 3; k++) {
      result.U[k] = KrylovPhiApplicator::apply_exp_mode(
          D2s()[k], T.U[k], scaling, krylov_exp_depth);
    }
    return result;
  }

  /*========================================================================
   * Quadrature phi-sum (default; DLRA_PHI_MODE=krylov for apply_phi_sum).
   *
   *   sum_j c_j phi_{k_j}(s L) T_j,   L = D_0 (+) D_1 (+) D_2,  s = scaling,
   *   phi_0 = exp,  phi_k(z) = int_0^1 e^{tau z} (1-tau)^{k-1}/(k-1)! dtau.
   *
   * e^{tau s L} factorizes exactly, so every quadrature node acts on the
   * factors only; in the eigenbasis D_k = V_k diag(lam_k) V_k^T it is a
   * DIAGONAL row scaling of W_k = V_k^T U_k.  Each (tensor, node) pair is one
   * member of a TuckerSumGroup sharing that tensor's core, the whole sum is
   * rounded ONCE by round_tucker_sum in eigen-coordinates, and the result is
   * rotated back with one GEMM per mode.  This replaces apply_phi_sum, whose
   * extended Krylov basis saturates at d_k = n from N ~ 64 on and so densifies
   * to an n^3 array (cost study 2026-09-23, docs/reports/cavity3d).
   * Identical tensors in the list (G1 under phi_1 and phi_2) are merged: they
   * share nodes and factors and differ only in weight.
   *
   * Nodes: plain Gauss-Legendre on [0,1] with the smallest q >= phi_quad_q
   * whose remainder bound meets phi_quad_tol (q <= 12; the paper's steps,
   * |s L|_max <= 2.4, keep q = 5); beyond that, geometrically graded panels
   * towards tau = 0, which resolve e^{tau z} at every scale 1/|z| and keep
   * stiff steps accurate.
   *======================================================================*/
  /* Eigenbasis of the 1D Laplacian of one direction: a fast orthonormal
   * sine/cosine transform when the operator is one of the uniform-grid
   * Laplacians of fast_r2r.h (no V stored), else the dense eigenvectors V. */
  struct ModeEig { DenseMat V; std::vector<double> lam; R2RKind kind = R2RKind::None; };
  ModeEig d2_eig[3];
  bool d2_eig_ready = false;
  /* Defaults since 2026-12-02: quadrature phi-sum (since 2026-09-24), the
   * pressure forcing as part of the exact, unprojected source (forcing_mode 5)
   * and fibre sampling of the convection.  DLRA_FORCING_PROJ=complement and
   * DLRA_CONV_SAMPLING=slices restore the configuration of every result up to
   * 2026-12-01; DLRA_PHI_MODE=krylov and DLRA_FORCING_PROJ=ie those up to
   * 2026-09-22.  DLRA_SOURCE_PROJ=orthogonal projects the source (see
   * source_at; an ablation, not used for any result). */
  bool phi_quadrature = true;        /* env DLRA_PHI_MODE=krylov|quadrature   */
  /* Quadrature and rounding of the phi-sum, defaults since 2026-12-02 (were
   * q >= 5, tol 5e-8, oversampling 20, width-check tolerance 0.1).  The
   * Gauss-Legendre remainder bound 1e-5 is on the phi-term, which carries a
   * fraction h ||G|| / ||Y|| ~ 1e-2 of the state, so it stays orders of
   * magnitude below the truncation error; it gives q = 4 at |h Lambda| <= 2.4
   * and q = 3 at the half step.  Oversampling 10 with tolerance 1 keeps the
   * rounding within 1.005 of the dense ST-HOSVD error at the 95th percentile
   * (shadow check, N=64, Re=1000, r=16 and 24), and the sketch is 30 % narrower. */
  int phi_quad_q = 3;                /* minimum number of nodes, env DLRA_PHI_QUAD_Q */
  double phi_quad_tol = 1e-5;        /* bound on the phi_1, phi_2 quadrature error, env DLRA_PHI_QUAD_TOL */
  int phi_quad_oversampling = 10;    /* env DLRA_PHI_OVERSAMPLING */
  /* Width-check tolerance of the phi-sum rounding (DLRA_PHI_GAP_TOL); the
   * sketch is widened when the estimated missed energy exceeds phi_gap_tol
   * times the energy the truncation discards. */
  double phi_gap_tol = 1.0;
  uint64_t phi_quad_calls = 0;       /* seed sequence: deterministic per run */
  uint64_t phi_quad_seed = 0xD1FFu;
  /* Eigen-coordinates of the inputs of the previous phi-sum, reused when the
   * same tensor comes back (the state, the first-stage convection, the
   * forcing and the lid enter both stages; the lid every step).  Matched by
   * the factor entries themselves, so a reuse is exact (since 2026-12-02). */
  struct EigCacheEntry { DenseMat U[3], W[3]; };
  std::vector<EigCacheEntry> eig_cache;
  const DenseMat* eig_cache_find(const TuckerTensor3D& T) const {
    for (const auto& c : eig_cache) {
      bool same = true;
      for (int k = 0; k < 3 && same; k++)
        same = c.U[k].rows == T.U[k].rows && c.U[k].cols == T.U[k].cols &&
               std::memcmp(c.U[k].data.data(), T.U[k].data.data(),
                           sizeof(double) * c.U[k].data.size()) == 0;
      if (same) return c.W;
    }
    return nullptr;
  }
  bool forcing_complement = true;    /* env DLRA_FORCING_PROJ=ie|complement   */
  /* Pressure-forcing projection of the strict combined step (review M3,
   * 2026-10-04 ablation, default unchanged):
   *   0 ie          seven-term inclusion-exclusion P7
   *   1 complement  P7 in the complement form (production)
   *   2 tangent     the forcing joins the convection on the slices and is
   *                 projected with it by the tangent projector of eq. (PY)
   *                 (V-DEIM; Dirac-Frenkel under dense_df_eval)
   *   3 ortho       orthogonal (Dirac-Frenkel) tangent projection of the
   *                 densified forcing, then added and truncated like P7
   *   4 orthof      the same orthogonal tangent projection computed from the
   *                 Tucker factors of the forcing (no full-grid array);
   *                 the sum with the projected convection is a tangent
   *                 vector of rank <= 2r, so its truncation to 2r is exact
   *   5 exact       the forcing is not projected: it joins the exact source
   *                 (the boundary datum) and enters every stage with it
   *                 (default; DLRA_SOURCE_PROJ=orthogonal projects the
   *                 whole source, see source_at)
   * Modes 2-5 act only in step_perk2_deim_tucker_strict_combined; the
   * other steppers keep the complement form (mode 4 also in the
   * rank-adaptive step). */
  int forcing_mode = 5;

  /* Sampling of the nonlinearity for the V-DEIM projection (2026-12-01),
   * env DLRA_CONV_SAMPLING=slices|fibers.  "fibers" evaluates the convection
   * only where eq. (34) needs it -- at S0 x S1 x S2 and on r_k mode-k fibres
   * per mode, O(r n + r^3) entries [CKLV25, Sec. 5.1] -- through
   * eval_G_cross / eval_G_fibers, which the caller sets per stage like
   * eval_G_slice.  Without them, or for another projector, slices are used. */
  bool conv_fibers = true;

  /* Rank-adaptive variant (2026-12-02).  adapt_tol > 0 turns the strict
   * combined step (stages 1 and 2, quadrature phi-sum) into the rank-adaptive
   * step: every rounding of a phi-sum to the working rank becomes the energy
   * rounding T_tau of round_tucker_sum_stacks_energy (criterion
   * sum_{i>s} sigma_i^2 < tol^2 sum_i sigma_i^2 per mode, s in [adapt_rmin,
   * adapt_rmax]), and the projection of each stage works at the current rank
   * of its stage value (output rank <= 2 rank).  Everything else -- fibre
   * sampling, exact sources, synchronous stages, quadrature nodes -- is the
   * fixed-rank step.  Set by DLRAMomentum::step_simple_tucker_adaptive and
   * DLRAHeat::step_heat_adaptive for the duration of a step. */
  double adapt_tol = 0.0;
  int adapt_rmin = 2;
  int adapt_rmax = 0;        /* 0: no cap below the grid size */
  int adapt_margin(int r) const { return std::max(2, r / 4); }

  std::function<void(const TuckerTensor3D& Yc, const std::vector<int>& I0,
                     const std::vector<int>& I1, const std::vector<int>& I2,
                     double* out)> eval_G_cross;
  std::function<void(const TuckerTensor3D& Yc, int k, int np, const int* jA,
                     const int* jB, double* out)> eval_G_fibers;

  void read_phi_env() {
    if (const char* e = std::getenv("DLRA_PHI_MODE"))
      phi_quadrature = (std::strcmp(e, "krylov") != 0);
    if (const char* e = std::getenv("DLRA_PHI_QUAD_Q"))
      phi_quad_q = std::max(2, std::atoi(e));
    if (const char* e = std::getenv("DLRA_PHI_QUAD_TOL"))
      phi_quad_tol = std::atof(e);
    if (const char* e = std::getenv("DLRA_FORCING_PROJ")) {
      forcing_complement = (std::strcmp(e, "ie") != 0);
      forcing_mode = !std::strcmp(e, "ie") ? 0 : !std::strcmp(e, "complement") ? 1
                   : !std::strcmp(e, "tangent") ? 2 : !std::strcmp(e, "ortho") ? 3
                   : !std::strcmp(e, "orthof") ? 4 : 5;
    }
    if (const char* e = std::getenv("DLRA_SOURCE_PROJ"))
      project_source = (std::strcmp(e, "orthogonal") == 0);
    if (const char* e = std::getenv("DLRA_PHI_OVERSAMPLING"))
      phi_quad_oversampling = std::max(0, std::atoi(e));
    if (const char* e = std::getenv("DLRA_PHI_GAP_TOL"))
      phi_gap_tol = std::atof(e);
    if (const char* e = std::getenv("DLRA_CONV_SAMPLING"))
      conv_fibers = !std::strcmp(e, "fibers");
    proj_diag = std::getenv("DLRA_PROJ_DIAG") != nullptr;
    if (const char* e = std::getenv("DLRA_NORMAL_DIAG"))
      normal_diag_every = std::max(0, std::atoi(e));
  }

  void ensure_d2_eig() {
    if (d2_eig_ready) return;
    for (int k = 0; k < 3; k++) {
      const int n = (int)d2_di[k].size();
      const R2RKind kind = FastR2R::available() ? d2_kind[k] : R2RKind::None;
      if (kind != R2RKind::None) {   /* analytic eigenvalues, fast transform */
        d2_eig[k].kind = kind;
        d2_eig[k].lam = laplacian_eigenvalues(kind, n, d2_a[k]);
        d2_eig[k].V = DenseMat();
        continue;
      }
      const DenseMat& D = D2s()[k];
      d2_eig[k].kind = R2RKind::None;
      double asym = 0.0, big = 0.0;
      for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
          asym = std::max(asym, std::fabs(D(i, j) - D(j, i)));
          big = std::max(big, std::fabs(D(i, j)));
        }
      if (asym > 1e-12 * big) {
        std::fprintf(stderr, "apply_phi_sum_quadrature: D2[%d] is not symmetric "
                     "(%.2e); the eigenbasis route does not apply\n", k, asym);
        std::abort();
      }
      DenseMat A = D;
      std::vector<double> lam(n);
      int lwork = -1, info = 0;
      double wq;
      dsyev_("V", "U", &n, A.ptr(), &n, lam.data(), &wq, &lwork, &info);
      lwork = (int)wq;
      std::vector<double> work(lwork);
      dsyev_("V", "U", &n, A.ptr(), &n, lam.data(), work.data(), &lwork, &info);
      assert(info == 0);
      d2_eig[k].V = std::move(A);
      d2_eig[k].lam = std::move(lam);
    }
    d2_eig_ready = true;
  }

  /* W = V^T U (to the eigenbasis of direction k) and U = V W (back). */
  void eig_forward(int k, const DenseMat& U, DenseMat& W) const {
    if (d2_eig[k].kind != R2RKind::None) FastR2R::forward(d2_eig[k].kind, U, W);
    else DenseMat::gemm(d2_eig[k].V, U, W, 1.0, 0.0, true, false);
  }
  void eig_backward(int k, const DenseMat& W, DenseMat& U) const {
    if (d2_eig[k].kind != R2RKind::None) FastR2R::backward(d2_eig[k].kind, W, U);
    else DenseMat::gemm(d2_eig[k].V, W, U);
  }

  /* Gauss-Legendre nodes and weights on [0,1] (Golub-Welsch). */
  static void gauss_legendre01(int q, std::vector<double>& x, std::vector<double>& w) {
    DenseMat J(q, q);
    for (int i = 0; i + 1 < q; i++) {
      double b = (i + 1) / std::sqrt(4.0 * (i + 1) * (i + 1) - 1.0);
      J(i, i + 1) = J(i + 1, i) = b;
    }
    std::vector<double> ev(q);
    int n = q, lwork = -1, info = 0;
    double wq;
    dsyev_("V", "U", &n, J.ptr(), &n, ev.data(), &wq, &lwork, &info);
    lwork = (int)wq;
    std::vector<double> work(lwork);
    dsyev_("V", "U", &n, J.ptr(), &n, ev.data(), work.data(), &lwork, &info);
    x.resize(q); w.resize(q);
    for (int i = 0; i < q; i++) {
      x[i] = 0.5 * (ev[i] + 1.0);
      w[i] = J(0, i) * J(0, i);          /* 2 v0^2 on [-1,1], halved for [0,1] */
    }
  }

  /* Gauss-Legendre remainder on [0,1] for f(tau) = (1-tau)^m e^{tau z}, m <= 1:
   *   |E_q| <= max|f^(2q)| (q!)^4 / ((2q+1) ((2q)!)^3),
   *   max|f^(2q)| <= |z|^{2q} (1 + 2q/|z|)   (the m = 1 term of phi_2). */
  static double gl_remainder_bound(int q, double Z) {
    if (Z <= 0.0) return 0.0;
    const double lb = 2.0 * q * std::log(Z) + 4.0 * std::lgamma(q + 1.0)
                    - std::log(2.0 * q + 1.0) - 3.0 * std::lgamma(2.0 * q + 1.0);
    return std::exp(lb) * (1.0 + 2.0 * q / Z);
  }

  void phi_quad_nodes(double Zmax, std::vector<double>& tau, std::vector<double>& wt) const {
    std::vector<double> x, w;
    tau.clear(); wt.clear();
    int q = phi_quad_q;
    while (q < 12 && gl_remainder_bound(q, Zmax) > phi_quad_tol) q++;
    if (gl_remainder_bound(q, Zmax) <= phi_quad_tol) {
      gauss_legendre01(q, x, w);
      tau = x; wt = w;
      return;
    }
    gauss_legendre01(phi_quad_q, x, w);
    const int M = std::max(0, (int)std::ceil(std::log2(std::max(Zmax, 1.0)))) + 1;
    std::vector<double> edges = {0.0};
    for (int m = M + 1; m >= 0; m--) edges.push_back(std::ldexp(1.0, -m));
    for (size_t p = 0; p + 1 < edges.size(); p++) {
      const double a = edges[p], b = edges[p + 1];
      for (int i = 0; i < phi_quad_q; i++) {
        tau.push_back(a + (b - a) * x[i]);
        wt.push_back((b - a) * w[i]);
      }
    }
  }

  /* Shadow check for the phi-sum (diagnostics only, DLRA_SHADOW_EVERY=k, grids
   * <= 96^3): the exact sum is evaluated densely in eigen-coordinates and the
   * rounded result R (still in eigen-coordinates) is compared with it relative
   * to the error of the dense HOSVD truncation to the same rank. */
  static int phi_shadow_every() {
    static const int k = [] {
      const char* e = std::getenv("DLRA_SHADOW_EVERY");
      return e ? std::atoi(e) : 0;
    }();
    return k;
  }
  void shadow_phi(double s, const TuckerTensor3D* T, const int* ord, const double* coef,
                  int J, const TuckerTensor3D& R_eig, const int rk[3], double Zmax,
                  int nodes) const {
    const int n0 = (int)d2_eig[0].lam.size(), n1 = (int)d2_eig[1].lam.size(),
              n2 = (int)d2_eig[2].lam.size();
    std::vector<double> Z((size_t)n0 * n1 * n2, 0.0), X(Z.size());
    for (int j = 0; j < J; j++) {
      TuckerTensor3D E = T[j];
      for (int k = 0; k < 3; k++) eig_forward(k, T[j].U[k], E.U[k]);
      E.to_full(X.data());
      for (int i0 = 0; i0 < n0; i0++)
        for (int i1 = 0; i1 < n1; i1++)
          for (int i2 = 0; i2 < n2; i2++) {
            const size_t idx = ((size_t)i0 * n1 + i1) * n2 + i2;
            const double z = s * (d2_eig[0].lam[i0] + d2_eig[1].lam[i1] + d2_eig[2].lam[i2]);
            Z[idx] += coef[j] * KrylovPhiApplicator::eval_phi(z, ord[j]) * X[idx];
          }
    }
    TuckerTensor3D H = TuckerTensor3D::hosvd(Z.data(), n0, n1, n2, rk[0], rk[1], rk[2]);
    std::vector<double> Hd(Z.size()), Rd(Z.size());
    H.to_full(Hd.data());
    R_eig.to_full(Rd.data());
    double eh = 0.0, er = 0.0, nz = 0.0;
    for (size_t i = 0; i < Z.size(); i++) {
      eh += (Hd[i] - Z[i]) * (Hd[i] - Z[i]);
      er += (Rd[i] - Z[i]) * (Rd[i] - Z[i]);
      nz += Z[i] * Z[i];
    }
    std::printf("  [shadow phi #%llu] J=%d |sL|max=%.2f nodes=%d: |R-Z|/|HOSVD_r(Z)-Z| = %.6f "
                "(trunc err %.2e)\n", (unsigned long long)(phi_quad_calls - 1), J, Zmax, nodes,
                std::sqrt(er / eh), std::sqrt(eh / nz));
    std::fflush(stdout);
  }

  TuckerTensor3D apply_phi_sum_quadrature(double scaling,
                                          const TuckerTensor3D* tensors,
                                          const int* phi_orders,
                                          const double* coefficients,
                                          int num_terms, int r0, int r1, int r2) {
    ensure_d2_eig();
    double Zmax = 0.0;
    for (int k = 0; k < 3; k++) {
      double m = 0.0;
      for (double l : d2_eig[k].lam) m = std::max(m, std::fabs(l));
      Zmax += scaling * m;
    }
    std::vector<double> tau, wt;
    phi_quad_nodes(Zmax, tau, wt);
    const int Q = (int)tau.size();

    /* Merge identical tensors: one entry per distinct tensor, with its phi_0
     * weight and a weight per node summed over its phi_k (k >= 1) terms. */
    auto same = [](const TuckerTensor3D& a, const TuckerTensor3D& b) {
      if (a.r[0] != b.r[0] || a.r[1] != b.r[1] || a.r[2] != b.r[2]) return false;
      if (a.core != b.core) return false;
      for (int k = 0; k < 3; k++) if (a.U[k].data != b.U[k].data) return false;
      return true;
    };
    struct Entry { int idx; double c0; std::vector<double> cq; };
    std::vector<Entry> ent;
    for (int j = 0; j < num_terms; j++) {
      Entry* e = nullptr;
      for (auto& x : ent) if (same(tensors[x.idx], tensors[j])) { e = &x; break; }
      if (!e) { ent.push_back(Entry{j, 0.0, std::vector<double>(Q, 0.0)}); e = &ent.back(); }
      const int ord = phi_orders[j];
      if (ord == 0) { e->c0 += coefficients[j]; continue; }
      double fact = 1.0;
      for (int i = 2; i < ord; i++) fact *= i;
      for (int q = 0; q < Q; q++)
        e->cq[q] += coefficients[j] * wt[q] * std::pow(1.0 - tau[q], ord - 1) / fact;
    }

    /* members of the sum per distinct input: its eigen-coordinates W, and per
     * member a coefficient and a node; the stacked blocks [W e^{t s Lambda}]
     * are written once below (no per-member copies, reused by the retries) */
    struct PhiEntry { const TuckerTensor3D* T; DenseMat W[3]; std::vector<double> c, t; };
    std::vector<PhiEntry> pe;
    std::vector<EigCacheEntry> next_cache;
    for (const auto& e : ent) {
      const TuckerTensor3D& T = tensors[e.idx];
      DenseMat W[3];
      { NProf np("pred  phi-sum: sine/cosine transforms");
        EigCacheEntry ce;
        if (const DenseMat* hit = eig_cache_find(T)) {
          for (int k = 0; k < 3; k++) W[k] = hit[k];
        } else {
          for (int k = 0; k < 3; k++) eig_forward(k, T.U[k], W[k]);
        }
        for (int k = 0; k < 3; k++) { ce.U[k] = T.U[k]; ce.W[k] = W[k]; }
        next_cache.push_back(std::move(ce));
      }
      if (T.r[0] == 0 || T.r[1] == 0 || T.r[2] == 0) continue;
      PhiEntry x;
      x.T = &T;
      for (int k = 0; k < 3; k++) x.W[k] = std::move(W[k]);
      if (e.c0 != 0.0) { x.c.push_back(e.c0); x.t.push_back(1.0); }
      for (int q = 0; q < Q; q++) if (e.cq[q] != 0.0) { x.c.push_back(e.cq[q]); x.t.push_back(tau[q]); }
      if (!x.c.empty()) pe.push_back(std::move(x));
    }
    std::vector<TuckerSumGroup> groups;               /* cores and coefficients only */
    groups.reserve(pe.size());
    for (const auto& x : pe) {
      TuckerSumGroup g = TuckerSumGroup::shared_core(x.T->core, x.T->r);
      g.coef = x.c;
      groups.push_back(std::move(g));
    }
    std::vector<TuckerSumStack> st;
    st.reserve(pe.size());
    {
      NProf npa("pred  phi-sum: term assembly (node scalings)");
      std::vector<double> sc;
      for (size_t i = 0; i < pe.size(); i++) {
        TuckerSumStack s;
        s.g = &groups[i];
        const int m = (int)pe[i].c.size();
        for (int j = 0; j < m; j++) s.act.push_back(j);
        for (int k = 0; k < 3; k++) {
          const DenseMat& Wk = pe[i].W[k];
          const int nk = Wk.rows, rk = Wk.cols;
          const std::vector<double>& lam = d2_eig[k].lam;
          s.S[k] = DenseMat(nk, m * rk);
          sc.resize(nk);
          for (int j = 0; j < m; j++) {
            for (int ii = 0; ii < nk; ii++) sc[ii] = std::exp(pe[i].t[j] * scaling * lam[ii]);
            for (int a = 0; a < rk; a++) {
              const double* src = Wk.data.data() + (size_t)a * nk;
              double* dst = s.S[k].data.data() + ((size_t)j * rk + a) * nk;
              for (int ii = 0; ii < nk; ii++) dst[ii] = sc[ii] * src[ii];
            }
          }
        }
        tucker_sum_stack_unfold(s);
        st.push_back(std::move(s));
      }
    }

    eig_cache.swap(next_cache);
    const int rk[3] = {r0, r1, r2};
    const uint64_t seed = phi_quad_seed + 0x9E3779B97F4A7C15ull * (phi_quad_calls++);
    RoundSite site(RoundProfile::PHI);
    TuckerTensor3D R;
    { NProf np("pred  phi-sum: rounding to rank r");
      const int nmode[3] = {(int)d2_eig[0].lam.size(), (int)d2_eig[1].lam.size(),
                            (int)d2_eig[2].lam.size()};
      if (adapt_tol > 0.0) {
        int cap[3], start[3];
        for (int k = 0; k < 3; k++) {
          cap[k] = (adapt_rmax > 0) ? std::min(adapt_rmax, nmode[k]) : nmode[k];
          start[k] = std::min(cap[k], rk[k] + adapt_margin(rk[k]));
        }
        R = round_tucker_sum_stacks_energy(st, nmode, adapt_tol, adapt_rmin, cap, start,
                                           phi_quad_oversampling, seed);
      } else
      R = round_tucker_sum_stacks(st, nmode, rk, phi_quad_oversampling, seed, phi_gap_tol);
    }
    if (phi_shadow_every() > 0 && (phi_quad_calls - 1) % phi_shadow_every() == 0 &&
        d2_eig[0].lam.size() <= 96 && d2_eig[1].lam.size() <= 96 && d2_eig[2].lam.size() <= 96)
      shadow_phi(scaling, tensors, phi_orders, coefficients, num_terms, R, rk, Zmax, Q);
    NProf np("pred  phi-sum: sine/cosine transforms");
    for (int k = 0; k < 3; k++) {
      DenseMat VU;
      eig_backward(k, R.U[k], VU);
      R.U[k] = std::move(VU);
    }
    return R;
  }

  /*------------------------------------------------------------------------
   * Rebuild DEIM projector for the current Y.  Called at every PERK stage:
   * the canonical algorithm projects each stage's RHS onto the *current*
   * tangent space T_Y M_r, with no cross-stage caching.
   *----------------------------------------------------------------------*/
  void update_projector(const TuckerTensor3D& Y) {
    proj.build(Y.U);
  }

  /*------------------------------------------------------------------------
   * Scheme diagnostic: when set, stage 2 of the combined PERK2 paths
   * (strict and midpoint) reuses the stage-1 DEIM projector instead of
   * rebuilding it at Y_half.  Isolates the cross-stage projector/index-
   * switching order-killing mechanism identified by the 2026-08-13 scheme
   * matrix (docs/reports/cavity3d/scheme_matrix_memprobe_aniso_pilot.md).
   * Not a production mode.  Benchmark drivers wire DLRA_PERK2_FREEZE_PROJ=1.
   *----------------------------------------------------------------------*/
  bool freeze_stage2_projector = false;

  /* Optional stage hook for non-autonomous right-hand sides (oscillating lid,
   * 2026-09-24): called with 0 before the stage-1 evaluation of G (time t_n)
   * and with 1 before the stage-2 evaluation (time t_n + c2 h, c2 = 1/2) by
   * step_perk2_deim_tucker_strict_combined and _midpoint_combined.  The
   * callee updates whatever the slice callback reads (DLRAMomentum: U_lid).
   * Unset, nothing changes. */
  std::function<void(int)> on_stage;

  /*------------------------------------------------------------------------
   * Exact source (production default since 2026-10-01).  The source b(t) of
   * the semi-discrete equation
   *
   *     A' = L A + G(A) + b(t)
   *
   * (the lid of the cavity, the heated wall of the scalar, a manufactured
   * forcing; in the strict combined step also the pressure forcing, forcing
   * mode 5) is a Tucker tensor of low rank.  It is kept out of the DEIM
   * samples and out of every projection, and enters each stage with the time
   * weights the matched FOM gives it in the same scheme -- the FOMs add it to
   * their right-hand side G at the stage times (FOMSolverFFT, FOMHeatFFT), so
   * at full rank the DLRA reproduces them:
   *   strict ETD2, c2 = 1/2:  stage 1  c2 h phi_1(c2 hL) b_1,
   *                           stage 2  h phi_1(hL) b_1 + (h/c2) phi_2(hL)(b_2 - b_1);
   *   phi_1 midpoint:         stage 1 as above, stage 2  h phi_1(hL) b_2;
   *   PERK1:                  h phi_1(hL) b_1;
   *   Lawson midpoint, exp-Euler, Krylov and orthogonal steppers: b_i joins
   *     the projected right-hand side G_i of stage i unprojected, so it gets
   *     exactly the weights of G_i.
   * The rounding that ends every stage returns it to the manifold.  Applied
   * exactly, the source adds nothing to the defect of the projected right-
   * hand side; its normal component enters the error bound only through the
   * normal component of the whole field (the PERK error bound of the paper).
   *
   * Ablation (2026-12-11, DLRA_SOURCE_PROJ=orthogonal, no result uses it):
   * the source enters every stage i through its orthogonal tangent
   * projection at the stage value, P_O(Y_i)[b(t_n + c_i h)], computed from
   * its factors; the PERK steps are then those of the DLRA
   * Y' = L Y + P_O(Y)[b] + P_I(Y)[G(Y)].  In the strict combined step it is
   * merged into the V-DEIM assembly of G_i (ObliqueTuckerProjector::
   * extra_source), so G_i keeps rank <= 2r and the phi-sum has no source
   * term; elsewhere it is added to G_i.  Same cost per step; at N=64,
   * Re=1000 the error against the FOM changed by -25 % (r=24) to +10 %
   * (r=16), and on the manufactured solution (N=32, r=16) the step-dependent
   * low-rank error grew 2-3.5 times.
   *
   * source_at(stage, B) fills B with b at the current stage time: the stage
   * hook on_stage (a time-dependent lid) has already moved the boundary data
   * there.  Unset (DLRA_LID_EXACT=0, or no datum): no source term; the slice
   * callback then carries the datum and it is projected with G, which is the
   * treatment of every result before 2026-10-01.
   *----------------------------------------------------------------------*/
  std::function<void(int, TuckerTensor3D&)> source_at;
  bool project_source = false;       /* env DLRA_SOURCE_PROJ=exact|orthogonal */

  /* b at stage 0 or 1 into B; false when there is no source. */
  bool stage_source(int stage, TuckerTensor3D& B) const {
    if (!source_at) return false;
    source_at(stage, B);
    return true;
  }

  /* P_O(Yc)[B], the orthogonal tangent projection at Yc of a Tucker tensor,
   * from its factors: rank <= 2r, no full-grid array. */
  TuckerTensor3D project_source_at(const TuckerTensor3D& Yc, const TuckerTensor3D& B) const {
    NProf np("pred  orthogonal projection of the source");
    return ObliqueTuckerProjector::project_tucker_orthogonal_factored(
        Yc, B, 2 * Yc.r[0], 2 * Yc.r[1], 2 * Yc.r[2]);
  }

  /* The source of stage 0 or 1 at the stage value Yc: b itself, or P_O(Yc)[b]
   * under DLRA_SOURCE_PROJ=orthogonal.  False when there is no source. */
  bool stage_source_at(int stage, const TuckerTensor3D& Yc, TuckerTensor3D& B) const {
    if (!stage_source(stage, B)) return false;
    if (project_source) B = project_source_at(Yc, B);
    return true;
  }

  /* G <- G + P_O(Yc)[B], truncated to the projection rank: G and P_O(Yc)[B]
   * are tangent vectors at Yc, so the truncation is exact. */
  void add_projected_source(TuckerTensor3D& G, const TuckerTensor3D& Yc,
                            const TuckerTensor3D& B, int t0, int t1, int t2) const {
    G = G.add(project_source_at(Yc, B)).truncate(t0, t1, t2);
  }

  /* Merge P_O(Yc)[B] into the next V-DEIM assembly of the projector
   * (ObliqueTuckerProjector::extra_source).  merge_source_end() says whether
   * an assembly took it; if not (dense or legacy projectors), the caller adds
   * it with add_projected_source. */
  void merge_source_begin(bool on, const TuckerTensor3D& B) {
    proj.extra_source = on ? &B : nullptr;
    proj.extra_source_used = false;
  }
  bool merge_source_end() {
    const bool used = proj.extra_source && proj.extra_source_used;
    proj.extra_source = nullptr;
    proj.extra_source_used = false;
    return used;
  }

  /* G_i <- G_i + b_i, unprojected and untruncated (rank + rank(b)). */
  static void add_source(TuckerTensor3D& G, const TuckerTensor3D& B) {
    G = G.add(B);
  }

  /* Bitwise equality of two Tucker tensors (constant source: b_2 == b_1). */
  static bool same_tensor(const TuckerTensor3D& a, const TuckerTensor3D& b) {
    if (a.r[0] != b.r[0] || a.r[1] != b.r[1] || a.r[2] != b.r[2]) return false;
    if (a.core != b.core) return false;
    for (int k = 0; k < 3; k++) if (a.U[k].data != b.U[k].data) return false;
    return true;
  }

  /* Forcing mode 2: add the slice (mode, idx) of the Tucker forcing to sl. */
  void add_forcing_slice(const TuckerTensor3D& F, int mode, int idx, double* sl) const {
    const size_t sz = (mode == 0) ? (size_t)n[1] * n[2]
                    : (mode == 1) ? (size_t)n[0] * n[2] : (size_t)n[0] * n[1];
    std::vector<double> buf(sz);
    F.extract_slice(mode, idx, buf.data());
    for (size_t i = 0; i < sz; i++) sl[i] += buf[i];
  }

  /* Projected pressure forcing of the strict combined step, forcing modes
   * 0, 1, 3, 4 (mode 2 joins the slices, mode 5 joins the source). */
  TuckerTensor3D project_forcing(const TuckerTensor3D& Yc, const TuckerTensor3D& F,
                                 int t0, int t1, int t2) const {
    if (forcing_mode == 3) return ortho_project_forcing(Yc, F, t0, t1, t2);
    if (forcing_mode == 4)
      return ObliqueTuckerProjector::project_tucker_orthogonal_factored(Yc, F, t0, t1, t2);
    return forcing_complement ? proj.project_tucker_complement(F, t0, t1, t2)
                              : proj.project_tucker_tensor(F, t0, t1, t2);
  }

  /* V-DEIM projection of the nonlinearity at Yc from point and fibre samples
   * (conv_fibers); eval_G_cross / eval_G_fibers evaluate it at Yc. */
  bool use_fiber_sampling(bool f_tangent) const {
    return conv_fibers && eval_G_cross && eval_G_fibers && !dense_df_eval &&
           !f_tangent && effective_projector_kind() == ProjectorKind::VDeim2r;
  }
  TuckerTensor3D project_from_fibers(const TuckerTensor3D& Yc, bool prof,
                                     int t0, int t1, int t2) {
    ObliqueTuckerProjector::PointSampler smp;
    smp.cross = [&](const std::vector<int>& I0, const std::vector<int>& I1,
                    const std::vector<int>& I2, double* out) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      NProf np("pred  convection at points (r^3)");
      eval_G_cross(Yc, I0, I1, I2, out);
    };
    smp.fibers = [&](int k, int np, const int* jA, const int* jB, double* out) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      NProf npf("pred  convection on fibres (r per mode)");
      eval_G_fibers(Yc, k, np, jA, jB, out);
    };
    return proj.project_tucker_interpolatory_points(Yc, smp, n[0], n[1], n[2], t0, t1, t2);
  }

  /* Forcing mode 3: Dirac-Frenkel tangent projection at Yc of the densified
   * forcing (O(n^3), verification only). */
  TuckerTensor3D ortho_project_forcing(const TuckerTensor3D& Yc,
                                       const TuckerTensor3D& F,
                                       int t0, int t1, int t2) const {
    std::vector<double> Ff((size_t)n[0] * n[1] * n[2]);
    F.to_full(Ff.data());
    return ObliqueTuckerProjector::project_tucker_orthogonal_dense(
        Yc, Ff.data(), n[0], n[1], n[2], t0, t1, t2);
  }

  /*------------------------------------------------------------------------
   * Projector diagnostics (review M8, 2026-10-04), env DLRA_PROJ_DIAG.
   * After each stage's projection of the strict combined step: the spectral
   * norms of both inverse families of eq. (PY-blocks), ||(S_k^T U_k)^{-1}||_2
   * (proj.interp) and ||(V_k^T S_{V_k})^{-1}||_2 (V-DEIM row-space selection,
   * recomputed for the same Y), and how many selected indices changed: per
   * mode the QDEIM rows and the selected (row, column) fibre pairs of the
   * row-space selection, against the same stage of the previous step
   * (sw*) and, for stage 2, against stage 1 of the same step (cross*).
   *----------------------------------------------------------------------*/
  bool proj_diag = false;
  struct ProjDiagRec {
    bool valid = false;
    double normU[3] = {0, 0, 0}, normV[3] = {0, 0, 0};
    std::vector<int> idxU[3];
    std::vector<long long> pairV[3];
  };
  ProjDiagRec diag_last[2];
  struct ProjDiagStep {
    double normU_max[2] = {0, 0}, normV_max[2] = {0, 0}, comb_max[2] = {0, 0};
    int swU[2] = {-1, -1}, swV[2] = {-1, -1};
    int crossU = -1, crossV = -1;
    /* kappa_Y of eq. (kappa), from the per-mode norms (DLRA_PROJ_DIAG), and
     * the normal components of normal_record (DLRA_NORMAL_DIAG); NaN when
     * not computed at this step. */
    double kappa[2] = {NAN, NAN};
    double gnorm[2] = {NAN, NAN}, nperp[2] = {NAN, NAN}, nproj[2] = {NAN, NAN};
  } diag_step;

  static double spec_norm(const DenseMat& M) {
    if (M.rows == 0 || M.cols == 0) return 0.0;
    std::vector<double> sv = M.singular_values();
    return sv.empty() ? 0.0 : sv[0];
  }
  template <class T>
  static int n_new(const std::vector<T>& cur, const std::vector<T>& prev) {
    int c = 0;
    for (const T& x : cur)
      if (!std::binary_search(prev.begin(), prev.end(), x)) c++;
    return c;
  }
  void diag_record(int stage, const TuckerTensor3D& Yc) {
    ProjDiagRec rec;
    rec.valid = true;
    const bool vdeim = !dense_df_eval;
    for (int k = 0; k < 3; k++) {
      rec.normU[k] = spec_norm(proj.interp[k]);
      rec.idxU[k] = proj.deim[k].indices;
      std::sort(rec.idxU[k].begin(), rec.idxU[k].end());
      if (vdeim) {
        ObliqueTuckerProjector::VDeimData vd =
            proj.compute_v_deim_mode(k, Yc.core, Yc.r[0], Yc.r[1], Yc.r[2]);
        rec.normV[k] = spec_norm(vd.inv_V);
        int l = (k == 0) ? 1 : (k == 1) ? 2 : 0;
        int m = (k == 0) ? 2 : (k == 1) ? 0 : 1;
        int rl = Yc.r[l];
        for (int p : vd.p_V) {
          int al = p % rl, am = p / rl;
          rec.pairV[k].push_back((long long)proj.deim[l].indices[al] * 1000003LL
                                 + proj.deim[m].indices[am]);
        }
        std::sort(rec.pairV[k].begin(), rec.pairV[k].end());
      } else {
        rec.normV[k] = std::nan("");
      }
    }
    double nu_ = 0, nv_ = 0, cb_ = 0;
    for (int k = 0; k < 3; k++) {
      nu_ = std::max(nu_, rec.normU[k]);
      nv_ = std::max(nv_, rec.normV[k]);
      cb_ = std::max(cb_, rec.normU[k] * rec.normV[k]);
    }
    diag_step.normU_max[stage] = nu_;
    diag_step.normV_max[stage] = vdeim ? nv_ : std::nan("");
    diag_step.comb_max[stage] = vdeim ? cb_ : std::nan("");
    /* kappa_Y = sum_k ||(S_k^T U_k)^{-1}|| ||(V_k^T S_Vk)^{-1}||
     *         + prod_k ||(S_k^T U_k)^{-1}||   (Lemma 1, eq. kappa) */
    if (vdeim) {
      double s = 0.0, p = 1.0;
      for (int k = 0; k < 3; k++) { s += rec.normU[k] * rec.normV[k]; p *= rec.normU[k]; }
      diag_step.kappa[stage] = s + p;
    } else {
      diag_step.kappa[stage] = std::nan("");
    }
    const ProjDiagRec& prev = diag_last[stage];
    if (prev.valid) {
      int su = 0, sv = 0;
      for (int k = 0; k < 3; k++) {
        su += n_new(rec.idxU[k], prev.idxU[k]);
        if (vdeim) sv += n_new(rec.pairV[k], prev.pairV[k]);
      }
      diag_step.swU[stage] = su;
      diag_step.swV[stage] = vdeim ? sv : -1;
    }
    if (stage == 1 && diag_last[0].valid) {
      int cu = 0, cv = 0;
      for (int k = 0; k < 3; k++) {
        cu += n_new(rec.idxU[k], diag_last[0].idxU[k]);
        if (vdeim) cv += n_new(rec.pairV[k], diag_last[0].pairV[k]);
      }
      diag_step.crossU = cu;
      diag_step.crossV = vdeim ? cv : -1;
    }
    diag_last[stage] = std::move(rec);
  }

  /*------------------------------------------------------------------------
   * Normal components of the convection (2026-12-02), env DLRA_NORMAL_DIAG=k
   * (every k-th step; unset or 0: off).  After each stage's projection, with
   * G the convection on the whole grid at the stage state (diag_G_eval, set
   * by the caller for the duration of the stage; unset: NaN):
   *   gnorm = ||G||_F,
   *   nperp = ||G - P G||_F,       P the orthogonal tangent projection (eq. PO),
   *                                 i.e. the epsilon_G of Assumption 1(iii);
   *   nproj = ||G - P_step G||_F,  P_step the projection the step used: the
   *                                 interpolatory one from the fibres (eq. PI),
   *                                 or P itself under DLRA_DENSE_ORTHO=3.
   * Lemma 1 item 2 bounds nproj / nperp by kappa_Y (diag_record).  Untimed;
   * O(N^3 r) per stage, for N <= 128.  The projected nonlinearity the step
   * keeps is only read, so the run itself is unchanged.
   *----------------------------------------------------------------------*/
  int normal_diag_every = 0;
  long normal_diag_count = 0;
  bool normal_diag_now = false;
  std::function<void(const TuckerTensor3D&, double*)> diag_G_eval;

  void normal_record(int stage, const TuckerTensor3D& Yc, const TuckerTensor3D& Gp,
                     int t0, int t1, int t2) {
    if (stage == 0) normal_diag_now = (normal_diag_count++ % normal_diag_every) == 0;
    diag_step.gnorm[stage] = diag_step.nperp[stage] = diag_step.nproj[stage] = std::nan("");
    if (!normal_diag_now || !diag_G_eval) return;
    const size_t total = (size_t)n[0] * n[1] * n[2];
    std::vector<double> G(total), P(total), Q(total);
    diag_G_eval(Yc, G.data());
    ObliqueTuckerProjector::project_tucker_orthogonal_dense(
        Yc, G.data(), n[0], n[1], n[2], t0, t1, t2).to_full(P.data());
    Gp.to_full(Q.data());
    double g2 = 0.0, a2 = 0.0, b2 = 0.0;
    for (size_t i = 0; i < total; i++) {
      g2 += G[i] * G[i];
      a2 += (G[i] - P[i]) * (G[i] - P[i]);
      b2 += (G[i] - Q[i]) * (G[i] - Q[i]);
    }
    diag_step.gnorm[stage] = std::sqrt(g2);
    diag_step.nperp[stage] = std::sqrt(a2);
    diag_step.nproj[stage] = std::sqrt(b2);
  }

  /* Mechanism study (2026-09-30), off by default: dense_df_eval, when set,
   * makes the combined steps project the DENSE nonlinearity with the
   * Dirac-Frenkel orthogonal projector (O(n^3)) instead of V-DEIM; integrator,
   * forcing projection, exact source and rounding stay as they are
   * (DLRA_DENSE_ORTHO=3). */
  std::function<void(const TuckerTensor3D&, double*)> dense_df_eval;

  /* Projected nonlinearity of the combined steps: V-DEIM of the slices, or
   * Dirac-Frenkel of the dense evaluation under dense_df_eval. */
  TuckerTensor3D project_nonlinearity(
      const TuckerTensor3D& Yc,
      const std::function<void(int, int, double*)>& slice_cb,
      int t0, int t1, int t2,
      const TuckerTensor3D* add_dense = nullptr) const {
    const size_t total = (size_t)n[0] * n[1] * n[2];
    if (dense_df_eval) {
      std::vector<double> Gf(total);
      dense_df_eval(Yc, Gf.data());
      if (add_dense) {                       /* forcing mode 2 under DF */
        std::vector<double> Ff(total);
        add_dense->to_full(Ff.data());
        for (size_t i = 0; i < total; i++) Gf[i] += Ff[i];
      }
      return ObliqueTuckerProjector::project_tucker_orthogonal_dense(
          Yc, Gf.data(), n[0], n[1], n[2], t0, t1, t2);
    }
    return proj.project_tucker_dispatch(Yc, slice_cb, n[0], n[1], n[2],
                                        t0, t1, t2, effective_projector_kind());
  }

  /*------------------------------------------------------------------------
   * Short-form alias that fills in n[] and routes through the projector
   * dispatch (V-DEIM 2r / 3r-augmented / Dirac-Frenkel 2r orthogonal,
   * selected by projector_kind).  Used by the rank-adaptive PERK steppers
   * in dlra_adaptive.h and by the per-stage PERK2-DEIM steppers below.
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_dispatch(
      const TuckerTensor3D& Y,
      std::function<void(int mode, int idx, double* slice_out)> slice_cb,
      int tr0, int tr1, int tr2) {
    return proj.project_tucker_dispatch(Y, slice_cb, n[0], n[1], n[2],
                                         tr0, tr1, tr2,
                                         effective_projector_kind());
  }

  /*------------------------------------------------------------------------
   * Project a dense RHS onto the tangent space at Y, return Tucker.
   *
   * Used by the older step_perk1 / step_perk2 entry points which evaluate
   * G(Y) on the full grid up-front.  Internally wraps the dense rhs as a
   * slice callback and forwards to project_tucker_interpolatory — same V-DEIM
   * path as every other call site, no separate dense-projection code path.
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_and_truncate(const double* rhs_full,
                                       const TuckerTensor3D& Y) {
    update_projector(Y);
    int n0 = n[0], n1 = n[1], n2 = n[2];
    auto slice_cb = [rhs_full, n0, n1, n2](int mode, int idx, double* out) {
      if (mode == 0) {
        for (int j = 0; j < n1; j++)
          for (int k = 0; k < n2; k++)
            out[j * n2 + k] = rhs_full[(size_t)idx * n1 * n2 + j * n2 + k];
      } else if (mode == 1) {
        for (int i = 0; i < n0; i++)
          for (int k = 0; k < n2; k++)
            out[i * n2 + k] = rhs_full[(size_t)i * n1 * n2 + idx * n2 + k];
      } else {
        for (int i = 0; i < n0; i++)
          for (int j = 0; j < n1; j++)
            out[i * n1 + j] = rhs_full[(size_t)i * n1 * n2 + j * n2 + idx];
      }
    };
    return proj.project_tucker_dispatch(
        Y, slice_cb, n[0], n[1], n[2], ranks[0], ranks[1], ranks[2],
        effective_projector_kind());
  }

  /*------------------------------------------------------------------------
   * PERK1 step (exponential Euler):
   *   Y_new = exp(hL) Y + h * exp(hL) * P_Y[G(Y)]
   *
   * G_full : full (n0*n1*n2) array of the nonlinear RHS
   * dt     : time step
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk1(const TuckerTensor3D& Y,
                             const double* G_full,
                             double dt) {
    /* Project G onto tangent space */
    TuckerTensor3D G_tk = project_and_truncate(G_full, Y);

    /* exp(hL) Y */
    TuckerTensor3D expY = apply_exp(Y, false);

    /* exp(hL) G */
    TuckerTensor3D expG = apply_exp(G_tk, false);
    expG.scale(dt);

    /* Add and truncate */
    TuckerTensor3D result = expY.add(expG);
    return result.truncate(ranks[0], ranks[1], ranks[2]);
  }

  /*------------------------------------------------------------------------
   * PERK2 step (exponential midpoint):
   *   Stage 1: G1 = P_Y[G(Y^n)]
   *            Y_half = exp(h/2 L) Y + h/2 exp(h/2 L) G1
   *   Stage 2: G2 = P_Y_half[G(Y_half)]
   *            Y_new = exp(hL) Y + h exp(h/2 L) G2
   *
   * eval_G : callback to evaluate G(Y) — takes Tucker, fills flat array
   * dt     : time step
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt) {

    int total = n[0] * n[1] * n[2];
    std::vector<double> G_full(total);

    /* ─── Stage 1 ─── */
    eval_G(Y, G_full.data());
    TuckerTensor3D G1 = project_and_truncate(G_full.data(), Y);

    /* Y_half = exp(h/2 L) Y + h/2 exp(h/2 L) G1 */
    TuckerTensor3D expHalfY = apply_exp(Y, true);
    TuckerTensor3D expHalfG1 = apply_exp(G1, true);
    expHalfG1.scale(dt / 2.0);
    TuckerTensor3D Y_half = expHalfY.add(expHalfG1);
    Y_half = Y_half.truncate(ranks[0], ranks[1], ranks[2]);

    /* ─── Stage 2 ─── */
    eval_G(Y_half, G_full.data());
    TuckerTensor3D G2 = project_and_truncate(G_full.data(), Y_half);

    /* Y_new = exp(hL) Y + h exp(h/2 L) G2 */
    TuckerTensor3D expFullY = apply_exp(Y, false);
    TuckerTensor3D expHalfG2 = apply_exp(G2, true);
    expHalfG2.scale(dt);
    TuckerTensor3D result = expFullY.add(expHalfG2);
    return result.truncate(ranks[0], ranks[1], ranks[2]);
  }

  /*------------------------------------------------------------------------
   * Fully Tucker-native DEIM-projected PERK2 step.
   *
   * Routes the convection projection through project_tucker_interpolatory
   * (V-DEIM Eq. 34, ≤2r per mode), avoiding any O(n³) intermediate.
   *
   * Optional forcing_tk: additional Tucker-format forcing term (e.g., -∇p)
   * that gets projected onto the tangent space and added to the
   * DEIM-projected convection.  Since P_Y is linear:
   *   P_Y[conv + forcing] = P_Y[conv] + P_Y[forcing]
   *
   * Cost per stage: O(r · n²) for slice eval + structured assembly
   *                 O(r³ + n·r²) for Tucker add / truncate / forcing
   *                 projection
   * Total: O(r · n²) — genuine low-rank complexity.
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_deim_tucker(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt,
      const TuckerTensor3D* forcing_tk = nullptr) {

    bool prof = g_timings().enabled;

    /* ─── Stage 1 ─── */
    auto slice_cb_1 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y, mode, idx, sl);
    };
    { ScopedTimer t(g_timings().deim_build, prof);
      update_projector(Y);
    }
    /* V-DEIM Algorithm 2 returns rank ≤ 2r per mode (Eq. 34, arXiv:2510.19518).
     * We keep this natural rank through the projection / forcing-add stages;
     * the only HOSVD truncation back to r happens at the combined-state
     * formation (Y_half, Y_new), matching the textbook PERK-DEIM formula
     *     Y_new = T_r(exp(hL)·Y + h·φ_1(hL)·P_Y[G(Y)]).
     * Truncating P_Y[G(Y)] to r before combining (the old 3r-aug carryover)
     * silently discards tangent direction at low rank. */
    const int proj_mult =
        (effective_projector_kind() == ProjectorKind::Augmented3r)
            ? dlra_aug_trunc_mult() : 2;
    const int proj_r0 = proj_mult * ranks[0];
    const int proj_r1 = proj_mult * ranks[1];
    const int proj_r2 = proj_mult * ranks[2];

    TuckerTensor3D G1;
    { ScopedTimer t(g_timings().deim_project, prof);
      G1 = project_dispatch(Y, slice_cb_1, proj_r0, proj_r1, proj_r2);
    }

    /* Add projected forcing (e.g., -∇p) if provided */
    if (forcing_tk) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = proj.project_tucker_tensor(
          *forcing_tk, proj_r0, proj_r1, proj_r2);
      G1 = G1.add(F_proj);
      G1 = G1.truncate(proj_r0, proj_r1, proj_r2);
    }

    /* Exact source (Lawson weights, as G1): G1 + b1 */
    TuckerTensor3D B1, B2;
    const bool has_src = stage_source_at(0, Y, B1);
    if (has_src) add_source(G1, B1);

    /* Y_half = exp(h/2 L) Y + h/2 exp(h/2 L) G1 */
    TuckerTensor3D expHalfY, expHalfG1;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      expHalfY = apply_exp(Y, true);
      expHalfG1 = apply_exp(G1, true);
    }
    expHalfG1.scale(dt / 2.0);
    TuckerTensor3D Y_half;
    { ScopedTimer t(g_timings().tucker_arith, prof);
      Y_half = expHalfY.add(expHalfG1);
      Y_half = Y_half.truncate(ranks[0], ranks[1], ranks[2]);
    }

    /* ─── Stage 2 ─── */
    auto slice_cb_2 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y_half, mode, idx, sl);
    };
    { ScopedTimer t(g_timings().deim_build, prof);
      update_projector(Y_half);
    }
    TuckerTensor3D G2;
    { ScopedTimer t(g_timings().deim_project, prof);
      G2 = project_dispatch(Y_half, slice_cb_2, proj_r0, proj_r1, proj_r2);
    }

    if (forcing_tk) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = proj.project_tucker_tensor(
          *forcing_tk, proj_r0, proj_r1, proj_r2);
      G2 = G2.add(F_proj);
      G2 = G2.truncate(proj_r0, proj_r1, proj_r2);
    }

    if (has_src) { stage_source_at(1, Y_half, B2); add_source(G2, B2); }

    /* Y_new = exp(hL) Y + h exp(h/2 L) G2 */
    TuckerTensor3D expFullY, expHalfG2;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      expFullY = apply_exp(Y, false);
      expHalfG2 = apply_exp(G2, true);
    }
    expHalfG2.scale(dt);
    TuckerTensor3D result;
    { ScopedTimer t(g_timings().tucker_arith, prof);
      result = expFullY.add(expHalfG2);
      result = result.truncate(ranks[0], ranks[1], ranks[2]);
    }
    return result;
  }

  /*------------------------------------------------------------------------
   * Rank-ADAPTIVE dense-exp V-DEIM step (Session-2 demonstration).
   *
   * Identical to step_perk2_deim_tucker (same Lawson exp-midpoint backbone,
   * same oblique V-DEIM convection + forcing projection) EXCEPT:
   *   - the DEIM/forcing projection rank is 2*(current Y rank), not 2*ranks,
   *     so it tracks the adapting rank;
   *   - the Y_half / Y_new HOSVD is energy-adaptive
   *     (truncate_adaptive_energy(tol, r_min, r_max)) instead of fixed-rank.
   * The rank therefore grows/shrinks to keep the discarded energy < tol.
   * Additive: the fixed-rank production path is untouched.
   *----------------------------------------------------------------------*/
  /* Stage state of the rank-adaptive step, split like the strict combined
   * step (StrictStage) so that a caller can run the stages of several
   * components synchronously (DLRA_SYNC_STAGES=1, review item M1,
   * 2026-10-04).  step_perk2_deim_tucker_adaptive is stage 1 followed by
   * stage 2, bit for bit the step it always was. */
  struct AdaptiveStage {
    TuckerTensor3D Y_half, B1;
    bool has_src = false;
  };

  /* V-DEIM projection of the convection (+ the projected forcing) at rank
   * 2 x (current rank of Yc), capped at 2 r_max */
  TuckerTensor3D adaptive_proj_with_forcing(
      const TuckerTensor3D& Yc, std::function<void(int, int, double*)> slice_cb,
      int r_max, const TuckerTensor3D* forcing_tk) {
    int p0 = 2*Yc.r[0], p1 = 2*Yc.r[1], p2 = 2*Yc.r[2];
    if (r_max > 0) { p0 = std::min(p0, 2*r_max); p1 = std::min(p1, 2*r_max); p2 = std::min(p2, 2*r_max); }
    update_projector(Yc);
    TuckerTensor3D G = project_dispatch(Yc, slice_cb, p0, p1, p2);
    if (forcing_tk) {
      TuckerTensor3D F = (forcing_mode == 4)
          ? ObliqueTuckerProjector::project_tucker_orthogonal_factored(Yc, *forcing_tk, p0, p1, p2)
          : forcing_complement
          ? proj.project_tucker_complement(*forcing_tk, p0, p1, p2)
          : proj.project_tucker_tensor(*forcing_tk, p0, p1, p2);
      G = G.add(F).truncate(p0, p1, p2);
    }
    return G;
  }

  /* Stage 1 (half step).  on_stage, when set (a time-dependent lid,
   * DLRAMomentum::set_lid_function), places the boundary data at the stage
   * times t_n and t_n + dt/2, as in the fixed-rank steps.  The source b_i,
   * exact (projected at the stage value under DLRA_SOURCE_PROJ=orthogonal), joins
   * G_i and so gets the Lawson weights of its matched FOM (fft:lawson:inc
   * adds the datum to G at the stage times). */
  void adaptive_stage1(
      AdaptiveStage& st,
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt, double tol, int r_min, int r_max,
      const TuckerTensor3D* forcing_tk = nullptr) {
    if (on_stage) on_stage(0);
    st.has_src = stage_source_at(0, Y, st.B1);
    auto sc1 = [&](int mode, int idx, double* sl) { eval_G_slice(Y, mode, idx, sl); };
    TuckerTensor3D G1 = adaptive_proj_with_forcing(Y, sc1, r_max, forcing_tk);
    if (st.has_src) add_source(G1, st.B1);
    TuckerTensor3D expHalfY = apply_exp(Y, true);
    TuckerTensor3D expHalfG1 = apply_exp(G1, true); expHalfG1.scale(dt/2.0);
    st.Y_half = expHalfY.add(expHalfG1)
                  .truncate_adaptive_energy(tol, r_min, r_max);
  }

  /* Stage 2 (full step) */
  TuckerTensor3D adaptive_stage2(
      AdaptiveStage& st,
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt, double tol, int r_min, int r_max,
      const TuckerTensor3D* forcing_tk = nullptr) {
    if (on_stage) on_stage(1);
    const TuckerTensor3D& Y_half = st.Y_half;
    auto sc2 = [&](int mode, int idx, double* sl) { eval_G_slice(Y_half, mode, idx, sl); };
    TuckerTensor3D G2 = adaptive_proj_with_forcing(Y_half, sc2, r_max, forcing_tk);
    if (st.has_src) { TuckerTensor3D B2; stage_source_at(1, Y_half, B2); add_source(G2, B2); }
    TuckerTensor3D expFullY = apply_exp(Y, false);
    TuckerTensor3D expHalfG2 = apply_exp(G2, true); expHalfG2.scale(dt);
    return expFullY.add(expHalfG2).truncate_adaptive_energy(tol, r_min, r_max);
  }

  TuckerTensor3D step_perk2_deim_tucker_adaptive(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt, double tol, int r_min, int r_max,
      const TuckerTensor3D* forcing_tk = nullptr) {
    AdaptiveStage st;
    adaptive_stage1(st, Y, eval_G_slice, dt, tol, r_min, r_max, forcing_tk);
    return adaptive_stage2(st, Y, eval_G_slice, dt, tol, r_min, r_max, forcing_tk);
  }

  /*------------------------------------------------------------------------
   * PERK2 with correct φ-functions via Krylov subspace (paper's formula).
   *
   * From Carrel & Vandereycken (2024), eq. (35) with c₂ = 1/2:
   *
   *   Stage 1:
   *     G₁ = P_Y[G(Y)]
   *     Y_half = T_r(exp(h/2·L)·Y + h/2·φ₁(h/2·L)·G₁)
   *
   *   Stage 2:
   *     G₂ = P_{Y_half}[G(Y_half)]
   *     Y_new = T_r(exp(hL)·Y + h·φ₁(hL)·G₁ + h·φ₂(hL)·(G₂ − G₁))
   *
   * Key differences from step_perk2_deim_tucker:
   *   - Uses φ₁ instead of exp on the nonlinear term G
   *   - Stage 2 has TWO φ-terms (φ₁ on G₁, φ₂ on G₂−G₁)
   *   - φ-functions evaluated via Krylov projection (not dense matrices)
   *   - This gives genuine second-order convergence in dt
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_deim_tucker_krylov(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt,
      const TuckerTensor3D* forcing_tk = nullptr,
      int krylov_m = 5) {

    bool prof = g_timings().enabled;

    /* V-DEIM Algorithm 2 returns rank ≤ 2r per mode (Eq. 34, arXiv:2510.19518).
     * We keep that natural rank through every intermediate of the PERK-DEIM
     * formula — projection, φ-application on G_1, diff = G_2 − G_1, φ on diff —
     * and only HOSVD-truncate back to r when forming Y_half / Y_new (the T_r
     * in the textbook PERK formula).  Truncating any intermediate to r is the
     * 3r-aug carryover that silently discarded tangent direction at low rank. */
    const int proj_mult =
        (effective_projector_kind() == ProjectorKind::Augmented3r)
            ? dlra_aug_trunc_mult() : 2;
    const int proj_r0 = proj_mult * ranks[0];
    const int proj_r1 = proj_mult * ranks[1];
    const int proj_r2 = proj_mult * ranks[2];

    /* ─── Stage 1 ─── */
    auto slice_cb_1 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y, mode, idx, sl);
    };
    { ScopedTimer t(g_timings().deim_build, prof);
      update_projector(Y);
    }
    TuckerTensor3D G1;
    { ScopedTimer t(g_timings().deim_project, prof);
      G1 = proj.project_tucker_dispatch(
          Y, slice_cb_1, n[0], n[1], n[2],
          proj_r0, proj_r1, proj_r2,
          effective_projector_kind());
    }

    /* Add projected forcing (e.g., -∇p) if provided */
    if (forcing_tk) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = proj.project_tucker_tensor(
          *forcing_tk, proj_r0, proj_r1, proj_r2);
      G1 = G1.add(F_proj);
      G1 = G1.truncate(proj_r0, proj_r1, proj_r2);
    }

    /* Exact source: G1 + b1, so the Krylov space and phi(hL) carry b1; the
     * phi outputs and G2 - G1 keep one more rank per mode for it */
    TuckerTensor3D B1, B2;
    const bool has_src = stage_source_at(0, Y, B1);
    if (has_src) add_source(G1, B1);
    const int e_src = has_src ? 1 : 0;        /* one more rank per mode for b */

    /* Build Krylov basis from D2 and G1's Tucker factors */
    KrylovPhiApplicator krylov_G1;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      krylov_G1.build(D2s(), G1, krylov_m);
    }

    /* exp(h/2·L)·Y — rank-preserving via Kronecker product */
    TuckerTensor3D expHalfY;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      expHalfY = apply_exp(Y, true);
    }

    /* φ₁(h/2·ν·L)·G₁ via Krylov, then scale by h/2.  Output stays at G₁'s
     * rank (≤ 2r); HOSVD truncation back to r happens at Y_half formation. */
    TuckerTensor3D phi1HalfG1;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      phi1HalfG1 = krylov_G1.apply_phi(
          0.5 * dt * nu_store, G1, 1,
          proj_r0 + e_src, proj_r1 + e_src, proj_r2 + e_src);
    }
    phi1HalfG1.scale(0.5 * dt);

    /* Y_half = T_r(exp(h/2·L)·Y + h/2·φ₁(h/2·L)·G₁) — combined-state HOSVD */
    TuckerTensor3D Y_half;
    { ScopedTimer t(g_timings().tucker_arith, prof);
      Y_half = expHalfY.add(phi1HalfG1);
      Y_half = Y_half.truncate(ranks[0], ranks[1], ranks[2]);
    }

    /* ─── Stage 2 ─── */
    auto slice_cb_2 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y_half, mode, idx, sl);
    };
    { ScopedTimer t(g_timings().deim_build, prof);
      update_projector(Y_half);
    }
    TuckerTensor3D G2;
    { ScopedTimer t(g_timings().deim_project, prof);
      G2 = proj.project_tucker_dispatch(
          Y_half, slice_cb_2, n[0], n[1], n[2],
          proj_r0, proj_r1, proj_r2,
          effective_projector_kind());
    }

    if (forcing_tk) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = proj.project_tucker_tensor(
          *forcing_tk, proj_r0, proj_r1, proj_r2);
      G2 = G2.add(F_proj);
      G2 = G2.truncate(proj_r0, proj_r1, proj_r2);
    }

    if (has_src) { stage_source_at(1, Y_half, B2); add_source(G2, B2); }

    /* exp(hL)·Y — rank-preserving */
    TuckerTensor3D expFullY;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      expFullY = apply_exp(Y, false);
    }

    /* φ₁(h·ν·L)·G₁ via Krylov (reuse basis from stage 1) */
    TuckerTensor3D phi1FullG1;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      phi1FullG1 = krylov_G1.apply_phi(
          dt * nu_store, G1, 1,
          proj_r0 + e_src, proj_r1 + e_src, proj_r2 + e_src);
    }
    phi1FullG1.scale(dt);

    /* G₂ − G₁ has natural rank ≤ 4r; we truncate to 2r so the diff-Krylov
     * basis stays in the same scale as G_1 and G_2 individually. */
    TuckerTensor3D diff;
    { ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D G1_neg = G1.scaled(-1.0);
      diff = G2.add(G1_neg);
      diff = diff.truncate(proj_r0 + e_src, proj_r1 + e_src, proj_r2 + e_src);
    }

    /* φ₂(h·ν·L)·(G₂ − G₁) via Krylov (new basis from diff's factors).
     * Order-2 condition: b₂ = φ₂/(c₂) with c₂=1/2 → coefficient = 2h·φ₂ */
    KrylovPhiApplicator krylov_diff;
    TuckerTensor3D phi2FullDiff;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      krylov_diff.build(D2s(), diff, krylov_m);
      phi2FullDiff = krylov_diff.apply_phi(
          dt * nu_store, diff, 2,
          proj_r0 + e_src, proj_r1 + e_src, proj_r2 + e_src);
    }
    { double c2 = 0.5;
      phi2FullDiff.scale(dt / c2); /* = 2*dt for c₂=1/2 */
    }

    /* Y_new = T_r(exp(hL)·Y + h·φ₁(hL)·G₁ + (h/c₂)·φ₂(hL)·(G₂ − G₁)) */
    TuckerTensor3D result;
    { ScopedTimer t(g_timings().tucker_arith, prof);
      result = expFullY.add(phi1FullG1);
      result = result.add(phi2FullDiff);
      result = result.truncate(ranks[0], ranks[1], ranks[2]);
    }
    return result;
  }

  /*------------------------------------------------------------------------
   * PERK2 strict (c₂=½) DEIM-Tucker with combined Krylov + linear-integrand
   * combined-φ.  Same algorithmic story as step_perk2_strict_combined
   * but with (a) DEIM tangent projection of G via the V-DEIM Algorithm 2
   * pipeline, and (b) c₂=½ stiff-order coefficients
   *
   *   Stage 1 (half-step PERK1):
   *       Y_half = exp(½hL)·Y + ½h·φ₁(½hL)·G₁
   *
   *   Stage 2 (full step, linear-integrand form):
   *       Y_new  = exp(hL)·Y + h·φ₁(hL)·G₁ + (h/c₂)·φ₂(hL)·(G₂ − G₁)
   *              = exp(hL)·Y + h·(φ₁ − 2φ₂)(hL)·G₁ + 2h·φ₂(hL)·G₂
   *
   * vs step_perk2_deim_tucker_krylov:
   *   - 2 Krylov builds (same), but stage-2 builds from rank-3r ⟨Y,G₁,G₂⟩
   *     instead of from rank-≤2r ⟨G₂−G₁⟩.
   *   - 4 apply_phi pipelines + 2 .add() + 1 final HOSVD truncate
   *     → 2 apply_phi_sum calls (one per stage).
   *   - No diff materialization.
   *----------------------------------------------------------------------*/
  /* Stage state of the strict combined step: the step split in two so that a
   * caller can run the stages of several components synchronously (all
   * stage-1 evaluations from the old vector state, then all stage-2
   * evaluations from the vector midpoint state; DLRA_SYNC_STAGES=1, review
   * item M1, 2026-10-04).  step_perk2_deim_tucker_strict_combined is
   * stage 1 followed by stage 2, bit for bit the step it always was. */
  struct StrictStage {
    TuckerTensor3D G1, Y_half, B1;
    bool has_src = false;      /* B1 is a separate term of the phi-sum (exact source) */
    bool src_projected = false; /* the source joins G_i projected (project_source) */
    int proj_r[3] = {0, 0, 0};
    int proj_mult = 2;
  };

  void strict_combined_stage1(
      StrictStage& st,
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt,
      const TuckerTensor3D* forcing_tk = nullptr,
      int krylov_m = 5) {

    bool prof = g_timings().enabled;
    const double c2 = 0.5;

    /* rank-adaptive variant: the working rank is the current rank of Y */
    if (adapt_tol > 0.0) {
      if (!phi_quadrature) {
        std::fprintf(stderr, "rank-adaptive step needs the quadrature phi-sum "
                             "(DLRA_PHI_MODE=quadrature)\n");
        std::abort();
      }
      for (int k = 0; k < 3; k++) ranks[k] = Y.r[k];
    }

    /* V-DEIM rank ≤ 2r per mode (Eq. 34, arXiv:2510.19518); the combined-φ
     * apply_phi_sum below performs the only HOSVD truncation back to r,
     * matching the textbook PERK formula's outer T_r. */
    const int proj_mult =
        (effective_projector_kind() == ProjectorKind::Augmented3r)
            ? dlra_aug_trunc_mult() : 2;
    const int proj_r0 = proj_mult * ranks[0];
    const int proj_r1 = proj_mult * ranks[1];
    const int proj_r2 = proj_mult * ranks[2];
    st.proj_r[0] = proj_r0; st.proj_r[1] = proj_r1; st.proj_r[2] = proj_r2;
    st.proj_mult = proj_mult;

    /* ─── Stage 1: project G(Y) via DEIM, half-step PERK1 ─── */
    if (on_stage) on_stage(0);
    TuckerTensor3D& B1 = st.B1;               /* source at t_n */
    bool has_src;
    { NProf np("pred  exact sources (datum + forcing)");
      has_src = stage_source(0, B1);
      if (forcing_tk && forcing_mode == 5) {  /* forcing joins the source */
        B1 = has_src ? B1.add(*forcing_tk) : *forcing_tk;
        has_src = true;
      }
    }
    /* Projected source (DLRA_SOURCE_PROJ=orthogonal): P_O(Y)[b_1] joins the
     * projected convection G_1, so the phi-sum has no separate source term. */
    const bool src_projected = has_src && project_source;
    if (src_projected) has_src = false;
    st.has_src = has_src;
    st.src_projected = src_projected;
    const bool f_tangent = forcing_tk && forcing_mode == 2;
    auto slice_cb_1 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y, mode, idx, sl);
      if (f_tangent) add_forcing_slice(*forcing_tk, mode, idx, sl);
    };
    { ScopedTimer t(g_timings().deim_build, prof);
      NProf np("pred  QDEIM selection (pivoted QR of U_k^T)");
      update_projector(Y);
    }
    TuckerTensor3D& G1 = st.G1;
    bool src_merged = false;
    { ScopedTimer t(g_timings().deim_project, prof);
      merge_source_begin(src_projected, B1);
      if (dense_df_eval)
        G1 = project_nonlinearity(Y, slice_cb_1, proj_r0, proj_r1, proj_r2,
                                  f_tangent ? forcing_tk : nullptr);
      else if (use_fiber_sampling(f_tangent))
        G1 = project_from_fibers(Y, prof, proj_r0, proj_r1, proj_r2);
      else
      G1 = proj.project_tucker_dispatch(
          Y, slice_cb_1, n[0], n[1], n[2],
          proj_r0, proj_r1, proj_r2,
          effective_projector_kind());
      src_merged = merge_source_end();
    }

    if (proj_diag) diag_record(0, Y);
    /* the normal-component diagnostic reads the projected convection alone */
    if (normal_diag_every > 0)
      normal_record(0, Y, src_merged ? G1.add(project_source_at(Y, B1).scaled(-1.0)) : G1,
                    proj_r0, proj_r1, proj_r2);
    if (src_projected && !src_merged) add_projected_source(G1, Y, B1, proj_r0, proj_r1, proj_r2);

    if (forcing_tk && !f_tangent && forcing_mode != 5) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = project_forcing(Y, *forcing_tk, proj_r0, proj_r1, proj_r2);
      G1 = G1.add(F_proj);
      G1 = G1.truncate(proj_r0, proj_r1, proj_r2);
    }

    /* Combined Krylov from [Y.U[k] | G1.U[k] (| B1.U[k])], orthogonalized */
    KrylovPhiApplicator krylov_s1;
    if (!phi_quadrature) { ScopedTimer t(g_timings().krylov_build, prof);
      DenseMat U_blocks[3];
      TuckerTensor3D tensors_s1[3] = {Y, G1, B1};
      build_combined_blocks(tensors_s1, has_src ? 3 : 2, U_blocks);
      krylov_s1.build_extended_blocks(D2s(), U_blocks, krylov_m);
    }

    /* Y_half = 1·exp(½h·νL)·Y + ½h·φ₁(½h·νL)·(G₁ + b₁) */
    TuckerTensor3D& Y_half = st.Y_half;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      TuckerTensor3D phi_tensors[3] = {Y, G1, TuckerTensor3D{}};
      int phi_orders[3] = {0, 1, 1};
      double coefficients[3] = {1.0, c2 * dt, c2 * dt};
      int n_terms = 2;
      if (has_src) { phi_tensors[2] = B1; n_terms = 3; }
      Y_half = phi_quadrature
          ? apply_phi_sum_quadrature(c2 * dt * nu_store, phi_tensors, phi_orders,
                                     coefficients, n_terms, ranks[0], ranks[1], ranks[2])
          : krylov_s1.apply_phi_sum(c2 * dt * nu_store, phi_tensors, phi_orders,
                                    coefficients, n_terms, ranks[0], ranks[1], ranks[2]);
    }

  }

  TuckerTensor3D strict_combined_stage2(
      StrictStage& st,
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt,
      const TuckerTensor3D* forcing_tk = nullptr,
      int krylov_m = 5) {

    bool prof = g_timings().enabled;
    const double c2 = 0.5;
    const TuckerTensor3D& G1 = st.G1;
    const TuckerTensor3D& Y_half = st.Y_half;
    /* rank-adaptive variant: project at the rank of Y_half, round from the
     * larger of the two stage ranks */
    const bool adaptive = adapt_tol > 0.0;
    const int proj_r0 = adaptive ? st.proj_mult * Y_half.r[0] : st.proj_r[0];
    const int proj_r1 = adaptive ? st.proj_mult * Y_half.r[1] : st.proj_r[1];
    const int proj_r2 = adaptive ? st.proj_mult * Y_half.r[2] : st.proj_r[2];
    if (adaptive)
      for (int k = 0; k < 3; k++) ranks[k] = std::max(Y.r[k], Y_half.r[k]);
    const TuckerTensor3D& B1 = st.B1;
    const bool has_src = st.has_src;
    const bool src_projected = st.src_projected;
    const bool f_tangent = forcing_tk && forcing_mode == 2;
    TuckerTensor3D B2;                        /* source at t_n + c2 h */

    /* ─── Stage 2: project G(Y_half) via DEIM, linear-integrand combined-φ ─── */
    if (on_stage) on_stage(1);
    if (has_src || src_projected) {
      NProf np("pred  exact sources (datum + forcing)");
      const bool raw = stage_source(1, B2);
      if (forcing_tk && forcing_mode == 5)    /* forcing joins the source */
        B2 = raw ? B2.add(*forcing_tk) : *forcing_tk;
    }
    /* a constant datum (b2 == b1) has no φ₂ term */
    const bool src_varies = has_src && !same_tensor(B1, B2);
    auto slice_cb_2 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y_half, mode, idx, sl);
      if (f_tangent) add_forcing_slice(*forcing_tk, mode, idx, sl);
    };
    if (!freeze_stage2_projector) {
      ScopedTimer t(g_timings().deim_build, prof);
      NProf np("pred  QDEIM selection (pivoted QR of U_k^T)");
      update_projector(Y_half);
    }
    TuckerTensor3D G2;
    bool src_merged = false;
    { ScopedTimer t(g_timings().deim_project, prof);
      /* a frozen stage-2 projector holds the factors of Y, not Y_half */
      merge_source_begin(src_projected && !freeze_stage2_projector, B2);
      if (dense_df_eval)
        G2 = project_nonlinearity(Y_half, slice_cb_2, proj_r0, proj_r1, proj_r2,
                                  f_tangent ? forcing_tk : nullptr);
      else if (use_fiber_sampling(f_tangent))
        G2 = project_from_fibers(Y_half, prof, proj_r0, proj_r1, proj_r2);
      else
      G2 = proj.project_tucker_dispatch(
          Y_half, slice_cb_2, n[0], n[1], n[2],
          proj_r0, proj_r1, proj_r2,
          effective_projector_kind());
      src_merged = merge_source_end();
    }

    if (proj_diag) diag_record(1, Y_half);
    if (normal_diag_every > 0)
      normal_record(1, Y_half,
                    src_merged ? G2.add(project_source_at(Y_half, B2).scaled(-1.0)) : G2,
                    proj_r0, proj_r1, proj_r2);
    if (src_projected && !src_merged)
      add_projected_source(G2, Y_half, B2, proj_r0, proj_r1, proj_r2);

    if (forcing_tk && !f_tangent && forcing_mode != 5) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = project_forcing(Y_half, *forcing_tk, proj_r0, proj_r1, proj_r2);
      G2 = G2.add(F_proj);
      G2 = G2.truncate(proj_r0, proj_r1, proj_r2);
    }

    /* Combined Krylov from [Y.U[k] | G1.U[k] | G2.U[k] (| B1 | B2)], orthogonalized */
    KrylovPhiApplicator krylov_s2;
    if (!phi_quadrature) { ScopedTimer t(g_timings().krylov_build, prof);
      DenseMat U_blocks[3];
      TuckerTensor3D tensors_s2[5] = {Y, G1, G2, B1, B2};
      build_combined_blocks(tensors_s2, src_varies ? 5 : has_src ? 4 : 3, U_blocks);
      krylov_s2.build_extended_blocks(D2s(), U_blocks, krylov_m);
    }

    /* Y_new = 1·exp(h·νL)·Y
     *       + dt·φ₁(h·νL)·(G₁ + b₁)
     *       − (dt/c₂)·φ₂(h·νL)·(G₁ + b₁)     (= −2·dt·φ₂ for c₂=½)
     *       + (dt/c₂)·φ₂(h·νL)·(G₂ + b₂)     (=  2·dt·φ₂ for c₂=½);
     * the φ₂ terms of a constant datum cancel and are left out. */
    TuckerTensor3D result;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      TuckerTensor3D phi_tensors[7] = {Y, G1, G1, G2, TuckerTensor3D{},
                                       TuckerTensor3D{}, TuckerTensor3D{}};
      int phi_orders[7] = {0, 1, 2, 2, 1, 2, 2};
      double coefficients[7] = {1.0, dt, -dt / c2, dt / c2, dt, -dt / c2, dt / c2};
      int n_terms = 4;
      if (has_src) { phi_tensors[4] = B1; n_terms = 5; }
      if (src_varies) { phi_tensors[5] = B1; phi_tensors[6] = B2; n_terms = 7; }
      result = phi_quadrature
          ? apply_phi_sum_quadrature(dt * nu_store, phi_tensors, phi_orders,
                                     coefficients, n_terms, ranks[0], ranks[1], ranks[2])
          : krylov_s2.apply_phi_sum(dt * nu_store, phi_tensors, phi_orders,
                                    coefficients, n_terms, ranks[0], ranks[1], ranks[2]);
    }
    return result;
  }

  TuckerTensor3D step_perk2_deim_tucker_strict_combined(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt,
      const TuckerTensor3D* forcing_tk = nullptr,
      int krylov_m = 5) {

    StrictStage st;
    strict_combined_stage1(st, Y, eval_G_slice, dt, forcing_tk, krylov_m);
    return strict_combined_stage2(st, Y, eval_G_slice, dt, forcing_tk, krylov_m);
  }

  /*------------------------------------------------------------------------
   * PERK2 exponential-midpoint (φ₁-only) DEIM-Tucker with combined Krylov.
   *
   * Stage 1 is identical to step_perk2_deim_tucker_strict_combined
   * (half-step PERK1, c₂=½).  Stage 2 drops the φ₂ correction entirely:
   *
   *   Stage 2:  Y_new = exp(hL)·Y + h·φ₁(hL)·G₂
   *
   * i.e. the classical exponential-midpoint rule.  Not covered by the
   * strict stiff-order-2 proof; however, the 2026-07-13 audit measured
   * it at order 2 for working rank r=8 where the strict two-φ form
   * degrades to order 1 (finite-rank O(dt·ε_G) term carried by the
   * φ₂(G₂−G₁) increment across the two stage projectors).  Provided for
   * the strict-vs-midpoint scheme decision on the production V-DEIM path.
   *
   * Cost vs step_perk2_deim_tucker_strict_combined:
   *   - stage-2 Krylov block seeded from rank-2r ⟨Y, G₂⟩ instead of
   *     rank-3r ⟨Y, G₁, G₂⟩ (narrower basis, smaller mode dims);
   *   - 2-term apply_phi_sum instead of 4-term;
   *   - no φ₂ evaluation anywhere.
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_deim_tucker_midpoint_combined(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt,
      const TuckerTensor3D* forcing_tk = nullptr,
      int krylov_m = 5) {

    bool prof = g_timings().enabled;
    const double c2 = 0.5;

    const int proj_mult =
        (effective_projector_kind() == ProjectorKind::Augmented3r)
            ? dlra_aug_trunc_mult() : 2;
    const int proj_r0 = proj_mult * ranks[0];
    const int proj_r1 = proj_mult * ranks[1];
    const int proj_r2 = proj_mult * ranks[2];

    /* ─── Stage 1: project G(Y) via DEIM, half-step PERK1 ─── */
    if (on_stage) on_stage(0);
    TuckerTensor3D B1, B2;                    /* source at t_n, t_n + c2 h */
    const bool has_src = stage_source_at(0, Y, B1);
    auto slice_cb_1 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y, mode, idx, sl);
    };
    { ScopedTimer t(g_timings().deim_build, prof);
      update_projector(Y);
    }
    TuckerTensor3D G1;
    { ScopedTimer t(g_timings().deim_project, prof);
      if (dense_df_eval)
        G1 = project_nonlinearity(Y, slice_cb_1, proj_r0, proj_r1, proj_r2);
      else
      G1 = proj.project_tucker_dispatch(
          Y, slice_cb_1, n[0], n[1], n[2],
          proj_r0, proj_r1, proj_r2,
          effective_projector_kind());
    }

    if (forcing_tk) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = proj.project_tucker_tensor(
          *forcing_tk, proj_r0, proj_r1, proj_r2);
      G1 = G1.add(F_proj);
      G1 = G1.truncate(proj_r0, proj_r1, proj_r2);
    }

    /* Combined Krylov from [Y.U[k] | G1.U[k]], orthogonalized */
    KrylovPhiApplicator krylov_s1;
    { ScopedTimer t(g_timings().krylov_build, prof);
      DenseMat U_blocks[3];
      /* a source joins the block, so the space also carries φ(hL)b */
      TuckerTensor3D tensors_s1[3] = {Y, G1, B1};
      int n_blocks = has_src ? 3 : 2;
      build_combined_blocks(tensors_s1, n_blocks, U_blocks);
      krylov_s1.build_extended_blocks(D2s(), U_blocks, krylov_m);
    }

    /* Y_half = 1·exp(½h·νL)·Y + ½h·φ₁(½h·νL)·(G₁ + b₁) */
    TuckerTensor3D Y_half;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      TuckerTensor3D phi_tensors[3] = {Y, G1, TuckerTensor3D{}};
      int phi_orders[3] = {0, 1, 1};
      double coefficients[3] = {1.0, c2 * dt, c2 * dt};
      int n_terms = 2;
      if (has_src) { phi_tensors[2] = B1; n_terms = 3; }
      Y_half = krylov_s1.apply_phi_sum(
          c2 * dt * nu_store, phi_tensors, phi_orders, coefficients, n_terms,
          ranks[0], ranks[1], ranks[2]);
    }

    /* ─── Stage 2: project G(Y_half) via DEIM, φ₁-only full step ─── */
    if (on_stage) on_stage(1);
    if (has_src) stage_source_at(1, Y_half, B2);
    auto slice_cb_2 = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y_half, mode, idx, sl);
    };
    if (!freeze_stage2_projector) {
      ScopedTimer t(g_timings().deim_build, prof);
      update_projector(Y_half);
    }
    TuckerTensor3D G2;
    { ScopedTimer t(g_timings().deim_project, prof);
      if (dense_df_eval)
        G2 = project_nonlinearity(Y_half, slice_cb_2, proj_r0, proj_r1, proj_r2);
      else
      G2 = proj.project_tucker_dispatch(
          Y_half, slice_cb_2, n[0], n[1], n[2],
          proj_r0, proj_r1, proj_r2,
          effective_projector_kind());
    }

    if (forcing_tk) {
      ScopedTimer t(g_timings().tucker_arith, prof);
      TuckerTensor3D F_proj = proj.project_tucker_tensor(
          *forcing_tk, proj_r0, proj_r1, proj_r2);
      G2 = G2.add(F_proj);
      G2 = G2.truncate(proj_r0, proj_r1, proj_r2);
    }

    /* Combined Krylov from [Y.U[k] | G2.U[k]], orthogonalized —
       narrower than the strict form's ⟨Y, G₁, G₂⟩ */
    KrylovPhiApplicator krylov_s2;
    { ScopedTimer t(g_timings().krylov_build, prof);
      DenseMat U_blocks[3];
      TuckerTensor3D tensors_s2[3] = {Y, G2, B2};
      int n_blocks = has_src ? 3 : 2;
      build_combined_blocks(tensors_s2, n_blocks, U_blocks);
      krylov_s2.build_extended_blocks(D2s(), U_blocks, krylov_m);
    }

    /* Y_new = 1·exp(h·νL)·Y + dt·φ₁(h·νL)·(G₂ + b₂) */
    TuckerTensor3D result;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      TuckerTensor3D phi_tensors[3] = {Y, G2, TuckerTensor3D{}};
      int phi_orders[3] = {0, 1, 1};
      double coefficients[3] = {1.0, dt, dt};
      int n_terms = 2;
      if (has_src) { phi_tensors[2] = B2; n_terms = 3; }
      result = krylov_s2.apply_phi_sum(
          dt * nu_store, phi_tensors, phi_orders, coefficients, n_terms,
          ranks[0], ranks[1], ranks[2]);
    }
    return result;
  }

  /*------------------------------------------------------------------------
   * PERK1 (exponential Euler, φ₁) through the same projector dispatch and
   * φ-sum as step_perk2_deim_tucker_strict_combined:
   *
   *   Y_new = exp(h·νL)·Y + h·φ₁(h·νL)·P_Y[G(Y)]
   *
   * i.e. that stepper's first stage taken over the full step.  The
   * order-one arm of the perk_perf convergence study; with projector_kind
   * = OrthogonalDense it is PERK1 with the Dirac-Frenkel projector.
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk1_deim_tucker_combined(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&,
                         int mode, int idx, double* slice)> eval_G_slice,
      double dt,
      int krylov_m = 5) {

    bool prof = g_timings().enabled;

    const int proj_mult =
        (effective_projector_kind() == ProjectorKind::Augmented3r)
            ? dlra_aug_trunc_mult() : 2;
    const int proj_r0 = proj_mult * ranks[0];
    const int proj_r1 = proj_mult * ranks[1];
    const int proj_r2 = proj_mult * ranks[2];

    if (on_stage) on_stage(0);
    TuckerTensor3D B1;                        /* source at t_n */
    const bool has_src = stage_source_at(0, Y, B1);
    auto slice_cb = [&](int mode, int idx, double* sl) {
      ScopedTimer ts(g_timings().conv_slices, prof);
      eval_G_slice(Y, mode, idx, sl);
    };
    { ScopedTimer t(g_timings().deim_build, prof);
      update_projector(Y);
    }
    TuckerTensor3D G1;
    { ScopedTimer t(g_timings().deim_project, prof);
      G1 = proj.project_tucker_dispatch(
          Y, slice_cb, n[0], n[1], n[2],
          proj_r0, proj_r1, proj_r2,
          effective_projector_kind());
    }

    KrylovPhiApplicator krylov_s1;
    if (!phi_quadrature) { ScopedTimer t(g_timings().krylov_build, prof);
      DenseMat U_blocks[3];
      TuckerTensor3D tensors_s1[3] = {Y, G1, B1};
      build_combined_blocks(tensors_s1, has_src ? 3 : 2, U_blocks);
      krylov_s1.build_extended_blocks(D2s(), U_blocks, krylov_m);
    }

    TuckerTensor3D result;
    { ScopedTimer t(g_timings().diffusion_exp, prof);
      /* Y_new = exp(hL)·Y + h·φ₁(hL)·(G₁ + b₁) */
      TuckerTensor3D phi_tensors[3] = {Y, G1, B1};
      int phi_orders[3] = {0, 1, 1};
      double coefficients[3] = {1.0, dt, dt};
      const int n_terms = has_src ? 3 : 2;
      result = phi_quadrature
          ? apply_phi_sum_quadrature(dt * nu_store, phi_tensors, phi_orders,
                                     coefficients, n_terms, ranks[0], ranks[1], ranks[2])
          : krylov_s1.apply_phi_sum(dt * nu_store, phi_tensors, phi_orders,
                                    coefficients, n_terms, ranks[0], ranks[1], ranks[2]);
    }
    return result;
  }

  /*========================================================================
   * PERK methods with ORTHOGONAL tangent space projection (no DEIM).
   *
   * These evaluate G(Y) on the full grid and project using the 7-term
   * orthogonal inclusion-exclusion formula. Cost: O(n³) per evaluation.
   *========================================================================*/

  /*------------------------------------------------------------------------
   * Orthogonal projection + HOSVD truncation (full-grid evaluation).
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_and_truncate_ortho(const double* rhs_full,
                                              const TuckerTensor3D& Y) {
    OrthogonalTuckerProjector ortho;
    ortho.build(Y.U);
    int total = n[0] * n[1] * n[2];
    std::vector<double> projected(total);
    ortho.project(rhs_full, projected.data());
    return TuckerTensor3D::hosvd(projected.data(),
                                  n[0], n[1], n[2],
                                  ranks[0], ranks[1], ranks[2]);
  }

  /*------------------------------------------------------------------------
   * PERK1 with orthogonal projection (exponential Euler):
   *   Y₁ = T_r(exp(hL)·Y + h·exp(hL)·P_Y[G(Y)])
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk1_ortho(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt) {
    int total = n[0] * n[1] * n[2];
    std::vector<double> G_full(total);
    eval_G(Y, G_full.data());

    TuckerTensor3D G_tk = project_and_truncate_ortho(G_full.data(), Y);
    TuckerTensor3D B1;                        /* source, joins G */
    if (stage_source_at(0, Y, B1)) add_source(G_tk, B1);
    TuckerTensor3D expY = apply_exp(Y, false);
    TuckerTensor3D expG = apply_exp(G_tk, false);
    expG.scale(dt);
    TuckerTensor3D result = expY.add(expG);
    return result.truncate(ranks[0], ranks[1], ranks[2]);
  }

  /*------------------------------------------------------------------------
   * PERK2 with orthogonal projection (exponential midpoint):
   *   Stage 1: G₁ = P_Y[G(Y)],
   *            Y_half = T_r(exp(h/2·L)·Y + h/2·exp(h/2·L)·G₁)
   *   Stage 2: G₂ = P_{Y_half}[G(Y_half)],
   *            Y_new = T_r(exp(hL)·Y + h·exp(h/2·L)·G₂)
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_ortho(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt) {
    int total = n[0] * n[1] * n[2];
    std::vector<double> G_full(total);

    /* Stage 1 */
    eval_G(Y, G_full.data());
    TuckerTensor3D G1 = project_and_truncate_ortho(G_full.data(), Y);
    TuckerTensor3D B1, B2;                    /* source, joins G_i */
    const bool has_src = stage_source_at(0, Y, B1);
    if (has_src) add_source(G1, B1);

    TuckerTensor3D expHalfY = apply_exp(Y, true);
    TuckerTensor3D expHalfG1 = apply_exp(G1, true);
    expHalfG1.scale(dt / 2.0);
    TuckerTensor3D Y_half = expHalfY.add(expHalfG1);
    Y_half = Y_half.truncate(ranks[0], ranks[1], ranks[2]);

    /* Stage 2 */
    eval_G(Y_half, G_full.data());
    TuckerTensor3D G2 = project_and_truncate_ortho(G_full.data(), Y_half);
    if (has_src) { stage_source_at(1, Y_half, B2); add_source(G2, B2); }

    TuckerTensor3D expFullY = apply_exp(Y, false);
    TuckerTensor3D expHalfG2 = apply_exp(G2, true);
    expHalfG2.scale(dt);
    TuckerTensor3D result = expFullY.add(expHalfG2);
    return result.truncate(ranks[0], ranks[1], ranks[2]);
  }

  /*------------------------------------------------------------------------
   * 2026-06 mechanism study: PERK2 (exp form) with a DENSE orthogonal
   * projection + pressure forcing, for the gold-standard cavity trajectories.
   * use_W=false -> Dirac-Frenkel orthogonal projection onto T_Y M_r
   *               (project_tucker_orthogonal_dense; zero tangential
   *                contamination AND no normal recovery — "discard rho").
   * use_W=true  -> orthogonal projection onto the superspace W=V1+V2+V3
   *               (OrthogonalTuckerProjector; zero contamination, recovers
   *                rho as normal motion — "IE but orthogonal").
   * The steady state is integrator-independent, so the exp form suffices for
   * the clean-metric comparison; proj_mult sets the intermediate rank (2r).
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_ortho_forced(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt, const TuckerTensor3D* forcing_tk, bool use_W,
      int proj_mult = 2) {
    int total = n[0] * n[1] * n[2];
    int pr0 = proj_mult * ranks[0], pr1 = proj_mult * ranks[1], pr2 = proj_mult * ranks[2];
    std::vector<double> G_full(total), F_full(total);
    if (forcing_tk) forcing_tk->to_full(F_full.data());

    auto ortho_proj = [&](const double* Gf, const TuckerTensor3D& Yc) -> TuckerTensor3D {
      if (use_W) {
        OrthogonalTuckerProjector o; o.build(Yc.U);
        std::vector<double> pj(total); o.project(Gf, pj.data());
        return TuckerTensor3D::hosvd(pj.data(), n[0], n[1], n[2], pr0, pr1, pr2);
      } else {
        return ObliqueTuckerProjector::project_tucker_orthogonal_dense(
            Yc, Gf, n[0], n[1], n[2], pr0, pr1, pr2);
      }
    };
    auto add_forcing = [&](TuckerTensor3D& Gp, const TuckerTensor3D& Yc) {
      if (!forcing_tk) return;
      TuckerTensor3D Fp = ortho_proj(F_full.data(), Yc);
      Gp = Gp.add(Fp).truncate(pr0, pr1, pr2);
    };

    bool prof = g_timings().enabled;

    /* Stage 1 (half step) — dense orthogonal CONVECTION projection (O(n^3)).
       The forcing (pressure-gradient) projection is timed separately under
       tucker_arith so ortho_conv is symmetric with V-DEIM's deim_project
       (convection only), per the 2026-06 fairness audit. */
    TuckerTensor3D G1;
    { ScopedTimer tc(g_timings().ortho_conv, prof);
      eval_G(Y, G_full.data());
      G1 = ortho_proj(G_full.data(), Y);
    }
    { ScopedTimer tf(g_timings().tucker_arith, prof);
      add_forcing(G1, Y);
    }
    TuckerTensor3D B1, B2;                    /* source, joins G_i */
    const bool has_src = stage_source_at(0, Y, B1);
    if (has_src) add_source(G1, B1);
    TuckerTensor3D expHalfY, expHalfG1;
    { ScopedTimer td(g_timings().diffusion_exp, prof);
      expHalfY = apply_exp(Y, true);
      expHalfG1 = apply_exp(G1, true);
    }
    expHalfG1.scale(dt / 2.0);
    TuckerTensor3D Y_half = expHalfY.add(expHalfG1).truncate(ranks[0], ranks[1], ranks[2]);

    /* Stage 2 (full step) */
    TuckerTensor3D G2;
    { ScopedTimer tc(g_timings().ortho_conv, prof);
      eval_G(Y_half, G_full.data());
      G2 = ortho_proj(G_full.data(), Y_half);
    }
    { ScopedTimer tf(g_timings().tucker_arith, prof);
      add_forcing(G2, Y_half);
    }
    if (has_src) { stage_source_at(1, Y_half, B2); add_source(G2, B2); }
    TuckerTensor3D expFullY, expHalfG2;
    { ScopedTimer td(g_timings().diffusion_exp, prof);
      expFullY = apply_exp(Y, false);
      expHalfG2 = apply_exp(G2, true);
    }
    expHalfG2.scale(dt);
    return expFullY.add(expHalfG2).truncate(ranks[0], ranks[1], ranks[2]);
  }

  /*========================================================================
   * PERK methods with φ-functions + orthogonal projection.
   *
   * φ₁ and φ₂ evaluated via extended Krylov subspace projection onto the
   * Kronecker-sum operator L = ν(D₂ₓ ⊕ D₂ᵧ ⊕ D₂ᵤ).
   *
   * Three variants:
   *   PERK1:           Y₁ = T_r(exp(hL)·Y + h·φ₁(hL)·G₁)
   *   PERK2 non-strict: midpoint, only φ₁ — not robust order 2
   *   PERK2 strict:     uses φ₁ + φ₂, c₂=1 — proven robust order 2
   *
   * Reference: Carrel, Kressner, Lam, Vandereycken (2025), Section 4.
   *========================================================================*/

  /*------------------------------------------------------------------------
   * PERK1 with φ₁ + orthogonal projection:
   *   Y₁ = T_r(exp(hL)·Y + h·φ₁(hL)·P_Y[G(Y)])
   * 1 nonlinear eval, 1 Krylov build, 1 φ₁ eval.
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk1_krylov(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt, int krylov_m = 1) {
    int total = n[0] * n[1] * n[2];
    std::vector<double> G_full(total);
    eval_G(Y, G_full.data());

    TuckerTensor3D G1 = project_and_truncate_ortho(G_full.data(), Y);
    TuckerTensor3D B1;                        /* source, joins G1 */
    if (stage_source_at(0, Y, B1)) add_source(G1, B1);

    /* exp(hL)·Y — rank-preserving via Kronecker product */
    TuckerTensor3D expY = apply_exp(Y, false);

    /* φ₁(h·ν·L)·G₁ via extended Krylov.
     * Keep full Krylov rank — φ of a Kronecker sum is NOT rank-preserving.
     * The final truncation below handles rank reduction. */
    KrylovPhiApplicator krylov;
    krylov.build_extended(D2s(), G1, krylov_m);
    int kd0 = krylov.modes[0].dim, kd1 = krylov.modes[1].dim, kd2 = krylov.modes[2].dim;
    TuckerTensor3D phi1G1 = krylov.apply_phi(
        dt * nu_store, G1, 1, kd0, kd1, kd2);
    phi1G1.scale(dt);

    TuckerTensor3D result = expY.add(phi1G1);
    return result.truncate(ranks[0], ranks[1], ranks[2]);
  }

  /*------------------------------------------------------------------------
   * PERK2 non-strict with φ₁ + orthogonal projection (c₂=1/2):
   *
   *   Stage 1: G₁ = P_Y[G(Y)]
   *            Y_half = T_r(exp(h/2·L)·Y + h/2·φ₁(h/2·L)·G₁)
   *
   *   Stage 2: G₂ = P_{Y_half}[G(Y_half)]
   *            Y_new = T_r(exp(hL)·Y + h·φ₁(hL)·G₂)
   *
   * Not proven to be robust order 2 (Luan & Ostermann, 2014).
   * 2 nonlinear evals, 2 Krylov builds, 2 φ₁ evals.
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_nonstrict(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt, int krylov_m = 1) {
    int total = n[0] * n[1] * n[2];
    std::vector<double> G_full(total);

    /* ─── Stage 1: PERK1 at half step ─── */
    eval_G(Y, G_full.data());
    TuckerTensor3D G1 = project_and_truncate_ortho(G_full.data(), Y);
    TuckerTensor3D B1, B2;                    /* source, joins G_i */
    const bool has_src = stage_source_at(0, Y, B1);
    if (has_src) add_source(G1, B1);

    KrylovPhiApplicator krylov_G1;
    krylov_G1.build_extended(D2s(), G1, krylov_m);
    int kd0 = krylov_G1.modes[0].dim, kd1 = krylov_G1.modes[1].dim, kd2 = krylov_G1.modes[2].dim;

    TuckerTensor3D expHalfY = apply_exp(Y, true);
    TuckerTensor3D phi1HalfG1 = krylov_G1.apply_phi(
        0.5 * dt * nu_store, G1, 1, kd0, kd1, kd2);
    phi1HalfG1.scale(0.5 * dt);

    TuckerTensor3D Y_half = expHalfY.add(phi1HalfG1);
    Y_half = Y_half.truncate(ranks[0], ranks[1], ranks[2]);

    /* ─── Stage 2: full step using midpoint evaluation ─── */
    eval_G(Y_half, G_full.data());
    TuckerTensor3D G2 = project_and_truncate_ortho(G_full.data(), Y_half);
    if (has_src) { stage_source_at(1, Y_half, B2); add_source(G2, B2); }

    KrylovPhiApplicator krylov_G2;
    krylov_G2.build_extended(D2s(), G2, krylov_m);
    int kd0b = krylov_G2.modes[0].dim, kd1b = krylov_G2.modes[1].dim, kd2b = krylov_G2.modes[2].dim;

    TuckerTensor3D expFullY = apply_exp(Y, false);
    TuckerTensor3D phi1FullG2 = krylov_G2.apply_phi(
        dt * nu_store, G2, 1, kd0b, kd1b, kd2b);
    phi1FullG2.scale(dt);

    TuckerTensor3D result = expFullY.add(phi1FullG2);
    return result.truncate(ranks[0], ranks[1], ranks[2]);
  }

  /*------------------------------------------------------------------------
   * PERK2 strict with φ₁/φ₂ + orthogonal projection (c₂=1 by default):
   *
   *   Stage 1: G₁ = P_Y[G(Y)]
   *            K₁ = T_r(exp(c₂hL)·Y + c₂h·φ₁(c₂hL)·G₁)  [c₂=1: PERK1 result]
   *
   *   Stage 2: G₂ = P_{K₁}[G(K₁)]
   *            Y_new = T_r(exp(hL)·Y + h·φ₁(hL)·G₁ + (h/c₂)·φ₂(hL)·(G₂−G₁))
   *
   * Order-2 conditions: b₁ = φ₁−φ₂/c₂, b₂ = φ₂/c₂.  c₂=½ is eq:perk2, the
   * form of the production V-DEIM stepper (step_perk2_deim_tucker_strict_
   * combined); only c₂ ∈ {1, ½} (apply_exp has full and half steps).
   * P_Y here is project_and_truncate_ortho: the orthogonal projection onto
   * W = V₁+V₂+V₃ (7-term inclusion-exclusion), then an HOSVD to rank r.
   * 2 nonlinear evals, 2 Krylov builds, 2 φ₁ evals (reuse), 1 φ₂ eval.
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_strict(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt, int krylov_m = 1, double c2 = 1.0) {
    if (c2 != 1.0 && c2 != 0.5) {
      fprintf(stderr, "step_perk2_strict: c2=%g unsupported (1 or 0.5)\n", c2);
      std::abort();
    }
    int total = n[0] * n[1] * n[2];
    std::vector<double> G_full(total);

    /* ─── Stage 1: PERK1 over c₂h (c₂=1: the PERK1 step itself) ─── */
    eval_G(Y, G_full.data());
    TuckerTensor3D G1 = project_and_truncate_ortho(G_full.data(), Y);
    TuckerTensor3D B1, B2;                    /* source, joins G_i */
    const bool has_src = stage_source_at(0, Y, B1);
    if (has_src) add_source(G1, B1);

    KrylovPhiApplicator krylov_G1;
    krylov_G1.build_extended(D2s(), G1, krylov_m);
    int kd0 = krylov_G1.modes[0].dim, kd1 = krylov_G1.modes[1].dim, kd2 = krylov_G1.modes[2].dim;

    TuckerTensor3D expFullY = apply_exp(Y, false);
    TuckerTensor3D phi1FullG1 = krylov_G1.apply_phi(
        dt * nu_store, G1, 1, kd0, kd1, kd2);
    phi1FullG1.scale(dt);

    /* K₁ = T_r(exp(c₂hL)·Y + c₂h·φ₁(c₂hL)·G₁) */
    TuckerTensor3D K1;
    if (c2 == 1.0) {
      K1 = expFullY.add(phi1FullG1);
    } else {
      TuckerTensor3D expHalfY = apply_exp(Y, true);
      TuckerTensor3D phi1HalfG1 = krylov_G1.apply_phi(
          0.5 * dt * nu_store, G1, 1, kd0, kd1, kd2);
      phi1HalfG1.scale(0.5 * dt);
      K1 = expHalfY.add(phi1HalfG1);
    }
    K1 = K1.truncate(ranks[0], ranks[1], ranks[2]);

    /* ─── Stage 2 ─── */
    eval_G(K1, G_full.data());
    TuckerTensor3D G2 = project_and_truncate_ortho(G_full.data(), K1);
    if (has_src) { stage_source_at(1, K1, B2); add_source(G2, B2); }

    /* G₂ − G₁ (keep natural rank 2r) */
    TuckerTensor3D G1_neg = G1.scaled(-1.0);
    TuckerTensor3D diff = G2.add(G1_neg);

    /* φ₂(h·ν·L)·(G₂−G₁) — coefficient h/c₂ (exactly h for c₂=1) */
    KrylovPhiApplicator krylov_diff;
    krylov_diff.build_extended(D2s(), diff, krylov_m);
    int dd0 = krylov_diff.modes[0].dim, dd1 = krylov_diff.modes[1].dim, dd2 = krylov_diff.modes[2].dim;
    TuckerTensor3D phi2FullDiff = krylov_diff.apply_phi(
        dt * nu_store, diff, 2, dd0, dd1, dd2);
    phi2FullDiff.scale(dt / c2);

    /* Y_new = T_r(exp(hL)·Y + h·φ₁(hL)·G₁ + (h/c₂)·φ₂(hL)·(G₂−G₁)) */
    TuckerTensor3D result = expFullY.add(phi1FullG1);
    result = result.add(phi2FullDiff);
    return result.truncate(ranks[0], ranks[1], ranks[2]);
  }

  /* Keep old name as alias for backward compatibility */
  TuckerTensor3D step_perk2_krylov(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt, int krylov_m = 1) {
    return step_perk2_strict(Y, eval_G, dt, krylov_m);
  }

  /*------------------------------------------------------------------------
   * PERK2 strict (c₂=1) with combined Krylov + linear-integrand combined-φ.
   *
   *   Stage 1: K₁ = exp(hL)·Y + h·φ₁(hL)·G₁
   *   Stage 2: Y_new = exp(hL)·Y + h·φ₁(hL)·G₁ + h·φ₂(hL)·(G₂ − G₁)
   *
   * The textbook stage-2 formula above uses the difference G₂−G₁, which
   * carries Tucker rank up to 2 r per mode and forces a second Krylov
   * build seeded by that diff.  Algebraic rearrangement
   *
   *   Y_new = exp(hL)·Y + h·(φ₁ − φ₂)(hL)·G₁ + h·φ₂(hL)·G₂
   *
   * keeps every input at rank r and lets a SINGLE combined Krylov basis
   * seeded by ⟨Y, G₁, G₂⟩ cover the whole stage-2 evaluation, after which
   * apply_phi_sum() collapses all four (tensor, order, coefficient)
   * contributions into one HOSVD-truncated output.
   *
   * Cost vs step_perk2_strict (separate-φ form):
   *   - 2 Krylov builds  → 2 still (one per stage), but the stage-2
   *     build is seeded from rank-3r ⟨Y, G₁, G₂⟩ (orthogonalized down to
   *     ≤ 3 r per mode) instead of two builds (rank r for G₁, rank ≤ 2 r
   *     for G₂−G₁).
   *   - 5 apply_phi pipelines → 2 apply_phi_sum calls (one per stage).
   *   - 4 Tucker .add() ops → 0.
   *   - No diff materialization.
   *
   * Reference (Python toolbox, validated 2026-05-06):
   *   tucker_combined_phi_native_linear_eigenbasis in
   *   tucker_ode_toolbox/phi/multilinear_phi_functions.py.
   *----------------------------------------------------------------------*/
  TuckerTensor3D step_perk2_strict_combined(
      const TuckerTensor3D& Y,
      std::function<void(const TuckerTensor3D&, double*)> eval_G,
      double dt, int krylov_m = 1) {
    int total = n[0] * n[1] * n[2];
    std::vector<double> G_full(total);

    /* ─── Stage 1: K₁ = exp(hL)·Y + h·φ₁(hL)·G₁ ─── */
    eval_G(Y, G_full.data());
    TuckerTensor3D G1 = project_and_truncate_ortho(G_full.data(), Y);
    TuckerTensor3D B1, B2;                    /* source, joins G_i */
    const bool has_src = stage_source_at(0, Y, B1);
    if (has_src) add_source(G1, B1);

    KrylovPhiApplicator krylov_s1;
    {
      DenseMat U_blocks[3];
      TuckerTensor3D tensors_s1[2] = {Y, G1};
      build_combined_blocks(tensors_s1, 2, U_blocks);
      krylov_s1.build_extended_blocks(D2s(), U_blocks, krylov_m);
    }

    TuckerTensor3D K1;
    {
      TuckerTensor3D phi_tensors[2] = {Y, G1};
      int phi_orders[2] = {0, 1};
      double coefficients[2] = {1.0, dt};
      K1 = krylov_s1.apply_phi_sum(
          dt * nu_store, phi_tensors, phi_orders, coefficients, 2,
          ranks[0], ranks[1], ranks[2]);
    }

    /* ─── Stage 2: linear-integrand form ─── */
    eval_G(K1, G_full.data());
    TuckerTensor3D G2 = project_and_truncate_ortho(G_full.data(), K1);
    if (has_src) { stage_source_at(1, K1, B2); add_source(G2, B2); }

    KrylovPhiApplicator krylov_s2;
    {
      DenseMat U_blocks[3];
      TuckerTensor3D tensors_s2[3] = {Y, G1, G2};
      build_combined_blocks(tensors_s2, 3, U_blocks);
      krylov_s2.build_extended_blocks(D2s(), U_blocks, krylov_m);
    }

    /* Y_new = 1·exp(hL)·Y
     *       + dt·φ₁(hL)·G₁
     *       − dt·φ₂(hL)·G₁
     *       + dt·φ₂(hL)·G₂        (= h·(φ₁ − φ₂)·G₁ + h·φ₂·G₂) */
    TuckerTensor3D phi_tensors[4] = {Y, G1, G1, G2};
    int phi_orders[4] = {0, 1, 2, 2};
    double coefficients[4] = {1.0, dt, -dt, dt};
    TuckerTensor3D result = krylov_s2.apply_phi_sum(
        dt * nu_store, phi_tensors, phi_orders, coefficients, 4,
        ranks[0], ranks[1], ranks[2]);
    return result;
  }

  /*========================================================================
   * Combined Krylov PERK methods (Approach B).
   *
   * Instead of applying exp(hL) separately to Y and G (naive approach),
   * build ONE combined Krylov space per mode from [Y.U[k] | G.U[k]]
   * and evaluate exp(hL)·Y + h·φ₁(hL)·G in a single shot via
   * apply_phi_sum(). This reduces the number of Krylov builds from 2
   * (or more) per stage to 1 per stage.
   *
   * The combined initial block [Y.U[k] | G.U[k]] is QR-orthogonalized
   * before feeding into the adaptive Krylov builder.
   *========================================================================*/

  /*------------------------------------------------------------------------
   * Helper: build combined initial blocks per mode by horizontally
   * concatenating and QR-orthogonalizing the factors from multiple
   * Tucker tensors.
   *----------------------------------------------------------------------*/
  static void build_combined_blocks(const TuckerTensor3D* tensors,
                                     int num_tensors,
                                     DenseMat U_blocks[3]) {
    for (int k = 0; k < 3; k++) {
      /* Compute total number of columns */
      int total_cols = 0;
      for (int j = 0; j < num_tensors; j++)
        total_cols += tensors[j].r[k];
      int nk = tensors[0].n[k];

      /* Horizontally concatenate */
      DenseMat U_block(nk, total_cols);
      int col_offset = 0;
      for (int j = 0; j < num_tensors; j++) {
        for (int c = 0; c < tensors[j].r[k]; c++)
          for (int i = 0; i < nk; i++)
            U_block(i, col_offset + c) = tensors[j].U[k](i, c);
        col_offset += tensors[j].r[k];
      }

      /* QR-orthogonalize the combined block */
      DenseMat Q, R;
      U_block.qr(Q, R);
      U_blocks[k] = Q;
    }
  }



};

#endif /* PERK_INTEGRATOR_H */
