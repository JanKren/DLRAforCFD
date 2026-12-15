/*============================================================================
 * poisson_lowrank.h — Low-Rank Poisson Solver for 3D Tucker DLRA
 *============================================================================
 *
 * Solves the pressure Poisson equation entirely in Tucker format:
 *
 *   nabla^2 p = f   on a tensor-product grid with Neumann BCs
 *
 * In DCT (cosine transform) space:
 *   p_hat[i,j,k] = f_hat[i,j,k] / (lam_x[i] + lam_y[j] + lam_z[k])
 *
 * The full solve costs O(N^3 log N).  The low-rank approach:
 *
 *   1. Tucker DCT:  separable, rank-preserving.
 *      DCT_3D = DCTx (x) DCTy (x) DCTz
 *      Cost: O(r * n * log n)  per mode  (or O(r * n^2) with DCT matrix)
 *
 *   2. Division by eigenvalue sum via exponential sums
 *      (Hackbusch-Khoromskij 2005):
 *
 *      1/sigma ~ sum_l w_l exp(-alpha_l sigma)   for sigma in [smin, smax]
 *
 *      Since exp(-a(a+b+c)) = exp(-a*a) exp(-a*b) exp(-a*c), each term
 *      is separable!  L ~ 25 terms give machine precision.
 *
 *      This adds L terms of rank (r1,r2,r3) -> total rank L*r per mode
 *      before truncation.
 *
 *   3. Tucker iDCT:  separable, rank-preserving.
 *
 * Total cost: O(L * r * n^2) with DCT matrix, vs O(N^3 log N) for full.
 * For n=128, r=8, L=25: savings factor ~ 128/(25*8) ~ 0.6x per mode,
 * but the critical saving is avoiding the O(N^3) eigenvalue division.
 *
 * For O(n log n) per mode, replace DCTMatrix with FFTW calls.
 *
 * Also provides Tucker-format staggered-grid divergence and gradient
 * operators for the Chorin-Temam fractional-step method.
 *
 * References:
 *   Hackbusch, Khoromskij (2005): "Low-rank Kronecker product
 *     approximation to multi-dimensional nonlocal operators"
 *   Braess, Hackbusch (2005): "Approximation of 1/x by exponential sums"
 *============================================================================*/
#ifndef POISSON_LOWRANK_H
#define POISSON_LOWRANK_H

#include <functional>
#include <map>
#include <array>
#include "tucker.h"
#include "fast_r2r.h"
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <cassert>
#include <iostream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* LAPACK general linear solve (used by the best-exp-sum Gauss-Newton fit) */
extern "C" void dgesv_(int*, int*, double*, int*, int*, double*, int*, int*);

/*============================================================================
 * DCT-II matrix (ortho-normalized)
 *
 * D[k][n] = c(k) * cos(pi * k * (n + 0.5) / N)
 * where c(0) = sqrt(1/N), c(k>0) = sqrt(2/N)
 *
 * The matrix is orthogonal: D^T D = D D^T = I
 * so the inverse DCT is simply D^T.
 *
 * This diagonalizes the cell-centered Neumann Laplacian:
 *   D * L * D^T = diag(lam_0, ..., lam_{N-1})
 *   lam_k = 2(cos(pi*k/N) - 1) / h^2
 *
 * For production use with N > 256, replace with FFTW's r2r DCT.
 * The matrix approach costs O(N^2 * r) per mode factor;
 * FFTW would give O(N * r * log N).
 *============================================================================*/
class DCTMatrix {
 public:
  int N;
  bool fast = false;   /* FFTW DCT-II/III (fast_r2r.h) instead of the matrix */

  DCTMatrix() : N(0) {}

  void init(int n) {
    N = n;
    fast = FastR2R::available();
    D_.resize(0, 0);
    if (!fast) build();
  }

  /* The dense N x N matrix; built on first use when the fast transform is on
   * (only the full-grid validation paths need it). */
  const DenseMat& mat() const { build(); return D_; }

  /* Apply DCT to each column of U (n x r): result = D @ U */
  DenseMat forward(const DenseMat& U) const {
    DenseMat result;
    if (fast) FastR2R::forward(R2RKind::DCT2, U, result);
    else DenseMat::gemm(D_, U, result);
    return result;
  }

  /* Apply iDCT to each column of U: result = D^T @ U */
  DenseMat inverse(const DenseMat& U) const {
    DenseMat result;
    if (fast) FastR2R::backward(R2RKind::DCT2, U, result);
    else DenseMat::gemm(D_, U, result, 1.0, 0.0, true, false);
    return result;
  }

 private:
  mutable DenseMat D_;
  void build() const {
    if (N == 0 || D_.rows == N) return;
    D_ = FastR2R::dense(R2RKind::DCT2, N);
  }
};

/*============================================================================
 * Real DFT matrix (orthonormal) for periodic BCs.
 *
 * Basis functions: cos(2πk·j/N) and sin(2πk·j/N), organized as:
 *   Row 0:        1/√N                           (DC)
 *   Row 2k-1:     √(2/N) cos(2π·k·j/N)          (cosine, k=1..N/2-1)
 *   Row 2k:       √(2/N) sin(2π·k·j/N)          (sine,   k=1..N/2-1)
 *   Row N-1:      1/√N · (-1)^j                  (Nyquist, even N only)
 *
 * The matrix is orthogonal: R·R^T = I, so inverse = R^T.
 * Eigenvalues of periodic Laplacian: λ_k = 2(cos(2πk/N) - 1) / h²
 *============================================================================*/
class RDFTMatrix {
 public:
  DenseMat D; /* N x N orthonormal real DFT matrix */
  int N;

  RDFTMatrix() : N(0) {}

  void init(int n) {
    N = n;
    D.resize(n, n);
    double s1 = 1.0 / std::sqrt((double)n);
    double s2 = std::sqrt(2.0 / n);

    /* Row 0: DC */
    for (int j = 0; j < n; j++) D(0, j) = s1;

    /* Cosine/sine pairs */
    for (int k = 1; k < (n + 1) / 2; k++) {
      int row_cos = 2*k - 1;
      int row_sin = 2*k;
      for (int j = 0; j < n; j++) {
        double angle = 2.0 * M_PI * k * j / n;
        D(row_cos, j) = s2 * std::cos(angle);
        if (row_sin < n)
          D(row_sin, j) = s2 * std::sin(angle);
      }
    }

    /* Nyquist for even N */
    if (n % 2 == 0) {
      for (int j = 0; j < n; j++)
        D(n - 1, j) = s1 * ((j % 2 == 0) ? 1.0 : -1.0);
    }
  }

  DenseMat forward(const DenseMat& U) const {
    DenseMat result;
    DenseMat::gemm(D, U, result);
    return result;
  }

  DenseMat inverse(const DenseMat& U) const {
    DenseMat result;
    DenseMat::gemm(D, U, result, 1.0, 0.0, true, false);
    return result;
  }
};

/*============================================================================
 * Exponential sum quadrature for 1/sigma
 *
 * 1/sigma ~ sum_{l=1}^L w_l exp(-alpha_l sigma)
 *           for sigma in [sigma_min, sigma_max]
 *
 * Uses double-exponential (DE) quadrature on the integral
 *   1/sigma = integral_0^inf exp(-sigma t) dt
 *
 * DE transformation:
 *   t = exp(s),  s = pi/2 * sinh(u)
 *
 * Trapezoidal rule in u achieves error O(exp(-c*L / log L)),
 * which is asymptotically optimal.
 *============================================================================*/
class ExpSumQuadrature {
 public:
  std::vector<double> alphas;  /* quadrature nodes */
  std::vector<double> weights; /* quadrature weights */
  int L;                        /* number of valid terms */

  ExpSumQuadrature() : L(0) {}

  /*------------------------------------------------------------------------
   * GN-LM fit of  1/x ~ sum_j exp(a_j) exp(-exp(s_j) x)  on [1, R], minimizing
   * the RELATIVE-error L2 on a log-grid by sinc-seeded Levenberg-Marquardt.
   * Parametrizing w_j=exp(a_j), t_j=exp(s_j) keeps all nodes/weights positive.
   * Validated standalone (/tmp/gnexpsum.cpp): geometric rate, monotone, robust
   * for R in [1e3,1e8], deterministic, result never worse than the seed.
   *----------------------------------------------------------------------*/
  static void gnlm_fit(double R, int Lterms,
                       std::vector<double>& a, std::vector<double>& s) {
    const int L = Lterms, n = 2 * L, K = 600;
    /* sinc seed: t_j geometric over [0.5/R, 2], w_j = h * t_j */
    a.assign(L, 0.0); s.assign(L, 0.0);
    double u0 = std::log(0.5 / R), u1 = std::log(2.0), hsd = (L > 1) ? (u1 - u0) / (L - 1) : 1.0;
    for (int j = 0; j < L; j++) { double t = std::exp(u0 + j * hsd); s[j] = std::log(t); a[j] = std::log(hsd * t); }
    std::vector<double> xk(K);
    for (int k = 0; k < K; k++) xk[k] = std::pow(R, (double)k / (K - 1));
    auto Fval = [&](const std::vector<double>& a, const std::vector<double>& s) {
      double f = 0; for (int k = 0; k < K; k++) { double x = xk[k], ap = 0;
        for (int j = 0; j < L; j++) ap += std::exp(a[j]) * std::exp(-std::exp(s[j]) * x);
        double r = ap * x - 1.0; f += r * r; } return f; };
    double Fc = Fval(a, s), mu = 1e-3;
    if (!std::isfinite(Fc)) return;
    for (int it = 0; it < 300; it++) {
      std::vector<double> JtJ(n * n, 0.0), Jtr(n, 0.0), term(L), Jrow(n);
      for (int k = 0; k < K; k++) { double x = xk[k], ap = 0;
        for (int j = 0; j < L; j++) { term[j] = std::exp(a[j]) * std::exp(-std::exp(s[j]) * x); ap += term[j]; }
        double r = ap * x - 1.0;
        for (int j = 0; j < L; j++) { Jrow[j] = x * term[j]; Jrow[L + j] = -x * x * std::exp(s[j]) * term[j]; }
        for (int i = 0; i < n; i++) { Jtr[i] += Jrow[i] * r; for (int q = 0; q < n; q++) JtJ[i * n + q] += Jrow[i] * Jrow[q]; } }
      bool improved = false;
      for (int tr = 0; tr < 30 && !improved; tr++) {
        std::vector<double> A(n * n), b(n); std::vector<int> ip(n);
        for (int i = 0; i < n; i++) { b[i] = -Jtr[i]; for (int q = 0; q < n; q++) A[i * n + q] = JtJ[i * n + q]; A[i * n + i] += mu * JtJ[i * n + i] + 1e-14; }
        int nn = n, nr = 1, info; dgesv_(&nn, &nr, A.data(), &nn, ip.data(), b.data(), &nn, &info);
        if (info != 0) { mu *= 10; continue; }
        std::vector<double> an = a, sn = s; for (int j = 0; j < L; j++) { an[j] += b[j]; sn[j] += b[L + j]; }
        double Fn = Fval(an, sn);
        if (std::isfinite(Fn) && Fn < Fc) { a = an; s = sn; Fc = Fn; mu = std::max(mu * 0.4, 1e-13); improved = true; }
        else mu *= 5;
      }
      if (!improved) break;
    }
  }

  /*------------------------------------------------------------------------
   * Compute quadrature nodes/weights for  1/sigma  on [sigma_min, sigma_max].
   *
   * GENERAL best exp-sum via the sinc-seeded GN-LM fit (above): replaces the
   * old double-exponential quadrature, which was asymptotic in L and gave eps
   * ~ O(1) at low L (e.g. needed L=30 for eps~0.07 at kappa~2e4).  Fits on the
   * rescaled interval [1, kappa], kappa=sigma_max/sigma_min, then maps back by
   * 1/sigma_min.  num_terms = L.  tol is retained for interface compatibility
   * (auto-L is done by LowRankPoissonSolver::auto_num_terms()).  Set the env
   * DLRA_EXPSUM_SE to fall back to the bare sinc seed (no fit), for comparison.
   *----------------------------------------------------------------------*/
  void compute(double sigma_min, double sigma_max, int num_terms,
               double tol = 1e-12) {
    (void)tol;
    L = num_terms;
    alphas.clear(); weights.clear();

    if (std::getenv("DLRA_EXPSUM_SE")) {           /* bare sinc seed (no fit) */
      double cl = 0.5, cr = 2.0;
      if (const char* e = std::getenv("DLRA_EXPSUM_CL")) cl = std::atof(e);
      if (const char* e = std::getenv("DLRA_EXPSUM_CR")) cr = std::atof(e);
      double u0 = std::log(cl / sigma_max), u1 = std::log(cr / sigma_min);
      double hh = (L > 1) ? (u1 - u0) / (L - 1) : 1.0;
      for (int k = 0; k < L; k++) { double al = std::exp(u0 + k * hh); alphas.push_back(al); weights.push_back(hh * al); }
      L = (int)alphas.size();
      return;
    }

    double R = sigma_max / sigma_min;
    std::vector<double> a, s;
    gnlm_fit(R, L, a, s);
    for (int j = 0; j < L; j++) {
      alphas.push_back(std::exp(s[j]) / sigma_min);
      weights.push_back(std::exp(a[j]) / sigma_min);
    }
    L = (int)alphas.size();
  }

  /*------------------------------------------------------------------------
   * Verify accuracy: returns max relative error over [sigma_min, sigma_max]
   *----------------------------------------------------------------------*/
  double verify(double sigma_min, double sigma_max,
                int n_test = 400) const {
    double max_err = 0.0;
    for (int i = 0; i < n_test; i++) {
      /* log-spaced: the relative error peaks near sigma_min for a wide spectrum */
      double sigma = sigma_min * std::pow(sigma_max / sigma_min,
                                          (double)i / (n_test - 1));
      double exact = 1.0 / sigma;
      double approx = 0.0;
      for (int l = 0; l < L; l++)
        approx += weights[l] * std::exp(-alphas[l] * sigma);
      double rel_err = std::fabs(approx - exact) / exact;
      max_err = std::max(max_err, rel_err);
    }
    return max_err;
  }
};

/*============================================================================
 * Low-Rank Poisson Solver
 *
 * Solves nabla^2 p = f on a cell-centered grid with Neumann BCs,
 * entirely in Tucker format.
 *============================================================================*/
class LowRankPoissonSolver {
 public:
  int nx, ny, nz;
  double dx, dy, dz;
  int L; /* number of exponential sum terms */
  int ir_mult = 3; /* intermediate-rank headroom factor (ir = ir_mult*max(target,rhs)) */

  /* DCT eigenvalues per direction */
  std::vector<double> lam_x, lam_y, lam_z;
  double sigma_min, sigma_max;

  /* Exponential sum quadrature */
  ExpSumQuadrature quad;

  /* Precomputed exponential vectors:
   *   exp_dir[l * n + i] = exp(-alpha_l * |lam[i]|)
   * for each direction (x, y, z) and each quadrature term l */
  std::vector<double> exp_x, exp_y, exp_z;

  /* solve_sketched() keeps its own exp-sum, built by init_sketch(), so its
   * length can differ from L above without touching the other solve paths.
   * PressureCorrectionSIMPLE uses the SAME length as solve_natural by default:
   * test_poisson_sketch shows the kept velocity then matches solve_natural's
   * to three digits -- the whole residual difference between the two paths is
   * the exp-sum's approximation of 1/lambda, not the rank-2r pressure.  A
   * shorter sum (DLRA_POISSON_SKETCH_L, e.g. 20) is ~1.4x cheaper and still
   * far below the truncation error at r = 8 (cost study 2026-09-23, 4e). */
  int sketch_L = 0;
  ExpSumQuadrature quad_sketch;
  std::vector<double> sexp_x, sexp_y, sexp_z;
  mutable uint64_t sketch_calls = 0;   /* seed sequence: deterministic per run */
  uint64_t sketch_seed = 0x5EEDu;      /* base of that sequence (DLRA_POISSON_SKETCH_SEED) */
  /* Width-guard tolerance of the fused rounding (DLRA_FUSED_GAP_TOL).  1, not
   * 0.1: with the sketch at 3r (fused_oversampling) the guard bought nothing
   * measurable -- shadow median 4.5e-6 vs 5.7e-6, max 0.022 vs 0.024 of the
   * truncation error at N=64, Re=1000, r=16 -- while at 0.1 the flat spectrum
   * of the random start-up field doubles the sketch on the first steps, which
   * at N=128, r=16 made them 2 s each (track_h_cost_2026-09-24). */
  double fused_gap_tol = 1.0;
  /* Sketch width - rank of the fused rounding (DLRA_FUSED_OVERSAMPLING); <= 0
   * means max(20, 2 r), the default until 2026-12-02.  Default now 20, like the
   * other two roundings: with the shared sketch (solve_and_correct_joint) the
   * deviation from the dense ST-HOSVD stays at a median 3e-4 of the truncation
   * error (shadow check, N=64, Re=1000, r=16 and 24), the rank-sweep errors
   * are unchanged, and the step is 15 % faster at N=1024 and 9 % at N=4096,
   * r=16.  Oversampling 10 is accurate enough (median 5e-2) but fails the
   * width check in ~10 % of the corrections, whose re-rounding at twice the
   * width makes it slower than 20 at N=4096.  The shadow check at N=64, Re=1000, r=16
   * (track_h_cost_2026-09-24) measured |fused - exact rounding| / truncation
   * error at median 6e-4, up to 0.17 in the start-up transient, with p = 20,
   * and at median 5e-6, up to 0.022, with p = 32 = 2r, for ~25 % more fused
   * cost than p = 20 with its width-guard retries.  At r = 8, p = 20 (a sketch
   * of 3.5 r) was already at median 2e-5. */
  int fused_oversampling = 20;

  /* Transform matrices (DCT for Neumann, RDFT for periodic) */
  DCTMatrix dct_x, dct_y, dct_z;
  RDFTMatrix rdft_x, rdft_y, rdft_z;
  bool is_periodic;

  LowRankPoissonSolver() : nx(0), ny(0), nz(0), is_periodic(false) {}

  /*------------------------------------------------------------------------
   * Initialize: precompute eigenvalues, exponential sum, DCT matrices.
   *
   * nx_, ny_, nz_ : cell-centered pressure grid dimensions
   * dx_, dy_, dz_ : grid spacings
   * L_            : number of exponential sum terms (more = more accurate)
   *----------------------------------------------------------------------*/
  void init(int nx_, int ny_, int nz_,
            double dx_, double dy_, double dz_, int L_ = 30) {
    nx = nx_; ny = ny_; nz = nz_;
    dx = dx_; dy = dy_; dz = dz_;
    L = L_;

    /* DCT eigenvalues: lam_k = 2(cos(pi*k/n) - 1) / h^2 */
    lam_x.resize(nx);
    lam_y.resize(ny);
    lam_z.resize(nz);
    for (int i = 0; i < nx; i++)
      lam_x[i] = 2.0 * (std::cos(M_PI * i / nx) - 1.0) / (dx * dx);
    for (int j = 0; j < ny; j++)
      lam_y[j] = 2.0 * (std::cos(M_PI * j / ny) - 1.0) / (dy * dy);
    for (int k = 0; k < nz; k++)
      lam_z[k] = 2.0 * (std::cos(M_PI * k / nz) - 1.0) / (dz * dz);

    /* |eigenvalue| range of the Kronecker sum, excluding the zero mode */
    spectral_range();

    /* Compute exponential sum quadrature + precompute the per-mode exp vectors */
    quad.compute(sigma_min, sigma_max, L);
    L = quad.L;
    recompute_exp_vectors();

    /* Build DCT matrices */
    dct_x.init(nx);
    dct_y.init(ny);
    dct_z.init(nz);
  }

  /*------------------------------------------------------------------------
   * Range of |lam_x[i] + lam_y[j] + lam_z[k]| over the non-zero modes, in
   * closed form: every 1D eigenvalue is <= 0 and each direction has a zero
   * mode, so the smallest non-zero sum is the smallest non-zero |lam| of one
   * direction and the largest is the sum of the largest |lam| of each.
   * (Was an O(nx ny nz) loop over all mode triples.)
   *----------------------------------------------------------------------*/
  void spectral_range() {
    const std::vector<double>* l[3] = {&lam_x, &lam_y, &lam_z};
    sigma_min = 1e300; sigma_max = 0.0;
    for (int d = 0; d < 3; d++) {
      double mx = 0.0;
      for (double v : *l[d]) {
        const double a = std::fabs(v);
        if (a > 0.0) sigma_min = std::min(sigma_min, a);
        mx = std::max(mx, a);
      }
      sigma_max += mx;
    }
  }

  /*------------------------------------------------------------------------
   * Precompute the per-mode exponential vectors exp(-alpha_l |lam[i]|) from the
   * current quadrature.  Called by init() and whenever the term count changes.
   *----------------------------------------------------------------------*/
  void recompute_exp_vectors() {
    exp_x.resize(L * nx); exp_y.resize(L * ny); exp_z.resize(L * nz);
    for (int l = 0; l < L; l++) {
      for (int i = 0; i < nx; i++) exp_x[l * nx + i] = std::exp(-quad.alphas[l] * std::fabs(lam_x[i]));
      for (int j = 0; j < ny; j++) exp_y[l * ny + j] = std::exp(-quad.alphas[l] * std::fabs(lam_y[j]));
      for (int k = 0; k < nz; k++) exp_z[l * nz + k] = std::exp(-quad.alphas[l] * std::fabs(lam_z[k]));
    }
  }

  /*------------------------------------------------------------------------
   * Re-tune the exp-sum to a different term count WITHOUT recomputing the
   * eigenvalues / DCT matrices (the spectrum is fixed once the grid is set).
   * Used to drop the PRECONDITIONER to a small L (~8) while keeping a high-L
   * solve for the main pressure equation.
   *----------------------------------------------------------------------*/
  void set_num_terms(int newL) {
    quad.compute(sigma_min, sigma_max, newL);
    L = quad.L;
    recompute_exp_vectors();
  }

  /*------------------------------------------------------------------------
   * Smallest term count L in [3, Lmax] whose exp-sum reaches relative accuracy
   * `tol` over the current spectrum [sigma_min, sigma_max].  The GENERAL entry
   * point: no tables, computed on the fly for whatever kappa the grid produces.
   *----------------------------------------------------------------------*/
  int auto_num_terms(double tol, int Lmax = 16) const {
    ExpSumQuadrature q;
    for (int Lt = 3; Lt <= Lmax; Lt++) {
      q.compute(sigma_min, sigma_max, Lt);
      if (q.verify(sigma_min, sigma_max, 400) <= tol) return Lt;
    }
    return Lmax;
  }

  /*------------------------------------------------------------------------
   * Initialize for periodic BCs (Taylor-Green vortex etc.).
   * Uses RDFT and periodic Laplacian eigenvalues.
   *----------------------------------------------------------------------*/
  void init_periodic(int nx_, int ny_, int nz_,
                     double dx_, double dy_, double dz_, int L_ = 30) {
    nx = nx_; ny = ny_; nz = nz_;
    dx = dx_; dy = dy_; dz = dz_;
    L = L_;
    is_periodic = true;

    /* Periodic eigenvalues in RDFT row ordering:
     * Row 0 = DC (freq 0), rows 2k-1/2k = freq k (cos/sin pair),
     * row N-1 = Nyquist (freq N/2 for even N) */
    auto fill_periodic_eigs = [](std::vector<double>& lam, int n, double h) {
      lam.resize(n);
      lam[0] = 0.0; /* DC mode */
      for (int k = 1; k < (n + 1) / 2; k++) {
        double lk = 2.0 * (std::cos(2.0 * M_PI * k / n) - 1.0) / (h * h);
        lam[2*k - 1] = lk;
        if (2*k < n) lam[2*k] = lk;
      }
      if (n % 2 == 0)
        lam[n - 1] = 2.0 * (std::cos(M_PI) - 1.0) / (h * h);
    };
    fill_periodic_eigs(lam_x, nx, dx);
    fill_periodic_eigs(lam_y, ny, dy);
    fill_periodic_eigs(lam_z, nz, dz);

    /* Eigenvalue range (exclude zero mode) */
    spectral_range();

    quad.compute(sigma_min, sigma_max, L);
    L = quad.L;
    recompute_exp_vectors();

    /* Build RDFT matrices */
    rdft_x.init(nx); rdft_y.init(ny); rdft_z.init(nz);
    /* Also build DCT for fallback */
    dct_x.init(nx); dct_y.init(ny); dct_z.init(nz);
  }

  /*------------------------------------------------------------------------
   * Apply 3D DCT to Tucker tensor (rank-preserving).
   *
   * Since DCT is orthogonal, factor orthonormality is preserved.
   *----------------------------------------------------------------------*/
  TuckerTensor3D tucker_dct(const TuckerTensor3D& T) const {
    TuckerTensor3D result = T;
    if (is_periodic) {
      result.U[0] = rdft_x.forward(T.U[0]);
      result.U[1] = rdft_y.forward(T.U[1]);
      result.U[2] = rdft_z.forward(T.U[2]);
    } else {
      result.U[0] = dct_x.forward(T.U[0]);
      result.U[1] = dct_y.forward(T.U[1]);
      result.U[2] = dct_z.forward(T.U[2]);
    }
    return result;
  }

  /*------------------------------------------------------------------------
   * Apply 3D inverse DCT/RDFT to Tucker tensor (rank-preserving).
   *----------------------------------------------------------------------*/
  TuckerTensor3D tucker_idct(const TuckerTensor3D& T) const {
    TuckerTensor3D result = T;
    if (is_periodic) {
      result.U[0] = rdft_x.inverse(T.U[0]);
      result.U[1] = rdft_y.inverse(T.U[1]);
      result.U[2] = rdft_z.inverse(T.U[2]);
    } else {
      result.U[0] = dct_x.inverse(T.U[0]);
      result.U[1] = dct_y.inverse(T.U[1]);
      result.U[2] = dct_z.inverse(T.U[2]);
    }
    return result;
  }

  /*------------------------------------------------------------------------
   * Low-rank Poisson solve (iterative accumulation).
   *
   * Steps:
   *   1. DCT of RHS (rank-preserving)
   *   2. Multiply by -1/|lam| via exponential sum (term-by-term)
   *   3. Periodically truncate to bound rank growth
   *   4. Final truncation to target ranks
   *   5. iDCT (rank-preserving)
   *
   * The negative sign accounts for all eigenvalues being <= 0:
   *   p_hat = f_hat / lam = -f_hat / |lam|
   *
   * The zero mode (0,0,0) has lam=0. For incompressible NS, the RHS
   * (divergence of u*) has zero mean, so f_hat[0,0,0]=0 and the
   * zero mode is naturally zero. No special treatment needed.
   *----------------------------------------------------------------------*/
  TuckerTensor3D solve(const TuckerTensor3D& rhs_tk,
                        int tr1, int tr2, int tr3,
                        int ir0_override = -1,
                        int ir1_override = -1,
                        int ir2_override = -1) const {
    /* Step 1: DCT of RHS */
    TuckerTensor3D f_hat = tucker_dct(rhs_tk);

    int r0 = f_hat.r[0], r1 = f_hat.r[1], r2 = f_hat.r[2];

    /* Intermediate truncation ranks: keep moderate to control cost.
     * ir_mult x target rank provides enough headroom for accuracy while
     * preventing rank blow-up during the L-term accumulation.
     *
     * If ir{0,1,2}_override are provided (> 0), they take precedence —
     * used by solve_natural() to decouple intermediate cap (which
     * dominates cost) from final cap (which controls divergence-removing
     * mode content of the output pressure). */
    int ir0 = (ir0_override > 0)
              ? std::min(ir0_override, nx)
              : std::min(ir_mult * std::max(tr1, r0), nx);
    int ir1 = (ir1_override > 0)
              ? std::min(ir1_override, ny)
              : std::min(ir_mult * std::max(tr2, r1), ny);
    int ir2 = (ir2_override > 0)
              ? std::min(ir2_override, nz)
              : std::min(ir_mult * std::max(tr3, r2), nz);

    /* Step 2: Accumulate exponential sum terms */
    bool first = true;
    TuckerTensor3D p_hat;

    for (int l = 0; l < L; l++) {
      double wl = quad.weights[l];

      /* Build term: factors scaled by exponential vectors
       *   U_k^(l)[i,j] = exp_k[l,i] * f_hat.U[k][i,j]
       * Core scaled by -w_l (negative: p = f/lam = -f/|lam|) */
      TuckerTensor3D term;
      term.init(nx, ny, nz, r0, r1, r2);

      for (int j = 0; j < r0; j++)
        for (int i = 0; i < nx; i++)
          term.U[0](i, j) = exp_x[l * nx + i] * f_hat.U[0](i, j);
      for (int j = 0; j < r1; j++)
        for (int i = 0; i < ny; i++)
          term.U[1](i, j) = exp_y[l * ny + i] * f_hat.U[1](i, j);
      for (int j = 0; j < r2; j++)
        for (int i = 0; i < nz; i++)
          term.U[2](i, j) = exp_z[l * nz + i] * f_hat.U[2](i, j);

      term.core = f_hat.core;
      for (auto& v : term.core) v *= -wl;

      if (first) {
        p_hat = term;
        p_hat.reorthogonalize();
        first = false;
      } else {
        p_hat = p_hat.add(term);

        /* Truncate when accumulated rank exceeds intermediate bound */
        if (p_hat.r[0] > ir0 || p_hat.r[1] > ir1 || p_hat.r[2] > ir2)
          p_hat = p_hat.truncate(ir0, ir1, ir2);
      }
    }

    /* Step 3: Final truncation */
    p_hat = p_hat.truncate(tr1, tr2, tr3);

    /* Step 4: iDCT */
    return tucker_idct(p_hat);
  }

  /*------------------------------------------------------------------------
   * Intermediate-cap cost model (used by solve_natural).
   *
   * The accumulation loop in solve() runs L times, and every iteration does
   *   p_hat = p_hat.add(term)      [+ p_hat.truncate(ir,ir,ir) if capped]
   * Both are dominated by work proportional to the CORE volume, and both are
   * clamped by the QR inside add().reorthogonalize(): a mode-k factor is
   * n_k x w_k, so its Q has at most min(n_k, w_k) columns.  That clamp is the
   * whole story of when a cap helps:
   *
   *   uncapped  the accumulator saturates at a_k = n_k after ~n_k/q_k terms,
   *             so every later add() works on a rank-(n_k + q_k) core;
   *   capped    the accumulator sits at a_k = min(cap_k, n_k), every add()
   *             works on a rank-(a_k + q_k) core, and each one pays an extra
   *             truncate().
   *
   * So the cap saves nothing unless cap_k + q_k is materially below n_k: if
   * cap_k + q_k >= n_k the QR clamps both arms to the same rank and the
   * truncate() is pure overhead.  This is why a gate phrased as a comparison
   * between cap and n alone is wrong — the quantity that decides is
   * (cap + q) vs n, and since cap = 2*q that is a statement about n/q, i.e.
   * a RANK-DEPENDENT threshold.  The old `2*(2*q) < n` gate happened to
   * encode n/q > 4, which is close to right at r=4 and simply never fires at
   * r=8 for N <= 96 (q = 3r = 24), leaving the "low-rank" solve accumulating
   * at full grid rank.
   *
   * accum_term_cost() counts, for one accumulation term:
   *   - the three sequential n-mode products in reorthogonalize(), each
   *     contracting one R_k into the core (rank w_k -> m_k, mode by mode);
   *   - when capped, the three unfolding SVDs inside truncate().
   * CAP_KAPPA is the cost of one such SVD relative to one n-mode product on
   * the same core.  It is not 1: dgesvd carries a far larger constant than
   * the plain triple loop in nmode_product_inplace().
   *
   * Both constants come from an isolated sweep of solve() capped vs uncapped
   * over n = 32..96, q = 6..48 (scratch harness, reference netlib BLAS, one
   * thread, L = 30).  Because the model is homogeneous of degree 4 the whole
   * decision collapses to a threshold on rho = n/q.  Measured speedup of the
   * capped over the uncapped solve (range over the rows sharing that rho):
   *
   *   rho          2.22  2.67       3.11  3.33       3.56  4.00       5.33
   *   t_off/t_cap  0.54  0.59-0.81  0.80  0.93-1.15  1.62  1.80-2.43  5.8-6.5
   *
   * so break-even sits at rho ~ 3.35.
   * CAP_KAPPA = 2.4 is the value that puts the model's own break-even there
   * (per-row fits over the near-break-even part of the sweep gave 1.5-2.6).
   * It was calibrated against reference netlib BLAS; under OpenBLAS the SVD
   * is relatively cheaper, so the model is conservative there — it will skip
   * a cap that would in fact have paid off, never the other way round.
   *
   * CAP_MARGIN is the modelled speedup demanded before capping, i.e. how far
   * above break-even the decision must sit.  1.15 puts the threshold at
   * rho ~ 3.5, which on the sweep above capped every configuration measured
   * faster (rho >= 3.56) and skipped every one measured slower or neutral
   * (rho <= 3.33).  The measured curve is steep there (0.93 at rho = 3.33,
   * 1.62 at rho = 3.56), so the exact threshold is not delicate; the margin
   * only decides which way a near-tie falls, and it falls towards not
   * capping — the arm whose numerics are unmodified.
   *----------------------------------------------------------------------*/
  static constexpr double CAP_KAPPA  = 2.4;
  static constexpr double CAP_MARGIN = 1.15;

  static double accum_term_cost(const int n[3], const int a[3],
                                const int q[3], bool with_truncate) {
    double w[3], m[3], aa[3];
    for (int k = 0; k < 3; k++) {
      aa[k] = a[k];
      w[k]  = a[k] + q[k];
      m[k]  = std::min((double)n[k], w[k]);
    }
    /* add(): C x_0 R_0 x_1 R_1 x_2 R_2, ranks falling w_k -> m_k in order */
    double c = m[0]*w[0]*w[1]*w[2]
             + m[0]*m[1]*w[1]*w[2]
             + m[0]*m[1]*m[2]*w[2];
    /* truncate(): SVD of the mode-k unfolding, ranks falling m_k -> a_k */
    if (with_truncate)
      c += CAP_KAPPA * (m[0]*m[0]*m[1]*m[2]
                      + m[1]*m[1]*m[2]*aa[0]
                      + m[2]*m[2]*aa[0]*aa[1]);
    return c;
  }

  static bool cap_pays_off(const int n[3], const int q[3], const int cap[3]) {
    int a_full[3], a_cap[3];
    bool binds = false;
    for (int k = 0; k < 3; k++) {
      a_full[k] = n[k];                     /* QR saturates the accumulator */
      a_cap[k]  = std::min(cap[k], n[k]);   /* solve() clamps the override  */
      if (a_cap[k] < n[k]) binds = true;
    }
    /* A cap at or above n_k is not a slow no-op, it is a FREE no-op: solve()
     * clamps ir to n_k, the rank never exceeds it, and truncate() is never
     * reached.  Charging a truncation here would predict a slowdown that the
     * sweep does not show (measured 1.00-1.06 on every such row). */
    if (!binds) return false;

    double c_full = accum_term_cost(n, a_full, q, false);
    double c_cap  = accum_term_cost(n, a_cap,  q, true);
    return c_full >= CAP_MARGIN * c_cap;
  }

  /* Selects the cap decision rule.  DLRA_POISSON_CAP_RULE overrides the
   * default for A/B work only:
   *   (unset) / "model"  cost model above (production default)
   *   "legacy"           the pre-2026-08-28 hardcoded 2*(2*q) < n gate
   *   "off"              never cap (uncapped natural-rank accumulation)
   *   "always"           always cap (isolates the cap's numerical effect) */
  enum { CAP_RULE_MODEL = 0, CAP_RULE_LEGACY, CAP_RULE_OFF, CAP_RULE_ALWAYS };

  static int cap_rule() {
    static const int rule = parse_cap_rule();
    return rule;
  }

  static int parse_cap_rule() {
    const char* s = getenv("DLRA_POISSON_CAP_RULE");
    if (!s || !*s)                  return CAP_RULE_MODEL;
    if (std::string(s) == "legacy") return CAP_RULE_LEGACY;
    if (std::string(s) == "off")    return CAP_RULE_OFF;
    if (std::string(s) == "always") return CAP_RULE_ALWAYS;
    return CAP_RULE_MODEL;
  }

  /*------------------------------------------------------------------------
   * Low-rank Poisson solve without the rank-r-floor target truncation
   * (Level 1 of the tangent-Stokes pragmatic fix).
   *
   * The original solve(rhs, r, r, r) truncates the pressure to rank r,
   * discarding most of the divergence content (error (b) of the brief).
   * solve_natural lets the OUTPUT pressure live at its natural rank:
   * the final truncate(n_k,...) is a no-op because Tucker rank cannot
   * exceed n_k. The intermediate accumulator is conditionally capped at
   * 2 * input rank (see body) — the cap controls cost only; the output
   * rank is unaffected.
   *
   * NB: an earlier "capped at 3*input_rank" variant was tried 2026-05-12
   * and reverted — it capped the FINAL rank too, discarding natural-
   * pressure modes (divergence floor ~9 -> ~33 at N=128). The 2026-05-19
   * profiling run resolved this: the Poisson accumulator IS the dominant
   * cost under the natural-rank solve (2026-07-27 A/B: 93% of step at
   * N=128), and the cure is to cap ONLY the intermediate accumulator
   * while leaving the final rank at n_k — see below.
   *----------------------------------------------------------------------*/
  TuckerTensor3D solve_natural(const TuckerTensor3D& rhs_tk) const {
    /* Final cap at nx,ny,nz makes the final truncate() a no-op (preserves
     * natural-rank pressure, good for divergence removal).  The intermediate
     * cap value stays 2 * input rank — validated 2026-08-10 to leave KE and
     * ||div u|| unchanged to all printed digits — but WHETHER to apply it is
     * decided by the cost model in cap_pays_off(), not by a threshold on n. */
    const int n[3] = {nx, ny, nz};
    const int q[3] = {rhs_tk.r[0], rhs_tk.r[1], rhs_tk.r[2]};
    int cap[3];
    for (int k = 0; k < 3; k++) cap[k] = 2 * q[k];

    bool apply[3] = {false, false, false};
    switch (cap_rule()) {
      case CAP_RULE_OFF:
        break;
      case CAP_RULE_ALWAYS:
        apply[0] = apply[1] = apply[2] = true;
        break;
      case CAP_RULE_LEGACY:
        /* The pre-2026-08-28 gate, kept for A/B only: 2*(2*q) < n. */
        for (int k = 0; k < 3; k++) apply[k] = (4 * q[k] < n[k]);
        break;
      default:
        apply[0] = apply[1] = apply[2] = cap_pays_off(n, q, cap);
        break;
    }

    int ir[3];
    for (int k = 0; k < 3; k++) ir[k] = apply[k] ? cap[k] : -1;
    return solve(rhs_tk, nx, ny, nz, ir[0], ir[1], ir[2]);
  }

  /*------------------------------------------------------------------------
   * Exp-sum for solve_sketched().  Call after init()/init_periodic().
   *----------------------------------------------------------------------*/
  /* The smallest L in [Lmin, Lmax] whose fit of 1/sigma on the spectral
   * range has relative error at most delta. */
  int choose_sketch_L(double delta, int Lmin = 6, int Lmax = 40) const {
    for (int L = Lmin; L <= Lmax; L++) {
      ExpSumQuadrature q;
      q.compute(sigma_min, sigma_max, L);
      if (q.verify(sigma_min, sigma_max) <= delta) return q.L;
    }
    return Lmax;
  }

  void init_sketch(int Ls = 20) {
    quad_sketch.compute(sigma_min, sigma_max, Ls);
    sketch_L = quad_sketch.L;
    sexp_x.resize(sketch_L * nx); sexp_y.resize(sketch_L * ny); sexp_z.resize(sketch_L * nz);
    for (int l = 0; l < sketch_L; l++) {
      const double a = quad_sketch.alphas[l];
      for (int i = 0; i < nx; i++) sexp_x[l * nx + i] = std::exp(-a * std::fabs(lam_x[i]));
      for (int j = 0; j < ny; j++) sexp_y[l * ny + j] = std::exp(-a * std::fabs(lam_y[j]));
      for (int k = 0; k < nz; k++) sexp_z[l * nz + k] = std::exp(-a * std::fabs(lam_z[k]));
    }
  }

  /*------------------------------------------------------------------------
   * Pressure solve by one-pass rounding of the exp-sum.
   *
   *   p = scale * Delta^{-1} (sum_t terms[t]),  returned at multilinear rank s.
   *
   * In DCT space every exp-sum term of every RHS term is the RHS term with its
   * factor rows scaled by exp(-alpha_l |lambda|): one TuckerSumGroup per RHS
   * term (shared core, sketch_L members), rounded ONCE by round_tucker_sum.
   * Pass the RHS as separate terms (divergence_terms_tucker) -- merged, its
   * block-diagonal (3r)^3 core makes every contraction ~9x larger for nothing.
   *
   * Against solve_natural (L-term accumulation, SVD-truncation after each
   * term, output at natural rank): no per-term SVD, no O(N^3) array, and the
   * output rank is the caller's s.  s = 2r reproduces what the PISO step keeps,
   * T_r(u* - dt grad p), to within 7e-3 of that truncation's own error
   * (cost study 2026-09-23, sec. 4e).  Seeds follow a per-solver call counter,
   * so a run is reproducible.
   *----------------------------------------------------------------------*/
  int sketch_oversampling = 20;   /* env DLRA_POISSON_OVERSAMPLING */
  TuckerTensor3D solve_sketched(const TuckerTensor3D* terms, int n_terms, double scale,
                                const int s[3], int oversampling = 20) const {
    assert(sketch_L > 0 && "call init_sketch() first");
    const int nn[3] = {nx, ny, nz};
    const std::vector<double>* ev[3] = {&sexp_x, &sexp_y, &sexp_z};
    std::vector<TuckerSumGroup> groups;
    groups.reserve(n_terms);
    for (int t = 0; t < n_terms; t++) {
      if (terms[t].r[0] == 0 || terms[t].r[1] == 0 || terms[t].r[2] == 0) continue;
      TuckerTensor3D fh;
      { NProf np("corr  Poisson: cosine transforms"); fh = tucker_dct(terms[t]); }
      NProf npa("corr  Poisson: term assembly (exp-sum scalings)");
      TuckerSumGroup g = TuckerSumGroup::shared_core(fh.core, fh.r);
      for (int l = 0; l < sketch_L; l++) {
        DenseMat A[3] = {fh.U[0], fh.U[1], fh.U[2]};
        for (int k = 0; k < 3; k++) {
          const double* e = ev[k]->data() + (size_t)l * nn[k];
          for (int j = 0; j < A[k].cols; j++)
            for (int i = 0; i < nn[k]; i++) A[k](i, j) *= e[i];
        }
        /* -w_l: 1/lambda = -1/|lambda| on the negative-semidefinite Laplacian */
        g.push(-scale * quad_sketch.weights[l], A[0], A[1], A[2]);
      }
      groups.push_back(std::move(g));
    }
    const uint64_t seed = sketch_seed + 0x632BE59BD9B4E019ull * (sketch_calls++);
    /* gap_tol 1 (not the default 0.1): the pressure only feeds the next
     * predictor as -grad p^n, whose gradient part the next projection
     * removes, and the velocity itself is corrected by the fused path, so a
     * rounding within sqrt(2) of optimal suffices.  At 0.1 about half of the
     * N=128 solves retried at twice the sketch width, each retry costing 8x
     * the exact projection (2026-09-24 profile). */
    RoundSite site(RoundProfile::POISSON);
    TuckerTensor3D R;
    { NProf np("corr  Poisson: rounding to rank 2r"); R = round_tucker_sum(groups, s, oversampling, seed, 1.0); }
    NProf np("corr  Poisson: cosine transforms");
    return tucker_idct(R);
  }

  /*------------------------------------------------------------------------
   * Fused PISO velocity correction.
   *
   *   out[c] = T_r( u*_c + coeff * G_c Delta^{-1}(scale * sum_t rhs_t) ),  c = 0,1,2,
   *
   * rounded ONCE per component from the unassembled sum, with no intermediate
   * pressure rank.  solve_sketched() + gradient + add/truncate truncates the
   * PRESSURE by its own energy first; the gradient then amplifies mode k by
   * ~k/h, i.e. exactly the high-frequency pressure content an energy truncation
   * of p discards.  The in-solver shadow check (DLRA_SHADOW_EVERY) measured that
   * at 1-26 % of the kept velocity's truncation error on real right-hand sides.
   *
   * Cheap because the MAC gradient is diagonal between spectral bases: it maps
   * the cell-centred DCT-II mode k onto the face-centred DST-I mode k,
   *   G c_k = g_k s_k   (k >= 1),   G c_0 = 0,
   * so in (DST-I on the face mode c, DCT-II on the others) coordinates every
   * exp-sum member of every RHS term is a DIAGONAL row scaling of that term's
   * DCT factors.  u*_c is rotated into the same coordinates once, the whole sum
   * is rounded there by round_tucker_sum to u*_c's rank, and the result is
   * rotated back with one GEMM per mode.  Uniform non-periodic grids only.
   *----------------------------------------------------------------------*/
  DenseMat face_sine[3];                 /* dense DST-I, only without fast transforms */
  std::vector<double> grad_diag[3];      /* g_k: G c_{j+1} = g[j] s_j, j = 0..n_k-2 */
  bool fused_ready = false;
  bool fused_fast = false;

  /* The MAC gradient (u_{i+1} - u_i)/h maps the orthonormal DCT-II vector of
   * frequency j+1 onto the orthonormal DST-I vector j of the faces times
   * g[j] = -(2/h) sin(pi (j+1) / (2n)) (test_fast_transforms checks it
   * against S G M^T).  The DST-I is applied by FFTW when available. */
  void init_fused() {
    const int nn[3] = {nx, ny, nz};
    const double hh[3] = {dx, dy, dz};
    fused_fast = FastR2R::available();
    for (int k = 0; k < 3; k++) {
      const int n = nn[k], m = n - 1;
      grad_diag[k].assign(m, 0.0);
      for (int j = 0; j < m; j++)
        grad_diag[k][j] = -(2.0 / hh[k]) * std::sin(M_PI * (j + 1) / (2.0 * n));
      if (!fused_fast) face_sine[k] = FastR2R::dense(R2RKind::DST1, m);
    }
    fused_ready = true;
  }

  const DCTMatrix& dct_dir(int k) const { return k == 0 ? dct_x : k == 1 ? dct_y : dct_z; }

  /* Spectral coordinates of the fused correction: DST-I on the face mode of
   * the component (face = true), DCT-II on the cell modes. */
  void spec_forward(int k, bool face, const DenseMat& U, DenseMat& A) const {
    if (!face) { A = dct_dir(k).forward(U); return; }
    if (fused_fast) FastR2R::forward(R2RKind::DST1, U, A);
    else DenseMat::gemm(face_sine[k], U, A);
  }
  void spec_backward(int k, bool face, const DenseMat& W, DenseMat& U) const {
    if (!face) { U = dct_dir(k).inverse(W); return; }
    if (fused_fast) FastR2R::backward(R2RKind::DST1, W, U);
    else DenseMat::gemm(face_sine[k], W, U, 1.0, 0.0, true, false);
  }

  /* The exp-sum members of p' = scale Delta^{-1} (sum_t rhs_t) in DCT
   * coordinates, one group per right-hand-side term (fh: their DCTs):
   *   p' = sum_t sum_l (-scale w_l) (C_t; E_l V_t0, E_l V_t1, E_l V_t2). */
  std::vector<TuckerSumGroup> pressure_groups(const std::vector<TuckerTensor3D>& fh,
                                              double scale) const {
    const int nn[3] = {nx, ny, nz};
    const std::vector<double>* ev[3] = {&sexp_x, &sexp_y, &sexp_z};
    std::vector<TuckerSumGroup> groups;
    groups.reserve(fh.size());
    for (const auto& f : fh) {
      TuckerSumGroup g = TuckerSumGroup::shared_core(f.core, f.r);
      for (int l = 0; l < sketch_L; l++) {
        DenseMat A[3] = {f.U[0], f.U[1], f.U[2]};
        for (int k = 0; k < 3; k++) {
          const double* e = ev[k]->data() + (size_t)l * nn[k];
          for (int j = 0; j < A[k].cols; j++)
            for (int i = 0; i < nn[k]; i++) A[k](i, j) *= e[i];
        }
        g.push(-scale * quad_sketch.weights[l], A[0], A[1], A[2]);
      }
      groups.push_back(std::move(g));
    }
    return groups;
  }

  /* The groups of component c's fused sum, u*_c + coeff G_c p', in its
   * spectral coordinates (DST-I on the face mode c, DCT-II elsewhere). */
  std::vector<TuckerSumGroup> fused_groups(int c, const std::vector<TuckerTensor3D>& fh,
                                           double scale, const TuckerTensor3D& us,
                                           double coeff) const {
    const int nn[3] = {nx, ny, nz};
    const std::vector<double>* ev[3] = {&sexp_x, &sexp_y, &sexp_z};
    std::vector<TuckerSumGroup> groups;
    {
      DenseMat A[3];
      { NProf np("corr  fused: sine/cosine transforms");
        for (int k = 0; k < 3; k++) spec_forward(k, k == c, us.U[k], A[k]);
      }
      TuckerSumGroup g = TuckerSumGroup::shared_core(us.core, us.r);
      g.push(1.0, A[0], A[1], A[2]);
      groups.push_back(std::move(g));
    }
    for (const auto& f : fh) {
      NProf npa("corr  fused: term assembly (exp-sum x gradient scalings)");
      TuckerSumGroup g = TuckerSumGroup::shared_core(f.core, f.r);
      for (int l = 0; l < sketch_L; l++) {
        DenseMat A[3];
        for (int k = 0; k < 3; k++) {
          const double* e = ev[k]->data() + (size_t)l * nn[k];
          const DenseMat& V = f.U[k];
          if (k == c) {                      /* drop DCT row 0, map row j+1 -> DST row j */
            A[k] = DenseMat(nn[k] - 1, V.cols);
            for (int a = 0; a < V.cols; a++)
              for (int j = 0; j + 1 < nn[k]; j++)
                A[k](j, a) = grad_diag[k][j] * e[j + 1] * V(j + 1, a);
          } else {
            A[k] = V;
            for (int a = 0; a < V.cols; a++)
              for (int i = 0; i < nn[k]; i++) A[k](i, a) *= e[i];
          }
        }
        g.push(coeff * (-scale) * quad_sketch.weights[l], A[0], A[1], A[2]);
      }
      groups.push_back(std::move(g));
    }
    return groups;
  }

  void correct_velocity_sketched(const TuckerTensor3D* terms, int n_terms, double scale,
                                 const TuckerTensor3D* const star[3], double coeff,
                                 TuckerTensor3D out[3], int oversampling = 20) {
    if (!fused_ready) init_fused();
    std::vector<TuckerTensor3D> fh;
    { NProf np("corr  fused: sine/cosine transforms");
      for (int t = 0; t < n_terms; t++)
        if (terms[t].r[0] > 0 && terms[t].r[1] > 0 && terms[t].r[2] > 0)
          fh.push_back(tucker_dct(terms[t]));
    }

    for (int c = 0; c < 3; c++) {
      const TuckerTensor3D& us = *star[c];
      std::vector<TuckerSumGroup> groups = fused_groups(c, fh, scale, us, coeff);
      const uint64_t seed = sketch_seed + 0x632BE59BD9B4E019ull * (sketch_calls++);
      RoundSite site(RoundProfile::FUSED);
      TuckerTensor3D R;
      { NProf np("corr  fused: rounding to rank r");
        R = round_tucker_sum(groups, us.r, oversampling, seed, fused_gap_tol);
      }
      NProf npb("corr  fused: sine/cosine transforms");
      for (int k = 0; k < 3; k++) {
        DenseMat B;
        spec_backward(k, k == c, R.U[k], B);
        R.U[k] = std::move(B);
        R.n[k] = us.n[k];
      }
      out[c] = std::move(R);
    }
  }


  /*------------------------------------------------------------------------
   * Pressure solve and fused velocity correction from ONE shared sketch.
   *
   * The four roundings of the corrector -- p' (rank s) and, per component,
   * u_c = u*_c + coeff G_c p' (rank of u*_c) -- sum the same exp-sum members
   * E_l (C_t; V_t0, V_t1, V_t2) in DCT coordinates; component c only maps
   * mode c by the diagonal gradient D_c (DCT-II row j+1 -> DST-I row j,
   * times g_j).  With the stacked factors S_m = [E_l V_tm]_{t,l} (n_m x 3 L r)
   * and Gaussian test matrices Omega_m (cell modes) and Omega~_c (face mode of
   * component c) common to the four targets, every N-sized product is taken
   * once per mode:
   *   W_m = S_m^T [Omega_m | D_m^T Omega~_m]                      one GEMM
   *   Y_k = S_k [Z_k^p | coeff Z_k^(c), c != k]                     one GEMM
   *   Y_c^(c) = coeff D_c Y_c^p  (+ the sketch of u*_c)               a row scaling
   * the Z being the N-independent core contractions of Khatri-Rao rows of the
   * W.  The exact projections use the same stacks, mode c of component c
   * through D_c^T Q_c.  Every target is on its own a Gaussian Khatri-Rao
   * range finder; sharing the test matrices only correlates the targets'
   * errors, which no bound uses.  A target that fails its width check is
   * redone by round_tucker_sum at twice the width.
   *----------------------------------------------------------------------*/
  void solve_and_correct_joint(const TuckerTensor3D* terms, int n_terms, double scale,
                               const int s[3], int os_p,
                               const TuckerTensor3D* const star[3], double coeff, int os_f,
                               TuckerTensor3D& p_out, TuckerTensor3D out[3]) {
    assert(sketch_L > 0 && "call init_sketch() first");
    std::vector<TuckerTensor3D> fh;
    { NProf np("corr  sine/cosine transforms");
      for (int t = 0; t < n_terms; t++)
        if (terms[t].r[0] > 0 && terms[t].r[1] > 0 && terms[t].r[2] > 0)
          fh.push_back(tucker_dct(terms[t]));
    }
    /* the stacked factor blocks are written once, directly from the DCT
     * factors (light groups: core and coefficients only); the full groups are
     * rebuilt only if a width check fails */
    std::vector<TuckerSumGroup> gp;
    std::vector<TuckerSumStack> st;
    { NProf np("corr  term assembly (exp-sum scalings)"); pressure_stacks(fh, scale, gp, st); }
    correct_joint_from_groups(gp, s, os_p, star, coeff, os_f, p_out, out, &st,
                              [&]() { return pressure_groups(fh, scale); });
  }

  /* pressure_groups without the per-term factor copies: groups carry the
   * cores and coefficients, the stacks S_k = [E_l V_tk]_l are filled directly. */
  void pressure_stacks(const std::vector<TuckerTensor3D>& fh, double scale,
                       std::vector<TuckerSumGroup>& groups, std::vector<TuckerSumStack>& st) const {
    const int nn[3] = {nx, ny, nz};
    const std::vector<double>* ev[3] = {&sexp_x, &sexp_y, &sexp_z};
    groups.clear(); groups.reserve(fh.size());
    for (const auto& f : fh) {
      TuckerSumGroup g = TuckerSumGroup::shared_core(f.core, f.r);
      for (int l = 0; l < sketch_L; l++) g.coef.push_back(-scale * quad_sketch.weights[l]);
      groups.push_back(std::move(g));
    }
    st.clear(); st.reserve(fh.size());
    for (size_t q = 0; q < fh.size(); q++) {
      const TuckerTensor3D& f = fh[q];
      const TuckerSumGroup& g = groups[q];
      if (g.r[0] == 0 || g.r[1] == 0 || g.r[2] == 0) continue;
      TuckerSumStack s;
      s.g = &g;
      for (int l = 0; l < sketch_L; l++) if (g.coef[l] != 0.0) s.act.push_back(l);
      if (s.act.empty()) continue;
      const int T = (int)s.act.size();
      for (int k = 0; k < 3; k++) {
        const int rk = g.r[k];
        s.S[k] = DenseMat(nn[k], T * rk);
        for (int tt = 0; tt < T; tt++) {
          const double* e = ev[k]->data() + (size_t)s.act[tt] * nn[k];
          for (int a = 0; a < rk; a++) {
            const double* src = f.U[k].data.data() + (size_t)a * nn[k];
            double* dst = s.S[k].data.data() + ((size_t)tt * rk + a) * nn[k];
            for (int i = 0; i < nn[k]; i++) dst[i] = e[i] * src[i];
          }
        }
        s.Ck[k] = DenseMat(g.r[k], g.r[(k == 0) ? 1 : 0] * g.r[(k == 2) ? 1 : 2]);
      }
      for (int c = 0; c < g.r[2]; c++)
        for (int b = 0; b < g.r[1]; b++)
          for (int a = 0; a < g.r[0]; a++) {
            const double v = g.core[a + g.r[0] * (b + g.r[1] * c)];
            s.Ck[0](a, b + g.r[1] * c) = v;
            s.Ck[1](b, a + g.r[0] * c) = v;
            s.Ck[2](c, a + g.r[0] * b) = v;
          }
      st.push_back(std::move(s));
    }
  }

  /*------------------------------------------------------------------------
   * Krylov corrector (since 2026-12-02; env DLRA_POISSON_SOLVER=krylov|hybrid).
   *
   * In the cosine basis A_k = -Delta_k is diagonal.  Per mode, an extended
   * Krylov space V_k = span{B_k, A_k^+ B_k, A_k B_k, (A_k^+)^2 B_k, ...} of j
   * blocks is built from B_k, the mode-k factors of the divergence terms, and
   * the Poisson problem is solved by Galerkin projection onto V_0 (x) V_1 (x) V_2
   * in the Ritz basis of T_k = V_k^T A_k V_k = W_k Theta_k W_k^T:
   *   plain   p' = -scale y x_k (V_k W_k),  y = f~ ./ (theta_a + theta_b + theta_c),
   *           one term with a dense d^3 core;
   *   hybrid  the same projected problem with the exponential sum applied to
   *           the projected Kronecker sum: 3L terms with the divergence cores
   *           (r^3) and factors V_k W_k e^{-alpha_l Theta_k} W_k^T V_k^T F_tk.
   * Both are rounded by correct_joint_from_groups with the stacks given in
   * V-coordinates (outer = V), so every N-sized product involves V_k once.
   * test_poisson_krylov measures the Galerkin accuracy on the solver's own
   * right-hand sides: 2 blocks reach relative residuals <= 2e-4, 3 blocks
   * <= 2e-6 (N = 64-512, Re = 1000).
   *----------------------------------------------------------------------*/
  /* Append the part of W not in span(V) to the orthonormal columns of V, with
   * matrix-matrix products only: columns normalized, two passes of block
   * Gram-Schmidt against V, then a rank-revealing eigen-decomposition of the
   * b x b Gram matrix (directions whose residual is below 1e-6 of their
   * original norm are dropped: far below the 1e-3 the solve needs), and a
   * second orthogonalization pass with a Cholesky QR to restore orthogonality
   * to round-off.  O(n b (d + b)) per block. */
  static void krylov_append_block(DenseMat& V, const DenseMat& W) {
    const int n = W.rows, b = W.cols, d = V.cols;
    if (b == 0 || d >= n) return;
    DenseMat Wp = W;
    for (int j = 0; j < b; j++) {
      double s = 0; for (int i = 0; i < n; i++) s += Wp(i, j) * Wp(i, j);
      s = std::sqrt(s); if (s > 0) for (int i = 0; i < n; i++) Wp(i, j) /= s;
    }
    auto project_out = [&](DenseMat& X) {
      if (d == 0) return;
      std::vector<double> H((size_t)d * X.cols);
      tsum_dgemm('T', 'N', d, X.cols, n, 1.0, V.ptr(), n, X.ptr(), n, 0.0, H.data(), d);
      tsum_dgemm('N', 'N', n, X.cols, d, -1.0, V.ptr(), n, H.data(), d, 1.0, X.ptr(), n);
    };
    project_out(Wp);
    /* Gram eigen-decomposition: kept directions Q = Wp E Lambda^{-1/2} */
    DenseMat G(b, b);
    tsum_dgemm('T', 'N', b, b, n, 1.0, Wp.ptr(), n, Wp.ptr(), n, 0.0, G.ptr(), b);
    std::vector<double> ev(b);
    int lwork = -1, info; double q; const char jv = 'V', up = 'U';
    dsyev_(&jv, &up, &b, G.ptr(), &b, ev.data(), &q, &lwork, &info);
    lwork = std::max(1, (int)q); std::vector<double> work(lwork);
    dsyev_(&jv, &up, &b, G.ptr(), &b, ev.data(), work.data(), &lwork, &info);
    std::vector<int> kept;
    for (int j = b - 1; j >= 0 && (int)kept.size() < n - d; j--) if (ev[j] > 1e-12) kept.push_back(j);
    const int keep = (int)kept.size();
    if (keep == 0) return;
    DenseMat E(b, keep);
    for (int t = 0; t < keep; t++) {
      const double s = 1.0 / std::sqrt(ev[kept[t]]);
      for (int i = 0; i < b; i++) E(i, t) = G(i, kept[t]) * s;
    }
    DenseMat Q(n, keep);
    tsum_dgemm('N', 'N', n, keep, b, 1.0, Wp.ptr(), n, E.ptr(), b, 0.0, Q.ptr(), n);
    /* second pass: against V, then Cholesky QR (Q^T Q = R^T R, Q <- Q R^{-1}) */
    project_out(Q);
    DenseMat C(keep, keep);
    tsum_dgemm('T', 'N', keep, keep, n, 1.0, Q.ptr(), n, Q.ptr(), n, 0.0, C.ptr(), keep);
    const char U = 'U', Rs = 'R', Nt = 'N', Nd = 'N';
    dpotrf_(&U, &keep, C.ptr(), &keep, &info);
    if (info == 0) {
      const double one = 1.0;
      dtrsm_(&Rs, &U, &Nt, &Nd, &n, &keep, &one, C.ptr(), &keep, Q.ptr(), &n);
    } else {                                             /* fall back to Householder */
      DenseMat Qo, R; Q.qr(Qo, R); Q = std::move(Qo);
    }
    DenseMat Vn(n, d + Q.cols);
    std::copy(V.data.begin(), V.data.end(), Vn.data.begin());
    std::copy(Q.data.begin(), Q.data.end(), Vn.data.begin() + (size_t)n * d);
    V = std::move(Vn);
  }

  /* V_k (n_k x d_k orthonormal), Ritz vectors W_k (d_k x d_k) and values th_k */
  void krylov_bases(const std::vector<TuckerTensor3D>& fh, int blocks, DenseMat V[3],
                    DenseMat Wr[3], std::vector<double> th[3]) const {
    const int nn[3] = {nx, ny, nz};
    const std::vector<double>* lam[3] = {&lam_x, &lam_y, &lam_z};
    for (int k = 0; k < 3; k++) {
      const int n = nn[k];
      std::vector<double> a(n);
      for (int i = 0; i < n; i++) a[i] = std::fabs((*lam[k])[i]);
      auto apply = [&](const DenseMat& X, bool inverse) {
        DenseMat Y = X;
        for (int c = 0; c < X.cols; c++)
          for (int i = 0; i < n; i++)
            Y(i, c) = inverse ? (a[i] > 1e-12 ? X(i, c) / a[i] : 0.0) : X(i, c) * a[i];
        return Y;
      };
      int cols = 0; for (const auto& f : fh) cols += f.r[k];
      DenseMat B0(n, cols); int off = 0;
      for (const auto& f : fh) {
        std::copy(f.U[k].data.begin(), f.U[k].data.end(), B0.data.begin() + (size_t)off * n);
        off += f.r[k];
      }
      V[k] = DenseMat(n, 0);
      if (blocks <= 0) {                                /* identity basis (tests) */
        V[k] = DenseMat(n, n);
        for (int i = 0; i < n; i++) V[k](i, i) = 1.0;
      } else {
        krylov_append_block(V[k], B0);
      }
      auto last = [&](int from) {
        DenseMat L(n, V[k].cols - from);
        std::copy(V[k].data.begin() + (size_t)from * n, V[k].data.end(), L.data.begin());
        return L;
      };
      DenseMat lastInv = last(0), lastPos = lastInv;
      for (int blk = 1; blk < blocks && blocks > 0; blk++) {
        const int from = V[k].cols;
        if (blk % 2 == 1) { krylov_append_block(V[k], apply(lastInv, true));  lastInv = last(from); }
        else              { krylov_append_block(V[k], apply(lastPos, false)); lastPos = last(from); }
        if (V[k].cols == from) break;
      }
      const int d = V[k].cols;
      DenseMat AV = apply(V[k], false);
      Wr[k] = DenseMat(d, d);
      tsum_dgemm('T', 'N', d, d, n, 1.0, V[k].ptr(), n, AV.ptr(), n, 0.0, Wr[k].ptr(), d);
      th[k].assign(d, 0.0);
      int lwork = -1, info; double q; const char jv = 'V', up = 'U';
      dsyev_(&jv, &up, &d, Wr[k].ptr(), &d, th[k].data(), &q, &lwork, &info);
      lwork = std::max(1, (int)q); std::vector<double> work(lwork);
      dsyev_(&jv, &up, &d, Wr[k].ptr(), &d, th[k].data(), work.data(), &lwork, &info);
      for (double& x : th[k]) x = std::max(0.0, x);
    }
  }

  void solve_and_correct_krylov(const TuckerTensor3D* terms, int n_terms, double scale,
                                const int s[3], int os_p,
                                const TuckerTensor3D* const star[3], double coeff, int os_f,
                                TuckerTensor3D& p_out, TuckerTensor3D out[3],
                                int blocks, bool hybrid) {
    std::vector<TuckerTensor3D> fh;
    { NProf np("corr  sine/cosine transforms");
      for (int t = 0; t < n_terms; t++)
        if (terms[t].r[0] > 0 && terms[t].r[1] > 0 && terms[t].r[2] > 0)
          fh.push_back(tucker_dct(terms[t]));
    }
    DenseMat V[3], Wr[3];
    std::vector<double> th[3];
    { NProf np("corr  Krylov basis"); krylov_bases(fh, blocks, V, Wr, th); }
    std::vector<TuckerSumGroup> gp;
    std::vector<TuckerSumStack> st;
    {
      NProf np("corr  Krylov Galerkin (projection, small solve)");
      const int nn[3] = {nx, ny, nz};
      const int d[3] = {V[0].cols, V[1].cols, V[2].cols};
      /* RHS factors in Ritz coordinates: M_tk = W_k^T V_k^T F_tk */
      std::vector<std::array<DenseMat, 3>> M(fh.size());
      for (size_t t = 0; t < fh.size(); t++)
        for (int k = 0; k < 3; k++) {
          DenseMat VtF(d[k], fh[t].r[k]);
          tsum_dgemm('T', 'N', d[k], fh[t].r[k], nn[k], 1.0, V[k].ptr(), nn[k], fh[t].U[k].ptr(),
                     nn[k], 0.0, VtF.ptr(), d[k]);
          M[t][k] = DenseMat(d[k], fh[t].r[k]);
          tsum_dgemm('T', 'N', d[k], fh[t].r[k], d[k], 1.0, Wr[k].ptr(), d[k], VtF.ptr(), d[k],
                     0.0, M[t][k].ptr(), d[k]);
        }
      if (hybrid) {
        /* the grid's exponential sum, applied to the Ritz values (a fit to the
         * Ritz range was tried and needs more terms: the space reaches 0.94 of
         * the grid's largest eigenvalue, and the constant mode mixed into the
         * basis creates Ritz values near zero) */
        const ExpSumQuadrature& qr = quad_sketch;
        const int Lr = qr.L;
        gp.reserve(fh.size());
        for (const auto& f : fh) {
          TuckerSumGroup g = TuckerSumGroup::shared_core(f.core, f.r);
          for (int l = 0; l < Lr; l++) g.coef.push_back(-scale * qr.weights[l]);
          gp.push_back(std::move(g));
        }
        st.reserve(fh.size());
        for (size_t t = 0; t < fh.size(); t++) {
          TuckerSumStack sk;
          sk.g = &gp[t];
          for (int l = 0; l < Lr; l++) sk.act.push_back(l);
          for (int k = 0; k < 3; k++) {
            const int rk = fh[t].r[k];
            DenseMat E(d[k], Lr * rk);                     /* [e^{-alpha_l Theta} M_tk]_l */
            for (int l = 0; l < Lr; l++)
              for (int a = 0; a < rk; a++)
                for (int i = 0; i < d[k]; i++)
                  E(i, l * rk + a) = std::exp(-qr.alphas[l] * th[k][i]) * M[t][k](i, a);
            sk.S[k] = DenseMat(d[k], Lr * rk);             /* back to V-coordinates */
            tsum_dgemm('N', 'N', d[k], Lr * rk, d[k], 1.0, Wr[k].ptr(), d[k], E.ptr(), d[k],
                       0.0, sk.S[k].ptr(), d[k]);
          }
          tucker_sum_stack_unfold(sk);
          sk.outer = V;
          st.push_back(std::move(sk));
        }
      } else {
        /* f~ = sum_t C_t x_k M_tk, then y = -scale f~ ./ (theta sum) */
        std::vector<double> y((size_t)d[0] * d[1] * d[2], 0.0), T1, T2;
        for (size_t t = 0; t < fh.size(); t++) {
          const int* r = fh[t].r;
          T1.assign((size_t)d[0] * r[1] * r[2], 0.0);
          tsum_dgemm('N', 'N', d[0], r[1] * r[2], r[0], 1.0, M[t][0].ptr(), d[0], fh[t].core.data(),
                     r[0], 0.0, T1.data(), d[0]);
          T2.assign((size_t)d[0] * d[1] * r[2], 0.0);
          for (int c = 0; c < r[2]; c++)
            tsum_dgemm('N', 'T', d[0], d[1], r[1], 1.0, T1.data() + (size_t)c * d[0] * r[1], d[0],
                       M[t][1].ptr(), d[1], 0.0, T2.data() + (size_t)c * d[0] * d[1], d[0]);
          tsum_dgemm('N', 'T', d[0] * d[1], d[2], r[2], 1.0, T2.data(), d[0] * d[1], M[t][2].ptr(),
                     d[2], 1.0, y.data(), d[0] * d[1]);
        }
        const double thmax = th[0].back() + th[1].back() + th[2].back();
        for (int c = 0; c < d[2]; c++)
          for (int b = 0; b < d[1]; b++)
            for (int a = 0; a < d[0]; a++) {
              const double den = th[0][a] + th[1][b] + th[2][c];
              double& v = y[a + (size_t)d[0] * (b + (size_t)d[1] * c)];
              v = (den > 1e-13 * thmax) ? -scale * v / den : 0.0;
            }
        gp.push_back(TuckerSumGroup::shared_core(y, d));
        gp[0].coef.push_back(1.0);
        TuckerSumStack sk;
        sk.g = &gp[0];
        sk.act.push_back(0);
        for (int k = 0; k < 3; k++) sk.S[k] = Wr[k];
        tucker_sum_stack_unfold(sk);
        sk.outer = V;
        st.push_back(std::move(sk));
      }
    }
    correct_joint_from_groups(gp, s, os_p, star, coeff, os_f, p_out, out, &st);
  }

  /* The groups of component c's sum u*_c + coeff G_c p' for any p' given by
   * plain groups gp in DCT coordinates (mode c mapped by the diagonal
   * gradient, DCT-II row j+1 -> DST-I row j); the fallback of the joint
   * rounding. */
  std::vector<TuckerSumGroup> face_groups(int c, const std::vector<TuckerSumGroup>& gp,
                                          const TuckerTensor3D& us, double coeff) const {
    const int nn[3] = {nx, ny, nz};
    std::vector<TuckerSumGroup> groups;
    {
      DenseMat A[3];
      for (int k = 0; k < 3; k++) spec_forward(k, k == c, us.U[k], A[k]);
      TuckerSumGroup g = TuckerSumGroup::shared_core(us.core, us.r);
      g.push(1.0, A[0], A[1], A[2]);
      groups.push_back(std::move(g));
    }
    for (const auto& g0 : gp) {
      TuckerSumGroup g = TuckerSumGroup::shared_core(g0.core, g0.r);
      for (int t = 0; t < g0.size(); t++) {
        const DenseMat& V = g0.A[c][t];
        DenseMat Ac(nn[c] - 1, V.cols);
        for (int a = 0; a < V.cols; a++)
          for (int j = 0; j + 1 < nn[c]; j++) Ac(j, a) = grad_diag[c][j] * V(j + 1, a);
        DenseMat A[3] = {g0.A[0][t], g0.A[1][t], g0.A[2][t]};
        A[c] = std::move(Ac);
        g.push(coeff * g0.coef[t], A[0], A[1], A[2]);
      }
      groups.push_back(std::move(g));
    }
    return groups;
  }

  /* The joint rounding of p' (rank s) and u_c = u*_c + coeff G_c p' (rank of
   * u*_c), c = 0, 1, 2, for p' given as plain Tucker-sum groups gp in DCT
   * coordinates: the exponential-sum members (solve_and_correct_joint) or
   * any other representation, e.g. a Galerkin solution. */
  void correct_joint_from_groups(const std::vector<TuckerSumGroup>& gp, const int s[3], int os_p,
                                 const TuckerTensor3D* const star[3], double coeff, int os_f,
                                 TuckerTensor3D& p_out, TuckerTensor3D out[3],
                                 const std::vector<TuckerSumStack>* st_pre = nullptr,
                                 const std::function<std::vector<TuckerSumGroup>()>& full_groups = nullptr,
                                 const DenseMat* outer = nullptr) {
    /* outer (optional, one n_k x d_k matrix per mode): the plain stacks are
     * given in a d-dimensional basis, the true factors being outer[k] * S_k.
     * Every product with an N-sized object then goes through outer[k] once
     * per mode (the Krylov corrector); without it the stacks are N-sized. */
    if (!fused_ready) init_fused();
    const int nn[3] = {nx, ny, nz};
    const int PR = 8;                                   /* probes of the width check */
    RoundSite site(RoundProfile::FUSED);
    RoundProfile& rp = g_round_profile();
    if (rp.enabled) rp.calls[RoundProfile::FUSED]++;

    /* 1. u*_c in its spectral coordinates */
    std::vector<TuckerSumGroup> gu[3];
    { NProf np("corr  sine/cosine transforms");
      for (int c = 0; c < 3; c++) {
        DenseMat A[3];
        for (int k = 0; k < 3; k++) spec_forward(k, k == c, star[c]->U[k], A[k]);
        gu[c].push_back(TuckerSumGroup::shared_core(star[c]->core, star[c]->r));
        gu[c][0].push(1.0, A[0], A[1], A[2]);
      }
    }
    std::vector<TuckerSumStack> st_local, su[3];
    { NProf np("corr  term assembly (exp-sum scalings)");
      if (!st_pre) st_local = tucker_sum_stacks(gp);
      for (int c = 0; c < 3; c++) su[c] = tucker_sum_stacks(gu[c]);
    }
    const std::vector<TuckerSumStack>& st = st_pre ? *st_pre : st_local;
    if (!outer && !st.empty()) outer = st[0].outer;     /* factored stacks (Krylov) */
    /* full groups for the fallback roundings (light groups carry no factors) */
    std::vector<TuckerSumGroup> g_full;
    auto groups_with_factors = [&]() -> const std::vector<TuckerSumGroup>& {
      const bool light = !gp.empty() && gp[0].size() > 0 && gp[0].A[0].empty();
      if (!light) return gp;
      if (g_full.empty() && full_groups) g_full = full_groups();
      return g_full;
    };

    /* 2. widths: lP[k] for p', lF[c][k] for component c, lp[k] for the plain
     * block of mode k (p' and component k, which shares it through D_k) */
    int dim[3][3], lP[3], lF[3][3], lp[3];
    for (int c = 0; c < 3; c++)
      for (int k = 0; k < 3; k++) {
        dim[c][k] = nn[k] - (k == c ? 1 : 0);
        lF[c][k] = std::max(1, std::min(star[c]->r[k] + os_f, dim[c][k]));
      }
    for (int k = 0; k < 3; k++) {
      lP[k] = std::max(1, std::min(s[k] + os_p, nn[k]));
      lp[k] = std::max(lP[k], lF[k][k]);
    }
    int Lw[3] = {0, 0, 0}, Lf[3] = {0, 0, 0};          /* range columns of Omega_m, Omega~_c */
    for (int k = 0; k < 3; k++)
      for (int m = 0; m < 3; m++) if (m != k) Lw[m] = std::max(Lw[m], lp[k]);
    for (int c = 0; c < 3; c++)
      for (int k = 0; k < 3; k++) {
        if (k == c) continue;
        Lf[c] = std::max(Lf[c], lF[c][k]);
        const int j = 3 - c - k;                        /* the plain test mode */
        Lw[j] = std::max(Lw[j], lF[c][k]);
      }

    TuckerTensor3D Tp, Tc[3];
    DenseMat YP[3], Yall_c[3][3];   /* sketches, range columns then PR probes */
    {
      NProf np("corr  joint rounding: sketch (shared by p', u, v, w)");
      RoundPhaseTimer pt(RoundProfile::SKETCH);
      /* test matrices, probes in the last PR columns */
      const uint64_t seed = sketch_seed + 0x632BE59BD9B4E019ull * (sketch_calls++);
      DenseMat Om[3], Of[3], Oc[3];                     /* Omega_m, Omega~_m, [Omega_m | D_m^T Omega~_m] */
      for (int m = 0; m < 3; m++) {
        std::mt19937_64 gen(seed + 0x9E3779B97F4A7C15ull * (uint64_t)(m + 1));
        std::normal_distribution<double> nd(0.0, 1.0);
        Om[m] = DenseMat(nn[m], Lw[m] + PR);
        Of[m] = DenseMat(nn[m] - 1, Lf[m] + PR);
        for (double& x : Om[m].data) x = nd(gen);
        for (double& x : Of[m].data) x = nd(gen);
        const int wc = Lw[m] + PR + Lf[m] + PR;
        Oc[m] = DenseMat(nn[m], wc);
        std::copy(Om[m].data.begin(), Om[m].data.end(), Oc[m].data.begin());
        for (int j = 0; j < Lf[m] + PR; j++) {
          double* col = Oc[m].ptr() + (size_t)(Lw[m] + PR + j) * nn[m];
          col[0] = 0.0;
          for (int i = 1; i < nn[m]; i++) col[i] = grad_diag[m][i - 1] * Of[m](i - 1, j);
        }
      }
      /* W_m per stack: S_m^T [Omega_m | D_m^T Omega~_m] */
      std::vector<std::vector<double>> W(3 * st.size());   /* W[3 q + m] */
      DenseMat Go[3];                                       /* outer[m]^T Oc_m */
      if (outer)
        for (int m = 0; m < 3; m++) {
          Go[m] = DenseMat(outer[m].cols, Oc[m].cols);
          tsum_dgemm('T', 'N', outer[m].cols, Oc[m].cols, nn[m], 1.0, outer[m].ptr(), nn[m],
                     Oc[m].ptr(), nn[m], 0.0, Go[m].ptr(), outer[m].cols);
        }
      for (size_t q = 0; q < st.size(); q++)
        for (int m = 0; m < 3; m++) {
          const int Tr = (int)st[q].act.size() * st[q].g->r[m];
          const int sr = st[q].S[m].rows;
          const DenseMat& R = outer ? Go[m] : Oc[m];
          W[3 * q + m].resize((size_t)Tr * Oc[m].cols);
          tsum_dgemm('T', 'N', Tr, Oc[m].cols, sr, 1.0, st[q].S[m].ptr(), sr,
                     R.ptr(), sr, 0.0, W[3 * q + m].data(), Tr);
        }
      /* column of W_m used by column j of a sketch of width l (+ PR probes) */
      auto plain_col = [&](int m, int l, int j) { return j < l ? j : Lw[m] + (j - l); };
      auto face_col = [&](int m, int l, int j) {
        return Lw[m] + PR + (j < l ? j : Lf[m] + (j - l));
      };
      for (int k = 0; k < 3; k++) {
        const int m1 = (k == 0) ? 1 : 0, m2 = (k == 2) ? 1 : 2;
        /* blocks: plain (p' and component k), then components m1 and m2 */
        std::vector<int> map1, map2;
        std::vector<double> cf;
        int off[3] = {0, 0, 0}, wid[3];
        const int bc[3] = {-1, m1, m2};
        for (int b = 0; b < 3; b++) {
          const int c = bc[b];
          const int l = (c < 0) ? lp[k] : lF[c][k];
          wid[b] = l + PR;
          off[b] = (int)map1.size();
          for (int j = 0; j < wid[b]; j++) {
            map1.push_back(c == m1 ? face_col(m1, l, j) : plain_col(m1, l, j));
            map2.push_back(c == m2 ? face_col(m2, l, j) : plain_col(m2, l, j));
            cf.push_back(c < 0 ? 1.0 : coeff);
          }
        }
        const int wt = (int)map1.size();
        const int sk = outer ? outer[k].cols : nn[k];    /* rows of the stacks */
        DenseMat Ys(sk, wt);
        std::vector<double> KR, Tall, Zs;
        for (size_t q = 0; q < st.size(); q++) {
          const TuckerSumStack& sq = st[q];
          const TuckerSumGroup& g = *sq.g;
          const int T = (int)sq.act.size();
          const int rk = g.r[k], ra = g.r[m1], rb = g.r[m2];
          const double* W1 = W[3 * q + m1].data();
          const double* W2 = W[3 * q + m2].data();
          const int chunk = std::max(1, std::min(T, (int)(4000000 / std::max(1, ra * rb * wt))));
          for (int t0 = 0; t0 < T; t0 += chunk) {
            const int tc = std::min(chunk, T - t0);
            KR.resize((size_t)ra * rb * tc * wt);
            for (int tt = 0; tt < tc; tt++) {
              const int t = t0 + tt;
              for (int j = 0; j < wt; j++) {
                double* kr = KR.data() + ((size_t)tt * wt + j) * ra * rb;
                const double* w1 = W1 + (size_t)map1[j] * T * ra + (size_t)t * ra;
                const double* w2 = W2 + (size_t)map2[j] * T * rb + (size_t)t * rb;
                for (int b = 0; b < rb; b++) {
                  const double v2 = w2[b];
                  for (int a = 0; a < ra; a++) kr[a + ra * b] = w1[a] * v2;
                }
              }
            }
            Tall.resize((size_t)rk * tc * wt);
            tsum_dgemm('N', 'N', rk, tc * wt, ra * rb, 1.0, sq.Ck[k].ptr(), rk, KR.data(), ra * rb,
                       0.0, Tall.data(), rk);
            Zs.resize((size_t)tc * rk * wt);
            for (int tt = 0; tt < tc; tt++) {
              const double ct = g.coef[sq.act[t0 + tt]];
              for (int j = 0; j < wt; j++)
                for (int i = 0; i < rk; i++)
                  Zs[(size_t)j * tc * rk + (size_t)tt * rk + i] =
                      ct * cf[j] * Tall[((size_t)tt * wt + j) * rk + i];
            }
            tsum_dgemm('N', 'N', sk, wt, tc * rk, 1.0, sq.S[k].ptr() + (size_t)t0 * rk * sk,
                       sk, Zs.data(), tc * rk, 1.0, Ys.ptr(), sk);
          }
        }
        DenseMat Y;
        if (outer) {
          Y = DenseMat(nn[k], wt);
          tsum_dgemm('N', 'N', nn[k], wt, sk, 1.0, outer[k].ptr(), nn[k], Ys.ptr(), sk, 0.0,
                     Y.ptr(), nn[k]);
        } else {
          Y = std::move(Ys);
        }
        /* p': the first lP[k] plain columns and the plain probes */
        YP[k] = DenseMat(nn[k], lP[k] + PR);
        for (int j = 0; j < lP[k] + PR; j++) {
          const int src = off[0] + (j < lP[k] ? j : lp[k] + (j - lP[k]));
          std::copy(Y.ptr() + (size_t)src * nn[k], Y.ptr() + (size_t)(src + 1) * nn[k],
                    YP[k].ptr() + (size_t)j * nn[k]);
        }
        /* component k: coeff D_k times the plain block */
        {
          const int l = lF[k][k];
          DenseMat& Yk = Yall_c[k][k];
          Yk = DenseMat(nn[k] - 1, l + PR);
          for (int j = 0; j < l + PR; j++) {
            const double* src = Y.ptr() + (size_t)(off[0] + (j < l ? j : lp[k] + (j - l))) * nn[k];
            double* dst = Yk.ptr() + (size_t)j * (nn[k] - 1);
            for (int i = 0; i + 1 < nn[k]; i++) dst[i] = coeff * grad_diag[k][i] * src[i + 1];
          }
        }
        /* components m1, m2: their blocks */
        for (int b = 1; b < 3; b++) {
          DenseMat& Yb = Yall_c[bc[b]][k];
          Yb = DenseMat(nn[k], wid[b]);
          std::copy(Y.ptr() + (size_t)off[b] * nn[k], Y.ptr() + (size_t)(off[b] + wid[b]) * nn[k],
                    Yb.data.begin());
        }
      }
      /* + the sketch of u*_c with the same test columns */
      for (int c = 0; c < 3; c++)
        for (int k = 0; k < 3; k++) {
          const int m1 = (k == 0) ? 1 : 0, m2 = (k == 2) ? 1 : 2;
          const int l = lF[c][k];
          auto sel = [&](int m) {
            const bool face = (m == c);
            const DenseMat& O = face ? Of[m] : Om[m];
            const int Lr = face ? Lf[m] : Lw[m];
            DenseMat S(O.rows, l + PR);
            for (int j = 0; j < l + PR; j++) {
              const int src = j < l ? j : Lr + (j - l);
              std::copy(O.ptr() + (size_t)src * O.rows, O.ptr() + (size_t)(src + 1) * O.rows,
                        S.ptr() + (size_t)j * O.rows);
            }
            return S;
          };
          const DenseMat Yu = tucker_sum_sketch_mode(su[c], k, dim[c][k], sel(m1), sel(m2));
          for (size_t i = 0; i < Yu.data.size(); i++) Yall_c[c][k].data[i] += Yu.data[i];
        }
    }

    /* 3. ranges, exact projections, width checks, truncations */
    TuckerTensor3D Rp, Rc[3];
    {
      NProf np3("corr  joint rounding: QR, projection, check, truncation");
      double estP[3] = {0, 0, 0}, estC[3][3] = {{0}};
      for (int k = 0; k < 3; k++) {
        Tp.n[k] = nn[k];
        estP[k] = tucker_sum_range(YP[k], lP[k], lP[k] < nn[k] ? PR : 0, Tp.U[k]);
        Tp.r[k] = Tp.U[k].cols;
      }
      for (int c = 0; c < 3; c++)
        for (int k = 0; k < 3; k++) {
          Tc[c].n[k] = dim[c][k];
          estC[c][k] = tucker_sum_range(Yall_c[c][k], lF[c][k],
                                        lF[c][k] < dim[c][k] ? PR : 0, Tc[c].U[k]);
          Tc[c].r[k] = Tc[c].U[k].cols;
        }
      {
        RoundPhaseTimer pt(RoundProfile::PROJECT);
        /* the plain stacks, through outer[k]^T B_k when they are d-dimensional */
        auto proj_st = [&](TuckerTensor3D& T, double alpha) {
          tucker_sum_project_onto(st, T, alpha);          /* handles factored stacks */
        };
        Tp.core.assign((size_t)Tp.r[0] * Tp.r[1] * Tp.r[2], 0.0);
        proj_st(Tp, 1.0);
        for (int c = 0; c < 3; c++) {
          TuckerTensor3D B = Tc[c];
          B.U[c] = DenseMat(nn[c], Tc[c].r[c]);            /* D_c^T Q_c */
          for (int a = 0; a < Tc[c].r[c]; a++) {
            B.U[c](0, a) = 0.0;
            for (int i = 1; i < nn[c]; i++) B.U[c](i, a) = grad_diag[c][i - 1] * Tc[c].U[c](i - 1, a);
          }
          B.core.assign((size_t)B.r[0] * B.r[1] * B.r[2], 0.0);
          proj_st(B, coeff);
          Tc[c].core = std::move(B.core);
          tucker_sum_project_onto(su[c], Tc[c]);
        }
      }
      auto too_narrow = [&](const TuckerTensor3D& T, const int ranks[3], const double est[3],
                            double gap) {
        RoundPhaseTimer pt(RoundProfile::GUARD);
        std::vector<double> ev[3];
        for (int k = 0; k < 3; k++) core_mode_gram_eig(T.core, T.r, k, ev[k], nullptr);
        return sketch_too_narrow_sq(T, ev, ranks, est, gap);
      };
      const uint64_t rseed = sketch_seed + 0x632BE59BD9B4E019ull * (sketch_calls++) + 0xA5A5A5A5ull;
      static const bool dbg_fb = std::getenv("DLRA_DEBUG_FALLBACK") != nullptr;
      if (dbg_fb) {
        for (int q = 0; q < 4; q++) {
          const TuckerTensor3D& T = q == 0 ? Tp : Tc[q - 1];
          const double* e = q == 0 ? estP : estC[q - 1];
          const int* rr = q == 0 ? s : star[q - 1]->r;
          std::vector<double> ev[3];
          for (int k = 0; k < 3; k++) core_mode_gram_eig(T.core, T.r, k, ev[k], nullptr);
          std::printf("  [fallback check] target %c:", "puvw"[q]);
          for (int k = 0; k < 3; k++) {
            double tail = 0; for (size_t j = rr[k]; j < ev[k].size(); j++) tail += ev[k][j];
            std::printf("  mode %d est %.2e tail %.2e", k, e[k], std::sqrt(tail));
          }
          std::printf("\n");
        }
      }
      /* No width check for p' (since 2026-12-02): it is added to p and the sum
       * is truncated straight back to rank r, which discards far more than a
       * rank-2r rounding of p' can miss; a retry at twice the width costs ~8x
       * the projection and was the only one triggered at r = 24 (6 % of the
       * corrections with the Krylov solve, 1 % with the full exponential sum). */
      if (false && too_narrow(Tp, s, estP, 1.0)) {
        if (rp.enabled) rp.retries[RoundProfile::FUSED]++;
        const int os2 = std::max(s[0], std::max(s[1], s[2])) + 2 * os_p;
        if (outer) Rp = round_tucker_sum_stacks(st, nn, s, os2, rseed, 1.0);
        else Rp = round_tucker_sum(groups_with_factors(), s, os2, rseed, 1.0);
      } else {
        RoundPhaseTimer pt(RoundProfile::TRUNC);
        Rp = truncate_small_core_gram(Tp, s, nullptr);
      }
      for (int c = 0; c < 3; c++) {
        const int* rc = star[c]->r;
        if (too_narrow(Tc[c], rc, estC[c], fused_gap_tol)) {
          if (rp.enabled) rp.retries[RoundProfile::FUSED]++;
          const int os2 = std::max(rc[0], std::max(rc[1], rc[2])) + 2 * os_f;
          const bool power = round_retry_power();
          /* the sum of target c on its own */
          DenseMat oc[3];
          std::vector<TuckerSumGroup> gc, groups;
          std::vector<TuckerSumStack> stc;
          if (power) {
            /* projected power steps on the joint projection of target c, at
             * the same width, re-checked against the probe sketches of the
             * joint pass (at most two steps, as in round_tucker_sum_stacks), on
             * the stacks of the joint rounding themselves, with mode c mapped
             * by the gradient and the coefficients times coeff on the fly
             * (StackMap), plus the u*_c stack: the power steps neither form nor
             * copy N-sized term factors (2026-12-15; before, the retry formed
             * them three times, which doubled the peak memory of such a step) */
            const StackMap map{c, grad_diag[c].data(), coeff};
            TuckerTensor3D T = std::move(Tc[c]);
            double e[3] = {estC[c][0], estC[c][1], estC[c][2]};
            DenseMat Ypc[3];
            for (int k = 0; k < 3; k++) {
              const DenseMat& Ya = Yall_c[c][k];
              const int pr = lF[c][k] < dim[c][k] ? PR : 0;
              assert(Ya.rows == dim[c][k] && Ya.cols >= lF[c][k] + pr);
              Ypc[k] = DenseMat(Ya.rows, pr);
              std::copy(Ya.data.begin() + (size_t)Ya.rows * lF[c][k],
                        Ya.data.begin() + (size_t)Ya.rows * (lF[c][k] + pr), Ypc[k].data.begin());
            }
            tucker_sum_power_step(st, T, Ypc, e, &map, &su[c]);
            if (too_narrow(T, rc, e, fused_gap_tol)) {
              if (rp.enabled) rp.retries[RoundProfile::FUSED]++;
              tucker_sum_power_step(st, T, Ypc, e, &map, &su[c]);
            }
            RoundPhaseTimer pt(RoundProfile::TRUNC);
            Rc[c] = truncate_small_core_gram(T, rc, nullptr);
            continue;
          }
          /* DLRA_ROUND_RETRY=double (runs before 2026-12-13): a fresh sketch of
           * twice the width, on the mapped factors */
          if (outer) {
            /* factored stacks with mode c mapped by the gradient and the
             * coefficients times coeff, plus the u*_c stack: the retry never
             * forms N-sized term factors */
            for (int k = 0; k < 3; k++) {
              if (k != c) { oc[k] = outer[k]; continue; }
              oc[k] = DenseMat(nn[k] - 1, outer[k].cols);
              for (int a = 0; a < outer[k].cols; a++)
                for (int i = 0; i + 1 < nn[k]; i++) oc[k](i, a) = grad_diag[k][i] * outer[k](i + 1, a);
            }
            gc.reserve(st.size());
            for (const auto& sq : st) {
              TuckerSumGroup h = TuckerSumGroup::shared_core(sq.g->core, sq.g->r);
              h.coef = sq.g->coef;
              for (double& x : h.coef) x *= coeff;
              gc.push_back(std::move(h));
            }
            stc.reserve(st.size() + su[c].size());
            for (size_t q = 0; q < st.size(); q++) {
              TuckerSumStack sc = st[q];
              sc.g = &gc[q];
              sc.outer = oc;
              stc.push_back(std::move(sc));
            }
            for (const auto& s0 : su[c]) stc.push_back(s0);
          } else {
            groups = face_groups(c, groups_with_factors(), *star[c], coeff);
          }
          if (outer) {
            Rc[c] = round_tucker_sum_stacks(stc, dim[c], rc, os2, rseed + (uint64_t)(c + 1),
                                            fused_gap_tol);
          } else {
            Rc[c] = round_tucker_sum(groups, rc, os2, rseed + (uint64_t)(c + 1), fused_gap_tol);
          }
        } else {
          RoundPhaseTimer pt(RoundProfile::TRUNC);
          Rc[c] = truncate_small_core_gram(Tc[c], rc, nullptr);
        }
      }
    }

    /* 4. back to physical coordinates */
    NProf npb("corr  sine/cosine transforms");
    p_out = tucker_idct(Rp);
    for (int c = 0; c < 3; c++) {
      for (int k = 0; k < 3; k++) {
        DenseMat B;
        spec_backward(k, k == c, Rc[c].U[k], B);
        Rc[c].U[k] = std::move(B);
        Rc[c].n[k] = star[c]->n[k];
      }
      out[c] = std::move(Rc[c]);
    }
  }

  /*------------------------------------------------------------------------
   * Full Poisson solve via DCT (for validation).
   *
   * rhs, p : flat row-major arrays of size nx*ny*nz
   * Cost: O(n^4) with DCT matrix, O(n^3 log n) with FFTW.
   *----------------------------------------------------------------------*/
  void solve_full(const double* rhs, double* p) const {
    int total = nx * ny * nz;
    std::vector<double> temp1(total), temp2(total);

    /* 3D DCT: apply D along each direction */
    /* Pass 1: DCT in x (along first index) */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int j = 0; j < ny; j++)
      for (int k = 0; k < nz; k++)
        for (int i = 0; i < nx; i++) {
          double sum = 0.0;
          for (int ip = 0; ip < nx; ip++)
            sum += dct_x.mat()(i, ip)
                 * rhs[ip * ny * nz + j * nz + k];
          temp1[i * ny * nz + j * nz + k] = sum;
        }

    /* Pass 2: DCT in y */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < nx; i++)
      for (int k = 0; k < nz; k++)
        for (int j = 0; j < ny; j++) {
          double sum = 0.0;
          for (int jp = 0; jp < ny; jp++)
            sum += dct_y.mat()(j, jp)
                 * temp1[i * ny * nz + jp * nz + k];
          temp2[i * ny * nz + j * nz + k] = sum;
        }

    /* Pass 3: DCT in z */
    std::vector<double> rhs_hat(total);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          double sum = 0.0;
          for (int kp = 0; kp < nz; kp++)
            sum += dct_z.mat()(k, kp)
                 * temp2[i * ny * nz + j * nz + kp];
          rhs_hat[i * ny * nz + j * nz + k] = sum;
        }

    /* Divide by eigenvalues (pin zero mode) */
    #pragma omp parallel for collapse(3) schedule(static)
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          if (i == 0 && j == 0 && k == 0) {
            rhs_hat[0] = 0.0;
          } else {
            double lam = lam_x[i] + lam_y[j] + lam_z[k];
            rhs_hat[i * ny * nz + j * nz + k] /= lam;
          }
        }

    /* 3D iDCT: apply D^T along each direction */
    /* Pass 1: iDCT in x */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int j = 0; j < ny; j++)
      for (int k = 0; k < nz; k++)
        for (int i = 0; i < nx; i++) {
          double sum = 0.0;
          for (int ip = 0; ip < nx; ip++)
            sum += dct_x.mat()(ip, i)
                 * rhs_hat[ip * ny * nz + j * nz + k];
          temp1[i * ny * nz + j * nz + k] = sum;
        }

    /* Pass 2: iDCT in y */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < nx; i++)
      for (int k = 0; k < nz; k++)
        for (int j = 0; j < ny; j++) {
          double sum = 0.0;
          for (int jp = 0; jp < ny; jp++)
            sum += dct_y.mat()(jp, j)
                 * temp1[i * ny * nz + jp * nz + k];
          temp2[i * ny * nz + j * nz + k] = sum;
        }

    /* Pass 3: iDCT in z */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          double sum = 0.0;
          for (int kp = 0; kp < nz; kp++)
            sum += dct_z.mat()(kp, k)
                 * temp2[i * ny * nz + j * nz + kp];
          p[i * ny * nz + j * nz + k] = sum;
        }
  }

  /*------------------------------------------------------------------------
   * BLAS-accelerated full Poisson solve.  Identical math to solve_full
   * (forward 3D DCT -> divide by eigenvalues -> inverse 3D DCT), but the six
   * passes use dgemm instead of hand-coded triple loops.  This is what the
   * tangent-Stokes corrector's EXACT preconditioner uses at scale, where the
   * naive O(n^4) solve_full loops would dominate.  Cost: same flop count,
   * BLAS throughput.  Row-major [i*ny*nz + j*nz + k] arrays are passed to
   * BLAS as the equivalent col-major (ny*nz) x nx (etc.) unfoldings.
   *----------------------------------------------------------------------*/
  static void apply_mode_multiply(const DenseMat& M, int mode,
                                  int n0, int n1, int n2,
                                  const double* input, double* output,
                                  bool transpose = false) {
    double alpha = 1.0, beta = 0.0;
    if (mode == 0) {
      /* Col-major (n1*n2) x n0.  Y = X * M^T (fwd) or X * M (inv). */
      int m = n1 * n2, n = n0, k = n0;
      char ta = 'N', tb = transpose ? 'N' : 'T';
      int lda = m, ldb = M.rows, ldc = m;
      dgemm_(&ta, &tb, &m, &n, &k, &alpha,
             input, &lda, M.ptr(), &ldb, &beta, output, &ldc);
    } else if (mode == 2) {
      /* Col-major n2 x (n0*n1).  Y = M * X (fwd) or M^T * X (inv). */
      int m = n2, n = n0 * n1, k = n2;
      char ta = transpose ? 'T' : 'N', tb = 'N';
      int lda = M.rows, ldb = n2, ldc = n2;
      dgemm_(&ta, &tb, &m, &n, &k, &alpha,
             M.ptr(), &lda, input, &ldb, &beta, output, &ldc);
    } else { /* mode == 1: per-i col-major n2 x n1 blocks */
      int m = n2, n = n1, k = n1;
      char ta = 'N', tb = transpose ? 'N' : 'T';
      int ldb = M.rows;
      int block = n1 * n2;
      for (int i = 0; i < n0; i++)
        dgemm_(&ta, &tb, &m, &n, &k, &alpha,
               &input[i * block], &m, M.ptr(), &ldb,
               &beta, &output[i * block], &m);
    }
  }

  void solve_full_blas(const double* rhs, double* p) const {
    int total = nx * ny * nz;
    std::vector<double> temp1(total), temp2(total), rhs_hat(total);
    /* Forward 3D DCT */
    apply_mode_multiply(dct_x.mat(), 0, nx, ny, nz, rhs,          temp1.data());
    apply_mode_multiply(dct_y.mat(), 1, nx, ny, nz, temp1.data(), temp2.data());
    apply_mode_multiply(dct_z.mat(), 2, nx, ny, nz, temp2.data(), rhs_hat.data());
    /* Divide by eigenvalues (pin zero mode) */
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          int idx = i * ny * nz + j * nz + k;
          if (i == 0 && j == 0 && k == 0) rhs_hat[0] = 0.0;
          else rhs_hat[idx] /= (lam_x[i] + lam_y[j] + lam_z[k]);
        }
    /* Inverse 3D DCT (transpose of orthogonal D) */
    apply_mode_multiply(dct_x.mat(), 0, nx, ny, nz, rhs_hat.data(), temp1.data(), true);
    apply_mode_multiply(dct_y.mat(), 1, nx, ny, nz, temp1.data(),   temp2.data(), true);
    apply_mode_multiply(dct_z.mat(), 2, nx, ny, nz, temp2.data(),   p,            true);
  }

  /*------------------------------------------------------------------------
   * The exponential sum of the sketched solve, without any rounding
   * (diagnostics only, DLRA_CORR_DIAG; 2026-12-02).
   *
   *   theta(s) = sum_l w_l exp(-alpha_l s)  ~  1/s   (quad_sketch, L terms)
   *
   * solve_full_theta applies it densely in the DCT eigenbasis, with the sign
   * of the Laplacian's inverse: p_hat = -theta(|lambda|) rhs_hat, zero mode
   * pinned.  This is the operator Theta of the paper's correction (eq.
   * correction) that the sketched solve rounds: with p = solve_full_theta of
   * the predictor's divergence over dt, the rounded correction minus
   * (predictor - dt grad p) is the rounding error e_j of
   * Lemma 2.  theta_delta is delta = max |1 - |lambda| theta(|lambda|)| over
   * the non-zero eigenvalues of the grid, the quantity of the lemma (the
   * fit's own verify() samples the continuous range instead).
   *----------------------------------------------------------------------*/
  double theta(double s) const {
    double t = 0.0;
    for (int l = 0; l < quad_sketch.L; l++)
      t += quad_sketch.weights[l] * std::exp(-quad_sketch.alphas[l] * s);
    return t;
  }

  double theta_delta() const {
    double d = 0.0;
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          if (i == 0 && j == 0 && k == 0) continue;
          const double s = std::fabs(lam_x[i] + lam_y[j] + lam_z[k]);
          d = std::max(d, std::fabs(1.0 - s * theta(s)));
        }
    return d;
  }

  void solve_full_theta(const double* rhs, double* p) const {
    assert(quad_sketch.L > 0 && "call init_sketch() first");
    int total = nx * ny * nz;
    std::vector<double> temp1(total), temp2(total), rhs_hat(total);
    apply_mode_multiply(dct_x.mat(), 0, nx, ny, nz, rhs,          temp1.data());
    apply_mode_multiply(dct_y.mat(), 1, nx, ny, nz, temp1.data(), temp2.data());
    apply_mode_multiply(dct_z.mat(), 2, nx, ny, nz, temp2.data(), rhs_hat.data());
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          int idx = i * ny * nz + j * nz + k;
          if (i == 0 && j == 0 && k == 0) rhs_hat[0] = 0.0;
          else rhs_hat[idx] *= -theta(std::fabs(lam_x[i] + lam_y[j] + lam_z[k]));
        }
    apply_mode_multiply(dct_x.mat(), 0, nx, ny, nz, rhs_hat.data(), temp1.data(), true);
    apply_mode_multiply(dct_y.mat(), 1, nx, ny, nz, temp1.data(),   temp2.data(), true);
    apply_mode_multiply(dct_z.mat(), 2, nx, ny, nz, temp2.data(),   p,            true);
  }
};

/*============================================================================
 * Tucker-format staggered-grid divergence
 *
 * div[i,j,k] = (u[i+1] - u[i]) / dx
 *            + (v[j+1] - v[j]) / dy
 *            + (w[k+1] - w[k]) / dz
 *
 * The finite difference operators are bidiagonal matrices applied to
 * a single Tucker mode factor — purely linear, no rank growth per term.
 * The three terms are Tucker-added, giving rank r_u + r_v + r_w.
 *
 * Input:  u interior Tucker (nx-1, ny, nz)
 *         v interior Tucker (nx, ny-1, nz)
 *         w interior Tucker (nx, ny, nz-1)
 * Output: divergence Tucker (nx, ny, nz)
 *============================================================================*/
/* The three terms du/dx, dv/dy, dw/dz WITHOUT adding them.  Each keeps its
 * component's rank and core; only its own mode factor is differenced.  Summing
 * them into one Tucker tensor (compute_divergence_tucker) builds a rank-(3r)
 * block-diagonal core with only 3 r^3 non-zeros, which is what makes a Poisson
 * solve on the merged RHS scale like r^4 (cost study 2026-09-23, sec. 4e);
 * LowRankPoissonSolver::solve_sketched takes the terms separately. */
inline void divergence_terms_tucker(
    const TuckerTensor3D& U_tk,
    const TuckerTensor3D& V_tk,
    const TuckerTensor3D& W_tk,
    double dx, double dy, double dz,
    TuckerTensor3D terms[3]);

/* MAC differences on one factor, O(n r) (were dense bidiagonal GEMMs):
 *   face -> cell  (m+1) x r from m x r:  (u_i - u_{i-1}) / h, u_{-1} = u_m = 0
 *   cell -> face  (n-1) x r from n x r:  (p_{i+1} - p_i) / h               */
inline DenseMat mac_diff_f2c(const DenseMat& U, double h) {
  const int m = U.rows, r = U.cols;
  const double inv = 1.0 / h;
  DenseMat D(m + 1, r);
  for (int j = 0; j < r; j++)
    for (int i = 0; i <= m; i++) {
      const double a = (i < m) ? U(i, j) : 0.0, b = (i > 0) ? U(i - 1, j) : 0.0;
      D(i, j) = inv * a - inv * b;
    }
  return D;
}
inline DenseMat mac_diff_c2f(const DenseMat& P, double h) {
  const int n = P.rows, r = P.cols;
  const double inv = 1.0 / h;
  DenseMat G(n - 1, r);
  for (int j = 0; j < r; j++)
    for (int i = 0; i + 1 < n; i++) G(i, j) = inv * P(i + 1, j) - inv * P(i, j);
  return G;
}

inline TuckerTensor3D compute_divergence_tucker(
    const TuckerTensor3D& U_tk,
    const TuckerTensor3D& V_tk,
    const TuckerTensor3D& W_tk,
    double dx, double dy, double dz) {
  TuckerTensor3D t[3];
  divergence_terms_tucker(U_tk, V_tk, W_tk, dx, dy, dz, t);
  /* div = du/dx + dv/dy + dw/dz */
  TuckerTensor3D div_tk = t[0].add(t[1]);
  return div_tk.add(t[2]);
}

inline void divergence_terms_tucker(
    const TuckerTensor3D& U_tk,
    const TuckerTensor3D& V_tk,
    const TuckerTensor3D& W_tk,
    double dx, double dy, double dz,
    TuckerTensor3D terms[3]) {

  int nxm = U_tk.n[0]; /* nx - 1 */
  int nx  = nxm + 1;
  int ny  = U_tk.n[1];
  int nz  = U_tk.n[2];

  /* du/dx, dv/dy, dw/dz: the face-to-cell difference acts on one factor */
  TuckerTensor3D dudx = U_tk;
  dudx.U[0] = mac_diff_f2c(U_tk.U[0], dx);
  dudx.n[0] = nx;
  TuckerTensor3D dvdy = V_tk;
  dvdy.U[1] = mac_diff_f2c(V_tk.U[1], dy);
  dvdy.n[1] = ny;
  TuckerTensor3D dwdz = W_tk;
  dwdz.U[2] = mac_diff_f2c(W_tk.U[2], dz);
  dwdz.n[2] = nz;

  terms[0] = std::move(dudx);
  terms[1] = std::move(dvdy);
  terms[2] = std::move(dwdz);
}

/*============================================================================
 * Tucker-format pressure gradient at staggered face locations
 *
 *   dpdx at u-faces: (nx-1, ny, nz)   — (p[i+1] - p[i]) / dx
 *   dpdy at v-faces: (nx, ny-1, nz)   — (p[j+1] - p[j]) / dy
 *   dpdz at w-faces: (nx, ny, nz-1)   — (p[k+1] - p[k]) / dz
 *
 * Each operator is a bidiagonal matrix applied to one mode factor.
 *============================================================================*/
inline void compute_pressure_gradient_tucker(
    const TuckerTensor3D& p_tk,
    double dx, double dy, double dz,
    TuckerTensor3D& dpdx_tk,
    TuckerTensor3D& dpdy_tk,
    TuckerTensor3D& dpdz_tk) {

  int nx = p_tk.n[0], ny = p_tk.n[1], nz = p_tk.n[2];
  dpdx_tk = p_tk;
  dpdx_tk.U[0] = mac_diff_c2f(p_tk.U[0], dx);
  dpdx_tk.n[0] = nx - 1;
  dpdy_tk = p_tk;
  dpdy_tk.U[1] = mac_diff_c2f(p_tk.U[1], dy);
  dpdy_tk.n[1] = ny - 1;
  dpdz_tk = p_tk;
  dpdz_tk.U[2] = mac_diff_c2f(p_tk.U[2], dz);
  dpdz_tk.n[2] = nz - 1;
}

/*============================================================================
 * Periodic divergence and gradient operators (N×N circulant).
 * For periodic BCs: all components on same N×N×N grid, dimensions preserved.
 *============================================================================*/

/* Periodic circulant forward difference: D(i,(i+1)%N) = +1/h, D(i,i) = -1/h */
inline DenseMat build_periodic_diff(int n, double h) {
  DenseMat D(n, n, 0.0);
  for (int i = 0; i < n; i++) {
    D(i, i) = -1.0 / h;
    D(i, (i + 1) % n) = 1.0 / h;
  }
  return D;
}

inline TuckerTensor3D compute_divergence_tucker_periodic(
    const TuckerTensor3D& U_tk,
    const TuckerTensor3D& V_tk,
    const TuckerTensor3D& W_tk,
    double dx, double dy, double dz) {

  int nx = U_tk.n[0], ny = U_tk.n[1], nz = U_tk.n[2];

  DenseMat Dx = build_periodic_diff(nx, dx);
  TuckerTensor3D dudx = U_tk;
  DenseMat new_U0;
  DenseMat::gemm(Dx, U_tk.U[0], new_U0);
  dudx.U[0] = new_U0;

  DenseMat Dy = build_periodic_diff(ny, dy);
  TuckerTensor3D dvdy = V_tk;
  DenseMat new_U1;
  DenseMat::gemm(Dy, V_tk.U[1], new_U1);
  dvdy.U[1] = new_U1;

  DenseMat Dz = build_periodic_diff(nz, dz);
  TuckerTensor3D dwdz = W_tk;
  DenseMat new_U2;
  DenseMat::gemm(Dz, W_tk.U[2], new_U2);
  dwdz.U[2] = new_U2;

  TuckerTensor3D div_tk = dudx.add(dvdy);
  return div_tk.add(dwdz);
}

/* Periodic backward difference: -D^T for adjoint consistency with divergence.
 * G(i,i) = 1/h, G(i,(i-1+N)%N) = -1/h  →  (∂p/∂x)_i = (p_i - p_{i-1}) / h
 * This ensures ∇ = -D^T so that the Poisson projection is stable. */
inline DenseMat build_periodic_grad(int n, double h) {
  DenseMat G(n, n, 0.0);
  for (int i = 0; i < n; i++) {
    G(i, i) = 1.0 / h;
    G(i, (i - 1 + n) % n) = -1.0 / h;
  }
  return G;
}

inline void compute_pressure_gradient_tucker_periodic(
    const TuckerTensor3D& p_tk,
    double dx, double dy, double dz,
    TuckerTensor3D& dpdx_tk,
    TuckerTensor3D& dpdy_tk,
    TuckerTensor3D& dpdz_tk) {

  int nx = p_tk.n[0], ny = p_tk.n[1], nz = p_tk.n[2];

  /* Periodic gradient: backward difference (-D^T), adjoint to forward div */
  DenseMat Gx = build_periodic_grad(nx, dx);
  dpdx_tk = p_tk;
  DenseMat gx_U0;
  DenseMat::gemm(Gx, p_tk.U[0], gx_U0);
  dpdx_tk.U[0] = gx_U0;

  DenseMat Gy = build_periodic_grad(ny, dy);
  dpdy_tk = p_tk;
  DenseMat gy_U1;
  DenseMat::gemm(Gy, p_tk.U[1], gy_U1);
  dpdy_tk.U[1] = gy_U1;

  DenseMat Gz = build_periodic_grad(nz, dz);
  dpdz_tk = p_tk;
  DenseMat gz_U2;
  DenseMat::gemm(Gz, p_tk.U[2], gz_U2);
  dpdz_tk.U[2] = gz_U2;
}

#endif /* POISSON_LOWRANK_H */
