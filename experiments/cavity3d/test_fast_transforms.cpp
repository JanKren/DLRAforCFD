/*============================================================================
 * test_fast_transforms.cpp — fast sine/cosine transforms of Tucker factors
 *============================================================================
 *
 * fast_r2r.h replaces the dense N x N eigenvector matrices of the 1D
 * Laplacians (phi-quadrature, Poisson solve, fused correction) by FFTW r2r
 * transforms.  Checks:
 *   1. FastR2R::forward / backward equal T U and T^T W for the dense
 *      orthonormal T, for each kind and odd and even sizes;
 *   2. T D T^T = diag(lam) for the Laplacians the solver builds
 *      (DiffusionOperators: Dirichlet faces, reflected-ghost cells; the
 *      Neumann pressure), and detect_laplacian_kind classifies them;
 *   3. the closed-form gradient diagonal of the fused correction equals the
 *      dense S G M^T (DST-I x MAC gradient x DCT-II^T), which is diagonal;
 *   4. the O(n r) MAC differences equal the dense bidiagonal products;
 *   5. DCTMatrix::forward / inverse equal the dense matrix products.
 * Requires a build with FFT=fftw (DLRA_WITH_FFTW).
 *============================================================================*/
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include "dlra_ns.h"

static std::mt19937 gen(7);
static int fails = 0;

static double rel(const DenseMat& a, const DenseMat& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.data.size(); i++) {
    d += (a.data[i] - b.data[i]) * (a.data[i] - b.data[i]);
    n += b.data[i] * b.data[i];
  }
  return std::sqrt(d / (n + 1e-300));
}
static DenseMat randmat(int m, int n) {
  std::normal_distribution<double> N01(0, 1);
  DenseMat A(m, n);
  for (double& x : A.data) x = N01(gen);
  return A;
}
static void check(bool ok, const char* what, double v) {
  std::printf("  %-70s %.2e  %s\n", what, v, ok ? "ok" : "FAIL");
  if (!ok) fails++;
}

int main() {
  if (!FastR2R::available()) {
    std::printf("SKIP: fast transforms not available (build with FFT=fftw, "
                "DLRA_FAST_TRANSFORMS unset or 1)\n");
    return 0;
  }
  const char* name[4] = {"None", "DST1", "DST2", "DCT2"};
  char buf[160];

  std::printf("1. fast transforms vs dense orthonormal matrices\n");
  for (R2RKind kind : {R2RKind::DST1, R2RKind::DST2, R2RKind::DCT2})
    for (int n : {1, 2, 5, 16, 31, 32, 63, 64, 100}) {
      if (n == 1 && kind == R2RKind::DST2) continue;
      DenseMat T = FastR2R::dense(kind, n), U = randmat(n, 7), A, B, Ad, Bd, TT;
      FastR2R::forward(kind, U, A);
      DenseMat::gemm(T, U, Ad);
      FastR2R::backward(kind, U, B);
      DenseMat::gemm(T, U, Bd, 1.0, 0.0, true, false);
      DenseMat::gemm(T, T, TT, 1.0, 0.0, false, true);
      DenseMat I(n, n); I.set_identity();
      const double e = std::max({rel(A, Ad), rel(B, Bd), rel(TT, I)});
      std::snprintf(buf, sizeof buf, "%s n=%3d: |fast - dense| (fwd, bwd), |T T^T - I|", name[(int)kind], n);
      check(e < 1e-13, buf, e);
    }

  std::printf("2. eigen-decomposition of the solver's Laplacians and their detection\n");
  {
    const double h = 0.037;
    struct Case { const char* what; DenseMat D; R2RKind want; };
    std::vector<Case> cases;
    cases.push_back({"Dirichlet faces (normal velocity)", DiffusionOperators::build_laplacian_dirichlet(23, h), R2RKind::DST1});
    cases.push_back({"reflected-ghost cells (tangential velocity)", DiffusionOperators::build_laplacian_ghost(24, h), R2RKind::DST2});
    DenseMat Nm = DiffusionOperators::build_laplacian_dirichlet(24, h);
    Nm(0, 0) = Nm(23, 23) = -1.0 / (h * h);
    cases.push_back({"Neumann cells (pressure)", Nm, R2RKind::DCT2});
    for (auto& c : cases) {
      double a = 0;
      R2RKind k = detect_laplacian_kind(c.D, &a);
      std::snprintf(buf, sizeof buf, "%s: detected %s", c.what, name[(int)k]);
      check(k == c.want, buf, (double)(int)k);
      if (k != c.want) continue;
      const int n = c.D.rows;
      DenseMat T = FastR2R::dense(k, n), TD, TDT;
      DenseMat::gemm(T, c.D, TD);
      DenseMat::gemm(TD, T, TDT, 1.0, 0.0, false, true);
      std::vector<double> lam = laplacian_eigenvalues(k, n, a);
      DenseMat L(n, n);
      for (int i = 0; i < n; i++) L(i, i) = lam[i];
      std::snprintf(buf, sizeof buf, "%s: |T D T^T - diag(lam)| / |D|", c.what);
      check(rel(TDT, L) < 1e-12, buf, rel(TDT, L));
    }
    /* the bands DLRAMomentum hands to its integrators equal the dense builders */
    double eb = 0.0;
    const DenseMat dense[3] = {DiffusionOperators::build_laplacian_dirichlet(21, h),
                               DiffusionOperators::build_laplacian_ghost(22, h),
                               DiffusionOperators::build_laplacian_ghost_freeslip(23, h)};
    const Tridiag band[3] = {DiffusionOperators::tri_laplacian(21, h, 0.0),
                             DiffusionOperators::tri_laplacian(22, h, -1.0),
                             DiffusionOperators::tri_laplacian(23, h, 1.0)};
    for (int i = 0; i < 3; i++) eb = std::max(eb, rel(band[i].dense(), dense[i]));
    check(eb == 0.0, "band builders (Dirichlet, no-slip ghost, free-slip ghost) = dense builders", eb);
    DenseMat P = DiffusionOperators::build_laplacian_periodic(16, h);
    check(detect_laplacian_kind(P) == R2RKind::None, "periodic Laplacian: not classified (dense fallback)", 0.0);
  }

  std::printf("3. closed-form gradient diagonal of the fused correction\n");
  for (int n : {8, 17, 64}) {
    const double h = 1.0 / n;
    LowRankPoissonSolver ps;
    ps.init(n, n, n, h, h, h, 10);
    ps.init_fused();
    const int m = n - 1;
    DenseMat S = FastR2R::dense(R2RKind::DST1, m), M = FastR2R::dense(R2RKind::DCT2, n);
    DenseMat G(m, n), GMt, SGMt;
    for (int i = 0; i < m; i++) { G(i, i) = -1.0 / h; G(i, i + 1) = 1.0 / h; }
    DenseMat::gemm(G, M, GMt, 1.0, 0.0, false, true);
    DenseMat::gemm(S, GMt, SGMt);
    double off = 0, big = 0, dg = 0;
    for (int col = 0; col < n; col++)
      for (int row = 0; row < m; row++) {
        const double v = SGMt(row, col);
        if (col == row + 1) { big = std::max(big, std::fabs(v)); dg = std::max(dg, std::fabs(v - ps.grad_diag[0][row])); }
        else off = std::max(off, std::fabs(v));
      }
    std::snprintf(buf, sizeof buf, "n=%d: off-diagonal of S G M^T, |diag - closed form| (relative)", n);
    check(off < 1e-12 * big && dg < 1e-12 * big, buf, std::max(off, dg) / big);
  }

  std::printf("4. MAC differences on one factor vs dense bidiagonal products\n");
  {
    const int n = 19, r = 5;
    const double h = 0.07;
    DenseMat P = randmat(n, r), U = randmat(n - 1, r), Gd(n - 1, n), Dd(n, n - 1), g, d;
    for (int i = 0; i < n - 1; i++) { Gd(i, i) = -1.0 / h; Gd(i, i + 1) = 1.0 / h; }
    for (int i = 0; i < n - 1; i++) { Dd(i, i) = 1.0 / h; Dd(i + 1, i) = -1.0 / h; }
    DenseMat::gemm(Gd, P, g);
    DenseMat::gemm(Dd, U, d);
    check(rel(mac_diff_c2f(P, h), g) < 1e-14, "cell -> face gradient", rel(mac_diff_c2f(P, h), g));
    check(rel(mac_diff_f2c(U, h), d) < 1e-14, "face -> cell divergence", rel(mac_diff_f2c(U, h), d));
  }

  std::printf("5. DCTMatrix (Poisson) fast forward / inverse vs its dense matrix\n");
  for (int n : {12, 64, 128}) {
    DCTMatrix D;
    D.init(n);
    DenseMat U = randmat(n, 9), Ad, Bd;
    DenseMat::gemm(D.mat(), U, Ad);
    DenseMat::gemm(D.mat(), U, Bd, 1.0, 0.0, true, false);
    const double e = std::max(rel(D.forward(U), Ad), rel(D.inverse(U), Bd));
    std::snprintf(buf, sizeof buf, "n=%d: |fast - dense| (forward, inverse)", n);
    check(D.fast && e < 1e-13, buf, e);
  }

  std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
  return fails != 0;
}
