/*============================================================================
 * test_mac_identities.cpp -- operator identities on a small NON-CUBIC grid
 * with unequal spacings (external review of 2026-10-04, Stage B Test 2).
 *
 * The cavity runs use cubic grids; these checks use a 6 x 5 x 7 cell grid on
 * [0,1] x [0,0.8] x [0,1.3] and unequal Tucker ranks, so that a transposed
 * index, a swapped spacing or a mode mix-up cannot cancel by symmetry.
 *
 *   1. The Tucker divergence and gradient (poisson_lowrank.h) equal the dense
 *      MAC operators on random full-rank fields.
 *   2. Adjoint: sum_faces (G p) u = - sum_cells p (D u), i.e. G = -D^T in the
 *      uniform-grid inner product, with zero normal velocity on the walls.
 *   3. A = D G is the Neumann Laplacian (ghost p_{-1} = p_0), and the dense
 *      DCT solve of the pressure step (LowRankPoissonSolver::solve_full)
 *      inverts it on mean-zero data.
 *   4. Null space: A has exactly one zero singular value; its singular
 *      vector is the constant.
 *   5. The interpolatory tangent projector (V-DEIM, ranks (3,2,4) on an
 *      11 x 9 x 13 tensor) reproduces tangent vectors (core and factor
 *      variations), is idempotent, and maps into the tangent space (checked
 *      with the dense orthogonal tangent projector).
 *
 * Existing checks it complements: test_convection_slices (slices against the
 * dense stencil on non-cubic random fields), test_interpolatory_projector
 * (cubic, equal ranks), test_dlra Test 8 (divergence/gradient on 8^3).
 *
 *   make test_mac_identities && ./test_mac_identities
 *============================================================================*/
#include "tucker.h"
#include "deim.h"
#include "poisson_lowrank.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

static int g_fail = 0;
static void check(const char* what, double v, double tol) {
  const bool ok = v <= tol;
  printf("  %-62s %.2e  %s\n", what, v, ok ? "ok" : "FAIL");
  if (!ok) g_fail++;
}

static double rnd() { return (double)rand() / RAND_MAX - 0.5; }
static double norm(const std::vector<double>& a) {
  double s = 0;
  for (double v : a) s += v * v;
  return std::sqrt(s);
}
static double reldiff(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); i++) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
  return std::sqrt(d / std::max(n, 1e-300));
}

/* ---- dense MAC operators (interior arrays, row-major, k fastest) ---- */
struct Grid {
  int nx, ny, nz;
  double dx, dy, dz;
  size_t nu() const { return (size_t)(nx - 1) * ny * nz; }
  size_t nv() const { return (size_t)nx * (ny - 1) * nz; }
  size_t nw() const { return (size_t)nx * ny * (nz - 1); }
  size_t np() const { return (size_t)nx * ny * nz; }
  size_t P(int i, int j, int k) const { return ((size_t)i * ny + j) * nz + k; }
  size_t Uq(int i, int j, int k) const { return ((size_t)i * ny + j) * nz + k; }        /* i < nx-1 */
  size_t Vq(int i, int j, int k) const { return ((size_t)i * (ny - 1) + j) * nz + k; }  /* j < ny-1 */
  size_t Wq(int i, int j, int k) const { return ((size_t)i * ny + j) * (nz - 1) + k; }  /* k < nz-1 */

  /* div at the cells; the wall normal velocity is zero */
  std::vector<double> div(const std::vector<double>& u, const std::vector<double>& v,
                          const std::vector<double>& w) const {
    std::vector<double> d(np(), 0.0);
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          const double ue = (i < nx - 1) ? u[Uq(i, j, k)] : 0.0, uw = (i > 0) ? u[Uq(i - 1, j, k)] : 0.0;
          const double vn = (j < ny - 1) ? v[Vq(i, j, k)] : 0.0, vs = (j > 0) ? v[Vq(i, j - 1, k)] : 0.0;
          const double wt = (k < nz - 1) ? w[Wq(i, j, k)] : 0.0, wb = (k > 0) ? w[Wq(i, j, k - 1)] : 0.0;
          d[P(i, j, k)] = (ue - uw) / dx + (vn - vs) / dy + (wt - wb) / dz;
        }
    return d;
  }
  /* grad at the interior faces */
  void grad(const std::vector<double>& p, std::vector<double>& gx, std::vector<double>& gy,
            std::vector<double>& gz) const {
    gx.assign(nu(), 0.0); gy.assign(nv(), 0.0); gz.assign(nw(), 0.0);
    for (int i = 0; i < nx - 1; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) gx[Uq(i, j, k)] = (p[P(i + 1, j, k)] - p[P(i, j, k)]) / dx;
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny - 1; j++)
        for (int k = 0; k < nz; k++) gy[Vq(i, j, k)] = (p[P(i, j + 1, k)] - p[P(i, j, k)]) / dy;
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz - 1; k++) gz[Wq(i, j, k)] = (p[P(i, j, k + 1)] - p[P(i, j, k)]) / dz;
  }
  std::vector<double> A(const std::vector<double>& p) const {
    std::vector<double> gx, gy, gz;
    grad(p, gx, gy, gz);
    return div(gx, gy, gz);
  }
  /* the 7-point Neumann Laplacian with ghost p_{-1} = p_0 */
  std::vector<double> lap_neumann(const std::vector<double>& p) const {
    std::vector<double> L(np(), 0.0);
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          auto at = [&](int a, int b, int c) {
            a = std::min(std::max(a, 0), nx - 1);
            b = std::min(std::max(b, 0), ny - 1);
            c = std::min(std::max(c, 0), nz - 1);
            return p[P(a, b, c)];
          };
          const double c0 = p[P(i, j, k)];
          L[P(i, j, k)] = (at(i + 1, j, k) - 2 * c0 + at(i - 1, j, k)) / (dx * dx) +
                          (at(i, j + 1, k) - 2 * c0 + at(i, j - 1, k)) / (dy * dy) +
                          (at(i, j, k + 1) - 2 * c0 + at(i, j, k - 1)) / (dz * dz);
        }
    return L;
  }
};

static std::vector<double> random_vec(size_t n) {
  std::vector<double> v(n);
  for (auto& x : v) x = rnd();
  return v;
}

static void test_mac_operators() {
  printf("MAC operators on a 6 x 5 x 7 grid, spacings 1/6, 0.8/5, 1.3/7\n");
  Grid g{6, 5, 7, 1.0 / 6, 0.8 / 5, 1.3 / 7};
  srand(7);
  const std::vector<double> u = random_vec(g.nu()), v = random_vec(g.nv()), w = random_vec(g.nw()),
                            p = random_vec(g.np());

  /* 1. Tucker operators against the dense ones (full-rank Tucker inputs) */
  TuckerTensor3D ut = TuckerTensor3D::hosvd(u.data(), g.nx - 1, g.ny, g.nz, g.nx - 1, g.ny, g.nz);
  TuckerTensor3D vt = TuckerTensor3D::hosvd(v.data(), g.nx, g.ny - 1, g.nz, g.nx, g.ny - 1, g.nz);
  TuckerTensor3D wt = TuckerTensor3D::hosvd(w.data(), g.nx, g.ny, g.nz - 1, g.nx, g.ny, g.nz - 1);
  TuckerTensor3D pt = TuckerTensor3D::hosvd(p.data(), g.nx, g.ny, g.nz, g.nx, g.ny, g.nz);
  TuckerTensor3D dt = compute_divergence_tucker(ut, vt, wt, g.dx, g.dy, g.dz);
  std::vector<double> dtk(g.np());
  dt.to_full(dtk.data());
  check("1a. Tucker divergence vs dense MAC divergence (rel)", reldiff(dtk, g.div(u, v, w)), 1e-13);
  TuckerTensor3D gxt, gyt, gzt;
  compute_pressure_gradient_tucker(pt, g.dx, g.dy, g.dz, gxt, gyt, gzt);
  std::vector<double> gx, gy, gz, gxk(g.nu()), gyk(g.nv()), gzk(g.nw());
  g.grad(p, gx, gy, gz);
  gxt.to_full(gxk.data()); gyt.to_full(gyk.data()); gzt.to_full(gzk.data());
  check("1b. Tucker gradient vs dense MAC gradient, x (rel)", reldiff(gxk, gx), 1e-13);
  check("1b. Tucker gradient vs dense MAC gradient, y (rel)", reldiff(gyk, gy), 1e-13);
  check("1b. Tucker gradient vs dense MAC gradient, z (rel)", reldiff(gzk, gz), 1e-13);

  /* 2. adjoint: <G p, u>_faces + <p, D u>_cells = 0 */
  {
    double lhs = 0, rhs = 0, scale = 0;
    for (size_t i = 0; i < u.size(); i++) lhs += gx[i] * u[i];
    for (size_t i = 0; i < v.size(); i++) lhs += gy[i] * v[i];
    for (size_t i = 0; i < w.size(); i++) lhs += gz[i] * w[i];
    const std::vector<double> d = g.div(u, v, w);
    for (size_t i = 0; i < p.size(); i++) rhs += p[i] * d[i];
    scale = norm(p) * (norm(gx) + norm(gy) + norm(gz)) + 1e-300;
    check("2.  adjoint: |<Gp,u> + <p,Du>| / (|p| |Gp|)", std::fabs(lhs + rhs) / scale, 1e-14);
  }

  /* 3. A = D G is the Neumann Laplacian; the DCT solve inverts it */
  check("3a. D G p vs the Neumann 7-point Laplacian (rel)", reldiff(g.A(p), g.lap_neumann(p)), 1e-13);
  {
    std::vector<double> f = random_vec(g.np());
    double m = 0;
    for (double x : f) m += x;
    m /= f.size();
    for (double& x : f) x -= m;
    LowRankPoissonSolver ps;
    ps.init(g.nx, g.ny, g.nz, g.dx, g.dy, g.dz, 30);
    std::vector<double> q(g.np());
    ps.solve_full(f.data(), q.data());
    check("3b. D G (solve_full f) vs f, mean-zero f (rel)", reldiff(g.A(q), f), 1e-12);
  }

  /* 4. null space */
  {
    const int n = (int)g.np();
    DenseMat A(n, n);
    for (int j = 0; j < n; j++) {
      std::vector<double> e(n, 0.0);
      e[j] = 1.0;
      const std::vector<double> col = g.A(e);
      for (int i = 0; i < n; i++) A(i, j) = col[i];
    }
    DenseMat Uu, Vt;
    std::vector<double> s;
    A.svd(Uu, s, Vt);
    const double smax = s[0], smin = s[n - 1], s2 = s[n - 2];
    check("4a. smallest singular value of D G / largest", smin / smax, 1e-13);
    printf("  %-62s %.2e\n", "4b. second smallest / largest (must be O(1/n^2), not 0)", s2 / smax);
    if (s2 / smax < 1e-6) g_fail++;
    double cmax = 0, cmin = 1e300;
    for (int i = 0; i < n; i++) {
      cmax = std::max(cmax, std::fabs(Uu(i, n - 1)));
      cmin = std::min(cmin, std::fabs(Uu(i, n - 1)));
    }
    check("4c. null vector is constant: (max - min)/max of |entries|", (cmax - cmin) / cmax, 1e-12);
  }
}

/* ---- tangent projector ---- */
static void unfold(const std::vector<double>& X, const int n[3], int k, DenseMat& M) {
  const int other = n[0] * n[1] * n[2] / n[k];
  M = DenseMat(n[k], other);
  for (int i = 0; i < n[0]; i++)
    for (int j = 0; j < n[1]; j++)
      for (int l = 0; l < n[2]; l++) {
        const double x = X[((size_t)i * n[1] + j) * n[2] + l];
        const int idx[3] = {i, j, l};
        int col = 0, stride = 1;
        for (int m = 2; m >= 0; m--)
          if (m != k) { col += idx[m] * stride; stride *= n[m]; }
        M(idx[k], col) = x;
      }
}
static void fold(const DenseMat& M, const int n[3], int k, std::vector<double>& X) {
  X.assign((size_t)n[0] * n[1] * n[2], 0.0);
  for (int i = 0; i < n[0]; i++)
    for (int j = 0; j < n[1]; j++)
      for (int l = 0; l < n[2]; l++) {
        const int idx[3] = {i, j, l};
        int col = 0, stride = 1;
        for (int m = 2; m >= 0; m--)
          if (m != k) { col += idx[m] * stride; stride *= n[m]; }
        X[((size_t)i * n[1] + j) * n[2] + l] = M(idx[k], col);
      }
}

/* dense orthogonal tangent projector at Y (Koch-Lubich): the all-modes block
 * plus, per mode, (I - U_k U_k^T) Z_(k) V_k V_k^T with V_k the row space of Y_(k) */
static std::vector<double> ortho_tangent(const TuckerTensor3D& Y, const std::vector<double>& Z) {
  const int n[3] = {Y.n[0], Y.n[1], Y.n[2]};
  std::vector<double> Yd((size_t)n[0] * n[1] * n[2]);
  Y.to_full(Yd.data());
  std::vector<double> out(Z.size(), 0.0), cur = Z;
  /* all-modes block: Z x_1 P1 x_2 P2 x_3 P3 */
  for (int k = 0; k < 3; k++) {
    DenseMat M, Pk(n[k], n[k]), R;
    unfold(cur, n, k, M);
    for (int a = 0; a < n[k]; a++)
      for (int b = 0; b < n[k]; b++) {
        double s = 0;
        for (int c = 0; c < Y.r[k]; c++) s += Y.U[k](a, c) * Y.U[k](b, c);
        Pk(a, b) = s;
      }
    DenseMat::gemm(Pk, M, R, 1.0, 0.0, false, false);
    fold(R, n, k, cur);
  }
  out = cur;
  for (int k = 0; k < 3; k++) {
    DenseMat Zk, Yk;
    unfold(Z, n, k, Zk);
    unfold(Yd, n, k, Yk);
    DenseMat Uy, Vty;
    std::vector<double> s;
    Yk.svd(Uy, s, Vty);  /* Vty: min(n_k, other) x other; first r_k rows span the row space */
    const int rk = Y.r[k], other = Zk.cols;
    /* B = (I - U U^T) Z_(k) */
    DenseMat B = Zk;
    for (int col = 0; col < other; col++)
      for (int a = 0; a < n[k]; a++) {
        double s2 = 0;
        for (int c = 0; c < rk; c++) {
          double uz = 0;
          for (int b = 0; b < n[k]; b++) uz += Y.U[k](b, c) * Zk(b, col);
          s2 += Y.U[k](a, c) * uz;
        }
        B(a, col) = Zk(a, col) - s2;
      }
    /* B V V^T */
    DenseMat C(n[k], other);
    for (int a = 0; a < n[k]; a++) {
      std::vector<double> bv(rk, 0.0);
      for (int c = 0; c < rk; c++)
        for (int col = 0; col < other; col++) bv[c] += B(a, col) * Vty(c, col);
      for (int col = 0; col < other; col++) {
        double s3 = 0;
        for (int c = 0; c < rk; c++) s3 += bv[c] * Vty(c, col);
        C(a, col) = s3;
      }
    }
    std::vector<double> blk;
    fold(C, n, k, blk);
    for (size_t i = 0; i < out.size(); i++) out[i] += blk[i];
  }
  return out;
}

static std::function<void(int, int, double*)> slices_of(const std::vector<double>& Z, int n0, int n1, int n2) {
  return [Z, n0, n1, n2](int mode, int idx, double* s) {
    if (mode == 0) {
      for (int j = 0; j < n1; j++)
        for (int k = 0; k < n2; k++) s[j * n2 + k] = Z[((size_t)idx * n1 + j) * n2 + k];
    } else if (mode == 1) {
      for (int i = 0; i < n0; i++)
        for (int k = 0; k < n2; k++) s[i * n2 + k] = Z[((size_t)i * n1 + idx) * n2 + k];
    } else {
      for (int i = 0; i < n0; i++)
        for (int j = 0; j < n1; j++) s[i * n1 + j] = Z[((size_t)i * n1 + j) * n2 + idx];
    }
  };
}

static void test_tangent_projector() {
  printf("Interpolatory tangent projector, 11 x 9 x 13, ranks (3, 2, 4)\n");
  const int n[3] = {11, 9, 13}, r[3] = {3, 2, 4};
  srand(11);
  TuckerTensor3D Y;
  Y.init(n[0], n[1], n[2], r[0], r[1], r[2]);
  for (auto& v : Y.core) v = rnd();
  for (int k = 0; k < 3; k++) {
    DenseMat M(n[k], r[k]), R;
    for (auto& v : M.data) v = rnd();
    M.qr(Y.U[k], R);
  }
  ObliqueTuckerProjector P;
  DenseMat Uf[3] = {Y.U[0], Y.U[1], Y.U[2]};
  P.build(Uf);
  const int big = 32;
  auto project = [&](const std::vector<double>& Z) {
    TuckerTensor3D T = P.project_tucker_interpolatory(Y, slices_of(Z, n[0], n[1], n[2]), n[0], n[1], n[2],
                                                       big, big, big);
    std::vector<double> out((size_t)n[0] * n[1] * n[2]);
    T.to_full(out.data());
    return out;
  };
  /* tangent vectors: a core variation plus one factor variation per mode */
  std::vector<double> Tsum((size_t)n[0] * n[1] * n[2], 0.0);
  {
    TuckerTensor3D Tc = Y;
    for (auto& v : Tc.core) v = rnd();
    std::vector<double> d(Tsum.size());
    Tc.to_full(d.data());
    for (size_t i = 0; i < d.size(); i++) Tsum[i] += d[i];
    for (int k = 0; k < 3; k++) {
      TuckerTensor3D Tf = Y;
      for (auto& v : Tf.U[k].data) v = rnd();   /* delta U_k, any direction */
      Tf.to_full(d.data());
      for (size_t i = 0; i < d.size(); i++) Tsum[i] += d[i];
    }
  }
  check("5a. tangent vector reproduced: |P T - T| / |T|", reldiff(project(Tsum), Tsum), 1e-11);
  const std::vector<double> Z = random_vec(Tsum.size());
  const std::vector<double> PZ = project(Z);
  check("5b. idempotence: |P P Z - P Z| / |P Z|", reldiff(project(PZ), PZ), 1e-11);
  check("5c. range: |P_orth(P Z) - P Z| / |P Z| (P Z in the tangent space)",
        reldiff(ortho_tangent(Y, PZ), PZ), 1e-11);
  check("5d. the dense orthogonal projector is idempotent (self-check)",
        reldiff(ortho_tangent(Y, ortho_tangent(Y, Z)), ortho_tangent(Y, Z)), 1e-12);
}

int main() {
  test_mac_operators();
  test_tangent_projector();
  printf(g_fail ? "FAILED: %d check(s)\n" : "ALL PASSED\n", g_fail);
  return g_fail ? 1 : 0;
}
