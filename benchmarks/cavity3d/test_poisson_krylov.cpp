/*============================================================================
 * test_poisson_krylov.cpp — Krylov Galerkin Poisson solves vs the exponential sum
 *============================================================================
 *
 * Usage: ./test_poisson_krylov [N=32] [Re=1000] [r=8] [T=2] [blocks=2,3,4,6,8]
 *
 * Question (2026-12-02): can a Krylov method applied to the Tucker factors
 * replace the L-term exponential sum of the pressure correction?
 *
 * The cavity is run from rest (as in the rank sweep) and the inputs of both
 * corrections (div_hook stages 0 and 1) are captured at t = T/20, T/4 and T.
 * For each capture the Poisson problem  Delta phi = f = D_h u*  is solved by
 *
 *   exact       3D DCT (FFTW), the reference;
 *   expsum L    phi = -s(|Lambda|) f in the cosine basis, the solver's sum
 *               applied exactly (no rounding), L = 20 (default) and 12;
 *   EK j        Galerkin in V_1 (x) V_2 (x) V_3, V_k = extended Krylov space of
 *               j blocks {B, A^+B, AB, A^+^2 B, A^2 B, ...}, B = orth of the
 *               mode-k factors of the three divergence terms (block 3r);
 *   RK j        rational Krylov, blocks {B, A^+B, (A+s_i)^-1 B}, the j-2 shifts
 *               log-spaced over [lambda_min, 8/h^2] (the range of the shifts
 *               mu = spectrum of the other two directions);
 *   production  the solver's corrector (L = 20, shared sketch, p' at 2r,
 *               velocities rounded to r).
 *
 * A_k = -Delta_k >= 0 is diagonal in the cosine basis, so every Krylov block
 * costs O(N r).  The projected equation (T_1 (+) T_2 (+) T_3) y = f~ is solved
 * exactly in the eigenbasis of the T_k (dimension d = j * 3r per mode).
 *
 * Reported per method (dense evaluation, N <= 256 recommended):
 *   rho     ||f - Delta phi|| / ||f||    = divergence left by one correction
 *   eE      ||G(phi - phi_ex)|| / ||G phi_ex||   (energy-norm error)
 *   dev_c   ||T_r(u*_c - G_c phi) - T_r(u*_c - G_c phi_ex)|| / truncation error
 *           of T_r(u*_c - G_c phi_ex), T_r the truncated HOSVD (the velocity
 *           the step keeps, in units of the error it commits anyway);
 * and, for the last stage-0 capture, the cost of a complete correction.
 *============================================================================*/
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include "dlra_ns.h"
#include "fftw_decls.h"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static void dg(char ta, char tb, int m, int n, int k, double alpha, const double* A, int lda,
               const double* B, int ldb, double beta, double* C, int ldc) {
  if (m > 0 && n > 0 && k > 0) dgemm_(&ta, &tb, &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);
}
static double nrm(const std::vector<double>& a) { double s = 0; for (double x : a) s += x * x; return std::sqrt(s); }
static double dnrm(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0; for (size_t i = 0; i < a.size(); i++) { double d = a[i] - b[i]; s += d * d; } return std::sqrt(s);
}
static std::vector<double> dense(const TuckerTensor3D& T) {
  std::vector<double> X((size_t)T.n[0] * T.n[1] * T.n[2]); T.to_full(X.data()); return X;
}

/* ---------- dense operators on row-major arrays (k fastest) ---------- */
struct Grid { int n; double h; };
/* G_c phi: cell (n,n,n) -> faces normal to c */
static std::vector<double> grad_c(const std::vector<double>& p, int n, double h, int c) {
  int m[3] = {n, n, n}; m[c] = n - 1;
  std::vector<double> g((size_t)m[0] * m[1] * m[2]);
  for (int i = 0; i < m[0]; i++) for (int j = 0; j < m[1]; j++) for (int k = 0; k < m[2]; k++) {
    int a[3] = {i, j, k}, b[3] = {i, j, k}; b[c] += 1;
    g[((size_t)i * m[1] + j) * m[2] + k] =
        (p[((size_t)b[0] * n + b[1]) * n + b[2]] - p[((size_t)a[0] * n + a[1]) * n + a[2]]) / h;
  }
  return g;
}
/* Neumann 7-point Laplacian = sum_c D_c G_c */
static std::vector<double> lap(const std::vector<double>& p, int n, double h) {
  std::vector<double> L(p.size(), 0.0);
  const double ih2 = 1.0 / (h * h);
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) {
    const size_t id = ((size_t)i * n + j) * n + k;
    double s = 0;
    const int q[3] = {i, j, k};
    const size_t st[3] = {(size_t)n * n, (size_t)n, 1};
    for (int c = 0; c < 3; c++) {
      if (q[c] > 0) s += p[id - st[c]] - p[id];
      if (q[c] < n - 1) s += p[id + st[c]] - p[id];
    }
    L[id] = s * ih2;
  }
  return L;
}
/* exact Neumann Poisson solve by FFTW DCT-II, zero mode removed */
static std::vector<double> poisson_exact(const std::vector<double>& f, int n, const std::vector<double>& lam) {
  std::vector<double> buf(f);
  fftw_plan pf = fftw_plan_r2r_3d(n, n, n, buf.data(), buf.data(), FFTW_REDFT10, FFTW_REDFT10, FFTW_REDFT10, FFTW_ESTIMATE);
  fftw_plan pb = fftw_plan_r2r_3d(n, n, n, buf.data(), buf.data(), FFTW_REDFT01, FFTW_REDFT01, FFTW_REDFT01, FFTW_ESTIMATE);
  fftw_execute_r2r(pf, buf.data(), buf.data());
  const double sc = 1.0 / (8.0 * n * n * n);
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) {
    const size_t id = ((size_t)i * n + j) * n + k;
    const double l = lam[i] + lam[j] + lam[k];
    buf[id] = (i + j + k == 0) ? 0.0 : buf[id] / l * sc;
  }
  fftw_execute_r2r(pb, buf.data(), buf.data());
  fftw_destroy_plan(pf); fftw_destroy_plan(pb);
  return buf;
}
/* phi = -s(|Lambda|) f with s(x) = sum_l w_l exp(-a_l x): the exponential sum applied exactly */
static std::vector<double> poisson_expsum(const std::vector<double>& f, int n, const std::vector<double>& lam,
                                          const ExpSumQuadrature& q) {
  std::vector<double> buf(f);
  fftw_plan pf = fftw_plan_r2r_3d(n, n, n, buf.data(), buf.data(), FFTW_REDFT10, FFTW_REDFT10, FFTW_REDFT10, FFTW_ESTIMATE);
  fftw_plan pb = fftw_plan_r2r_3d(n, n, n, buf.data(), buf.data(), FFTW_REDFT01, FFTW_REDFT01, FFTW_REDFT01, FFTW_ESTIMATE);
  fftw_execute_r2r(pf, buf.data(), buf.data());
  const double sc = 1.0 / (8.0 * n * n * n);
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++) {
    const size_t id = ((size_t)i * n + j) * n + k;
    const double x = std::fabs(lam[i]) + std::fabs(lam[j]) + std::fabs(lam[k]);
    double s = 0; for (int l = 0; l < q.L; l++) s += q.weights[l] * std::exp(-q.alphas[l] * x);
    buf[id] = (i + j + k == 0) ? 0.0 : -s * buf[id] * sc;
  }
  fftw_execute_r2r(pb, buf.data(), buf.data());
  fftw_destroy_plan(pf); fftw_destroy_plan(pb);
  return buf;
}

/* truncated HOSVD of a dense array (Gram matrices of the unfoldings), returned dense */
static std::vector<double> hosvd_dense(const std::vector<double>& X, const int m[3], int r) {
  DenseMat U[3];
  for (int mode = 0; mode < 3; mode++) {
    const int nm = m[mode];
    DenseMat G(nm, nm);
    if (mode == 0) {                       /* column-major (m1 m2) x m0 */
      const int K = m[1] * m[2];
      dg('T', 'N', nm, nm, K, 1.0, X.data(), K, X.data(), K, 0.0, G.ptr(), nm);
    } else if (mode == 2) {                /* column-major m2 x (m0 m1) */
      const int K = m[0] * m[1];
      dg('N', 'T', nm, nm, K, 1.0, X.data(), nm, X.data(), nm, 0.0, G.ptr(), nm);
    } else {                               /* per i: column-major m2 x m1 slice */
      for (int i = 0; i < m[0]; i++)
        dg('T', 'N', nm, nm, m[2], 1.0, X.data() + (size_t)i * m[1] * m[2], m[2],
           X.data() + (size_t)i * m[1] * m[2], m[2], i ? 1.0 : 0.0, G.ptr(), nm);
    }
    std::vector<double> w(nm);
    int lwork = -1, info; double q;
    const char jv = 'V', up = 'U';
    dsyev_(&jv, &up, &nm, G.ptr(), &nm, w.data(), &q, &lwork, &info);
    lwork = (int)q; std::vector<double> work(lwork);
    dsyev_(&jv, &up, &nm, G.ptr(), &nm, w.data(), work.data(), &lwork, &info);
    const int rk = std::min(r, nm);
    U[mode] = DenseMat(nm, rk);
    for (int j = 0; j < rk; j++)
      for (int i = 0; i < nm; i++) U[mode](i, j) = G(i, nm - 1 - j);
  }
  /* P X = X x_k U_k U_k^T, mode by mode on the dense array */
  std::vector<double> Y(X), T;
  for (int mode = 0; mode < 3; mode++) {
    const int nm = m[mode], rk = U[mode].cols;
    DenseMat P(nm, nm);
    dg('N', 'T', nm, nm, rk, 1.0, U[mode].ptr(), nm, U[mode].ptr(), nm, 0.0, P.ptr(), nm);
    T.assign(Y.size(), 0.0);
    if (mode == 0) { const int K = m[1] * m[2]; dg('N', 'N', K, nm, nm, 1.0, Y.data(), K, P.ptr(), nm, 0.0, T.data(), K); }
    else if (mode == 2) { const int K = m[0] * m[1]; dg('N', 'N', nm, K, nm, 1.0, P.ptr(), nm, Y.data(), nm, 0.0, T.data(), nm); }
    else for (int i = 0; i < m[0]; i++)
      dg('N', 'N', m[2], nm, nm, 1.0, Y.data() + (size_t)i * m[1] * m[2], m[2], P.ptr(), nm, 0.0,
         T.data() + (size_t)i * m[1] * m[2], m[2]);
    Y.swap(T);
  }
  return Y;
}

/* ---------- Krylov Galerkin solve in the cosine basis ---------- */
/* append the orthonormalized part of W to the orthonormal columns of V */
static void append_block(DenseMat& V, const DenseMat& W) {
  const int n = W.rows, b = W.cols, d = V.cols;
  if (b == 0 || d >= n) return;
  /* scale-free deflation: columns normalized first */
  DenseMat Wp = W;
  for (int j = 0; j < b; j++) {
    double s = 0; for (int i = 0; i < n; i++) s += Wp(i, j) * Wp(i, j);
    s = std::sqrt(s); if (s > 0) for (int i = 0; i < n; i++) Wp(i, j) /= s;
  }
  for (int pass = 0; pass < 2 && d > 0; pass++) {   /* two-pass block Gram-Schmidt */
    std::vector<double> H((size_t)d * b);
    dg('T', 'N', d, b, n, 1.0, V.ptr(), n, Wp.ptr(), n, 0.0, H.data(), d);
    dg('N', 'N', n, b, d, -1.0, V.ptr(), n, H.data(), d, 1.0, Wp.ptr(), n);
  }
  DenseMat Us; std::vector<double> s;
  Wp.svd_u_only(Us, s);                              /* thin SVD, s descending */
  int keep = 0;
  while (keep < (int)s.size() && keep < n - d && s[keep] > 1e-10) keep++;
  if (keep == 0) return;
  DenseMat Q(n, keep);
  std::copy(Us.data.begin(), Us.data.begin() + (size_t)n * keep, Q.data.begin());
  if (d > 0) {                                       /* re-orthogonalize, then QR of a well-conditioned block */
    std::vector<double> H((size_t)d * keep);
    dg('T', 'N', d, keep, n, 1.0, V.ptr(), n, Q.ptr(), n, 0.0, H.data(), d);
    dg('N', 'N', n, keep, d, -1.0, V.ptr(), n, H.data(), d, 1.0, Q.ptr(), n);
  }
  DenseMat Qo, R; Q.qr(Qo, R);
  DenseMat Vn(n, d + Qo.cols);
  std::copy(V.data.begin(), V.data.end(), Vn.data.begin());
  std::copy(Qo.data.begin(), Qo.data.end(), Vn.data.begin() + (size_t)n * d);
  V = std::move(Vn);
}

/* C x_0 M0 x_1 M1 x_2 M2, cores with the first index fastest */
static std::vector<double> core_transform(const std::vector<double>& C, const int r[3], const DenseMat M[3]) {
  const int d0 = M[0].rows, d1 = M[1].rows, d2 = M[2].rows;
  std::vector<double> T1((size_t)d0 * r[1] * r[2]), T2((size_t)d0 * d1 * r[2]), out((size_t)d0 * d1 * d2);
  dg('N', 'N', d0, r[1] * r[2], r[0], 1.0, M[0].ptr(), d0, C.data(), r[0], 0.0, T1.data(), d0);
  for (int c = 0; c < r[2]; c++)
    dg('N', 'T', d0, d1, r[1], 1.0, T1.data() + (size_t)c * d0 * r[1], d0, M[1].ptr(), d1, 0.0,
       T2.data() + (size_t)c * d0 * d1, d0);
  dg('N', 'T', d0 * d1, d2, r[2], 1.0, T2.data(), d0 * d1, M[2].ptr(), d2, 0.0, out.data(), d0 * d1);
  return out;
}

struct KrylovResult { TuckerTensor3D phi_hat; double t_basis = 0, t_galerkin = 0; int d[3] = {0, 0, 0}; };

/* kind 'E' extended, 'R' rational; j blocks */
static KrylovResult krylov_solve(const std::vector<TuckerTensor3D>& fh, const std::vector<double>* lam[3],
                                 char kind, int j, double h) {
  KrylovResult res;
  const int n = (int)lam[0]->size();
  auto t0 = Clock::now();
  DenseMat Ub[3];
  for (int k = 0; k < 3; k++) {
    std::vector<double> a(n);
    double amin = 1e300;
    for (int i = 0; i < n; i++) { a[i] = std::fabs((*lam[k])[i]); if (a[i] > 1e-12) amin = std::min(amin, a[i]); }
    const double amax = 8.0 / (h * h);
    int cols = 0; for (const auto& f : fh) cols += f.r[k];
    DenseMat B0(n, cols); int off = 0;
    for (const auto& f : fh) { std::copy(f.U[k].data.begin(), f.U[k].data.end(), B0.data.begin() + (size_t)off * n); off += f.r[k]; }
    DenseMat V(n, 0);
    if (kind == 'F') { V = DenseMat(n, n); for (int i = 0; i < n; i++) V(i, i) = 1.0; }
    else append_block(V, B0);
    DenseMat B(n, V.cols); std::copy(V.data.begin(), V.data.end(), B.data.begin());
    auto apply = [&](const DenseMat& X, double sig, int pw) {   /* pw = -1: (A+sig)^+, +1: A */
      DenseMat Y = X;
      for (int c = 0; c < X.cols; c++) for (int i = 0; i < n; i++) {
        double v = X(i, c);
        if (pw > 0) v *= a[i];
        else { const double den = a[i] + sig; v = (den > 1e-12) ? v / den : 0.0; }
        Y(i, c) = v;
      }
      return Y;
    };
    auto orth_last = [&](int from) {          /* the columns appended since `from` */
      DenseMat L(n, V.cols - from);
      std::copy(V.data.begin() + (size_t)from * n, V.data.end(), L.data.begin());
      return L;
    };
    if (kind == 'F') {
    } else if (kind == 'E') {
      DenseMat lastInv = B, lastPos = B;
      for (int blk = 1; blk < j; blk++) {
        const int from = V.cols;
        if (blk % 2 == 1) { append_block(V, apply(lastInv, 0.0, -1)); lastInv = orth_last(from); }
        else              { append_block(V, apply(lastPos, 0.0, +1)); lastPos = orth_last(from); }
        if (V.cols == from) break;
      }
    } else {
      std::vector<double> sh;
      if (j >= 2) sh.push_back(0.0);
      const int ns = j - 2;
      for (int s = 0; s < ns; s++)
        sh.push_back(ns == 1 ? std::sqrt(amin * amax)
                             : amin * std::pow(amax / amin, (double)s / (ns - 1)));
      for (double s : sh) append_block(V, apply(B, s, -1));
    }
    /* Ritz basis: T = V^T A V = W Theta W^T, U = V W */
    const int d = V.cols;
    DenseMat AV = apply(V, 0.0, +1), T(d, d);
    dg('T', 'N', d, d, n, 1.0, V.ptr(), n, AV.ptr(), n, 0.0, T.ptr(), d);
    std::vector<double> th(d); int lwork = -1, info; double q; const char jv = 'V', up = 'U';
    dsyev_(&jv, &up, &d, T.ptr(), &d, th.data(), &q, &lwork, &info);
    lwork = (int)q; std::vector<double> work(lwork);
    dsyev_(&jv, &up, &d, T.ptr(), &d, th.data(), work.data(), &lwork, &info);
    Ub[k] = DenseMat(n, d);
    dg('N', 'N', n, d, d, 1.0, V.ptr(), n, T.ptr(), d, 0.0, Ub[k].ptr(), n);
    res.phi_hat.U[k] = Ub[k];
    res.d[k] = d;
    /* stash the Ritz values in the core vector for the solve below */
    if (k == 0) res.phi_hat.core.clear();
    res.phi_hat.core.insert(res.phi_hat.core.end(), th.begin(), th.end());
  }
  res.t_basis = ms_since(t0);
  auto t1 = Clock::now();
  std::vector<double> th(res.phi_hat.core);
  const double* th0 = th.data(); const double* th1 = th0 + res.d[0]; const double* th2 = th1 + res.d[1];
  const int d0 = res.d[0], d1 = res.d[1], d2 = res.d[2];
  std::vector<double> ft((size_t)d0 * d1 * d2, 0.0);
  for (const auto& f : fh) {
    DenseMat M[3];
    for (int k = 0; k < 3; k++) {
      M[k] = DenseMat(res.d[k], f.r[k]);
      dg('T', 'N', res.d[k], f.r[k], n, 1.0, Ub[k].ptr(), n, f.U[k].ptr(), n, 0.0, M[k].ptr(), res.d[k]);
    }
    std::vector<double> c = core_transform(f.core, f.r, M);
    for (size_t i = 0; i < c.size(); i++) ft[i] += c[i];
  }
  const double thmax = th0[d0 - 1] + th1[d1 - 1] + th2[d2 - 1];
  for (int c = 0; c < d2; c++) for (int b = 0; b < d1; b++) for (int a = 0; a < d0; a++) {
    const double den = th0[a] + th1[b] + th2[c];
    double& y = ft[a + (size_t)d0 * (b + (size_t)d1 * c)];
    y = (den > 1e-13 * thmax) ? -y / den : 0.0;          /* phi = Delta^{-1} f = -A^{-1} f */
  }
  res.phi_hat.n[0] = res.phi_hat.n[1] = res.phi_hat.n[2] = n;
  for (int k = 0; k < 3; k++) res.phi_hat.r[k] = res.d[k];
  res.phi_hat.core = std::move(ft);
  res.t_galerkin = ms_since(t1);
  return res;
}

struct Snap { int step; double t; int stage; TuckerTensor3D u[3]; };

int main(int argc, char** argv) {
  const int N = (argc > 1) ? std::atoi(argv[1]) : 32;
  const int Re = (argc > 2) ? std::atoi(argv[2]) : 1000;
  const int r = (argc > 3) ? std::atoi(argv[3]) : 8;
  const double Tfin = (argc > 4) ? std::atof(argv[4]) : 2.0;
  std::vector<int> blocks = {2, 3, 4, 6, 8};
  if (argc > 5) { blocks.clear(); std::string s = argv[5]; size_t p = 0;
    while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); blocks.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; } }

  const double h = 1.0 / N, U_lid = 1.0, nu = U_lid / Re;
  const double dt = std::min(0.2 * h * h / nu, 0.3 * h);
  const int nsteps = (int)(Tfin / dt) + 1;
  std::vector<int> cap = {std::max(1, nsteps / 20), nsteps / 4, nsteps - 1};
  std::printf("test_poisson_krylov: N=%d Re=%d r=%d T=%.2f dt=%.3e steps=%d, captures at steps %d %d %d\n",
              N, Re, r, Tfin, dt, nsteps, cap[0], cap[1], cap[2]);

  srand(1);
  DLRAMomentum dlra;
  dlra.init(N, N, N, h, h, h, nu, dt, r, r, r, U_lid);
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r, r, r, 30);
  dlra.pv_coupling.set_piso();
  std::vector<Snap> snaps;
  int cur = 0;
  dlra.pv_coupling.div_hook = [&](int j, const TuckerTensor3D& u, const TuckerTensor3D& v, const TuckerTensor3D& w) {
    if (j > 1) return;
    if (std::find(cap.begin(), cap.end(), cur) == cap.end()) return;
    Snap s; s.step = cur; s.t = (cur + 1) * dt; s.stage = j; s.u[0] = u; s.u[1] = v; s.u[2] = w;
    snaps.push_back(s);
  };
  auto ts = Clock::now();
  for (cur = 0; cur < nsteps; cur++) dlra.step_piso_tucker();
  std::printf("  simulation: %.1f s\n", ms_since(ts) / 1000);
  dlra.pv_coupling.div_hook = nullptr;

  LowRankPoissonSolver& ps = dlra.pv_coupling.poisson;
  const std::vector<double>* lam[3] = {&ps.lam_x, &ps.lam_y, &ps.lam_z};
  ExpSumQuadrature q12; q12.compute(ps.sigma_min, ps.sigma_max, 12);
  const ExpSumQuadrature& q20 = ps.quad_sketch;

  const bool nodev = N > 256 || std::getenv("KRYLOV_NODEV");
  const bool timeonly = std::getenv("KRYLOV_TIMEONLY") != nullptr;
  if (nodev) std::printf("  (dev_c not computed: dense HOSVD too costly at this size)\n");
  for (const Snap& S : snaps) {
    /* RHS terms and dense references */
    TuckerTensor3D terms[3];
    divergence_terms_tucker(S.u[0], S.u[1], S.u[2], h, h, h, terms);
    if (timeonly) goto timing;
    {
    std::vector<double> f((size_t)N * N * N, 0.0);
    for (int t = 0; t < 3; t++) { std::vector<double> x = dense(terms[t]); for (size_t i = 0; i < f.size(); i++) f[i] += x[i]; }
    const double fn = nrm(f);
    std::vector<double> phx = poisson_exact(f, N, *lam[0]);
    std::vector<double> us[3], Xex[3], Pex[3], gex[3];
    double gexn2 = 0, terr[3];
    int shp[3][3];
    for (int c = 0; c < 3; c++) {
      for (int k = 0; k < 3; k++) shp[c][k] = S.u[c].n[k];
      us[c] = dense(S.u[c]);
      gex[c] = grad_c(phx, N, h, c);
      double s = 0; for (double x : gex[c]) s += x * x; gexn2 += s;
      Xex[c].resize(us[c].size());
      for (size_t i = 0; i < us[c].size(); i++) Xex[c][i] = us[c][i] - gex[c][i];
      if (!nodev) { Pex[c] = hosvd_dense(Xex[c], shp[c], r); terr[c] = dnrm(Xex[c], Pex[c]); }
      else terr[c] = NAN;
    }
    std::printf("\n--- t=%.3f (step %d), input of correction %d: |div u*| = %.3e, |G phi| / |u*| = %.2e, "
                "truncation err/|X|: u %.1e v %.1e w %.1e\n", S.t, S.step, S.stage + 1, fn,
                std::sqrt(gexn2) / std::sqrt(nrm(us[0]) * nrm(us[0]) + nrm(us[1]) * nrm(us[1]) + nrm(us[2]) * nrm(us[2])),
                terr[0] / nrm(Xex[0]), terr[1] / nrm(Xex[1]), terr[2] / nrm(Xex[2]));
    std::printf("  %-14s %4s %6s  %9s  %9s  %9s %9s %9s\n", "method", "blk", "dim", "rho", "eE", "dev_u", "dev_v", "dev_w");
    auto report = [&](const char* name, int blk, int dim, const std::vector<double>& ph) {
      std::vector<double> L = lap(ph, N, h);
      double rr = 0; for (size_t i = 0; i < L.size(); i++) { double d = f[i] - L[i]; rr += d * d; }
      double ee = 0, dev[3];
      for (int c = 0; c < 3; c++) {
        std::vector<double> g = grad_c(ph, N, h, c);
        ee += std::pow(dnrm(g, gex[c]), 2);
        std::vector<double> X(us[c].size());
        for (size_t i = 0; i < X.size(); i++) X[i] = us[c][i] - g[i];
        dev[c] = nodev ? NAN : dnrm(hosvd_dense(X, shp[c], r), Pex[c]) / terr[c];
      }
      char b1[8] = "-", b2[8] = "-";
      if (blk > 0) std::snprintf(b1, 8, "%d", blk);
      if (dim > 0) std::snprintf(b2, 8, "%d", dim);
      std::printf("  %-14s %4s %6s  %9.2e  %9.2e  %9.2e %9.2e %9.2e\n", name, b1, b2, std::sqrt(rr) / fn,
                  std::sqrt(ee / gexn2), dev[0], dev[1], dev[2]);
      std::fflush(stdout);
    };
    report("exact", 0, 0, phx);
    report("expsum L=20", 0, 0, poisson_expsum(f, N, *lam[0], q20));
    report("expsum L=12", 0, 0, poisson_expsum(f, N, *lam[0], q12));
    std::vector<TuckerTensor3D> fh;
    for (int t = 0; t < 3; t++) fh.push_back(ps.tucker_dct(terms[t]));
    if (std::getenv("KRYLOV_DEBUG")) {
      KrylovResult K = krylov_solve(fh, lam, 'F', 1, h);
      report("full basis", 1, K.d[0], dense(ps.tucker_idct(K.phi_hat)));
    }
    for (char kind : {'E', 'R'})
      for (int j : blocks) {
        KrylovResult K = krylov_solve(fh, lam, kind, j, h);
        TuckerTensor3D phi = ps.tucker_idct(K.phi_hat);
        char name[32]; std::snprintf(name, 32, "%s j=%d", kind == 'E' ? "extended" : "rational", j);
        report(name, j, K.d[0], dense(phi));
      }
    /* production corrector: its kept velocities directly */
    {
      int s[3];
      for (int k = 0; k < 3; k++) s[k] = 2 * std::max(std::max(terms[0].r[k], terms[1].r[k]), terms[2].r[k]);
      const TuckerTensor3D* const st[3] = {&S.u[0], &S.u[1], &S.u[2]};
      TuckerTensor3D p, out[3];
      ps.solve_and_correct_joint(terms, 3, 1.0, s, 20, st, -1.0, 20, p, out);
      double dev[3];
      for (int c = 0; c < 3; c++) dev[c] = nodev ? NAN : dnrm(dense(out[c]), Pex[c]) / terr[c];
      std::printf("  %-14s %4s %6s  %9s  %9s  %9.2e %9.2e %9.2e   (rounded by sketch, not HOSVD)\n",
                  "production", "-", "-", "-", "-", dev[0], dev[1], dev[2]);
    }

    }
    timing:
    /* timing on the last stage-0 capture: a complete correction */
    if (&S == &snaps.back() || (S.stage == 0 && S.step == cap.back())) {
      if (S.stage != 0) continue;
      std::printf("  cost of one complete correction (p' at 2r, u, v, w at r), single core:\n");
      int s[3];
      for (int k = 0; k < 3; k++) s[k] = 2 * std::max(std::max(terms[0].r[k], terms[1].r[k]), terms[2].r[k]);
      const TuckerTensor3D* const st[3] = {&S.u[0], &S.u[1], &S.u[2]};
      double best = 1e30;
      for (int rep = 0; rep < 3; rep++) {
        TuckerTensor3D p, out[3];
        auto t0 = Clock::now();
        ps.solve_and_correct_joint(terms, 3, 1.0, s, 20, st, -1.0, 20, p, out);
        best = std::min(best, ms_since(t0));
      }
      std::printf("    %-14s %8.1f ms\n", "production", best);
      for (char kind : {'E', 'R'})
        for (int j : blocks) {
          double tb = 1e30, tg = 1e30, tr = 1e30, tt = 1e30;
          for (int rep = 0; rep < 2; rep++) {
            auto t0 = Clock::now();
            std::vector<TuckerTensor3D> fh2;
            for (int t = 0; t < 3; t++) fh2.push_back(ps.tucker_dct(terms[t]));
            KrylovResult K = krylov_solve(fh2, lam, kind, j, h);
            auto t1 = Clock::now();
            /* p' at rank 2r and u, v, w at rank r: the same joint rounding as
             * production, with the Galerkin solution as the single plain term */
            std::vector<TuckerSumGroup> gp = {TuckerSumGroup::single(K.phi_hat)};
            TuckerTensor3D p, out[3];
            ps.correct_joint_from_groups(gp, s, 20, st, -1.0, 20, p, out);
            auto t2 = Clock::now();
            tb = std::min(tb, K.t_basis); tg = std::min(tg, K.t_galerkin);
            tr = std::min(tr, std::chrono::duration<double, std::milli>(t2 - t1).count());
            tt = std::min(tt, std::chrono::duration<double, std::milli>(t2 - t0).count());
          }
          std::printf("    %-8s j=%-2d   %8.1f ms  (basis %.1f, Galerkin %.1f, joint rounding %.1f)\n",
                      kind == 'E' ? "extended" : "rational", j, tt, tb, tg, tr);
        }
    }
  }
  return 0;
}
