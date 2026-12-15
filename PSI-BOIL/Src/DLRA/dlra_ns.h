/*============================================================================
 * dlra_ns.h — DLRA-DEIM Solver for 3D Incompressible NS in PSI-BOIL
 *============================================================================
 *
 * This is the main integration point between the Tucker DLRA-DEIM method
 * and PSI-BOIL's Navier-Stokes solver infrastructure.
 *
 * It provides:
 *   1. DLRAField — bridge between PSI-BOIL's val[i][j][k] and Tucker format
 *   2. PressureCorrectionSIMPLE — SIMPLE/PISO pressure-velocity coupling
 *      using low-rank Poisson solver (poisson_lowrank.h)
 *   3. DLRAMomentum — replacement for standard Momentum time stepping that
 *      evolves velocity in Tucker format using PERK-DEIM with
 *      SIMPLE/PISO pressure correction
 *
 * Interface to PSI-BOIL:
 *   - Reads velocity from Vector (val[i][j][k]) for convection evaluation
 *   - Writes Tucker-reconstructed velocity back into Vector
 *   - Pressure solve via low-rank Tucker Poisson (or PSI-BOIL's Pressure)
 *   - Respects PSI-BOIL's BndCnd for boundary conditions
 *
 * Two convection evaluation modes:
 *   - Full evaluation (step_perk2): reconstruct O(n³), evaluate everywhere
 *   - DEIM-projected (step_perk2_deim_tucker): evaluate only at DEIM-selected
 *     slices using Tucker slice extraction, O(r·n²) cost per component
 *============================================================================*/
#ifndef DLRA_NS_H
#define DLRA_NS_H

#include "tucker.h"
#include "deim.h"
#include "perk_integrator.h"
#include "poisson_lowrank.h"
#include <cmath>
#include <iostream>
#include <functional>
#include <numeric>

/* When building standalone (without PSI-BOIL), define real as double */
#ifndef PSIBOIL_REAL_DEFINED
typedef double real;
#endif

/*============================================================================
 * DLRAField: bridge between PSI-BOIL 3D arrays and Tucker tensors
 *
 * Handles the conversion between:
 *   - PSI-BOIL's val[i][j][k] (with buffer zones, staggering offsets)
 *   - Tucker's flat row-major arrays of interior points only
 *============================================================================*/
class DLRAField {
 public:
  /* Interior dimensions (excluding boundary ghost cells) */
  int ni, nj, nk;

  /* PSI-BOIL index ranges (si..ei inclusive) */
  int si, ei, sj, ej, sk, ek;

  /*------------------------------------------------------------------------
   * Initialize from PSI-BOIL index ranges
   *----------------------------------------------------------------------*/
  void init(int si_, int ei_, int sj_, int ej_, int sk_, int ek_) {
    si = si_; ei = ei_; sj = sj_; ej = ej_; sk = sk_; ek = ek_;
    ni = ei - si + 1;
    nj = ej - sj + 1;
    nk = ek - sk + 1;
  }

  /*------------------------------------------------------------------------
   * Copy interior of PSI-BOIL array to flat row-major array
   *----------------------------------------------------------------------*/
  void psiboil_to_flat(real*** val, double* flat) const {
    for (int i = si; i <= ei; i++)
      for (int j = sj; j <= ej; j++)
        for (int k = sk; k <= ek; k++)
          flat[(i-si)*nj*nk + (j-sj)*nk + (k-sk)] = val[i][j][k];
  }

  /*------------------------------------------------------------------------
   * Copy flat row-major array to interior of PSI-BOIL array
   *----------------------------------------------------------------------*/
  void flat_to_psiboil(const double* flat, real*** val) const {
    for (int i = si; i <= ei; i++)
      for (int j = sj; j <= ej; j++)
        for (int k = sk; k <= ek; k++)
          val[i][j][k] = flat[(i-si)*nj*nk + (j-sj)*nk + (k-sk)];
  }

  /*------------------------------------------------------------------------
   * Reconstruct Tucker tensor into PSI-BOIL array (interior only)
   *----------------------------------------------------------------------*/
  void tucker_to_psiboil(const TuckerTensor3D& T, real*** val) const {
    std::vector<double> flat(ni * nj * nk);
    T.to_full(flat.data());
    flat_to_psiboil(flat.data(), val);
  }

  /*------------------------------------------------------------------------
   * Build Tucker approximation from PSI-BOIL array
   *----------------------------------------------------------------------*/
  TuckerTensor3D psiboil_to_tucker(real*** val, int r1, int r2, int r3) const {
    std::vector<double> flat(ni * nj * nk);
    psiboil_to_flat(val, flat.data());
    return TuckerTensor3D::hosvd(flat.data(), ni, nj, nk, r1, r2, r3);
  }
};

/*============================================================================
 * DiffusionOperators: 1D Laplacian matrices for the staggered grid
 *
 * Builds the operators needed for the Kronecker-sum factorization:
 *   L_u = nu * (D2x_u ⊗ I ⊗ I + I ⊗ D2y_u ⊗ I + I ⊗ I ⊗ D2z_u)
 *============================================================================*/
class DiffusionOperators {
 public:
  /* 1D Laplacians for each velocity component and direction */
  DenseMat D2[3][3]; /* D2[comp][dir]: comp=0,1,2 for u,v,w; dir=0,1,2 for x,y,z */

  /*------------------------------------------------------------------------
   * Build periodic 1D Laplacian: -2/h² on diagonal, 1/h² off-diagonal,
   * with wrap-around at corners (circulant matrix).
   *----------------------------------------------------------------------*/
  static DenseMat build_laplacian_periodic(int n, double h) {
    DenseMat D(n, n);
    double coeff = 1.0 / (h * h);
    for (int i = 0; i < n; i++) {
      D(i, i) = -2.0 * coeff;
      D(i, (i+1) % n) += coeff;
      D(i, (i-1+n) % n) += coeff;
    }
    return D;
  }

  /*------------------------------------------------------------------------
   * Build standard 1D Laplacian: -2/h² on diagonal, 1/h² off-diagonal
   *----------------------------------------------------------------------*/
  static DenseMat build_laplacian_dirichlet(int n, double h) {
    DenseMat D(n, n);
    double coeff = 1.0 / (h * h);
    for (int i = 0; i < n; i++) {
      D(i, i) = -2.0 * coeff;
      if (i > 0) D(i, i-1) = coeff;
      if (i < n-1) D(i, i+1) = coeff;
    }
    return D;
  }

  /*------------------------------------------------------------------------
   * Build 1D Laplacian with ghost-cell BCs for cell-face staggered points
   *----------------------------------------------------------------------*/
  static DenseMat build_laplacian_ghost(int n, double h) {
    DenseMat D = build_laplacian_dirichlet(n, h);
    double coeff = 1.0 / (h * h);
    D(0, 0) -= coeff;        /* ghost: u[-1] = -u[0]  (no-slip wall, odd reflection) */
    D(n-1, n-1) -= coeff;    /* ghost: u[n] = -u[n-1] */
    return D;
  }

  /*------------------------------------------------------------------------
   * Free-slip (symmetry) ghost-cell Laplacian for a TANGENTIAL velocity at a
   * free-slip wall: even reflection u[-1] = +u[0] => d(u)/dn = 0 (Neumann).
   * Used for the spanwise (y) direction of the tangential u/w components in the
   * quasi-2D cavity, so the flow is y-invariant and the mid-plane IS the 2D
   * lid-driven cavity (exact Ghia reference).  Normal component (v) keeps the
   * Dirichlet (no-penetration v=0) BC.  (DLRA_CAV_SPANWISE=freeslip)
   *----------------------------------------------------------------------*/
  static DenseMat build_laplacian_ghost_freeslip(int n, double h) {
    DenseMat D = build_laplacian_dirichlet(n, h);
    double coeff = 1.0 / (h * h);
    D(0, 0) += coeff;        /* ghost: u[-1] = +u[0]  (free-slip wall, even reflection) */
    D(n-1, n-1) += coeff;    /* ghost: u[n] = +u[n-1] */
    return D;
  }

  /*------------------------------------------------------------------------
   * Initialize for a uniform grid with given interior sizes
   *
   * For a MAC staggered grid:
   *   u interior: (nx-1, ny, nz)
   *     x: Dirichlet (nx-1 points), y: ghost (ny points), z: ghost (nz points)
   *   v interior: (nx, ny-1, nz)
   *     x: ghost, y: Dirichlet, z: ghost
   *   w interior: (nx, ny, nz-1)
   *     x: ghost, y: ghost, z: Dirichlet
   *----------------------------------------------------------------------*/
  void init_uniform(int nx, int ny, int nz, double dx, double dy, double dz,
                    bool y_freeslip = false) {
    /* Spanwise (y) operator for the TANGENTIAL components u,w: free-slip
     * (even reflection, Neumann) for the quasi-2D cavity, else no-slip ghost. */
    auto ghost_y = [&](int n, double h) {
      return y_freeslip ? build_laplacian_ghost_freeslip(n, h)
                        : build_laplacian_ghost(n, h);
    };

    /* u-component: interior (nx-1, ny, nz) */
    D2[0][0] = build_laplacian_dirichlet(nx - 1, dx);
    D2[0][1] = ghost_y(ny, dy);                       /* y: tangential -> free-slip option */
    D2[0][2] = build_laplacian_ghost(nz, dz);

    /* v-component: interior (nx, ny-1, nz) -- y is NORMAL: keep Dirichlet (v=0, no penetration) */
    D2[1][0] = build_laplacian_ghost(nx, dx);
    D2[1][1] = build_laplacian_dirichlet(ny - 1, dy);
    D2[1][2] = build_laplacian_ghost(nz, dz);

    /* w-component: interior (nx, ny, nz-1) */
    D2[2][0] = build_laplacian_ghost(nx, dx);
    D2[2][1] = ghost_y(ny, dy);                       /* y: tangential -> free-slip option */
    D2[2][2] = build_laplacian_dirichlet(nz - 1, dz);
  }

  /*------------------------------------------------------------------------
   * The same operators as init_uniform, as tridiagonal bands (O(n) memory):
   * what DLRAMomentum hands to its integrators (2026-12-02).
   *----------------------------------------------------------------------*/
  Tridiag T2[3][3];
  static Tridiag tri_laplacian(int n, double h, double end) {
    const double c = 1.0 / (h * h);
    Tridiag T;
    T.di.assign(n, -2.0 * c);
    T.lo.assign(n > 0 ? n - 1 : 0, c);
    T.up.assign(n > 0 ? n - 1 : 0, c);
    if (n > 0) { T.di[0] += end * c; T.di[n - 1] += end * c; }
    return T;
  }
  void init_uniform_bands(int nx, int ny, int nz, double dx, double dy, double dz,
                          bool y_freeslip = false) {
    /* end-diagonal correction: 0 Dirichlet (faces), -1 no-slip ghost
     * (build_laplacian_ghost), +1 free-slip ghost (..._ghost_freeslip) */
    const double gy = y_freeslip ? 1.0 : -1.0;
    T2[0][0] = tri_laplacian(nx - 1, dx, 0.0);
    T2[0][1] = tri_laplacian(ny, dy, gy);
    T2[0][2] = tri_laplacian(nz, dz, -1.0);
    T2[1][0] = tri_laplacian(nx, dx, -1.0);
    T2[1][1] = tri_laplacian(ny - 1, dy, 0.0);
    T2[1][2] = tri_laplacian(nz, dz, -1.0);
    T2[2][0] = tri_laplacian(nx, dx, -1.0);
    T2[2][1] = tri_laplacian(ny, dy, gy);
    T2[2][2] = tri_laplacian(nz - 1, dz, 0.0);
  }

  /*------------------------------------------------------------------------
   * Initialize for periodic BCs (all components on same N×N×N grid).
   * Used for Taylor-Green vortex and similar periodic benchmarks.
   *----------------------------------------------------------------------*/
  void init_periodic(int nx, int ny, int nz, double dx, double dy, double dz) {
    for (int comp = 0; comp < 3; comp++) {
      D2[comp][0] = build_laplacian_periodic(nx, dx);
      D2[comp][1] = build_laplacian_periodic(ny, dy);
      D2[comp][2] = build_laplacian_periodic(nz, dz);
    }
  }

  /*------------------------------------------------------------------------
   * Initialize from PSI-BOIL Domain (non-uniform grid)
   * Uses actual cell spacings from the grid.
   *----------------------------------------------------------------------*/
  void init_from_domain(
      const double* dxc, int nx,   /* cell widths in x, num cells */
      const double* dyc, int ny,
      const double* dzc, int nz,
      int si_u, int ei_u,          /* interior ranges for u,v,w */
      int sj_u, int ej_u,
      int sk_u, int ek_u) {
    /* For non-uniform grids, the Laplacian stencil uses variable spacings.
     * This is a simplified version assuming quasi-uniform grids.
     * Full non-uniform support would build tri-diagonal matrices with
     * variable coefficients from dxc, dyc, dzc. */

    /* Average spacings as first approximation */
    double dx_avg = 0, dy_avg = 0, dz_avg = 0;
    for (int i = 0; i < nx; i++) dx_avg += dxc[i];
    for (int j = 0; j < ny; j++) dy_avg += dyc[j];
    for (int k = 0; k < nz; k++) dz_avg += dzc[k];
    dx_avg /= nx; dy_avg /= ny; dz_avg /= nz;

    init_uniform(nx, ny, nz, dx_avg, dy_avg, dz_avg);
  }
};

/*============================================================================
 * PressureCorrectionSIMPLE — SIMPLE/PISO pressure-velocity coupling
 *                            in Tucker format
 *
 * Implements the standard SIMPLE (Patankar 1980) and PISO (Issa 1986)
 * algorithms for pressure-velocity coupling, keeping everything in
 * Tucker low-rank format where possible.
 *
 * SIMPLE algorithm (one outer iteration):
 *   1. Momentum prediction: solve H*u* = rhs - ∇p^n  → u* (via PERK)
 *   2. Pressure correction: ∇²p' = (1/dt)·∇·u*       (low-rank Poisson)
 *   3. Correct velocity:    u = u* - dt·∇p'
 *   4. Correct pressure:    p^{n+1} = p^n + α_p·p'
 *   Repeat 1-4 for n_outer iterations.
 *
 * PISO algorithm (two corrector steps, no outer iterations):
 *   1. Momentum prediction → u*
 *   2. First corrector:  ∇²p'  = (1/dt)·∇·u*  → correct u, p
 *   3. Second corrector: ∇²p'' = (1/dt)·∇·u'  → correct u, p again
 *   (Second corrector accounts for neglected neighbor contributions.)
 *
 * For constant density ρ=1 on uniform grid, the momentum diagonal
 * coefficient a_P = V/dt, so d = V/a_P = dt. The pressure correction
 * equation becomes ∇²p' = (1/dt)∇·u* and the velocity correction
 * is u = u* - dt·∇p'.
 *
 * For variable a_P (non-uniform grids, implicit convection), one would
 * need to store d as a field and use a weighted Poisson equation.
 * This implementation covers the constant-coefficient case.
 *============================================================================*/
class PressureCorrectionSIMPLE {
 public:
  enum Algorithm { SIMPLE, PISO };

  Algorithm algorithm;

  /* Low-rank Poisson solver */
  LowRankPoissonSolver poisson;

  /* Grid info */
  int nx, ny, nz;
  double dx, dy, dz;
  double dt;

  /* Pressure field in Tucker format */
  TuckerTensor3D p_tk;
  bool p_initialized;

  /* SIMPLE under-relaxation factors */
  double alpha_p;  /* pressure (typ. 0.3 for SIMPLE, 1.0 for PISO) */
  double alpha_u;  /* velocity (typ. 0.7 for SIMPLE, 1.0 for PISO) */

  /* SIMPLE outer iterations */
  int n_outer;

  /* Tucker ranks for pressure and correction fields */
  int p_ranks[3];

  /* Diagnostics */
  double last_div_norm;
  double last_pcorr_norm;
  /* Divergence hook (review M7, 2026-10-04, env-wired by the benchmark):
   * called by couple() with the predicted velocity (j = 0) and after the
   * j-th correction with its rounded result (j >= 1).  Unset: nothing. */
  std::function<void(int, const TuckerTensor3D&, const TuckerTensor3D&,
                     const TuckerTensor3D&)> div_hook;

  /* Corrector diagnostic (Lemma 2, 2026-12-02), env DLRA_CORR_DIAG=1; sketched
   * solves, grids <= 128^3, the first two corrections of each step.  For the
   * j-th correction (couple() sets corr_j) with input Y = Y^(j-1), the same
   * correction without rounding is X = Y - D^T Theta D Y, Theta the
   * exponential sum the sketched solve rounds (solve_full_theta); with the
   * rounded result Y^(j):
   *   corr_e[j-1]    = e_j = ||Y^(j) - X||          (all three components),
   *   corr_de[j-1]   = ||D_h (Y^(j) - X)||          (what the bound uses
   *                                                   ||D_h|| e_j for),
   *   corr_dunr[j-1] = ||D_h X||                    (<= delta ||D_h Y||),
   *   corr_din[j-1]  = ||D_h Y^(j-1)||              (the input),
   * all volume-weighted, sqrt(dx dy dz) times the Euclidean norm, as the
   * benchmark's divergence L2; corr_delta = max |1 - lambda theta(lambda)|
   * on the grid's spectrum and corr_dnorm = 2 (dx^-2 + dy^-2 + dz^-2)^{1/2}.
   * Then ||D_h Y^(2)|| <= delta^2 ||D_h Y*|| + delta corr_dnorm e_1
   * + corr_dnorm e_2.  NaN when not computed.  Untimed; only reads. */
  bool corr_diag = [] {
    const char* e = std::getenv("DLRA_CORR_DIAG");
    return e && std::atoi(e) != 0;
  }();
  int corr_j = 0;
  double corr_e[2] = {NAN, NAN}, corr_de[2] = {NAN, NAN};
  double corr_dunr[2] = {NAN, NAN}, corr_din[2] = {NAN, NAN};
  double corr_delta = NAN, corr_dnorm = NAN;

  /* MAC divergence of dense interior faces u (nx-1,ny,nz), v (nx,ny-1,nz),
   * w (nx,ny,nz-1) into cells (nx,ny,nz): mac_diff_f2c in each direction. */
  void dense_div(const std::vector<double>* F, std::vector<double>& d) const {
    d.assign((size_t)nx * ny * nz, 0.0);
    const std::vector<double>& u = F[0];
    const std::vector<double>& v = F[1];
    const std::vector<double>& w = F[2];
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          double s = 0.0;
          const double ua = (i < nx - 1) ? u[(size_t)i * ny * nz + j * nz + k] : 0.0;
          const double ub = (i > 0) ? u[(size_t)(i - 1) * ny * nz + j * nz + k] : 0.0;
          s += (ua - ub) / dx;
          const double va = (j < ny - 1) ? v[(size_t)i * (ny - 1) * nz + j * nz + k] : 0.0;
          const double vb = (j > 0) ? v[(size_t)i * (ny - 1) * nz + (j - 1) * nz + k] : 0.0;
          s += (va - vb) / dy;
          const double wa = (k < nz - 1) ? w[(size_t)i * ny * (nz - 1) + j * (nz - 1) + k] : 0.0;
          const double wb = (k > 0) ? w[(size_t)i * ny * (nz - 1) + j * (nz - 1) + (k - 1)] : 0.0;
          s += (wa - wb) / dz;
          d[(size_t)i * ny * nz + j * nz + k] = s;
        }
  }

  void corr_record(int j, const TuckerTensor3D* const in[3],
                   const TuckerTensor3D* const out[3]) {
    const double wv = std::sqrt(dx * dy * dz);
    auto nrm = [](const std::vector<double>& a) {
      double s = 0.0;
      for (double x : a) s += x * x;
      return std::sqrt(s);
    };
    std::vector<double> Yi[3], Yo[3];
    for (int c = 0; c < 3; c++) {
      const TuckerTensor3D& T = *in[c];
      Yi[c].resize((size_t)T.n[0] * T.n[1] * T.n[2]);
      T.to_full(Yi[c].data());
      Yo[c].resize(Yi[c].size());
      out[c]->to_full(Yo[c].data());
    }
    /* X = Y - alpha_u dt G_h p, p = Theta-inverse of div(Y)/dt (sign of the
     * Laplacian's inverse), G_h the MAC gradient (mac_diff_c2f) */
    std::vector<double> d, rhs, p((size_t)nx * ny * nz);
    dense_div(Yi, d);
    rhs.resize(d.size());
    for (size_t i = 0; i < d.size(); i++) rhs[i] = d[i] / dt;
    poisson.solve_full_theta(rhs.data(), p.data());
    auto P = [&](int i, int jj, int k) { return p[(size_t)i * ny * nz + jj * nz + k]; };
    std::vector<double> X[3] = {Yi[0], Yi[1], Yi[2]};
    const double c = alpha_u * dt;
    for (int i = 0; i < nx - 1; i++)
      for (int jj = 0; jj < ny; jj++)
        for (int k = 0; k < nz; k++)
          X[0][(size_t)i * ny * nz + jj * nz + k] -= c * (P(i + 1, jj, k) - P(i, jj, k)) / dx;
    for (int i = 0; i < nx; i++)
      for (int jj = 0; jj < ny - 1; jj++)
        for (int k = 0; k < nz; k++)
          X[1][(size_t)i * (ny - 1) * nz + jj * nz + k] -= c * (P(i, jj + 1, k) - P(i, jj, k)) / dy;
    for (int i = 0; i < nx; i++)
      for (int jj = 0; jj < ny; jj++)
        for (int k = 0; k < nz - 1; k++)
          X[2][(size_t)i * ny * (nz - 1) + jj * (nz - 1) + k] -= c * (P(i, jj, k + 1) - P(i, jj, k)) / dz;
    std::vector<double> E[3];
    double e2 = 0.0;
    for (int cc = 0; cc < 3; cc++) {
      E[cc].resize(X[cc].size());
      for (size_t i = 0; i < X[cc].size(); i++) {
        E[cc][i] = Yo[cc][i] - X[cc][i];
        e2 += E[cc][i] * E[cc][i];
      }
    }
    std::vector<double> dE, dX;
    dense_div(E, dE);
    dense_div(X, dX);
    corr_e[j] = wv * std::sqrt(e2);
    corr_de[j] = wv * nrm(dE);
    corr_dunr[j] = wv * nrm(dX);
    corr_din[j] = wv * nrm(d);
    if (std::isnan(corr_delta)) {
      corr_delta = poisson.theta_delta();
      corr_dnorm = 2.0 * std::sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz));
    }
  }

  /* PISO iteration control */
  int max_piso_corrections;
  double piso_div_tol;

  /* Periodic BC mode (for Taylor-Green etc.) */
  bool periodic;

  /* Pressure-correction solve, env DLRA_POISSON_MODE:
   *   sketch (default    solve_sketched on the three UNMERGED divergence terms,
   *   since 2026-09-24)
   *                      one-pass rounding, pressure at rank sketch_mult * (max
   *                      component rank) per mode, the same L-term exp-sum as
   *                      natural unless DLRA_POISSON_SKETCH_L overrides it (cost
   *                      study 2026-09-23, docs/reports/cavity3d; A/B in
   *                      experiments/cavity3d/test_poisson_sketch and
   *                      experiments/paper_results/track_c_poisson_2026-09-23);
   *   natural            solve_natural on the merged divergence -- L-term
   *                      accumulation with a per-term SVD truncation, output at
   *                      natural rank: the path of every result up to
   *                      2026-09-22 (reproduce them with DLRA_POISSON_MODE=natural).
   * Periodic runs always use natural. */
  /*   exact              diagnostics only: dense DCT solve (solve_full) with a
   *                      full-rank Tucker pressure, then the standard gradient /
   *                      add / truncate -- the low-rank Poisson taken out of the
   *                      step entirely (grids <= 128^3). */
  enum PoissonMode { POISSON_NATURAL, POISSON_SKETCH, POISSON_EXACT };
  PoissonMode poisson_mode = POISSON_SKETCH;

  /* Shadow check (diagnostics only, DLRA_SHADOW_EVERY=k, grids <= 96^3): every
   * k-th sketched solve is repeated exactly (dense DCT, solve_full) and by
   * solve_natural, and what the step keeps -- T_r(u* - dt grad p) per component
   * -- is compared with the exact pressure's, relative to the error of that
   * truncation.  Validates the sketch on the solver's own right-hand sides. */
  int shadow_calls = 0;
  static int shadow_every() {
    static const int k = [] {
      const char* e = std::getenv("DLRA_SHADOW_EVERY");
      return e ? std::atoi(e) : 0;
    }();
    return k;
  }
  void shadow_poisson(const TuckerTensor3D& rhs_tk, const TuckerTensor3D& p_sk,
                      const TuckerTensor3D* star[3], const TuckerTensor3D* prod[3]) {
    std::vector<double> rhs((size_t)nx * ny * nz), pex(rhs.size());
    rhs_tk.to_full(rhs.data());
    poisson.solve_full(rhs.data(), pex.data());
    const TuckerTensor3D p_ex = TuckerTensor3D::hosvd(pex.data(), nx, ny, nz, nx, ny, nz);
    const TuckerTensor3D p_nat = poisson.solve_natural(rhs_tk);
    auto dense = [](const TuckerTensor3D& T) {
      std::vector<double> X((size_t)T.n[0] * T.n[1] * T.n[2]);
      T.to_full(X.data());
      return X;
    };
    auto dn = [](const std::vector<double>& a, const std::vector<double>& b) {
      double s = 0.0;
      for (size_t i = 0; i < a.size(); i++) { double d = a[i] - b[i]; s += d * d; }
      return std::sqrt(s);
    };
    const TuckerTensor3D* ps[3] = {&p_ex, &p_sk, &p_nat};
    TuckerTensor3D g[3][3];
    for (int m = 0; m < 3; m++)
      compute_pressure_gradient_tucker(*ps[m], dx, dy, dz, g[m][0], g[m][1], g[m][2]);
    std::printf("  [shadow poisson #%d] dev/trunc-err", shadow_calls - 1);
    for (int c = 0; c < 3; c++) {
      std::vector<double> keep[3], full_ex;
      for (int m = 0; m < 3; m++) {
        TuckerTensor3D full = star[c]->add(g[m][c].scaled(-alpha_u * dt));
        if (m == 0) full_ex = dense(full);
        keep[m] = dense(full.truncate(star[c]->r[0], star[c]->r[1], star[c]->r[2]));
      }
      const std::vector<double> kp = dense(*prod[c]);
      const double terr = dn(full_ex, keep[0]);
      std::printf("  %c: run %.2e s2r %.2e natural %.2e (trunc %.2e)", "uvw"[c],
                  dn(kp, keep[0]) / terr, dn(keep[1], keep[0]) / terr,
                  dn(keep[2], keep[0]) / terr,
                  terr / std::sqrt(std::inner_product(keep[0].begin(), keep[0].end(),
                                                      keep[0].begin(), 0.0)));
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  /* Rank of the pressure increment, in units of the velocity rank (env
   * DLRA_POISSON_SKETCH_MULT).  1 since 2026-12-02 (was 2): p + delta p is
   * truncated straight back to rank r, so a rank-2r delta p bought nothing
   * measurable (N = 32 three seeds, N = 64 Re = 1000), while its wider
   * sketch was the largest of the four targets; 1.1-1.2x faster per step at
   * N = 128-512. */
  int sketch_mult = 1;
  /* In sketch mode the velocity correction T_r(u* - dt grad p') is rounded
   * directly from the unassembled exp-sum (correct_velocity_sketched), with no
   * intermediate pressure rank; p' at rank sketch_mult*r is still formed for the
   * accumulated pressure p_tk, which is truncated to p_ranks anyway.
   * DLRA_POISSON_FUSED=0 restores gradient-of-truncated-p' + add + truncate. */
  bool fused_correction = true;
  bool joint_rounding = true;     /* env DLRA_JOINT_ROUNDING */
  /* Rank-adaptive variant (DLRAMomentum::step_simple_tucker_adaptive): with
   * p_energy_tol > 0 the accumulated pressure p + delta p is truncated by the
   * energy criterion (tolerance p_energy_tol, ranks in [p_rmin, p_ranks])
   * instead of to the fixed p_ranks. */
  double p_energy_tol = 0.0;
  int p_rmin = 1;
  /* Poisson solve of the joint corrector (env DLRA_POISSON_SOLVER):
   * 0 expsum (exponential sum on the full factors), 1 krylov (Galerkin in an
   * extended Krylov space, exact small solve), 2 hybrid (same space, the
   * exponential sum inside it); DLRA_KRYLOV_BLOCKS sets the blocks. */
  int poisson_solver = 0;
  int krylov_blocks = 2;
  /* Oversampling of the fused rounding: DLRA_FUSED_OVERSAMPLING, or
   * max(20, 2 r) when unset (<= 0). */
  int fused_oversampling_for(const TuckerTensor3D* const star[3]) const {
    int os = poisson.fused_oversampling;
    if (os <= 0) {
      int rmax = 0;
      for (int c = 0; c < 3; c++)
        for (int k = 0; k < 3; k++) rmax = std::max(rmax, star[c]->r[k]);
      os = std::max(20, 2 * rmax);
    }
    return os;
  }

  PressureCorrectionSIMPLE()
      : algorithm(SIMPLE), p_initialized(false),
        alpha_p(0.3), alpha_u(0.7), n_outer(3),
        max_piso_corrections(2), piso_div_tol(1e-4),
        periodic(false),
        last_div_norm(0.0), last_pcorr_norm(0.0) {}

  /*------------------------------------------------------------------------
   * Initialize.
   *
   * nx_,ny_,nz_ : cell-centered pressure grid = velocity cell count
   * pr1,pr2,pr3 : Tucker ranks for pressure fields
   * L           : number of exponential sum terms
   *----------------------------------------------------------------------*/
  void init(int nx_, int ny_, int nz_,
            double dx_, double dy_, double dz_,
            double dt_,
            int pr1, int pr2, int pr3,
            int L = 30) {
    nx = nx_; ny = ny_; nz = nz_;
    dx = dx_; dy = dy_; dz = dz_;
    dt = dt_;
    p_ranks[0] = pr1; p_ranks[1] = pr2; p_ranks[2] = pr3;

    /* Initialize the low-rank Poisson solver */
    poisson.init(nx, ny, nz, dx, dy, dz, L);

    if (const char* e = std::getenv("DLRA_POISSON_MODE"))
      poisson_mode = (std::string(e) == "natural") ? POISSON_NATURAL
                   : (std::string(e) == "exact")   ? POISSON_EXACT : POISSON_SKETCH;
    if (const char* e = std::getenv("DLRA_POISSON_SKETCH_MULT"))
      sketch_mult = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("DLRA_POISSON_FUSED"))
      fused_correction = (std::atoi(e) != 0);
    if (const char* e = std::getenv("DLRA_JOINT_ROUNDING"))
      joint_rounding = (std::atoi(e) != 0);
    if (const char* e = std::getenv("DLRA_POISSON_SOLVER"))
      poisson_solver = !std::strcmp(e, "krylov") ? 1 : !std::strcmp(e, "hybrid") ? 2 : 0;
    if (const char* e = std::getenv("DLRA_KRYLOV_BLOCKS"))
      krylov_blocks = std::max(1, std::atoi(e));
    /* Number of exponential-sum terms: the smallest L whose fitted relative
     * error on the spectrum is at most delta = 1e-2 (DLRA_POISSON_DELTA;
     * default since 2026-12-02, after 1e-3 earlier that day, L = 20 fixed
     * before and 30/50 until 2026-12-01).  The divergence a correction leaves
     * is the solve's delta ||D u*|| plus the rounding's ||D|| eta, and the
     * second term is 2-8 % of ||D u*|| at every grid and rank measured
     * (test_poisson_krylov), so delta = 1e-2 stays below it, and after the two
     * corrections the velocity carries delta^2 = 1e-4 of its gradient part
     * (Lemma 2).  Rank sweeps at N = 32 (three seeds) and N = 64, Re = 1000 are
     * unchanged within the seed spread; the corrector is 1.1-1.2x faster at
     * N = 128-512.  L grows like log N.  DLRA_POISSON_SKETCH_L fixes L. */
    int Ls = 0;
    if (const char* e = std::getenv("DLRA_POISSON_SKETCH_L")) Ls = std::max(3, std::atoi(e));
    else {
      double delta = 1e-2;
      if (const char* e = std::getenv("DLRA_POISSON_DELTA")) delta = std::atof(e);
      Ls = poisson.choose_sketch_L(delta);
    }
    {
      static bool said = false;
      if (!said) {
        said = true;
        std::printf("  Poisson exp-sum: L = %d terms (relative error target %s)\n", Ls,
                    std::getenv("DLRA_POISSON_SKETCH_L") ? "fixed L" : "delta");
      }
    }
    if (const char* e = std::getenv("DLRA_POISSON_OVERSAMPLING"))
      poisson.sketch_oversampling = std::max(0, std::atoi(e));
    poisson.init_sketch(Ls);
    if (const char* e = std::getenv("DLRA_POISSON_SKETCH_SEED"))
      poisson.sketch_seed = std::strtoull(e, nullptr, 0);
    if (const char* e = std::getenv("DLRA_FUSED_GAP_TOL"))
      poisson.fused_gap_tol = std::atof(e);
    if (const char* e = std::getenv("DLRA_FUSED_OVERSAMPLING"))
      poisson.fused_oversampling = std::atoi(e);

    /* Initialize pressure to zero (Tucker rank-1, no n^3 array) */
    p_tk = TuckerTensor3D::zero(nx, ny, nz);
    p_initialized = true;
  }

  /*------------------------------------------------------------------------
   * Set SIMPLE parameters.
   *----------------------------------------------------------------------*/
  void set_simple(double alpha_p_, double alpha_u_, int n_outer_) {
    algorithm = SIMPLE;
    alpha_p = alpha_p_;
    alpha_u = alpha_u_;
    n_outer = n_outer_;
  }

  /*------------------------------------------------------------------------
   * Set PISO parameters.
   *----------------------------------------------------------------------*/
  void set_piso(int max_corr = 2, double div_tol = 1e-4) {
    algorithm = PISO;
    alpha_p = 1.0;
    alpha_u = 1.0;
    n_outer = 1;  /* PISO doesn't use outer iterations */
    max_piso_corrections = max_corr;
    piso_div_tol = div_tol;
    /* DLRA_PISO_CORRECTIONS=k overrides the number of corrections (A/B) */
    if (const char* e = std::getenv("DLRA_PISO_CORRECTIONS"))
      max_piso_corrections = std::max(1, std::atoi(e));
  }

  /*------------------------------------------------------------------------
   * Apply one pressure correction step to predicted velocity.
   *
   * Input:  u_star, v_star, w_star — predicted velocity (Tucker)
   * Output: u_corr, v_corr, w_corr — corrected velocity (Tucker)
   *         p_tk updated
   *
   * The pressure correction equation (constant ρ=1, uniform grid):
   *   ∇²p' = (1/dt) · ∇·u*
   *
   * Velocity correction:
   *   u = u* - dt · ∇p'
   *
   * Pressure update:
   *   p = p_old + α_p · p'
   *----------------------------------------------------------------------*/
  void correct(const TuckerTensor3D& u_star,
               const TuckerTensor3D& v_star,
               const TuckerTensor3D& w_star,
               TuckerTensor3D& u_corr,
               TuckerTensor3D& v_corr,
               TuckerTensor3D& w_corr) {

    bool prof = g_timings().enabled;

    /* 1. Compute divergence of predicted velocity (Tucker format).  The
     * sketch path keeps the three terms apart for the solve and merges them
     * only for the diagnostic norm (the terms nearly cancel, so the norm must
     * come from the exact sum, not from term inner products). */
    const bool sketch = (poisson_mode == POISSON_SKETCH) && !periodic;
    /* The merged divergence (rank 3r, sum + QR) is needed by the non-sketch
     * solves, the shadow check and the norm.  The norm only steers the PISO
     * loop beyond two corrections, so with the default two it is computed only
     * when asked for (DLRA_DIV_NORM=1); last_div_norm is then 0.  Since
     * 2026-12-02. */
    static const bool want_norm_env = [] {
      const char* e = std::getenv("DLRA_DIV_NORM");
      return e && std::atoi(e) != 0;
    }();
    const bool need_norm = want_norm_env || max_piso_corrections > 2 || algorithm != PISO;
    const bool need_sum = periodic || !sketch || need_norm || shadow_every() > 0;
    TuckerTensor3D div_terms[3];
    TuckerTensor3D div_tk;
    if (periodic) {
      div_tk = compute_divergence_tucker_periodic(u_star, v_star, w_star, dx, dy, dz);
    } else {
      { NProf np("corr  divergence terms"); divergence_terms_tucker(u_star, v_star, w_star, dx, dy, dz, div_terms); }
      if (need_sum) {
        NProf np("corr  divergence norm (diagnostic: sum + QR)");
        div_tk = div_terms[0].add(div_terms[1]).add(div_terms[2]);
      }
    }

    /* Level 1 (pragmatic tangent-Stokes fix): do NOT truncate the divergence
     * before the Poisson solve.  The natural rank of div(u*) is ~3r per mode
     * (sum of three rank-r components in compute_divergence_tucker), and
     * truncating it back to p_ranks=r discards 2/3 of the divergence content
     * — error (b) of the brief.  Feed the full-rank divergence to the
     * solver below and let solve_natural() return the natural-rank pressure. */

    /* Scale by 1/dt: RHS = (1/dt) ∇·u* */
    TuckerTensor3D rhs_tk;
    if (need_sum) rhs_tk = div_tk.scaled(1.0 / dt);

    /* For periodic BCs: remove the mean of the RHS to satisfy the
     * compatibility condition ∫ RHS dV = 0.  The exp-sum Poisson solver
     * cannot handle the zero eigenvalue; any non-zero mean in the RHS
     * produces a divergent pressure constant.
     *
     * Tucker-native mean computation — O(r³) not O(N³):
     *   mean(Y) = (1/N³) · (1ᵀ U₁) · C · ... = column-sums of factors
     *   contracted with core.  Then subtract as rank-1 correction. */
    if (periodic) {
      /* Compute mean via Tucker factors: sum each column of U_k */
      std::vector<double> s0(rhs_tk.r[0], 0.0);
      for (int a = 0; a < rhs_tk.r[0]; a++)
        for (int i = 0; i < nx; i++) s0[a] += rhs_tk.U[0](i, a);
      std::vector<double> s1(rhs_tk.r[1], 0.0);
      for (int b = 0; b < rhs_tk.r[1]; b++)
        for (int j = 0; j < ny; j++) s1[b] += rhs_tk.U[1](j, b);
      std::vector<double> s2(rhs_tk.r[2], 0.0);
      for (int c = 0; c < rhs_tk.r[2]; c++)
        for (int k = 0; k < nz; k++) s2[c] += rhs_tk.U[2](k, c);
      /* Contract with core: mean = s0 · C · s1^T · s2^T / (nx*ny*nz) */
      double total_sum = 0.0;
      for (int a = 0; a < rhs_tk.r[0]; a++)
        for (int b = 0; b < rhs_tk.r[1]; b++)
          for (int c = 0; c < rhs_tk.r[2]; c++)
            total_sum += rhs_tk.C(a, b, c) * s0[a] * s1[b] * s2[c];
      double mean_val = total_sum / (double)(nx * ny * nz);
      /* Subtract mean as rank-1 Tucker correction: Y - mean·ones
       * ones = (1/sqrt(N))·e_k for each mode → core = mean·N^{3/2} */
      if (std::fabs(mean_val) > 1e-15) {
        TuckerTensor3D ones_tk;
        ones_tk.init(nx, ny, nz, 1, 1, 1);
        double sx = 1.0 / std::sqrt((double)nx);
        double sy = 1.0 / std::sqrt((double)ny);
        double sz = 1.0 / std::sqrt((double)nz);
        for (int i = 0; i < nx; i++) ones_tk.U[0](i, 0) = sx;
        for (int j = 0; j < ny; j++) ones_tk.U[1](j, 0) = sy;
        for (int k = 0; k < nz; k++) ones_tk.U[2](k, 0) = sz;
        ones_tk.C(0, 0, 0) = mean_val * std::sqrt((double)(nx * ny * nz));
        rhs_tk = rhs_tk.add(ones_tk.scaled(-1.0));
        /* Level 1: do NOT re-truncate rhs after mean removal.  The rank-1
         * mean-subtraction grows rhs by exactly one mode-rank; that's
         * cheap and feeds the solver at its natural rank. */
      }
    }

    /* Store divergence norm for diagnostics */
    if (need_norm) { NProf np("corr  divergence norm (diagnostic: sum + QR)"); last_div_norm = div_tk.frobenius_norm(); }
    else last_div_norm = 0.0;

    /* 2. Solve pressure correction: ∇²p' = RHS.  Level 1: use solve_natural
     * so the pressure is returned at its natural rank (~3r) without the
     * mandatory final truncate(p_ranks) that produces error (b). */
    TuckerTensor3D p_prime;
    /* Joint rounding (default): p' and the fused correction of u, v, w from
     * one shared sketch (LowRankPoissonSolver::solve_and_correct_joint);
     * DLRA_JOINT_ROUNDING=0 rounds the four sums separately. */
    const bool joint = sketch && fused_correction && joint_rounding;
    TuckerTensor3D joint_out[3];
    { ScopedTimer t(g_timings().poisson, prof);
      if (joint) {
        int s[3];
        for (int k = 0; k < 3; k++)
          s[k] = sketch_mult * std::max(std::max(div_terms[0].r[k], div_terms[1].r[k]),
                                        div_terms[2].r[k]);
        const TuckerTensor3D* const star[3] = {&u_star, &v_star, &w_star};
        if (poisson_solver == 0)
          poisson.solve_and_correct_joint(div_terms, 3, 1.0 / dt, s, poisson.sketch_oversampling,
                                          star, -alpha_u * dt, fused_oversampling_for(star),
                                          p_prime, joint_out);
        else
          poisson.solve_and_correct_krylov(div_terms, 3, 1.0 / dt, s, poisson.sketch_oversampling,
                                           star, -alpha_u * dt, fused_oversampling_for(star),
                                           p_prime, joint_out, krylov_blocks, poisson_solver == 2);
      } else if (sketch) {
        int s[3];
        for (int k = 0; k < 3; k++)
          s[k] = sketch_mult * std::max(std::max(div_terms[0].r[k], div_terms[1].r[k]),
                                        div_terms[2].r[k]);
        p_prime = poisson.solve_sketched(div_terms, 3, 1.0 / dt, s,
                                         poisson.sketch_oversampling);
      } else if (poisson_mode == POISSON_EXACT && !periodic) {
        std::vector<double> rhs((size_t)nx * ny * nz), pe(rhs.size());
        rhs_tk.to_full(rhs.data());
        poisson.solve_full(rhs.data(), pe.data());
        p_prime = TuckerTensor3D::hosvd(pe.data(), nx, ny, nz, nx, ny, nz);
      } else {
        p_prime = poisson.solve_natural(rhs_tk);
      }
    }

    last_pcorr_norm = p_prime.frobenius_norm();

    /* 3. Compute pressure gradient of p' at staggered/periodic faces
     *    (not needed when the correction is fused) */
    const bool fused = sketch && fused_correction;
    TuckerTensor3D dpdx_tk, dpdy_tk, dpdz_tk;
    if (!fused) { ScopedTimer t(g_timings().pressure_grad, prof);
      if (periodic)
        compute_pressure_gradient_tucker_periodic(p_prime, dx, dy, dz,
                                                   dpdx_tk, dpdy_tk, dpdz_tk);
      else
        compute_pressure_gradient_tucker(p_prime, dx, dy, dz,
                                          dpdx_tk, dpdy_tk, dpdz_tk);
    }

    /* 4. Velocity correction: u = u* - dt * ∇p' */
    /*    (Using α_u for under-relaxation in SIMPLE) */
    if (joint) {
      u_corr = std::move(joint_out[0]);
      v_corr = std::move(joint_out[1]);
      w_corr = std::move(joint_out[2]);
    } else if (fused) {
      ScopedTimer t(g_timings().vel_correct, prof);
      const TuckerTensor3D* const star[3] = {&u_star, &v_star, &w_star};
      TuckerTensor3D out[3];
      poisson.correct_velocity_sketched(div_terms, 3, 1.0 / dt, star, -alpha_u * dt, out,
                                        fused_oversampling_for(star));
      u_corr = std::move(out[0]);
      v_corr = std::move(out[1]);
      w_corr = std::move(out[2]);
    } else { ScopedTimer t(g_timings().vel_correct, prof);
      double vel_coeff = -alpha_u * dt;

      TuckerTensor3D du = dpdx_tk.scaled(vel_coeff);
      TuckerTensor3D dv = dpdy_tk.scaled(vel_coeff);
      TuckerTensor3D dw = dpdz_tk.scaled(vel_coeff);

      u_corr = u_star.add(du);
      v_corr = v_star.add(dv);
      w_corr = w_star.add(dw);

      /* Truncate corrected velocities to target ranks */
      int ur = u_star.r[0], vr = u_star.r[1], wr = u_star.r[2];
      u_corr = u_corr.truncate(ur, vr, wr);
      /* v and w may have different shapes — use their own ranks */
      int vr0 = v_star.r[0], vr1 = v_star.r[1], vr2 = v_star.r[2];
      int wr0 = w_star.r[0], wr1 = w_star.r[1], wr2 = w_star.r[2];
      v_corr = v_corr.truncate(vr0, vr1, vr2);
      w_corr = w_corr.truncate(wr0, wr1, wr2);
    }

    if (corr_diag && sketch && corr_j >= 1 && corr_j <= 2 &&
        nx <= 128 && ny <= 128 && nz <= 128) {
      const TuckerTensor3D* const in[3] = {&u_star, &v_star, &w_star};
      const TuckerTensor3D* const out[3] = {&u_corr, &v_corr, &w_corr};
      corr_record(corr_j - 1, in, out);
    }

    if (sketch && shadow_every() > 0 && (shadow_calls++ % shadow_every()) == 0 &&
        nx <= 96 && ny <= 96 && nz <= 96) {
      const TuckerTensor3D* star[3] = {&u_star, &v_star, &w_star};
      const TuckerTensor3D* prod[3] = {&u_corr, &v_corr, &w_corr};
      shadow_poisson(rhs_tk, p_prime, star, prod);
    }

    /* 5. Pressure update: p = p_old + α_p · p' */
    NProf np5("corr  pressure update (add + HOSVD to rank r)");
    TuckerTensor3D p_update = p_prime.scaled(alpha_p);
    p_tk = p_tk.add(p_update);
    /* Truncate pressure */
    if (p_energy_tol > 0.0)
      p_tk = p_tk.truncate_adaptive_energy(
          p_energy_tol, p_rmin, std::max(p_ranks[0], std::max(p_ranks[1], p_ranks[2])));
    else
      p_tk = p_tk.truncate(p_ranks[0], p_ranks[1], p_ranks[2]);
  }

  /*========================================================================
   * TANGENT-SPACE STOKES (LERAY) CORRECTOR  — additive, env-gated.
   *
   * Imposes incompressibility AT THE TANGENT-SPACE (rank-2r) level instead of
   * the manifold (rank-r) Helmholtz of correct():
   *   Ydot = P[F - grad p],   div Ydot = 0   =>   S_Y p = b_Y,
   *   S_Y = div . P . grad,   b_Y = div . P F = div(predictor).
   * P is the oblique tangent projection (built on the predictor velocity
   * factors — the tangent space is fixed during the solve).  S_Y is
   * NON-symmetric for oblique P (Prop. P5), so we use preconditioned GMRES with
   * preconditioner Delta^{-1} = LowRankPoissonSolver::solve.  The multiplier IS
   * the pressure.  See drafts/tangent_stokes_algorithm.tex and
   * experiments/cavity3d/reports/oblique_corrector_2026-06.
   *
   * NOTE (M3 standalone): P here is the inclusion-exclusion oblique
   * project_tucker_tensor (range W, the readily-available factor-level oblique
   * projector).  The M4 production wiring should align P with the convection's
   * exact V-DEIM (project_tucker_interpolatory) for consistency.
   *======================================================================*/
  double ts_eps   = 1e-6;   /* GMRES relative-residual tolerance (DLRA_TS_EPS)   */
  int    ts_kmax  = 20;     /* GMRES iterations                 (DLRA_TS_KMAX)   */
  int    ts_rwork = 0;      /* working rank (0 => 2*p_ranks)    (DLRA_TS_RWORK)  */
  int    ts_rpre  = 0;      /* preconditioner rank (0 => 2*p_ranks) (DLRA_TS_RPRE)*/
  bool   ts_project = true; /* false => P=I (exact-Leray limit, a diagnostic)    */
  bool   ts_vdeim_apply = false; /* G1: direct V-DEIM projection (rank 2r) instead of 7-term I.E. */
  bool   ts_fastproj = true;     /* P1, DEFAULT ON: complement form of the SAME oblique I.E. projector
                                    (operator-preserving): Pi Z = Z - prod(I-pi_i)Z, truncate input ~3r
                                    not ~14r -> projection ~20-50x cheaper, BIT-EQUAL to the 7-term path
                                    (machine precision). Set false (DLRA_TS_FASTPROJ=0) for the legacy
                                    7-term project_tucker_tensor.                                     */
  bool   ts_randhosvd = false;   /* P5: randomized HOSVD (O(n^3 r)) instead of exact (O(n^4)) for the
                                    EXACT-precond reconstruction -- the precond is inexact anyway, so an
                                    approximate truncation is fine if it preserves GMRES iters. Env
                                    DLRA_TS_RANDHOSVD. Default off (opt-in, gated on iters parity).      */
  bool   ts_warmstart = false;   /* G2: init the solve from the previous step's increment p   */
  TuckerTensor3D ts_p_prev;      /* previous incremental pressure (warm start)                */
  bool   ts_p_prev_valid = false;
  bool   ts_exact_precond = true;   /* DEFAULT ON whenever the corrector runs (this member is only
                                       consulted inside correct_tangent_stokes).  EXACT full-grid
                                       Poisson preconditioner (solve_full_blas): inverts the SAME
                                       discrete Laplacian the L-term exp-sum approximates, so it is
                                       both cheaper (13.4x) and more accurate -> divergence preserved.
                                       Materializes n^3 inside the preconditioner only.  Consulted only
                                       when ts_precond_auto=false; otherwise the precond is chosen by N. */
  bool   ts_precond_auto = true;  /* DEFAULT: choose the preconditioner by grid size — n^3-free exp-sum
                                     for nx>=ts_precond_auto_N, exact below (it is faster only at small N).
                                     Same solution accuracy either way.  false => honor ts_exact_precond. */
  int    ts_precond_auto_N = 80;  /* crossover grid size (the exp-sum precond is FLAT in N and wins from
                                     ~N=80 at the cavity; exact O(n^4) below).  DLRA_TS_PRECOND_AUTON       */
  /* Path B (n^3-free exp-sum precond, used when ts_exact_precond=false): the precond Poisson
   * solve uses the GENERAL best exp-sum (GN-LM fit, poisson_lowrank.h) at a SMALL term count L
   * auto-selected for ts_precond_eps over the actual spectrum (kappa=1.2 N^2).  Unlike the exact
   * precond's O(n^4) HOSVD this is FLAT in N.  ts_precond_L>0 pins L; 0 => auto (env DLRA_TS_PRECOND_L,
   * DLRA_TS_PRECOND_EPS).  The poisson object is re-tuned once on the first corrector call.          */
  double ts_precond_eps = 0.03;   /* target rel-accuracy of the exp-sum precond -> auto term count   */
  int    ts_precond_L   = 0;      /* 0 => auto_num_terms(ts_precond_eps); >0 pins the term count     */
  int    ts_precond_ir  = 1;      /* exp-sum accumulation headroom (poisson.ir_mult) for the precond:
                                     the precond is inexact, so ir=1 (truncate to rp each term) keeps
                                     div_ret identical while cutting the rank^4 HOSVD ~4x (DLRA_TS_PRECOND_IR) */
  int    ts_precond_rp  = 0;      /* exp-sum precond OUTPUT rank (0 => 2*p_ranks).  The inexact precond
                                     needs no headroom: rp=2r matches 4r's accuracy at ~1.6x lower corrector
                                     cost (N=128 live: 1092->670ms, u/FOM identical).  Overrides ts_rpre when
                                     ts_exact_precond=false (the exact precond still needs 4r).  DLRA_TS_PRECOND_RP */
  bool   ts_poisson_precond_ready = false;  /* one-time guard for the precond-L re-tune              */
  double last_div_norm_ts = 0.0;      /* ||div Ydot|| on T_Y (GMRES residual ~ eps*||b||) */
  double last_div_norm_ts_ret = 0.0;  /* ||div Ydot|| after the final HOSVD to rank r (irreducible) */
  int    last_ts_iters = 0;

  /* Project one gradient component onto the tangent space defined by velocity
   * component Yc (projector pc built on Yc.U).  ts_project=false => P=I (exact
   * Leray, bit-identical regardless of ts_vdeim_apply); ts_vdeim_apply => direct
   * V-DEIM (rank 2r, no rank-3r intermediate); else the 7-term I.E. */
  TuckerTensor3D project_grad_comp(const TuckerTensor3D& g, const TuckerTensor3D& Yc,
                                   const ObliqueTuckerProjector& pc, int rw) const {
    if (!ts_project) return g.truncate(rw, rw, rw);
    if (ts_vdeim_apply) {
      auto eval = [&g](int mode, int idx, double* out) { g.extract_slice(mode, idx, out); };
      return pc.project_tucker_interpolatory(Yc, eval, g.n[0], g.n[1], g.n[2], rw, rw, rw);
    }
    if (ts_fastproj) return pc.project_tucker_complement(g, rw, rw, rw);
    return pc.project_tucker_tensor(g, rw, rw, rw);
  }

  /* Matrix-free Schur apply  S_Y p = div . P . grad p  (steps S1–S4). */
  TuckerTensor3D apply_SY(const TuckerTensor3D& p,
                          const ObliqueTuckerProjector& pu,
                          const ObliqueTuckerProjector& pv,
                          const ObliqueTuckerProjector& pw,
                          const TuckerTensor3D& u_star,
                          const TuckerTensor3D& v_star,
                          const TuckerTensor3D& w_star,
                          int rw) const {
    TuckerTensor3D gx, gy, gz;                                  /* S1: gradient */
    if (periodic) compute_pressure_gradient_tucker_periodic(p, dx, dy, dz, gx, gy, gz);
    else          compute_pressure_gradient_tucker(p, dx, dy, dz, gx, gy, gz);
    TuckerTensor3D Pgx, Pgy, Pgz;                              /* S2: project onto T_Y */
    { ScopedTimer tp(g_timings().sy_projection, g_timings().enabled);
      Pgx = project_grad_comp(gx, u_star, pu, rw);
      Pgy = project_grad_comp(gy, v_star, pv, rw);
      Pgz = project_grad_comp(gz, w_star, pw, rw);
    }
    TuckerTensor3D out = periodic                              /* S3: divergence */
        ? compute_divergence_tucker_periodic(Pgx, Pgy, Pgz, dx, dy, dz)
        : compute_divergence_tucker(Pgx, Pgy, Pgz, dx, dy, dz);
    return out.truncate(rw, rw, rw);                           /* S4: truncate */
  }

  /* Small dense least-squares for GMRES: argmin_y || beta e1 - H(0:k,0:k-1) y ||. */
  static std::vector<double> gmres_lstsq(const DenseMat& H, double beta, int k) {
    if (k == 0) return {};
    DenseMat Hk(k + 1, k);
    for (int j = 0; j < k; j++) for (int i = 0; i < k + 1; i++) Hk(i, j) = H(i, j);
    DenseMat U, Vt; std::vector<double> s;
    Hk.svd(U, s, Vt);                                          /* Hk = U diag(s) Vt */
    int mn = (int)s.size();
    std::vector<double> y(k, 0.0);
    for (int i = 0; i < mn; i++) {
      if (s[i] < 1e-14 * s[0]) continue;
      double ci = beta * U(0, i) / s[i];                       /* (Sigma^-1 U^T beta e1)_i */
      for (int j = 0; j < k; j++) y[j] += Vt(i, j) * ci;       /* y += ci * V(:,i) */
    }
    return y;
  }

  /* One tangent-Stokes correction: predictor (u*,v*,w*) -> divergence-free-on-T_Y
   * (uc,vc,wc).  Builds the oblique projectors on the predictor factors, solves
   * S_Y p = div(predictor) by preconditioned GMRES, returns u* - P grad p. */
  void correct_tangent_stokes(const TuckerTensor3D& u_star,
                              const TuckerTensor3D& v_star,
                              const TuckerTensor3D& w_star,
                              TuckerTensor3D& u_corr,
                              TuckerTensor3D& v_corr,
                              TuckerTensor3D& w_corr) {
    ScopedTimer t_sy(g_timings().sy_total, g_timings().enabled);   /* whole corrector */
    /* Preconditioner selection.  DEFAULT (ts_precond_auto): pick by grid size — the
     * n^3-free exp-sum precond is flat in N and wins for nx >= ts_precond_auto_N (~80);
     * the exact O(n^4) precond is faster only at small N.  Identical solution accuracy
     * either way (validated).  Set ts_precond_auto=false to pin ts_exact_precond. */
    bool use_exact = ts_precond_auto ? (nx < ts_precond_auto_N) : ts_exact_precond;
    int rw = ts_rwork > 0 ? ts_rwork : 2 * p_ranks[0];
    /* preconditioner output rank: the exact precond needs 4r (ts_rpre); the inexact
     * exp-sum precond matches it at 2r (ts_precond_rp), much cheaper. */
    int rp = use_exact ? (ts_rpre > 0 ? ts_rpre : 2 * p_ranks[0])
                       : (ts_precond_rp > 0 ? ts_precond_rp : 2 * p_ranks[0]);
    ObliqueTuckerProjector pu, pv, pw;
    pu.build(u_star.U); pv.build(v_star.U); pw.build(w_star.U);

    TuckerTensor3D divpred = periodic
        ? compute_divergence_tucker_periodic(u_star, v_star, w_star, dx, dy, dz)
        : compute_divergence_tucker(u_star, v_star, w_star, dx, dy, dz);
    divpred = divpred.truncate(rw, rw, rw);
    last_div_norm = divpred.frobenius_norm();        /* real predictor divergence (report) */
    /* RHS = div(u*)/dt and correction u* - dt*P(grad p): matches the manifold
     * correct() scaling so the accumulated p_tk is a pressure-RATE, consistent
     * with the predictor's -grad(p_tk) forcing. */
    TuckerTensor3D b = divpred.scaled(1.0 / dt);
    double bnorm = std::max(b.frobenius_norm(), 1e-300);

    /* Path B: re-tune the precond Poisson to a small auto-selected term count, ONCE.
     * (poisson was init'd at L=30 for the high-accuracy main solve; the n^3-free exp-sum
     * precond needs only L~8 for eps~ts_precond_eps.)  Safe: the tangent-Stokes corrector
     * is the sole user of `poisson` in this mode (the SIMPLE main solve is not run). */
    if (!use_exact && !ts_poisson_precond_ready) {
      int Lp = ts_precond_L > 0 ? ts_precond_L : poisson.auto_num_terms(ts_precond_eps, 16);
      poisson.set_num_terms(Lp);
      poisson.ir_mult = ts_precond_ir;     /* aggressive truncation: the precond is inexact */
      ts_poisson_precond_ready = true;
    }

    auto Minv = [&](const TuckerTensor3D& x) {
      ScopedTimer tq(g_timings().sy_precond, g_timings().enabled);
      if (use_exact) {
        /* EXACT full-grid Poisson preconditioner (DCT divide-iDCT, O(n^3 log n)):
         * no exp-sum approximation, so it is BOTH cheaper than the L-term low-rank
         * solve at high rank AND more accurate -> divergence is preserved.  The n^3
         * field is materialized here only (inside the preconditioner), as agreed. */
        size_t n3 = (size_t)nx * ny * nz;
        std::vector<double> xf(n3), pf(n3);
        x.to_full(xf.data());
        poisson.solve_full_blas(xf.data(), pf.data());   /* BLAS DCT, scales to large N */
        return ts_randhosvd
             ? TuckerTensor3D::hosvd_randomized(pf.data(), nx, ny, nz, rp, rp, rp)
             : TuckerTensor3D::hosvd(pf.data(), nx, ny, nz, rp, rp, rp);
      }
      return poisson.solve(x, rp, rp, rp);
    };
    auto SY   = [&](const TuckerTensor3D& p) { return apply_SY(p, pu, pv, pw, u_star, v_star, w_star, rw); };

    /* left-preconditioned GMRES(ts_kmax): M^{-1} S_Y p = M^{-1} b.
     * G2 warm-start: init from the previous step's increment (pressure is near-
     * stationary).  GMRES robustly recovers from a poor guess (more iters), so no
     * cold-fallback guard is needed; a bad warm start at worst matches cold. */
    TuckerTensor3D p0 = (ts_warmstart && ts_p_prev_valid) ? ts_p_prev : Minv(b);
    TuckerTensor3D r0 = Minv(b.subtract(SY(p0))).truncate(rw, rw, rw);
    double beta = r0.frobenius_norm();
    int m = ts_kmax;
    std::vector<TuckerTensor3D> V; V.reserve(m + 1);
    V.push_back(r0.scaled(1.0 / std::max(beta, 1e-300)));
    DenseMat H(m + 1, m); H.set_zero();
    int jused = 0;
    for (int j = 0; j < m; j++) {
      TuckerTensor3D w = Minv(SY(V[j])).truncate(rw, rw, rw);
      for (int i = 0; i <= j; i++) { double hij = V[i].inner_product(w); H(i, j) = hij; w = w.subtract(V[i].scaled(hij)); }
      w = w.truncate(rw, rw, rw);
      double hnext = w.frobenius_norm(); H(j + 1, j) = hnext;
      jused = j + 1;
      if (hnext < 1e-12 * beta) break;
      V.push_back(w.scaled(1.0 / hnext));
    }
    std::vector<double> y = gmres_lstsq(H, beta, jused);
    TuckerTensor3D p = p0;
    for (int j = 0; j < jused; j++) p = p.add(V[j].scaled(y[j]));
    p = p.truncate(rw, rw, rw);
    last_ts_iters = jused;
    if (ts_warmstart) { ts_p_prev = p; ts_p_prev_valid = true; }   /* G2: store for next step */

    /* corrected velocity Ydot = P[F - grad p] = predictor - P grad p */
    TuckerTensor3D gx, gy, gz;
    if (periodic) compute_pressure_gradient_tucker_periodic(p, dx, dy, dz, gx, gy, gz);
    else          compute_pressure_gradient_tucker(p, dx, dy, dz, gx, gy, gz);
    /* correction is dt * P(grad p) to match the RHS = div/dt scaling above */
    TuckerTensor3D Pgx, Pgy, Pgz;
    { ScopedTimer tp(g_timings().sy_projection, g_timings().enabled);
      Pgx = project_grad_comp(gx, u_star, pu, rw).scaled(dt);
      Pgy = project_grad_comp(gy, v_star, pv, rw).scaled(dt);
      Pgz = project_grad_comp(gz, w_star, pw, rw).scaled(dt);
    }
    /* tangent-level corrected velocity (rank <= 3r): div here = GMRES residual */
    TuckerTensor3D uc2 = u_star.subtract(Pgx);
    TuckerTensor3D vc2 = v_star.subtract(Pgy);
    TuckerTensor3D wc2 = w_star.subtract(Pgz);
    TuckerTensor3D dts = periodic
        ? compute_divergence_tucker_periodic(uc2, vc2, wc2, dx, dy, dz)
        : compute_divergence_tucker(uc2, vc2, wc2, dx, dy, dz);
    last_div_norm_ts = dts.frobenius_norm();                   /* ~ eps*||b|| on T_Y */

    /* final HOSVD retraction to rank r (the only surviving divergence source) */
    u_corr = uc2.truncate(u_star.r[0], u_star.r[1], u_star.r[2]);
    v_corr = vc2.truncate(v_star.r[0], v_star.r[1], v_star.r[2]);
    w_corr = wc2.truncate(w_star.r[0], w_star.r[1], w_star.r[2]);
    TuckerTensor3D dret = periodic
        ? compute_divergence_tucker_periodic(u_corr, v_corr, w_corr, dx, dy, dz)
        : compute_divergence_tucker(u_corr, v_corr, w_corr, dx, dy, dz);
    last_div_norm_ts_ret = dret.frobenius_norm();              /* irreducible retraction divergence */
    (void)bnorm;
    p_tk = p_tk.add(p).truncate(p_ranks[0], p_ranks[1], p_ranks[2]);
  }

  /*------------------------------------------------------------------------
   * Apply PISO second corrector.
   *
   * After the first corrector, the velocity u' still has a divergence
   * error from the neglected neighbor contributions. The second corrector
   * solves a second pressure correction to reduce this.
   *----------------------------------------------------------------------*/
  void correct_piso_second(TuckerTensor3D& u_corr,
                            TuckerTensor3D& v_corr,
                            TuckerTensor3D& w_corr) {
    /* Same structure as first corrector but applied to already-corrected u */
    TuckerTensor3D u2, v2, w2;
    correct(u_corr, v_corr, w_corr, u2, v2, w2);
    u_corr = u2;
    v_corr = v2;
    w_corr = w2;
  }

  /*------------------------------------------------------------------------
   * Full pressure-velocity coupling step.
   *
   * For SIMPLE: applies n_outer outer iterations of
   *   momentum prediction → pressure correction → velocity correction.
   *
   * For PISO: applies predictor + two corrector steps.
   *
   * Input:  Y[3] — predicted velocity from momentum solve (Tucker)
   * Output: Y[3] — corrected velocity (Tucker), p_tk updated
   *----------------------------------------------------------------------*/
  void couple(TuckerTensor3D Y[3]) {
    if (algorithm == SIMPLE) {
      /* SIMPLE: single correction per outer iteration.
       * The outer loop re-solves momentum in DLRAMomentum::step_simple().
       * Here we just do one pressure correction step. */
      TuckerTensor3D u_c, v_c, w_c;
      correct(Y[0], Y[1], Y[2], u_c, v_c, w_c);
      Y[0] = u_c; Y[1] = v_c; Y[2] = w_c;

    } else { /* PISO — iterate corrections until convergence */
      TuckerTensor3D u_c, v_c, w_c;
      for (int j = 0; j < 2; j++)
        corr_e[j] = corr_de[j] = corr_dunr[j] = corr_din[j] = NAN;
      if (div_hook) div_hook(0, Y[0], Y[1], Y[2]);
      corr_j = 1;
      correct(Y[0], Y[1], Y[2], u_c, v_c, w_c);
      if (div_hook) div_hook(1, u_c, v_c, w_c);

      for (int corr = 1; corr < max_piso_corrections; corr++) {
        double div_before = last_div_norm;
        TuckerTensor3D u2, v2, w2;
        corr_j = corr + 1;
        correct(u_c, v_c, w_c, u2, v2, w2);
        u_c = u2; v_c = v2; w_c = w2;
        if (div_hook) div_hook(corr + 1, u_c, v_c, w_c);
        /* Stop if divergence converged or stagnated */
        if (last_div_norm < piso_div_tol ||
            last_div_norm >= div_before) break;
      }
      corr_j = 0;   /* only couple()'s corrections are recorded */

      Y[0] = u_c; Y[1] = v_c; Y[2] = w_c;
    }
  }

  /*------------------------------------------------------------------------
   * Get pressure as full array (for diagnostics / PSI-BOIL writeback).
   *----------------------------------------------------------------------*/
  void get_pressure_full(double* p_out) const {
    p_tk.to_full(p_out);
  }

  /*------------------------------------------------------------------------
   * Diagnostics.
   *----------------------------------------------------------------------*/
  void print_status() const {
    std::cout << "  P-V coupling: ||div(u*)||=" << last_div_norm
              << ", ||p'||=" << last_pcorr_norm
              << ", p ranks=("
              << p_tk.r[0] << "," << p_tk.r[1] << "," << p_tk.r[2]
              << ")" << std::endl;
  }
};

/*============================================================================
 * DLRAMomentum — DLRA-DEIM time stepping for 3D incompressible NS
 *
 * Replaces PSI-BOIL's Momentum class for the time-stepping part.
 * The convection is still evaluated using PSI-BOIL's staggered grid arrays,
 * but diffusion is handled analytically via exponential integrators.
 *============================================================================*/
class DLRAMomentum {
 public:
  /* Tucker-format velocity state */
  TuckerTensor3D Y[3];  /* Y[0]=u, Y[1]=v, Y[2]=w */

  /* PERK integrators (one per velocity component) */
  PERKIntegrator perk[3];

  /* PSI-BOIL bridge */
  DLRAField field[3];

  /* Diffusion operators */
  DiffusionOperators diff_ops;

  /* Grid info */
  int nx, ny, nz;
  double dx, dy, dz;
  double nu;
  double dt;
  int ranks[3];

  /* Pressure-velocity coupling */
  PressureCorrectionSIMPLE pv_coupling;
  bool use_lowrank_pressure;

  /* Lid BC */
  double U_lid;

  /* Convection scheme */
  bool use_upwind;

  /* φ-function mode: use correct PERK2 with Krylov φ₁/φ₂ */
  bool use_phi_functions;
  int krylov_depth;

  /* Krylov-based exp: avoid O(n³) precomputation of dense matrix exp */
  bool use_krylov_exp;
  int krylov_exp_depth;

  /* Linear-integrand strict combined-φ PERK2 (c₂=½, no diff materialization):
     routes step_simple_tucker through step_perk2_deim_tucker_strict_combined. */
  bool use_krylov_strict_linear_combined;

  /* Exponential-midpoint (φ₁-only) PERK2 on the production V-DEIM path:
     stage 2 = exp(hL)·Y + h·φ₁(hL)·G₂, no φ₂. For the strict-vs-midpoint
     scheme decision (2026-07-13 audit: midpoint holds order 2 at working
     rank where strict two-φ degrades to order 1). Default OFF — the
     strict form remains the production default until the decision. */
  bool use_midpoint_phi = false;

  /* 2026-06 mechanism study: dense gold-standard orthogonal projection in PISO.
     0 = off (DEIM dispatch); 1 = Dirac-Frenkel onto T_Y; 2 = orthogonal onto W.
     3 (2026-09-30) = Dirac-Frenkel projection of the dense convection inside
     the production strict PERK2 step (quadrature phi-sums, complement forcing,
     one-pass rounding unchanged): the like-for-like comparison with V-DEIM. */
  int dense_ortho_mode = 0;

  /* The lid datum b_BC = 2 nu U_lid / dz^2 on the top u-layer, a rank-(1,1,1)
     Tucker tensor, is an exact source of the u-equation (production default
     since 2026-10-01, as Section 2.1 of the paper states): it is kept out of
     the DEIM slices and of every projection and enters each stage with the
     time weights of the matched FOM (PERKIntegrator::source_at), at the stage
     times for a time-dependent lid.  DLRA_LID_EXACT=0 restores the projected
     datum of every result before that date: it is added to the convection on
     the slices (and in the dense evaluation) and projected with it. */
  bool lid_exact = true;

  /* Synchronous (Jacobi) component stages (review item M1, 2026-10-04), off by
     default.  The production predictor sweeps the components Gauss-Seidel: u,
     then v with the new u, then w with the new u and v, each component's
     second stage with the others frozen -- a component splitting of the
     coupled momentum system.  DLRA_SYNC_STAGES=1 evaluates all three
     stage-1 right-hand sides from the old vector state, forms all three
     midpoints, then all stage-2 right-hand sides from the vector midpoint
     state, then all final combinations (strict combined PERK2 path only).
     FOMSolverFFT reads the same switch. */
  bool sync_stages = true;   /* default since 2026-10-04; DLRA_SYNC_STAGES=0 sweeps */

  /* Session-3: replace the manifold-level Helmholtz corrector (couple) with the
     tangent-space Stokes/Leray corrector (PressureCorrectionSIMPLE::
     correct_tangent_stokes).  Default OFF — the production path is untouched. */
  bool use_tangent_stokes = false;

  /* Quasi-2D cavity for Ghia validation: free-slip spanwise (y) walls => the flow
     is y-invariant and the mid-plane is the 2D lid-driven cavity (exact Ghia
     reference).  Default OFF (3D no-slip cube).  Set from DLRA_CAV_SPANWISE. */
  bool spanwise_freeslip = false;

  /* True when the lid datum is an exact source (and there is a lid). */
  bool lid_source_active() const {
    return lid_exact && !periodic_mode && (U_lid != 0.0 || (bool)lid_of_t);
  }

  /* b_BC at the current U_lid: the stage hook (set_lid_function) has moved
   * U_lid to the stage time for a time-dependent lid. */
  void lid_source(TuckerTensor3D& B) const {
    const int n0 = nx - 1, n1 = ny, n2 = nz;
    B.init(n0, n1, n2, 1, 1, 1);
    for (int i = 0; i < n0; i++) B.U[0](i, 0) = 1.0 / std::sqrt((double)n0);
    for (int j = 0; j < n1; j++) B.U[1](j, 0) = 1.0 / std::sqrt((double)n1);
    for (int k = 0; k < n2; k++) B.U[2](k, 0) = (k == n2 - 1) ? 1.0 : 0.0;
    B.core[0] = nu * 2.0 * U_lid / (dz * dz) * std::sqrt((double)n0 * n1);
  }

  /* Exact forcing of every component (manufactured-solution verification,
   * 2026-10-04; unset in every production mode).  exact_forcing(c, t, B) fills
   * B with component c's forcing f_c(t) as a Tucker tensor; it is installed
   * as the exact source of integrator c, so it enters every stage unprojected
   * at the stage time t_n + c2 h (c2 = 0, 1/2), like the lid datum. */
  std::function<void(int, double, TuckerTensor3D&)> exact_forcing;
  /* Stokes check of the same verification: the convection slices are zero
   * (step_simple_tucker only). */
  bool skip_convection = false;

  /* Install (or clear) the exact sources: the lid datum of the u-integrator
   * and, when set, exact_forcing.  Called at the start of every step, so a
   * lid_exact or U_lid set after init() counts. */
  void install_lid_source() {
    for (int c = 0; c < 3; c++) perk[c].source_at = nullptr;
    const bool lid = lid_source_active();
    for (int c = 0; c < 3; c++) {
      if (exact_forcing) {
        perk[c].source_at = [this, c, lid](int stage, TuckerTensor3D& B) {
          exact_forcing(c, time + 0.5 * stage * dt, B);
          if (lid && c == 0) {
            TuckerTensor3D L;
            lid_source(L);
            B = B.add(L);
          }
        };
      } else if (lid && c == 0) {
        perk[0].source_at = [this](int, TuckerTensor3D& B) { lid_source(B); };
      }
    }
  }

  /* Paths whose right-hand side comes from the caller as a dense array that
   * already carries the lid forcing cannot keep it out of the projection. */
  void refuse_lid_exact(const char* where) const {
    if (!lid_source_active()) return;
    std::fprintf(stderr, "%s takes a dense right-hand side with the lid forcing "
                         "in it; run with DLRA_LID_EXACT=0\n", where);
    std::abort();
  }

  /* Time-dependent lid (oscillating-lid cavity, 2026-09-24): U_lid is set to
   * lid_of_t(t_n + c h) before each stage, c = 0, 1/2, through the PERK stage
   * hook (strict and midpoint combined steps).  Set it with
   * set_lid_function(); unset, U_lid is constant as before. */
  std::function<double(double)> lid_of_t;
  void set_lid_function(std::function<double(double)> f) {
    lid_of_t = std::move(f);
    for (int c = 0; c < 3; c++) {
      if (lid_of_t)
        perk[c].on_stage = [this](int stage) { U_lid = lid_of_t(time + 0.5 * stage * dt); };
      else
        perk[c].on_stage = nullptr;
    }
  }

  /* External forcing callback (e.g., buoyancy for Boussinesq).
     If set, called after convection in eval_convection_slice_w to add
     extra forcing terms to the w-momentum RHS. */
  std::function<void(int mode, int idx, double* slice)> external_w_forcing;

  /* Statistics */
  int step_count;
  double time;

  /* Periodic mode (for Taylor-Green vortex etc.) */
  bool periodic_mode;

  DLRAMomentum() : use_lowrank_pressure(false),
                   U_lid(0.0), use_upwind(false),
                   use_phi_functions(true), krylov_depth(2),
                   use_krylov_exp(false), krylov_exp_depth(5),
                   use_krylov_strict_linear_combined(false),
                   periodic_mode(false),
                   step_count(0), time(0.0) {}

  /*------------------------------------------------------------------------
   * Upwind derivative helper: first-order upwind for convection stability.
   * vel > 0 → backward diff, vel < 0 → forward diff.
   * Falls back to central when use_upwind is false.
   *----------------------------------------------------------------------*/
  inline double upwind_deriv(double phi_m, double phi_0, double phi_p,
                              double vel, double h_inv) const {
    if (!use_upwind)
      return (phi_p - phi_m) * (0.5 * h_inv);
    return (vel >= 0.0) ? (phi_0 - phi_m) * h_inv
                        : (phi_p - phi_0) * h_inv;
  }

  /*------------------------------------------------------------------------
   * Initialize the DLRA solver
   *
   * Parameters match PSI-BOIL's grid: nx cells, MAC staggered.
   * For lid-driven cavity: lid at k=nz, moving in x with velocity U_lid.
   *----------------------------------------------------------------------*/
  void init(int nx_, int ny_, int nz_,
            double dx_, double dy_, double dz_,
            double nu_, double dt_,
            int r1, int r2, int r3,
            double U_lid_ = 1.0) {
    nx = nx_; ny = ny_; nz = nz_;
    dx = dx_; dy = dy_; dz = dz_;
    nu = nu_; dt = dt_;
    ranks[0] = r1; ranks[1] = r2; ranks[2] = r3;
    U_lid = U_lid_;
    /* Mechanism studies: DLRA_DENSE_ORTHO=1 replaces the interpolatory (V-DEIM)
     * convection by the Dirac-Frenkel orthogonal projection of the DENSE
     * convection (2 = orthogonal onto W); benchmarks may still override it. */
    if (const char* e = std::getenv("DLRA_DENSE_ORTHO")) dense_ortho_mode = std::atoi(e);
    if (const char* e = std::getenv("DLRA_LID_EXACT")) lid_exact = (std::atoi(e) != 0);
    if (const char* e = std::getenv("DLRA_SYNC_STAGES")) sync_stages = (std::atoi(e) != 0);
    /* Scheme toggle, honoured in every mode (not only the two benchmarks that
     * read it themselves): DLRA_PERK2_MIDPOINT=1 selects the exponential-
     * midpoint phi_1-only PERK2 on the V-DEIM path. */
    if (const char* e = std::getenv("DLRA_PERK2_MIDPOINT")) use_midpoint_phi = (std::atoi(e) != 0);

    /* Interior dimensions for each component */
    /* u: (nx-1, ny, nz), v: (nx, ny-1, nz), w: (nx, ny, nz-1) */
    int n_comp[3][3] = {
      {nx-1, ny, nz},
      {nx, ny-1, nz},
      {nx, ny, nz-1}
    };

    /* Initialize PSI-BOIL bridge fields */
    /* For standalone testing, si=0, ei=n-1 */
    for (int c = 0; c < 3; c++)
      field[c].init(0, n_comp[c][0]-1, 0, n_comp[c][1]-1, 0, n_comp[c][2]-1);

    /* Build diffusion operators */
    diff_ops.init_uniform_bands(nx, ny, nz, dx, dy, dz, spanwise_freeslip);

    /* Initialize PERK integrators */
    for (int c = 0; c < 3; c++) {
      int n_dims[3] = {n_comp[c][0], n_comp[c][1], n_comp[c][2]};
      int r_dims[3] = {
        std::min(r1, n_dims[0]),
        std::min(r2, n_dims[1]),
        std::min(r3, n_dims[2])
      };
      perk[c].use_krylov_exp = use_krylov_exp;
      perk[c].krylov_exp_depth = krylov_exp_depth;
      perk[c].init_tridiag(diff_ops.T2[c], n_dims, r_dims, dt, nu);
    }

    /* Initialize Tucker tensors with a small random perturbation, built in
     * Tucker form (TuckerTensor3D::random_start).  Until 2026-09-24 this was
     * the HOSVD of a dense n^3 random field, the solver's only n^3 arrays and
     * its peak memory (559 MB at N=256). */
    for (int c = 0; c < 3; c++) {
      int r_dims[3] = {
        std::min(r1, n_comp[c][0]),
        std::min(r2, n_comp[c][1]),
        std::min(r3, n_comp[c][2])
      };
      Y[c] = TuckerTensor3D::random_start(n_comp[c][0], n_comp[c][1], n_comp[c][2],
                                          r_dims[0], r_dims[1], r_dims[2], 1e-8);
    }
  }

  /*------------------------------------------------------------------------
   * Initialize for periodic BCs (Taylor-Green vortex, etc.)
   *
   * All velocity components on the SAME N×N×N staggered grid (periodic
   * wrap replaces boundary removal).  Staggered positions:
   *   u[i,j,k] at (i·h, (j+½)·h, (k+½)·h)   — x-face
   *   v[i,j,k] at ((i+½)·h, j·h, (k+½)·h)    — y-face
   *   w[i,j,k] at ((i+½)·h, (j+½)·h, k·h)    — z-face
   *
   * The divergence/gradient operators from the staggered grid are
   * naturally adjoint, so PISO is stable without special treatment.
   *----------------------------------------------------------------------*/
  void init_periodic(int N, double h_, double nu_, double dt_,
                     int r, int krylov_m = 5) {
    nx = N; ny = N; nz = N;
    dx = h_; dy = h_; dz = h_;
    nu = nu_; dt = dt_;
    ranks[0] = r; ranks[1] = r; ranks[2] = r;
    U_lid = 0.0;
    periodic_mode = true;

    /* All components: N×N×N */
    int n_comp[3][3] = { {N,N,N}, {N,N,N}, {N,N,N} };

    for (int c = 0; c < 3; c++)
      field[c].init(0, N-1, 0, N-1, 0, N-1);

    /* Periodic diffusion operators */
    diff_ops.init_periodic(N, N, N, h_, h_, h_);

    /* PERK integrators */
    for (int c = 0; c < 3; c++) {
      int n_dims[3] = {N, N, N};
      int r_dims[3] = {std::min(r, N), std::min(r, N), std::min(r, N)};
      perk[c].init(diff_ops.D2[c], n_dims, r_dims, dt, nu);
    }

    /* Initialize Tucker tensors to zero (will be set by caller) */
    for (int c = 0; c < 3; c++) {
      std::vector<double> zeros(N * N * N, 0.0);
      int r_use = std::min(r, N);
      Y[c] = TuckerTensor3D::hosvd(zeros.data(), N, N, N,
                                     r_use, r_use, r_use);
    }

    /* Set up PISO with periodic Poisson solver */
    use_lowrank_pressure = true;
    use_phi_functions = true;
    krylov_depth = krylov_m;

    pv_coupling.nx = N; pv_coupling.ny = N; pv_coupling.nz = N;
    pv_coupling.dx = h_; pv_coupling.dy = h_; pv_coupling.dz = h_;
    pv_coupling.dt = dt_;
    pv_coupling.p_ranks[0] = r; pv_coupling.p_ranks[1] = r;
    pv_coupling.p_ranks[2] = r;
    pv_coupling.periodic = true;
    pv_coupling.poisson.init_periodic(N, N, N, h_, h_, h_, 30);
    std::vector<double> pz(N*N*N, 0.0);
    pv_coupling.p_tk = TuckerTensor3D::hosvd(pz.data(), N, N, N, 1, 1, 1);
    pv_coupling.p_initialized = true;
    pv_coupling.set_piso(2, 1e-4);
  }

  /*------------------------------------------------------------------------
   * Initialize low-rank pressure correction (SIMPLE or PISO).
   *
   * Call AFTER init(). Enables the pressure-velocity coupling loop.
   *
   * algorithm : PressureCorrectionSIMPLE::SIMPLE or ::PISO
   * pr        : Tucker ranks for pressure (default: same as velocity)
   * L         : exponential sum terms (default 30)
   *
   * For SIMPLE: alpha_p=0.3, alpha_u=0.7, n_outer=3
   * For PISO:   alpha_p=1.0, alpha_u=1.0, n_outer=1 (+ 2 correctors)
   *----------------------------------------------------------------------*/
  void init_pressure(PressureCorrectionSIMPLE::Algorithm algorithm =
                         PressureCorrectionSIMPLE::SIMPLE,
                     int pr1 = -1, int pr2 = -1, int pr3 = -1,
                     int L = 30) {
    use_lowrank_pressure = true;

    /* Default pressure ranks = velocity ranks */
    if (pr1 < 0) pr1 = ranks[0];
    if (pr2 < 0) pr2 = ranks[1];
    if (pr3 < 0) pr3 = ranks[2];

    pv_coupling.init(nx, ny, nz, dx, dy, dz, dt, pr1, pr2, pr3, L);

    if (algorithm == PressureCorrectionSIMPLE::SIMPLE) {
      pv_coupling.set_simple(0.3, 0.7, 3);
    } else {
      pv_coupling.set_piso();
    }
  }

  /*------------------------------------------------------------------------
   * Full SIMPLE time step:
   *   for i_outer = 1..n_outer:
   *     1. Momentum prediction (PERK): incorporate -∇p^n in RHS
   *     2. Pressure correction: ∇²p' = (1/dt)∇·u*
   *     3. Velocity correction: u = u* - dt·∇p'
   *     4. Pressure update:     p = p + α_p·p'
   *
   * eval_rhs: callback for convection + forcing (same as step_perk2).
   *           The pressure gradient is added internally.
   *----------------------------------------------------------------------*/
  void step_simple(
      std::function<void(int, const TuckerTensor3D[3], double*)> eval_rhs) {
    refuse_lid_exact("DLRAMomentum::step_simple");

    int n_outer_iter = pv_coupling.n_outer;

    for (int outer = 0; outer < n_outer_iter; outer++) {

      /* 1. Momentum prediction with pressure gradient in RHS.
       *    The eval_rhs callback provides -convection + body forces.
       *    We add -∇p^n to it. */
      auto G_eval_with_pressure = [&](int comp,
                                       const TuckerTensor3D Y_state[3],
                                       double* G_out) {
        /* Get convection + forcing from callback */
        eval_rhs(comp, Y_state, G_out);

        /* Add -∇p contribution (pressure gradient at face locations) */
        if (use_lowrank_pressure && pv_coupling.p_initialized) {
          TuckerTensor3D dpdx_tk, dpdy_tk, dpdz_tk;
          compute_pressure_gradient_tucker(pv_coupling.p_tk, dx, dy, dz,
                                            dpdx_tk, dpdy_tk, dpdz_tk);

          /* Select the component-appropriate gradient */
          TuckerTensor3D* grad_comp[3] = {&dpdx_tk, &dpdy_tk, &dpdz_tk};
          int n_total = field[comp].ni * field[comp].nj * field[comp].nk;
          std::vector<double> grad_full(n_total);
          grad_comp[comp]->to_full(grad_full.data());

          /* RHS -= ∇p  (pressure gradient opposes flow) */
          for (int i = 0; i < n_total; i++)
            G_out[i] -= grad_full[i];
        }
      };

      /* PERK momentum prediction */
      for (int comp = 0; comp < 3; comp++) {
        auto G_eval = [&](const TuckerTensor3D& Yc, double* G_out) {
          TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
          Y_temp[comp] = Yc;
          G_eval_with_pressure(comp, Y_temp, G_out);
        };
        Y[comp] = perk[comp].step_perk2(Y[comp], G_eval, dt);
      }

      /* 2-4. Pressure correction and velocity correction */
      pv_coupling.couple(Y);
    }

    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Full PISO time step:
   *   1. Momentum prediction (PERK): incorporate -∇p^n
   *   2. First corrector:  ∇²p'  = (1/dt)∇·u*  → correct u, p
   *   3. Second corrector: ∇²p'' = (1/dt)∇·u'  → correct u, p
   *
   * No outer iterations needed for transient flows.
   *----------------------------------------------------------------------*/
  void step_piso(
      std::function<void(int, const TuckerTensor3D[3], double*)> eval_rhs) {
    /* PISO uses the same mechanism as SIMPLE but with alpha=1.0
     * and two corrector steps instead of outer iterations. */
    step_simple(eval_rhs);
  }

  /*------------------------------------------------------------------------
   * Tucker-native SIMPLE time step.
   *
   * Fully O(r · n²) — no n³ arrays anywhere:
   *   - Convection via DEIM slice callbacks + Tucker projection
   *   - Pressure gradient projected via Tucker mode-factor replacement
   *   - Pressure correction via low-rank Poisson (exp-sum)
   *   - Velocity correction via Tucker add
   *
   * For each outer iteration:
   *   1. Compute -∇p^n in Tucker format
   *   2. PERK2 momentum prediction with Tucker-native DEIM convection
   *      + projected pressure gradient forcing
   *   3. Pressure correction: ∇²p' = (1/dt)∇·u*
   *   4. Velocity correction: u = u* - dt·∇p'
   *   5. Pressure update: p = p + α_p·p'
   *----------------------------------------------------------------------*/
  /* Synchronous (Jacobi) predictor, DLRA_SYNC_STAGES=1 (review item M1,
   * 2026-10-04): every stage-1 right-hand side from the old vector state,
   * then every stage-2 right-hand side from the vector midpoint state, on the
   * production strict combined PERK2 step.  forcing_c[c] is the (possibly
   * null) Tucker forcing of component c; the exact sources (lid datum,
   * exact_forcing) enter through the integrators as in the sweep. */
  void predictor_sync(const TuckerTensor3D* const forcing_c[3], int krylov_m) {
    if (periodic_mode || (dense_ortho_mode != 0 && dense_ortho_mode != 3) ||
        use_midpoint_phi || !(use_krylov_strict_linear_combined || use_phi_functions)) {
      std::fprintf(stderr, "DLRA_SYNC_STAGES=1 needs the cavity and the "
                           "strict combined PERK2 step\n");
      std::abort();
    }
    /* DLRA_DENSE_ORTHO=3: Dirac-Frenkel of the dense convection, evaluated
     * from the same vector state as the slices would be */
    auto set_df = [&](int comp, TuckerTensor3D* Yv) {
      if (dense_ortho_mode != 3) return;
      perk[comp].dense_df_eval = [this, comp, Yv](const TuckerTensor3D& Yc, double* Gout) {
        TuckerTensor3D Yt[3] = {Yv[0], Yv[1], Yv[2]};
        Yt[comp] = Yc;
        eval_convection_full(comp, Yt, Gout);
      };
    };
    /* DLRA_NORMAL_DIAG: the dense convection at the stage state, for the
     * normal-component diagnostic only (PERKIntegrator::normal_record) */
    auto set_diag = [&](int comp, TuckerTensor3D* Yv) {
      if (perk[comp].normal_diag_every <= 0 || skip_convection) return;
      perk[comp].diag_G_eval = [this, comp, Yv](const TuckerTensor3D& Yc, double* Gout) {
        TuckerTensor3D Yt[3] = {Yv[0], Yv[1], Yv[2]};
        Yt[comp] = Yc;
        eval_convection_full(comp, Yt, Gout);
      };
    };
    TuckerTensor3D Y_old[3] = {Y[0], Y[1], Y[2]};
    TuckerTensor3D Y_mid[3];
    PERKIntegrator::StrictStage st[3];
    auto eval_comp = [&](int comp, TuckerTensor3D* Yv,
                         int mode, int idx, double* sl) {
      if (skip_convection) {
        const int* n = perk[comp].n;
        std::fill(sl, sl + (size_t)n[mode == 0 ? 1 : 0] * n[mode == 2 ? 1 : 2], 0.0);
        return;
      }
      if (comp == 0)      eval_convection_slice_u(Yv, mode, idx, sl);
      else if (comp == 1) eval_convection_slice_v(Yv, mode, idx, sl);
      else                eval_convection_slice_w(Yv, mode, idx, sl);
    };
    /* DLRA_CONV_SAMPLING=fibers: the same convection at the points and
     * fibres the projection needs (conv_cross / conv_fibers) */
    auto set_fib = [&](int comp, TuckerTensor3D* Yv) {
      PERKIntegrator& P = perk[comp];
      if (!P.conv_fibers || external_w_forcing) {
        P.eval_G_cross = nullptr; P.eval_G_fibers = nullptr; return;
      }
      P.eval_G_cross = [this, comp, Yv](const TuckerTensor3D& Yc, const std::vector<int>& I0,
                                        const std::vector<int>& I1, const std::vector<int>& I2,
                                        double* out) {
        if (skip_convection) {
          std::fill(out, out + I0.size() * I1.size() * I2.size(), 0.0);
          return;
        }
        TuckerTensor3D Yt[3] = {Yv[0], Yv[1], Yv[2]};
        Yt[comp] = Yc;
        eval_convection_cross(comp, Yt, I0, I1, I2, out);
      };
      P.eval_G_fibers = [this, comp, Yv](const TuckerTensor3D& Yc, int k, int np,
                                         const int* jA, const int* jB, double* out) {
        if (skip_convection) {
          std::fill(out, out + (size_t)Yc.n[k] * np, 0.0);
          return;
        }
        TuckerTensor3D Yt[3] = {Yv[0], Yv[1], Yv[2]};
        Yt[comp] = Yc;
        eval_convection_fibers(comp, Yt, k, np, jA, jB, out);
      };
    };
    for (int comp = 0; comp < 3; comp++) {
      auto eval_old = [&, comp](const TuckerTensor3D& Yc,
                                int mode, int idx, double* sl) {
        TuckerTensor3D Y_temp[3] = {Y_old[0], Y_old[1], Y_old[2]};
        Y_temp[comp] = Yc;
        eval_comp(comp, Y_temp, mode, idx, sl);
      };
      set_df(comp, Y_old);
      set_fib(comp, Y_old);
      set_diag(comp, Y_old);
      perk[comp].strict_combined_stage1(st[comp], Y_old[comp], eval_old, dt,
                                        forcing_c[comp], krylov_m);
      Y_mid[comp] = st[comp].Y_half;
    }
    for (int comp = 0; comp < 3; comp++) {
      auto eval_mid = [&, comp](const TuckerTensor3D& Yc,
                                int mode, int idx, double* sl) {
        TuckerTensor3D Y_temp[3] = {Y_mid[0], Y_mid[1], Y_mid[2]};
        Y_temp[comp] = Yc;
        eval_comp(comp, Y_temp, mode, idx, sl);
      };
      set_df(comp, Y_mid);
      set_fib(comp, Y_mid);
      set_diag(comp, Y_mid);
      Y[comp] = perk[comp].strict_combined_stage2(st[comp], Y_old[comp], eval_mid, dt,
                                                  forcing_c[comp], krylov_m);
      perk[comp].dense_df_eval = nullptr;
      perk[comp].diag_G_eval = nullptr;
      perk[comp].eval_G_cross = nullptr;
      perk[comp].eval_G_fibers = nullptr;
    }
  }

  void step_simple_tucker() {
    int n_outer_iter = pv_coupling.n_outer;
    bool prof = g_timings().enabled;
    if ((dense_ortho_mode == 3) &&
        (periodic_mode || use_midpoint_phi ||
         !(use_krylov_strict_linear_combined || use_phi_functions))) {
      std::fprintf(stderr, "DLRA_DENSE_ORTHO=3 needs the cavity and the strict "
                           "combined PERK2 step\n");
      std::abort();
    }
    install_lid_source();

    for (int outer = 0; outer < n_outer_iter; outer++) {

      /* 1. Compute pressure gradient components in Tucker format */
      TuckerTensor3D dpdx_tk, dpdy_tk, dpdz_tk;
      if (use_lowrank_pressure && pv_coupling.p_initialized) {
        ScopedTimer t(g_timings().pressure_grad, prof);
        NProf np("pred  pressure-gradient forcing");
        if (periodic_mode)
          compute_pressure_gradient_tucker_periodic(pv_coupling.p_tk, dx, dy, dz,
                                                     dpdx_tk, dpdy_tk, dpdz_tk);
        else
          compute_pressure_gradient_tucker(pv_coupling.p_tk, dx, dy, dz,
                                            dpdx_tk, dpdy_tk, dpdz_tk);
        /* Negate: forcing = -∇p */
        dpdx_tk.scale(-1.0);
        dpdy_tk.scale(-1.0);
        dpdz_tk.scale(-1.0);
      }

      /* 2. PERK2 momentum prediction with DEIM convection + pressure */
      TuckerTensor3D* grad_comps[3] = {&dpdx_tk, &dpdy_tk, &dpdz_tk};

      /* Rank-based adaptive projector decision — per component, locked across
       * the (possibly multiple) PERK2 stages of this step.  No-op unless
       * projector_kind == Adaptive. */
      for (int comp = 0; comp < 3; comp++) {
        if (perk[comp].projector_kind == ProjectorKind::Adaptive)
          perk[comp].update_adaptive_projector(Y[comp]);
      }

      if (sync_stages) {
        const TuckerTensor3D* forcing_c[3] = {nullptr, nullptr, nullptr};
        if (use_lowrank_pressure && pv_coupling.p_initialized)
          for (int c = 0; c < 3; c++) forcing_c[c] = grad_comps[c];
        predictor_sync(forcing_c, krylov_depth);
      } else
      for (int comp = 0; comp < 3; comp++) {
        auto eval_slice = [&](const TuckerTensor3D& Yc,
                              int mode, int idx, double* sl) {
          if (skip_convection) {
            const int* n = perk[comp].n;
            std::fill(sl, sl + (size_t)n[mode == 0 ? 1 : 0] * n[mode == 2 ? 1 : 2], 0.0);
            return;
          }
          TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
          Y_temp[comp] = Yc;

          if (periodic_mode)
            eval_convection_slice_periodic(comp, Y_temp, mode, idx, sl);
          else if (comp == 0)
            eval_convection_slice_u(Y_temp, mode, idx, sl);
          else if (comp == 1)
            eval_convection_slice_v(Y_temp, mode, idx, sl);
          else
            eval_convection_slice_w(Y_temp, mode, idx, sl);
        };

        /* Pass pressure gradient as Tucker forcing if available */
        const TuckerTensor3D* forcing = nullptr;
        if (use_lowrank_pressure && pv_coupling.p_initialized)
          forcing = grad_comps[comp];

        if (dense_ortho_mode == 3) {
          /* The production strict step with the Dirac-Frenkel projection of
           * the DENSE convection in place of V-DEIM (mechanism study). */
          perk[comp].dense_df_eval = [&](const TuckerTensor3D& Yc, double* Gout) {
            TuckerTensor3D Yt[3] = {Y[0], Y[1], Y[2]};
            Yt[comp] = Yc;
            eval_convection_full(comp, Yt, Gout);
          };
          Y[comp] = perk[comp].step_perk2_deim_tucker_strict_combined(
              Y[comp], eval_slice, dt, forcing, krylov_depth);
          perk[comp].dense_df_eval = nullptr;
        } else if (dense_ortho_mode != 0) {
          /* Gold-standard dense orthogonal projection (mechanism study). */
          auto eval_G_dense = [&](const TuckerTensor3D& Yc, double* Gout) {
            TuckerTensor3D Yt[3] = {Y[0], Y[1], Y[2]};
            Yt[comp] = Yc;
            eval_convection_full(comp, Yt, Gout);
          };
          Y[comp] = perk[comp].step_perk2_ortho_forced(
              Y[comp], eval_G_dense, dt, forcing, dense_ortho_mode == 2, 2);
        } else if (use_midpoint_phi) {
          /* Exponential-midpoint φ₁-only realization (scheme comparison;
             see use_midpoint_phi declaration). */
          Y[comp] = perk[comp].step_perk2_deim_tucker_midpoint_combined(
              Y[comp], eval_slice, dt, forcing, krylov_depth);
        } else if (use_krylov_strict_linear_combined) {
          /* Linear-integrand strict combined-φ — single combined Krylov
             seeded by [Y, G₁, G₂], single apply_phi_sum, no G₂−G₁
             materialization. */
          Y[comp] = perk[comp].step_perk2_deim_tucker_strict_combined(
              Y[comp], eval_slice, dt, forcing, krylov_depth);
        } else if (use_phi_functions) {
          /* Realization (i): elegant "lucky-Krylov" phi-evaluation.  A single
             combined block [Y | G1] (stage 1) / [Y | G1 | G2] (stage 2) is
             orthonormalized and used to seed one shared extended Krylov space
             per mode, from which exp(hL)Y and the phi_1/phi_2 increments are
             all evaluated (apply_phi_sum).  Because the projected nonlinearity
             already lies in the span of the tangent factors, the space needs
             no power-iteration expansion and converges at minimal depth
             (validated: rel err flat from krylov_m=1, test_perk2_strict_combined).
             This is the memory-lean O(nr) realization that forms no dense
             O(n^2) 1D exponentials. */
          Y[comp] = perk[comp].step_perk2_deim_tucker_strict_combined(
              Y[comp], eval_slice, dt, forcing, krylov_depth);
        } else {
          Y[comp] = perk[comp].step_perk2_deim_tucker(
              Y[comp], eval_slice, dt, forcing);
        }
      }

      /* 3-5. Pressure correction and velocity correction */
      if (use_tangent_stokes) {
        TuckerTensor3D uc, vc, wc;
        pv_coupling.correct_tangent_stokes(Y[0], Y[1], Y[2], uc, vc, wc);
        Y[0] = std::move(uc); Y[1] = std::move(vc); Y[2] = std::move(wc);
      } else {
        pv_coupling.couple(Y);
      }
    }

    /* σ-ratio diagnostic (no-op when CSV pointer is null). */
    if (g_sigma_ratio_csv()) {
      for (int c = 0; c < 3; c++) {
        double ratios[3];
        Y[c].singular_ratio_per_mode(ratios);
        fprintf(g_sigma_ratio_csv(), "%d,%d,%.6e,%.6e,%.6e\n",
                step_count, c, ratios[0], ratios[1], ratios[2]);
      }
      fflush(g_sigma_ratio_csv());
    }

    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Rank-adaptive step (default since 2026-12-02): the fixed-rank step of
   * step_simple_tucker -- synchronous strict PERK2 with quadrature phi,
   * convection at points and fibres, boundary datum and pressure forcing as
   * exact sources, two PISO corrections with the shared-sketch corrector --
   * with every rounding of the predictor to the working rank replaced by the
   * energy rounding T_tau (PERKIntegrator::adapt_tol): per mode the smallest
   * rank in [r_min, r_max] whose discarded energy is below tol^2 of the
   * total.  The corrections round each velocity component to the rank its
   * predictor chose, and the accumulated pressure is truncated by the same
   * criterion within [r_min, p_ranks].  The matched FOM is the fixed-rank
   * one (fft:etd2:inc).  DLRA_ADAPT_STEPPER=lawson selects the earlier
   * stepper (Lawson exponential midpoint, slices, dense exponentials,
   * projected forcing; step_simple_tucker_adaptive_lawson) of every adaptive
   * result before 2026-12-02.
   *----------------------------------------------------------------------*/
  static bool adaptive_lawson() {
    static const bool v = [] {
      const char* e = std::getenv("DLRA_ADAPT_STEPPER");
      return e && std::strcmp(e, "lawson") == 0;
    }();
    return v;
  }

  void step_simple_tucker_adaptive(double tol, int r_min, int r_max) {
    if (adaptive_lawson()) { step_simple_tucker_adaptive_lawson(tol, r_min, r_max); return; }
    for (int c = 0; c < 3; c++) {
      perk[c].adapt_tol = tol;
      perk[c].adapt_rmin = r_min;
      perk[c].adapt_rmax = r_max;
    }
    pv_coupling.p_energy_tol = tol;
    pv_coupling.p_rmin = r_min;
    step_simple_tucker();
    for (int c = 0; c < 3; c++) perk[c].adapt_tol = 0.0;
    pv_coupling.p_energy_tol = 0.0;
  }

  /*------------------------------------------------------------------------
   * Rank-ADAPTIVE V-DEIM PISO step, Lawson form (before 2026-12-02;
   * DLRA_ADAPT_STEPPER=lawson).
   * Mirrors step_simple_tucker (same SIMPLE/PISO predictor-corrector, same
   * V-DEIM oblique convection + -grad p forcing) but the momentum predictor
   * uses the energy-adaptive dense-exp stepper, so the per-component velocity
   * rank grows/shrinks to keep discarded energy < tol in [r_min, r_max].
   *----------------------------------------------------------------------*/
  void step_simple_tucker_adaptive_lawson(double tol, int r_min, int r_max) {
    install_lid_source();
    int n_outer_iter = pv_coupling.n_outer;
    for (int outer = 0; outer < n_outer_iter; outer++) {
      TuckerTensor3D dpdx_tk, dpdy_tk, dpdz_tk;
      if (use_lowrank_pressure && pv_coupling.p_initialized) {
        if (periodic_mode)
          compute_pressure_gradient_tucker_periodic(pv_coupling.p_tk, dx, dy, dz,
                                                     dpdx_tk, dpdy_tk, dpdz_tk);
        else
          compute_pressure_gradient_tucker(pv_coupling.p_tk, dx, dy, dz,
                                            dpdx_tk, dpdy_tk, dpdz_tk);
        dpdx_tk.scale(-1.0); dpdy_tk.scale(-1.0); dpdz_tk.scale(-1.0);
      }
      TuckerTensor3D* grad_comps[3] = {&dpdx_tk, &dpdy_tk, &dpdz_tk};
      auto eval_comp = [&](int comp, TuckerTensor3D* Yv, int mode, int idx, double* sl) {
        if (periodic_mode)      eval_convection_slice_periodic(comp, Yv, mode, idx, sl);
        else if (comp == 0)     eval_convection_slice_u(Yv, mode, idx, sl);
        else if (comp == 1)     eval_convection_slice_v(Yv, mode, idx, sl);
        else                    eval_convection_slice_w(Yv, mode, idx, sl);
      };
      auto forcing_of = [&](int comp) -> const TuckerTensor3D* {
        return (use_lowrank_pressure && pv_coupling.p_initialized) ? grad_comps[comp] : nullptr;
      };
      if (sync_stages) {
        /* synchronous stages (DLRA_SYNC_STAGES=1, as predictor_sync): every
         * stage 1 from the old vector state, every stage 2 from the vector
         * midpoint state */
        TuckerTensor3D Y_old[3] = {Y[0], Y[1], Y[2]};
        TuckerTensor3D Y_mid[3];
        PERKIntegrator::AdaptiveStage st[3];
        for (int comp = 0; comp < 3; comp++) {
          auto eval_old = [&, comp](const TuckerTensor3D& Yc, int mode, int idx, double* sl) {
            TuckerTensor3D Y_temp[3] = {Y_old[0], Y_old[1], Y_old[2]};
            Y_temp[comp] = Yc;
            eval_comp(comp, Y_temp, mode, idx, sl);
          };
          perk[comp].adaptive_stage1(st[comp], Y_old[comp], eval_old, dt, tol, r_min, r_max,
                                     forcing_of(comp));
          Y_mid[comp] = st[comp].Y_half;
        }
        for (int comp = 0; comp < 3; comp++) {
          auto eval_mid = [&, comp](const TuckerTensor3D& Yc, int mode, int idx, double* sl) {
            TuckerTensor3D Y_temp[3] = {Y_mid[0], Y_mid[1], Y_mid[2]};
            Y_temp[comp] = Yc;
            eval_comp(comp, Y_temp, mode, idx, sl);
          };
          Y[comp] = perk[comp].adaptive_stage2(st[comp], Y_old[comp], eval_mid, dt, tol, r_min,
                                               r_max, forcing_of(comp));
        }
      } else
      for (int comp = 0; comp < 3; comp++) {
        auto eval_slice = [&](const TuckerTensor3D& Yc,
                              int mode, int idx, double* sl) {
          TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
          Y_temp[comp] = Yc;
          eval_comp(comp, Y_temp, mode, idx, sl);
        };
        Y[comp] = perk[comp].step_perk2_deim_tucker_adaptive(
            Y[comp], eval_slice, dt, tol, r_min, r_max, forcing_of(comp));
      }
      pv_coupling.couple(Y);
    }
    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Tucker-native PISO time step.
   *----------------------------------------------------------------------*/
  void step_piso_tucker() {
    /* PISO: alpha=1.0, two corrector steps (handled by set_piso) */
    step_simple_tucker();
  }

  /*------------------------------------------------------------------------
   * PERK2 with Leray-projected nonlinearity (no PISO splitting).
   *
   * Key idea: include the pressure INSIDE each PERK stage via the
   * Leray-Helmholtz projector P_div = I - ∇Δ⁻¹∇·, rather than
   * splitting momentum and pressure into separate steps (PISO).
   *
   * For the incompressible NS: du/dt = νΔu + P_div[-(u·∇)u]
   * where L = νΔ (diffusion, stiff) and G(u) = P_div[-(u·∇)u].
   *
   * Algorithm (strict PERK2, c₂=1, proven robust order 2):
   *
   *   Stage 1:
   *     G_conv[c] = P_DEIM[-conv_c(Y^n)]     for c = u,v,w
   *     p₁ = Δ⁻¹(∇·G_conv)                  [Leray: 1 Poisson solve]
   *     G₁[c] = G_conv[c] - ∂p₁/∂x_c        [divergence-free RHS]
   *     K₁[c] = T_r(exp(hL)·Y[c] + h·φ₁(hL)·G₁[c])
   *
   *   Stage 2:
   *     G₂[c] = P_div[-conv_c(K₁)]           [same as above]
   *     Y^{n+1}[c] = T_r(exp(hL)·Y[c] + h·φ₁(hL)·G₁[c]
   *                      + h·φ₂(hL)·(G₂[c]-G₁[c]))
   *
   * Cost: 2 Poisson solves per step (same as PISO), but O(dt²) not O(dt).
   * Requires: KrylovPhiApplicator (from perk_integrator.h).
   *----------------------------------------------------------------------*/
  void step_perk2_leray_tucker(int krylov_m = 1) {
    /* its own PERK assembly has no exact-source term, and the slices drop the
     * lid datum when it is exact */
    if (lid_source_active()) {
      std::fprintf(stderr, "step_perk2_leray_tucker has no exact lid source; "
                           "run with DLRA_LID_EXACT=0\n");
      std::abort();
    }
    bool prof = g_timings().enabled;

    /* Helper: evaluate DEIM-projected convection for ALL 3 components */
    auto eval_all_conv_deim = [&](const TuckerTensor3D Y_state[3],
                                   TuckerTensor3D G_out[3]) {
      for (int comp = 0; comp < 3; comp++) {
        auto slice_cb = [&](int mode, int idx, double* sl) {
          ScopedTimer ts(g_timings().conv_slices, prof);
          if (comp == 0) eval_convection_slice_u(Y_state, mode, idx, sl);
          else if (comp == 1) eval_convection_slice_v(Y_state, mode, idx, sl);
          else eval_convection_slice_w(Y_state, mode, idx, sl);
        };
        { ScopedTimer t(g_timings().deim_build, prof);
          perk[comp].update_projector(Y_state[comp]);
        }
        { ScopedTimer t(g_timings().deim_project, prof);
          G_out[comp] = perk[comp].proj.project_tucker_dispatch(
              Y_state[comp], slice_cb,
              perk[comp].n[0], perk[comp].n[1], perk[comp].n[2],
              ranks[0], ranks[1], ranks[2],
              perk[comp].effective_projector_kind());
        }
      }
    };

    /* Helper: apply Leray projection to G_conv[3] → G_leray[3]
     * G_leray = G_conv - ∇Δ⁻¹(∇·G_conv)                        */
    auto leray_project = [&](const TuckerTensor3D G_conv[3],
                              TuckerTensor3D G_leray[3]) {
      /* Divergence: ∇·G_conv (maps staggered → cell-centered) */
      TuckerTensor3D div_G;
      { ScopedTimer t(g_timings().vel_correct, prof);
        div_G = pv_coupling.periodic
            ? compute_divergence_tucker_periodic(G_conv[0], G_conv[1], G_conv[2], dx, dy, dz)
            : compute_divergence_tucker(G_conv[0], G_conv[1], G_conv[2], dx, dy, dz);
        /* Truncate divergence to pressure ranks */
        int pr0 = pv_coupling.p_ranks[0], pr1 = pv_coupling.p_ranks[1], pr2 = pv_coupling.p_ranks[2];
        if (div_G.r[0] > pr0 || div_G.r[1] > pr1 || div_G.r[2] > pr2)
          div_G = div_G.truncate(pr0, pr1, pr2);
      }

      /* Poisson solve: p = Δ⁻¹(∇·G_conv) */
      TuckerTensor3D p_leray;
      { ScopedTimer t(g_timings().poisson, prof);
        p_leray = pv_coupling.poisson.solve(div_G,
            pv_coupling.p_ranks[0], pv_coupling.p_ranks[1], pv_coupling.p_ranks[2]);
      }

      /* Pressure gradient */
      TuckerTensor3D dpdx, dpdy, dpdz;
      { ScopedTimer t(g_timings().pressure_grad, prof);
        if (pv_coupling.periodic)
          compute_pressure_gradient_tucker_periodic(p_leray, dx, dy, dz, dpdx, dpdy, dpdz);
        else
          compute_pressure_gradient_tucker(p_leray, dx, dy, dz, dpdx, dpdy, dpdz);
      }

      /* G_leray[c] = G_conv[c] - ∂p/∂x_c */
      TuckerTensor3D* grad[3] = {&dpdx, &dpdy, &dpdz};
      { ScopedTimer t(g_timings().tucker_arith, prof);
        for (int c = 0; c < 3; c++) {
          TuckerTensor3D neg_grad = grad[c]->scaled(-1.0);
          G_leray[c] = G_conv[c].add(neg_grad);
          G_leray[c] = G_leray[c].truncate(ranks[0], ranks[1], ranks[2]);
        }
      }

      /* Update accumulated pressure for diagnostics */
      pv_coupling.p_tk = p_leray;
      pv_coupling.last_div_norm = div_G.frobenius_norm();
    };

    /* ═══════ Stage 1 ═══════ */
    TuckerTensor3D G_conv1[3], G1[3];
    eval_all_conv_deim(Y, G_conv1);
    leray_project(G_conv1, G1);

    /* K₁[c] = T_r(exp(hL)·Y[c] + h·φ₁(hL)·G₁[c]) */
    TuckerTensor3D K1[3];
    for (int comp = 0; comp < 3; comp++) {
      /* Build Krylov basis from G₁'s Tucker factors */
      KrylovPhiApplicator krylov_G1;
      { ScopedTimer t(g_timings().diffusion_exp, prof);
        krylov_G1.build(perk[comp].D2s(), G1[comp], krylov_m);
      }

      /* exp(hL)·Y[comp] — rank-preserving via Kronecker product */
      TuckerTensor3D expFullY;
      { ScopedTimer t(g_timings().diffusion_exp, prof);
        expFullY = perk[comp].apply_exp(Y[comp], false);
      }

      /* φ₁(h·ν·L)·G₁[comp] */
      TuckerTensor3D phi1G1;
      { ScopedTimer t(g_timings().diffusion_exp, prof);
        phi1G1 = krylov_G1.apply_phi(
            dt * nu, G1[comp], 1, ranks[0], ranks[1], ranks[2]);
      }
      phi1G1.scale(dt);

      { ScopedTimer t(g_timings().tucker_arith, prof);
        K1[comp] = expFullY.add(phi1G1);
        K1[comp] = K1[comp].truncate(ranks[0], ranks[1], ranks[2]);
      }
    }

    /* ═══════ Stage 2 ═══════ */
    TuckerTensor3D G_conv2[3], G2[3];
    eval_all_conv_deim(K1, G_conv2);
    leray_project(G_conv2, G2);

    /* Y_new[c] = T_r(exp(hL)·Y[c] + h·φ₁(hL)·G₁[c] + h·φ₂(hL)·(G₂[c]-G₁[c])) */
    for (int comp = 0; comp < 3; comp++) {
      KrylovPhiApplicator krylov_G1;
      { ScopedTimer t(g_timings().diffusion_exp, prof);
        krylov_G1.build(perk[comp].D2s(), G1[comp], krylov_m);
      }

      TuckerTensor3D expFullY;
      { ScopedTimer t(g_timings().diffusion_exp, prof);
        expFullY = perk[comp].apply_exp(Y[comp], false);
      }

      TuckerTensor3D phi1G1;
      { ScopedTimer t(g_timings().diffusion_exp, prof);
        phi1G1 = krylov_G1.apply_phi(
            dt * nu, G1[comp], 1, ranks[0], ranks[1], ranks[2]);
      }
      phi1G1.scale(dt);

      /* G₂ - G₁ */
      TuckerTensor3D diff;
      { ScopedTimer t(g_timings().tucker_arith, prof);
        TuckerTensor3D G1_neg = G1[comp].scaled(-1.0);
        diff = G2[comp].add(G1_neg);
        diff = diff.truncate(ranks[0], ranks[1], ranks[2]);
      }

      /* φ₂(h·ν·L)·(G₂-G₁), with c₂=1 → coefficient = h */
      KrylovPhiApplicator krylov_diff;
      TuckerTensor3D phi2diff;
      { ScopedTimer t(g_timings().diffusion_exp, prof);
        krylov_diff.build(perk[comp].D2s(), diff, krylov_m);
        phi2diff = krylov_diff.apply_phi(
            dt * nu, diff, 2, ranks[0], ranks[1], ranks[2]);
      }
      phi2diff.scale(dt); /* c₂=1 → h/c₂ = h */

      /* Assemble: Y_new = exp·Y + h·φ₁·G₁ + h·φ₂·(G₂-G₁) */
      { ScopedTimer t(g_timings().tucker_arith, prof);
        Y[comp] = expFullY.add(phi1G1);
        Y[comp] = Y[comp].add(phi2diff);
        Y[comp] = Y[comp].truncate(ranks[0], ranks[1], ranks[2]);
      }
    }

    /* Divergence cleanup: the PERK combination and Tucker truncation
     * break div-freedom even though G₁,G₂ are Leray-projected.
     * One lightweight Poisson correction restores ∇·u ≈ 0 without
     * degrading the second-order temporal accuracy (the correction
     * is O(dt³) since the Leray projection already handled O(dt²)). */
    if (use_lowrank_pressure) {
      TuckerTensor3D u_c, v_c, w_c;
      pv_coupling.correct(Y[0], Y[1], Y[2], u_c, v_c, w_c);
      Y[0] = u_c; Y[1] = v_c; Y[2] = w_c;
    }

    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Momentum-only step (no pressure correction).
   * For convergence order testing: isolates PERK time integration error
   * from PISO splitting error.
   *----------------------------------------------------------------------*/
  void step_momentum_only() {
    install_lid_source();
    bool prof = g_timings().enabled;

    for (int comp = 0; comp < 3; comp++) {
      auto eval_slice = [&](const TuckerTensor3D& Yc,
                            int mode, int idx, double* sl) {
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;
        if (comp == 0)
          eval_convection_slice_u(Y_temp, mode, idx, sl);
        else if (comp == 1)
          eval_convection_slice_v(Y_temp, mode, idx, sl);
        else
          eval_convection_slice_w(Y_temp, mode, idx, sl);
      };

      if (use_phi_functions)
        Y[comp] = perk[comp].step_perk2_deim_tucker_krylov(
            Y[comp], eval_slice, dt, nullptr, krylov_depth);
      else
        Y[comp] = perk[comp].step_perk2_deim_tucker(
            Y[comp], eval_slice, dt, nullptr);
    }

    time += dt;
    step_count++;
  }

  /*========================================================================
   * Methods with ORTHOGONAL tangent space projection (no DEIM).
   *
   * These reconstruct full velocity fields from Tucker (O(n³)), evaluate
   * convection on the full grid, then project using the 7-term orthogonal
   * inclusion-exclusion formula.
   *========================================================================*/

  /*------------------------------------------------------------------------
   * Evaluate full-grid convection for one component.
   *
   * 1. Reconstruct all 3 velocity fields from Tucker to full staggered arrays
   * 2. Evaluate convection on full grid
   * 3. Negate (G = -conv) and add lid forcing
   *----------------------------------------------------------------------*/
  void eval_convection_full(int comp, const TuckerTensor3D Y_state[3],
                             double* G_out) const {
    /* Full staggered grid dimensions (including boundary faces) */
    int nu_x = nx+1, nu_y = ny, nu_z = nz;
    int nv_x = nx, nv_y = ny+1, nv_z = nz;
    int nw_x = nx, nw_y = ny, nw_z = nz+1;

    /* Reconstruct velocity with zero boundary padding */
    std::vector<double> u_full(nu_x * nu_y * nu_z, 0.0);
    std::vector<double> v_full(nv_x * nv_y * nv_z, 0.0);
    std::vector<double> w_full(nw_x * nw_y * nw_z, 0.0);

    /* u interior: Tucker (nx-1, ny, nz) → faces 1..nx-1 */
    {
      int ni = nx-1;
      std::vector<double> u_int(ni * ny * nz);
      Y_state[0].to_full(u_int.data());
      for (int ii = 0; ii < ni; ii++)
        for (int j = 0; j < ny; j++)
          for (int k = 0; k < nz; k++)
            u_full[(ii+1)*nu_y*nu_z + j*nu_z + k] = u_int[ii*ny*nz + j*nz + k];
    }

    /* v interior: Tucker (nx, ny-1, nz) → faces 1..ny-1 */
    {
      int nj = ny-1;
      std::vector<double> v_int(nx * nj * nz);
      Y_state[1].to_full(v_int.data());
      for (int i = 0; i < nx; i++)
        for (int jj = 0; jj < nj; jj++)
          for (int k = 0; k < nz; k++)
            v_full[i*nv_y*nv_z + (jj+1)*nv_z + k] = v_int[i*nj*nz + jj*nz + k];
    }

    /* w interior: Tucker (nx, ny, nz-1) → faces 1..nz-1 */
    {
      int nk = nz-1;
      std::vector<double> w_int(nx * ny * nk);
      Y_state[2].to_full(w_int.data());
      for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++)
          for (int kk = 0; kk < nk; kk++)
            w_full[i*nw_y*nw_z + j*nw_z + (kk+1)] = w_int[i*ny*nk + j*nk + kk];
    }

    /* -(u.grad)u_comp with the shared stencil (conv_point), as the slices. */
    FullVelocityAccessor acc;
    acc.f[0] = u_full.data(); acc.s1[0] = nu_y; acc.s2[0] = nu_z;
    acc.f[1] = v_full.data(); acc.s1[1] = nv_y; acc.s2[1] = nv_z;
    acc.f[2] = w_full.data(); acc.s1[2] = nw_y; acc.s2[2] = nw_z;
    if (comp == 0) {
      conv_dense<0>(acc, G_out);
      if (!lid_source_active()) add_lid_forcing_u(G_out, nx-1, ny, nz);
    } else if (comp == 1) {
      conv_dense<1>(acc, G_out);
    } else {
      conv_dense<2>(acc, G_out);
    }
  }

  /*------------------------------------------------------------------------
   * Momentum-only step with orthogonal projection (no DEIM, no pressure).
   *
   * perk_order: 1 = PERK1 (exponential Euler)
   *             2 = PERK2 (exponential midpoint)
   *----------------------------------------------------------------------*/
  void step_momentum_only_ortho(int perk_order = 2) {
    install_lid_source();
    for (int comp = 0; comp < 3; comp++) {
      auto eval_G = [&](const TuckerTensor3D& Yc, double* G_out) {
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;
        eval_convection_full(comp, Y_temp, G_out);
      };
      if (perk_order == 1)
        Y[comp] = perk[comp].step_perk1_ortho(Y[comp], eval_G, dt);
      else
        Y[comp] = perk[comp].step_perk2_ortho(Y[comp], eval_G, dt);
    }
    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Momentum-only step with φ-functions + orthogonal projection.
   *
   * method: "perk1"      = PERK1 (φ₁, order 1)
   *         "nonstrict"  = PERK2 non-strict (φ₁ only, c₂=1/2)
   *         "strict"     = PERK2 strict (φ₁+φ₂, c₂=1, or c₂=½ = eq:perk2)
   * krylov_m: extended Krylov depth (1 or 2 recommended)
   *----------------------------------------------------------------------*/
  void step_momentum_only_krylov(int perk_order = 1, int krylov_m = 1,
                                 double c2 = 1.0) {
    install_lid_source();
    for (int comp = 0; comp < 3; comp++) {
      auto eval_G = [&](const TuckerTensor3D& Yc, double* G_out) {
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;
        eval_convection_full(comp, Y_temp, G_out);
      };
      if (perk_order == 1)
        Y[comp] = perk[comp].step_perk1_krylov(Y[comp], eval_G, dt, krylov_m);
      else
        Y[comp] = perk[comp].step_perk2_strict(Y[comp], eval_G, dt, krylov_m, c2);
    }
    time += dt;
    step_count++;
  }

  void step_momentum_only_nonstrict(int krylov_m = 1) {
    install_lid_source();
    for (int comp = 0; comp < 3; comp++) {
      auto eval_G = [&](const TuckerTensor3D& Yc, double* G_out) {
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;
        eval_convection_full(comp, Y_temp, G_out);
      };
      Y[comp] = perk[comp].step_perk2_nonstrict(Y[comp], eval_G, dt, krylov_m);
    }
    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Momentum-only step through the PRODUCTION V-DEIM combined-Krylov
   * PERK2 path (the same integrator step_simple_tucker/PISO uses), for
   * the strict-vs-midpoint scheme comparison:
   *   midpoint=false → step_perk2_deim_tucker_strict_combined (two-φ)
   *   midpoint=true  → step_perk2_deim_tucker_midpoint_combined (φ₁-only)
   * No pressure coupling. step_momentum_only() is left untouched.
   *----------------------------------------------------------------------*/
  void step_momentum_only_deim_combined(bool midpoint, int krylov_m = 2) {
    install_lid_source();
    if (sync_stages && !midpoint && (dense_ortho_mode == 0 || dense_ortho_mode == 3)) {
      const TuckerTensor3D* none[3] = {nullptr, nullptr, nullptr};
      predictor_sync(none, krylov_m);
      time += dt;
      step_count++;
      return;
    }
    for (int comp = 0; comp < 3; comp++) {
      auto eval_slice = [&](const TuckerTensor3D& Yc,
                            int mode, int idx, double* sl) {
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;
        if (comp == 0)
          eval_convection_slice_u(Y_temp, mode, idx, sl);
        else if (comp == 1)
          eval_convection_slice_v(Y_temp, mode, idx, sl);
        else
          eval_convection_slice_w(Y_temp, mode, idx, sl);
      };
      /* DLRA_DENSE_ORTHO=3: Dirac-Frenkel of the dense convection instead */
      if (dense_ortho_mode == 3)
        perk[comp].dense_df_eval = [&](const TuckerTensor3D& Yc, double* Gout) {
          TuckerTensor3D Yt[3] = {Y[0], Y[1], Y[2]};
          Yt[comp] = Yc;
          eval_convection_full(comp, Yt, Gout);
        };
      if (midpoint)
        Y[comp] = perk[comp].step_perk2_deim_tucker_midpoint_combined(
            Y[comp], eval_slice, dt, nullptr, krylov_m);
      else
        Y[comp] = perk[comp].step_perk2_deim_tucker_strict_combined(
            Y[comp], eval_slice, dt, nullptr, krylov_m);
      perk[comp].dense_df_eval = nullptr;
    }
    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Momentum-only PERK1 (φ₁) on the same slice/projector/φ-sum machinery
   * (step_perk1_deim_tucker_combined): the order-one arm next to
   * step_momentum_only_deim_combined, for whichever projector_kind is set.
   *----------------------------------------------------------------------*/
  void step_momentum_only_deim_perk1(int krylov_m = 2) {
    install_lid_source();
    for (int comp = 0; comp < 3; comp++) {
      auto eval_slice = [&](const TuckerTensor3D& Yc,
                            int mode, int idx, double* sl) {
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;
        if (comp == 0)
          eval_convection_slice_u(Y_temp, mode, idx, sl);
        else if (comp == 1)
          eval_convection_slice_v(Y_temp, mode, idx, sl);
        else
          eval_convection_slice_w(Y_temp, mode, idx, sl);
      };
      Y[comp] = perk[comp].step_perk1_deim_tucker_combined(
          Y[comp], eval_slice, dt, krylov_m);
    }
    time += dt;
    step_count++;
  }


  /*------------------------------------------------------------------------
   * Lid BC forcing for u-component (nonzero at k=nz-1)
   *----------------------------------------------------------------------*/
  /*------------------------------------------------------------------------
   * Periodic staggered convection: -(u·∇)φ for component `comp`.
   *
   * On the periodic staggered grid, all components have N×N×N unknowns.
   * The convection uses central differences with modular wrapping.
   * Velocity interpolation from other face locations uses simple
   * averaging of two neighbors (same as cavity, but with periodic wrap).
   *
   * For component comp advected by (u,v,w):
   *   mode 0: fix x-index, compute on (N×N) slice in (y,z)
   *   mode 1: fix y-index, compute on (N×N) slice in (x,z)
   *   mode 2: fix z-index, compute on (N×N) slice in (x,y)
   *----------------------------------------------------------------------*/
  void eval_convection_slice_periodic(int comp,
                                       const TuckerTensor3D Y_state[3],
                                       int mode, int idx,
                                       double* slice_out) const {
    int N = nx;  /* all dims equal for periodic */
    int ss = N * N;  /* slice size */
    double h_inv = 1.0 / dx;

    /* Extract slices of the advected component at idx ± 1 (periodic) */
    std::vector<double> phi_m(ss), phi_0(ss), phi_p(ss);
    Y_state[comp].extract_slice(mode, (idx - 1 + N) % N, phi_m.data());
    Y_state[comp].extract_slice(mode, idx, phi_0.data());
    Y_state[comp].extract_slice(mode, (idx + 1) % N, phi_p.data());

    /* Extract velocity slices at idx for advection velocities */
    std::vector<double> u_sl(ss), v_sl(ss), w_sl(ss);
    Y_state[0].extract_slice(mode, idx, u_sl.data());
    Y_state[1].extract_slice(mode, idx, v_sl.data());
    Y_state[2].extract_slice(mode, idx, w_sl.data());

    /* Also need velocity at idx-1 for staggered interpolation:
     * The advecting velocity at a face location needs averaging with
     * the neighbor.  For periodic, idx-1 wraps. */
    std::vector<double> u_m(ss), v_m(ss), w_m(ss);
    Y_state[0].extract_slice(mode, (idx - 1 + N) % N, u_m.data());
    Y_state[1].extract_slice(mode, (idx - 1 + N) % N, v_m.data());
    Y_state[2].extract_slice(mode, (idx - 1 + N) % N, w_m.data());

    for (int a = 0; a < N; a++)
      for (int b = 0; b < N; b++) {
        int si = a * N + b;
        int am = ((a - 1 + N) % N) * N + b;
        int ap = ((a + 1) % N) * N + b;
        int bm = a * N + ((b - 1 + N) % N);
        int bp = a * N + ((b + 1) % N);

        /* Gradient of advected field: central differences */
        double dphi_mode = (phi_p[si] - phi_m[si]) * (0.5 * h_inv);
        double dphi_a = (phi_0[ap] - phi_0[am]) * (0.5 * h_inv);
        double dphi_b = (phi_0[bp] - phi_0[bm]) * (0.5 * h_inv);

        /* Advecting velocity at the face location of the advected field.
         * On a staggered grid, the self-advection velocity is at the
         * correct location, but cross-velocities need interpolation.
         * For simplicity (collocated-equivalent on periodic grid): */
        double vel_mode, vel_a, vel_b;
        if (mode == 0) {
          /* Slice along x: (a,b) = (y,z). Advected comp at x-face idx. */
          vel_mode = u_sl[si];  /* u at u-face: no interp needed */
          vel_a = 0.5 * (v_sl[si] + v_m[si]);  /* v interpolated to u-face */
          vel_b = 0.5 * (w_sl[si] + w_m[si]);  /* w interpolated to u-face */
        } else if (mode == 1) {
          /* Slice along y: (a,b) = (x,z) */
          vel_a = 0.5 * (u_sl[si] + u_m[si]);
          vel_mode = v_sl[si];
          vel_b = 0.5 * (w_sl[si] + w_m[si]);
        } else {
          /* Slice along z: (a,b) = (x,y) */
          vel_a = 0.5 * (u_sl[si] + u_m[si]);
          vel_b = 0.5 * (v_sl[si] + v_m[si]);
          vel_mode = w_sl[si];
        }

        /* Convection: -(u·∇)φ */
        double conv = vel_mode * dphi_mode + vel_a * dphi_a + vel_b * dphi_b;
        slice_out[si] = -conv;
      }
  }

  void add_lid_forcing_u(double* rhs, int ni_, int nj_, int nk_) const {
    /* Ghost cell at z=Lz: u_ghost = 2*U_lid - u[nk-1]
     * Forcing term: nu * 2 * U_lid / dz^2  at k=nk-1 */
    double forcing = nu * 2.0 * U_lid / (dz * dz);
    for (int i = 0; i < ni_; i++)
      for (int j = 0; j < nj_; j++) {
        int idx = i * nj_ * nk_ + j * nk_ + (nk_ - 1);
        rhs[idx] += forcing;
      }
  }

  /*========================================================================
   * DEIM-Projected Convection: Slice-Based Evaluation
   *
   * Instead of reconstructing all velocity fields to full n³ arrays,
   * these methods evaluate convection at a single 2D slice by only
   * extracting the neighboring Tucker slices needed for the FD stencil.
   *
   * For a central-difference stencil, evaluating conv_u at x-slice i
   * requires u at slices {i-1, i, i+1} and v, w at neighboring slices.
   * Each slice extraction is O(n²·r), so total cost per DEIM index is
   * O(n²·r) instead of O(n³) for the full reconstruction.
   *========================================================================*/

  /*------------------------------------------------------------------------
   * Helper: extract a velocity slice from Tucker, with boundary handling.
   *
   * For out-of-range indices, fills with zero (Dirichlet) or applies
   * ghost-cell BC as appropriate for the staggered grid.
   *----------------------------------------------------------------------*/
  static void extract_slice_safe(const TuckerTensor3D& T,
                                  int mode, int idx, double* slice,
                                  int size_other1, int size_other2) {
    int n_mode = T.n[mode];
    if (idx >= 0 && idx < n_mode) {
      T.extract_slice(mode, idx, slice);
    } else {
      /* Out of bounds: Dirichlet BC (zero for velocity) */
      std::fill(slice, slice + size_other1 * size_other2, 0.0);
    }
  }

  /*------------------------------------------------------------------------
   * Convective term at ONE point, in full staggered-array coordinates.
   *
   * This is the single definition of the discrete convective term.  The
   * dense evaluation (eval_convection_full) and the slice evaluation that
   * V-DEIM samples (eval_convection_slice_*) both call it, so the two cannot
   * disagree.  Until 2026-09-24 they were separately hand-written stencils,
   * and the slice version clamped the 2x2 interpolation of the advecting
   * velocity to the first interior value where the stencil reaches a wall,
   * instead of reading the zero wall value.  On the same field its output
   * differed from the dense / FOM convection by 13-118 % (N=32, Re=1000),
   * concentrated in the wall-adjacent cells and inconsistent between the
   * three slice directions.  That discrepancy, not the rank, was the rank-
   * and step-independent error floor of the Re=1000 rank sweeps.
   *
   * Accessor: acc.get<Q>(b0,b1,b2) returns velocity component Q at full
   * staggered coordinates -- u: (nx+1) x ny x nz, v: nx x (ny+1) x nz,
   * w: nx x ny x (nz+1), wall faces holding zero.  The point (a0,a1,a2) of
   * component C has a face index along C and cell indices along the others.
   * Returns +(u.grad)u_C, term for term as FOMSolver::compute_convection:
   *   - the derivative along C is central between the neighbouring faces
   *     (wall faces included), or first-order upwind if use_upwind;
   *   - derivatives along the other directions are central in the interior
   *     and one-sided on the first and last cell;
   *   - the advecting velocity along D != C is the mean of component D over
   *     the 2x2 faces around the point ({a_C-1, a_C} along C, {a_D, a_D+1}
   *     along D), wall faces entering as zero.
   *----------------------------------------------------------------------*/
  template <int C, int D, class Acc>
  inline double conv_term(int a0, int a1, int a2, double self,
                          const Acc& acc) const {
    constexpr int e0 = (D == 0), e1 = (D == 1), e2 = (D == 2);
    const int a_d = (D == 0) ? a0 : (D == 1) ? a1 : a2;
    const int n_d = (D == 0) ? nx : (D == 1) ? ny : nz;
    const double hinv = 1.0 / ((D == 0) ? dx : (D == 1) ? dy : dz);
    double deriv;
    if (D == C)
      deriv = upwind_deriv(acc.template get<C>(a0 - e0, a1 - e1, a2 - e2), self,
                           acc.template get<C>(a0 + e0, a1 + e1, a2 + e2),
                           self, hinv);
    else if (a_d == 0)
      deriv = (acc.template get<C>(a0 + e0, a1 + e1, a2 + e2) - self) * hinv;
    else if (a_d == n_d - 1)
      deriv = (self - acc.template get<C>(a0 - e0, a1 - e1, a2 - e2)) * hinv;
    else
      deriv = (acc.template get<C>(a0 + e0, a1 + e1, a2 + e2)
             - acc.template get<C>(a0 - e0, a1 - e1, a2 - e2)) * (0.5 * hinv);
    if (D == C) return self * deriv;
    constexpr int c0 = (C == 0), c1 = (C == 1), c2 = (C == 2);
    const double adv = 0.25 * (
        acc.template get<D>(a0 - c0,      a1 - c1,      a2 - c2) +
        acc.template get<D>(a0,           a1,           a2) +
        acc.template get<D>(a0 - c0 + e0, a1 - c1 + e1, a2 - c2 + e2) +
        acc.template get<D>(a0 + e0,      a1 + e1,      a2 + e2));
    return adv * deriv;
  }

  template <int C, class Acc>
  inline double conv_point(int a0, int a1, int a2, const Acc& acc) const {
    const double self = acc.template get<C>(a0, a1, a2);
    return conv_term<C, 0>(a0, a1, a2, self, acc)
         + conv_term<C, 1>(a0, a1, a2, self, acc)
         + conv_term<C, 2>(a0, a1, a2, self, acc);
  }

  /* Accessor over the three full staggered arrays (dense evaluation). */
  struct FullVelocityAccessor {
    const double* f[3];
    int s1[3], s2[3];   /* full sizes along modes 1 and 2 of each component */
    template <int Q> double get(int b0, int b1, int b2) const {
      return f[Q][((size_t)b0 * s1[Q] + b1) * s2[Q] + b2];
    }
  };

  /* Accessor over full-array planes normal to mode M (slice evaluation):
   * pl[Q][g - f + 1] is component Q's plane at full index g along M,
   * row-major over the other two modes (full sizes, wall faces zero). */
  template <int M>
  struct SliceVelocityAccessor {
    const double* pl[3][3];
    int f;
    int w2[3];          /* full size of component Q along the faster mode */
    template <int Q> double get(int b0, int b1, int b2) const {
      constexpr int O1 = (M == 0) ? 1 : 0, O2 = (M == 2) ? 1 : 2;
      const int b[3] = {b0, b1, b2};
      return pl[Q][b[M] - f + 1][(size_t)b[O1] * w2[Q] + b[O2]];
    }
  };

  /*------------------------------------------------------------------------
   * -(u.grad)u_C (+ lid forcing for u, + external forcing for w) on the
   * slice of component C's interior grid at index idx along mode M.
   * Slice layout: row-major over the two remaining modes in increasing
   * order, e.g. mode 1 of u gives (nx-1) x nz.
   *
   * Only the planes the stencil reaches are extracted from the Tucker
   * tensors -- three of component C (idx-1..idx+1 along M), two of a
   * component whose staggering is along M or C, one otherwise -- each
   * O(n^2 r), as before; the stencil itself is conv_point.
   *----------------------------------------------------------------------*/
  template <int C, int M>
  void eval_convection_slice_impl(const TuckerTensor3D Y_state[3], int idx,
                                  double* slice_out) const {
    constexpr int O1 = (M == 0) ? 1 : 0, O2 = (M == 2) ? 1 : 2;
    const int n[3] = {nx, ny, nz};
    auto fdim = [&](int q, int d) { return n[d] + (d == q ? 1 : 0); };
    auto idim = [&](int q, int d) { return n[d] - (d == q ? 1 : 0); };
    const int f = idx + (M == C ? 1 : 0);   /* full index of the slice */

    std::vector<double> store[3][3];
    std::vector<double> tmp;
    SliceVelocityAccessor<M> acc;
    acc.f = f;
    for (int q = 0; q < 3; q++) {
      acc.w2[q] = fdim(q, O2);
      for (int s = 0; s < 3; s++) acc.pl[q][s] = nullptr;
      int glo = f, ghi = f;
      if (q == C)      { glo = f - 1; ghi = f + 1; }
      else if (M == C) { glo = f - 1; }
      else if (M == q) { ghi = f + 1; }
      const int r1 = fdim(q, O1), r2 = fdim(q, O2);
      const int i1 = idim(q, O1), i2 = idim(q, O2);
      const int off1 = (O1 == q) ? 1 : 0, off2 = (O2 == q) ? 1 : 0;
      for (int g = glo; g <= ghi; g++) {
        std::vector<double>& P = store[q][g - f + 1];
        P.assign((size_t)r1 * r2, 0.0);
        const int t = g - (M == q ? 1 : 0);   /* Tucker index along M */
        if (t >= 0 && t < idim(q, M)) {
          if (off1 == 0 && off2 == 0) {
            Y_state[q].extract_slice(M, t, P.data());
          } else {
            tmp.resize((size_t)i1 * i2);
            Y_state[q].extract_slice(M, t, tmp.data());
            for (int p = 0; p < i1; p++)
              std::copy(tmp.begin() + (size_t)p * i2,
                        tmp.begin() + (size_t)(p + 1) * i2,
                        P.begin() + (size_t)(p + off1) * r2 + off2);
          }
        }
        acc.pl[q][g - f + 1] = P.data();
      }
    }

    const int p1 = idim(C, O1), p2 = idim(C, O2);
    const int s1 = (O1 == C) ? 1 : 0, s2 = (O2 == C) ? 1 : 0;
    int b[3];
    b[M] = f;
    for (int p = 0; p < p1; p++) {
      b[O1] = p + s1;
      for (int r = 0; r < p2; r++) {
        b[O2] = r + s2;
        slice_out[(size_t)p * p2 + r] = -conv_point<C>(b[0], b[1], b[2], acc);
      }
    }

    /* Lid: ghost u = 2 U_lid - u above the top cell layer (z index nz-1).
     * Only for the projected datum (DLRA_LID_EXACT=0); otherwise it is the
     * exact source of the u-integrator (install_lid_source). */
    if (C == 0 && !lid_source_active()) {
      const double forcing = nu * 2.0 * U_lid / (dz * dz);
      if (M == 2) {
        if (idx == nz - 1)
          for (int i = 0; i < p1 * p2; i++) slice_out[i] += forcing;
      } else {
        for (int p = 0; p < p1; p++) slice_out[(size_t)p * p2 + (nz - 1)] += forcing;
      }
    }
    if (C == 2 && external_w_forcing) external_w_forcing(M, idx, slice_out);
  }

  template <int C>
  void eval_convection_slice(const TuckerTensor3D Y_state[3], int mode,
                             int idx, double* slice_out) const {
    if (mode == 0)      eval_convection_slice_impl<C, 0>(Y_state, idx, slice_out);
    else if (mode == 1) eval_convection_slice_impl<C, 1>(Y_state, idx, slice_out);
    else                eval_convection_slice_impl<C, 2>(Y_state, idx, slice_out);
  }

  /* Interior grids: u (nx-1) x ny x nz, v nx x (ny-1) x nz, w nx x ny x (nz-1).
   * mode 0 fixes the x-index, mode 1 the y-index, mode 2 the z-index. */
  void eval_convection_slice_u(const TuckerTensor3D Y_state[3], int mode,
                               int idx, double* slice_out) const {
    eval_convection_slice<0>(Y_state, mode, idx, slice_out);
  }
  void eval_convection_slice_v(const TuckerTensor3D Y_state[3], int mode,
                               int idx, double* slice_out) const {
    eval_convection_slice<1>(Y_state, mode, idx, slice_out);
  }
  void eval_convection_slice_w(const TuckerTensor3D Y_state[3], int mode,
                               int idx, double* slice_out) const {
    eval_convection_slice<2>(Y_state, mode, idx, slice_out);
  }

  /* -(u.grad)u_C on component C's whole interior grid (dense evaluation). */
  template <int C>
  void conv_dense(const FullVelocityAccessor& acc, double* G_out) const {
    const int n0 = nx - (C == 0), n1 = ny - (C == 1), n2 = nz - (C == 2);
    for (int i = 0; i < n0; i++)
      for (int j = 0; j < n1; j++)
        for (int k = 0; k < n2; k++)
          G_out[((size_t)i * n1 + j) * n2 + k] =
              -conv_point<C>(i + (C == 0), j + (C == 1), k + (C == 2), acc);
  }

  /*------------------------------------------------------------------------
   * Point and fibre sampling of -(u.grad)u_C (DLRA_CONV_SAMPLING=fibers).
   *
   * The interpolatory projection of eq. (34) needs the convection of
   * component C only at the index triples S0 x S1 x S2 and on r_k selected
   * mode-k fibres per mode [CKLV25, Sec. 5.1].  Both are evaluated with the
   * same stencil conv_point as the slices and the dense evaluation; the
   * velocity is extracted from the Tucker factors only where the stencil
   * reaches: a halo of one index around S0 x S1 x S2, and a 3 x 3 bundle of
   * whole fibres around each selected fibre.  Cost per stage and component
   * O(r^4 + n r^2), against O(n^2 r^2) for the DEIM slices.
   *----------------------------------------------------------------------*/
  /* Values of T at the cross product G0 x G1 x G2 of Tucker row indices
   * (-1: a wall face or a point outside the grid, value 0); column-major,
   * g0 fastest.  The shortest index sets are contracted first. */
  static void tucker_cross_values(const TuckerTensor3D& T,
                                  const std::vector<int> G[3],
                                  std::vector<double>& out) {
    DenseMat R[3];
    for (int d = 0; d < 3; d++) {
      R[d].resize((int)G[d].size(), T.r[d]);
      for (int i = 0; i < (int)G[d].size(); i++)
        if (G[d][i] >= 0)
          for (int a = 0; a < T.r[d]; a++) R[d](i, a) = T.U[d](G[d][i], a);
    }
    int order[3] = {0, 1, 2};
    std::sort(order, order + 3,
              [&](int a, int b) { return G[a].size() < G[b].size(); });
    std::vector<double> cur = T.core, tmp;
    int dims[3] = {T.r[0], T.r[1], T.r[2]};
    for (int s = 0; s < 3; s++) {
      ObliqueTuckerProjector::small_mode_product(cur, dims, R[order[s]], order[s], tmp);
      cur.swap(tmp);
    }
    out.swap(cur);
  }

  /* Accessor over per-component dense blocks: blk[Q] holds component Q on
   * a cross product of full staggered indices, pos[Q][d][g] the position of
   * full index g along d in it. */
  struct BlockVelocityAccessor {
    const double* blk[3];
    const int* pos[3][3];
    int L0[3], L1[3];
    template <int Q> double get(int b0, int b1, int b2) const {
      return blk[Q][pos[Q][0][b0] + L0[Q] * (pos[Q][1][b1] + L1[Q] * pos[Q][2][b2])];
    }
  };

  /* -(u.grad)u_C on I0 x I1 x I2 (interior indices of component C);
   * out column-major, I0 fastest. */
  template <int C>
  void conv_cross(const TuckerTensor3D Y_state[3], const std::vector<int>& I0,
                  const std::vector<int>& I1, const std::vector<int>& I2,
                  double* out) const {
    const int n[3] = {nx, ny, nz};
    const std::vector<int>* I[3] = {&I0, &I1, &I2};
    std::vector<int> pos[3][3];
    std::vector<double> blk[3];
    BlockVelocityAccessor acc;
    for (int q = 0; q < 3; q++) {
      std::vector<int> G[3];
      for (int d = 0; d < 3; d++) {
        const int fd = n[d] + (d == q ? 1 : 0);      /* full size of q along d */
        const int id = n[d] - (d == q ? 1 : 0);      /* interior (Tucker) size */
        std::vector<char> need(fd, 0);
        for (int t : *I[d]) {
          const int f = t + (d == C ? 1 : 0);
          for (int g = f - 1; g <= f + 1; g++) if (g >= 0 && g < fd) need[g] = 1;
        }
        pos[q][d].assign(fd, -1);
        for (int g = 0; g < fd; g++)
          if (need[g]) {
            pos[q][d][g] = (int)G[d].size();
            const int tt = g - (d == q ? 1 : 0);
            G[d].push_back(tt >= 0 && tt < id ? tt : -1);
          }
      }
      tucker_cross_values(Y_state[q], G, blk[q]);
      acc.blk[q] = blk[q].data();
      for (int d = 0; d < 3; d++) acc.pos[q][d] = pos[q][d].data();
      acc.L0[q] = (int)G[0].size();
      acc.L1[q] = (int)G[1].size();
    }
    const int m0 = (int)I0.size(), m1 = (int)I1.size();
    const bool lid = (C == 0 && !lid_source_active());
    const double forcing = lid ? nu * 2.0 * U_lid / (dz * dz) : 0.0;
    for (int a2 = 0; a2 < (int)I2.size(); a2++)
      for (int a1 = 0; a1 < m1; a1++)
        for (int a0 = 0; a0 < m0; a0++) {
          double g = -conv_point<C>(I0[a0] + (C == 0), I1[a1] + (C == 1),
                                    I2[a2] + (C == 2), acc);
          if (lid && I2[a2] == nz - 1) g += forcing;
          out[a0 + m0 * (a1 + m1 * a2)] = g;
        }
  }

  /* Accessor over per-component fibre bundles with explicit strides: value of
   * component Q at full index (b0, b1, b2) is blk[Q][sum_d pos[Q][d][b_d] st[Q][d]]. */
  struct StridedVelocityAccessor {
    const double* blk[3];
    const int* pos[3][3];
    size_t st[3][3];
    template <int Q> double get(int b0, int b1, int b2) const {
      return blk[Q][pos[Q][0][b0] * st[Q][0] + pos[Q][1][b1] * st[Q][1] + pos[Q][2][b2] * st[Q][2]];
    }
  };

  /* -(u.grad)u_C on np whole mode-k fibres of component C's interior grid,
   * fibre j at interior index jA[j] along the lower other mode A and jB[j]
   * along the higher one B; out is (interior size along k) x np.
   *
   * The stencil reads, for every fibre and every component q, the 3 x 3
   * bundle of q's mode-k fibres around it.  All bundles of a component are
   * formed by ONE product (since 2026-12-02): the core is contracted with the
   * 3 rows of the A and B factors per fibre (r^4-type work), the results are
   * stacked into M (r_k x 9 np), and the padded mode-k factor (full size x
   * r_k) multiplies M -- 9 N r np multiply-adds per component, the minimum,
   * in one GEMM instead of 3 np small products and factor copies. */
  template <int C>
  void conv_fibers(const TuckerTensor3D Y_state[3], int k, int np,
                   const int* jA, const int* jB, double* out) const {
    const int n[3] = {nx, ny, nz};
    const int A = (k == 0) ? 1 : 0, B = (k == 2) ? 1 : 2;
    const int nk = n[k] - (k == C ? 1 : 0);
    const bool lid = (C == 0 && !lid_source_active());
    const double forcing = lid ? nu * 2.0 * U_lid / (dz * dz) : 0.0;
    if (np <= 0) return;

    std::vector<double> blk[3];
    int fdk[3];
    for (int q = 0; q < 3; q++) {
      const TuckerTensor3D& T = Y_state[q];
      const int fd = n[k] + (k == q ? 1 : 0), idk = n[k] - (k == q ? 1 : 0);
      fdk[q] = fd;
      const int rk = T.r[k];
      DenseMat Up(fd, rk);                            /* padded mode-k factor */
      for (int g = 0; g < fd; g++) {
        const int tt = g - (k == q ? 1 : 0);
        if (tt >= 0 && tt < idk)
          for (int a = 0; a < rk; a++) Up(g, a) = T.U[k](tt, a);
      }
      DenseMat M(rk, 9 * np);                          /* core x_A R_A x_B R_B per fibre */
      std::vector<double> cur, tmp;
      for (int j = 0; j < np; j++) {
        const int fA = jA[j] + (A == C ? 1 : 0), fB = jB[j] + (B == C ? 1 : 0);
        DenseMat R[2] = {DenseMat(3, T.r[A]), DenseMat(3, T.r[B])};
        const int dd[2] = {A, B}, ff[2] = {fA, fB};
        for (int s = 0; s < 2; s++) {
          const int d = dd[s], fd2 = n[d] + (d == q ? 1 : 0), id2 = n[d] - (d == q ? 1 : 0);
          for (int o = -1; o <= 1; o++) {
            const int g = ff[s] + o, tt = g - (d == q ? 1 : 0);
            if (g >= 0 && g < fd2 && tt >= 0 && tt < id2)
              for (int a = 0; a < T.r[d]; a++) R[s](o + 1, a) = T.U[d](tt, a);
          }
        }
        cur = T.core;
        int dims[3] = {T.r[0], T.r[1], T.r[2]};
        ObliqueTuckerProjector::small_mode_product(cur, dims, R[0], A, tmp); cur.swap(tmp);
        ObliqueTuckerProjector::small_mode_product(cur, dims, R[1], B, tmp); cur.swap(tmp);
        /* cur: column-major over modes (0,1,2) with d_k = r_k, d_A = d_B = 3 */
        for (int bb = 0; bb < 3; bb++)
          for (int aa = 0; aa < 3; aa++)
            for (int t = 0; t < rk; t++) {
              int c3[3]; c3[k] = t; c3[A] = aa; c3[B] = bb;
              M(t, 9 * j + aa + 3 * bb) = cur[c3[0] + dims[0] * (c3[1] + dims[1] * c3[2])];
            }
      }
      blk[q].assign((size_t)fd * 9 * np, 0.0);
      const char Nc = 'N';
      const double one = 1.0, zero = 0.0;
      int mm = fd, nn = 9 * np, kk = rk;
      if (kk > 0)
        dgemm_(&Nc, &Nc, &mm, &nn, &kk, &one, Up.ptr(), &mm, M.ptr(), &kk, &zero, blk[q].data(), &mm);
    }

    /* the stencil, fibre by fibre, on the bundles */
    std::vector<int> pos[3][3];
    StridedVelocityAccessor acc;
    for (int q = 0; q < 3; q++)
      for (int d = 0; d < 3; d++) {
        const int fd = n[d] + (d == q ? 1 : 0);
        if (d == k) { pos[q][d].resize(fd); for (int g = 0; g < fd; g++) pos[q][d][g] = g; }
        else pos[q][d].assign(fd, -1);
        acc.pos[q][d] = pos[q][d].data();
        acc.st[q][d] = (d == k) ? 1 : (d == A) ? (size_t)fdk[q] : (size_t)3 * fdk[q];
      }
    for (int j = 0; j < np; j++) {
      const int fA = jA[j] + (A == C ? 1 : 0), fB = jB[j] + (B == C ? 1 : 0);
      for (int q = 0; q < 3; q++) {
        acc.blk[q] = blk[q].data() + (size_t)j * 9 * fdk[q];
        for (int d = 0; d < 3; d++) if (d != k) {
          const int f = (d == A) ? fA : fB, fd = n[d] + (d == q ? 1 : 0);
          for (int o = -1; o <= 1; o++) { const int g = f + o; if (g >= 0 && g < fd) pos[q][d][g] = o + 1; }
        }
      }
      int b[3];
      b[A] = fA; b[B] = fB;
      double* o = out + (size_t)nk * j;
      for (int t = 0; t < nk; t++) {
        b[k] = t + (k == C ? 1 : 0);
        o[t] = -conv_point<C>(b[0], b[1], b[2], acc);
      }
      if (lid) {
        if (k == 2) o[nz - 1] += forcing;
        else if (jB[j] == nz - 1) for (int t = 0; t < nk; t++) o[t] += forcing;
      }
      for (int q = 0; q < 3; q++)            /* reset the per-fibre positions */
        for (int d = 0; d < 3; d++) if (d != k) {
          const int f = (d == A) ? fA : fB, fd = n[d] + (d == q ? 1 : 0);
          for (int g = f - 1; g <= f + 1; g++) if (g >= 0 && g < fd) pos[q][d][g] = -1;
        }
    }
  }

  void eval_convection_cross(int comp, const TuckerTensor3D Y_state[3],
                             const std::vector<int>& I0, const std::vector<int>& I1,
                             const std::vector<int>& I2, double* out) const {
    if (comp == 0)      conv_cross<0>(Y_state, I0, I1, I2, out);
    else if (comp == 1) conv_cross<1>(Y_state, I0, I1, I2, out);
    else                conv_cross<2>(Y_state, I0, I1, I2, out);
  }
  void eval_convection_fibers(int comp, const TuckerTensor3D Y_state[3], int k,
                              int np, const int* jA, const int* jB,
                              double* out) const {
    if (comp == 0)      conv_fibers<0>(Y_state, k, np, jA, jB, out);
    else if (comp == 1) conv_fibers<1>(Y_state, k, np, jA, jB, out);
    else                conv_fibers<2>(Y_state, k, np, jA, jB, out);
  }

  /*------------------------------------------------------------------------
   * Fully Tucker-native DEIM-projected PERK2 time step.
   *
   * No n³ arrays anywhere in the pipeline:
   *   - Convection evaluated at DEIM slices: O(r · n²)
   *   - Projection via Tucker arithmetic:    O(r · n²)
   *   - Diffusion via factor multiply:       O(n · r²)
   *   - Tucker add/truncate:                 O(r³ + n · r²)
   *
   * Total per component per stage: O(r · n²)
   *----------------------------------------------------------------------*/
  void step_perk2_deim_tucker() {
    install_lid_source();
    for (int comp = 0; comp < 3; comp++) {
      auto eval_slice = [&](const TuckerTensor3D& Yc,
                            int mode, int idx, double* sl) {
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;

        if (comp == 0)
          eval_convection_slice_u(Y_temp, mode, idx, sl);
        else if (comp == 1)
          eval_convection_slice_v(Y_temp, mode, idx, sl);
        else
          eval_convection_slice_w(Y_temp, mode, idx, sl);
      };

      Y[comp] = perk[comp].step_perk2_deim_tucker(
          Y[comp], eval_slice, dt);
    }

    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * One PERK2 time step (main entry point)
   *
   * eval_convection: callback providing the convection terms.
   *   Signature: void(comp, Tucker_state[3], flat_rhs_output)
   *   comp: 0=u, 1=v, 2=w
   *   Tucker_state: current Tucker tensors for all 3 components
   *   flat_rhs_output: flat array to fill with -conv + forcing
   *----------------------------------------------------------------------*/
  void step_perk2(
      std::function<void(int, const TuckerTensor3D[3], double*)> eval_rhs) {
    refuse_lid_exact("DLRAMomentum::step_perk2");

    for (int comp = 0; comp < 3; comp++) {
      auto G_eval = [&](const TuckerTensor3D& Yc, double* G_out) {
        /* Temporarily set this component to Yc for RHS evaluation */
        TuckerTensor3D Y_save = Y[comp];
        /* Use a temporary copy of the state */
        TuckerTensor3D Y_temp[3] = {Y[0], Y[1], Y[2]};
        Y_temp[comp] = Yc;
        eval_rhs(comp, Y_temp, G_out);
      };

      Y[comp] = perk[comp].step_perk2(Y[comp], G_eval, dt);
    }

    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Diagnostics
   *----------------------------------------------------------------------*/
  double frobenius_norm(int comp) const {
    return Y[comp].frobenius_norm();
  }

  void print_status() const {
    std::cout << "  DLRA step " << step_count
              << ", t=" << time
              << ", ||u||=" << Y[0].frobenius_norm()
              << ", ||v||=" << Y[1].frobenius_norm()
              << ", ||w||=" << Y[2].frobenius_norm()
              << ", ranks=("
              << Y[0].r[0] << "," << Y[0].r[1] << "," << Y[0].r[2]
              << ")" << std::endl;
  }
};

#endif /* DLRA_NS_H */
