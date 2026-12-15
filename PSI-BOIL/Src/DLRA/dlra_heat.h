#ifndef DLRA_HEAT_H
#define DLRA_HEAT_H

/*============================================================================
 * dlra_heat.h — DLRA-DEIM solver for 3D advection-diffusion (heat equation)
 *
 *   ∂T/∂t + u·∇T = α ∇²T
 *
 * Temperature T is cell-centered on (nx, ny, nz) grid.
 * Velocity (u,v,w) is provided externally on the staggered MAC grid.
 * Diffusion handled exactly via PERK exponential integrators (fast sine
 * transforms, quadrature phi-sum).  Convection sampled at the points and
 * fibres of the interpolatory projection (DLRAHeat::conv_cross_T /
 * conv_fibers_T, since 2026-12-02); DLRA_CONV_SAMPLING=slices restores the
 * DEIM slices.
 *
 * Two solvers:
 *   - FOMHeat:  full-order reference (dense O(n³) arrays)
 *   - DLRAHeat: Tucker low-rank solver with PERK-DEIM
 *============================================================================*/

#include "tucker.h"
#include "perk_integrator.h"
#include "dlra_adaptive.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>
#include <string>

/*============================================================================
 * Dirichlet closure of the cell-centred scalar (2026-10-04, review item M6).
 *
 * T lives at the cell centres x_j = (j + 1/2) h, j = 0..n-1, and the wall at
 * the cell face x = 0 (x = n h).  The default closure reflects the wall value
 * into the ghost cell, T_ghost = 2 T_bc - T_0, so that the wall carries T_bc:
 *   Laplacian   end diagonal -3/h^2 (interior -2/h^2), off-diagonals 1/h^2;
 *   forcing     2 alpha T_bc / h^2 in the boundary cell;
 *   advection   the ghost value 2 T_bc - T_0 in the central difference.
 * The 1D operator is diagonalised by DST-II (eigenvalues -4 sin^2(pi(k+1)/(2n))/h^2).
 *
 * Until 2026-10-04 the ghost value was T_bc itself (end diagonal -2/h^2,
 * forcing alpha T_bc/h^2, advective ghost T_bc).  That imposes the Dirichlet
 * value at the ghost-cell centre, half a cell outside the wall: a nodal grid
 * on n points with the walls a full cell from the first unknown, diagonalised
 * by DST-I.  DLRA_HEAT_NODAL=1 restores it bit for bit, to reproduce the
 * earlier results.
 *============================================================================*/
inline bool heat_reflect_default() {
  const char* e = std::getenv("DLRA_HEAT_NODAL");
  return !(e && std::atoi(e) != 0);
}

/*============================================================================
 * DiffusionOperatorsScalar — 1D Laplacians for cell-centered scalar field
 *
 * Dirichlet BC (T=0 at boundaries, or T=T_bc handled via forcing), with the
 * closure above.  Same structure as DiffusionOperators in dlra_ns.h but for a
 * single cell-centered field on (nx, ny, nz).
 *============================================================================*/
struct DiffusionOperatorsScalar {
  DenseMat D2[3];  /* 1D Laplacians: D2[0]=nx×nx, D2[1]=ny×ny, D2[2]=nz×nz */
  Tridiag T2[3];   /* the same operators by their bands (init_bands, DLRAHeat) */

  /* Bands of the operators of init_uniform, without the n x n matrices. */
  void init_bands(int nx, int ny, int nz, double dx, double dy, double dz,
                  bool reflect = heat_reflect_default()) {
    const int dims[3] = {nx, ny, nz};
    const double h2[3] = {dx*dx, dy*dy, dz*dz};
    for (int d = 0; d < 3; d++) {
      const int n = dims[d];
      Tridiag& T = T2[d];
      T.di.assign(n, -2.0 / h2[d]);
      T.lo.assign(n > 0 ? n - 1 : 0, 1.0 / h2[d]);
      T.up.assign(n > 0 ? n - 1 : 0, 1.0 / h2[d]);
      if (reflect && n > 0) { T.di[0] = -3.0 / h2[d]; T.di[n - 1] = -3.0 / h2[d]; }
    }
  }

  void init_uniform(int nx, int ny, int nz, double dx, double dy, double dz,
                    bool reflect = heat_reflect_default()) {
    int dims[3] = {nx, ny, nz};
    double h2[3] = {dx*dx, dy*dy, dz*dz};

    for (int d = 0; d < 3; d++) {
      int n = dims[d];
      D2[d] = DenseMat(n, n);
      for (int i = 0; i < n; i++) {
        D2[d](i, i) = -2.0 / h2[d];
        if (i > 0)   D2[d](i, i-1) = 1.0 / h2[d];
        if (i < n-1) D2[d](i, i+1) = 1.0 / h2[d];
      }
      /* Dirichlet BC.  reflect: ghost = -T_0 for zero data, so the end
         diagonal is -3/h^2; else (nodal) the ghost is zero and the stencil
         is unchanged.  The boundary forcing (nonzero Dirichlet) is added in
         the convection callback or as the exact source. */
      if (reflect) {
        D2[d](0, 0) = -3.0 / h2[d];
        D2[d](n-1, n-1) = -3.0 / h2[d];
      }
    }
  }
};

/*============================================================================
 * Advective term -(u.grad T) at one cell: the single definition shared by
 * FOMHeat::compute_convection_T (dense) and DLRAHeat::eval_convection_slice_T
 * (the slices DEIM samples).  Until 2026-09-24 the slice version was a
 * separate stencil that clamped the face-to-centre velocity interpolation at
 * the walls to the first interior value instead of reading the zero wall
 * value -- the defect the NS slices had too (DLRAMomentum::conv_point).
 *
 *   vel.get<Q>(b0,b1,b2): component Q on the full staggered arrays
 *     u (nx+1) x ny x nz, v nx x (ny+1) x nz, w nx x ny x (nz+1), walls zero;
 *   T(i,j,k): temperature at an in-range cell;
 *   bc[f]:    wall value on face f (0/1 = x lo/hi, 2/3 = y, 4/5 = z);
 *   reflect:  the ghost beyond face f is 2 bc[f] - T(cell) (default closure),
 *             else bc[f] itself (the nodal closure of DLRA_HEAT_NODAL=1).
 * Arithmetic is that of the original FOM stencil, term for term.
 *============================================================================*/
struct HeatVelocityFull {
  const double* f[3];
  int s1[3], s2[3];     /* full sizes along modes 1 and 2 of each component */
  template <int Q> double get(int b0, int b1, int b2) const {
    return f[Q][((size_t)b0 * s1[Q] + b1) * s2[Q] + b2];
  }
};

/* Full-array velocity planes normal to mode M: pl[Q][g - f] at full index
 * g in {f, f+1} along M (only g = f for components not staggered along M). */
template <int M>
struct HeatVelocityPlanes {
  const double* pl[3][2];
  int f;
  int w2[3];
  template <int Q> double get(int b0, int b1, int b2) const {
    constexpr int O1 = (M == 0) ? 1 : 0, O2 = (M == 2) ? 1 : 2;
    const int b[3] = {b0, b1, b2};
    return pl[Q][b[M] - f][(size_t)b[O1] * w2[Q] + b[O2]];
  }
};

template <class Vel, class TAcc>
inline double heat_conv_point(int i, int j, int k, int nx, int ny, int nz,
                              double dx, double dy, double dz,
                              const double bc[6], bool reflect,
                              const Vel& vel, const TAcc& T) {
  const double u_cc = 0.5 * (vel.template get<0>(i, j, k) + vel.template get<0>(i + 1, j, k));
  const double v_cc = 0.5 * (vel.template get<1>(i, j, k) + vel.template get<1>(i, j + 1, k));
  const double w_cc = 0.5 * (vel.template get<2>(i, j, k) + vel.template get<2>(i, j, k + 1));
  auto ghost = [&](int f) { return reflect ? 2.0 * bc[f] - T(i, j, k) : bc[f]; };
  const double T_xm = (i > 0)      ? T(i - 1, j, k) : ghost(0);
  const double T_xp = (i < nx - 1) ? T(i + 1, j, k) : ghost(1);
  const double T_ym = (j > 0)      ? T(i, j - 1, k) : ghost(2);
  const double T_yp = (j < ny - 1) ? T(i, j + 1, k) : ghost(3);
  const double T_zm = (k > 0)      ? T(i, j, k - 1) : ghost(4);
  const double T_zp = (k < nz - 1) ? T(i, j, k + 1) : ghost(5);
  const double dTdx = (T_xp - T_xm) / (2.0 * dx);
  const double dTdy = (T_yp - T_ym) / (2.0 * dy);
  const double dTdz = (T_zp - T_zm) / (2.0 * dz);
  return -(u_cc * dTdx + v_cc * dTdy + w_cc * dTdz);
}

/*============================================================================
 * FOMHeat — Full-order heat equation solver (reference)
 *
 * PERK2 time integration with precomputed dense exponentials.
 * Stores T as dense nx×ny×nz array.
 *============================================================================*/
class FOMHeat {
 public:
  int nx, ny, nz;
  double dx, dy, dz;
  double alpha;  /* thermal diffusivity */
  double dt;
  int step_count;
  double time;

  /* Temperature field (cell-centered, nx×ny×nz) */
  std::vector<double> T;

  /* Dense matrix exponentials for PERK2 */
  DenseMat exp_full[3], exp_half[3];

  /* Boundary conditions */
  double T_hot, T_cold;  /* Dirichlet values */
  int bc_hot_face;   /* 0=x_lo, 1=x_hi, 2=y_lo, 3=y_hi, 4=z_lo, 5=z_hi */
  int bc_cold_face;
  /* Dirichlet closure (see heat_reflect_default); set before init(). */
  bool reflect = heat_reflect_default();

  FOMHeat() : nx(0), ny(0), nz(0), alpha(0), dt(0),
              step_count(0), time(0),
              T_hot(1.0), T_cold(0.0),
              bc_hot_face(5), bc_cold_face(4) {}

  void init(int nx_, int ny_, int nz_, double dx_, double dy_, double dz_,
            double alpha_, double dt_) {
    nx = nx_; ny = ny_; nz = nz_;
    dx = dx_; dy = dy_; dz = dz_;
    alpha = alpha_; dt = dt_;

    T.assign(nx * ny * nz, 0.0);

    /* Build 1D Laplacians (Dirichlet) */
    DiffusionOperatorsScalar diff;
    diff.init_uniform(nx, ny, nz, dx, dy, dz, reflect);

    /* Precompute dense exponentials */
    for (int d = 0; d < 3; d++) {
      int n = (d == 0) ? nx : (d == 1) ? ny : nz;
      DenseMat dtL(n, n);
      for (int ii = 0; ii < n*n; ii++) dtL.data[ii] = diff.D2[d].data[ii] * alpha * dt;
      exp_full[d] = MatrixExponential::compute(dtL);
      DenseMat dtL_half(n, n);
      for (int ii = 0; ii < n*n; ii++) dtL_half.data[ii] = diff.D2[d].data[ii] * alpha * dt * 0.5;
      exp_half[d] = MatrixExponential::compute(dtL_half);
    }
  }

  /* Compute convection -(u·∇T) on full grid.
     Velocity arrays are staggered: u_full (nx+1)×ny×nz, etc. */
  void compute_convection_T(
      const double* u_full, const double* v_full, const double* w_full,
      const double* T_in, double* conv_out) const {
    HeatVelocityFull vel;
    vel.f[0] = u_full; vel.s1[0] = ny;     vel.s2[0] = nz;
    vel.f[1] = v_full; vel.s1[1] = ny + 1; vel.s2[1] = nz;
    vel.f[2] = w_full; vel.s1[2] = ny;     vel.s2[2] = nz + 1;
    const double bc[6] = {get_bc_value(0), get_bc_value(1), get_bc_value(2),
                          get_bc_value(3), get_bc_value(4), get_bc_value(5)};
    auto T = [&](int i, int j, int k) {
      return T_in[((size_t)i * ny + j) * nz + k];
    };
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++)
          conv_out[((size_t)i * ny + j) * nz + k] =
              heat_conv_point(i, j, k, nx, ny, nz, dx, dy, dz, bc, reflect, vel, T);
  }

  /* Get BC ghost value for a given face */
  double get_bc_value(int face) const {
    if (face == bc_hot_face) return T_hot;
    if (face == bc_cold_face) return T_cold;
    return 0.0;  /* default: zero Dirichlet */
  }

  /* Add Dirichlet BC forcing to convection RHS.
     The Laplacian stencil with Dirichlet BCs creates a forcing term
     2·α·T_bc/h² at boundary cells (α·T_bc/h² for the nodal closure). */
  void add_bc_forcing(double* rhs) const {
    double h2[3] = {dx*dx, dy*dy, dz*dz};
    int ts = ny * nz;

    /* Process each face */
    auto add_face = [&](int face, double T_bc) {
      if (T_bc == 0.0) return;
      double forcing = (reflect ? 2.0 : 1.0) * alpha * T_bc;
      switch (face) {
        case 0: /* x_lo: i=0 */
          for (int j = 0; j < ny; j++)
            for (int k = 0; k < nz; k++)
              rhs[0 * ts + j * nz + k] += forcing / h2[0];
          break;
        case 1: /* x_hi: i=nx-1 */
          for (int j = 0; j < ny; j++)
            for (int k = 0; k < nz; k++)
              rhs[(nx-1) * ts + j * nz + k] += forcing / h2[0];
          break;
        case 2: /* y_lo: j=0 */
          for (int i = 0; i < nx; i++)
            for (int k = 0; k < nz; k++)
              rhs[i * ts + 0 * nz + k] += forcing / h2[1];
          break;
        case 3: /* y_hi: j=ny-1 */
          for (int i = 0; i < nx; i++)
            for (int k = 0; k < nz; k++)
              rhs[i * ts + (ny-1) * nz + k] += forcing / h2[1];
          break;
        case 4: /* z_lo: k=0 */
          for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++)
              rhs[i * ts + j * nz + 0] += forcing / h2[2];
          break;
        case 5: /* z_hi: k=nz-1 */
          for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++)
              rhs[i * ts + j * nz + (nz-1)] += forcing / h2[2];
          break;
      }
    };

    add_face(bc_hot_face, T_hot);
    add_face(bc_cold_face, T_cold);
  }

  /* PERK2 step: advance T by one time step given external velocity.
     u_full: (nx+1)×ny×nz, v_full: nx×(ny+1)×nz, w_full: nx×ny×(nz+1) */
  void step(const double* u_full, const double* v_full, const double* w_full) {
    int total = nx * ny * nz;

    /* Apply Kronecker exp(½·dt·α·L) to T */
    std::vector<double> T_half(total);
    apply_kron_exp(T.data(), exp_half, T_half.data());

    /* G1 = -(u·∇T^n) + BC forcing */
    std::vector<double> G1(total);
    compute_convection_T(u_full, v_full, w_full, T.data(), G1.data());
    add_bc_forcing(G1.data());

    /* phi1_half_G1 = ½·dt · φ₁(½·dt·α·L) · G1
       Approximate φ₁ ≈ I (explicit Euler in exp frame): */
    /* Y_half = exp_half(T) + ½·dt·G1 */
    std::vector<double> Y_half(total);
    for (int i = 0; i < total; i++)
      Y_half[i] = T_half[i] + 0.5 * dt * G1[i];

    /* G2 = -(u·∇Y_half) + BC forcing */
    std::vector<double> G2(total);
    compute_convection_T(u_full, v_full, w_full, Y_half.data(), G2.data());
    add_bc_forcing(G2.data());

    /* Y_new = exp_full(T) + dt·G2 */
    std::vector<double> T_exp(total);
    apply_kron_exp(T.data(), exp_full, T_exp.data());
    for (int i = 0; i < total; i++)
      T[i] = T_exp[i] + dt * G2[i];

    time += dt;
    step_count++;
  }

  /* Apply Kronecker product of 3 dense exponentials to a 3D field:
   *   out = (exp_x (x) exp_y (x) exp_z) . in,
   * one dgemm per mode (the same layout trick as FOMSolverOptimized::
   * apply_mode_multiply in benchmark_dlra.cpp).  Until 2026-09-22 this was
   * a scalar triple loop, which contradicted the manuscript's statement that
   * the FOM diffusion advance is applied "via BLAS-3 GEMM along each mode"
   * and made the heat FOM baseline several times slower than the cavity FOM
   * at the same N; the two pipelines now share the same kernel class. */
  static void apply_mode_multiply(const DenseMat& M, int mode,
                                  int n0, int n1, int n2,
                                  const double* input, double* output) {
    double alpha = 1.0, beta = 0.0;
    if (mode == 0) {
      /* row-major X viewed as col-major (n1*n2) x n0:  Y = X * M^T */
      int m = n1 * n2, n = n0, k = n0;
      char ta = 'N', tb = 'T';
      int lda = m, ldb = M.rows, ldc = m;
      dgemm_(&ta, &tb, &m, &n, &k, &alpha, input, &lda, M.ptr(), &ldb,
             &beta, output, &ldc);
    } else if (mode == 2) {
      /* col-major n2 x (n0*n1):  Y = M * X */
      int m = n2, n = n0 * n1, k = n2;
      char ta = 'N', tb = 'N';
      int lda = M.rows, ldb = n2, ldc = n2;
      dgemm_(&ta, &tb, &m, &n, &k, &alpha, M.ptr(), &lda, input, &ldb,
             &beta, output, &ldc);
    } else {
      /* n0 blocks of col-major n2 x n1:  Y_i = X_i * M^T */
      int m = n2, n = n1, k = n1;
      char ta = 'N', tb = 'T';
      int ldb = M.rows, block = n1 * n2;
      for (int i = 0; i < n0; i++)
        dgemm_(&ta, &tb, &m, &n, &k, &alpha, &input[i * block], &m,
               M.ptr(), &ldb, &beta, &output[i * block], &m);
    }
  }

  void apply_kron_exp(const double* in, const DenseMat exp_mats[3], double* out) const {
    int total = nx * ny * nz;
    std::vector<double> tmp(total);
    apply_mode_multiply(exp_mats[2], 2, nx, ny, nz, in, out);         /* z */
    apply_mode_multiply(exp_mats[1], 1, nx, ny, nz, out, tmp.data()); /* y */
    apply_mode_multiply(exp_mats[0], 0, nx, ny, nz, tmp.data(), out); /* x */
  }

  /* Extract T at center plane x=L/2 → T(y, z) */
  void extract_midplane_x(double* plane_yz) const {
    int i = nx / 2;
    for (int j = 0; j < ny; j++)
      for (int k = 0; k < nz; k++)
        plane_yz[j * nz + k] = T[i * ny * nz + j * nz + k];
  }

  /* Extract T along z at cavity center (i=nx/2, j=ny/2) */
  void extract_centerline_z(double* line) const {
    int i = nx / 2, j = ny / 2;
    for (int k = 0; k < nz; k++)
      line[k] = T[i * ny * nz + j * nz + k];
  }
};

/*============================================================================
 * DLRAHeat — Tucker low-rank heat equation solver
 *
 * Single Tucker tensor Y_T on (nx, ny, nz) cell-centered grid.
 * PERK-DEIM time integration with the existing PERKIntegrator.
 *============================================================================*/
class DLRAHeat {
 public:
  TuckerTensor3D Y_T;       /* Tucker temperature field */
  PERKIntegrator perk_T;    /* PERK integrator for temperature */
  DiffusionOperatorsScalar diff_ops;

  int nx, ny, nz;
  double dx, dy, dz;
  double alpha;
  double dt;
  int ranks[3];
  int step_count;
  double time;

  /* Boundary conditions */
  double T_hot, T_cold;
  int bc_hot_face, bc_cold_face;

  /* Flags */
  bool use_phi_functions;
  int krylov_depth;
  /* Step through the one-pass strict ETD2 of the cavity solver
   * (step_perk2_deim_tucker_strict_combined: quadrature phi-sum, c2 = 1/2);
   * DLRA_HEAT_PHI=krylov selects the earlier Krylov step. */
  bool use_strict_combined = true;

  /* The Dirichlet data enter as an exact source alpha T_bc / h^2 on the
   * boundary cells (one rank-1 Tucker term per heated face), kept out of the
   * DEIM slices and of the projection and integrated with the time weights of
   * the matched FOM (PERKIntegrator::source_at), as the cavity's lid datum.
   * Production default since 2026-10-01; DLRA_LID_EXACT=0 restores the
   * projected data of every earlier result (added on the slices). */
  bool bc_exact = true;
  /* Dirichlet closure (see heat_reflect_default); set before init(). */
  bool reflect = heat_reflect_default();

  DLRAHeat() : nx(0), ny(0), nz(0), alpha(0), dt(0),
               step_count(0), time(0),
               T_hot(1.0), T_cold(0.0),
               bc_hot_face(5), bc_cold_face(4),
               use_phi_functions(true), krylov_depth(5) {}

  void init(int nx_, int ny_, int nz_, double dx_, double dy_, double dz_,
            double alpha_, double dt_, int r1, int r2, int r3) {
    nx = nx_; ny = ny_; nz = nz_;
    dx = dx_; dy = dy_; dz = dz_;
    alpha = alpha_; dt = dt_;
    ranks[0] = r1; ranks[1] = r2; ranks[2] = r3;
    if (const char* e = std::getenv("DLRA_HEAT_PHI"))
      use_strict_combined = std::string(e) != "krylov";
    if (const char* e = std::getenv("DLRA_LID_EXACT")) bc_exact = (std::atoi(e) != 0);

    /* Diffusion operators of the cell-centred field, by their bands: the
     * integrator diagonalises them by fast sine transforms (fast_r2r.h) and
     * forms no n x n matrix */
    diff_ops.init_bands(nx, ny, nz, dx, dy, dz, reflect);

    /* Initialize PERK integrator */
    int n_dims[3] = {nx, ny, nz};
    int r_dims[3] = {std::min(r1, nx), std::min(r2, ny), std::min(r3, nz)};
    perk_T.init_tridiag(diff_ops.T2, n_dims, r_dims, dt, alpha);

    /* Small random start in Tucker form (no n^3 array; see
     * TuckerTensor3D::random_start) */
    Y_T = TuckerTensor3D::random_start(nx, ny, nz, r_dims[0], r_dims[1], r_dims[2], 1e-8);
  }

  /* Get BC ghost value */
  double get_bc_value(int face) const {
    if (face == bc_hot_face) return T_hot;
    if (face == bc_cold_face) return T_cold;
    return 0.0;
  }

  /* True when the Dirichlet data are an exact source (and some are non-zero). */
  bool bc_source_active() const {
    if (!bc_exact) return false;
    for (int face = 0; face < 6; face++) if (get_bc_value(face) != 0.0) return true;
    return false;
  }

  /* The Dirichlet forcing 2 alpha T_bc / h_d^2 (alpha T_bc / h_d^2 for the
   * nodal closure) on the boundary cells of every face with non-zero data,
   * as FOMHeat::add_bc_forcing adds it: one rank-1
   * term per face (constant along the face, a unit vector across it). */
  void bc_source(TuckerTensor3D& B) const {
    const int n[3] = {nx, ny, nz};
    const double h2[3] = {dx*dx, dy*dy, dz*dz};
    bool first = true;
    for (int face = 0; face < 6; face++) {
      const double T_bc = get_bc_value(face);
      if (T_bc == 0.0) continue;
      const int d = face / 2, cb = (face % 2) ? n[d] - 1 : 0;
      TuckerTensor3D F;
      F.init(nx, ny, nz, 1, 1, 1);
      double scale = (reflect ? 2.0 : 1.0) * alpha * T_bc / h2[d];
      for (int k = 0; k < 3; k++) {
        if (k == d) {
          for (int i = 0; i < n[k]; i++) F.U[k](i, 0) = (i == cb) ? 1.0 : 0.0;
        } else {
          for (int i = 0; i < n[k]; i++) F.U[k](i, 0) = 1.0 / std::sqrt((double)n[k]);
          scale *= std::sqrt((double)n[k]);
        }
      }
      F.core[0] = scale;
      B = first ? F : B.add(F);
      first = false;
    }
  }

  /* Install (or clear) the exact source; called at the start of every step. */
  void install_bc_source() {
    if (bc_source_active())
      perk_T.source_at = [this](int, TuckerTensor3D& B) { bc_source(B); };
    else
      perk_T.source_at = nullptr;
  }

  /*------------------------------------------------------------------------
   * Evaluate convection -(u·∇T) at a DEIM slice of mode `mode` at index `idx`.
   *
   * Y_vel[3]: Tucker velocity state (staggered: u=(nx-1,ny,nz), etc.)
   * Y_T_state: Tucker temperature (cell-centered: nx×ny×nz)
   *----------------------------------------------------------------------*/
  void eval_convection_slice_T(const TuckerTensor3D Y_vel[3],
                                const TuckerTensor3D& Y_T_state,
                                int mode, int idx,
                                double* slice_out) const {
    if (mode == 0)      eval_convection_slice_T_impl<0>(Y_vel, Y_T_state, idx, slice_out);
    else if (mode == 1) eval_convection_slice_T_impl<1>(Y_vel, Y_T_state, idx, slice_out);
    else                eval_convection_slice_T_impl<2>(Y_vel, Y_T_state, idx, slice_out);
  }

  /* Slice of the cell-centred grid at index idx along mode M, row-major over
   * the remaining two modes in increasing order.  Extracts only what the
   * stencil (heat_conv_point) reaches: the two faces idx, idx+1 of the
   * velocity component staggered along M, the cell idx of the other two,
   * and the temperature at idx-1..idx+1 (beyond the domain: the BC ghosts). */
  template <int M>
  void eval_convection_slice_T_impl(const TuckerTensor3D Y_vel[3],
                                    const TuckerTensor3D& Y_T_state,
                                    int idx, double* slice_out) const {
    constexpr int O1 = (M == 0) ? 1 : 0, O2 = (M == 2) ? 1 : 2;
    const int n[3] = {nx, ny, nz};
    auto fdim = [&](int q, int d) { return n[d] + (d == q ? 1 : 0); };
    auto idim = [&](int q, int d) { return n[d] - (d == q ? 1 : 0); };

    std::vector<double> vstore[3][2], tmp;
    HeatVelocityPlanes<M> vel;
    vel.f = idx;
    for (int q = 0; q < 3; q++) {
      vel.w2[q] = fdim(q, O2);
      vel.pl[q][0] = vel.pl[q][1] = nullptr;
      const int r1 = fdim(q, O1), r2 = fdim(q, O2);
      const int i1 = idim(q, O1), i2 = idim(q, O2);
      const int off1 = (O1 == q) ? 1 : 0, off2 = (O2 == q) ? 1 : 0;
      for (int g = idx; g <= idx + (q == M ? 1 : 0); g++) {
        std::vector<double>& P = vstore[q][g - idx];
        P.assign((size_t)r1 * r2, 0.0);
        const int t = g - (q == M ? 1 : 0);   /* Tucker index along M */
        if (t >= 0 && t < idim(q, M)) {
          if (off1 == 0 && off2 == 0) {
            Y_vel[q].extract_slice(M, t, P.data());
          } else {
            tmp.resize((size_t)i1 * i2);
            Y_vel[q].extract_slice(M, t, tmp.data());
            for (int p = 0; p < i1; p++)
              std::copy(tmp.begin() + (size_t)p * i2,
                        tmp.begin() + (size_t)(p + 1) * i2,
                        P.begin() + (size_t)(p + off1) * r2 + off2);
          }
        }
        vel.pl[q][g - idx] = P.data();
      }
    }

    std::vector<double> tstore[3];
    const double* tp[3] = {nullptr, nullptr, nullptr};
    for (int s = -1; s <= 1; s++) {
      const int g = idx + s;
      if (g < 0 || g >= n[M]) continue;
      tstore[s + 1].resize((size_t)n[O1] * n[O2]);
      Y_T_state.extract_slice(M, g, tstore[s + 1].data());
      tp[s + 1] = tstore[s + 1].data();
    }
    auto T = [&](int i, int j, int k) {
      const int b[3] = {i, j, k};
      return tp[b[M] - idx + 1][(size_t)b[O1] * n[O2] + b[O2]];
    };

    const double bc[6] = {get_bc_value(0), get_bc_value(1), get_bc_value(2),
                          get_bc_value(3), get_bc_value(4), get_bc_value(5)};
    int b[3];
    b[M] = idx;
    for (int p = 0; p < n[O1]; p++) {
      b[O1] = p;
      for (int r = 0; r < n[O2]; r++) {
        b[O2] = r;
        slice_out[(size_t)p * n[O2] + r] =
            heat_conv_point(b[0], b[1], b[2], nx, ny, nz, dx, dy, dz, bc, reflect, vel, T);
      }
    }

    /* Dirichlet forcing 2*alpha*T_bc/h^2 (nodal: alpha*T_bc/h^2) on the boundary cells, as
     * FOMHeat::add_bc_forcing adds it to the dense right-hand side; only for
     * the projected data (DLRA_LID_EXACT=0), else it is the exact source. */
    const double h2[3] = {dx*dx, dy*dy, dz*dz};
    for (int face = 0; face < 6 && !bc_source_active(); face++) {
      if (bc[face] == 0.0) continue;
      const int d = face / 2, cb = (face % 2) ? n[d] - 1 : 0;
      const double fv = (reflect ? 2.0 : 1.0) * alpha * bc[face] / h2[d];
      if (d == M) {
        if (idx == cb)
          for (int q = 0; q < n[O1] * n[O2]; q++) slice_out[q] += fv;
      } else if (d == O1) {
        for (int r = 0; r < n[O2]; r++) slice_out[(size_t)cb * n[O2] + r] += fv;
      } else {
        for (int p = 0; p < n[O1]; p++) slice_out[(size_t)p * n[O2] + cb] += fv;
      }
    }
  }

  /*------------------------------------------------------------------------
   * Point and fibre sampling of -(u.grad T) (default since 2026-12-02).
   *
   * The interpolatory projection needs the convection only at the cells
   * S0 x S1 x S2 and on r_k selected mode-k fibres per mode.  Both are
   * evaluated with heat_conv_point, the stencil of the dense FOM and of the
   * slices; the velocity and the temperature are extracted from the Tucker
   * factors only where the stencil reaches -- a halo of one cell around
   * S0 x S1 x S2, and a 3 x 3 bundle of whole fibres around each selected
   * fibre -- at cost O(r^4 + n r^2) per stage instead of O(n^2 r^2).  The
   * Dirichlet forcing is added on boundary cells when it is not an exact
   * source, as on the slices.
   *----------------------------------------------------------------------*/
  /* Accessor over cross-product blocks: blk[Q] holds component Q (Q = 3: the
   * temperature) on a cross product of full indices; pos[Q][d][g] is the
   * position of full index g along d in it. */
  struct HeatBlockAccessor {
    const double* blk[4];
    const int* pos[4][3];
    int L0[4], L1[4];
    double at(int Q, int b0, int b1, int b2) const {
      return blk[Q][pos[Q][0][b0] + L0[Q] * (pos[Q][1][b1] + L1[Q] * pos[Q][2][b2])];
    }
    template <int Q> double get(int b0, int b1, int b2) const { return at(Q, b0, b1, b2); }
    double operator()(int i, int j, int k) const { return at(3, i, j, k); }
  };
  /* Accessor over fibre bundles with explicit strides. */
  struct HeatStridedAccessor {
    const double* blk[4];
    const int* pos[4][3];
    size_t st[4][3];
    double at(int Q, int b0, int b1, int b2) const {
      return blk[Q][pos[Q][0][b0] * st[Q][0] + pos[Q][1][b1] * st[Q][1] + pos[Q][2][b2] * st[Q][2]];
    }
    template <int Q> double get(int b0, int b1, int b2) const { return at(Q, b0, b1, b2); }
    double operator()(int i, int j, int k) const { return at(3, i, j, k); }
  };

  /* full size and Tucker offset of tensor Q along d: the velocity component
   * q is stored on the interior faces along q (full index g <-> Tucker index
   * g - 1, the two wall faces zero), the temperature on the cells. */
  int heat_full(int Q, int d) const {
    const int n[3] = {nx, ny, nz};
    return n[d] + ((Q < 3 && d == Q) ? 1 : 0);
  }
  int heat_off(int Q, int d) const { return (Q < 3 && d == Q) ? 1 : 0; }

  /* Dirichlet forcing of the projected data (DLRA_LID_EXACT=0) at cell b. */
  double heat_bc_forcing(const int b[3]) const {
    if (bc_source_active()) return 0.0;
    const int n[3] = {nx, ny, nz};
    const double h2[3] = {dx*dx, dy*dy, dz*dz};
    double s = 0.0;
    for (int face = 0; face < 6; face++) {
      const double v = get_bc_value(face);
      if (v == 0.0) continue;
      const int d = face / 2, cb = (face % 2) ? n[d] - 1 : 0;
      if (b[d] == cb) s += (reflect ? 2.0 : 1.0) * alpha * v / h2[d];
    }
    return s;
  }

  /* -(u.grad T) (+ projected Dirichlet forcing) on I0 x I1 x I2; out
   * column-major, I0 fastest. */
  void conv_cross_T(const TuckerTensor3D Y_vel[3], const TuckerTensor3D& Y_T_state,
                    const std::vector<int>& I0, const std::vector<int>& I1,
                    const std::vector<int>& I2, double* out) const {
    const std::vector<int>* I[3] = {&I0, &I1, &I2};
    std::vector<int> pos[4][3];
    std::vector<double> blk[4];
    HeatBlockAccessor acc;
    for (int Q = 0; Q < 4; Q++) {
      const TuckerTensor3D& Y = (Q < 3) ? Y_vel[Q] : Y_T_state;
      std::vector<int> G[3];
      for (int d = 0; d < 3; d++) {
        const int fd = heat_full(Q, d), off = heat_off(Q, d), id = Y.n[d];
        std::vector<char> need(fd, 0);
        for (int t : *I[d]) {
          /* velocity Q: faces t, t+1 along Q, cell t otherwise; T: t-1..t+1 */
          const int lo = (Q == 3) ? t - 1 : t;
          const int hi = (Q == 3) ? t + 1 : t + (d == Q ? 1 : 0);
          for (int g = lo; g <= hi; g++) if (g >= 0 && g < fd) need[g] = 1;
        }
        pos[Q][d].assign(fd, -1);
        for (int g = 0; g < fd; g++)
          if (need[g]) {
            pos[Q][d][g] = (int)G[d].size();
            const int tt = g - off;
            G[d].push_back(tt >= 0 && tt < id ? tt : -1);
          }
      }
      DLRAMomentum::tucker_cross_values(Y, G, blk[Q]);
      acc.blk[Q] = blk[Q].data();
      for (int d = 0; d < 3; d++) acc.pos[Q][d] = pos[Q][d].data();
      acc.L0[Q] = (int)G[0].size();
      acc.L1[Q] = (int)G[1].size();
    }
    const double bc[6] = {get_bc_value(0), get_bc_value(1), get_bc_value(2),
                          get_bc_value(3), get_bc_value(4), get_bc_value(5)};
    const int m0 = (int)I0.size(), m1 = (int)I1.size();
    for (int a2 = 0; a2 < (int)I2.size(); a2++)
      for (int a1 = 0; a1 < m1; a1++)
        for (int a0 = 0; a0 < m0; a0++) {
          const int b[3] = {I0[a0], I1[a1], I2[a2]};
          out[a0 + m0 * (a1 + m1 * a2)] =
              heat_conv_point(b[0], b[1], b[2], nx, ny, nz, dx, dy, dz, bc, reflect, acc, acc) +
              heat_bc_forcing(b);
        }
  }

  /* -(u.grad T) (+ projected Dirichlet forcing) on np whole mode-k fibres,
   * fibre j at cell jA[j] along the lower other mode A and jB[j] along the
   * higher one B; out is n_k x np.  For every fibre and every tensor (the
   * three velocity components and T) the 3 x 3 bundle of mode-k fibres at
   * full indices jA + {-1,0,1} x jB + {-1,0,1} is formed by one product per
   * tensor, as DLRAMomentum::conv_fibers does. */
  void conv_fibers_T(const TuckerTensor3D Y_vel[3], const TuckerTensor3D& Y_T_state,
                     int k, int np, const int* jA, const int* jB, double* out) const {
    if (np <= 0) return;
    const int n[3] = {nx, ny, nz};
    const int A = (k == 0) ? 1 : 0, B = (k == 2) ? 1 : 2;
    const int nk = n[k];
    std::vector<double> blk[4];
    int fdk[4];
    for (int Q = 0; Q < 4; Q++) {
      const TuckerTensor3D& Y = (Q < 3) ? Y_vel[Q] : Y_T_state;
      const int fd = heat_full(Q, k), off = heat_off(Q, k);
      fdk[Q] = fd;
      const int rk = Y.r[k];
      DenseMat Up(fd, rk);                            /* padded mode-k factor */
      for (int g = 0; g < fd; g++) {
        const int tt = g - off;
        if (tt >= 0 && tt < Y.n[k])
          for (int a = 0; a < rk; a++) Up(g, a) = Y.U[k](tt, a);
      }
      DenseMat M(rk, 9 * np);
      std::vector<double> cur, tmp;
      for (int j = 0; j < np; j++) {
        DenseMat R[2] = {DenseMat(3, Y.r[A]), DenseMat(3, Y.r[B])};
        const int dd[2] = {A, B}, ff[2] = {jA[j], jB[j]};
        for (int s = 0; s < 2; s++) {
          const int d = dd[s], fd2 = heat_full(Q, d), off2 = heat_off(Q, d);
          for (int o = -1; o <= 1; o++) {
            const int g = ff[s] + o, tt = g - off2;
            if (g >= 0 && g < fd2 && tt >= 0 && tt < Y.n[d])
              for (int a = 0; a < Y.r[d]; a++) R[s](o + 1, a) = Y.U[d](tt, a);
          }
        }
        cur = Y.core;
        int dims[3] = {Y.r[0], Y.r[1], Y.r[2]};
        ObliqueTuckerProjector::small_mode_product(cur, dims, R[0], A, tmp); cur.swap(tmp);
        ObliqueTuckerProjector::small_mode_product(cur, dims, R[1], B, tmp); cur.swap(tmp);
        for (int bb = 0; bb < 3; bb++)
          for (int aa = 0; aa < 3; aa++)
            for (int t = 0; t < rk; t++) {
              int c3[3]; c3[k] = t; c3[A] = aa; c3[B] = bb;
              M(t, 9 * j + aa + 3 * bb) = cur[c3[0] + dims[0] * (c3[1] + dims[1] * c3[2])];
            }
      }
      blk[Q].assign((size_t)fd * 9 * np, 0.0);
      const char Nc = 'N';
      const double one = 1.0, zero = 0.0;
      int mm = fd, nn = 9 * np, kk = rk;
      if (kk > 0)
        dgemm_(&Nc, &Nc, &mm, &nn, &kk, &one, Up.ptr(), &mm, M.ptr(), &kk, &zero, blk[Q].data(), &mm);
    }
    std::vector<int> pos[4][3];
    HeatStridedAccessor acc;
    for (int Q = 0; Q < 4; Q++)
      for (int d = 0; d < 3; d++) {
        const int fd = heat_full(Q, d);
        if (d == k) { pos[Q][d].resize(fd); for (int g = 0; g < fd; g++) pos[Q][d][g] = g; }
        else pos[Q][d].assign(fd, -1);
        acc.pos[Q][d] = pos[Q][d].data();
        acc.st[Q][d] = (d == k) ? 1 : (d == A) ? (size_t)fdk[Q] : (size_t)3 * fdk[Q];
      }
    const double bc[6] = {get_bc_value(0), get_bc_value(1), get_bc_value(2),
                          get_bc_value(3), get_bc_value(4), get_bc_value(5)};
    for (int j = 0; j < np; j++) {
      for (int Q = 0; Q < 4; Q++) {
        acc.blk[Q] = blk[Q].data() + (size_t)j * 9 * fdk[Q];
        for (int d = 0; d < 3; d++) if (d != k) {
          const int f = (d == A) ? jA[j] : jB[j], fd = heat_full(Q, d);
          for (int o = -1; o <= 1; o++) { const int g = f + o; if (g >= 0 && g < fd) pos[Q][d][g] = o + 1; }
        }
      }
      int b[3];
      b[A] = jA[j]; b[B] = jB[j];
      double* o = out + (size_t)nk * j;
      for (int t = 0; t < nk; t++) {
        b[k] = t;
        o[t] = heat_conv_point(b[0], b[1], b[2], nx, ny, nz, dx, dy, dz, bc, reflect, acc, acc) +
               heat_bc_forcing(b);
      }
      for (int Q = 0; Q < 4; Q++)            /* reset the per-fibre positions */
        for (int d = 0; d < 3; d++) if (d != k) {
          const int f = (d == A) ? jA[j] : jB[j], fd = heat_full(Q, d);
          for (int g = f - 1; g <= f + 1; g++) if (g >= 0 && g < fd) pos[Q][d][g] = -1;
        }
    }
  }

  /* Install the point and fibre callbacks of the projection for the velocity
   * Y_vel (cleared after the step by clear_fibers). */
  void install_fibers(const TuckerTensor3D* Y_vel) {
    perk_T.eval_G_cross = [this, Y_vel](const TuckerTensor3D& Tc, const std::vector<int>& I0,
                                        const std::vector<int>& I1, const std::vector<int>& I2,
                                        double* out) {
      conv_cross_T(Y_vel, Tc, I0, I1, I2, out);
    };
    perk_T.eval_G_fibers = [this, Y_vel](const TuckerTensor3D& Tc, int k, int np,
                                         const int* jA, const int* jB, double* out) {
      conv_fibers_T(Y_vel, Tc, k, np, jA, jB, out);
    };
  }
  void clear_fibers() {
    perk_T.eval_G_cross = nullptr;
    perk_T.eval_G_fibers = nullptr;
  }

  /*------------------------------------------------------------------------
   * Fixed-rank PERK2-DEIM step for temperature.
   * Y_vel[3] is the external Tucker velocity field (staggered MAC).
   *----------------------------------------------------------------------*/
  void step_heat(const TuckerTensor3D Y_vel[3]) {
    install_bc_source();
    auto eval_slice = [&](const TuckerTensor3D& T_state,
                          int mode, int idx, double* sl) {
      eval_convection_slice_T(Y_vel, T_state, mode, idx, sl);
    };

    if (use_strict_combined) install_fibers(Y_vel);
    Y_T = use_strict_combined
        ? perk_T.step_perk2_deim_tucker_strict_combined(Y_T, eval_slice, dt, nullptr,
                                                        krylov_depth)
        : perk_T.step_perk2_deim_tucker_krylov(Y_T, eval_slice, dt, nullptr, krylov_depth);
    clear_fibers();

    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Rank-adaptive step for temperature (default since 2026-12-02): the
   * fixed-rank step (strict ETD2, quadrature phi-sum, points and fibres,
   * exact Dirichlet source) with every rounding to the working rank replaced
   * by the energy rounding T_tau (PERKIntegrator::adapt_tol), ranks in
   * [r_min, r_max].  DLRA_ADAPT_STEPPER=lawson selects the earlier step
   * (step_perk2_adaptive_Tr_energy: Krylov phi, slices).
   *----------------------------------------------------------------------*/
  void step_heat_adaptive(const TuckerTensor3D Y_vel[3], double tol,
                          int r_min = 2, int r_max = 32, int krylov_m = 5) {
    install_bc_source();
    auto eval_slice = [&](const TuckerTensor3D& T_state,
                          int mode, int idx, double* sl) {
      eval_convection_slice_T(Y_vel, T_state, mode, idx, sl);
    };

    if (DLRAMomentum::adaptive_lawson()) {
      Y_T = step_perk2_adaptive_Tr_energy(
          perk_T, Y_T, eval_slice, dt, tol, r_min, r_max, krylov_m);
    } else {
      perk_T.adapt_tol = tol;
      perk_T.adapt_rmin = r_min;
      perk_T.adapt_rmax = r_max;
      install_fibers(Y_vel);
      Y_T = perk_T.step_perk2_deim_tucker_strict_combined(Y_T, eval_slice, dt, nullptr,
                                                          krylov_m);
      clear_fibers();
      perk_T.adapt_tol = 0.0;
    }

    time += dt;
    step_count++;
  }
};

#endif /* DLRA_HEAT_H */
