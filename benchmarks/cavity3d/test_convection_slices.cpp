/*============================================================================
 * test_convection_slices.cpp — the V-DEIM convection slices ARE the stencil
 *============================================================================
 *
 * Regression guard for DLRAMomentum::eval_convection_slice_{u,v,w} and
 * eval_convection_full (dlra_ns.h).  Until 2026-09-24 the slices were a
 * separately hand-written stencil that clamped the advecting-velocity
 * interpolation at the walls; on a cavity field they differed from the dense
 * convection by 13-118 %, and that, not the rank, was the Re=1000 error floor.
 *
 * Oracle: the FOM's stencil (FOMSolver::compute_convection, benchmark_dlra.cpp),
 * transcribed below for general nx, ny, nz — the discretisation the paper's
 * full-order reference solves.  For random full-rank velocity fields on
 * non-cubic grids with unequal spacings (so that any swap of dimensions or
 * spacings shows), every slice of every component along every mode, and the
 * dense evaluation, must match -conv (+ lid forcing on u) to round-off.
 *
 * Same guard for the passive-scalar slices of the heat case
 * (DLRAHeat::eval_convection_slice_T vs FOMHeat::compute_convection_T +
 * add_bc_forcing, dlra_heat.h), which had the same clamping defect (19-26 %
 * on random fields), with two nonzero Dirichlet faces on different axes.
 *============================================================================*/
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include "dlra_ns.h"
#include "dlra_heat.h"

static std::mt19937 gen(20260924);

/* FOMSolver::compute_convection, verbatim up to the array arguments. */
static void fom_convection(int comp, int nx, int ny, int nz,
                           double dx, double dy, double dz,
                           const std::vector<double>& u_full,
                           const std::vector<double>& v_full,
                           const std::vector<double>& w_full, double* conv) {
  int nu_y = ny, nu_z = nz, nv_y = ny + 1, nv_z = nz, nw_y = ny, nw_z = nz + 1;
  int us = nu_y * nu_z, vs = nv_y * nv_z, ws = nw_y * nw_z;
  if (comp == 0) {
    for (int i = 1; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          double u_here = u_full[i*us + j*nu_z + k];
          double dudx = (u_full[(i+1)*us + j*nu_z + k] - u_full[(i-1)*us + j*nu_z + k]) / (2.0 * dx);
          double dudy;
          if (j == 0) dudy = (u_full[i*us + 1*nu_z + k] - u_full[i*us + 0*nu_z + k]) / dy;
          else if (j == ny-1) dudy = (u_full[i*us + (ny-1)*nu_z + k] - u_full[i*us + (ny-2)*nu_z + k]) / dy;
          else dudy = (u_full[i*us + (j+1)*nu_z + k] - u_full[i*us + (j-1)*nu_z + k]) / (2.0 * dy);
          double dudz;
          if (k == 0) dudz = (u_full[i*us + j*nu_z + 1] - u_full[i*us + j*nu_z + 0]) / dz;
          else if (k == nz-1) dudz = (u_full[i*us + j*nu_z + (nz-1)] - u_full[i*us + j*nu_z + (nz-2)]) / dz;
          else dudz = (u_full[i*us + j*nu_z + (k+1)] - u_full[i*us + j*nu_z + (k-1)]) / (2.0 * dz);
          double v_at_u = 0.25 * (v_full[(i-1)*vs + j*nv_z + k] + v_full[i*vs + j*nv_z + k] +
                                  v_full[(i-1)*vs + (j+1)*nv_z + k] + v_full[i*vs + (j+1)*nv_z + k]);
          double w_at_u = 0.25 * (w_full[(i-1)*ws + j*nw_z + k] + w_full[i*ws + j*nw_z + k] +
                                  w_full[(i-1)*ws + j*nw_z + (k+1)] + w_full[i*ws + j*nw_z + (k+1)]);
          conv[(i-1)*ny*nz + j*nz + k] = u_here * dudx + v_at_u * dudy + w_at_u * dudz;
        }
  } else if (comp == 1) {
    for (int i = 0; i < nx; i++)
      for (int j = 1; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          double v_here = v_full[i*vs + j*nv_z + k];
          double dvdy = (v_full[i*vs + (j+1)*nv_z + k] - v_full[i*vs + (j-1)*nv_z + k]) / (2.0 * dy);
          double dvdx;
          if (i == 0) dvdx = (v_full[1*vs + j*nv_z + k] - v_full[0*vs + j*nv_z + k]) / dx;
          else if (i == nx-1) dvdx = (v_full[(nx-1)*vs + j*nv_z + k] - v_full[(nx-2)*vs + j*nv_z + k]) / dx;
          else dvdx = (v_full[(i+1)*vs + j*nv_z + k] - v_full[(i-1)*vs + j*nv_z + k]) / (2.0 * dx);
          double dvdz;
          if (k == 0) dvdz = (v_full[i*vs + j*nv_z + 1] - v_full[i*vs + j*nv_z + 0]) / dz;
          else if (k == nz-1) dvdz = (v_full[i*vs + j*nv_z + (nz-1)] - v_full[i*vs + j*nv_z + (nz-2)]) / dz;
          else dvdz = (v_full[i*vs + j*nv_z + (k+1)] - v_full[i*vs + j*nv_z + (k-1)]) / (2.0 * dz);
          double u_at_v = 0.25 * (u_full[i*us + (j-1)*nu_z + k] + u_full[i*us + j*nu_z + k] +
                                  u_full[(i+1)*us + (j-1)*nu_z + k] + u_full[(i+1)*us + j*nu_z + k]);
          double w_at_v = 0.25 * (w_full[i*ws + (j-1)*nw_z + k] + w_full[i*ws + j*nw_z + k] +
                                  w_full[i*ws + (j-1)*nw_z + (k+1)] + w_full[i*ws + j*nw_z + (k+1)]);
          conv[i*(ny-1)*nz + (j-1)*nz + k] = u_at_v * dvdx + v_here * dvdy + w_at_v * dvdz;
        }
  } else {
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 1; k < nz; k++) {
          double w_here = w_full[i*ws + j*nw_z + k];
          double dwdz = (w_full[i*ws + j*nw_z + (k+1)] - w_full[i*ws + j*nw_z + (k-1)]) / (2.0 * dz);
          double dwdx;
          if (i == 0) dwdx = (w_full[1*ws + j*nw_z + k] - w_full[0*ws + j*nw_z + k]) / dx;
          else if (i == nx-1) dwdx = (w_full[(nx-1)*ws + j*nw_z + k] - w_full[(nx-2)*ws + j*nw_z + k]) / dx;
          else dwdx = (w_full[(i+1)*ws + j*nw_z + k] - w_full[(i-1)*ws + j*nw_z + k]) / (2.0 * dx);
          double dwdy;
          if (j == 0) dwdy = (w_full[i*ws + 1*nw_z + k] - w_full[i*ws + 0*nw_z + k]) / dy;
          else if (j == ny-1) dwdy = (w_full[i*ws + (ny-1)*nw_z + k] - w_full[i*ws + (ny-2)*nw_z + k]) / dy;
          else dwdy = (w_full[i*ws + (j+1)*nw_z + k] - w_full[i*ws + (j-1)*nw_z + k]) / (2.0 * dy);
          double u_at_w = 0.25 * (u_full[i*us + j*nu_z + (k-1)] + u_full[i*us + j*nu_z + k] +
                                  u_full[(i+1)*us + j*nu_z + (k-1)] + u_full[(i+1)*us + j*nu_z + k]);
          double v_at_w = 0.25 * (v_full[i*vs + j*nv_z + (k-1)] + v_full[i*vs + j*nv_z + k] +
                                  v_full[i*vs + (j+1)*nv_z + (k-1)] + v_full[i*vs + (j+1)*nv_z + k]);
          conv[i*ny*(nz-1) + j*(nz-1) + (k-1)] = u_at_w * dwdx + v_at_w * dwdy + w_here * dwdz;
        }
  }
}

static int run_case(int nx, int ny, int nz, double dx, double dy, double dz) {
  const double nu = 3.7e-3, U_lid = 1.3;
  DLRAMomentum dlra;
  dlra.init(nx, ny, nz, dx, dy, dz, nu, 1e-3, 2, 2, 2, U_lid);

  /* interior dims per component and random full-rank fields */
  const int dims[3][3] = {{nx-1, ny, nz}, {nx, ny-1, nz}, {nx, ny, nz-1}};
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  std::vector<double> interior[3];
  TuckerTensor3D Y[3];
  for (int c = 0; c < 3; c++) {
    const int* n = dims[c];
    interior[c].resize((size_t)n[0] * n[1] * n[2]);
    for (double& x : interior[c]) x = U(gen);
    Y[c] = TuckerTensor3D::hosvd(interior[c].data(), n[0], n[1], n[2], n[0], n[1], n[2]);
    Y[c].to_full(interior[c].data());   /* the tensor the slices will see */
  }
  /* embed into full staggered arrays with zero wall faces */
  std::vector<double> uf((size_t)(nx+1)*ny*nz, 0.0), vf((size_t)nx*(ny+1)*nz, 0.0),
                      wf((size_t)nx*ny*(nz+1), 0.0);
  for (int i = 0; i < nx-1; i++) for (int j = 0; j < ny; j++) for (int k = 0; k < nz; k++)
    uf[((size_t)(i+1)*ny + j)*nz + k] = interior[0][((size_t)i*ny + j)*nz + k];
  for (int i = 0; i < nx; i++) for (int j = 0; j < ny-1; j++) for (int k = 0; k < nz; k++)
    vf[((size_t)i*(ny+1) + j+1)*nz + k] = interior[1][((size_t)i*(ny-1) + j)*nz + k];
  for (int i = 0; i < nx; i++) for (int j = 0; j < ny; j++) for (int k = 0; k < nz-1; k++)
    wf[((size_t)i*ny + j)*(nz+1) + k+1] = interior[2][((size_t)i*ny + j)*(nz-1) + k];

  int fails = 0;
  const char* cname = "uvw";
  for (int c = 0; c < 3; c++) {
    const int* n = dims[c];
    size_t tot = (size_t)n[0] * n[1] * n[2];
    std::vector<double> ref(tot), dense(tot);
    fom_convection(c, nx, ny, nz, dx, dy, dz, uf, vf, wf, ref.data());
    for (double& x : ref) x = -x;
    /* the lid forcing belongs to the slices only for the projected datum
     * (DLRA_LID_EXACT=0); otherwise it is the exact source of the u-step */
    if (c == 0 && !dlra.lid_source_active())
      for (int i = 0; i < n[0]; i++) for (int j = 0; j < n[1]; j++)
        ref[((size_t)i*n[1] + j)*n[2] + n[2]-1] += nu * 2.0 * U_lid / (dz * dz);
    double rn = 0;
    for (double x : ref) rn += x * x;
    rn = std::sqrt(rn);
    auto rel = [&](const std::vector<double>& a) {
      double d = 0;
      for (size_t i = 0; i < tot; i++) d += (a[i] - ref[i]) * (a[i] - ref[i]);
      return std::sqrt(d) / rn;
    };
    dlra.eval_convection_full(c, Y, dense.data());
    double e_dense = rel(dense);
    double e_sl[3];
    for (int m = 0; m < 3; m++) {
      int o1 = (m == 0) ? 1 : 0, o2 = (m == 2) ? 1 : 2;
      std::vector<double> asm_(tot), sl((size_t)n[o1] * n[o2]);
      for (int idx = 0; idx < n[m]; idx++) {
        if (c == 0) dlra.eval_convection_slice_u(Y, m, idx, sl.data());
        else if (c == 1) dlra.eval_convection_slice_v(Y, m, idx, sl.data());
        else dlra.eval_convection_slice_w(Y, m, idx, sl.data());
        for (int p = 0; p < n[o1]; p++)
          for (int q = 0; q < n[o2]; q++) {
            int ijk[3];
            ijk[m] = idx; ijk[o1] = p; ijk[o2] = q;
            asm_[((size_t)ijk[0]*n[1] + ijk[1])*n[2] + ijk[2]] = sl[(size_t)p*n[o2] + q];
          }
      }
      e_sl[m] = rel(asm_);
    }
    /* the exact lid source is the forcing the slices no longer carry */
    double e_src = 0.0;
    if (c == 0 && dlra.lid_source_active()) {
      TuckerTensor3D B;
      dlra.lid_source(B);
      std::vector<double> Bf(tot), lf(tot, 0.0);
      B.to_full(Bf.data());
      for (int i = 0; i < n[0]; i++) for (int j = 0; j < n[1]; j++)
        lf[((size_t)i*n[1] + j)*n[2] + n[2]-1] = nu * 2.0 * U_lid / (dz * dz);
      double d = 0, nn = 0;
      for (size_t i = 0; i < tot; i++) { d += (Bf[i] - lf[i]) * (Bf[i] - lf[i]); nn += lf[i] * lf[i]; }
      e_src = std::sqrt(d / nn);
    }
    bool ok = e_dense < 1e-13 && e_sl[0] < 1e-13 && e_sl[1] < 1e-13 && e_sl[2] < 1e-13 &&
              e_src < 1e-13;
    printf("  (%2d,%2d,%2d) %c: dense %.1e  slices mode0 %.1e mode1 %.1e mode2 %.1e  "
           "source %.1e  %s\n", nx, ny, nz, cname[c], e_dense, e_sl[0], e_sl[1], e_sl[2],
           e_src, ok ? "PASS" : "FAIL");
    fails += !ok;
  }
  return fails;
}

/* FOMHeat::compute_convection_T + add_bc_forcing as they were before the
 * shared kernel (2026-09-24), for general nx, ny, nz, with either Dirichlet
 * closure: reflect (ghost 2 T_bc - T_0, forcing 2 alpha T_bc/h^2, the default
 * since 2026-10-04) or nodal (ghost T_bc, forcing alpha T_bc/h^2). */
static void heat_reference(int nx, int ny, int nz, double dx, double dy,
                           double dz, double alpha, const double bcv[6], bool reflect,
                           const std::vector<double>& u_full,
                           const std::vector<double>& v_full,
                           const std::vector<double>& w_full,
                           const std::vector<double>& T_in, double* out,
                           bool with_forcing) {
  int us = ny * nz, vs = (ny+1) * nz, ws = ny * (nz+1), ts = ny * nz;
  for (int i = 0; i < nx; i++)
    for (int j = 0; j < ny; j++)
      for (int k = 0; k < nz; k++) {
        double u_cc = 0.5 * (u_full[i * us + j * nz + k] + u_full[(i+1) * us + j * nz + k]);
        double v_cc = 0.5 * (v_full[i * vs + j * nz + k] + v_full[i * vs + (j+1) * nz + k]);
        double w_cc = 0.5 * (w_full[i * ws + j * (nz+1) + k] + w_full[i * ws + j * (nz+1) + (k+1)]);
        const double Tc = T_in[i * ts + j * nz + k];
        auto g = [&](int f) { return reflect ? 2.0 * bcv[f] - Tc : bcv[f]; };
        double T_xm = (i > 0) ? T_in[(i-1) * ts + j * nz + k] : g(0);
        double T_xp = (i < nx-1) ? T_in[(i+1) * ts + j * nz + k] : g(1);
        double dTdx = (T_xp - T_xm) / (2.0 * dx);
        double T_ym = (j > 0) ? T_in[i * ts + (j-1) * nz + k] : g(2);
        double T_yp = (j < ny-1) ? T_in[i * ts + (j+1) * nz + k] : g(3);
        double dTdy = (T_yp - T_ym) / (2.0 * dy);
        double T_zm = (k > 0) ? T_in[i * ts + j * nz + (k-1)] : g(4);
        double T_zp = (k < nz-1) ? T_in[i * ts + j * nz + (k+1)] : g(5);
        double dTdz = (T_zp - T_zm) / (2.0 * dz);
        out[i * ts + j * nz + k] = -(u_cc * dTdx + v_cc * dTdy + w_cc * dTdz);
      }
  if (!with_forcing) return;
  const double h2[3] = {dx*dx, dy*dy, dz*dz};
  const int n[3] = {nx, ny, nz};
  for (int face = 0; face < 6; face++) {
    if (bcv[face] == 0.0) continue;
    int d = face / 2, cb = (face % 2) ? n[d] - 1 : 0;
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          int c[3] = {i, j, k};
          if (c[d] == cb) out[i * ts + j * nz + k] += (reflect ? 2.0 : 1.0) * alpha * bcv[face] / h2[d];
        }
  }
}

static int run_heat_case(int nx, int ny, int nz, double dx, double dy, double dz,
                         bool reflect) {
  const double alpha = 2.3e-3;
  FOMHeat fom;
  fom.reflect = reflect;
  fom.init(nx, ny, nz, dx, dy, dz, alpha, 1e-3);
  fom.bc_hot_face = 5; fom.T_hot = 1.0;
  fom.bc_cold_face = 0; fom.T_cold = -0.4;
  DLRAHeat dh;
  dh.reflect = reflect;
  dh.init(nx, ny, nz, dx, dy, dz, alpha, 1e-3, 2, 2, 2);
  dh.bc_hot_face = 5; dh.T_hot = 1.0;
  dh.bc_cold_face = 0; dh.T_cold = -0.4;
  double bcv[6] = {0, 0, 0, 0, 0, 0};
  bcv[5] = 1.0; bcv[0] = -0.4;

  std::uniform_real_distribution<double> U(-1.0, 1.0);
  const int dims[3][3] = {{nx-1, ny, nz}, {nx, ny-1, nz}, {nx, ny, nz-1}};
  TuckerTensor3D Yv[3];
  std::vector<double> interior[3];
  for (int c = 0; c < 3; c++) {
    const int* n = dims[c];
    interior[c].resize((size_t)n[0] * n[1] * n[2]);
    for (double& x : interior[c]) x = U(gen);
    Yv[c] = TuckerTensor3D::hosvd(interior[c].data(), n[0], n[1], n[2], n[0], n[1], n[2]);
    Yv[c].to_full(interior[c].data());
  }
  std::vector<double> uf((size_t)(nx+1)*ny*nz, 0.0), vf((size_t)nx*(ny+1)*nz, 0.0),
                      wf((size_t)nx*ny*(nz+1), 0.0);
  for (int i = 0; i < nx-1; i++) for (int j = 0; j < ny; j++) for (int k = 0; k < nz; k++)
    uf[((size_t)(i+1)*ny + j)*nz + k] = interior[0][((size_t)i*ny + j)*nz + k];
  for (int i = 0; i < nx; i++) for (int j = 0; j < ny-1; j++) for (int k = 0; k < nz; k++)
    vf[((size_t)i*(ny+1) + j+1)*nz + k] = interior[1][((size_t)i*(ny-1) + j)*nz + k];
  for (int i = 0; i < nx; i++) for (int j = 0; j < ny; j++) for (int k = 0; k < nz-1; k++)
    wf[((size_t)i*ny + j)*(nz+1) + k+1] = interior[2][((size_t)i*ny + j)*(nz-1) + k];
  size_t tot = (size_t)nx * ny * nz;
  std::vector<double> Tf(tot);
  for (double& x : Tf) x = U(gen);
  TuckerTensor3D YT = TuckerTensor3D::hosvd(Tf.data(), nx, ny, nz, nx, ny, nz);
  YT.to_full(Tf.data());

  std::vector<double> ref(tot), ref_f(tot), dense(tot);
  heat_reference(nx, ny, nz, dx, dy, dz, alpha, bcv, reflect, uf, vf, wf, Tf, ref.data(), false);
  heat_reference(nx, ny, nz, dx, dy, dz, alpha, bcv, reflect, uf, vf, wf, Tf, ref_f.data(), true);
  fom.compute_convection_T(uf.data(), vf.data(), wf.data(), Tf.data(), dense.data());
  auto rel = [&](const std::vector<double>& a, const std::vector<double>& r) {
    double d = 0, nn = 0;
    for (size_t i = 0; i < tot; i++) { d += (a[i] - r[i]) * (a[i] - r[i]); nn += r[i] * r[i]; }
    return std::sqrt(d / nn);
  };
  double e_dense = rel(dense, ref);
  const int n3[3] = {nx, ny, nz};
  double e_sl[3];
  for (int m = 0; m < 3; m++) {
    int o1 = (m == 0) ? 1 : 0, o2 = (m == 2) ? 1 : 2;
    std::vector<double> asm_(tot), sl((size_t)n3[o1] * n3[o2]);
    for (int idx = 0; idx < n3[m]; idx++) {
      dh.eval_convection_slice_T(Yv, YT, m, idx, sl.data());
      for (int p = 0; p < n3[o1]; p++)
        for (int q = 0; q < n3[o2]; q++) {
          int ijk[3];
          ijk[m] = idx; ijk[o1] = p; ijk[o2] = q;
          asm_[((size_t)ijk[0]*ny + ijk[1])*nz + ijk[2]] = sl[(size_t)p*n3[o2] + q];
        }
    }
    /* the slices carry the Dirichlet forcing only for projected data
     * (DLRA_LID_EXACT=0); otherwise it is the exact source */
    e_sl[m] = rel(asm_, dh.bc_source_active() ? ref : ref_f);
  }
  /* the exact source is that forcing: ref_f - ref */
  double e_src = 0.0;
  if (dh.bc_source_active()) {
    TuckerTensor3D B;
    dh.bc_source(B);
    std::vector<double> Bf(tot), df(tot);
    B.to_full(Bf.data());
    for (size_t i = 0; i < tot; i++) df[i] = ref_f[i] - ref[i];
    e_src = rel(Bf, df);
  }
  bool ok = e_dense < 1e-13 && e_sl[0] < 1e-13 && e_sl[1] < 1e-13 && e_sl[2] < 1e-13 &&
            e_src < 1e-13;
  printf("  (%2d,%2d,%2d) T %-7s: dense %.1e  slices mode0 %.1e mode1 %.1e mode2 %.1e  "
         "source %.1e  %s\n", nx, ny, nz, reflect ? "reflect" : "nodal", e_dense,
         e_sl[0], e_sl[1], e_sl[2], e_src, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int main() {
  printf("=== convection slices vs dense vs FOM stencil (random full-rank fields) ===\n");
  int fails = 0;
  fails += run_case(7, 9, 6, 1.0/7, 0.8/9, 1.3/6);
  fails += run_case(12, 10, 11, 0.9/12, 1.0/10, 1.1/11);
  fails += run_case(5, 5, 5, 0.2, 0.2, 0.2);
  printf("=== temperature slices vs dense vs FOM stencil (+ Dirichlet forcing) ===\n");
  for (bool reflect : {true, false}) {
    fails += run_heat_case(7, 9, 6, 1.0/7, 0.8/9, 1.3/6, reflect);
    fails += run_heat_case(12, 10, 11, 0.9/12, 1.0/10, 1.1/11, reflect);
  }
  printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
