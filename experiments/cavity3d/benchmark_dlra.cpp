/*============================================================================
 * benchmark_dlra.cpp — Validation and benchmarking for DLRA-DEIM NS solver
 *============================================================================
 *
 * Benchmarks:
 *   1. Ghia benchmark: lid-driven cavity vs Ghia et al. (1982)
 *   2. DLRA vs FOM: accuracy at production resolution
 *   3. SIMPLE/PISO convergence study
 *   4. Rank dynamics study
 *   5. Exponential sum accuracy at larger grids
 *   6. Scaling benchmark (time-to-solution)
 *   7. DEIM-projected convection validation
 *   8. Rank sweep (accuracy vs rank)
 *   9. Ghia DLRA validation (DLRA vs Ghia + FOM)
 *  10. Time convergence study (PERK2 order verification)
 *  11. Diagnostics (rank dynamics, DEIM conditioning, stability)
 *
 * Paper data campaigns (for powerful machine):
 *  paper_fom  — FOM grid convergence N=16..128
 *  paper_dlra — DLRA spatial convergence N=16..128
 *  paper_re   — Higher-Re rank sweep Re=100,400,1000
 *  paper_prof — Export centerline profiles for figure
 *  paper_all  — Run all paper campaigns
 *
 * Compile:
 *   g++ -O3 -o benchmark_dlra benchmark_dlra.cpp -llapack -lblas -lm
 *
 * Usage:
 *   ./benchmark_dlra ghia    [N] [Re]       — Ghia benchmark
 *   ./benchmark_dlra fom_vs  [N] [Re] [r]   — DLRA vs FOM
 *   ./benchmark_dlra simple  [N] [Re]        — SIMPLE convergence
 *   ./benchmark_dlra rank    [N] [Re] [r]    — Rank dynamics
 *   ./benchmark_dlra expsum  [N]             — Exp-sum accuracy
 *   ./benchmark_dlra scaling [r]             — Scaling benchmark
 *   ./benchmark_dlra all                     — Run all benchmarks
 *============================================================================*/

#include "dlra_ns.h"
#include "dlra_adaptive.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <string>
#include <memory>
#include <vector>
#include <numeric>
#include <algorithm>
#include <limits>
#include <ctime>
#include <unistd.h>
#include <sys/resource.h>


/* Seed of the ~1e-8 isotropic start-up perturbation every mode draws with
 * srand().  DLRA_INIT_SEED overrides the historical 42 -- a perturbation
 * ensemble that works identically on every solver path (the sketch seeds only
 * exist on the new one), used to check that the run-to-run sensitivity of
 * the rank-8 dynamics is not introduced by the one-pass solvers. */
static unsigned dlra_init_seed() {
  static const unsigned s = [] {
    const char* e = std::getenv("DLRA_INIT_SEED");
    unsigned v = e ? (unsigned)std::strtoul(e, nullptr, 0) : 42u;
    /* glibc's srand(0) is srand(1): seeds 0 and 1 draw the same start, so an
     * ensemble over 0..4 has four members (found 2026-09-24).  Use 1..5. */
    if (v == 0)
      fprintf(stderr, "  warning: DLRA_INIT_SEED=0 draws the same start as 1 (glibc srand)\n");
    return v;
  }();
  return s;
}

/* Cavity time step dt = min(c h^2/nu, 0.3 h): the CFL bound 0.3 h/U_lid and a
 * parabolic bound with c = 0.2.  PERK integrates the diffusion exactly, so the
 * parabolic bound is a safeguard, not a stability limit; DLRA_DT_PARABOLIC=c
 * changes its factor and DLRA_DT_PARABOLIC=0 drops it (CFL only).  The default
 * evaluates the historical expression, so every default dt is bit-identical. */
static double cavity_dt(double h, double nu) {
  static const double c = [] {
    const char* e = std::getenv("DLRA_DT_PARABOLIC");
    return e ? std::atof(e) : 0.2;
  }();
  return c > 0.0 ? std::min(c * h * h / nu, 0.3 * h) : 0.3 * h;
}

/*============================================================================
 * Timer utility
 *============================================================================*/
struct Timer {
  using Clock = std::chrono::high_resolution_clock;
  Clock::time_point start;
  double elapsed_s;

  void tic() { start = Clock::now(); }
  double toc() {
    elapsed_s = std::chrono::duration<double>(Clock::now() - start).count();
    return elapsed_s;
  }
};

/*============================================================================
 * Ghia et al. (1982) reference data for 2D lid-driven cavity
 *
 * Source: Ghia, Ghia & Shin, "High-Re solutions for incompressible flow
 *         using the Navier-Stokes equations and a multigrid method",
 *         J. Comput. Phys., 48:387-411, 1982.
 *
 * y-coordinates for u-velocity along vertical centerline (x=0.5):
 *============================================================================*/
namespace Ghia {

/* y/L coordinates (17 points) */
const double y_coords[] = {
  0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813,
  0.4531, 0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609,
  0.9688, 0.9766, 1.0000
};

/* u/U_lid along x=0.5 centerline for Re=100 */
const double u_Re100[] = {
  0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662,
  -0.21090, -0.20581, -0.13641,  0.00332,  0.23151,  0.68717,  0.73722,
   0.78871,  0.84123,  1.00000
};

/* u/U_lid along x=0.5 centerline for Re=400 */
const double u_Re400[] = {
  0.00000, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726,
  -0.17119, -0.11477,  0.02135,  0.16256,  0.29093,  0.55892,  0.61756,
   0.68439,  0.75837,  1.00000
};

/* u/U_lid along x=0.5 centerline for Re=1000 */
const double u_Re1000[] = {
  0.00000, -0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805,
  -0.10648, -0.06080,  0.05702,  0.18719,  0.33304,  0.46604,  0.51117,
   0.57492,  0.65928,  1.00000
};

/* u/U_lid along x=0.5 centerline for Re=3200 (Ghia-Ghia-Shin 1982 Table I; verified
 * against two independent transcriptions + a peer-reviewed corroboration of the extrema).
 * NOTE: index 7 (y=0.4531) = -0.86636 is a KNOWN typo in the original 1982 table (physically
 * ~-0.0866); reproduced verbatim for fidelity but EXCLUDED from the error metric (analysis script). */
const double u_Re3200[] = {
   0.00000, -0.32407, -0.35344, -0.37827, -0.41933, -0.34323, -0.24427,
  -0.86636, -0.04272,  0.07156,  0.19791,  0.34682,  0.46101,  0.46547,
   0.48296,  0.53236,  1.00000
};

/* x/L coordinates for v-velocity along horizontal centerline (y=0.5) */
const double x_coords[] = {
  0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266,
  0.2344, 0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531,
  0.9609, 0.9688, 1.0000
};

/* v/U_lid along y=0.5 centerline for Re=100 */
const double v_Re100[] = {
  0.00000,  0.09233,  0.10091,  0.10890,  0.12317,  0.16077,  0.17507,
   0.17527,  0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864,
  -0.07391, -0.05906,  0.00000
};

/* v/U_lid along y=0.5 centerline for Re=400 */
const double v_Re400[] = {
  0.00000,  0.18360,  0.19713,  0.20920,  0.22965,  0.28124,  0.30203,
   0.30174,  0.05186, -0.38598, -0.44993, -0.23827, -0.22847, -0.19254,
  -0.15663, -0.12146,  0.00000
};

/* v/U_lid along y=0.5 centerline for Re=1000 */
const double v_Re1000[] = {
  0.00000,  0.27485,  0.29012,  0.30353,  0.32627,  0.37095,  0.33075,
   0.32235,  0.02526, -0.31966, -0.42665, -0.51550, -0.39188, -0.33714,
  -0.27669, -0.21388,  0.00000
};

/* v/U_lid along y=0.5 centerline for Re=3200 (Ghia-Ghia-Shin 1982 Table II; verified). */
const double v_Re3200[] = {
   0.00000,  0.39560,  0.40917,  0.41906,  0.42768,  0.37119,  0.29030,
   0.28188,  0.00999, -0.31184, -0.37401, -0.44307, -0.54053, -0.52357,
  -0.47425, -0.39017,  0.00000
};

const int n_pts = 17;

/* Get reference data for a given Re */
const double* get_u_ref(int Re) {
  if (Re == 100)  return u_Re100;
  if (Re == 400)  return u_Re400;
  if (Re == 1000) return u_Re1000;
  if (Re == 3200) return u_Re3200;
  return nullptr;
}
const double* get_v_ref(int Re) {
  if (Re == 100)  return v_Re100;
  if (Re == 400)  return v_Re400;
  if (Re == 1000) return v_Re1000;
  if (Re == 3200) return v_Re3200;
  return nullptr;
}

} // namespace Ghia

/*============================================================================
 * Helpers for paper data campaigns
 *============================================================================*/
double compute_steady_time(int Re) {
  if (Re >= 5000) return 60.0;
  if (Re >= 3200) return 45.0;
  if (Re >= 1000) return 30.0;
  if (Re >= 400)  return 15.0;
  return 10.0;
}

double l2_error(const double* a, const double* ref, int n) {
  double err = 0.0, norm = 0.0;
  for (int i = 0; i < n; i++) {
    double d = a[i] - ref[i];
    err += d * d;
    norm += ref[i] * ref[i];
  }
  return std::sqrt(err / (norm + 1e-30));
}

void write_combined_profile_csv(const char* filename,
                                int N, int Re, int r,
                                const double* u_ghia, const double* w_ghia,
                                const double* u_fom, const double* w_fom,
                                const double* u_dlra, const double* w_dlra) {
  FILE* fp = fopen(filename, "w");
  if (!fp) { printf("  ERROR: cannot open %s\n", filename); return; }
  fprintf(fp, "# Re=%d N=%d r=%d\n", Re, N, r);
  fprintf(fp, "z,u_ghia,u_fom,u_dlra,x,w_ghia,w_fom,w_dlra\n");
  for (int i = 0; i < Ghia::n_pts; i++) {
    fprintf(fp, "%.6f,%.8e,%.8e,%.8e,%.6f,%.8e,%.8e,%.8e\n",
            Ghia::y_coords[i], u_ghia[i],
            u_fom ? u_fom[i] : 0.0,
            u_dlra ? u_dlra[i] : 0.0,
            Ghia::x_coords[i], w_ghia[i],
            w_fom ? w_fom[i] : 0.0,
            w_dlra ? w_dlra[i] : 0.0);
  }
  fclose(fp);
  printf("  Wrote %s\n", filename);
}

/*============================================================================
 * Full-Order Model (FOM) solver for 3D lid-driven cavity
 *
 * Uses the same PERK exponential integrator approach on full arrays,
 * ensuring a fair comparison with the DLRA solver.
 *
 * Time stepping:
 *   1. PERK2 momentum prediction (matrix-exp diffusion, explicit convection)
 *   2. Full DCT Poisson solve for pressure
 *   3. Velocity correction
 *============================================================================*/
class FOMSolver {
 public:
  int nx, ny, nz;
  double dx, dy, dz, nu, dt;
  double U_lid;
  double time;
  int step_count;

  /* Full velocity arrays (including boundary faces) */
  std::vector<double> u_full;   /* (nx+1) * ny * nz — all x-faces */
  std::vector<double> v_full;   /* nx * (ny+1) * nz — all y-faces */
  std::vector<double> w_full;   /* nx * ny * (nz+1) — all z-faces */
  std::vector<double> p_full;   /* nx * ny * nz — cell centers */

  /* Interior velocity arrays */
  std::vector<double> u_int, v_int, w_int; /* (nx-1)*ny*nz etc. */

  /* Precomputed matrix exponentials */
  DenseMat exp_full[3][3];    /* exp(dt*nu*D2[c][d]) */
  DenseMat exp_half[3][3];    /* exp(dt/2*nu*D2[c][d]) */

  /* Diffusion operators */
  DiffusionOperators diff_ops;

  /* Poisson solver */
  LowRankPoissonSolver poisson;

  /* Interior dimensions per component */
  int ni[3], nj[3], nk[3];

  /* Synchronous (Jacobi) component stages (review item M1,
   * 2026-10-04): every stage-1 right-hand side from u^n, every midpoint,
   * every stage-2 right-hand side from the midpoint velocity, then every
   * final combination (predict_sync_dense).  Read from DLRA_SYNC_STAGES in
   * init(), the switch of DLRAMomentum; FOMSolverFFT inherits it. */
  bool sync_stages = true;   /* default since 2026-10-04; DLRA_SYNC_STAGES=0 sweeps */

  FOMSolver() : time(0.0), step_count(0), U_lid(1.0) {}

  void init(int nx_, int ny_, int nz_,
            double dx_, double dy_, double dz_,
            double nu_, double dt_, double U_lid_ = 1.0) {
    nx = nx_; ny = ny_; nz = nz_;
    dx = dx_; dy = dy_; dz = dz_;
    nu = nu_; dt = dt_; U_lid = U_lid_;
    if (const char* e = std::getenv("DLRA_SYNC_STAGES")) sync_stages = (std::atoi(e) != 0);

    /* Interior sizes */
    ni[0] = nx-1; nj[0] = ny;   nk[0] = nz;     /* u */
    ni[1] = nx;   nj[1] = ny-1; nk[1] = nz;     /* v */
    ni[2] = nx;   nj[2] = ny;   nk[2] = nz-1;   /* w */

    /* Allocate full arrays (zero-init) */
    u_full.assign((nx+1) * ny * nz, 0.0);
    v_full.assign(nx * (ny+1) * nz, 0.0);
    w_full.assign(nx * ny * (nz+1), 0.0);
    p_full.assign(nx * ny * nz, 0.0);

    /* Interior arrays */
    u_int.assign(ni[0]*nj[0]*nk[0], 0.0);
    v_int.assign(ni[1]*nj[1]*nk[1], 0.0);
    w_int.assign(ni[2]*nj[2]*nk[2], 0.0);

    /* Build diffusion operators and matrix exponentials */
    diff_ops.init_uniform(nx, ny, nz, dx, dy, dz);

    for (int c = 0; c < 3; c++)
      for (int d = 0; d < 3; d++) {
        int sz = diff_ops.D2[c][d].rows;
        DenseMat dtL(sz, sz), dtL_half(sz, sz);
        for (int j = 0; j < sz; j++)
          for (int i = 0; i < sz; i++) {
            dtL(i, j) = nu * dt * diff_ops.D2[c][d](i, j);
            dtL_half(i, j) = 0.5 * nu * dt * diff_ops.D2[c][d](i, j);
          }
        exp_full[c][d] = MatrixExponential::compute(dtL);
        exp_half[c][d] = MatrixExponential::compute(dtL_half);
      }

    /* Initialize Poisson solver */
    poisson.init(nx, ny, nz, dx, dy, dz, 30);
  }

  /*------------------------------------------------------------------------
   * Sync interior → full arrays (embed interior with zero BC)
   *----------------------------------------------------------------------*/
  void sync_to_full() {
    /* Zero full arrays first (boundary = 0 for no-slip) */
    std::fill(u_full.begin(), u_full.end(), 0.0);
    std::fill(v_full.begin(), v_full.end(), 0.0);
    std::fill(w_full.begin(), w_full.end(), 0.0);

    /* u: interior faces i=1..nx-1, stored in u_int */
    for (int i = 0; i < ni[0]; i++)
      for (int j = 0; j < nj[0]; j++)
        for (int k = 0; k < nk[0]; k++)
          u_full[(i+1)*ny*nz + j*nz + k] = u_int[i*nj[0]*nk[0] + j*nk[0] + k];

    /* v: interior faces j=1..ny-1 */
    for (int i = 0; i < ni[1]; i++)
      for (int j = 0; j < nj[1]; j++)
        for (int k = 0; k < nk[1]; k++)
          v_full[i*(ny+1)*nz + (j+1)*nz + k] = v_int[i*nj[1]*nk[1] + j*nk[1] + k];

    /* w: interior faces k=1..nz-1 */
    for (int i = 0; i < ni[2]; i++)
      for (int j = 0; j < nj[2]; j++)
        for (int k = 0; k < nk[2]; k++)
          w_full[i*ny*(nz+1) + j*(nz+1) + (k+1)] = w_int[i*nj[2]*nk[2] + j*nk[2] + k];

    /* Lid BC: u at z=Lz boundary (k=nz face) */
    /* w_full: the k=nz face of w is zero (no-penetration) */
    /* The lid drives u via ghost cell: u_ghost(k=nz) = 2*U_lid - u(k=nz-1)
     * This is handled in the diffusion stencil, not explicitly stored. */
  }

  /*------------------------------------------------------------------------
   * Compute convection for component comp using full arrays.
   * Output goes into conv array (interior size).
   *----------------------------------------------------------------------*/
  void compute_convection(int comp, double* conv) {
    int nu_x = nx+1, nu_y = ny, nu_z = nz;
    int nv_x = nx, nv_y = ny+1, nv_z = nz;
    int nw_x = nx, nw_y = ny, nw_z = nz+1;

    /* Reuse the same stencil logic as DLRAMomentum */
    /* We need a temporary DLRAMomentum-like object for the stencils */
    /* For efficiency, inline the stencils directly. */

    if (comp == 0) {
      /* (u·∇)u at interior x-faces i=1..nx-1 */
      int us = nu_y * nu_z, vs = nv_y * nv_z, ws = nw_y * nw_z;
      #pragma omp parallel for collapse(3) schedule(static)
      for (int i = 1; i < nx; i++)
        for (int j = 0; j < ny; j++)
          for (int k = 0; k < nz; k++) {
            double u_here = u_full[i*us + j*nu_z + k];
            double dudx = (u_full[(i+1)*us + j*nu_z + k]
                         - u_full[(i-1)*us + j*nu_z + k]) / (2.0 * dx);
            double dudy;
            if (j == 0)
              dudy = (u_full[i*us + 1*nu_z + k] - u_full[i*us + 0*nu_z + k]) / dy;
            else if (j == ny-1)
              dudy = (u_full[i*us + (ny-1)*nu_z + k] - u_full[i*us + (ny-2)*nu_z + k]) / dy;
            else
              dudy = (u_full[i*us + (j+1)*nu_z + k] - u_full[i*us + (j-1)*nu_z + k]) / (2.0 * dy);
            double dudz;
            if (k == 0)
              dudz = (u_full[i*us + j*nu_z + 1] - u_full[i*us + j*nu_z + 0]) / dz;
            else if (k == nz-1)
              dudz = (u_full[i*us + j*nu_z + (nz-1)] - u_full[i*us + j*nu_z + (nz-2)]) / dz;
            else
              dudz = (u_full[i*us + j*nu_z + (k+1)] - u_full[i*us + j*nu_z + (k-1)]) / (2.0 * dz);

            double v_at_u = 0.25 * (
                v_full[(i-1)*vs + j*nv_z + k] + v_full[i*vs + j*nv_z + k] +
                v_full[(i-1)*vs + (j+1)*nv_z + k] + v_full[i*vs + (j+1)*nv_z + k]);
            double w_at_u = 0.25 * (
                w_full[(i-1)*ws + j*nw_z + k] + w_full[i*ws + j*nw_z + k] +
                w_full[(i-1)*ws + j*nw_z + (k+1)] + w_full[i*ws + j*nw_z + (k+1)]);

            int out_idx = (i-1)*ny*nz + j*nz + k;
            conv[out_idx] = u_here * dudx + v_at_u * dudy + w_at_u * dudz;
          }
    } else if (comp == 1) {
      /* (u·∇)v at interior y-faces j=1..ny-1 */
      int us = nu_y * nu_z, vs = nv_y * nv_z, ws = nw_y * nw_z;
      #pragma omp parallel for collapse(3) schedule(static)
      for (int i = 0; i < nx; i++)
        for (int j = 1; j < ny; j++)
          for (int k = 0; k < nz; k++) {
            double v_here = v_full[i*vs + j*nv_z + k];
            double dvdy = (v_full[i*vs + (j+1)*nv_z + k]
                         - v_full[i*vs + (j-1)*nv_z + k]) / (2.0 * dy);
            double dvdx;
            if (i == 0)
              dvdx = (v_full[1*vs + j*nv_z + k] - v_full[0*vs + j*nv_z + k]) / dx;
            else if (i == nx-1)
              dvdx = (v_full[(nx-1)*vs + j*nv_z + k] - v_full[(nx-2)*vs + j*nv_z + k]) / dx;
            else
              dvdx = (v_full[(i+1)*vs + j*nv_z + k] - v_full[(i-1)*vs + j*nv_z + k]) / (2.0 * dx);
            double dvdz;
            if (k == 0)
              dvdz = (v_full[i*vs + j*nv_z + 1] - v_full[i*vs + j*nv_z + 0]) / dz;
            else if (k == nz-1)
              dvdz = (v_full[i*vs + j*nv_z + (nz-1)] - v_full[i*vs + j*nv_z + (nz-2)]) / dz;
            else
              dvdz = (v_full[i*vs + j*nv_z + (k+1)] - v_full[i*vs + j*nv_z + (k-1)]) / (2.0 * dz);

            double u_at_v = 0.25 * (
                u_full[i*us + (j-1)*nu_z + k] + u_full[i*us + j*nu_z + k] +
                u_full[(i+1)*us + (j-1)*nu_z + k] + u_full[(i+1)*us + j*nu_z + k]);
            double w_at_v = 0.25 * (
                w_full[i*ws + (j-1)*nw_z + k] + w_full[i*ws + j*nw_z + k] +
                w_full[i*ws + (j-1)*nw_z + (k+1)] + w_full[i*ws + j*nw_z + (k+1)]);

            int out_idx = i*(ny-1)*nz + (j-1)*nz + k;
            conv[out_idx] = u_at_v * dvdx + v_here * dvdy + w_at_v * dvdz;
          }
    } else {
      /* (u·∇)w at interior z-faces k=1..nz-1 */
      int us = nu_y * nu_z, vs = nv_y * nv_z, ws = nw_y * nw_z;
      #pragma omp parallel for collapse(3) schedule(static)
      for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++)
          for (int k = 1; k < nz; k++) {
            double w_here = w_full[i*ws + j*nw_z + k];
            double dwdz = (w_full[i*ws + j*nw_z + (k+1)]
                         - w_full[i*ws + j*nw_z + (k-1)]) / (2.0 * dz);
            double dwdx;
            if (i == 0)
              dwdx = (w_full[1*ws + j*nw_z + k] - w_full[0*ws + j*nw_z + k]) / dx;
            else if (i == nx-1)
              dwdx = (w_full[(nx-1)*ws + j*nw_z + k] - w_full[(nx-2)*ws + j*nw_z + k]) / dx;
            else
              dwdx = (w_full[(i+1)*ws + j*nw_z + k] - w_full[(i-1)*ws + j*nw_z + k]) / (2.0 * dx);
            double dwdy;
            if (j == 0)
              dwdy = (w_full[i*ws + 1*nw_z + k] - w_full[i*ws + 0*nw_z + k]) / dy;
            else if (j == ny-1)
              dwdy = (w_full[i*ws + (ny-1)*nw_z + k] - w_full[i*ws + (ny-2)*nw_z + k]) / dy;
            else
              dwdy = (w_full[i*ws + (j+1)*nw_z + k] - w_full[i*ws + (j-1)*nw_z + k]) / (2.0 * dy);

            double u_at_w = 0.25 * (
                u_full[i*us + j*nu_z + (k-1)] + u_full[i*us + j*nu_z + k] +
                u_full[(i+1)*us + j*nu_z + (k-1)] + u_full[(i+1)*us + j*nu_z + k]);
            double v_at_w = 0.25 * (
                v_full[i*vs + j*nv_z + (k-1)] + v_full[i*vs + j*nv_z + k] +
                v_full[i*vs + (j+1)*nv_z + (k-1)] + v_full[i*vs + (j+1)*nv_z + k]);

            int out_idx = i*ny*(nz-1) + j*(nz-1) + (k-1);
            conv[out_idx] = u_at_w * dwdx + v_at_w * dwdy + w_here * dwdz;
          }
    }
  }

  /*------------------------------------------------------------------------
   * Apply 3D matrix exponential to a full interior array:
   *   result = exp(dt*D_x) ⊗ exp(dt*D_y) ⊗ exp(dt*D_z) * input
   *
   * Done via three sequential mode-wise multiplications.
   *----------------------------------------------------------------------*/
  void apply_exp(int comp, const double* input, double* output,
                 bool half_step = false) {
    int n0 = ni[comp], n1 = nj[comp], n2 = nk[comp];
    int total = n0 * n1 * n2;

    auto& E = half_step ? exp_half : exp_full;

    /* Pass 1: multiply by exp_Dx along mode 0 */
    std::vector<double> temp1(total);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int j = 0; j < n1; j++)
      for (int k = 0; k < n2; k++)
        for (int i = 0; i < n0; i++) {
          double sum = 0.0;
          for (int ip = 0; ip < n0; ip++)
            sum += E[comp][0](i, ip) * input[ip*n1*n2 + j*n2 + k];
          temp1[i*n1*n2 + j*n2 + k] = sum;
        }

    /* Pass 2: multiply by exp_Dy along mode 1 */
    std::vector<double> temp2(total);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n0; i++)
      for (int k = 0; k < n2; k++)
        for (int j = 0; j < n1; j++) {
          double sum = 0.0;
          for (int jp = 0; jp < n1; jp++)
            sum += E[comp][1](j, jp) * temp1[i*n1*n2 + jp*n2 + k];
          temp2[i*n1*n2 + j*n2 + k] = sum;
        }

    /* Pass 3: multiply by exp_Dz along mode 2 */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n0; i++)
      for (int j = 0; j < n1; j++)
        for (int k = 0; k < n2; k++) {
          double sum = 0.0;
          for (int kp = 0; kp < n2; kp++)
            sum += E[comp][2](k, kp) * temp2[i*n1*n2 + j*n2 + kp];
          output[i*n1*n2 + j*n2 + k] = sum;
        }
  }

  /*------------------------------------------------------------------------
   * Add lid forcing to u-component RHS
   *----------------------------------------------------------------------*/
  void add_lid_forcing_u(double* rhs) {
    double forcing = nu * 2.0 * U_lid / (dz * dz);
    for (int i = 0; i < ni[0]; i++)
      for (int j = 0; j < nj[0]; j++) {
        int idx = i*nj[0]*nk[0] + j*nk[0] + (nk[0] - 1);
        rhs[idx] += forcing;
      }
  }

  /*------------------------------------------------------------------------
   * Compute divergence of full velocity at cell centers
   *----------------------------------------------------------------------*/
  void compute_divergence(double* div) {
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          double dudx = (u_full[(i+1)*ny*nz + j*nz + k]
                       - u_full[i*ny*nz + j*nz + k]) / dx;
          double dvdy = (v_full[i*(ny+1)*nz + (j+1)*nz + k]
                       - v_full[i*(ny+1)*nz + j*nz + k]) / dy;
          double dwdz = (w_full[i*ny*(nz+1) + j*(nz+1) + (k+1)]
                       - w_full[i*ny*(nz+1) + j*(nz+1) + k]) / dz;
          div[i*ny*nz + j*nz + k] = dudx + dvdy + dwdz;
        }
  }

  /*------------------------------------------------------------------------
   * The synchronous predictor (sync_stages): the stage formulas of step(),
   * every G1 from u^n and every G2 from the midpoint velocity.  expf(comp,
   * in, out, half_step) applies the exponential (apply_exp here,
   * apply_exp_blas in FOMSolverOptimized).
   *----------------------------------------------------------------------*/
  template <class ExpFn>
  void predict_sync_dense(ExpFn expf) {
    std::vector<double> u_save[3], G[3];
    auto comp_ptr = [this](int c) {
      return (c == 0) ? u_int.data() : (c == 1) ? v_int.data() : w_int.data();
    };
    auto rhs = [&](int c, std::vector<double>& g) {   /* -conv + lid forcing */
      const int total = ni[c] * nj[c] * nk[c];
      std::vector<double> conv(total, 0.0);
      compute_convection(c, conv.data());
      g.resize(total);
      for (int i = 0; i < total; i++) g[i] = -conv[i];
      if (c == 0) add_lid_forcing_u(g.data());
    };
    sync_to_full();
    for (int c = 0; c < 3; c++) rhs(c, G[c]);                  /* G1 */
    for (int c = 0; c < 3; c++) {                               /* midpoints */
      const int total = ni[c] * nj[c] * nk[c];
      double* uc = comp_ptr(c);
      std::vector<double> eU(total), eG(total);
      expf(c, uc, eU.data(), true);
      expf(c, G[c].data(), eG.data(), true);
      u_save[c].assign(uc, uc + total);
      for (int i = 0; i < total; i++) uc[i] = eU[i] + 0.5 * dt * eG[i];
    }
    sync_to_full();
    for (int c = 0; c < 3; c++) rhs(c, G[c]);                  /* G2 */
    for (int c = 0; c < 3; c++) {                               /* finals */
      const int total = ni[c] * nj[c] * nk[c];
      double* uc = comp_ptr(c);
      std::vector<double> eU(total), eG(total);
      expf(c, u_save[c].data(), eU.data(), false);
      expf(c, G[c].data(), eG.data(), true);
      for (int i = 0; i < total; i++) uc[i] = eU[i] + dt * eG[i];
    }
  }

  /*------------------------------------------------------------------------
   * One PERK2 + Chorin-Temam time step (FOM version)
   *----------------------------------------------------------------------*/
  void step() {
    /* --- PERK2 momentum prediction for each component --- */
    if (sync_stages)
      predict_sync_dense([this](int c, const double* in, double* out, bool half) {
        apply_exp(c, in, out, half);
      });
    else
    for (int comp = 0; comp < 3; comp++) {
      int total = ni[comp] * nj[comp] * nk[comp];

      /* G1: evaluate convection at t^n */
      sync_to_full();
      std::vector<double> conv(total, 0.0);
      compute_convection(comp, conv.data());

      /* RHS = -conv + lid_forcing */
      std::vector<double> G1(total);
      for (int i = 0; i < total; i++) G1[i] = -conv[i];
      if (comp == 0) add_lid_forcing_u(G1.data());

      /* Half step: u^{1/2} = exp(dt/2*L)*u^n + dt/2*exp(dt/2*L)*G1 */
      std::vector<double> exp_u(total), exp_G1(total);
      double* u_comp = (comp == 0) ? u_int.data() :
                       (comp == 1) ? v_int.data() : w_int.data();
      apply_exp(comp, u_comp, exp_u.data(), true);
      apply_exp(comp, G1.data(), exp_G1.data(), true);

      std::vector<double> u_half(total);
      for (int i = 0; i < total; i++)
        u_half[i] = exp_u[i] + 0.5 * dt * exp_G1[i];

      /* Store half-step temporarily for G2 evaluation */
      std::vector<double> u_save(u_comp, u_comp + total);
      std::copy(u_half.begin(), u_half.end(), u_comp);
      sync_to_full();

      /* G2: evaluate convection at t^{n+1/2} */
      std::vector<double> conv2(total, 0.0);
      compute_convection(comp, conv2.data());
      std::vector<double> G2(total);
      for (int i = 0; i < total; i++) G2[i] = -conv2[i];
      if (comp == 0) add_lid_forcing_u(G2.data());

      /* Full step: u* = exp(dt*L)*u^n + dt*exp(dt/2*L)*G2 */
      std::copy(u_save.begin(), u_save.end(), u_comp);
      std::vector<double> exp_u_full(total), exp_G2(total);
      apply_exp(comp, u_comp, exp_u_full.data(), false);
      apply_exp(comp, G2.data(), exp_G2.data(), true);

      for (int i = 0; i < total; i++)
        u_comp[i] = exp_u_full[i] + dt * exp_G2[i];
    }

    /* --- Pressure Poisson solve --- */
    sync_to_full();
    std::vector<double> div(nx * ny * nz);
    compute_divergence(div.data());

    /* RHS = (1/dt) * div(u*) */
    for (int i = 0; i < nx*ny*nz; i++) div[i] /= dt;

    /* Solve */
    std::vector<double> p_corr(nx * ny * nz, 0.0);
    poisson.solve_full(div.data(), p_corr.data());

    /* --- Velocity correction: u = u* - dt * grad(p) --- */
    /* dp/dx at interior u-faces */
    for (int i = 0; i < ni[0]; i++)
      for (int j = 0; j < nj[0]; j++)
        for (int k = 0; k < nk[0]; k++) {
          double dpdx = (p_corr[(i+1)*ny*nz + j*nz + k]
                       - p_corr[i*ny*nz + j*nz + k]) / dx;
          u_int[i*nj[0]*nk[0] + j*nk[0] + k] -= dt * dpdx;
        }

    /* dp/dy at interior v-faces */
    for (int i = 0; i < ni[1]; i++)
      for (int j = 0; j < nj[1]; j++)
        for (int k = 0; k < nk[1]; k++) {
          double dpdy = (p_corr[i*ny*nz + (j+1)*nz + k]
                       - p_corr[i*ny*nz + j*nz + k]) / dy;
          v_int[i*nj[1]*nk[1] + j*nk[1] + k] -= dt * dpdy;
        }

    /* dp/dz at interior w-faces */
    for (int i = 0; i < ni[2]; i++)
      for (int j = 0; j < nj[2]; j++)
        for (int k = 0; k < nk[2]; k++) {
          double dpdz = (p_corr[i*ny*nz + j*nz + (k+1)]
                       - p_corr[i*ny*nz + j*nz + k]) / dz;
          w_int[i*nj[2]*nk[2] + j*nk[2] + k] -= dt * dpdz;
        }

    /* Update pressure */
    for (int i = 0; i < nx*ny*nz; i++)
      p_full[i] += p_corr[i];

    time += dt;
    step_count++;
  }

  /*------------------------------------------------------------------------
   * Extract u-velocity along vertical centerline.
   *
   * In 3D, the lid is at z=Lz driving u in x.  The primary vortex lives
   * in the (x,z) plane.  To compare with Ghia's 2D (x,y) data where the
   * lid is at y=1, we map:
   *     Ghia y   → our z   (wall-normal direction)
   *     Ghia u(y)→ our u(z) at x=0.5, y=midplane
   *
   * Interpolates to Ghia's y-coordinates (which map to z in our solver).
   *----------------------------------------------------------------------*/
  void extract_u_centerline(double* u_profile, int n_pts,
                            const double* z_target) {
    sync_to_full();
    int j_mid = ny / 2;     /* y midplane (homogeneous direction in 3D) */
    int i_mid = nx / 2;     /* x=0.5 → u-face at i = nx/2 */

    /* u at x-face i_mid, y=j_mid, varies with z at cell centers: z_k = (k+0.5)*dz */
    std::vector<double> u_line(nz);
    for (int k = 0; k < nz; k++)
      u_line[k] = u_full[i_mid*ny*nz + j_mid*nz + k];

    /* Interpolate to target z-coordinates */
    for (int p = 0; p < n_pts; p++) {
      double z = z_target[p];
      double kf = z / dz - 0.5;  /* fractional cell-center index */
      if (kf <= 0.0) {
        /* Below first cell center → interpolate from wall (u=0) */
        if (z < 1e-10)
          u_profile[p] = 0.0;
        else
          u_profile[p] = u_line[0] * (z / (0.5 * dz));
      } else if (kf >= nz - 1.0) {
        /* Above last cell center → interpolate to lid (u=U_lid) */
        if (z > 1.0 - 1e-10)
          u_profile[p] = U_lid;
        else {
          double alpha = (z - (nz - 0.5) * dz) / (0.5 * dz);
          u_profile[p] = u_line[nz-1] + alpha * (U_lid - u_line[nz-1]);
        }
      } else {
        int k0 = (int)kf;
        double alpha = kf - k0;
        if (k0 >= nz-1) { k0 = nz-2; alpha = 1.0; }
        u_profile[p] = (1.0 - alpha) * u_line[k0] + alpha * u_line[k0+1];
      }
    }
  }

  /*------------------------------------------------------------------------
   * Extract w-velocity along horizontal centerline.
   *
   * Ghia's v(x) at y=0.5  →  our w(x) at z=0.5, y=midplane
   * (w is the velocity in the z-direction = Ghia's y-direction)
   *----------------------------------------------------------------------*/
  void extract_w_centerline(double* w_profile, int n_pts,
                            const double* x_target) {
    sync_to_full();
    int j_mid = ny / 2;
    int k_mid = nz / 2;     /* w-face at k = nz/2  → z=0.5 */

    /* w at z-face k_mid, y=j_mid, varies with x at cell centers: x_i = (i+0.5)*dx */
    std::vector<double> w_line(nx);
    for (int i = 0; i < nx; i++)
      w_line[i] = w_full[i*ny*(nz+1) + j_mid*(nz+1) + k_mid];

    for (int p = 0; p < n_pts; p++) {
      double x = x_target[p];
      double idx = x / dx - 0.5;
      if (idx <= 0.0) {
        w_profile[p] = (x < 1e-10) ? 0.0 : w_line[0] * (x / (0.5*dx));
      } else if (idx >= nx - 1.0) {
        w_profile[p] = (x > 1.0 - 1e-10) ? 0.0 :
            w_line[nx-1] * ((1.0 - x) / (0.5*dx));
      } else {
        int i0 = (int)idx;
        double alpha = idx - i0;
        if (i0 >= nx-1) { i0 = nx-2; alpha = 1.0; }
        w_profile[p] = (1.0 - alpha) * w_line[i0] + alpha * w_line[i0+1];
      }
    }
  }

  /*------------------------------------------------------------------------
   * Compute kinetic energy: KE = 0.5 * sum(u^2 + v^2 + w^2) * dV
   * (uses interior values interpolated to cell centers)
   *----------------------------------------------------------------------*/
  double kinetic_energy() {
    sync_to_full();
    double ke = 0.0;
    double dV = dx * dy * dz;
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          double uc = 0.5 * (u_full[i*ny*nz + j*nz + k]
                           + u_full[(i+1)*ny*nz + j*nz + k]);
          double vc = 0.5 * (v_full[i*(ny+1)*nz + j*nz + k]
                           + v_full[i*(ny+1)*nz + (j+1)*nz + k]);
          double wc = 0.5 * (w_full[i*ny*(nz+1) + j*(nz+1) + k]
                           + w_full[i*ny*(nz+1) + j*(nz+1) + (k+1)]);
          ke += (uc*uc + vc*vc + wc*wc);
        }
    return 0.5 * ke * dV;
  }

  /*------------------------------------------------------------------------
   * Max divergence (diagnostic)
   *----------------------------------------------------------------------*/
  double max_divergence() {
    sync_to_full();
    std::vector<double> div(nx * ny * nz);
    compute_divergence(div.data());
    double maxdiv = 0.0;
    for (auto d : div) maxdiv = std::max(maxdiv, std::abs(d));
    return maxdiv;
  }
};

/*============================================================================
 * FOMSolverOptimized — BLAS-accelerated FOM for fair benchmarking
 *
 * Same algorithm as FOMSolver (PERK2 + Chorin-Temam), same discretization,
 * same solution — but uses dgemm for:
 *   1. Diffusion exponential (mode-wise matrix multiply via BLAS)
 *   2. Poisson solve (DCT/iDCT via BLAS)
 *
 * The original FOMSolver uses hand-coded loops for these operations,
 * which is 5-10x slower than BLAS for the same O(n^4) complexity.
 * This class provides a fair baseline for DLRA speedup claims.
 *============================================================================*/
class FOMSolverOptimized : public FOMSolver {
 public:
  /*------------------------------------------------------------------------
   * Mode-wise matrix multiply via dgemm.
   *
   * For a 3D row-major array X of shape (n0, n1, n2), computes:
   *   Y[...,j,...] = sum_{j'} M(j,j') * X[...,j',...]
   * along dimension `mode`.
   *
   * If transpose=true, uses M^T instead of M.
   *
   * Layout trick:
   *   Row-major X[i*n1*n2 + j*n2 + k] can be viewed as:
   *     mode 0: col-major (n1*n2) x n0  →  Y = X * M^T   (one dgemm)
   *     mode 1: n0 blocks of col-major n2 x n1  →  batched dgemm
   *     mode 2: col-major n2 x (n0*n1)  →  Y = M * X      (one dgemm)
   *----------------------------------------------------------------------*/
  static void apply_mode_multiply(const DenseMat& M, int mode,
                                   int n0, int n1, int n2,
                                   const double* input, double* output,
                                   bool transpose = false) {
    double alpha = 1.0, beta = 0.0;

    if (mode == 0) {
      /* Col-major (n1*n2) x n0.  Want Y = X * M^T (fwd) or X * M (inv). */
      int m = n1 * n2, n = n0, k = n0;
      char ta = 'N', tb = transpose ? 'N' : 'T';
      int lda = m, ldb = M.rows, ldc = m;
      dgemm_(&ta, &tb, &m, &n, &k, &alpha,
             input, &lda, M.ptr(), &ldb, &beta, output, &ldc);

    } else if (mode == 2) {
      /* Col-major n2 x (n0*n1).  Want Y = M * X (fwd) or M^T * X (inv). */
      int m = n2, n = n0 * n1, k = n2;
      char ta = transpose ? 'T' : 'N', tb = 'N';
      int lda = M.rows, ldb = n2, ldc = n2;
      dgemm_(&ta, &tb, &m, &n, &k, &alpha,
             M.ptr(), &lda, input, &ldb, &beta, output, &ldc);

    } else { /* mode == 1 */
      /* For each i: col-major n2 x n1 block.
       * Y_i = X_i * M^T (fwd) or X_i * M (inv). */
      int m = n2, n = n1, k = n1;
      char ta = 'N', tb = transpose ? 'N' : 'T';
      int ldb = M.rows;
      int block = n1 * n2;
      for (int i = 0; i < n0; i++) {
        dgemm_(&ta, &tb, &m, &n, &k, &alpha,
               &input[i * block], &m, M.ptr(), &ldb,
               &beta, &output[i * block], &m);
      }
    }
  }

  /*------------------------------------------------------------------------
   * BLAS-optimized 3D Kronecker exponential:
   *   result = (exp_Dx ⊗ exp_Dy ⊗ exp_Dz) * input
   *
   * Three sequential mode-wise multiplications, each via dgemm.
   * Same O(n^4) as FOMSolver::apply_exp, but ~5-10x faster constant.
   *----------------------------------------------------------------------*/
  void apply_exp_blas(int comp, const double* input, double* output,
                      bool half_step = false) {
    int n0 = ni[comp], n1 = nj[comp], n2 = nk[comp];
    int total = n0 * n1 * n2;
    auto& E = half_step ? exp_half : exp_full;

    std::vector<double> temp(total);

    /* Pass 1: exp_Dx along mode 0 */
    apply_mode_multiply(E[comp][0], 0, n0, n1, n2, input, temp.data());

    /* Pass 2: exp_Dy along mode 1 */
    apply_mode_multiply(E[comp][1], 1, n0, n1, n2, temp.data(), output);

    /* Pass 3: exp_Dz along mode 2 */
    std::copy(output, output + total, temp.data());
    apply_mode_multiply(E[comp][2], 2, n0, n1, n2, temp.data(), output);
  }

  /*------------------------------------------------------------------------
   * BLAS-optimized 3D DCT Poisson solve.
   *
   * Same algorithm as LowRankPoissonSolver::solve_full, but uses dgemm
   * for the six DCT/iDCT passes instead of hand-coded loops.
   *----------------------------------------------------------------------*/
  void solve_full_blas(const double* rhs, double* p) {
    int total = nx * ny * nz;
    std::vector<double> temp1(total), temp2(total), rhs_hat(total);

    /* Forward 3D DCT */
    apply_mode_multiply(poisson.dct_x.mat(), 0, nx, ny, nz,
                         rhs, temp1.data());
    apply_mode_multiply(poisson.dct_y.mat(), 1, nx, ny, nz,
                         temp1.data(), temp2.data());
    apply_mode_multiply(poisson.dct_z.mat(), 2, nx, ny, nz,
                         temp2.data(), rhs_hat.data());

    /* Divide by eigenvalues (pin zero mode) */
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          int idx = i * ny * nz + j * nz + k;
          if (i == 0 && j == 0 && k == 0)
            rhs_hat[0] = 0.0;
          else
            rhs_hat[idx] /= (poisson.lam_x[i] + poisson.lam_y[j]
                            + poisson.lam_z[k]);
        }

    /* Inverse 3D DCT (transpose of orthogonal D) */
    apply_mode_multiply(poisson.dct_x.mat(), 0, nx, ny, nz,
                         rhs_hat.data(), temp1.data(), true);
    apply_mode_multiply(poisson.dct_y.mat(), 1, nx, ny, nz,
                         temp1.data(), temp2.data(), true);
    apply_mode_multiply(poisson.dct_z.mat(), 2, nx, ny, nz,
                         temp2.data(), p, true);
  }

  /*------------------------------------------------------------------------
   * One PERK2 + Chorin-Temam time step (BLAS-optimized).
   *
   * Identical algorithm to FOMSolver::step() — same convection, same
   * boundary conditions, same pressure correction — but uses dgemm for
   * diffusion exponentials and Poisson DCT.
   *----------------------------------------------------------------------*/
  void step() {
    /* --- PERK2 momentum prediction for each component --- */
    if (sync_stages)
      predict_sync_dense([this](int c, const double* in, double* out, bool half) {
        apply_exp_blas(c, in, out, half);
      });
    else
    for (int comp = 0; comp < 3; comp++) {
      int total = ni[comp] * nj[comp] * nk[comp];

      /* G1: evaluate convection at t^n */
      sync_to_full();
      std::vector<double> conv(total, 0.0);
      compute_convection(comp, conv.data());

      /* RHS = -conv + lid_forcing */
      std::vector<double> G1(total);
      for (int i = 0; i < total; i++) G1[i] = -conv[i];
      if (comp == 0) add_lid_forcing_u(G1.data());

      /* Half step: u^{1/2} = exp(dt/2*L)*u^n + dt/2*exp(dt/2*L)*G1 */
      std::vector<double> expU(total), expG1(total);
      double* u_comp = (comp == 0) ? u_int.data() :
                       (comp == 1) ? v_int.data() : w_int.data();
      apply_exp_blas(comp, u_comp, expU.data(), true);
      apply_exp_blas(comp, G1.data(), expG1.data(), true);

      std::vector<double> u_half(total);
      for (int i = 0; i < total; i++)
        u_half[i] = expU[i] + 0.5 * dt * expG1[i];

      /* Store u^n, plug in u_half for G2 evaluation */
      std::vector<double> u_save(u_comp, u_comp + total);
      std::copy(u_half.begin(), u_half.end(), u_comp);
      sync_to_full();

      /* G2: evaluate convection at t^{n+1/2} */
      std::vector<double> conv2(total, 0.0);
      compute_convection(comp, conv2.data());
      std::vector<double> G2(total);
      for (int i = 0; i < total; i++) G2[i] = -conv2[i];
      if (comp == 0) add_lid_forcing_u(G2.data());

      /* Full step: u* = exp(dt*L)*u^n + dt*exp(dt/2*L)*G2 */
      std::copy(u_save.begin(), u_save.end(), u_comp);
      std::vector<double> expU_full(total), expG2(total);
      apply_exp_blas(comp, u_comp, expU_full.data(), false);
      apply_exp_blas(comp, G2.data(), expG2.data(), true);

      for (int i = 0; i < total; i++)
        u_comp[i] = expU_full[i] + dt * expG2[i];
    }

    /* --- Pressure Poisson solve --- */
    sync_to_full();
    std::vector<double> div(nx * ny * nz);
    compute_divergence(div.data());

    for (int i = 0; i < nx * ny * nz; i++) div[i] /= dt;

    std::vector<double> p_corr(nx * ny * nz, 0.0);
    solve_full_blas(div.data(), p_corr.data());

    /* --- Velocity correction: u = u* - dt * grad(p) --- */
    for (int i = 0; i < ni[0]; i++)
      for (int j = 0; j < nj[0]; j++)
        for (int k = 0; k < nk[0]; k++) {
          double dpdx = (p_corr[(i+1)*ny*nz + j*nz + k]
                       - p_corr[i*ny*nz + j*nz + k]) / dx;
          u_int[i*nj[0]*nk[0] + j*nk[0] + k] -= dt * dpdx;
        }

    for (int i = 0; i < ni[1]; i++)
      for (int j = 0; j < nj[1]; j++)
        for (int k = 0; k < nk[1]; k++) {
          double dpdy = (p_corr[i*ny*nz + (j+1)*nz + k]
                       - p_corr[i*ny*nz + j*nz + k]) / dy;
          v_int[i*nj[1]*nk[1] + j*nk[1] + k] -= dt * dpdy;
        }

    for (int i = 0; i < ni[2]; i++)
      for (int j = 0; j < nj[2]; j++)
        for (int k = 0; k < nk[2]; k++) {
          double dpdz = (p_corr[i*ny*nz + j*nz + (k+1)]
                       - p_corr[i*ny*nz + j*nz + k]) / dz;
          w_int[i*nj[2]*nk[2] + j*nk[2] + k] -= dt * dpdz;
        }

    for (int i = 0; i < nx * ny * nz; i++)
      p_full[i] += p_corr[i];

    time += dt;
    step_count++;
  }
};

#ifdef DLRA_WITH_FFTW
#include "fom_fft.h"
static FOMSolverFFT::Scheme parse_fft_scheme(const std::string& s);
#endif

/*============================================================================
 * Benchmark 1: Ghia comparison
 *
 * Run FOM to near-steady-state, extract centerline profiles,
 * compare against Ghia et al. (1982).
 *============================================================================*/
void benchmark_ghia(int N, int Re) {
  printf("================================================================\n");
  printf("  Ghia Benchmark: N=%d, Re=%d\n", N, Re);
  printf("================================================================\n");

  double L = 1.0;
  double h = L / N;
  double U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);

  /* Estimate steps to reach steady state */
  double T_steady = 10.0 * L / U_lid;  /* ~10 flow-through times */
  if (Re >= 1000) T_steady = 30.0;     /* higher Re needs longer */
  int n_steps = (int)(T_steady / dt) + 1;

  printf("  Grid: %d^3, nu=%.4e, dt=%.4e\n", N, nu, dt);
  printf("  Target T=%.1f, n_steps=%d\n", T_steady, n_steps);

  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);

  Timer timer;
  timer.tic();

  double ke_prev = 0.0;
  int converged_step = n_steps;
  for (int step = 0; step < n_steps; step++) {
    fom.step();

    /* Check convergence every 100 steps */
    if ((step + 1) % 100 == 0 || step == n_steps - 1) {
      double ke = fom.kinetic_energy();
      double maxdiv = fom.max_divergence();
      double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;

      printf("  step %5d/%d: t=%.3f, KE=%.6e, dKE/KE=%.2e, max|div|=%.2e\n",
             step + 1, n_steps, fom.time, ke, dke, maxdiv);

      if (dke < 1e-6 && step > 100) {
        printf("  ** Converged at step %d (dKE/KE < 1e-6)\n", step + 1);
        converged_step = step + 1;
        break;
      }
      ke_prev = ke;
    }
  }

  double wall_time = timer.toc();
  printf("  Wall time: %.2f s (%d steps, %.4f ms/step)\n",
         wall_time, converged_step, 1000.0 * wall_time / converged_step);

  /* Extract centerline profiles */
  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);

  if (!u_ref || !v_ref) {
    printf("  WARNING: No Ghia data for Re=%d, skipping comparison.\n", Re);
    return;
  }

  std::vector<double> u_profile(Ghia::n_pts), w_profile(Ghia::n_pts);
  fom.extract_u_centerline(u_profile.data(), Ghia::n_pts, Ghia::y_coords);
  fom.extract_w_centerline(w_profile.data(), Ghia::n_pts, Ghia::x_coords);

  /* Print comparison:
   * Ghia y → our z (lid direction), Ghia u → our u, Ghia v → our w */
  printf("\n  u(z) along x=0.5 centerline (Ghia y → our z):\n");
  printf("  %8s %12s %12s %12s\n", "z/L", "FOM", "Ghia", "Error");
  printf("  %8s %12s %12s %12s\n", "----", "---", "----", "-----");
  double u_l2_err = 0.0, u_l2_ref = 0.0;
  for (int i = 0; i < Ghia::n_pts; i++) {
    double err = u_profile[i] - u_ref[i];
    printf("  %8.4f %12.5f %12.5f %12.5f\n",
           Ghia::y_coords[i], u_profile[i], u_ref[i], err);
    u_l2_err += err * err;
    u_l2_ref += u_ref[i] * u_ref[i];
  }
  double u_rel_err = std::sqrt(u_l2_err / (u_l2_ref + 1e-30));
  printf("  L2 relative error (u): %.4e\n", u_rel_err);

  printf("\n  w(x) along z=0.5 centerline (Ghia v → our w):\n");
  printf("  %8s %12s %12s %12s\n", "x/L", "FOM", "Ghia", "Error");
  printf("  %8s %12s %12s %12s\n", "----", "---", "----", "-----");
  double w_l2_err = 0.0, w_l2_ref = 0.0;
  for (int i = 0; i < Ghia::n_pts; i++) {
    double err = w_profile[i] - v_ref[i];
    printf("  %8.4f %12.5f %12.5f %12.5f\n",
           Ghia::x_coords[i], w_profile[i], v_ref[i], err);
    w_l2_err += err * err;
    w_l2_ref += v_ref[i] * v_ref[i];
  }
  double w_rel_err = std::sqrt(w_l2_err / (w_l2_ref + 1e-30));
  printf("  L2 relative error (w): %.4e\n\n", w_rel_err);
}

/*============================================================================
 * Benchmark 2: DLRA vs FOM accuracy comparison
 *============================================================================*/
void benchmark_dlra_vs_fom(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  DLRA vs FOM (Tucker-native PISO): N=%d, Re=%d, rank=%d\n",
         N, Re, r);
  printf("================================================================\n");

  double L = 1.0;
  double h = L / N;
  double U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);

  double T_final = 2.0;
  int n_steps = (int)(T_final / dt) + 1;
  int r_use = std::min(r, N - 2);

  printf("  Grid: %d^3, nu=%.4e, dt=%.4e, T=%.1f, steps=%d, r=%d\n",
         N, nu, dt, T_final, n_steps, r_use);

  /* --- FOM solve --- */
  printf("\n  Running FOM...\n");
  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);

  Timer timer;
  timer.tic();
  for (int step = 0; step < n_steps; step++) {
    fom.step();
    if ((step + 1) % 200 == 0)
      printf("    FOM step %d/%d, KE=%.6e\n",
             step + 1, n_steps, fom.kinetic_energy());
  }
  double fom_time = timer.toc();
  double fom_ke = fom.kinetic_energy();
  double fom_div = fom.max_divergence();
  printf("  FOM done: %.2f s, KE=%.6e, max|div|=%.2e\n",
         fom_time, fom_ke, fom_div);

  /* --- DLRA solve (Tucker-native PISO) --- */
  printf("\n  Running DLRA Tucker-native PISO (rank %d)...\n", r_use);
  srand(dlra_init_seed());
  DLRAMomentum dlra;
  /* Realization toggle: DLRA_USE_PHI_FUNS=1 -> elegant lucky-Krylov (i);
     unset/0 -> dense-exp Lawson midpoint (ii, default). */
  if (const char* up = std::getenv("DLRA_USE_PHI_FUNS"))
    dlra.use_phi_functions = (std::atoi(up) != 0);
  if (const char* kd = std::getenv("DLRA_KRYLOV_DEPTH"))
    dlra.krylov_depth = std::atoi(kd);
  /* Scheme toggle: DLRA_PERK2_MIDPOINT=1 -> exponential-midpoint phi_1-only
     PERK2 on the V-DEIM path (scheme-decision comparison vs strict two-phi). */
  if (const char* mp = std::getenv("DLRA_PERK2_MIDPOINT"))
    dlra.use_midpoint_phi = (std::atoi(mp) != 0);
  if (const char* fz = std::getenv("DLRA_PERK2_FREEZE_PROJ"))
    for (int c = 0; c < 3; c++)
      dlra.perk[c].freeze_stage2_projector = (std::atoi(fz) != 0);
  printf("  momentum realization: %s (krylov_depth=%d)\n",
         dlra.use_midpoint_phi ? "phi-Krylov midpoint (phi1-only)"
         : dlra.use_phi_functions ? "phi-Krylov (lucky-Krylov)" : "Lawson dense-exp",
         dlra.krylov_depth);
  dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
  dlra.pv_coupling.set_piso();

  timer.tic();
  for (int step = 0; step < n_steps; step++) {
    dlra.step_piso_tucker();
    if ((step + 1) % 100 == 0)
      printf("    DLRA step %d/%d, KE=%.4e, div=%.2e\n",
             step + 1, n_steps,
             0.5 * dlra.Y[0].frobenius_norm() * dlra.Y[0].frobenius_norm()
                   * h * h * h,
             dlra.pv_coupling.last_div_norm);
  }
  double dlra_time = timer.toc();

  /* Compare: expand DLRA to full and compute errors */
  double err_u = 0.0, norm_u = 0.0;
  double err_v = 0.0, norm_v = 0.0;
  double err_w = 0.0, norm_w = 0.0;

  {
    std::vector<double> dlra_f(fom.ni[0]*fom.nj[0]*fom.nk[0]);
    dlra.Y[0].to_full(dlra_f.data());
    for (size_t i = 0; i < dlra_f.size(); i++) {
      double d = dlra_f[i] - fom.u_int[i];
      err_u += d * d;
      norm_u += fom.u_int[i] * fom.u_int[i];
    }
  }
  {
    std::vector<double> dlra_f(fom.ni[1]*fom.nj[1]*fom.nk[1]);
    dlra.Y[1].to_full(dlra_f.data());
    for (size_t i = 0; i < dlra_f.size(); i++) {
      double d = dlra_f[i] - fom.v_int[i];
      err_v += d * d;
      norm_v += fom.v_int[i] * fom.v_int[i];
    }
  }
  {
    std::vector<double> dlra_f(fom.ni[2]*fom.nj[2]*fom.nk[2]);
    dlra.Y[2].to_full(dlra_f.data());
    for (size_t i = 0; i < dlra_f.size(); i++) {
      double d = dlra_f[i] - fom.w_int[i];
      err_w += d * d;
      norm_w += fom.w_int[i] * fom.w_int[i];
    }
  }

  /* Compute DLRA kinetic energy */
  double dlra_ke = 0.0;
  double dV = h * h * h;
  for (int c = 0; c < 3; c++) {
    double fn = dlra.Y[c].frobenius_norm();
    dlra_ke += 0.5 * fn * fn * dV;
  }

  printf("\n  Results (T=%.1f):\n", T_final);
  printf("  %-20s %12s %12s\n", "", "FOM", "DLRA");
  printf("  %-20s %12.2f %12.2f\n", "Wall time (s)", fom_time, dlra_time);
  printf("  %-20s %12.6e %12.6e\n", "KE", fom_ke, dlra_ke);
  printf("  %-20s %12s %12.4e\n", "||u-u_fom||/||u||", "---",
         std::sqrt(err_u / (norm_u + 1e-30)));
  printf("  %-20s %12s %12.4e\n", "||v-v_fom||/||v||", "---",
         std::sqrt(err_v / (norm_v + 1e-30)));
  printf("  %-20s %12s %12.4e\n", "||w-w_fom||/||w||", "---",
         std::sqrt(err_w / (norm_w + 1e-30)));
  printf("  %-20s %12.2e %12.2e\n", "max|div|",
         fom_div, dlra.pv_coupling.last_div_norm);
  printf("  %-20s %12.1f %12.1f\n", "Speedup", 1.0,
         fom_time / (dlra_time + 1e-30));
  printf("\n");
}

/*============================================================================
 * Benchmark 5: Exponential sum accuracy at different grid sizes
 *============================================================================*/
void benchmark_expsum(int N) {
  printf("================================================================\n");
  printf("  Exponential Sum Accuracy: N=%d\n", N);
  printf("================================================================\n");

  double L = 1.0, h = L / N;

  /* Compute eigenvalue range */
  double lam_min = 2.0 * (1.0 - std::cos(M_PI / N)) / (h * h);
  double lam_max = 2.0 * (1.0 - std::cos(M_PI * (N-1) / N)) / (h * h);
  double sigma_min = 3.0 * lam_min;
  double sigma_max = 3.0 * lam_max;
  double kappa = sigma_max / sigma_min;

  printf("  h=%.4e, lam_min=%.4e, lam_max=%.4e\n", h, lam_min, lam_max);
  printf("  sigma range: [%.4e, %.4e], kappa=%.1f\n",
         sigma_min, sigma_max, kappa);

  for (int L_terms : {10, 20, 30, 40, 50}) {
    ExpSumQuadrature quad;
    quad.compute(sigma_min, sigma_max, L_terms);

    /* Test accuracy at multiple sigma values */
    double max_err = 0.0;
    int n_test = 100;
    for (int i = 0; i < n_test; i++) {
      double sigma = sigma_min + (sigma_max - sigma_min) * i / (n_test - 1);
      double exact = 1.0 / sigma;
      double approx = 0.0;
      for (int l = 0; l < L_terms; l++)
        approx += quad.weights[l] * std::exp(-quad.alphas[l] * sigma);
      double err = std::abs(approx - exact) / exact;
      max_err = std::max(max_err, err);
    }
    printf("  L=%2d: max relative error = %.4e\n", L_terms, max_err);
  }
  printf("\n");
}

/*============================================================================
 * Benchmark 6: Scaling (time per step)
 *============================================================================*/
void benchmark_scaling(int r) {
  printf("================================================================\n");
  printf("  Scaling Benchmark (Tucker-native): rank=%d\n", r);
  printf("================================================================\n");

  printf("  %6s %12s %12s %12s %12s %9s %9s  %8s %8s\n",
         "N", "FOM (ms)", "PERK2 (ms)", "PISO (ms)", "DLRA-TS(ms)",
         "Spd(PI)", "Spd(TS)", "FOM(KB)", "DLRA(KB)");

  int max_n = 128;
  if (const char* e = std::getenv("DLRA_SCALING_MAXN")) max_n = std::atoi(e);
  for (int N : {16, 32, 48, 64, 96, 128}) {
    if (N > max_n) break;
    double L = 1.0, h = L / N;
    double Re = 100.0, U_lid = 1.0, nu = U_lid / Re;
    double dt = cavity_dt(h, nu);
    int n_warmup = 3, n_measure = (N >= 96) ? 5 : 10;
    int r_use = std::min(r, N-2);

    /* Adaptive exp-sum terms: more for finer grids */
    int L_poisson = (N >= 128) ? 50 : 30;

    /* --- FOM timing --- */
    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    for (int s = 0; s < n_warmup; s++) fom.step();
    Timer timer;
    timer.tic();
    for (int s = 0; s < n_measure; s++) fom.step();
    double fom_ms = timer.toc() * 1000.0 / n_measure;

    /* --- Tucker-native PERK2 only (no pressure) --- */
    srand(dlra_init_seed());
    DLRAMomentum dlra_p2;
    dlra_p2.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    for (int s = 0; s < n_warmup; s++) dlra_p2.step_perk2_deim_tucker();
    timer.tic();
    for (int s = 0; s < n_measure; s++) dlra_p2.step_perk2_deim_tucker();
    double perk2_ms = timer.toc() * 1000.0 / n_measure;

    /* --- Tucker-native PISO (full pipeline) --- */
    srand(dlra_init_seed());
    DLRAMomentum dlra_pi;
    dlra_pi.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra_pi.init_pressure(PressureCorrectionSIMPLE::PISO,
                           r_use, r_use, r_use, L_poisson);
    dlra_pi.pv_coupling.set_piso();
    for (int s = 0; s < n_warmup; s++) dlra_pi.step_piso_tucker();
    timer.tic();
    for (int s = 0; s < n_measure; s++) dlra_pi.step_piso_tucker();
    double piso_ms = timer.toc() * 1000.0 / n_measure;

    /* --- DLRA-TS: V-DEIM convection + tangent-Stokes corrector
     *     (exact full-grid Poisson precond, kmax=3 — the Session-3 config) --- */
    srand(dlra_init_seed());
    DLRAMomentum dlra_ts;
    dlra_ts.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra_ts.init_pressure(PressureCorrectionSIMPLE::PISO,
                           r_use, r_use, r_use, L_poisson);
    dlra_ts.pv_coupling.set_piso();
    for (int c = 0; c < 3; c++)
      dlra_ts.perk[c].projector_kind = ProjectorKind::VDeim2r;
    dlra_ts.use_tangent_stokes        = true;
    dlra_ts.pv_coupling.ts_exact_precond = true;
    if (const char* e = std::getenv("DLRA_TS_EXACTPRE")) { dlra_ts.pv_coupling.ts_exact_precond = std::atoi(e) != 0; dlra_ts.pv_coupling.ts_precond_auto = false; }
    if (const char* e = std::getenv("DLRA_TS_PRECOND_EPS")) dlra_ts.pv_coupling.ts_precond_eps = std::atof(e);
    if (const char* e = std::getenv("DLRA_TS_PRECOND_L"))   dlra_ts.pv_coupling.ts_precond_L   = std::atoi(e);
    if (const char* e = std::getenv("DLRA_TS_PRECOND_IR"))  dlra_ts.pv_coupling.ts_precond_ir  = std::atoi(e);
    if (const char* e = std::getenv("DLRA_TS_PRECOND_RP"))  dlra_ts.pv_coupling.ts_precond_rp  = std::atoi(e);
    dlra_ts.pv_coupling.ts_fastproj   = true;   /* P1 complement projection (bit-equal, ~50x cheaper proj) */
    if (std::getenv("DLRA_TS_RANDHOSVD")) dlra_ts.pv_coupling.ts_randhosvd = true;  /* P5 opt-in */
    dlra_ts.pv_coupling.ts_kmax       = 3;
    dlra_ts.pv_coupling.ts_rpre       = 4 * r_use;
    dlra_ts.pv_coupling.ts_rwork      = 2 * r_use;
    dlra_ts.pv_coupling.ts_eps        = 1e-6;
    if (const char* e = std::getenv("DLRA_TS_KMAX"))
      dlra_ts.pv_coupling.ts_kmax = std::atoi(e);
    for (int s = 0; s < n_warmup; s++) dlra_ts.step_piso_tucker();
    timer.tic();
    for (int s = 0; s < n_measure; s++) dlra_ts.step_piso_tucker();
    double ts_ms = timer.toc() * 1000.0 / n_measure;

    /* --- Memory usage --- */
    double fom_mem_kb = 4.0 * N * N * N * 8.0 / 1024.0;
    double dlra_mem_kb = 3.0 * (r_use*r_use*r_use
                         + N*r_use + N*r_use + N*r_use) * 8.0 / 1024.0;

    printf("  %6d %12.2f %12.2f %12.2f %12.2f %8.1fx %8.1fx  %8.1f %8.1f\n",
           N, fom_ms, perk2_ms, piso_ms, ts_ms,
           fom_ms / piso_ms, fom_ms / ts_ms,
           fom_mem_kb, dlra_mem_kb);
  }
  printf("\n");
}

/*============================================================================
 * Benchmark 6b: Fair Scaling (FOM vs FOM_optimized vs DLRA)
 *
 * Three-way comparison to separate algorithmic from implementation speedup:
 *   FOM:           hand-coded loops (original)
 *   FOM_optimized: same algorithm, BLAS dgemm for diffusion + Poisson DCT
 *   DLRA (PISO):   Tucker-native DEIM with low-rank Poisson
 *
 * Also verifies that FOM and FOM_optimized produce identical solutions.
 *============================================================================*/
void benchmark_scaling_fair(int r) {
  printf("================================================================\n");
  printf("  Fair Scaling Benchmark: rank=%d\n", r);
  printf("  FOM (hand-coded) vs FOM_opt (BLAS) vs DLRA (Tucker-native)\n");
  printf("================================================================\n");

  /* --- Verify FOM and FOM_opt produce same solution --- */
  {
    int N = 16;
    double L = 1.0, h = L / N;
    double Re = 100.0, U_lid = 1.0, nu_val = U_lid / Re;
    double dt = cavity_dt(h, nu_val);
    int n_steps = 20;

    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu_val, dt, U_lid);

    FOMSolverOptimized fom_opt;
    fom_opt.init(N, N, N, h, h, h, nu_val, dt, U_lid);

    for (int s = 0; s < n_steps; s++) {
      fom.step();
      fom_opt.step();
    }

    /* Compare solutions */
    double err = 0.0, norm = 0.0;
    for (size_t i = 0; i < fom.u_int.size(); i++) {
      double d = fom.u_int[i] - fom_opt.u_int[i];
      err += d * d;
      norm += fom.u_int[i] * fom.u_int[i];
    }
    double rel_err = std::sqrt(err / (norm + 1e-30));
    printf("\n  Verification (N=%d, %d steps): ||u_fom - u_opt||/||u_fom|| = %.2e",
           N, n_steps, rel_err);
    if (rel_err < 1e-10)
      printf("  [PASS]\n\n");
    else
      printf("  [FAIL — solutions differ!]\n\n");
  }

  /* --- Scaling comparison --- */
  printf("  %6s %12s %12s %12s %10s %10s %10s\n",
         "N", "FOM (ms)", "FOM_opt(ms)", "PISO (ms)",
         "opt/FOM", "PISO/FOM", "PISO/opt");

  for (int N : {16, 32, 48, 64, 96, 128}) {
    double L = 1.0, h = L / N;
    double Re = 100.0, U_lid = 1.0, nu_val = U_lid / Re;
    double dt = cavity_dt(h, nu_val);
    int n_warmup = 3, n_measure = (N >= 96) ? 5 : 10;
    int r_use = std::min(r, N - 2);
    int L_poisson = (N >= 128) ? 50 : 30;

    /* --- FOM (hand-coded) --- */
    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu_val, dt, U_lid);
    for (int s = 0; s < n_warmup; s++) fom.step();
    Timer timer;
    timer.tic();
    for (int s = 0; s < n_measure; s++) fom.step();
    double fom_ms = timer.toc() * 1000.0 / n_measure;

    /* --- FOM_optimized (BLAS) --- */
    FOMSolverOptimized fom_opt;
    fom_opt.init(N, N, N, h, h, h, nu_val, dt, U_lid);
    for (int s = 0; s < n_warmup; s++) fom_opt.step();
    timer.tic();
    for (int s = 0; s < n_measure; s++) fom_opt.step();
    double opt_ms = timer.toc() * 1000.0 / n_measure;

    /* --- DLRA Tucker-native PISO --- */
    srand(dlra_init_seed());
    DLRAMomentum dlra;
    /* Toggle momentum backbone: DLRA_USE_PHI_FUNS=1 -> phi_1-Krylov (ETD),
     * unset/0 -> dense-exp Lawson midpoint (default). Lets this scaling sweep
     * produce both integrator variants for the paper timing comparison. */
    if (const char* up = std::getenv("DLRA_USE_PHI_FUNS"))
      dlra.use_phi_functions = (std::atoi(up) != 0);
    if (const char* mp = std::getenv("DLRA_PERK2_MIDPOINT"))
      dlra.use_midpoint_phi = (std::atoi(mp) != 0);
    if (const char* fz = std::getenv("DLRA_PERK2_FREEZE_PROJ"))
      for (int c = 0; c < 3; c++)
        dlra.perk[c].freeze_stage2_projector = (std::atoi(fz) != 0);
    dlra.init(N, N, N, h, h, h, nu_val, dt,
              r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO,
                        r_use, r_use, r_use, L_poisson);
    dlra.pv_coupling.set_piso();
    for (int s = 0; s < n_warmup; s++) dlra.step_piso_tucker();
    timer.tic();
    for (int s = 0; s < n_measure; s++) dlra.step_piso_tucker();
    double piso_ms = timer.toc() * 1000.0 / n_measure;

    printf("  %6d %12.2f %12.2f %12.2f %9.1fx %9.1fx %9.1fx\n",
           N, fom_ms, opt_ms, piso_ms,
           fom_ms / opt_ms,
           fom_ms / piso_ms,
           opt_ms / piso_ms);
  }
  printf("\n  Column guide:\n");
  printf("    opt/FOM   = BLAS speedup (implementation, not algorithmic)\n");
  printf("    PISO/FOM  = total speedup (inflated by implementation gap)\n");
  printf("    PISO/opt  = genuine algorithmic speedup of DLRA over FOM\n");
  printf("\n");
}

/*============================================================================
 * Benchmark 7: SIMPLE/PISO convergence study
 *
 * Compares pressure-velocity coupling algorithms using Tucker-native DEIM:
 *   - SIMPLE with varying outer iterations (1, 2, 3) and relaxation
 *   - PISO (2 corrector steps, no outer iterations)
 *
 * Metrics: divergence norm, kinetic energy, pressure correction norm, timing.
 *============================================================================*/
void benchmark_simple_piso(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  SIMPLE/PISO Convergence Study: N=%d, Re=%d, r=%d\n", N, Re, r);
  printf("================================================================\n");

  double L_box = 1.0, h = L_box / N;
  double U_lid = 1.0, nu_val = U_lid / Re;
  double dt = cavity_dt(h, nu_val);
  int r_use = std::min(r, N-2);
  int n_steps = 200;
  int L_exp = 30;

  struct Config {
    const char* name;
    PressureCorrectionSIMPLE::Algorithm alg;
    double alpha_p, alpha_u;
    int n_outer;
  };

  Config configs[] = {
    {"SIMPLE(1,0.3)", PressureCorrectionSIMPLE::SIMPLE, 0.3, 0.7, 1},
    {"SIMPLE(2,0.3)", PressureCorrectionSIMPLE::SIMPLE, 0.3, 0.7, 2},
    {"SIMPLE(3,0.3)", PressureCorrectionSIMPLE::SIMPLE, 0.3, 0.7, 3},
    {"SIMPLE(2,0.5)", PressureCorrectionSIMPLE::SIMPLE, 0.5, 0.8, 2},
    {"PISO",          PressureCorrectionSIMPLE::PISO,   1.0, 1.0, 1},
  };
  int n_configs = 5;

  printf("\n  Running %d steps (dt=%.4e, T=%.4e)...\n\n", n_steps, dt, n_steps*dt);
  printf("  %-16s %8s %10s %10s %10s %10s %10s\n",
         "Method", "ms/step", "||div||", "||p'||",
         "KE_u", "KE_w", "||u||");

  for (int ci = 0; ci < n_configs; ci++) {
    const Config& cfg = configs[ci];

    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu_val, dt,
              r_use, r_use, r_use, U_lid);
    dlra.init_pressure(cfg.alg, r_use, r_use, r_use, L_exp);

    if (cfg.alg == PressureCorrectionSIMPLE::SIMPLE)
      dlra.pv_coupling.set_simple(cfg.alpha_p, cfg.alpha_u, cfg.n_outer);
    else
      dlra.pv_coupling.set_piso();

    Timer timer;
    timer.tic();
    bool diverged = false;
    for (int s = 0; s < n_steps; s++) {
      dlra.step_simple_tucker();
      /* Check for blow-up */
      double norm = dlra.Y[0].frobenius_norm();
      if (std::isnan(norm) || norm > 1e6) {
        diverged = true;
        break;
      }
    }
    double ms_per_step = timer.toc() * 1000.0 / n_steps;

    if (diverged) {
      printf("  %-16s %8.1f  DIVERGED\n", cfg.name, ms_per_step);
      continue;
    }

    /* Compute kinetic energy from Tucker tensors */
    /* KE_u = 0.5 * ||u||² * dV, KE_w = 0.5 * ||w||² * dV */
    double dV = h * h * h;
    double fn_u = dlra.Y[0].frobenius_norm();
    double fn_w = dlra.Y[2].frobenius_norm();
    double ke_u = 0.5 * fn_u * fn_u * dV;
    double ke_w = 0.5 * fn_w * fn_w * dV;
    double norm_u = dlra.Y[0].frobenius_norm();

    printf("  %-16s %8.1f %10.2e %10.2e %10.4e %10.4e %10.4e\n",
           cfg.name, ms_per_step,
           dlra.pv_coupling.last_div_norm,
           dlra.pv_coupling.last_pcorr_norm,
           ke_u, ke_w, norm_u);
  }

  /* ─── Convergence history for best SIMPLE vs PISO ─── */
  printf("\n  Convergence history (SIMPLE(2,0.3) vs PISO):\n");
  printf("  %6s  %10s %10s  %10s %10s  %10s %10s\n",
         "step", "div_SIM", "div_PISO",
         "KE_SIM", "KE_PISO", "||u||_SIM", "||u||_PISO");

  srand(dlra_init_seed());
  DLRAMomentum dlra_sim;
  dlra_sim.init(N, N, N, h, h, h, nu_val, dt,
                r_use, r_use, r_use, U_lid);
  dlra_sim.init_pressure(PressureCorrectionSIMPLE::SIMPLE,
                          r_use, r_use, r_use, L_exp);
  dlra_sim.pv_coupling.set_simple(0.3, 0.7, 2);

  srand(dlra_init_seed());
  DLRAMomentum dlra_piso;
  dlra_piso.init(N, N, N, h, h, h, nu_val, dt,
                  r_use, r_use, r_use, U_lid);
  dlra_piso.init_pressure(PressureCorrectionSIMPLE::PISO,
                            r_use, r_use, r_use, L_exp);

  double dV2 = h * h * h;
  int print_every = n_steps / 10;
  if (print_every < 1) print_every = 1;

  for (int s = 0; s < n_steps; s++) {
    dlra_sim.step_simple_tucker();
    dlra_piso.step_simple_tucker();

    if ((s + 1) % print_every == 0 || s == 0) {
      double fns_u = dlra_sim.Y[0].frobenius_norm();
      double fns_w = dlra_sim.Y[2].frobenius_norm();
      double ke_sim = 0.5 * (fns_u * fns_u + fns_w * fns_w) * dV2;
      double fnp_u = dlra_piso.Y[0].frobenius_norm();
      double fnp_w = dlra_piso.Y[2].frobenius_norm();
      double ke_piso = 0.5 * (fnp_u * fnp_u + fnp_w * fnp_w) * dV2;

      printf("  %6d  %10.2e %10.2e  %10.4e %10.4e  %10.4e %10.4e\n",
             s + 1,
             dlra_sim.pv_coupling.last_div_norm,
             dlra_piso.pv_coupling.last_div_norm,
             ke_sim, ke_piso,
             dlra_sim.Y[0].frobenius_norm(),
             dlra_piso.Y[0].frobenius_norm());
    }
  }

  /* Compare final velocity profiles */
  printf("\n  Final comparison (step %d):\n", n_steps);
  for (int comp = 0; comp < 3; comp++) {
    const char* names[] = {"u", "v", "w"};
    int nc[3][3] = {{N-1,N,N},{N,N-1,N},{N,N,N-1}};
    int total = nc[comp][0] * nc[comp][1] * nc[comp][2];
    std::vector<double> f_sim(total), f_piso(total);
    dlra_sim.Y[comp].to_full(f_sim.data());
    dlra_piso.Y[comp].to_full(f_piso.data());

    double diff = 0.0, norm = 0.0;
    for (int i = 0; i < total; i++) {
      double d = f_sim[i] - f_piso[i];
      diff += d * d;
      norm += f_sim[i] * f_sim[i];
    }
    printf("  ||%s_SIM - %s_PISO|| / ||%s_SIM|| = %.4e\n",
           names[comp], names[comp], names[comp],
           std::sqrt(diff / (norm + 1e-30)));
  }
  printf("\n");
}


/*============================================================================
 * Benchmark 9: Rank sweep — DLRA accuracy vs FOM at varying ranks
 *
 * Runs FOM once, then DLRA Tucker-native PISO at r = 2,4,6,8 and compares.
 * Reports velocity error, KE error, divergence, timing, and best rank-r error.
 *============================================================================*/
void benchmark_rank_sweep(int N, int Re) {
  printf("================================================================\n");
  printf("  Rank Sweep Study: N=%d, Re=%d\n", N, Re);
  printf("================================================================\n");

  double L = 1.0;
  double h = L / N;
  double U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);

  /* DLRA_DT_SCALE multiplies the CFL-derived step (default 1).  The Re=1000
   * sweeps at N=64 and N=96 stop improving above r=16 at a floor that falls
   * roughly with the square of the step size, but the CFL rule locks dt to h,
   * so only a dt-only refinement at fixed N can tell a temporal floor from a
   * spatial one.  The FOM below is run at the same scaled step, so the
   * comparison stays same-grid, same-dt. */
  double dt_scale = 1.0;
  if (const char* ds = std::getenv("DLRA_DT_SCALE")) {
    dt_scale = std::atof(ds);
    if (!(dt_scale > 0.0)) {
      printf("  DLRA_DT_SCALE='%s' is not a positive number — aborting.\n", ds);
      return;
    }
    dt *= dt_scale;
  }

  double T_final = 2.0;
  int n_steps = (int)(T_final / dt) + 1;

  printf("  Grid: %d^3, nu=%.4e, dt=%.4e, T=%.1f, steps=%d\n",
         N, nu, dt, T_final, n_steps);
  if (dt_scale != 1.0)
    printf("  dt scaled by DLRA_DT_SCALE=%g relative to the CFL rule\n", dt_scale);
  printf("\n");

  /* --- Reference, run once.  Default: the FOM (FOMSolver: Lawson midpoint +
   * non-incremental Chorin projection).  DLRA_REF=fft:<lawson|etd2|midpoint>:
   * <inc|noninc> uses the spectral FOM with the chosen integrator and pressure
   * splitting instead; fft:etd2:inc is the full-rank limit of the DLRA's own
   * scheme (strict ETD2 + incremental PISO), so the error against it is the
   * low-rank error alone, while the default FOM differs from the DLRA at
   * full rank by the first-order splitting difference (2026-09-24). --- */
  std::string ref = "fom";
  if (const char* e = std::getenv("DLRA_REF")) ref = e;
  printf("  Running reference (%s)...\n", ref.c_str());
  Timer timer;
  std::vector<double> fom_u, fom_v, fom_w;
  double fom_time = 0.0, fom_ke = 0.0, fom_div = 0.0;
  auto store_ref = [&](FOMSolver& f) {
    fom_u = f.u_int; fom_v = f.v_int; fom_w = f.w_int;
    fom_ke = f.kinetic_energy();
    fom_div = f.max_divergence();
  };
  if (ref == "fom") {
    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    timer.tic();
    for (int step = 0; step < n_steps; step++) fom.step();
    fom_time = timer.toc();
    store_ref(fom);
  }
#ifdef DLRA_WITH_FFTW
  else if (ref.rfind("fft:", 0) == 0) {
    std::string rest = ref.substr(4);
    std::string sch = rest.substr(0, rest.find(':'));
    bool inc = rest.find(":inc") != std::string::npos;
    FOMSolverFFT fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid, parse_fft_scheme(sch), inc);
    printf("  spectral FOM: scheme=%s, %s pressure\n",
           FOMSolverFFT::scheme_name(fom.scheme),
           inc ? "incremental" : "non-incremental");
    timer.tic();
    for (int step = 0; step < n_steps; step++) fom.step();
    fom_time = timer.toc();
    store_ref(fom);
  }
#endif
  else {
    printf("  DLRA_REF='%s' not recognised (or FFT support not built) -- aborting.\n",
           ref.c_str());
    return;
  }
  printf("  FOM done: %.2f s, KE=%.6e, max|div|=%.2e\n\n", fom_time, fom_ke, fom_div);
  int tot_u = (int)fom_u.size(), tot_v = (int)fom_v.size(), tot_w = (int)fom_w.size();

  /* Compute best rank-r errors from SVD of FOM solution */
  /* (Using HOSVD on FOM tensors reshaped as (N-1)xNxN etc.) */

  /* --- Rank sweep --- */
  printf("  %4s %10s %10s %10s %10s %10s %10s %10s\n",
         "r", "err_u", "err_v", "err_w", "KE_err%", "max|div|", "time(s)", "|divu*|_F");
  printf("  %4s %10s %10s %10s %10s %10s %10s %10s\n",
         "----", "----------", "----------", "----------",
         "----------", "----------", "----------", "----------");

  /* Rank list.  The default {2,4,6,8} was chosen when r=8 was believed
   * sufficient; at Re=1000 it is not (Track B: the truncation error in u grows
   * with refinement at fixed r=8), so the interesting range now runs above 8.
   * DLRA_RANKS overrides with a comma-separated list. */
  std::vector<int> rank_list = {2, 4, 6, 8};
  if (const char* rl = std::getenv("DLRA_RANKS")) {
    rank_list.clear();
    for (const char* p = rl; *p; ) {
      int v = std::atoi(p);
      if (v > 0) rank_list.push_back(v);
      while (*p && *p != ',') p++;
      if (*p == ',') p++;
    }
    if (rank_list.empty()) {
      printf("  DLRA_RANKS='%s' parsed to an empty list — aborting.\n", rl);
      return;
    }
    printf("  Rank list from DLRA_RANKS:");
    for (int r : rank_list) printf(" %d", r);
    printf("\n\n");
  }

  for (int r : rank_list) {
    int r_use = std::min(r, N - 2);

    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();

    timer.tic();
    bool diverged = false;
    for (int step = 0; step < n_steps; step++) {
      dlra.step_piso_tucker();
      /* Check for blow-up */
      double norm = dlra.Y[0].frobenius_norm();
      if (std::isnan(norm) || norm > 1e6) {
        printf("  %4d   *** DIVERGED at step %d ***\n", r_use, step);
        diverged = true;
        break;
      }
    }
    double dlra_time = timer.toc();

    if (diverged) continue;

    /* Compute errors vs FOM */
    double err_u = 0.0, norm_u = 0.0;
    {
      std::vector<double> dlra_f(tot_u);
      dlra.Y[0].to_full(dlra_f.data());
      for (int i = 0; i < tot_u; i++) {
        double d = dlra_f[i] - fom_u[i];
        err_u += d * d;
        norm_u += fom_u[i] * fom_u[i];
      }
    }
    double err_v = 0.0, norm_v = 0.0;
    {
      std::vector<double> dlra_f(tot_v);
      dlra.Y[1].to_full(dlra_f.data());
      for (int i = 0; i < tot_v; i++) {
        double d = dlra_f[i] - fom_v[i];
        err_v += d * d;
        norm_v += fom_v[i] * fom_v[i];
      }
    }
    double err_w = 0.0, norm_w = 0.0;
    {
      std::vector<double> dlra_f(tot_w);
      dlra.Y[2].to_full(dlra_f.data());
      for (int i = 0; i < tot_w; i++) {
        double d = dlra_f[i] - fom_w[i];
        err_w += d * d;
        norm_w += fom_w[i] * fom_w[i];
      }
    }

    /* DLRA kinetic energy and max|div u| through a FOMSolver shell, so both
     * use the reference's definitions (cell-centre KE; the MAC divergence of
     * the corrected field).  Until 2026-09-24 the KE column compared a
     * face-sum KE with the FOM's cell-centre one, and the div column was the
     * Frobenius norm of the last predictor divergence (last_div_norm). */
    FOMSolver shell;
    shell.init(N, N, N, h, h, h, nu, dt, U_lid);
    dlra.Y[0].to_full(shell.u_int.data());
    dlra.Y[1].to_full(shell.v_int.data());
    dlra.Y[2].to_full(shell.w_int.data());
    double dlra_ke = shell.kinetic_energy();
    double max_div = shell.max_divergence();
    double ke_err = std::abs(dlra_ke - fom_ke) / (fom_ke + 1e-30) * 100.0;

    printf("  %4d %10.2e %10.2e %10.2e %10.3f %10.2e %10.2f %10.2e\n",
           r_use,
           std::sqrt(err_u / (norm_u + 1e-30)),
           std::sqrt(err_v / (norm_v + 1e-30)),
           std::sqrt(err_w / (norm_w + 1e-30)),
           ke_err,
           max_div,
           dlra_time,
           dlra.pv_coupling.last_div_norm);
  }
  printf("\n  FOM reference: KE=%.6e, time=%.2f s\n\n", fom_ke, fom_time);
}

/*============================================================================
 * Benchmark 10: Ghia validation with DLRA
 *
 * Runs DLRA Tucker-native PISO to near-steady-state (T=10) and compares
 * centerline profiles against Ghia et al. (1982) reference data.
 * Also runs FOM for direct comparison of both against Ghia.
 *============================================================================*/
void benchmark_ghia_dlra(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  Ghia DLRA Validation: N=%d, Re=%d, rank=%d\n", N, Re, r);
  printf("================================================================\n");

  double L = 1.0;
  double h = L / N;
  double U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  int r_use = std::min(r, N - 2);

  double T_steady = compute_steady_time(Re);
  int n_steps = (int)(T_steady / dt) + 1;

  printf("  Grid: %d^3, nu=%.4e, dt=%.4e, r=%d\n", N, nu, dt, r_use);
  printf("  Target T=%.1f, n_steps=%d\n\n", T_steady, n_steps);

  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);
  if (!u_ref || !v_ref) {
    printf("  No Ghia data for Re=%d.\n", Re);
    return;
  }

  /* --- Run FOM to steady state --- */
  printf("  Running FOM...\n");
  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  Timer timer;
  timer.tic();
  double ke_prev = 0.0;
  for (int step = 0; step < n_steps; step++) {
    fom.step();
    if ((step + 1) % 500 == 0) {
      double ke = fom.kinetic_energy();
      double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
      printf("    FOM step %d/%d, KE=%.6e, dKE/KE=%.2e\n",
             step + 1, n_steps, ke, dke);
      if (dke < 1e-6 && step > 200) {
        printf("    FOM converged at step %d\n", step + 1);
        break;
      }
      ke_prev = ke;
    }
  }
  double fom_time = timer.toc();
  printf("  FOM done: %.2f s\n\n", fom_time);

  /* --- Run DLRA to steady state --- */
  printf("  Running DLRA (Tucker-native PISO, rank %d)...\n", r_use);
  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
  dlra.pv_coupling.set_piso();

  timer.tic();
  bool diverged = false;
  for (int step = 0; step < n_steps; step++) {
    dlra.step_piso_tucker();
    double norm = dlra.Y[0].frobenius_norm();
    if (std::isnan(norm) || norm > 1e6) {
      printf("    DLRA DIVERGED at step %d\n", step);
      diverged = true;
      break;
    }
    if ((step + 1) % 500 == 0)
      printf("    DLRA step %d/%d, ||u||=%.4e, div=%.2e\n",
             step + 1, n_steps, norm, dlra.pv_coupling.last_div_norm);
  }
  double dlra_time = timer.toc();
  printf("  DLRA done: %.2f s\n\n", dlra_time);

  if (diverged) return;

  /* --- Extract centerline profiles from DLRA --- */
  /* Reconstruct DLRA velocity to full arrays for profile extraction */
  /* We reuse FOMSolver's extraction by copying DLRA data into a FOM struct */
  FOMSolver dlra_fom;
  dlra_fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  {
    std::vector<double> u_flat(dlra_fom.ni[0]*dlra_fom.nj[0]*dlra_fom.nk[0]);
    dlra.Y[0].to_full(u_flat.data());
    for (size_t i = 0; i < u_flat.size(); i++) dlra_fom.u_int[i] = u_flat[i];
  }
  {
    std::vector<double> v_flat(dlra_fom.ni[1]*dlra_fom.nj[1]*dlra_fom.nk[1]);
    dlra.Y[1].to_full(v_flat.data());
    for (size_t i = 0; i < v_flat.size(); i++) dlra_fom.v_int[i] = v_flat[i];
  }
  {
    std::vector<double> w_flat(dlra_fom.ni[2]*dlra_fom.nj[2]*dlra_fom.nk[2]);
    dlra.Y[2].to_full(w_flat.data());
    for (size_t i = 0; i < w_flat.size(); i++) dlra_fom.w_int[i] = w_flat[i];
  }

  /* Extract profiles */
  std::vector<double> u_fom(Ghia::n_pts), u_dlra(Ghia::n_pts);
  std::vector<double> w_fom(Ghia::n_pts), w_dlra(Ghia::n_pts);
  fom.extract_u_centerline(u_fom.data(), Ghia::n_pts, Ghia::y_coords);
  fom.extract_w_centerline(w_fom.data(), Ghia::n_pts, Ghia::x_coords);
  dlra_fom.extract_u_centerline(u_dlra.data(), Ghia::n_pts, Ghia::y_coords);
  dlra_fom.extract_w_centerline(w_dlra.data(), Ghia::n_pts, Ghia::x_coords);

  /* Print comparison */
  printf("  u(z) along x=0.5 centerline:\n");
  printf("  %8s %10s %10s %10s %10s %10s\n",
         "z/L", "Ghia", "FOM", "DLRA", "FOM_err", "DLRA_err");
  double u_l2_fom = 0.0, u_l2_dlra = 0.0, u_l2_ref = 0.0;
  for (int i = 0; i < Ghia::n_pts; i++) {
    double ef = u_fom[i] - u_ref[i];
    double ed = u_dlra[i] - u_ref[i];
    printf("  %8.4f %10.5f %10.5f %10.5f %10.5f %10.5f\n",
           Ghia::y_coords[i], u_ref[i], u_fom[i], u_dlra[i], ef, ed);
    u_l2_fom += ef * ef;
    u_l2_dlra += ed * ed;
    u_l2_ref += u_ref[i] * u_ref[i];
  }
  printf("  L2 relative error (u): FOM=%.4e, DLRA=%.4e\n\n",
         std::sqrt(u_l2_fom / (u_l2_ref + 1e-30)),
         std::sqrt(u_l2_dlra / (u_l2_ref + 1e-30)));

  printf("  w(x) along z=0.5 centerline:\n");
  printf("  %8s %10s %10s %10s %10s %10s\n",
         "x/L", "Ghia", "FOM", "DLRA", "FOM_err", "DLRA_err");
  double w_l2_fom = 0.0, w_l2_dlra = 0.0, w_l2_ref = 0.0;
  for (int i = 0; i < Ghia::n_pts; i++) {
    double ef = w_fom[i] - v_ref[i];
    double ed = w_dlra[i] - v_ref[i];
    printf("  %8.4f %10.5f %10.5f %10.5f %10.5f %10.5f\n",
           Ghia::x_coords[i], v_ref[i], w_fom[i], w_dlra[i], ef, ed);
    w_l2_fom += ef * ef;
    w_l2_dlra += ed * ed;
    w_l2_ref += v_ref[i] * v_ref[i];
  }
  printf("  L2 relative error (w): FOM=%.4e, DLRA=%.4e\n\n",
         std::sqrt(w_l2_fom / (w_l2_ref + 1e-30)),
         std::sqrt(w_l2_dlra / (w_l2_ref + 1e-30)));

  /* Velocity field comparison (DLRA vs FOM) */
  for (int comp = 0; comp < 3; comp++) {
    const char* names[] = {"u", "v", "w"};
    int nc[3][3] = {{N-1,N,N},{N,N-1,N},{N,N,N-1}};
    int total = nc[comp][0] * nc[comp][1] * nc[comp][2];
    std::vector<double> df(total), ff(total);
    dlra.Y[comp].to_full(df.data());
    double* fom_arr = (comp == 0) ? fom.u_int.data() :
                      (comp == 1) ? fom.v_int.data() : fom.w_int.data();
    double err = 0.0, norm = 0.0;
    for (int i = 0; i < total; i++) {
      double d = df[i] - fom_arr[i];
      err += d * d;
      norm += fom_arr[i] * fom_arr[i];
    }
    printf("  ||%s_DLRA - %s_FOM|| / ||%s_FOM|| = %.4e\n",
           names[comp], names[comp], names[comp],
           std::sqrt(err / (norm + 1e-30)));
  }
  printf("\n");
}

/*============================================================================
 * Benchmark 11: Time convergence study
 *
 * Verifies temporal order of accuracy for PERK2 by running with
 * progressively halved dt and checking Richardson convergence.
 * Uses Tucker-native PISO at a short time T to avoid turbulent divergence.
 *
 * Since no Tucker-native PERK1 exists, we verify PERK2 = O(dt²)
 * by comparing solutions at dt, dt/2, dt/4 against FOM.
 *============================================================================*/
void benchmark_time_order(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  Time Convergence Study: N=%d, Re=%d, rank=%d\n", N, Re, r);
  printf("================================================================\n");

  double L = 1.0;
  double h = L / N;
  double U_lid = 1.0;
  double nu = U_lid * L / Re;
  int r_use = std::min(r, N - 2);

  /* Use short time to stay in laminar regime */
  double T_final = 0.5;

  /* Base dt (coarsest time step) */
  double dt_base = cavity_dt(h, nu);
  /* Ensure we don't use too large a dt */
  dt_base = std::min(dt_base, T_final / 10.0);

  printf("  Grid: %d^3, nu=%.4e, r=%d, T=%.2f\n", N, nu, r_use, T_final);
  printf("  Base dt=%.6e\n\n", dt_base);

  /* Run DLRA with finest dt as reference (not FOM, to cancel rank error) */
  double dt_ref = dt_base / 16.0;
  int n_ref = (int)(T_final / dt_ref) + 1;
  dt_ref = T_final / n_ref;  /* exact T */
  printf("  Running DLRA reference (dt=%.4e, %d steps)...\n", dt_ref, n_ref);
  srand(dlra_init_seed());
  DLRAMomentum dlra_ref;
  dlra_ref.init(N, N, N, h, h, h, nu, dt_ref, r_use, r_use, r_use, U_lid);
  dlra_ref.init_pressure(PressureCorrectionSIMPLE::PISO,
                          r_use, r_use, r_use, 30);
  dlra_ref.pv_coupling.set_piso();
  Timer timer;
  timer.tic();
  for (int s = 0; s < n_ref; s++) dlra_ref.step_piso_tucker();
  double ref_time = timer.toc();
  printf("  Reference done: %.2f s\n\n", ref_time);

  /* Store DLRA reference solution */
  int nc_u[3] = {N-1, N, N};
  int nc_w[3] = {N, N, N-1};
  int tot_u = nc_u[0]*nc_u[1]*nc_u[2];
  int tot_w = nc_w[0]*nc_w[1]*nc_w[2];
  std::vector<double> ref_u(tot_u), ref_w(tot_w);
  dlra_ref.Y[0].to_full(ref_u.data());
  dlra_ref.Y[2].to_full(ref_w.data());

  double norm_u = 0.0, norm_w = 0.0;
  for (int i = 0; i < tot_u; i++) norm_u += ref_u[i] * ref_u[i];
  for (int i = 0; i < tot_w; i++) norm_w += ref_w[i] * ref_w[i];

  /* Time step refinement */
  printf("  %12s %8s %12s %12s %12s %12s\n",
         "dt", "steps", "err_u", "err_w", "order_u", "order_w");
  printf("  %12s %8s %12s %12s %12s %12s\n",
         "------------", "--------", "------------", "------------",
         "------------", "------------");

  double prev_err_u = 0.0, prev_err_w = 0.0, prev_dt = 0.0;

  for (int refine = 0; refine < 4; refine++) {
    double dt_cur = dt_base / std::pow(2.0, refine);
    int n_steps = (int)(T_final / dt_cur) + 1;
    /* Adjust dt to hit T_final exactly */
    dt_cur = T_final / n_steps;

    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu, dt_cur, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO,
                       r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();

    timer.tic();
    bool diverged = false;
    for (int s = 0; s < n_steps; s++) {
      dlra.step_piso_tucker();
      if (std::isnan(dlra.Y[0].frobenius_norm()) ||
          dlra.Y[0].frobenius_norm() > 1e6) {
        diverged = true;
        break;
      }
    }
    double wall = timer.toc();

    if (diverged) {
      printf("  %12.4e %8d  DIVERGED\n", dt_cur, n_steps);
      continue;
    }

    /* Compute error vs FOM reference */
    double err_u = 0.0, err_w = 0.0;
    {
      std::vector<double> dlra_f(tot_u);
      dlra.Y[0].to_full(dlra_f.data());
      for (int i = 0; i < tot_u; i++) {
        double d = dlra_f[i] - ref_u[i];
        err_u += d * d;
      }
    }
    {
      std::vector<double> dlra_f(tot_w);
      dlra.Y[2].to_full(dlra_f.data());
      for (int i = 0; i < tot_w; i++) {
        double d = dlra_f[i] - ref_w[i];
        err_w += d * d;
      }
    }
    err_u = std::sqrt(err_u / (norm_u + 1e-30));
    err_w = std::sqrt(err_w / (norm_w + 1e-30));

    /* Compute convergence order */
    if (prev_dt > 0 && prev_err_u > 0) {
      double ratio = prev_dt / dt_cur;
      double order_u = std::log(prev_err_u / err_u) / std::log(ratio);
      double order_w = std::log(prev_err_w / err_w) / std::log(ratio);
      printf("  %12.4e %8d %12.4e %12.4e %12.2f %12.2f\n",
             dt_cur, n_steps, err_u, err_w, order_u, order_w);
    } else {
      printf("  %12.4e %8d %12.4e %12.4e %12s %12s\n",
             dt_cur, n_steps, err_u, err_w, "---", "---");
    }

    prev_err_u = err_u;
    prev_err_w = err_w;
    prev_dt = dt_cur;
  }
  printf("\n  Expected: PERK2 = O(dt^2)\n");
  printf("  Note: reference = DLRA at dt/16 (same rank), so rank error cancels.\n\n");
}

/*============================================================================
 * Benchmark 12: Diagnostics — rank dynamics, DEIM conditioning, stability
 *
 * Runs DLRA Tucker-native PISO and records at each time step:
 *   - Tucker core singular values (proxy for effective rank)
 *   - DEIM quality factor ||(S_k^T U_k)^{-1}||_F per mode
 *   - Divergence norm ||∇·u||
 *   - Kinetic energy
 *   - Frobenius norms of velocity components
 *
 * This combined diagnostic covers:
 *   - Task 4: Rank dynamics / adaptivity
 *   - DEIM conditioning tracking
 *   - Long-time integration stability
 *============================================================================*/
void benchmark_diagnostics(int N, int Re, int r, double T_final) {
  printf("================================================================\n");
  printf("  Diagnostics: N=%d, Re=%d, rank=%d, T=%.1f\n", N, Re, r, T_final);
  printf("================================================================\n");

  double L = 1.0;
  double h = L / N;
  double U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  int r_use = std::min(r, N - 2);
  int n_steps = (int)(T_final / dt) + 1;
  int print_every = std::max(n_steps / 40, 1);

  printf("  dt=%.4e, steps=%d, print every %d steps\n\n", dt, n_steps, print_every);

  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
  /* Phase 0a (pr=2*r_use) confirmed error (b) dominant; Level 1 in
   * dlra_ns.h::correct() now removes the internal truncations entirely,
   * so the p_ranks argument here is no longer load-bearing for the
   * divergence floor.  Restored to r_use for cost-comparable A/B. */
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
  /* The production pressure coupling (Algorithm 1, as in akwp and
   * paper_dlra).  DLRA_DIAG_PISO=legacy restores what this mode ran until
   * 2026-09-26, and the A/B campaigns with it: a PISO outer loop of up to 8
   * corrections at tolerance 0.01, capped by the stagnation check in
   * couple(). */
  const char* diag_piso = std::getenv("DLRA_DIAG_PISO");
  const bool legacy_piso = diag_piso && std::string(diag_piso) == "legacy";
  if (legacy_piso) dlra.pv_coupling.set_piso(8, 0.01);
  else dlra.pv_coupling.set_piso();
  printf("  pressure coupling: %s\n", legacy_piso ? "legacy (up to 8 PISO corrections, tol 0.01)"
                                                  : "production (Algorithm 1)");
  /* The matched FOM in lockstep (spectral, strict ETD2, incremental
   * projection), and a shell that evaluates the DLRA field with the same
   * kinetic energy and divergence as the FOM.  Its rows go to a separate
   * block after the table, each prefixed "fom", so that the parsers of the
   * table (plot_paper_figures.py, summarize_ab.py) see the table unchanged. */
  FOMSolver dshell;
  dshell.init(N, N, N, h, h, h, nu, dt, U_lid);
#ifdef DLRA_WITH_FFTW
  FOMSolverFFT dref;
  dref.init(N, N, N, h, h, h, nu, dt, U_lid, parse_fft_scheme("etd2"), true);
  const bool have_ref = true;
#else
  const bool have_ref = false;
#endif
  struct FomRow { int step; double t, ke_d, ke_f, div_d, div_f; };
  std::vector<FomRow> fom_rows;
  double deim_lo = 1e300, deim_hi = 0.0;

  /* Print header */
  printf("  %6s %8s %10s %10s %10s  %8s %8s %8s  %8s %8s %8s\n",
         "step", "time", "KE", "||div||", "||p'||",
         "||u||", "||v||", "||w||",
         "deim_0", "deim_1", "deim_2");
  printf("  %6s %8s %10s %10s %10s  %8s %8s %8s  %8s %8s %8s\n",
         "------", "--------", "----------", "----------", "----------",
         "--------", "--------", "--------",
         "--------", "--------", "--------");

  Timer timer;
  timer.tic();
  bool diverged = false;

  for (int step = 0; step < n_steps; step++) {
    dlra.step_piso_tucker();
#ifdef DLRA_WITH_FFTW
    dref.step();
#endif

    double fn_u = dlra.Y[0].frobenius_norm();
    if (std::isnan(fn_u) || fn_u > 1e6) {
      printf("  *** DIVERGED at step %d, t=%.4f ***\n", step, dlra.time);
      diverged = true;
      break;
    }

    if (step == 0 || (step + 1) % print_every == 0 || step == n_steps - 1) {
      /* Kinetic energy */
      double dV = h * h * h;
      double ke = 0.0;
      for (int c = 0; c < 3; c++) {
        double fn = dlra.Y[c].frobenius_norm();
        ke += 0.5 * fn * fn * dV;
      }

      /* DEIM quality factors: ||interp[k]||_F for u-component projector */
      double deim_qf[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < 3; k++) {
        const DenseMat& M = dlra.perk[0].proj.interp[k];
        if (M.rows > 0 && M.cols > 0) {
          double norm_sq = 0.0;
          for (int j = 0; j < M.cols; j++)
            for (int i = 0; i < M.rows; i++)
              norm_sq += M(i, j) * M(i, j);
          deim_qf[k] = std::sqrt(norm_sq);
          deim_lo = std::min(deim_lo, deim_qf[k]);
          deim_hi = std::max(deim_hi, deim_qf[k]);
        }
      }
      for (int c = 0; c < 3; c++) {
        std::vector<double>& dst = (c == 0) ? dshell.u_int : (c == 1) ? dshell.v_int : dshell.w_int;
        dlra.Y[c].to_full(dst.data());
      }
      FomRow fr{step + 1, dlra.time, dshell.kinetic_energy(), 0.0, dshell.max_divergence(), 0.0};
#ifdef DLRA_WITH_FFTW
      fr.ke_f = dref.kinetic_energy();
      fr.div_f = dref.max_divergence();
#endif
      fom_rows.push_back(fr);

      printf("  %6d %8.4f %10.4e %10.2e %10.2e  %8.4e %8.4e %8.4e  %8.2f %8.2f %8.2f\n",
             step + 1, dlra.time, ke,
             dlra.pv_coupling.last_div_norm,
             dlra.pv_coupling.last_pcorr_norm,
             dlra.Y[0].frobenius_norm(),
             dlra.Y[1].frobenius_norm(),
             dlra.Y[2].frobenius_norm(),
             deim_qf[0], deim_qf[1], deim_qf[2]);
    }
  }
  double wall_time = timer.toc();

  if (!diverged)
    printf("\n  Completed: %.2f s wall time (with the matched FOM)\n", wall_time);

  if (have_ref && !fom_rows.empty()) {
    printf("\n  Against the matched FOM (spectral ETD2, incremental), both evaluated\n"
           "  with the FOM's kinetic energy and divergence:\n");
    printf("  %4s %6s %8s %12s %12s %10s %12s %12s\n", "", "step", "time", "KE_dlra",
           "KE_fom", "rel.diff", "max|div|dlra", "max|div|fom");
    double worst = 0.0, div_lo = 1e300, div_hi = 0.0;
    for (const auto& r : fom_rows) {
      double rd = (r.ke_d - r.ke_f) / std::max(r.ke_f, 1e-300);
      worst = std::max(worst, std::fabs(rd));
      div_lo = std::min(div_lo, r.div_d);
      div_hi = std::max(div_hi, r.div_d);
      printf("  %4s %6d %8.4f %12.6e %12.6e %+10.2e %12.2e %12.2e\n", "fom", r.step, r.t,
             r.ke_d, r.ke_f, rd, r.div_d, r.div_f);
    }
    const FomRow& e = fom_rows.back();
    printf("  summary: KE rel. diff %+.2e at t=%.3f, max |rel. diff| %.2e over the run;\n"
           "           corrected DLRA field max|div| in [%.2e, %.2e]; DEIM factors in [%.2f, %.2f]\n",
           (e.ke_d - e.ke_f) / std::max(e.ke_f, 1e-300), e.t, worst, div_lo, div_hi,
           deim_lo, deim_hi);
  }

  /* Print Tucker core singular values at final time */
  printf("\n  Tucker core singular values at T=%.2f:\n", dlra.time);
  for (int comp = 0; comp < 3; comp++) {
    const char* names[] = {"u", "v", "w"};
    printf("    %s: ", names[comp]);
    /* The core tensor C has shape r[0] x r[1] x r[2].
     * Compute mode-k singular values via SVD of mode-k unfolding.
     * For simplicity, compute Frobenius norm of each mode-k slice
     * as a proxy for the singular value magnitude. */
    for (int k = 0; k < 3; k++) {
      printf("mode-%d=[", k);
      int rk = dlra.Y[comp].r[k];
      int r0 = dlra.Y[comp].r[0];
      int r1 = dlra.Y[comp].r[1];
      int r2 = dlra.Y[comp].r[2];
      /* Mode-k slice norms of the core */
      for (int idx = 0; idx < rk; idx++) {
        double slice_norm = 0.0;
        if (k == 0) {
          for (int j = 0; j < r1; j++)
            for (int l = 0; l < r2; l++) {
              double v = dlra.Y[comp].C(idx, j, l);
              slice_norm += v * v;
            }
        } else if (k == 1) {
          for (int i = 0; i < r0; i++)
            for (int l = 0; l < r2; l++) {
              double v = dlra.Y[comp].C(i, idx, l);
              slice_norm += v * v;
            }
        } else {
          for (int i = 0; i < r0; i++)
            for (int j = 0; j < r1; j++) {
              double v = dlra.Y[comp].C(i, j, idx);
              slice_norm += v * v;
            }
        }
        if (idx > 0) printf(",");
        printf("%.2e", std::sqrt(slice_norm));
      }
      printf("] ");
    }
    printf("\n");
  }
  printf("\n");
}

/*----------------------------------------------------------------------------
 * FOM cache: round-trip the state of an integrated FOMSolver to disk so
 * paper_dlra / paper_re reruns can skip the (expensive) FOM time-stepping
 * loop and just compare DLRA against the cached FOM state.
 *
 * Cache file: data/fom_cache_Re{Re}_N{N}_v3_{sync|sweep}[...].bin
 * Header checks physics parameters and numerical method on load.
 * Body is the raw u_int, v_int, w_int double arrays.
 *
 * API:
 *   bool fom_cache_load(int N, int Re, FOMSolver& fom);   // true on hit
 *   void fom_cache_save(int N, int Re, FOMSolver& fom);
 *--------------------------------------------------------------------------*/
struct FOMCacheHeader {
  uint32_t magic;       /* 0xF0D7CACE */
  uint32_t version;
  int32_t  N;
  int32_t  Re;
  double   nu;
  double   dt;
  double   U_lid;
  int32_t  n_steps_run;
  double   time;
  double   final_KE;
  double   final_max_div;
  int32_t  sz_u;
  int32_t  sz_v;
  int32_t  sz_w;
  uint32_t complete;    /* 1 = ran to steady state / step budget; 0 = checkpoint */
  uint32_t method;      /* stage arrangement, integrator and pressure splitting */
};

static const uint32_t FOM_CACHE_MAGIC   = 0xF0D7CACEu;
/* v2 (2026-08-27): adds the `complete` flag so that mid-run checkpoints written
 * by paper_fom cannot be mistaken for converged reference fields by consumer
 * modes.  v3 (2026-10-06) identifies the method in the former padding word;
 * v2 files have no stage identity and must be regenerated, never relabelled. */
static const uint32_t FOM_CACHE_VERSION = 3u;

inline bool fom_cache_sync_stages() {
  const char* e = std::getenv("DLRA_SYNC_STAGES");
  return !e || std::atoi(e) != 0;
}

inline uint32_t fom_cache_method(bool sync_stages) {
  uint32_t method = sync_stages ? 1u : 0u;
  const char* e = std::getenv("DLRA_REF");
  if (e && std::string(e).rfind("fft:", 0) == 0) {
    const std::string rest = std::string(e).substr(4);
    const std::string scheme = rest.substr(0, rest.find(':'));
    // Match run_spectral_reference / parse_fft_scheme, including the Lawson default.
    const uint32_t integrator = scheme == "etd2" ? 1u : scheme == "midpoint" ? 2u : 3u;
    method |= 2u | (integrator << 2);
    if (rest.find(":inc") != std::string::npos) method |= 32u;
  }
  return method;
}

inline std::string fom_cache_path(int N, int Re,
                                  bool sync_stages = fom_cache_sync_stages()) {
  char buf[256];
  std::snprintf(buf, 256, "data/fom_cache_Re%d_N%d", Re, N);
  std::string s(buf);
  s += sync_stages ? "_v3_sync" : "_v3_sweep";
  /* 2026-06 audit: per-dt cache files so refined-dt runs don't clobber the
   * default-dt cache (header rejects dt mismatches).  e.g. "_df0.5000" */
  if (const char* sfx = std::getenv("DLRA_FOM_CACHE_SUFFIX")) s += sfx;
  /* a non-default time-step rule (cavity_dt) caches under its own name too */
  if (const char* par = std::getenv("DLRA_DT_PARABOLIC")) s += std::string("_dtpar") + par;
  /* 2026-09-24: a spectral reference (DLRA_REF=fft:<scheme>:<inc|noninc>)
   * caches under its own name, never over the Chorin FOM's fields. */
  if (const char* ref = std::getenv("DLRA_REF")) {
    std::string r = ref;
    if (r.rfind("fft:", 0) == 0) {
      for (char& ch : r) if (ch == ':') ch = '-';
      s += "_ref-" + r;
    }
  }
  return s + ".bin";
}

/* Load a cached FOM field.
 *
 * require_complete = true (the default, and what every consumer mode wants):
 *   a mid-run checkpoint is REJECTED, so a partially converged field can never
 *   silently become a reference solution.
 * require_complete = false: accept a checkpoint too, so the producer can resume
 *   time-stepping from it.  fom.step_count / fom.time carry the resume point. */
inline bool fom_cache_load(int N, int Re, FOMSolver& fom,
                           bool require_complete = true,
                           bool* was_complete = nullptr) {
  if (was_complete) *was_complete = false;
  std::string path = fom_cache_path(N, Re, fom.sync_stages);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "  [fom_cache] no cache file at '%s' — recomputing\n",
                 path.c_str());
    return false;
  }

  FOMCacheHeader h;
  if (std::fread(&h, sizeof(h), 1, f) != 1) { std::fclose(f); return false; }

  bool ok = h.magic == FOM_CACHE_MAGIC
         && h.version == FOM_CACHE_VERSION
         && h.method == fom_cache_method(fom.sync_stages)
         && h.N == N
         && h.Re == Re
         && std::abs(h.nu - fom.nu) < 1e-12 * std::abs(fom.nu)
         && std::abs(h.dt - fom.dt) < 1e-12 * std::abs(fom.dt)
         && std::abs(h.U_lid - fom.U_lid) < 1e-12
         && h.sz_u == (int32_t)fom.u_int.size()
         && h.sz_v == (int32_t)fom.v_int.size()
         && h.sz_w == (int32_t)fom.w_int.size();
  if (!ok) {
    std::fprintf(stderr,
        "  [fom_cache] Re=%d N=%d cache header mismatch — "
        "ignoring stale cache and recomputing.\n", Re, N);
    std::fclose(f);
    return false;
  }

  if (require_complete && !h.complete) {
    std::fprintf(stderr,
        "  [fom_cache] Re=%d N=%d cache is a mid-run CHECKPOINT (%d steps, "
        "t=%.4f), not a converged field — refusing to use it as a reference. "
        "Finish it with:  ./benchmark_dlra paper_fom %d  (DLRA_GRIDS=%d)\n",
        Re, N, h.n_steps_run, h.time, Re, N);
    std::fclose(f);
    return false;
  }

  if (std::fread(fom.u_int.data(), sizeof(double), h.sz_u, f) != (size_t)h.sz_u
   || std::fread(fom.v_int.data(), sizeof(double), h.sz_v, f) != (size_t)h.sz_v
   || std::fread(fom.w_int.data(), sizeof(double), h.sz_w, f) != (size_t)h.sz_w) {
    std::fprintf(stderr,
        "  [fom_cache] Re=%d N=%d body read failed — recomputing.\n", Re, N);
    std::fclose(f);
    return false;
  }
  std::fclose(f);

  fom.time = h.time;
  fom.step_count = h.n_steps_run;
  if (was_complete) *was_complete = (h.complete != 0u);

  std::printf("  [fom_cache] HIT Re=%d N=%d  (%s, cached %d steps, "
              "KE=%.6e, max|div|=%.2e)\n",
              Re, N, h.complete ? "complete" : "CHECKPOINT — will resume",
              h.n_steps_run, h.final_KE, h.final_max_div);
  return true;
}

/* Write the FOM field.  complete=false marks a resumable mid-run checkpoint;
 * such a file is rejected by the default (require_complete) load path. */
inline void fom_cache_save(int N, int Re, FOMSolver& fom, bool complete = true) {
  std::string path = fom_cache_path(N, Re, fom.sync_stages);
  /* Write-then-rename: a crash mid-write must not corrupt a good cache. */
  std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr,
        "  [fom_cache] failed to open %s for write — skipping save.\n",
        tmp.c_str());
    return;
  }
  FOMCacheHeader h{};
  h.complete = complete ? 1u : 0u;
  h.magic = FOM_CACHE_MAGIC;
  h.version = FOM_CACHE_VERSION;
  h.method = fom_cache_method(fom.sync_stages);
  h.N = N;
  h.Re = Re;
  h.nu = fom.nu;
  h.dt = fom.dt;
  h.U_lid = fom.U_lid;
  h.n_steps_run = fom.step_count;
  h.time = fom.time;
  h.final_KE = fom.kinetic_energy();
  h.final_max_div = fom.max_divergence();
  h.sz_u = (int32_t)fom.u_int.size();
  h.sz_v = (int32_t)fom.v_int.size();
  h.sz_w = (int32_t)fom.w_int.size();

  std::fwrite(&h, sizeof(h), 1, f);
  std::fwrite(fom.u_int.data(), sizeof(double), h.sz_u, f);
  std::fwrite(fom.v_int.data(), sizeof(double), h.sz_v, f);
  std::fwrite(fom.w_int.data(), sizeof(double), h.sz_w, f);
  std::fclose(f);
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::fprintf(stderr, "  [fom_cache] rename %s -> %s failed — cache not updated.\n",
                 tmp.c_str(), path.c_str());
    return;
  }

  std::printf("  [fom_cache] SAVED Re=%d N=%d  (%s, %d steps, KE=%.6e)\n",
              Re, N, complete ? "complete" : "checkpoint",
              h.n_steps_run, h.final_KE);
  std::fflush(stdout);
}

/*============================================================================
 * Paper campaign 1: FOM grid convergence (Table tab:fom_convergence)
 *
 * Runs FOM to steady state at N=16,32,64,128 for a given Re.
 * Reports L2 centerline errors vs Ghia and convergence orders.
 *============================================================================*/
void paper_fom_convergence(int Re = 100) {
  printf("================================================================\n");
  printf("  Paper: FOM Grid Convergence, Re=%d\n", Re);
  printf("================================================================\n\n");

  system("mkdir -p data");

  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);
  if (!u_ref || !v_ref) {
    printf("  No Ghia data for Re=%d.\n", Re);
    return;
  }

  struct Result { int N; double u_err, w_err, time_s; };
  std::vector<Result> results;
  /* Optional grid cap — see paper_dlra_convergence for rationale. */
  int max_N_fom = 128;
  if (const char* mn = std::getenv("DLRA_MAX_N")) max_N_fom = std::atoi(mn);

  /* Grid list.  Default is the historical {16,32,64,128}; DLRA_GRIDS overrides
   * it with a comma-separated list, which is how N=96 (needed for the
   * Albensoeder-Kuhlmann refinement sequence) gets a cache-writing path —
   * the ghia/ghia_dlra modes never touch the cache and would discard the
   * field at process exit. */
  std::vector<int> grids = {16, 32, 64, 128};
  if (const char* gl = std::getenv("DLRA_GRIDS")) {
    grids.clear();
    const char* p = gl;
    while (*p) {
      int v = std::atoi(p);
      if (v > 0) grids.push_back(v);
      while (*p && *p != ',') p++;
      if (*p == ',') p++;
    }
    if (grids.empty()) {
      printf("  DLRA_GRIDS='%s' parsed to an empty grid list — aborting.\n", gl);
      return;
    }
    printf("  Grid list from DLRA_GRIDS:");
    for (int N : grids) printf(" %d", N);
    printf("\n");
  }

  /* Checkpoint cadence (steps).  0 disables.  A multi-day FOM arm that hits a
   * cluster wall clock or crashes otherwise loses everything: fom_cache_save
   * ran only after the loop. */
  int ckpt_steps = 2000;
  if (const char* cs = std::getenv("DLRA_FOM_CKPT_STEPS")) ckpt_steps = std::atoi(cs);

  /* Reference solver.  FOMSolverOptimized is the same algorithm with the mode
   * products done by dgemm instead of scalar loops; `fair` verifies the two
   * agree to 1.8e-16 (round-off), and the paper already treats the BLAS variant
   * as the fair baseline.  It is 12.8x faster at N=128 when linked against
   * OpenBLAS — the difference between a ~67 h and a ~5 h reference arm — so the
   * accuracy arms should use it.  Off by default so the reference field's
   * provenance never changes silently; DLRA_FOM_OPT=1 opts in. */
  bool use_fom_opt = false;
  if (const char* fo = std::getenv("DLRA_FOM_OPT")) use_fom_opt = (std::atoi(fo) != 0);
  printf("  FOM solver: %s\n", use_fom_opt ? "FOMSolverOptimized (BLAS mode products)"
                                           : "FOMSolver (scalar loops)");

  for (int N : grids) {
    if (N > max_N_fom) {
      printf("\n  --- N = %d skipped (DLRA_MAX_N=%d) ---\n", N, max_N_fom);
      continue;
    }
    printf("\n  --- N = %d ---\n", N);
    double L = 1.0, h = L / N, U_lid = 1.0;
    double nu = U_lid * L / Re;
    double dt = cavity_dt(h, nu);
    double T_steady = compute_steady_time(Re);
    int n_steps = (int)(T_steady / dt) + 1;

    printf("  nu=%.4e, dt=%.4e, n_steps=%d\n", nu, dt, n_steps);

    /* Only the selected solver is init'd; the other stays an empty shell.
     * FOMSolverOptimized shadows step() non-virtually, so dispatch is static —
     * hence the explicit branch in the loop below rather than a base-class call. */
    FOMSolver          fom_plain;
    FOMSolverOptimized fom_blas;
    FOMSolver& fom = use_fom_opt ? static_cast<FOMSolver&>(fom_blas) : fom_plain;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    Timer timer; timer.tic();
    double wall_time;
    /* Accept a checkpoint here (require_complete=false) so an interrupted arm
     * resumes; consumer modes still refuse checkpoints by default. */
    bool have_complete = false;
    int step0 = 0;
    if (fom_cache_load(N, Re, fom, /*require_complete=*/false, &have_complete)) {
      /* Completeness comes from the header flag, not from the step count: an
       * early-converged arm legitimately stops short of the step budget. */
      step0 = fom.step_count;
      if (!have_complete)
        printf("    resuming from checkpoint at step %d/%d (t=%.4f)\n",
               step0, n_steps, fom.time);
    }

    if (have_complete) {
      /* FOM state restored from disk — skip the time-stepping loop.
         wall_time then reflects only the cache load (≪ 1 s).  The paper
         scaling table that needs *fresh* FOM timing should call
         paper_fom with a deleted cache (or use paper_prof which is the
         dedicated timing study). */
      wall_time = timer.toc();
    } else {
      double ke_prev = 0.0;
      bool converged = false;
      for (int step = step0; step < n_steps; step++) {
        if (use_fom_opt) fom_blas.step(); else fom_plain.step();
        if ((step + 1) % 500 == 0) {
          double ke = fom.kinetic_energy();
          double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
          printf("    step %d/%d, KE=%.6e, dKE/KE=%.2e, max|div|=%.2e\n",
                 step+1, n_steps, ke, dke, fom.max_divergence());
          fflush(stdout);
          if (dke < 1e-6 && step > 200) { printf("    converged\n"); converged = true; break; }
          ke_prev = ke;
        }
        if (ckpt_steps > 0 && (step + 1) % ckpt_steps == 0 && step + 1 < n_steps)
          fom_cache_save(N, Re, fom, /*complete=*/false);
      }
      wall_time = timer.toc();
      (void)converged;   /* reaching the step budget also counts as complete */
      fom_cache_save(N, Re, fom, /*complete=*/true);
    }

    std::vector<double> u_prof(Ghia::n_pts), w_prof(Ghia::n_pts);
    fom.extract_u_centerline(u_prof.data(), Ghia::n_pts, Ghia::y_coords);
    fom.extract_w_centerline(w_prof.data(), Ghia::n_pts, Ghia::x_coords);

    double ue = l2_error(u_prof.data(), u_ref, Ghia::n_pts);
    double we = l2_error(w_prof.data(), v_ref, Ghia::n_pts);
    results.push_back({N, ue, we, wall_time});

    char fname[256];
    snprintf(fname, 256, "data/fom_Re%d_N%d.csv", Re, N);
    write_combined_profile_csv(fname, N, Re, 0, u_ref, v_ref,
                               u_prof.data(), w_prof.data(), nullptr, nullptr);
    printf("  u_err=%.4e, w_err=%.4e, time=%.1fs\n", ue, we, wall_time);
  }

  printf("\n  %-4s %10s %10s %8s %8s %10s\n",
         "N", "u_err", "w_err", "ord_u", "ord_w", "time(s)");
  printf("  %-4s %10s %10s %8s %8s %10s\n",
         "----", "----------", "----------", "--------", "--------", "----------");
  for (size_t i = 0; i < results.size(); i++) {
    double ou = (i > 0) ? std::log2(results[i-1].u_err / results[i].u_err) : 0.0;
    double ow = (i > 0) ? std::log2(results[i-1].w_err / results[i].w_err) : 0.0;
    if (i == 0)
      printf("  %-4d %9.4f%% %9.4f%% %8s %8s %10.1f\n",
             results[i].N, results[i].u_err*100, results[i].w_err*100, "---", "---", results[i].time_s);
    else
      printf("  %-4d %9.4f%% %9.4f%% %8.2f %8.2f %10.1f\n",
             results[i].N, results[i].u_err*100, results[i].w_err*100, ou, ow, results[i].time_s);
  }
  printf("\n");
}

/*============================================================================
 * Paper campaign 2: DLRA spatial convergence (Table tab:dlra_spatial)
 *
 * Runs both FOM and DLRA at N=16,32,64,128 with fixed rank r.
 * Reports errors vs Ghia and vs FOM.
 *============================================================================*/
/* DLRA_REF=fft:<scheme>:<inc|noninc>: run the spectral FOM with that scheme to
 * the steady time (same dKE/KE < 1e-6 stop as the FOM loop of paper_dlra)
 * and copy its state into `fom`.  Returns false -- and does nothing -- when
 * DLRA_REF is unset or "fom" (the caller then runs FOMSolver as before). */
bool run_spectral_reference(int N, int Re, double nu, double dt, int n_steps,
                            double U_lid, FOMSolver& fom) {
  const char* e = std::getenv("DLRA_REF");
  if (!e || std::string(e).rfind("fft:", 0) != 0) return false;
#ifdef DLRA_WITH_FFTW
  std::string rest = std::string(e).substr(4);
  std::string sch = rest.substr(0, rest.find(':'));
  bool inc = rest.find(":inc") != std::string::npos;
  double h = 1.0 / N;
  FOMSolverFFT F;
  F.init(N, N, N, h, h, h, nu, dt, U_lid, parse_fft_scheme(sch), inc);
  printf("    spectral reference %s (%s pressure)\n", FOMSolverFFT::scheme_name(F.scheme),
         inc ? "incremental" : "non-incremental");
  double ke_prev = 0.0;
  for (int step = 0; step < n_steps; step++) {
    F.step();
    if ((step + 1) % 500 == 0) {
      double ke = F.kinetic_energy();
      double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
      printf("    FOM step %d/%d, KE=%.6e, dKE/KE=%.2e\n", step + 1, n_steps, ke, dke);
      if (dke < 1e-6 && step > 200) { printf("    converged\n"); break; }
      ke_prev = ke;
    }
  }
  fom.u_int = F.u_int; fom.v_int = F.v_int; fom.w_int = F.w_int; fom.p_full = F.p_full;
  fom.time = F.time; fom.step_count = F.step_count;
  fom.sync_to_full();
  return true;
#else
  printf("  DLRA_REF=%s needs a build with FFT=fftw -- aborting\n", e);
  std::exit(1);
#endif
}

void paper_dlra_convergence(int Re = 100, int r = 8) {
  printf("================================================================\n");
  printf("  Paper: DLRA Spatial Convergence, Re=%d, r=%d\n", Re, r);
  printf("================================================================\n\n");

  system("mkdir -p data");

  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);
  if (!u_ref || !v_ref) {
    printf("  No Ghia data for Re=%d.\n", Re);
    return;
  }

  struct Result {
    int N; double u_ghia, w_ghia, u_fom, w_fom;
    double div_norm; double t_dlra, t_fom; bool diverged;
  };
  std::vector<Result> results;
  /* Optionally cap the largest grid via env var DLRA_MAX_N — useful when
     running on a budget where the N=128 FOM (≈ 22 h to steady state at
     this Re) would dominate.  Default: full grid sweep. */
  int max_N = 128;
  if (const char* mn = std::getenv("DLRA_MAX_N")) max_N = std::atoi(mn);

  /* Grid list, same knob as paper_fom: DLRA_GRIDS overrides the default with a
   * comma-separated list.  Needed to reach N=96, where a FOM reference cache
   * exists but the default sweep has no entry. */
  std::vector<int> grids_full = {16, 32, 64, 128};
  if (const char* gl = std::getenv("DLRA_GRIDS")) {
    grids_full.clear();
    for (const char* p = gl; *p; ) {
      int v = std::atoi(p);
      if (v > 0) grids_full.push_back(v);
      while (*p && *p != ',') p++;
      if (*p == ',') p++;
    }
    if (grids_full.empty()) {
      printf("  DLRA_GRIDS='%s' parsed to an empty grid list — aborting.\n", gl);
      return;
    }
    printf("  Grid list from DLRA_GRIDS:");
    for (int N : grids_full) printf(" %d", N);
    printf("\n");
  }

  for (int N : grids_full) {
    if (N > max_N) {
      printf("\n  --- N = %d skipped (DLRA_MAX_N=%d) ---\n", N, max_N);
      continue;
    }
    printf("\n  --- N = %d ---\n", N);
    double L = 1.0, h = L / N, U_lid = 1.0;
    double nu = U_lid * L / Re;
    double dt = cavity_dt(h, nu);
    double T_steady = compute_steady_time(Re);
    int n_steps = (int)(T_steady / dt) + 1;
    int r_use = std::min(r, N - 2);

    /* Run (or load cached) FOM */
    printf("  Running FOM (N=%d)...\n", N);
    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    Timer timer; timer.tic();
    double t_fom;
    if (fom_cache_load(N, Re, fom)) {
      t_fom = timer.toc();
      /* Recorded t_fom is essentially zero — caller should not interpret
         it as a fresh FOM timing.  Use paper_fom (cache-deleted) for
         scaling-table timings. */
    } else if (!run_spectral_reference(N, Re, nu, dt, n_steps, U_lid, fom)) {
      double ke_prev = 0.0;
      for (int step = 0; step < n_steps; step++) {
        fom.step();
        if ((step + 1) % 500 == 0) {
          double ke = fom.kinetic_energy();
          double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
          printf("    FOM step %d/%d, KE=%.6e, dKE/KE=%.2e\n", step+1, n_steps, ke, dke);
          if (dke < 1e-6 && step > 200) { printf("    converged\n"); break; }
          ke_prev = ke;
        }
      }
      t_fom = timer.toc();
      fom_cache_save(N, Re, fom);
    } else {
      t_fom = timer.toc();
      fom_cache_save(N, Re, fom);
    }
    printf("  FOM done: %.1fs\n", t_fom);

    /* Run DLRA */
    printf("  Running DLRA (N=%d, r=%d)...\n", N, r_use);
    /* Optional knob for the dense-expm vs Krylov-φ path; the projector
     * itself is always rebuilt every stage (canonical PERK-DEIM). */
    srand(dlra_init_seed());
    DLRAMomentum dlra;
    if (const char* up = std::getenv("DLRA_USE_PHI_FUNS"))
      dlra.use_phi_functions = (std::atoi(up) != 0);
    dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();

    timer.tic();
    bool diverged = false;
    for (int step = 0; step < n_steps; step++) {
      dlra.step_piso_tucker();
      double norm = dlra.Y[0].frobenius_norm();
      if (std::isnan(norm) || norm > 1e6) {
        printf("    DLRA DIVERGED at step %d\n", step);
        diverged = true;
        break;
      }
      if ((step + 1) % 500 == 0)
        printf("    DLRA step %d/%d, ||u||=%.4e, div=%.2e\n",
               step+1, n_steps, norm, dlra.pv_coupling.last_div_norm);
    }
    double t_dlra = timer.toc();
    printf("  DLRA done: %.1fs\n", t_dlra);

    Result res = {N, 0, 0, 0, 0, 0, t_dlra, t_fom, diverged};

    if (!diverged) {
      /* Extract DLRA profiles via FOM extraction */
      FOMSolver dlra_fom;
      dlra_fom.init(N, N, N, h, h, h, nu, dt, U_lid);
      for (int c = 0; c < 3; c++) {
        int tot = dlra_fom.ni[c] * dlra_fom.nj[c] * dlra_fom.nk[c];
        std::vector<double> flat(tot);
        dlra.Y[c].to_full(flat.data());
        double* dst = (c == 0) ? dlra_fom.u_int.data() :
                      (c == 1) ? dlra_fom.v_int.data() : dlra_fom.w_int.data();
        for (int i = 0; i < tot; i++) dst[i] = flat[i];
      }

      std::vector<double> u_fom_p(Ghia::n_pts), w_fom_p(Ghia::n_pts);
      std::vector<double> u_dlra_p(Ghia::n_pts), w_dlra_p(Ghia::n_pts);
      fom.extract_u_centerline(u_fom_p.data(), Ghia::n_pts, Ghia::y_coords);
      fom.extract_w_centerline(w_fom_p.data(), Ghia::n_pts, Ghia::x_coords);
      dlra_fom.extract_u_centerline(u_dlra_p.data(), Ghia::n_pts, Ghia::y_coords);
      dlra_fom.extract_w_centerline(w_dlra_p.data(), Ghia::n_pts, Ghia::x_coords);

      res.u_ghia = l2_error(u_dlra_p.data(), u_ref, Ghia::n_pts);
      res.w_ghia = l2_error(w_dlra_p.data(), v_ref, Ghia::n_pts);
      res.u_fom = l2_error(u_dlra_p.data(), u_fom_p.data(), Ghia::n_pts);
      res.w_fom = l2_error(w_dlra_p.data(), w_fom_p.data(), Ghia::n_pts);
      res.div_norm = dlra.pv_coupling.last_div_norm;
      printf("  DLRA final field: max|div u| = %.3e (the div column is ||div u*||_F of the\n"
             "  last predictor, not this)\n", dlra_fom.max_divergence());

      char fname[256];
      snprintf(fname, 256, "data/dlra_Re%d_N%d_r%d.csv", Re, N, r_use);
      write_combined_profile_csv(fname, N, Re, r_use, u_ref, v_ref,
                                 u_fom_p.data(), w_fom_p.data(),
                                 u_dlra_p.data(), w_dlra_p.data());
    }
    results.push_back(res);
  }

  printf("\n  %-4s %8s %8s %8s %8s %10s %8s %8s\n",
         "N", "u_ghia", "w_ghia", "u_fom", "w_fom", "div", "t_dlra", "t_fom");
  printf("  %-4s %8s %8s %8s %8s %10s %8s %8s\n",
         "----", "--------", "--------", "--------", "--------", "----------", "--------", "--------");
  for (auto& res : results) {
    if (res.diverged) {
      printf("  %-4d  DIVERGED\n", res.N);
    } else {
      printf("  %-4d %7.2f%% %7.2f%% %7.2f%% %7.2f%% %10.2e %7.1fs %7.1fs\n",
             res.N, res.u_ghia*100, res.w_ghia*100, res.u_fom*100, res.w_fom*100,
             res.div_norm, res.t_dlra, res.t_fom);
    }
  }
  printf("\n");
}

/*============================================================================
 * 2r V-DEIM vs 3r-augmented comparison (rank4-temporal-convergence branch).
 *
 * Runs the cavity at (Re, r, N) twice — once with the canonical 2r V-DEIM
 * projector (projector_kind=VDeim2r), once with the legacy 3r-augmented
 * inclusion-exclusion projector (projector_kind=Augmented3r).
 *
 * For each run, records:
 *   - divergence ||∇·u||₂ at every 500 steps (trajectory)
 *   - final ||u|| Frobenius norm
 *   - centerline u(z) and w(x) L2 errors vs the same-grid FOM
 *   - wall time
 *
 * Writes a side-by-side comparison CSV at
 *   data/compare_2r_3r_Re{Re}_N{N}_r{r}.csv (one row per step sample).
 *
 * Default arguments: Re=100, r=4, N=128 — the regime where 2r saturates.
 *============================================================================*/
void compare_2r_3r(int Re = 100, int r = 4, int N = 128) {
  printf("================================================================\n");
  printf("  2r V-DEIM vs 3r-augmented comparison, Re=%d, N=%d, r=%d\n",
         Re, N, r);
  printf("================================================================\n\n");

  system("mkdir -p data");

  double L = 1.0, h = L / N, U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  double T_steady = compute_steady_time(Re);
  int n_steps = (int)(T_steady / dt) + 1;
  int r_use = std::min(r, N - 2);

  /* Optional step cap (DLRA_MAX_STEPS) to keep iterations short while
     debugging.  Default: full steady-state simulation. */
  if (const char* ms = std::getenv("DLRA_MAX_STEPS")) {
    int cap = std::atoi(ms);
    if (cap > 0 && cap < n_steps) {
      printf("  n_steps capped at %d (DLRA_MAX_STEPS)\n", cap);
      n_steps = cap;
    }
  }

  printf("  Setup: dt=%.4e, n_steps=%d, T_steady=%.2f\n",
         dt, n_steps, T_steady);

  /* Load (or compute) FOM reference once. */
  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  if (!fom_cache_load(N, Re, fom)) {
    printf("  No FOM cache; running FOM to steady state...\n");
    double ke_prev = 0.0;
    for (int step = 0; step < n_steps; step++) {
      fom.step();
      if ((step + 1) % 500 == 0) {
        double ke = fom.kinetic_energy();
        double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
        if (dke < 1e-6 && step > 200) break;
        ke_prev = ke;
      }
    }
    fom_cache_save(N, Re, fom);
  }
  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);

  /* Wrap one DLRA run with selectable projector into a lambda */
  struct RunResult {
    std::vector<int>    steps;
    std::vector<double> u_norm;
    std::vector<double> div_norm;
    double              t_wall;
    double              err_u_vs_fom;
    double              err_w_vs_fom;
    double              err_u_vs_ghia;
    double              err_w_vs_ghia;
    bool                diverged;
  };

  auto run_dlra = [&](ProjectorKind kind, const char* label) -> RunResult {
    RunResult R{};
    R.diverged = false;
    printf("\n  --- %s ---\n", label);

    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.use_phi_functions = true;
    dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();

    /* Flip the projector selector on every per-component PERK integrator
       *after* dlra.init() has constructed them. */
    for (int c = 0; c < 3; c++)
      dlra.perk[c].projector_kind = kind;

    Timer timer; timer.tic();
    for (int step = 0; step < n_steps; step++) {
      dlra.step_piso_tucker();
      double unorm = dlra.Y[0].frobenius_norm();
      if (std::isnan(unorm) || unorm > 1e6) {
        printf("    DLRA DIVERGED at step %d (||u||=%.3e)\n", step, unorm);
        R.diverged = true;
        break;
      }
      if ((step + 1) % 500 == 0 || step + 1 == n_steps) {
        double d = dlra.pv_coupling.last_div_norm;
        R.steps.push_back(step + 1);
        R.u_norm.push_back(unorm);
        R.div_norm.push_back(d);
        printf("    step %d/%d, ||u||=%.3e, ||div||=%.2e\n",
               step + 1, n_steps, unorm, d);
      }
    }
    R.t_wall = timer.toc();
    printf("    done in %.1fs, diverged=%d, final ||div||=%.3e\n",
           R.t_wall, R.diverged ? 1 : 0,
           R.div_norm.empty() ? -1.0 : R.div_norm.back());

    /* Centerline errors vs FOM and Ghia */
    if (!R.diverged) {
      FOMSolver dlra_fom;
      dlra_fom.init(N, N, N, h, h, h, nu, dt, U_lid);
      for (int c = 0; c < 3; c++) {
        int tot = dlra_fom.ni[c] * dlra_fom.nj[c] * dlra_fom.nk[c];
        std::vector<double> flat(tot);
        dlra.Y[c].to_full(flat.data());
        double* dst = (c == 0) ? dlra_fom.u_int.data() :
                      (c == 1) ? dlra_fom.v_int.data() : dlra_fom.w_int.data();
        for (int i = 0; i < tot; i++) dst[i] = flat[i];
      }
      std::vector<double> u_fp(Ghia::n_pts), w_fp(Ghia::n_pts);
      std::vector<double> u_dp(Ghia::n_pts), w_dp(Ghia::n_pts);
      fom.extract_u_centerline(u_fp.data(), Ghia::n_pts, Ghia::y_coords);
      fom.extract_w_centerline(w_fp.data(), Ghia::n_pts, Ghia::x_coords);
      dlra_fom.extract_u_centerline(u_dp.data(), Ghia::n_pts, Ghia::y_coords);
      dlra_fom.extract_w_centerline(w_dp.data(), Ghia::n_pts, Ghia::x_coords);

      R.err_u_vs_fom  = l2_error(u_dp.data(), u_fp.data(), Ghia::n_pts);
      R.err_w_vs_fom  = l2_error(w_dp.data(), w_fp.data(), Ghia::n_pts);
      R.err_u_vs_ghia = u_ref ? l2_error(u_dp.data(), u_ref, Ghia::n_pts) : -1.0;
      R.err_w_vs_ghia = v_ref ? l2_error(w_dp.data(), v_ref, Ghia::n_pts) : -1.0;
    }
    return R;
  };

  /* Run both branches */
  RunResult R_2r = run_dlra(ProjectorKind::VDeim2r,
                             "2r V-DEIM (canonical, current default)");
  RunResult R_3r = run_dlra(ProjectorKind::Augmented3r,
                             "3r-augmented (legacy inclusion-exclusion)");

  /* Side-by-side summary */
  printf("\n  ============== Summary ==============\n");
  printf("                            %16s   %16s\n",
         "2r V-DEIM", "3r-augmented");
  printf("  diverged              :   %16d   %16d\n",
         (int)R_2r.diverged, (int)R_3r.diverged);
  printf("  final ||u||           :   %16.4e   %16.4e\n",
         R_2r.u_norm.empty() ? 0.0 : R_2r.u_norm.back(),
         R_3r.u_norm.empty() ? 0.0 : R_3r.u_norm.back());
  printf("  final ||div||         :   %16.4e   %16.4e\n",
         R_2r.div_norm.empty() ? 0.0 : R_2r.div_norm.back(),
         R_3r.div_norm.empty() ? 0.0 : R_3r.div_norm.back());
  printf("  err u vs FOM   (%%)    :   %16.3f   %16.3f\n",
         100*R_2r.err_u_vs_fom,  100*R_3r.err_u_vs_fom);
  printf("  err w vs FOM   (%%)    :   %16.3f   %16.3f\n",
         100*R_2r.err_w_vs_fom,  100*R_3r.err_w_vs_fom);
  printf("  err u vs Ghia  (%%)    :   %16.3f   %16.3f\n",
         100*R_2r.err_u_vs_ghia, 100*R_3r.err_u_vs_ghia);
  printf("  err w vs Ghia  (%%)    :   %16.3f   %16.3f\n",
         100*R_2r.err_w_vs_ghia, 100*R_3r.err_w_vs_ghia);
  printf("  wall (s)              :   %16.1f   %16.1f\n",
         R_2r.t_wall, R_3r.t_wall);

  /* Save trajectory CSV */
  char fname[256];
  snprintf(fname, 256, "data/compare_2r_3r_Re%d_N%d_r%d.csv", Re, N, r_use);
  FILE* f = std::fopen(fname, "w");
  if (f) {
    fprintf(f, "step,u_norm_2r,div_norm_2r,u_norm_3r,div_norm_3r\n");
    size_t N_samp = std::max(R_2r.steps.size(), R_3r.steps.size());
    for (size_t i = 0; i < N_samp; i++) {
      int step  = (i < R_2r.steps.size()) ? R_2r.steps[i]
                : (i < R_3r.steps.size()) ? R_3r.steps[i] : -1;
      double u2 = (i < R_2r.u_norm.size())   ? R_2r.u_norm[i]   : 0.0;
      double d2 = (i < R_2r.div_norm.size()) ? R_2r.div_norm[i] : 0.0;
      double u3 = (i < R_3r.u_norm.size())   ? R_3r.u_norm[i]   : 0.0;
      double d3 = (i < R_3r.div_norm.size()) ? R_3r.div_norm[i] : 0.0;
      fprintf(f, "%d,%.6e,%.6e,%.6e,%.6e\n", step, u2, d2, u3, d3);
    }
    std::fclose(f);
    printf("\n  Trajectory CSV: %s\n", fname);
  }
}

/*============================================================================
 * Three-way projector comparison: V-DEIM 2r vs 3r-augmented vs Dirac-Frenkel 2r
 * orthogonal (rank4-temporal-convergence branch, 2026-05-13).
 *
 * Same harness as compare_2r_3r, but runs three projectors instead of two.
 * Reports u-error, w-error vs FOM and Ghia + wall time for each, plus the
 * full divergence trajectory in CSV form.
 *
 * Default: Re=100, r=4, N=128 — the regime where 2r saturates and we want
 * to test whether the Dirac-Frenkel orthogonal projector (L²-optimal, in
 * T_Y M_r exactly) breaks the saturation.
 *============================================================================*/
void compare_three_proj(int Re = 100, int r = 4, int N = 128) {
  printf("================================================================\n");
  printf("  Three-way projector comparison, Re=%d, N=%d, r=%d\n", Re, N, r);
  printf("  (V-DEIM 2r vs 3r-augmented vs Dirac-Frenkel 2r orthogonal)\n");
  printf("================================================================\n\n");

  system("mkdir -p data");

  double L = 1.0, h = L / N, U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  double T_steady = compute_steady_time(Re);
  int n_steps = (int)(T_steady / dt) + 1;
  int r_use = std::min(r, N - 2);

  if (const char* ms = std::getenv("DLRA_MAX_STEPS")) {
    int cap = std::atoi(ms);
    if (cap > 0 && cap < n_steps) {
      printf("  n_steps capped at %d (DLRA_MAX_STEPS)\n", cap);
      n_steps = cap;
    }
  }

  printf("  Setup: dt=%.4e, n_steps=%d, T_steady=%.2f\n",
         dt, n_steps, T_steady);

  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  if (!fom_cache_load(N, Re, fom)) {
    printf("  No FOM cache; running FOM to steady state...\n");
    double ke_prev = 0.0;
    for (int step = 0; step < n_steps; step++) {
      fom.step();
      if ((step + 1) % 500 == 0) {
        double ke = fom.kinetic_energy();
        double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
        if (dke < 1e-6 && step > 200) break;
        ke_prev = ke;
      }
    }
    fom_cache_save(N, Re, fom);
  }
  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);

  struct RunResult {
    std::vector<int>    steps;
    std::vector<double> u_norm;
    std::vector<double> div_norm;
    double              t_wall;
    double              err_u_vs_fom;
    double              err_w_vs_fom;
    double              err_u_vs_ghia;
    double              err_w_vs_ghia;
    bool                diverged;
  };

  auto run_dlra = [&](ProjectorKind kind, const char* label) -> RunResult {
    RunResult R{};
    R.diverged = false;
    printf("\n  --- %s ---\n", label);

    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.use_phi_functions = true;
    dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();

    for (int c = 0; c < 3; c++)
      dlra.perk[c].projector_kind = kind;

    Timer timer; timer.tic();
    for (int step = 0; step < n_steps; step++) {
      dlra.step_piso_tucker();
      double unorm = dlra.Y[0].frobenius_norm();
      if (std::isnan(unorm) || unorm > 1e6) {
        printf("    DLRA DIVERGED at step %d (||u||=%.3e)\n", step, unorm);
        R.diverged = true;
        break;
      }
      if ((step + 1) % 500 == 0 || step + 1 == n_steps) {
        double d = dlra.pv_coupling.last_div_norm;
        R.steps.push_back(step + 1);
        R.u_norm.push_back(unorm);
        R.div_norm.push_back(d);
        printf("    step %d/%d, ||u||=%.3e, ||div||=%.2e\n",
               step + 1, n_steps, unorm, d);
      }
    }
    R.t_wall = timer.toc();
    printf("    done in %.1fs, diverged=%d, final ||div||=%.3e\n",
           R.t_wall, R.diverged ? 1 : 0,
           R.div_norm.empty() ? -1.0 : R.div_norm.back());

    if (!R.diverged) {
      FOMSolver dlra_fom;
      dlra_fom.init(N, N, N, h, h, h, nu, dt, U_lid);
      for (int c = 0; c < 3; c++) {
        int tot = dlra_fom.ni[c] * dlra_fom.nj[c] * dlra_fom.nk[c];
        std::vector<double> flat(tot);
        dlra.Y[c].to_full(flat.data());
        double* dst = (c == 0) ? dlra_fom.u_int.data() :
                      (c == 1) ? dlra_fom.v_int.data() : dlra_fom.w_int.data();
        for (int i = 0; i < tot; i++) dst[i] = flat[i];
      }
      std::vector<double> u_fp(Ghia::n_pts), w_fp(Ghia::n_pts);
      std::vector<double> u_dp(Ghia::n_pts), w_dp(Ghia::n_pts);
      fom.extract_u_centerline(u_fp.data(), Ghia::n_pts, Ghia::y_coords);
      fom.extract_w_centerline(w_fp.data(), Ghia::n_pts, Ghia::x_coords);
      dlra_fom.extract_u_centerline(u_dp.data(), Ghia::n_pts, Ghia::y_coords);
      dlra_fom.extract_w_centerline(w_dp.data(), Ghia::n_pts, Ghia::x_coords);

      R.err_u_vs_fom  = l2_error(u_dp.data(), u_fp.data(), Ghia::n_pts);
      R.err_w_vs_fom  = l2_error(w_dp.data(), w_fp.data(), Ghia::n_pts);
      R.err_u_vs_ghia = u_ref ? l2_error(u_dp.data(), u_ref, Ghia::n_pts) : -1.0;
      R.err_w_vs_ghia = v_ref ? l2_error(w_dp.data(), v_ref, Ghia::n_pts) : -1.0;
    }
    return R;
  };

  RunResult R_2r = run_dlra(ProjectorKind::VDeim2r,
                             "V-DEIM 2r (oblique interpolatory)");
  RunResult R_3r = run_dlra(ProjectorKind::Augmented3r,
                             "3r-augmented (oblique inclusion-exclusion)");
  RunResult R_DF = run_dlra(ProjectorKind::Orthogonal2r,
                             "Dirac-Frenkel 2r (orthogonal, Koch-Lubich 2010)");

  /* Three-column summary */
  printf("\n  ============================ Summary ============================\n");
  printf("                            %12s   %12s   %12s\n",
         "V-DEIM 2r", "3r-augmented", "DF orth 2r");
  printf("  diverged              :   %12d   %12d   %12d\n",
         (int)R_2r.diverged, (int)R_3r.diverged, (int)R_DF.diverged);
  printf("  final ||u||           :   %12.4e   %12.4e   %12.4e\n",
         R_2r.u_norm.empty() ? 0.0 : R_2r.u_norm.back(),
         R_3r.u_norm.empty() ? 0.0 : R_3r.u_norm.back(),
         R_DF.u_norm.empty() ? 0.0 : R_DF.u_norm.back());
  printf("  final ||div||         :   %12.4e   %12.4e   %12.4e\n",
         R_2r.div_norm.empty() ? 0.0 : R_2r.div_norm.back(),
         R_3r.div_norm.empty() ? 0.0 : R_3r.div_norm.back(),
         R_DF.div_norm.empty() ? 0.0 : R_DF.div_norm.back());
  printf("  err u vs FOM   (%%)    :   %12.3f   %12.3f   %12.3f\n",
         100*R_2r.err_u_vs_fom,  100*R_3r.err_u_vs_fom,  100*R_DF.err_u_vs_fom);
  printf("  err w vs FOM   (%%)    :   %12.3f   %12.3f   %12.3f\n",
         100*R_2r.err_w_vs_fom,  100*R_3r.err_w_vs_fom,  100*R_DF.err_w_vs_fom);
  printf("  err u vs Ghia  (%%)    :   %12.3f   %12.3f   %12.3f\n",
         100*R_2r.err_u_vs_ghia, 100*R_3r.err_u_vs_ghia, 100*R_DF.err_u_vs_ghia);
  printf("  err w vs Ghia  (%%)    :   %12.3f   %12.3f   %12.3f\n",
         100*R_2r.err_w_vs_ghia, 100*R_3r.err_w_vs_ghia, 100*R_DF.err_w_vs_ghia);
  printf("  wall (s)              :   %12.1f   %12.1f   %12.1f\n",
         R_2r.t_wall, R_3r.t_wall, R_DF.t_wall);

  /* Save trajectory CSV */
  char fname[256];
  snprintf(fname, 256, "data/compare_three_proj_Re%d_N%d_r%d.csv", Re, N, r_use);
  FILE* f = std::fopen(fname, "w");
  if (f) {
    fprintf(f, "step,u_norm_2r,div_norm_2r,u_norm_3r,div_norm_3r,"
                "u_norm_DF,div_norm_DF\n");
    size_t N_samp = std::max({R_2r.steps.size(), R_3r.steps.size(),
                              R_DF.steps.size()});
    for (size_t i = 0; i < N_samp; i++) {
      int step  = (i < R_2r.steps.size()) ? R_2r.steps[i]
                : (i < R_3r.steps.size()) ? R_3r.steps[i]
                : (i < R_DF.steps.size()) ? R_DF.steps[i] : -1;
      double u2 = (i < R_2r.u_norm.size())   ? R_2r.u_norm[i]   : 0.0;
      double d2 = (i < R_2r.div_norm.size()) ? R_2r.div_norm[i] : 0.0;
      double u3 = (i < R_3r.u_norm.size())   ? R_3r.u_norm[i]   : 0.0;
      double d3 = (i < R_3r.div_norm.size()) ? R_3r.div_norm[i] : 0.0;
      double uD = (i < R_DF.u_norm.size())   ? R_DF.u_norm[i]   : 0.0;
      double dD = (i < R_DF.div_norm.size()) ? R_DF.div_norm[i] : 0.0;
      fprintf(f, "%d,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n",
              step, u2, d2, u3, d3, uD, dD);
    }
    std::fclose(f);
    printf("\n  Trajectory CSV: %s\n", fname);
  }
}



/*============================================================================
 * sigma_ratio_trajectory — Phase 1 of the rank-based adaptive projector plan.
 *
 * Runs the cavity with V-DEIM 2r to steady state, logging per-step per-component
 * σ_min/σ_max of Y.core's mode unfoldings.  Output CSV used by
 * scripts/analyze_sigma_trajectory.py to pick the hysteresis thresholds.
 *
 * Output: data/sigma_ratio_Re{Re}_N{N}_r{r}.csv with columns
 *   step, comp, m0, m1, m2
 *============================================================================*/
void sigma_ratio_trajectory(int Re = 100, int r = 4, int N = 32) {
  printf("================================================================\n");
  printf("  σ-ratio trajectory, Re=%d N=%d r=%d (V-DEIM 2r)\n", Re, N, r);
  printf("================================================================\n\n");
  system("mkdir -p data");

  double L = 1.0, h = L / N, U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  double T_steady = compute_steady_time(Re);
  int n_steps = (int)(T_steady / dt) + 1;
  int r_use = std::min(r, N - 2);
  if (const char* ms = std::getenv("DLRA_MAX_STEPS")) {
    int cap = std::atoi(ms);
    if (cap > 0 && cap < n_steps) n_steps = cap;
  }
  printf("  Setup: dt=%.4e, n_steps=%d\n", dt, n_steps);

  char fname[256];
  snprintf(fname, sizeof(fname),
           "data/sigma_ratio_Re%d_N%d_r%d.csv", Re, N, r_use);
  FILE* f = std::fopen(fname, "w");
  if (!f) { fprintf(stderr, "Cannot open %s\n", fname); return; }
  fprintf(f, "step,comp,m0,m1,m2\n");
  g_sigma_ratio_csv() = f;

  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.use_phi_functions = true;
  dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
  dlra.pv_coupling.set_piso();
  for (int c = 0; c < 3; c++)
    dlra.perk[c].projector_kind = ProjectorKind::VDeim2r;

  Timer wall; wall.tic();
  for (int step = 0; step < n_steps; step++) {
    dlra.step_piso_tucker();
    double un = dlra.Y[0].frobenius_norm();
    if (std::isnan(un) || un > 1e6) {
      fprintf(stderr, "  DIVERGED at step %d (||u||=%.3e)\n", step, un);
      break;
    }
    if ((step + 1) % 500 == 0 || step + 1 == n_steps)
      printf("  step %d/%d, ||u||=%.3e\n", step + 1, n_steps, un);
  }
  double t_wall = wall.toc();

  std::fclose(f);
  g_sigma_ratio_csv() = nullptr;

  printf("\n  done in %.1fs.  Wrote %s\n", t_wall, fname);
}


/*============================================================================
 * compare_adaptive_proj — Phase 3 of the rank-based adaptive projector plan.
 *
 * Runs V-DEIM 2r, 3r-augmented, and the new Adaptive selector (σ-ratio rule
 * with Phase 1 thresholds) at given (Re, r, N).  Appends rows to the shared
 * data/proj_sweep_summary.csv with projector ∈ {VDeim2r, Augmented3r, Adaptive}.
 *
 * Adaptive run also prints the count of steps that ended up in each branch
 * (n_steps_vdeim, n_steps_3r_aug) and the total number of projector flips.
 *============================================================================*/
void compare_adaptive_proj(int Re = 100, int r = 8, int N = 64,
                           double dt_factor = 1.0) {
  printf("================================================================\n");
  printf("  Adaptive-vs-V-DEIM-vs-3r-aug, Re=%d N=%d r=%d (dt_factor=%.4f)\n",
         Re, N, r, dt_factor);
  printf("================================================================\n\n");
  system("mkdir -p data");

  double L = 1.0, h = L / N, U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt_default = cavity_dt(h, nu);
  double dt = dt_default * dt_factor;
  double T_steady = compute_steady_time(Re);
  int n_steps = (int)(T_steady / dt) + 1;
  int r_use = std::min(r, N - 2);
  if (const char* ms = std::getenv("DLRA_MAX_STEPS")) {
    int cap = std::atoi(ms);
    if (cap > 0 && cap < n_steps) n_steps = cap;
  }
  printf("  Setup: dt=%.4e (factor %.4f), n_steps=%d\n", dt, dt_factor, n_steps);

  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  if (!fom_cache_load(N, Re, fom)) {
    printf("  No FOM cache; running FOM...\n");
    double ke_prev = 0.0;
    for (int step = 0; step < n_steps; step++) {
      fom.step();
      if ((step + 1) % 500 == 0) {
        double ke = fom.kinetic_energy();
        double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
        if (dke < 1e-6 && step > 200) break;
        ke_prev = ke;
      }
    }
    fom_cache_save(N, Re, fom);
  }
  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);

  struct RunResult {
    double t_wall;
    double err_u_vs_fom, err_w_vs_fom, err_u_vs_ghia, err_w_vs_ghia;
    double final_unorm, final_div;
    uint64_t n_vdeim_steps, n_3r_steps, n_flips;
    bool diverged;
  };

  auto run_dlra = [&](ProjectorKind kind, const char* label, int dmode = 0) -> RunResult {
    RunResult R{};
    R.diverged = false;
    printf("\n  --- %s ---\n", label);
    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.use_phi_functions = true;
    dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();
    dlra.dense_ortho_mode = dmode;
    for (int c = 0; c < 3; c++)
      dlra.perk[c].projector_kind = kind;

    g_dlra_timings().reset();

    Timer timer; timer.tic();
    for (int step = 0; step < n_steps; step++) {
      dlra.step_piso_tucker();
      double unorm = dlra.Y[0].frobenius_norm();
      if (std::isnan(unorm) || unorm > 1e6) {
        printf("    DIVERGED at step %d (||u||=%.3e)\n", step, unorm);
        R.diverged = true; break;
      }
      if ((step + 1) % 500 == 0 || step + 1 == n_steps)
        printf("    step %d/%d, ||u||=%.3e, ||div||=%.2e\n",
               step + 1, n_steps, unorm, dlra.pv_coupling.last_div_norm);

      /* P3 mid-trajectory (Y,G) snapshots for transient-vs-steady analysis.
       * env DLRA_MECH_STRIDE=K + DLRA_MECH_EXPORT=<dir>; writes traj_* files. */
      const char* mdir = std::getenv("DLRA_MECH_EXPORT");
      const char* mstr = std::getenv("DLRA_MECH_STRIDE");
      if (mdir && mstr) {
        int stride = std::atoi(mstr);
        if (stride > 0 && (step % stride == 0 || step + 1 == n_steps)) {
          std::string tg(label);
          for (char& ch : tg) if (ch==' '||ch=='('||ch==')'||ch=='-'||ch=='/') ch='_';
          char b[640];
          for (int c=0;c<3;c++){
            int ni=dlra.perk[c].n[0], nj=dlra.perk[c].n[1], nk=dlra.perk[c].n[2];
            size_t tot=(size_t)ni*nj*nk;
            std::vector<double> G(tot);
            dlra.eval_convection_full(c, dlra.Y, G.data());
            std::snprintf(b,640,"%s/traj_%s_N%d_r%d_step%05d_c%d", mdir, tg.c_str(), N, r, step, c);
            { std::string dp=std::string(b)+"_dims.txt"; FILE* f=std::fopen(dp.c_str(),"w");
              if(f){std::fprintf(f,"%d %d %d %d %d %d\n",ni,nj,nk,r_use,r_use,r_use); std::fclose(f);} }
            auto wb=[](const std::string&p,const double*d,size_t n){FILE*f=std::fopen(p.c_str(),"wb"); if(f){std::fwrite(d,sizeof(double),n,f);std::fclose(f);}};
            wb(std::string(b)+"_Ycore.bin", dlra.Y[c].core.data(), (size_t)r_use*r_use*r_use);
            wb(std::string(b)+"_YU0.bin", dlra.Y[c].U[0].data.data(), (size_t)ni*r_use);
            wb(std::string(b)+"_YU1.bin", dlra.Y[c].U[1].data.data(), (size_t)nj*r_use);
            wb(std::string(b)+"_YU2.bin", dlra.Y[c].U[2].data.data(), (size_t)nk*r_use);
            wb(std::string(b)+"_G.bin", G.data(), tot);
          }
        }
      }
    }
    R.t_wall = timer.toc();
    R.final_unorm = dlra.Y[0].frobenius_norm();
    R.final_div = dlra.pv_coupling.last_div_norm;

    const auto& T = g_dlra_timings();
    R.n_vdeim_steps = T.n_steps_vdeim;
    R.n_3r_steps   = T.n_steps_3r_aug;
    R.n_flips      = T.n_adaptive_flips;

    printf("    done in %.1fs, diverged=%d\n",
           R.t_wall, R.diverged ? 1 : 0);
    if (kind == ProjectorKind::Adaptive) {
      uint64_t total = R.n_vdeim_steps + R.n_3r_steps;
      printf("    Adaptive: V-DEIM steps=%llu (%.1f%%), 3r-aug steps=%llu (%.1f%%), "
             "flips=%llu\n",
             (unsigned long long)R.n_vdeim_steps,
             total ? 100.0 * R.n_vdeim_steps / total : 0.0,
             (unsigned long long)R.n_3r_steps,
             total ? 100.0 * R.n_3r_steps / total : 0.0,
             (unsigned long long)R.n_flips);
    }

    if (!R.diverged) {
      FOMSolver dlra_fom;
      dlra_fom.init(N, N, N, h, h, h, nu, dt, U_lid);
      for (int c = 0; c < 3; c++) {
        int tot = dlra_fom.ni[c] * dlra_fom.nj[c] * dlra_fom.nk[c];
        std::vector<double> flat(tot);
        dlra.Y[c].to_full(flat.data());
        double* dst = (c == 0) ? dlra_fom.u_int.data() :
                      (c == 1) ? dlra_fom.v_int.data() : dlra_fom.w_int.data();
        for (int i = 0; i < tot; i++) dst[i] = flat[i];
      }
      std::vector<double> u_fp(Ghia::n_pts), w_fp(Ghia::n_pts);
      std::vector<double> u_dp(Ghia::n_pts), w_dp(Ghia::n_pts);
      fom.extract_u_centerline(u_fp.data(), Ghia::n_pts, Ghia::y_coords);
      fom.extract_w_centerline(w_fp.data(), Ghia::n_pts, Ghia::x_coords);
      dlra_fom.extract_u_centerline(u_dp.data(), Ghia::n_pts, Ghia::y_coords);
      dlra_fom.extract_w_centerline(w_dp.data(), Ghia::n_pts, Ghia::x_coords);
      R.err_u_vs_fom  = l2_error(u_dp.data(), u_fp.data(), Ghia::n_pts);
      R.err_w_vs_fom  = l2_error(w_dp.data(), w_fp.data(), Ghia::n_pts);
      R.err_u_vs_ghia = u_ref ? l2_error(u_dp.data(), u_ref, Ghia::n_pts) : -1.0;
      R.err_w_vs_ghia = v_ref ? l2_error(w_dp.data(), v_ref, Ghia::n_pts) : -1.0;
    }

    /* ---- 2026-06 mechanism instrumentation (env-gated, no-op by default) ----
     * I1: clean DLRA metric  ||Y - T_r(X_FOM)||_F  (projector error, isolating
     *     the irreducible modeling error ||X_FOM - T_r X_FOM||).
     * I4: export final (Y, G(Y)) per component + on-state tangential/normal
     *     residual split, for offline operator-level analysis (P2).
     * Both keyed on DLRA_MECH_EXPORT=<dir>. */
    if (!R.diverged) {
      const char* mech_dir = std::getenv("DLRA_MECH_EXPORT");
      if (mech_dir) {
        std::string tag(label);
        for (char& ch : tag) if (ch==' '||ch=='('||ch==')'||ch=='-'||ch=='/') ch='_';
        { char tagm[600]; std::snprintf(tagm,600,"%s_m%d", tag.c_str(), dlra_aug_trunc_mult()); tag=tagm; }
        auto wbin = [](const std::string& p, const double* d, size_t n){
          FILE* f=std::fopen(p.c_str(),"wb"); if(f){std::fwrite(d,sizeof(double),n,f); std::fclose(f);} };

        double proj_num=0, proj_den=0, clean_num=0, clean_den=0, model_num=0, model_den=0;
        char base[512];
        for (int c=0;c<3;c++){
          int ni=fom.ni[c], nj=fom.nj[c], nk=fom.nk[c];
          size_t tot=(size_t)ni*nj*nk;
          std::vector<double> ydense(tot), Tr_dense(tot);
          dlra.Y[c].to_full(ydense.data());
          const std::vector<double>& xf = (c==0)?fom.u_int:(c==1)?fom.v_int:fom.w_int;
          TuckerTensor3D Tr = TuckerTensor3D::hosvd(xf.data(), ni,nj,nk, r_use,r_use,r_use);
          Tr.to_full(Tr_dense.data());
          for(size_t i=0;i<tot;i++){
            double dP=ydense[i]-xf[i];      proj_num +=dP*dP; proj_den +=xf[i]*xf[i];
            double dC=ydense[i]-Tr_dense[i];clean_num+=dC*dC; clean_den+=Tr_dense[i]*Tr_dense[i];
            double dM=xf[i]-Tr_dense[i];    model_num+=dM*dM; model_den+=xf[i]*xf[i];
          }
          /* on-state convection field G(Y) and its Dirac-Frenkel tangential /
           * normal split.  GT = Pi_{T_Y} G (orthogonal proj onto the TANGENT
           * space, not the superspace W); rho = (I - Pi_{T_Y}) G. */
          std::vector<double> G(tot), GT(tot);
          dlra.eval_convection_full(c, dlra.Y, G.data());
          TuckerTensor3D GT_tk = ObliqueTuckerProjector::project_tucker_orthogonal_dense(
              dlra.Y[c], G.data(), ni,nj,nk, 2*r_use,2*r_use,2*r_use);
          GT_tk.to_full(GT.data());
          double nG=0,nGT=0,nrho=0;
          for(size_t i=0;i<tot;i++){nG+=G[i]*G[i]; nGT+=GT[i]*GT[i]; double rr=G[i]-GT[i]; nrho+=rr*rr;}
          /* export Y (core + factors, fixture format) and G (dense, row-major) */
          std::snprintf(base,512,"%s/mech_%s_N%d_r%d_df%.4f_c%d", mech_dir, tag.c_str(), N, r, dt_factor, c);
          { std::string dp=std::string(base)+"_dims.txt"; FILE* f=std::fopen(dp.c_str(),"w");
            if(f){std::fprintf(f,"%d %d %d %d %d %d\n",ni,nj,nk,r_use,r_use,r_use); std::fclose(f);} }
          wbin(std::string(base)+"_Ycore.bin", dlra.Y[c].core.data(), (size_t)r_use*r_use*r_use);
          wbin(std::string(base)+"_YU0.bin", dlra.Y[c].U[0].data.data(), (size_t)ni*r_use);
          wbin(std::string(base)+"_YU1.bin", dlra.Y[c].U[1].data.data(), (size_t)nj*r_use);
          wbin(std::string(base)+"_YU2.bin", dlra.Y[c].U[2].data.data(), (size_t)nk*r_use);
          wbin(std::string(base)+"_G.bin", G.data(), tot);
          wbin(std::string(base)+"_Xfom.bin", xf.data(), tot);   /* FOM field for alignment test */
          std::printf("    [mech c%d] ||G||=%.4e ||Pi_T G||(bias proxy)=%.4e ||rho||(normal resid)=%.4e\n",
                      c, std::sqrt(nG), std::sqrt(nGT), std::sqrt(nrho));
        }
        double clean_err = std::sqrt(clean_num/(clean_den+1e-300));
        double proj_err  = std::sqrt(proj_num /(proj_den +1e-300));
        double model_err = std::sqrt(model_num/(model_den+1e-300));
        std::printf("    [mech] clean ||Y-T_r X_FOM||/||T_r X_FOM|| = %.4e | "
                    "vs full FOM = %.4e | modeling ||X-T_r X||/||X|| = %.4e\n",
                    clean_err, proj_err, model_err);
        std::string mp=std::string(mech_dir)+"/proj_mech_2026-06.csv";
        bool newf=(std::fopen(mp.c_str(),"r")==NULL);
        FILE* mf=std::fopen(mp.c_str(),"a");
        if(mf){ if(newf) std::fprintf(mf,"Re,N,r,dt_factor,projector,clean_err,proj_err_vs_fom,model_err,centerline_u_err,wall_s\n");
          std::fprintf(mf,"%d,%d,%d,%.4f,%s,%.6e,%.6e,%.6e,%.6e,%.1f\n",
                       Re,N,r,dt_factor,tag.c_str(),clean_err,proj_err,model_err,R.err_u_vs_fom,R.t_wall);
          std::fclose(mf); }
      }
    }
    return R;
  };

  RunResult R_2r = run_dlra(ProjectorKind::VDeim2r,    "V-DEIM 2r");
  RunResult R_3r = run_dlra(ProjectorKind::Augmented3r, "3r-augmented");
  RunResult R_ad = run_dlra(ProjectorKind::Adaptive,   "Adaptive (σ-ratio)");
  /* 2026-06 gold-standard orthogonal trajectories (mechanism study, env-gated). */
  if (std::getenv("DLRA_RUN_ORTHO")) {
    run_dlra(ProjectorKind::VDeim2r, "Ortho-DF (Pi_T discard rho)", 1);
    run_dlra(ProjectorKind::VDeim2r, "Ortho-W (superspace)",       2);
  }

  printf("\n  ============================== Summary ==============================\n");
  printf("                          %14s %14s %14s\n",
         "V-DEIM 2r", "3r-aug", "Adaptive");
  printf("  diverged              : %14d %14d %14d\n",
         (int)R_2r.diverged, (int)R_3r.diverged, (int)R_ad.diverged);
  printf("  final ||u||           : %14.4e %14.4e %14.4e\n",
         R_2r.final_unorm, R_3r.final_unorm, R_ad.final_unorm);
  printf("  final ||div||         : %14.4e %14.4e %14.4e\n",
         R_2r.final_div, R_3r.final_div, R_ad.final_div);
  printf("  err u vs FOM   (%%)    : %14.3f %14.3f %14.3f\n",
         100*R_2r.err_u_vs_fom, 100*R_3r.err_u_vs_fom, 100*R_ad.err_u_vs_fom);
  printf("  err w vs FOM   (%%)    : %14.3f %14.3f %14.3f\n",
         100*R_2r.err_w_vs_fom, 100*R_3r.err_w_vs_fom, 100*R_ad.err_w_vs_fom);
  printf("  err u vs Ghia  (%%)    : %14.3f %14.3f %14.3f\n",
         100*R_2r.err_u_vs_ghia, 100*R_3r.err_u_vs_ghia, 100*R_ad.err_u_vs_ghia);
  printf("  err w vs Ghia  (%%)    : %14.3f %14.3f %14.3f\n",
         100*R_2r.err_w_vs_ghia, 100*R_3r.err_w_vs_ghia, 100*R_ad.err_w_vs_ghia);
  printf("  wall (s)              : %14.1f %14.1f %14.1f\n",
         R_2r.t_wall, R_3r.t_wall, R_ad.t_wall);
  printf("  Adaptive picks        : %14s %14s %llu V-DEIM, %llu 3r-aug, %llu flips\n",
         "", "",
         (unsigned long long)R_ad.n_vdeim_steps,
         (unsigned long long)R_ad.n_3r_steps,
         (unsigned long long)R_ad.n_flips);

  /* Append summary rows. */
  {
    const char* sum_path = "data/proj_sweep_summary.csv";
    bool new_file = (std::fopen(sum_path, "r") == NULL);
    FILE* sf = std::fopen(sum_path, "a");
    if (sf) {
      if (new_file) {
        fprintf(sf, "Re,N,r,dt_factor,tau,projector,wall_s,"
                    "u_err_FOM,w_err_FOM,u_err_Ghia,w_err_Ghia,"
                    "final_unorm,final_div,diverged\n");
      }
      auto write_row = [&](const char* proj, const RunResult& R) {
        fprintf(sf, "%d,%d,%d,%.6f,0,%s,%.3f,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%d\n",
                Re, N, r_use, dt_factor, proj, R.t_wall,
                R.err_u_vs_fom, R.err_w_vs_fom,
                R.err_u_vs_ghia, R.err_w_vs_ghia,
                R.final_unorm, R.final_div, R.diverged ? 1 : 0);
      };
      write_row("VDeim2r",     R_2r);
      write_row("Augmented3r", R_3r);
      write_row("Adaptive",    R_ad);
      std::fclose(sf);
    }
  }
}

/*============================================================================
 * cavity_ortho_vs_vdeim — Session-2 controlled three-way projection comparison.
 *
 * Carries the robust orthogonal-projection DLRA (Session 1's reference method)
 * to the 3D incompressible lid-driven cavity and benchmarks the paper's three
 * methods at one operating point:
 *
 *   FOM             — full-order reference (loaded from cache; no recompute)
 *   DLRA-orthogonal — Dirac-Frenkel dense orthogonal projection of the
 *                     convection (project_tucker_orthogonal_dense, O(n^3));
 *                     the ACCURACY REFERENCE.  Optional superspace Pi_W variant
 *                     (Ortho-W, env DLRA_CAV_ORTHOW) is accuracy-equivalent.
 *   DLRA-V-DEIM     — oblique interpolatory projection of the convection
 *                     sampled at DEIM slices (sub-n^3); the EFFICIENT surrogate.
 *
 * CONTROLLED COMPARISON: every DLRA method uses the SAME Lawson exp-midpoint
 * PERK2 backbone (apply_exp diffusion, exact + rank-preserving), the SAME dt,
 * grid, PISO pressure coupling, and initial condition (srand(42)).  They differ
 * ONLY in the convection projection.  This isolates the projection effect.
 *   - V-DEIM  : step_perk2_deim_tucker   (use_phi_functions=false)
 *   - Ortho-* : step_perk2_ortho_forced  (dense_ortho_mode=1 DF / =2 W)
 * Both call apply_exp identically; the discriminator is the convection RHS.
 *
 * Per-method diagnostics (CSV data/cavity_ortho_vs_vdeim.csv):
 *   clean ||Y - T_r X_FOM||/||T_r X_FOM||  (projector error; isolates the
 *      modeling floor ||X_FOM - T_r X_FOM||/||X_FOM||),
 *   centerline u/w vs FOM and vs Ghia, relative divergence ||div u||/||u||,
 *   kinetic energy (and ratio to FOM), ||u||_F, wall + ms/step, steps-to-steady,
 *   and the profiler split (convection / diffusion / Poisson ms per step).
 *
 * Steady-state early-stop: each method stops when the half-energy
 * 1/2 sum_c ||Y_c||^2 changes by < DLRA_STEADY_TOL (default 1e-7) over a
 * 200-step window (>= 400 steps), the SAME criterion for every method.
 * Set DLRA_STEADY_TOL=0 to run the full T_steady horizon.
 *
 * Env knobs: DLRA_CAV_ORTHOW (add Ortho-W), DLRA_CAV_IE (add IE / 3r-aug
 * oblique), DLRA_CAV_VDEIM_PHI (add phi-Krylov V-DEIM for backbone-independence),
 * DLRA_MAX_STEPS (cap), DLRA_STEADY_TOL, DLRA_CAV_CSV (output path),
 * DLRA_FOM_CACHE_SUFFIX (FOM cache suffix).
 *============================================================================*/
void cavity_ortho_vs_vdeim(int Re, int N, double dt_factor,
                           const std::vector<int>& ranks) {
  printf("================================================================\n");
  printf("  Cavity ortho-vs-V-DEIM (controlled), Re=%d N=%d dt_factor=%.4f\n",
         Re, N, dt_factor);
  printf("================================================================\n\n");
  system("mkdir -p data");

  double L = 1.0, h = L / N, U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt_default = cavity_dt(h, nu);
  double dt = dt_default * dt_factor;
  double T_steady = compute_steady_time(Re);
  int n_steps = (int)(T_steady / dt) + 1;
  if (const char* ms = std::getenv("DLRA_MAX_STEPS")) {
    int cap = std::atoi(ms);
    if (cap > 0 && cap < n_steps) n_steps = cap;
  }
  double ke_tol = 1e-7;
  if (const char* t = std::getenv("DLRA_STEADY_TOL")) ke_tol = std::atof(t);
  const int ke_stride = 200, min_steps = 400;
  printf("  Setup: dt=%.4e, n_steps(max)=%d, steady_tol=%.1e\n",
         dt, n_steps, ke_tol);

  /* FOM reference (cache required — N=128 cache exists). */
  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  /* DLRA_CAV_NOFOM: stability-only probe (e.g. dt-refinement with no matching
     FOM cache) — run the methods, report divergence/||u||/||div||, skip the
     FOM-relative metrics (clean, centerline-vs-FOM, KE-ratio). */
  bool has_fom = fom_cache_load(N, Re, fom);
  if (!has_fom && !std::getenv("DLRA_CAV_NOFOM")) {
    printf("  ERROR: no FOM cache for N=%d Re=%d; run the FOM first "
           "(or set DLRA_CAV_NOFOM for a stability-only probe).\n", N, Re);
    return;
  }
  double fom_ke = has_fom ? fom.kinetic_energy() : 0.0;
  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);
  std::vector<double> u_fp(Ghia::n_pts), w_fp(Ghia::n_pts);
  double fom_u_ghia = -1.0, fom_w_ghia = -1.0, fom_unorm = 0.0;
  if (has_fom) {
    fom.extract_u_centerline(u_fp.data(), Ghia::n_pts, Ghia::y_coords);
    fom.extract_w_centerline(w_fp.data(), Ghia::n_pts, Ghia::x_coords);
    fom_u_ghia = u_ref ? l2_error(u_fp.data(), u_ref, Ghia::n_pts) : -1.0;
    fom_w_ghia = v_ref ? l2_error(w_fp.data(), v_ref, Ghia::n_pts) : -1.0;
    for (double x : fom.u_int) fom_unorm += x*x;
    for (double x : fom.v_int) fom_unorm += x*x;
    for (double x : fom.w_int) fom_unorm += x*x;
    fom_unorm = std::sqrt(fom_unorm);
    printf("  FOM(cache): KE=%.6e, ||u||=%.4f, u-vs-Ghia=%.3f%%, w-vs-Ghia=%.3f%%\n\n",
           fom_ke, fom_unorm, 100*fom_u_ghia, 100*fom_w_ghia);
  } else {
    printf("  [NOFOM] stability-only probe: FOM-relative metrics skipped.\n\n");
  }

  /* CSV */
  std::string csv = std::getenv("DLRA_CAV_CSV")
      ? std::getenv("DLRA_CAV_CSV") : "data/cavity_ortho_vs_vdeim.csv";
  bool newf = (std::fopen(csv.c_str(), "r") == NULL);
  FILE* cf = std::fopen(csv.c_str(), "a");
  if (cf && newf)
    std::fprintf(cf, "Re,N,r,dt_factor,method,steps,diverged,wall_s,ms_per_step,"
        "clean_err,proj_err_fom,model_err,u_err_fom,w_err_fom,u_err_ghia,w_err_ghia,"
        "div_rel,KE,KE_ratio_fom,unorm,conv_ms_step,diff_ms_step,poisson_ms_step\n");

  struct Method { const char* name; ProjectorKind kind; int dmode; bool phi; };
  std::vector<Method> methods = {
    {"V-DEIM",   ProjectorKind::VDeim2r,    0, false},  /* dense-exp + oblique */
    {"Ortho-DF", ProjectorKind::VDeim2r,    1, false},  /* dense-exp + DF dense */
  };
  if (std::getenv("DLRA_CAV_ORTHOW"))
    methods.push_back({"Ortho-W", ProjectorKind::VDeim2r, 2, false});
  if (std::getenv("DLRA_CAV_IE"))
    methods.push_back({"IE", ProjectorKind::Augmented3r, 0, false});
  if (std::getenv("DLRA_CAV_VDEIM_PHI"))
    methods.push_back({"V-DEIM-phi", ProjectorKind::VDeim2r, 0, true});
  /* Session-3: V-DEIM predictor + tangent-Stokes (Leray) corrector. */
  if (std::getenv("DLRA_CAV_TANGENT_STOKES"))
    methods.push_back({"V-DEIM-TS", ProjectorKind::VDeim2r, 0, false});
  /* Single-method selection for parallel launching (one process per run). */
  if (const char* only = std::getenv("DLRA_CAV_ONLY")) {
    std::vector<Method> filt;
    for (const Method& M : methods)
      if (std::string(M.name) == only) filt.push_back(M);
    if (!filt.empty()) methods = filt;
    else { printf("  DLRA_CAV_ONLY=%s matched no method; running all.\n", only); }
  }

  for (int r : ranks) {
    int r_use = std::min(r, N - 2);
    printf("  ===================== rank r=%d =====================\n", r_use);
    for (const Method& M : methods) {
      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.use_phi_functions = M.phi;
      /* Quasi-2D Ghia validation: free-slip spanwise (y) walls => y-invariant flow,
       * mid-plane is the 2D cavity (exact Ghia reference).  Must be set BEFORE init. */
      if (const char* e = std::getenv("DLRA_CAV_SPANWISE"))
        dlra.spanwise_freeslip = (std::string(e) == "freeslip");
      /* Quasi-2D: the flow is y-invariant => RANK-1 in the spanwise (y) mode.  This is BOTH the
       * cleaner low-rank test AND essential for stability: with a full y-rank the spanwise
       * (Taylor-Goertler) instability is represented and grows, blowing up at higher rank.  It
       * also makes the precond's y-dimension trivial (much cheaper). */
      int ry = dlra.spanwise_freeslip ? 1 : r_use;
      dlra.init(N, N, N, h, h, h, nu, dt, r_use, ry, r_use, U_lid);
      int poisson_L = 30;
      if (const char* e = std::getenv("DLRA_CAV_POISSON_L")) poisson_L = std::atoi(e);
      dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, ry, r_use, poisson_L);
      dlra.pv_coupling.set_piso();
      dlra.dense_ortho_mode = M.dmode;
      for (int c = 0; c < 3; c++) dlra.perk[c].projector_kind = M.kind;

      /* Session-3 tangent-Stokes corrector (swaps the manifold Helmholtz couple). */
      dlra.use_tangent_stokes = (std::string(M.name) == "V-DEIM-TS");
      if (dlra.use_tangent_stokes) {
        dlra.pv_coupling.ts_rpre  = 4 * r_use;   /* draft: rp=4r adequate at N=128 */
        dlra.pv_coupling.ts_rwork = 2 * r_use;
        dlra.pv_coupling.ts_kmax  = 20;
        dlra.pv_coupling.ts_eps   = 1e-6;
        if (const char* e = std::getenv("DLRA_TS_RPRE"))  dlra.pv_coupling.ts_rpre  = std::atoi(e);
        if (const char* e = std::getenv("DLRA_TS_RWORK")) dlra.pv_coupling.ts_rwork = std::atoi(e);
        if (const char* e = std::getenv("DLRA_TS_KMAX"))  dlra.pv_coupling.ts_kmax  = std::atoi(e);
        if (const char* e = std::getenv("DLRA_TS_EPS"))   dlra.pv_coupling.ts_eps   = std::atof(e);
        if (std::getenv("DLRA_TS_VDEIM")) dlra.pv_coupling.ts_vdeim_apply = true;
        if (const char* e = std::getenv("DLRA_TS_IR")) dlra.pv_coupling.poisson.ir_mult = std::atoi(e);
        if (std::getenv("DLRA_TS_WARMSTART")) dlra.pv_coupling.ts_warmstart = true;
        if (const char* e = std::getenv("DLRA_TS_EXACTPRE")) { dlra.pv_coupling.ts_exact_precond = std::atoi(e) != 0; dlra.pv_coupling.ts_precond_auto = false; }
        if (const char* e = std::getenv("DLRA_TS_FASTPROJ")) dlra.pv_coupling.ts_fastproj = std::atoi(e) != 0;
        if (const char* e = std::getenv("DLRA_TS_PRECOND_EPS")) dlra.pv_coupling.ts_precond_eps = std::atof(e);
        if (const char* e = std::getenv("DLRA_TS_PRECOND_L"))   dlra.pv_coupling.ts_precond_L   = std::atoi(e);
        if (const char* e = std::getenv("DLRA_TS_PRECOND_IR"))  dlra.pv_coupling.ts_precond_ir  = std::atoi(e);
        if (const char* e = std::getenv("DLRA_TS_PRECOND_RP"))  dlra.pv_coupling.ts_precond_rp  = std::atoi(e);
        if (std::getenv("DLRA_TS_RANDHOSVD")) dlra.pv_coupling.ts_randhosvd = true;
      }

      g_timings().reset();
      g_timings().enabled = true;  /* ScopedTimer overhead is sub-us/step */

      int prog_stride = 1000;
      if (const char* ps = std::getenv("DLRA_PROGRESS_STRIDE")) {
        int v = std::atoi(ps); if (v > 0) prog_stride = v;
      }
      Timer timer; timer.tic();
      double ke_prev = 0.0;
      int ke_below = 0;                /* C5: consecutive KE-plateau checks (sustained steady) */
      int steps_run = n_steps;
      bool diverged = false;
      for (int step = 0; step < n_steps; step++) {
        dlra.step_piso_tucker();
        double un = dlra.Y[0].frobenius_norm();
        if (std::isnan(un) || un > 1e6) {
          printf("      [%-10s r%d] step %d/%d ||u||=%.4e div=%.2e (DIVERGING)\n",
                 M.name, r_use, step + 1, n_steps, un, dlra.pv_coupling.last_div_norm);
          std::fflush(stdout);
          diverged = true; steps_run = step + 1; break;
        }
        if ((step + 1) % prog_stride == 0 || step + 1 == n_steps) {
          if (dlra.use_tangent_stokes)
            printf("      [%-10s r%d] step %d/%d ||u||=%.4e div_in=%.2e div_ts=%.2e div_ret=%.2e it=%d\n",
                   M.name, r_use, step + 1, n_steps, un,
                   dlra.pv_coupling.last_div_norm, dlra.pv_coupling.last_div_norm_ts,
                   dlra.pv_coupling.last_div_norm_ts_ret, dlra.pv_coupling.last_ts_iters);
          else
            printf("      [%-10s r%d] step %d/%d ||u||=%.4e div=%.2e\n",
                   M.name, r_use, step + 1, n_steps, un,
                   dlra.pv_coupling.last_div_norm);
          std::fflush(stdout);
        }
        if (ke_tol > 0 && (step + 1) % ke_stride == 0 && step + 1 >= min_steps) {
          double a = dlra.Y[0].frobenius_norm(), b = dlra.Y[1].frobenius_norm(),
                 c = dlra.Y[2].frobenius_norm();
          double ke = 0.5 * (a*a + b*b + c*c);
          double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
          /* C5: require SUSTAINED stationarity (>=3 consecutive plateau checks, i.e. KE flat
           * over >=600 steps) to reject a transient false plateau. */
          ke_below = (dke < ke_tol) ? (ke_below + 1) : 0;
          if (ke_below >= 3) { steps_run = step + 1; break; }
          ke_prev = ke;
        }
      }
      double wall = timer.toc();
      g_timings().n_steps = steps_run;

      /* ---- diagnostics ---- */
      double clean_err = -1, proj_err = -1, model_err = -1;
      double u_err_fom = -1, w_err_fom = -1, u_err_ghia = -1, w_err_ghia = -1;
      double div_rel = -1, ke_dlra = -1, unorm = -1;
      if (!diverged) {
        /* clean / proj / modeling-floor metrics (need the cached FOM field) */
        if (has_fom) {
          double cn=0, cd=0, pn=0, pd=0, mn=0, md=0;
          for (int c = 0; c < 3; c++) {
            int ni=fom.ni[c], nj=fom.nj[c], nk=fom.nk[c];
            size_t tot=(size_t)ni*nj*nk;
            std::vector<double> yd(tot), trd(tot);
            dlra.Y[c].to_full(yd.data());
            const std::vector<double>& xf = (c==0)?fom.u_int:(c==1)?fom.v_int:fom.w_int;
            TuckerTensor3D Tr = TuckerTensor3D::hosvd(xf.data(), ni,nj,nk, r_use,r_use,r_use);
            Tr.to_full(trd.data());
            for (size_t i=0;i<tot;i++){
              double dp=yd[i]-xf[i];   pn+=dp*dp; pd+=xf[i]*xf[i];
              double dc=yd[i]-trd[i];  cn+=dc*dc; cd+=trd[i]*trd[i];
              double dm=xf[i]-trd[i];  mn+=dm*dm; md+=xf[i]*xf[i];
            }
          }
          clean_err = std::sqrt(cn/(cd+1e-300));
          proj_err  = std::sqrt(pn/(pd+1e-300));
          model_err = std::sqrt(mn/(md+1e-300));
        }

        /* reconstruct into a container for centerline + KE + divergence */
        FOMSolver rec; rec.init(N, N, N, h, h, h, nu, dt, U_lid);
        for (int c = 0; c < 3; c++) {
          int tot = rec.ni[c]*rec.nj[c]*rec.nk[c];
          std::vector<double> flat(tot);
          dlra.Y[c].to_full(flat.data());
          double* dst = (c==0)?rec.u_int.data():(c==1)?rec.v_int.data():rec.w_int.data();
          for (int i=0;i<tot;i++) dst[i]=flat[i];
        }
        std::vector<double> u_dp(Ghia::n_pts), w_dp(Ghia::n_pts);
        rec.extract_u_centerline(u_dp.data(), Ghia::n_pts, Ghia::y_coords);
        rec.extract_w_centerline(w_dp.data(), Ghia::n_pts, Ghia::x_coords);
        if (has_fom) {
          u_err_fom = l2_error(u_dp.data(), u_fp.data(), Ghia::n_pts);
          w_err_fom = l2_error(w_dp.data(), w_fp.data(), Ghia::n_pts);
        }
        u_err_ghia = u_ref ? l2_error(u_dp.data(), u_ref, Ghia::n_pts) : -1.0;
        w_err_ghia = v_ref ? l2_error(w_dp.data(), v_ref, Ghia::n_pts) : -1.0;
        ke_dlra = rec.kinetic_energy();

        /* C2: dump the TS centerline profile (z,u_ghia,u_fom,u_dlra,x,w_ghia,w_fom,w_dlra)
         * for the Ghia-overlay figure; reuses the exact field the error is computed from.
         * Suffix fs/ns distinguishes Track A (free-slip quasi-2D) from Track B (no-slip 3D). */
        if (std::getenv("DLRA_CAV_PROFILE") && std::string(M.name) == "V-DEIM-TS" && u_ref && v_ref) {
          const char* sp = std::getenv("DLRA_CAV_SPANWISE");
          char pf[256];
          snprintf(pf, sizeof(pf), "data/ts_Re%d_N%d_r%d_%s.csv", Re, N, r_use,
                   (sp && std::string(sp) == "freeslip") ? "fs" : "ns");
          write_combined_profile_csv(pf, N, Re, r_use, u_ref, v_ref,
                                     has_fom ? u_fp.data() : nullptr,
                                     has_fom ? w_fp.data() : nullptr,
                                     u_dp.data(), w_dp.data());
        }

        /* relative divergence of the corrected DLRA field (no FOM needed) */
        TuckerTensor3D divtk = compute_divergence_tucker(
            dlra.Y[0], dlra.Y[1], dlra.Y[2], h, h, h);
        double a=dlra.Y[0].frobenius_norm(), b=dlra.Y[1].frobenius_norm(),
               c2=dlra.Y[2].frobenius_norm();
        unorm = std::sqrt(a*a+b*b+c2*c2);
        div_rel = divtk.frobenius_norm() / (unorm + 1e-30);
      }

      /* profiler split (ms/step): convection / diffusion / Poisson */
      const auto& T = g_timings();
      double conv_ms = ((M.dmode != 0) ? T.ortho_conv : T.deim_project)
                       * 1000.0 / std::max(steps_run, 1);
      double diff_ms = T.diffusion_exp * 1000.0 / std::max(steps_run, 1);
      double pois_ms = T.poisson * 1000.0 / std::max(steps_run, 1);
      double ms_step = wall * 1000.0 / std::max(steps_run, 1);

      printf("    %-10s steps=%5d %s wall=%7.1fs (%.1f ms/step) "
             "clean=%.4e u/FOM=%.3f%% div=%.2e KE/FOM=%.4f\n",
             M.name, steps_run, diverged?"DIVERGED":"        ", wall, ms_step,
             clean_err, 100*u_err_fom, div_rel, ke_dlra/(fom_ke+1e-30));
      printf("               conv=%.1f ms/step  diff=%.1f  poisson=%.1f  "
             "(u/Ghia=%.2f%% w/Ghia=%.2f%% model=%.4e)\n",
             conv_ms, diff_ms, pois_ms, 100*u_err_ghia, 100*w_err_ghia, model_err);
      if (dlra.use_tangent_stokes) {
        double sy_tot = T.sy_total*1000.0/std::max(steps_run,1);
        double sy_prj = T.sy_projection*1000.0/std::max(steps_run,1);
        double sy_pre = T.sy_precond*1000.0/std::max(steps_run,1);
        double sy_res = std::max(sy_tot - sy_prj - sy_pre, 0.0);
        double den = sy_tot + 1e-30;
        printf("               TS corrector=%.1f ms/step [proj=%.1f(%.0f%%) precond=%.1f(%.0f%%) resid=%.1f(%.0f%%)] "
               "iters=%d div_in=%.2e div_ts=%.2e div_ret=%.2e\n",
               sy_tot, sy_prj, 100*sy_prj/den, sy_pre, 100*sy_pre/den, sy_res, 100*sy_res/den,
               dlra.pv_coupling.last_ts_iters, dlra.pv_coupling.last_div_norm,
               dlra.pv_coupling.last_div_norm_ts, dlra.pv_coupling.last_div_norm_ts_ret);
      }

      if (cf) {
        std::fprintf(cf, "%d,%d,%d,%.6f,%s,%d,%d,%.3f,%.3f,"
            "%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.3f,%.3f,%.3f\n",
            Re, N, r_use, dt_factor, M.name, steps_run, diverged?1:0, wall, ms_step,
            clean_err, proj_err, model_err, u_err_fom, w_err_fom, u_err_ghia, w_err_ghia,
            div_rel, ke_dlra, ke_dlra/(fom_ke+1e-30), unorm, conv_ms, diff_ms, pois_ms);
        std::fflush(cf);
      }
    }
    printf("\n");
  }
  if (cf) std::fclose(cf);
  printf("  Wrote %s\n", csv.c_str());
}

/*============================================================================
 * cavity_rank_adaptive_demo — Session-2 demonstration of the recommendation.
 *
 * Rank-adaptive V-DEIM on the lid-driven cavity: start from a low rank r_init,
 * grow the per-component velocity rank by energy-based truncation (tolerance
 * tol, bounds [r_min,r_max]) so the iterate keeps the structure the developing
 * flow needs.  Because V-DEIM never diverges, the rank can be grown freely ---
 * the orthogonal projection, by contrast, would blow up while climbing through
 * the under-resolved band (\S the report).  Logs r(t), ||u||, ||div u||/||u||
 * to a TSV for plotting; reports the accuracy reached at the adapted rank.
 *============================================================================*/
/* fomref N Re: compute and cache the reference of DLRA_REF=fft:... for the
 * rank-sweep grid and step at the steady time of Re (no DLRA), so that
 * campaigns running several consumers in parallel do not race to build it. */
void benchmark_fomref(int N, int Re) {
  double h = 1.0 / N, U_lid = 1.0, nu = U_lid / Re, dt = cavity_dt(h, nu);
  int n_steps = (int)(compute_steady_time(Re) / dt) + 1;
  system("mkdir -p data");
  FOMSolver fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  if (fom_cache_load(N, Re, fom)) { printf("  cache present: %s\n", fom_cache_path(N, Re).c_str()); return; }
  if (!run_spectral_reference(N, Re, nu, dt, n_steps, U_lid, fom)) {
    printf("  fomref needs DLRA_REF=fft:<scheme>:<inc|noninc>\n");
    return;
  }
  fom_cache_save(N, Re, fom);
  printf("  wrote %s (t=%.3f, KE=%.8e)\n", fom_cache_path(N, Re).c_str(), fom.time, fom.kinetic_energy());
}

void cavity_rank_adaptive_demo(int Re, int N, double tol, int r_init,
                               int r_min, int r_max) {
  printf("================================================================\n");
  printf("  Rank-adaptive V-DEIM demo: Re=%d N=%d tol=%.1e r_init=%d r in [%d,%d]\n",
         Re, N, tol, r_init, r_min, r_max);
  printf("================================================================\n");
  system("mkdir -p data/s2_adapt");
  double L=1.0, h=L/N, U_lid=1.0, nu=U_lid*L/Re;
  double dt = cavity_dt(h, nu);
  double T_steady = compute_steady_time(Re);
  int n_steps = (int)(T_steady/dt)+1;
  if (const char* ms = std::getenv("DLRA_MAX_STEPS")) { int c=atoi(ms); if(c>0&&c<n_steps)n_steps=c; }
  int p_rank = std::min(r_max, N-2);

  /* M-f anisotropy protocol (PUBLICATION_PLAN.md): the seed of the 1e-8
   * isotropic start-up perturbation is a knob so the discovered ranks can be
   * checked across seeds; the committed default (42) is what every other
   * mode uses. */
  unsigned seed = 42;
  if (const char* e = std::getenv("DLRA_SEED")) seed = (unsigned)std::atoi(e);
  srand(seed);
  DLRAMomentum dlra;
  dlra.use_phi_functions = true;                  /* phi-Krylov (lucky-Krylov) */
  dlra.init(N,N,N,h,h,h,nu,dt,r_init,r_init,r_init,U_lid);
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, p_rank,p_rank,p_rank, 30);
  dlra.pv_coupling.set_piso();
  for (int c=0;c<3;c++) dlra.perk[c].projector_kind = ProjectorKind::VDeim2r;

  std::string tsv = std::getenv("DLRA_ADAPT_TSV") ? std::getenv("DLRA_ADAPT_TSV")
                    : "data/s2_adapt/rank_history.tsv";
  FILE* f = std::fopen(tsv.c_str(),"w");
  /* Columns 1-7 are the historical layout (archives/projection_investigation
   * reads them); the nine per-mode ranks and the kinetic energy are appended
   * so the anisotropy table (mode-by-mode ranks, steady-window averages) can
   * be built from the history rather than from an end-of-run snapshot. */
  std::fprintf(f, "step\ttime\tr_u\tr_v\tr_w\tunorm\tdiv_rel"
                  "\tu_r0\tu_r1\tu_r2\tv_r0\tv_r1\tv_r2\tw_r0\tw_r1\tw_r2\tke\n");
  printf("  dt=%.3e n_steps=%d p_rank=%d seed=%u\n", dt, n_steps, p_rank, seed);

  bool diverged=false;
  for (int step=0; step<n_steps; step++) {
    dlra.step_simple_tucker_adaptive(tol, r_min, r_max);
    double a=dlra.Y[0].frobenius_norm(), b=dlra.Y[1].frobenius_norm(), c2=dlra.Y[2].frobenius_norm();
    double un=std::sqrt(a*a+b*b+c2*c2);
    if (std::isnan(un)||un>1e6){ printf("  DIVERGED at step %d\n",step+1); diverged=true; break; }
    if ((step+1)%10==0 || step==0 || step+1==n_steps) {
      TuckerTensor3D divtk = compute_divergence_tucker(dlra.Y[0],dlra.Y[1],dlra.Y[2], h,h,h);
      double dr = divtk.frobenius_norm()/(un+1e-30);
      /* log the MAX mode-rank per component (the rank envelope; mode-0 alone
       * misses the growth, since the flow's structure lives in other modes). */
      auto rmax=[](const TuckerTensor3D& Y){ return std::max(std::max(Y.r[0],Y.r[1]),Y.r[2]); };
      double ke = 0.5*un*un*h*h*h;   /* volume-weighted discrete kinetic energy */
      std::fprintf(f, "%d\t%.5f\t%d\t%d\t%d\t%.6e\t%.6e"
                      "\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.6e\n",
                   step+1, dlra.time, rmax(dlra.Y[0]), rmax(dlra.Y[1]), rmax(dlra.Y[2]), un, dr,
                   dlra.Y[0].r[0],dlra.Y[0].r[1],dlra.Y[0].r[2],
                   dlra.Y[1].r[0],dlra.Y[1].r[1],dlra.Y[1].r[2],
                   dlra.Y[2].r[0],dlra.Y[2].r[1],dlra.Y[2].r[2], ke);
      std::fflush(f);
      if ((step+1)%100==0 || step+1==n_steps) {
        printf("  step %d/%d t=%.3f  u=(%d,%d,%d) v=(%d,%d,%d) w=(%d,%d,%d)  KE=%.4e div=%.2e\n",
               step+1,n_steps, dlra.time,
               dlra.Y[0].r[0],dlra.Y[0].r[1],dlra.Y[0].r[2],
               dlra.Y[1].r[0],dlra.Y[1].r[1],dlra.Y[1].r[2],
               dlra.Y[2].r[0],dlra.Y[2].r[1],dlra.Y[2].r[2], ke, dr);
        fflush(stdout);
      }
    }
  }
  std::fclose(f);
  printf("  final rank r_u=(%d,%d,%d) r_v=(%d,%d,%d) r_w=(%d,%d,%d) diverged=%d\n",
         dlra.Y[0].r[0],dlra.Y[0].r[1],dlra.Y[0].r[2],
         dlra.Y[1].r[0],dlra.Y[1].r[1],dlra.Y[1].r[2],
         dlra.Y[2].r[0],dlra.Y[2].r[1],dlra.Y[2].r[2], diverged?1:0);

  /* Reference: the cached same-grid FOM, or with DLRA_REF=fft:<scheme>:<inc>
   * the spectral FOM, run here on a cache miss.  The adaptive stepper is the
   * fixed-rank step with the energy rounding (since 2026-12-02), so its
   * full-rank limit is DLRA_REF=fft:etd2:inc, the fixed-rank reference; with
   * DLRA_ADAPT_STEPPER=lawson (the Lawson exponential midpoint of every
   * adaptive result before) it is DLRA_REF=fft:lawson:inc. */
  FOMSolver fom; fom.init(N,N,N,h,h,h,nu,dt,U_lid);
  bool have_ref = !diverged && fom_cache_load(N,Re,fom);
  if (!diverged && !have_ref && run_spectral_reference(N, Re, nu, dt,
        (int)(compute_steady_time(Re)/dt)+1, U_lid, fom)) {
    fom_cache_save(N, Re, fom);
    have_ref = true;
  }
  if (have_ref) {
    double cn=0,cd=0,rn=0,rd=0;
    for (int c=0;c<3;c++){
      int ni=fom.ni[c],nj=fom.nj[c],nk=fom.nk[c]; size_t tot=(size_t)ni*nj*nk;
      std::vector<double> yd(tot),trd(tot); dlra.Y[c].to_full(yd.data());
      const std::vector<double>& xf=(c==0)?fom.u_int:(c==1)?fom.v_int:fom.w_int;
      TuckerTensor3D Tr=TuckerTensor3D::hosvd(xf.data(),ni,nj,nk,
                          dlra.Y[c].r[0],dlra.Y[c].r[1],dlra.Y[c].r[2]);
      Tr.to_full(trd.data());
      for(size_t i=0;i<tot;i++){double d=yd[i]-trd[i]; cn+=d*d; cd+=trd[i]*trd[i];}
      for(size_t i=0;i<tot;i++){double d=yd[i]-xf[i]; rn+=d*d; rd+=xf[i]*xf[i];}
    }
    printf("  clean ||Y - T_r X_FOM||/||.|| at the adapted rank = %.4e\n",
           std::sqrt(cn/(cd+1e-300)));
    printf("  ||Y - X_FOM||/||X_FOM|| (untruncated reference)   = %.4e\n",
           std::sqrt(rn/(rd+1e-300)));
  }
  printf("  Wrote %s\n", tsv.c_str());
}

/*============================================================================
 * 2r-vs-3r projector EQUIVALENCE check (rank4 branch).
 *
 * Question: are V-DEIM (2r) and inclusion-exclusion (3r) the same operator
 * mathematically, or do they differ as oblique projectors?
 *
 *   - Both target T_Y M_r as range.
 *   - Both are oblique (non-orthogonal).
 *   - An oblique projector is determined by range AND null space.
 *
 * If diff = ||Pi_3r[Z] - Pi_2r[Z]||_F / ||Z||_F is ~1e-15, they're the
 * same operator (the empirical accuracy gap must come from downstream
 * HOSVD truncation, not the projector).  If diff is non-trivial, they
 * really are different oblique projectors with the same range.
 *
 * Inputs: small N=16 r=4, random Y in M_r (orthonormalised), random
 * dense Z (not in T_Y M_r).  All densified for entry-wise comparison.
 *
 *   ./benchmark_dlra diag_projector_compare [N] [r] [n_trials]
 *============================================================================*/
void diag_projector_compare(int N = 16, int r = 4, int n_trials = 3) {
  printf("================================================================\n");
  printf("  2r V-DEIM vs 3r-augmented EQUIVALENCE test (N=%d, r=%d)\n",
         N, r);
  printf("================================================================\n\n");

  std::mt19937 rng(2026);
  std::normal_distribution<double> nrm(0.0, 1.0);

  printf("  trial   ||Pi_2r[Z]||/||Z||   ||Pi_3r[Z]||/||Z||   "
         "||Pi_3r-Pi_2r||/||Z||   ||Z-Pi_2r||/||Z||   ||Z-Pi_3r||/||Z||\n");

  for (int trial = 0; trial < n_trials; trial++) {
    /* Build a random tangent base point Y in M_r (orthonormalise) */
    TuckerTensor3D Y;
    Y.init(N, N, N, r, r, r);
    for (int m = 0; m < 3; m++)
      for (int j = 0; j < r; j++)
        for (int i = 0; i < N; i++) Y.U[m](i, j) = nrm(rng);
    Y.reorthogonalize();
    for (auto& v : Y.core) v = nrm(rng);

    /* Build a random dense Z (not in T_Y M_r in general) */
    std::vector<double> Z(N * N * N);
    for (int i = 0; i < N * N * N; i++) Z[i] = nrm(rng);
    double normZ = 0.0;
    for (double v : Z) normZ += v * v;
    normZ = std::sqrt(normZ);

    /* Slice callback over the dense Z */
    auto eval_slice = [&Z, N](int mode, int idx, double* slice_out) {
      if (mode == 0)
        for (int j = 0; j < N; j++)
          for (int k = 0; k < N; k++)
            slice_out[j * N + k] = Z[(size_t)idx * N * N + j * N + k];
      else if (mode == 1)
        for (int i = 0; i < N; i++)
          for (int k = 0; k < N; k++)
            slice_out[i * N + k] = Z[(size_t)i * N * N + idx * N + k];
      else
        for (int i = 0; i < N; i++)
          for (int j = 0; j < N; j++)
            slice_out[i * N + j] = Z[(size_t)i * N * N + j * N + idx];
    };

    /* Build the V-DEIM projector at Y */
    ObliqueTuckerProjector proj;
    proj.build(Y.U);

    /* Apply both projectors */
    TuckerTensor3D Pi_2r = proj.project_tucker_interpolatory(
        Y, eval_slice, N, N, N, 2*r, 2*r, 2*r);
    TuckerTensor3D Pi_3r = proj.project_tucker_augmented(
        eval_slice, N, N, N, 3*r, 3*r, 3*r);

    /* Densify both for entry-wise comparison */
    std::vector<double> Pi_2r_full(N * N * N);
    std::vector<double> Pi_3r_full(N * N * N);
    Pi_2r.to_full(Pi_2r_full.data());
    Pi_3r.to_full(Pi_3r_full.data());

    double norm_Pi_2r = 0, norm_Pi_3r = 0, diff_2r_3r = 0;
    double res_2r = 0, res_3r = 0;
    for (int i = 0; i < N * N * N; i++) {
      norm_Pi_2r  += Pi_2r_full[i] * Pi_2r_full[i];
      norm_Pi_3r  += Pi_3r_full[i] * Pi_3r_full[i];
      double d23 = Pi_3r_full[i] - Pi_2r_full[i];
      diff_2r_3r += d23 * d23;
      double e2  = Z[i] - Pi_2r_full[i];
      double e3  = Z[i] - Pi_3r_full[i];
      res_2r += e2 * e2;
      res_3r += e3 * e3;
    }
    norm_Pi_2r  = std::sqrt(norm_Pi_2r);
    norm_Pi_3r  = std::sqrt(norm_Pi_3r);
    diff_2r_3r  = std::sqrt(diff_2r_3r);
    res_2r      = std::sqrt(res_2r);
    res_3r      = std::sqrt(res_3r);

    printf("  %5d   %.4e          %.4e          %.4e             "
           "%.4e          %.4e\n",
           trial,
           norm_Pi_2r / normZ,
           norm_Pi_3r / normZ,
           diff_2r_3r / normZ,
           res_2r / normZ,
           res_3r / normZ);
  }

  printf("\n  Interpretation:\n");
  printf("    ||Pi_3r - Pi_2r|| / ||Z||  ~ 1e-15  => same operator "
         "(differences must come from HOSVD downstream)\n");
  printf("    ||Pi_3r - Pi_2r|| / ||Z||  >> 1e-10 => different oblique "
         "projectors (same range, different null spaces)\n");

  /* Sanity: apply both to a known tangent vector and confirm both fix it */
  printf("\n  Sanity check (apply each projector to v in T_Y M_r):\n");
  /* Build a tangent vector: take Y itself.  Y in M_r is also in its own
     tangent space (every point of a smooth manifold lies in its tangent
     space at that point via the trivial inclusion).  Both projectors
     should return Y unchanged (up to representation differences). */
  TuckerTensor3D Y_random; /* fresh random Y for this sanity */
  Y_random.init(N, N, N, r, r, r);
  for (int m = 0; m < 3; m++)
    for (int j = 0; j < r; j++)
      for (int i = 0; i < N; i++) Y_random.U[m](i, j) = nrm(rng);
  Y_random.reorthogonalize();
  for (auto& v : Y_random.core) v = nrm(rng);

  /* Use Y_random as both base point AND the input Z */
  ObliqueTuckerProjector proj2;
  proj2.build(Y_random.U);

  std::vector<double> Y_full(N * N * N);
  Y_random.to_full(Y_full.data());
  auto eval_slice_Y = [&Y_full, N](int mode, int idx, double* sl) {
    if (mode == 0)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++)
          sl[j * N + k] = Y_full[(size_t)idx * N * N + j * N + k];
    else if (mode == 1)
      for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++)
          sl[i * N + k] = Y_full[(size_t)i * N * N + idx * N + k];
    else
      for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
          sl[i * N + j] = Y_full[(size_t)i * N * N + j * N + idx];
  };
  TuckerTensor3D Pi_2r_on_Y = proj2.project_tucker_interpolatory(
      Y_random, eval_slice_Y, N, N, N, 2*r, 2*r, 2*r);
  TuckerTensor3D Pi_3r_on_Y = proj2.project_tucker_augmented(
      eval_slice_Y, N, N, N, 3*r, 3*r, 3*r);

  std::vector<double> P2_full(N * N * N), P3_full(N * N * N);
  Pi_2r_on_Y.to_full(P2_full.data());
  Pi_3r_on_Y.to_full(P3_full.data());

  double normY = 0, fix2r = 0, fix3r = 0;
  for (int i = 0; i < N * N * N; i++) {
    normY += Y_full[i] * Y_full[i];
    fix2r += (Y_full[i] - P2_full[i]) * (Y_full[i] - P2_full[i]);
    fix3r += (Y_full[i] - P3_full[i]) * (Y_full[i] - P3_full[i]);
  }
  normY = std::sqrt(normY);
  fix2r = std::sqrt(fix2r) / normY;
  fix3r = std::sqrt(fix3r) / normY;
  printf("    ||Y - Pi_2r[Y]|| / ||Y||  = %.4e   (should be ~1e-15)\n", fix2r);
  printf("    ||Y - Pi_3r[Y]|| / ||Y||  = %.4e   (should be ~1e-15)\n", fix3r);
}

/*============================================================================
 * 2r-vs-3r dt sweep — strict temporal convergence test (rank4 branch).
 *
 * For each projector (2r V-DEIM and 3r-augmented) at fixed (Re, r, N),
 * sweep dt over {dt_base, dt_base/2, dt_base/4, ..., dt_base/2^(L-1)}
 * with each integrated to the same physical T_final.  Reference for each
 * projector: that projector's result at the smallest dt.  Computes
 * relative L2 error of u between each level and its self-reference, plus
 * the observed convergence order between consecutive levels.
 *
 *   ./benchmark_dlra dt_sweep_2r_3r [Re] [r] [N] [dt_levels] [T_final]
 *
 * Default: Re=100, r=4, N=128, dt_levels=4, T_final=0.1.  Writes a CSV at
 * data/dt_sweep_2r_3r_Re{Re}_N{N}_r{r}.csv with columns
 *   method,dt,err_self_ref,order,final_div,final_unorm,n_steps,wall_s.
 *
 * "Clean temporal convergence" = err scales as O(dt^p) for some p > 0
 * across at least two adjacent dt levels.  If err stays flat regardless
 * of dt, the rank-truncation floor dominates (the diagnosis from
 * session 1) and no projector change will help.
 *============================================================================*/
void dt_sweep_2r_3r(int Re = 100, int r = 4, int N = 128,
                     int dt_levels = 4, double T_final = 0.1) {
  printf("================================================================\n");
  printf("  dt sweep 2r-vs-3r at Re=%d r=%d N=%d, %d levels, T_final=%.3f\n",
         Re, r, N, dt_levels, T_final);
  printf("================================================================\n\n");
  system("mkdir -p data");

  double L = 1.0, h = L / N, U_lid = 1.0;
  double nu = U_lid * L / Re;
  double dt_base = cavity_dt(h, nu);
  int r_use = std::min(r, N - 2);

  /* Per-run snapshot for cross-dt error computation */
  struct Run {
    double dt;
    int    n_steps;
    double wall_s;
    double final_unorm;
    double final_div;
    std::vector<double> uvw[3]; /* dense interior arrays per component */
    int dims[3][3];             /* (ni, nj, nk) per component */
    bool diverged;
  };

  auto run_one = [&](ProjectorKind kind, double dt) -> Run {
    Run R{};
    R.dt = dt;
    R.n_steps = (int)(T_final / dt) + 1;
    R.diverged = false;

    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.use_phi_functions = true;
    dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();
    for (int c = 0; c < 3; c++)
      dlra.perk[c].projector_kind = kind;

    /* Capture interior dims for the snapshot */
    FOMSolver shadow;
    shadow.init(N, N, N, h, h, h, nu, dt, U_lid);
    for (int c = 0; c < 3; c++) {
      R.dims[c][0] = shadow.ni[c];
      R.dims[c][1] = shadow.nj[c];
      R.dims[c][2] = shadow.nk[c];
    }

    Timer timer; timer.tic();
    for (int step = 0; step < R.n_steps; step++) {
      dlra.step_piso_tucker();
      double unorm = dlra.Y[0].frobenius_norm();
      if (std::isnan(unorm) || unorm > 1e6) {
        R.diverged = true; break;
      }
    }
    R.wall_s = timer.toc();
    R.final_unorm = dlra.Y[0].frobenius_norm();
    R.final_div   = dlra.pv_coupling.last_div_norm;

    /* Snapshot final velocity (dense) for error computation */
    if (!R.diverged) {
      for (int c = 0; c < 3; c++) {
        int tot = R.dims[c][0] * R.dims[c][1] * R.dims[c][2];
        R.uvw[c].resize(tot);
        dlra.Y[c].to_full(R.uvw[c].data());
      }
    }
    const char* label = (kind == ProjectorKind::VDeim2r)      ? "2r-VDEIM "
                       : (kind == ProjectorKind::Augmented3r)  ? "3r-augmnt"
                                                                : "DF-orth  ";
    printf("    %s dt=%.3e n_steps=%d done in %.1fs "
           "(||u||=%.3e, ||div||=%.3e, div=%d)\n",
           label,
           dt, R.n_steps, R.wall_s, R.final_unorm, R.final_div,
           R.diverged ? 1 : 0);
    return R;
  };

  auto rel_err = [](const Run& a, const Run& ref) -> double {
    double num2 = 0.0, den2 = 0.0;
    for (int c = 0; c < 3; c++) {
      int tot = ref.uvw[c].size();
      for (int i = 0; i < tot; i++) {
        double d = a.uvw[c][i] - ref.uvw[c][i];
        num2 += d * d;
        den2 += ref.uvw[c][i] * ref.uvw[c][i];
      }
    }
    return std::sqrt(num2 / std::max(1e-30, den2));
  };

  /* For each projector, run dt sweep and produce a self-referenced
     convergence table. */
  std::vector<double> dts(dt_levels);
  for (int k = 0; k < dt_levels; k++) dts[k] = dt_base / std::pow(2.0, k);
  /* Reference at dt_base / 2^dt_levels (one below the test sweep). */
  double dt_ref = dt_base / std::pow(2.0, dt_levels);

  printf("  dt sweep:");
  for (double dt : dts) printf(" %.3e", dt);
  printf("\n  reference dt: %.3e\n\n", dt_ref);

  /* Open output CSV */
  char fname[256];
  snprintf(fname, 256, "data/dt_sweep_2r_3r_Re%d_N%d_r%d.csv", Re, N, r_use);
  FILE* csv = std::fopen(fname, "w");
  if (csv) fprintf(csv,
      "method,dt,err_self_ref,order,final_div,final_unorm,n_steps,wall_s\n");

  for (int pass = 0; pass < 2; pass++) {
    ProjectorKind kind = (pass == 0) ? ProjectorKind::VDeim2r
                                      : ProjectorKind::Augmented3r;
    const char* tag = (pass == 0) ? "2r-VDEIM" : "3r-augmented";
    printf("  ----- %s -----\n", tag);

    std::vector<Run> runs;
    for (double dt : dts) runs.push_back(run_one(kind, dt));
    printf("  Reference (smaller dt, same projector):\n");
    Run ref = run_one(kind, dt_ref);

    printf("  Convergence table (%s):\n", tag);
    printf("  %-12s %-12s %-12s %-12s %-12s %-10s\n",
           "dt", "err", "order", "final_div", "final_unorm", "wall_s");
    double prev_err = 0.0;
    for (size_t k = 0; k < runs.size(); k++) {
      double err = ref.diverged || runs[k].diverged ? -1.0
                                                     : rel_err(runs[k], ref);
      double order = (k > 0 && prev_err > 0 && err > 0)
          ? std::log(prev_err / err) / std::log(2.0) : 0.0;
      printf("  %-12.4e %-12.4e %-12.3f %-12.3e %-12.3e %-10.1f\n",
             runs[k].dt, err, order, runs[k].final_div, runs[k].final_unorm,
             runs[k].wall_s);
      if (csv) fprintf(csv, "%s,%.6e,%.6e,%.3f,%.6e,%.6e,%d,%.1f\n",
                       tag, runs[k].dt, err, order, runs[k].final_div,
                       runs[k].final_unorm, runs[k].n_steps, runs[k].wall_s);
      prev_err = err;
    }
    /* Also log the reference row */
    if (csv) fprintf(csv, "%s,%.6e,%.6e,%.3f,%.6e,%.6e,%d,%.1f\n",
                     tag, ref.dt, 0.0, 0.0, ref.final_div, ref.final_unorm,
                     ref.n_steps, ref.wall_s);
    printf("\n");
  }
  if (csv) std::fclose(csv);
  printf("  Sweep CSV: %s\n", fname);
}

/*============================================================================
 * Paper campaign 3: Higher Reynolds numbers (Tables tab:higher_re, tab:rank_vs_re)
 *
 * For Re={100,400,1000} at fixed N: runs FOM once, then rank sweep r={4,6,8,12}.
 * Reports Ghia errors, FOM errors, divergence, timing.
 *============================================================================*/
void paper_higher_re(int N = 64) {
  printf("================================================================\n");
  printf("  Paper: Higher-Re Rank Sweep, N=%d\n", N);
  printf("================================================================\n\n");

  system("mkdir -p data");

  int re_vals[] = {100, 400, 1000};
  int rank_vals[] = {4, 6, 8, 12};

  for (int Re : re_vals) {
    printf("\n  ========== Re = %d ==========\n", Re);

    const double* u_ref = Ghia::get_u_ref(Re);
    const double* v_ref = Ghia::get_v_ref(Re);
    if (!u_ref || !v_ref) {
      printf("  No Ghia data for Re=%d, skipping.\n", Re);
      continue;
    }

    double L = 1.0, h = L / N, U_lid = 1.0;
    double nu = U_lid * L / Re;
    double dt = cavity_dt(h, nu);
    double T_steady = compute_steady_time(Re);
    int n_steps = (int)(T_steady / dt) + 1;

    /* Run (or load cached) FOM once for this Re */
    printf("  Running FOM (Re=%d, N=%d, T=%.0f, %d steps)...\n", Re, N, T_steady, n_steps);
    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    Timer timer; timer.tic();
    double t_fom;
    if (fom_cache_load(N, Re, fom)) {
      t_fom = timer.toc();
    } else {
      double ke_prev = 0.0;
      for (int step = 0; step < n_steps; step++) {
        fom.step();
        if ((step + 1) % 1000 == 0) {
          double ke = fom.kinetic_energy();
          double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
          printf("    FOM step %d/%d, KE=%.6e, dKE/KE=%.2e\n", step+1, n_steps, ke, dke);
          if (dke < 1e-6 && step > 500) { printf("    converged\n"); break; }
          ke_prev = ke;
        }
      }
      t_fom = timer.toc();
      fom_cache_save(N, Re, fom);
    }
    printf("  FOM done: %.1fs\n", t_fom);

    std::vector<double> u_fom_p(Ghia::n_pts), w_fom_p(Ghia::n_pts);
    fom.extract_u_centerline(u_fom_p.data(), Ghia::n_pts, Ghia::y_coords);
    fom.extract_w_centerline(w_fom_p.data(), Ghia::n_pts, Ghia::x_coords);

    double fom_ue = l2_error(u_fom_p.data(), u_ref, Ghia::n_pts);
    double fom_we = l2_error(w_fom_p.data(), v_ref, Ghia::n_pts);
    printf("  FOM vs Ghia: u=%.2f%%, w=%.2f%%\n\n", fom_ue*100, fom_we*100);

    /* Rank sweep */
    printf("  %-4s %8s %8s %8s %8s %10s %6s %8s\n",
           "r", "u_ghia", "w_ghia", "u_fom", "w_fom", "div", "KE", "time(s)");
    printf("  %-4s %8s %8s %8s %8s %10s %6s %8s\n",
           "----", "--------", "--------", "--------", "--------", "----------", "------", "--------");

    for (int r : rank_vals) {
      int r_use = std::min(r, N - 2);
      printf("  Running DLRA r=%d...\n", r_use);

      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
      dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
      dlra.pv_coupling.set_piso();

      timer.tic();
      bool diverged = false;
      double ke_final = 0.0;
      for (int step = 0; step < n_steps; step++) {
        dlra.step_piso_tucker();
        double norm = dlra.Y[0].frobenius_norm();
        if (std::isnan(norm) || norm > 1e6) {
          printf("    DLRA DIVERGED at step %d\n", step);
          diverged = true;
          break;
        }
        if ((step + 1) % 1000 == 0)
          printf("    step %d/%d, ||u||=%.4e, div=%.2e\n",
                 step+1, n_steps, norm, dlra.pv_coupling.last_div_norm);
      }
      double t_dlra = timer.toc();

      if (diverged) {
        printf("  %-4d  DIVERGED\n", r_use);
        continue;
      }

      /* Extract profiles */
      FOMSolver dlra_fom;
      dlra_fom.init(N, N, N, h, h, h, nu, dt, U_lid);
      for (int c = 0; c < 3; c++) {
        int tot = dlra_fom.ni[c] * dlra_fom.nj[c] * dlra_fom.nk[c];
        std::vector<double> flat(tot);
        dlra.Y[c].to_full(flat.data());
        double* dst = (c == 0) ? dlra_fom.u_int.data() :
                      (c == 1) ? dlra_fom.v_int.data() : dlra_fom.w_int.data();
        for (int i = 0; i < tot; i++) dst[i] = flat[i];
      }

      std::vector<double> u_dlra_p(Ghia::n_pts), w_dlra_p(Ghia::n_pts);
      dlra_fom.extract_u_centerline(u_dlra_p.data(), Ghia::n_pts, Ghia::y_coords);
      dlra_fom.extract_w_centerline(w_dlra_p.data(), Ghia::n_pts, Ghia::x_coords);

      double ue_g = l2_error(u_dlra_p.data(), u_ref, Ghia::n_pts);
      double we_g = l2_error(w_dlra_p.data(), v_ref, Ghia::n_pts);
      double ue_f = l2_error(u_dlra_p.data(), u_fom_p.data(), Ghia::n_pts);
      double we_f = l2_error(w_dlra_p.data(), w_fom_p.data(), Ghia::n_pts);

      /* Compute KE from DLRA */
      double ke = 0.0;
      for (int c = 0; c < 3; c++) {
        int tot = dlra_fom.ni[c] * dlra_fom.nj[c] * dlra_fom.nk[c];
        double* arr = (c == 0) ? dlra_fom.u_int.data() :
                      (c == 1) ? dlra_fom.v_int.data() : dlra_fom.w_int.data();
        for (int i = 0; i < tot; i++) ke += arr[i] * arr[i];
      }
      ke *= 0.5 * h * h * h;
      ke_final = ke;

      printf("  %-4d %7.2f%% %7.2f%% %7.2f%% %7.2f%% %10.2e %.4f %7.1fs\n",
             r_use, ue_g*100, we_g*100, ue_f*100, we_f*100,
             dlra.pv_coupling.last_div_norm, ke_final, t_dlra);

      /* Write CSV for figure */
      char fname[256];
      snprintf(fname, 256, "data/profiles_Re%d_N%d_r%d.csv", Re, N, r_use);
      write_combined_profile_csv(fname, N, Re, r_use, u_ref, v_ref,
                                 u_fom_p.data(), w_fom_p.data(),
                                 u_dlra_p.data(), w_dlra_p.data());
    }
  }
  printf("\n");
}

/*============================================================================
 * Paper campaign 4: Export centerline profiles for Figure (ghia_profiles.pdf)
 *
 * For Re={100,400,1000}: runs FOM + DLRA at (N,r), exports combined CSV.
 * Thin wrapper — if paper_higher_re already ran, data files exist.
 *============================================================================*/
void paper_profiles(int N = 64, int r = 8) {
  printf("================================================================\n");
  printf("  Paper: Export Centerline Profiles, N=%d, r=%d\n", N, r);
  printf("================================================================\n\n");

  system("mkdir -p data");

  /* Check if files already exist from paper_higher_re */
  int re_vals[] = {100, 400, 1000};
  bool need_run = false;
  for (int Re : re_vals) {
    char fname[256];
    snprintf(fname, 256, "data/profiles_Re%d_N%d_r%d.csv", Re, N, r);
    FILE* fp = fopen(fname, "r");
    if (fp) {
      fclose(fp);
      printf("  Found %s (already exists)\n", fname);
    } else {
      need_run = true;
    }
  }

  if (!need_run) {
    printf("\n  All profile CSVs already exist. Skipping computation.\n");
    printf("  Run: python paper/plot_ghia_profiles.py --data-dir data --N %d --r %d\n\n", N, r);
    return;
  }

  /* Need to compute — run the full higher-Re campaign at this (N, r) */
  for (int Re : re_vals) {
    char fname[256];
    snprintf(fname, 256, "data/profiles_Re%d_N%d_r%d.csv", Re, N, r);
    FILE* fp = fopen(fname, "r");
    if (fp) { fclose(fp); continue; }

    printf("\n  Computing Re=%d...\n", Re);

    const double* u_ref = Ghia::get_u_ref(Re);
    const double* v_ref = Ghia::get_v_ref(Re);
    if (!u_ref || !v_ref) continue;

    double L = 1.0, h = L / N, U_lid = 1.0;
    double nu = U_lid * L / Re;
    double dt = cavity_dt(h, nu);
    double T_steady = compute_steady_time(Re);
    int n_steps = (int)(T_steady / dt) + 1;
    int r_use = std::min(r, N - 2);

    /* FOM */
    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    double ke_prev = 0.0;
    for (int step = 0; step < n_steps; step++) {
      fom.step();
      if ((step + 1) % 1000 == 0) {
        double ke = fom.kinetic_energy();
        double dke = (ke_prev > 0) ? std::abs(ke - ke_prev) / (ke + 1e-30) : 1.0;
        printf("    FOM step %d/%d, KE=%.6e\n", step+1, n_steps, ke);
        if (dke < 1e-6 && step > 500) break;
        ke_prev = ke;
      }
    }

    /* DLRA */
    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, 30);
    dlra.pv_coupling.set_piso();
    bool diverged = false;
    for (int step = 0; step < n_steps; step++) {
      dlra.step_piso_tucker();
      double norm = dlra.Y[0].frobenius_norm();
      if (std::isnan(norm) || norm > 1e6) { diverged = true; break; }
      if ((step + 1) % 1000 == 0)
        printf("    DLRA step %d/%d, ||u||=%.4e\n", step+1, n_steps, norm);
    }

    if (diverged) {
      printf("  Re=%d: DLRA diverged, skipping.\n", Re);
      continue;
    }

    /* Extract and write */
    FOMSolver dlra_fom;
    dlra_fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    for (int c = 0; c < 3; c++) {
      int tot = dlra_fom.ni[c] * dlra_fom.nj[c] * dlra_fom.nk[c];
      std::vector<double> flat(tot);
      dlra.Y[c].to_full(flat.data());
      double* dst = (c == 0) ? dlra_fom.u_int.data() :
                    (c == 1) ? dlra_fom.v_int.data() : dlra_fom.w_int.data();
      for (int i = 0; i < tot; i++) dst[i] = flat[i];
    }

    std::vector<double> u_fom_p(Ghia::n_pts), w_fom_p(Ghia::n_pts);
    std::vector<double> u_dlra_p(Ghia::n_pts), w_dlra_p(Ghia::n_pts);
    fom.extract_u_centerline(u_fom_p.data(), Ghia::n_pts, Ghia::y_coords);
    fom.extract_w_centerline(w_fom_p.data(), Ghia::n_pts, Ghia::x_coords);
    dlra_fom.extract_u_centerline(u_dlra_p.data(), Ghia::n_pts, Ghia::y_coords);
    dlra_fom.extract_w_centerline(w_dlra_p.data(), Ghia::n_pts, Ghia::x_coords);

    write_combined_profile_csv(fname, N, Re, r_use, u_ref, v_ref,
                               u_fom_p.data(), w_fom_p.data(),
                               u_dlra_p.data(), w_dlra_p.data());
  }

  printf("\n  Done. Generate figure with:\n");
  printf("  python paper/plot_ghia_profiles.py --data-dir data --N %d --r %d\n\n", N, r);
}

/*============================================================================
 * Paper: profiling breakdown of DLRA PISO pipeline
 *
 * Runs n_steps at each grid size and reports timing breakdown
 * for each sub-operation (convection slices, DEIM projection,
 * diffusion exponential, Tucker arithmetic, Poisson solve,
 * pressure gradient, velocity correction).
 *============================================================================*/
void paper_profiling(int r = 4) {
  printf("================================================================\n");
  printf("  Paper: PISO Profiling Breakdown, r=%d\n", r);
  printf("================================================================\n\n");

  for (int N : {32, 48, 64, 96, 128}) {
    double L = 1.0, h = L / N;
    double Re = 100.0, U_lid = 1.0, nu_val = U_lid / Re;
    double dt = cavity_dt(h, nu_val);
    int r_use = std::min(r, N-2);
    int L_poisson = (N >= 128) ? 50 : 30;
    int n_warmup = 3, n_measure = (N >= 96) ? 5 : 10;

    printf("  N=%d (dt=%.3e, L_poisson=%d)\n", N, dt, L_poisson);

    /* Initialize solver */
    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu_val, dt,
              r_use, r_use, r_use, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO,
                       r_use, r_use, r_use, L_poisson);
    dlra.pv_coupling.set_piso();

    /* Warm up */
    for (int s = 0; s < n_warmup; s++)
      dlra.step_piso_tucker();

    /* Profile */
    g_timings().reset();
    g_timings().enabled = true;
    Timer timer;
    timer.tic();
    for (int s = 0; s < n_measure; s++)
      dlra.step_piso_tucker();
    double wall_ms = timer.toc() * 1000.0;
    g_timings().n_steps = n_measure;
    g_timings().enabled = false;

    char label[64];
    snprintf(label, sizeof(label), "N=%d, r=%d", N, r_use);
    g_timings().print(label);
    printf("  Wall total: %.2f ms (%.2f ms/step)\n\n", wall_ms, wall_ms/n_measure);
  }
}

/*============================================================================
 * Benchmark: Taylor-Green Vortex (periodic BCs)
 *
 * 3D TGV on [0, 2π]³ with periodic BCs:
 *   u = sin(x)cos(y)cos(z) * exp(-3νt)
 *   v = -cos(x)sin(y)cos(z) * exp(-3νt)
 *   w = 0
 *
 * Tests transient accuracy against analytic solution.
 * Compares FOM and DLRA at multiple N and reports L2 errors.
 *============================================================================*/
void benchmark_taylor_green(int N = 32, int r = 4) {
  printf("================================================================\n");
  printf("  Taylor-Green Vortex: N=%d, r=%d, periodic BCs\n", N, r);
  printf("================================================================\n\n");

  double Lbox = 2.0 * M_PI, h = Lbox / N;
  double nu = 0.01;
  /* Stability: CFL for explicit convection in 3D (u_max~1 for TGV) */
  double dt = std::min(0.1 * h, 0.1 * h * h / nu);
  double T_final = 1.0;
  int n_steps = (int)(T_final / dt) + 1;
  int r_use = std::min(r, N);

  /* Stokes reference field, evaluated at the STAGGERED MAC positions the
   * solver actually stores:
   *   u[i,j,k] at (i.h,       (j+1/2).h, (k+1/2).h)   -- x-face
   *   v[i,j,k] at ((i+1/2).h,  j.h,      (k+1/2).h)   -- y-face
   *   w[i,j,k] at ((i+1/2).h, (j+1/2).h,  k.h)        -- z-face
   *
   * NOTE (2026-08-20): this used to be built on CELL-CENTRED coordinates and
   * was reassigned to the staggered form only AFTER u_exact had been filled,
   * so the reported field errors compared a staggered solution against a
   * cell-centred reference.  That dead assignment contributed a fixed,
   * rank-independent floor of 2*sin(h/4) (= 9.81e-02 at N=32) to every
   * u-error/v-error ever printed by this benchmark.  It is now defined once,
   * staggered, before any use.  KE was never affected: KE0 was computed after
   * the reassignment and so always used the correct positions. */
  std::function<void(double, double*, double*, double*)> analytic_u;
  analytic_u = [&](double t, double* u, double* v, double* w) {
    double decay = std::exp(-3.0 * nu * t);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          int idx = i * N * N + j * N + k;
          double xf = i * h, yc_ = (j + 0.5) * h, zc_ = (k + 0.5) * h;
          u[idx] =  std::sin(xf) * std::cos(yc_) * std::cos(zc_) * decay;
          double xc_ = (i + 0.5) * h, yf = j * h;
          v[idx] = -std::cos(xc_) * std::sin(yf) * std::cos(zc_) * decay;
          w[idx] = 0.0;
        }
  };

  /* L2 error computation */
  auto l2_error = [&](const double* num, const double* ref, int total) {
    double err = 0.0, nrm = 0.0;
    for (int i = 0; i < total; i++) {
      err += (num[i] - ref[i]) * (num[i] - ref[i]);
      nrm += ref[i] * ref[i];
    }
    return (nrm > 0) ? std::sqrt(err / nrm) : std::sqrt(err);
  };

  int total = N * N * N;

  /* Analytic solution at T */
  std::vector<double> u_exact(total), v_exact(total), w_exact(total);
  analytic_u(n_steps * dt, u_exact.data(), v_exact.data(), w_exact.data());

  printf("  Stokes reference decay: exp(-3*nu*T) = %.6e\n",
         std::exp(-3.0 * nu * n_steps * dt));
  printf("  WARNING: the 3D Taylor-Green vortex is NOT an exact Navier-Stokes\n");
  printf("           solution -- (u.grad)u does not vanish.  exp(-3*nu*t) is the\n");
  printf("           STOKES decay of the initial field, so the u/v errors below\n");
  printf("           are diagnostic only and carry an O(10%%) physical floor at\n");
  printf("           T=1, nu=0.01.  Use the KE channel, or 'tgv2d' for a real\n");
  printf("           order-of-accuracy test against an exact NS solution.\n\n");

  /* --- DLRA solver with periodic BCs (uses same infrastructure as cavity) --- */
  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.init_periodic(N, h, nu, dt, r_use, 5);

  /* Set analytic IC at staggered positions */
  {
    std::vector<double> u0(total), v0(total), w0(total);
    /* u at x-faces: (i·h, (j+½)·h, (k+½)·h) */
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          int idx = i*N*N + j*N + k;
          double xf = i * h, yc_ = (j + 0.5) * h, zc_ = (k + 0.5) * h;
          u0[idx] =  std::sin(xf) * std::cos(yc_) * std::cos(zc_);
          /* v at y-faces: ((i+½)·h, j·h, (k+½)·h) */
          double xc_ = (i + 0.5) * h, yf = j * h;
          v0[idx] = -std::cos(xc_) * std::sin(yf) * std::cos(zc_);
          /* w at z-faces: ((i+½)·h, (j+½)·h, k·h) */
          double zf = k * h;
          w0[idx] =  0.0;
        }
    dlra.Y[0] = TuckerTensor3D::hosvd(u0.data(), N, N, N, r_use, r_use, r_use);
    dlra.Y[1] = TuckerTensor3D::hosvd(v0.data(), N, N, N, r_use, r_use, r_use);
    dlra.Y[2] = TuckerTensor3D::hosvd(w0.data(), N, N, N, r_use, r_use, r_use);
  }

  Timer timer;
  timer.tic();

  for (int step = 0; step < n_steps; step++)
    dlra.step_piso_tucker();

  /* (analytic_u is already staggered -- see the note at its definition.) */

  TuckerTensor3D (&Y_dlra)[3] = dlra.Y;

  double dlra_time = timer.toc();

  /* Reconstruct and compare */
  std::vector<double> u_dlra(total), v_dlra(total);
  Y_dlra[0].to_full(u_dlra.data());
  Y_dlra[1].to_full(v_dlra.data());

  double dlra_u_err = l2_error(u_dlra.data(), u_exact.data(), total);
  double dlra_v_err = l2_error(v_dlra.data(), v_exact.data(), total);
  double KE_dlra = 0.5*(Y_dlra[0].frobenius_norm()*Y_dlra[0].frobenius_norm()
                       +Y_dlra[1].frobenius_norm()*Y_dlra[1].frobenius_norm()
                       +Y_dlra[2].frobenius_norm()*Y_dlra[2].frobenius_norm());
  /* Analytic KE at time T: KE_0 * exp(-6*nu*T) */
  std::vector<double> u0_ic(total), v0_ic(total), w0_ic(total);
  analytic_u(0.0, u0_ic.data(), v0_ic.data(), w0_ic.data());
  double KE0 = 0;
  for (int i = 0; i < total; i++)
    KE0 += u0_ic[i]*u0_ic[i] + v0_ic[i]*v0_ic[i] + w0_ic[i]*w0_ic[i];
  KE0 *= 0.5;
  double KE_exact = KE0 * std::exp(-6.0 * nu * n_steps * dt);

  printf("  DLRA (PERK2-DEIM + PISO periodic): %d steps, T=%.3f, time=%.2f s\n",
         n_steps, n_steps*dt, dlra_time);
  printf("    u-error vs Stokes ref (diagnostic only): %.4e\n", dlra_u_err);
  printf("    v-error vs Stokes ref (diagnostic only): %.4e\n", dlra_v_err);
  printf("    KE: %.6e (exact: %.6e, error: %.2f%%)\n\n",
         KE_dlra, KE_exact, 100.0*std::fabs(KE_dlra-KE_exact)/KE_exact);
}

/*============================================================================
 * Benchmark: 2D Taylor-Green vortex — order-of-accuracy verification gate
 *
 * The 2D Taylor-Green vortex is an EXACT solution of the incompressible
 * Navier-Stokes equations.  (The 3D TGV is not: its nonlinear term does not
 * vanish, which is precisely why it is used as a transition-to-turbulence
 * benchmark.  See the warning printed by 'tgv'.)  On [0,2pi]^2, z-invariant:
 *
 *     u(x,y,t) =  sin(x) cos(y) exp(-2 nu t)
 *     v(x,y,t) = -cos(x) sin(y) exp(-2 nu t)
 *     w        =  0
 *     p(x,y,t) =  (1/4) (cos 2x + cos 2y) exp(-4 nu t)
 *
 * Two identities make it exact:
 *   d_t u = nu lap u        (both equal -2 nu sin x cos y exp(-2 nu t))
 *   (u.grad)u = -grad p     ((u.grad)u_x = (1/2) sin 2x exp(-4 nu t), and
 *                            d_x p = -(1/2) sin 2x exp(-4 nu t))
 *
 * WHY THIS IS THE RIGHT VERIFICATION CASE FOR DLRA
 *
 * The exact solution is separable and z-invariant, hence EXACTLY Tucker rank
 * (1,1,1) for all t.  It therefore lies ON the low-rank manifold: the
 * truncation error is identically zero and every digit of the measured error
 * is discretization + time integration + the V-DEIM oblique projection.
 *
 * That isolation answers a question the lid-driven cavity structurally cannot:
 * an INTERPOLATORY projector has no a-priori obligation to preserve a solution
 * that is already on the manifold.  The off-manifold column below measures
 * exactly that — the relative Frobenius distance from the computed rank-r
 * solution to its own rank-1 truncation.  For an exactly-rank-1 solution a
 * faithful method keeps this at round-off.
 *
 * WHAT THE TWO SWEEPS MEASURE
 *
 *  (a) TEMPORAL.  Grid fixed, dt halved, compared against a SAME-GRID
 *      reference run at dt_min/4 — not against the analytic solution.  This
 *      is deliberate: comparing to the analytic solution would plateau at the
 *      spatial error floor and measure nothing.  Expected order 2 for PERK2;
 *      order 1 is the signature of the finite-rank / cross-stage-projector
 *      mechanisms already measured on the cavity V-DEIM path.  Because the
 *      truncation error vanishes here, a measured order of 1 in THIS case
 *      cannot be blamed on rank deficiency.
 *
 *  (b) SPATIAL.  dt fixed and tied to the finest grid, N refined, compared
 *      against the exact solution.  Expected order 2 for the staggered MAC
 *      discretization.  A measured order near 1 is the signature of the
 *      cross-velocity interpolation in eval_convection_slice_periodic
 *      (dlra_ns.h:2052-2070), which averages over the slice-mode direction
 *      only where the MAC stencil needs a four-point average in two
 *      directions — the cavity path does it correctly at dlra_ns.h:2205-2212.
 *
 * Cost note: the fields are still N^3 (the solver has no 2D path), so the
 * spatial sweep at default N=32 runs 16/32/64 and the N=64 leg dominates.
 * Use 'tgv2d 16' for a fast gate.
 *============================================================================*/
struct TGV2DResult {
  double err_u, err_v;    /* relative L2 vs the exact solution at T          */
  double div_max;         /* max |div u| on the periodic MAC stencil at T    */
  double ke_rel_err;      /* relative kinetic-energy error at T              */
  double offmanifold;     /* ||Y - trunc_(1,1,1)(Y)||_F / ||Y||_F for u      */
  double wall;            /* seconds                                         */
  double dt;              /* dt actually used (T_final / n_steps)            */
  int    n_steps;
  bool   finite;
};

/* Exact 2D TGV evaluated at the staggered MAC positions the solver stores:
 *   u[i,j,k] at (i.h,       (j+1/2).h, (k+1/2).h)
 *   v[i,j,k] at ((i+1/2).h,  j.h,      (k+1/2).h)
 *   w[i,j,k] at ((i+1/2).h, (j+1/2).h,  k.h)
 * The field is z-invariant, so k does not enter. */
static void tgv2d_exact(int N, double h, double nu, double t,
                        double* u, double* v, double* w) {
  double decay = std::exp(-2.0 * nu * t);
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      double xf = i * h, xc = (i + 0.5) * h;
      double yf = j * h, yc = (j + 0.5) * h;
      double uu =  std::sin(xf) * std::cos(yc) * decay;
      double vv = -std::cos(xc) * std::sin(yf) * decay;
      for (int k = 0; k < N; k++) {
        int idx = i * N * N + j * N + k;
        u[idx] = uu; v[idx] = vv; w[idx] = 0.0;
      }
    }
}

/* Relative L2 error of 'num' against 'ref'. */
static double tgv2d_l2rel(const std::vector<double>& num,
                          const std::vector<double>& ref) {
  double e = 0.0, n = 0.0;
  for (size_t i = 0; i < num.size(); i++) {
    double d = num[i] - ref[i];
    e += d * d;
    n += ref[i] * ref[i];
  }
  return (n > 0.0) ? std::sqrt(e / n) : std::sqrt(e);
}

/* One 2D-TGV run.  dt_target is rounded so that n_steps*dt lands exactly on
 * T_final; the dt actually used is returned in the result. */
static TGV2DResult tgv2d_run(int N, int r, double dt_target, double T_final,
                             double nu,
                             std::vector<double>* u_out,
                             std::vector<double>* v_out) {
  TGV2DResult R;
  double h = 2.0 * M_PI / N;
  int total = N * N * N;
  int n_steps = (int)(T_final / dt_target + 0.5);
  if (n_steps < 1) n_steps = 1;
  double dt = T_final / n_steps;
  int r_use = std::min(r, N);

  R.n_steps = n_steps;
  R.dt = dt;

  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.init_periodic(N, h, nu, dt, r_use, 5);

  /* Scheme toggles, matching the cavity drivers: strict two-φ (default),
   * DLRA_PERK2_MIDPOINT=1 → exponential-midpoint φ₁-only, and
   * DLRA_PERK2_FREEZE_PROJ=1 → stage 2 reuses the stage-1 DEIM projector. */
  if (const char* mp = std::getenv("DLRA_PERK2_MIDPOINT"))
    dlra.use_midpoint_phi = (std::atoi(mp) != 0);
  if (const char* fz = std::getenv("DLRA_PERK2_FREEZE_PROJ"))
    for (int c = 0; c < 3; c++)
      dlra.perk[c].freeze_stage2_projector = (std::atoi(fz) != 0);

  {
    std::vector<double> u0(total), v0(total), w0(total);
    tgv2d_exact(N, h, nu, 0.0, u0.data(), v0.data(), w0.data());
    dlra.Y[0] = TuckerTensor3D::hosvd(u0.data(), N, N, N, r_use, r_use, r_use);
    dlra.Y[1] = TuckerTensor3D::hosvd(v0.data(), N, N, N, r_use, r_use, r_use);
    dlra.Y[2] = TuckerTensor3D::hosvd(w0.data(), N, N, N, r_use, r_use, r_use);
  }

  Timer timer;
  timer.tic();
  for (int s = 0; s < n_steps; s++)
    dlra.step_piso_tucker();
  R.wall = timer.toc();

  std::vector<double> u(total), v(total), w(total);
  dlra.Y[0].to_full(u.data());
  dlra.Y[1].to_full(v.data());
  dlra.Y[2].to_full(w.data());

  R.finite = true;
  for (int i = 0; i < total; i++)
    if (!std::isfinite(u[i]) || !std::isfinite(v[i]) || !std::isfinite(w[i])) {
      R.finite = false;
      break;
    }

  if (!R.finite) {
    R.err_u = R.err_v = R.div_max = R.ke_rel_err = R.offmanifold =
        std::numeric_limits<double>::quiet_NaN();
    if (u_out) *u_out = u;
    if (v_out) *v_out = v;
    return R;
  }

  std::vector<double> ue(total), ve(total), we(total);
  tgv2d_exact(N, h, nu, T_final, ue.data(), ve.data(), we.data());

  R.err_u = tgv2d_l2rel(u, ue);
  R.err_v = tgv2d_l2rel(v, ve);

  /* Periodic MAC divergence at cell centres: u[i] sits on the LOW x-face of
   * cell i, so div_i = (u[i+1]-u[i])/h + (v[j+1]-v[j])/h + (w[k+1]-w[k])/h.
   * The exact solution is discretely divergence-free, so this is an absolute
   * measure of the constraint violation. */
  R.div_max = 0.0;
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      for (int k = 0; k < N; k++) {
        int id = i * N * N + j * N + k;
        int ip = ((i + 1) % N) * N * N + j * N + k;
        int jp = i * N * N + ((j + 1) % N) * N + k;
        int kp = i * N * N + j * N + ((k + 1) % N);
        double d = (u[ip] - u[id]) / h + (v[jp] - v[id]) / h
                 + (w[kp] - w[id]) / h;
        if (std::fabs(d) > R.div_max) R.div_max = std::fabs(d);
      }

  double ke = 0.0, ke_e = 0.0;
  for (int i = 0; i < total; i++) {
    ke   += u[i] * u[i]  + v[i] * v[i]  + w[i] * w[i];
    ke_e += ue[i] * ue[i] + ve[i] * ve[i] + we[i] * we[i];
  }
  R.ke_rel_err = (ke_e > 0.0) ? std::fabs(ke - ke_e) / ke_e : 0.0;

  /* On-manifold check: the exact solution is rank (1,1,1), so truncating the
   * computed solution back to rank 1 should change it only at round-off. */
  {
    TuckerTensor3D Y1 = dlra.Y[0].truncate(1, 1, 1);
    std::vector<double> u1(total);
    Y1.to_full(u1.data());
    double e = 0.0, n = 0.0;
    for (int i = 0; i < total; i++) {
      double d = u[i] - u1[i];
      e += d * d;
      n += u[i] * u[i];
    }
    R.offmanifold = (n > 0.0) ? std::sqrt(e / n) : std::sqrt(e);
  }

  if (u_out) *u_out = u;
  if (v_out) *v_out = v;
  return R;
}

void benchmark_taylor_green_2d(int N = 32, int r = 4, int levels = 4) {
  const double nu = 0.01;
  const double T  = 0.5;

  printf("================================================================\n");
  printf("  2D Taylor-Green vortex: order-of-accuracy gate\n");
  printf("  N=%d, r=%d, nu=%g, T=%g, periodic staggered MAC\n", N, r, nu, T);
  {
    const char* mp = std::getenv("DLRA_PERK2_MIDPOINT");
    const char* fz = std::getenv("DLRA_PERK2_FREEZE_PROJ");
    printf("  scheme: %s%s\n",
           (mp && std::atoi(mp)) ? "midpoint (phi1-only)" : "strict (two-phi)",
           (fz && std::atoi(fz)) ? " + frozen stage-2 projector" : "");
  }
  printf("  Exact NS solution; exactly Tucker rank (1,1,1) => truncation\n");
  printf("  error is identically zero.\n");
  printf("================================================================\n\n");

  if (levels < 2) levels = 2;

  /* ---------------------------------------------------------------------
   * (a) Temporal convergence: fixed grid, same-grid fine-dt reference.
   * ------------------------------------------------------------------- */
  printf("  (a) TEMPORAL convergence at N=%d, r=%d\n", N, r);
  printf("      reference: same grid, dt_min/4 (NOT the analytic solution,\n");
  printf("      which would plateau at the spatial error floor)\n\n");

  double h   = 2.0 * M_PI / N;
  double dt0 = 0.1 * h;
  double dt_min = dt0 / std::pow(2.0, (double)(levels - 1));
  double dt_ref = dt_min / 4.0;

  std::vector<double> u_ref, v_ref;
  TGV2DResult Rref = tgv2d_run(N, r, dt_ref, T, nu, &u_ref, &v_ref);

  if (!Rref.finite) {
    printf("      reference run (dt=%.3e, %d steps) DIVERGED — temporal\n",
           Rref.dt, Rref.n_steps);
    printf("      sweep skipped.  This is a rank floor, not a dt problem:\n");
    printf("      retry with a larger r before suspecting the integrator.\n\n");
  } else {
    printf("      %-12s %-8s %-12s %-8s %-12s %-10s\n",
           "dt", "steps", "err vs ref", "order", "max|div|", "wall (s)");
    printf("      %s\n", "----------------------------------------------------------------------");
    double prev = 0.0;
    for (int L = 0; L < levels; L++) {
      double dt = dt0 / std::pow(2.0, (double)L);
      std::vector<double> uu, vv;
      TGV2DResult Rl = tgv2d_run(N, r, dt, T, nu, &uu, &vv);
      if (!Rl.finite) {
        printf("      %-12.4e %-8d %-12s %-8s %-12s %-10.2f\n",
               Rl.dt, Rl.n_steps, "DIVERGED", "--", "--", Rl.wall);
        prev = 0.0;
        continue;
      }
      double err = tgv2d_l2rel(uu, u_ref);
      if (prev > 0.0 && err > 0.0)
        printf("      %-12.4e %-8d %-12.4e %-8.2f %-12.3e %-10.2f\n",
               Rl.dt, Rl.n_steps, err, std::log(prev / err) / std::log(2.0),
               Rl.div_max, Rl.wall);
      else
        printf("      %-12.4e %-8d %-12.4e %-8s %-12.3e %-10.2f\n",
               Rl.dt, Rl.n_steps, err, "--", Rl.div_max, Rl.wall);
      prev = err;
    }
    printf("\n      Expected 2.00 for PERK2.  A clean 1.00 here is decisive:\n");
    printf("      the truncation error vanishes in this case, so order 1\n");
    printf("      cannot be attributed to rank deficiency.\n\n");
  }

  /* ---------------------------------------------------------------------
   * (b) Spatial convergence: dt fixed (tied to the finest grid), N refined,
   *     compared against the exact solution.
   * ------------------------------------------------------------------- */
  int Ns[3] = { N / 2, N, 2 * N };
  printf("  (b) SPATIAL convergence at r=%d, grids %d/%d/%d\n",
         r, Ns[0], Ns[1], Ns[2]);

  double h_fine  = 2.0 * M_PI / Ns[2];
  double dt_fixed = 0.05 * h_fine;
  printf("      dt fixed at %.4e for every grid (tied to the finest, so the\n",
         dt_fixed);
  printf("      temporal error is a constant offset well below the spatial one)\n\n");

  printf("      %-6s %-12s %-12s %-8s %-12s %-12s %-10s\n",
         "N", "err_u", "err_v", "order", "max|div|", "off-manifold", "wall (s)");
  printf("      %s\n", "--------------------------------------------------------------------------------");

  double prev_e = 0.0;
  int    prev_N = 0;
  for (int idx = 0; idx < 3; idx++) {
    int Nl = Ns[idx];
    if (Nl < 4) { printf("      %-6d skipped (too coarse)\n", Nl); continue; }
    TGV2DResult Rl = tgv2d_run(Nl, r, dt_fixed, T, nu, NULL, NULL);
    if (!Rl.finite) {
      printf("      %-6d %-12s %-12s %-8s %-12s %-12s %-10.2f\n",
             Nl, "DIVERGED", "--", "--", "--", "--", Rl.wall);
      prev_e = 0.0;
      continue;
    }
    if (prev_e > 0.0 && Rl.err_u > 0.0)
      printf("      %-6d %-12.4e %-12.4e %-8.2f %-12.3e %-12.3e %-10.2f\n",
             Nl, Rl.err_u, Rl.err_v,
             std::log(prev_e / Rl.err_u) / std::log((double)Nl / prev_N),
             Rl.div_max, Rl.offmanifold, Rl.wall);
    else
      printf("      %-6d %-12.4e %-12.4e %-8s %-12.3e %-12.3e %-10.2f\n",
             Nl, Rl.err_u, Rl.err_v, "--",
             Rl.div_max, Rl.offmanifold, Rl.wall);
    prev_e = Rl.err_u;
    prev_N = Nl;
  }

  printf("\n      Expected 2.00 for the staggered MAC discretization.\n");
  printf("      ~1.00 indicates the cross-velocity interpolation in\n");
  printf("      eval_convection_slice_periodic (dlra_ns.h:2052-2070): it\n");
  printf("      averages over the slice-mode direction only, where the MAC\n");
  printf("      stencil needs a four-point average in two directions.\n");
  printf("      The off-manifold column should sit at round-off (~1e-15);\n");
  printf("      anything larger means the V-DEIM oblique projector is not\n");
  printf("      preserving a solution that is already rank-1.\n\n");
}

/*============================================================================
 * Benchmark: Taylor-Green Vortex — Paper-quality (extended)
 *
 * Extends benchmark_taylor_green with:
 *   - Configurable viscosity (higher Re)
 *   - KE(t) time series with analytic comparison
 *   - L² velocity error at multiple time snapshots
 *   - Krylov φ-function PERK2 integration
 *   - FOM reference for timing comparison
 *============================================================================*/
void benchmark_taylor_green_paper(int N = 32, int r = 4, double nu = 0.01) {
  printf("================================================================\n");
  printf("  Taylor-Green Vortex (Paper): N=%d, r=%d, nu=%.4e\n", N, r, nu);
  printf("================================================================\n\n");

  double Lbox = 2.0 * M_PI, h = Lbox / N;
  /* Stability: CFL for explicit convection in 3D (u_max~1 for TGV) */
  double dt = std::min(0.1 * h, 0.1 * h * h / nu);
  double T_final = 5.0;
  int n_steps = (int)(T_final / dt) + 1;
  double T_actual = n_steps * dt;
  int r_use = std::min(r, N);

  /* Snapshot times for L² error */
  double snap_times[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  int n_snaps = 5;

  printf("  Re_eff ~ %.0f, dt=%.4e, steps=%d, T=%.3f\n",
         1.0/nu, dt, n_steps, T_actual);
  printf("  KE_0 analytic = 3*pi^3/4 = %.6e\n\n", 3.0*M_PI*M_PI*M_PI/4.0);

  /* Cell-center coordinates */
  std::vector<double> xc(N), yc(N), zc(N);
  for (int i = 0; i < N; i++) xc[i] = (i + 0.5) * h;
  for (int j = 0; j < N; j++) yc[j] = (j + 0.5) * h;
  for (int k = 0; k < N; k++) zc[k] = (k + 0.5) * h;
  int total = N * N * N;

  /* Analytic Stokes solution */
  auto analytic_u = [&](double t, double* u, double* v, double* w) {
    double decay = std::exp(-3.0 * nu * t);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          int idx = i * N * N + j * N + k;
          u[idx] =  std::sin(xc[i]) * std::cos(yc[j]) * std::cos(zc[k]) * decay;
          v[idx] = -std::cos(xc[i]) * std::sin(yc[j]) * std::cos(zc[k]) * decay;
          w[idx] = 0.0;
        }
  };

  auto l2_error = [&](const double* num, const double* ref) {
    double err = 0.0, nrm = 0.0;
    for (int i = 0; i < total; i++) {
      err += (num[i] - ref[i]) * (num[i] - ref[i]);
      nrm += ref[i] * ref[i];
    }
    return (nrm > 0) ? std::sqrt(err / nrm) : std::sqrt(err);
  };

  auto compute_ke_dense = [&](const double* u, const double* v, const double* w) {
    double ke = 0;
    for (int i = 0; i < total; i++)
      ke += u[i]*u[i] + v[i]*v[i] + w[i]*w[i];
    return 0.5 * ke * (h*h*h); /* integrate over volume */
  };

  /* Analytic KE: KE(t) = KE_0 * exp(-6νt) */
  /* KE_0 on [0,2π]³ with cell-center sampling */
  std::vector<double> u0(total), v0(total), w0(total);
  analytic_u(0.0, u0.data(), v0.data(), w0.data());
  double KE0 = compute_ke_dense(u0.data(), v0.data(), w0.data());
  printf("  KE_0 (discrete) = %.6e\n\n", KE0);

  /* ── FOM: dense PERK2 with Kronecker exponential ── */
  printf("  --- FOM (dense Kronecker exp) ---\n");
  DenseMat D2_per = DiffusionOperators::build_laplacian_periodic(N, h);
  DenseMat expD_full_fom = MatrixExponential::compute(
      [&]{ DenseMat A(N,N); for(int j=0;j<N;j++) for(int i=0;i<N;i++)
           A(i,j) = dt*nu*D2_per(i,j); return A; }());
  DenseMat expD_half_fom = MatrixExponential::compute(
      [&]{ DenseMat A(N,N); for(int j=0;j<N;j++) for(int i=0;i<N;i++)
           A(i,j) = 0.5*dt*nu*D2_per(i,j); return A; }());

  std::vector<double> u_fom = u0, v_fom = v0, w_fom = w0;
  std::vector<double> u_tmp(total), v_tmp(total), w_tmp(total);

  /* FOM apply_kron_exp helper */
  auto kron_exp_3d = [&](const double* in, double* out, const DenseMat& E) {
    std::vector<double> t1(total), t2(total);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          double s = 0;
          for (int l = 0; l < N; l++) s += E(k,l) * in[i*N*N+j*N+l];
          t1[i*N*N+j*N+k] = s;
        }
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          double s = 0;
          for (int l = 0; l < N; l++) s += E(j,l) * t1[i*N*N+l*N+k];
          t2[i*N*N+j*N+k] = s;
        }
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          double s = 0;
          for (int l = 0; l < N; l++) s += E(i,l) * t2[l*N*N+j*N+k];
          out[i*N*N+j*N+k] = s;
        }
  };

  /* FOM convection: -(u·∇)φ with periodic central differences */
  auto fom_convection = [&](const double* uf, const double* vf, const double* wf,
                             int comp, double* G) {
    const double* phi = (comp == 0) ? uf : (comp == 1) ? vf : wf;
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          int idx = i*N*N + j*N + k;
          int ip = ((i+1)%N)*N*N+j*N+k, im = ((i-1+N)%N)*N*N+j*N+k;
          int jp = i*N*N+((j+1)%N)*N+k, jm = i*N*N+((j-1+N)%N)*N+k;
          int kp = i*N*N+j*N+((k+1)%N),  km = i*N*N+j*N+((k-1+N)%N);
          double dphidx = (phi[ip] - phi[im]) / (2.0*h);
          double dphidy = (phi[jp] - phi[jm]) / (2.0*h);
          double dphidz = (phi[kp] - phi[km]) / (2.0*h);
          G[idx] = -(uf[idx]*dphidx + vf[idx]*dphidy + wf[idx]*dphidz);
        }
  };

  /* KE time series header */
  printf("  %6s %8s %14s %14s %10s\n", "step", "time", "KE_fom", "KE_analytic", "KE_err%");

  Timer timer;
  timer.tic();
  int snap_idx = 0;
  std::vector<double> fom_snap_err_u, fom_snap_err_v, fom_snap_t;

  for (int step = 0; step < n_steps; step++) {
    double t = step * dt;

    /* Print KE every 10% of steps */
    if (step % std::max(1, n_steps/20) == 0 || step == n_steps-1) {
      double ke = compute_ke_dense(u_fom.data(), v_fom.data(), w_fom.data());
      double ke_exact = KE0 * std::exp(-6.0 * nu * t);
      double ke_err = (ke_exact > 0) ? 100.0*std::fabs(ke-ke_exact)/ke_exact : 0;
      printf("  %6d %8.3f %14.6e %14.6e %9.2f%%\n", step, t, ke, ke_exact, ke_err);
    }

    /* Check L² error at snapshot times */
    if (snap_idx < n_snaps && t >= snap_times[snap_idx] - 0.5*dt) {
      std::vector<double> ua(total), va(total), wa(total);
      analytic_u(t, ua.data(), va.data(), wa.data());
      double eu = l2_error(u_fom.data(), ua.data());
      double ev = l2_error(v_fom.data(), va.data());
      fom_snap_err_u.push_back(eu);
      fom_snap_err_v.push_back(ev);
      fom_snap_t.push_back(t);
      snap_idx++;
    }

    /* PERK1 step (exponential Euler): u* = exp(hL)u + h*G(u) */
    std::vector<double> Gu(total), Gv(total), Gw(total);
    fom_convection(u_fom.data(), v_fom.data(), w_fom.data(), 0, Gu.data());
    fom_convection(u_fom.data(), v_fom.data(), w_fom.data(), 1, Gv.data());
    fom_convection(u_fom.data(), v_fom.data(), w_fom.data(), 2, Gw.data());
    kron_exp_3d(u_fom.data(), u_tmp.data(), expD_full_fom);
    kron_exp_3d(v_fom.data(), v_tmp.data(), expD_full_fom);
    kron_exp_3d(w_fom.data(), w_tmp.data(), expD_full_fom);
    for (int i = 0; i < total; i++) {
      u_fom[i] = u_tmp[i] + dt * Gu[i];
      v_fom[i] = v_tmp[i] + dt * Gv[i];
      w_fom[i] = w_tmp[i] + dt * Gw[i];
    }
  }
  double fom_wall = timer.toc();
  printf("  FOM: %.2f s (%.1f ms/step)\n\n", fom_wall, fom_wall*1000.0/n_steps);

  /* ── DLRA: PERK2 with Krylov φ-functions ── */
  printf("  --- DLRA (PERK2-Krylov-DEIM) ---\n");

  DiffusionOperators diff_periodic;
  diff_periodic.init_periodic(N, N, N, h, h, h);

  PERKIntegrator perk_tgv[3];
  for (int c = 0; c < 3; c++) {
    int n_dims[3] = {N, N, N};
    int r_dims[3] = {r_use, r_use, r_use};
    perk_tgv[c].init(diff_periodic.D2[c], n_dims, r_dims, dt, nu);
  }

  /* Initialize Tucker from analytic IC */
  TuckerTensor3D Y_dlra[3];
  Y_dlra[0] = TuckerTensor3D::hosvd(u0.data(), N, N, N, r_use, r_use, r_use);
  Y_dlra[1] = TuckerTensor3D::hosvd(v0.data(), N, N, N, r_use, r_use, r_use);
  Y_dlra[2] = TuckerTensor3D::hosvd(w0.data(), N, N, N, r_use, r_use, r_use);

  printf("  %6s %8s %14s %14s %10s %10s\n",
         "step", "time", "KE_dlra", "KE_analytic", "KE_err%", "u_L2err%");

  timer.tic();
  snap_idx = 0;
  std::vector<double> dlra_snap_err_u, dlra_snap_err_v, dlra_snap_t;

  for (int step = 0; step < n_steps; step++) {
    double t = step * dt;

    /* Print KE */
    if (step % std::max(1, n_steps/20) == 0 || step == n_steps-1) {
      double ke = 0;
      for (int c = 0; c < 3; c++) {
        double fn = Y_dlra[c].frobenius_norm();
        ke += fn * fn;
      }
      ke *= 0.5 * (h*h*h);
      double ke_exact = KE0 * std::exp(-6.0 * nu * t);
      double ke_err = (ke_exact > 0) ? 100.0*std::fabs(ke-ke_exact)/ke_exact : 0;

      /* Quick L² error estimate via reconstruction */
      std::vector<double> u_rec(total);
      Y_dlra[0].to_full(u_rec.data());
      std::vector<double> ua(total), va(total), wa(total);
      analytic_u(t, ua.data(), va.data(), wa.data());
      double u_err = l2_error(u_rec.data(), ua.data());

      printf("  %6d %8.3f %14.6e %14.6e %9.2f%% %9.2f%%\n",
             step, t, ke, ke_exact, ke_err, 100.0*u_err);
    }

    /* Check L² error at snapshot times */
    if (snap_idx < n_snaps && t >= snap_times[snap_idx] - 0.5*dt) {
      std::vector<double> u_rec(total), v_rec(total);
      Y_dlra[0].to_full(u_rec.data());
      Y_dlra[1].to_full(v_rec.data());
      std::vector<double> ua(total), va(total), wa(total);
      analytic_u(t, ua.data(), va.data(), wa.data());
      dlra_snap_err_u.push_back(l2_error(u_rec.data(), ua.data()));
      dlra_snap_err_v.push_back(l2_error(v_rec.data(), va.data()));
      dlra_snap_t.push_back(t);
      snap_idx++;
    }

    /* PERK2 step with Krylov φ-functions */
    for (int comp = 0; comp < 3; comp++) {
      auto eval_slice = [&](const TuckerTensor3D& Yc,
                            int mode, int idx, double* sl) {
        TuckerTensor3D Y_temp[3] = {Y_dlra[0], Y_dlra[1], Y_dlra[2]};
        Y_temp[comp] = Yc;

        int s1 = N, s2 = N, slice_sz = N * N;
        std::vector<double> phi_0(slice_sz), phi_m(slice_sz), phi_p(slice_sz);
        std::vector<double> u_sl(slice_sz), v_sl(slice_sz), w_sl(slice_sz);

        int idx_m = (idx - 1 + N) % N;
        int idx_p = (idx + 1) % N;

        Y_temp[comp].extract_slice(mode, idx, phi_0.data());
        Y_temp[comp].extract_slice(mode, idx_m, phi_m.data());
        Y_temp[comp].extract_slice(mode, idx_p, phi_p.data());
        Y_temp[0].extract_slice(mode, idx, u_sl.data());
        Y_temp[1].extract_slice(mode, idx, v_sl.data());
        Y_temp[2].extract_slice(mode, idx, w_sl.data());

        for (int a = 0; a < s1; a++)
          for (int b = 0; b < s2; b++) {
            int si = a * s2 + b;
            double dphi_mode = (phi_p[si] - phi_m[si]) / (2.0 * h);
            int am = ((a-1+s1)%s1)*s2+b, ap = ((a+1)%s1)*s2+b;
            int bm = a*s2+((b-1+s2)%s2),  bp = a*s2+((b+1)%s2);
            double dphi_a = (phi_0[ap] - phi_0[am]) / (2.0 * h);
            double dphi_b = (phi_0[bp] - phi_0[bm]) / (2.0 * h);

            double conv;
            if (mode == 0)      conv = u_sl[si]*dphi_mode + v_sl[si]*dphi_a + w_sl[si]*dphi_b;
            else if (mode == 1) conv = u_sl[si]*dphi_a + v_sl[si]*dphi_mode + w_sl[si]*dphi_b;
            else                conv = u_sl[si]*dphi_a + v_sl[si]*dphi_b + w_sl[si]*dphi_mode;
            sl[si] = -conv;
          }
      };

      /* Use Krylov φ-function PERK2 */
      Y_dlra[comp] = perk_tgv[comp].step_perk2_deim_tucker_krylov(
          Y_dlra[comp], eval_slice, dt, nullptr, 5);
    }
  }
  double dlra_wall = timer.toc();
  printf("  DLRA: %.2f s (%.1f ms/step)\n\n", dlra_wall, dlra_wall*1000.0/n_steps);

  /* ── Summary tables ── */
  printf("  === L² Velocity Error at Snapshots ===\n");
  printf("  %8s %12s %12s %12s %12s\n", "time", "FOM_u_err", "FOM_v_err", "DLRA_u_err", "DLRA_v_err");
  int ns = std::min((int)fom_snap_t.size(), (int)dlra_snap_t.size());
  for (int i = 0; i < ns; i++) {
    printf("  %8.2f %12.4e %12.4e %12.4e %12.4e\n",
           fom_snap_t[i],
           fom_snap_err_u[i], fom_snap_err_v[i],
           dlra_snap_err_u[i], dlra_snap_err_v[i]);
  }

  double ke_fom_final = compute_ke_dense(u_fom.data(), v_fom.data(), w_fom.data());
  double ke_dlra_final = 0;
  for (int c = 0; c < 3; c++) {
    double fn = Y_dlra[c].frobenius_norm();
    ke_dlra_final += fn * fn;
  }
  ke_dlra_final *= 0.5 * (h*h*h);
  double ke_exact_final = KE0 * std::exp(-6.0 * nu * T_actual);

  printf("\n  === Final Summary (T=%.2f) ===\n", T_actual);
  printf("  FOM:  %.2f s, KE=%.6e (err %.2f%%)\n",
         fom_wall, ke_fom_final, 100.0*std::fabs(ke_fom_final-ke_exact_final)/ke_exact_final);
  printf("  DLRA: %.2f s, KE=%.6e (err %.2f%%), r=(%d,%d,%d)\n",
         dlra_wall, ke_dlra_final, 100.0*std::fabs(ke_dlra_final-ke_exact_final)/ke_exact_final,
         Y_dlra[0].r[0], Y_dlra[0].r[1], Y_dlra[0].r[2]);
  printf("  Speedup: %.1fx\n\n", fom_wall / dlra_wall);
}

/*============================================================================
 * Benchmark: PERK2 with correct φ-functions (Krylov) vs old exp-based PERK2
 *
 * Three comparisons:
 *   1. Accuracy: FOM vs PERK2-old vs PERK2-Krylov at same dt
 *   2. Timing:   per-step cost comparison
 *   3. Order:    time convergence rate (PERK2-old ~O(h), Krylov ~O(h²))
 *============================================================================*/
void benchmark_perk2_krylov(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  PERK2 Krylov Benchmark: N=%d, Re=%d, rank=%d\n", N, Re, r);
  printf("================================================================\n");

  double L_dom = 1.0, h = L_dom / N;
  double U_lid = 1.0, nu = U_lid * L_dom / Re;
  int r_use = std::min(r, N - 2);
  int L_poisson = 30;
  int ni = N - 2;   /* interior points per direction */

  /* ─── Part 0: Krylov φ-function unit test ─── */
  {
    printf("\n  Part 0: KrylovPhiApplicator unit test (ni=%d, r=%d)\n", ni, r_use);

    /* Build 1D Laplacians */
    DenseMat D2[3];
    for (int k = 0; k < 3; k++) {
      D2[k].resize(ni, ni);
      for (int i = 0; i < ni; i++) {
        D2[k](i, i) = -2.0 / (h * h);
        if (i > 0) D2[k](i, i - 1) = 1.0 / (h * h);
        if (i < ni - 1) D2[k](i, i + 1) = 1.0 / (h * h);
      }
    }

    /* Eigendecompose each D2_k for reference computation */
    DenseMat P_ref[3];
    std::vector<double> evals_ref[3];
    for (int k = 0; k < 3; k++) {
      P_ref[k] = D2[k];
      evals_ref[k].resize(ni);
      int n_tmp = ni, lwork = -1, info;
      double work_query;
      char jobz = 'V', uplo = 'U';
      dsyev_(&jobz, &uplo, &n_tmp, P_ref[k].ptr(), &n_tmp,
             evals_ref[k].data(), &work_query, &lwork, &info);
      lwork = (int)work_query;
      std::vector<double> work(lwork);
      dsyev_(&jobz, &uplo, &n_tmp, P_ref[k].ptr(), &n_tmp,
             evals_ref[k].data(), work.data(), &lwork, &info);
    }

    /* Create random Tucker tensor G of rank r_use */
    srand(123);
    TuckerTensor3D G;
    G.n[0] = G.n[1] = G.n[2] = ni;
    G.r[0] = G.r[1] = G.r[2] = r_use;
    G.core.resize(r_use * r_use * r_use);
    for (int i = 0; i < r_use * r_use * r_use; i++)
      G.core[i] = 0.01 * (rand() / (double)RAND_MAX - 0.5);
    for (int k = 0; k < 3; k++) {
      /* Random orthonormal factors via QR of random matrix */
      DenseMat Rand_k(ni, r_use);
      for (int j = 0; j < r_use; j++)
        for (int i = 0; i < ni; i++)
          Rand_k(i, j) = rand() / (double)RAND_MAX - 0.5;
      DenseMat R_dummy;
      Rand_k.qr(G.U[k], R_dummy);
    }

    double scaling = 0.5 * nu * 0.01;  /* some representative scaling */

    /* Test φ₁ and φ₂ */
    for (int phi_order = 1; phi_order <= 2; phi_order++) {

      /* Exact computation: transform G to eigenspace, apply φ, transform back */
      int tot = ni * ni * ni;
      std::vector<double> G_full(tot);
      G.to_full(G_full.data());

      /* G_eig = (P0^T ⊗ P1^T ⊗ P2^T) G_full */
      /* Apply P2^T along mode 2, P1^T along mode 1, P0^T along mode 0 */
      std::vector<double> G_eig(tot, 0.0);
      for (int i = 0; i < ni; i++)
        for (int j = 0; j < ni; j++)
          for (int kk = 0; kk < ni; kk++) {
            double val = 0;
            for (int ii = 0; ii < ni; ii++)
              for (int jj = 0; jj < ni; jj++)
                for (int kkk = 0; kkk < ni; kkk++)
                  val += P_ref[0](ii, i) * P_ref[1](jj, j) * P_ref[2](kkk, kk)
                       * G_full[ii * ni * ni + jj * ni + kkk];
            G_eig[i * ni * ni + j * ni + kk] = val;
          }

      /* Apply φ entry-wise */
      auto phi_func = [](double z, int order) -> double {
        if (order == 0) return std::exp(z);
        if (std::fabs(z) < 1e-8) {
          if (order == 1)
            return 1.0 + z * (0.5 + z * (1.0/6.0 + z * (1.0/24.0 + z/120.0)));
          if (order == 2)
            return 0.5 + z * (1.0/6.0 + z * (1.0/24.0 + z * (1.0/120.0 + z/720.0)));
        }
        double ez = std::exp(z);
        if (order == 1) return (ez - 1.0) / z;
        if (order == 2) return (ez - 1.0 - z) / (z * z);
        return 0.0;
      };

      std::vector<double> result_eig(tot);
      for (int i = 0; i < ni; i++)
        for (int j = 0; j < ni; j++)
          for (int kk = 0; kk < ni; kk++) {
            double z = scaling * (evals_ref[0][i] + evals_ref[1][j]
                                + evals_ref[2][kk]);
            result_eig[i * ni * ni + j * ni + kk] =
                phi_func(z, phi_order) * G_eig[i * ni * ni + j * ni + kk];
          }

      /* result_full = (P0 ⊗ P1 ⊗ P2) result_eig */
      std::vector<double> exact_full(tot, 0.0);
      for (int i = 0; i < ni; i++)
        for (int j = 0; j < ni; j++)
          for (int kk = 0; kk < ni; kk++) {
            double val = 0;
            for (int ii = 0; ii < ni; ii++)
              for (int jj = 0; jj < ni; jj++)
                for (int kkk = 0; kkk < ni; kkk++)
                  val += P_ref[0](i, ii) * P_ref[1](j, jj) * P_ref[2](kk, kkk)
                       * result_eig[ii * ni * ni + jj * ni + kkk];
            exact_full[i * ni * ni + j * ni + kk] = val;
          }

      /* Krylov computation — use Krylov dimensions as output rank (no HOSVD loss) */
      KrylovPhiApplicator krylov;
      krylov.build(D2, G, 10);  /* depth=10 to fill the space */
      int dk0 = krylov.modes[0].dim;
      int dk1 = krylov.modes[1].dim;
      int dk2 = krylov.modes[2].dim;
      TuckerTensor3D result_kr = krylov.apply_phi(
          scaling, G, phi_order, dk0, dk1, dk2);
      std::vector<double> krylov_full(tot);
      result_kr.to_full(krylov_full.data());

      /* Also test with truncation to rank r */
      TuckerTensor3D result_kr_trunc = krylov.apply_phi(
          scaling, G, phi_order, r_use, r_use, r_use);
      std::vector<double> krylov_trunc_full(tot);
      result_kr_trunc.to_full(krylov_trunc_full.data());

      /* Errors */
      double norm_exact = 0, err_full = 0, err_trunc = 0;
      for (int i = 0; i < tot; i++) {
        norm_exact += exact_full[i] * exact_full[i];
        double d1 = krylov_full[i] - exact_full[i];
        double d2 = krylov_trunc_full[i] - exact_full[i];
        err_full += d1 * d1;
        err_trunc += d2 * d2;
      }
      double rel_err_full = std::sqrt(err_full / (norm_exact + 1e-30));
      double rel_err_trunc = std::sqrt(err_trunc / (norm_exact + 1e-30));
      printf("    φ_%d: Krylov dim=(%d,%d,%d)\n", phi_order, dk0, dk1, dk2);
      printf("       No truncation:  ||err|| / ||exact|| = %.2e  %s\n",
             rel_err_full, rel_err_full < 1e-10 ? "OK" : "FAIL");
      printf("       Truncated to r=%d: ||err|| / ||exact|| = %.2e  (HOSVD loss)\n",
             r_use, rel_err_trunc);
    }
  }

  /* ─── Part 1: Accuracy and timing comparison ─── */
  {
    double dt = cavity_dt(h, nu);
    int n_steps = 50;
    printf("\n  Part 1: Accuracy + timing (%d steps, dt=%.4e, r=%d)\n",
           n_steps, dt, r_use);
    printf("  h*nu*lambda_max ≈ %.2f (stiffness indicator)\n\n",
           dt * nu * 4.0 / (h * h));

    int nc_u[3] = {N-1, N, N};
    int tot_u = nc_u[0]*nc_u[1]*nc_u[2];

    /* FOM reference */
    FOMSolverOptimized fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    Timer timer;
    timer.tic();
    for (int s = 0; s < n_steps; s++) fom.step();
    double fom_ms = timer.toc() * 1000.0 / n_steps;
    std::vector<double> fom_u(tot_u);
    for (int i = 0; i < tot_u; i++) fom_u[i] = fom.u_int[i];
    double norm_fom = 0;
    for (int i = 0; i < tot_u; i++) norm_fom += fom_u[i] * fom_u[i];

    /* Helper: run a DLRA solver and report error + timing */
    struct Result { double err_fom; double ms_step; double init_ms; };
    auto run_dlra = [&](const char* name, bool phi, bool kry_exp) -> Result {
      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.use_phi_functions = phi;
      dlra.krylov_depth = 5;
      dlra.use_krylov_exp = kry_exp;
      dlra.krylov_exp_depth = 5;
      timer.tic();
      dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
      dlra.init_pressure(PressureCorrectionSIMPLE::PISO,
                          r_use, r_use, r_use, L_poisson);
      dlra.pv_coupling.set_piso();
      double init_ms = timer.toc() * 1000.0;
      timer.tic();
      for (int s = 0; s < n_steps; s++) dlra.step_piso_tucker();
      double step_ms = timer.toc() * 1000.0 / n_steps;
      std::vector<double> u(tot_u);
      dlra.Y[0].to_full(u.data());
      double err = 0;
      for (int i = 0; i < tot_u; i++) {
        double d = u[i] - fom_u[i]; err += d * d;
      }
      return {std::sqrt(err / (norm_fom + 1e-30)), step_ms, init_ms};
    };

    Result r_dense = run_dlra("PERK2 dense-exp",   false, false);
    Result r_kexp  = run_dlra("PERK2 Krylov-exp",  false, true);
    Result r_phi   = run_dlra("PERK2 Krylov-phi",  true,  true);

    printf("    %-28s %10s %10s %10s %10s\n",
           "Method", "err/FOM", "ms/step", "init(ms)", "n_i");
    printf("    %-28s %10s %10s %10s %10s\n",
           "----------------------------", "----------",
           "----------", "----------", "----------");
    printf("    %-28s %10s %10.2f %10s %10d\n",
           "FOM (dense BLAS)", "---", fom_ms, "---", ni);
    printf("    %-28s %10.2e %10.2f %10.1f %10d\n",
           "PERK2 + dense exp (O(n^3))",
           r_dense.err_fom, r_dense.ms_step, r_dense.init_ms, ni);
    printf("    %-28s %10.2e %10.2f %10.1f %10d\n",
           "PERK2 + Krylov exp (O(mnr))",
           r_kexp.err_fom, r_kexp.ms_step, r_kexp.init_ms, ni);
    printf("    %-28s %10.2e %10.2f %10.1f %10d\n",
           "PERK2 + Krylov phi (O(mnr))",
           r_phi.err_fom, r_phi.ms_step, r_phi.init_ms, ni);
  }

  /* ─── Part 2: Scaling with N ─── */
  {
    printf("\n  Part 2: Scaling with grid size (r=%d, Re=%d, 20 steps)\n\n",
           r_use, Re);

    int test_N[] = {16, 24, 32, 48};
    int n_tests = 4;
    int n_steps = 20;

    printf("    %5s %5s | %10s %10s | %10s %10s | %10s %10s | %10s\n",
           "N", "n_i", "dense-exp", "init(ms)",
           "krylov-exp", "init(ms)",
           "krylov-phi", "init(ms)", "FOM");
    printf("    %5s %5s | %10s %10s | %10s %10s | %10s %10s | %10s\n",
           "-----", "-----", "----------", "----------",
           "----------", "----------",
           "----------", "----------", "----------");

    for (int t = 0; t < n_tests; t++) {
      int NN = test_N[t];
      double hh = L_dom / NN;
      double nnu = U_lid * L_dom / Re;
      int nni = NN - 2;
      int rr = std::min(r_use, nni);
      double ddt = cavity_dt(hh, nnu);
      Timer timer;

      /* FOM */
      FOMSolverOptimized fom;
      fom.init(NN, NN, NN, hh, hh, hh, nnu, ddt, U_lid);
      timer.tic();
      for (int s = 0; s < n_steps; s++) fom.step();
      double fom_ms = timer.toc() * 1000.0 / n_steps;

      /* Dense exp */
      srand(dlra_init_seed());
      DLRAMomentum d1;
      timer.tic();
      d1.init(NN, NN, NN, hh, hh, hh, nnu, ddt, rr, rr, rr, U_lid);
      double d1_init = timer.toc() * 1000.0;
      d1.init_pressure(PressureCorrectionSIMPLE::PISO, rr, rr, rr, 30);
      d1.pv_coupling.set_piso();
      timer.tic();
      for (int s = 0; s < n_steps; s++) d1.step_piso_tucker();
      double d1_ms = timer.toc() * 1000.0 / n_steps;

      /* Krylov exp */
      srand(dlra_init_seed());
      DLRAMomentum d2;
      d2.use_krylov_exp = true;
      d2.krylov_exp_depth = 5;
      timer.tic();
      d2.init(NN, NN, NN, hh, hh, hh, nnu, ddt, rr, rr, rr, U_lid);
      double d2_init = timer.toc() * 1000.0;
      d2.init_pressure(PressureCorrectionSIMPLE::PISO, rr, rr, rr, 30);
      d2.pv_coupling.set_piso();
      timer.tic();
      for (int s = 0; s < n_steps; s++) d2.step_piso_tucker();
      double d2_ms = timer.toc() * 1000.0 / n_steps;

      /* Krylov phi */
      srand(dlra_init_seed());
      DLRAMomentum d3;
      d3.use_phi_functions = true;
      d3.krylov_depth = 5;
      d3.use_krylov_exp = true;
      d3.krylov_exp_depth = 5;
      timer.tic();
      d3.init(NN, NN, NN, hh, hh, hh, nnu, ddt, rr, rr, rr, U_lid);
      double d3_init = timer.toc() * 1000.0;
      d3.init_pressure(PressureCorrectionSIMPLE::PISO, rr, rr, rr, 30);
      d3.pv_coupling.set_piso();
      timer.tic();
      for (int s = 0; s < n_steps; s++) d3.step_piso_tucker();
      double d3_ms = timer.toc() * 1000.0 / n_steps;

      printf("    %5d %5d | %8.2f ms %8.1f ms | %8.2f ms %8.1f ms"
             " | %8.2f ms %8.1f ms | %8.2f ms\n",
             NN, nni, d1_ms, d1_init, d2_ms, d2_init,
             d3_ms, d3_init, fom_ms);
    }

    printf("\n  Dense exp: O(n^3) init + O(n^2 r) per step (precomputed exp matrix)\n");
    printf("  Krylov exp: O(m n r) per step, no precomputation\n");
    printf("  Krylov phi: O(m n r) per step + HOSVD truncation for phi terms\n");
    printf("  FOM: O(n^3) per step (full-order model)\n");
  }

  /* ─── Part 3: Momentum-only convergence order ─── */
  {
    int r_conv = ni;
    printf("\n  Part 3: Time convergence (r=%d = ni FULL, momentum-only, self-ref dt/64)\n",
           r_conv);
    printf("  Full rank → no truncation/DEIM error, isolates PERK formula.\n\n");

    double T_final = 0.05;
    double dt_base = cavity_dt(h, nu);
    dt_base = std::min(dt_base, T_final / 3.0);

    int nc_u[3] = {N-1, N, N};
    int tot_u = nc_u[0]*nc_u[1]*nc_u[2];

    /* Compute references at dt/64 for both methods */
    double dt_ref = dt_base / 64.0;
    int n_ref = std::max(1, (int)std::round(T_final / dt_ref));
    dt_ref = T_final / n_ref;

    printf("  Computing references (dt_ref=%.4e, %d steps)...\n", dt_ref, n_ref);

    /* PERK2-old reference (momentum-only, no pressure) */
    srand(dlra_init_seed());
    DLRAMomentum ref_old;
    ref_old.init(N, N, N, h, h, h, nu, dt_ref, r_conv, r_conv, r_conv, U_lid);
    /* No init_pressure — step_momentum_only doesn't use it */
    for (int s = 0; s < n_ref; s++) ref_old.step_momentum_only();
    std::vector<double> ref_old_u(tot_u);
    ref_old.Y[0].to_full(ref_old_u.data());
    double norm_old_ref = 0;
    for (int i = 0; i < tot_u; i++) norm_old_ref += ref_old_u[i] * ref_old_u[i];

    /* PERK2-Krylov reference (momentum-only, no pressure) */
    srand(dlra_init_seed());
    DLRAMomentum ref_kry;
    ref_kry.init(N, N, N, h, h, h, nu, dt_ref, r_conv, r_conv, r_conv, U_lid);
    ref_kry.use_phi_functions = true;
    ref_kry.krylov_depth = 5;
    for (int s = 0; s < n_ref; s++) ref_kry.step_momentum_only();
    std::vector<double> ref_kry_u(tot_u);
    ref_kry.Y[0].to_full(ref_kry_u.data());
    double norm_kry_ref = 0;
    for (int i = 0; i < tot_u; i++) norm_kry_ref += ref_kry_u[i] * ref_kry_u[i];

    printf("  Done.\n\n");

    printf("  %12s | %-22s | %-22s\n", "", "PERK2-old (exp)", "PERK2-Krylov (phi)");
    printf("  %12s | %12s %8s | %12s %8s\n",
           "dt", "error", "order", "error", "order");
    printf("  %12s-+-%12s-%8s-+-%12s-%8s\n",
           "------------", "------------", "--------", "------------", "--------");

    double prev_err_old = 0, prev_err_kry = 0, prev_dt = 0;

    for (int refine = 0; refine < 5; refine++) {
      double dt_cur = dt_base / std::pow(2.0, refine);
      int n_steps = std::max(1, (int)std::round(T_final / dt_cur));
      dt_cur = T_final / n_steps;

      /* PERK2-old (momentum-only) */
      srand(dlra_init_seed());
      DLRAMomentum dlra_o;
      dlra_o.init(N, N, N, h, h, h, nu, dt_cur, r_conv, r_conv, r_conv, U_lid);
      bool div_old = false;
      for (int s = 0; s < n_steps; s++) {
        dlra_o.step_momentum_only();
        if (std::isnan(dlra_o.Y[0].frobenius_norm())) { div_old = true; break; }
      }

      /* PERK2-Krylov (momentum-only) */
      srand(dlra_init_seed());
      DLRAMomentum dlra_k;
      dlra_k.init(N, N, N, h, h, h, nu, dt_cur, r_conv, r_conv, r_conv, U_lid);
      dlra_k.use_phi_functions = true;
      dlra_k.krylov_depth = 5;
      bool div_kry = false;
      for (int s = 0; s < n_steps; s++) {
        dlra_k.step_momentum_only();
        if (std::isnan(dlra_k.Y[0].frobenius_norm())) { div_kry = true; break; }
      }

      /* Errors vs own reference */
      double err_old_val = 0, err_kry_val = 0;
      if (!div_old) {
        std::vector<double> u_o(tot_u);
        dlra_o.Y[0].to_full(u_o.data());
        for (int i = 0; i < tot_u; i++) {
          double d = u_o[i] - ref_old_u[i];
          err_old_val += d * d;
        }
        err_old_val = std::sqrt(err_old_val / (norm_old_ref + 1e-30));
      }
      if (!div_kry) {
        std::vector<double> u_k(tot_u);
        dlra_k.Y[0].to_full(u_k.data());
        for (int i = 0; i < tot_u; i++) {
          double d = u_k[i] - ref_kry_u[i];
          err_kry_val += d * d;
        }
        err_kry_val = std::sqrt(err_kry_val / (norm_kry_ref + 1e-30));
      }

      if (prev_dt > 0 && prev_err_old > 0 && prev_err_kry > 0
          && !div_old && !div_kry) {
        double ratio = prev_dt / dt_cur;
        double ord_old = std::log(prev_err_old / err_old_val) / std::log(ratio);
        double ord_kry = std::log(prev_err_kry / err_kry_val) / std::log(ratio);
        printf("  %12.4e | %12.4e %8.2f | %12.4e %8.2f\n",
               dt_cur, err_old_val, ord_old, err_kry_val, ord_kry);
      } else {
        printf("  %12.4e | %12.4e %8s | %12.4e %8s\n",
               dt_cur,
               div_old ? 0.0 : err_old_val, div_old ? "DIV" : "---",
               div_kry ? 0.0 : err_kry_val, div_kry ? "DIV" : "---");
      }

      if (!div_old) prev_err_old = err_old_val;
      if (!div_kry) prev_err_kry = err_kry_val;
      prev_dt = dt_cur;
    }

    printf("\n  Expected: PERK2-Krylov ≈ O(dt²), PERK2-old ≈ O(dt) or worse.\n");
    printf("  Momentum-only removes PISO splitting; near-full rank removes\n");
    printf("  truncation noise. Self-referencing cancels spatial/DEIM error.\n\n");
  }
}

/*============================================================================
 * Truncation singular value analysis
 *
 * Runs PERK2-nonstrict for a fixed number of steps and prints all singular
 * values from each truncate() call at selected time steps.  This reveals
 * how much information is discarded by the rank truncation.
 *============================================================================*/
void benchmark_truncation_svs(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  Truncation SVs: PERK2-strict-DEIM, N=%d, Re=%d, r=%d\n", N, Re, r);
  printf("================================================================\n\n");

  double U_lid = 1.0, nu = U_lid / Re, h = 1.0 / N;
  int ni = N - 1;
  r = std::min(r, ni);
  double dt = std::min(0.15 * h * h / nu, 0.2 * h);
  int n_steps = 200;
  int print_every = 50;

  printf("  dt=%.4e, steps=%d, print SVs every %d steps\n\n", dt, n_steps, print_every);

  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.init(N, N, N, h, h, h, nu, dt, r, r, r, U_lid);
  dlra.use_phi_functions = true;
  dlra.krylov_depth = 5;

  Timer timer;
  timer.tic();

  for (int step = 1; step <= n_steps; step++) {
    bool log_this = (step == 1 || step % print_every == 0);
    if (log_this) {
      printf("--- Step %d (t=%.4e) ---\n", step, dlra.time + dt);
      TuckerTensor3D::log_truncation = true;
      TuckerTensor3D::truncation_call_id = 0;
    }

    dlra.step_momentum_only();

    if (log_this) {
      TuckerTensor3D::log_truncation = false;
      printf("  ||u||=%.4e  ||v||=%.4e  ||w||=%.4e\n\n",
             dlra.Y[0].frobenius_norm(),
             dlra.Y[1].frobenius_norm(),
             dlra.Y[2].frobenius_norm());
    }
  }

  double wall = timer.toc();
  printf("Wall time: %.2f s (%.1f ms/step)\n", wall, wall * 1000.0 / n_steps);
}


/*============================================================================
 * Rank-adaptive DLRA benchmark
 *
 * Runs PERK2-strict-DEIM with adaptive truncation at several tolerances,
 * tracks the multilinear rank per mode over time, and compares error vs FOM.
 * Outputs TSV for plotting.
 *============================================================================*/
void benchmark_adaptive(int N, int Re) {
  printf("================================================================\n");
  printf("  Rank-Adaptive DLRA: N=%d, Re=%d\n", N, Re);
  printf("================================================================\n\n");

  double U_lid = 1.0, nu = U_lid / Re, h = 1.0 / N;
  int ni = N - 1;
  double dt = std::min(0.15 * h * h / nu, 0.2 * h);
  int n_steps = 200;
  int r_max = std::min(ni, 32);
  int r_init = 8;  /* initial rank for HOSVD initialization */
  int krylov_m = 5;

  /* Anisotropy-pilot knobs (F-9/F-10/F-11): the committed defaults above are
     unchanged unless these env vars are set.
       DLRA_ADAPT_RMAX  — lift the rank cap (paper table was cap-bound at 32)
       DLRA_ADAPT_STEPS — run past the 200-step transient for time-averaging
       DLRA_ADAPT_TOL   — single tolerance instead of the {1e-4,1e-6,1e-8} sweep
       DLRA_ADAPT_PILOT — 1: skip margin sweep + FOM reference (rank stats only;
                          the r_ref=r_max reference is unaffordable at lifted cap) */
  if (const char* e = std::getenv("DLRA_ADAPT_RMAX"))
    r_max = std::min(ni, std::atoi(e));
  if (const char* e = std::getenv("DLRA_ADAPT_STEPS"))
    n_steps = std::atoi(e);
  bool pilot = false;
  if (const char* e = std::getenv("DLRA_ADAPT_PILOT"))
    pilot = (std::atoi(e) != 0);

  int nc_u[3] = {N-1, N, N};
  int tot_u = nc_u[0] * nc_u[1] * nc_u[2];

  printf("  dt=%.4e, steps=%d, r_init=%d, r_max=%d%s\n\n",
         dt, n_steps, r_init, r_max, pilot ? "  [pilot: no ref/margins]" : "");

  /* ── FOM reference (high-rank, not full) ── */
  int r_ref = r_max;  /* r=32 reference — accurate enough vs full rank */
  std::vector<double> ref_u(tot_u, 0.0);
  double norm_ref = 0;
  if (!pilot) {
    printf("  Computing reference (r=%d, %d steps)...\n", r_ref, n_steps);
    srand(dlra_init_seed());
    DLRAMomentum fom;
    fom.init(N, N, N, h, h, h, nu, dt, r_ref, r_ref, r_ref, U_lid);
    fom.use_phi_functions = true;
    fom.krylov_depth = krylov_m;
    for (int s = 0; s < n_steps; s++) fom.step_momentum_only();
    fom.Y[0].to_full(ref_u.data());
    for (int i = 0; i < tot_u; i++) norm_ref += ref_u[i] * ref_u[i];
    norm_ref = std::sqrt(norm_ref);
    printf("  FOM done. ||u_ref||=%.4e\n\n", norm_ref);
  } else {
    printf("  Pilot mode: FOM reference skipped (rank statistics only).\n\n");
  }

  /* ── DEIM margin sweep at tol=1e-4 ── */
  if (!pilot) {
    double tol = 1e-4;
    int margins[] = {4, 8, 12, 24};
    int n_margins = 4;
    printf("  DEIM margin sweep (tol=%.0e):\n", tol);
    printf("  %8s %8s %10s %20s %20s\n",
           "margin", "ms/step", "error", "u-ranks(final)", "v-ranks(final)");
    for (int mi = 0; mi < n_margins; mi++) {
      int margin = margins[mi];
      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.init(N, N, N, h, h, h, nu, dt, r_init, r_init, r_init, U_lid);
      dlra.use_phi_functions = true;
      dlra.krylov_depth = krylov_m;
      Timer timer; timer.tic();
      for (int step = 1; step <= n_steps; step++)
        step_momentum_D_energy(dlra, tol, 1, r_max, krylov_m);
      double wall = timer.toc();
      std::vector<double> u(tot_u);
      dlra.Y[0].to_full(u.data());
      double err = 0;
      for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_u[i]; err += d*d; }
      err = std::sqrt(err) / (norm_ref + 1e-30);
      printf("  %8d %8.1f %10.4e   (%d,%d,%d)            (%d,%d,%d)\n",
             margin, wall * 1000.0 / n_steps, err,
             dlra.Y[0].r[0], dlra.Y[0].r[1], dlra.Y[0].r[2],
             dlra.Y[1].r[0], dlra.Y[1].r[1], dlra.Y[1].r[2]);
    }
    printf("\n");
  }

  /* ── Tolerances to test (with best margin) ── */
  double tols[] = {1e-4, 1e-6, 1e-8};
  int n_tols = 3;
  if (const char* e = std::getenv("DLRA_ADAPT_TOL")) {
    tols[0] = std::atof(e);
    n_tols = 1;
  }
  int best_margin = 8;  /* will be refined after margin sweep */

  /* Open TSV for rank history */
  FILE* ftsv = fopen("adaptive_ranks.tsv", "w");
  fprintf(ftsv, "tol\tstep\ttime\tu_r0\tu_r1\tu_r2\tv_r0\tv_r1\tv_r2\tw_r0\tw_r1\tw_r2\n");

  /* ── Run adaptive for each tolerance ── */
  for (int ti = 0; ti < n_tols; ti++) {
    double tol = tols[ti];
    printf("  --- tol = %.0e ---\n", tol);

    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu, dt, r_init, r_init, r_init, U_lid);
    dlra.use_phi_functions = true;
    dlra.krylov_depth = krylov_m;

    Timer timer;
    timer.tic();

    for (int step = 1; step <= n_steps; step++) {
      step_momentum_D_energy(dlra, tol, 1, r_max, krylov_m);

      /* Record ranks */
      RankRecord rec = get_rank_record(dlra);
      fprintf(ftsv, "%.0e\t%d\t%.6e\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
              tol, step, rec.time,
              rec.r_u[0], rec.r_u[1], rec.r_u[2],
              rec.r_v[0], rec.r_v[1], rec.r_v[2],
              rec.r_w[0], rec.r_w[1], rec.r_w[2]);

      if (step == 1 || step % 50 == 0) {
        printf("    step %3d: u=(%d,%d,%d) v=(%d,%d,%d) w=(%d,%d,%d)\n",
               step,
               rec.r_u[0], rec.r_u[1], rec.r_u[2],
               rec.r_v[0], rec.r_v[1], rec.r_v[2],
               rec.r_w[0], rec.r_w[1], rec.r_w[2]);
      }
    }

    double wall = timer.toc();

    /* Compute error vs FOM (skipped in pilot mode: no reference) */
    if (!pilot) {
      std::vector<double> u(tot_u);
      dlra.Y[0].to_full(u.data());
      double err = 0;
      for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_u[i]; err += d*d; }
      err = std::sqrt(err) / (norm_ref + 1e-30);
      printf("    error=%.4e, wall=%.2fs (%.1f ms/step)\n\n",
             err, wall, wall * 1000.0 / n_steps);
    } else {
      printf("    wall=%.2fs (%.1f ms/step)\n\n", wall, wall * 1000.0 / n_steps);
    }
  }

  /* ── Fixed-rank r=8 for comparison ── */
  if (!pilot) {
    printf("  --- fixed r=8 ---\n");
    srand(dlra_init_seed());
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu, dt, 8, 8, 8, U_lid);
    dlra.use_phi_functions = true;
    dlra.krylov_depth = krylov_m;

    Timer timer;
    timer.tic();
    for (int step = 1; step <= n_steps; step++) {
      dlra.step_momentum_only();
      if (step == 1 || step % 50 == 0) {
        printf("    step %3d: u=(%d,%d,%d)\n", step,
               dlra.Y[0].r[0], dlra.Y[0].r[1], dlra.Y[0].r[2]);
      }
    }
    double wall = timer.toc();

    std::vector<double> u(tot_u);
    dlra.Y[0].to_full(u.data());
    double err = 0;
    for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_u[i]; err += d*d; }
    err = std::sqrt(err) / (norm_ref + 1e-30);

    printf("    error=%.4e, wall=%.2fs (%.1f ms/step)\n\n",
           err, wall, wall * 1000.0 / n_steps);
  }

  fclose(ftsv);
  printf("  Rank history written to adaptive_ranks.tsv\n");
}

/*============================================================================
 * F-4 memory probe: run exactly ONE solver in this process so an external
 * `/usr/bin/time -v` (Maximum resident set size) yields a clean per-solver
 * operational peak.  Backs tab:cavity-scaling's caption claim that the DLRA
 * operational peak (Krylov bases, projection intermediates, exp-sum nodes)
 * is O(rN), vs the FOM's O(N^3) — previously stated as unmeasured.
 *
 *   memprobe fom  <N> [steps]     BLAS-optimized full-order PISO baseline
 *   memprobe dlra <N> <r> [steps] production DLRA Tucker PISO (phi-Krylov)
 *============================================================================*/
void benchmark_memprobe(const std::string& which, int N, int r, int n_steps) {
  double U_lid = 1.0, Re = 100.0, nu = U_lid / Re, h = 1.0 / N;
  double dt = std::min(0.15 * h * h / nu, 0.2 * h);
  printf("  memprobe: %s  N=%d r=%d steps=%d dt=%.3e\n",
         which.c_str(), N, r, n_steps, dt);

  /* Per-step wall times; the first two steps are warm-up and not reported.
   * One solver per process, so /usr/bin/time -v's peak RSS is this solver's. */
  std::vector<double> ms;
  auto timed = [&](auto&& step_fn) {
    for (int s = 0; s < n_steps; s++) {
      auto t0 = std::chrono::steady_clock::now();
      step_fn();
      double t = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
      if (s >= 2) ms.push_back(t);
    }
  };
  auto report = [&]() {
    if (ms.empty()) return;
    std::vector<double> v = ms;
    std::sort(v.begin(), v.end());
    double med = (v.size() % 2) ? v[v.size() / 2]
                                : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    printf("  ms/step: median %.2f  min %.2f  max %.2f  (%zu timed steps)\n",
           med, v.front(), v.back(), v.size());
  };

  if (which == "fom") {
    FOMSolverOptimized fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid);
    timed([&] { fom.step(); });
    report();
    printf("  done (fom).\n");
  }
#ifdef DLRA_WITH_FFTW
  else if (which == "fomfft") {
    FOMSolverFFT fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid, FOMSolverFFT::LAWSON, false);
    printf("  FFTW planning %.2f s\n", fom.plan_seconds);
    timed([&] { fom.step(); });
    report();
    printf("  done (fomfft): KE=%.6e\n", fom.kinetic_energy());
  }
#endif
  else {
    srand(dlra_init_seed());
    int L_poisson = (N >= 128) ? 50 : 30;
    DLRAMomentum dlra;
    dlra.init(N, N, N, h, h, h, nu, dt, r, r, r, U_lid);
    dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r, r, r, L_poisson);
    dlra.pv_coupling.set_piso();
    /* DLRA_MEMPROBE_PROFILE=1: stage profile (2026-12-01).  The named stage
     * profile and the rounding phases are reset after DLRA_PROFILE_SKIP
     * warm-up steps (default 2) and reported per step over the rest. */
    const bool prof = std::getenv("DLRA_MEMPROBE_PROFILE") != nullptr;
    int skip = 2;
    if (const char* e = std::getenv("DLRA_PROFILE_SKIP")) skip = std::max(0, std::atoi(e));
    if (prof) { g_timings().reset(); g_timings().enabled = true; g_nprof().on = true; }
    double t_prof = 0.0;
    int n_prof = 0;
    for (int s = 0; s < n_steps; s++) {
      if (prof && s == skip) {
        g_timings().reset(); g_timings().enabled = true;
        g_nprof().reset();
        RoundProfile& rp = g_round_profile();
        for (int a = 0; a < RoundProfile::NSITE; a++) {
          rp.calls[a] = 0; rp.retries[a] = 0;
          for (int b = 0; b < RoundProfile::NPHASE; b++) rp.t[a][b] = 0.0;
        }
      }
      auto t0 = std::chrono::steady_clock::now();
      dlra.step_piso_tucker();
      double t = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
      if (s >= 2) ms.push_back(t);
      if (s >= skip) { t_prof += t; n_prof++; }
    }
    report();
    if (prof && n_prof > 0) {
      const double step = t_prof / n_prof;
      printf("\n  stage profile: %d steps after %d warm-up, %.2f ms/step\n", n_prof, skip, step);
      printf("  %-58s %10s %7s %9s\n", "stage", "ms/step", "%", "calls/st");
      double sum = 0.0;
      for (const auto& name : g_nprof().order) {
        const auto& e = g_nprof().acc.at(name);
        sum += e.first;
        printf("  %-58s %10.3f %6.1f%% %9.1f\n", name.c_str(), e.first / n_prof,
               100.0 * e.first / t_prof, (double)e.second / n_prof);
      }
      printf("  %-58s %10.3f %6.1f%%\n", "(unattributed: copies, glue)", (t_prof - sum) / n_prof,
             100.0 * (t_prof - sum) / t_prof);
      const RoundProfile& rp = g_round_profile();
      if (rp.enabled) {
        static const char* sn[RoundProfile::NSITE] = {"other", "poisson", "fused", "phi"};
        static const char* pn[RoundProfile::NPHASE] = {"sketch", "qr", "probe", "project", "guard", "trunc"};
        printf("\n  rounding phases (ms/step)  %-8s %7s", "", "calls");
        for (int b = 0; b < RoundProfile::NPHASE; b++) printf(" %8s", pn[b]);
        printf("  retries\n");
        for (int a = 0; a < RoundProfile::NSITE; a++) {
          if (!rp.calls[a]) continue;
          printf("  %-35s %7.1f", sn[a], (double)rp.calls[a] / n_prof);
          for (int b = 0; b < RoundProfile::NPHASE; b++) printf(" %8.2f", rp.t[a][b] / n_prof);
          printf("  %ld\n", rp.retries[a]);
        }
      }
    }
    printf("  done (dlra): ||u||=%.6e\n", dlra.Y[0].frobenius_norm());
  }
}

/*============================================================================
 * PERK Performance & Work-Precision Benchmark
 *
 * Arms 0-4 and 12 use the full-grid orthogonal projector of
 * project_and_truncate_ortho: the orthogonal projection onto W = V₁+V₂+V₃
 * (7-term inclusion-exclusion), followed by an HOSVD to rank r:
 *   - PERK1 (exp): exp on G, dense precomputed exponentials
 *   - PERK2 (exp midpoint): Lawson midpoint, exp(h/2 L) on G₂
 *   - PERK1 (φ₁): φ₁ via extended Krylov
 *   - PERK2 non-strict (φ₁): the φ₁ midpoint, c₂=1/2
 *   - PERK2 strict (φ₁+φ₂): φ₁+φ₂, c₂=1, separate Krylov builds
 *   - PERK2 strict c₂=½ (arm 12): the same with c₂=½, i.e. eq:perk2
 * Arms 5-8 are the production V-DEIM steppers: strict two-φ (c₂=½, φ by
 * the default quadrature) and the φ₁ midpoint (combined Krylov), plus both
 * with the stage-2 projector frozen.  Arms 9-11 run the SAME steppers as
 * 5/6 and a φ₁ PERK1 with projector_kind = OrthogonalDense, the exact
 * Dirac-Frenkel projection onto T_Y of the dense convection (no HOSVD of
 * the projected field): a check of the tangent-space projection itself.
 *
 * Reference (Part 2), DLRA_PERK_REF:
 *   unset/legacy — PERK2 (exp midpoint) of arm 1 at rank min(N-1, 2r),
 *                  dt_base/32, from rest: the harness's reference by design
 *                  (a same-rank self-reference from a developed state was
 *                  found floor-masked in 2026-07); rank 31 at N=32, r=16.
 *   same         — opt-in cross-check at the arms' own rank r: arm 10 at
 *                  dt_base/DIV for the error column, arm 5 at dt_base/DIV for
 *                  the V-DEIM arms' err_own column, and both again at
 *                  2·dt_base/DIV as a self-check (DLRA_PERK_REF_DIV, 512).
 *
 * Outputs:
 *   1. Timing table (ms/step) at various N
 *   2. Work-precision data (error vs wall time) → TSV for plotting
 *   3. Convergence order (error vs dt) → TSV for plotting
 *============================================================================*/
static void perk_perf_setup(DLRAMomentum& d, int id) {
  for (int c = 0; c < 3; c++) {
    d.perk[c].freeze_stage2_projector = (id == 7 || id == 8);
    if (id >= 9 && id <= 11) d.perk[c].projector_kind = ProjectorKind::OrthogonalDense;
  }
}

static void perk_perf_step(DLRAMomentum& d, int id, int krylov_m) {
  switch (id) {
    case 0: d.step_momentum_only_ortho(1); break;
    case 1: d.step_momentum_only_ortho(2); break;
    case 2: d.step_momentum_only_krylov(1, krylov_m); break;
    case 3: d.step_momentum_only_nonstrict(krylov_m); break;
    case 5: case 7: case 9:
      d.step_momentum_only_deim_combined(false, krylov_m); break;
    case 6: case 8: case 10:
      d.step_momentum_only_deim_combined(true, krylov_m); break;
    case 11: d.step_momentum_only_deim_perk1(krylov_m); break;
    case 12: d.step_momentum_only_krylov(2, krylov_m, 0.5); break;
    default: d.step_momentum_only_krylov(2, krylov_m); break;  /* 4 */
  }
}

void benchmark_perk_performance(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  PERK Performance Benchmark: N=%d, Re=%d, r=%d\n", N, Re, r);
  printf("================================================================\n\n");

  double U_lid = 1.0;
  double nu = U_lid / Re;
  double h = 1.0 / N;
  int ni = N - 1;
  r = std::min(r, ni);
  int krylov_m = 2;

  int nc_u[3] = {N-1, N, N};
  int tot_u = nc_u[0] * nc_u[1] * nc_u[2];

  /* ──────────────────────────────────────────────────────────────────────
   * Part 1: Timing table — ms/step for each method
   * ──────────────────────────────────────────────────────────────────────*/
  {
    printf("  Part 1: Timing (10 steps, N=%d, r=%d)\n\n", N, r);

    double dt_time = std::min(0.15 * h * h / nu, 0.2 * h);
    int n_warmup = 2, n_timed = 10;
    Timer timer;

    struct MethodSpec {
      const char* name;
      int id; /* 0=PERK1-exp, 1=PERK2-exp, 2=PERK1-phi, 3=PERK2-ns, 4=PERK2-strict,
                 5=PERK2-VDEIM-strict, 6=PERK2-VDEIM-midpoint (production path),
                 7/8 = 5/6 with the stage-2 DEIM projector frozen (reuses the
                 stage-1 projector; isolates cross-stage index switching),
                 9/10 = 5/6 with the dense Dirac-Frenkel projector,
                 11 = φ₁ PERK1 with the dense Dirac-Frenkel projector,
                 12 = 4 with c₂=½ (eq:perk2 on the projector of 0-4) */
    };
    MethodSpec methods[] = {
      {"PERK1 (exp)",          0},
      {"PERK2 (exp midpt)",    1},
      {"PERK1 (phi1)",         2},
      {"PERK2 non-strict",     3},
      {"PERK2 strict",         4},
      {"PERK2 VDEIM strict",   5},
      {"PERK2 VDEIM midpt",    6},
      {"PERK2 VDEIM str-fz",   7},
      {"PERK2 VDEIM mid-fz",   8},
      {"PERK2 ORTHO strict",   9},
      {"PERK2 ORTHO midpt",   10},
      {"PERK1 ORTHO (phi1)",  11},
      {"PERK2 strict c2=1/2", 12},
    };
    int n_methods = 13;

    printf("  %-22s %10s %10s\n", "Method", "ms/step", "init(ms)");
    printf("  %-22s %10s %10s\n", "----------------------", "----------", "----------");

    for (int m = 0; m < n_methods; m++) {
      srand(dlra_init_seed());
      timer.tic();
      DLRAMomentum dlra;
      dlra.init(N, N, N, h, h, h, nu, dt_time, r, r, r, U_lid);
      double t_init = timer.toc() * 1000.0;
      perk_perf_setup(dlra, methods[m].id);

      /* Warmup */
      for (int s = 0; s < n_warmup; s++)
        perk_perf_step(dlra, methods[m].id, krylov_m);

      timer.tic();
      for (int s = 0; s < n_timed; s++)
        perk_perf_step(dlra, methods[m].id, krylov_m);
      double ms_per_step = timer.toc() * 1000.0 / n_timed;

      printf("  %-22s %10.2f %10.1f\n", methods[m].name, ms_per_step, t_init);
    }

    /* Also time FOM */
    {
      srand(dlra_init_seed());
      timer.tic();
      DLRAMomentum dlra_fom;
      dlra_fom.init(N, N, N, h, h, h, nu, dt_time, ni, ni, ni, U_lid);
      double t_init = timer.toc() * 1000.0;
      for (int s = 0; s < n_warmup; s++) dlra_fom.step_momentum_only_ortho(1);
      timer.tic();
      for (int s = 0; s < n_timed; s++) dlra_fom.step_momentum_only_ortho(1);
      double ms = timer.toc() * 1000.0 / n_timed;
      printf("  %-22s %10.2f %10.1f\n", "FOM (PERK1, r=n)", ms, t_init);
    }
  }

  /* ──────────────────────────────────────────────────────────────────────
   * Part 2: Convergence + work-precision (error vs dt AND error vs time)
   * ──────────────────────────────────────────────────────────────────────*/
  {
    double T_final = 0.05;
    double dt_base = std::min(0.15 * h * h / nu, 0.2 * h);
    dt_base = std::min(dt_base, T_final / 3.0);

    printf("\n  Part 2: Convergence & work-precision (N=%d, r=%d, T=%.3f)\n\n", N, r, T_final);

    /* Method specs (index = perk_perf_step id) */
    const int NM = 13;
    const char* names[NM] = {
      "PERK1(exp)", "PERK2(exp)", "PERK1(phi)", "PERK2(ns)", "PERK2(strict)",
      "VDEIM(strict)", "VDEIM(midpt)", "VDEIM(str-fz)", "VDEIM(mid-fz)",
      "ORTHO(strict)", "ORTHO(midpt)", "ORTHO(perk1)", "PERK2(str-half)"
    };

    auto l2norm = [&](const std::vector<double>& a) {
      double s = 0;
      for (int i = 0; i < tot_u; i++) s += a[i] * a[i];
      return std::sqrt(s);
    };
    auto l2dist = [&](const std::vector<double>& a, const std::vector<double>& b) {
      double s = 0;
      for (int i = 0; i < tot_u; i++) { double d = a[i] - b[i]; s += d * d; }
      return std::sqrt(s);
    };

    const char* ref_env = std::getenv("DLRA_PERK_REF");
    const bool same_ref = ref_env && std::strcmp(ref_env, "same") == 0;
    std::vector<double> ref_u(tot_u), refV_u;  /* refV_u: the V-DEIM arms' own limit */
    double norm_ref = 0, norm_refV = 0;

    if (!same_ref) {
      /* Legacy reference: PERK2-ortho (exp midpoint) at rank min(N-1, 2r),
       * at dt_base/32, or dt_base/DLRA_PERK_LEGACY_DIV: with the exact lid
       * datum every arm is second order, and at /32 the reference's own time
       * error (~2e-6 at N=32) is reached by the fourth step already. */
      int r_ref = std::min(ni, 2 * r);
      double ref_div_legacy = 32.0;
      if (const char* e = std::getenv("DLRA_PERK_LEGACY_DIV"))
        ref_div_legacy = std::max(2, std::atoi(e));
      double dt_ref = dt_base / ref_div_legacy;
      int n_ref = std::max(1, (int)std::round(T_final / dt_ref));
      dt_ref = T_final / n_ref;

      printf("  Computing reference (PERK2-ortho, r=%d, dt=%.3e, %d steps)...\n",
             r_ref, dt_ref, n_ref);
      srand(dlra_init_seed());
      DLRAMomentum ref;
      ref.init(N, N, N, h, h, h, nu, dt_ref, r_ref, r_ref, r_ref, U_lid);
      for (int s = 0; s < n_ref; s++) ref.step_momentum_only_ortho(2);
      ref.Y[0].to_full(ref_u.data());
      for (int i = 0; i < tot_u; i++) norm_ref += ref_u[i] * ref_u[i];
      norm_ref = std::sqrt(norm_ref);
      printf("  Done. ||ref||=%.4e\n\n", norm_ref);
    } else {
      /* Same-rank references: each projector's own dt -> 0 limit at rank r */
      int ref_div = 512;
      if (const char* e = std::getenv("DLRA_PERK_REF_DIV"))
        ref_div = std::max(2, std::atoi(e));
      auto run_ref = [&](int id, int divisor, std::vector<double>& out) {
        double dtr = dt_base / divisor;
        int nr = std::max(1, (int)std::round(T_final / dtr));
        dtr = T_final / nr;
        printf("  Computing reference %s (rank %d, dt=%.3e, %d steps)...\n",
               names[id], r, dtr, nr);
        fflush(stdout);
        srand(dlra_init_seed());
        DLRAMomentum d;
        d.init(N, N, N, h, h, h, nu, dtr, r, r, r, U_lid);
        perk_perf_setup(d, id);
        for (int s = 0; s < nr; s++) perk_perf_step(d, id, krylov_m);
        out.assign(tot_u, 0.0);
        d.Y[0].to_full(out.data());
      };
      std::vector<double> ref2, refV2;
      run_ref(10, ref_div, ref_u);       /* ORTHO(midpt): the error column */
      run_ref(10, ref_div / 2, ref2);    /* self-check at twice the step   */
      run_ref(5, ref_div, refV_u);       /* VDEIM(strict): err_own column  */
      run_ref(5, ref_div / 2, refV2);
      norm_ref = l2norm(ref_u);
      norm_refV = l2norm(refV_u);
      /* Richardson estimates of the two dt -> 0 limits (orders 2 and 1) */
      std::vector<double> limO(tot_u), limV(tot_u);
      for (int i = 0; i < tot_u; i++) {
        limO[i] = (4.0 * ref_u[i] - ref2[i]) / 3.0;
        limV[i] = 2.0 * refV_u[i] - refV2[i];
      }
      printf("  ||ref||=%.4e (ORTHO(midpt)),  ||refV||=%.4e (VDEIM(strict))\n",
             norm_ref, norm_refV);
      printf("  self-check |ref(dt)-ref(2dt)|/|ref|:  ORTHO(midpt) %.3e"
             "   VDEIM(strict) %.3e\n",
             l2dist(ref_u, ref2) / norm_ref, l2dist(refV_u, refV2) / norm_refV);
      printf("  V-DEIM vs orthogonal limit:  |refV-ref|/|ref| = %.3e"
             ",  Richardson |limV-limO|/|ref| = %.3e\n\n",
             l2dist(refV_u, ref_u) / norm_ref, l2dist(limV, limO) / norm_ref);
    }

    printf("  %12s |", "dt");
    for (int m = 0; m < NM; m++) printf(" %13s    |", names[m]);
    printf("\n");
    printf("  %12s |", "");
    for (int m = 0; m < NM; m++) printf(" %8s %4s   |", "error", "ord");
    printf("\n");
    printf("  %12s-+", "------------");
    for (int m = 0; m < NM; m++) printf("-%8s-%4s---+", "--------", "----");
    printf("\n");

    double prev_err[NM] = {};
    double prev_dt = 0;

    /* Also collect data for TSV output */
    struct DataPoint { double dt; double err; double err_own; double wall_ms; int steps; };
    std::vector<DataPoint> data[NM];

    int n_refine = 6;
    for (int ref_idx = 0; ref_idx < n_refine; ref_idx++) {
      double dt_cur = dt_base / std::pow(2.0, ref_idx);
      int n_steps = std::max(1, (int)std::round(T_final / dt_cur));
      dt_cur = T_final / n_steps;

      double errs[NM] = {};
      double wall[NM] = {};
      bool div[NM] = {};
      Timer timer;

      for (int m = 0; m < NM; m++) {
        srand(dlra_init_seed());
        DLRAMomentum dlra;
        dlra.init(N, N, N, h, h, h, nu, dt_cur, r, r, r, U_lid);
        perk_perf_setup(dlra, m);

        timer.tic();
        for (int s = 0; s < n_steps; s++) {
          perk_perf_step(dlra, m, krylov_m);
          if (std::isnan(dlra.Y[0].frobenius_norm())) { div[m] = true; break; }
        }
        wall[m] = timer.toc() * 1000.0;

        if (!div[m]) {
          std::vector<double> u(tot_u);
          dlra.Y[0].to_full(u.data());
          double e = 0;
          for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_u[i]; e += d*d; }
          errs[m] = std::sqrt(e) / (norm_ref + 1e-30);
          /* err_own: the V-DEIM arms against the V-DEIM limit; the
             orthogonal arms' own limit is the error column's reference */
          double e_own = std::nan("");
          if (same_ref && m >= 5 && m <= 8)
            e_own = l2dist(u, refV_u) / (norm_refV + 1e-30);
          else if (same_ref && m >= 9 && m <= 11)
            e_own = errs[m];
          data[m].push_back({dt_cur, errs[m], e_own, wall[m], n_steps});
        }
      }

      /* Print row */
      printf("  %12.4e |", dt_cur);
      for (int m = 0; m < NM; m++) {
        if (div[m]) {
          printf(" %8s %4s   |", "DIV", "");
        } else if (prev_dt > 0 && prev_err[m] > 0 && errs[m] > 0) {
          double ord = std::log(prev_err[m] / errs[m]) / std::log(prev_dt / dt_cur);
          printf(" %8.2e %4.1f   |", errs[m], ord);
        } else {
          printf(" %8.2e %4s   |", errs[m], "---");
        }
      }
      printf("\n");

      for (int m = 0; m < NM; m++) if (!div[m]) prev_err[m] = errs[m];
      prev_dt = dt_cur;
    }

    /* Write TSV files for plotting */
    {
      FILE* f = fopen("perk_convergence.tsv", "w");
      if (f) {
        if (same_ref) fprintf(f, "method\tdt\terror\twall_ms\tsteps\terr_own\n");
        else          fprintf(f, "method\tdt\terror\twall_ms\tsteps\n");
        for (int m = 0; m < NM; m++)
          for (auto& dp : data[m]) {
            if (same_ref)
              fprintf(f, "%s\t%.6e\t%.6e\t%.3f\t%d\t%.6e\n", names[m], dp.dt, dp.err,
                      dp.wall_ms, dp.steps, dp.err_own);
            else
              fprintf(f, "%s\t%.6e\t%.6e\t%.3f\t%d\n", names[m], dp.dt, dp.err, dp.wall_ms, dp.steps);
          }
        fclose(f);
        printf("\n  Data written to perk_convergence.tsv\n");
      }
    }

    if (same_ref) {
      printf("\n  V-DEIM arms against their own limit (VDEIM(strict) at the reference step):\n");
      for (int m = 5; m <= 8; m++) {
        printf("  %-14s", names[m]);
        double pe = 0, pd = 0;
        for (auto& dp : data[m]) {
          if (pe > 0 && dp.err_own > 0)
            printf("  %.3e (%5.2f)", dp.err_own, std::log(pe / dp.err_own) / std::log(pd / dp.dt));
          else
            printf("  %.3e        ", dp.err_own);
          pe = dp.err_own; pd = dp.dt;
        }
        printf("\n");
      }
    }

    /* Print work-precision table */
    printf("\n  Work-precision (error vs wall time):\n\n");
    printf("  %12s |", "wall(ms)");
    for (int m = 0; m < NM; m++) printf(" %13s |", names[m]);
    printf("\n");
    printf("  %12s-+", "------------");
    for (int m = 0; m < NM; m++) printf("-%13s-+", "-------------");
    printf("\n");
    for (int ref_idx = 0; ref_idx < n_refine; ref_idx++) {
      /* Find the data point for this refinement level */
      bool has_any = false;
      for (int m = 0; m < NM; m++)
        if (ref_idx < (int)data[m].size()) has_any = true;
      if (!has_any) break;

      double dt_cur = dt_base / std::pow(2.0, ref_idx);
      int n_steps = std::max(1, (int)std::round(T_final / dt_cur));

      printf("  %4d steps   |", n_steps);
      for (int m = 0; m < NM; m++) {
        if (ref_idx < (int)data[m].size())
          printf(" %6.1f / %5.1e |", data[m][ref_idx].wall_ms, data[m][ref_idx].err);
        else
          printf(" %13s |", "---");
      }
      printf("\n");
    }
  }
}

/*============================================================================
 * lidorder N Re r  (2026-09-30 mechanism study, track_w)
 *
 * Which of the finite-rank order-1 mechanisms of the V-DEIM PERK2 path does
 * projecting the lid datum b_BC with the convection drive?  Momentum only,
 * with the set-up of perk_perf Part 2 (same random start, T=0.05, dt_base =
 * min(0.15 h^2/nu, 0.2 h, T/3), six halvings), over the arms
 *   form       strict two-phi (eq:perk2, quadrature phi-sums) | exponential
 *              midpoint (phi_1 only, Krylov: DLRA_PERK2_MIDPOINT's step)
 * x projector  V-DEIM | V-DEIM with the stage-2 projector frozen (the stage-1
 *              DEIM indices and projector reused at Y_half) | Dirac-Frenkel
 *              of the dense convection (DLRA_DENSE_ORTHO=3)
 * x lid        projected with the convection (production) | exact source
 *              (DLRAMomentum::lid_exact)
 * all inside the same combined steps, so only the named ingredient differs.
 * Each arm is measured against ITSELF at dt_base/DLRA_LIDORDER_REF (512),
 * so the order is the scheme's own and no reference mismatch enters, and
 * against the full-rank solution (orthogonal PERK2 at full rank, where the
 * projection is the identity, at dt_base/128), which shows the low-rank
 * model error each arm converges to.  Slopes: least squares over the four
 * coarsest steps, as in fig:perk-convergence.  DLRA_LIDORDER_ARMS=k1,k2,..
 * selects arms; DLRA_ROUND_EXACT=1 takes the sketch out of the rounding.
 *============================================================================*/
void benchmark_lid_order(int N, int Re, int r) {
  printf("================================================================\n");
  printf("  Lid-term order study (momentum only): N=%d, Re=%d, r=%d\n", N, Re, r);
  printf("================================================================\n\n");

  const double U_lid = 1.0, nu = U_lid / Re, h = 1.0 / N;
  r = std::min(r, N - 1);
  const int krylov_m = 2;
  const size_t tot_u = (size_t)(N - 1) * N * N;
  const double T_final = 0.05;
  double dt_base = std::min(0.15 * h * h / nu, 0.2 * h);
  dt_base = std::min(dt_base, T_final / 3.0);
  const int n_refine = 6;
  double ref_div = 512.0;
  if (const char* e = std::getenv("DLRA_LIDORDER_REF")) ref_div = std::atof(e);

  struct Arm { const char* key; bool midpoint; int proj; bool lid_exact; };
  const Arm all_arms[] = {
    {"strict_vdeim_proj", false, 0, false}, {"strict_vdeim_exact", false, 0, true},
    {"strict_frozen_proj", false, 1, false}, {"strict_frozen_exact", false, 1, true},
    {"strict_ortho_proj", false, 2, false}, {"strict_ortho_exact", false, 2, true},
    {"midpt_vdeim_proj", true, 0, false}, {"midpt_vdeim_exact", true, 0, true},
    {"midpt_frozen_proj", true, 1, false}, {"midpt_frozen_exact", true, 1, true},
    {"midpt_ortho_proj", true, 2, false}, {"midpt_ortho_exact", true, 2, true},
  };
  std::vector<Arm> arms;
  const char* sel = std::getenv("DLRA_LIDORDER_ARMS");
  for (const Arm& a : all_arms)
    if (!sel || (std::string(",") + sel + ",").find(std::string(",") + a.key + ",") != std::string::npos)
      arms.push_back(a);

  /* one run to T_final; returns the steps, fills u and the wall time.
   * arm == nullptr: the full-rank orthogonal reference */
  auto run = [&](const Arm* arm, int rank, double dt_target,
                 std::vector<double>& u, double& wall_ms) {
    int n_steps = std::max(1, (int)std::round(T_final / dt_target));
    double dt = T_final / n_steps;
    srand(dlra_init_seed());
    DLRAMomentum d;
    d.init(N, N, N, h, h, h, nu, dt, rank, rank, rank, U_lid);
    d.lid_exact = arm && arm->lid_exact;
    d.dense_ortho_mode = (arm && arm->proj == 2) ? 3 : 0;
    for (int c = 0; c < 3; c++) d.perk[c].freeze_stage2_projector = arm && arm->proj == 1;
    Timer t;
    t.tic();
    for (int s = 0; s < n_steps; s++) {
      if (!arm) d.step_momentum_only_ortho(2);
      else d.step_momentum_only_deim_combined(arm->midpoint, krylov_m);
    }
    wall_ms = t.toc() * 1000.0;
    u.assign(tot_u, 0.0);
    d.Y[0].to_full(u.data());
    return n_steps;
  };
  auto rel = [&](const std::vector<double>& a, const std::vector<double>& b) {
    double e = 0.0, nb = 0.0;
    for (size_t i = 0; i < tot_u; i++) { double q = a[i] - b[i]; e += q * q; nb += b[i] * b[i]; }
    return std::sqrt(e / std::max(nb, 1e-300));
  };
  auto ls_slope = [](const std::vector<double>& dts, const std::vector<double>& es, int m) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < m; i++) {
      double x = std::log(dts[i]), y = std::log(es[i]);
      sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    return (m * sxy - sx * sy) / (m * sxx - sx * sx);
  };

  double wall = 0.0;
  std::vector<double> u_full;
  int n_full = run(nullptr, N, dt_base / 128.0, u_full, wall);
  printf("  full-rank reference: orthogonal PERK2 at rank %d, %d steps (%.1f s)\n",
         N, n_full, wall / 1000.0);
  printf("  self references at dt_base/%g; DLRA_ROUND_EXACT=%s\n\n", ref_div,
         std::getenv("DLRA_ROUND_EXACT") ? std::getenv("DLRA_ROUND_EXACT") : "(unset)");

  char fn[128];
  snprintf(fn, sizeof fn, "lidorder_N%d_r%d.tsv", N, r);
  FILE* tsv = fopen(fn, "w");
  if (tsv) fprintf(tsv, "arm\tdt\tsteps\terr_self\terr_fullrank\twall_ms\n");
  struct Row { const char* key; double s_self, s_full, e0, e5, model, ms; };
  std::vector<Row> rows;
  for (const Arm& a : arms) {
    std::vector<double> u_ref;
    int n_self = run(&a, r, dt_base / ref_div, u_ref, wall);
    double model = rel(u_ref, u_full);
    printf("  arm %-20s (self reference: %d steps, %.1f s; vs full rank %.3e)\n",
           a.key, n_self, wall / 1000.0, model);
    printf("  %12s %6s | %10s %5s | %12s %5s | %9s\n", "dt", "steps",
           "err self", "ord", "err fullrank", "ord", "wall(ms)");
    std::vector<double> dts, es, ef;
    double wsum = 0.0;
    for (int k = 0; k < n_refine; k++) {
      std::vector<double> u;
      int ns = run(&a, r, dt_base / std::pow(2.0, k), u, wall);
      double dt = T_final / ns;
      double e_s = rel(u, u_ref), e_f = rel(u, u_full);
      if (k > 0)
        printf("  %12.4e %6d | %10.3e %5.2f | %12.3e %5.2f | %9.1f\n", dt, ns,
               e_s, std::log(es.back() / e_s) / std::log(dts.back() / dt),
               e_f, std::log(ef.back() / e_f) / std::log(dts.back() / dt), wall);
      else
        printf("  %12.4e %6d | %10.3e %5s | %12.3e %5s | %9.1f\n", dt, ns, e_s, "---",
               e_f, "---", wall);
      if (tsv) fprintf(tsv, "%s\t%.6e\t%d\t%.6e\t%.6e\t%.1f\n", a.key, dt, ns, e_s, e_f, wall);
      dts.push_back(dt); es.push_back(e_s); ef.push_back(e_f);
      wsum += wall / ns;
    }
    Row row = {a.key, ls_slope(dts, es, 4), ls_slope(dts, ef, 4), es[0], es[n_refine - 1],
               model, wsum / n_refine};
    rows.push_back(row);
    printf("  slope (4 coarsest): self %.2f, vs full rank %.2f\n\n", row.s_self, row.s_full);
    fflush(stdout);
  }
  if (tsv) fclose(tsv);
  printf("  Summary N=%d r=%d (slopes: least squares over the four coarsest steps)\n", N, r);
  printf("  %-20s %8s %8s %11s %11s %12s %8s\n", "arm", "ord self", "ord full",
         "err(dt0)", "err(dt0/32)", "model error", "ms/step");
  for (const Row& w : rows)
    printf("  %-20s %8.2f %8.2f %11.3e %11.3e %12.3e %8.1f\n", w.key, w.s_self, w.s_full,
           w.e0, w.e5, w.model, w.ms);
}

/*============================================================================
 * Convergence order test for orthogonal & Krylov PERK methods
 *
 * Tests: PERK1-ortho, PERK2-ortho, PERK1-Krylov, PERK2-Krylov
 * At full rank (r = ni) with orthogonal projection → no DEIM artifacts.
 * Expected: PERK1 = O(dt), PERK2 = O(dt²).
 *============================================================================*/
void benchmark_perk_ortho(int N, int Re, int r_in) {
  printf("================================================================\n");
  printf("  PERK Convergence Order (Orthogonal + Krylov): N=%d, Re=%d\n", N, Re);
  printf("================================================================\n\n");

  double U_lid = 1.0;
  double nu = U_lid / Re;
  double h = 1.0 / N;
  int ni = N - 1;

  /* Use full rank to isolate time integration order */
  int r_conv = std::min(r_in, ni);
  bool full_rank = (r_conv == ni);

  double T_final = 0.02;
  double dt_base = std::min(0.15 * h * h / nu, 0.2 * h);
  dt_base = std::min(dt_base, T_final / 3.0);

  int nc_u[3] = {N-1, N, N};
  int tot_u = nc_u[0] * nc_u[1] * nc_u[2];

  printf("  Grid: %d^3, nu=%.4e, r=%d%s, T=%.4f\n",
         N, nu, r_conv, full_rank ? " (FULL)" : "", T_final);
  printf("  Base dt=%.6e\n\n", dt_base);

  /* Compute references at dt/32 for each method */
  double dt_ref = dt_base / 32.0;
  int n_ref = std::max(1, (int)std::round(T_final / dt_ref));
  dt_ref = T_final / n_ref;

  printf("  Computing references (dt_ref=%.4e, %d steps)...\n", dt_ref, n_ref);

  /* Reference: PERK2-ortho at dt/32 */
  srand(dlra_init_seed());
  DLRAMomentum ref_ortho;
  ref_ortho.init(N, N, N, h, h, h, nu, dt_ref, r_conv, r_conv, r_conv, U_lid);
  for (int s = 0; s < n_ref; s++) ref_ortho.step_momentum_only_ortho(2);
  std::vector<double> ref_ortho_u(tot_u);
  ref_ortho.Y[0].to_full(ref_ortho_u.data());
  double norm_ref = 0;
  for (int i = 0; i < tot_u; i++) norm_ref += ref_ortho_u[i] * ref_ortho_u[i];
  norm_ref = std::sqrt(norm_ref);

  printf("  Done. ||ref||=%.4e\n\n", norm_ref);

  /* Header */
  printf("  %12s | %-14s | %-14s | %-14s | %-14s\n",
         "", "PERK1-ortho", "PERK2-ortho", "PERK1-Krylov", "PERK2-Krylov");
  printf("  %12s | %8s %5s | %8s %5s | %8s %5s | %8s %5s\n",
         "dt", "error", "ord", "error", "ord", "error", "ord", "error", "ord");
  printf("  %12s-+-%8s-%5s-+-%8s-%5s-+-%8s-%5s-+-%8s-%5s\n",
         "------------", "--------", "-----", "--------", "-----",
         "--------", "-----", "--------", "-----");

  double prev_err[4] = {0, 0, 0, 0};
  double prev_dt = 0;

  for (int refine = 0; refine < 5; refine++) {
    double dt_cur = dt_base / std::pow(2.0, refine);
    int n_steps = std::max(1, (int)std::round(T_final / dt_cur));
    dt_cur = T_final / n_steps;

    double errs[4] = {0, 0, 0, 0};
    bool div[4] = {false, false, false, false};

    /* Method 0: PERK1-ortho */
    {
      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.init(N, N, N, h, h, h, nu, dt_cur, r_conv, r_conv, r_conv, U_lid);
      for (int s = 0; s < n_steps; s++) {
        dlra.step_momentum_only_ortho(1);
        if (std::isnan(dlra.Y[0].frobenius_norm())) { div[0] = true; break; }
      }
      if (!div[0]) {
        std::vector<double> u(tot_u);
        dlra.Y[0].to_full(u.data());
        double e = 0;
        for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_ortho_u[i]; e += d*d; }
        errs[0] = std::sqrt(e) / (norm_ref + 1e-30);
      }
    }

    /* Method 1: PERK2-ortho */
    {
      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.init(N, N, N, h, h, h, nu, dt_cur, r_conv, r_conv, r_conv, U_lid);
      for (int s = 0; s < n_steps; s++) {
        dlra.step_momentum_only_ortho(2);
        if (std::isnan(dlra.Y[0].frobenius_norm())) { div[1] = true; break; }
      }
      if (!div[1]) {
        std::vector<double> u(tot_u);
        dlra.Y[0].to_full(u.data());
        double e = 0;
        for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_ortho_u[i]; e += d*d; }
        errs[1] = std::sqrt(e) / (norm_ref + 1e-30);
      }
    }

    /* Method 2: PERK1 (φ₁, extended Krylov depth=2) */
    {
      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.init(N, N, N, h, h, h, nu, dt_cur, r_conv, r_conv, r_conv, U_lid);
      for (int s = 0; s < n_steps; s++) {
        dlra.step_momentum_only_krylov(1, 2);
        if (std::isnan(dlra.Y[0].frobenius_norm())) { div[2] = true; break; }
      }
      if (!div[2]) {
        std::vector<double> u(tot_u);
        dlra.Y[0].to_full(u.data());
        double e = 0;
        for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_ortho_u[i]; e += d*d; }
        errs[2] = std::sqrt(e) / (norm_ref + 1e-30);
      }
    }

    /* Method 3: PERK2 strict (φ₁+φ₂, c₂=1, extended Krylov depth=2) */
    {
      srand(dlra_init_seed());
      DLRAMomentum dlra;
      dlra.init(N, N, N, h, h, h, nu, dt_cur, r_conv, r_conv, r_conv, U_lid);
      for (int s = 0; s < n_steps; s++) {
        dlra.step_momentum_only_krylov(2, 2);
        if (std::isnan(dlra.Y[0].frobenius_norm())) { div[3] = true; break; }
      }
      if (!div[3]) {
        std::vector<double> u(tot_u);
        dlra.Y[0].to_full(u.data());
        double e = 0;
        for (int i = 0; i < tot_u; i++) { double d = u[i] - ref_ortho_u[i]; e += d*d; }
        errs[3] = std::sqrt(e) / (norm_ref + 1e-30);
      }
    }

    /* Print row */
    if (prev_dt > 0) {
      double ratio = prev_dt / dt_cur;
      printf("  %12.4e |", dt_cur);
      for (int m = 0; m < 4; m++) {
        if (div[m])
          printf(" %8s %5s |", "DIV", "");
        else if (prev_err[m] > 0 && errs[m] > 0) {
          double ord = std::log(prev_err[m] / errs[m]) / std::log(ratio);
          printf(" %8.2e %5.2f |", errs[m], ord);
        } else
          printf(" %8.2e %5s |", errs[m], "---");
      }
      printf("\n");
    } else {
      printf("  %12.4e |", dt_cur);
      for (int m = 0; m < 4; m++) {
        if (div[m])
          printf(" %8s %5s |", "DIV", "");
        else
          printf(" %8.2e %5s |", errs[m], "---");
      }
      printf("\n");
    }

    for (int m = 0; m < 4; m++) if (!div[m]) prev_err[m] = errs[m];
    prev_dt = dt_cur;
  }

  printf("\n  Expected orders: PERK1 = O(dt^1), PERK2 = O(dt^2)\n");
  printf("  All methods use orthogonal projection (no DEIM caching artifacts).\n");
  printf("  Krylov methods use extended Krylov with depth=2.\n\n");
}

/*============================================================================
 * Paper: run all campaigns
 *============================================================================*/
void paper_all() {
  printf("================================================================\n");
  printf("  Running ALL paper data campaigns\n");
  printf("================================================================\n\n");

  system("mkdir -p data");
  paper_fom_convergence(100);
  paper_dlra_convergence(100, 8);
  paper_higher_re(64);
  paper_profiles(64, 8);  /* will skip if data exists from paper_higher_re */
}

/*============================================================================
 * Main: parse command line and dispatch benchmark
 *============================================================================*/
/* Self-describing run header.
 *
 * The 2026-07-13 audit traced a phantom 18.7x speedup to result files whose
 * integrator and thread environment could not be reconstructed afterwards.
 * Every run now states its own provenance, so no output file can become
 * un-attributable evidence.  DLRA_BUILD_COMMIT is baked in by the Makefile;
 * the thread count is *measured*, not assumed, because OMP_NUM_THREADS alone
 * does not gate OpenBLAS. */
#ifndef DLRA_BUILD_COMMIT
#define DLRA_BUILD_COMMIT "unknown"
#endif
#ifdef _OPENMP
#include <omp.h>

#endif
extern "C" { int openblas_get_num_threads(void) __attribute__((weak)); }

static void print_provenance(int argc, char* argv[]) {
  printf("--- run provenance ---------------------------------------\n");
  printf("  commit      : %s\n", DLRA_BUILD_COMMIT);
  printf("  built       : %s %s\n", __DATE__, __TIME__);
  printf("  compiler    : gcc " __VERSION__ "\n");
  char host[256] = "unknown";
  gethostname(host, sizeof(host) - 1);
  printf("  host        : %s\n", host);
  time_t now = time(nullptr);
  char ts[64];
  strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", localtime(&now));
  printf("  started     : %s\n", ts);
  printf("  argv        :");
  for (int i = 0; i < argc; i++) printf(" %s", argv[i]);
  printf("\n");
  const char* omp_env = getenv("OMP_NUM_THREADS");
  const char* blas_env = getenv("OPENBLAS_NUM_THREADS");
  printf("  OMP_NUM_THREADS=%s  OPENBLAS_NUM_THREADS=%s\n",
         omp_env ? omp_env : "(unset)", blas_env ? blas_env : "(unset)");
#ifdef _OPENMP
  printf("  OpenMP      : ENABLED, max_threads=%d  "
         "*** accuracy runs only — never quote wall times ***\n",
         omp_get_max_threads());
#else
  printf("  OpenMP      : disabled (serial build)\n");
#endif
  if (openblas_get_num_threads)
    printf("  OpenBLAS    : measured %d thread(s)\n", openblas_get_num_threads());
  else
    printf("  OpenBLAS    : openblas_get_num_threads unavailable "
           "(non-OpenBLAS or static build) — thread count NOT verified\n");
#ifdef DLRA_WITH_FFTW
  printf("  FFT         : FFTW r2r (spectral FOM available: DLRA_REF=fft:..., fomfft_*)\n");
#else
  printf("  FFT         : not built (make FFT=fftw)\n");
#endif
  for (const char* v : {"DLRA_PERK2_MIDPOINT", "DLRA_PERK2_FREEZE_PROJ",
                        "DLRA_USE_PHI_FUNS", "DLRA_KRYLOV_DEPTH",
                        "DLRA_GRIDS", "DLRA_MAX_N", "DLRA_MAX_STEPS",
                        "DLRA_FOM_CKPT_STEPS", "DLRA_FOM_CACHE_SUFFIX",
                        "DLRA_FOM_OPT", "DLRA_RANKS", "DLRA_DT_SCALE",
                        "DLRA_SEED", "DLRA_ADAPT_TSV", "DLRA_ADAPT_RMAX",
                        "DLRA_ADAPT_STEPS", "DLRA_ADAPT_TOL", "DLRA_ADAPT_PILOT",
                        "DLRA_POISSON_MODE", "DLRA_POISSON_SKETCH_L",
                        "DLRA_POISSON_SKETCH_MULT", "DLRA_POISSON_SKETCH_SEED",
                        "DLRA_POISSON_CAP_RULE", "DLRA_PHI_MODE", "DLRA_PHI_QUAD_Q",
                        "DLRA_FORCING_PROJ", "DLRA_PROJ_DIAG", "DLRA_DIV_DIAG", "DLRA_DEIM_FREEZE", "DLRA_DEIM_HYST",
                        "DLRA_INIT_SEED", "DLRA_SHADOW_EVERY",
                        "DLRA_POISSON_FUSED", "DLRA_DENSE_ORTHO", "DLRA_LID_EXACT", "DLRA_REF",
                        "DLRA_FFTW_PLAN", "DLRA_FUSED_GAP_TOL",
                        "DLRA_T_END", "DLRA_AKWP_FOM", "DLRA_AKWP_START", "DLRA_DIAG_PISO", "DLRA_OSC_ADAPT", "DLRA_AKWP_SNAP", "DLRA_AKWP_SNAP_TK", "DLRA_AKWP_SNAP_DENSE", "DLRA_AKWP_SNAP_FROM", "DLRA_ROUND_EXACT",
                        "DLRA_OSC_DLRA", "DLRA_OSC_FOM", "DLRA_OSC_LAG", "DLRA_OSC_CONST", "DLRA_SYNC_STAGES", "DLRA_OSC_LEVELS", "DLRA_OSC_REFDIV", "DLRA_OSC_START",
                        "DLRA_PERK_REF", "DLRA_PERK_REF_DIV", "DLRA_PERK_LEGACY_DIV", "DLRA_LIDORDER_ARMS",
                        "DLRA_DT_PARABOLIC", "DLRA_MMS_STEPS", "DLRA_MMS_TIME", "DLRA_MMS_REF", "DLRA_MMS_FOM", "DLRA_MMS_STOKES",
                        "DLRA_FUSED_OVERSAMPLING", "DLRA_CONV_SAMPLING", "DLRA_FAST_TRANSFORMS", "DLRA_POISSON_OVERSAMPLING", "DLRA_PHI_OVERSAMPLING", "DLRA_PHI_GAP_TOL", "DLRA_JOINT_ROUNDING", "DLRA_PISO_CORRECTIONS", "DLRA_POISSON_SOLVER", "DLRA_KRYLOV_BLOCKS", "DLRA_POISSON_DELTA", "DLRA_PHI_QUAD_TOL", "DLRA_DIV_NORM",
                        "DLRA_NORMAL_DIAG", "DLRA_CORR_DIAG", "DLRA_AKFINE_SRC", "DLRA_AKFINE_PROJ", "DLRA_AKFINE_WARMUP"})
    if (const char* s = getenv(v)) printf("  env         : %s=%s\n", v, s);
  {
    const char* e = getenv("DLRA_LID_EXACT");
    const bool exact = !e || std::atoi(e) != 0;
    printf("  lid datum   : %s\n", exact
           ? "exact source (default; DLRA_LID_EXACT=0 projects it)"
           : "projected with the convection (DLRA_LID_EXACT=0)");
    const char* sp = getenv("DLRA_SOURCE_PROJ");
    const bool src_proj = sp && !std::strcmp(sp, "orthogonal");
    printf("  source      : %s\n", src_proj
           ? "orthogonal projection at the stage values (DLRA_SOURCE_PROJ=orthogonal, ablation)"
           : "exact, unprojected (default; DLRA_SOURCE_PROJ=orthogonal projects it)");
  }
  {
    const char* e = getenv("DLRA_SYNC_STAGES");
    const bool sync = !e || std::atoi(e) != 0;
    printf("  stages      : %s\n", sync
           ? "synchronous (default; DLRA_SYNC_STAGES=0 sweeps the components)"
           : "component sweep u, v, w (DLRA_SYNC_STAGES=0)");
  }
  {
    const char* e = getenv("DLRA_CONV_SAMPLING");
    const bool slices = e && std::strcmp(e, "fibers") != 0;
    printf("  convection  : %s\n", slices
           ? "whole DEIM slices (DLRA_CONV_SAMPLING=slices)"
           : "points and fibres (default; DLRA_CONV_SAMPLING=slices samples slices)");
    const char* f = getenv("DLRA_FORCING_PROJ");
    printf("  p forcing   : %s\n", (!f || !std::strcmp(f, "exact"))
           ? "exact unprojected source (default)" : f);
    printf("  1D bases    : %s\n", dlra_fast_transforms()
           ? "fast sine/cosine transforms (default with FFTW)"
           : "dense eigenvector matrices");
  }
  printf("----------------------------------------------------------\n\n");
  fflush(stdout);
}

#ifdef DLRA_WITH_FFTW
/*============================================================================
 * Spectral FOM checks (Tier 1, 2026-09-24).
 *
 * fomfft_check N Re steps: FOMSolverFFT (LAWSON, non-incremental) against
 *   FOMSolverOptimized on the rank-sweep grid and step -- the same scheme, so
 *   the velocity fields must agree to round-off -- plus both per-step costs
 *   (median over the steps after two warm-up steps, single thread).
 * fomfft_time N steps [scheme] [inc]: per-step cost of FOMSolverFFT alone,
 *   for grids where the dgemm FOM is too slow to run next to it.
 *============================================================================*/
static FOMSolverFFT::Scheme parse_fft_scheme(const std::string& s) {
  if (s == "etd2") return FOMSolverFFT::ETD2;
  if (s == "midpoint") return FOMSolverFFT::EXP_MIDPOINT;
  return FOMSolverFFT::LAWSON;
}

static double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t m = v.size() / 2;
  return (v.size() % 2) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

void benchmark_fomfft_check(int N, int Re, int n_steps) {
  printf("================================================================\n");
  printf("  Spectral FOM vs dgemm FOM: N=%d, Re=%d, %d steps\n", N, Re, n_steps);
  printf("================================================================\n");
  double L = 1.0, h = L / N, U_lid = 1.0, nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  FOMSolverOptimized A;
  FOMSolverFFT B;
  A.init(N, N, N, h, h, h, nu, dt, U_lid);
  B.init(N, N, N, h, h, h, nu, dt, U_lid, FOMSolverFFT::LAWSON, false);
  printf("  dt=%.4e, FFTW planning %.2f s (excluded from step times)\n\n",
         dt, B.plan_seconds);
  std::vector<double> ta, tb;
  for (int s = 0; s < n_steps; s++) {
    auto t0 = std::chrono::steady_clock::now();
    A.step();
    auto t1 = std::chrono::steady_clock::now();
    B.step();
    auto t2 = std::chrono::steady_clock::now();
    if (s >= 2) {
      ta.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      tb.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
  }
  auto rel = [](const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); i++) { d += (a[i]-b[i])*(a[i]-b[i]); n += a[i]*a[i]; }
    return n > 0 ? std::sqrt(d / n) : 0.0;
  };
  printf("  |FFT - dgemm|/|dgemm| after %d steps: u %.2e  v %.2e  w %.2e  p %.2e\n",
         n_steps, rel(A.u_int, B.u_int), rel(A.v_int, B.v_int),
         rel(A.w_int, B.w_int), rel(A.p_full, B.p_full));
  printf("  KE dgemm %.10e  FFT %.10e;  max|div| dgemm %.2e  FFT %.2e\n",
         A.kinetic_energy(), B.kinetic_energy(), A.max_divergence(),
         B.max_divergence());
  printf("  ms/step (median of %zu): dgemm FOM %.2f   FFT FOM %.2f   ratio %.2fx\n",
         ta.size(), median_of(ta), median_of(tb),
         median_of(ta) / std::max(median_of(tb), 1e-12));
}

void benchmark_fomfft_time(int N, int n_steps, const std::string& scheme, bool inc) {
  printf("================================================================\n");
  printf("  Spectral FOM timing: N=%d, %d steps, scheme=%s, %s\n", N, n_steps,
         scheme.c_str(), inc ? "incremental" : "non-incremental");
  printf("================================================================\n");
  double U_lid = 1.0, Re = 100.0, nu = U_lid / Re, h = 1.0 / N;
  double dt = std::min(0.15 * h * h / nu, 0.2 * h);   /* as memprobe */
  FOMSolverFFT B;
  B.init(N, N, N, h, h, h, nu, dt, U_lid, parse_fft_scheme(scheme), inc);
  printf("  dt=%.4e, FFTW planning %.2f s\n", dt, B.plan_seconds);
  std::vector<double> tb;
  for (int s = 0; s < n_steps; s++) {
    auto t0 = std::chrono::steady_clock::now();
    B.step();
    auto t1 = std::chrono::steady_clock::now();
    if (s >= 2) tb.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  printf("  ms/step: median %.2f  min %.2f  max %.2f  (%zu timed steps)\n",
         median_of(tb), tb.empty() ? 0.0 : *std::min_element(tb.begin(), tb.end()),
         tb.empty() ? 0.0 : *std::max_element(tb.begin(), tb.end()), tb.size());
  printf("  KE=%.6e  max|div|=%.2e\n", B.kinetic_energy(), B.max_divergence());
}
#endif

/*============================================================================
 * FOM perturbation sensitivity (Tier 1 floor isolation, 2026-09-24).
 *
 * At Re=1000 the DLRA-vs-FOM error stops falling with rank; at N=32 it is the
 * same at r=16 and at r=30 (near full rank) with the exact pressure solve, so
 * it is not a low-rank effect.  Either the DLRA and the FOM are different
 * discretisations, or the flow amplifies any O(eps) difference.  This mode
 * tells the two apart without the DLRA: three FOMs with the same scheme are
 * advanced side by side on the rank-sweep grid and step --
 *   A  FOMSolverOptimized (dgemm exponentials / DCT),
 *   B  FOMSolver           (hand loops: same arithmetic, different rounding),
 *   C  A with the interior velocity perturbed by eps*U_lid*xi, xi~U(-1,1),
 *      once after the first step (the field is identically zero before it),
 * and the relative L2 differences |A-B|/|A| and |A-C|/|A| are printed over
 * time.  If they grow from 1e-15 / eps to O(1e-2), the floor is sensitivity.
 * B is O(N^4) scalar work: skip it with DLRA_FOMSENS_NO_SCALAR=1 at large N.
 *============================================================================*/
void benchmark_fom_sensitivity(int N, int Re, double eps) {
  printf("================================================================\n");
  printf("  FOM perturbation sensitivity: N=%d, Re=%d, eps=%.1e\n", N, Re, eps);
  printf("================================================================\n");
  double L = 1.0, h = L / N, U_lid = 1.0, nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  if (const char* ds = std::getenv("DLRA_DT_SCALE")) dt *= std::atof(ds);
  double T_final = 2.0;
  int n_steps = (int)(T_final / dt) + 1;
  bool scalar = !(std::getenv("DLRA_FOMSENS_NO_SCALAR") &&
                  std::atoi(std::getenv("DLRA_FOMSENS_NO_SCALAR")) != 0);
  printf("  Grid: %d^3, nu=%.4e, dt=%.4e, T=%.1f, steps=%d (same as 'ranks')\n\n",
         N, nu, dt, T_final, n_steps);

  FOMSolverOptimized A, C;
  FOMSolver B;
  A.init(N, N, N, h, h, h, nu, dt, U_lid);
  C.init(N, N, N, h, h, h, nu, dt, U_lid);
  if (scalar) B.init(N, N, N, h, h, h, nu, dt, U_lid);

  auto rel = [](const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0.0, n = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
      d += (a[i] - b[i]) * (a[i] - b[i]);
      n += a[i] * a[i];
    }
    return n > 0.0 ? std::sqrt(d / n) : 0.0;
  };
  printf("  %7s %6s %10s | %10s %10s %10s | %10s %10s %10s\n", "t", "step",
         "KE_A", "AB_u", "AB_v", "AB_w", "AC_u", "AC_v", "AC_w");
  int report_every = std::max(1, (int)std::lround(0.25 / dt));
  for (int step = 0; step < n_steps; step++) {
    A.step();
    C.step();
    if (scalar) B.step();
    if (step == 0) {
      std::mt19937_64 rng(12345);
      std::uniform_real_distribution<double> xi(-1.0, 1.0);
      for (auto* f : {&C.u_int, &C.v_int, &C.w_int})
        for (double& x : *f) x += eps * U_lid * xi(rng);
    }
    if ((step + 1) % report_every == 0 || step == n_steps - 1) {
      double ab[3] = {0, 0, 0};
      if (scalar) {
        ab[0] = rel(A.u_int, B.u_int);
        ab[1] = rel(A.v_int, B.v_int);
        ab[2] = rel(A.w_int, B.w_int);
      }
      printf("  %7.3f %6d %10.4e | %10.2e %10.2e %10.2e | %10.2e %10.2e %10.2e\n",
             A.time, step + 1, A.kinetic_energy(), ab[0], ab[1], ab[2],
             rel(A.u_int, C.u_int), rel(A.v_int, C.v_int),
             rel(A.w_int, C.w_int));
      fflush(stdout);
    }
  }
  printf("\n  max|div| A=%.2e C=%.2e%s\n", A.max_divergence(), C.max_divergence(),
         scalar ? "" : "  (scalar FOM B skipped)");
}

/* Interior-field files (akwp, velfield): int[4] header {N, Re, steps, r}, then
 * per component size_t n + n doubles. */
static bool read_field_bin(const char* fn, int& N, int& Re, std::vector<double>* f[3]) {
  FILE* fb = fopen(fn, "rb");
  if (!fb) return false;
  int hdr[4];
  bool ok = fread(hdr, sizeof(int), 4, fb) == 4;
  N = hdr[0]; Re = hdr[1];
  for (int c = 0; ok && c < 3; c++) {
    size_t n = 0;
    ok = fread(&n, sizeof n, 1, fb) == 1;
    if (ok) { f[c]->resize(n); ok = fread(f[c]->data(), sizeof(double), n, fb) == n; }
  }
  fclose(fb);
  return ok;
}

static void write_field_bin(const char* fn, int N, int Re, const std::vector<double>* f[3]) {
  FILE* fb = fopen(fn, "wb");
  if (!fb) { printf("  cannot write %s\n", fn); return; }
  int hdr[4] = {N, Re, 0, 0};
  fwrite(hdr, sizeof(int), 4, fb);
  for (int c = 0; c < 3; c++) {
    size_t n = f[c]->size();
    fwrite(&n, sizeof n, 1, fb);
    fwrite(f[c]->data(), sizeof(double), n, fb);
  }
  fclose(fb);
  printf("  Wrote %s\n", fn);
}

/*============================================================================
 * Work-precision against Albensoeder & Kuhlmann (Tier 1 item 2, 2026-09-24).
 *
 *   akwp fomfft N [Re]      spectral FOM (DLRA_AKWP_FOM=<scheme>:<inc|noninc>,
 *                           default etd2:inc, the DLRA's own scheme)
 *   akwp dlra   N r [Re]    DLRA at rank r
 *
 * Both run the rank-sweep grid and step to T = DLRA_T_END (default: the
 * steady time of paper_dlra), time the stepping alone (initialisation and
 * FFTW planning excluded), and write
 *   data/akwp_<solver>_Re<Re>_N<N>[_r<r>].csv  the 8-column profile CSV that
 *                                              analyze_track_a.py reads
 *   data/akwp_fom_Re<Re>_N<N>.bin              final interior u, v, w (FOM), and
 *   data/akwp_dlra_Re<Re>_N<N>_r<r>.bin        (DLRA): int[4] header, then per
 *                                              component size_t n + n doubles
 * The DLRA arm reads that .bin when it exists and reports its full-field and
 * centreline errors against the same-grid FOM.  DLRA_AKWP_START=<field .bin>
 * starts both arms from a given field (continuation protocol for the grids
 * beyond N=128: `velfield 128 192 1000`, then a short T).  One solver per process, so
 * the peak RSS printed at the end (getrusage) is that solver's.
 *============================================================================*/
void benchmark_akwp(const std::string& solver, int N, int r, int Re) {
  printf("================================================================\n");
  printf("  Work-precision run: %s N=%d%s Re=%d\n", solver.c_str(), N,
         solver == "dlra" ? (" r=" + std::to_string(r)).c_str() : "", Re);
  printf("================================================================\n");
  system("mkdir -p data");
  double L = 1.0, h = L / N, U_lid = 1.0, nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  double T_end = compute_steady_time(Re);
  if (const char* e = std::getenv("DLRA_T_END")) T_end = std::atof(e);
  int n_steps = (int)(T_end / dt) + 1;
  printf("  dt=%.4e, T=%.2f, %d steps\n", dt, T_end, n_steps);
  /* Continuation start, DLRA_AKWP_START=<interior-field .bin on this grid>
   * (e.g. a coarser steady field brought here by `velfield`): both arms start
   * from the same divergence-free field instead of rest, so a fine grid needs
   * a fraction of the steps.  The pressure starts at zero in both, as from
   * rest.  The start field is held in memory, so the peak RSS includes it. */
  std::vector<double> s0u, s0v, s0w;
  std::vector<double>* s0[3] = {&s0u, &s0v, &s0w};
  const char* start = std::getenv("DLRA_AKWP_START");
  if (start) {
    int Ns = 0, Res = 0;
    if (!read_field_bin(start, Ns, Res, s0) || Ns != N || Res != Re) {
      printf("  %s missing or not N=%d Re=%d -- aborting\n", start, N, Re);
      return;
    }
    printf("  continuation start from %s\n", start);
  }
  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);
  std::vector<double> zero(Ghia::n_pts, 0.0);
  if (!u_ref) u_ref = zero.data();
  if (!v_ref) v_ref = zero.data();
  char binname[256];
  snprintf(binname, sizeof binname, "data/akwp_fom_Re%d_N%d.bin", Re, N);

  auto report_end = [&](double wall, double ke_prev, double ke) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("  stepping wall time %.1f s (%.2f ms/step), final KE=%.8e, "
           "dKE/KE over the last 1%% of steps %.2e, peak RSS %.1f MB\n",
           wall, 1e3 * wall / n_steps, ke, std::fabs(ke - ke_prev) / std::max(ke, 1e-300),
           ru.ru_maxrss / 1024.0);
  };

  if (solver == "fomfft") {
#ifdef DLRA_WITH_FFTW
    std::string sch = "etd2:inc";
    if (const char* e = std::getenv("DLRA_AKWP_FOM")) sch = e;
    std::string scheme = sch.substr(0, sch.find(':'));
    bool inc = sch.find(":inc") != std::string::npos;
    FOMSolverFFT fom;
    fom.init(N, N, N, h, h, h, nu, dt, U_lid, parse_fft_scheme(scheme), inc);
    printf("  spectral FOM %s, %s pressure; FFTW planning %.2f s\n",
           FOMSolverFFT::scheme_name(fom.scheme), inc ? "incremental" : "non-incremental",
           fom.plan_seconds);
    if (start) {
      std::vector<double>* df[3] = {&fom.u_int, &fom.v_int, &fom.w_int};
      for (int c = 0; c < 3; c++) {
        if (s0[c]->size() != df[c]->size()) { printf("  start field size mismatch\n"); return; }
        *df[c] = *s0[c];
      }
      fom.sync_to_full();
      printf("  start: KE %.8e, max|div| %.2e\n", fom.kinetic_energy(), fom.max_divergence());
    }
    /* DLRA_AKWP_SNAP=<dt_snap> (2026-12-13, off by default): every dt_snap
     * units also write the field as data/akwp_fom_Re<Re>_N<N>_snap<k>.bin,
     * the record of the final field, snapshot k at t = (k+1) dt_snap, and
     * none before DLRA_AKWP_SNAP_FROM: the FOM at the times at which the DLRA
     * runs are sampled.  Untimed. */
    double fsnap_dt = 0.0, fsnap_from = 0.0;
    if (const char* e = std::getenv("DLRA_AKWP_SNAP")) fsnap_dt = std::atof(e);
    if (const char* e = std::getenv("DLRA_AKWP_SNAP_FROM")) fsnap_from = std::atof(e);
    int fsnap_k = 0;
    Timer timer;
    timer.tic();
    double ke_prev = 0.0, fwall = 0.0;
    int mark = std::max(1, n_steps / 100);
    for (int s = 0; s < n_steps; s++) {
      fom.step();
      if (s == n_steps - 1 - mark) ke_prev = fom.kinetic_energy();
      if (fsnap_dt > 0.0 && fom.time >= (fsnap_k + 1) * fsnap_dt - 0.5 * dt) {
        fwall += timer.toc();
        if (fom.time >= fsnap_from - 0.5 * dt) {
          char sn[256];
          snprintf(sn, sizeof sn, "data/akwp_fom_Re%d_N%d_snap%d.bin", Re, N, fsnap_k);
          if (FILE* fs = fopen(sn, "wb")) {
            int hdr[4] = {N, Re, s + 1, 0};
            fwrite(hdr, sizeof(int), 4, fs);
            for (const auto* f : {&fom.u_int, &fom.v_int, &fom.w_int}) {
              size_t n = f->size();
              fwrite(&n, sizeof n, 1, fs);
              fwrite(f->data(), sizeof(double), n, fs);
            }
            fclose(fs);
          }
          printf("    snapshot %d at t=%.3f\n", fsnap_k, fom.time);
        }
        fsnap_k++;
        timer.tic();
      }
      if ((s + 1) % std::max(1, n_steps / 10) == 0)
        printf("    step %d/%d  t=%.3f  KE=%.8e\n", s + 1, n_steps, fom.time, fom.kinetic_energy());
      fflush(stdout);
    }
    double wall = fwall + timer.toc();
    std::vector<double> up(Ghia::n_pts), wp(Ghia::n_pts);
    fom.extract_u_centerline(up.data(), Ghia::n_pts, Ghia::y_coords);
    fom.extract_w_centerline(wp.data(), Ghia::n_pts, Ghia::x_coords);
    char fname[256];
    snprintf(fname, sizeof fname, "data/akwp_fomfft_Re%d_N%d.csv", Re, N);
    write_combined_profile_csv(fname, N, Re, 0, u_ref, v_ref, up.data(), wp.data(),
                               nullptr, nullptr);
    FILE* fb = fopen(binname, "wb");
    if (fb) {
      int hdr[4] = {N, Re, n_steps, 0};
      fwrite(hdr, sizeof(int), 4, fb);
      for (const auto* f : {&fom.u_int, &fom.v_int, &fom.w_int}) {
        size_t n = f->size();
        fwrite(&n, sizeof n, 1, fb);
        fwrite(f->data(), sizeof(double), n, fb);
      }
      fclose(fb);
      printf("  Wrote %s\n", binname);
    }
    report_end(wall, ke_prev, fom.kinetic_energy());
#else
    printf("  fomfft needs a build with FFT=fftw -- aborting.\n");
#endif
    return;
  }

  /* DLRA arm */
  int r_use = std::min(r, N - 2);
  int L_poisson = (N >= 128) ? 50 : 30;
  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, L_poisson);
  dlra.pv_coupling.set_piso();
  if (start) {
    /* the rank-r HOSVD of the start field; its truncation error is printed,
     * and an O(1) value would mean a layout mismatch, not a rank limit */
    for (int c = 0; c < 3; c++) {
      const int* n = dlra.Y[c].n;
      if (s0[c]->size() != (size_t)n[0] * n[1] * n[2]) { printf("  start field size mismatch\n"); return; }
      dlra.Y[c] = TuckerTensor3D::hosvd(s0[c]->data(), n[0], n[1], n[2],
                                        std::min(r_use, n[0]), std::min(r_use, n[1]),
                                        std::min(r_use, n[2]));
      std::vector<double> back(s0[c]->size());
      dlra.Y[c].to_full(back.data());
      double d = 0, nn = 0;
      for (size_t i = 0; i < back.size(); i++) {
        d += (back[i] - (*s0[c])[i]) * (back[i] - (*s0[c])[i]);
        nn += (*s0[c])[i] * (*s0[c])[i];
      }
      printf("  start: comp %d rank-%d HOSVD error %.3e (relative)\n", c, r_use,
             std::sqrt(d / std::max(nn, 1e-300)));
    }
  }
  FOMSolver shell;   /* profile extraction and KE on the DLRA fields */
  shell.init(N, N, N, h, h, h, nu, dt, U_lid);
  auto load_shell = [&]() {
    for (int c = 0; c < 3; c++) {
      std::vector<double>& dst = (c == 0) ? shell.u_int : (c == 1) ? shell.v_int : shell.w_int;
      dlra.Y[c].to_full(dst.data());
    }
  };
  /* DLRA_AKWP_SNAP=<dt_snap>: every dt_snap units also write the field and
   * the profile CSV as ..._snap<k>.bin/.csv (untimed), to sample the states a
   * rank-starved DLRA moves through at "steady" state.  Snapshot k is the
   * state at t = (k+1) dt_snap.  Added 2026-12-13, all off by default:
   *   DLRA_AKWP_SNAP_TK=1       each snapshot also writes the Tucker state as
   *                             ..._snap<k>.tk, the record of akfine: int[4]
   *                             {N, Re, r, k}, double t, then u, v, w, p as
   *                             write_tucker records (fine_start.h);
   *   DLRA_AKWP_SNAP_DENSE=<T>  the dense .bin and the .csv only at multiples
   *                             of T (with SNAP_TK: fine sampling as .tk, the
   *                             dense field once per unit time);
   *   DLRA_AKWP_SNAP_FROM=<t0>  no snapshot before t0 (the index k still
   *                             counts from t = dt_snap). */
  double snap_dt = 0.0, snap_dense = 0.0, snap_from = 0.0;
  if (const char* e = std::getenv("DLRA_AKWP_SNAP")) snap_dt = std::atof(e);
  if (const char* e = std::getenv("DLRA_AKWP_SNAP_DENSE")) snap_dense = std::atof(e);
  if (const char* e = std::getenv("DLRA_AKWP_SNAP_FROM")) snap_from = std::atof(e);
  const bool snap_tk = std::getenv("DLRA_AKWP_SNAP_TK") && std::atoi(std::getenv("DLRA_AKWP_SNAP_TK")) != 0;
  int snap_k = 0;
  auto write_snap = [&]() {
    if (dlra.time < snap_from - 0.5 * dt) { snap_k++; return; }
    bool dense = true;
    if (snap_dense > 0.0) {
      const double q = dlra.time / snap_dense;
      dense = std::fabs(q - std::round(q)) * snap_dense < 0.75 * dt;
    }
    char b1[256], b2[256];
    if (dense) {
      load_shell();
      snprintf(b1, sizeof b1, "data/akwp_dlra_Re%d_N%d_r%d_snap%d.bin", Re, N, r_use, snap_k);
      snprintf(b2, sizeof b2, "data/akwp_dlra_Re%d_N%d_r%d_snap%d.csv", Re, N, r_use, snap_k);
      const std::vector<double>* f[3] = {&shell.u_int, &shell.v_int, &shell.w_int};
      write_field_bin(b1, N, Re, f);
      std::vector<double> sp(Ghia::n_pts), sw(Ghia::n_pts);
      shell.extract_u_centerline(sp.data(), Ghia::n_pts, Ghia::y_coords);
      shell.extract_w_centerline(sw.data(), Ghia::n_pts, Ghia::x_coords);
      write_combined_profile_csv(b2, N, Re, r_use, u_ref, v_ref, nullptr, nullptr, sp.data(), sw.data());
    }
    if (snap_tk) {
      snprintf(b1, sizeof b1, "data/akwp_dlra_Re%d_N%d_r%d_snap%d.tk", Re, N, r_use, snap_k);
      if (FILE* ft = fopen(b1, "wb")) {
        auto put = [&](const TuckerTensor3D& T) {   /* = write_tucker of fine_start.h */
          fwrite(T.n, sizeof(int), 3, ft);
          fwrite(T.r, sizeof(int), 3, ft);
          fwrite(T.core.data(), sizeof(double), T.core.size(), ft);
          for (int k = 0; k < 3; k++) fwrite(T.U[k].data.data(), sizeof(double), T.U[k].data.size(), ft);
        };
        const int hdr[4] = {N, Re, r_use, snap_k};
        fwrite(hdr, sizeof(int), 4, ft);
        fwrite(&dlra.time, sizeof(double), 1, ft);
        for (int c = 0; c < 3; c++) put(dlra.Y[c]);
        put(dlra.pv_coupling.p_tk);
        fclose(ft);
      }
    }
    printf("    snapshot %d at t=%.3f%s\n", snap_k, dlra.time, dense ? "" : " (Tucker only)");
    snap_k++;
  };
  /* Review diagnostics (2026-10-04, untimed, off by default):
   * DLRA_PROJ_DIAG=1  both inverse families and index switches per stage
   *                   (PERKIntegrator::diag_record), the relative increment
   *                   ||Y^{n+1}-Y^n||/||Y^{n+1}|| per component (N <= 128);
   * DLRA_DIV_DIAG=1   volume-weighted L2 and max of the MAC divergence of the
   *                   predictor and after each correction (each rounded).
   * 2026-12-02, appended after these columns (NaN when not computed):
   * DLRA_PROJ_DIAG=1  also kappa_Y of eq. (kappa) per stage and component
   *                   (kappa1_c, kappa2_c);
   * DLRA_NORMAL_DIAG=k every k-th step, per stage and component, ||G||,
   *                   ||G - P G|| and ||G - P_step G|| of the convection
   *                   (gnorm, nperp, nproj; PERKIntegrator::normal_record);
   * DLRA_CORR_DIAG=1  the terms of Lemma 2: delta, the ||D_h|| bound, and per
   *                   correction e_j, ||D_h E_j||, ||D_h X_j|| (unrounded) and
   *                   ||D_h Y^(j-1)|| (PressureCorrectionSIMPLE::corr_record).
   * One line per step in data/akwp_diag_Re<Re>_N<N>_r<r>.csv. */
  const bool want_pdiag = std::getenv("DLRA_PROJ_DIAG") != nullptr;
  const bool want_ddiag = std::getenv("DLRA_DIV_DIAG") != nullptr;
  const bool want_ndiag = dlra.perk[0].normal_diag_every > 0;
  const bool want_cdiag = dlra.pv_coupling.corr_diag;
  FILE* fdiag = nullptr;
  double dmax[3] = {NAN, NAN, NAN}, dl2[3] = {NAN, NAN, NAN};
  std::vector<double> divbuf;
  if (want_pdiag || want_ddiag || want_ndiag || want_cdiag) {
    char dn[256];
    snprintf(dn, sizeof dn, "data/akwp_diag_Re%d_N%d_r%d.csv", Re, N, r_use);
    fdiag = fopen(dn, "w");
    fprintf(fdiag, "step,t");
    for (int c = 0; c < 3; c++)
      fprintf(fdiag, ",normU1_%d,normU2_%d,normV1_%d,normV2_%d,comb1_%d,comb2_%d,"
                     "swU1_%d,swU2_%d,swV1_%d,swV2_%d,crossU_%d,crossV_%d,inc_%d",
              c, c, c, c, c, c, c, c, c, c, c, c, c);
    fprintf(fdiag, ",divl2_pred,divmax_pred,divl2_c1,divmax_c1,divl2_c2,divmax_c2");
    for (int c = 0; c < 3; c++)
      fprintf(fdiag, ",kappa1_%d,kappa2_%d,gnorm1_%d,nperp1_%d,nproj1_%d,"
                     "gnorm2_%d,nperp2_%d,nproj2_%d", c, c, c, c, c, c, c, c);
    fprintf(fdiag, ",delta,Dnorm,e1,e2,dE1,dE2,dX1,dX2,din1,din2\n");
    printf("  diagnostics -> %s (proj %d, div %d, normal %d, corr %d)\n", dn,
           (int)want_pdiag, (int)want_ddiag, (int)want_ndiag, (int)want_cdiag);
  }
  if (want_ddiag) {
    divbuf.resize((size_t)N * N * N);
    dlra.pv_coupling.div_hook = [&](int j, const TuckerTensor3D& u,
                                    const TuckerTensor3D& v, const TuckerTensor3D& w) {
      if (j > 2) return;
      u.to_full(shell.u_int.data());
      v.to_full(shell.v_int.data());
      w.to_full(shell.w_int.data());
      shell.sync_to_full();
      shell.compute_divergence(divbuf.data());
      double mx = 0.0, ss = 0.0;
      for (double d : divbuf) { mx = std::max(mx, std::fabs(d)); ss += d * d; }
      dmax[j] = mx;
      dl2[j] = std::sqrt(ss * h * h * h);
    };
  }
  std::vector<double> prevf[3];
  const bool want_inc = want_pdiag && N <= 128;
  if (want_inc)
    for (int c = 0; c < 3; c++) {
      prevf[c].resize(dlra.Y[c].n[0] * (size_t)dlra.Y[c].n[1] * dlra.Y[c].n[2]);
      dlra.Y[c].to_full(prevf[c].data());
    }
  Timer timer;
  timer.tic();
  double ke_prev = 0.0, wall_acc = 0.0;   /* the KE sample is not timed */
  int mark = std::max(1, n_steps / 100);
  bool diverged = false;
  for (int s = 0; s < n_steps; s++) {
    dlra.step_piso_tucker();
    if (fdiag) {
      wall_acc += timer.toc();
      fprintf(fdiag, "%d,%.6f", s + 1, dlra.time);
      for (int c = 0; c < 3; c++) {
        const auto& D = dlra.perk[c].diag_step;
        double inc = NAN;
        if (want_inc) {
          std::vector<double> cur(prevf[c].size());
          dlra.Y[c].to_full(cur.data());
          double dd = 0, nn = 0;
          for (size_t i = 0; i < cur.size(); i++) {
            dd += (cur[i] - prevf[c][i]) * (cur[i] - prevf[c][i]);
            nn += cur[i] * cur[i];
          }
          inc = std::sqrt(dd / std::max(nn, 1e-300));
          prevf[c].swap(cur);
        }
        if (want_pdiag)
          fprintf(fdiag, ",%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%d,%d,%d,%d,%d,%d,%.4e",
                  D.normU_max[0], D.normU_max[1], D.normV_max[0], D.normV_max[1],
                  D.comb_max[0], D.comb_max[1], D.swU[0], D.swU[1], D.swV[0], D.swV[1],
                  D.crossU, D.crossV, inc);
        else
          fprintf(fdiag, ",,,,,,,,,,,,,");
      }
      fprintf(fdiag, ",%.4e,%.4e,%.4e,%.4e,%.4e,%.4e",
              dl2[0], dmax[0], dl2[1], dmax[1], dl2[2], dmax[2]);
      for (int c = 0; c < 3; c++) {
        const auto& D = dlra.perk[c].diag_step;
        fprintf(fdiag, ",%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e",
                D.kappa[0], D.kappa[1], D.gnorm[0], D.nperp[0], D.nproj[0],
                D.gnorm[1], D.nperp[1], D.nproj[1]);
      }
      {
        const auto& P = dlra.pv_coupling;
        fprintf(fdiag, ",%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n",
                P.corr_delta, P.corr_dnorm, P.corr_e[0], P.corr_e[1], P.corr_de[0],
                P.corr_de[1], P.corr_dunr[0], P.corr_dunr[1], P.corr_din[0], P.corr_din[1]);
      }
      timer.tic();
    }
    if (snap_dt > 0.0 && dlra.time >= (snap_k + 1) * snap_dt - 0.5 * dt) {
      wall_acc += timer.toc();
      write_snap();
      timer.tic();
    }
    double nrm = dlra.Y[0].frobenius_norm();
    if (!std::isfinite(nrm) || nrm > 1e6) {
      printf("  DIVERGED at step %d\n", s);
      diverged = true;
      break;
    }
    if (s == n_steps - 1 - mark) {
      wall_acc += timer.toc();
      load_shell();
      ke_prev = shell.kinetic_energy();
      timer.tic();
    }
    if ((s + 1) % std::max(1, n_steps / 10) == 0) {
      printf("    step %d/%d  t=%.3f  div=%.2e\n", s + 1, n_steps, dlra.time,
             dlra.pv_coupling.last_div_norm);
      fflush(stdout);
    }
  }
  double wall = wall_acc + timer.toc();
  if (fdiag) fclose(fdiag);
  dlra.pv_coupling.div_hook = nullptr;
  if (diverged) return;
  load_shell();
  std::vector<double> up(Ghia::n_pts), wp(Ghia::n_pts);
  shell.extract_u_centerline(up.data(), Ghia::n_pts, Ghia::y_coords);
  shell.extract_w_centerline(wp.data(), Ghia::n_pts, Ghia::x_coords);
  std::vector<double> uf, wf;
  FILE* fb = fopen(binname, "rb");
  if (fb) {
    int hdr[4];
    bool ok = fread(hdr, sizeof(int), 4, fb) == 4 && hdr[0] == N && hdr[1] == Re;
    FOMSolver ref;
    ref.init(N, N, N, h, h, h, nu, dt, U_lid);
    for (auto* f : {&ref.u_int, &ref.v_int, &ref.w_int}) {
      size_t n = 0;
      ok = ok && fread(&n, sizeof n, 1, fb) == 1 && n == f->size() &&
           fread(f->data(), sizeof(double), n, fb) == n;
    }
    fclose(fb);
    if (ok) {
      auto rel = [](const std::vector<double>& a, const std::vector<double>& b) {
        double d = 0, nn = 0;
        for (size_t i = 0; i < a.size(); i++) { d += (a[i]-b[i])*(a[i]-b[i]); nn += b[i]*b[i]; }
        return std::sqrt(d / std::max(nn, 1e-300));
      };
      printf("  vs same-grid FOM (%s): field u %.3e v %.3e w %.3e\n", binname,
             rel(shell.u_int, ref.u_int), rel(shell.v_int, ref.v_int), rel(shell.w_int, ref.w_int));
      uf.resize(Ghia::n_pts);
      wf.resize(Ghia::n_pts);
      ref.extract_u_centerline(uf.data(), Ghia::n_pts, Ghia::y_coords);
      ref.extract_w_centerline(wf.data(), Ghia::n_pts, Ghia::x_coords);
      printf("  centreline vs same-grid FOM: u %.3e  w %.3e\n",
             l2_error(up.data(), uf.data(), Ghia::n_pts), l2_error(wp.data(), wf.data(), Ghia::n_pts));
    } else {
      printf("  %s unreadable or for another grid -- no same-grid comparison\n", binname);
    }
  } else {
    printf("  no %s -- run 'akwp fomfft %d %d' first for the same-grid comparison\n",
           binname, N, Re);
  }
  {
    /* the DLRA's final interior fields, same layout as the FOM's .bin, so the
     * same-grid comparison can also be done afterwards (analyze_akwp.py) when
     * the two arms ran as separate jobs */
    char dname[256];
    snprintf(dname, sizeof dname, "data/akwp_dlra_Re%d_N%d_r%d.bin", Re, N, r_use);
    FILE* fd = fopen(dname, "wb");
    if (fd) {
      int hdr[4] = {N, Re, n_steps, r_use};
      fwrite(hdr, sizeof(int), 4, fd);
      for (const auto* f : {&shell.u_int, &shell.v_int, &shell.w_int}) {
        size_t n = f->size();
        fwrite(&n, sizeof n, 1, fd);
        fwrite(f->data(), sizeof(double), n, fd);
      }
      fclose(fd);
      printf("  Wrote %s\n", dname);
    }
  }
  char fname[256];
  snprintf(fname, sizeof fname, "data/akwp_dlra_Re%d_N%d_r%d.csv", Re, N, r_use);
  write_combined_profile_csv(fname, N, Re, r_use, u_ref, v_ref,
                             uf.empty() ? nullptr : uf.data(), wf.empty() ? nullptr : wf.data(),
                             up.data(), wp.data());
  report_end(wall, ke_prev, shell.kinetic_energy());
}

#ifdef DLRA_WITH_FFTW
/*============================================================================
 * fielddiff FILE_A FILE_B  (interior-field .bin files, any two grids)
 *
 * The coarser field is interpolated spectrally to the finer grid
 * (mac_interpolate_component, zero padding of each component's sine series,
 * no projection) and the relative L2 difference ||A - B|| / ||B|| is printed
 * per component and for the whole velocity.  With B the finest steady FOM,
 * this measures any coarser solution, FOM or DLRA, in the whole field.
 *============================================================================*/
void benchmark_fielddiff(const char* fa, const char* fb) {
  std::vector<double> a0, a1, a2, b0, b1, b2;
  std::vector<double>* A[3] = {&a0, &a1, &a2};
  std::vector<double>* B[3] = {&b0, &b1, &b2};
  int Na = 0, Nb = 0, Ra = 0, Rb = 0;
  if (!read_field_bin(fa, Na, Ra, A) || !read_field_bin(fb, Nb, Rb, B)) {
    printf("  fielddiff: cannot read %s or %s\n", fa, fb);
    return;
  }
  const int Nf = std::max(Na, Nb);
  auto csize = [](int c, int n) { return (size_t)(n - (c == 0)) * (n - (c == 1)) * (n - (c == 2)); };
  double d2t = 0, n2t = 0;
  printf("  fielddiff %s (N=%d) vs %s (N=%d), on N=%d:", fa, Na, fb, Nb, Nf);
  for (int c = 0; c < 3; c++) {
    std::vector<double> ia(csize(c, Nf)), ib(csize(c, Nf));
    if (Na == Nf) ia = *A[c]; else mac_interpolate_component(c, Na, A[c]->data(), Nf, ia.data());
    if (Nb == Nf) ib = *B[c]; else mac_interpolate_component(c, Nb, B[c]->data(), Nf, ib.data());
    double d2 = 0, n2 = 0;
    for (size_t i = 0; i < ia.size(); i++) { d2 += (ia[i] - ib[i]) * (ia[i] - ib[i]); n2 += ib[i] * ib[i]; }
    d2t += d2; n2t += n2;
    printf("  %c %.4e", "uvw"[c], std::sqrt(d2 / std::max(n2, 1e-300)));
  }
  printf("  all %.4e\n", std::sqrt(d2t / std::max(n2t, 1e-300)));
}

/*============================================================================
 * Velocity field for the passive-scalar (heat) case (Tier 2, 2026-09-24).
 *
 *   velfield Ns Nd Re   reads data/akwp_fom_Re<Re>_N<Ns>.bin (a steady FOM
 *                       field from `akwp fomfft`), interpolates it
 *                       spectrally to Nd (mac_interpolate_component), projects
 *                       it onto the discretely divergence-free fields of the
 *                       Nd grid and writes data/velfield_Re<Re>_N<Nd>.bin
 *                       (same layout).
 * So every heat grid advects with one physical field, and grids beyond the
 * FOM's reach (N=192, 256) need no steady FOM run of their own.  Checks: the
 * Ns -> Ns and Ns -> 2Ns -> Ns round trips must reproduce the source, and the
 * divergence after the projection must be at round-off.
 *============================================================================*/
void benchmark_velfield(int Ns, int Nd, int Re) {
  printf("================================================================\n");
  printf("  Velocity field: N=%d -> N=%d, Re=%d\n", Ns, Nd, Re);
  printf("================================================================\n");
  system("mkdir -p data");
  char src[256];
  snprintf(src, sizeof src, "data/akwp_fom_Re%d_N%d.bin", Re, Ns);
  std::vector<double> su, sv, sw;
  std::vector<double>* sf[3] = {&su, &sv, &sw};
  int Nf = 0, Ref = 0;
  if (!read_field_bin(src, Nf, Ref, sf) || Nf != Ns || Ref != Re) {
    printf("  %s missing or not N=%d Re=%d -- run 'DLRA_T_END=... akwp fomfft %d %d' first\n",
           src, Ns, Re, Ns, Re);
    return;
  }
  auto rel = [](const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); i++) { d += (a[i]-b[i])*(a[i]-b[i]); n += b[i]*b[i]; }
    return std::sqrt(d / std::max(n, 1e-300));
  };
  auto csize = [](int c, int N) { return (size_t)(N - (c == 0)) * (N - (c == 1)) * (N - (c == 2)); };
  /* round trips on the source field */
  for (int c = 0; c < 3; c++) {
    std::vector<double> same(csize(c, Ns)), up(csize(c, 2 * Ns)), back(csize(c, Ns));
    mac_interpolate_component(c, Ns, sf[c]->data(), Ns, same.data());
    mac_interpolate_component(c, Ns, sf[c]->data(), 2 * Ns, up.data());
    mac_interpolate_component(c, 2 * Ns, up.data(), Ns, back.data());
    printf("  comp %d: |N->N - src| %.1e   |N->2N->N - src| %.1e\n", c,
           rel(same, *sf[c]), rel(back, *sf[c]));
  }
  double h = 1.0 / Nd, nu = 1.0 / Re, dt = cavity_dt(h, nu);
  FOMSolverFFT dst;
  dst.init(Nd, Nd, Nd, h, h, h, nu, dt, 1.0, FOMSolverFFT::LAWSON, false);
  std::vector<double>* df[3] = {&dst.u_int, &dst.v_int, &dst.w_int};
  for (int c = 0; c < 3; c++)
    mac_interpolate_component(c, Ns, sf[c]->data(), Nd, df[c]->data());
  dst.sync_to_full();
  double div0 = dst.max_divergence();
  std::vector<double> before[3] = {dst.u_int, dst.v_int, dst.w_int};
  dst.project_velocity();
  double div1 = dst.max_divergence();
  printf("  interpolated field: max|div| %.2e -> %.2e after the projection, which "
         "changed it by u %.1e v %.1e w %.1e (relative)\n", div0, div1,
         rel(dst.u_int, before[0]), rel(dst.v_int, before[1]), rel(dst.w_int, before[2]));
  printf("  KE %.8e\n", dst.kinetic_energy());
  char out[256];
  snprintf(out, sizeof out, "data/velfield_Re%d_N%d.bin", Re, Nd);
  const std::vector<double>* of[3] = {&dst.u_int, &dst.v_int, &dst.w_int};
  write_field_bin(out, Nd, Re, of);
}
#endif

#ifdef DLRA_WITH_FFTW
#include "fine_start.h"
/*============================================================================
 * Fine-grid continuation without fine-grid arrays (2026-12-03).
 *
 *   akfine Nc N r [Re]   DLRA at rank r on N^3 cells, started from a coarse
 *                        interior field on Nc^3 cells, DLRA_AKFINE_SRC=<.bin>
 *                        (default data/akwp_fom_Re<Re>_N<Nc>.bin)
 *
 * Start: the rank-r HOSVD of each coarse component (the only dense arrays,
 * on the coarse grid, freed before stepping); every factor prolonged by the
 * sine-series zero padding of mac_interpolate_component (prolong_component in
 * fine_start.h, checked against the dense interpolation by test_fine_start);
 * then DLRA_AKFINE_PROJ (default 3) passes of the solver's own correction,
 * whose accumulated pressure is discarded, so the pressure starts at zero as
 * in akwp.  No array of the size of the fine grid is formed at any point.
 * Time step cavity_dt (DLRA_DT_PARABOLIC=0: the convective bound alone);
 * T = DLRA_T_END (default 17); DLRA_AKFINE_WARMUP=k starts the timer after k steps.
 *
 * Every DLRA_AKWP_SNAP time units (default 1) and at the end, untimed:
 *   data/akfine_Re<Re>_N<N>_r<r>_snap<k>.tk   header int[4] {N, Re, r, k},
 *        double t, then u, v, w, p as write_tucker records (fine_start.h)
 *   data/akfine_Re<Re>_N<N>_r<r>_snap<k>.csv  centreline profiles at the 17
 *        stations, from the factors, the 8-column layout of akwp
 *   a line of data/akfine_Re<Re>_N<N>_r<r>.tsv:
 *        k t KE divL2 ms_per_step rss_MiB  ranks u v w p (3 each)
 * divL2 is the volume-weighted L2 norm of the MAC divergence of the stored
 * velocity, from the merged Tucker divergence; KE is FOMSolver's formula.
 *============================================================================*/
static double akfine_rss_mib() {
  FILE* f = std::fopen("/proc/self/statm", "r");
  long pages = 0, res = 0;
  if (f) { if (std::fscanf(f, "%ld %ld", &pages, &res) != 2) res = 0; std::fclose(f); }
  return res * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
}

/* extract_u_centerline / extract_w_centerline of FOMSolver, on the factors */
static void akfine_centrelines(const TuckerTensor3D Y[3], int N, double U_lid,
                               double* up, double* wp) {
  const double dz = 1.0 / N, dx = 1.0 / N;
  const int im = N / 2, jm = N / 2, km = N / 2;
  /* u on the x-face i = N/2 (interior index N/2 - 1), y-cell N/2, along z */
  const std::vector<double> u_line = tucker_fiber(Y[0], 2, im - 1, jm);
  /* w on the z-face k = N/2 (interior index N/2 - 1), y-cell N/2, along x */
  const std::vector<double> w_line = tucker_fiber(Y[2], 0, jm, km - 1);
  const int nz = N, nx = N;
  for (int p = 0; p < Ghia::n_pts; p++) {
    const double z = Ghia::y_coords[p];
    const double kf = z / dz - 0.5;
    if (kf <= 0.0) {
      up[p] = (z < 1e-10) ? 0.0 : u_line[0] * (z / (0.5 * dz));
    } else if (kf >= nz - 1.0) {
      if (z > 1.0 - 1e-10) up[p] = U_lid;
      else {
        const double alpha = (z - (nz - 0.5) * dz) / (0.5 * dz);
        up[p] = u_line[nz - 1] + alpha * (U_lid - u_line[nz - 1]);
      }
    } else {
      int k0 = (int)kf;
      double alpha = kf - k0;
      if (k0 >= nz - 1) { k0 = nz - 2; alpha = 1.0; }
      up[p] = (1.0 - alpha) * u_line[k0] + alpha * u_line[k0 + 1];
    }
  }
  for (int p = 0; p < Ghia::n_pts; p++) {
    const double x = Ghia::x_coords[p];
    const double idx = x / dx - 0.5;
    if (idx <= 0.0) {
      wp[p] = (x < 1e-10) ? 0.0 : w_line[0] * (x / (0.5 * dx));
    } else if (idx >= nx - 1.0) {
      wp[p] = (x > 1.0 - 1e-10) ? 0.0 : w_line[nx - 1] * ((1.0 - x) / (0.5 * dx));
    } else {
      int i0 = (int)idx;
      double alpha = idx - i0;
      if (i0 >= nx - 1) { i0 = nx - 2; alpha = 1.0; }
      wp[p] = (1.0 - alpha) * w_line[i0] + alpha * w_line[i0 + 1];
    }
  }
}

void benchmark_akfine(int Nc, int N, int r, int Re) {
  printf("================================================================\n");
  printf("  Fine-grid continuation: DLRA N=%d r=%d Re=%d from N=%d\n", N, r, Re, Nc);
  printf("================================================================\n");
  system("mkdir -p data");
  const double L = 1.0, h = L / N, U_lid = 1.0, nu = U_lid * L / Re;
  const double dt = cavity_dt(h, nu);
  double T_end = 17.0;
  if (const char* e = std::getenv("DLRA_T_END")) T_end = std::atof(e);
  const int n_steps = (int)(T_end / dt) + 1;
  double snap_dt = 1.0;
  if (const char* e = std::getenv("DLRA_AKWP_SNAP")) snap_dt = std::atof(e);
  int n_proj = 3;
  if (const char* e = std::getenv("DLRA_AKFINE_PROJ")) n_proj = std::atoi(e);
  int warm = 0;   /* steps before the timer starts (timing runs) */
  if (const char* e = std::getenv("DLRA_AKFINE_WARMUP")) warm = std::atoi(e);
  printf("  dt=%.4e (|h nu lambda_max| = %.2f), T=%.2f, %d steps, snapshots every %.2f\n",
         dt, dt * nu * 12.0 / (h * h), T_end, n_steps, snap_dt);

  /* coarse source */
  char src[512];
  if (const char* e = std::getenv("DLRA_AKFINE_SRC")) snprintf(src, sizeof src, "%s", e);
  else snprintf(src, sizeof src, "data/akwp_fom_Re%d_N%d.bin", Re, Nc);
  std::vector<double> s0u, s0v, s0w;
  std::vector<double>* s0[3] = {&s0u, &s0v, &s0w};
  int Ns = 0, Res = 0;
  if (!read_field_bin(src, Ns, Res, s0) || Ns != Nc || Res != Re) {
    printf("  %s missing or not N=%d Re=%d -- aborting\n", src, Nc, Re);
    return;
  }
  printf("  source %s\n", src);

  const int r_use = std::min(r, N - 2);
  const int L_poisson = (N >= 128) ? 50 : 30;
  srand(dlra_init_seed());
  DLRAMomentum dlra;
  dlra.init(N, N, N, h, h, h, nu, dt, r_use, r_use, r_use, U_lid);
  dlra.init_pressure(PressureCorrectionSIMPLE::PISO, r_use, r_use, r_use, L_poisson);
  dlra.pv_coupling.set_piso();

  Timer tstart;
  tstart.tic();
  for (int c = 0; c < 3; c++) {
    const int n0 = Nc - (c == 0), n1 = Nc - (c == 1), n2 = Nc - (c == 2);
    if (s0[c]->size() != (size_t)n0 * n1 * n2) { printf("  source size mismatch\n"); return; }
    TuckerTensor3D Tc = TuckerTensor3D::hosvd(s0[c]->data(), n0, n1, n2, std::min(r_use, n0),
                                              std::min(r_use, n1), std::min(r_use, n2));
    std::vector<double> back(s0[c]->size());
    Tc.to_full(back.data());
    double d = 0, nn = 0;
    for (size_t i = 0; i < back.size(); i++) {
      d += (back[i] - (*s0[c])[i]) * (back[i] - (*s0[c])[i]);
      nn += (*s0[c])[i] * (*s0[c])[i];
    }
    printf("  coarse comp %d: rank-%d HOSVD error %.3e (relative)\n", c, r_use,
           std::sqrt(d / std::max(nn, 1e-300)));
    dlra.Y[c] = prolong_component(c, Nc, N, Tc);
    std::vector<double>().swap(*s0[c]);
  }
  const double ke_coarse_ref = mac_kinetic_energy(dlra.Y, h);
  auto div_l2 = [&]() {
    TuckerTensor3D dv = compute_divergence_tucker(dlra.Y[0], dlra.Y[1], dlra.Y[2], h, h, h);
    return dv.frobenius_norm() * std::sqrt(h * h * h);
  };
  printf("  prolonged: KE %.8e, |div|_L2 %.3e, ranks u (%d,%d,%d)\n", ke_coarse_ref, div_l2(),
         dlra.Y[0].r[0], dlra.Y[0].r[1], dlra.Y[0].r[2]);
  {
    const TuckerTensor3D p_save = dlra.pv_coupling.p_tk;
    for (int j = 0; j < n_proj; j++) {
      TuckerTensor3D uc, vc, wc;
      dlra.pv_coupling.correct(dlra.Y[0], dlra.Y[1], dlra.Y[2], uc, vc, wc);
      dlra.Y[0] = std::move(uc);
      dlra.Y[1] = std::move(vc);
      dlra.Y[2] = std::move(wc);
      printf("  projection pass %d: |div|_L2 %.3e, KE %.8e\n", j + 1, div_l2(),
             mac_kinetic_energy(dlra.Y, h));
    }
    dlra.pv_coupling.p_tk = p_save;
  }
  printf("  start-up %.2f s, resident %.1f MiB\n", tstart.toc(), akfine_rss_mib());
  fflush(stdout);

  const std::vector<double> zero(Ghia::n_pts, 0.0);
  const double* u_ref = Ghia::get_u_ref(Re);
  const double* v_ref = Ghia::get_v_ref(Re);
  if (!u_ref) u_ref = zero.data();
  if (!v_ref) v_ref = zero.data();
  char tsv[256];
  snprintf(tsv, sizeof tsv, "data/akfine_Re%d_N%d_r%d.tsv", Re, N, r_use);
  FILE* ft = fopen(tsv, "w");
  fprintf(ft, "# akfine N=%d r=%d Re=%d from N=%d (%s), dt=%.6e\n", N, r_use, Re, Nc, src, dt);
  fprintf(ft, "# k t KE divL2 ms_per_step rss_MiB u_r0 u_r1 u_r2 v_r0 v_r1 v_r2 w_r0 w_r1 w_r2 p_r0 p_r1 p_r2\n");
  int snap_k = 0, steps_timed = 0, last_snap_step = -1, step_now = 0;
  double wall_acc = 0.0;
  auto write_snap = [&]() {
    last_snap_step = step_now;
    char b1[256], b2[256];
    snprintf(b1, sizeof b1, "data/akfine_Re%d_N%d_r%d_snap%d.tk", Re, N, r_use, snap_k);
    snprintf(b2, sizeof b2, "data/akfine_Re%d_N%d_r%d_snap%d.csv", Re, N, r_use, snap_k);
    FILE* fb = fopen(b1, "wb");
    if (fb) {
      const int hdr[4] = {N, Re, r_use, snap_k};
      fwrite(hdr, sizeof(int), 4, fb);
      fwrite(&dlra.time, sizeof(double), 1, fb);
      for (int c = 0; c < 3; c++) write_tucker(fb, dlra.Y[c]);
      write_tucker(fb, dlra.pv_coupling.p_tk);
      fclose(fb);
    }
    std::vector<double> sp(Ghia::n_pts), sw(Ghia::n_pts);
    akfine_centrelines(dlra.Y, N, U_lid, sp.data(), sw.data());
    write_combined_profile_csv(b2, N, Re, r_use, u_ref, v_ref, nullptr, nullptr, sp.data(), sw.data());
    const double ke = mac_kinetic_energy(dlra.Y, h), dv = div_l2();
    if (N <= 128 && snap_k == 0) {
      /* self-check on small grids: the factor-based profiles, KE and
       * divergence against FOMSolver's dense routines */
      FOMSolver shell;
      shell.init(N, N, N, h, h, h, nu, dt, U_lid);
      dlra.Y[0].to_full(shell.u_int.data());
      dlra.Y[1].to_full(shell.v_int.data());
      dlra.Y[2].to_full(shell.w_int.data());
      std::vector<double> du(Ghia::n_pts), dw(Ghia::n_pts), dvb((size_t)N * N * N);
      shell.extract_u_centerline(du.data(), Ghia::n_pts, Ghia::y_coords);
      shell.extract_w_centerline(dw.data(), Ghia::n_pts, Ghia::x_coords);
      double eu = 0, ew = 0;
      for (int p = 0; p < Ghia::n_pts; p++) {
        eu = std::max(eu, std::fabs(du[p] - sp[p]));
        ew = std::max(ew, std::fabs(dw[p] - sw[p]));
      }
      shell.sync_to_full();
      shell.compute_divergence(dvb.data());
      double ss = 0;
      for (double x : dvb) ss += x * x;
      printf("  self-check vs dense: profiles max|du| %.1e max|dw| %.1e, KE rel %.1e, "
             "|div|_L2 rel %.1e\n", eu, ew, std::fabs(shell.kinetic_energy() - ke) / ke,
             std::fabs(std::sqrt(ss * h * h * h) - dv) / std::max(dv, 1e-300));
    }
    const double ms = steps_timed ? 1e3 * wall_acc / steps_timed : 0.0;
    const TuckerTensor3D& P = dlra.pv_coupling.p_tk;
    fprintf(ft, "%d %.6f %.10e %.4e %.2f %.1f %d %d %d %d %d %d %d %d %d %d %d %d\n", snap_k,
            dlra.time, ke, dv, ms, akfine_rss_mib(), dlra.Y[0].r[0], dlra.Y[0].r[1], dlra.Y[0].r[2],
            dlra.Y[1].r[0], dlra.Y[1].r[1], dlra.Y[1].r[2], dlra.Y[2].r[0], dlra.Y[2].r[1],
            dlra.Y[2].r[2], P.r[0], P.r[1], P.r[2]);
    fflush(ft);
    printf("    snapshot %d at t=%.3f: KE %.8e, |div|_L2 %.3e, %.1f ms/step, %.1f MiB\n", snap_k,
           dlra.time, ke, dv, ms, akfine_rss_mib());
    fflush(stdout);
    snap_k++;
  };

  Timer timer;
  timer.tic();
  bool diverged = false;
  for (int s = 0; s < n_steps; s++) {
    if (s == warm && warm > 0) { wall_acc = 0.0; steps_timed = 0; timer.tic(); }
    dlra.step_piso_tucker();
    steps_timed++;
    step_now = s + 1;
    const double nrm = dlra.Y[0].frobenius_norm();
    if (!std::isfinite(nrm) || nrm > 1e6) {
      printf("  DIVERGED at step %d\n", s);
      diverged = true;
      break;
    }
    if (dlra.time >= (snap_k + 1) * snap_dt - 0.5 * dt) {
      wall_acc += timer.toc();
      write_snap();
      timer.tic();
    }
    if ((s + 1) % std::max(1, n_steps / 20) == 0) {
      printf("    step %d/%d  t=%.3f\n", s + 1, n_steps, dlra.time);
      fflush(stdout);
    }
  }
  wall_acc += timer.toc();
  if (!diverged && last_snap_step != step_now) write_snap();
  fclose(ft);
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  printf("  stepping wall time %.1f s (%.2f ms/step over %d steps), resident %.1f MiB, "
         "peak RSS %.1f MiB (includes the coarse start)\n", wall_acc,
         1e3 * wall_acc / std::max(1, steps_timed), steps_timed, akfine_rss_mib(),
         ru.ru_maxrss / 1024.0);
}
#endif

#ifdef DLRA_WITH_FFTW
/*============================================================================
 * Oscillating-lid cavity (Tier 2, 2026-09-24).
 *
 *   oscillating N Re Tp periods        U_lid(t) = sin(2 pi t / Tp)
 *
 * The spectral FOM (fft:etd2:inc, the DLRA's own scheme) and a DLRA per rank
 * of DLRA_RANKS (default 8,12,16,24) step in lockstep on the rank-sweep grid
 * and step; every Tp/40 the run appends to data/osc_Re<Re>_N<N>_Tp<Tp>.tsv
 *   t  U(t)  KE_fom  torque_fom  [per rank: KE torque e_u e_v e_w e_all |d| |u_fom|]
 * with KE the cell-centre kinetic energy, torque the lid shear
 * nu (U - u_top)/(h/2) integrated over the lid, and e the relative L2
 * differences from the FOM (|d|, |u_fom|: the absolute norms, so that errors
 * can be normalised by a period's peak rather than the instantaneous norm,
 * which is ~0 when the flow starts from rest).  At the end, per rank: max and
 * mean of e_all over
 * each period, which shows whether the error is bounded and periodic or
 * drifts.
 *
 *   osc_order N Re Tp                   the FOM's temporal order with the
 *                                       oscillating lid: dt, dt/2, dt/4
 *                                       against dt/16 at T = Tp.
 *============================================================================*/
static double lid_torque(const FOMSolver& f) {
  /* u at the top cell layer k = nz-1; ghost-cell wall shear, integrated */
  double s = 0.0;
  const int nk = f.nk[0];
  for (int i = 0; i < f.ni[0]; i++)
    for (int j = 0; j < f.nj[0]; j++)
      s += (f.U_lid - f.u_int[((size_t)i * f.nj[0] + j) * nk + nk - 1]) / (0.5 * f.dz);
  return f.nu * s * f.dx * f.dy;
}

/* Rank-adaptive arm of the oscillating lid, DLRA_OSC_ADAPT=<tol>[:<r_max>]:
 * the energy-adaptive stepper of cavity_rank_adaptive (since 2026-12-02 the
 * fixed-rank step with the energy rounding; DLRA_ADAPT_STEPPER=lawson the
 * earlier Lawson exponential midpoint) with the lid at the stage times,
 * against its matched FOM (spectral ETD2, resp. Lawson, incremental) in
 * lockstep.  Every
 * Tp/40 it appends  t U KE_fom torque_fom KE torque e_all |d| |u_fom|  and the
 * nine per-mode ranks to data/osc_adapt_Re<Re>_N<N>_Tp<Tp>_tol<tol>.tsv. */
static void benchmark_oscillating_adaptive(int N, int Re, double Tp, int periods,
                                           double tol, int r_max) {
  double h = 1.0 / N, nu = 1.0 / Re, dt = cavity_dt(h, nu);
  if (const char* e = std::getenv("DLRA_DT_SCALE")) dt *= std::atof(e);
  const double w = 2.0 * M_PI / Tp;
  auto lid = [w](double t) { return std::sin(w * t); };
  const int n_steps = (int)std::lround(periods * Tp / dt);
  const int sample = std::max(1, (int)std::lround(Tp / 40.0 / dt));
  const int r_init = 8, r_min = 2, p_rank = std::min(r_max, N - 2);
  const bool lawson = DLRAMomentum::adaptive_lawson();
  printf("  rank-adaptive arm: tol=%.1e r_max=%d; matched FOM: spectral %s, incremental\n",
         tol, r_max, lawson ? "Lawson" : "ETD2");
  FOMSolverFFT fom;
  fom.init(N, N, N, h, h, h, nu, dt, 0.0, lawson ? FOMSolverFFT::LAWSON : FOMSolverFFT::ETD2, true);
  fom.lid_of_t = lid;
  srand(dlra_init_seed());
  DLRAMomentum d;
  d.use_phi_functions = true;
  d.init(N, N, N, h, h, h, nu, dt, r_init, r_init, r_init, 0.0);
  d.init_pressure(PressureCorrectionSIMPLE::PISO, p_rank, p_rank, p_rank, (N >= 128) ? 50 : 30);
  d.pv_coupling.set_piso();
  for (int c = 0; c < 3; c++) d.perk[c].projector_kind = ProjectorKind::VDeim2r;
  d.set_lid_function(lid);
  FOMSolver shell;
  shell.init(N, N, N, h, h, h, nu, dt, 0.0);
  char fn[256];
  snprintf(fn, sizeof fn, "data/osc_adapt_Re%d_N%d_Tp%.3f_tol%.0e.tsv", Re, N, Tp, tol);
  FILE* out = fopen(fn, "w");
  fprintf(out, "# oscillating lid, rank-adaptive: N=%d Re=%d Tp=%g dt=%g tol=%g r_max=%d\n",
          N, Re, Tp, dt, tol, r_max);
  fprintf(out, "# t U KE_fom torque_fom KE torque e_all |d| |u_fom| u_r0 u_r1 u_r2 v_r0 v_r1 v_r2 w_r0 w_r1 w_r2\n");
  std::vector<double> tsamp, eall;
  double t_fom = 0.0, t_dl = 0.0;
  for (int s = 0; s < n_steps; s++) {
    Timer tm;
    tm.tic(); fom.step(); t_fom += tm.toc();
    tm.tic(); d.step_simple_tucker_adaptive(tol, r_min, r_max); t_dl += tm.toc();
    const double nrm = d.Y[0].frobenius_norm();
    if (!std::isfinite(nrm) || nrm > 1e6) { printf("  DIVERGED at step %d\n", s); break; }
    if ((s + 1) % sample != 0) continue;
    const double t = fom.time;
    fom.U_lid = lid(t);
    d.Y[0].to_full(shell.u_int.data());
    d.Y[1].to_full(shell.v_int.data());
    d.Y[2].to_full(shell.w_int.data());
    shell.U_lid = lid(t);
    double d2 = 0, n2 = 0;
    for (auto pr : {std::make_pair(&shell.u_int, &fom.u_int), std::make_pair(&shell.v_int, &fom.v_int),
                    std::make_pair(&shell.w_int, &fom.w_int)})
      for (size_t i = 0; i < pr.first->size(); i++) {
        const double a = (*pr.first)[i], b = (*pr.second)[i];
        d2 += (a - b) * (a - b);
        n2 += b * b;
      }
    const double ea = std::sqrt(d2 / std::max(n2, 1e-300));
    tsamp.push_back(t);
    eall.push_back(ea);
    fprintf(out, "%.6f %.6f %.8e %.8e %.8e %.8e %.4e %.6e %.6e", t, lid(t), fom.kinetic_energy(),
            lid_torque(fom), shell.kinetic_energy(), lid_torque(shell), ea, std::sqrt(d2),
            std::sqrt(n2));
    for (int c = 0; c < 3; c++)
      for (int k = 0; k < 3; k++) fprintf(out, " %d", d.Y[c].r[k]);
    fprintf(out, "\n");
    fflush(out);
  }
  fclose(out);
  printf("  Wrote %s\n  per-period error of the whole velocity against the FOM (max / mean):\n  adapt",
         fn);
  for (int k = 0; k < periods; k++) {
    double mx = 0, sm = 0;
    int cnt = 0;
    for (size_t i = 0; i < tsamp.size(); i++)
      if (tsamp[i] > k * Tp && tsamp[i] <= (k + 1) * Tp + 1e-12) {
        mx = std::max(mx, eall[i]);
        sm += eall[i];
        cnt++;
      }
    printf("  P%d %.2e/%.2e", k + 1, mx, cnt ? sm / cnt : 0.0);
  }
  printf("   %.1f ms/step\n  FOM %.1f ms/step\n", 1e3 * t_dl / n_steps, 1e3 * t_fom / n_steps);
}

void benchmark_oscillating(int N, int Re, double Tp, int periods) {
  printf("================================================================\n");
  printf("  Oscillating lid: N=%d, Re=%d, Tp=%.3f, %d periods\n", N, Re, Tp, periods);
  printf("================================================================\n");
  system("mkdir -p data");
  double h = 1.0 / N, nu = 1.0 / Re, dt = cavity_dt(h, nu);
  if (const char* e = std::getenv("DLRA_DT_SCALE")) dt *= std::atof(e);
  const double w = 2.0 * M_PI / Tp;
  auto lid = [w](double t) { return std::sin(w * t); };
  const int n_steps = (int)std::lround(periods * Tp / dt);
  const int sample = std::max(1, (int)std::lround(Tp / 40.0 / dt));
  printf("  dt=%.4e, %d steps, sample every %d steps; Stokes layer sqrt(2 nu/omega)=%.4f "
         "= %.1f cells\n", dt, n_steps, sample, std::sqrt(2 * nu / w), std::sqrt(2 * nu / w) / h);
  if (const char* ad = std::getenv("DLRA_OSC_ADAPT")) {
    const char* c = std::strchr(ad, ':');
    benchmark_oscillating_adaptive(N, Re, Tp, periods, std::atof(ad), c ? std::atoi(c + 1) : 48);
    return;
  }

  std::vector<int> ranks = {8, 12, 16, 24};
  if (const char* rl = std::getenv("DLRA_RANKS")) {
    ranks.clear();
    for (const char* p = rl; *p; ) {
      int v = std::atoi(p);
      if (v > 0) ranks.push_back(v);
      while (*p && *p != ',') p++;
      if (*p == ',') p++;
    }
  }
  FOMSolverFFT fom;
  fom.init(N, N, N, h, h, h, nu, dt, 0.0, FOMSolverFFT::ETD2, true);
  fom.lid_of_t = lid;
  std::vector<std::unique_ptr<DLRAMomentum>> dl;
  for (int r : ranks) {
    int ru = std::min(r, N - 2);
    srand(dlra_init_seed());
    dl.emplace_back(new DLRAMomentum());
    DLRAMomentum& d = *dl.back();
    d.init(N, N, N, h, h, h, nu, dt, ru, ru, ru, 0.0);
    d.init_pressure(PressureCorrectionSIMPLE::PISO, ru, ru, ru, (N >= 128) ? 50 : 30);
    d.pv_coupling.set_piso();
    d.set_lid_function(lid);
  }
  FOMSolver shell;
  shell.init(N, N, N, h, h, h, nu, dt, 0.0);
  char fn[256];
  snprintf(fn, sizeof fn, "data/osc_Re%d_N%d_Tp%.3f.tsv", Re, N, Tp);
  FILE* out = fopen(fn, "w");
  fprintf(out, "# oscillating lid N=%d Re=%d Tp=%g dt=%g ranks", N, Re, Tp, dt);
  for (int r : ranks) fprintf(out, " %d", r);
  fprintf(out, "\n# t U KE_fom torque_fom [KE torque e_u e_v e_w e_all |d| |u_fom|]*ranks\n");
  auto rel = [](const std::vector<double>& a, const std::vector<double>& b, double& d2, double& n2) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); i++) { d += (a[i]-b[i])*(a[i]-b[i]); n += b[i]*b[i]; }
    d2 += d; n2 += n;
    return std::sqrt(d / std::max(n, 1e-300));
  };
  std::vector<std::vector<double>> eall(ranks.size());
  std::vector<double> tsamp;
  double t_fom = 0.0;
  std::vector<double> t_dl(ranks.size(), 0.0);
  for (int s = 0; s < n_steps; s++) {
    Timer tm;
    tm.tic(); fom.step(); t_fom += tm.toc();
    for (size_t q = 0; q < dl.size(); q++) { tm.tic(); dl[q]->step_piso_tucker(); t_dl[q] += tm.toc(); }
    if ((s + 1) % sample != 0) continue;
    const double t = fom.time;
    fom.U_lid = lid(t);
    fprintf(out, "%.6f %.6f %.8e %.8e", t, lid(t), fom.kinetic_energy(), lid_torque(fom));
    tsamp.push_back(t);
    for (size_t q = 0; q < dl.size(); q++) {
      dl[q]->Y[0].to_full(shell.u_int.data());
      dl[q]->Y[1].to_full(shell.v_int.data());
      dl[q]->Y[2].to_full(shell.w_int.data());
      shell.U_lid = lid(t);
      double d2 = 0, n2 = 0;
      double eu = rel(shell.u_int, fom.u_int, d2, n2), ev = rel(shell.v_int, fom.v_int, d2, n2),
             ew = rel(shell.w_int, fom.w_int, d2, n2), ea = std::sqrt(d2 / std::max(n2, 1e-300));
      eall[q].push_back(ea);
      fprintf(out, " %.8e %.8e %.4e %.4e %.4e %.4e %.6e %.6e", shell.kinetic_energy(),
              lid_torque(shell), eu, ev, ew, ea, std::sqrt(d2), std::sqrt(n2));
    }
    fprintf(out, "\n");
    fflush(out);
  }
  fclose(out);
  printf("  Wrote %s\n  per-period error of the whole velocity against the FOM (max / mean):\n", fn);
  for (size_t q = 0; q < dl.size(); q++) {
    printf("  r=%-3d", ranks[q]);
    for (int k = 0; k < periods; k++) {
      double mx = 0, sm = 0;
      int cnt = 0;
      for (size_t i = 0; i < tsamp.size(); i++)
        if (tsamp[i] > k * Tp && tsamp[i] <= (k + 1) * Tp + 1e-12) {
          mx = std::max(mx, eall[q][i]);
          sm += eall[q][i];
          cnt++;
        }
      printf("  P%d %.2e/%.2e", k + 1, mx, cnt ? sm / cnt : 0.0);
    }
    printf("   %.1f ms/step\n", 1e3 * t_dl[q] / n_steps);
  }
  printf("  FOM %.1f ms/step\n", 1e3 * t_fom / n_steps);
}

void benchmark_osc_order(int N, int Re, double Tp) {
  double h = 1.0 / N, nu = 1.0 / Re, dt0 = cavity_dt(h, nu);
  const double w = 2.0 * M_PI / Tp;
  /* DLRA_OSC_FOM=<scheme>:<inc|noninc> (default etd2:inc); DLRA_OSC_LAG=1
   * evaluates the lid at t_n in both stages (a deliberately wrong stage time,
   * the negative control of this gate) */
  std::string sch = "etd2:inc";
  if (const char* e = std::getenv("DLRA_OSC_FOM")) sch = e;
  const bool inc = sch.find(":inc") != std::string::npos;
  const FOMSolverFFT::Scheme scheme = parse_fft_scheme(sch.substr(0, sch.find(':')));
  const bool lag = std::getenv("DLRA_OSC_LAG") && std::atoi(std::getenv("DLRA_OSC_LAG")) != 0;
  /* DLRA_OSC_CONST=1: a steady lid U = 1 through the same machinery (the
   * steady-lid full-rank check of the exact lid source) */
  const bool cst = std::getenv("DLRA_OSC_CONST") && std::atoi(std::getenv("DLRA_OSC_CONST")) != 0;
  /* DLRA_OSC_LEVELS (default 3) step sizes dt, dt/2, ...; reference at
   * dt/DLRA_OSC_REFDIV (default 16).  For the synchronous-stage study
   * (DLRA_SYNC_STAGES, review item M1, 2026-10-04). */
  int n_lev = 3;
  double refdiv = 16.0;
  if (const char* e = std::getenv("DLRA_OSC_LEVELS")) n_lev = std::max(2, std::atoi(e));
  if (const char* e = std::getenv("DLRA_OSC_REFDIV")) refdiv = std::atof(e);
  /* DLRA_OSC_START=<interior-field .bin on this grid> (e.g. a steady FOM
   * field written by akwp): FOM and DLRA (its rank-r HOSVD) start from that
   * developed field instead of rest, pressure zero, so that convection rather
   * than the lid datum dominates the right-hand side. */
  std::vector<double> s0u, s0v, s0w;
  std::vector<double>* s0[3] = {&s0u, &s0v, &s0w};
  const char* ostart = std::getenv("DLRA_OSC_START");
  if (ostart) {
    int Ns = 0, Res = 0;
    if (!read_field_bin(ostart, Ns, Res, s0) || Ns != N) {
      printf("  %s missing or not N=%d -- aborting\n", ostart, N);
      return;
    }
    printf("  start from %s (a Re=%d field)\n", ostart, Res);
  }
  auto run = [&](double dt, std::vector<double>* out) {
    FOMSolverFFT f;
    f.init(N, N, N, h, h, h, nu, dt, 0.0, scheme, inc);
    if (ostart) {
      f.u_int = s0u; f.v_int = s0v; f.w_int = s0w;
      f.sync_to_full();
    }
    if (lag)
      f.lid_of_t = [w, &f](double t) { return std::sin(w * (t - std::fmod(t - f.time, 1.0) * 0.0 - (t - f.time))); };
    else if (cst)
      f.lid_of_t = [](double) { return 1.0; };
    else
      f.lid_of_t = [w](double t) { return std::sin(w * t); };
    int n = (int)std::lround(Tp / dt);
    for (int s = 0; s < n; s++) f.step();
    out[0] = f.u_int; out[1] = f.v_int; out[2] = f.w_int;
  };
  /* dt chosen so that Tp/dt is an integer at every level */
  int n0 = (int)std::ceil(Tp / dt0);
  auto rel_err = [](const std::vector<double>* a, const std::vector<double>* b) {
    double d = 0, n = 0;
    for (int c = 0; c < 3; c++)
      for (size_t i = 0; i < a[c].size(); i++) { d += (a[c][i]-b[c][i])*(a[c][i]-b[c][i]); n += b[c][i]*b[c][i]; }
    return std::sqrt(d / n);
  };
  std::vector<double> ref[3];
  run(Tp / (refdiv * n0), ref);
  double prev = 0.0;
  printf("  FOM temporal order with the oscillating lid, N=%d Re=%d Tp=%g (ref dt/%g), %s%s%s%s\n",
         N, Re, Tp, refdiv, sch.c_str(), lag ? ", lid lagged to t_n" : "",
         cst ? ", steady lid" : "",
         !(std::getenv("DLRA_SYNC_STAGES") && std::atoi(std::getenv("DLRA_SYNC_STAGES")) == 0) ? ", synchronous stages" : ", component sweep");
  std::vector<std::vector<double>> fom_lev((size_t)n_lev * 3);
  for (int lev = 0; lev < n_lev; lev++) {
    std::vector<double>* f = &fom_lev[(size_t)lev * 3];
    double dt = Tp / (n0 * std::pow(2.0, lev));
    run(dt, f);
    double e = rel_err(f, ref);
    printf("    dt=%.4e  error %.3e  %s%.2f\n", dt, e, lev ? "order " : "", lev ? std::log2(prev / e) : 0.0);
    prev = e;
  }

  /* DLRA_OSC_DLRA=<r> (2026-10-01): the same study for the DLRA-PISO pipeline
   * at rank r (step_piso_tucker, the lid at the stage times), against itself
   * at dt/16, and against the FOM above at each step size (with r = N and
   * exact Poisson and rounding the full-rank consistency check of the exact
   * lid source with a time-dependent lid). */
  const char* rdl = std::getenv("DLRA_OSC_DLRA");
  if (!rdl || lag) return;
  const int r = std::atoi(rdl);
  auto run_dl = [&](double dt, std::vector<double>* out) {
    srand(dlra_init_seed());
    DLRAMomentum d;
    d.init(N, N, N, h, h, h, nu, dt, r, r, r, 0.0);
    d.init_pressure(PressureCorrectionSIMPLE::PISO, r, r, r, (N >= 128) ? 50 : 30);
    d.pv_coupling.set_piso();
    if (ostart)
      for (int c = 0; c < 3; c++) {
        const int* nn = d.Y[c].n;
        d.Y[c] = TuckerTensor3D::hosvd(s0[c]->data(), nn[0], nn[1], nn[2],
                                       std::min(r, nn[0]), std::min(r, nn[1]),
                                       std::min(r, nn[2]));
      }
    if (cst) d.set_lid_function([](double) { return 1.0; });
    else d.set_lid_function([w](double t) { return std::sin(w * t); });
    int n = (int)std::lround(Tp / dt);
    for (int s = 0; s < n; s++) d.step_piso_tucker();
    for (int c = 0; c < 3; c++) {
      out[c].assign((size_t)d.Y[c].n[0] * d.Y[c].n[1] * d.Y[c].n[2], 0.0);
      d.Y[c].to_full(out[c].data());
    }
  };
  std::vector<double> dref[3];
  run_dl(Tp / (refdiv * n0), dref);
  printf("  DLRA-PISO r=%d, same study (ref: the DLRA at dt/%g)\n", r, refdiv);
  prev = 0.0;
  for (int lev = 0; lev < n_lev; lev++) {
    std::vector<double> f[3];
    double dt = Tp / (n0 * std::pow(2.0, lev));
    run_dl(dt, f);
    double e = rel_err(f, dref), ef = rel_err(f, &fom_lev[(size_t)lev * 3]);
    printf("    dt=%.4e  error %.3e  %s%.2f   vs FOM at this dt %.3e\n", dt, e,
           lev ? "order " : "", lev ? std::log2(prev / e) : 0.0, ef);
    prev = e;
  }
  printf("    DLRA dt/%g vs FOM dt/%g: %.3e\n", refdiv, refdiv, rel_err(dref, ref));
}

/*============================================================================
 * momorder N Re r T (2026-10-04, review items M1/M4): temporal order of the
 * MOMENTUM ADVANCE ALONE (no pressure forcing, no projection) for the spectral
 * FOM (strict ETD2, full rank) and for the DLRA at rank r (the production
 * strict combined step), steady lid U = 1, both from DLRA_OSC_START (a
 * developed field, so that convection rather than the lid datum drives the
 * right-hand side; from rest when unset).  DLRA_SYNC_STAGES selects the
 * component sweep (0) or synchronous stages (1).  Errors against the same
 * scheme at dt/DLRA_OSC_REFDIV (default 256), DLRA_OSC_LEVELS (default 6)
 * step sizes, relative L2 over u, v, w.
 *============================================================================*/
void benchmark_mom_order(int N, int Re, int r, double T) {
  double h = 1.0 / N, nu = 1.0 / Re, dt0 = cavity_dt(h, nu);
  int n_lev = 6;
  double refdiv = 256.0;
  if (const char* e = std::getenv("DLRA_OSC_LEVELS")) n_lev = std::max(2, std::atoi(e));
  if (const char* e = std::getenv("DLRA_OSC_REFDIV")) refdiv = std::atof(e);
  const bool sync = !(std::getenv("DLRA_SYNC_STAGES") && std::atoi(std::getenv("DLRA_SYNC_STAGES")) == 0);
  std::vector<double> s0u, s0v, s0w;
  std::vector<double>* s0[3] = {&s0u, &s0v, &s0w};
  const char* ostart = std::getenv("DLRA_OSC_START");
  if (ostart) {
    int Ns = 0, Res = 0;
    if (!read_field_bin(ostart, Ns, Res, s0) || Ns != N) {
      printf("  %s missing or not N=%d -- aborting\n", ostart, N);
      return;
    }
  }
  int n0 = (int)std::ceil(T / dt0);
  printf("  Momentum-only order, N=%d Re=%d T=%g, %s, start %s, ref dt/%g, %d levels\n",
         N, Re, T, sync ? "synchronous stages" : "component sweep",
         ostart ? ostart : "rest", refdiv, n_lev);
  auto rel_err = [](const std::vector<double>* a, const std::vector<double>* b) {
    double d = 0, n = 0;
    for (int c = 0; c < 3; c++)
      for (size_t i = 0; i < a[c].size(); i++) { d += (a[c][i]-b[c][i])*(a[c][i]-b[c][i]); n += b[c][i]*b[c][i]; }
    return std::sqrt(d / n);
  };
  auto run = [&](double dt, std::vector<double>* out) {
    FOMSolverFFT f;
    f.init(N, N, N, h, h, h, nu, dt, 1.0, FOMSolverFFT::ETD2, false);
    f.momentum_only = true;
    if (ostart) { f.u_int = s0u; f.v_int = s0v; f.w_int = s0w; f.sync_to_full(); }
    int n = (int)std::lround(T / dt);
    for (int s = 0; s < n; s++) f.step();
    out[0] = f.u_int; out[1] = f.v_int; out[2] = f.w_int;
  };
  std::vector<double> ref[3];
  run(T / (refdiv * n0), ref);
  printf("  FOM (strict ETD2, full rank), momentum only\n");
  std::vector<std::vector<double>> fom_lev((size_t)n_lev * 3);
  double prev = 0.0;
  for (int lev = 0; lev < n_lev; lev++) {
    std::vector<double>* f = &fom_lev[(size_t)lev * 3];
    double dt = T / (n0 * std::pow(2.0, lev));
    run(dt, f);
    double e = rel_err(f, ref);
    printf("    dt=%.4e  error %.3e  %s%.2f\n", dt, e, lev ? "order " : "", lev ? std::log2(prev / e) : 0.0);
    prev = e;
  }
  if (r <= 0) return;
  auto run_dl = [&](double dt, std::vector<double>* out) {
    srand(dlra_init_seed());
    DLRAMomentum d;
    d.init(N, N, N, h, h, h, nu, dt, r, r, r, 1.0);
    if (ostart)
      for (int c = 0; c < 3; c++) {
        const int* nn = d.Y[c].n;
        d.Y[c] = TuckerTensor3D::hosvd(s0[c]->data(), nn[0], nn[1], nn[2],
                                       std::min(r, nn[0]), std::min(r, nn[1]),
                                       std::min(r, nn[2]));
      }
    int n = (int)std::lround(T / dt);
    for (int s = 0; s < n; s++) d.step_momentum_only_deim_combined(false, d.krylov_depth);
    for (int c = 0; c < 3; c++) {
      out[c].assign((size_t)d.Y[c].n[0] * d.Y[c].n[1] * d.Y[c].n[2], 0.0);
      d.Y[c].to_full(out[c].data());
    }
  };
  std::vector<double> dref[3];
  run_dl(T / (refdiv * n0), dref);
  printf("  DLRA r=%d (production strict combined step), momentum only; ref: itself at dt/%g\n", r, refdiv);
  prev = 0.0;
  for (int lev = 0; lev < n_lev; lev++) {
    std::vector<double> f[3];
    double dt = T / (n0 * std::pow(2.0, lev));
    run_dl(dt, f);
    double e = rel_err(f, dref), ef = rel_err(f, &fom_lev[(size_t)lev * 3]);
    printf("    dt=%.4e  error %.3e  %s%.2f   vs FOM at this dt %.3e\n", dt, e,
           lev ? "order " : "", lev ? std::log2(prev / e) : 0.0, ef);
    prev = e;
  }
}

/*============================================================================
 * Manufactured solution (external review of 2026-10-04, Test 1).
 *
 * A smooth, discretely divergence-free, three-component flow with known
 * pressure in the no-slip unit cube, made an exact solution by its forcing:
 *
 *   u = g(t) curl psi,   psi = ( c1 a(x) b(y) a(z),
 *                                c2 b(x) a(y) a(z),
 *                                c3 a(x) a(y) b(z) ),
 *   p = g(t) P0 cos(pi x) cos(pi y) cos(pi z),
 *   a(s) = sin^2(pi s),  b(s) = sin^2(pi s) sin(2 pi s),  g(t) = cos t,
 *   f = u_t + (u.grad)u - nu lap u + grad p      (analytic, at the MAC faces).
 *
 * a and b vanish together with their first derivative at s = 0 and 1, so
 * every term of every velocity component vanishes on all six walls (no
 * corner singularity, no lid); p has zero mean and zero normal derivative.
 * Each velocity component is a sum of two separable terms (Tucker rank 2).
 * The forcing of each component is a sum of 21 separable terms: u_t (g'),
 * the convection (g^2), the diffusion (-nu g) and grad p (g).  It enters the
 * DLRA as an exact Tucker source (DLRAMomentum::exact_forcing; orthonormal
 * factors spanning the 21 sampled factor vectors, the time weights in the
 * core) and the spectral FOM as a dense forcing (FOMSolverFFT::forcing_of_t),
 * both at the stage times t_n and t_n + h/2.
 *
 * Initial data: the velocity is the DISCRETE curl of psi sampled on the cell
 * edges (psi_1 on x-edges, ...), so it is discretely divergence-free to
 * round-off and of exact Tucker rank 2; it differs from the sampled u by
 * O(h^2).  The pressure is p(0) at the cell centres.  Errors are measured
 * against the exact u(T), p(T) sampled at the faces and cell centres.
 *
 *   mms N Re r T       the matched FOM (spectral, ETD2, incremental) and the
 *                      DLRA-PISO pipeline at the ranks of DLRA_RANKS (default
 *                      r), from t = 0 to T in n = DLRA_MMS_STEPS steps
 *                      (default: the cavity step rule, rounded to divide T).
 *                      Per solver: relative L2 errors of u, v, w and of the
 *                      whole velocity, max errors, pressure modulo its mean
 *                      (against p(T) and p(T - dt/2): the projection's
 *                      pressure is a half-step value), the divergence (max
 *                      and volume-weighted L2, times L/U),
 *                      and the max error in the wall-adjacent layer against
 *                      the interior.
 *   DLRA_MMS_TIME=1    temporal study at fixed N: n, 2n, 4n, 8n steps against
 *                      the same solver at DLRA_MMS_REF x n steps (default 64)
 *                      and against the exact solution.
 *   DLRA_MMS_FOM=0     skip the FOM.
 *   DLRA_MMS_STOKES=1  the Stokes problem with the same exact solution: no
 *                      convection in either solver, none in the forcing.
 *============================================================================*/
namespace mms {

/* elementary 1D functions and their derivatives of order d:
 *   fn 0: a(s) = (1 - cos 2 pi s)/2,   fn 1: b(s) = sin(2 pi s)/2 - sin(4 pi s)/4,
 *   fn 2: cos(pi s)                                                            */
inline double felem(int fn, int d, double s) {
  const double hp = 0.5 * M_PI * d;
  if (fn == 0) {
    const double k = 2.0 * M_PI;
    return (d == 0 ? 0.5 : 0.0) - 0.5 * std::pow(k, d) * std::cos(k * s + hp);
  }
  if (fn == 1) {
    const double k1 = 2.0 * M_PI, k2 = 4.0 * M_PI;
    return 0.5 * std::pow(k1, d) * std::sin(k1 * s + hp)
         - 0.25 * std::pow(k2, d) * std::sin(k2 * s + hp);
  }
  return std::pow(M_PI, d) * std::cos(M_PI * s + hp);
}

struct Fac { int fn, der; };
/* coef * prod_k prod_{m < nf} F(f[m][k])(x_k) */
struct STerm {
  double coef = 0.0;
  int nf = 1;
  Fac f[2][3];
};

inline STerm term1(double coef, Fac x, Fac y, Fac z) {
  STerm t;
  t.coef = coef;
  t.nf = 1;
  t.f[0][0] = x; t.f[0][1] = y; t.f[0][2] = z;
  return t;
}
inline STerm deriv(STerm t, int d) {  /* one-factor terms only */
  t.f[0][d].der += 1;
  return t;
}
inline STerm product(const STerm& a, const STerm& b) {  /* two one-factor terms */
  STerm t;
  t.coef = a.coef * b.coef;
  t.nf = 2;
  for (int k = 0; k < 3; k++) { t.f[0][k] = a.f[0][k]; t.f[1][k] = b.f[0][k]; }
  return t;
}
inline double factor(const STerm& t, int k, double s) {
  double v = 1.0;
  for (int m = 0; m < t.nf; m++) v *= felem(t.f[m][k].fn, t.f[m][k].der, s);
  return v;
}

struct Problem {
  int N;
  double h, nu;
  double c[3] = {0.1, -0.075, 0.0625};  /* psi amplitudes: max|u(0)| ~ 1 */
  double P0 = 0.25;                 /* pressure amplitude */
  bool stokes = false;              /* drop the convection (DLRA_MMS_STOKES) */

  /* the spatial part U_c of velocity component c (curl psi) */
  std::vector<STerm> U(int comp) const {
    if (comp == 0) return {term1(c[2], {0, 0}, {0, 1}, {1, 0}), term1(-c[1], {1, 0}, {0, 0}, {0, 1})};
    if (comp == 1) return {term1(c[0], {0, 0}, {1, 0}, {0, 1}), term1(-c[2], {0, 1}, {0, 0}, {1, 0})};
    return {term1(c[1], {1, 1}, {0, 0}, {0, 0}), term1(-c[0], {0, 0}, {1, 1}, {0, 0})};
  }
  static double g(double t) { return std::cos(t); }
  /* time weights of the four forcing groups: u_t, convection, diffusion, grad p */
  double gamma(int grp, double t) const {
    switch (grp) {
      case 0: return -std::sin(t);
      case 1: return std::cos(t) * std::cos(t);
      case 2: return -nu * std::cos(t);
      default: return std::cos(t);
    }
  }
  /* forcing terms of component c with their group */
  void forcing_terms(int comp, std::vector<STerm>& terms, std::vector<int>& grp) const {
    terms.clear(); grp.clear();
    for (const STerm& t : U(comp)) { terms.push_back(t); grp.push_back(0); }
    for (int d = 0; d < 3 && !stokes; d++)
      for (const STerm& ud : U(d))
        for (const STerm& uc : U(comp)) { terms.push_back(product(ud, deriv(uc, d))); grp.push_back(1); }
    for (int d = 0; d < 3; d++)
      for (const STerm& uc : U(comp)) { terms.push_back(deriv(deriv(uc, d), d)); grp.push_back(2); }
    STerm p = term1(P0, {2, 0}, {2, 0}, {2, 0});
    terms.push_back(deriv(p, comp)); grp.push_back(3);
  }
  /* coordinates of component c's interior points along direction k */
  std::vector<double> coords(int comp, int k) const {
    std::vector<double> x;
    if (comp == k) for (int i = 1; i < N; i++) x.push_back(i * h);
    else for (int i = 0; i < N; i++) x.push_back((i + 0.5) * h);
    return x;
  }
  std::vector<double> centres() const {
    std::vector<double> x;
    for (int i = 0; i < N; i++) x.push_back((i + 0.5) * h);
    return x;
  }
};

/* dense sum of separable terms on a grid (row-major, k fastest) */
inline void dense_sum(const std::vector<std::vector<double>> fac[3], const std::vector<double>& coef,
                      std::vector<double>& out) {
  const size_t n0 = fac[0][0].size(), n1 = fac[1][0].size(), n2 = fac[2][0].size();
  out.assign(n0 * n1 * n2, 0.0);
  for (size_t t = 0; t < coef.size(); t++)
    for (size_t i = 0; i < n0; i++) {
      const double a = coef[t] * fac[0][t][i];
      if (a == 0.0) continue;
      for (size_t j = 0; j < n1; j++) {
        const double ab = a * fac[1][t][j];
        double* o = &out[(i * n1 + j) * n2];
        const double* z = fac[2][t].data();
        for (size_t k = 0; k < n2; k++) o[k] += ab * z[k];
      }
    }
}

/* Tucker tensor of a sum of separable terms, orthonormal factors */
inline TuckerTensor3D tucker_sum(const std::vector<std::vector<double>> fac[3],
                                 const std::vector<double>& coef) {
  const int T = (int)coef.size();
  int n[3];
  for (int k = 0; k < 3; k++) n[k] = (int)fac[k][0].size();
  TuckerTensor3D B;
  B.init(n[0], n[1], n[2], T, T, T);
  for (int k = 0; k < 3; k++)
    for (int t = 0; t < T; t++)
      for (int i = 0; i < n[k]; i++) B.U[k](i, t) = fac[k][t][i];
  std::fill(B.core.begin(), B.core.end(), 0.0);
  for (int t = 0; t < T; t++) B.C(t, t, t) = coef[t];
  B.reorthogonalize();
  return B;
}

/* Exact Tucker source of one component: orthonormal bases Q_k of the
 * sampled factor vectors (numerical rank), R_k = Q_k^T F_k, and the term
 * weights; at time t the core is sum_t w_t(t) R0(:,t) x R1(:,t) x R2(:,t). */
struct TuckerSource {
  int n[3], r[3], T = 0;
  DenseMat Q[3];
  std::vector<std::vector<double>> R[3];  /* R[k][t]: r_k-vector */
  std::vector<double> coef;
  std::vector<int> grp;

  void build(const std::vector<std::vector<double>> fac[3], const std::vector<double>& coef_,
             const std::vector<int>& grp_) {
    coef = coef_; grp = grp_; T = (int)coef.size();
    for (int k = 0; k < 3; k++) {
      n[k] = (int)fac[k][0].size();
      DenseMat F(n[k], T);
      for (int t = 0; t < T; t++)
        for (int i = 0; i < n[k]; i++) F(i, t) = fac[k][t][i];
      DenseMat Uu, Vt;
      std::vector<double> s;
      F.svd(Uu, s, Vt);
      int rk = 0;
      for (double v : s) if (v > 1e-13 * s[0]) rk++;
      r[k] = rk;
      Q[k] = DenseMat(n[k], rk);
      for (int a = 0; a < rk; a++)
        for (int i = 0; i < n[k]; i++) Q[k](i, a) = Uu(i, a);
      R[k].assign(T, std::vector<double>(rk, 0.0));
      for (int t = 0; t < T; t++)
        for (int a = 0; a < rk; a++) {
          double v = 0.0;
          for (int i = 0; i < n[k]; i++) v += Q[k](i, a) * fac[k][t][i];
          R[k][t][a] = v;
        }
    }
  }
  void at(const Problem& P, double t, TuckerTensor3D& B) const {
    B.init(n[0], n[1], n[2], r[0], r[1], r[2]);
    for (int k = 0; k < 3; k++) B.U[k] = Q[k];
    std::fill(B.core.begin(), B.core.end(), 0.0);
    for (int q = 0; q < T; q++) {
      const double w = coef[q] * P.gamma(grp[q], t);
      for (int c3 = 0; c3 < r[2]; c3++) {
        const double w3 = w * R[2][q][c3];
        for (int b = 0; b < r[1]; b++) {
          const double w23 = w3 * R[1][q][b];
          for (int a = 0; a < r[0]; a++) B.C(a, b, c3) += w23 * R[0][q][a];
        }
      }
    }
  }
};

struct Setup {
  Problem P;
  std::vector<double> ue0[3];          /* discrete-curl initial velocity (dense) */
  TuckerTensor3D U0[3];                /* the same, Tucker rank 2 */
  std::vector<double> p0;              /* p(0) at the cell centres */
  TuckerTensor3D P0t;                  /* the same, rank 1 */
  std::vector<double> fgrp[3][4];      /* dense forcing per component and group */
  TuckerSource src[3];
  int ranks_f[3][3];

  void build(int N, double nu) {
    P.N = N; P.h = 1.0 / N; P.nu = nu;
    const double h = P.h;
    std::vector<double> xn, xc;                 /* nodes 0..N, centres */
    for (int i = 0; i <= N; i++) xn.push_back(i * h);
    for (int i = 0; i < N; i++) xc.push_back((i + 0.5) * h);
    auto samp = [](int fn, const std::vector<double>& x) {
      std::vector<double> v(x.size());
      for (size_t i = 0; i < x.size(); i++) v[i] = felem(fn, 0, x[i]);
      return v;
    };
    auto interior = [](const std::vector<double>& v) {  /* nodes 1..N-1 */
      return std::vector<double>(v.begin() + 1, v.end() - 1);
    };
    auto diffq = [h](const std::vector<double>& v) {     /* (v[j+1]-v[j])/h, j = 0..N-1 */
      std::vector<double> d(v.size() - 1);
      for (size_t j = 0; j + 1 < v.size(); j++) d[j] = (v[j + 1] - v[j]) / h;
      return d;
    };
    const std::vector<double> An = samp(0, xn), Bn = samp(1, xn), Ac = samp(0, xc), Bc = samp(1, xc);
    const std::vector<double> DA = diffq(An), DB = diffq(Bn), Ai = interior(An), Bi = interior(Bn);
    const double* c = P.c;
    /* discrete curl of psi on the edges (see the header) */
    std::vector<std::vector<double>> f0[3][3];
    std::vector<double> k0[3];
    f0[0][0] = {Ai, Bi}; f0[0][1] = {DA, Ac}; f0[0][2] = {Bc, DA}; k0[0] = {c[2], -c[1]};
    f0[1][0] = {Ac, DA}; f0[1][1] = {Bi, Ai}; f0[1][2] = {DA, Bc}; k0[1] = {c[0], -c[2]};
    f0[2][0] = {DB, Ac}; f0[2][1] = {Ac, DB}; f0[2][2] = {Ai, Ai}; k0[2] = {c[1], -c[0]};
    for (int comp = 0; comp < 3; comp++) {
      dense_sum(f0[comp], k0[comp], ue0[comp]);
      U0[comp] = tucker_sum(f0[comp], k0[comp]);
    }
    /* pressure */
    {
      std::vector<std::vector<double>> pf[3];
      std::vector<double> cosc(N);
      for (int i = 0; i < N; i++) cosc[i] = std::cos(M_PI * xc[i]);
      for (int k = 0; k < 3; k++) pf[k] = {cosc};
      dense_sum(pf, {P.P0 * Problem::g(0.0)}, p0);
      P0t = tucker_sum(pf, {P.P0 * Problem::g(0.0)});
    }
    /* forcing */
    for (int comp = 0; comp < 3; comp++) {
      std::vector<STerm> terms;
      std::vector<int> grp;
      P.forcing_terms(comp, terms, grp);
      std::vector<std::vector<double>> fac[3];
      std::vector<double> coef;
      for (int k = 0; k < 3; k++) {
        const std::vector<double> x = P.coords(comp, k);
        for (const STerm& t : terms) {
          std::vector<double> v(x.size());
          for (size_t i = 0; i < x.size(); i++) v[i] = factor(t, k, x[i]);
          fac[k].push_back(v);
        }
      }
      for (const STerm& t : terms) coef.push_back(t.coef);
      src[comp].build(fac, coef, grp);
      for (int k = 0; k < 3; k++) ranks_f[comp][k] = src[comp].r[k];
      for (int g = 0; g < 4; g++) {
        std::vector<std::vector<double>> fg[3];
        std::vector<double> cg;
        for (size_t t = 0; t < terms.size(); t++)
          if (grp[t] == g) {
            for (int k = 0; k < 3; k++) fg[k].push_back(fac[k][t]);
            cg.push_back(coef[t]);
          }
        if (cg.empty()) fgrp[comp][g].clear();   /* the convection group in the Stokes check */
        else dense_sum(fg, cg, fgrp[comp][g]);
      }
    }
  }

  /* exact velocity component and pressure at time t */
  void exact_u(int comp, double t, std::vector<double>& out) const {
    std::vector<std::vector<double>> fac[3];
    std::vector<double> coef;
    for (const STerm& s : P.U(comp)) {
      for (int k = 0; k < 3; k++) {
        const std::vector<double> x = P.coords(comp, k);
        std::vector<double> v(x.size());
        for (size_t i = 0; i < x.size(); i++) v[i] = factor(s, k, x[i]);
        fac[k].push_back(v);
      }
      coef.push_back(s.coef * Problem::g(t));
    }
    dense_sum(fac, coef, out);
  }
  void exact_p(double t, std::vector<double>& out) const {
    std::vector<std::vector<double>> pf[3];
    std::vector<double> cosc(P.N);
    for (int i = 0; i < P.N; i++) cosc[i] = std::cos(M_PI * (i + 0.5) * P.h);
    for (int k = 0; k < 3; k++) pf[k] = {cosc};
    dense_sum(pf, {P.P0 * Problem::g(t)}, out);
  }
  /* FOM forcing callback body */
  void add_forcing(int comp, double t, double* G) const {
    for (int g = 0; g < 4; g++) {
      const double w = P.gamma(g, t);
      const std::vector<double>& f = fgrp[comp][g];
      for (size_t i = 0; i < f.size(); i++) G[i] += w * f[i];
    }
  }
};

/* the state of a run at time T: dense velocity components and pressure */
struct State {
  std::vector<double> u[3], p;
  double ms_per_step = 0.0;
  bool ok = true;
};

inline State run_fom(const Setup& S, double nu, double T, int nsteps) {
  const int N = S.P.N;
  const double h = S.P.h, dt = T / nsteps;
  FOMSolverFFT f;
  f.init(N, N, N, h, h, h, nu, dt, 0.0, FOMSolverFFT::ETD2, true);
  f.u_int = S.ue0[0]; f.v_int = S.ue0[1]; f.w_int = S.ue0[2];
  f.p_full = S.p0;
  f.sync_to_full();
  f.forcing_of_t = [&S](int c, double t, double* G) { S.add_forcing(c, t, G); };
  f.skip_convection = S.P.stokes;
  Timer tm;
  tm.tic();
  for (int s = 0; s < nsteps; s++) f.step();
  State st;
  st.ms_per_step = 1e3 * tm.toc() / nsteps;
  st.u[0] = f.u_int; st.u[1] = f.v_int; st.u[2] = f.w_int;
  st.p = f.p_full;
  return st;
}

inline State run_dlra(const Setup& S, double nu, double T, int nsteps, int r) {
  const int N = S.P.N;
  const double h = S.P.h, dt = T / nsteps;
  srand(dlra_init_seed());
  DLRAMomentum d;
  d.init(N, N, N, h, h, h, nu, dt, r, r, r, 0.0);
  d.init_pressure(PressureCorrectionSIMPLE::PISO, r, r, r, (N >= 128) ? 50 : 30);
  d.pv_coupling.set_piso();
  d.time = 0.0;
  for (int c = 0; c < 3; c++) {
    /* the exact rank-2 start, padded to the working rank with 1e-12 noise */
    const int rr[3] = {std::min(r, d.Y[c].n[0]), std::min(r, d.Y[c].n[1]), std::min(r, d.Y[c].n[2])};
    TuckerTensor3D pad = TuckerTensor3D::random_start(d.Y[c].n[0], d.Y[c].n[1], d.Y[c].n[2],
                                                      rr[0], rr[1], rr[2], 1e-12);
    d.Y[c] = S.U0[c].add(pad).truncate(rr[0], rr[1], rr[2]);
  }
  d.pv_coupling.p_tk = S.P0t;
  d.exact_forcing = [&S](int c, double t, TuckerTensor3D& B) { S.src[c].at(S.P, t, B); };
  d.skip_convection = S.P.stokes;
  State st;
  Timer tm;
  tm.tic();
  for (int s = 0; s < nsteps; s++) {
    d.step_piso_tucker();
    const double nrm = d.Y[0].frobenius_norm();
    if (!std::isfinite(nrm) || nrm > 1e6) { st.ok = false; break; }
  }
  st.ms_per_step = 1e3 * tm.toc() / nsteps;
  for (int c = 0; c < 3; c++) {
    st.u[c].assign((size_t)d.Y[c].n[0] * d.Y[c].n[1] * d.Y[c].n[2], 0.0);
    d.Y[c].to_full(st.u[c].data());
  }
  st.p.assign((size_t)N * N * N, 0.0);
  d.pv_coupling.p_tk.to_full(st.p.data());
  return st;
}

struct Errors {
  double rel[3], rel_all, max_rel, p_rel, p_half_rel = 0.0, div_max, div_l2, wall_max, int_max;
};

/* relative L2 difference of two pressures modulo their means */
inline double p_diff(const std::vector<double>& p, const std::vector<double>& pe) {
  double ma = 0, mb = 0;
  const size_t np = pe.size();
  for (size_t i = 0; i < np; i++) { ma += p[i]; mb += pe[i]; }
  ma /= np; mb /= np;
  double dd = 0, nn = 0;
  for (size_t i = 0; i < np; i++) {
    const double a = p[i] - ma, b = pe[i] - mb;
    dd += (a - b) * (a - b);
    nn += b * b;
  }
  return std::sqrt(dd / std::max(nn, 1e-300));
}

/* errors of a state against a reference velocity/pressure (exact or a run);
 * pe_half, when given, is the exact pressure at T - dt/2 (the projection's
 * pressure p^n is a half-step value, see the temporal study) */
inline Errors measure(const Setup& S, const State& st, const std::vector<double>* ue,
                      const std::vector<double>& pe, double nu,
                      const std::vector<double>* pe_half = nullptr) {
  const int N = S.P.N;
  const double h = S.P.h;
  Errors E;
  double d_all = 0, n_all = 0, umax = 0, emax = 0, wmax = 0, imax = 0;
  for (int c = 0; c < 3; c++) {
    const int n0 = (c == 0) ? N - 1 : N, n1 = (c == 1) ? N - 1 : N, n2 = (c == 2) ? N - 1 : N;
    double dd = 0, nn = 0;
    for (int i = 0; i < n0; i++)
      for (int j = 0; j < n1; j++)
        for (int k = 0; k < n2; k++) {
          const size_t q = ((size_t)i * n1 + j) * n2 + k;
          const double e = st.u[c][q] - ue[c][q];
          dd += e * e;
          nn += ue[c][q] * ue[c][q];
          umax = std::max(umax, std::fabs(ue[c][q]));
          emax = std::max(emax, std::fabs(e));
          const bool wall = i == 0 || j == 0 || k == 0 || i == n0 - 1 || j == n1 - 1 || k == n2 - 1;
          (wall ? wmax : imax) = std::max(wall ? wmax : imax, std::fabs(e));
        }
    E.rel[c] = std::sqrt(dd / std::max(nn, 1e-300));
    d_all += dd; n_all += nn;
  }
  E.rel_all = std::sqrt(d_all / std::max(n_all, 1e-300));
  E.max_rel = emax / umax;
  E.wall_max = wmax / umax;
  E.int_max = imax / umax;
  /* pressure modulo its mean */
  E.p_rel = p_diff(st.p, pe);
  if (pe_half) E.p_half_rel = p_diff(st.p, *pe_half);
  /* discrete divergence of the computed velocity, times L/U (L = 1) */
  {
    FOMSolver shell;
    shell.init(N, N, N, h, h, h, nu, 1e-3, 0.0);
    shell.u_int = st.u[0]; shell.v_int = st.u[1]; shell.w_int = st.u[2];
    shell.sync_to_full();
    std::vector<double> div((size_t)N * N * N);
    shell.compute_divergence(div.data());
    double mx = 0, s2 = 0;
    for (double v : div) { mx = std::max(mx, std::fabs(v)); s2 += v * v; }
    E.div_max = mx / umax;
    E.div_l2 = std::sqrt(s2 * h * h * h) / umax;
  }
  return E;
}

inline void print_errors(const char* label, const Errors& E, double ms) {
  printf("  %-12s u %.3e  v %.3e  w %.3e  all %.3e  max %.3e  p %.3e  p(T-dt/2) %.3e  div max %.2e"
         " L2 %.2e  wall/int max %.2e/%.2e  %.1f ms/step\n",
         label, E.rel[0], E.rel[1], E.rel[2], E.rel_all, E.max_rel, E.p_rel, E.p_half_rel,
         E.div_max, E.div_l2, E.int_max > 0 ? E.wall_max : 0.0, E.int_max, ms);
}

}  // namespace mms

void benchmark_mms(int N, int Re, int r_default, double T) {
  using namespace mms;
  const double nu = 1.0 / Re, h = 1.0 / N;
  int nsteps = (int)std::ceil(T / cavity_dt(h, nu));
  if (const char* e = std::getenv("DLRA_MMS_STEPS")) nsteps = std::atoi(e);
  std::vector<int> ranks = {r_default};
  if (const char* rl = std::getenv("DLRA_RANKS")) {
    ranks.clear();
    for (const char* p = rl; *p; ) {
      int v = std::atoi(p);
      if (v > 0) ranks.push_back(v);
      while (*p && *p != ',') p++;
      if (*p == ',') p++;
    }
  }
  const bool do_fom = !(std::getenv("DLRA_MMS_FOM") && std::atoi(std::getenv("DLRA_MMS_FOM")) == 0);
  const bool tstudy = std::getenv("DLRA_MMS_TIME") && std::atoi(std::getenv("DLRA_MMS_TIME")) != 0;
  const int refmul = std::getenv("DLRA_MMS_REF") ? std::atoi(std::getenv("DLRA_MMS_REF")) : 64;
  const bool stokes = std::getenv("DLRA_MMS_STOKES") && std::atoi(std::getenv("DLRA_MMS_STOKES")) != 0;

  printf("================================================================\n");
  printf("  Manufactured solution%s: N=%d, Re=%d, T=%g, %d steps (dt=%.4e)%s\n",
         stokes ? " (Stokes)" : "", N, Re, T, nsteps, T / nsteps, tstudy ? ", temporal study" : "");
  printf("================================================================\n");
  Setup S;
  S.P.stokes = stokes;
  S.build(N, nu);
  {
    /* the initial field: discrete divergence and distance from the sampled exact field */
    FOMSolver shell;
    shell.init(N, N, N, h, h, h, nu, 1e-3, 0.0);
    shell.u_int = S.ue0[0]; shell.v_int = S.ue0[1]; shell.w_int = S.ue0[2];
    shell.sync_to_full();
    std::vector<double> div((size_t)N * N * N);
    shell.compute_divergence(div.data());
    double mx = 0, d2 = 0, n2 = 0, umax = 0;
    for (double v : div) mx = std::max(mx, std::fabs(v));
    for (int c = 0; c < 3; c++) {
      std::vector<double> ue;
      S.exact_u(c, 0.0, ue);
      for (size_t i = 0; i < ue.size(); i++) {
        d2 += (S.ue0[c][i] - ue[i]) * (S.ue0[c][i] - ue[i]);
        n2 += ue[i] * ue[i];
        umax = std::max(umax, std::fabs(ue[i]));
      }
    }
    printf("  psi amplitudes (%.2f, %.2f, %.2f), P0=%.2f, max|u(0)|=%.3f, cell Re=%.2f\n", S.P.c[0],
           S.P.c[1], S.P.c[2], S.P.P0, umax, umax * h / nu);
    printf("  initial field (discrete curl): max|div| L/U %.2e, relative distance from the sampled u(0) %.3e\n",
           mx / umax, std::sqrt(d2 / n2));
    printf("  Tucker ranks of the exact sources: u (%d,%d,%d)  v (%d,%d,%d)  w (%d,%d,%d) of %d terms\n",
           S.ranks_f[0][0], S.ranks_f[0][1], S.ranks_f[0][2], S.ranks_f[1][0], S.ranks_f[1][1],
           S.ranks_f[1][2], S.ranks_f[2][0], S.ranks_f[2][1], S.ranks_f[2][2], S.src[0].T);
    /* the two forcings agree: Tucker source vs dense groups at t = 0.3 */
    double fd = 0, fn = 0;
    for (int c = 0; c < 3; c++) {
      TuckerTensor3D B;
      S.src[c].at(S.P, 0.3, B);
      std::vector<double> fb((size_t)B.n[0] * B.n[1] * B.n[2]), fdn(fb.size(), 0.0);
      B.to_full(fb.data());
      S.add_forcing(c, 0.3, fdn.data());
      for (size_t i = 0; i < fb.size(); i++) { fd += (fb[i] - fdn[i]) * (fb[i] - fdn[i]); fn += fdn[i] * fdn[i]; }
    }
    printf("  Tucker source vs dense forcing at t=0.3: relative difference %.2e\n", std::sqrt(fd / fn));
  }
  std::vector<double> ue[3], pe, pe_half;
  for (int c = 0; c < 3; c++) S.exact_u(c, T, ue[c]);
  S.exact_p(T, pe);

  if (!tstudy) {
    S.exact_p(T - 0.5 * T / nsteps, pe_half);
    if (do_fom) {
      State f = run_fom(S, nu, T, nsteps);
      print_errors("FOM", measure(S, f, ue, pe, nu, &pe_half), f.ms_per_step);
    }
    for (int r : ranks) {
      State d = run_dlra(S, nu, T, nsteps, r);
      char lab[32];
      snprintf(lab, sizeof lab, "DLRA r=%d", r);
      if (!d.ok) { printf("  %-12s DIVERGED\n", lab); continue; }
      print_errors(lab, measure(S, d, ue, pe, nu, &pe_half), d.ms_per_step);
    }
    return;
  }

  /* temporal study: n, 2n, 4n, 8n against the same solver at refmul*n steps.
   * The projection's pressure p^n approximates p(t_n - dt/2), so its
   * difference from the reference's has a first-order part that is only this
   * offset; "p(-dt/2)" removes it with the exact solution (p = g(t) P(x)):
   * p^n + (g(T - dt_ref/2) - g(T - dt/2)) P against the reference. */
  auto study = [&](const char* name, std::function<State(int)> run) {
    const int nref = refmul * nsteps;
    State ref = run(nref);
    printf("  %s, reference %d steps; errors against it and against the exact solution:\n", name,
           nref);
    S.exact_p(T - 0.5 * T / nref, pe_half);
    Errors er = measure(S, ref, ue, pe, nu, &pe_half);
    printf("    reference vs exact: all %.3e  p %.3e  p(T-dt/2) %.3e\n", er.rel_all, er.p_rel,
           er.p_half_rel);
    double prev_u = 0, prev_p = 0, prev_ph = 0;
    for (int lev = 0; lev < 4; lev++) {
      const int n = nsteps << lev;
      State s = run(n);
      if (!s.ok) { printf("    n=%d DIVERGED\n", n); continue; }
      Errors e_ref = measure(S, s, ref.u, ref.p, nu);
      std::vector<double> ph(s.p);
      const double shift = (Problem::g(T - 0.5 * T / nref) - Problem::g(T - 0.5 * T / n)) / Problem::g(T);
      for (size_t i = 0; i < ph.size(); i++) ph[i] += shift * pe[i];
      const double e_ph = p_diff(ph, ref.p);
      S.exact_p(T - 0.5 * T / n, pe_half);
      Errors e_ex = measure(S, s, ue, pe, nu, &pe_half);
      printf("    n=%-5d dt=%.4e  vs ref: u %.3e v %.3e w %.3e all %.3e p %.3e p(-dt/2) %.3e", n,
             T / n, e_ref.rel[0], e_ref.rel[1], e_ref.rel[2], e_ref.rel_all, e_ref.p_rel, e_ph);
      if (lev)
        printf("  order all %.2f p %.2f p(-dt/2) %.2f", std::log2(prev_u / e_ref.rel_all),
               std::log2(prev_p / e_ref.p_rel), std::log2(prev_ph / e_ph));
      printf("   | vs exact: all %.3e p %.3e p(T-dt/2) %.3e div %.1e\n", e_ex.rel_all, e_ex.p_rel,
             e_ex.p_half_rel, e_ex.div_max);
      prev_u = e_ref.rel_all;
      prev_p = e_ref.p_rel;
      prev_ph = e_ph;
    }
  };
  if (do_fom) study("FOM", [&](int n) { return run_fom(S, nu, T, n); });
  for (int r : ranks) {
    char lab[32];
    snprintf(lab, sizeof lab, "DLRA r=%d", r);
    study(lab, [&, r](int n) { return run_dlra(S, nu, T, n, r); });
  }
}
#endif

/*============================================================================
 * Operator equivalence check (Tier 1 floor isolation, 2026-09-24).
 *
 * The DLRA and the FOM are meant to share one spatial discretisation; this
 * checks that they do, on the same field, with no time stepping and no low
 * rank in the way.  A FOM snapshot at t=T_snap is loaded into full-rank Tucker
 * tensors, and the convection right-hand side -(u.grad)u_c (+ lid forcing) is
 * evaluated three ways for every component:
 *   FOM    FOMSolver::compute_convection on the full arrays,
 *   dense  DLRAMomentum::eval_convection_full (the dense-ortho path),
 *   slice  DLRAMomentum::eval_convection_slice_{u,v,w}, assembled over every
 *          index of mode m (what V-DEIM samples), for m = 0, 1, 2.
 * Reported: relative Frobenius differences and where the largest pointwise
 * slice-vs-FOM difference sits.
 *============================================================================*/
void benchmark_opcheck(int N, int Re, double T_snap) {
  printf("================================================================\n");
  printf("  Operator check: N=%d, Re=%d, snapshot t=%.3f\n", N, Re, T_snap);
  printf("================================================================\n");
  double L = 1.0, h = L / N, U_lid = 1.0, nu = U_lid * L / Re;
  double dt = cavity_dt(h, nu);
  int n_snap = std::max(1, (int)std::lround(T_snap / dt));
  FOMSolverOptimized fom;
  fom.init(N, N, N, h, h, h, nu, dt, U_lid);
  for (int s = 0; s < n_snap; s++) fom.step();
  fom.sync_to_full();
  printf("  FOM at t=%.4f (%d steps), KE=%.6e\n\n", fom.time, n_snap,
         fom.kinetic_energy());

  DLRAMomentum dlra;
  int r = std::max(2, N / 4);
  dlra.init(N, N, N, h, h, h, nu, dt, r, r, r, U_lid);
  TuckerTensor3D Y[3];
  const std::vector<double>* ints[3] = {&fom.u_int, &fom.v_int, &fom.w_int};
  for (int c = 0; c < 3; c++) {
    int a = fom.ni[c], b = fom.nj[c], d = fom.nk[c];
    Y[c] = TuckerTensor3D::hosvd(ints[c]->data(), a, b, d, a, b, d);
    std::vector<double> back((size_t)a * b * d);
    Y[c].to_full(back.data());
    double e = 0, nrm = 0;
    for (size_t i = 0; i < back.size(); i++) {
      e += (back[i] - (*ints[c])[i]) * (back[i] - (*ints[c])[i]);
      nrm += (*ints[c])[i] * (*ints[c])[i];
    }
    printf("  comp %d: full-rank Tucker (%d,%d,%d) reproduces FOM to %.1e\n",
           c, a, b, d, std::sqrt(e / std::max(nrm, 1e-300)));
  }
  printf("\n");

  auto reldiff = [](const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); i++) {
      d += (a[i] - b[i]) * (a[i] - b[i]);
      n += b[i] * b[i];
    }
    return std::sqrt(d / std::max(n, 1e-300));
  };
  const char* cname[3] = {"u", "v", "w"};
  for (int c = 0; c < 3; c++) {
    int n3[3] = {fom.ni[c], fom.nj[c], fom.nk[c]};
    size_t tot = (size_t)n3[0] * n3[1] * n3[2];
    std::vector<double> g_fom(tot), g_dense(tot);
    fom.compute_convection(c, g_fom.data());
    for (double& x : g_fom) x = -x;
    /* the lid forcing is part of the DLRA's convection only when it is
     * projected (DLRA_LID_EXACT=0); otherwise it is the exact source */
    if (c == 0 && !dlra.lid_source_active()) fom.add_lid_forcing_u(g_fom.data());
    dlra.eval_convection_full(c, Y, g_dense.data());
    printf("  %s: |dense - FOM|/|FOM| = %.2e\n", cname[c], reldiff(g_dense, g_fom));
    for (int m = 0; m < 3; m++) {
      int o1 = (m == 0) ? 1 : 0, o2 = (m == 2) ? 1 : 2;
      std::vector<double> g_sl(tot), sl((size_t)n3[o1] * n3[o2]);
      for (int idx = 0; idx < n3[m]; idx++) {
        if (c == 0) dlra.eval_convection_slice_u(Y, m, idx, sl.data());
        else if (c == 1) dlra.eval_convection_slice_v(Y, m, idx, sl.data());
        else dlra.eval_convection_slice_w(Y, m, idx, sl.data());
        for (int p = 0; p < n3[o1]; p++)
          for (int q = 0; q < n3[o2]; q++) {
            int ijk[3];
            ijk[m] = idx; ijk[o1] = p; ijk[o2] = q;
            g_sl[((size_t)ijk[0] * n3[1] + ijk[1]) * n3[2] + ijk[2]] =
                sl[(size_t)p * n3[o2] + q];
          }
      }
      size_t imax = 0;
      double dmax = 0;
      for (size_t i = 0; i < tot; i++)
        if (std::abs(g_sl[i] - g_fom[i]) > dmax) {
          dmax = std::abs(g_sl[i] - g_fom[i]);
          imax = i;
        }
      int ii = (int)(imax / ((size_t)n3[1] * n3[2]));
      int jj = (int)((imax / n3[2]) % n3[1]);
      int kk = (int)(imax % n3[2]);
      printf("     slices along mode %d: |slice - FOM|/|FOM| = %.2e, "
             "|slice - dense|/|dense| = %.2e, max |diff| %.2e at (%d,%d,%d) "
             "[FOM %.3e, slice %.3e]\n", m, reldiff(g_sl, g_fom),
             reldiff(g_sl, g_dense), dmax, ii, jj, kk, g_fom[imax], g_sl[imax]);
    }
  }
}

int main(int argc, char* argv[]) {
  printf("============================================================\n");
  printf("  DLRA-DEIM Navier-Stokes Benchmark Suite\n");
  printf("============================================================\n\n");
  print_provenance(argc, argv);

  if (argc < 2) {
    printf("Usage:\n");
    printf("  %s ghia      [N=32] [Re=100]       — Ghia FOM benchmark\n", argv[0]);
    printf("  %s ghia_dlra [N=16] [Re=100] [r=4] — Ghia DLRA validation\n", argv[0]);
    printf("  %s fom_vs    [N=32] [Re=100] [r=8] — DLRA vs FOM\n", argv[0]);
    printf("  %s expsum    [N=64]                 — Exp-sum accuracy\n", argv[0]);
    printf("  %s scaling   [r=8]                  — Scaling benchmark\n", argv[0]);
    printf("  %s fair      [r=8]                  — Fair scaling (FOM vs FOM_opt vs DLRA)\n", argv[0]);
    printf("  %s simple    [N=32] [Re=100] [r=4] — SIMPLE/PISO study\n", argv[0]);
    printf("  %s ranks     [N=32] [Re=100]       — Rank sweep study\n", argv[0]);
    printf("  %s timeorder [N=16] [Re=100] [r=4] — Time convergence\n", argv[0]);
    printf("  %s diag      [N=16] [Re=100] [r=4] [T=5] — Diagnostics\n", argv[0]);
    printf("  %s all                              — Run core benchmarks\n", argv[0]);
    printf("\n  Paper data campaigns (for powerful machine):\n");
    printf("  %s paper_fom  [Re=100]              — FOM grid convergence\n", argv[0]);
    printf("  %s paper_dlra [Re=100] [r=8]        — DLRA spatial convergence\n", argv[0]);
    printf("  %s paper_re   [N=64]                — Higher-Re rank sweep\n", argv[0]);
    printf("  %s paper_prof [N=64] [r=8]          — Export profiles for figure\n", argv[0]);
    printf("  %s tgv      [N=32] [r=4]            — Taylor-Green vortex (3D; Stokes ref only)\n", argv[0]);
    printf("  %s tgv2d    [N=32] [r=4] [levels=4] — 2D TGV order-of-accuracy gate (exact NS soln)\n", argv[0]);
    printf("  %s krylov   [N=16] [Re=100] [r=4]  — PERK2 phi-function benchmark\n", argv[0]);
    printf("  %s perk_ortho [N=12] [Re=100] [r=full] — PERK ortho/Krylov convergence\n", argv[0]);
    printf("  %s cavity_ortho_vs_vdeim [Re=100] [N=128] [df=1] [ranks=4,6,8,12]\n"
           "        — controlled FOM/Ortho-DF/V-DEIM three-way (Session 2)\n", argv[0]);
    printf("  %s cavity_rank_adaptive [Re=100] [N=128] [tol=1e-2] [r_init=4] [r_min=4] [r_max=24]\n"
           "        — rank-adaptive V-DEIM demo: r(t) grows to a stable plateau (Session 2)\n", argv[0]);
    printf("  %s perk_perf  [N=16] [Re=100] [r=4]  — PERK performance comparison\n", argv[0]);
    printf("  %s lidorder   [N=32] [Re=100] [r=8]  — lid projected vs exact: momentum-only self-convergence\n", argv[0]);
    printf("  %s memprobe   fom|fomfft|dlra [N] [r] [steps] — peak RSS + ms/step (run under /usr/bin/time -v)\n", argv[0]);
    printf("  %s svs        [N=256] [Re=100] [r=8] — Truncation SV analysis\n", argv[0]);
    printf("  %s adaptive   [N=64] [Re=100]       — Rank-adaptive DLRA\n", argv[0]);
    printf("  %s paper_timing [r=4]               — Profiling breakdown\n", argv[0]);
    printf("  %s paper_all                        — Run all paper campaigns\n", argv[0]);
    return 0;
  }

  std::string mode = argv[1];

  if (mode == "ghia") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    benchmark_ghia(N, Re);
  }
  else if (mode == "fom_vs") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 8;
    benchmark_dlra_vs_fom(N, Re, r);
  }
  else if (mode == "expsum") {
    int N = (argc > 2) ? atoi(argv[2]) : 64;
    benchmark_expsum(N);
  }
  else if (mode == "scaling") {
    int r = (argc > 2) ? atoi(argv[2]) : 8;
    benchmark_scaling(r);
  }
  else if (mode == "fair") {
    int r = (argc > 2) ? atoi(argv[2]) : 8;
    benchmark_scaling_fair(r);
  }
  else if (mode == "simple") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 4;
    benchmark_simple_piso(N, Re, r);
  }
  else if (mode == "ranks") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    benchmark_rank_sweep(N, Re);
  }
  else if (mode == "fomsens") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 1000;
    double eps = (argc > 4) ? atof(argv[4]) : 1e-10;
    benchmark_fom_sensitivity(N, Re, eps);
  }
#ifdef DLRA_WITH_FFTW
  else if (mode == "fomfft_check") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 1000;
    int steps = (argc > 4) ? atoi(argv[4]) : 50;
    benchmark_fomfft_check(N, Re, steps);
  }
  else if (mode == "fomfft_time") {
    int N = (argc > 2) ? atoi(argv[2]) : 64;
    int steps = (argc > 3) ? atoi(argv[3]) : 10;
    std::string sch = (argc > 4) ? argv[4] : "lawson";
    bool inc = (argc > 5) && atoi(argv[5]) != 0;
    benchmark_fomfft_time(N, steps, sch, inc);
  }
#endif
  else if (mode == "akwp") {
    std::string solver = (argc > 2) ? argv[2] : "dlra";
    int N = (argc > 3) ? atoi(argv[3]) : 64;
    int r = 0, Re = 1000;
    if (solver == "dlra") {
      r = (argc > 4) ? atoi(argv[4]) : 16;
      Re = (argc > 5) ? atoi(argv[5]) : 1000;
    } else {
      Re = (argc > 4) ? atoi(argv[4]) : 1000;
    }
    benchmark_akwp(solver, N, r, Re);
  }
#ifdef DLRA_WITH_FFTW
  else if (mode == "fielddiff") {
#ifdef DLRA_WITH_FFTW
    if (argc > 3) benchmark_fielddiff(argv[2], argv[3]);
    else printf("  fielddiff FILE_A FILE_B\n");
#endif
  }
  else if (mode == "velfield") {
    int Ns = (argc > 2) ? atoi(argv[2]) : 128;
    int Nd = (argc > 3) ? atoi(argv[3]) : 64;
    int Re = (argc > 4) ? atoi(argv[4]) : 100;
    benchmark_velfield(Ns, Nd, Re);
  }
  else if (mode == "akfine") {
    int Nc = (argc > 2) ? atoi(argv[2]) : 256;
    int N = (argc > 3) ? atoi(argv[3]) : 512;
    int r = (argc > 4) ? atoi(argv[4]) : 24;
    int Re = (argc > 5) ? atoi(argv[5]) : 1000;
    benchmark_akfine(Nc, N, r, Re);
  }
#endif
#ifdef DLRA_WITH_FFTW
  else if (mode == "oscillating") {
    int N = (argc > 2) ? atoi(argv[2]) : 64;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    double Tp = (argc > 4) ? atof(argv[4]) : 1.0;
    int periods = (argc > 5) ? atoi(argv[5]) : 5;
    benchmark_oscillating(N, Re, Tp, periods);
  }
  else if (mode == "osc_order") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    double Tp = (argc > 4) ? atof(argv[4]) : 1.0;
    benchmark_osc_order(N, Re, Tp);
  }
  else if (mode == "momorder") {
    int N = (argc > 2) ? atoi(argv[2]) : 24;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 16;
    double T = (argc > 5) ? atof(argv[5]) : 0.25;
    benchmark_mom_order(N, Re, r, T);
  }
  else if (mode == "mms") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 8;
    double T = (argc > 5) ? atof(argv[5]) : 0.5;
    benchmark_mms(N, Re, r, T);
  }
#endif
  else if (mode == "fomref") {
    int N = (argc > 2) ? atoi(argv[2]) : 64;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    benchmark_fomref(N, Re);
  }
  else if (mode == "opcheck") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 1000;
    double T_snap = (argc > 4) ? atof(argv[4]) : 1.0;
    benchmark_opcheck(N, Re, T_snap);
  }
  else if (mode == "ghia_dlra") {
    int N = (argc > 2) ? atoi(argv[2]) : 16;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 4;
    benchmark_ghia_dlra(N, Re, r);
  }
  else if (mode == "timeorder") {
    int N = (argc > 2) ? atoi(argv[2]) : 16;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 4;
    benchmark_time_order(N, Re, r);
  }
  else if (mode == "krylov") {
    int N = (argc > 2) ? atoi(argv[2]) : 16;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 4;
    benchmark_perk2_krylov(N, Re, r);
  }
  else if (mode == "diag") {
    int N = (argc > 2) ? atoi(argv[2]) : 16;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 4;
    double T = (argc > 5) ? atof(argv[5]) : 5.0;
    benchmark_diagnostics(N, Re, r, T);
  }
  else if (mode == "all") {
    printf("=== Running core benchmarks ===\n\n");

    /* Exp-sum accuracy */
    for (int N : {32, 64, 128})
      benchmark_expsum(N);

    /* Ghia at Re=100 */
    benchmark_ghia(32, 100);

    /* Scaling */
    benchmark_scaling(8);

    /* DLRA vs FOM quick comparison */
    benchmark_dlra_vs_fom(16, 100, 4);
  }
  else if (mode == "paper_fom") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    paper_fom_convergence(Re);
  }
  else if (mode == "paper_dlra") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    int r = (argc > 3) ? atoi(argv[3]) : 8;
    paper_dlra_convergence(Re, r);
  }
  else if (mode == "compare_2r_3r") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    int N = (argc > 4) ? atoi(argv[4]) : 128;
    compare_2r_3r(Re, r, N);
  }
  else if (mode == "compare_three_proj") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    int N = (argc > 4) ? atoi(argv[4]) : 128;
    compare_three_proj(Re, r, N);
  }
  else if (mode == "sigma_ratio_trajectory") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    int N = (argc > 4) ? atoi(argv[4]) : 32;
    sigma_ratio_trajectory(Re, r, N);
  }
  else if (mode == "compare_adaptive_proj") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    int r = (argc > 3) ? atoi(argv[3]) : 8;
    int N = (argc > 4) ? atoi(argv[4]) : 64;
    double df = (argc > 5) ? atof(argv[5]) : 1.0;
    compare_adaptive_proj(Re, r, N, df);
  }
  else if (mode == "cavity_ortho_vs_vdeim") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    int N = (argc > 3) ? atoi(argv[3]) : 128;
    double df = (argc > 4) ? atof(argv[4]) : 1.0;
    std::vector<int> ranks;
    if (argc > 5) {                       /* comma-separated rank list */
      std::string s = argv[5]; size_t p = 0;
      while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        int v = atoi(s.substr(p, q - p).c_str());
        if (v > 0) ranks.push_back(v);
        p = q + 1;
      }
    }
    if (ranks.empty()) ranks = {4, 6, 8, 12};
    cavity_ortho_vs_vdeim(Re, N, df, ranks);
  }
  else if (mode == "cavity_rank_adaptive") {
    int Re   = (argc > 2) ? atoi(argv[2]) : 100;
    int N    = (argc > 3) ? atoi(argv[3]) : 128;
    double tol = (argc > 4) ? atof(argv[4]) : 1e-2;
    int r_init = (argc > 5) ? atoi(argv[5]) : 4;
    int r_min  = (argc > 6) ? atoi(argv[6]) : 4;
    int r_max  = (argc > 7) ? atoi(argv[7]) : 24;
    cavity_rank_adaptive_demo(Re, N, tol, r_init, r_min, r_max);
  }
  else if (mode == "dt_sweep_2r_3r") {
    int Re = (argc > 2) ? atoi(argv[2]) : 100;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    int N = (argc > 4) ? atoi(argv[4]) : 128;
    int dt_levels = (argc > 5) ? atoi(argv[5]) : 4;
    double T_final = (argc > 6) ? atof(argv[6]) : 0.1;
    dt_sweep_2r_3r(Re, r, N, dt_levels, T_final);
  }
  else if (mode == "diag_projector_compare") {
    int N = (argc > 2) ? atoi(argv[2]) : 16;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    int n_trials = (argc > 4) ? atoi(argv[4]) : 3;
    diag_projector_compare(N, r, n_trials);
  }
  else if (mode == "paper_re") {
    int N = (argc > 2) ? atoi(argv[2]) : 64;
    paper_higher_re(N);
  }
  else if (mode == "paper_prof") {
    int N = (argc > 2) ? atoi(argv[2]) : 64;
    int r = (argc > 3) ? atoi(argv[3]) : 8;
    paper_profiles(N, r);
  }
  else if (mode == "tgv") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    benchmark_taylor_green(N, r);
  }
  else if (mode == "tgv2d") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    int L = (argc > 4) ? atoi(argv[4]) : 4;
    benchmark_taylor_green_2d(N, r, L);
  }
  else if (mode == "tgv_paper") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int r = (argc > 3) ? atoi(argv[3]) : 4;
    double nu_val = (argc > 4) ? atof(argv[4]) : 0.01;
    benchmark_taylor_green_paper(N, r, nu_val);
  }
  else if (mode == "leray") {
    /* Quick test: Leray-projected PERK2 vs PISO at given N, Re, r */
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 4;
    int km = (argc > 5) ? atoi(argv[5]) : 1;

    printf("================================================================\n");
    printf("  Leray PERK2 vs PISO: N=%d, Re=%d, r=%d, krylov_m=%d\n", N, Re, r, km);
    printf("================================================================\n\n");

    double Lbox = 1.0, h = Lbox / N;
    double U_lid = 1.0, nu_val = U_lid / Re;
    double dt_val = cavity_dt(h, nu_val);
    int r_use = std::min(r, N-2);
    int n_steps = std::min(200, (int)(2.0 / dt_val));
    int L_poisson = (N >= 128) ? 50 : 30;

    printf("  dt=%.4e, %d steps (T=%.3f)\n\n", dt_val, n_steps, n_steps*dt_val);

    /* --- PISO reference --- */
    srand(dlra_init_seed());
    DLRAMomentum dlra_piso;
    dlra_piso.init(N, N, N, h, h, h, nu_val, dt_val,
                   r_use, r_use, r_use, U_lid);
    dlra_piso.init_pressure(PressureCorrectionSIMPLE::PISO,
                            r_use, r_use, r_use, L_poisson);
    dlra_piso.pv_coupling.set_piso();

    Timer timer;
    timer.tic();
    for (int s = 0; s < n_steps; s++) dlra_piso.step_piso_tucker();
    double piso_time = timer.toc();

    /* --- Leray PERK2 --- */
    srand(dlra_init_seed());
    DLRAMomentum dlra_leray;
    dlra_leray.init(N, N, N, h, h, h, nu_val, dt_val,
                    r_use, r_use, r_use, U_lid);
    dlra_leray.init_pressure(PressureCorrectionSIMPLE::PISO,
                             r_use, r_use, r_use, L_poisson);
    dlra_leray.krylov_depth = km;

    timer.tic();
    for (int s = 0; s < n_steps; s++) dlra_leray.step_perk2_leray_tucker(km);
    double leray_time = timer.toc();

    /* --- FOM reference --- */
    srand(dlra_init_seed());
    FOMSolver fom;
    fom.init(N, N, N, h, h, h, nu_val, dt_val, U_lid);
    for (int s = 0; s < n_steps; s++) fom.step();

    /* Compare */
    auto l2_err = [](const double* a, const double* b, int n) {
      double e = 0, r = 0;
      for (int i = 0; i < n; i++) { e += (a[i]-b[i])*(a[i]-b[i]); r += b[i]*b[i]; }
      return (r > 0) ? std::sqrt(e/r) : std::sqrt(e);
    };

    int total_u = (N-1)*N*N;
    std::vector<double> u_piso(total_u), u_leray(total_u);
    dlra_piso.Y[0].to_full(u_piso.data());
    dlra_leray.Y[0].to_full(u_leray.data());

    double piso_err = l2_err(u_piso.data(), fom.u_int.data(), total_u);
    double leray_err = l2_err(u_leray.data(), fom.u_int.data(), total_u);
    double piso_leray_diff = l2_err(u_piso.data(), u_leray.data(), total_u);

    printf("  %-16s %10s %10s %10s %10s\n",
           "Method", "u-err/FOM", "KE", "div", "time(s)");
    printf("  %-16s %10.4e %10.4e %10.2e %10.2f\n",
           "PISO",
           piso_err,
           0.5*dlra_piso.Y[0].frobenius_norm()*dlra_piso.Y[0].frobenius_norm(),
           dlra_piso.pv_coupling.last_div_norm,
           piso_time);
    printf("  %-16s %10.4e %10.4e %10.2e %10.2f\n",
           "Leray PERK2",
           leray_err,
           0.5*dlra_leray.Y[0].frobenius_norm()*dlra_leray.Y[0].frobenius_norm(),
           dlra_leray.pv_coupling.last_div_norm,
           leray_time);
    printf("\n  PISO vs Leray u-diff: %.4e\n", piso_leray_diff);
  }
  else if (mode == "paper_timing") {
    int r = (argc > 2) ? atoi(argv[2]) : 4;
    paper_profiling(r);
  }
  else if (mode == "perk_ortho") {
    int N = (argc > 2) ? atoi(argv[2]) : 12;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 0;
    if (r <= 0) r = N - 1; /* default: full rank */
    benchmark_perk_ortho(N, Re, r);
  }
  else if (mode == "perk_perf") {
    int N = (argc > 2) ? atoi(argv[2]) : 16;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 4;
    benchmark_perk_performance(N, Re, r);
  }
  else if (mode == "lidorder") {
    int N = (argc > 2) ? atoi(argv[2]) : 32;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 8;
    benchmark_lid_order(N, Re, r);
  }
  else if (mode == "memprobe") {
    /* memprobe fom <N> [steps] | memprobe dlra <N> <r> [steps] */
    std::string which = (argc > 2) ? argv[2] : "dlra";
    int N = (argc > 3) ? atoi(argv[3]) : 64;
    int r = 8, steps = 5;
    if (which == "fom") {
      steps = (argc > 4) ? atoi(argv[4]) : 5;
    } else {
      r     = (argc > 4) ? atoi(argv[4]) : 8;
      steps = (argc > 5) ? atoi(argv[5]) : 5;
    }
    benchmark_memprobe(which, N, r, steps);
  }
  else if (mode == "svs") {
    int N = (argc > 2) ? atoi(argv[2]) : 256;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    int r = (argc > 4) ? atoi(argv[4]) : 8;
    benchmark_truncation_svs(N, Re, r);
  }
  else if (mode == "adaptive") {
    int N = (argc > 2) ? atoi(argv[2]) : 64;
    int Re = (argc > 3) ? atoi(argv[3]) : 100;
    benchmark_adaptive(N, Re);
  }
  else if (mode == "paper_all") {
    paper_all();
  }
  else {
    printf("Unknown mode: %s\n", mode.c_str());
    return 1;
  }

  return 0;
}
