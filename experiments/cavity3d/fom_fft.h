/*============================================================================
 * fom_fft.h — spectral full-order cavity solver (FFTW real-to-real transforms)
 *
 * Included by benchmark_dlra.cpp after FOMSolverOptimized when it is built with
 * FFT=fftw (-DDLRA_WITH_FFTW).
 *
 * Same spatial discretisation as FOMSolver / FOMSolverOptimized — the
 * convective stencil, the ghost-cell Laplacians, the MAC divergence and
 * gradient, the Neumann pressure Poisson — but every O(n^4) dense mode product
 * (diffusion exponentials, DCT Poisson) is replaced by a fast sine / cosine
 * transform, O(n^3 log n).  The operators are diagonalised exactly by:
 *
 *   velocity component c along direction d
 *     d == c  Dirichlet on the n-1 interior faces   DST-I   RODFT00 (self-inverse)
 *     d != c  no-slip ghost u[-1] = -u[0], n cells  DST-II  RODFT10 / inverse RODFT01
 *   pressure  Neumann on n cells                    DCT-II  REDFT10 / inverse REDFT01
 *
 * with 1D eigenvalues 2(cos(pi (k+1)/n) - 1)/h^2 (velocity, k = 0..m-1) and
 * 2(cos(pi k/n) - 1)/h^2 (pressure, k = 0..n-1, the zero mode pinned).  FFTW's
 * transforms are unnormalised: a forward/inverse round trip multiplies by 2n
 * per direction.
 *
 * Two switches make the solver either the paper's FOM or the full-rank limit
 * of the DLRA scheme:
 *   scheme      LAWSON        u_half = E(u + h/2 G1),  u* = E(E u + h G2),
 *                             E = exp(h/2 nu L)  -- FOMSolver's integrator;
 *               ETD2          c2 = 1/2 strict exponential RK2, the DLRA default
 *                             (PERKIntegrator::step_perk2_deim_tucker_strict_combined):
 *                             K = e^{hL/2}u + h/2 phi1(hL/2) G1,
 *                             u* = e^{hL}u + h[phi1 - 2 phi2](hL) G1 + 2h phi2(hL) G2;
 *               EXP_MIDPOINT  same stage 1, u* = e^{hL}u + h phi1(hL) G2
 *                             (DLRA_PERK2_MIDPOINT=1);
 *   incremental false: Chorin projection, no pressure in the predictor
 *                      (FOMSolver);  true: -grad p^n added to G in both stages
 *                      and p += p' after the projection (the DLRA's PISO).
 * Components are updated Gauss-Seidel (u, then v with the new u, then w), as
 * in FOMSolver and DLRAMomentum, unless sync_stages (DLRA_SYNC_STAGES=1).
 * LAWSON + non-incremental reproduces FOMSolverOptimized to round-off, with
 * either arrangement (benchmark mode fomfft_check).
 *
 * Single-threaded FFTW; planning (FFTW_MEASURE by default, DLRA_FFTW_PLAN=
 * estimate|measure|patient) is done once in init and reported separately.
 *============================================================================*/
#pragma once

#include "fftw_r2r.h"
#include <functional>

class FOMSolverFFT : public FOMSolver {
 public:
  enum Scheme { LAWSON = 0, ETD2 = 1, EXP_MIDPOINT = 2 };
  Scheme scheme = LAWSON;
  bool incremental = false;
  double plan_seconds = 0.0;
  /* Time-dependent lid: U_lid = lid_of_t(t_n) for stage 1 and
   * lid_of_t(t_n + h/2) for stage 2 (c2 = 1/2 in all three schemes). */
  std::function<double(double)> lid_of_t;
  /* Synchronous (Jacobi) component stages: FOMSolver::sync_stages (review
   * item M1, 2026-10-04; DLRA_SYNC_STAGES, read in FOMSolver::init): all
   * three stage-1 right-hand sides from the old velocity, all three
   * midpoints, all three stage-2 right-hand sides from the midpoint velocity,
   * then all three final combinations (predict_sync).  The default
   * Gauss-Seidel sweep is described below. */
  /* Momentum only (order studies, momorder): no pressure forcing and no
   * projection, the predictor alone. */
  bool momentum_only = false;
  /* Body forcing (manufactured-solution verification, 2026-10-04; unset in
   * every production mode): forcing_of_t(c, t, G) adds component c's forcing
   * at the stage time (t_n in stage 1, t_n + h/2 in stage 2) to the interior
   * right-hand side G, as the lid datum enters. */
  std::function<void(int, double, double*)> forcing_of_t;
  /* Stokes check of the same verification: no convection term. */
  bool skip_convection = false;

  FOMSolverFFT() = default;
  FOMSolverFFT(const FOMSolverFFT&) = delete;
  FOMSolverFFT& operator=(const FOMSolverFFT&) = delete;
  ~FOMSolverFFT() { release(); }

  static const char* scheme_name(Scheme s) {
    return s == LAWSON ? "lawson" : s == ETD2 ? "etd2" : "midpoint";
  }

  void init(int nx_, int ny_, int nz_, double dx_, double dy_, double dz_,
            double nu_, double dt_, double U_lid_ = 1.0,
            Scheme scheme_ = LAWSON, bool incremental_ = false) {
    FOMSolver::init(nx_, ny_, nz_, dx_, dy_, dz_, nu_, dt_, U_lid_);
    scheme = scheme_;
    incremental = incremental_;
    setup();
  }

  void step() {
    const double h = dt;

    /* -grad p^n on the interior faces (incremental splitting only). */
    if (incremental && !momentum_only) pressure_forcing();

    if (sync_stages) predict_sync(h);
    else
    for (int c = 0; c < 3; c++) {
      const size_t n = csize(c);
      double* uc = comp_int(c);

      /* Stage 1: G1 = -conv(u^n) (+ lid) (+ -grad p^n) (+ forcing) */
      if (lid_of_t) U_lid = lid_of_t(time);
      rhs_t = time;
      if (skip_convection) std::fill(work.begin(), work.begin() + n, 0.0);
      else compute_convection(c, work.data());
      finish_rhs(c, work.data());
      std::copy(uc, uc + n, bufA);
      fftw_execute_r2r(fwd[c], bufA, Uh);
      std::copy(work.data(), work.data() + n, bufA);
      fftw_execute_r2r(fwd[c], bufA, G1h);
      if (scheme == LAWSON) {
        spectral_sep(c, 1, [&](size_t i, double e) {
          bufB[i] = e * (Uh[i] + 0.5 * h * G1h[i]);
        });
      } else {
        const double* p1h = phi[c][0].data();
        spectral_sep(c, 1, [&](size_t i, double e) {
          bufB[i] = e * Uh[i] + 0.5 * h * p1h[i] * G1h[i];
        });
      }
      fftw_execute_r2r(inv[c], bufB, bufA);
      for (size_t i = 0; i < n; i++) uc[i] = bufA[i] * inv_norm[c];
      sync_comp(c);

      /* Stage 2: G2 = -conv(stage value) (+ lid) (+ -grad p^n) (+ forcing) */
      if (lid_of_t) U_lid = lid_of_t(time + 0.5 * h);
      rhs_t = time + 0.5 * h;
      if (skip_convection) std::fill(work.begin(), work.begin() + n, 0.0);
      else compute_convection(c, work.data());
      finish_rhs(c, work.data());
      std::copy(work.data(), work.data() + n, bufA);
      fftw_execute_r2r(fwd[c], bufA, G2h);
      if (scheme == LAWSON) {
        spectral_sep(c, 1, [&](size_t i, double e) {
          bufB[i] = e * (e * Uh[i] + h * G2h[i]);
        });
      } else if (scheme == ETD2) {
        const double* a1 = phi[c][1].data();
        const double* a2 = phi[c][2].data();
        spectral_sep(c, 2, [&](size_t i, double e) {
          bufB[i] = e * Uh[i] + h * (a1[i] * G1h[i] + a2[i] * G2h[i]);
        });
      } else {
        const double* p1 = phi[c][1].data();
        spectral_sep(c, 2, [&](size_t i, double e) {
          bufB[i] = e * Uh[i] + h * p1[i] * G2h[i];
        });
      }
      fftw_execute_r2r(inv[c], bufB, bufA);
      for (size_t i = 0; i < n; i++) uc[i] = bufA[i] * inv_norm[c];
      sync_comp(c);
    }

    /* Projection: lap p' = div(u*)/dt, u -= dt grad p', p += p'. */
    if (!momentum_only) project(true);

    time += dt;
    step_count++;
  }

  /* Project the current interior velocity onto the discretely divergence-free
   * fields (the step's projection, pressure untouched).  For preparing a
   * velocity field, e.g. after interpolating one from another grid. */
  void project_velocity() {
    for (int c = 0; c < 3; c++) sync_comp(c);
    project(false);
  }

  /* Synchronous stages (sync_stages): the same stage formulas as the sweep in
   * step(), but every stage-1 right-hand side is evaluated from the old
   * velocity and every stage-2 right-hand side from the midpoint velocity.
   * The lid datum and the body forcing enter at the same stage times. */
  void predict_sync(double h) {
    for (int c = 0; c < 3; c++)
      for (double** b : {&sUh[c], &sG1h[c], &sG2h[c]})
        if (!*b) *b = static_cast<double*>(fftw_malloc(csize(c) * sizeof(double)));
    /* stage 1: G1 for every component from u^n */
    if (lid_of_t) U_lid = lid_of_t(time);
    rhs_t = time;
    for (int c = 0; c < 3; c++) {
      const size_t n = csize(c);
      double* uc = comp_int(c);
      if (skip_convection) std::fill(work.begin(), work.begin() + n, 0.0);
      else compute_convection(c, work.data());
      finish_rhs(c, work.data());
      std::copy(uc, uc + n, bufA);
      fftw_execute_r2r(fwd[c], bufA, sUh[c]);
      std::copy(work.data(), work.data() + n, bufA);
      fftw_execute_r2r(fwd[c], bufA, sG1h[c]);
    }
    /* midpoints of every component */
    for (int c = 0; c < 3; c++) {
      const size_t n = csize(c);
      double* uc = comp_int(c);
      const double* Uc = sUh[c];
      const double* G1c = sG1h[c];
      if (scheme == LAWSON) {
        spectral_sep(c, 1, [&](size_t i, double e) {
          bufB[i] = e * (Uc[i] + 0.5 * h * G1c[i]);
        });
      } else {
        const double* p1h = phi[c][0].data();
        spectral_sep(c, 1, [&](size_t i, double e) {
          bufB[i] = e * Uc[i] + 0.5 * h * p1h[i] * G1c[i];
        });
      }
      fftw_execute_r2r(inv[c], bufB, bufA);
      for (size_t i = 0; i < n; i++) uc[i] = bufA[i] * inv_norm[c];
      sync_comp(c);
    }
    /* stage 2: G2 for every component from the midpoint velocity */
    if (lid_of_t) U_lid = lid_of_t(time + 0.5 * h);
    rhs_t = time + 0.5 * h;
    for (int c = 0; c < 3; c++) {
      const size_t n = csize(c);
      if (skip_convection) std::fill(work.begin(), work.begin() + n, 0.0);
      else compute_convection(c, work.data());
      finish_rhs(c, work.data());
      std::copy(work.data(), work.data() + n, bufA);
      fftw_execute_r2r(fwd[c], bufA, sG2h[c]);
    }
    /* final combinations */
    for (int c = 0; c < 3; c++) {
      const size_t n = csize(c);
      double* uc = comp_int(c);
      const double* Uc = sUh[c];
      const double* G1c = sG1h[c];
      const double* G2c = sG2h[c];
      if (scheme == LAWSON) {
        spectral_sep(c, 1, [&](size_t i, double e) {
          bufB[i] = e * (e * Uc[i] + h * G2c[i]);
        });
      } else if (scheme == ETD2) {
        const double* a1 = phi[c][1].data();
        const double* a2 = phi[c][2].data();
        spectral_sep(c, 2, [&](size_t i, double e) {
          bufB[i] = e * Uc[i] + h * (a1[i] * G1c[i] + a2[i] * G2c[i]);
        });
      } else {
        const double* p1 = phi[c][1].data();
        spectral_sep(c, 2, [&](size_t i, double e) {
          bufB[i] = e * Uc[i] + h * p1[i] * G2c[i];
        });
      }
      fftw_execute_r2r(inv[c], bufB, bufA);
      for (size_t i = 0; i < n; i++) uc[i] = bufA[i] * inv_norm[c];
      sync_comp(c);
    }
  }

 private:
  void project(bool update_pressure) {
    const size_t np = (size_t)nx * ny * nz;
    compute_divergence(pdiv.data());
    for (size_t i = 0; i < np; i++) bufA[i] = pdiv[i] / dt;
    fftw_execute_r2r(pfwd, bufA, bufB);
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < ny; j++)
        for (int k = 0; k < nz; k++) {
          size_t idx = ((size_t)i * ny + j) * nz + k;
          if (i == 0 && j == 0 && k == 0) bufB[0] = 0.0;
          else bufB[idx] /= (plam[0][i] + plam[1][j] + plam[2][k]);
        }
    fftw_execute_r2r(pinv, bufB, bufA);
    const double pn = 1.0 / (8.0 * nx * ny * nz);
    for (size_t i = 0; i < np; i++) pcorr[i] = bufA[i] * pn;
    apply_gradient(pcorr.data(), -dt);
    if (update_pressure)
      for (size_t i = 0; i < np; i++) p_full[i] += pcorr[i];
    for (int c = 0; c < 3; c++) sync_comp(c);
  }

  fftw_plan fwd[3] = {nullptr, nullptr, nullptr};
  fftw_plan inv[3] = {nullptr, nullptr, nullptr};
  fftw_plan pfwd = nullptr, pinv = nullptr;
  double* bufA = nullptr;
  double* bufB = nullptr;
  double* Uh = nullptr;
  double* G1h = nullptr;
  double* G2h = nullptr;
  double* sUh[3] = {nullptr, nullptr, nullptr};    /* sync_stages buffers */
  double* sG1h[3] = {nullptr, nullptr, nullptr};
  double* sG2h[3] = {nullptr, nullptr, nullptr};
  std::vector<double> work, pdiv, pcorr, forcing[3];
  std::vector<double> lam[3][3];     /* 1D eigenvalues, velocity c, dir d */
  std::vector<double> ehalf[3][3];   /* exp(h/2 nu lam) */
  std::vector<double> efull[3][3];   /* exp(h nu lam) */
  std::vector<double> plam[3];       /* pressure eigenvalues */
  std::vector<double> phi[3][3];     /* per-component 3D phi arrays (not LAWSON) */
  double inv_norm[3] = {1, 1, 1};

  size_t csize(int c) const { return (size_t)ni[c] * nj[c] * nk[c]; }
  double* comp_int(int c) {
    return c == 0 ? u_int.data() : c == 1 ? v_int.data() : w_int.data();
  }

  void release() {
    for (int c = 0; c < 3; c++) {
      if (fwd[c]) fftw_destroy_plan(fwd[c]);
      if (inv[c]) fftw_destroy_plan(inv[c]);
      fwd[c] = inv[c] = nullptr;
    }
    if (pfwd) fftw_destroy_plan(pfwd);
    if (pinv) fftw_destroy_plan(pinv);
    pfwd = pinv = nullptr;
    for (double** b : {&bufA, &bufB, &Uh, &G1h, &G2h})
      if (*b) { fftw_free(*b); *b = nullptr; }
    for (int c = 0; c < 3; c++)
      for (double** b : {&sUh[c], &sG1h[c], &sG2h[c]})
        if (*b) { fftw_free(*b); *b = nullptr; }
  }

  static double phi1(double z) {
    if (std::fabs(z) < 1e-5) return 1.0 + z * (0.5 + z / 6.0);
    return std::expm1(z) / z;
  }
  static double phi2(double z) {
    if (std::fabs(z) < 0.2) {        /* sum_k z^k/(k+2)!, 14 terms */
      double term = 0.5, s = 0.5;
      for (int k = 1; k < 14; k++) { term *= z / (k + 2); s += term; }
      return s;
    }
    return (std::expm1(z) - z) / (z * z);
  }

  void setup() {
    release();
    const int n[3] = {nx, ny, nz};
    const double hs[3] = {dx, dy, dz};
    unsigned flags = FFTW_MEASURE;
    if (const char* e = std::getenv("DLRA_FFTW_PLAN")) {
      std::string s = e;
      if (s == "estimate") flags = FFTW_ESTIMATE;
      else if (s == "patient") flags = FFTW_PATIENT;
    }
    size_t maxsz = (size_t)nx * ny * nz;
    for (int c = 0; c < 3; c++) maxsz = std::max(maxsz, csize(c));
    for (double** b : {&bufA, &bufB, &Uh, &G1h, &G2h}) {
      *b = static_cast<double*>(fftw_malloc(maxsz * sizeof(double)));
      if (!*b) { fprintf(stderr, "fom_fft: fftw_malloc failed\n"); std::abort(); }
    }
    work.assign(maxsz, 0.0);
    pdiv.assign((size_t)nx * ny * nz, 0.0);
    pcorr.assign((size_t)nx * ny * nz, 0.0);

    auto t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < 3; c++) {
      const int dc[3] = {ni[c], nj[c], nk[c]};
      int kf[3], kb[3];
      double norm = 1.0;
      for (int d = 0; d < 3; d++) {
        kf[d] = (d == c) ? FFTW_RODFT00 : FFTW_RODFT10;
        kb[d] = (d == c) ? FFTW_RODFT00 : FFTW_RODFT01;
        norm *= 2.0 * n[d];
        lam[c][d].resize(dc[d]);
        ehalf[c][d].resize(dc[d]);
        efull[c][d].resize(dc[d]);
        for (int k = 0; k < dc[d]; k++) {
          lam[c][d][k] = 2.0 * (std::cos(M_PI * (k + 1) / n[d]) - 1.0) / (hs[d] * hs[d]);
          ehalf[c][d][k] = std::exp(0.5 * dt * nu * lam[c][d][k]);
          efull[c][d][k] = std::exp(dt * nu * lam[c][d][k]);
        }
      }
      inv_norm[c] = 1.0 / norm;
      fwd[c] = fftw_plan_r2r_3d(dc[0], dc[1], dc[2], bufA, bufB, (fftw_r2r_kind)kf[0], (fftw_r2r_kind)kf[1], (fftw_r2r_kind)kf[2], flags);
      inv[c] = fftw_plan_r2r_3d(dc[0], dc[1], dc[2], bufB, bufA, (fftw_r2r_kind)kb[0], (fftw_r2r_kind)kb[1], (fftw_r2r_kind)kb[2], flags);
      if (!fwd[c] || !inv[c]) { fprintf(stderr, "fom_fft: planning failed\n"); std::abort(); }
    }
    for (int d = 0; d < 3; d++) {
      plam[d].resize(n[d]);
      for (int k = 0; k < n[d]; k++)
        plam[d][k] = 2.0 * (std::cos(M_PI * k / n[d]) - 1.0) / (hs[d] * hs[d]);
    }
    pfwd = fftw_plan_r2r_3d(nx, ny, nz, bufA, bufB, FFTW_REDFT10, FFTW_REDFT10,
                            FFTW_REDFT10, flags);
    pinv = fftw_plan_r2r_3d(nx, ny, nz, bufB, bufA, FFTW_REDFT01, FFTW_REDFT01,
                            FFTW_REDFT01, flags);
    if (!pfwd || !pinv) { fprintf(stderr, "fom_fft: planning failed\n"); std::abort(); }
    plan_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    /* phi arrays in the eigenbasis: [0] phi1(z/2), then ETD2: [1] phi1(z) -
     * 2 phi2(z), [2] 2 phi2(z); EXP_MIDPOINT: [1] phi1(z); z = h nu sum lam. */
    for (int c = 0; c < 3; c++)
      for (int s = 0; s < 3; s++) phi[c][s].clear();
    if (scheme != LAWSON) {
      for (int c = 0; c < 3; c++) {
        const size_t sz = csize(c);
        phi[c][0].resize(sz);
        phi[c][1].resize(sz);
        if (scheme == ETD2) phi[c][2].resize(sz);
        size_t idx = 0;
        for (int i = 0; i < ni[c]; i++)
          for (int j = 0; j < nj[c]; j++)
            for (int k = 0; k < nk[c]; k++, idx++) {
              double z = dt * nu * (lam[c][0][i] + lam[c][1][j] + lam[c][2][k]);
              phi[c][0][idx] = phi1(0.5 * z);
              if (scheme == ETD2) {
                double p2 = phi2(z);
                phi[c][1][idx] = phi1(z) - 2.0 * p2;
                phi[c][2][idx] = 2.0 * p2;
              } else {
                phi[c][1][idx] = phi1(z);
              }
            }
      }
    }
    for (int c = 0; c < 3; c++) forcing[c].assign(incremental ? csize(c) : 0, 0.0);
  }

  /* f(i, e): loop over component c's spectral index with the separable
   * exponential e = prod_d E_d[k_d], E = ehalf (which=1) or efull (which=2). */
  template <class F>
  void spectral_sep(int c, int which, F f) const {
    const auto& E = (which == 1) ? ehalf[c] : efull[c];
    size_t idx = 0;
    for (int i = 0; i < ni[c]; i++) {
      const double ei = E[0][i];
      for (int j = 0; j < nj[c]; j++) {
        const double eij = ei * E[1][j];
        for (int k = 0; k < nk[c]; k++, idx++) f(idx, eij * E[2][k]);
      }
    }
  }

  /* G = -conv (+ lid forcing on u) (+ -grad p^n when incremental)
   * (+ the body forcing at the stage time rhs_t) */
  void finish_rhs(int c, double* G) {
    const size_t n = csize(c);
    for (size_t i = 0; i < n; i++) G[i] = -G[i];
    if (c == 0) add_lid_forcing_u(G);
    if (incremental)
      for (size_t i = 0; i < n; i++) G[i] += forcing[c][i];
    if (forcing_of_t) forcing_of_t(c, rhs_t, G);
  }
  double rhs_t = 0.0;   /* stage time of the right-hand side being built */

  void pressure_forcing() {
    for (int c = 0; c < 3; c++) std::fill(forcing[c].begin(), forcing[c].end(), 0.0);
    /* u += s * grad p on the interior faces, written into forcing with s = -1 */
    for (int i = 0; i < ni[0]; i++)
      for (int j = 0; j < nj[0]; j++)
        for (int k = 0; k < nk[0]; k++)
          forcing[0][((size_t)i * nj[0] + j) * nk[0] + k] =
              -(p_full[((size_t)(i+1) * ny + j) * nz + k] - p_full[((size_t)i * ny + j) * nz + k]) / dx;
    for (int i = 0; i < ni[1]; i++)
      for (int j = 0; j < nj[1]; j++)
        for (int k = 0; k < nk[1]; k++)
          forcing[1][((size_t)i * nj[1] + j) * nk[1] + k] =
              -(p_full[((size_t)i * ny + j+1) * nz + k] - p_full[((size_t)i * ny + j) * nz + k]) / dy;
    for (int i = 0; i < ni[2]; i++)
      for (int j = 0; j < nj[2]; j++)
        for (int k = 0; k < nk[2]; k++)
          forcing[2][((size_t)i * nj[2] + j) * nk[2] + k] =
              -(p_full[((size_t)i * ny + j) * nz + k+1] - p_full[((size_t)i * ny + j) * nz + k]) / dz;
  }

  /* u_c += s * d_c p on the interior faces (the FOM's correction loops). */
  void apply_gradient(const double* p, double s) {
    for (int i = 0; i < ni[0]; i++)
      for (int j = 0; j < nj[0]; j++)
        for (int k = 0; k < nk[0]; k++)
          u_int[((size_t)i * nj[0] + j) * nk[0] + k] +=
              s * ((p[((size_t)(i+1) * ny + j) * nz + k] - p[((size_t)i * ny + j) * nz + k]) / dx);
    for (int i = 0; i < ni[1]; i++)
      for (int j = 0; j < nj[1]; j++)
        for (int k = 0; k < nk[1]; k++)
          v_int[((size_t)i * nj[1] + j) * nk[1] + k] +=
              s * ((p[((size_t)i * ny + j+1) * nz + k] - p[((size_t)i * ny + j) * nz + k]) / dy);
    for (int i = 0; i < ni[2]; i++)
      for (int j = 0; j < nj[2]; j++)
        for (int k = 0; k < nk[2]; k++)
          w_int[((size_t)i * nj[2] + j) * nk[2] + k] +=
              s * ((p[((size_t)i * ny + j) * nz + k+1] - p[((size_t)i * ny + j) * nz + k]) / dz);
  }

  /* Copy component c's interior into its full staggered array (walls stay 0). */
  void sync_comp(int c) {
    if (c == 0) {
      for (int i = 0; i < ni[0]; i++)
        for (int j = 0; j < nj[0]; j++)
          std::copy(&u_int[((size_t)i * nj[0] + j) * nk[0]],
                    &u_int[((size_t)i * nj[0] + j) * nk[0]] + nk[0],
                    &u_full[((size_t)(i+1) * ny + j) * nz]);
    } else if (c == 1) {
      for (int i = 0; i < ni[1]; i++)
        for (int j = 0; j < nj[1]; j++)
          std::copy(&v_int[((size_t)i * nj[1] + j) * nk[1]],
                    &v_int[((size_t)i * nj[1] + j) * nk[1]] + nk[1],
                    &v_full[((size_t)i * (ny+1) + j+1) * nz]);
    } else {
      for (int i = 0; i < ni[2]; i++)
        for (int j = 0; j < nj[2]; j++)
          std::copy(&w_int[((size_t)i * nj[2] + j) * nk[2]],
                    &w_int[((size_t)i * nj[2] + j) * nk[2]] + nk[2],
                    &w_full[((size_t)i * ny + j) * (nz+1) + 1]);
    }
  }
};

/* Spectral interpolation of MAC velocity component c between cavity grids
 * of Ns and Nd cells per direction (same domain [0,1]^3).  The component is
 * a triple sine series in the eigenbasis of its ghost-cell Laplacian --
 * sin(pi m x) sampled on the interior faces (DST-I) along its own direction,
 * on the cell centres (DST-II) along the others -- whose coefficients are
 * read off on the source grid, truncated or zero-padded to the target modes,
 * and summed on the target grid.  Ns == Nd reproduces the input to
 * round-off.  src / dst are the interior arrays (FOMSolver::u_int layout). */
inline void mac_interpolate_component(int c, int Ns, const double* src, int Nd, double* dst) {
  int ds[3], dd[3], kf[3], kb[3];
  for (int d = 0; d < 3; d++) {
    ds[d] = Ns - (d == c ? 1 : 0);
    dd[d] = Nd - (d == c ? 1 : 0);
    kf[d] = (d == c) ? FFTW_RODFT00 : FFTW_RODFT10;
    kb[d] = (d == c) ? FFTW_RODFT00 : FFTW_RODFT01;
  }
  const size_t ns = (size_t)ds[0] * ds[1] * ds[2], nd = (size_t)dd[0] * dd[1] * dd[2];
  double* a = static_cast<double*>(fftw_malloc(ns * sizeof(double)));
  double* A = static_cast<double*>(fftw_malloc(ns * sizeof(double)));
  double* b = static_cast<double*>(fftw_malloc(nd * sizeof(double)));
  double* B = static_cast<double*>(fftw_malloc(nd * sizeof(double)));
  fftw_plan pf = fftw_plan_r2r_3d(ds[0], ds[1], ds[2], a, A, (fftw_r2r_kind)kf[0], (fftw_r2r_kind)kf[1], (fftw_r2r_kind)kf[2], FFTW_ESTIMATE);
  fftw_plan pb = fftw_plan_r2r_3d(dd[0], dd[1], dd[2], B, b, (fftw_r2r_kind)kb[0], (fftw_r2r_kind)kb[1], (fftw_r2r_kind)kb[2], FFTW_ESTIMATE);
  std::copy(src, src + ns, a);
  fftw_execute_r2r(pf, a, A);
  /* per direction: coefficient of sin(pi m x), m = k+1, from the source
   * transform (1/Ns; the DST-II top mode m = Ns has 1/(2 Ns)), times the
   * target inverse's input scale (1/2; the DST-II top mode m = Nd has 1) */
  std::vector<double> f[3];
  for (int d = 0; d < 3; d++) {
    f[d].assign(dd[d], 0.0);
    for (int k = 0; k < std::min(ds[d], dd[d]); k++) {
      const int m = k + 1;
      double from = 1.0 / Ns, to = 0.5;
      if (d != c && m == Ns) from = 0.5 / Ns;
      if (d != c && m == Nd) to = 1.0;
      f[d][k] = from * to;
    }
  }
  std::fill(B, B + nd, 0.0);
  const int k0 = std::min(ds[0], dd[0]), k1 = std::min(ds[1], dd[1]), k2 = std::min(ds[2], dd[2]);
  for (int i = 0; i < k0; i++)
    for (int j = 0; j < k1; j++)
      for (int k = 0; k < k2; k++)
        B[((size_t)i * dd[1] + j) * dd[2] + k] =
            A[((size_t)i * ds[1] + j) * ds[2] + k] * f[0][i] * f[1][j] * f[2][k];
  fftw_execute_r2r(pb, B, b);
  std::copy(b, b + nd, dst);
  fftw_destroy_plan(pf);
  fftw_destroy_plan(pb);
  for (double* q : {a, A, b, B}) fftw_free(q);
}
