#ifndef DLRA_ADAPTIVE_H
#define DLRA_ADAPTIVE_H

/*============================================================================
 * EARLIER rank-adaptive steppers (before 2026-12-02), kept for comparison:
 * the default rank-adaptive step is DLRAMomentum::step_simple_tucker_adaptive
 * (dlra_ns.h) -- the fixed-rank step with the energy rounding, convection at
 * points and fibres -- and DLRAHeat::step_heat_adaptive for the scalar.  The
 * functions below sample DEIM slices and apply Krylov phi-functions; they
 * are reached through DLRA_ADAPT_STEPPER=lawson (heat) and the momentum-only
 * study modes of benchmark_dlra.
 *
 * Rank-adaptive PERK2-strict-DEIM step.
 *
 * Energy-based (Frobenius-norm) truncation: keep modes until discarded
 * energy < tol²; rank constrained to [r_min, r_max].  V-DEIM intermediates
 * flow at rank ≤ 2r per mode (Eq. 34 of arXiv:2510.19518); the
 * truncate_adaptive_energy at Y_half / Y_new is the only HOSVD step.
 *
 * Recommended entry point: step_momentum_adaptive (delegates to
 * step_momentum_D_energy).
 *============================================================================*/

#include "perk_integrator.h"
#include "dlra_ns.h"
#include <array>
#include <vector>


TuckerTensor3D step_perk2_adaptive_Tr_energy(
    PERKIntegrator& perk,
    const TuckerTensor3D& Y,
    std::function<void(const TuckerTensor3D&,
                       int mode, int idx, double* slice)> eval_G_slice,
    double dt,
    double tol,
    int r_min = 1,
    int r_max = 0,
    int krylov_m = 5) {

  /* V-DEIM rank ≤ 2r per mode (Eq. 34, arXiv:2510.19518).  Keep that natural
   * rank through projection / φ / diff; truncate only at the final
   * combined-state energy-adaptive HOSVD (Y_half, Y_new). */
  const int yr0 = Y.r[0], yr1 = Y.r[1], yr2 = Y.r[2];
  const int pr0 = 2 * yr0,  pr1 = 2 * yr1,  pr2 = 2 * yr2;

  auto slice_cb_1 = [&](int mode, int idx, double* sl) {
    eval_G_slice(Y, mode, idx, sl);
  };
  perk.update_projector(Y);
  TuckerTensor3D G1 = perk.project_dispatch(
      Y, slice_cb_1, pr0, pr1, pr2);
  /* Exact source (PERKIntegrator::source_at): b_i joins G_i unprojected
   * (projected at the stage value under DLRA_SOURCE_PROJ=orthogonal), so the
   * strict weights apply to it as to G_i; one more rank per mode for b. */
  TuckerTensor3D B1, B2;
  const bool has_src = perk.stage_source_at(0, Y, B1);
  const int e = has_src ? 1 : 0;
  if (has_src) PERKIntegrator::add_source(G1, B1);
  KrylovPhiApplicator krylov_G1;
  krylov_G1.build(perk.D2s(), G1, krylov_m);
  TuckerTensor3D expHalfY = perk.apply_exp(Y, true);
  TuckerTensor3D phi1HalfG1 = krylov_G1.apply_phi(
      0.5 * dt * perk.nu_store, G1, 1, pr0 + e, pr1 + e, pr2 + e);
  phi1HalfG1.scale(0.5 * dt);
  TuckerTensor3D Y_half = expHalfY.add(phi1HalfG1);
  Y_half = Y_half.truncate_adaptive_energy(tol, r_min, r_max);

  const int yr0h = Y_half.r[0], yr1h = Y_half.r[1], yr2h = Y_half.r[2];
  const int pr0h = 2 * yr0h, pr1h = 2 * yr1h, pr2h = 2 * yr2h;

  auto slice_cb_2 = [&](int mode, int idx, double* sl) {
    eval_G_slice(Y_half, mode, idx, sl);
  };
  perk.update_projector(Y_half);
  TuckerTensor3D G2 = perk.project_dispatch(
      Y_half, slice_cb_2, pr0h, pr1h, pr2h);
  if (has_src) { perk.stage_source_at(1, Y_half, B2); PERKIntegrator::add_source(G2, B2); }
  TuckerTensor3D expFullY = perk.apply_exp(Y, false);
  TuckerTensor3D phi1FullG1 = krylov_G1.apply_phi(
      dt * perk.nu_store, G1, 1, pr0 + e, pr1 + e, pr2 + e);
  phi1FullG1.scale(dt);
  TuckerTensor3D diff = G2.add(G1.scaled(-1.0));
  /* G_2 − G_1 has natural rank ≤ 2(yr+yrh); keep at 2·max(yr,yrh) so the
   * diff-Krylov stays in the same scale as G_1, G_2 individually. */
  const int dr0 = 2 * std::max(yr0, yr0h) + e;
  const int dr1 = 2 * std::max(yr1, yr1h) + e;
  const int dr2 = 2 * std::max(yr2, yr2h) + e;
  diff = diff.truncate(dr0, dr1, dr2);
  KrylovPhiApplicator krylov_diff;
  krylov_diff.build(perk.D2s(), diff, krylov_m);
  TuckerTensor3D phi2FullDiff = krylov_diff.apply_phi(
      dt * perk.nu_store, diff, 2, dr0, dr1, dr2);
  phi2FullDiff.scale(dt / 0.5);
  TuckerTensor3D result = expFullY.add(phi1FullG1);
  result = result.add(phi2FullDiff);
  return result.truncate_adaptive_energy(tol, r_min, r_max);
}

void step_momentum_D_energy(DLRAMomentum& dlra, double tol, int r_min = 1,
                             int r_max = 0, int krylov_m = 5) {
  dlra.install_lid_source();
  for (int comp = 0; comp < 3; comp++) {
    auto eval_slice = [&](const TuckerTensor3D& Yc,
                          int mode, int idx, double* sl) {
      TuckerTensor3D Y_temp[3] = {dlra.Y[0], dlra.Y[1], dlra.Y[2]};
      Y_temp[comp] = Yc;
      if (comp == 0) dlra.eval_convection_slice_u(Y_temp, mode, idx, sl);
      else if (comp == 1) dlra.eval_convection_slice_v(Y_temp, mode, idx, sl);
      else dlra.eval_convection_slice_w(Y_temp, mode, idx, sl);
    };
    dlra.Y[comp] = step_perk2_adaptive_Tr_energy(
        dlra.perk[comp], dlra.Y[comp], eval_slice, dlra.dt,
        tol, r_min, r_max, krylov_m);
  }
  dlra.time += dlra.dt;
  dlra.step_count++;
}

/*==========================================================================
 * RECOMMENDED API: Rank-adaptive DLRA with energy-based truncation.
 *
 * step_momentum_adaptive: one adaptive time step (PERK2-strict-DEIM).
 * init_adaptive: initialize solver with norm-based auto-detect for IC.
 *
 * Default r_min=2, r_max=32. These should be adapted for each problem:
 *   - r_min: minimum rank per mode (set ≥ 1, typically 2-4)
 *   - r_max: maximum rank per mode (cost scales as O(n·(m·r)³) in Krylov)
 *==========================================================================*/
void step_momentum_adaptive(DLRAMomentum& dlra, double tol,
                            int r_min = 2, int r_max = 32, int krylov_m = 5) {
  static bool warned = false;
  if (!warned) {
    printf("  NOTE: Rank-adaptive DLRA with energy-based truncation.\n");
    printf("    tol=%.1e, r_min=%d, r_max=%d. Adapt these for your problem.\n",
           tol, r_min, r_max);
    warned = true;
  }
  step_momentum_D_energy(dlra, tol, r_min, r_max, krylov_m);
}

void init_adaptive(DLRAMomentum& dlra,
                   int nx, int ny, int nz,
                   double dx, double dy, double dz,
                   double nu, double dt, double tol,
                   double U_lid = 1.0, int r_min = 2, int r_max = 32,
                   int krylov_m = 5) {
  /* Initialize at r_max to capture all available structure */
  dlra.init(nx, ny, nz, dx, dy, dz, nu, dt, r_max, r_max, r_max, U_lid);
  dlra.use_phi_functions = true;
  dlra.krylov_depth = krylov_m;

  /* Norm-based auto-detect: if IC is near-zero, truncate to r_min.
     Otherwise, use energy-based truncation to find optimal rank. */
  double norm_threshold = 1e-4;
  for (int c = 0; c < 3; c++) {
    if (dlra.Y[c].frobenius_norm() < norm_threshold)
      dlra.Y[c] = dlra.Y[c].truncate(r_min, r_min, r_min);
    else
      dlra.Y[c] = dlra.Y[c].truncate_adaptive_energy(tol, r_min, r_max);
  }
}

/*--------------------------------------------------------------------------
 * Rank record + helper
 *--------------------------------------------------------------------------*/
struct RankRecord {
  int step;
  double time;
  std::array<int,3> r_u, r_v, r_w;
};

RankRecord get_rank_record(const DLRAMomentum& dlra) {
  RankRecord rec;
  rec.step = dlra.step_count;
  rec.time = dlra.time;
  for (int k = 0; k < 3; k++) {
    rec.r_u[k] = dlra.Y[0].r[k];
    rec.r_v[k] = dlra.Y[1].r[k];
    rec.r_w[k] = dlra.Y[2].r[k];
  }
  return rec;
}


#endif /* DLRA_ADAPTIVE_H */
