/*============================================================================
 * deim.h — DEIM / QDEIM Index Selection + interpolatory tangent projector
 *============================================================================
 *
 * Provides:
 *   - QDEIM (pivoted QR on U^T) for index selection
 *   - Oblique interpolatory tangent-space projector via V-DEIM Algorithm 2
 *     (Eq. 34 of arXiv:2510.19518), rank ≤ 2r per mode by construction
 *   - Caching of DEIM indices and Y.core across time steps
 *============================================================================*/
#ifndef DEIM_H
#define DEIM_H

#include "tucker.h"
#include <vector>
#include <algorithm>
#include <functional>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>

/*============================================================================
 * DLRA per-substep timing + adaptive projector counters.
 *
 *  - 3r-aug profiling fields (aug_*): fine-grained breakdown of
 *    `project_tucker_augmented` internals.  Each AS call (or 3r-aug call)
 *    invokes 3 assemble_mode_projection's; these fields aggregate across calls.
 *  - Adaptive counters (n_steps_*, n_adaptive_flips): only meaningful when
 *    projector_kind == Adaptive.  Track which branch the σ-ratio rule
 *    picked at each step.
 *
 * Accumulates nanoseconds (and counts) into a static singleton.  Reset
 * between runs from the benchmark; print at the end.
 *============================================================================*/
struct DlraTimings {
  /* 3r-augmented projector substep breakdown. */
  uint64_t aug_slice_copy  = 0;  /* rearrange F into 3D tensor for HOSVD */
  uint64_t aug_F_dgemm     = 0;  /* F = interp · raw_slices */
  uint64_t aug_hosvd       = 0;  /* hosvd_skip_mode total */
  uint64_t aug_qr_uaug     = 0;  /* QR for U_aug construction (3 modes) */
  uint64_t aug_proj_mats   = 0;  /* A, B, D, E projection matrices */
  uint64_t aug_ie_accum    = 0;  /* 7-term IE accumulator */
  uint64_t aug_final_trunc = 0;  /* result.truncate at end */

  /* Adaptive projector counters. */
  uint64_t n_steps_vdeim    = 0;  /* steps adaptive picked V-DEIM */
  uint64_t n_steps_3r_aug   = 0;  /* steps adaptive picked 3r-aug */
  uint64_t n_adaptive_flips = 0;  /* count of projector switches */

  void reset() { *this = DlraTimings{}; }
};

inline DlraTimings& g_dlra_timings() {
  static DlraTimings t;
  return t;
}

/*============================================================================
 * Runtime selector for the Tucker tangent projector.
 *
 *   VDeim2r      — Carrel-Kressner-Lam-Vandereycken 2025 oblique interpolatory,
 *                  range = T_Y M_r exactly, rank ≤ 2r per mode.
 *   Augmented3r  — Pre-arXiv inclusion-exclusion, range in superspace of T_Y M_r
 *                  (contains T_Y^⊥ component), rank ≤ 3r per mode.
 *   Orthogonal2r — Koch-Lubich 2010 (Thm 2.2) Dirac-Frenkel orthogonal projector,
 *                  range = T_Y M_r exactly (L²-optimal), rank ≤ 2r per mode.
 *   Adaptive     — Rank-based selector between VDeim2r and Augmented3r driven
 *                  by σ_min/σ_max of Y.core's mode unfoldings.  Decision made
 *                  per step (locked across PERK2 stages), per component.
 *                  Hysteresis on the σ-ratio criterion; thresholds set on
 *                  PERKIntegrator.  Dispatch routes to the effective kind
 *                  via PERKIntegrator::adaptive_effective_kind.
 *   OrthogonalDense — the exact Dirac-Frenkel projector applied to the DENSE
 *                  field, assembled from all mode-0 slices of the callback
 *                  (project_tucker_orthogonal_dense).  Orthogonal2r above
 *                  still samples Z at the DEIM fibers; this one does not.
 *                  O(n³) per call: verification only (the orthogonal arms of
 *                  perk_perf), never selected by a production path.
 *============================================================================*/
enum class ProjectorKind {
  VDeim2r = 0,
  Augmented3r = 1,
  Orthogonal2r = 2,
  Adaptive = 3,
  OrthogonalDense = 4,
};

/*============================================================================
 * QDEIM: select interpolation indices via column-pivoted QR on U^T
 *
 * Given U in R^{n x r}, compute QR with column pivoting on U^T:
 *   U^T * P = Q * R
 * The first r pivot columns give the DEIM indices.
 *============================================================================*/
class QDEIM {
 public:
  std::vector<int> indices; /* r interpolation indices (0-based) */
  int r;                    /* number of indices = rank */

  QDEIM() : r(0) {}

  /* Compute DEIM indices from factor U (n x r) */
  void compute(const DenseMat& U) {
    r = U.cols;
    int n = U.rows;

    /* Form U^T (r x n) and do pivoted QR */
    DenseMat Ut(r, n);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < r; j++)
        Ut(j, i) = U(i, j);

    DenseMat Q, R;
    std::vector<int> piv;
    Ut.pivoted_qr(Q, R, piv);

    /* First r pivot indices */
    indices.resize(r);
    for (int i = 0; i < r; i++)
      indices[i] = piv[i];
  }
};

/*============================================================================
 * Oblique Tucker Projector
 *
 * For Y = C x_1 U0 x_2 U1 x_3 U2, the oblique interpolatory projection of
 * Z onto T_Y M_r is computed via V-DEIM Algorithm 2 (Eq. 34 of Carrel,
 * Kressner, Lam & Vandereycken 2025, arXiv:2510.19518):
 *
 *   P_Y^∠[Z] = P̄^∠(Y)[Z] + sum_k P_k^∠(Y)[Z]
 *
 * where P̄^∠ is the all-modes oblique core projection and P_k^∠ is the
 * perpendicular component on mode k.  Output Tucker has multilinear rank
 * ≤ 2r per mode by construction.
 *
 * Only requires Z at DEIM-selected slices.
 *============================================================================*/
class ObliqueTuckerProjector {
 public:
  QDEIM deim[3];        /* DEIM indices per mode */
  DenseMat interp[3];   /* (S_k^T U_k)^{-1}, size r_k x r_k */
  DenseMat factor[3];   /* U_k, saved reference */
  /* Projected source (PERKIntegrator::project_source, DLRA_SOURCE_PROJ=
   * orthogonal; an ablation, off by default, 2026-12-11): when
   * set, vdeim_assemble adds the orthogonal tangent projection at Y of this
   * Tucker tensor to the interpolated convection, in the same tangent
   * representation -- the core block and the blocks Phi_k Q_k^T -- so that
   * P_I[G] + P_O[b] keeps multilinear rank <= 2r and needs no truncation.
   * Set and cleared by the caller around one projection; extra_source_used
   * reports that an assembly took it. */
  mutable const TuckerTensor3D* extra_source = nullptr;
  mutable bool extra_source_used = false;
  int n[3], r[3];
  /* Index-freeze diagnostic (review M8, 2026-10-04), env DLRA_DEIM_FREEZE=1:
   * the QDEIM rows of the first build and the row-space selection of the
   * first projection are kept for the rest of the run, while the factors,
   * cores and both inverses keep being recomputed.  Off: unchanged. */
  bool freeze_idx = std::getenv("DLRA_DEIM_FREEZE") != nullptr;
  bool frozen_U = false;
  std::vector<int> frozen_idx[3];
  mutable std::vector<int> frozen_pV[3];
  /* Selection hysteresis (review M8, 2026-10-04), env DLRA_DEIM_HYST=theta>1:
   * a fresh QDEIM selection (rows or row-space pairs) replaces the previous
   * one only when the previous one's inverse has become more than theta times
   * the fresh one's in the spectral norm; the factors and both inverses are
   * still recomputed.  Off (unset or <= 1): unchanged. */
  double hyst = std::getenv("DLRA_DEIM_HYST") ? std::atof(std::getenv("DLRA_DEIM_HYST")) : 0.0;
  std::vector<int> hyst_idx[3];
  mutable std::vector<int> hyst_pV[3];
  static double inv_rows_norm(const DenseMat& A, const std::vector<int>& rows) {
    DenseMat M((int)rows.size(), A.cols);
    for (int j = 0; j < A.cols; j++)
      for (int i = 0; i < (int)rows.size(); i++) M(i, j) = A(rows[i], j);
    std::vector<double> sv = M.singular_values();
    return (sv.empty() || !(sv.back() > 0.0)) ? INFINITY : 1.0 / sv.back();
  }

  ObliqueTuckerProjector() {}

  /*------------------------------------------------------------------------
   * Build projector from Tucker factors.
   *
   * Recomputes DEIM indices and interpolation matrices from scratch.
   * Called every step from update_projector() — the canonical PERK-DEIM
   * algorithm projects each stage's RHS onto the current Y's tangent
   * space; there is no cross-step caching.
   *----------------------------------------------------------------------*/
  void build(const DenseMat U_factors[3]) {
    for (int mode = 0; mode < 3; mode++) {
      factor[mode] = U_factors[mode];
      n[mode] = U_factors[mode].rows;
      r[mode] = U_factors[mode].cols;

      /* Compute DEIM indices (or reuse the frozen ones) */
      if (freeze_idx && frozen_U && (int)frozen_idx[mode].size() == r[mode]) {
        deim[mode].indices = frozen_idx[mode];
        deim[mode].r = r[mode];
      } else {
        deim[mode].compute(U_factors[mode]);
        if (freeze_idx) frozen_idx[mode] = deim[mode].indices;
      }
      if (hyst > 1.0) {
        if ((int)hyst_idx[mode].size() == r[mode] && hyst_idx[mode] != deim[mode].indices &&
            inv_rows_norm(U_factors[mode], hyst_idx[mode])
              <= hyst * inv_rows_norm(U_factors[mode], deim[mode].indices))
          deim[mode].indices = hyst_idx[mode];
        hyst_idx[mode] = deim[mode].indices;
      }

      /* Build interpolation matrix: inv(S^T U) */
      DenseMat SU(r[mode], r[mode]);
      for (int j = 0; j < r[mode]; j++)
        for (int i = 0; i < r[mode]; i++)
          SU(i, j) = U_factors[mode](deim[mode].indices[i], j);

      /* interp = inv(SU) */
      interp[mode].resize(r[mode], r[mode]);
      interp[mode].set_identity();
      SU.lu_solve(interp[mode]);
    }
    if (freeze_idx) frozen_U = true;
  }

  /*------------------------------------------------------------------------
   * Project a Tucker tensor through single-mode DEIM projector.
   *
   * P_mode(T) replaces T's mode-`mode` factor with:
   *   U_mode · inv_mode · S_mode^T · T.U[mode]
   *
   * This is rank-preserving: output has same Tucker ranks as input.
   * Cost: O(n_mode · r_mode · r_T) — no n³ operations.
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_mode_tucker(const TuckerTensor3D& T,
                                      int mode) const {
    TuckerTensor3D result = T;
    int rm = r[mode];
    int rt = T.r[mode];

    /* S^T · T.U[mode]: extract DEIM rows → rm × rt */
    DenseMat StU(rm, rt);
    for (int i = 0; i < rm; i++)
      for (int j = 0; j < rt; j++)
        StU(i, j) = T.U[mode](deim[mode].indices[i], j);

    /* inv · StU: rm × rt */
    DenseMat inv_StU;
    DenseMat::gemm(interp[mode], StU, inv_StU);

    /* U_mode · inv_StU: n_mode × rt */
    DenseMat new_factor;
    DenseMat::gemm(factor[mode], inv_StU, new_factor);

    result.U[mode] = new_factor;
    return result;
  }

  /*------------------------------------------------------------------------
   * Full oblique tangent-space projection of a Tucker tensor.
   *
   * Applies the inclusion-exclusion projection entirely in Tucker
   * arithmetic using mode-factor replacements. No n³ operations.
   *
   * Cost: O(n · r² + r³) — dominated by Tucker add/truncate.
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_tucker_tensor(const TuckerTensor3D& T,
                                        int tr0, int tr1, int tr2) const {
    TuckerTensor3D P0  = project_mode_tucker(T, 0);
    TuckerTensor3D P1  = project_mode_tucker(T, 1);
    TuckerTensor3D P2  = project_mode_tucker(T, 2);
    TuckerTensor3D P01 = project_mode_tucker(P0, 1);
    TuckerTensor3D P02 = project_mode_tucker(P0, 2);
    TuckerTensor3D P12 = project_mode_tucker(P1, 2);
    TuckerTensor3D P012 = project_mode_tucker(P01, 2);

    P01.scale(-1.0);
    P02.scale(-1.0);
    P12.scale(-1.0);

    TuckerTensor3D sum = P0.add(P1);
    sum = sum.add(P2);
    sum = sum.add(P01);
    sum = sum.add(P02);
    sum = sum.add(P12);
    sum = sum.add(P012);

    return sum.truncate(tr0, tr1, tr2);
  }

  /*------------------------------------------------------------------------
   * Oblique tangent-space projection via the COMPLEMENT identity:
   *   Pi Z = (I - prod_i (I-pi_i)) Z = Z - prod_i (I-pi_i) Z.
   * The (I-pi_i) act on disjoint modes (commute), so
   *   W := prod_i (I-pi_i) Z  =  Z with EACH factor replaced by (I-pi_i) Z.U[i],
   * SAME core, rank rt -- NOT the ~7*rt intermediate of project_tucker_tensor.
   * Then Pi Z = Z.subtract(W).truncate(...).  Algebraically IDENTICAL to the
   * 7-term inclusion-exclusion (sign-for-sign), but the final truncate sees a
   * rank-2*rt block tensor (numerical rank <= 3r) instead of ~7*rt, so its SVD
   * (the dominant cost) shrinks ~12-40x.  No n^3 operations.
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_tucker_complement(const TuckerTensor3D& T,
                                           int tr0, int tr1, int tr2) const {
    TuckerTensor3D W = T;          /* same core; each factor -> (I-pi_i) U[i] */
    for (int mode = 0; mode < 3; mode++) {
      int rm = r[mode];
      int rt = T.r[mode];
      /* pi_mode U[mode] = U_mode * inv * (S^T U[mode])  (mirror project_mode_tucker) */
      DenseMat StU(rm, rt);
      for (int i = 0; i < rm; i++)
        for (int j = 0; j < rt; j++)
          StU(i, j) = T.U[mode](deim[mode].indices[i], j);
      DenseMat inv_StU;
      DenseMat::gemm(interp[mode], StU, inv_StU);
      DenseMat pi_fac;
      DenseMat::gemm(factor[mode], inv_StU, pi_fac);     /* n_mode x rt = pi_mode U[mode] */
      /* complement (I - pi_mode) U[mode] = U[mode] - pi_fac */
      DenseMat comp = T.U[mode];                         /* n_mode x rt copy */
      for (int a = 0; a < comp.rows; a++)
        for (int b = 0; b < comp.cols; b++)
          comp(a, b) -= pi_fac(a, b);
      W.U[mode] = comp;
    }
    return T.subtract(W).truncate(tr0, tr1, tr2);
  }

  /*------------------------------------------------------------------------
   * V-DEIM data for one mode (Algorithm 2 of arXiv:2510.19518).
   *
   * For mode k, V-DEIM selects r_k indices into the prod(r_j, j!=k)-dim
   * "U-DEIM combinations" space in the other modes, picking r_k specific
   * fibers along mode k.  These fibers, together with the all-modes-
   * restricted F_all, suffice to reconstruct an oblique-projected
   * tensor with rank ≤ 2r_k per mode (vs ≤ 3r_k for the augmented form).
   *
   * Q_k is the orthonormal basis of col-space of C_(k)^T from QR.
   * inv_V is inv(V_hat[p_V, :]).
   *----------------------------------------------------------------------*/
  struct VDeimData {
    std::vector<int> p_V;  /* r_k indices into prod(r_j, j!=k) flat space */
    DenseMat inv_V;        /* r_k x r_k */
    DenseMat Q_k;          /* prod(r_j, j!=k) x r_k */
  };

  /*------------------------------------------------------------------------
   * Compute V-DEIM data for mode `mode` of a Tucker tensor with the given
   * core. Uses the projector's existing factor[] and deim[].indices.
   *
   * Index conventions (must match the structured-assembly code below):
   *   - mode 0: row index of Q_0 / V_hat is `a_1 + r_1 * a_2` (col index
   *     in the C++ mode-0 unfolding of the core).
   *   - mode 1: row index is `a_2 + r_2 * a_0`.
   *   - mode 2: row index is `a_0 + r_0 * a_1`.
   *----------------------------------------------------------------------*/
  VDeimData compute_v_deim_mode(int mode,
                                const std::vector<double>& core_Y,
                                int rY0, int rY1, int rY2) const {
    int rY[3] = {rY0, rY1, rY2};
    int rm = rY[mode];
    int rl, rm_other;  /* r in the two other modes, in unfolding-col order */
    int l, m;           /* the two other mode indices, l = "fast", m = "slow" */
    if (mode == 0)      { l = 1; m = 2; rl = rY[1]; rm_other = rY[2]; }
    else if (mode == 1) { l = 2; m = 0; rl = rY[2]; rm_other = rY[0]; }
    else                { l = 0; m = 1; rl = rY[0]; rm_other = rY[1]; }
    int prod_other = rl * rm_other;

    /* 1. Q_k = orth(C_(mode)^T) via QR on the prod_other × rm matrix.
     *
     * Build C_unf_T directly: row index = (a_l + rl * a_m), col = a_k. */
    DenseMat C_unf_T(prod_other, rm);
    for (int a0 = 0; a0 < rY[0]; a0++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a2 = 0; a2 < rY[2]; a2++) {
          int row, col;
          if (mode == 0)      { row = a1 + rY[1] * a2; col = a0; }
          else if (mode == 1) { row = a2 + rY[2] * a0; col = a1; }
          else                { row = a0 + rY[0] * a1; col = a2; }
          C_unf_T(row, col) = core_Y[a0 + rY[0] * (a1 + rY[1] * a2)];
        }

    DenseMat Q_k, R_dummy;
    C_unf_T.qr(Q_k, R_dummy);
    /* Q_k has shape (prod_other, min(prod_other, rm)) — typically (prod_other, rm). */
    int qcols = Q_k.cols;

    /* 2. V_hat = (U_l[p_l, :] kron U_m[p_m, :]) · Q_k.
     *
     * Treat Q_k as a tensor of shape (rl, rm_other, qcols) — row index
     * (a_l + rl * a_m) with a_l fast.  Apply U_l[p_l, :] in the rl axis
     * and U_m[p_m, :] in the rm_other axis. */
    DenseMat U_l_p(rY[l], rY[l]), U_m_p(rY[m], rY[m]);
    for (int j = 0; j < rY[l]; j++)
      for (int i = 0; i < rY[l]; i++)
        U_l_p(i, j) = factor[l](deim[l].indices[i], j);
    for (int j = 0; j < rY[m]; j++)
      for (int i = 0; i < rY[m]; i++)
        U_m_p(i, j) = factor[m](deim[m].indices[i], j);

    /* T1[al', am, c] = sum_{al} U_l_p(al', al) * Q_k(al + rl * am, c) */
    std::vector<double> T1((size_t)rl * rm_other * qcols, 0.0);
    for (int c = 0; c < qcols; c++)
      for (int am = 0; am < rm_other; am++)
        for (int al_p = 0; al_p < rl; al_p++) {
          double s = 0.0;
          for (int al = 0; al < rl; al++)
            s += U_l_p(al_p, al) * Q_k(al + rl * am, c);
          T1[al_p + rl * (am + rm_other * c)] = s;
        }

    /* V_hat[al' + rl * am', c] = sum_{am} U_m_p(am', am) * T1[al', am, c] */
    DenseMat V_hat(prod_other, qcols);
    for (int c = 0; c < qcols; c++)
      for (int am_p = 0; am_p < rm_other; am_p++)
        for (int al_p = 0; al_p < rl; al_p++) {
          double s = 0.0;
          for (int am = 0; am < rm_other; am++)
            s += U_m_p(am_p, am) * T1[al_p + rl * (am + rm_other * c)];
          V_hat(al_p + rl * am_p, c) = s;
        }

    /* 3. p_V = QDEIM on orth(V_hat).  We orthonormalize V_hat first to
     * stabilize the pivoted QR (matches the toolbox). */
    DenseMat Q_for_deim, R_qfd;
    V_hat.qr(Q_for_deim, R_qfd);
    QDEIM vdeim_picker;
    VDeimData out;
    int n_pick;
    if (freeze_idx && (int)frozen_pV[mode].size() == std::min(rm, qcols)) {
      out.p_V = frozen_pV[mode];
      n_pick = (int)out.p_V.size();
    } else {
      vdeim_picker.compute(Q_for_deim);
      /* QDEIM returns qcols indices; we want rm of them (typically same). */
      n_pick = std::min(rm, (int)vdeim_picker.indices.size());
      out.p_V.assign(vdeim_picker.indices.begin(),
                      vdeim_picker.indices.begin() + n_pick);
      if (freeze_idx) frozen_pV[mode] = out.p_V;
      if (hyst > 1.0) {
        if ((int)hyst_pV[mode].size() == n_pick && hyst_pV[mode] != out.p_V &&
            inv_rows_norm(V_hat, hyst_pV[mode]) <= hyst * inv_rows_norm(V_hat, out.p_V))
          out.p_V = hyst_pV[mode];
        hyst_pV[mode] = out.p_V;
      }
    }

    /* 4. inv_V = inv(V_hat[p_V, :])  — square rm × rm (or n_pick × qcols
     * if rm > qcols, which shouldn't happen for non-degenerate cores). */
    DenseMat V_at_pV(n_pick, qcols);
    for (int j = 0; j < qcols; j++)
      for (int i = 0; i < n_pick; i++)
        V_at_pV(i, j) = V_hat(out.p_V[i], j);

    out.inv_V.resize(n_pick, qcols);
    out.inv_V.set_identity();
    V_at_pV.lu_solve(out.inv_V);

    out.Q_k = Q_k;
    return out;
  }

  /*------------------------------------------------------------------------
   * Interpolatory tangent-space projection from slice callbacks.
   *
   * Implements Eq. (34) of Carrel, Kressner, Lam & Vandereycken (2025),
   * arXiv:2510.19518 (V-DEIM Algorithm 2):
   *
   *   P_Y^∠[Z] = bar_P^∠(Y)[Z] + sum_k P_k^∠(Y)[Z]
   *
   * where bar_P^∠ is the all-modes oblique projection ("core block")
   * and P_k^∠ is the perpendicular component on mode k (orthogonal to
   * U_k by construction).  Output Tucker has multilinear rank ≤ 2r_k
   * per mode by construction.
   *
   * Replaces the older 7-term inclusion–exclusion form (3r per mode).
   * The cross-physics sweep at 2026-05-05 confirmed this is uniformly
   * faster and at least as accurate; see project_vdeim_port.md memory.
   *
   * The projector is rebuilt every step (see PERKIntegrator::update_projector),
   * so factor[]/deim[]/interp[] and Y.core / Y.U[] match by construction.
   *----------------------------------------------------------------------*/
  /* Fill `raw_slice[k]` with `rY[k]` mode-k slices of Z at the DEIM rows of
   * mode k.  Layout: raw_slice[k][a*slice_size_k + idx]  for a-th DEIM slice.
   * slice_dim_a/b are also populated.  Used by V-DEIM and 3r-aug as a
   * shared cache so each DEIM slice is evaluated only once per call. */
  void cache_deim_slices(
      std::function<void(int mode, int idx, double* slice_out)> eval_slice,
      int n0, int n1, int n2,
      std::vector<double> raw_slice[3],
      int slice_dim_a[3], int slice_dim_b[3]) const {
    for (int k = 0; k < 3; k++) {
      if (k == 0)      { slice_dim_a[k] = n1; slice_dim_b[k] = n2; }
      else if (k == 1) { slice_dim_a[k] = n0; slice_dim_b[k] = n2; }
      else             { slice_dim_a[k] = n0; slice_dim_b[k] = n1; }
      int slice_size = slice_dim_a[k] * slice_dim_b[k];
      int rk = r[k];
      raw_slice[k].assign((size_t)rk * slice_size, 0.0);
      for (int a = 0; a < rk; a++)
        eval_slice(k, deim[k].indices[a],
                   &raw_slice[k][(size_t)a * slice_size]);
    }
  }

  /* Public V-DEIM entry point with eval_slice callback: builds the slice cache
   * and forwards to the cache-taking overload (defined below). */
  TuckerTensor3D project_tucker_interpolatory(
      const TuckerTensor3D& Y,
      std::function<void(int mode, int idx, double* slice_out)> eval_slice,
      int n0, int n1, int n2,
      int tr0, int tr1, int tr2) const {
    std::vector<double> raw_slice[3];
    int sda[3], sdb[3];
    cache_deim_slices(eval_slice, n0, n1, n2, raw_slice, sda, sdb);
    return project_tucker_interpolatory(Y, raw_slice, sda, sdb,
                                         n0, n1, n2, tr0, tr1, tr2);
  }

  /* V-DEIM (Algorithm 2 / Eq. 34) operating on a pre-cached slice array.
   *
   * `raw_slice[k]` holds rY[k] slices of Z at deim[k].indices (mode-k DEIM
   * rows), laid out as [a * slice_size_k + idx].  See cache_deim_slices for
   * the slice_dim_a/b convention. */
  TuckerTensor3D project_tucker_interpolatory(
      const TuckerTensor3D& Y,
      const std::vector<double> raw_slice[3],
      const int slice_dim_a[3], const int slice_dim_b[3],
      int n0, int n1, int n2,
      int tr0, int tr1, int tr2) const {

    int nn[3] = {n0, n1, n2};
    const std::vector<double>& core_to_use = Y.core;
    int rY[3] = {Y.r[0], Y.r[1], Y.r[2]};

    /* ─── F_all[a0, a1, a2] = Z[p0[a0], p1[a1], p2[a2]] ─── */
    /* Read from mode-0 slice: raw_slice[0][a0][p1[a1]*n2 + p2[a2]]. */
    std::vector<double> F_all((size_t)rY[0] * rY[1] * rY[2], 0.0);
    for (int a0 = 0; a0 < rY[0]; a0++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a2 = 0; a2 < rY[2]; a2++) {
          int slice_off = (size_t)a0 * n1 * n2;
          F_all[a0 + rY[0] * (a1 + rY[1] * a2)] =
              raw_slice[0][slice_off
                            + (size_t)deim[1].indices[a1] * n2
                            + deim[2].indices[a2]];
        }

    /* ─── V-DEIM data per mode ─── */
    VDeimData vd[3];
    for (int k = 0; k < 3; k++)
      vd[k] = compute_v_deim_mode(k, core_to_use, rY[0], rY[1], rY[2]);

    /* ─── F_fibers[k] (n_k × r_k), read from the cached slices ─── */
    DenseMat F_fibers[3];
    for (int k = 0; k < 3; k++) {
      int rk = rY[k];
      int n_k = nn[k];
      int l, m_idx, rl, rm_other;
      if (k == 0)      { l = 1; m_idx = 2; rl = rY[1]; rm_other = rY[2]; }
      else if (k == 1) { l = 2; m_idx = 0; rl = rY[2]; rm_other = rY[0]; }
      else             { l = 0; m_idx = 1; rl = rY[0]; rm_other = rY[1]; }

      /* Build F_fibers[k] from cached slices.  V-DEIM picks flat indices
       * into rl × rm_other space; decode to (a_l, a_m) using the same
       * "l fast, m slow" convention as compute_v_deim_mode. */
      DenseMat F_fib(n_k, rk);
      F_fib.set_zero();
      for (int j = 0; j < rk; j++) {
        int p = vd[k].p_V[j];
        int a_l_idx = p % rl;
        int a_m_idx = p / rl;
        int p_l_in_Z = deim[l].indices[a_l_idx];
        int p_m_in_Z = deim[m_idx].indices[a_m_idx];

        /* F_fib[i, j] = Z[..., p_l_in_Z (mode l), p_m_in_Z (mode m), i (mode k)].
         * Read from mode-l slice (raw_slice[l] indexed by U-DEIM along mode l). */
        const double* sl = raw_slice[l].data()
                             + (size_t)a_l_idx * slice_dim_a[l] * slice_dim_b[l];
        /* slice convention:
         *   l=0: slice indexed [j(=mode 1)*n2 + k(=mode 2)]  shape n1×n2
         *   l=1: slice indexed [i(=mode 0)*n2 + k(=mode 2)]  shape n0×n2
         *   l=2: slice indexed [i(=mode 0)*n1 + j(=mode 1)]  shape n0×n1
         * We need fiber along mode k.  The slice has the other two modes
         * laid out; pick the position corresponding to (k-axis varies,
         * m_idx-axis fixed at p_m_in_Z). */
        for (int i = 0; i < n_k; i++) {
          int idx_in_slice;
          if (l == 0) {
            /* slice covers (mode 1, mode 2). k != 0, k = 1 or 2.
             *   k = 1 (l=2, m=0): not this branch.
             *   k = 2 (l=0, m=1): we are reading slice from l=0 → that is
             *     a slice fixed at U-DEIM[0][a_l]; varying axes are (mode 1, mode 2).
             *     Actually wait, my (l, m) naming for "k=2" gives l=0, m=1, so
             *     slice from mode l=0 is fixed at U-DEIM[0]. */
            /* Generic decoder: */
          }
          /* General: in the slice from mode `l`, the two free axes are the
           * other two original modes; we need (k-axis, m-axis fixed at p_m_in_Z). */
          if (l == 0) {
            /* Free axes = (1, 2). Layout: row=mode1*n2 + mode2.
             * If k=1: i is mode 1, fix mode 2 at p_m_in_Z. idx = i*n2 + p_m_in_Z.
             * If k=2: i is mode 2, fix mode 1 at p_m_in_Z. idx = p_m_in_Z*n2 + i. */
            if (k == 1) idx_in_slice = i * n2 + p_m_in_Z;
            else        idx_in_slice = p_m_in_Z * n2 + i;
          } else if (l == 1) {
            /* Free axes = (0, 2). Layout: i*n2 + k.
             * If k=0: i is mode 0, fix mode 2 at p_m_in_Z. idx = i*n2 + p_m_in_Z.
             * If k=2: i is mode 2, fix mode 0 at p_m_in_Z. idx = p_m_in_Z*n2 + i. */
            if (k == 0) idx_in_slice = i * n2 + p_m_in_Z;
            else        idx_in_slice = p_m_in_Z * n2 + i;
          } else {
            /* l == 2.  Free axes = (0, 1). Layout: i*n1 + j.
             * If k=0: i is mode 0, fix mode 1 at p_m_in_Z. idx = i*n1 + p_m_in_Z.
             * If k=1: i is mode 1, fix mode 0 at p_m_in_Z. idx = p_m_in_Z*n1 + i. */
            if (k == 0) idx_in_slice = i * n1 + p_m_in_Z;
            else        idx_in_slice = p_m_in_Z * n1 + i;
          }
          F_fib(i, j) = sl[idx_in_slice];
        }
      }
      F_fibers[k] = std::move(F_fib);
    }

    return vdeim_assemble(Y, F_all, vd, F_fibers, nn, tr0, tr1, tr2);
  }

  /* Shared tail of the interpolatory projection (eq. 34): from the sampled
   * values Z|_S (F_all, r0 r1 r2, a0 fastest) and the r_k selected mode-k
   * fibres F_fibers[k] (n_k x r_k), assemble P_Y[Z] as a Tucker tensor of
   * multilinear rank <= 2r.  Called by the slice and the fibre samplers,
   * which differ only in how they obtain these values. */
  TuckerTensor3D vdeim_assemble(const TuckerTensor3D& Y,
                                const std::vector<double>& F_all,
                                const VDeimData vd[3],
                                const DenseMat F_fibers[3],
                                const int nn[3],
                                int tr0, int tr1, int tr2) const {
    const int n0 = nn[0], n1 = nn[1], n2 = nn[2];
    int rY[3] = {Y.r[0], Y.r[1], Y.r[2]};

    /* ─── 1. core_interp = F_all ×_0 interp[0] ×_1 interp[1] ×_2 interp[2] ─── */
    /* Sequential mode products on the small r×r×r core. */
    std::vector<double> ci0((size_t)rY[0] * rY[1] * rY[2], 0.0);
    /* mode 0: ci0[a0', a1, a2] = sum_{a0} interp[0](a0', a0) * F_all[a0, a1, a2] */
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0p = 0; a0p < rY[0]; a0p++) {
          double s = 0.0;
          for (int a0 = 0; a0 < rY[0]; a0++)
            s += interp[0](a0p, a0) * F_all[a0 + rY[0] * (a1 + rY[1] * a2)];
          ci0[a0p + rY[0] * (a1 + rY[1] * a2)] = s;
        }
    std::vector<double> ci1((size_t)rY[0] * rY[1] * rY[2], 0.0);
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1p = 0; a1p < rY[1]; a1p++)
        for (int a0 = 0; a0 < rY[0]; a0++) {
          double s = 0.0;
          for (int a1 = 0; a1 < rY[1]; a1++)
            s += interp[1](a1p, a1) * ci0[a0 + rY[0] * (a1 + rY[1] * a2)];
          ci1[a0 + rY[0] * (a1p + rY[1] * a2)] = s;
        }
    std::vector<double> core_interp((size_t)rY[0] * rY[1] * rY[2], 0.0);
    for (int a2p = 0; a2p < rY[2]; a2p++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++) {
          double s = 0.0;
          for (int a2 = 0; a2 < rY[2]; a2++)
            s += interp[2](a2p, a2) * ci1[a0 + rY[0] * (a1 + rY[1] * a2)];
          core_interp[a0 + rY[0] * (a1 + rY[1] * a2p)] = s;
        }

    /* Projected source, core block: P_O[B] x_k U_k^T = D x_k A_k, with
     * B = D x_k W_k and A_k = U_k^T W_k (project_tucker_orthogonal_factored). */
    const TuckerTensor3D* src = extra_source;
    DenseMat srcA[3];
    if (src) {
      NProf npx("pred  orthogonal projection of the source");
      for (int k = 0; k < 3; k++)
        DenseMat::gemm(factor[k], src->U[k], srcA[k], 1.0, 0.0, true, false);
      std::vector<double> c = src->core, tmp;
      int dims[3] = {src->r[0], src->r[1], src->r[2]};
      for (int k = 0; k < 3; k++) { small_mode_product(c, dims, srcA[k], k, tmp); c.swap(tmp); }
      for (size_t i = 0; i < core_interp.size(); i++) core_interp[i] += c[i];
    }

    /* ─── 2. perpendicular blocks ─── */
    DenseMat U_perp[3];   /* n_k × s_k, orthonormal, ⊥ U_k */
    DenseMat SV_Q[3];     /* s_k × prod_other (mode-k unfolding of perp block) */
    int s_rank[3];

    for (int k = 0; k < 3; k++) {
      int rk = rY[k];
      int n_k = nn[k];
      const DenseMat& F_fib = F_fibers[k];

      /* Phi_k = F_fib · inv_V[k]^T   (n_k, rk) */
      DenseMat Phi(n_k, rk);
      DenseMat::gemm(F_fib, vd[k].inv_V, Phi, 1.0, 0.0, false, true);

      /* Phi_at_pk = Phi[deim[k].indices, :]   (rk, rk) */
      DenseMat Phi_at_pk(rk, rk);
      for (int j = 0; j < rk; j++)
        for (int i = 0; i < rk; i++)
          Phi_at_pk(i, j) = Phi(deim[k].indices[i], j);

      /* aligned = factor[k] · interp[k] · Phi_at_pk   (n_k, rk) */
      DenseMat tmp;
      DenseMat::gemm(interp[k], Phi_at_pk, tmp);
      DenseMat aligned;
      DenseMat::gemm(factor[k], tmp, aligned);

      /* Phi_mod = Phi - aligned   (perpendicular to U_k) */
      DenseMat Phi_mod(n_k, rk);
      for (int idx = 0; idx < n_k * rk; idx++)
        Phi_mod.data[idx] = Phi.data[idx] - aligned.data[idx];

      /* Projected source, block k: (I - U_k U_k^T) B_(k) (U_m (x) U_l) Q_k
       * = (I - U_k U_k^T) W_k E_(k) Q_k, with E = D x_l A_l x_m A_m. */
      if (src) {
        NProf npx("pred  orthogonal projection of the source");
        int l, m;
        if (k == 0)      { l = 1; m = 2; }
        else if (k == 1) { l = 2; m = 0; }
        else             { l = 0; m = 1; }
        const int rl = rY[l], prod_other = rY[l] * rY[m];
        std::vector<double> E = src->core, tmp;
        int de[3] = {src->r[0], src->r[1], src->r[2]};
        small_mode_product(E, de, srcA[l], l, tmp);  E.swap(tmp);
        small_mode_product(E, de, srcA[m], m, tmp);  E.swap(tmp);
        DenseMat Ek(de[k], prod_other);
        for (int a2 = 0; a2 < de[2]; a2++)
          for (int a1 = 0; a1 < de[1]; a1++)
            for (int a0 = 0; a0 < de[0]; a0++) {
              const int a[3] = {a0, a1, a2};
              Ek(a[k], a[l] + rl * a[m]) = E[a0 + de[0] * (a1 + de[1] * a2)];
            }
        DenseMat M, WM, AM, UA;
        DenseMat::gemm(Ek, vd[k].Q_k, M);            /* s_k x r_k */
        DenseMat::gemm(src->U[k], M, WM);            /* n_k x r_k */
        DenseMat::gemm(srcA[k], M, AM);              /* r_k x r_k */
        DenseMat::gemm(factor[k], AM, UA);           /* n_k x r_k */
        for (int idx = 0; idx < n_k * rk; idx++)
          Phi_mod.data[idx] += WM.data[idx] - UA.data[idx];
      }

      /* SVD: Phi_mod = U_perp_full · diag(sigma) · Vt */
      DenseMat U_perp_full;
      std::vector<double> sigma;
      DenseMat Vt;
      Phi_mod.svd(U_perp_full, sigma, Vt);

      /* Truncate to numerical rank s_k.  Always keep ≥ 1. */
      double sigma_max = sigma.empty() ? 0.0 : sigma[0];
      double tol = std::max(n_k, rk) * 2.220446049250313e-16 * sigma_max;
      int s_k = 0;
      for (size_t i = 0; i < sigma.size(); i++) if (sigma[i] > tol) s_k = (int)i + 1;
      if (s_k < 1) s_k = 1;
      s_rank[k] = s_k;

      U_perp[k].resize(n_k, s_k);
      for (int j = 0; j < s_k; j++)
        for (int i = 0; i < n_k; i++)
          U_perp[k](i, j) = U_perp_full(i, j);

      /* SV = diag(sigma[:s_k]) · Vt[:s_k, :]   (s_k, rk) */
      DenseMat SV(s_k, rk);
      for (int j = 0; j < rk; j++)
        for (int i = 0; i < s_k; i++)
          SV(i, j) = sigma[i] * Vt(i, j);

      /* SV_Q[k] = SV · Q_k^T   (s_k, prod_other) */
      DenseMat::gemm(SV, vd[k].Q_k, SV_Q[k], 1.0, 0.0, false, true);
    }

    if (src) extra_source_used = true;

    /* ─── 3. Structured assembly ───
     *
     * Combined factor mode k: [U_k | U_perp_k]  (n_k × (rY[k] + s_rank[k]))
     * Combined core: shape (rY[k] + s_rank[k]) per mode, with d+1 blocks:
     *   - Block 0 at [0:rY[k], 0:rY[k], 0:rY[k]] = core_interp
     *   - Block k at [shifted on mode k] = perp tensor folded from SV_Q[k]
     */
    int R[3] = {rY[0] + s_rank[0], rY[1] + s_rank[1], rY[2] + s_rank[2]};
    TuckerTensor3D result;
    result.init(n0, n1, n2, R[0], R[1], R[2]);

    /* Combined factors */
    for (int k = 0; k < 3; k++) {
      result.U[k].resize(nn[k], R[k]);
      for (int j = 0; j < rY[k]; j++)
        for (int i = 0; i < nn[k]; i++)
          result.U[k](i, j) = factor[k](i, j);
      for (int j = 0; j < s_rank[k]; j++)
        for (int i = 0; i < nn[k]; i++)
          result.U[k](i, rY[k] + j) = U_perp[k](i, j);
    }

    /* Combined core */
    std::fill(result.core.begin(), result.core.end(), 0.0);

    /* Block 0 */
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * a2)] =
              core_interp[a0 + rY[0] * (a1 + rY[1] * a2)];

    /* Block k = 0: shape (s_0, rY[1], rY[2]) at [rY[0]:rY[0]+s_0, 0:rY[1], 0:rY[2]].
     * SV_Q[0] is (s_0, rY[1] * rY[2]) with col index a1 + rY[1]*a2. */
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0_p = 0; a0_p < s_rank[0]; a0_p++)
          result.core[(rY[0] + a0_p) + R[0] * (a1 + R[1] * a2)] =
              SV_Q[0](a0_p, a1 + rY[1] * a2);

    /* Block k = 1: shape (rY[0], s_1, rY[2]) at [0:rY[0], rY[1]:rY[1]+s_1, 0:rY[2]].
     * SV_Q[1] is (s_1, rY[2] * rY[0]) with col index a2 + rY[2]*a0. */
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1_p = 0; a1_p < s_rank[1]; a1_p++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * ((rY[1] + a1_p) + R[1] * a2)] =
              SV_Q[1](a1_p, a2 + rY[2] * a0);

    /* Block k = 2: shape (rY[0], rY[1], s_2) at [0:rY[0], 0:rY[1], rY[2]:rY[2]+s_2].
     * SV_Q[2] is (s_2, rY[0] * rY[1]) with col index a0 + rY[0]*a1. */
    for (int a2_p = 0; a2_p < s_rank[2]; a2_p++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * (rY[2] + a2_p))] =
              SV_Q[2](a2_p, a0 + rY[0] * a1);

    /* Combined factors are [U_k | U_perp_k]: U_perp_k is constructed
     * to be DEIM-orthogonal (oblique sense) to U_k, but the columns are
     * NOT inner-product orthonormal in the combined matrix.  Downstream
     * operations (truncate's core-SVD, Krylov bases) assume orthonormal
     * factors — without this, the truncation discards the wrong modes
     * and the subsequent integration diverges.  QR + absorb R into core
     * fixes the convention without changing the represented tensor. */
    result.reorthogonalize();

    return result.truncate(tr0, tr1, tr2);
  }

  /*------------------------------------------------------------------------
   * Interpolatory projection from point and fibre samples.
   *
   * The projector of eq. (34) needs Z only at the r0 r1 r2 index triples
   * S0 x S1 x S2 and on r_k selected mode-k fibres per mode, i.e. at
   * O(r n + r^3) entries [CKLV25, Sec. 5.1].  The sampler returns exactly
   * these, so no DEIM slice is formed; vdeim_assemble is shared with the
   * slice path, so both give the same projection up to round-off.
   *
   *   cross(I0, I1, I2, out): Z on I0 x I1 x I2, column-major (a0 fastest).
   *   fibers(k, np, jA, jB, out): np whole mode-k fibres, fibre j at index
   *     jA[j] along the lower other mode A and jB[j] along the higher one B;
   *     out is n_k x np, column-major.
   *----------------------------------------------------------------------*/
  struct PointSampler {
    std::function<void(const std::vector<int>& I0, const std::vector<int>& I1,
                       const std::vector<int>& I2, double* out)> cross;
    std::function<void(int k, int np, const int* jA, const int* jB,
                       double* out)> fibers;
  };

  TuckerTensor3D project_tucker_interpolatory_points(
      const TuckerTensor3D& Y, const PointSampler& smp,
      int n0, int n1, int n2, int tr0, int tr1, int tr2) const {
    const int nn[3] = {n0, n1, n2};
    const int rY[3] = {Y.r[0], Y.r[1], Y.r[2]};

    std::vector<int> S[3];
    for (int d = 0; d < 3; d++)
      S[d].assign(deim[d].indices.begin(), deim[d].indices.begin() + rY[d]);
    std::vector<double> F_all((size_t)rY[0] * rY[1] * rY[2], 0.0);
    smp.cross(S[0], S[1], S[2], F_all.data());

    VDeimData vd[3];
    { NProf np("pred  V-DEIM selection (Alg. 2)");
      for (int k = 0; k < 3; k++)
        vd[k] = compute_v_deim_mode(k, Y.core, rY[0], rY[1], rY[2]);
    }

    DenseMat F_fibers[3];
    for (int k = 0; k < 3; k++) {
      const int rk = rY[k];
      int l, m;   /* the cyclic (fast, slow) pair of compute_v_deim_mode */
      if (k == 0)      { l = 1; m = 2; }
      else if (k == 1) { l = 2; m = 0; }
      else             { l = 0; m = 1; }
      const int rl = rY[l];
      const int A = (k == 0) ? 1 : 0, B = (k == 2) ? 1 : 2;
      std::vector<int> jA(rk), jB(rk);
      for (int j = 0; j < rk; j++) {
        const int p = vd[k].p_V[j];
        const int il = deim[l].indices[p % rl];
        const int im = deim[m].indices[p / rl];
        jA[j] = (A == l) ? il : im;
        jB[j] = (B == l) ? il : im;
      }
      F_fibers[k].resize(nn[k], rk);
      smp.fibers(k, rk, jA.data(), jB.data(), F_fibers[k].ptr());
    }
    NProf np("pred  V-DEIM assembly (SVD, QR, rank 2r)");
    return vdeim_assemble(Y, F_all, vd, F_fibers, nn, tr0, tr1, tr2);
  }

  /*------------------------------------------------------------------------
   * Orthogonal tangent-space projection at Y of a tensor F that is itself
   * given in Tucker format (factors W_k, core D, ranks s_k), computed from
   * the factors:
   *   core block   F x_k U_k^T                     = D x_k (U_k^T W_k)
   *   block k      (I - U_k U_k^T) F_(k) V_k V_k^T,  V_k = (U_m (x) U_l) Q_k,
   *                F_(k) V_k = W_k E_(k) Q_k,  E = D x_l (U_l^T W_l) x_m (U_m^T W_m).
   * Cost O(sum_k n_k r_k s_k + r^4); no full-grid array.  Same result as
   * project_tucker_orthogonal_dense applied to the dense F (test_forcing_proj).
   *----------------------------------------------------------------------*/
  /* out = in x_mode M for a small column-major tensor (dims d, a0 fastest),
   * M of size rows x d[mode] (column-major).  d[mode] becomes rows. */
  static void small_mode_product(const std::vector<double>& in, int d[3],
                                 const DenseMat& M, int mode,
                                 std::vector<double>& out) {
    const int rows = M.rows;
    double one = 1.0, zero = 0.0;
    if (mode == 0) {
      int nc = d[1] * d[2];
      out.assign((size_t)rows * nc, 0.0);
      if (nc > 0)
        dgemm_("N", "N", &rows, &nc, &d[0], &one, M.ptr(), &M.rows,
               in.data(), &d[0], &zero, out.data(), &rows);
    } else if (mode == 1) {
      out.assign((size_t)d[0] * rows * d[2], 0.0);
      for (int c = 0; c < d[2]; c++)
        dgemm_("N", "T", &d[0], &rows, &d[1], &one,
               in.data() + (size_t)d[0] * d[1] * c, &d[0], M.ptr(), &M.rows,
               &zero, out.data() + (size_t)d[0] * rows * c, &d[0]);
    } else {
      int nr = d[0] * d[1];
      out.assign((size_t)nr * rows, 0.0);
      dgemm_("N", "T", &nr, &rows, &d[2], &one, in.data(), &nr,
             M.ptr(), &M.rows, &zero, out.data(), &nr);
    }
    d[mode] = rows;
  }

  static TuckerTensor3D project_tucker_orthogonal_factored(
      const TuckerTensor3D& Y, const TuckerTensor3D& F,
      int tr0, int tr1, int tr2) {
    const int nn[3] = {Y.n[0], Y.n[1], Y.n[2]};
    const int rY[3] = {Y.r[0], Y.r[1], Y.r[2]};

    DenseMat A[3];                      /* A_k = U_k^T W_k  (r_k x s_k) */
    for (int k = 0; k < 3; k++)
      DenseMat::gemm(Y.U[k], F.U[k], A[k], 1.0, 0.0, true, false);

    /* core block D x_0 A_0 x_1 A_1 x_2 A_2 */
    std::vector<double> core_all = F.core, tmp;
    int dims[3] = {F.r[0], F.r[1], F.r[2]};
    for (int k = 0; k < 3; k++) {
      small_mode_product(core_all, dims, A[k], k, tmp);
      core_all.swap(tmp);
    }

    DenseMat U_perp[3], SV[3];
    int s_rank[3];
    for (int k = 0; k < 3; k++) {
      const int rk = rY[k], n_k = nn[k];
      int l, m;
      if (k == 0)      { l = 1; m = 2; }
      else if (k == 1) { l = 2; m = 0; }
      else             { l = 0; m = 1; }
      const int rl = rY[l], rm = rY[m], prod_other = rl * rm;

      /* E = D x_l A_l x_m A_m  (dims: s_k along k, r_l, r_m) */
      std::vector<double> E = F.core;
      int de[3] = {F.r[0], F.r[1], F.r[2]};
      small_mode_product(E, de, A[l], l, tmp);  E.swap(tmp);
      small_mode_product(E, de, A[m], m, tmp);  E.swap(tmp);
      const int sk = de[k];
      /* E_(k): sk x prod_other, column a_l + rl * a_m (as Q_k's rows) */
      DenseMat Ek(sk, prod_other);
      for (int a2 = 0; a2 < de[2]; a2++)
        for (int a1 = 0; a1 < de[1]; a1++)
          for (int a0 = 0; a0 < de[0]; a0++) {
            const int a[3] = {a0, a1, a2};
            Ek(a[k], a[l] + rl * a[m]) = E[a0 + de[0] * (a1 + de[1] * a2)];
          }

      /* Q_k = orth(unfold_k(Y.core)^T), as in compute_v_deim_mode */
      DenseMat C_unf_T(prod_other, rk);
      for (int a0 = 0; a0 < rY[0]; a0++)
        for (int a1 = 0; a1 < rY[1]; a1++)
          for (int a2 = 0; a2 < rY[2]; a2++) {
            const int a[3] = {a0, a1, a2};
            C_unf_T(a[l] + rl * a[m], a[k]) = Y.core[a0 + rY[0] * (a1 + rY[1] * a2)];
          }
      DenseMat Q_k, R_dummy;
      C_unf_T.qr(Q_k, R_dummy);

      /* Phi = (I - U_k U_k^T) W_k (E_(k) Q_k)   (n_k x qcols) */
      DenseMat M, WM, UA, Phi;
      DenseMat::gemm(Ek, Q_k, M);                  /* sk x qcols */
      DenseMat::gemm(F.U[k], M, WM);               /* n_k x qcols */
      DenseMat AM;
      DenseMat::gemm(A[k], M, AM);                 /* r_k x qcols */
      DenseMat::gemm(Y.U[k], AM, UA);              /* n_k x qcols */
      Phi.resize(n_k, WM.cols);
      for (size_t i = 0; i < Phi.data.size(); i++) Phi.data[i] = WM.data[i] - UA.data[i];

      DenseMat Uf, Vt;
      std::vector<double> sigma;
      Phi.svd(Uf, sigma, Vt);
      const double smax = sigma.empty() ? 0.0 : sigma[0];
      const double tol = std::max(n_k, prod_other) * 2.220446049250313e-16 * smax;
      int s = 0;
      for (size_t i = 0; i < sigma.size(); i++) if (sigma[i] > tol) s = (int)i + 1;
      if (s < 1) s = 1;
      s_rank[k] = s;
      U_perp[k].resize(n_k, s);
      for (int j = 0; j < s; j++)
        for (int i = 0; i < n_k; i++) U_perp[k](i, j) = Uf(i, j);
      DenseMat SVs(s, Vt.cols);
      for (int j = 0; j < Vt.cols; j++)
        for (int i = 0; i < s; i++) SVs(i, j) = sigma[i] * Vt(i, j);
      DenseMat::gemm(SVs, Q_k, SV[k], 1.0, 0.0, false, true);  /* s x prod_other */
    }

    /* structured assembly, as project_tucker_orthogonal_dense */
    const int R[3] = {rY[0] + s_rank[0], rY[1] + s_rank[1], rY[2] + s_rank[2]};
    TuckerTensor3D result;
    result.init(nn[0], nn[1], nn[2], R[0], R[1], R[2]);
    for (int k = 0; k < 3; k++) {
      result.U[k].resize(nn[k], R[k]);
      for (int j = 0; j < rY[k]; j++)
        for (int i = 0; i < nn[k]; i++) result.U[k](i, j) = Y.U[k](i, j);
      for (int j = 0; j < s_rank[k]; j++)
        for (int i = 0; i < nn[k]; i++) result.U[k](i, rY[k] + j) = U_perp[k](i, j);
    }
    std::fill(result.core.begin(), result.core.end(), 0.0);
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * a2)] =
              core_all[a0 + rY[0] * (a1 + rY[1] * a2)];
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0p = 0; a0p < s_rank[0]; a0p++)
          result.core[(rY[0] + a0p) + R[0] * (a1 + R[1] * a2)] = SV[0](a0p, a1 + rY[1] * a2);
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1p = 0; a1p < s_rank[1]; a1p++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * ((rY[1] + a1p) + R[1] * a2)] = SV[1](a1p, a2 + rY[2] * a0);
    for (int a2p = 0; a2p < s_rank[2]; a2p++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * (rY[2] + a2p))] = SV[2](a2p, a0 + rY[0] * a1);
    result.reorthogonalize();
    return result.truncate(tr0, tr1, tr2);
  }

  /*------------------------------------------------------------------------
   * LEGACY 3r-augmented oblique tangent projector (restored from e17ba57
   * for the 2r-vs-3r comparison on the r=4 N=128 cavity divergence issue).
   *
   * Pre-arXiv:2510.19518 inclusion-exclusion form: P_Y[Z] = sum_k P_k Z
   *   - sum_{k<l} P_k P_l Z + P_0 P_1 P_2 Z, with the seven terms re-expressed
   * in a single augmented basis Û_k = orth([U_k | PZ[l].U[k] for l≠k]) of
   * rank ≤ 3r per mode.  Returns a Tucker tensor truncated to (tr0,tr1,tr2).
   *
   * Does NOT need Y.core (uses only build()'s factor[]/interp[]/deim[]).
   * For runtime selection, prefer project_tucker_dispatch below.
   *----------------------------------------------------------------------*/
  /* Public assemble_mode_projection with eval_slice callback: builds the
   * slice cache for this mode and forwards to the cache-taking overload. */
  TuckerTensor3D assemble_mode_projection(
      std::function<void(int mode, int idx, double* slice_out)> eval_slice,
      int mode, int n0, int n1, int n2,
      int tr0, int tr1, int tr2,
      bool compute_core = true) const {
    int rm = r[mode];
    int dim_a, dim_b;
    if (mode == 0)      { dim_a = n1; dim_b = n2; }
    else if (mode == 1) { dim_a = n0; dim_b = n2; }
    else                { dim_a = n0; dim_b = n1; }
    int slice_size = dim_a * dim_b;
    std::vector<double> raw_slices(rm * slice_size);
    for (int a = 0; a < rm; a++)
      eval_slice(mode, deim[mode].indices[a], &raw_slices[a * slice_size]);
    return assemble_mode_projection(raw_slices, mode, n0, n1, n2,
                                     tr0, tr1, tr2, compute_core);
  }

  /* assemble_mode_projection operating on a pre-cached slice array for one
   * mode.  Same layout convention as cache_deim_slices's raw_slice[mode]. */
  TuckerTensor3D assemble_mode_projection(
      const std::vector<double>& raw_slices,
      int mode, int n0, int n1, int n2,
      int tr0, int tr1, int tr2,
      bool compute_core = true) const {

    using clk = std::chrono::high_resolution_clock;
    DlraTimings& T = g_dlra_timings();

    int rm = r[mode];

    /* Slice dimensions depend on mode */
    int dim_a, dim_b; /* the two non-sliced dimensions */
    if (mode == 0)      { dim_a = n1; dim_b = n2; }
    else if (mode == 1) { dim_a = n0; dim_b = n2; }
    else                { dim_a = n0; dim_b = n1; }
    int slice_size = dim_a * dim_b;

    /* F = interp · raw_slices via dgemm */
    auto t_F0 = clk::now();
    std::vector<double> F(rm * slice_size);
    {
      double one = 1.0, zero = 0.0;
      dgemm_("N", "T", &slice_size, &rm, &rm, &one,
             raw_slices.data(), &slice_size,
             interp[mode].ptr(), &rm,
             &zero, F.data(), &slice_size);
    }
    auto t_F1 = clk::now();
    T.aug_F_dgemm += std::chrono::duration_cast<std::chrono::nanoseconds>(t_F1 - t_F0).count();

    /* 3. Rearrange F into a 3D tensor for HOSVD. */
    int hd[3]; /* HOSVD tensor dimensions */
    if (mode == 0)      { hd[0] = rm; hd[1] = n1; hd[2] = n2; }
    else if (mode == 1) { hd[0] = n0; hd[1] = rm; hd[2] = n2; }
    else                { hd[0] = n0; hd[1] = n1; hd[2] = rm; }

    int total = hd[0] * hd[1] * hd[2];
    std::vector<double> tensor(total);

    if (mode == 0) {
      tensor = F;
    } else if (mode == 1) {
      for (int b = 0; b < rm; b++)
        for (int i = 0; i < n0; i++)
          for (int k = 0; k < n2; k++)
            tensor[i * rm * n2 + b * n2 + k] =
              F[b * n0 * n2 + i * n2 + k];
    } else {
      for (int c = 0; c < rm; c++)
        for (int i = 0; i < n0; i++)
          for (int j = 0; j < n1; j++)
            tensor[i * n1 * rm + j * rm + c] =
              F[c * n0 * n1 + i * n1 + j];
    }
    auto t_rearr = clk::now();
    T.aug_slice_copy += std::chrono::duration_cast<std::chrono::nanoseconds>(t_rearr - t_F1).count();

    /* HOSVD with target ranks (mode-`mode` capped at rm) */
    int hr[3];
    hr[0] = std::min(tr0, hd[0]);
    hr[1] = std::min(tr1, hd[1]);
    hr[2] = std::min(tr2, hd[2]);

    TuckerTensor3D F_tk = TuckerTensor3D::hosvd_skip_mode(
        tensor.data(), hd[0], hd[1], hd[2], hr[0], hr[1], hr[2], mode,
        compute_core);
    auto t_hosvd = clk::now();
    T.aug_hosvd += std::chrono::duration_cast<std::chrono::nanoseconds>(t_hosvd - t_rearr).count();

    /* 4. Expand the projected mode: replace rm-sized factor with n-sized. */
    DenseMat new_factor;
    DenseMat::gemm(factor[mode], F_tk.U[mode], new_factor);
    F_tk.U[mode] = new_factor;
    F_tk.n[mode] = n[mode];

    return F_tk;
  }

  /*------------------------------------------------------------------------
   * 3r-augmented oblique projection (from slice callbacks).
   *
   * Same mathematical result as the naive 7-term inclusion-exclusion, but
   * built on a per-mode augmented basis Û_k = orth([U_k | PZ[l].U[k] for
   * l≠k]) of rank ≤ 3r.  All seven terms share this column space, so the
   * sum becomes a small-core addition with inclusion-exclusion signs.
   *----------------------------------------------------------------------*/
  /* Public 3r-aug entry point with eval_slice callback: builds the slice
   * cache and forwards to the cache-taking overload (defined below). */
  TuckerTensor3D project_tucker_augmented(
      std::function<void(int mode, int idx, double* slice_out)> eval_slice,
      int n0, int n1, int n2,
      int tr0, int tr1, int tr2) const {
    std::vector<double> raw_slice[3];
    int sda[3], sdb[3];
    cache_deim_slices(eval_slice, n0, n1, n2, raw_slice, sda, sdb);
    return project_tucker_augmented(raw_slice, n0, n1, n2, tr0, tr1, tr2);
  }

  /* 3r-augmented oblique projection operating on a pre-cached slice array. */
  TuckerTensor3D project_tucker_augmented(
      const std::vector<double> raw_slice[3],
      int n0, int n1, int n2,
      int tr0, int tr1, int tr2) const {

    using clk = std::chrono::high_resolution_clock;
    DlraTimings& T = g_dlra_timings();

    int nn[3] = {n0, n1, n2};

    /* Step 1: Single-mode DEIM projections (timed inside assemble_mode_projection) */
    TuckerTensor3D PZ[3];
    PZ[0] = assemble_mode_projection(raw_slice[0], 0, n0, n1, n2, tr0, tr1, tr2);
    PZ[1] = assemble_mode_projection(raw_slice[1], 1, n0, n1, n2, tr0, tr1, tr2);
    PZ[2] = assemble_mode_projection(raw_slice[2], 2, n0, n1, n2, tr0, tr1, tr2);

    /* Step 2: Build augmented basis per mode (rank ≤ 3r) */
    auto t_qr0 = clk::now();
    DenseMat U_aug[3];
    int R[3];

    for (int k = 0; k < 3; k++) {
      int l = (k + 1) % 3;
      int m = (k + 2) % 3;
      int nk = nn[k];
      int c0 = r[k], c1 = PZ[l].r[k], c2 = PZ[m].r[k];
      int total_cols = c0 + c1 + c2;

      DenseMat M(nk, total_cols);
      for (int j = 0; j < c0; j++)
        for (int i = 0; i < nk; i++)
          M(i, j) = factor[k](i, j);
      for (int j = 0; j < c1; j++)
        for (int i = 0; i < nk; i++)
          M(i, c0 + j) = PZ[l].U[k](i, j);
      for (int j = 0; j < c2; j++)
        for (int i = 0; i < nk; i++)
          M(i, c0 + c1 + j) = PZ[m].U[k](i, j);

      DenseMat R_qr;
      M.qr(U_aug[k], R_qr);
      R[k] = U_aug[k].cols;
    }
    auto t_qr1 = clk::now();
    T.aug_qr_uaug += std::chrono::duration_cast<std::chrono::nanoseconds>(t_qr1 - t_qr0).count();

    /* Step 3: Precompute projection matrices A, B, D, E */
    DenseMat A[3][3];
    for (int k = 0; k < 3; k++)
      for (int l = 0; l < 3; l++)
        DenseMat::gemm(U_aug[k], PZ[l].U[k], A[k][l], 1.0, 0.0, true, false);

    DenseMat B[3], D[3];
    for (int k = 0; k < 3; k++) {
      DenseMat::gemm(U_aug[k], factor[k], B[k], 1.0, 0.0, true, false);
      DenseMat::gemm(B[k], interp[k], D[k]);
    }

    DenseMat E[3][3];
    for (int k = 0; k < 3; k++)
      for (int l = 0; l < 3; l++) {
        if (k == l) continue;
        int rm = r[k];
        int rt = PZ[l].r[k];
        DenseMat StU(rm, rt);
        for (int i = 0; i < rm; i++)
          for (int j = 0; j < rt; j++)
            StU(i, j) = PZ[l].U[k](deim[k].indices[i], j);
        DenseMat::gemm(D[k], StU, E[k][l]);
      }
    auto t_proj = clk::now();
    T.aug_proj_mats += std::chrono::duration_cast<std::chrono::nanoseconds>(t_proj - t_qr1).count();

    /* Step 4: Accumulate 7 terms with inclusion-exclusion signs */
    std::vector<double> C_total(R[0] * R[1] * R[2], 0.0);

    auto accumulate_term = [&](double sign,
                                const TuckerTensor3D& src,
                                const DenseMat& M0,
                                const DenseMat& M1,
                                const DenseMat& M2) {
      int r0s = src.r[0], r1s = src.r[1], r2s = src.r[2];

      std::vector<double> Y1(R[0] * r1s * r2s, 0.0);
      for (int a = 0; a < R[0]; a++)
        for (int j = 0; j < r1s; j++)
          for (int kk = 0; kk < r2s; kk++) {
            double sum = 0.0;
            for (int i = 0; i < r0s; i++)
              sum += M0(a, i) * src.C(i, j, kk);
            Y1[a * r1s * r2s + j * r2s + kk] = sum;
          }

      std::vector<double> Y2(R[0] * R[1] * r2s, 0.0);
      for (int a = 0; a < R[0]; a++)
        for (int b = 0; b < R[1]; b++)
          for (int kk = 0; kk < r2s; kk++) {
            double sum = 0.0;
            for (int j = 0; j < r1s; j++)
              sum += M1(b, j) * Y1[a * r1s * r2s + j * r2s + kk];
            Y2[a * R[1] * r2s + b * r2s + kk] = sum;
          }

      for (int a = 0; a < R[0]; a++)
        for (int b = 0; b < R[1]; b++)
          for (int c = 0; c < R[2]; c++) {
            double sum = 0.0;
            for (int kk = 0; kk < r2s; kk++)
              sum += M2(c, kk) * Y2[a * R[1] * r2s + b * r2s + kk];
            C_total[a + R[0] * (b + R[1] * c)] += sign * sum;
          }
    };

    accumulate_term(+1.0, PZ[0], A[0][0], A[1][0], A[2][0]);  /* P0Z   */
    accumulate_term(+1.0, PZ[1], A[0][1], A[1][1], A[2][1]);  /* P1Z   */
    accumulate_term(+1.0, PZ[2], A[0][2], A[1][2], A[2][2]);  /* P2Z   */
    accumulate_term(-1.0, PZ[0], A[0][0], E[1][0], A[2][0]);  /* P01Z  */
    accumulate_term(-1.0, PZ[0], A[0][0], A[1][0], E[2][0]);  /* P02Z  */
    accumulate_term(-1.0, PZ[1], A[0][1], A[1][1], E[2][1]);  /* P12Z  */
    accumulate_term(+1.0, PZ[0], A[0][0], E[1][0], E[2][0]);  /* P012Z */
    auto t_ie = clk::now();
    T.aug_ie_accum += std::chrono::duration_cast<std::chrono::nanoseconds>(t_ie - t_proj).count();

    /* Step 5: Build Tucker tensor with augmented basis and truncate */
    TuckerTensor3D result;
    result.init(n0, n1, n2, R[0], R[1], R[2]);
    result.U[0] = U_aug[0];
    result.U[1] = U_aug[1];
    result.U[2] = U_aug[2];
    result.core = C_total;

    TuckerTensor3D out = result.truncate(tr0, tr1, tr2);
    auto t_ft = clk::now();
    T.aug_final_trunc += std::chrono::duration_cast<std::chrono::nanoseconds>(t_ft - t_ie).count();
    return out;
  }

  /*------------------------------------------------------------------------
   * Dirac-Frenkel ORTHOGONAL tangent projector (Koch & Lubich 2010, Thm 2.2).
   *
   *   δG  = Z ×_k U_k^T
   *   δU_k = P_{U_k}^⊥ (Z ×_{j≠k} U_j^T)_{(k)} C_{(k)}^+
   *
   * For DEIM-sampled Z (slice-callback access), the V-DEIM machinery provides
   * an approximation Phi[k] ≈ W Q_k where W = (Z ×_{j≠k} U_j^T)_{(k)} and Q_k
   * is the orthonormal basis of col(C_{(k)}^T).  The orthogonal alignment then
   * reduces to U_k @ U_k^T @ Phi[k] — equal to U_k @ M_k where
   * M_k = unfold_k(core_interp) @ Q_k (an r_k × r_k matrix).  This is the
   * ONLY structural difference from V-DEIM's oblique projector at this stage.
   *
   * Output rank ≤ 2r per mode, range in T_Y M_r exactly, L²-optimal in F-norm.
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_tucker_orthogonal(
      const TuckerTensor3D& Y,
      std::function<void(int mode, int idx, double* slice_out)> eval_slice,
      int n0, int n1, int n2,
      int tr0, int tr1, int tr2) const {

    int nn[3] = {n0, n1, n2};
    const std::vector<double>& core_to_use = Y.core;
    int rY[3] = {Y.r[0], Y.r[1], Y.r[2]};

    /* ─── Cache mode-k slices once. ─── */
    std::vector<double> raw_slice[3];
    int slice_dim_a[3], slice_dim_b[3];
    for (int k = 0; k < 3; k++) {
      if (k == 0)      { slice_dim_a[k] = n1; slice_dim_b[k] = n2; }
      else if (k == 1) { slice_dim_a[k] = n0; slice_dim_b[k] = n2; }
      else             { slice_dim_a[k] = n0; slice_dim_b[k] = n1; }
      int slice_size = slice_dim_a[k] * slice_dim_b[k];
      raw_slice[k].assign((size_t)rY[k] * slice_size, 0.0);
      for (int a = 0; a < rY[k]; a++)
        eval_slice(k, deim[k].indices[a],
                   &raw_slice[k][(size_t)a * slice_size]);
    }

    /* ─── 1. F_all[a0, a1, a2] = Z[p0[a0], p1[a1], p2[a2]] ─── */
    std::vector<double> F_all((size_t)rY[0] * rY[1] * rY[2], 0.0);
    for (int a0 = 0; a0 < rY[0]; a0++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a2 = 0; a2 < rY[2]; a2++) {
          int slice_off = (size_t)a0 * n1 * n2;
          F_all[a0 + rY[0] * (a1 + rY[1] * a2)] =
              raw_slice[0][slice_off
                            + (size_t)deim[1].indices[a1] * n2
                            + deim[2].indices[a2]];
        }

    /* ─── 2. core_interp = F_all ×_0 interp[0] ×_1 interp[1] ×_2 interp[2] ─── */
    std::vector<double> ci0((size_t)rY[0] * rY[1] * rY[2], 0.0);
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0p = 0; a0p < rY[0]; a0p++) {
          double s = 0.0;
          for (int a0 = 0; a0 < rY[0]; a0++)
            s += interp[0](a0p, a0) * F_all[a0 + rY[0] * (a1 + rY[1] * a2)];
          ci0[a0p + rY[0] * (a1 + rY[1] * a2)] = s;
        }
    std::vector<double> ci1((size_t)rY[0] * rY[1] * rY[2], 0.0);
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1p = 0; a1p < rY[1]; a1p++)
        for (int a0 = 0; a0 < rY[0]; a0++) {
          double s = 0.0;
          for (int a1 = 0; a1 < rY[1]; a1++)
            s += interp[1](a1p, a1) * ci0[a0 + rY[0] * (a1 + rY[1] * a2)];
          ci1[a0 + rY[0] * (a1p + rY[1] * a2)] = s;
        }
    std::vector<double> core_interp((size_t)rY[0] * rY[1] * rY[2], 0.0);
    for (int a2p = 0; a2p < rY[2]; a2p++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++) {
          double s = 0.0;
          for (int a2 = 0; a2 < rY[2]; a2++)
            s += interp[2](a2p, a2) * ci1[a0 + rY[0] * (a1 + rY[1] * a2)];
          core_interp[a0 + rY[0] * (a1 + rY[1] * a2p)] = s;
        }

    /* ─── 3. V-DEIM data per mode (provides Q_k, p_V, inv_V — same as V-DEIM) ─── */
    VDeimData vd[3];
    for (int k = 0; k < 3; k++)
      vd[k] = compute_v_deim_mode(k, core_to_use, rY[0], rY[1], rY[2]);

    /* ─── 4. For each mode k: build Phi[k] from V-DEIM, then orthogonal alignment ─── */
    DenseMat U_perp[3];
    DenseMat SV_Q[3];
    int s_rank[3];

    for (int k = 0; k < 3; k++) {
      int rk = rY[k];
      int n_k = nn[k];
      int l, m_idx, rl, rm_other;
      if (k == 0)      { l = 1; m_idx = 2; rl = rY[1]; rm_other = rY[2]; }
      else if (k == 1) { l = 2; m_idx = 0; rl = rY[2]; rm_other = rY[0]; }
      else             { l = 0; m_idx = 1; rl = rY[0]; rm_other = rY[1]; }

      /* Build F_fib[k] from cached slices (identical to V-DEIM, lines 406-460). */
      DenseMat F_fib(n_k, rk);
      F_fib.set_zero();
      for (int j = 0; j < rk; j++) {
        int p = vd[k].p_V[j];
        int a_l_idx = p % rl;
        int a_m_idx = p / rl;
        int p_m_in_Z = deim[m_idx].indices[a_m_idx];

        const double* sl = raw_slice[l].data()
                             + (size_t)a_l_idx * slice_dim_a[l] * slice_dim_b[l];
        for (int i = 0; i < n_k; i++) {
          int idx_in_slice;
          if (l == 0) {
            if (k == 1) idx_in_slice = i * n2 + p_m_in_Z;
            else        idx_in_slice = p_m_in_Z * n2 + i;
          } else if (l == 1) {
            if (k == 0) idx_in_slice = i * n2 + p_m_in_Z;
            else        idx_in_slice = p_m_in_Z * n2 + i;
          } else {
            if (k == 0) idx_in_slice = i * n1 + p_m_in_Z;
            else        idx_in_slice = p_m_in_Z * n1 + i;
          }
          F_fib(i, j) = sl[idx_in_slice];
        }
      }

      /* Phi = F_fib · inv_V^T   (n_k × rk).  Same as V-DEIM. */
      DenseMat Phi(n_k, rk);
      DenseMat::gemm(F_fib, vd[k].inv_V, Phi, 1.0, 0.0, false, true);

      /* ─── DIRAC-FRENKEL ORTHOGONAL alignment ───
       * V-DEIM:        aligned = U_k @ interp[k] @ Phi[at deim]   (OBLIQUE)
       * Dirac-Frenkel: aligned = U_k @ U_k^T @ Phi                (ORTHOGONAL)
       *
       * Derivation:  Phi ≈ W Q_k where W = (Z ×_{j≠k} U_j^T)_{(k)};
       *   U_k^T Phi ≈ U_k^T W Q_k = unfold_k(Z ×_j U_j^T) Q_k = G_{(k)} Q_k.
       * So U_k^T Phi is the small r_k × r_k mixing matrix, computed cheaply.
       */
      DenseMat UtPhi(rk, rk);
      DenseMat::gemm(factor[k], Phi, UtPhi, 1.0, 0.0, true, false);
      DenseMat aligned;
      DenseMat::gemm(factor[k], UtPhi, aligned);

      /* Phi_mod = Phi - aligned   (= P_{U_k}^⊥ @ Phi, exactly orthogonal to U_k). */
      DenseMat Phi_mod(n_k, rk);
      for (int idx = 0; idx < n_k * rk; idx++)
        Phi_mod.data[idx] = Phi.data[idx] - aligned.data[idx];

      /* SVD: Phi_mod = U_perp_full · diag(sigma) · Vt */
      DenseMat U_perp_full;
      std::vector<double> sigma;
      DenseMat Vt;
      Phi_mod.svd(U_perp_full, sigma, Vt);

      double sigma_max = sigma.empty() ? 0.0 : sigma[0];
      double tol = std::max(n_k, rk) * 2.220446049250313e-16 * sigma_max;
      int s_k = 0;
      for (size_t i = 0; i < sigma.size(); i++) if (sigma[i] > tol) s_k = (int)i + 1;
      if (s_k < 1) s_k = 1;
      s_rank[k] = s_k;

      U_perp[k].resize(n_k, s_k);
      for (int j = 0; j < s_k; j++)
        for (int i = 0; i < n_k; i++)
          U_perp[k](i, j) = U_perp_full(i, j);

      DenseMat SV(s_k, rk);
      for (int j = 0; j < rk; j++)
        for (int i = 0; i < s_k; i++)
          SV(i, j) = sigma[i] * Vt(i, j);

      /* SV_Q[k] = SV · Q_k^T   (s_k × prod_other) — same final form as V-DEIM. */
      DenseMat::gemm(SV, vd[k].Q_k, SV_Q[k], 1.0, 0.0, false, true);
    }

    /* ─── 5. Structured assembly (identical to V-DEIM). ─── */
    int R[3] = {rY[0] + s_rank[0], rY[1] + s_rank[1], rY[2] + s_rank[2]};
    TuckerTensor3D result;
    result.init(n0, n1, n2, R[0], R[1], R[2]);

    for (int k = 0; k < 3; k++) {
      result.U[k].resize(nn[k], R[k]);
      for (int j = 0; j < rY[k]; j++)
        for (int i = 0; i < nn[k]; i++)
          result.U[k](i, j) = factor[k](i, j);
      for (int j = 0; j < s_rank[k]; j++)
        for (int i = 0; i < nn[k]; i++)
          result.U[k](i, rY[k] + j) = U_perp[k](i, j);
    }

    std::fill(result.core.begin(), result.core.end(), 0.0);

    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * a2)] =
              core_interp[a0 + rY[0] * (a1 + rY[1] * a2)];

    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0_p = 0; a0_p < s_rank[0]; a0_p++)
          result.core[(rY[0] + a0_p) + R[0] * (a1 + R[1] * a2)] =
              SV_Q[0](a0_p, a1 + rY[1] * a2);

    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1_p = 0; a1_p < s_rank[1]; a1_p++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * ((rY[1] + a1_p) + R[1] * a2)] =
              SV_Q[1](a1_p, a2 + rY[2] * a0);

    for (int a2_p = 0; a2_p < s_rank[2]; a2_p++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * (rY[2] + a2_p))] =
              SV_Q[2](a2_p, a0 + rY[0] * a1);

    result.reorthogonalize();
    return result.truncate(tr0, tr1, tr2);
  }

  /*------------------------------------------------------------------------
   * Dirac-Frenkel projector for DENSE input Z (no DEIM sampling).
   *
   * Pure Python-toolbox-equivalent implementation for unit testing.  Uses
   * full Z ∈ ℝ^{n0×n1×n2} directly; no slice machinery.  Algorithm mirrors
   * low_rank_toolbox/tucker/tucker.py:603 with method='dirac_frenkel'.
   *
   *   1. core_all  = Z ×_k U_k^T                              (r0, r1, r2)
   *   2. perp_k    = unfold_k(Z ×_{j≠k} U_j^T) - U_k @ unfold_k(core_all)
   *                                                            (n_k × prod_other)
   *   3. Q_k       = qr(unfold_k(Y.core)^T)                    (prod_other × r_k)
   *      perp_k   ← (perp_k @ Q_k) @ Q_k^T                    (rank ≤ r_k)
   *   4. SVD       perp_k = U_perp_k · Σ · V_perp^T            (s_k ≤ r_k)
   *   5. Assemble  factor [U_k | U_perp_k], block-structured core.
   *----------------------------------------------------------------------*/
  static TuckerTensor3D project_tucker_orthogonal_dense(
      const TuckerTensor3D& Y,
      const double* Z,
      int n0, int n1, int n2,
      int tr0, int tr1, int tr2) {

    int nn[3] = {n0, n1, n2};
    int rY[3] = {Y.r[0], Y.r[1], Y.r[2]};

    /* ─── 1. core_all = Z ×_0 U_0^T ×_1 U_1^T ×_2 U_2^T  (r0, r1, r2) ─── */
    /* Sequential mode contractions. */
    std::vector<double> T0((size_t)rY[0] * n1 * n2, 0.0);
    /* T0[a0, j, k] = sum_i U_0(i, a0) * Z[i, j, k] */
    for (int j = 0; j < n1; j++)
      for (int kk = 0; kk < n2; kk++)
        for (int a0 = 0; a0 < rY[0]; a0++) {
          double s = 0.0;
          for (int i = 0; i < n0; i++)
            s += Y.U[0](i, a0) * Z[i * n1 * n2 + j * n2 + kk];
          T0[a0 * n1 * n2 + j * n2 + kk] = s;
        }
    std::vector<double> T1((size_t)rY[0] * rY[1] * n2, 0.0);
    for (int a0 = 0; a0 < rY[0]; a0++)
      for (int kk = 0; kk < n2; kk++)
        for (int a1 = 0; a1 < rY[1]; a1++) {
          double s = 0.0;
          for (int j = 0; j < n1; j++)
            s += Y.U[1](j, a1) * T0[a0 * n1 * n2 + j * n2 + kk];
          T1[a0 * rY[1] * n2 + a1 * n2 + kk] = s;
        }
    std::vector<double> core_all((size_t)rY[0] * rY[1] * rY[2], 0.0);
    /* core_all[a0, a1, a2] in column-major (a0 fast). */
    for (int a0 = 0; a0 < rY[0]; a0++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a2 = 0; a2 < rY[2]; a2++) {
          double s = 0.0;
          for (int kk = 0; kk < n2; kk++)
            s += Y.U[2](kk, a2) * T1[a0 * rY[1] * n2 + a1 * n2 + kk];
          core_all[a0 + rY[0] * (a1 + rY[1] * a2)] = s;
        }

    /* ─── 2. For each mode k: build perp_unfolds[k] (n_k × prod_other) ─── */
    DenseMat perp_unf[3];     /* mode-k orthogonal-projected perp block */
    DenseMat U_perp[3];
    DenseMat SV[3];           /* (s_k × prod_other) — perp block in mode-k unfolding */
    int s_rank[3];

    for (int k = 0; k < 3; k++) {
      int rk = rY[k];
      int n_k = nn[k];
      int l, m_idx, rl, rm_other;
      if (k == 0)      { l = 1; m_idx = 2; rl = rY[1]; rm_other = rY[2]; }
      else if (k == 1) { l = 2; m_idx = 0; rl = rY[2]; rm_other = rY[0]; }
      else             { l = 0; m_idx = 1; rl = rY[0]; rm_other = rY[1]; }
      int prod_other = rl * rm_other;

      /* W = (Z ×_{j!=k} U_j^T)_{(k)}   shape: n_k × prod_other,
       *  with column index = a_l + rl * a_m  (l fast, m slow). */
      DenseMat W(n_k, prod_other);
      W.set_zero();

      /* Contract Z over the two non-k modes.  Use two passes:
       *   step A: contract mode l → tensor of shape (depending on k) with rl in mode l axis
       *   step B: contract mode m_idx → final W
       */
      if (k == 0) {
        /* W[i, a1 + r1*a2] = sum_{j, kk} U_1(j, a1) U_2(kk, a2) Z[i, j, kk] */
        std::vector<double> S((size_t)n0 * rY[1] * n2, 0.0);
        for (int i = 0; i < n0; i++)
          for (int a1 = 0; a1 < rY[1]; a1++)
            for (int kk = 0; kk < n2; kk++) {
              double s = 0.0;
              for (int j = 0; j < n1; j++)
                s += Y.U[1](j, a1) * Z[i * n1 * n2 + j * n2 + kk];
              S[i * rY[1] * n2 + a1 * n2 + kk] = s;
            }
        for (int i = 0; i < n0; i++)
          for (int a2 = 0; a2 < rY[2]; a2++)
            for (int a1 = 0; a1 < rY[1]; a1++) {
              double s = 0.0;
              for (int kk = 0; kk < n2; kk++)
                s += Y.U[2](kk, a2) * S[i * rY[1] * n2 + a1 * n2 + kk];
              W(i, a1 + rY[1] * a2) = s;
            }
      } else if (k == 1) {
        /* W[j, a2 + r2*a0] = sum_{i, kk} U_0(i, a0) U_2(kk, a2) Z[i, j, kk] */
        std::vector<double> S((size_t)n1 * rY[2] * n0, 0.0);
        for (int j = 0; j < n1; j++)
          for (int a2 = 0; a2 < rY[2]; a2++)
            for (int i = 0; i < n0; i++) {
              double s = 0.0;
              for (int kk = 0; kk < n2; kk++)
                s += Y.U[2](kk, a2) * Z[i * n1 * n2 + j * n2 + kk];
              S[j * rY[2] * n0 + a2 * n0 + i] = s;
            }
        for (int j = 0; j < n1; j++)
          for (int a0 = 0; a0 < rY[0]; a0++)
            for (int a2 = 0; a2 < rY[2]; a2++) {
              double s = 0.0;
              for (int i = 0; i < n0; i++)
                s += Y.U[0](i, a0) * S[j * rY[2] * n0 + a2 * n0 + i];
              W(j, a2 + rY[2] * a0) = s;
            }
      } else {
        /* W[kk, a0 + r0*a1] = sum_{i, j} U_0(i, a0) U_1(j, a1) Z[i, j, kk] */
        std::vector<double> S((size_t)n2 * rY[0] * n1, 0.0);
        for (int kk = 0; kk < n2; kk++)
          for (int a0 = 0; a0 < rY[0]; a0++)
            for (int j = 0; j < n1; j++) {
              double s = 0.0;
              for (int i = 0; i < n0; i++)
                s += Y.U[0](i, a0) * Z[i * n1 * n2 + j * n2 + kk];
              S[kk * rY[0] * n1 + a0 * n1 + j] = s;
            }
        for (int kk = 0; kk < n2; kk++)
          for (int a1 = 0; a1 < rY[1]; a1++)
            for (int a0 = 0; a0 < rY[0]; a0++) {
              double s = 0.0;
              for (int j = 0; j < n1; j++)
                s += Y.U[1](j, a1) * S[kk * rY[0] * n1 + a0 * n1 + j];
              W(kk, a0 + rY[0] * a1) = s;
            }
      }

      /* core_all unfolded in mode k: shape (rk × prod_other), col = a_l + rl*a_m. */
      DenseMat coreU_k(rk, prod_other);
      for (int a0 = 0; a0 < rY[0]; a0++)
        for (int a1 = 0; a1 < rY[1]; a1++)
          for (int a2 = 0; a2 < rY[2]; a2++) {
            int row, col;
            if (k == 0)      { row = a0; col = a1 + rY[1] * a2; }
            else if (k == 1) { row = a1; col = a2 + rY[2] * a0; }
            else             { row = a2; col = a0 + rY[0] * a1; }
            coreU_k(row, col) = core_all[a0 + rY[0] * (a1 + rY[1] * a2)];
          }

      /* perp_k = W - U_k @ coreU_k    (n_k × prod_other) */
      DenseMat U_coreU(n_k, prod_other);
      DenseMat::gemm(Y.U[k], coreU_k, U_coreU);
      DenseMat perp_k(n_k, prod_other);
      for (int idx = 0; idx < n_k * prod_other; idx++)
        perp_k.data[idx] = W.data[idx] - U_coreU.data[idx];

      /* ─── Dirac-Frenkel compression: perp_k ← (perp_k @ Q_k) @ Q_k^T ───
       * where Q_k = orth(unfold_k(Y.core)^T)  (prod_other × r_k). */
      DenseMat C_unf_T(prod_other, rk);
      for (int a0 = 0; a0 < rY[0]; a0++)
        for (int a1 = 0; a1 < rY[1]; a1++)
          for (int a2 = 0; a2 < rY[2]; a2++) {
            int row, col;
            if (k == 0)      { row = a1 + rY[1] * a2; col = a0; }
            else if (k == 1) { row = a2 + rY[2] * a0; col = a1; }
            else             { row = a0 + rY[0] * a1; col = a2; }
            C_unf_T(row, col) = Y.core[a0 + rY[0] * (a1 + rY[1] * a2)];
          }
      DenseMat Q_k, R_dummy;
      C_unf_T.qr(Q_k, R_dummy);
      int qcols = Q_k.cols;

      /* tmp = perp_k @ Q_k    (n_k × qcols) */
      DenseMat tmp;
      DenseMat::gemm(perp_k, Q_k, tmp);
      /* perp_k_compressed = tmp @ Q_k^T  (n_k × prod_other) */
      DenseMat perp_compressed(n_k, prod_other);
      DenseMat::gemm(tmp, Q_k, perp_compressed, 1.0, 0.0, false, true);

      perp_unf[k] = perp_compressed;

      /* SVD perp_compressed = U_perp_full · diag(sigma) · Vt */
      DenseMat U_perp_full;
      std::vector<double> sigma;
      DenseMat Vt;
      perp_compressed.svd(U_perp_full, sigma, Vt);

      double sigma_max = sigma.empty() ? 0.0 : sigma[0];
      double tol = std::max(n_k, prod_other) * 2.220446049250313e-16 * sigma_max;
      int s_k = 0;
      for (size_t i = 0; i < sigma.size(); i++) if (sigma[i] > tol) s_k = (int)i + 1;
      if (s_k < 1) s_k = 1;
      s_rank[k] = s_k;

      U_perp[k].resize(n_k, s_k);
      for (int j = 0; j < s_k; j++)
        for (int i = 0; i < n_k; i++)
          U_perp[k](i, j) = U_perp_full(i, j);

      SV[k].resize(s_k, prod_other);
      for (int j = 0; j < prod_other; j++)
        for (int i = 0; i < s_k; i++)
          SV[k](i, j) = sigma[i] * Vt(i, j);
    }

    /* ─── 3. Structured assembly. ─── */
    int R[3] = {rY[0] + s_rank[0], rY[1] + s_rank[1], rY[2] + s_rank[2]};
    TuckerTensor3D result;
    result.init(n0, n1, n2, R[0], R[1], R[2]);

    for (int k = 0; k < 3; k++) {
      result.U[k].resize(nn[k], R[k]);
      for (int j = 0; j < rY[k]; j++)
        for (int i = 0; i < nn[k]; i++)
          result.U[k](i, j) = Y.U[k](i, j);
      for (int j = 0; j < s_rank[k]; j++)
        for (int i = 0; i < nn[k]; i++)
          result.U[k](i, rY[k] + j) = U_perp[k](i, j);
    }

    std::fill(result.core.begin(), result.core.end(), 0.0);

    /* Block 0: core_all in the (r0, r1, r2) corner. */
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * a2)] =
              core_all[a0 + rY[0] * (a1 + rY[1] * a2)];

    /* Off-diagonal blocks: SV[k] in the appropriate mode-k slab. */
    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0_p = 0; a0_p < s_rank[0]; a0_p++)
          result.core[(rY[0] + a0_p) + R[0] * (a1 + R[1] * a2)] =
              SV[0](a0_p, a1 + rY[1] * a2);

    for (int a2 = 0; a2 < rY[2]; a2++)
      for (int a1_p = 0; a1_p < s_rank[1]; a1_p++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * ((rY[1] + a1_p) + R[1] * a2)] =
              SV[1](a1_p, a2 + rY[2] * a0);

    for (int a2_p = 0; a2_p < s_rank[2]; a2_p++)
      for (int a1 = 0; a1 < rY[1]; a1++)
        for (int a0 = 0; a0 < rY[0]; a0++)
          result.core[a0 + R[0] * (a1 + R[1] * (rY[2] + a2_p))] =
              SV[2](a2_p, a0 + rY[0] * a1);

    result.reorthogonalize();
    return result.truncate(tr0, tr1, tr2);
  }


  /*------------------------------------------------------------------------
   * Runtime dispatch between V-DEIM (2r), 3r-augmented, Dirac-Frenkel (2r),
   * the rank-based Adaptive selector, and the dense Dirac-Frenkel check.
   *
   * VDeim2r and Orthogonal2r use Y.core for their per-mode Q_k bases.
   * Augmented3r ignores Y entirely (uses only build()-cached state).
   * Adaptive is normally substituted to VDeim2r/Augmented3r upstream (in
   * PERKIntegrator::effective_projector_kind); reaching dispatch with
   * Adaptive falls back to Augmented3r (the safer rank-tight branch).
   *----------------------------------------------------------------------*/
  TuckerTensor3D project_tucker_dispatch(
      const TuckerTensor3D& Y,
      std::function<void(int mode, int idx, double* slice_out)> eval_slice,
      int n0, int n1, int n2,
      int tr0, int tr1, int tr2,
      ProjectorKind kind) const {
    switch (kind) {
      case ProjectorKind::VDeim2r:
        return project_tucker_interpolatory(Y, eval_slice,
                                             n0, n1, n2, tr0, tr1, tr2);
      case ProjectorKind::Augmented3r:
        return project_tucker_augmented(eval_slice,
                                         n0, n1, n2, tr0, tr1, tr2);
      case ProjectorKind::Orthogonal2r:
        return project_tucker_orthogonal(Y, eval_slice,
                                          n0, n1, n2, tr0, tr1, tr2);
      case ProjectorKind::Adaptive:
        return project_tucker_augmented(eval_slice,
                                         n0, n1, n2, tr0, tr1, tr2);
      case ProjectorKind::OrthogonalDense: {
        /* The mode-0 slice layout [j * n2 + k] is that of the row-major
         * dense tensor, so the n0 slices tile Z directly. */
        std::vector<double> Z((size_t)n0 * n1 * n2);
        for (int i = 0; i < n0; i++)
          eval_slice(0, i, &Z[(size_t)i * n1 * n2]);
        return project_tucker_orthogonal_dense(Y, Z.data(), n0, n1, n2,
                                                tr0, tr1, tr2);
      }
    }
    /* unreachable */
    return TuckerTensor3D{};
  }
};

#endif /* DEIM_H */
