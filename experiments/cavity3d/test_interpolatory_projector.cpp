/*============================================================================
 * test_interpolatory_projector.cpp — Algebraic regression tests for the
 * V-DEIM (Eq. 34 / Algorithm 2 of arXiv:2510.19518) interpolatory tangent
 * projector.  This is the only projector kept in the codebase after the
 * 2r-vs-3r sweep on 2026-05-05.
 *
 * Four checks:
 *   1. V-DEIM Algorithm 2 produces correctly-shaped p_V, inv_V, Q_k.
 *   2. Project a tangent vector — must be reproduced to machine precision.
 *   3. Idempotence: P_Y[P_Y[Z]] == P_Y[Z] in dense form.
 *   4. Pre-truncation rank ≤ 2r per mode by construction.
 *
 * Compile (from experiments/cavity3d/):
 *   make test_interpolatory_projector
 * Run:
 *   ./test_interpolatory_projector
 *============================================================================*/

#include "tucker.h"
#include "deim.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <cassert>
#include <algorithm>
#include <functional>

/*----------------------------------------------------------------------------
 * Helpers
 *----------------------------------------------------------------------------*/

static double frobenius(const std::vector<double>& X) {
  double s = 0.0;
  for (auto v : X) s += v * v;
  return std::sqrt(s);
}

static double rel_frob_error(const std::vector<double>& A,
                              const std::vector<double>& B) {
  assert(A.size() == B.size());
  double err = 0.0, refn = 0.0;
  for (size_t i = 0; i < A.size(); i++) {
    double d = A[i] - B[i];
    err += d * d;
    refn += A[i] * A[i];
  }
  if (refn == 0.0) return std::sqrt(err);
  return std::sqrt(err / refn);
}

static TuckerTensor3D make_random_tucker(int n0, int n1, int n2,
                                          int r0, int r1, int r2,
                                          unsigned seed) {
  srand(seed);
  TuckerTensor3D T;
  T.init(n0, n1, n2, r0, r1, r2);

  /* Random core in [-0.5, 0.5] */
  for (auto& v : T.core)
    v = (double)rand() / RAND_MAX - 0.5;

  /* Orthonormal factors via QR of random */
  int nn[3] = {n0, n1, n2};
  int rr[3] = {r0, r1, r2};
  for (int k = 0; k < 3; k++) {
    DenseMat M(nn[k], rr[k]);
    for (int i = 0; i < nn[k] * rr[k]; i++)
      M.data[i] = (double)rand() / RAND_MAX - 0.5;
    DenseMat Q, R;
    M.qr(Q, R);
    T.U[k] = Q;
  }
  return T;
}

static std::vector<double> make_random_dense(int n0, int n1, int n2,
                                              unsigned seed) {
  srand(seed);
  std::vector<double> X((size_t)n0 * n1 * n2);
  for (auto& v : X) v = (double)rand() / RAND_MAX - 0.5;
  return X;
}

/* Build the slice-callback that the projectors expect, reading from a
 * dense row-major tensor Z[i * n1 * n2 + j * n2 + k]. */
static std::function<void(int, int, double*)>
make_slice_callback(const std::vector<double>& Z, int n0, int n1, int n2) {
  return [Z_ref = Z, n0, n1, n2](int mode, int idx, double* slice_out) {
    if (mode == 0) {
      for (int j = 0; j < n1; j++)
        for (int k = 0; k < n2; k++)
          slice_out[j * n2 + k] = Z_ref[idx * (size_t)n1 * n2 + j * n2 + k];
    } else if (mode == 1) {
      for (int i = 0; i < n0; i++)
        for (int k = 0; k < n2; k++)
          slice_out[i * n2 + k] = Z_ref[i * (size_t)n1 * n2 + idx * n2 + k];
    } else {
      for (int i = 0; i < n0; i++)
        for (int j = 0; j < n1; j++)
          slice_out[i * n1 + j] = Z_ref[i * (size_t)n1 * n2 + j * n2 + idx];
    }
  };
}

/*----------------------------------------------------------------------------
 * Test 1: V-DEIM shapes and inv property.
 *----------------------------------------------------------------------------*/
static void test_interpolatory_projector_shapes() {
  printf("============================================================\n");
  printf("Test 1: V-DEIM shapes and inv property\n");
  printf("============================================================\n");

  int n0 = 16, n1 = 16, n2 = 16;
  int r0 = 4, r1 = 4, r2 = 4;

  TuckerTensor3D Y = make_random_tucker(n0, n1, n2, r0, r1, r2, 17);

  ObliqueTuckerProjector P;
  DenseMat U_factors[3] = {Y.U[0], Y.U[1], Y.U[2]};
  P.build(U_factors);

  for (int k = 0; k < 3; k++) {
    auto vd = P.compute_v_deim_mode(k, Y.core, r0, r1, r2);
    int rk = (k == 0) ? r0 : (k == 1) ? r1 : r2;
    int rl = (k == 0) ? r1 : (k == 1) ? r2 : r0;
    int rm = (k == 0) ? r2 : (k == 1) ? r0 : r1;
    int prod_other = rl * rm;

    printf("  Mode %d: |p_V|=%zu (expect %d), inv_V=%dx%d, Q_k=%dx%d\n",
           k, vd.p_V.size(), rk,
           vd.inv_V.rows, vd.inv_V.cols,
           vd.Q_k.rows, vd.Q_k.cols);

    assert((int)vd.p_V.size() == rk);
    assert(vd.inv_V.rows == rk && vd.inv_V.cols == rk);
    assert(vd.Q_k.rows == prod_other && vd.Q_k.cols == rk);

    /* Verify Q_k is orthonormal: Q_k^T Q_k = I */
    DenseMat QtQ;
    DenseMat::gemm(vd.Q_k, vd.Q_k, QtQ, 1.0, 0.0, true, false);
    double off = 0.0;
    for (int i = 0; i < rk; i++)
      for (int j = 0; j < rk; j++) {
        double expect = (i == j) ? 1.0 : 0.0;
        off += (QtQ(i, j) - expect) * (QtQ(i, j) - expect);
      }
    printf("    ||Q_k^T Q_k - I||_F = %.2e\n", std::sqrt(off));
    assert(std::sqrt(off) < 1e-12);
  }
  printf("  PASSED\n\n");
}

/*----------------------------------------------------------------------------
 * Test 2: V-DEIM reproduces tangent vectors exactly.
 *
 * If T lies in T_Y M_r, the V-DEIM projector P_Y^∠ should return T to
 * machine precision (modulo the final HOSVD truncation).  We construct
 * T as a Tucker tensor sharing Y's factors but with a different core —
 * this is a "core-perturbation" tangent vector at Y.
 *
 * project_tucker_interpolatory implements Eq. (34) of arXiv:2510.19518 —
 * the exact interpolatory tangent-space projector.  Cross-validation
 * against the Python low_rank_toolbox reference lives in
 * cross_validate_projector.cpp.
 *----------------------------------------------------------------------*/
static void test_tangent_reproduction() {
  printf("============================================================\n");
  printf("Test 2: V-DEIM reproduces tangent vectors exactly\n");
  printf("============================================================\n");

  int n0 = 16, n1 = 16, n2 = 16;
  int r0 = 4, r1 = 4, r2 = 4;

  TuckerTensor3D Y = make_random_tucker(n0, n1, n2, r0, r1, r2, 23);

  /* T = Tucker with Y's factors but a different (random) core.
   * This lies in the "core perturbation" subspace of T_Y M_r. */
  TuckerTensor3D T;
  T.init(n0, n1, n2, r0, r1, r2);
  for (int k = 0; k < 3; k++) T.U[k] = Y.U[k];
  srand(101);
  for (auto& v : T.core) v = (double)rand() / RAND_MAX - 0.5;

  /* Dense reconstruction of T → use as the rhs Z. */
  std::vector<double> Tdense((size_t)n0 * n1 * n2);
  T.to_full(Tdense.data());

  ObliqueTuckerProjector P;
  DenseMat U_factors[3] = {Y.U[0], Y.U[1], Y.U[2]};
  P.build(U_factors);

  auto cb = make_slice_callback(Tdense, n0, n1, n2);

  int tr_big = 32;
  TuckerTensor3D P_T = P.project_tucker_interpolatory(
      Y, cb, n0, n1, n2, tr_big, tr_big, tr_big);
  std::vector<double> P_dense((size_t)n0 * n1 * n2);
  P_T.to_full(P_dense.data());

  double err = rel_frob_error(Tdense, P_dense);
  printf("  V-DEIM output ranks: (%d, %d, %d)\n",
         P_T.r[0], P_T.r[1], P_T.r[2]);
  printf("  rel ||P[T] - T||_F / ||T||_F = %.2e   (T ∈ T_Y M_r)\n", err);
  assert(err < 1e-10);

  printf("  PASSED\n\n");
}

/*----------------------------------------------------------------------------
 * Test 3: idempotence.  P_Y[P_Y[Z]] == P_Y[Z] in dense form.
 *----------------------------------------------------------------------------*/
static void test_idempotence() {
  printf("============================================================\n");
  printf("Test 3: V-DEIM idempotence\n");
  printf("============================================================\n");

  int n0 = 16, n1 = 16, n2 = 16;
  int r0 = 4, r1 = 4, r2 = 4;

  TuckerTensor3D Y = make_random_tucker(n0, n1, n2, r0, r1, r2, 31);
  std::vector<double> Z = make_random_dense(n0, n1, n2, 53);

  ObliqueTuckerProjector P;
  DenseMat U_factors[3] = {Y.U[0], Y.U[1], Y.U[2]};
  P.build(U_factors);

  auto cb_Z = make_slice_callback(Z, n0, n1, n2);

  /* First projection (large target rank to avoid truncation loss) */
  int tr_big = 16;
  TuckerTensor3D P1 = P.project_tucker_interpolatory(
      Y, cb_Z, n0, n1, n2, tr_big, tr_big, tr_big);
  std::vector<double> p1((size_t)n0 * n1 * n2);
  P1.to_full(p1.data());

  /* Second projection: feed P1 in dense form back through the projector */
  auto cb_P1 = make_slice_callback(p1, n0, n1, n2);
  TuckerTensor3D P2 = P.project_tucker_interpolatory(
      Y, cb_P1, n0, n1, n2, tr_big, tr_big, tr_big);
  std::vector<double> p2((size_t)n0 * n1 * n2);
  P2.to_full(p2.data());

  double err = rel_frob_error(p1, p2);
  printf("  rel ||P[P[Z]] - P[Z]||_F / ||P[Z]||_F = %.2e\n", err);
  assert(err < 1e-9);

  printf("  PASSED\n\n");
}

/*----------------------------------------------------------------------------
 * Test 4: pre-truncation rank ≤ 2r per mode.
 *
 * Run V-DEIM with target ranks set so high that truncate() is a no-op
 * (the output rank from structured assembly is at most 2r per mode);
 * verify the resulting Tucker has multilinear rank ≤ 2r in every mode.
 *----------------------------------------------------------------------*/
static void test_rank_bound_2r() {
  printf("============================================================\n");
  printf("Test 4: pre-truncation rank ≤ 2r per mode\n");
  printf("============================================================\n");

  int n0 = 16, n1 = 16, n2 = 16;
  int r0 = 4, r1 = 4, r2 = 4;

  TuckerTensor3D Y = make_random_tucker(n0, n1, n2, r0, r1, r2, 67);
  std::vector<double> Z = make_random_dense(n0, n1, n2, 89);

  ObliqueTuckerProjector P;
  DenseMat U_factors[3] = {Y.U[0], Y.U[1], Y.U[2]};
  P.build(U_factors);

  auto cb = make_slice_callback(Z, n0, n1, n2);

  /* tr huge → truncate() is min(tr, current rank) = current rank, no-op */
  int tr_huge = 100;
  TuckerTensor3D Pv = P.project_tucker_interpolatory(
      Y, cb, n0, n1, n2, tr_huge, tr_huge, tr_huge);

  printf("  V-DEIM output ranks: (%d, %d, %d)  bound: (≤%d, ≤%d, ≤%d)\n",
         Pv.r[0], Pv.r[1], Pv.r[2], 2 * r0, 2 * r1, 2 * r2);
  assert(Pv.r[0] <= 2 * r0);
  assert(Pv.r[1] <= 2 * r1);
  assert(Pv.r[2] <= 2 * r2);

  printf("  PASSED\n\n");
}

/*----------------------------------------------------------------------------
 * Main
 *----------------------------------------------------------------------------*/
int main() {
  setvbuf(stdout, NULL, _IONBF, 0);  /* line-buffered output survives abort() */

  printf("\n");
  printf("============================================================\n");
  printf("  Interpolatory tangent projector — unit tests\n");
  printf("============================================================\n\n");

  test_interpolatory_projector_shapes();
  test_tangent_reproduction();
  test_idempotence();
  test_rank_bound_2r();

  printf("============================================================\n");
  printf("  All interpolatory-projector tests passed.\n");
  printf("============================================================\n\n");
  return 0;
}
