/*============================================================================
 * test_nmode_blas.cpp — TuckerTensor3D::nmode_product_inplace (dgemm path)
 *============================================================================
 *
 * Regression guard for the BLAS rewrite of the n-mode core product.  The
 * scalar triple-loop version that shipped before is reproduced verbatim below
 * as nmode_reference() and both are run on the same random inputs.
 *
 * The shape sweep must keep p != rm covered in both directions: the output
 * rank of a mode product is the row count of M and is NOT tied to the input
 * rank (reorthogonalize() and inner_product() both rely on that), so a bug
 * that only shows up for rectangular M would otherwise pass unnoticed.
 * r = 1 is included because a mode of extent 1 degenerates the dgemm leading
 * dimensions.
 *============================================================================*/
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include "tucker.h"

/* Pre-BLAS implementation, kept here as the oracle. */
static void nmode_reference(const std::vector<double>& core_in,
                            const int r_in[3],
                            const DenseMat& M, int mode,
                            std::vector<double>& core_out, int r_out[3]) {
  int r0 = r_in[0], r1 = r_in[1], r2 = r_in[2];
  int p = M.rows;
  int rm = r_in[mode];
  auto Cin = [&](int a, int b, int c) { return core_in[a + r0 * (b + r1 * c)]; };

  r_out[0] = r0; r_out[1] = r1; r_out[2] = r2;

  if (mode == 0) {
    core_out.assign(p * r1 * r2, 0.0);
    for (int c = 0; c < r2; c++)
      for (int b = 0; b < r1; b++)
        for (int ap = 0; ap < p; ap++) {
          double sum = 0.0;
          for (int a = 0; a < rm; a++)
            sum += M(ap, a) * Cin(a, b, c);
          core_out[ap + p * (b + r1 * c)] = sum;
        }
    r_out[0] = p;
  } else if (mode == 1) {
    core_out.assign(r0 * p * r2, 0.0);
    for (int c = 0; c < r2; c++)
      for (int bp = 0; bp < p; bp++)
        for (int a = 0; a < r0; a++) {
          double sum = 0.0;
          for (int b = 0; b < rm; b++)
            sum += M(bp, b) * Cin(a, b, c);
          core_out[a + r0 * (bp + p * c)] = sum;
        }
    r_out[1] = p;
  } else {
    core_out.assign(r0 * r1 * p, 0.0);
    for (int cp = 0; cp < p; cp++)
      for (int b = 0; b < r1; b++)
        for (int a = 0; a < r0; a++) {
          double sum = 0.0;
          for (int c = 0; c < rm; c++)
            sum += M(cp, c) * Cin(a, b, c);
          core_out[a + r0 * (b + r1 * cp)] = sum;
        }
    r_out[2] = p;
  }
}

int main() {
  std::mt19937 gen(20260828);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);

  /* (r0, r1, r2) shapes: cubic, flat, needle, and single-extent modes. */
  const int shapes[][3] = {
    {4, 4, 4}, {3, 5, 2}, {7, 2, 6}, {1, 5, 4}, {5, 1, 4}, {5, 4, 1},
    {1, 1, 6}, {1, 1, 1}, {8, 9, 3}, {2, 12, 2}, {16, 4, 5}
  };
  const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
  /* p relative to rm: shrink, grow, equal, rank-1 output. */
  const int p_offsets[] = {-2, -1, 0, 1, 3};
  const int n_off = (int)(sizeof(p_offsets) / sizeof(p_offsets[0]));

  double worst_rel = 0.0, chained_rel = 0.0;
  int worst[5] = {0, 0, 0, 0, 0};
  long n_cases = 0;

  for (int s = 0; s < n_shapes; s++) {
    for (int mode = 0; mode < 3; mode++) {
      int rm = shapes[s][mode];
      for (int o = 0; o < n_off; o++) {
        int p = rm + p_offsets[o];
        if (p < 1) continue;

        TuckerTensor3D X;
        X.init(11, 13, 9, shapes[s][0], shapes[s][1], shapes[s][2]);
        for (auto& v : X.core) v = dist(gen);

        DenseMat M(p, rm);
        for (int j = 0; j < rm; j++)
          for (int i = 0; i < p; i++) M(i, j) = dist(gen);

        int r_in[3] = {X.r[0], X.r[1], X.r[2]};
        std::vector<double> ref_core;
        int r_ref[3];
        nmode_reference(X.core, r_in, M, mode, ref_core, r_ref);

        X.nmode_product_inplace(M, mode);
        n_cases++;

        if (X.core.size() != ref_core.size()) {
          std::printf("FAIL size: shape (%d,%d,%d) mode %d p %d: %zu vs %zu\n",
                      r_in[0], r_in[1], r_in[2], mode, p,
                      X.core.size(), ref_core.size());
          return 1;
        }
        for (int k = 0; k < 3; k++)
          if (X.r[k] != r_ref[k]) {
            std::printf("FAIL rank: shape (%d,%d,%d) mode %d p %d: "
                        "r[%d] %d vs %d\n",
                        r_in[0], r_in[1], r_in[2], mode, p, k, X.r[k], r_ref[k]);
            return 1;
          }

        /* Relative in the Frobenius sense; entrywise magnitudes vary with rm. */
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref_core.size(); i++) {
          double d = X.core[i] - ref_core[i];
          num += d * d;
          den += ref_core[i] * ref_core[i];
        }
        double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
        if (rel > worst_rel) {
          worst_rel = rel;
          worst[0] = r_in[0]; worst[1] = r_in[1]; worst[2] = r_in[2];
          worst[3] = mode;    worst[4] = p;
        }
      }
    }
  }

  /* Chained products: exercises the r[mode] update feeding the next call. */
  {
    TuckerTensor3D X;
    X.init(10, 10, 10, 6, 4, 5);
    for (auto& v : X.core) v = dist(gen);
    std::vector<double> cur = X.core;
    int rcur[3] = {6, 4, 5};
    const int seq[][2] = {{0, 9}, {2, 2}, {1, 7}, {0, 3}, {1, 1}, {2, 6}};
    for (int t = 0; t < 6; t++) {
      int mode = seq[t][0], p = seq[t][1];
      DenseMat M(p, rcur[mode]);
      for (int j = 0; j < M.cols; j++)
        for (int i = 0; i < p; i++) M(i, j) = dist(gen);
      std::vector<double> nxt;
      int rnxt[3];
      nmode_reference(cur, rcur, M, mode, nxt, rnxt);
      cur = nxt;
      for (int k = 0; k < 3; k++) rcur[k] = rnxt[k];
      X.nmode_product_inplace(M, mode);
      n_cases++;
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < cur.size(); i++) {
      double d = X.core[i] - cur[i];
      num += d * d; den += cur[i] * cur[i];
    }
    double rel = std::sqrt(num / den);
    std::printf("chained (6 products, mixed modes): rel = %.3e\n", rel);
    chained_rel = rel;
  }

  std::printf("sweep: %ld cases, worst relative error %.3e "
              "(shape %d,%d,%d mode %d p %d)\n",
              n_cases, worst_rel, worst[0], worst[1], worst[2],
              worst[3], worst[4]);
  worst_rel = std::max(worst_rel, chained_rel);

  if (!(worst_rel < 1e-14)) {
    std::printf("FAIL: worst relative error %.3e exceeds 1e-14\n", worst_rel);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
