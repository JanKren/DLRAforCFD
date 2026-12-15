/*============================================================================
 * test_fine_start.cpp -- the helpers of the akfine mode (fine_start.h)
 *============================================================================
 *
 * Checks, on random MAC components of non-cubic size:
 *   1. prolonging the three factors of a full-rank Tucker tensor equals the
 *      dense spectral interpolation mac_interpolate_component (Ns -> Nd for
 *      refinement, coarsening and Ns = Nd), to round-off;
 *   2. the same for a truncated (rank-r) Tucker tensor against the dense
 *      interpolation of its own reconstruction;
 *   3. tucker_fiber equals the fibers of the dense reconstruction;
 *   4. mac_kinetic_energy equals FOMSolver::kinetic_energy's formula
 *      evaluated on the dense arrays.
 * Requires a build with FFT=fftw (DLRA_WITH_FFTW).
 *============================================================================*/
/* the dense reference mac_interpolate_component lives in fom_fft.h, which
 * needs FOMSolver from benchmark_dlra.cpp (as in test_fom_cache) */
#define main benchmark_main
#include "benchmark_dlra.cpp"
#undef main
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include "fine_start.h"

static std::mt19937 gen(11);
static int fails = 0;

static double rel(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); i++) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
  return std::sqrt(d / (n + 1e-300));
}
static void check(const char* what, double err, double tol) {
  const bool ok = err < tol;
  if (!ok) fails++;
  std::printf("  %-62s %.2e  %s\n", what, err, ok ? "ok" : "FAIL");
}
static size_t csize(int c, int N) { return (size_t)(N - (c == 0)) * (N - (c == 1)) * (N - (c == 2)); }
static std::vector<double> random_field(int c, int N) {
  std::normal_distribution<double> g(0.0, 1.0);
  std::vector<double> x(csize(c, N));
  for (double& v : x) v = g(gen);
  return x;
}

int main() {
  std::printf("test_fine_start: factor-wise prolongation, fibers, kinetic energy\n");
  const int pairs[][2] = {{12, 20}, {16, 32}, {20, 12}, {14, 14}};
  for (const auto& pr : pairs) {
    const int Ns = pr[0], Nd = pr[1];
    for (int c = 0; c < 3; c++) {
      std::vector<double> x = random_field(c, Ns);
      const int n0 = Ns - (c == 0), n1 = Ns - (c == 1), n2 = Ns - (c == 2);
      /* 1. full rank */
      TuckerTensor3D T = TuckerTensor3D::hosvd(x.data(), n0, n1, n2, n0, n1, n2);
      TuckerTensor3D P = prolong_component(c, Ns, Nd, T);
      std::vector<double> got(csize(c, Nd)), want(csize(c, Nd));
      P.to_full(got.data());
      mac_interpolate_component(c, Ns, x.data(), Nd, want.data());
      char msg[128];
      std::snprintf(msg, sizeof msg, "full rank, comp %d, N %d -> %d", c, Ns, Nd);
      check(msg, rel(got, want), 1e-12);
      /* 2. truncated */
      const int r = 5;
      TuckerTensor3D Tr = TuckerTensor3D::hosvd(x.data(), n0, n1, n2, r, r, r);
      std::vector<double> xr(x.size());
      Tr.to_full(xr.data());
      TuckerTensor3D Pr = prolong_component(c, Ns, Nd, Tr);
      Pr.to_full(got.data());
      mac_interpolate_component(c, Ns, xr.data(), Nd, want.data());
      std::snprintf(msg, sizeof msg, "rank %d, comp %d, N %d -> %d", r, c, Ns, Nd);
      check(msg, rel(got, want), 1e-12);
    }
  }
  /* 3. fibers */
  {
    const int N = 13;
    std::vector<double> x = random_field(1, N);
    const int n[3] = {N, N - 1, N};
    TuckerTensor3D T = TuckerTensor3D::hosvd(x.data(), n[0], n[1], n[2], 4, 3, 5);
    std::vector<double> full(x.size());
    T.to_full(full.data());
    double err = 0.0;
    for (int mode = 0; mode < 3; mode++) {
      const int o1 = (mode == 0) ? 1 : 0, o2 = (mode == 2) ? 1 : 2;
      const int i1 = n[o1] / 3, i2 = (2 * n[o2]) / 3;
      std::vector<double> fib = tucker_fiber(T, mode, i1, i2);
      for (int i = 0; i < n[mode]; i++) {
        int idx[3];
        idx[mode] = i; idx[o1] = i1; idx[o2] = i2;
        const double v = full[((size_t)idx[0] * n[1] + idx[1]) * n[2] + idx[2]];
        err = std::max(err, std::fabs(fib[i] - v));
      }
    }
    check("tucker_fiber against the dense reconstruction (max abs)", err, 1e-12);
  }
  /* 4. kinetic energy */
  {
    const int N = 11;
    const double h = 1.0 / N;
    TuckerTensor3D Y[3];
    std::vector<double> d[3];
    for (int c = 0; c < 3; c++) {
      std::vector<double> x = random_field(c, N);
      Y[c] = TuckerTensor3D::hosvd(x.data(), N - (c == 0), N - (c == 1), N - (c == 2), 4, 4, 4);
      d[c].resize(x.size());
      Y[c].to_full(d[c].data());
    }
    auto at = [&](int c, int i, int j, int k) -> double {   /* face value, walls zero */
      int idx[3] = {i, j, k};
      if (idx[c] == 0 || idx[c] == N) return 0.0;
      idx[c] -= 1;
      const int n1 = N - (c == 1), n2 = N - (c == 2);
      return d[c][((size_t)idx[0] * n1 + idx[1]) * n2 + idx[2]];
    };
    double ke = 0.0;
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++)
        for (int k = 0; k < N; k++) {
          const double uc = 0.5 * (at(0, i, j, k) + at(0, i + 1, j, k));
          const double vc = 0.5 * (at(1, i, j, k) + at(1, i, j + 1, k));
          const double wc = 0.5 * (at(2, i, j, k) + at(2, i, j, k + 1));
          ke += uc * uc + vc * vc + wc * wc;
        }
    ke *= 0.5 * h * h * h;
    check("mac_kinetic_energy against the dense formula (relative)",
          std::fabs(mac_kinetic_energy(Y, h) - ke) / ke, 1e-12);
  }
  std::printf("test_fine_start: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
