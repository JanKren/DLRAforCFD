/*============================================================================
 * scaling_probe.cpp -- cost of a step of the fixed-rank DLRA far beyond the
 * grids of Figure 6 (complexity check, 2026-12-03)
 *
 *   scaling_probe N [r=16] [steps=2] [Re=100]
 *
 * Start: a smooth divergence-free field of rank r built in Tucker form (no
 * full-grid array): u = curl_h psi on the MAC grid, each stream component a
 * rank-r/2 Tucker tensor with orthonormal sine-mode factors and a core
 * decaying like exp(-(a+b+c)/2), scaled to RMS velocity 0.1, so every velocity
 * component has rank r and D_h u = 0 to round-off.  The production step
 * (PERK2, interpolatory projection, two corrections; step_piso_tucker) is
 * taken `steps` times with the step rule of the cavity runs; the last step is
 * timed.  This measures cost and memory only; the field is not a flow.
 *
 * Output: one line  RESULT N=.. r=.. setup_s=.. step_s=.. rss_mib=.. peak_mib=..
 * (rss: resident after the timed step; peak: getrusage over the process).
 *============================================================================*/
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <string>
#include <algorithm>
#include <sys/resource.h>
#include <unistd.h>
#include "dlra_ns.h"

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double peak_mib() {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_maxrss / 1024.0;   /* KiB on Linux */
}
static double rss_mib() {
  FILE* f = std::fopen("/proc/self/statm", "r");
  long pages = 0, res = 0;
  if (f) { if (std::fscanf(f, "%ld %ld", &pages, &res) != 2) res = 0; std::fclose(f); }
  return res * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
}

/* Orthonormal sine modes on n points: DST-I if n == N-1 (interior faces),
 * DST-II otherwise (cell centres). */
static void sine_factor(DenseMat& U, int n, int r, int N) {
  U = DenseMat(n, r);
  for (int j = 0; j < r; j++) {
    double nrm = 0;
    for (int i = 0; i < n; i++) {
      const double v = (n == N - 1) ? std::sin(M_PI * (j + 1) * (i + 1) / (double)(n + 1))
                                    : std::sin(M_PI * (j + 1) * (i + 0.5) / (double)n);
      U.data[i + (size_t)j * n] = v;
      nrm += v * v;
    }
    nrm = std::sqrt(nrm);
    for (int i = 0; i < n; i++) U.data[i + (size_t)j * n] /= nrm;
  }
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: scaling_probe N [r=16] [steps=2] [Re=100]\n"); return 1; }
  const int N = std::atoi(argv[1]);
  const int r = argc > 2 ? std::atoi(argv[2]) : 16;
  const int steps = argc > 3 ? std::max(1, std::atoi(argv[3])) : 2;
  const double Re = argc > 4 ? std::atof(argv[4]) : 100.0;
  const double h = 1.0 / N, nu = 1.0 / Re;
  const double c_par = [] { const char* e = std::getenv("DLRA_DT_PARABOLIC"); return e ? std::atof(e) : 0.2; }();
  const double dt = c_par > 0.0 ? std::min(c_par * h * h / nu, 0.3 * h) : 0.3 * h;   /* cavity_dt */
  std::printf("scaling_probe N=%d r=%d steps=%d Re=%g dt=%.3e build %s\n", N, r, steps, Re, dt,
#ifdef DLRA_BUILD_COMMIT
              DLRA_BUILD_COMMIT
#else
              "unknown"
#endif
  );
  const double t0 = now_s();
  srand(42);
  DLRAMomentum d;
  d.init(N, N, N, h, h, h, nu, dt, r, r, r, 1.0);
  d.init_pressure(PressureCorrectionSIMPLE::PISO, r, r, r, (N >= 128) ? 50 : 30);
  d.pv_coupling.set_piso();
  std::mt19937 gen(20261202);
  std::normal_distribution<double> g(0.0, 1.0);
  const int rp = std::max(1, r / 2);
  auto make_psi = [&](int n0, int n1, int n2) {
    TuckerTensor3D P(n0, n1, n2, rp, rp, rp);
    for (int k = 0; k < 3; k++) sine_factor(P.U[k], P.n[k], rp, N);
    for (int a = 0; a < rp; a++)
      for (int b = 0; b < rp; b++)
        for (int e = 0; e < rp; e++) P.C(a, b, e) = g(gen) * std::exp(-(a + b + e) / 2.0);
    return P;
  };
  auto apply_D = [&](const TuckerTensor3D& T, int mode) {   /* faces (N-1) -> cells (N) */
    TuckerTensor3D S = T;
    const int rr = T.r[mode];
    DenseMat M(N, rr);
    for (int j = 0; j < rr; j++)
      for (int i = 0; i < N; i++) {
        const double up = (i <= N - 2) ? T.U[mode](i, j) : 0.0;
        const double dn = (i >= 1) ? T.U[mode](i - 1, j) : 0.0;
        M(i, j) = (up - dn) / h;
      }
    S.U[mode] = std::move(M);
    S.n[mode] = N;
    S.reorthogonalize();
    return S;
  };
  TuckerTensor3D px = make_psi(N, N - 1, N - 1), py = make_psi(N - 1, N, N - 1),
                 pz = make_psi(N - 1, N - 1, N);
  TuckerTensor3D vel[3] = {apply_D(pz, 1).subtract(apply_D(py, 2)),
                           apply_D(px, 2).subtract(apply_D(pz, 0)),
                           apply_D(py, 0).subtract(apply_D(px, 1))};
  double n2 = 0;
  for (int c = 0; c < 3; c++) {
    if (vel[c].n[0] != d.Y[c].n[0] || vel[c].n[1] != d.Y[c].n[1] || vel[c].n[2] != d.Y[c].n[2]) {
      std::printf("dimension mismatch for component %d\n", c);
      return 1;
    }
    const double a = vel[c].frobenius_norm();
    n2 += a * a;
  }
  const double s = 0.1 * std::sqrt(3.0 * N * (double)N * (double)N / n2);
  for (int c = 0; c < 3; c++) {
    for (auto& v : vel[c].core) v *= s;
    d.Y[c] = std::move(vel[c]);
  }
  const double t_setup = now_s() - t0;
  std::printf("  start ranks u (%d,%d,%d), setup %.2f s, resident %.1f MiB\n", d.Y[0].r[0],
              d.Y[0].r[1], d.Y[0].r[2], t_setup, rss_mib());
  std::fflush(stdout);
  double t_last = 0.0;
  RoundProfile& prof = g_round_profile();   /* counts with DLRA_ROUND_PROFILE=1 */
  for (int k = 0; k < steps; k++) {
    long c0[RoundProfile::NSITE], q0[RoundProfile::NSITE];
    for (int s = 0; s < RoundProfile::NSITE; s++) { c0[s] = prof.calls[s]; q0[s] = prof.retries[s]; }
    const double t1 = now_s();
    d.step_piso_tucker();
    t_last = now_s() - t1;
    std::printf("  step %d: %.3f s, resident %.1f MiB", k + 1, t_last, rss_mib());
    if (prof.enabled)
      std::printf("; roundings repeated at doubled width / calls: phi %ld/%ld, fused %ld/%ld, "
                  "poisson %ld/%ld", prof.retries[RoundProfile::PHI] - q0[RoundProfile::PHI],
                  prof.calls[RoundProfile::PHI] - c0[RoundProfile::PHI],
                  prof.retries[RoundProfile::FUSED] - q0[RoundProfile::FUSED],
                  prof.calls[RoundProfile::FUSED] - c0[RoundProfile::FUSED],
                  prof.retries[RoundProfile::POISSON] - q0[RoundProfile::POISSON],
                  prof.calls[RoundProfile::POISSON] - c0[RoundProfile::POISSON]);
    std::printf("\n");
    std::fflush(stdout);
  }
  double un = 0;
  for (int c = 0; c < 3; c++) { const double a = d.Y[c].frobenius_norm(); un += a * a; }
  std::printf("  ranks u (%d,%d,%d), rms velocity %.4e\n", d.Y[0].r[0], d.Y[0].r[1], d.Y[0].r[2],
              std::sqrt(un / (3.0 * N * (double)N * (double)N)));
  std::printf("RESULT N=%d r=%d setup_s=%.3f step_s=%.3f rss_mib=%.1f peak_mib=%.1f\n", N, r,
              t_setup, t_last, rss_mib(), peak_mib());
  return 0;
}
