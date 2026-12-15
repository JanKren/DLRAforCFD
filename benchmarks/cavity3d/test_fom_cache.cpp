// Cache identity regression: a cache copied to another method's name must
// still be rejected by its header. No flow integration is needed.
#define main benchmark_main
#include "benchmark_dlra.cpp"
#undef main
#include <cassert>
#include <sys/stat.h>

int main() {
  char scratch[] = "/tmp/dlra-cache-test-XXXXXX";
  assert(mkdtemp(scratch));
  assert(chdir(scratch) == 0);
  assert(mkdir("data", 0700) == 0);
  unsetenv("DLRA_FOM_CACHE_SUFFIX");
  unsetenv("DLRA_DT_PARABOLIC");
  unsetenv("DLRA_SYNC_STAGES");
  setenv("DLRA_REF", "fft:etd2:inc", 1);

  FOMSolver sync;
  sync.init(4, 4, 4, .25, .25, .25, .01, .001, 1.0);
  sync.u_int[0] = .125;
  fom_cache_save(4, 100, sync);
  const std::string sync_path = fom_cache_path(4, 100);
  sync.u_int[0] = 0;
  assert(fom_cache_load(4, 100, sync));
  assert(sync.u_int[0] == .125);

  setenv("DLRA_SYNC_STAGES", "0", 1);
  FOMSolver sweep;
  sweep.init(4, 4, 4, .25, .25, .25, .01, .001, 1.0);
  const std::string sweep_path = fom_cache_path(4, 100);
  assert(sync_path != sweep_path);
  assert(!fom_cache_load(4, 100, sweep));
  assert(std::rename(sync_path.c_str(), sweep_path.c_str()) == 0);
  assert(!fom_cache_load(4, 100, sweep));
  fom_cache_save(4, 100, sweep);
  assert(fom_cache_load(4, 100, sweep));

  for (const char* ref : {"fft:etd2:noninc", "fft:lawson:inc", "fft:midpoint:inc", "dense"}) {
    setenv("DLRA_REF", "fft:etd2:inc", 1);
    fom_cache_save(4, 100, sweep);
    const std::string original = fom_cache_path(4, 100);
    setenv("DLRA_REF", ref, 1);
    const std::string changed = fom_cache_path(4, 100);
    assert(original != changed);
    assert(std::rename(original.c_str(), changed.c_str()) == 0);
    assert(!fom_cache_load(4, 100, sweep));
  }

  unsetenv("DLRA_REF");
  fom_cache_save(4, 100, sweep, false);
  assert(!fom_cache_load(4, 100, sweep));
  bool complete = true;
  assert(fom_cache_load(4, 100, sweep, false, &complete));
  assert(!complete);
  fom_cache_save(4, 100, sweep);
  FILE* f = std::fopen(fom_cache_path(4, 100).c_str(), "rb+");
  assert(f);
  FOMCacheHeader header;
  assert(std::fread(&header, sizeof(header), 1, f) == 1);
  header.version = 2;
  std::rewind(f);
  assert(std::fwrite(&header, sizeof(header), 1, f) == 1);
  std::fclose(f);
  assert(!fom_cache_load(4, 100, sweep));
  std::printf("cache identity: PASS (fixtures in %s)\n", scratch);
}
