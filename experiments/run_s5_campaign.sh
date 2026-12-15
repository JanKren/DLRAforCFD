#!/usr/bin/env bash
# =====================================================================
# Section 5 campaign (2026-12-02): the runs of the reworked experiments
# section, groups R1-R7 of the proposal ("Experiments section rework", v2).
#
#   OUT=<dir> ./run_s5_campaign.sh <phase>...     e.g.  preflight refs run
#
# Phases (each can be repeated; finished runs are skipped):
#   preflight  refuses uncommitted solver changes (ALLOW_DIRTY=1 overrides);
#              clean build, frozen copy OUT/bin/benchmark_dlra_<commit>,
#              make check, the reference checksums (then write-protected),
#              and the diagnostics self-check: a 54-step Re=100, N=32 run
#              with every diagnostic on must equal the run without them bit
#              for bit, and its log must satisfy Lemmas 1 and 2
#              (paper_results/check_s5_diagnostics.py), DLRA and baseline.
#   refs       the T=15 FOM references of the Re=1000 rank sweeps with the
#              solver's synchronous stages (Jan's track_n fields predate them
#              and differ by <= 4e-7), from Jan's start fields; used when
#              present, Jan's fields otherwise.
#   fomext     (2026-12-13) the FOM from the prepared states over the windows
#              in which the DLRA runs are sampled (t = 15-23 at N=64, 96,
#              20-27 at N=128, 192, 10-17 at N=256), the field once per time
#              unit, into OUT/refs/fomext<N>: a DLRA state is then compared
#              with the FOM at the same time.  One at a time on core $CORE;
#              FOMEXT picks the grids.  Not beside a timing phase.
#   run        the accuracy groups in $SETS, at most $PAR solver processes,
#              longest runs first:
#     R2  rank convergence (Figs 3, 4, Table 1): Re=100, N=32, ranks 2-24,
#         DLRA and baseline; the Re=100, N=32, r=8 centreline profiles;
#         Re=1000, N=64 and 96, r=8-32 from the rank-r truncation of the
#         steady FOM, DLRA and baseline (BASELINE96=0: baseline at N=96 only
#         for r=24, the point of Fig 9)
#     R3  residual, normal components, kappa, divergence (Figs 5, 2(d)): the
#         N=64, r=16 and 24 runs of R2 carry every diagnostic; plus the three
#         Filippov checks from the r=16 state at t=15
#     R4  stiffness (Fig 2(c)): the Stokes manufactured solution at N=32, 64,
#         128, steps T/4 ... T/256, far past the explicit limit at N=128
#     R5  verification (Fig 2(a, b)): manufactured solution in space and
#         time, momentum-only order (perk_perf), coupled order (osc_order)
#     R6  Re=1000 to 256^3 (Figs 7, 8, 9, Table 2): Jan's sequenced runs, the
#         runs from rest, the baseline r=24 at N=128;
#         N512=1 adds the run beyond the FOM's reach (decision D3).
#         Since 2026-12-13 (Section 5 review): every interpolatory run is
#         sampled every 0.25 time unit as a Tucker snapshot (.tk) over 7
#         time units, for the time mean and the rms fluctuation about it,
#         with the dense field once per unit: t = 10-17 at N=256 and
#         t = 20-27 at N=128, 192 (the 7 units after the time of the
#         same-grid FOM reference), t = 50-57 from rest; and the runs from
#         rest cover every grid, N = 64 ... 256, at ranks 16 and 24.  The
#         R2 rank sweeps at N=64, 96 run to t = 23 at every rank with the
#         same sampling (their FOM reference is at t = 15).
#     R7  optional (SETS="... R7"): adaptive runs at Re=100, 400, 1000 and
#         the oscillating lid at N=64
#     RA  optional (SETS="RA", added 2026-12-03): the checks of Appendix A.
#         Re=100, N=32, T=2 rank sweeps (ranks 8-24) for start-up seeds 1-3
#         with the defaults, the old quadrature (tol 5e-8, q>=5), delta=1e-3,
#         1e-4 and L=20; Re=1000, N=64, r=16 (T=23) and 24 (T=15) from the
#         R2 start with delta=1e-3, 1e-4 (the defaults are R2/hosvd64_r*);
#         the in-solver shadow check (DLRA_SHADOW_EVERY=10) at N=64, r=16, 24,
#         T=5 from the same start, defaults, correction oversampling 10, and
#         separate roundings, each also with L=30 (the shadow's own exact-
#         sum accuracy, so the rounding is seen without the exponential-sum
#         error); the N=32, Re=100, r=8, T=10 run (diag driver
#         with the matched FOM, akwp with both inverse families per step);
#         the Re=1000 transient at N=64, r=8, T=2 (diag, akwp divergence) and
#         the FOM perturbation run (fomsens 32 1000 1e-10)
#     R9  optional (SETS="R9", added 2026-12-07): the step test of the
#         fluctuation (internal referee report of 2 December, M3(b)).  The
#         Re=1000, N=64 runs of R2 at ranks 16 and 24, restarted from their
#         t=15 state (snapshot 59) with the step 0.3h/k, k = 1, 2, 4, 8, to
#         t=23 with a snapshot per unit time and the selection diagnostics.
#         k = 1 is the control (the default step, the same restart); k > 1
#         goes through the parabolic bound, DLRA_DT_PARABOLIC = 0.0192/k, since
#         c h^2/nu = 0.3 h/k for c = 0.0192/k at N=64, Re=1000.  Also the FOM
#         from the R2 start at k = 8 to T=15: does the reference move with the
#         step?  Analysis: paper_results/analyze_s5_step.py (s5_numbers/step.md).
#         Run it in its own directory, which links the campaign's frozen
#         binary, R2 and refs, so that the campaign's driver.log (a frozen
#         input of reproduce_paper.py) is not appended to:
#           S=$PWD/cavity3d/data/s5_2026-12-02 O=cavity3d/data/s5_step_2026-12-07
#           mkdir -p $O && ln -s $S/bin $S/R2 $S/refs $O/
#           OUT=$O SETS=R9 ./run_s5_campaign.sh run
#           python3 paper_results/analyze_s5_step.py
#   timing     R1 (Fig 6, cost columns of Table 2, Fig 9): one run at a time,
#              pinned to core $CORE, each started only when no solver runs
#              and the load average is below $IDLE_LOAD; it never stops other
#              processes, it waits.  memprobe for the step cost, stage
#              profile and peak memory up to N=4096; akwp repeats from the
#              prepared starts for the cost per unit time.  With RA in
#              $SETS also the Appendix A timings (OUT/RA/mp_*): memprobe at
#              N=1024 and 4096, r=16, shared vs separate correction roundings
#              and correction oversampling 20 vs 10, with the rounding profile.
#   memory     R1M (added 2026-12-03, superseded by steady): resident memory
#              of the DLRA in the second half of a memprobe run, 200 steps for
#              N<=256 and 60 above, VmRSS every 10 ms into rss.tsv, the retry
#              counts in the log (DLRA_ROUND_PROFILE=1), up to $PAR runs at a
#              time.  The mixed run lengths put the second half of the N>=512
#              runs inside the start-up, where roundings repeated at doubled
#              width are frequent (N=512, r=24: 117 MiB, against 79 MiB over
#              steps 100-199); kept as a record, not used by the figure.
#   steady     R1S (Fig 6, added 2026-12-03; supersedes the memprobe points
#              of R1 and the memory runs of R1M for the figure): the timing
#              protocol (one run at a time on core $CORE, idle machine) with
#              200-step memprobe runs, the time per step, the stage profile and
#              the rounding profile taken over steps 100-199
#              (DLRA_PROFILE_SKIP=100), and VmRSS sampled every 10 ms into
#              rss<k>.tsv.  Steps 2-29 of the start from rest, whose
#              rank-24 field still carries a flat 1e-8 noise tail, repeat
#              7-35% of the phi-sum roundings at doubled width, unevenly in N
#              (27% at N=512, 7% at N=1024); by steps 100-199 at most 15%.
#              Ranks 8, 16, 24 up to N=4096 (one repeat above N=1024) and
#              ranks 12, 32 at N=1024 ($REPS repeats), rank 48 once.
#   steadymem  R1S/mem_dlra_N<N>_r<r> (Fig 6b): the memory of the steady runs
#              without the allocator's history.  glibc keeps the heap that
#              start-up roundings repeated at doubled width left free and
#              trims it at unrelated moments (N=128, r=24: 58 MiB until the
#              profile reset at step 100, 44 MiB after), so these runs set
#              MALLOC_MMAP_THRESHOLD_ and MALLOC_TRIM_THRESHOLD_ to 128 KiB:
#              freed blocks return to the system at once and VmRSS (every
#              10 ms into rss.tsv) follows the memory in use.  Same 200-step
#              memprobe and profiles as steady, untimed, up to $PAR at a time
#              on the cores of $CORES.  Also R1S/ak_round_N<N>_r<r>: 24 akwp steps from
#              the prepared Re=1000 starts at N=128 and 256, ranks 16-48, with
#              the rounding profile, untimed: the width-check retries of the
#              developed flow, against those of the start from rest.
#   status     one line per run: DONE, FAILED or RUNNING.
#
# Every run has its own folder OUT/<group>/<name>/ with command.txt (the
# exact environment and command), <name>.log, data/, and DONE or FAILED.
# Every run of the run, refs, memory and steadymem phases is pinned to one
# core of $CORES, at most one run per core (a lock directory per core).
# A reference FOM field is linked into data/ as the file the akwp driver
# reads; the references are write-protected by preflight, so no run can
# overwrite one.  Every run uses one BLAS thread and DLRA_REF=fft:etd2:inc.
#
# Variables: OUT (required); REF (Jan's track_n folder, default: the copy in
# cavity3d/data); PAR (6); CORES ("4 6 8 10 12 14": one logical CPU per
# physical core of this machine, where CPUs 2k and 2k+1 are siblings; 0 is
# left to the system and 2 is the timing core); SETS ("R2 R3 R4 R5 R6");
# BASELINE96 (1);
# N512 (0); CORE (2); IDLE_LOAD (1.0); IDLE_POLL (300 s between idle checks;
# 30 for the steady phase); REPS (3, timing repeats);
# ALLOW_DIRTY (0); DRYRUN (1: list the runs of the run phase, start none);
# MAKEARGS (the BLAS/FFT build flags of this machine).
# =====================================================================
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
CAV=$HERE/cavity3d
OUT=${OUT:?output directory}
REF=${REF:-$CAV/data/ref_re1000_2026-12-02/dlra_re1000_fields_2026-12-02/track_n_continuation_2026-09-24}
PAR=${PAR:-6}
CORES=${CORES:-"4 6 8 10 12 14"}
SETS=${SETS:-"R2 R3 R4 R5 R6"}
BASELINE96=${BASELINE96:-1}
N512=${N512:-0}
CORE=${CORE:-2}
IDLE_LOAD=${IDLE_LOAD:-1.0}
IDLE_POLL=${IDLE_POLL:-300}
REPS=${REPS:-3}
ALLOW_DIRTY=${ALLOW_DIRTY:-0}
DRYRUN=${DRYRUN:-0}
MAKEARGS=${MAKEARGS:-"BLAS=openblas OPENBLAS_DIR=$HOME/miniforge3/pkgs/libopenblas-0.3.30-pthreads_h94d23a6_4/lib FFT=fftw"}
CHECK=$HERE/paper_results/check_s5_diagnostics.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DLRA_REF=fft:etd2:inc
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
LOG=$OUT/driver.log; [ "$DRYRUN" = 1 ] && LOG=$OUT/dryrun.txt   # a dry run never writes the real log
case $OUT in "$REPO"/*) [ -f "$OUT/.gitignore" ] || printf '*\n' > "$OUT/.gitignore";; esac

say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
die() { say "ABORT: $*"; exit 1; }
want() { case " $SETS " in *" $1 "*) return 0;; esac; return 1; }

commit_label() {   # as the Makefile bakes it into the binary
  local c d=""
  c=$(git -C "$CAV" rev-parse --short HEAD)
  git -C "$CAV" diff --quiet HEAD -- . ../../PSI-BOIL/Src/DLRA || d=-dirty
  echo "$c$d"
}
BIN=""
find_bin() {
  BIN=$(ls -t "$OUT"/bin/benchmark_dlra_* 2>/dev/null | head -1)
  [ -n "$BIN" ] && [ -x "$BIN" ] || die "no frozen binary in $OUT/bin: run the preflight phase first"
}

# ---------------------------------------------------------------- inputs
V64=$REF/seq64_T15_ranks/src/data/velfield_Re1000_N64.bin
V96=$REF/seq96_T15_ranks/src/data/velfield_Re1000_N96.bin
V128=$REF/seq128_T10/src/data/velfield_Re1000_N128.bin
V192=$REF/seq192_T10/src/data/velfield_Re1000_N192.bin
V256=$REF/seq256_T10/src/data/velfield_Re1000_N256.bin
F64S=$REF/steady_p20/data/akwp_fom_Re1000_N64.bin
F96S=$REF/steady_p20/data/akwp_fom_Re1000_N96.bin
F128S=$REF/steady_p20/data/akwp_fom_Re1000_N128.bin
F128=$REF/seq128_T20/data/akwp_fom_Re1000_N128.bin
F192=$REF/seq192_T20/data/akwp_fom_Re1000_N192.bin
F256=$REF/seq256_T10/data/akwp_fom_Re1000_N256.bin
hosvd_ref() {   # the T=15 reference of the rank sweep at N=$1
  local s=$OUT/refs/fomsync$1/data/akwp_fom_Re1000_N$1.bin
  if [ -f "$s" ]; then echo "$s"; else echo "$REF/seq$1_T15_ranks/data/akwp_fom_Re1000_N$1.bin"; fi
}
snap() { echo "DLRA_T_END=$1 DLRA_AKWP_SNAP=1"; }
# band T [FROM]: to t = T with a Tucker snapshot (.tk) every 0.25 time unit and
# the dense field once per unit, both from t = FROM on (default: from the
# start).  Snapshot k is the state at t = 0.25 (k + 1): t = 15 is snap59.
band() { echo "DLRA_T_END=$1 DLRA_AKWP_SNAP=0.25 DLRA_AKWP_SNAP_TK=1 DLRA_AKWP_SNAP_DENSE=1${2:+ DLRA_AKWP_SNAP_FROM=$2}"; }
DIAG="DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1 DLRA_NORMAL_DIAG=10 DLRA_CORR_DIAG=1"

# ---------------------------------------------------------------- runner
# One run per physical core: a run takes a free core of $CORES and holds the
# lock directory OUT/.cores.<pid>/<core> until it ends (mkdir is atomic, so
# this also holds between the subshells of the run phase).
LOCKS=$OUT/.cores.$$     # private to this call: two calls on one OUT use different cores
cores_init() { rm -rf "$LOCKS"; mkdir -p "$LOCKS"; }
take_core() {
  local c
  while :; do
    for c in $CORES; do mkdir "$LOCKS/$c" 2>/dev/null && { echo "$c"; return 0; }; done
    sleep 2
  done
}
free_core() { rmdir "$LOCKS/$1" 2>/dev/null; }
trap 'rm -rf "$LOCKS"' EXIT

# job GROUP NAME REF_OR_- "ENV..." ARGS...   (foreground; launch with &)
job() {
  local g=$1 name=$2 ref=$3 envs=$4; shift 4
  local d=$OUT/$g/$name rc core
  if [ -f "$d/DONE" ]; then return 0; fi
  if [ "$DRYRUN" = 1 ]; then
    printf '%-26s %s %s\n' "$g/$name" "ref=${ref##*/}" "$envs $*" | tee -a "$OUT/dryrun.txt"
    return 0
  fi
  core=$(take_core)
  rm -f "$d/FAILED"
  mkdir -p "$d/data"
  [ "$ref" = - ] || ln -sfn "$ref" "$d/data/$(basename "$ref")"
  { echo "# $(date -Is)  $(uptime)"
    echo "cd $d"
    echo "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DLRA_REF=$DLRA_REF $envs taskset -c $core $BIN $*"
  } > "$d/command.txt"
  say "START $g/$name (core $core)"
  (cd "$d" && env $envs taskset -c "$core" stdbuf -oL "$BIN" "$@" > "$d/$name.log" 2>&1)
  rc=$?
  free_core "$core"
  if [ $rc -eq 0 ] && ! grep -qE 'DIVERGED|aborting|refus' "$d/$name.log"; then
    echo "$(date -Is)" > "$d/DONE"
  else
    echo "rc=$rc $(date -Is)" > "$d/FAILED"
  fi
  say "END   $g/$name rc=$rc $(grep -E 'stepping wall|DIVERGED|aborting|refus' "$d/$name.log" | tail -1 | cut -c1-140)"
}
slot() { while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n 2>/dev/null || sleep 5; done; }
launch() { if [ "$DRYRUN" = 1 ]; then job "$@"; else slot; job "$@" & sleep 1; fi; }
waitdone() { [ "$DRYRUN" = 1 ] && return 0; until [ -f "$OUT/$1/$2/DONE" ]; do
  [ -f "$OUT/$1/$2/FAILED" ] && { say "dependency $1/$2 failed"; return 1; }; sleep 60; done; }

# ---------------------------------------------------------------- preflight
preflight() {
  say "preflight: repo $REPO, references $REF"
  local label
  label=$(commit_label)
  case $label in
    *-dirty) [ "$ALLOW_DIRTY" = 1 ] || die "uncommitted changes in the solver ($label): commit them, or ALLOW_DIRTY=1";;
  esac
  say "build $label: make clean, make $MAKEARGS"
  (cd "$CAV" && make clean > /dev/null && make $MAKEARGS benchmark_dlra > "$OUT/build.log" 2>&1) \
    || die "build failed, see $OUT/build.log"
  mkdir -p "$OUT/bin"
  BIN=$OUT/bin/benchmark_dlra_$label
  cp "$CAV/benchmark_dlra" "$BIN"
  say "frozen binary $BIN"
  say "make check"
  (cd "$CAV" && make $MAKEARGS check > "$OUT/check.log" 2>&1) || die "make check failed, see $OUT/check.log"
  grep -q '^ALL PASS' "$OUT/check.log" || die "make check did not report ALL PASS"
  say "make check: $(grep -cE '^=== test_[a-z_0-9]+ ===$' "$OUT/check.log") tests, ALL PASS"
  (cd "$REF/.." && sha256sum -c --quiet SHA256SUMS) || die "reference checksums do not match"
  find "$REF" -name '*.bin' -exec chmod a-w {} +
  say "references: checksums OK, write-protected"
  local p=$OUT/preflight
  rm -rf "$p"; mkdir -p "$p"/{off,on,base}
  (cd "$p/off" && DLRA_T_END=0.5 "$BIN" akwp dlra 32 8 100 > run.log 2>&1) &
  (cd "$p/on" && env DLRA_T_END=0.5 $DIAG DLRA_NORMAL_DIAG=1 "$BIN" akwp dlra 32 8 100 > run.log 2>&1) &
  (cd "$p/base" && env DLRA_T_END=0.5 $DIAG DLRA_NORMAL_DIAG=1 DLRA_DENSE_ORTHO=3 "$BIN" akwp dlra 32 8 100 > run.log 2>&1) &
  wait
  local f=data/akwp_dlra_Re100_N32_r8.bin
  cmp -s "$p/off/$f" "$p/on/$f" || die "the diagnostics change the run (see $p)"
  python3 -I "$CHECK" "$p/on/data/akwp_diag_Re100_N32_r8.csv" > "$p/check_dlra.txt" \
    || die "diagnostics check failed: $p/check_dlra.txt"
  python3 -I "$CHECK" --baseline "$p/base/data/akwp_diag_Re100_N32_r8.csv" > "$p/check_baseline.txt" \
    || die "diagnostics check failed: $p/check_baseline.txt"
  say "diagnostics: bitwise neutral, Lemmas 1 and 2 hold ($p)"
  { date -Is; uptime; free -g | head -2; lscpu | grep -E 'Model name|^CPU\(s\)'; echo "binary: $BIN"
    ps -eo pid,pcpu,etime,comm --sort=-pcpu | head -12; } > "$OUT/MACHINE_STATE_preflight.txt"
  say "preflight OK"
}

# ---------------------------------------------------------------- refs
refs() {
  find_bin
  cores_init
  local N
  for N in 64 96; do
    local V; [ $N = 64 ] && V=$V64 || V=$V96
    job refs fomsync$N - "DLRA_T_END=15 DLRA_AKWP_FOM=etd2:inc DLRA_AKWP_START=$V" akwp fomfft $N 1000 &
  done
  wait
  for N in 64 96; do
    local s=$OUT/refs/fomsync$N/data/akwp_fom_Re1000_N$N.bin
    [ -f "$s" ] && chmod a-w "$s" && say "refs: $s"
  done
}

# ---------------------------------------------------------------- fomext
# The FOM over the sampling windows of the prepared runs (2026-12-13): from
# the same prepared state as the DLRA, with the field once per time unit over
# the window, so that a DLRA state is compared with the FOM at the same time.
# One run at a time on core $CORE, the timing core, which the accuracy runs
# leave free: start it beside the run phase, never beside a timing phase.
# FOMEXT picks the grids (default "256 192 128 96 64", longest first:
# about 12, 6, 1, 0.3 and 0.05 core-hours).
fomext() {
  find_bin
  cores_init
  local N V T F
  for N in ${FOMEXT:-256 192 128 96 64}; do
    case $N in
      64)  V=$V64;  T=23; F=15;;
      96)  V=$V96;  T=23; F=15;;
      128) V=$V128; T=27; F=20;;
      192) V=$V192; T=27; F=20;;
      256) V=$V256; T=17; F=10;;
      *) die "fomext: no prepared state at N=$N";;
    esac
    CORES=$CORE job refs fomext$N - "DLRA_T_END=$T DLRA_AKWP_FOM=etd2:inc DLRA_AKWP_START=$V DLRA_AKWP_SNAP=1 DLRA_AKWP_SNAP_FROM=$F" akwp fomfft $N 1000
  done
  say "fomext done"
}

# ---------------------------------------------------------------- run
run() {
  find_bin
  say "run: SETS=\"$SETS\" PAR=$PAR CORES=\"$CORES\" BASELINE96=$BASELINE96 N512=$N512, binary $BIN"
  [ "$DRYRUN" = 1 ] || cores_init
  { date -Is; uptime; free -g | head -2; echo "binary: $BIN"
    ps -eo pid,pcpu,etime,comm --sort=-pcpu | head -12; } > "$OUT/MACHINE_STATE_run.txt"
  local F64H F96H r T N
  F64H=$(hosvd_ref 64); F96H=$(hosvd_ref 96)
  say "rank-sweep references: $F64H, $F96H"

  # longest first
  want R6 && launch R6 df128_r24 "$F128" "DLRA_DENSE_ORTHO=3 DLRA_AKWP_START=$V128 $(snap 20)" akwp dlra 128 24 1000
  if want R2; then
    [ "$BASELINE96" = 1 ] && launch R2 df96_r32 "$F96H" "DLRA_DENSE_ORTHO=3 DLRA_PROJ_DIAG=1 DLRA_AKWP_START=$V96 $(snap 15)" akwp dlra 96 32 1000
    launch R2 df96_r24 "$F96H" "DLRA_DENSE_ORTHO=3 DLRA_PROJ_DIAG=1 DLRA_AKWP_START=$V96 $(snap 15)" akwp dlra 96 24 1000
  fi
  if want R6; then
    launch R6 rest256_r24 "$F256" "$(band 57 50)" akwp dlra 256 24 1000
    launch R6 rest192_r24 "$F192" "$(band 57 50)" akwp dlra 192 24 1000
    launch R6 rest256_r16 "$F256" "$(band 57 50)" akwp dlra 256 16 1000
    launch R6 seq256_r24 "$F256" "DLRA_AKWP_START=$V256 $(band 17 10)" akwp dlra 256 24 1000
    launch R6 seq192_r24 "$F192" "DLRA_AKWP_START=$V192 $(band 27 20)" akwp dlra 192 24 1000
    launch R6 seq256_r16 "$F256" "DLRA_AKWP_START=$V256 $(band 17 10)" akwp dlra 256 16 1000
  fi
  if want R2; then
    if [ "$BASELINE96" = 1 ]; then
      for r in 16 12 8; do
        launch R2 df96_r$r "$F96H" "DLRA_DENSE_ORTHO=3 DLRA_PROJ_DIAG=1 DLRA_AKWP_START=$V96 $(snap 15)" akwp dlra 96 $r 1000
      done
    fi
    # N=64, r=16 and 24 carry every diagnostic (R3: Fig 5, Fig 2(d))
    for r in 32 24 16 12 8; do
      local dg="DLRA_PROJ_DIAG=1"
      case $r in 16|24) dg=$DIAG;; esac
      launch R2 df64_r$r "$F64H" "DLRA_DENSE_ORTHO=3 $dg DLRA_AKWP_START=$V64 $(snap 15)" akwp dlra 64 $r 1000
    done
    for N in 96 64; do
      local V F; [ $N = 64 ] && { V=$V64; F=$F64H; } || { V=$V96; F=$F96H; }
      for r in 32 24 16 12 8; do
        T=23    # every rank (2026-12-13; ranks 8, 24, 32 stopped at 15 before)
        local dg="DLRA_PROJ_DIAG=1"
        [ $N = 64 ] && case $r in 16|24) dg=$DIAG;; esac
        launch R2 hosvd${N}_r$r "$F" "$dg DLRA_AKWP_START=$V $(band $T)" akwp dlra $N $r 1000
      done
    done
    launch R2 ranks_N32_Re100 - "DLRA_RANKS=2,4,6,8,12,16,24" ranks 32 100
    launch R2 df_ranks_N32_Re100 - "DLRA_DENSE_ORTHO=3 DLRA_RANKS=2,4,6,8,12,16,24" ranks 32 100
    launch R2 profiles_N32_Re100_r8 - "DLRA_GRIDS=32 DLRA_INIT_SEED=1" paper_dlra 100 8
  fi
  if want R6; then
    launch R6 rest128_r24 "$F128S" "$(band 57 50)" akwp dlra 128 24 1000
    launch R6 rest192_r16 "$F192" "$(band 57 50)" akwp dlra 192 16 1000
    launch R6 seq192_r16 "$F192" "DLRA_AKWP_START=$V192 $(band 27 20)" akwp dlra 192 16 1000
    launch R6 seq128_r24 "$F128" "DLRA_AKWP_START=$V128 $(band 27 20)" akwp dlra 128 24 1000
    launch R6 rest96_r24 "$F96S" "$(band 57)" akwp dlra 96 24 1000
    launch R6 rest128_r16 "$F128S" "$(band 57 50)" akwp dlra 128 16 1000
    launch R6 seq128_r16 "$F128" "DLRA_AKWP_START=$V128 $(band 27 20)" akwp dlra 128 16 1000
    launch R6 rest96_r16 "$F96S" "$(band 57)" akwp dlra 96 16 1000
    launch R6 rest64_r24 "$F64S" "$(band 57)" akwp dlra 64 24 1000
    launch R6 rest64_r16 "$F64S" "$(band 57)" akwp dlra 64 16 1000
  fi
  if want R4; then
    for N in 128 64 32; do
      for S in 32 4; do
        launch R4 stokes_N${N}_n$S - "DLRA_MMS_STOKES=1 DLRA_RANKS=8,16 DLRA_MMS_TIME=1 DLRA_MMS_STEPS=$S DLRA_MMS_REF=64" mms $N 100 8 0.5
      done
    done
  fi
  if want R5; then
    for N in 96 64 48 32 24 16; do
      launch R5 mms_space_N$N - "DLRA_RANKS=4,8,16 DLRA_MMS_STEPS=1024" mms $N 100 8 0.5
    done
    for N in 96 64; do
      launch R5 mms_fom_N${N}_n2048 - "DLRA_RANKS= DLRA_MMS_STEPS=2048" mms $N 100 8 0.5
    done
    launch R5 mms_time_N32 - "DLRA_RANKS=8,16 DLRA_MMS_TIME=1 DLRA_MMS_STEPS=32 DLRA_MMS_REF=64" mms 32 100 8 0.5
    launch R5 mms_stokes_time_N32 - "DLRA_MMS_STOKES=1 DLRA_RANKS=8,16 DLRA_MMS_TIME=1 DLRA_MMS_STEPS=32 DLRA_MMS_REF=64" mms 32 100 8 0.5
    # the same time test with the orthogonal DLRA (dense Dirac-Frenkel convection,
    # added 2026-12-11): is the step dependence of mms_time_N32 the interpolation's?
    launch R5 mms_time_ortho_N32 - "DLRA_DENSE_ORTHO=3 DLRA_RANKS=8,16 DLRA_MMS_TIME=1 DLRA_MMS_STEPS=32 DLRA_MMS_REF=64" mms 32 100 8 0.5
    for r in 8 16; do
      launch R5 perk_N32_r$r - "DLRA_PERK_LEGACY_DIV=256" perk_perf 32 100 $r
    done
    local O="DLRA_OSC_LEVELS=6 DLRA_OSC_REFDIV=256"
    launch R5 order_dl_N24_osc_r16 - "$O DLRA_OSC_DLRA=16" osc_order 24 100 1
    launch R5 order_dl_N24_const_r16 - "$O DLRA_OSC_DLRA=16 DLRA_OSC_CONST=1" osc_order 24 100 1
    launch R5 order_fom_N24_osc - "$O DLRA_OSC_FOM=etd2:inc" osc_order 24 100 1
    launch R5 order_fom_N24_const - "$O DLRA_OSC_FOM=etd2:inc DLRA_OSC_CONST=1" osc_order 24 100 1
  fi
  if want R7; then
    local spec re tol seed
    for spec in "1000 1e-4 42" "400 1e-4 42" "400 1e-4 123" "400 1e-4 7" "100 1e-4 42" "100 1e-6 42" "100 1e-8 42"; do
      set -- $spec; re=$1; tol=$2; seed=$3
      launch R7 adapt_Re${re}_tol${tol}_s$seed - "DLRA_SEED=$seed DLRA_ADAPT_TSV=ranks.tsv" cavity_rank_adaptive $re 64 $tol 8 2 48
    done
    launch R7 osc_N64_Re100_Tp1 - "DLRA_RANKS=8,12,16,24" oscillating 64 100 1 5
  fi
  if want R6 && [ "$N512" = 1 ]; then
    ( slot
      local d=$OUT/R6/n512_r24/src
      mkdir -p "$d/data"; ln -sfn "$F256" "$d/data/akwp_fom_Re1000_N256.bin"
      [ -f "$d/data/velfield_Re1000_N512.bin" ] || (cd "$d" && "$BIN" velfield 256 512 1000 > velfield.log 2>&1)
      job R6 n512_r24 - "DLRA_AKWP_START=$d/data/velfield_Re1000_N512.bin $(snap 10)" akwp dlra 512 24 1000 ) &
  fi
  # the Filippov checks start from the N=64, r=16 state at t=15
  if want R3; then
    ( waitdone R2 hosvd64_r16 || exit 1
      local S=$OUT/R2/hosvd64_r16/data/akwp_dlra_Re1000_N64_r16_snap59.bin
      slot; job R3 exact64_r16 "$F64H" "DLRA_ROUND_EXACT=1 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1 DLRA_AKWP_START=$S $(snap 15)" akwp dlra 64 16 1000 &
      slot; job R3 freeze64_r16 "$F64H" "DLRA_DEIM_FREEZE=1 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1 DLRA_AKWP_START=$S $(snap 8)" akwp dlra 64 16 1000 &
      slot; job R3 hyst64_r16 "$F64H" "DLRA_DEIM_HYST=2 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1 DLRA_AKWP_START=$S $(snap 8)" akwp dlra 64 16 1000 &
      wait ) &
  fi
  # Appendix A checks (RA), longest first
  if want RA; then
    local d sd q sh
    for d in 1e-3 1e-4; do
      launch RA delta64_r16_d$d "$F64H" "DLRA_POISSON_DELTA=$d DLRA_AKWP_START=$V64 $(snap 23)" akwp dlra 64 16 1000
      launch RA delta64_r24_d$d "$F64H" "DLRA_POISSON_DELTA=$d DLRA_AKWP_START=$V64 $(snap 15)" akwp dlra 64 24 1000
    done
    sh="DLRA_SHADOW_EVERY=10 DLRA_ROUND_PROFILE=1 DLRA_AKWP_START=$V64 DLRA_T_END=5"
    # _L30: the exponential sum of the shadow's natural solve (L=30), so that
    # the deviation from the exact-inverse sum is the rounding's alone
    for r in 24 16; do
      launch RA shadow64_r${r}_base - "$sh" akwp dlra 64 $r 1000
      launch RA shadow64_r${r}_of10 - "$sh DLRA_FUSED_OVERSAMPLING=10" akwp dlra 64 $r 1000
      launch RA shadow64_r${r}_sep - "$sh DLRA_JOINT_ROUNDING=0" akwp dlra 64 $r 1000
      launch RA shadow64_r${r}_L30 - "$sh DLRA_POISSON_SKETCH_L=30" akwp dlra 64 $r 1000
      launch RA shadow64_r${r}_of10_L30 - "$sh DLRA_POISSON_SKETCH_L=30 DLRA_FUSED_OVERSAMPLING=10" akwp dlra 64 $r 1000
      launch RA shadow64_r${r}_sep_L30 - "$sh DLRA_POISSON_SKETCH_L=30 DLRA_JOINT_ROUNDING=0" akwp dlra 64 $r 1000
    done
    launch RA diag32_Re100_r8_T10 - "" diag 32 100 8 10
    launch RA qf32_Re100_r8_T10 - "DLRA_T_END=10 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1" akwp dlra 32 8 100
    launch RA diag64_Re1000_r8_T2 - "" diag 64 1000 8 2
    launch RA div64_Re1000_r8_T2 - "DLRA_T_END=2 DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1" akwp dlra 64 8 1000
    launch RA fomsens32_Re1000 - "" fomsens 32 1000 1e-10
    for sd in 1 2 3; do
      q="DLRA_INIT_SEED=$sd DLRA_RANKS=8,12,16,24"
      launch RA ranks32_s${sd}_base - "$q" ranks 32 100
      launch RA ranks32_s${sd}_quad5e-8 - "$q DLRA_PHI_QUAD_TOL=5e-8 DLRA_PHI_QUAD_Q=5" ranks 32 100
      launch RA ranks32_s${sd}_d1e-3 - "$q DLRA_POISSON_DELTA=1e-3" ranks 32 100
      launch RA ranks32_s${sd}_d1e-4 - "$q DLRA_POISSON_DELTA=1e-4" ranks 32 100
      launch RA ranks32_s${sd}_L20 - "$q DLRA_POISSON_SKETCH_L=20" ranks 32 100
    done
  fi
  # R9: the step test of the fluctuation (header).  Every arm restarts from the
  # same snapshot, so the control k=1 has the restart's pressure start too.
  if want R9; then
    ( local k r S e
      for r in 16 24; do waitdone R2 hosvd64_r$r || exit 1; done
      for k in 8 4 2 1; do                      # longest first
        e=""; [ "$k" = 1 ] || e="DLRA_DT_PARABOLIC=$(awk -v k="$k" 'BEGIN { printf "%.6g", 0.0192 / k }')"
        for r in 24 16; do
          S=$OUT/R2/hosvd64_r$r/data/akwp_dlra_Re1000_N64_r${r}_snap59.bin
          launch R9 step64_r${r}_k$k "$F64H" "$e DLRA_PROJ_DIAG=1 DLRA_DIV_DIAG=1 DLRA_AKWP_START=$S $(snap 8)" akwp dlra 64 $r 1000
        done
      done
      launch R9 fomsync64_k8 - "DLRA_DT_PARABOLIC=0.0024 DLRA_T_END=15 DLRA_AKWP_FOM=etd2:inc DLRA_AKWP_START=$V64" akwp fomfft 64 1000
      wait ) &
  fi
  wait
  say "run: all launched runs finished"
  status
}

# ---------------------------------------------------------------- timing
wait_idle() {
  local load n
  while :; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    n=$(pgrep -c '^benchmark_dlra' || true)
    if [ "${n:-0}" -eq 0 ] && awk -v l="$load" -v m="$IDLE_LOAD" 'BEGIN { exit !(l < m) }'; then return 0; fi
    say "timing: waiting for an idle machine (load $load, $n solver processes)"
    sleep "$IDLE_POLL"
  done
}
# tjob_in GROUP NAME REPS "ENV..." ARGS...: REPS repeats in OUT/GROUP/NAME,
# each on an idle machine; tjob NAME ... is tjob_in R1 NAME ...
tjob() { tjob_in R1 "$@"; }
tjob_in() {
  local g=$1 name=$2 reps=$3 envs=$4; shift 4
  local d=$OUT/$g/$name k
  [ -f "$d/DONE" ] && return 0
  if [ "$DRYRUN" = 1 ]; then
    printf '%-26s x%s %s\n' "$g/$name" "$reps" "$envs $*" | tee -a "$OUT/dryrun.txt"
    return 0
  fi
  mkdir -p "$d/data"
  echo "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $envs taskset -c $CORE /usr/bin/time -v $BIN $*${RSS:+  (VmRSS sampled every 10 ms into rss<k>.tsv)}" > "$d/command.txt"
  for k in $(seq 1 "$reps"); do
    wait_idle
    { echo "# $(date -Is)  $(uptime)"; } > "$d/rep$k.log"
    if [ "${RSS:-0}" = 1 ]; then
      local pid c t0
      (cd "$d" && env $envs taskset -c "$CORE" /usr/bin/time -v "$BIN" "$@" >> "$d/rep$k.log" 2>&1) &
      pid=$!
      : > "$d/rss$k.tsv"
      t0=$(date +%s.%N)
      while kill -0 $pid 2>/dev/null; do
        c=$(pgrep -f "^$BIN $*\$" | head -1)
        [ -n "$c" ] && awk -v t="$(date +%s.%N)" -v t0="$t0" '/VmRSS/ {printf "%.3f\t%d\n", t - t0, $2}' "/proc/$c/status" 2>/dev/null >> "$d/rss$k.tsv"
        sleep 0.01
      done
      wait $pid
    else
      (cd "$d" && env $envs taskset -c "$CORE" /usr/bin/time -v "$BIN" "$@" >> "$d/rep$k.log" 2>&1)
    fi
    say "timing $name rep $k: $(grep -E 'ms/step|stepping wall|Maximum resident' "$d/rep$k.log" | tr -s ' ' | tr '\n' ';' | cut -c1-160)"
  done
  date -Is > "$d/DONE"
}
timing() {
  find_bin
  say "timing: core $CORE, idle below load $IDLE_LOAD, $REPS repeats"
  local N r
  # step cost, stage profile and peak memory (Fig 6)
  for N in 64 128 256 512 1024 2048 4096; do
    for r in 8 16 24; do
      local k=$REPS; [ $N -gt 1024 ] && k=1
      tjob mp_dlra_N${N}_r$r $k "DLRA_MEMPROBE_PROFILE=1 DLRA_PROFILE_SKIP=5" memprobe dlra $N $r 30
    done
  done
  for r in 12 32 48; do
    tjob mp_dlra_N1024_r$r $REPS "DLRA_MEMPROBE_PROFILE=1 DLRA_PROFILE_SKIP=5" memprobe dlra 1024 $r 30
  done
  for N in 64 128 256; do
    tjob mp_base_N${N}_r16 $REPS "DLRA_DENSE_ORTHO=3" memprobe dlra $N 16 10
  done
  tjob mp_fomfft_N512 1 "" memprobe fomfft 512 10    # Lawson stepper: the N=512 point is an estimate
  # cost per unit simulated time (Table 2, Fig 9): 24 steps from the prepared
  # starts, the ZM protocol; no reference linked, so nothing extra in memory
  local V T
  for N in 64 96 128 192 256; do
    case $N in 64) V=$V64;; 96) V=$V96;; 128) V=$V128;; 192) V=$V192;; 256) V=$V256;; esac
    T=$(awk -v n=$N 'BEGIN { printf "%.6f", 23.5 * 0.3 / n }')
    tjob ak_fom_N$N 5 "DLRA_AKWP_START=$V DLRA_T_END=$T DLRA_AKWP_FOM=etd2:inc" akwp fomfft $N 1000
    for r in 16 24; do
      tjob ak_dlra_N${N}_r$r 5 "DLRA_AKWP_START=$V DLRA_T_END=$T" akwp dlra $N $r 1000
    done
    [ $N -le 128 ] && tjob ak_base_N${N}_r24 5 "DLRA_DENSE_ORTHO=3 DLRA_AKWP_START=$V DLRA_T_END=$T" akwp dlra $N 24 1000
  done
  # Appendix A (RA): the four roundings of a correction shared vs separate,
  # and the correction oversampling 20 (default) vs 10; the Fig 6 protocol
  # with the rounding profile (calls and width-check retries) in every arm
  if want RA; then
    local P="DLRA_MEMPROBE_PROFILE=1 DLRA_PROFILE_SKIP=5 DLRA_ROUND_PROFILE=1"
    for N in 1024 4096; do
      tjob_in RA mp_joint_N${N}_r16 $REPS "$P" memprobe dlra $N 16 30
      tjob_in RA mp_of10_N${N}_r16 $REPS "$P DLRA_FUSED_OVERSAMPLING=10" memprobe dlra $N 16 30
    done
    tjob_in RA mp_sep_N1024_r16 $REPS "$P DLRA_JOINT_ROUNDING=0" memprobe dlra 1024 16 30
  fi
  say "timing done"
}

# ---------------------------------------------------------------- steady
steady() {
  find_bin
  say "steady: core $CORE, idle below load $IDLE_LOAD, 200-step memprobe, profiles over steps 100-199"
  local P="DLRA_MEMPROBE_PROFILE=1 DLRA_PROFILE_SKIP=100 DLRA_ROUND_PROFILE=1" N r k
  for N in 64 128 256 512 1024 2048 4096; do
    for r in 8 16 24; do
      k=$REPS; [ $N -gt 1024 ] && k=1
      RSS=1 tjob_in R1S mp_dlra_N${N}_r$r $k "$P" memprobe dlra $N $r 200
    done
  done
  for r in 12 32; do
    RSS=1 tjob_in R1S mp_dlra_N1024_r$r $REPS "$P" memprobe dlra 1024 $r 200
  done
  RSS=1 tjob_in R1S mp_dlra_N1024_r48 1 "$P" memprobe dlra 1024 48 200
  say "steady done"
}

# ---------------------------------------------------------------- status
status() {
  local c d s n=0 nd=0 nf=0
  for c in $(find "$OUT" -mindepth 3 -maxdepth 3 -name command.txt | sort); do
    d=$(dirname "$c"); n=$((n + 1))
    if [ -f "$d/DONE" ]; then s=DONE; nd=$((nd + 1))
    elif [ -f "$d/FAILED" ]; then s="FAILED $(cat "$d/FAILED")"; nf=$((nf + 1))
    else s=RUNNING; fi
    printf '  %-34s %s\n' "${d#"$OUT"/}" "$s"
  done
  echo "  $n runs: $nd done, $nf failed, $((n - nd - nf)) running or interrupted"
}

[ $# -ge 1 ] || { sed -n '2,125p' "$0"; exit 2; }
# ---------------------------------------------------------------- memory
sjob() {   # sjob N r core: R1S memory run (steadymem)
  local N=$1 r=$2 core=$3 d pid c t0
  local envs="DLRA_MEMPROBE_PROFILE=1 DLRA_PROFILE_SKIP=100 DLRA_ROUND_PROFILE=1 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072"
  d=$OUT/R1S/mem_dlra_N${N}_r$r
  [ -f "$d/DONE" ] && return 0
  if [ "$DRYRUN" = 1 ]; then printf 'R1S/mem_dlra_N%s_r%s  %s memprobe dlra %s %s 200\n' "$N" "$r" "$envs" "$N" "$r"; return 0; fi
  mkdir -p "$d/data"
  echo "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $envs taskset -c $core /usr/bin/time -v $BIN memprobe dlra $N $r 200  (VmRSS sampled every 10 ms into rss.tsv)" > "$d/command.txt"
  (cd "$d" && env $envs taskset -c "$core" /usr/bin/time -v "$BIN" memprobe dlra "$N" "$r" 200 > "mem_dlra_N${N}_r$r.log" 2>&1) &
  pid=$!
  : > "$d/rss.tsv"
  t0=$(date +%s.%N)
  while kill -0 $pid 2>/dev/null; do
    c=$(pgrep -f "^$BIN memprobe dlra $N $r 200\$" | head -1)
    [ -n "$c" ] && awk -v t="$(date +%s.%N)" -v t0="$t0" '/VmRSS/ {printf "%.3f\t%d\n", t - t0, $2}' "/proc/$c/status" 2>/dev/null >> "$d/rss.tsv"
    sleep 0.01
  done
  if wait $pid; then date -Is > "$d/DONE"; else echo "rc=$?" > "$d/FAILED"; fi
  say "steadymem N=$N r=$r: $(awk '/Maximum resident/ {printf "overall peak %.1f MiB", $NF / 1024}' "$d/mem_dlra_N${N}_r$r.log")"
}
steadymem() {
  find_bin
  say "steadymem: memory of the steady runs with freed blocks returned at once, up to $PAR at a time"
  local N r k=0 i=0 core
  local -a jobs_=()
  for N in 4096 2048 1024 512 256 128 64; do      # longest first
    for r in 24 16 8; do jobs_+=("$N $r"); done
  done
  jobs_+=("1024 48" "1024 32" "1024 12")
  [ "$DRYRUN" = 1 ] || cores_init
  for i in "${!jobs_[@]}"; do
    if [ "$DRYRUN" = 1 ]; then sjob ${jobs_[$i]} 0; continue; fi
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
    core=$(take_core)
    ( sjob ${jobs_[$i]} $core; free_core $core ) &
  done
  wait
  # width-check retries of the developed flow (akwp from the prepared starts)
  local V T d
  for N in 128 256; do
    case $N in 128) V=$V128;; 256) V=$V256;; esac
    T=$(awk -v n=$N 'BEGIN { printf "%.6f", 23.5 * 0.3 / n }')
    for r in 48 32 24 16; do
      d=$OUT/R1S/ak_round_N${N}_r$r
      [ -f "$d/DONE" ] && continue
      if [ "$DRYRUN" = 1 ]; then printf 'R1S/ak_round_N%s_r%s  akwp dlra %s %s 1000\n' "$N" "$r" "$N" "$r"; continue; fi
      while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
      core=$(take_core)
      mkdir -p "$d/data"
      echo "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DLRA_ROUND_PROFILE=1 DLRA_AKWP_START=$V DLRA_T_END=$T taskset -c $core /usr/bin/time -v $BIN akwp dlra $N $r 1000" > "$d/command.txt"
      ( cd "$d" && if env DLRA_ROUND_PROFILE=1 DLRA_AKWP_START="$V" DLRA_T_END="$T" taskset -c "$core" /usr/bin/time -v "$BIN" akwp dlra "$N" "$r" 1000 > "ak_round_N${N}_r$r.log" 2>&1
        then date -Is > DONE; else echo "rc=$?" > FAILED; fi; free_core "$core" ) &
    done
  done
  wait
  say "steadymem done"
}
mjob() {   # mjob N r core
  local N=$1 r=$2 core=$3 steps=60 d pid c t0
  [ "$N" -le 256 ] && steps=200
  d=$OUT/R1M/mem_dlra_N${N}_r$r
  [ -f "$d/DONE" ] && return 0
  if [ "$DRYRUN" = 1 ]; then printf 'R1M/mem_dlra_N%s_r%s  memprobe dlra %s %s %s\n' "$N" "$r" "$N" "$r" "$steps"; return 0; fi
  mkdir -p "$d/data"
  echo "env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DLRA_ROUND_PROFILE=1 taskset -c $core /usr/bin/time -v $BIN memprobe dlra $N $r $steps  (VmRSS sampled every 10 ms into rss.tsv)" > "$d/command.txt"
  (cd "$d" && env DLRA_ROUND_PROFILE=1 taskset -c "$core" /usr/bin/time -v "$BIN" memprobe dlra "$N" "$r" "$steps" > "mem_dlra_N${N}_r$r.log" 2>&1) &
  pid=$!
  : > "$d/rss.tsv"
  t0=$(date +%s.%N)
  while kill -0 $pid 2>/dev/null; do
    c=$(pgrep -f "^$BIN memprobe dlra $N $r $steps" | head -1)
    [ -n "$c" ] && awk -v t="$(date +%s.%N)" -v t0="$t0" '/VmRSS/ {printf "%.3f\t%d\n", t - t0, $2}' "/proc/$c/status" 2>/dev/null >> "$d/rss.tsv"
    sleep 0.01
  done
  if wait $pid; then date -Is > "$d/DONE"; else echo "rc=$?" > "$d/FAILED"; fi
  say "memory N=$N r=$r: $(awk '/Maximum resident/ {printf "overall peak %.1f MiB", $NF / 1024}' "$d/mem_dlra_N${N}_r$r.log")"
}
memory() {
  find_bin
  say "memory: peak RSS after the start-up, VmRSS sampled every 10 ms"
  local N r core
  [ "$DRYRUN" = 1 ] || cores_init
  for N in 64 128 256 512 1024 2048 4096; do
    for r in 8 16 24; do
      if [ "$DRYRUN" = 1 ]; then mjob $N $r 0; continue; fi
      while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
      core=$(take_core)
      ( mjob $N $r $core; free_core $core ) &
    done
  done
  wait
  say "memory done"
}

for phase in "$@"; do
  case $phase in
    preflight) preflight;;
    refs) refs;;
    fomext) fomext;;
    run) run;;
    timing) timing;;
    memory) memory;;
    steady) steady;;
    steadymem) steadymem;;
    status) status;;
    *) die "unknown phase $phase";;
  esac
done
