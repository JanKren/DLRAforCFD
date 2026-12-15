#!/usr/bin/env bash
# =====================================================================
# Section 5 beyond the FOM (2026-12-03): group R8 of the s5 campaign.
#
#   OUT=<dir> ./run_s5_fine.sh <phase>...      e.g.  build probe time run
#
# OUT must not be the campaign's directory: its bin/ would then hold two
# frozen binaries and run_s5_campaign.sh takes the newest.  Used:
# OUT=experiments/cavity3d/data/s5_fine_2026-12-03.
#
# Phases (finished runs are skipped):
#   build  builds benchmark_dlra, scaling_probe and test_fine_start from the
#          working tree, runs test_fine_start, freezes the binaries in
#          OUT/bin with the build label, and stores the uncommitted diff of
#          the solver (OUT/bin/solver.diff) when the tree is dirty
#   probe  the cost of one step far beyond Figure 6: scaling_probe at rank 16
#          (smooth synthetic field, Re=100, step rule of the cavity runs) for
#          N = 512 ... NMAX (default 524288), doubling, one run per N on an
#          idle machine, pinned to core $CORE; stops at the first failure.
#          Two steps; the second is timed (the first carries FFTW planning
#          and first-touch page faults); DLRA_ROUND_PROFILE=1 prints per step
#          the roundings repeated at doubled width.  Memory: resident after
#          the timed step and the peak RSS of the whole process.
#   probemem  the same runs, untimed, with MALLOC_MMAP_THRESHOLD_ and
#          MALLOC_TRIM_THRESHOLD_ at 128 KiB (as the campaign's steadymem), so
#          the resident set after the second step is the memory in use
#   time   cost per unit time of the fine-grid runs: akfine at N = 512, 1024
#          and ranks 24, 32 from the steady N=256 FOM, 5 warm-up steps then 25
#          timed steps, $REPS repeats each on an idle machine, core $CORE;
#          TIME_SET ("N:r ...", default "512:24 512:32 1024:24 1024:32") picks
#          the runs (rank 48 at N=512: TIME_SET=512:48)
#   run    the accuracy runs: akfine at N = 512, 1024 and ranks 24, 32 from
#          the steady N=256 FOM to T=17 (convective step, DLRA_DT_PARABOLIC=0),
#          a Tucker snapshot per unit time, all four in parallel on cores
#          $RUN_CORES at nice 10 (their wall times are not the reported cost).
#          RUN_SET ("N:r ...", default "1024:32 1024:24 512:32 512:24") picks the
#          runs; rank 48 at N=512 was added with RUN_SET=512:48 RUN_CORES=7,
#          after the rank-24 run had finished, to see whether the rank closes
#          the gap between ranks 24 and 32 at N=512
#   PAR    (environment) the factor c of the parabolic bound of the step,
#          dt = min(c h^2/nu, 0.3 h) (DLRA_DT_PARABOLIC): 0 (default) drops it,
#          the convective step dt = 0.3 h of the first runs, whose |h nu
#          lambda| = 3.6 N/Re doubles with every refinement (1.84 at N=512);
#          PAR=0.0768 keeps |h nu lambda| = 12 c at its N=256 value 0.92
#          (dt = 0.3 h at N=256, 0.15 h at 512, 0.075 h at 1024).  The run and
#          time phases put runs with PAR != 0 in directories ending in _par$PAR.
#          After diag (below): RUN_SET="1024:24 512:32 512:24" PAR=0.0768
#          RUN_CORES="5 6 3", then TIME_SET likewise
#   Since 2026-12-13 (Section 5 review): an entry of RUN_SET or TIME_SET
#          is "N:r" or "N:r:c", with c the factor of the parabolic bound of
#          that run (default: $PAR), so one call covers all steps.  The run
#          phase starts one run per core of $RUN_CORES and queues the rest,
#          longest first, and writes a Tucker snapshot every 0.25 time unit
#          (snapshot k holds t = 0.25 (k + 1)), for the time mean over
#          t = 10-17 and the rms fluctuation about it.  New run: N=1024,
#          rank 24 at c = 0.1536, |h nu lambda| = 1.84, half the convective
#          step: does the step that N=1024 needs shrink like h^2 (it fails,
#          as at N=512) or more slowly (it settles)?  DRYRUN=1 lists the
#          runs of the run and time phases without starting any.
#   diag   N=512, rank 24 with the step halved (dt = 0.15 h through the
#          parabolic bound, DLRA_DT_PARABOLIC = 0.15 nu N = 0.0768; |h nu
#          lambda| = 0.92 as at N=256) to T=8 on core $DIAG_CORE (6), nice 10:
#          does the drift of the fixed-rank trajectory at N=512 come from the
#          step (it falls) or from an error made once per step (it grows)?
#
# Environment: OUT (required); REF (Jan's continuation archive, as in
# run_s5_campaign.sh); CORE (2); RUN_CORES ("4 6 8 10 12 14": one logical
# CPU per physical core, CPUs 2k and 2k+1 being siblings); IDLE_LOAD (1.0);
# IDLE_POLL (120 s); REPS (3); NMAX (524288); RUN_SET, TIME_SET, PAR (see above);
# MAKEARGS as in run_s5_campaign.sh.
# =====================================================================
set -u
# S5_HERE: the experiments/ directory, when a frozen copy runs from elsewhere
HERE=${S5_HERE:-$(cd "$(dirname "$0")" && pwd)}
CAV=$HERE/cavity3d
OUT=${OUT:?output directory}
REF=${REF:-$CAV/data/ref_re1000_2026-12-02/dlra_re1000_fields_2026-12-02/track_n_continuation_2026-09-24}
SRC=${SRC:-$REF/seq256_T10/data/akwp_fom_Re1000_N256.bin}
CORE=${CORE:-2}
RUN_CORES=${RUN_CORES:-"4 6 8 10 12 14"}
DRYRUN=${DRYRUN:-0}
IDLE_LOAD=${IDLE_LOAD:-1.0}
IDLE_POLL=${IDLE_POLL:-120}
REPS=${REPS:-3}
NMAX=${NMAX:-524288}
MAKEARGS=${MAKEARGS:-"BLAS=openblas OPENBLAS_DIR=$HOME/miniforge3/pkgs/libopenblas-0.3.30-pthreads_h94d23a6_4/lib FFT=fftw"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DLRA_REF=fft:etd2:inc
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
LOG=$OUT/driver_fine.log
[ -e "$OUT/run_s5_campaign.sh" ] || [ -f "$OUT/campaign.out" ] && { echo "OUT is the campaign directory"; exit 1; }

say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
die() { say "ABORT: $*"; exit 1; }

label() {
  local c d=""
  c=$(git -C "$CAV" rev-parse --short HEAD)
  git -C "$CAV" diff --quiet HEAD -- . ../../PSI-BOIL/Src/DLRA || d=-dirty
  echo "$c$d"
}
BIN=""; PROBE=""
find_bins() {
  BIN=$(ls -t "$OUT"/bin/benchmark_dlra_* 2>/dev/null | head -1)
  PROBE=$(ls -t "$OUT"/bin/scaling_probe_* 2>/dev/null | head -1)
  [ -x "$BIN" ] && [ -x "$PROBE" ] || die "no frozen binaries in $OUT/bin: run the build phase first"
}
wait_idle() {
  local load n
  while :; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    n=$(pgrep -c '^(benchmark_dlra|scaling_probe)' || true)
    if [ "${n:-0}" -eq 0 ] && awk -v l="$load" -v m="$IDLE_LOAD" 'BEGIN { exit !(l < m) }'; then return 0; fi
    say "waiting for an idle machine (load $load, $n solver processes)"
    sleep "$IDLE_POLL"
  done
}

phase_build() {
  local lab; lab=$(label)
  say "build: $lab, make $MAKEARGS"
  (cd "$CAV" && make $MAKEARGS benchmark_dlra scaling_probe test_fine_start) >> "$LOG" 2>&1 || die "build failed"
  (cd "$CAV" && ./test_fine_start) >> "$LOG" 2>&1 || die "test_fine_start failed"
  mkdir -p "$OUT/bin"
  cp "$CAV/benchmark_dlra" "$OUT/bin/benchmark_dlra_$lab"
  cp "$CAV/scaling_probe" "$OUT/bin/scaling_probe_$lab"
  case $lab in *-dirty) git -C "$CAV" diff HEAD -- . ../../PSI-BOIL/Src/DLRA > "$OUT/bin/solver.diff";; esac
  mkdir -p "$OUT/bin/src"   # the new files are untracked, so the diff alone is not enough
  cp "$CAV"/{benchmark_dlra.cpp,fine_start.h,scaling_probe.cpp,test_fine_start.cpp,Makefile} "$OUT/bin/src/"
  { echo "# $(date -Is)"; uname -a; nproc; free -g; } > "$OUT/bin/machine.txt"
  say "build: frozen $OUT/bin/benchmark_dlra_$lab and scaling_probe_$lab; test_fine_start passed"
}

phase_probe() {
  find_bins
  local d=$OUT/R8/probe N
  mkdir -p "$d"
  N=512
  while [ "$N" -le "$NMAX" ]; do
    if ! grep -q '^RESULT' "$d/N$N.log" 2>/dev/null; then
      wait_idle
      say "probe: N=$N"
      { echo "# $(date -Is)  $(uptime)"; } > "$d/N$N.log"
      DLRA_ROUND_PROFILE=1 taskset -c "$CORE" /usr/bin/time -v "$PROBE" "$N" 16 2 100 >> "$d/N$N.log" 2>&1
      local rc=$?
      grep '^RESULT' "$d/N$N.log" | tee -a "$LOG"
      [ $rc -eq 0 ] || { say "probe: N=$N failed (exit $rc), stopping"; break; }
    fi
    N=$((N * 2))
  done
}

# Memory as in the campaign's steadymem runs: with these glibc thresholds the
# resident set follows the memory in use (no retained free heap).  Untimed,
# so several N may run at once.
phase_probemem() {
  find_bins
  local d=$OUT/R8/probemem N
  mkdir -p "$d"
  N=512
  while [ "$N" -le "$NMAX" ]; do
    if ! grep -q '^RESULT' "$d/N$N.log" 2>/dev/null; then
      say "probemem: N=$N"
      MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072 \
        taskset -c "$CORE" /usr/bin/time -v "$PROBE" "$N" 16 2 100 > "$d/N$N.log" 2>&1
      local rc=$?
      grep '^RESULT' "$d/N$N.log" | tee -a "$LOG"
      [ $rc -eq 0 ] || { say "probemem: N=$N failed (exit $rc), stopping"; break; }
    fi
    N=$((N * 2))
  done
}

PAR=${PAR:-0}
sfx() { [ "$1" = 0 ] || echo "_par$1"; }
akfine_env() {   # c N T_END [extra...]
  echo "DLRA_DT_PARABOLIC=$1 DLRA_AKFINE_SRC=$SRC DLRA_T_END=$3 ${*:4}"
}
# the runs of Table 4 (2026-12-13), longest first; c = 0: the convective step
ALL_RUNS="1024:24:0.0768 512:48:0 1024:32:0 1024:24:0.1536 512:32:0.0768 1024:24:0 512:32:0 512:24:0.0768 512:24:0"

phase_time() {
  [ "$DRYRUN" = 1 ] || find_bins
  local N r par k d tend nr
  for nr in ${TIME_SET:-$ALL_RUNS}; do
    IFS=: read -r N r par <<< "$nr"; par=${par:-$PAR}
    d=$OUT/R8/time_n${N}_r${r}$(sfx "$par")
    [ -f "$d/DONE" ] && continue
    tend=$(awk -v n="$N" -v c="$par" 'BEGIN { dt = 0.3 / n; p = c * 1000 / (n * n);
           if (c > 0 && p < dt) dt = p; printf "%.10g", 29.5 * dt }')   # 30 steps (Re = 1000)
    if [ "$DRYRUN" = 1 ]; then
      echo "time_n${N}_r${r}$(sfx "$par")  x$REPS  $(akfine_env $par $N $tend DLRA_AKFINE_WARMUP=5 DLRA_AKWP_SNAP=1e9) akfine 256 $N $r 1000"; continue
    fi
    mkdir -p "$d/data"
    echo "env $(akfine_env $par $N $tend DLRA_AKFINE_WARMUP=5 DLRA_AKWP_SNAP=1e9) taskset -c $CORE $BIN akfine 256 $N $r 1000" > "$d/command.txt"
    for k in $(seq 1 "$REPS"); do
      wait_idle
      say "time: N=$N r=$r PAR=$par rep $k"
      { echo "# $(date -Is)  $(uptime)"; } > "$d/rep$k.log"
      (cd "$d" && env $(akfine_env $par $N $tend DLRA_AKFINE_WARMUP=5 DLRA_AKWP_SNAP=1e9) \
         taskset -c "$CORE" /usr/bin/time -v "$BIN" akfine 256 "$N" "$r" 1000 >> "$d/rep$k.log" 2>&1)
      grep 'stepping wall time' "$d/rep$k.log" | tee -a "$LOG"
    done
    touch "$d/DONE"
  done
}

phase_run() {
  [ "$DRYRUN" = 1 ] || find_bins
  local cores=($RUN_CORES) N r par d nr c i
  local -A busy=()     # core -> pid of the run on it: one run per core
  for nr in ${RUN_SET:-$ALL_RUNS}; do    # longest first
    IFS=: read -r N r par <<< "$nr"; par=${par:-$PAR}
    d=$OUT/R8/n${N}_r${r}$(sfx "$par")
    [ -f "$d/DONE" ] && continue
    if [ "$DRYRUN" = 1 ]; then
      echo "n${N}_r${r}$(sfx "$par")  $(akfine_env $par $N 17 DLRA_AKWP_SNAP=0.25) akfine 256 $N $r 1000"; continue
    fi
    c=""
    while [ -z "$c" ]; do     # wait for a free core
      for i in "${cores[@]}"; do
        if [ -z "${busy[$i]:-}" ] || ! kill -0 "${busy[$i]}" 2>/dev/null; then c=$i; break; fi
      done
      [ -n "$c" ] || sleep 30
    done
    mkdir -p "$d/data"
    echo "env $(akfine_env $par $N 17 DLRA_AKWP_SNAP=0.25) nice -n 10 taskset -c $c $BIN akfine 256 $N $r 1000" > "$d/command.txt"
    say "run: N=$N r=$r PAR=$par on core $c"
    ( cd "$d" && { echo "# $(date -Is)  $(uptime)"; env $(akfine_env $par $N 17 DLRA_AKWP_SNAP=0.25) \
        nice -n 10 taskset -c "$c" /usr/bin/time -v "$BIN" akfine 256 "$N" "$r" 1000; } > run.log 2>&1 \
        && touch DONE; echo "[$(date -Is)] run: N=$N r=$r PAR=$par finished (exit $?)" >> "$LOG" ) &
    busy[$c]=$!
    sleep 2
  done
  [ "$DRYRUN" = 1 ] && return 0
  say "run: launched; wait for DONE files in $OUT/R8/n*"
  wait
  say "run: all finished"
}

phase_diag() {
  find_bins
  local d=$OUT/R8/diag_n512_r24_dthalf
  [ -f "$d/DONE" ] && return 0
  mkdir -p "$d/data"
  local e="DLRA_DT_PARABOLIC=0.0768 DLRA_AKFINE_SRC=$SRC DLRA_T_END=8 DLRA_AKWP_SNAP=1"
  echo "env $e nice -n 10 taskset -c ${DIAG_CORE:-6} $BIN akfine 256 512 24 1000" > "$d/command.txt"
  say "diag: N=512 r=24, dt = 0.15 h, on core ${DIAG_CORE:-6}"
  ( cd "$d" && { echo "# $(date -Is)  $(uptime)"; env $e nice -n 10 taskset -c "${DIAG_CORE:-6}" \
      /usr/bin/time -v "$BIN" akfine 256 512 24 1000; } > run.log 2>&1 && touch DONE )
  say "diag: finished"
}

[ $# -gt 0 ] || { sed -n 2,58p "$0"; exit 1; }
[ -f "$SRC" ] || die "source field $SRC missing"
for ph in "$@"; do
  case $ph in
    build) phase_build ;;
    probe) phase_probe ;;
    probemem) phase_probemem ;;
    time) phase_time ;;
    run) phase_run ;;
    diag) phase_diag ;;
    *) die "unknown phase $ph" ;;
  esac
done
