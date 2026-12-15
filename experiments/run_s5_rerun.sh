#!/usr/bin/env bash
# =====================================================================
# Re-run of the Section 5 campaigns (2026-12-13): the plan of
# docs/dev/rerun_power_step_2026-12-13.md in one call, about 40 hours.
#
#   nohup ./run_s5_rerun.sh <tag> > rerun_<tag>.out 2>&1 &     e.g. 2026-12-13
#
# Writes cavity3d/data/s5_<tag> (run_s5_campaign.sh) and
# cavity3d/data/s5_fine_<tag> (run_s5_fine.sh).  Order:
#   1. campaign: preflight and references; the accuracy runs on six cores,
#      with the FOM over the sampling windows at N=128, 96, 64 beside them
#      on the timing core;
#   2. campaign: timings on the idle machine;
#   3. fine grids: build; the nine accuracy runs, with the FOM windows at
#      N=256 and 192 beside them on the timing core;
#   4. fine grids: timings and the single-step probe on the idle machine.
# Finished runs are skipped, so the same call resumes an interrupted re-run.
# =====================================================================
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${1:?tag of the output directories, e.g. the date}
C=$HERE/cavity3d/data/s5_$TAG
F=$HERE/cavity3d/data/s5_fine_$TAG
export SETS="R2 R3 R4 R5 R6 R7 RA"
step() { echo "[$(date -Is)] rerun: $*"; }
cd "$HERE" || exit 1

step "1. campaign: preflight and references"
OUT=$C ./run_s5_campaign.sh preflight refs || { step "ABORT: preflight or references failed"; exit 1; }
step "1. campaign: accuracy runs; FOM windows at N=128, 96, 64 on the timing core"
( FOMEXT="128 96 64" OUT=$C ./run_s5_campaign.sh fomext > "$C/fomext_a.out" 2>&1 ) &
fa=$!
OUT=$C ./run_s5_campaign.sh run
wait $fa

step "2. campaign: timings"
OUT=$C ./run_s5_campaign.sh timing steady steadymem

step "3. fine grids: build"
OUT=$F ./run_s5_fine.sh build || { step "ABORT: fine-grid build failed"; exit 1; }
step "3. fine grids: accuracy runs; FOM windows at N=256, 192 on the timing core"
( FOMEXT="256 192" OUT=$C ./run_s5_campaign.sh fomext > "$C/fomext_b.out" 2>&1 ) &
fb=$!
OUT=$F ./run_s5_fine.sh run
wait $fb

step "4. fine grids: timings and probe"
OUT=$F ./run_s5_fine.sh time probe probemem

step "done"
OUT=$C ./run_s5_campaign.sh status
