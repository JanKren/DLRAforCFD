# The check cases, sourced by checks/Allcheck.  Each case runs in an empty
# directory with DL (benchmark_dlra) set; its output is run.log plus the text
# tables named by case_tables, all compared with checks/reference/<case>/.

CASES="cavity_diag cavity_mms cavity_oscillating cavity_adaptive cavity_akwp
       cavity_fine_start"

case_run() {
  case $1 in
    cavity_diag)
      "$DL" diag 16 100 4 0.1 ;;
    cavity_mms)
      "$DL" mms 16 100 16 0.1 ;;
    cavity_oscillating)
      DLRA_RANKS=8 "$DL" oscillating 16 100 1 1 ;;
    cavity_adaptive)
      DLRA_MAX_STEPS=40 "$DL" cavity_rank_adaptive 100 16 1e-4 4 2 16 ;;
    cavity_akwp)
      DLRA_T_END=0.5 "$DL" akwp fomfft 16 1000 &&
      DLRA_T_END=0.5 "$DL" akwp dlra 16 8 1000 ;;
    cavity_fine_start)
      DLRA_T_END=0.5 "$DL" akwp fomfft 16 1000 &&
      DLRA_T_END=0.2 DLRA_AKWP_SNAP=0.1 "$DL" akfine 16 32 8 1000 ;;
    *) echo "unknown case $1" >&2; return 2 ;;
  esac
}

case_tables() {
  case $1 in
    cavity_oscillating) echo data/osc_Re100_N16_Tp1.000.tsv ;;
    cavity_adaptive)    echo data/s2_adapt/rank_history.tsv ;;
    cavity_akwp)        echo data/akwp_fomfft_Re1000_N16.csv data/akwp_dlra_Re1000_N16_r8.csv ;;
    cavity_fine_start)  echo data/akfine_Re1000_N32_r8_snap0.csv data/akfine_Re1000_N32_r8_snap2.csv ;;
  esac
}
