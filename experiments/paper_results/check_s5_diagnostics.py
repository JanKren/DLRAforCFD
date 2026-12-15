#!/usr/bin/env python3
"""Check the Section 5 diagnostics of an akwp run against the paper's lemmas.

    python3 check_s5_diagnostics.py [--baseline] data/akwp_diag_Re<Re>_N<N>_r<r>.csv

Reads the per-step CSV of `benchmark_dlra akwp dlra` written with
DLRA_PROJ_DIAG, DLRA_DIV_DIAG, DLRA_NORMAL_DIAG and DLRA_CORR_DIAG
(2026-12-02 columns) and checks, wherever the columns are filled:

  Lemma 1, item 2   ||G - P_step G|| <= kappa_Y ||G - P G||  (interpolatory run);
                    ||G - P_step G|| == ||G - P G||          (--baseline: the
                    step projects with P itself);
  Lemma 2           ||D Y^(2)|| <= delta^2 ||D Y*|| + delta ||D|| e_1 + ||D|| e_2,
                    and its two ingredients: ||D X_j|| <= delta ||D Y^(j-1)||
                    for the unrounded correction X_j, ||D E_j|| <= ||D|| e_j;
  consistency       the corrector's own ||D Y^(j-1)|| against the divergence
                    columns of the step (to the CSV's print precision).

Prints a summary and exits non-zero if a check fails.  Standard library only.
"""
import csv
import math
import sys


def val(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return math.nan


def main(argv):
    baseline = "--baseline" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 1:
        print(__doc__)
        return 2
    rows = list(csv.DictReader(open(paths[0])))
    fails = []
    print(f"{paths[0]}: {len(rows)} steps")

    # Lemma 1, item 2
    ratios, over_kappa, eq_dev, kappas = [], [], [], []
    for r in rows:
        for c in range(3):
            for s in (1, 2):
                npj, npp = val(r, f"nproj{s}_{c}"), val(r, f"nperp{s}_{c}")
                kap = val(r, f"kappa{s}_{c}")
                if not math.isnan(kap):
                    kappas.append(kap)
                if math.isnan(npj) or math.isnan(npp) or npp <= 0:
                    continue
                ratios.append(npj / npp)
                eq_dev.append(abs(npj - npp) / npp)
                if not math.isnan(kap):
                    over_kappa.append(npj / npp / kap)
    if ratios:
        print(f"  ||G-P_step G|| / ||G-P G||: {min(ratios):.3f} .. {max(ratios):.3f}")
        if baseline:
            print(f"  baseline: max relative difference {max(eq_dev):.2e}")
            if max(eq_dev) > 1e-10:
                fails.append("baseline projection differs from P")
        elif over_kappa:
            print(f"  kappa_Y {min(kappas):.1f} .. {max(kappas):.1f}; "
                  f"max ratio/kappa_Y {max(over_kappa):.3f}")
            if max(over_kappa) > 1.0 + 1e-12:
                fails.append("Lemma 1 bound violated")
    else:
        print("  no normal-component columns")

    # Lemma 2
    worst, worst_dx, worst_de, worst_in, n2 = 0.0, 0.0, 0.0, 0.0, 0
    for r in rows:
        d, dn = val(r, "delta"), val(r, "Dnorm")
        e1, e2 = val(r, "e1"), val(r, "e2")
        pred, c1, c2 = val(r, "divl2_pred"), val(r, "divl2_c1"), val(r, "divl2_c2")
        if math.isnan(e1) or math.isnan(e2) or math.isnan(c2):
            continue
        n2 += 1
        bound = d * d * pred + d * dn * e1 + dn * e2
        worst = max(worst, c2 / bound)
        for j, ref in ((1, pred), (2, c1)):
            din = val(r, f"din{j}")
            worst_dx = max(worst_dx, val(r, f"dX{j}") / (d * din))
            worst_de = max(worst_de, val(r, f"dE{j}") / (dn * val(r, f"e{j}")))
            worst_in = max(worst_in, abs(din - ref) / ref)
    if n2:
        print(f"  Lemma 2 over {n2} steps (delta {val(rows[-1], 'delta'):.3e}): "
              f"max ||D Y2|| / bound {worst:.3f}; max ||D X_j|| / (delta ||D Y||) "
              f"{worst_dx:.3f}; max ||D E_j|| / (||D|| e_j) {worst_de:.3f}; "
              f"input divergence vs log {worst_in:.1e}")
        if worst > 1.0 + 1e-9:
            fails.append("Lemma 2 bound violated")
        if worst_dx > 1.0 + 1e-6:
            fails.append("unrounded correction exceeds delta (Theta or sign wrong)")
        if worst_de > 1.0 + 1e-9:
            fails.append("||D E|| exceeds ||D|| e")
        if worst_in > 1e-3:
            fails.append("corrector divergence disagrees with the logged divergence")
    else:
        print("  no corrector columns")

    for f in fails:
        print("  FAIL:", f)
    print("  OK" if not fails else "  FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
