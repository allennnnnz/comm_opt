"""E01 evaluate (S12): frozen models from model.json vs hidden=8192 rows. NOT to be run until the main conversation confirms the freeze.

Outputs to figures/E01_A_holdout_model/<same dir>/: eval_cells.csv, eval_times.csv, eval_summary.json. No pass/fail judgement.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import latest_dir, load_cells, predict_mech, predict_size


def exact_median_interval(values):
    """Shortest symmetric order-statistic interval with at least 99% coverage (same method as M20 analyze.py)."""
    ordered = sorted(values)
    n = len(ordered)
    denominator = 2**n
    tail = 0
    rank = 0
    for k in range(1, (n + 1) // 2 + 1):
        tail += math.comb(n, k - 1)
        if 200 * tail > denominator:
            break
        rank = k
    assert rank > 0, "too few launches"
    return ordered[rank - 1], ordered[n - rank]


def main():
    d = latest_dir() if len(sys.argv) < 2 else Path(sys.argv[1])
    model = json.loads((d / "model.json").read_text())
    coef = model["mechanism"]["coef"]
    size = {f: (v["a"], v["b"]) for f, v in model["size_only"].items()}
    test = load_cells(d / "cells.csv", hidden=8192)
    assert len(test) >= 4, "fewer than 4 test cells: stop and report (S12)"
    cells = defaultdict(list)
    for r in test:
        cells[(r["run_dir"], r["dtype"], r["tokens"])].append(r)
    for r in test:
        r["pred_mech"] = predict_mech(coef, r)
        r["pred_size"] = predict_size(size, r)
    # time errors
    with open(d / "eval_times.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "run_dir", "dtype", "tokens", "version", "measured_us", "pred_mech_us", "err_mech", "pred_size_us", "err_size"])
        for r in test:
            r["err_mech"] = abs(r["pred_mech"] - r["median_us"]) / r["median_us"]
            r["err_size"] = abs(r["pred_size"] - r["median_us"]) / r["median_us"]
            w.writerow([r["experiment"], r["run_dir"], r["dtype"], r["tokens"], r["version"], r["median_us"], r["pred_mech"], r["err_mech"], r["pred_size"], r["err_size"]])
    # version selection
    detail, hits = [], {"mech": [], "size": []}
    for key, rs in sorted(cells.items()):
        if len(rs) < 2:
            continue
        meas = sorted(rs, key=lambda r: r["median_us"])
        top1, top2 = meas[0], meas[1]
        seeds1 = top1["seeds"].split(";")
        seeds2 = top2["seeds"].split(";")
        assert seeds1 == seeds2
        diff = [a - b for a, b in zip(top1["per_launch"], top2["per_launch"])]  # top1 - top2 (paired, same launch)
        lo, hi = exact_median_interval(diff)
        tie = lo <= 0 <= hi
        row = dict(experiment=rs[0]["experiment"], run_dir=key[0], dtype=key[1], tokens=key[2], n_versions=len(rs),
                   measured_best=top1["version"], measured_second=top2["version"], paired_diff_median=median(diff),
                   ci99_lo=lo, ci99_hi=hi, ci_includes_zero=tie)
        for m, fld in (("mech", "pred_mech"), ("size", "pred_size")):
            pbest = min(rs, key=lambda r: r[fld])["version"]
            # S12: when the top two are statistically tied, either of the top two counts as correct (not any version).
            ok = pbest == top1["version"] or (tie and pbest == top2["version"])
            row[f"pred_best_{m}"] = pbest
            row[f"correct_{m}"] = ok
            hits[m].append(ok)
        detail.append(row)
    with open(d / "eval_cells.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)
    summ = {"n_test_rows": len(test), "n_selection_cells": len(detail)}
    for m in ("mech", "size"):
        e = [r[f"err_{m}"] for r in test]
        summ[m] = {"selection_correct": sum(hits[m]), "selection_total": len(hits[m]),
                   "selection_fraction": sum(hits[m]) / len(hits[m]),
                   "time_rel_err_median": median(e), "time_rel_err_max": max(e)}
    (d / "eval_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
