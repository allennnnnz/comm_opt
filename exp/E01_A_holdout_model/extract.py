"""E01 extract: build cells.csv from M20/M21/M22/M23/M24 raw per-launch files (read-only on results/).

Target per (cell, version) = per-launch slowest-of-8-ranks time (max over per_rank_us), median across launches.
Only unstamped prototype versions are kept (M20/M22 stamped S_* versions and U_vllm / vllm_default are not
modelled; the vLLM median of the same run/cell is stored only as an extra column).
"""
import csv
import glob
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = ROOT / "figures" / "E01_A_holdout_model"

# (experiment, run dir, kind)
RUNS = [
    ("M20", "M20_single_pass_read/20261129_083520_773590", "m20"),
    ("M21", "M21_concurrent_decode/20261129_113627_953781", "m20"),
    ("M22", "M22_wide_read_regression/20261129_135011_813765", "m20"),
    ("M22", "M22_wide_read_regression/20261129_135545_679159", "m20"),
    ("M23", "M23_peer_send_order/20261129_142403_430509", "m23"),
    ("M24", "M24_tuned_a100_baselines/20261201_130710_276262_recovery_01/validation", "m24"),
]
# impl -> (version label, family, stagger s)
M20_MAP = {"P_v0_c64": ("v0", "v0", 0), "P_two_c64": ("two", "two", 0), "P_one_c64": ("one", "one", 0)}
M23_MAP = {"A": ("two", "two", 0), "B": ("one", "one", 0), "C": ("one_rot", "one", 1), "D": ("two_rot", "two", 1)}
VLLM = {"U_vllm", "vllm_default"}


def slowest(row):
    v = row["per_rank_us"]
    assert len(v) == 8 and all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in v)
    assert row["max_us"] == max(v)
    return max(v)


def step_for(version, family, hidden):
    return 512 if family in ("v0", "two") else hidden // 8  # one-pass: block threads = 640 (5120) / 1024 (8192)


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = OUT / stamp
    out.mkdir(parents=True)
    acc = {}  # (run, H, dtype, T, version) -> dict(seed -> us); also vllm
    meta = {}
    vll = {}
    for exp, rel, kind in RUNS:
        run = R / rel
        files = sorted(glob.glob(str(run / ("launch_[0-9][0-9].json" if kind != "m24" else "24[0-9][0-9]_sglang_custom_v2.json"))))
        assert files, rel
        for f in files:
            d = json.load(open(f))
            assert d["complete"] is True and d["error"] in (None, ""), f
            seed = d["entry"]["seed"] if kind == "m24" else (d["args"]["seed"] if "args" in d else d["seed"])
            for row in d["rows"]:
                impl = row["impl"]
                if kind == "m24":
                    if impl == "prototype":
                        h, t = row["hidden"], row["tokens"]
                        if (h, t) == (8192, 64):
                            lab, fam, s = "proto_two_rot", "two", 1
                        else:
                            lab, fam, s = "proto_one", "one", 0
                    elif impl == "vllm_default":
                        lab = None
                    else:
                        continue
                else:
                    mp = M23_MAP if kind == "m23" else M20_MAP
                    if impl in VLLM:
                        lab = None
                    elif impl in mp:
                        lab, fam, s = mp[impl]
                    else:
                        continue  # stamped S_* versions
                assert row["correct"] is True and row["error"] == "", (f, impl)
                key = (exp, rel, row["hidden"], row["dtype"], row["tokens"])
                us = slowest(row)
                if lab is None:
                    vll.setdefault(key, {})[seed] = us
                    continue
                k = key + (lab,)
                assert seed not in acc.setdefault(k, {}), (k, seed)
                acc[k][seed] = us
                meta[k] = (fam, s)
    rows = []
    for k in sorted(acc):
        exp, rel, h, dt, t, lab = k
        fam, s = meta[k]
        seeds = sorted(acc[k])
        vals = [acc[k][x] for x in seeds]
        vm = vll.get(k[:5])
        rows.append(dict(experiment=exp, run_dir=rel, hidden=h, tokens=t, dtype=dt, version=lab, family=fam,
                         stagger=s, step=step_for(lab, fam, h), n_launches=len(vals), median_us=median(vals),
                         vllm_median_us=median(vm.values()) if vm else "",
                         seeds=";".join(map(str, seeds)),
                         per_launch_us=";".join(repr(x) for x in vals)))
    with open(out / "cells.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out / "cells.csv", len(rows), "rows")
    from collections import Counter
    c = Counter((r["experiment"], r["hidden"]) for r in rows)
    for k in sorted(c):
        print(k, c[k])


if __name__ == "__main__":
    main()
