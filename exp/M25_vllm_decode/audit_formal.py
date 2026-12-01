"""Preserve descriptive timing for a completed M25 dataset with output mismatches."""

import argparse
import json
from pathlib import Path

from analyze import ARMS, BENEFIT, first_mismatch, metrics, read_arm, read_json, require, summarize
from run import ROOT, sha256, source_snapshot
from workload import PAIR_SEEDS, planned_arms


def scheduler_signature(case):
    fields = ("prefill_tokens", "prefill_requests", "decode_tokens", "decode_requests")
    return [tuple(event[key] for key in fields) for event in case["scheduler"]]


def submission_order(case):
    return [r["request_id"] for r in sorted(case["requests"], key=lambda r: r["submit_ns"])]


def audit(raw, schedule):
    require(schedule["phase"] == "formal" and schedule["entries"] == planned_arms("formal"),
            "output audit requires the registered formal schedule")
    require(read_json(raw / "status.json")["complete"] is True, "formal dataset is incomplete")
    require(source_snapshot() == schedule["identity"]["source_hashes"], "analysis source differs from dataset")
    model = schedule["model"]
    entries = {(e["seed"], e["arm"]): e for e in schedule["entries"]}
    cases = {}
    for seed in PAIR_SEEDS:
        stock, fused = (read_arm(raw, entries[seed, arm], model, "formal") for arm in ARMS)
        require(stock["engine"] == fused["engine"], "paired arms differ in engine options")
        for a, b in zip(stock["workloads"], fused["workloads"], strict=True):
            mismatch = first_mismatch(dict(workloads=[a]), dict(workloads=[b]))
            measurements = {arm: metrics(case) for arm, case in zip(ARMS, (a, b), strict=True)}
            benefits = {}
            for key, direction in BENEFIT.items():
                control, candidate = (measurements[arm][key] for arm in ARMS)
                benefits[key] = (direction * 100 * (candidate - control) / control
                                 if control and candidate is not None else None)
            cases.setdefault(a["name"], []).append(dict(
                seed=seed, first_mismatch=mismatch, same_submission_order=submission_order(a) == submission_order(b),
                same_scheduler_counts=scheduler_signature(a) == scheduler_signature(b),
                timing=measurements, benefit_pct=benefits))
    require(any(row["first_mismatch"] for rows in cases.values() for row in rows),
            "no output mismatch found: use the registered formal analyzer")
    return dict(model=model, source=str(raw), formal_exact_output=False, qualifying_main_workloads=[], cases={
        name: dict(exact_pairs=sum(row["first_mismatch"] is None for row in rows),
                   absolute={arm: {key: summarize(row["timing"][arm][key] for row in rows) for key in BENEFIT}
                             for arm in ARMS},
                   paired_benefit_pct={key: summarize(row["benefit_pct"][key] for row in rows) for key in BENEFIT},
                   pairs=rows) for name, rows in cases.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    raw = parser.parse_args().raw.resolve()
    result = audit(raw, read_json(raw / "schedule.json"))
    output = ROOT / "figures" / raw.parent.name / raw.name / "diagnostic.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        require(read_json(output) == json.loads(json.dumps(result)), "existing diagnostic differs")
    else:
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(output, sha256(output))


if __name__ == "__main__":
    main()
