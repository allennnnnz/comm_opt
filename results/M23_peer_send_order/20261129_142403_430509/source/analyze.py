"""Validate and summarize all M23 cells using independent launch pairs."""

import argparse
import importlib.util
import json
from pathlib import Path

from bench import IMPLS, LAUNCH_SEED, SEEDS, TOKENS, cell_fields, cell_order, check_routes, launch_order, m20

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
REFERENCE = EXP / "analyze_m20.py"
if not REFERENCE.is_file():
    REFERENCE = EXP.parent / "M20_single_pass_read" / "analyze.py"
spec = importlib.util.spec_from_file_location("m20_analysis", REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
require, rank_values, statistics = reference.require, reference.rank_values, reference.statistics

PAIRS = (("B", "C"), ("C", "A"), ("C", "B"), ("A", "C"), ("D", "A"), ("B", "A"),
         *(("U_vllm", impl) for impl in ("A", "B", "C", "D")))


def validate_cell(row, cell, index):
    blocks = 0 if cell["impl"] == "U_vllm" else m20.BLOCKS
    require(row["order"] == index and all(row[key] == value for key, value in cell.items()), "cell order mismatch")
    require(row["ctas"] == blocks and row["bytes"] == 2 * cell["hidden"] * cell["tokens"], "wrong cell parameters")
    require(row["error"] == "" and row["correct"] is True, f"correctness failure: {row['error']}")
    times = rank_values(row, "per_rank_us", strict=True)
    errors = rank_values(row, "per_rank_rel_err")
    require(row["max_us"] == max(times), "recorded time differs from slowest rank")
    require(row["max_rel_err"] == max(errors) <= m20.ERROR_LIMIT, "rank error outside tolerance")
    require(rank_values(row, "sm_mhz") == [m20.EXPECTED_SM_MHZ] * m20.WORLD, "unexpected SM clock")
    rank_values(row, "mem_mhz", strict=True)
    rank_values(row, "temp_c", strict=True)
    require(max(rank_values(row, "pstate")) <= 15, "invalid performance state")
    require(row["stamps"] == [None] * m20.WORLD, "unexpected phase instrumentation")
    return row


def read_launch(directory, seed, order):
    tag = f"launch_{seed:02d}"
    require(json.loads((directory / f"{tag}.execution.json").read_text())["rc"] == 0, f"{tag} failed")
    data = json.loads((directory / f"{tag}.json").read_text())
    require(data["seed"] == seed and data["complete"] is True and data["error"] == "", f"{tag} incomplete")
    expected_settings = dict(graph_ops=20, replays=20, warm_replays=50, warmup_ms=2000, discard_first=1)
    require(data["order"] == order and data["settings"] == expected_settings, f"{tag} schedule or timing mismatch")
    validate_cell(data["discarded"], order[0], -1)
    return {(cell["impl"], cell["tokens"]): validate_cell(row, cell, index)
            for index, (row, cell) in enumerate(zip(data["rows"], order, strict=True))}


def read_run(directory):
    status = json.loads((directory / "status.json").read_text())
    require(status["complete"] is True and status["error"] == "" and status["completed_launches"] == len(SEEDS),
            f"formal run incomplete: {status!r}")
    expected = {f"launch_{seed:02d}.json" for seed in SEEDS}
    found = {path.name for path in directory.glob("launch_*.json") if path.name.count(".") == 1}
    require(found == expected, "missing or unexpected launch data")
    schedule = json.loads((directory / "schedule.json").read_text())
    orders = {str(seed): [cell_fields(*cell) for cell in cell_order(seed)] for seed in SEEDS}
    require(schedule["seed"] == LAUNCH_SEED and schedule["launch_order"] == launch_order()
            and schedule["orders"] == orders, "recorded schedule differs from preregistration")
    require(json.loads((directory / "route_check.json").read_text()) == check_routes(), "peer routes do not match")
    return {seed: read_launch(directory, seed, orders[str(seed)]) for seed in SEEDS}


def paired_rows(records):
    rows = []
    for tokens in TOKENS:
        for seed in SEEDS:
            times = {impl: records[seed][impl, tokens]["max_us"] for impl in IMPLS}
            differences = {f"{left}_minus_{right}": times[left] - times[right] for left, right in PAIRS}
            rows.append(dict(seed=seed, tokens=tokens, **times, **differences))
    return rows


def improvement(stat, target):
    low, high = stat["ci99"]
    if low > 0:
        return "supported" if stat["median"] >= target else "below_target"
    return "not_supported" if high <= 0 else "inconclusive"


def within_margin(stat, margin):
    low, high = stat["ci99"]
    if high <= margin:
        return "supported"
    return "not_supported" if low > margin else "inconclusive"


def judge(cells):
    small, wide = (cells[tokens]["paired_us"] for tokens in TOKENS)
    low, high = wide["B_minus_A"]["ci99"]
    gates = dict(
        improvement_64=improvement(wide["B_minus_C"], 0.15),
        catches_two_round_64=within_margin(wide["C_minus_A"], 0.10),
        retains_one_round_32=within_margin(small["C_minus_B"], 0.25),
        faster_than_two_round_32=improvement(small["A_minus_C"], 0),
    )
    return dict(gates=gates, meets_adoption_gates=all(value == "supported" for value in gates.values()),
                original_reversal="reproduced" if low > 0 else "opposite" if high < 0 else "inconclusive")


def summarize(rows):
    cells = {}
    for tokens in TOKENS:
        batch = [row for row in rows if row["tokens"] == tokens]
        cells[tokens] = dict(
            timing_us={impl: statistics([row[impl] for row in batch], duration=True) for impl in IMPLS},
            paired_us={pair: statistics([row[pair] for row in batch])
                       for pair in (f"{left}_minus_{right}" for left, right in PAIRS)},
        )
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    records = read_run(args.run)
    rows = paired_rows(records)
    cells = summarize(rows)
    outcomes = judge(cells)
    worst_error = max(cell["max_rel_err"] for launch in records.values() for cell in launch.values())
    result = dict(source=str(args.run.resolve()), launches=len(records), max_rel_err=worst_error, cells=cells,
                  outcomes=outcomes)
    output = ROOT / "figures" / EXP.name / args.run.name
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    reference.write_csv(output / "paired_launches.csv", rows)
    for tokens, cell in cells.items():
        print(f"{tokens} tokens")
        for name, stat in cell["timing_us"].items():
            print(f"  {name}: {stat['median']:.3f} us 99% CI [{stat['ci99'][0]:.3f}, {stat['ci99'][1]:.3f}]")
        for name, stat in cell["paired_us"].items():
            print(f"  {name}: {stat['median']:+.3f} us 99% CI [{stat['ci99'][0]:+.3f}, {stat['ci99'][1]:+.3f}]")
    print(json.dumps(outcomes))
    print(output / "summary.json")


if __name__ == "__main__":
    main()
