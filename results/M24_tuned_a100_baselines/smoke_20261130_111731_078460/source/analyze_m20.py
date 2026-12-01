"""Analyze a complete M20 run using only the Python standard library."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "M20_single_pass_read"
SEEDS = range(12)
WORLD = 8
TOKENS = (1, 2, 4, 8, 16, 32)
PRIMARY = (1, 2, 4)
VLLM, OLD, TWO, ONE, STAMP_TWO, STAMP_ONE = IMPLS = (
    "U_vllm", "P_v0_c64", "P_two_c64", "P_one_c64", "S_two_c64", "S_one_c64",
)
STAMPED = (STAMP_TWO, STAMP_ONE)
CELLS = {(impl, tokens) for impl in IMPLS for tokens in TOKENS}
PHASES = ("barrier", "pull_sum_residual", "norm_reduce", "write_out", "push", "recv_wait", "end")
READ_PHASE = "pull_sum_residual"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, minimum, strict=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        return False
    return value > minimum if strict else value >= minimum


def rank_values(row, field, minimum=0, strict=False):
    values = row.get(field)
    require(isinstance(values, list) and len(values) == WORLD
            and all(finite(value, minimum, strict) for value in values),
            f"invalid {field}, expected {WORLD} valid rank values")
    return values


def exact_median_interval(values):
    """Shortest symmetric order-statistic interval with at least 99% coverage."""
    ordered = sorted(values)
    n = len(ordered)
    denominator = 2**n
    tail = 0
    rank = 0
    for k in range(1, (n + 1) // 2 + 1):
        tail += math.comb(n, k - 1)
        if 200 * tail > denominator:
            break
        rank, coverage = k, 1 - 2 * tail / denominator
    require(rank > 0, "too few independent launches for a finite 99% interval")
    return ordered[rank - 1], ordered[n - rank], rank, coverage


def statistics(values, duration=False):
    lower, upper, rank, coverage = exact_median_interval(values)
    midpoint = median(values)
    result = dict(n=len(values), median=midpoint, maximum=max(values), ci99=[lower, upper],
                  ci_order_indices=[rank, len(values) + 1 - rank], ci_coverage=coverage)
    if duration:
        result["ci_within_5_percent"] = lower >= midpoint * 0.95 and upper <= midpoint * 1.05
    return result


def parse_stamps(row, impl, tokens, launch):
    stamps = row.get("stamps")
    require(isinstance(stamps, list) and len(stamps) == WORLD, "invalid rank stamps")
    if impl not in STAMPED:
        require(all(stamp is None for stamp in stamps), "unexpected stamps in an unstamped cell")
        return []

    details = []
    for rank, stamp in enumerate(stamps):
        owner = rank * math.ceil(tokens / WORLD) < tokens
        require(isinstance(stamp, dict) and stamp.get("owner") is owner,
                f"rank {rank}: missing stamps or wrong owner flag")
        detail = dict(launch, rank=rank, owner=owner)
        for field in ("kernel_us", "block0_total_us"):
            value = stamp.get(field)
            require(finite(value, 0, strict=True), f"rank {rank}: invalid {field}")
            detail[field] = value
        for field, prefix in (("phases_us", "critical"), ("block0_phases_us", "block0")):
            phases = stamp.get(field)
            require(isinstance(phases, dict) and phases.keys() == set(PHASES),
                    f"rank {rank}: incomplete {field}")
            for phase in PHASES:
                value = phases[phase]
                require(finite(value, 0), f"rank {rank}: invalid {field}.{phase}")
                detail[f"{prefix}_{phase}_us"] = value
        if owner:
            require(detail[f"block0_{READ_PHASE}_us"] > 0, f"rank {rank}: zero owner read phase")
        details.append(detail)
    return details


def read_launch(path, seed):
    data = json.loads(path.read_text())
    require(isinstance(data, dict) and data.get("complete") is True and data.get("error") in (None, ""),
            f"incomplete or failed launch: {data.get('error') if isinstance(data, dict) else data}")
    args = data.get("args")
    require(isinstance(args, dict) and type(args.get("seed")) is int and args["seed"] == seed,
            "seed does not match filename")
    for key, expected in {"hidden": 5120, "dtype": "float16", "graph_ops": 20, "replays": 20,
                          "warmup_ms": 2000, "warm_replays": 50, "discard_first": 1}.items():
        require(args.get(key) == expected, f"unexpected args.{key}, expected {expected!r}")
    rows, order = data.get("rows"), data.get("order")
    require(isinstance(rows, list) and isinstance(order, list) and len(rows) == len(order) == len(CELLS),
            f"expected {len(CELLS)} rows and order entries")

    records, stamps = {}, []
    for index in range(-1, len(CELLS)):
        row = data.get("discarded") if index == -1 else rows[index]
        scheduled = order[max(index, 0)]
        require(isinstance(row, dict) and isinstance(scheduled, dict), f"row {index}: invalid row or order")
        impl, tokens = row.get("impl"), row.get("tokens")
        require(isinstance(impl, str) and type(tokens) is int and (impl, tokens) in CELLS,
                f"row {index}: unknown cell {impl!r}, {tokens!r}")
        label = f"row {index}, {impl}, {tokens} tokens"
        try:
            require((impl, tokens) not in records, "duplicate cell")
            require(row.get("order") == index and scheduled == {"impl": impl, "tokens": tokens},
                    "row does not match recorded order")
            require(row.get("hidden") == 5120 and row.get("dtype") == "float16"
                    and row.get("bytes") == tokens * 5120 * 2
                    and row.get("ctas") == (0 if impl == VLLM else 64), "unexpected cell configuration")
            require(row.get("correct") is True and row.get("error") == "",
                    f"correctness check failed: {row.get('error')!r}")
            timings = rank_values(row, "per_rank_us", strict=True)
            errors = rank_values(row, "per_rank_rel_err")
            elapsed = max(timings)
            worst_error = max(errors)
            require(row.get("max_us") == elapsed, "max_us does not match the slowest rank")
            require(row.get("max_rel_err") == worst_error and worst_error <= 2**-5,
                    f"invalid correctness error: {worst_error!r}")
            clocks = {name: rank_values(row, name, strict=True) for name in ("sm_mhz", "mem_mhz", "temp_c")}
            clocks["pstate"] = rank_values(row, "pstate")
            require(max(clocks["pstate"]) <= 15, "invalid GPU performance state")
            launch = dict(seed=seed, impl=impl, tokens=tokens, raw_file=path.name)
            row_stamps = parse_stamps(row, impl, tokens, launch)
            if index >= 0:
                records[impl, tokens] = dict(launch, order=index, us=elapsed, max_rel_err=worst_error,
                                             per_rank_us=timings, per_rank_rel_err=errors, **clocks)
                stamps.extend(row_stamps)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc

    return records, stamps


def read_run(run):
    status = json.loads((run / "status.json").read_text())
    require(isinstance(status, dict) and status.get("complete") is True and status.get("error") == ""
            and status.get("completed_launches") == len(SEEDS), f"incomplete or failed run: {status!r}")
    expected = {f"launch_{seed:02d}.json" for seed in SEEDS}
    # run.py also writes launch_NN.{execution,gpu_before,gpu_after}.json; only launch_NN.json holds timings.
    found = {path.name for path in run.glob("launch_*.json") if path.name.count(".") == 1}
    require(found == expected, f"launch file mismatch, missing {sorted(expected - found)}, "
                               f"unexpected {sorted(found - expected)}")
    records, stamps = {}, []
    for seed in SEEDS:
        path = run / f"launch_{seed:02d}.json"
        try:
            records[seed], launch_stamps = read_launch(path, seed)
        except (OSError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        stamps.extend(launch_stamps)
    return records, stamps


def summarize(run, records, stamps):
    def elapsed(seed, impl, tokens):
        return records[seed][impl, tokens]["us"]

    owners = {}
    for stamp in stamps:
        if stamp["owner"]:
            key = stamp["seed"], stamp["impl"], stamp["tokens"]
            owners.setdefault(key, []).append(stamp)

    cells, paired = {}, []
    for tokens in TOKENS:
        rows = []
        for seed in SEEDS:
            vllm, old, two, one, stamp_two, stamp_one = [elapsed(seed, impl, tokens) for impl in IMPLS]
            row = dict(seed=seed, tokens=tokens, two_stamp_ratio=stamp_two / two, one_stamp_ratio=stamp_one / one,
                       step_improvement_us=two - one, one_minus_vllm_us=one - vllm,
                       two_minus_old_us=two - old, old_minus_vllm_us=old - vllm,
                       old_minus_one_us=old - one)
            rows.append(row)

        def estimate(field):
            return statistics([row[field] for row in rows])

        overhead = {impl: estimate(field) for impl, field in
                    ((STAMP_TWO, "two_stamp_ratio"), (STAMP_ONE, "one_stamp_ratio"))}
        eligible = all(0.9 <= value["median"] <= 1.1 for value in overhead.values())
        timing = {impl: statistics([elapsed(seed, impl, tokens) for seed in SEEDS], duration=True) for impl in IMPLS}
        phase_summary = None
        p1 = None
        if eligible:
            phase_summary = {}
            for impl in STAMPED:
                fields = [f"block0_{phase}_us" for phase in PHASES] + ["block0_total_us"]
                phase_summary[impl] = {
                    field: statistics([max(owner[field] for owner in owners[seed, impl, tokens]) for seed in SEEDS],
                                      duration=True)
                    for field in fields
                }
            field = f"block0_{READ_PHASE}_us"
            for row in rows:
                seed = row["seed"]
                for impl, label in ((STAMP_TWO, "two"), (STAMP_ONE, "one")):
                    worst_owner = max(owners[seed, impl, tokens], key=lambda owner: owner[field])
                    row[f"{label}_read_us"] = worst_owner[field]
                    row[f"{label}_read_rank"] = worst_owner["rank"]
                row["read_improvement_us"] = row["two_read_us"] - row["one_read_us"]
            two_read = phase_summary[STAMP_TWO][field]["median"]
            one_read = phase_summary[STAMP_ONE][field]["median"]
            read_improvement = estimate("read_improvement_us")
            if tokens in PRIMARY:
                met = one_read <= 0.9 * two_read and read_improvement["ci99"][0] > 0
                p1 = "supported" if met else "not_supported"
            phase_summary["read_improvement_us"] = read_improvement
            phase_summary["read_reduction_fraction"] = (two_read - one_read) / two_read
        elif tokens in PRIMARY:
            p1 = "indeterminate"

        for row in rows:
            row["phase_eligible"] = eligible
        paired.extend(rows)

        two_minus_old = estimate("two_minus_old_us")
        old_minus_vllm = estimate("old_minus_vllm_us")
        control_shift = two_minus_old["median"] / timing[OLD]["median"]
        gap_shares = None
        if abs(control_shift) > 0.05:
            gap_status = "indeterminate_control_differs"
        elif old_minus_vllm["ci99"][1] <= 0:
            gap_status = "old_baseline_not_slower"
        elif old_minus_vllm["ci99"][0] <= 0:
            gap_status = "indeterminate_old_baseline_gap"
        else:
            gap_status = "available"
            gap_shares = dict(
                from_controlled_intervention=estimate("step_improvement_us")["median"] / old_minus_vllm["median"],
                from_old_to_one=estimate("old_minus_one_us")["median"] / old_minus_vllm["median"],
            )
        cells[str(tokens)] = dict(
            timing_us=timing, stamp_ratios=overhead, phase_eligible=eligible, phase_us=phase_summary,
            p1=p1, step_improvement_us=estimate("step_improvement_us"),
            one_minus_vllm_us=estimate("one_minus_vllm_us"), two_minus_old_us=two_minus_old,
            old_minus_vllm_us=old_minus_vllm, old_minus_one_us=estimate("old_minus_one_us"),
            old_control_shift_fraction=control_shift, old_gap_status=gap_status, old_gap_reduction=gap_shares,
        )

    supported_sizes = sum(cells[str(tokens)]["p1"] == "supported" for tokens in PRIMARY)
    indeterminate_sizes = sum(cells[str(tokens)]["p1"] == "indeterminate" for tokens in PRIMARY)
    if supported_sizes >= 2:
        p1 = "supported"
    elif supported_sizes + indeterminate_sizes >= 2:
        p1 = "indeterminate"
    else:
        p1 = "not_supported"
    step = cells["1"]["step_improvement_us"]
    lower, upper = cells["1"]["one_minus_vllm_us"]["ci99"]
    p3 = "still_slower" if lower > 0 else "caught_up_or_faster" if upper <= 0 else "indeterminate"
    checks = dict(p1=p1, p1_supported_sizes=supported_sizes, p1_indeterminate_sizes=indeterminate_sizes,
                  p2="supported" if step["median"] >= 0.50 and step["ci99"][0] > 0 else "not_supported",
                  p3=p3)
    summary = dict(source=str(run), launch_seeds=list(SEEDS), checks=checks, by_tokens=cells)
    return summary, paired


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, list) else value
                          for key, value in row.items()} for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing one finished M20 run")
    parser.add_argument("--out", type=Path, help="override the analysis output directory")
    options = parser.parse_args()
    run = options.run.resolve()
    out = (options.out or ROOT / "figures" / EXPERIMENT / run.name).resolve()
    try:
        require(out != run and run not in out.parents and out not in run.parents
                and out != ROOT / "results" and ROOT / "results" not in out.parents,
                "analysis outputs must be separate from the raw run and results directory")
        records, stamps = read_run(run)
        summary, paired = summarize(run, records, stamps)
        for stamp in stamps:
            stamp["phase_eligible"] = summary["by_tokens"][str(stamp["tokens"])]["phase_eligible"]
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "launches.csv", [row for seed in SEEDS for row in records[seed].values()])
        write_csv(out / "paired_launches.csv", paired)
        write_csv(out / "rank_stamps.csv", stamps)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f"M20 analysis failed: {exc}\n")
    print(f"M20 analysis written to {out}")


if __name__ == "__main__":
    main()
