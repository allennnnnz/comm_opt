"""Validate and analyze one M21 run using the Python standard library."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from exp.M20_single_pass_read.analyze import (  # noqa: E402
    OLD, ONE, SEEDS, TWO, VLLM, WORLD, finite, rank_values, require, statistics, write_csv,
)


EXPERIMENT = "M21_concurrent_decode"
WIDTHS = (5120, 8192)
DTYPES = ("float16", "bfloat16")
TOKENS = (16, 32, 64)
IMPLS = (VLLM, OLD, TWO, ONE)
CONFIGS = tuple(product(WIDTHS, DTYPES, TOKENS))
CELLS = {(*config, impl) for config in CONFIGS for impl in IMPLS}
COMPARISONS = (
    (TWO, ONE, "two_minus_one"),
    (VLLM, ONE, "vllm_minus_one"),
    (OLD, ONE, "old_minus_one"),
    (OLD, TWO, "old_minus_two"),
    (VLLM, OLD, "vllm_minus_old"),
    (VLLM, TWO, "vllm_minus_two"),
)


def reject_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def read_json(path):
    try:
        data = json.loads(path.read_text(), parse_constant=reject_constant)
        require(isinstance(data, dict), "expected a JSON object")
        return data
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def read_row(row, scheduled, index, seed, filename):
    require(isinstance(row, dict), "expected a row object")
    config = {field: row.get(field) for field in ("hidden", "dtype", "tokens", "impl")}
    hidden, dtype, tokens, impl = config.values()
    require(type(hidden) is int and type(tokens) is int and isinstance(impl, str)
            and isinstance(dtype, str) and (hidden, dtype, tokens, impl) in CELLS,
            f"unknown cell {config!r}")
    require(type(row.get("order")) is int and row["order"] == index and config == scheduled,
            "row does not match recorded order")
    require(row.get("bytes") == tokens * hidden * 2 and row.get("ctas") == (0 if impl == VLLM else 64),
            "unexpected cell configuration")
    require(row.get("correct") is True and row.get("error") == "",
            f"correctness check failed: {row.get('error')!r}")
    timings = rank_values(row, "per_rank_us", strict=True)
    errors = rank_values(row, "per_rank_rel_err")
    elapsed, worst_error = max(timings), max(errors)
    require(row.get("max_us") == elapsed, "max_us does not match the slowest rank")
    require(row.get("max_rel_err") == worst_error and worst_error <= 2**-5,
            f"invalid correctness error: {worst_error!r}")
    state = {name: rank_values(row, name, strict=True) for name in ("sm_mhz", "mem_mhz", "temp_c")}
    state["pstate"] = rank_values(row, "pstate")
    require(all(clock == 1410 for clock in state["sm_mhz"]), "pre-timing SM clock differs from 1410 MHz")
    require(max(state["pstate"]) <= 15, "invalid GPU performance state")
    return (hidden, dtype, tokens, impl), dict(
        seed=seed, **config, order=index, raw_file=filename, us=elapsed,
        max_rel_err=worst_error, per_rank_us=timings, per_rank_rel_err=errors, **state,
    )


def read_launch(path, seed):
    data = read_json(path)
    require(data.get("complete") is True and data.get("error") == "",
            f"incomplete or failed launch: {data.get('error')!r}")
    args = data.get("args")
    require(isinstance(args, dict), "missing launch settings")
    expected = dict(seed=seed, graph_ops=20, replays=20, warmup_ms=2000, warm_replays=50, discard_first=1)
    for key, value in expected.items():
        require(type(args.get(key)) is int and args[key] == value, f"expected args.{key} = {value}")
    for key, value in (("hidden", WIDTHS), ("dtype", DTYPES), ("tokens", TOKENS)):
        require(args.get(key) == list(value), f"expected args.{key} = {list(value)!r}")
    rows, order = data.get("rows"), data.get("order")
    require(isinstance(rows, list) and isinstance(order, list) and len(rows) == len(order) == len(CELLS),
            f"expected {len(CELLS)} rows and order entries")
    records = {}
    for index, row in enumerate([data.get("discarded"), *rows], start=-1):
        try:
            key, record = read_row(row, order[max(index, 0)], index, seed, path.name)
            if index >= 0:
                require(key not in records, f"duplicate cell {key!r}")
                records[key] = record
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"row {index}: {exc}") from exc
    return records


def read_run(run):
    status = read_json(run / "status.json")
    require(status.get("benchmark_complete") is True and status.get("completed_launches") == len(SEEDS),
            f"benchmark incomplete: {status!r}")
    expected = {f"launch_{seed:02d}.json" for seed in SEEDS}
    found = {path.name for path in run.glob("launch_*.json") if path.name.count(".") == 1}
    require(found == expected, f"launch file mismatch, missing {sorted(expected - found)}, "
                               f"unexpected {sorted(found - expected)}")
    records = {}
    for seed in SEEDS:
        path = run / f"launch_{seed:02d}.json"
        try:
            records[seed] = read_launch(path, seed)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return records, status


def summarize_benchmark(records):
    cells, paired, metrics = [], [], []
    for hidden, dtype, tokens in CONFIGS:
        config = dict(hidden=hidden, dtype=dtype, tokens=tokens)
        rows = []
        for seed in SEEDS:
            times = {impl: records[seed][hidden, dtype, tokens, impl]["us"] for impl in IMPLS}
            differences = {f"{name}_us": times[baseline] - times[comparison]
                           for baseline, comparison, name in COMPARISONS}
            rows.append(dict(seed=seed, **config, **{f"{impl}_us": time for impl, time in times.items()},
                             **differences))
        paired.extend(rows)
        timing = {impl: statistics([row[f"{impl}_us"] for row in rows], duration=True) for impl in IMPLS}
        differences = {}
        for baseline, _, name in COMPARISONS:
            estimate = statistics([row[f"{name}_us"] for row in rows])
            estimate["reduction_fraction"] = estimate["median"] / timing[baseline]["median"]
            differences[name] = estimate
        criteria = {}
        for prediction, comparison, threshold in (
            ("p1", "two_minus_one", 0.05), ("p2", "vllm_minus_one", 0.10),
        ):
            estimate = differences[comparison]
            criteria[prediction] = estimate["reduction_fraction"] >= threshold and estimate["ci99"][0] > 0
        cells.append(dict(config, timing_us=timing, paired_difference_us=differences, meets_threshold=criteria))
        for name, estimate in timing.items():
            metrics.append(dict(config, metric="timing", comparison=name, **estimate))
        for name, estimate in differences.items():
            metrics.append(dict(config, metric="paired_difference", comparison=name, **estimate))

    checks = {}
    for prediction in ("p1", "p2"):
        counts = {str(hidden): sum(cell["meets_threshold"][prediction] for cell in cells
                                   if cell["dtype"] == "bfloat16" and cell["hidden"] == hidden)
                  for hidden in WIDTHS}
        checks[prediction] = dict(
            status="supported" if all(count >= 2 for count in counts.values()) else "not_supported",
            qualifying_sizes_by_width=counts,
        )
    return cells, paired, metrics, checks


def stress_rank_failures(path, issues):
    failures = []
    for rank in range(WORLD):
        source = path.with_name(f"{path.stem}.rank{rank}.failure.json")
        if not source.exists():
            continue
        try:
            failure = read_json(source)
            require(type(failure.get("rank")) is int and failure["rank"] == rank
                    and type(failure.get("epoch")) is int and failure["epoch"] > 0
                    and failure.get("tokens") in TOKENS
                    and any(failure.get(field) is True for field in ("output", "residual", "counter")),
                    f"{source.name}: invalid per-rank failure")
            failures.append(dict(failure, raw_file=source.name))
        except ValueError as exc:
            issues.append(str(exc))
    return failures


def stress_result(run, hidden, completed_widths):
    path = run / f"stress_{hidden}.json"
    execution_path = run / f"stress_{hidden}.execution.json"
    issues = []
    data, execution = {}, {}
    for source in (path, execution_path):
        try:
            payload = read_json(source)
            if source == path:
                data = payload
            else:
                execution = payload
        except ValueError as exc:
            issues.append(str(exc))

    result = {field: data.get(field) for field in (
        "status", "error", "failure", "calls", "attempted_calls", "counts", "elapsed_s",
        "rank_errors", "gemm_submitted", "gemm_completed",
    )}
    result.update(raw_file=path.name, execution_file=execution_path.name,
                  returncode=execution.get("rc"), issues=issues)
    failures = stress_rank_failures(path, issues)
    result["rank_failures"] = failures
    if failures:
        issues.append("verification mismatch recorded by a rank")
        return dict(result, verdict="not_supported")
    if not data:
        return dict(result, verdict="indeterminate")

    calls, elapsed, counts = (data.get(field) for field in ("calls", "elapsed_s", "counts"))
    rank_errors = data.get("rank_errors")
    if data.get("hidden") != hidden or data.get("dtype") != "bfloat16":
        issues.append("unexpected stress configuration")
        return dict(result, verdict="indeterminate")
    if data.get("status") == "incorrect" or (
        isinstance(rank_errors, list) and any(type(n) is int and n > 0 for n in rank_errors)
    ):
        issues.append("verification mismatch")
        return dict(result, verdict="not_supported")

    if data.get("complete") is not True or data.get("status") != "complete":
        issues.append("stress did not report completion")
    if type(execution.get("rc")) is not int or execution["rc"] != 0:
        issues.append("stress did not exit successfully")
    if hidden not in completed_widths:
        issues.append("runner did not accept the completed stress run")
    if data.get("error") != "" or data.get("failure") is not None:
        issues.append("stress reported an execution error")
    if not finite(elapsed, 60):
        issues.append("fewer than 60 stress seconds verified")
    elif elapsed > 180:
        issues.append("stress exceeded the 180-second limit")
    if type(data.get("attempted_calls")) is not int or data["attempted_calls"] != calls:
        issues.append("attempted and verified call counts differ")
    if type(calls) is not int or calls < 10_000:
        issues.append("fewer than 10,000 calls verified")
    if type(calls) is not int or not isinstance(counts, dict) or set(counts) != {str(n) for n in TOKENS} or any(
        type(counts[str(tokens)]) is not int or counts[str(tokens)] != (calls + 2 - i) // 3
        for i, tokens in enumerate(TOKENS)
    ):
        issues.append("token counts do not match the call count and round-robin schedule")
    if not valid_rank_counts(rank_errors, minimum=0) or any(rank_errors):
        issues.append("missing or invalid per-rank verification counts")
    submitted, completed = data.get("gemm_submitted"), data.get("gemm_completed")
    if (not valid_rank_counts(submitted, minimum=1) or not valid_rank_counts(completed, minimum=1)
            or submitted != completed):
        issues.append("missing, unfinished, or invalid per-rank matrix work")
    return dict(result, verdict="indeterminate" if issues else "supported")


def valid_rank_counts(values, minimum):
    return isinstance(values, list) and len(values) == WORLD and all(
        type(count) is int and count >= minimum for count in values
    )


def summarize_stress(run, status):
    completed_widths = status.get("completed_stress_widths")
    if not isinstance(completed_widths, list):
        completed_widths = []
    by_width = {str(hidden): stress_result(run, hidden, completed_widths) for hidden in WIDTHS}
    counts = {verdict: sum(row["verdict"] == verdict for row in by_width.values())
              for verdict in ("supported", "not_supported", "indeterminate")}
    if counts["not_supported"]:
        verdict = "not_supported"
    elif counts["indeterminate"]:
        verdict = "indeterminate"
    else:
        verdict = "supported"
    return dict(status=verdict, width_counts=counts, by_width=by_width)


def print_summary(cells, checks):
    for cell in cells:
        print(f'{cell["hidden"]} {cell["dtype"]} {cell["tokens"]} tokens')
        for impl, estimate in cell["timing_us"].items():
            lower, upper = estimate["ci99"]
            print(f'  {impl:<12} median {estimate["median"]:.3f} us, max {estimate["maximum"]:.3f} us, '
                  f'99% CI [{lower:.3f}, {upper:.3f}], within ±5% {estimate["ci_within_5_percent"]}')
        for name in ("two_minus_one", "vllm_minus_one"):
            estimate = cell["paired_difference_us"][name]
            lower, upper = estimate["ci99"]
            print(f'  {name:<16} median {estimate["median"]:+.3f} us, 99% CI [{lower:+.3f}, {upper:+.3f}], '
                  f'reduction {estimate["reduction_fraction"]:+.2%}')
    for prediction in ("p1", "p2"):
        check = checks[prediction]
        counts = ", ".join(f"{width} {count}/3" for width, count in check["qualifying_sizes_by_width"].items())
        print(f"{prediction.upper()} {check['status']} (BF16 {counts})")
    print(f'P3 {checks["p3"]["status"]}')
    for width, row in checks["p3"]["by_width"].items():
        print(f'  {width} {row["verdict"]}, verified calls {row["calls"]}, elapsed seconds {row["elapsed_s"]}')
        for issue in row["issues"]:
            print(f"    {issue}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing one M21 run")
    parser.add_argument("--out", type=Path, help="override the analysis output directory")
    options = parser.parse_args()
    run = options.run.resolve()
    out = (options.out or ROOT / "figures" / EXPERIMENT / run.name).resolve()
    try:
        results = ROOT / "results"
        require(out != run and run not in out.parents and out not in run.parents
                and out != results and results not in out.parents,
                "analysis outputs must be separate from the raw run and results directory")
        records, status = read_run(run)
        cells, paired, metrics, checks = summarize_benchmark(records)
        checks["p3"] = summarize_stress(run, status)
        integration_criteria_met = (status.get("complete") is True
                                    and all(check["status"] == "supported" for check in checks.values()))
        summary = dict(source=str(run), launch_seeds=list(SEEDS), run_status=status, checks=checks, cells=cells,
                       integration_criteria_met=integration_criteria_met)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "launches.csv", [row for seed in SEEDS for row in records[seed].values()])
        write_csv(out / "paired_launches.csv", paired)
        write_csv(out / "cells.csv", metrics)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f"M21 analysis failed: {exc}\n")
    print_summary(cells, checks)
    print(f"Integration criteria met: {integration_criteria_met}")
    print(f"M21 analysis written to {out}")


if __name__ == "__main__":
    main()
