"""Recompute E04 stage 2 gates from committed attempts and streaming results."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
M25 = EXP.parent / "M25_vllm_decode"
spec = importlib.util.spec_from_file_location("e04_m25_analysis", M25 / "analyze.py")
m25 = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(M25))
try:
    spec.loader.exec_module(m25)
finally:
    sys.path.pop(0)

MODELS = {"32B": 5120, "72B": 8192}
SIZES = (16, 32, 64)
OP_TOKENS = (1, 2, 4, 8, *SIZES)
OP_ARMS = ("fused", "fixed", "wheel", "fixed_ar", "wheel_ar")
SERVICE_ARMS = {"bi": ("stock1", "stock2", "fused", "wheel"),
                "default": ("stock1", "stock2", "fused")}
CASES = ("fixed_16", "fixed_32", "fixed_64", "staggered")
METRICS = ("tpot_ms", "throughput_tok_s", "ttft_ms", "itl_p99_ms", "itl_coverage")


def committed(raw, phase):
    schedule = m25.read_json(raw / "schedule.json")
    status = m25.read_json(raw / "status.json")
    m25.require(schedule.get("config", {}).get("phase", schedule.get("phase")) == phase and status["complete"],
                f"incomplete {phase} stage: {raw}")
    entries = schedule["entries"]
    results = status["results"]
    m25.require(len(entries) == len(results) and {e["tag"] for e in entries} == results.keys(),
                f"committed attempts differ from the schedule: {raw}")
    for entry in entries:
        record = results[entry["tag"]]
        path = (raw / record["result"]).resolve(strict=True)
        m25.require(entry.get("state") == "complete" and path.is_relative_to(raw.resolve()),
                    f"invalid committed attempt: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        m25.require(digest == record["result_sha256"], f"committed result hash changed: {path}")
        yield entry, path


def stats(values, *, duration=False):
    result = m25.summarize(values)
    if duration and result["ci99"] is not None:
        lower, upper = result["ci99"]
        point = result["median"]
        result["ci_within_5_percent"] = lower >= 0.95 * point and upper <= 1.05 * point
    return result


def compare(reference, candidate, *, higher_is_better=False):
    pairs = [(a, b) for a, b in zip(reference, candidate, strict=True) if a is not None and b is not None]
    sign = 1 if higher_is_better else -1
    return {
        "reference": stats([a for a, _ in pairs], duration=True),
        "candidate": stats([b for _, b in pairs], duration=True),
        "improvement": stats([sign * (b - a) for a, b in pairs]),
        "improvement_pct": stats([100 * sign * (b - a) / a for a, b in pairs if a > 0]),
    }


def positive(result):
    interval = result["improvement"]["ci99"]
    return interval is not None and interval[0] > 0


def operator(raw):
    expected = set(itertools.product(MODELS.values(), OP_TOKENS, OP_ARMS))
    launches = {}
    g1 = None
    for entry, path in committed(raw, "operator"):
        run = m25.read_json(path)
        if entry["kind"] == "g1":
            m25.require(g1 is None and run["complete"], f"invalid G1 result: {path}")
            g1 = str(path)
            continue
        seed = entry["seed"]
        m25.require(run["complete"] and run["seed"] == seed and seed not in launches, f"invalid launch: {path}")
        cells = {}
        for row in run["rows"]:
            key = row["hidden"], row["tokens"], row["impl"]
            elapsed = row["max_us"]
            m25.require(key not in cells and not row["error"] and math.isfinite(elapsed) and elapsed > 0,
                        f"invalid timing row: {path}, {key}")
            cells[key] = elapsed
        m25.require(cells.keys() == expected, f"operator timing matrix is incomplete: {path}")
        launches[seed] = cells
    m25.require(g1 is not None and launches.keys() == set(range(12)), "operator launches or G1 evidence missing")
    cells = []
    for width, tokens in itertools.product(MODELS.values(), OP_TOKENS):
        times = {arm: [launches[s][width, tokens, arm] for s in sorted(launches)] for arm in OP_ARMS}
        cells.append(dict(hidden=width, tokens=tokens,
                          fixed_vs_fused_us=compare(times["fixed"], times["fused"]),
                          wheel_vs_fused_us=compare(times["wheel"], times["fused"]),
                          wheel_vs_fixed_ar_us=compare(times["wheel_ar"], times["fixed_ar"]),
                          fixed_over_wheel_ar=stats([a / b for a, b in zip(times["fixed_ar"], times["wheel_ar"],
                                                                        strict=True)])))
    return dict(g1=True, g1_evidence=g1,
                g2=all(positive(c["fixed_vs_fused_us"]) for c in cells if c["tokens"] in SIZES),
                cells=cells)


def service(paths, mode):
    arms = SERVICE_ARMS[mode]
    runs = {}
    for raw in paths:
        for entry, path in committed(raw, mode):
            data = m25.read_json(path)
            model, seed, arm = key = entry["model"], entry["seed"], entry["arm"]
            m25.require(key not in runs and data["complete"] and not data["error"]
                        and (data["model"], data["seed"], data["arm"], data["mode"], data["phase"], data["graph"])
                        == (*key, mode, "formal", True), f"invalid service result: {path}")
            config = data["engine"]
            m25.require((config["hidden"], config["dtype"], config["quantization"], config["graph"])
                        == (MODELS[model], "torch.float16", None, "FULL_DECODE_ONLY"),
                        f"service configuration changed: {path}")
            cases = {}
            for actual, planned in zip(data["workloads"], m25.workload_cases("formal", seed), strict=True):
                m25.require(actual["name"] == planned["name"], f"case order changed: {path}")
                m25.check_case(actual, planned, seed)
                cases[actual["name"]] = actual
            runs[key] = config, cases
    seeds = m25.PAIR_SEEDS
    m25.require(runs.keys() == set(itertools.product(MODELS, seeds, arms)), f"incomplete {mode} service matrix")
    for model in MODELS:
        config = runs[model, seeds[0], "stock1"][0]
        m25.require(all(runs[model, seed, arm][0] == config for seed, arm in itertools.product(seeds, arms)),
                    f"arm configuration differs for {model}")
    mismatches, cells, total = [], [], Counter()
    first_mismatch = {}
    for model, case in itertools.product(MODELS, CASES):
        counts = Counter()
        timings = {arm: [] for arm in arms}
        for seed in seeds:
            by_arm = {arm: runs[model, seed, arm][1][case] for arm in arms}
            stocks = by_arm["stock1"]["requests"]
            counts["requests"] += len(stocks)
            for arm, actual in by_arm.items():
                timings[arm].append(m25.metrics(actual))
            for reference, duplicate, fused in zip(stocks, by_arm["stock2"]["requests"],
                                                   by_arm["fused"]["requests"], strict=True):
                differences = {}
                for arm, other in (("stock2", duplicate), ("fused", fused)):
                    a, b = reference["token_ids"], other["token_ids"]
                    index = next((i for i, pair in enumerate(zip(a, b, strict=True)) if pair[0] != pair[1]), None)
                    differences[arm] = index is not None
                    if index is not None:
                        counts[arm] += 1
                        event = dict(model=model, case=case, seed=seed, arm=arm, request=reference["request_id"],
                                     token_index=index, stock1_token=a[index], other_token=b[index])
                        mismatches.append(event)
                        first_mismatch.setdefault(arm, event)
                counts["both" if all(differences.values()) else "stock_only" if differences["stock2"]
                       else "fused_only" if differences["fused"] else "neither"] += 1
        total.update(counts)
        raw_timing = {arm: {key: [row[key] for row in rows] for key in METRICS} for arm, rows in timings.items()}
        by_comparison = {}
        for reference in ("stock1", "wheel") if mode == "bi" else ("stock1",):
            by_comparison[reference] = {
                key: compare(raw_timing[reference][key], raw_timing["fused"][key],
                             higher_is_better=key in ("throughput_tok_s", "itl_coverage"))
                for key in METRICS}
        cells.append(dict(model=model, case=case, mismatch=rate(counts), comparisons=by_comparison))
    result = dict(mode=mode, total_mismatch=rate(total),
                  model_mismatch={model: rate(model_counts(cells, model)) for model in MODELS},
                  cells=cells, first_mismatch=first_mismatch, mismatches=mismatches)
    if mode == "bi":
        result["g3"] = not mismatches
        result["g4"] = all(positive(c["comparisons"]["stock1"]["tpot_ms"])
                           for c in cells if c["case"] != "staggered")
    else:
        result["g5"] = total["fused"] <= total["stock2"]
    return result


def model_counts(cells, model):
    keys = ("requests", "stock2", "fused", "both", "stock_only", "fused_only", "neither")
    return Counter({key: sum(c["mismatch"][key] for c in cells if c["model"] == model) for key in keys})


def rate(counts):
    return dict(requests=counts["requests"], stock2=counts["stock2"], fused=counts["fused"], both=counts["both"],
                stock_only=counts["stock_only"], fused_only=counts["fused_only"], neither=counts["neither"],
                stock_rate=counts["stock2"] / counts["requests"], fused_rate=counts["fused"] / counts["requests"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("operator", "bi", "default"))
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.phase == "operator" and len(args.results) != 1:
        parser.error("operator analysis takes one completed stage")
    result = operator(args.results[0]) if args.phase == "operator" else service(args.results, args.phase)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key in {"g1", "g2", "g3", "g4", "g5"}}))


if __name__ == "__main__":
    main()
