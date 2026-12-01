"""Freeze winners from calibration and analyze only held-out M24 pairs."""

import argparse
import importlib.util
import json
from pathlib import Path
import re
from statistics import median

from config import CALIBRATION_SEEDS, KERNELS, SHAPES, VALIDATION_SEEDS, cell_order


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCE = HERE / "analyze_m20.py"
if not REFERENCE.is_file():
    REFERENCE = HERE.parent / "M20_single_pass_read" / "analyze.py"
spec = importlib.util.spec_from_file_location("m20_stats", REFERENCE)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def good(row):
    return row["correct"] is True and not row["error"]


def validate_row(row, cell, index):
    impl, hidden, tokens = cell
    if [row["impl"], row["hidden"], row["tokens"]] != [impl, hidden, tokens] or row["order"] != index:
        raise ValueError(f"wrong recorded cell: {cell!r}")
    if row["dtype"] != "bfloat16" or row["bytes"] != hidden * tokens * 2:
        raise ValueError(f"wrong recorded arguments for {cell!r}")
    if not good(row):
        return
    times = ref.rank_values(row, "per_rank_us", strict=True)
    errors = ref.rank_values(row, "per_rank_rel_err")
    if max(times) != row["max_us"] or max(errors) != row["max_rel_err"] or max(errors) > 2**-5:
        raise ValueError(f"time/error aggregates inconsistent for {cell!r}")
    if ref.rank_values(row, "sm_mhz") != [1410] * 8:
        raise ValueError(f"wrong GPU clocks for {cell!r}")
    ref.rank_values(row, "mem_mhz", strict=True)
    ref.rank_values(row, "temp_c", strict=True)


def read_phase(raw, phase):
    target = raw / phase
    schedule = json.loads((target / "schedule.json").read_text())
    all_runs, failures = {}, []
    for entry in schedule:
        seed, name = entry["seed"], entry["name"]
        key = f"{seed}_{name}"
        execution = json.loads((target / f"{key}.execution.json").read_text())
        if execution["rc"]:
            if phase != "calibration" or name == "core":
                raise ValueError(f"{phase} failed: {key}")
            failures.append(dict(group=name, seed=seed, rc=execution["rc"], file=str(target / f"{key}.log")))
            continue
        info = json.loads((target / f"{key}.json").read_text())
        cells = cell_order(seed, entry["cells"])
        if not info["complete"] or info["error"] or info["entry"] != entry or info["order"] != list(map(list, cells)):
            raise ValueError(f"worker schedule or completion mismatch: {key}")
        observed = {}
        for row in info["rows"]:
            index = row["order"]
            if index in observed or not 0 <= index < len(cells):
                raise ValueError(f"duplicate or invalid row index in {key}: {index}")
            validate_row(row, cells[index], index)
            identity = tuple(cells[index])
            if not good(row):
                if phase != "calibration" or row["impl"] in ("prototype", "vllm_default"):
                    raise ValueError(f"unexpected nonvalidatable {row['impl']}: {key}")
                failures.append(dict(group=name, seed=seed, cell=identity, error=row["error"]))
            observed[index] = row if good(row) else None
        for skip in info["skipped"]:
            index = skip["order"]
            if (phase != "calibration" or index in observed or not 0 <= index < len(cells)
                    or list(cells[index]) != skip["cell"] or not skip["reason"]):
                raise ValueError(f"invalid skipped cell in {key}: {skip!r}")
            observed[index] = None
            failures.append(dict(group=name, seed=seed, cell=skip["cell"], error=skip["reason"]))
        if len(observed) != len(cells):
            raise ValueError(f"missing rank timings or skip record {key}")
        tunings = set()
        if entry["probe"] and name.startswith("nccl_normal_"):
            log = (target / f"{key}.log").read_text(errors="replace")
            matches = re.findall(r"AllReduce:\s*(\d+)\s+Bytes\s*->\s*Algo\s+(\S+)\s+proto\s+(\S+)", log, re.I)
            tunings = {(int(size), algo.upper(), proto.upper()) for size, algo, proto in matches}
        all_runs[name, seed] = dict(rows={cells[index]: row for index, row in observed.items() if row is not None},
                                    nccl_runtime=info.get("nccl_runtime"), tunings=tunings)
    return all_runs, failures


def launch_signature(row):
    events = row.get("cuda_kernels_rank0") if row else None
    return tuple((event["kernel"], tuple(event.get("grid", ()))) for event in (events or ()) if "kernel" in event)


def eligibility_error(impl, group, row, runtime, tunings):
    names = " ".join(name for name, _ in launch_signature(row))
    expected = group.get("options", {}).get(impl, {}).get("expected_kernel")
    if expected and expected.lower() not in names.lower():
        return "the pinned external GPU kernel was not verified in the captured graph"
    if impl in ("vllm_1stage", "vllm_2stage"):
        if f"cross_device_reduce_{impl.rsplit('_', 1)[1]}" not in names:
            return "forced vLLM kernel not verified in captured graph"
    if impl.startswith("nccl_sym_"):
        if not runtime or runtime["registered_windows"] != 2:
            return "two native NCCL symmetric windows were not verified"
        forced = group["env"].get("NCCL_SYM_KERNEL")
        if forced is not None and forced not in names:
            return "forced symmetric NCCL kernel not verified in captured graph"
        if forced is None and not any(kernel in names for kernel in KERNELS.values()):
            return "no SM80 symmetric NCCL kernel verified in captured graph"
    if impl.startswith("nccl_normal_") and group["env"]:
        algo, proto = group["env"]["NCCL_ALGO"].upper(), group["env"]["NCCL_PROTO"].upper()
        protocol_in_name = re.search(rf"_{algo}_{proto}(?:[^A-Z0-9]|$)", names.upper())
        algorithm_in_name = re.search(rf"_{algo}(?:[^A-Z0-9]|$)", names.upper())
        tuning_proof = algorithm_in_name and (row["bytes"], algo, proto) in tunings
        if not (protocol_in_name or tuning_proof):
            return "requested ordinary NCCL algorithm and protocol not verified by device kernel and tuning log"
    return None


def freeze_winners(raw):
    raw = Path(raw)
    groups = json.loads((raw / "configurations.json").read_text())
    runs, failures = read_phase(raw, "calibration")
    cert_seed = CALIBRATION_SEEDS[0]
    winners, coverage = [], []
    for hidden, tokens in SHAPES:
        calibrated = []
        for group_name, group in groups.items():
            for impl in (["vllm_default", *group["impls"]] if group_name == "core" else group["impls"]):
                label = dict(impl=impl, group=group_name, hidden=hidden, tokens=tokens)
                series = [runs.get((group_name, seed), {}).get("rows", {}).get((impl, hidden, tokens))
                          for seed in CALIBRATION_SEEDS]
                if any(row is None for row in series):
                    coverage.append(dict(**label, eligible=False, reason="missing or invalid calibration observations"))
                    continue
                proof = runs[group_name, cert_seed]
                reason = eligibility_error(impl, group, series[0], proof["nccl_runtime"], proof["tunings"])
                if reason is not None:
                    coverage.append(dict(**label, eligible=False, reason=reason))
                    continue
                grid = launch_signature(series[0])
                if group_name != "core":
                    stock_key = ("vllm_default", hidden, tokens)
                    stock_profile = runs[group_name, cert_seed]["rows"].get(stock_key)
                    core_profile = runs["core", cert_seed]["rows"].get(stock_key)
                    if not launch_signature(core_profile) or launch_signature(stock_profile) != launch_signature(core_profile):
                        coverage.append(dict(**label, eligible=False, reason="vLLM default anchor launch differs or is unverified"))
                        continue
                data = dict(**label, eligible=True, calibration_times_us=[row["max_us"] for row in series],
                            signature=grid, median_us=median(row["max_us"] for row in series))
                calibrated.append(data)
                coverage.append(data)
        # For each group of effectively identical forced NCCL launches take one stable
        # representative, rather than giving a clamped CTA count additional votes.
        representatives = {}
        for candidate in sorted(calibrated, key=lambda item: item["impl"]):
            impl = candidate["impl"]
            signature = candidate["signature"]
            mode = "nccl_sym_direct" if impl.startswith("nccl_sym_") and not impl.endswith("_copy") else impl
            key = (mode, signature) if signature else impl
            representatives.setdefault(key, candidate)
        if not representatives:
            raise ValueError(f"no eligible baseline at {hidden=} {tokens=}")
        winner = min(representatives.values(), key=lambda item: (item["median_us"], item["impl"]))
        winners.append({key: winner[key] for key in ("hidden", "tokens", "impl", "group", "median_us")})
    return dict(seeds=list(CALIBRATION_SEEDS), winners=winners, coverage=coverage, failures=failures)


def compare(raw, frozen):
    runs, failures = read_phase(raw, "validation")
    if failures:
        raise ValueError(f"validation has failures: {failures!r}")
    results, paired = [], []
    for winner in frozen["winners"]:
        hidden, tokens, impl, group = (winner[k] for k in ("hidden", "tokens", "impl", "group"))
        rows = []
        for seed in VALIDATION_SEEDS:
            stored = runs[group, seed]["rows"]
            prototype = stored["prototype", hidden, tokens]
            stock = stored["vllm_default", hidden, tokens]
            selected = stored[impl, hidden, tokens]
            rows.append(dict(hidden=hidden, tokens=tokens, seed=seed, winner=impl, group=group,
                             prototype_us=prototype["max_us"], vllm_default_us=stock["max_us"],
                             selected_us=selected["max_us"],
                             selected_minus_prototype_us=selected["max_us"] - prototype["max_us"],
                             default_minus_prototype_us=stock["max_us"] - prototype["max_us"],
                             max_rank_error=max(row["max_rel_err"] for row in (prototype, stock, selected))))
        paired.extend(rows)
        timing = {key: ref.statistics([row[key] for row in rows], duration=True)
                  for key in ("prototype_us", "vllm_default_us", "selected_us")}
        comparisons = {key: ref.statistics([row[key] for row in rows])
                       for key in ("selected_minus_prototype_us", "default_minus_prototype_us")}
        lo, hi = comparisons["selected_minus_prototype_us"]["ci99"]
        label = "faster" if lo > 0 else "slower" if hi < 0 else "inconclusive"
        results.append(dict(**winner, timing=timing, comparisons=comparisons, prototype_vs_tuned=label))
    return results, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    raw = args.run.resolve()
    status = json.loads((raw / "status.json").read_text())
    if not status["complete"] or status["error"]:
        raise ValueError(f"incomplete experiment: {status}")
    stored = json.loads((raw / "winners.json").read_text())
    recomputed = freeze_winners(raw)
    if stored != json.loads(json.dumps(recomputed)):
        raise ValueError("stored winner map does not match independent calibration")
    results, paired = compare(raw, stored)
    destination = ROOT / "figures" / "M24_tuned_a100_baselines" / raw.name
    destination.mkdir(parents=True, exist_ok=True)
    summary = dict(source=str(raw), validation_seeds=list(VALIDATION_SEEDS), results=results,
                   calibration=stored, maximum_error=max(row["max_rank_error"] for row in paired))
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    ref.write_csv(destination / "paired_launches.csv", paired)
    for item in results:
        estimate = item["comparisons"]["selected_minus_prototype_us"]
        print(item["hidden"], item["tokens"], item["impl"], item["prototype_vs_tuned"],
              f"{estimate['median']:+.3f} µs", estimate["ci99"])
    print(destination / "summary.json")


if __name__ == "__main__":
    main()
