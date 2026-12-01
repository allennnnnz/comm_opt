"""Validate streaming outputs and summarize independent service-launch pairs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from commopt_m25.dispatch import CAPTURE_SIZES, select_kernel
from workload import (AWQ_BACKENDS, MODELS, OUTPUT_TOKENS, PAIR_SEEDS, VALIDATION_SCHEDULER,
                      make_requests, planned_arms, workload_cases)

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
ARMS = ("stock", "fused")
VALIDATION_SIZES = {1, 16, 32, 48, 63, 64}
BENEFIT = {"ttft_ms": -1, "tpot_ms": -1, "itl_p99_ms": -1, "throughput_tok_s": 1}
DISPATCH_KEYS = ("effective", "padded", "decode", "graph", "kernel")


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_arm(raw, entry, model, phase):
    tag = entry["tag"]
    result = read_json(raw / f"{tag}.json")
    require(result["complete"] is True and not result["error"], f"{tag} did not complete: {result['error']}")
    expected = dict(model=model, revision=MODELS[model][1], phase=phase, arm=entry["arm"],
                    seed=entry["seed"], graph=entry["graph"])
    require(all(result[key] == value for key, value in expected.items()), f"{tag} arm metadata changed")
    config = result["engine"]
    require(config["hidden"] == MODELS[model][2] and config["dtype"] == "torch.float16"
            and config["max_num_seqs"] == 64 and config["max_num_batched_tokens"] == 8192
            and config["max_model_len"] == 512 and config["quantization"] in AWQ_BACKENDS,
            f"{tag} resolved incompatible engine: {config!r}")
    expected_graph = "FULL_DECODE_ONLY" if entry["graph"] else "NONE"
    require(config["graph"] == expected_graph, f"{tag} resolved a different graph mode")
    if entry["graph"]:
        require(config["capture_sizes"] == list(CAPTURE_SIZES), f"{tag} changed capture sizes")
    expected_scheduler = VALIDATION_SCHEDULER if phase == "validation" else None
    require(config["scheduler_cls"] == expected_scheduler and config["async_scheduling"] is True,
            f"{tag} changed the scheduler contract")
    require(not result["warmup"]["errors"] and result["warmup"]["requests"] == 32,
            f"{tag} warm-up was incomplete")
    cases = workload_cases(phase, entry["seed"])
    for actual, case in zip(result["workloads"], cases, strict=True):
        require(actual["name"] == case["name"] and actual["seed"] == entry["seed"], f"{tag} changed case order")
        check_case(actual, case, entry["seed"])
    return result


def check_case(actual, case, seed):
    require(type(actual["elapsed_ns"]) is int and actual["elapsed_ns"] > 0,
            f"invalid case elapsed time: {actual['name']}")
    for request, expected in zip(actual["requests"], make_requests(case, seed), strict=True):
        require(all(request[k] == v for k, v in expected.items()), f"changed input in {request['request_id']}")
        require(not request["error"] and request["finish_reason"] == "length",
                f"unfinished request {request['request_id']}: {request['error']}")
        tokens = [token for chunk in request["chunks"] for token in chunk["token_ids"]]
        received = [chunk["received_ns"] for chunk in request["chunks"]]
        require(tokens == request["token_ids"] and len(tokens) == OUTPUT_TOKENS and all(type(t) is int for t in tokens),
                f"invalid token stream for {request['request_id']}")
        require(all(type(timestamp) is int for timestamp in (*received, request["submit_ns"], request["completed_ns"]))
                and received == sorted(received) and 0 <= request["submit_ns"] <= received[0]
                and received[-1] == request["completed_ns"] <= actual["elapsed_ns"],
                f"invalid timestamps for {request['request_id']}")
        require(request["chunks"][-1]["finished"] and not any(c["finished"] for c in request["chunks"][:-1]),
                f"unexpected finish marker for {request['request_id']}")
        if expected["offset_ms"] is not None:
            require(request["submit_ns"] >= expected["offset_ms"] * 1_000_000,
                    f"request {request['request_id']} was submitted before its prescribed arrival")
    scheduler = actual["scheduler"]
    numeric_keys = ("iteration", "prefill_tokens", "prefill_requests", "decode_tokens", "decode_requests",
                    "running_requests", "waiting_requests", "received_ns")
    require(scheduler and all(all(type(event[key]) is int and event[key] >= 0 for key in numeric_keys)
                              and event["received_ns"] <= actual["elapsed_ns"] for event in scheduler),
            f"scheduler evidence missing or invalid in {actual['name']}")


def flatten_logprobs(request):
    return [scores for chunk in request["chunks"] for scores in (chunk.get("logprobs") or [])]


def logit_margin(scores, fused_token, stock_token):
    available = {token: value for token, value, _ in scores or ()}
    if available.get(fused_token) is not None and available.get(stock_token) is not None:
        # The shared log-softmax normalizer cancels in the within-arm difference.
        return available[fused_token] - available[stock_token]
    return None


def first_mismatch(stock, fused):
    for control, candidate in zip(stock["workloads"], fused["workloads"], strict=True):
        for a, b in zip(control["requests"], candidate["requests"], strict=True):
            for idx, (stock_token, fused_token) in enumerate(zip(a["token_ids"], b["token_ids"], strict=True)):
                if stock_token != fused_token:
                    scores_a, scores_b = flatten_logprobs(a), flatten_logprobs(b)
                    top_a = scores_a[idx] if idx < len(scores_a) else None
                    top_b = scores_b[idx] if idx < len(scores_b) else None
                    return dict(case=control["name"], request=a["request_id"], token_index=idx,
                                stock_token=stock_token, fused_token=fused_token,
                                stock_top_logprobs=top_a, fused_top_logprobs=top_b,
                                stock_logit_margin=logit_margin(top_a, fused_token, stock_token),
                                fused_logit_margin=logit_margin(top_b, fused_token, stock_token))
    return None


def validate_trace(raw, entry, width):
    events_by_rank = []
    reference = None
    for rank in range(8):
        path = raw / f"{entry['tag']}.trace" / f"rank-{rank}.jsonl"
        with path.open() as stream:
            events = [json.loads(line) for line in stream]
        summary, actual = check_trace_rank(events, entry, width, rank)
        if reference is None:
            reference = actual
        else:
            require(reference == actual, f"{entry['tag']} ranks disagree on effective dispatch sequence")
        events_by_rank.append(summary)
    return events_by_rank


def check_trace_rank(events, entry, width, rank):
    tag = entry["tag"]
    fused, graph = entry["arm"] == "fused", entry["graph"]
    require(all(r['rank'] == rank for r in events), f"{tag} wrong rank in trace")
    metadata = [r for r in events if r['event'] == "model"]
    require(len(metadata) == 1 and metadata[0]["hidden"] == width and metadata[0]["fused"] is fused,
            f"{tag} missing or mismatched model trace on rank {rank}")
    graph_config = "FULL_DECODE_ONLY" if graph else "NONE"
    require(metadata[0]["graph_config"] == graph_config and all(
        isinstance(metadata[0][k], str) and "AWQ" in metadata[0][k]
        for k in ("o_proj_quant", "down_proj_quant")
    ), f"{tag} rank {rank} model did not load the prescribed graph and AWQ route")
    actual = [r for r in events if r["event"] == "dispatch" and not r["dummy"]]
    sizes = {r["effective"] for r in actual if r["decode"]}
    require(sizes >= VALIDATION_SIZES and any(not r["decode"] for r in actual),
            f"{tag} rank {rank} did not cover required dispatch sizes: {sorted(sizes)}")
    for r in actual:
        expected = select_kernel(width, r["effective"], r["padded"], r["decode"])
        require(r["planned_kernel"] == expected and r["kernel"] == (expected if fused else None)
                and r["strategy"] == (r["kernel"] or "stock") and r["fused"] is fused,
                f"{tag} rank {rank} dispatch mismatch: {r!r}")
        require(r["graph"] == "NONE" or (graph and r["graph"] == "FULL" and r["decode"]),
                f"{tag} rank {rank} replayed a graph for an ineligible step")
        if r["graph"] == "FULL" and width == 8192:
            require((r["effective"] == 64) == (r["padded"] == 64),
                    f"{tag} rank {rank} graph crosses the 8192 kernel switch")
    operators = [r for r in events if r["event"] == "op_verify"]
    replays = [r for r in events if r["event"] == "graph_replay" and not r["dummy"]]
    graph_steps = [r for r in actual if r["graph"] == "FULL"]
    if graph:
        require(all(r["present"] is True and r["fused"] is fused for r in replays)
                and [tuple(r[k] for k in DISPATCH_KEYS) for r in graph_steps]
                == [tuple(r[k] for k in DISPATCH_KEYS) for r in replays]
                and {r["effective"] for r in replays} >= VALIDATION_SIZES,
                f"{tag} rank {rank} did not replay every selected graph")
        if fused:
            captured = {(r["padded"], r["kernel"]) for r in events
                        if r["event"] == "fused_forward" and r["capture"] and r["dummy"]
                        and r["effective"] == r["padded"] and r["graph"] == "FULL"}
            require(captured >= {(r["padded"], r["kernel"]) for r in graph_steps if r["kernel"]},
                    f"{tag} rank {rank} lacks matching fused graph-capture evidence")
    else:
        require(not replays, f"{tag} rank {rank} unexpectedly replayed a graph in eager mode")
    if fused and not graph:
        have = {(r["rows"], r["location"]) for r in operators}
        require(have >= {(n, op) for n in VALIDATION_SIZES for op in ("attention", "mlp")},
                f"{tag} rank {rank} did not verify both communication locations for all eager variants")
        for event in operators:
            require(event["route"] == select_kernel(width, event["rows"], event["rows"], True)
                    and all(event[key]["finite"] is True and 0 <= event[key]["relative_max"] <= 2**-5
                        for key in ("hidden", "residual")), f"{tag} rank {rank} operator mismatch")
    else:
        require(not operators, f"{tag} rank {rank} unexpected verification operations")
    return dict(rank=rank, model=metadata[0], decode_sizes=sorted(sizes), graph_replays=len(replays),
                operator_checks=len(operators),
                operator_bitwise_mismatches={key: sum(not e[key]["bitwise"] for e in operators)
                                             for key in ("hidden", "residual")},
                max_relative_error=max((e[k]["relative_max"] for e in operators for k in ("hidden", "residual")),
                                       default=None)), [tuple(r[k] for k in DISPATCH_KEYS) for r in actual]


def validate_runs(raw, schedule):
    model = schedule["model"]
    result = dict(ok=False, model=model, identity=schedule["identity"], modes={})
    try:
        require(schedule["entries"] == planned_arms("validation"), "validation launch order differs from preregistration")
        for graph in (False, True):
            mode = "graph" if graph else "eager"
            arms = {e["arm"]: e for e in schedule["entries"] if e["graph"] is graph}
            control, candidate = (read_arm(raw, arms[arm], model, "validation") for arm in ARMS)
            mismatch = first_mismatch(control, candidate)
            details = result["modes"][mode] = dict(first_mismatch=mismatch)
            require(mismatch is None, f"{mode} first changed token at {mismatch!r}")
            require(control["engine"] == candidate["engine"], f"{mode} resolved settings differ")
            for stock_case, fused_case in zip(control["workloads"], candidate["workloads"], strict=True):
                fields = ("prefill_tokens", "prefill_requests", "decode_tokens", "decode_requests")
                stock_steps = [tuple(e[k] for k in fields) for e in stock_case["scheduler"]]
                fused_steps = [tuple(e[k] for k in fields) for e in fused_case["scheduler"]]
                require(stock_steps == fused_steps, f"{mode} scheduler diverged in {stock_case['name']}")
            details["trace"] = {arm: validate_trace(raw, arms[arm], MODELS[model][2]) for arm in ARMS}
            for stock_rank, fused_rank in zip(details["trace"]["stock"], details["trace"]["fused"], strict=True):
                require(all(stock_rank["model"][key] == fused_rank["model"][key]
                            for key in ("o_proj_quant", "down_proj_quant")),
                        f"{mode} quantization kernels differ between arms")
            for arm_result in (control, candidate):
                case = next(c for c in arm_result["workloads"] if c["name"] == "validation_mixed")
                require(any(e["decode_tokens"] and e["prefill_tokens"] for e in case["scheduler"]),
                        f"{mode} {arm_result['arm']} did not exercise a mixed scheduler iteration")
        result["ok"] = True
    except (KeyError, ValueError, OSError, TypeError) as error:
        result["error"] = str(error)
    return result


def request_metrics(request):
    data_chunks = [c for c in request["chunks"] if c["token_ids"]]
    observed = [b["received_ns"] - a["received_ns"] for a, b in zip(data_chunks, data_chunks[1:])
                if len(a["token_ids"]) == len(b["token_ids"]) == 1]
    start, final = data_chunks[0]["received_ns"], data_chunks[-1]["received_ns"]
    return dict(ttft_ms=(start - request["submit_ns"]) / 1e6,
                tpot_ms=(final - start) / (len(request["token_ids"]) - 1) / 1e6,
                itl_ms=[interval / 1e6 for interval in observed],
                possible_itl=len(request["token_ids"]) - 1)


def metrics(case):
    requests = case["requests"]
    observations = [request_metrics(request) for request in requests]
    elapsed_ns = max(r["completed_ns"] for r in requests) - min(r["submit_ns"] for r in requests)
    require(elapsed_ns > 0, f"invalid elapsed service interval: {case['name']}")
    intervals = sorted(t for result in observations for t in result["itl_ms"])
    opportunities = sum(r["possible_itl"] for r in observations)
    counts = Counter(event["decode_tokens"] for event in case["scheduler"]
                     if event["decode_tokens"] and not event["prefill_tokens"])
    return dict(ttft_ms=median(r["ttft_ms"] for r in observations),
                tpot_ms=median(r["tpot_ms"] for r in observations),
                itl_p99_ms=intervals[math.ceil(0.99 * len(intervals)) - 1] if intervals else None,
                throughput_tok_s=len(requests) * OUTPUT_TOKENS * 1e9 / elapsed_ns,
                itl_observed=len(intervals), itl_possible=opportunities,
                itl_coverage=len(intervals) / opportunities, pure_decode_step_counts=dict(counts),
                mixed_steps=sum(bool(event["decode_tokens"] and event["prefill_tokens"])
                                for event in case["scheduler"]))


def summarize(values):
    values = sorted(v for v in values if v is not None)
    count = len(values)
    if not count:
        return dict(n=0, median=None, ci99=None)
    bound = None
    for k in range(1, count // 2 + 1):
        coverage = 1 - 2 * sum(math.comb(count, r) for r in range(k)) / 2**count
        if coverage < 0.99:
            break
        bound = [values[k - 1], values[-k]]
    return dict(n=count, median=median(values), ci99=bound, min=values[0], max=values[-1])


def formal_runs(raw, schedule):
    require(read_json(raw / "status.json")["complete"], "formal run did not complete")
    require(schedule["entries"] == planned_arms("formal"), "formal launch order differs from preregistration")
    model = schedule["model"]
    grouped = {(e["seed"], e["arm"]): e for e in schedule["entries"]}
    require(set(grouped) == {(seed, arm) for seed in PAIR_SEEDS for arm in ARMS}, "unexpected formal seeds or arms")
    records = []
    for seed in PAIR_SEEDS:
        stock, fused = (read_arm(raw, grouped[seed, arm], model, "formal") for arm in ARMS)
        require(stock["graph"] and fused["graph"] and stock["engine"] == fused["engine"],
                f"{seed} arms differ in engine options")
        if mismatch := first_mismatch(stock, fused):
            raise ValueError(f"{seed} formal output diverged: {mismatch!r}")
        for a, b in zip(stock["workloads"], fused["workloads"], strict=True):
            a_metrics, b_metrics = metrics(a), metrics(b)
            changes = {}
            for key, sign in BENEFIT.items():
                old, new = a_metrics[key], b_metrics[key]
                changes[key] = (sign * 100 * (new - old) / old if old and new is not None else None)
            records.append(dict(seed=seed, case=a["name"], stock=a_metrics, fused=b_metrics, benefit_pct=changes))
    cases = {}
    for name in ("fixed_16", "fixed_32", "fixed_64", "staggered"):
        pairs = [r for r in records if r["case"] == name]
        cases[name] = dict(
            absolute={arm: {key: summarize(r[arm][key] for r in pairs) for key in BENEFIT} for arm in ARMS},
            paired_benefit_pct={key: summarize(r["benefit_pct"][key] for r in pairs) for key in BENEFIT},
            itl_coverage={arm: summarize(r[arm]["itl_coverage"] for r in pairs) for arm in ARMS},
        )
    qualifies = []
    for primary in ("fixed_32", "fixed_64"):
        improvement = cases[primary]["paired_benefit_pct"]["tpot_ms"]
        requested_size = int(primary.split("_")[1])
        seen = all(r[arm]["pure_decode_step_counts"].get(requested_size, 0) > 0
                   for r in records if r["case"] == primary for arm in ARMS)
        cases[primary]["all_arms_observed_target_decode_size"] = seen
        if seen and improvement["n"] == len(PAIR_SEEDS) and improvement["median"] >= 3 and improvement["ci99"][0] > 0:
            qualifies.append(primary)
    return dict(model=model, cases=cases, paired_runs=records, qualifying_main_workloads=qualifies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    schedule = read_json(args.raw / "schedule.json")
    if schedule["phase"] == "validation":
        result = validate_runs(args.raw, schedule)
    else:
        result = formal_runs(args.raw, schedule)
    out = ROOT / "figures" / EXP.name / args.raw.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
