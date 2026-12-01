"""Check M26 request-slot identity, prefix alignment and exact split reproduction."""

import json
from pathlib import Path

from cases import load, token_ids


def require(condition, why):
    if not condition:
        raise ValueError(why)


def traces(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def signature(event):
    dispatch = event["dispatch"]
    return [event["rows"], event["graph_key"], event["graph_present"],
            [dispatch[k] for k in ("effective", "padded", "decode", "graph", "dummy")]]


def routes(step, model, arm):
    if not step["decode"]:
        return None
    if model == "32B":
        return "h5120_one" if arm == "fused" else None
    if arm != "fused":
        return None
    return "h8192_two_rotated" if step["effective"] == 64 else "h8192_one"


def read_evidence(directory, record):
    output = load(directory / "output.json")
    case, arm = record["case"], record["arm"]
    require(output["case"] == case["id"] and output["arm"] == arm and output["stage"] == record["stage"],
            "M26 stream metadata differs from plan")
    series = token_ids(output)
    expected = {r["request_id"]: r for r in case["inputs"]}
    require(list(series) == list(expected), "streamed request IDs differ")
    for r in output["requests"]:
        request = expected[r["request_id"]]
        require(r["prompt_ids"] == request["prompt_ids"] and r["request_seed"] == request["request_seed"]
                and not r["error"] and r["finish_reason"] == "length" and len(r["token_ids"]) == 32,
                f"incomplete or invalid stream: {r['request_id']}")
    if record["steps"] is not None:
        events = traces(directory / "admissions.jsonl")
        requested_steps = record["steps"]
        observed = [(e["step"], r) for e in events for r in e["requests"]]
        require(observed == sorted((s, r) for r, s in requested_steps.items()), "controlled admissions did not match")
    per_rank = [traces(directory / f"rank-{r}.jsonl") for r in range(8)]
    main = per_rank[0]
    for rank, log in enumerate(per_rank):
        require(len(log) == len(main) == output["worker_steps"][rank] > 0, "rank trace length differs")
        for reference, event in zip(main, log, strict=True):
            require(signature(reference) == signature(event) and reference["aliases"] == event["aliases"]
                    and reference["dispatch"] == event["dispatch"], f"rank {rank} disagrees on actual rows or dispatch")
    emissions = {}
    for index, event in enumerate(main):
        d = event["dispatch"]
        require(index == event["step"] and not d["dummy"] and routes(d, case["model"], arm) == d["kernel"],
                "actual route differs from M25 policy")
        require(d["graph"] != "FULL" or (event["graph_present"] is True and event["graph_key"]["num_tokens"] == d["padded"]),
                "actual graph capture or descriptor missing")
        if case["model"] == "72B" and d["graph"] == "FULL":
            require((d["effective"] == 64) == (d["padded"] == 64), "incorrect 63/64 graph partition")
        cursor = 0
        for row in event["rows"]:
            request = row["request"]
            pos = row["computed"]
            n = row["scheduled"]
            begin, end = row["row"]
            prompt = expected[request]["prompt_ids"]
            history = prompt + series[request]
            require(begin == cursor and end - begin == n and row["prompt"] == len(prompt)
                    and event["positions"][begin:end] == list(range(pos, pos + n))
                    and event["input_ids"][begin:end] == history[pos:pos + n],
                    f"actual input differs from request prefix at step {index}: {request}")
            cursor = end
            if row["emits"]:
                key = (request, pos + n - len(prompt))
                require(key not in emissions, f"duplicate emission {key!r}")
                emissions[key] = (index, begin)
        require(len(event["input_ids"]) == len(event["positions"]) == cursor == d["effective"],
                "actual input extent differs")
    require(set(emissions) == {(rid, i) for rid in expected for i in range(32)}, "missing exact request emissions")
    return output, main, emissions


def first_row_difference(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if signature(x) != signature(y):
            return dict(step=index, stock_ids=[r["request"] for r in x["rows"]],
                        candidate_ids=[r["request"] for r in y["rows"]],
                        stock_shapes=x["dispatch"], candidate_shapes=y["dispatch"])
    return dict(step=min(len(a), len(b)), unequal_total_steps=True) if len(a) != len(b) else None


def scores(output, rid, index):
    spins = next(r for r in output["requests"] if r["request_id"] == rid)
    flattened = [p for c in spins["chunks"] for p in (c.get("logprobs") or [])]
    return flattened[index] if index < len(flattened) else None


def compare(stock, candidate):
    a, sa, ea = stock
    b, sb, eb = candidate
    ids_a, ids_b = token_ids(a), token_ids(b)
    changed = []
    for rid, row in ids_a.items():
        for index, (x, y) in enumerate(zip(row, ids_b[rid], strict=True)):
            if x != y:
                key = rid, index
                changed.append((min(ea[key], eb[key]), rid, index, x, y))
                break
    divergence = None
    if changed:
        _, rid, index, x, y = min(changed)
        divergence = dict(request=rid, index=index, stock=x, candidate=y, prefix=ids_a[rid][:index],
                          stock_emit=ea[rid, index], candidate_emit=eb[rid, index],
                          stock_scores=scores(a, rid, index), candidate_scores=scores(b, rid, index))
        stop = max(ea[rid, index][0], eb[rid, index][0]) + 1
    else:
        stop = max(len(sa), len(sb))
    schedule = first_row_difference(sa[:stop], sb[:stop])
    inputs_match = all(x["input_ids"] == y["input_ids"] and x["positions"] == y["positions"]
                       for x, y in zip(sa[:stop], sb[:stop])) if schedule is None else False
    return dict(first_divergence=divergence, output_equal=divergence is None, aligned=schedule is None and inputs_match,
                first_schedule_difference=schedule, same_input_values_through_first=inputs_match,
                differing_requests=len(changed))


def failure_identity(comparison):
    mismatch = comparison["first_divergence"]
    if mismatch is None:
        return None
    return tuple(mismatch[key] for key in ("request", "index", "stock", "candidate", "prefix"))


def load_attempt(attempt):
    path = Path(attempt["directory"])
    return read_evidence(path, load(path / "input.json"))
