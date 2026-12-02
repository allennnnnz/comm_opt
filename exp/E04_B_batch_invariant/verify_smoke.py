"""Check E04 smoke result files and eight-rank worker traces (CPU only)."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
M25 = EXP.parent / "M25_vllm_decode"
if str(M25) not in sys.path:
    sys.path.insert(0, str(M25))
from workload import OUTPUT_TOKENS, workload_cases  # noqa: E402

_spec = importlib.util.spec_from_file_location("e04_smoke_m25_analyze", M25 / "analyze.py")
_m25_analyze = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m25_analyze)


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _records(stage):
    stage = Path(stage).resolve()
    status_path = stage / "status.json"
    records = []
    if status_path.is_file():
        status = read_json(status_path)
        schedule_path = stage / "schedule.json"
        schedule = read_json(schedule_path) if schedule_path.is_file() else {}
        entries = {entry["tag"]: entry for entry in schedule.get("entries", [])}
        for tag, item in status.get("results", {}).items():
            result_path = Path(item["result"])
            if not result_path.is_absolute():
                result_path = stage / result_path
            expected_hash = item.get("sha256", item.get("result_sha256"))
            if not expected_hash or digest(result_path) != expected_hash:
                raise ValueError(f"{tag}: result checksum mismatch: {result_path}")
            trace_dir = item.get("trace_dir", item.get("trace"))
            if trace_dir and not Path(trace_dir).is_absolute():
                trace_dir = str(stage / trace_dir)
            entry = entries.get(tag)
            if entry is not None and (entry.get("state") != "complete" or not entry.get("committed")):
                raise ValueError(f"{tag}: result exists without a successful committed schedule state")
            records.append((tag, read_json(result_path), trace_dir, entry, stage))
    if not records:
        for path in stage.rglob("*.json"):
            if path.name in {"status.json", "schedule.json", "manifest.json"}:
                continue
            try:
                data = read_json(path)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and "workloads" in data and "arm" in data and "model" in data:
                trace_dir = data.get("trace_dir")
                if trace_dir and not Path(trace_dir).is_absolute():
                    trace_dir = str(stage / trace_dir)
                records.append((path.stem, data, trace_dir, None, stage))
    return records


def _trace_events(directory):
    if not directory:
        return {}
    root = Path(directory)
    if not root.is_dir():
        return {}
    traces = {}
    for path in root.glob("rank-*.jsonl"):
        try:
            rank = int(path.stem.split("-")[-1])
        except ValueError:
            continue
        traces[rank] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return traces


def _verify_trace(tag, result, trace_dir):
    events = _trace_events(trace_dir)
    if set(events) != set(range(8)):
        raise AssertionError(f"{tag}: need traces from ranks 0..7, found {sorted(events)} at {trace_dir}")
    expected_hidden = 5120 if result["model"] == "32B" else 8192
    expected_fused = result["arm"] == "fused"
    expected_graph = bool(result.get("graph"))
    replayed_by_rank = {}
    for rank, rows in events.items():
        model_rows = [row for row in rows if row.get("event") == "model"]
        if not model_rows:
            raise AssertionError(f"{tag} rank {rank}: missing model trace")
        model = model_rows[0]
        if int(model.get("hidden", 0)) != expected_hidden or bool(model.get("fused")) != expected_fused:
            raise AssertionError(f"{tag} rank {rank}: unexpected model route {model}")
        dispatches = [row for row in rows if row.get("event") == "dispatch"]
        if not dispatches:
            raise AssertionError(f"{tag} rank {rank}: missing dispatch evidence")
        if not any(row.get("decode") is False and row.get("kernel") is None
                   and row.get("strategy") == "stock" for row in dispatches):
            raise AssertionError(f"{tag} rank {rank}: no prefill dispatch used the stock fallback")
        for row in dispatches:
            if row.get("decode"):
                expected = _expected_e04_kernel(expected_hidden, row.get("effective"), row.get("padded"))
                if row.get("planned_kernel") != expected or row.get("kernel") != (expected if expected_fused else None):
                    raise AssertionError(f"{tag} rank {rank}: decode dispatch route mismatch: {row}")
        fused_calls = [row for row in rows if row.get("event") == "fused_forward"]
        if expected_fused and not fused_calls:
            raise AssertionError(f"{tag} rank {rank}: fused worker installed but no fused forward observed")
        if not expected_fused and fused_calls:
            raise AssertionError(f"{tag} rank {rank}: stock route unexpectedly called fused forward")
        if expected_graph:
            captures = [row for row in dispatches if row.get("dummy") and row.get("graph") == "FULL"
                        and row.get("decode")]
            replay = [row for row in rows if row.get("event") == "graph_replay" and row.get("present")
                      and not row.get("dummy")]
            if not replay:
                raise AssertionError(f"{tag} rank {rank}: no completed graph replay recorded")
            for row in replay:
                expected = _expected_e04_kernel(expected_hidden, row.get("effective"), row.get("padded"))
                if (row.get("decode") is not True or row.get("graph") != "FULL"
                        or row.get("kernel") != (expected if expected_fused else None)
                        or row.get("fused") is not expected_fused):
                    raise AssertionError(f"{tag} rank {rank}: replay route mismatch: {row}")
                if not any(c.get("effective") == c.get("padded") == row.get("padded")
                           and c.get("planned_kernel") == expected for c in captures):
                    raise AssertionError(f"{tag} rank {rank}: replay lacks a matching graph capture dispatch: {row}")
            if expected_fused and not any(row.get("capture") for row in fused_calls):
                raise AssertionError(f"{tag} rank {rank}: fused graph capture was not observed")
            if expected_fused:
                captured = {(int(row.get("padded", -1)), row.get("kernel"))
                            for row in fused_calls if row.get("capture") and row.get("decode")
                            and row.get("graph") == "FULL" and row.get("effective") == row.get("padded")}
                if any((int(row["padded"]), row.get("kernel")) not in captured
                       for row in replay):
                    raise AssertionError(f"{tag} rank {rank}: fused replay lacks matching capture")
            replayed_by_rank[rank] = {int(row["effective"]) for row in replay}
        else:
            replayed_by_rank[rank] = set()
    return replayed_by_rank


def _verify_case_data(tag, result, entry=None, *, probe=False):
    expected_cases = workload_cases("validation", result["seed"])
    selected = (entry or {}).get("smoke_case")
    if selected:
        expected_cases = [case for case in expected_cases if case["name"] == selected]
        if len(expected_cases) != 1:
            raise AssertionError(f"{tag}: unknown smoke case {selected}")
    actual_cases = result.get("workloads", [])
    if probe and entry is None:
        actual_names = [case.get("name") for case in actual_cases]
        expected_cases = [case for case in expected_cases if case["name"] in actual_names]
    if [case.get("name") for case in actual_cases] != [case["name"] for case in expected_cases]:
        raise AssertionError(f"{tag}: result cases do not match the declared smoke workload")
    for actual, expected in zip(actual_cases, expected_cases, strict=True):
        if actual.get("seed") != result["seed"]:
            raise AssertionError(f"{tag}: wrong seed in {actual.get('name')}")
        _m25_analyze.check_case(actual, expected, result["seed"])
        if any(len(request.get("token_ids", [])) != OUTPUT_TOKENS for request in actual["requests"]):
            raise AssertionError(f"{tag}: incomplete output token stream in {actual['name']}")
    if entry:
        expected_fields = {"model": entry["model"], "mode": entry["mode"], "arm": entry["arm"],
                           "phase": "smoke", "seed": entry["seed"], "graph": not entry["eager"],
                           "eager": entry["eager"]}
        if any(result.get(key) != value for key, value in expected_fields.items()):
            raise AssertionError(f"{tag}: result metadata differs from scheduled entry {entry['tag']}")


def _expected_e04_kernel(width, effective, padded):
    if effective is None or padded is None or not (1 <= int(effective) <= int(padded) <= 64):
        raise AssertionError(f"invalid decode extent: effective={effective}, padded={padded}")
    if width == 5120:
        return "h5120"
    return "h8192_rotated" if int(effective) == 64 else "h8192"


def _verify_streams(records):
    # Compare BI stock and fused streams under the same arrival policy.
    groups = {}
    for tag, result, *_ in records:
        if result.get("mode") != "bi" or result.get("arm") not in {"stock1", "stock2", "fused"}:
            continue
        key = (result.get("model"), result.get("seed"), bool(result.get("align_cohorts")))
        groups.setdefault(key, []).append((tag, result))
    for key, runs in groups.items():
        if len(runs) < 2:
            continue
        reference_tag, reference = next(((tag, r) for tag, r in runs
                                         if r.get("arm") == "stock1" and not r.get("graph")), runs[0])
        for tag, candidate in runs:
            if tag == reference_tag:
                continue
            ref_cases = {case["name"]: case for case in reference.get("workloads", [])}
            for case in candidate.get("workloads", []):
                if case["name"] not in ref_cases:
                    continue
                ref_requests = {req["request_id"]: req for req in ref_cases[case["name"]]["requests"]}
                for req in case["requests"]:
                    other = ref_requests.get(req["request_id"])
                    if other is None or req["token_ids"] == other["token_ids"]:
                        continue
                    upto = min(len(req["token_ids"]), len(other["token_ids"]))
                    index = next((i for i in range(upto) if req["token_ids"][i] != other["token_ids"][i]), upto)
                    raise AssertionError(
                        f"{key}: {tag} differs from {reference_tag}, case={case['name']} "
                        f"request={req['request_id']} token_index={index} "
                        f"candidate={req['token_ids'][index:index+1]} reference={other['token_ids'][index:index+1]}"
                    )


def verify_smoke_directories(directories, *, probe=False):
    """Callable verification API: accept result or trace directories from a stage."""
    records = []
    schedules = []
    for directory in directories:
        directory = Path(directory).resolve()
        records.extend(_records(directory))
        schedule_path = directory / "schedule.json"
        status_path = directory / "status.json"
        if schedule_path.is_file() and status_path.is_file():
            schedules.append((read_json(schedule_path), read_json(status_path)))
    if not records:
        raise ValueError("no E04 service result JSON files found")
    all_replays = {}
    for tag, result, trace_dir, entry, _ in records:
        if not result.get("complete"):
            raise AssertionError(f"{tag}: service result incomplete: {result.get('error', '')}")
        if result.get("phase") != "smoke":
            continue
        _verify_case_data(tag, result, entry, probe=probe)
        selected_trace = trace_dir or result.get("trace_dir")
        rank_replays = _verify_trace(tag, result, selected_trace)
        if result.get("model") == "72B" and result.get("graph"):
            per_arm = all_replays.setdefault(result.get("arm"), {rank: set() for rank in range(8)})
            for rank, sizes in rank_replays.items():
                per_arm[rank].update(sizes)
    if not probe:
        if not schedules:
            raise AssertionError("formal smoke certification requires schedule.json and status.json")
        for schedule, status in schedules:
            if (schedule.get("config", {}).get("phase", schedule.get("phase")) != "smoke"
                    or not all(entry.get("state") == "complete" for entry in schedule.get("entries", []))):
                raise AssertionError("formal smoke certification requires all scheduled engine runs to be complete")
            entries = [entry for entry in schedule.get("entries", []) if entry.get("kind") == "service"]
            expected = {(entry["model"], entry["arm"], bool(entry.get("eager"))) for entry in entries}
            if len(expected) != len(entries):
                raise AssertionError("smoke schedule contains duplicate model/arm/graph entries")
            models = {entry["model"] for entry in entries}
            for model in models:
                required = {(model, arm, eager) for arm in ("stock1", "fused") for eager in (True, False)}
                if not required.issubset(expected):
                    raise AssertionError(f"smoke schedule missing stock1/fused eager+graph pair for {model}")
            result_tags = set(status.get("results", {}))
            if result_tags != {entry["tag"] for entry in entries}:
                raise AssertionError("smoke status results do not uniquely cover the schedule")
            by_tag = {entry["tag"]: entry for entry in schedule.get("entries", [])}
            for entry in entries:
                mark = by_tag[entry["tag"]].get("committed")
                if by_tag[entry["tag"]].get("state") != "complete" or not mark:
                    raise AssertionError(f"scheduled smoke arm is not successfully committed: {entry['tag']}")
                status_mark = status["results"][entry["tag"]]
                if (status_mark.get("result") != mark.get("result")
                        or status_mark.get("sha256") != mark.get("sha256")):
                    raise AssertionError(f"smoke status/commit mismatch: {entry['tag']}")
    if not probe:
        if any(result.get("model") == "72B" and result.get("phase") == "smoke" for _, result, *_ in records):
            for arm in ("stock1", "fused"):
                ranks = all_replays.get(arm, {})
                missing = {rank: sorted({63, 64} - ranks.get(rank, set())) for rank in range(8)}
                missing = {rank: sizes for rank, sizes in missing.items() if sizes}
                if missing:
                    raise AssertionError(
                        f"72B {arm} lacks real graph replay sizes 63/64 by rank: {missing}; "
                        "run a separate aligned smoke probe if natural arrival did not produce them"
                    )
    _verify_streams(records)
    return {"ok": True, "runs": len(records), "probe": probe,
            "verified": [tag for tag, *_ in records]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_directories", type=Path, nargs="+")
    parser.add_argument("--probe", action="store_true",
                        help="allow an incomplete minimal smoke stage; do not certify pair completeness")
    args = parser.parse_args()
    print(json.dumps(verify_smoke_directories(args.stage_directories, probe=args.probe), indent=2))


if __name__ == "__main__":
    main()
