"""Freeze M26 cases from the finished M25 v4 formal streams without starting CUDA."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M25 = ROOT / "results/M25_vllm_decode"
V4 = M25 / "workflow_20261201_130710_276262_recovery_01_v4/manifest.json"
CASE_KEYS = (("32B", "fixed_16"), ("32B", "fixed_32"), ("32B", "staggered"),
             ("72B", "fixed_64"), ("72B", "fixed_32"))
REQUEST_FIELDS = ("request_id", "offset_ms", "prompt_ids", "request_seed")


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def first_difference(stock, fused):
    if list(stock) != list(fused):
        raise ValueError("request ID order differs between saved streams")
    differences = []
    for request, a in stock.items():
        b = fused[request]
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            if x != y:
                differences.append(dict(request=request, index=index, stock=x, candidate=y, prefix=a[:index]))
                break
    return differences[0] if differences else None


def token_ids(case):
    return {r["request_id"]: r["token_ids"] for r in case["requests"]}


def freeze():
    prior = load(V4)
    if prior["state"] != "output_mismatch":
        raise ValueError("expected the finished M25 v4 workflow")
    records, sources = [], {}
    for model, name in CASE_KEYS:
        stage = prior["stages"][f"formal_{model}"]
        raw = Path(stage["raw"])
        plan, status = (load(raw / n) for n in ("schedule.json", "status.json"))
        if not status["complete"] or plan["identity"] != prior["identities"][model]:
            raise ValueError("M25 stage identity or completion changed")
        sources[model] = str(raw)
        control = (model, name) == CASE_KEYS[-1]
        for seed in sorted({p["seed"] for p in plan["entries"]}):
            if control and seed != 2511:
                continue
            files = {arm: raw / f"pair_{seed}_{arm}.json" for arm in ("stock", "fused")}
            runs = [load(path) for path in files.values()]
            a, b = (next(c for c in arm["workloads"] if c["name"] == name) for arm in runs)
            reqs_a, reqs_b = ([[r[k] for k in REQUEST_FIELDS] for r in case["requests"]] for case in (a, b))
            if reqs_a != reqs_b or runs[0]["engine"] != runs[1]["engine"]:
                raise ValueError("formal source paired inputs or engine settings differ")
            histories = dict(stock=token_ids(a), fused=token_ids(b))
            first = first_difference(histories["stock"], histories["fused"])
            if control != (first is None):
                continue
            offsets = sorted({r[1] for r in reqs_a})
            fixed_steps = (0, 4, 12, 24) if name == "staggered" else (0,)
            plan_by_id = {r[0]: dict(zip(offsets, fixed_steps, strict=True))[r[1]] for r in reqs_a}
            records.append(dict(id=f"{model}_{name}_{seed}", model=model, seed=seed, name=name, control=control,
                                historical_first=first, history=histories, fixed_steps=plan_by_id,
                                inputs=[dict(zip(REQUEST_FIELDS, r, strict=True)) for r in reqs_a],
                                source={arm: dict(path=str(path), sha256=digest(path)) for arm, path in files.items()},
                                engine=runs[0]["engine"]))
            break
        else:
            raise ValueError(f"missing preregistered case {model} {name}")
    return dict(m25_manifest=str(V4), m25_manifest_sha256=digest(V4), m25_build=prior["build"],
                m25_sources=sources, identities=prior["identities"], cases=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=HERE / "cases.json", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = freeze()
    if args.check:
        if data != load(args.out):
            raise ValueError("pinned M26 case manifest changed")
    else:
        save(args.out, data)
    print(args.out, digest(args.out))
