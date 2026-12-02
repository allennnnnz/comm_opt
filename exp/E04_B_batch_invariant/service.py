"""Run one E04 service arm using M25's request and streaming harness."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M25 = EXP.parent / "M25_vllm_decode"
MODELS = {
    "32B": ("5ede1c97", 5120),
    "72B": ("495f3936", 8192),
}


def load_workload():
    # Spawned vLLM workers inherit PYTHONPATH, so make both overlays visible there too.
    roots = [str(EXP), str(M25)]
    existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(roots + existing))
    for path in roots:
        if path not in sys.path:
            sys.path.insert(0, path)
    import workload  # M25's module is deliberately reused without copying it.
    return workload


def configure_environment(mode, arm):
    if mode == "bi":
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    else:
        os.environ["VLLM_BATCH_INVARIANT"] = "0"
    if mode == "bi":
        ar = "wheel" if arm == "wheel" else "fixed"
        fused = arm == "fused"
    else:
        ar = "wheel"
        fused = arm == "fused"
    if mode == "bi":
        os.environ["COMMOPT_E04_AR"] = ar
        os.environ["COMMOPT_E04_FUSED"] = "1" if fused else "0"
    else:
        os.environ["COMMOPT_M25_FUSED"] = "1" if fused else "0"
    # stock1 and stock2 are independent launches of the same automatic AR policy;
    # the forced 1/2-stage comparison belongs to the G1 operator test.
    os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
    if mode == "bi" and "COMMOPT_E04_TRACE" not in os.environ and "COMMOPT_M25_TRACE" in os.environ:
        os.environ["COMMOPT_E04_TRACE"] = os.environ.pop("COMMOPT_M25_TRACE")
    if mode == "default" and "COMMOPT_M25_TRACE" not in os.environ and "COMMOPT_E04_TRACE" in os.environ:
        os.environ["COMMOPT_M25_TRACE"] = os.environ.pop("COMMOPT_E04_TRACE")
    return ar, fused


def cases_for(workload, phase, seed, selected):
    cases = workload.workload_cases("formal" if phase == "formal" else "smoke", seed)
    if selected:
        cases = [case for case in cases if case["name"] == selected]
        if not cases:
            raise ValueError(f"unknown {phase} smoke case {selected!r}; available: "
                             + ", ".join(c["name"] for c in workload.workload_cases("smoke", seed)))
    return cases


async def execute(args, state, workload):
    from vllm.v1.engine.async_llm import AsyncLLM

    ar, fused = configure_environment(args.mode, args.arm)
    engine_args = workload.engine_args(args.model_path, args.seed, not args.eager,
                                       align_cohorts=args.align_cohorts)
    engine_args.worker_cls = ("commopt_e04.worker.E04Worker" if args.mode == "bi"
                              else "commopt_m25.worker.M25Worker")
    engine_args.scheduler_cls = (workload.VALIDATION_SCHEDULER if args.align_cohorts else None)
    sink = {"origin": None, "events": []}
    before = time.monotonic_ns()
    llm = AsyncLLM.from_engine_args(engine_args, stat_loggers=[workload.scheduler_logger(sink)])
    state["startup_ns"] = time.monotonic_ns() - before
    try:
        config = llm.vllm_config
        model = config.model_config
        scheduler = config.scheduler_config
        width = int(model.hf_text_config.hidden_size)
        expected_width = MODELS[args.model][1]
        resolved_graph = config.compilation_config.cudagraph_mode.name
        expected_graph = "NONE" if args.eager else "FULL_DECODE_ONLY"
        state["engine"] = {
            "dtype": str(model.dtype), "hidden": width, "quantization": model.quantization,
            "tensor_parallel_size": config.parallel_config.tensor_parallel_size,
            "pipeline_parallel_size": config.parallel_config.pipeline_parallel_size,
            "graph": resolved_graph,
            "capture_sizes": config.compilation_config.cudagraph_capture_sizes,
            "max_num_seqs": scheduler.max_num_seqs,
            "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "max_model_len": model.max_model_len,
            "scheduler_cls": str(scheduler.scheduler_cls) if scheduler.scheduler_cls else None,
            "async_scheduling": scheduler.async_scheduling,
            "batch_invariant": args.mode == "bi",
            "breakable_cudagraph_env": os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH"),
        }
        if (str(model.dtype) != "torch.float16" or width != expected_width
                or model.quantization is not None
                or config.parallel_config.tensor_parallel_size != 8
                or config.parallel_config.pipeline_parallel_size != 1
                or resolved_graph != expected_graph or scheduler.max_num_seqs != 64
                or scheduler.max_num_batched_tokens != 8192 or model.max_model_len != 512):
            raise RuntimeError(f"unexpected engine configuration (expected unquantized checkpoint): {state['engine']!r}")
        if args.mode == "bi" and not os.environ.get("VLLM_BATCH_INVARIANT") == "1":
            raise RuntimeError("BI arm failed to enable VLLM_BATCH_INVARIANT")
        warm = await workload.collect_case(
            llm, {"name": "warmup", "arrivals": [(32, 0)]}, args.seed + 1_000_000, sink)
        state["warmup"] = {"elapsed_ns": warm["elapsed_ns"], "requests": len(warm["requests"]),
                            "errors": [r["error"] for r in warm["requests"] if r["error"]]}
        if state["warmup"]["errors"]:
            raise RuntimeError("warmup stream failed")
        for case in cases_for(workload, args.phase, args.seed, args.smoke_case):
            result = await workload.collect_case(llm, case, args.seed, sink,
                                                 align_cohorts=args.align_cohorts)
            state["workloads"].append(result)
            errors = [r["error"] for r in result["requests"] if r["error"]]
            if errors:
                raise RuntimeError(f"{case['name']} failed: {errors[0]}")
            if not result["scheduler"]:
                raise RuntimeError(f"{case['name']} has no scheduler iteration evidence")
    finally:
        before = time.monotonic_ns()
        llm.shutdown(timeout=30)
        state["shutdown_ns"] = time.monotonic_ns() - before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("stock1", "stock2", "fused", "wheel"))
    parser.add_argument("--mode", required=True, choices=("bi", "default"))
    parser.add_argument("--phase", required=True, choices=("smoke", "formal"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--smoke-case")
    parser.add_argument("--align-cohorts", action="store_true")
    args = parser.parse_args()
    if args.mode == "default" and args.arm == "wheel":
        parser.error("default mode has stock1, stock2 and fused arms; wheel is a BI-only arm")
    workload = load_workload()
    ar, fused = configure_environment(args.mode, args.arm)
    state = {"model": args.model, "model_path": str(args.model_path.resolve()),
             "revision": MODELS[args.model][0], "arm": args.arm, "mode": args.mode,
             "phase": args.phase, "seed": args.seed, "eager": args.eager,
             "graph": not args.eager, "ar": ar, "fused": fused,
             "trace_dir": os.environ.get("COMMOPT_E04_TRACE") or os.environ.get("COMMOPT_M25_TRACE"),
             "align_cohorts": args.align_cohorts, "complete": False, "workloads": [], "error": ""}
    try:
        asyncio.run(execute(args, state, workload))
        state["complete"] = True
    except BaseException as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            json.dump(state, stream, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
