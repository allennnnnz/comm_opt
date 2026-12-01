"""E03: one AsyncLLM service launch, one fixed decode size, reusing the frozen M25 v4 engine setup."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

M25 = Path(__file__).resolve().parents[1] / "M25_vllm_decode"
sys.path.insert(0, str(M25))
import workload as wl  # noqa: E402


async def run(args, state):
    from vllm.v1.engine.async_llm import AsyncLLM

    wl.OUTPUT_TOKENS = args.output_tokens
    sink = {"origin": None, "events": []}
    before = time.monotonic_ns()
    llm = AsyncLLM.from_engine_args(wl.engine_args(args.model_path, args.seed, True),
                                    stat_loggers=[wl.scheduler_logger(sink)])
    state["engine_startup_ns"] = wl.relative_ns(before)
    try:
        cfg = llm.vllm_config
        state["engine"] = dict(graph=cfg.compilation_config.cudagraph_mode.name,
                               capture_sizes=cfg.compilation_config.cudagraph_capture_sizes,
                               async_scheduling=cfg.scheduler_config.async_scheduling)
        if state["engine"]["graph"] != "FULL_DECODE_ONLY":
            raise RuntimeError(f"unexpected graph mode {state['engine']}")
        warm = await wl.collect_case(llm, dict(name="warmup", arrivals=[(32, 0)]), args.seed + 1_000_000, sink)
        if any(r["error"] for r in warm["requests"]):
            raise RuntimeError("warm-up failed")
        case = dict(name=f"fixed_{args.size}", arrivals=[(args.size, 0)])
        state["wall_start_ns"] = time.time_ns()
        result = await wl.collect_case(llm, case, args.seed, sink)
        state["wall_end_ns"] = time.time_ns()
        state["workloads"].append(result)
        if errs := [r["error"] for r in result["requests"] if r["error"]]:
            raise RuntimeError(errs[0])
        print(f"{case['name']}: {len(result['scheduler'])} steps", flush=True)
        state["complete"] = True
    finally:
        llm.shutdown(timeout=30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="32B")
    p.add_argument("--model-path", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--size", required=True, type=int, choices=(16, 32, 64))
    p.add_argument("--output-tokens", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    state = dict(model=args.model, arm="fused" if os.environ["COMMOPT_M25_FUSED"] == "1" else "stock",
                 seed=args.seed, size=args.size, output_tokens=args.output_tokens, complete=False,
                 workloads=[], error="")
    try:
        asyncio.run(run(args, state))
    except BaseException as e:
        state["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        with args.out.open("x") as f:
            json.dump(state, f, allow_nan=False)


if __name__ == "__main__":
    main()
