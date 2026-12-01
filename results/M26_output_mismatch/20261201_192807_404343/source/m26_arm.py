"""Execute one new M26 service against a frozen synthetic M25 case."""

import asyncio
import os
from pathlib import Path
import time

from cases import load, save
from workload import collect_case, collect_request, engine_args, scheduler_logger


async def generate(record):
    from vllm.v1.engine.async_llm import AsyncLLM

    case = record["case"]
    settings = engine_args(Path(record["model_path"]), case["seed"], graph=True)
    settings.worker_cls = "m26_hooks.M26Worker"
    if record["steps"] is not None:
        settings.scheduler_cls = "m26_hooks.ControlledScheduler"
    sink = dict(origin=None, events=[])
    engine = AsyncLLM.from_engine_args(settings, stat_loggers=[scheduler_logger(sink)])
    try:
        warm = await collect_case(engine, dict(name="warmup", arrivals=[(32, 0)]), case["seed"] + 1_000_000, sink)
        if any(request["error"] for request in warm["requests"]):
            raise RuntimeError("M26 warm-up failed")
        start = time.monotonic_ns()
        sink.update(origin=start, events=[])
        pending = case["inputs"] if record["steps"] is None else [dict(r, offset_ms=0) for r in case["inputs"]]
        async with asyncio.timeout(900):
            outputs = await asyncio.gather(*(collect_request(engine, r, start, None, logprobs=True) for r in pending))
        if any(output["error"] for output in outputs):
            raise RuntimeError(f"M26 streaming error: {next(r['error'] for r in outputs if r['error'])}")
        counts = await engine.collective_rpc("m26_dump", timeout=60)
        if len(counts) != 8 or len(set(counts)) != 1 or not counts[0]:
            raise RuntimeError(f"M26 workers did not save all synchronized traces: {counts!r}")
        return dict(case=case["id"], arm=record["arm"], stage=record["stage"], requests=outputs,
                    scheduler=sink["events"], worker_steps=counts)
    finally:
        engine.shutdown(timeout=30)


if __name__ == "__main__":
    data = load(Path(os.environ["COMMOPT_M26_INPUT"]))
    save(Path(data["output"]) / "output.json", asyncio.run(generate(data)))
