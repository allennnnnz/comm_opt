"""Run one AsyncLLM arm with reproducible prompts and observable token times."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import random
import time

from commopt_m25.dispatch import CAPTURE_SIZES

MODELS = {
    "32B": ("Qwen2.5-32B-Instruct-AWQ", "5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c", 5120),
    "72B": ("Qwen2.5-72B-Instruct-AWQ", "698703eae6604af048a3d2f509995dc302088217", 8192),
}
PAIR_SEEDS = tuple(range(2511, 2519))
ARM_ORDER_SEED = 20261205
VALIDATION_SEED = 2510
PROMPT_TOKENS = 128
OUTPUT_TOKENS = 32
AWQ_BACKENDS = {"auto_awq", "awq", "awq_marlin"}
VALIDATION_SCHEDULER = "commopt_m25.validation.ValidationScheduler"


def planned_arms(phase):
    if phase == "validation":
        return [dict(tag=f"{mode}_{arm}", arm=arm, graph=mode == "graph", seed=VALIDATION_SEED)
                for mode in ("eager", "graph") for arm in ("stock", "fused")]
    rng = random.Random(ARM_ORDER_SEED)
    entries = []
    for seed in PAIR_SEEDS:
        arms = ["stock", "fused"]
        rng.shuffle(arms)
        entries.extend(dict(tag=f"pair_{seed}_{arm}", arm=arm, graph=True, seed=seed) for arm in arms)
    return entries


def workload_cases(phase, seed):
    if phase == "formal":
        cases = [dict(name=f"fixed_{size}", arrivals=[(size, 0)]) for size in (16, 32, 64)]
        cases.append(dict(name="staggered", arrivals=[(32, 0), (32, 100), (16, 200), (16, 400)]))
        random.Random(seed).shuffle(cases)
        return cases
    sizes = (1, 16, 32, 48, 63, 64, 32, 48, 63, 64)
    return [dict(name=f"validation_{index:02d}_{size}", arrivals=[(size, 0)])
            for index, size in enumerate(sizes)] + [dict(name="validation_mixed", arrivals=[(16, 0), (16, None)])]


def make_requests(case, seed):
    rng = random.Random(f"m25:{seed}:{case['name']}")
    requests = []
    for count, offset_ms in case["arrivals"]:
        for _ in range(count):
            requests.append(dict(
                request_id=f"{case['name']}-{len(requests):03d}", offset_ms=offset_ms,
                prompt_ids=[rng.randrange(1000, 20000) for _ in range(PROMPT_TOKENS)],
                request_seed=rng.randrange(2**31),
            ))
    return requests


def relative_ns(start):
    return time.monotonic_ns() - start


def packed_logprobs(logprobs):
    if logprobs is None:
        return None
    return [[[int(token), float(score.logprob) if math.isfinite(score.logprob) else None, score.rank]
             for token, score in sorted(row.items())]
            if row is not None else None for row in logprobs]


async def collect_request(engine, request, start, release, *, logprobs):
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    offset = request["offset_ms"]
    if offset is None and release is not None:
        await release.wait()
    elif offset:
        await asyncio.sleep(max(0.0, offset / 1000 - relative_ns(start) / 1_000_000_000))
    parameters = SamplingParams(temperature=0.0, seed=request["request_seed"], ignore_eos=True,
                                max_tokens=OUTPUT_TOKENS, logprobs=5 if logprobs else None,
                                output_kind=RequestOutputKind.DELTA)
    result = {**request, "submit_ns": relative_ns(start), "chunks": [], "token_ids": [],
              "error": "", "completed_ns": None, "finish_reason": None}
    try:
        async for output in engine.generate(TokensPrompt(prompt_token_ids=request["prompt_ids"]),
                                            parameters, request["request_id"]):
            timestamp = relative_ns(start)
            if output.request_id != request["request_id"] or len(output.outputs) != 1:
                raise RuntimeError("unexpected streaming request ID or number of completions")
            completion = output.outputs[0]
            tokens = list(completion.token_ids)
            chunk = dict(received_ns=timestamp, token_ids=tokens, finished=output.finished)
            if logprobs:
                chunk["logprobs"] = packed_logprobs(completion.logprobs)
            result["chunks"].append(chunk)
            result["token_ids"].extend(tokens)
            if release is not None and offset == 0 and len(result["token_ids"]) >= 2:
                release.set()
            if output.finished:
                result["completed_ns"] = timestamp
                result["finish_reason"] = completion.finish_reason
        if (result["completed_ns"] is None or result["finish_reason"] != "length"
                or len(result["token_ids"]) != OUTPUT_TOKENS):
            raise RuntimeError("stream did not finish with the prescribed output length")
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        if error.__cause__ is not None:
            cause = error.__cause__
            result["error"] += f" ({type(cause).__name__}: {cause})"
    return result


def scheduler_logger(sink):
    from vllm.v1.metrics.loggers import StatLoggerBase

    class IterationLogger(StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            self.engine_index = engine_index

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            if sink["origin"] is None or scheduler_stats is None or scheduler_stats.iteration_details is None:
                return
            detail = scheduler_stats.iteration_details
            if not detail.is_dummy:
                sink["events"].append(dict(
                    received_ns=relative_ns(sink["origin"]), iteration=detail.iteration_index,
                    prefill_tokens=detail.num_ctx_tokens, prefill_requests=detail.num_ctx_requests,
                    decode_tokens=detail.num_generation_tokens, decode_requests=detail.num_generation_requests,
                    running_requests=scheduler_stats.num_running_reqs, waiting_requests=scheduler_stats.num_waiting_reqs,
                ))

        def log_engine_initialized(self):
            pass

    return IterationLogger


async def collect_case(engine, case, seed, sink, *, logprobs=False, align_cohorts=False):
    if engine.get_num_unfinished_requests():
        raise RuntimeError("cannot start a case with unfinished requests")
    pending = make_requests(case, seed)
    needs_client_release = not align_cohorts and any(request["offset_ms"] is None for request in pending)
    release = asyncio.Event() if needs_client_release else None
    start = time.monotonic_ns()
    sink.update(origin=start, events=[])
    try:
        async with asyncio.timeout(900):
            measured = await asyncio.gather(*(collect_request(engine, request, start, release, logprobs=logprobs)
                                              for request in pending))
        return dict(name=case["name"], seed=seed, elapsed_ns=relative_ns(start),
                    requests=measured, scheduler=sink["events"])
    finally:
        sink.update(origin=None, events=[])


def engine_args(model_path, seed, graph, *, align_cohorts=False):
    from vllm.config import CompilationConfig
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.engine.arg_utils import AsyncEngineArgs

    compilation = CompilationConfig(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY if graph else CUDAGraphMode.NONE,
        cudagraph_capture_sizes=list(CAPTURE_SIZES) if graph else [],
    )
    return AsyncEngineArgs(
        model=str(model_path), tensor_parallel_size=8, dtype="float16", seed=seed,
        worker_cls="commopt_m25.worker.M25Worker", distributed_executor_backend="mp", trust_remote_code=False,
        max_model_len=512, max_num_seqs=64, max_num_batched_tokens=8192,
        gpu_memory_utilization=0.80, enable_prefix_caching=False, stream_interval=1,
        disable_log_stats=True, enable_logging_iteration_details=True, compilation_config=compilation,
        scheduler_cls=VALIDATION_SCHEDULER if align_cohorts else None,
    )


async def run(args, state):
    from vllm.v1.engine.async_llm import AsyncLLM

    sink = {"origin": None, "events": []}
    before = time.monotonic_ns()
    align_cohorts = args.phase == "validation"
    llm = AsyncLLM.from_engine_args(engine_args(args.model_path, args.seed, args.graph,
                                               align_cohorts=align_cohorts),
                                     stat_loggers=[scheduler_logger(sink)])
    state["engine_startup_ns"] = relative_ns(before)
    try:
        config = llm.vllm_config
        model = config.model_config
        scheduler = config.scheduler_config
        resolved_graph = config.compilation_config.cudagraph_mode.name
        state["engine"] = dict(dtype=str(model.dtype), hidden=model.hf_text_config.hidden_size,
                               quantization=model.quantization, graph=resolved_graph,
                               capture_sizes=config.compilation_config.cudagraph_capture_sizes,
                               max_num_seqs=scheduler.max_num_seqs,
                               max_num_batched_tokens=scheduler.max_num_batched_tokens,
                               max_model_len=model.max_model_len, scheduler_cls=scheduler.scheduler_cls,
                               async_scheduling=scheduler.async_scheduling)
        expected_graph = "FULL_DECODE_ONLY" if args.graph else "NONE"
        if (resolved_graph != expected_graph or str(model.dtype) != "torch.float16"
                or model.hf_text_config.hidden_size != MODELS[args.model][2]
                or model.quantization not in AWQ_BACKENDS):
            raise RuntimeError(f"unexpected engine configuration {state['engine']!r}")
        warm = await collect_case(llm, dict(name="warmup", arrivals=[(32, 0)]), args.seed + 1_000_000, sink)
        state["warmup"] = dict(elapsed_ns=warm["elapsed_ns"], requests=len(warm["requests"]),
                               errors=[r["error"] for r in warm["requests"] if r["error"]])
        if state["warmup"]["errors"]:
            raise RuntimeError("warm-up stream failed")
        for case in workload_cases(args.phase, args.seed):
            result = await collect_case(llm, case, args.seed, sink, logprobs=align_cohorts,
                                        align_cohorts=align_cohorts)
            state["workloads"].append(result)
            if errors := [r["error"] for r in result["requests"] if r["error"]]:
                raise RuntimeError(f"{case['name']} failed: {errors[0]}")
            if not result["scheduler"]:
                raise RuntimeError(f"{case['name']} did not report scheduler iteration details")
            print(f"{case['name']}: {len(result['requests'])} streams, {len(result['scheduler'])} scheduled steps",
                  flush=True)
        state["complete"] = True
    finally:
        before = time.monotonic_ns()
        llm.shutdown(timeout=30)
        state["engine_shutdown_ns"] = relative_ns(before)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("validation", "formal"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    state = dict(model=args.model, revision=MODELS[args.model][1], phase=args.phase,
                 arm="fused" if os.environ["COMMOPT_M25_FUSED"] == "1" else "stock",
                 seed=args.seed, graph=args.graph, complete=False, workloads=[], error="")
    try:
        asyncio.run(run(args, state))
    except BaseException as error:
        state["complete"] = False
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        with args.out.open("x") as output:
            json.dump(state, output, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
