"""M27 part 2: one independent eight-rank launch. Per (GEMM kind x tokens): AR+norm alone, GEMM alone, both on two streams.

AR+norm = M25 v3 exact kernel (E02 'C_consist', width 5120, one-round policy, input copy NOT timed, as in E02).
GEMM = vLLM's own marlin_gemm op through apply_gptq_marlin_linear with the AWQ (uint4 + zero point, group 128)
layout and Qwen2.5-32B per-rank (TP8) shapes. Weights are random but in the repacked Marlin layout; a pool of 64
distinct copies (one per layer) is cycled so the weights do not stay resident in L2, as in real decode.
Timing: CUDA graph of OPS=64 chained ops per stream, 50 warm replays, 20 timed replays, M20-style 1410 MHz check.
"""
import argparse
import importlib.util
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E02 = HERE.parent / "E02_B_exact_cost" / "bench.py"
for cand in (HERE / "bench_e02.py", E02):
    if cand.is_file():
        E02 = cand
        break
spec = importlib.util.spec_from_file_location("e02_bench", E02)
e02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e02)
m20 = e02.m20

HIDDEN, INTER, NH, NKV, HD, TP, GROUP = 5120, 27648, 40, 8, 128, 8, 128
SHAPES = {  # (in_features K, out_features N) per rank
    "qkv": (HIDDEN, (NH // TP + 2 * max(1, NKV // TP)) * HD),
    "o": (NH // TP * HD, HIDDEN),
    "gate_up": (HIDDEN, 2 * INTER // TP),
    "down": (INTER // TP, HIDDEN),
}
KINDS = tuple(SHAPES)
TOKENS = (16, 32, 64)
MODES = ("ar", "gemm", "both")
OPS, POOL, WARM_REPLAYS, REPLAYS = 64, 64, 50, 20
MIN_SM_MHZ = 1380  # deviation from M20's strict 1410: heavy memory-bound GEMM cells are sampled at 1395 MHz
SEEDS = tuple(range(12))
LAUNCH_SEED = 20261204


def cell_order(seed):
    cells = [("ar", None, t) for t in TOKENS] + [(m, k, t) for m in ("gemm", "both") for k in KINDS for t in TOKENS]
    random.Random(seed).shuffle(cells)
    return cells


def launch_order():
    seeds = list(SEEDS)
    random.Random(LAUNCH_SEED).shuffle(seeds)
    return seeds


class Bench(e02.Benchmark):
    def __init__(self, seed, m21_ext, m23_ext, m25_build, ar_priority=False):
        self.ar_priority = ar_priority
        super().__init__(seed, m21_ext, m23_ext, m25_build)
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            MARLIN_MAX_BLOCKS_PER_SM, marlin_make_workspace_new)
        from vllm.scalar_type import scalar_types
        torch = self.torch
        self.wtype = scalar_types.uint4
        self.workspace = marlin_make_workspace_new(self.dev, MARLIN_MAX_BLOCKS_PER_SM)
        g = torch.Generator(device=self.dev).manual_seed(1234 + self.rank)
        self.pool, self.acts = {}, {}
        for kind, (k, n) in SHAPES.items():
            assert k % GROUP == 0 and n % 64 == 0 and k % 16 == 0
            ws = []
            for _ in range(POOL):
                q = torch.randint(-2**31, 2**31 - 1, (k // 16, n * 16 // 8), dtype=torch.int32, device=self.dev, generator=g)
                s = (torch.rand(k // GROUP, n, device=self.dev, generator=g) * 0.02 + 0.005).to(torch.float16)
                zp = torch.randint(-2**31, 2**31 - 1, (k // GROUP, n // 8), dtype=torch.int32, device=self.dev, generator=g)
                ws.append((q, s, zp))
            self.pool[kind] = ws
            for t in TOKENS:
                self.acts[kind, t] = torch.randn(t, k, device=self.dev, generator=g).to(torch.float16)
        self.hidden, self.dtype = HIDDEN, torch.float16
        self.gamma = self.gammas[HIDDEN, "float16"]

    def gemm_fn(self, kind, t):
        from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
        k, n = SHAPES[kind]
        x = self.acts[kind, t]
        pool = self.pool[kind]

        def fn(i):
            q, s, zp = pool[i % POOL]
            return apply_gptq_marlin_linear(input=x, weight=q, weight_scale=s, weight_zp=zp, workspace=self.workspace,
                                            wtype=self.wtype, output_size_per_partition=n, input_size_per_partition=k)
        return fn

    def ar_call(self, t):
        x, res = self.inputs(t, timing=True)
        return self.operation("C_consist", x, res)

    def measure(self, mode, kind, t, warm=WARM_REPLAYS, replays=REPLAYS):
        torch = self.torch
        ar = self.ar_call(t) if mode in ("ar", "both") else None
        gm = self.gemm_fn(kind, t) if mode in ("gemm", "both") else None
        for _ in range(5):
            if ar:
                ar()
            if gm:
                gm(0)
        self.sync_all()
        s1 = torch.cuda.Stream(priority=-1 if self.ar_priority else 0)  # -1 = high priority
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cur = torch.cuda.current_stream()
            if mode == "both":
                s1.wait_stream(cur)
                with torch.cuda.stream(s1):
                    for _ in range(OPS):
                        ar()
                for i in range(OPS):
                    gm(i)
                cur.wait_stream(s1)
            elif mode == "ar":
                for _ in range(OPS):
                    ar()
            else:
                for i in range(OPS):
                    gm(i)
        for _ in range(warm):
            graph.replay()
        self.sync_all()
        clock = self.clocks()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(replays):
            graph.replay()
        b.record()
        b.synchronize()
        us = a.elapsed_time(b) * 1000 / (replays * OPS)
        sm, mem, pstate, temp = clock
        if not (us > 0 and us == us) or not MIN_SM_MHZ <= sm <= m20.EXPECTED_SM_MHZ or mem <= 0 or not 0 <= pstate <= 15 or temp <= 0:
            raise ValueError(f"invalid time or GPU state (time={us}, state={clock})")
        return us, clock

    def run_cell(self, mode, kind, t, order, **kw):
        rel, correct = None, True
        if mode == "ar":
            rels = self.all_ranks(self.check("C_consist", t))
            correct = all(v is not None and v <= m20.ERROR_LIMIT for v in rels)
            rel = max(v for v in rels if v is not None) if all(v is not None for v in rels) else None
        try:
            if not correct:
                raise ValueError("AR verification failed")
            local = (*self.measure(mode, kind, t, **kw), "")
        except Exception as exc:
            local = (None, (None,) * 4, f"rank {self.rank}: {type(exc).__name__}: {exc}")
        ranks = self.all_ranks(local)
        times = [r[0] for r in ranks]
        return dict(mode=mode, kind=kind, tokens=t, order=order, per_rank_us=times,
                    max_us=max(times) if all(v is not None for v in times) else None,
                    sm_mhz=[r[1][0] for r in ranks], mem_mhz=[r[1][1] for r in ranks], pstate=[r[1][2] for r in ranks],
                    temp_c=[r[1][3] for r in ranks], ar_rel_err=rel, error=next((r[2] for r in ranks if r[2]), ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--m21-ext", type=Path, required=True)
    p.add_argument("--m23-ext", type=Path, required=True)
    p.add_argument("--m25-build", type=Path, required=True)
    p.add_argument("--ar-priority", action="store_true", help="AR stream gets high CUDA stream priority")
    p.add_argument("--nsys-cells", help="mode:kind:tokens,... only these cells, 3+3 replays (overlap capture)")
    a = p.parse_args()
    cells = cell_order(a.seed)
    kw = {}
    if a.nsys_cells:
        cells = [(m, None if k == "-" else k, int(t)) for m, k, t in (c.split(":") for c in a.nsys_cells.split(","))]
        kw = dict(warm=3, replays=3)
    data = dict(seed=a.seed, order=[dict(mode=m, kind=k, tokens=t) for m, k, t in cells], rows=[], complete=False, error="",
                settings=dict(ops=OPS, pool=POOL, warm_replays=WARM_REPLAYS, replays=REPLAYS, warmup_ms=2000, discard_first=1,
                              expected_sm_mhz=m20.EXPECTED_SM_MHZ, shapes=SHAPES, group=GROUP, nsys=bool(a.nsys_cells), ar_priority=a.ar_priority))
    rank = int(os.environ.get("RANK", 0))
    bench = None
    try:
        bench = Bench(a.seed, a.m21_ext, a.m23_ext, a.m25_build, a.ar_priority)
        bench.warmup()
        data["discarded"] = bench.run_cell(*cells[0], order=-1, **kw)
        if data["discarded"]["error"]:
            raise RuntimeError(f"discarded cell: {data['discarded']['error']}")
        for order, c in enumerate(cells):
            row = bench.run_cell(*c, order=order, **kw)
            data["rows"].append(row)
            if row["error"]:
                raise RuntimeError(f"{c}: {row['error']}")
            if rank == 0:
                print(f"{c[0]:5s} {str(c[1]):8s} t{c[2]:2d} max {row['max_us']:8.3f} us", flush=True)
        data["complete"] = True
    except BaseException as exc:
        data["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rank == 0:
            with a.out.open("x") as f:
                json.dump(data, f, indent=1, allow_nan=False)
        if bench is not None:
            bench.dist.destroy_process_group()


if __name__ == "__main__":
    main()
