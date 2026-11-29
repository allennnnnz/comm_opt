"""One independent eight-rank launch of the M20 comparison, using M19 timing."""

import argparse
import importlib.util
import json
import math
import os
import random
import time
from pathlib import Path

WORLD, HIDDEN, BLOCKS = 8, 5120, 64
TOKENS = (1, 2, 4, 8, 16, 32)
IMPLS = ("U_vllm", "P_v0_c64", "P_two_c64", "P_one_c64", "S_two_c64", "S_one_c64")
MODULES = {"P_v0_c64": "m20_v0", "P_two_c64": "m20_two", "P_one_c64": "m20_one",
           "S_two_c64": "m20_two_stamped", "S_one_c64": "m20_one_stamped"}
GRAPH_OPS, REPLAYS, WARM_REPLAYS, EAGER_CALLS = 20, 20, 50, 5
WARMUP_SECONDS, EPS, ERROR_LIMIT = 2.0, 1e-6, 2 ** -5
EXPECTED_SM_MHZ = 1410
CAP, MAXB, NS = 2048, 128, 8
PHASES = ("barrier", "pull_sum_residual", "norm_reduce", "write_out", "push", "recv_wait", "end")


def cell_order(seed):
    cells = [(impl, nt) for impl in IMPLS for nt in TOKENS]
    random.Random(seed).shuffle(cells)
    return cells


def load_extension(root, name):
    spec = importlib.util.spec_from_file_location(name, root / name / f"{name}.so")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Benchmark:
    def __init__(self, seed, ext_root):
        import pynvml
        import torch
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem
        import vllm._custom_ops  # noqa: F401
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

        self.torch, self.dist, self.nvml = torch, dist, pynvml
        self.seed = seed
        self.rank = int(os.environ["RANK"])
        if int(os.environ["WORLD_SIZE"]) != WORLD or int(os.environ["LOCAL_RANK"]) != self.rank:
            raise RuntimeError("M20 requires eight ranks on one host")
        if torch.cuda.device_count() != WORLD:
            raise RuntimeError("M20 requires exactly eight visible CUDA devices")
        self.dev = torch.device("cuda", self.rank)
        torch.cuda.set_device(self.dev)
        dist.init_process_group("nccl", device_id=self.dev)
        self.cpu_group = dist.new_group(backend="gloo")
        self.ext = {impl: load_extension(ext_root, name) for impl, name in MODULES.items()}

        pynvml.nvmlInit()
        # Runner verifies that NVML indices match the PCI bus ordering used by CUDA.
        self.nvh = pynvml.nvmlDeviceGetHandleByIndex(self.rank)
        self.car = CustomAllreduce(self.cpu_group, self.dev, max_size=16 << 20)
        if self.car.disabled:
            raise RuntimeError("vLLM custom all-reduce is unavailable")
        self.gamma = (1 + 0.1 * torch.randn(HIDDEN, generator=torch.Generator().manual_seed(7))).to(
            torch.float16).to(self.dev)
        self.gpr = math.ceil(math.ceil(HIDDEN / 4 / 15) / 4)
        max_tokens = max(TOKENS)
        self.x_buf = symm_mem.empty(max_tokens * HIDDEN, dtype=torch.float16, device=self.dev)
        self.land = symm_mem.empty(2 * WORLD * max_tokens * self.gpr * 64, dtype=torch.int64, device=self.dev)
        self.flags = symm_mem.empty(MAXB * WORLD, dtype=torch.int32, device=self.dev)
        self.handles = [symm_mem.rendezvous(buf, group=dist.group.WORLD)
                        for buf in (self.x_buf, self.land, self.flags)]
        self.ptrs = [list(handle.buffer_ptrs) for handle in self.handles]
        self.ctr = torch.zeros(MAXB, dtype=torch.int64, device=self.dev)
        self.stamps = torch.zeros(CAP, MAXB, NS, dtype=torch.int64, device=self.dev)
        for impl in ("S_two_c64", "S_one_c64"):
            self.ext[impl].set_stamps(self.stamps)

    def sync_all(self):
        self.torch.cuda.synchronize()
        self.dist.barrier(group=self.cpu_group)

    def all_ranks(self, value):
        result = [None] * WORLD
        self.dist.all_gather_object(result, value, group=self.cpu_group)
        return result

    def clocks(self):
        nv = self.nvml
        return (
            nv.nvmlDeviceGetClockInfo(self.nvh, nv.NVML_CLOCK_SM),
            nv.nvmlDeviceGetClockInfo(self.nvh, nv.NVML_CLOCK_MEM),
            nv.nvmlDeviceGetPerformanceState(self.nvh),
            nv.nvmlDeviceGetTemperature(self.nvh, nv.NVML_TEMPERATURE_GPU),
        )

    def warmup(self):
        torch, dist = self.torch, self.dist
        mat = torch.randn(4096, 4096, dtype=torch.float16, device=self.dev)
        big = torch.randn(8 << 20, dtype=torch.float16, device=self.dev)
        go = torch.ones(1, dtype=torch.int32, device=self.dev)
        self.sync_all()
        start = time.monotonic()
        while True:
            for _ in range(10):
                mat = (mat @ mat).clamp_(-1, 1)
            dist.all_reduce(big)
            go.fill_(time.monotonic() - start < WARMUP_SECONDS)
            dist.all_reduce(go, op=dist.ReduceOp.MIN)
            if int(go.item()) == 0:
                break
        self.sync_all()

    def inputs(self, nt, timing):
        torch = self.torch
        seed_base = self.seed * 1_000_000 + nt * 1024 + 128 * timing
        gx = torch.Generator(device=self.dev).manual_seed(seed_base + self.rank + 1)
        gr = torch.Generator(device=self.dev).manual_seed(seed_base + 99)
        dtype = torch.float16 if timing else torch.float32
        x = torch.randn(nt, HIDDEN, dtype=dtype, device=self.dev, generator=gx).to(torch.float16)
        res = torch.randn(nt, HIDDEN, dtype=dtype, device=self.dev, generator=gr).to(torch.float16)
        if timing:
            x.mul_(0.01)
        return x, res

    def operation(self, impl, x, res):
        nt = x.shape[0]
        if impl == "U_vllm":
            def call():
                out = self.car.custom_all_reduce(x)
                self.torch.ops._C.fused_add_rms_norm(out, res, self.gamma, EPS)
                return out
            return call

        self.sync_all()
        self.x_buf[:nt * HIDDEN].copy_(x.view(-1))
        self.land.zero_()
        self.flags.zero_()
        self.ctr.zero_()
        if impl.startswith("S_"):
            self.stamps.zero_()
        self.sync_all()
        out = self.torch.empty_like(x)
        fn = self.ext[impl].fused_ar_norm
        rows_per_rank = math.ceil(nt / WORLD)

        def call():
            fn(*self.ptrs, self.ctr, res, self.gamma, out, self.rank, nt, HIDDEN,
               EPS, BLOCKS, rows_per_rank, self.gpr)
            return out
        return call

    def check(self, impl, nt):
        x, res = self.inputs(nt, timing=False)
        total = x.float()
        self.dist.all_reduce(total)
        ref_res = res.float() + total
        ref_norm = ref_res * self.torch.rsqrt(ref_res.square().mean(-1, keepdim=True) + EPS) * self.gamma.float()
        self.sync_all()
        out = self.operation(impl, x, res)()
        norm_error = float((out.float() - ref_norm).abs().max() / ref_norm.abs().max())
        rows_per_rank = math.ceil(nt / WORLD)
        rows = slice(0, nt) if impl == "U_vllm" else slice(
            min(nt, self.rank * rows_per_rank), min(nt, (self.rank + 1) * rows_per_rank))
        res_error = 0.0
        if rows.stop > rows.start:
            res_error = float((res[rows].float() - ref_res[rows]).abs().max() / ref_res[rows].abs().max())
        if not all(math.isfinite(err) for err in (norm_error, res_error)):
            return None
        return max(norm_error, res_error)

    def stamp_summary(self, nt, sm_mhz):
        torch = self.torch
        first = EAGER_CALLS + WARM_REPLAYS * GRAPH_OPS + 1
        epochs = torch.arange(first, first + REPLAYS * GRAPH_OPS) % CAP
        stamps = self.stamps[epochs, :BLOCKS, :].cpu()
        phase_ticks = stamps[:, :, 1:] - stamps[:, :, :-1]
        totals = stamps[:, :, -1] - stamps[:, :, 0]
        if (stamps == 0).any() or (phase_ticks < 0).any() or (totals <= 0).any():
            raise ValueError("missing or invalid CUDA phase timestamps")
        slow_ticks, slow_block = totals.max(dim=1)
        slow_phases = phase_ticks[torch.arange(len(epochs)), slow_block]
        block0_phases = phase_ticks[:, 0, :]
        return dict(
            kernel_us=float(slow_ticks.median()) / sm_mhz,
            phases_us={key: float(slow_phases[:, i].median()) / sm_mhz
                       for i, key in enumerate(PHASES)},
            block0_phases_us={key: float(block0_phases[:, i].median()) / sm_mhz
                              for i, key in enumerate(PHASES)},
            block0_total_us=float(totals[:, 0].median()) / sm_mhz,
            owner=self.rank * math.ceil(nt / WORLD) < nt,
        )

    def measure(self, impl, nt):
        from contextlib import nullcontext

        torch = self.torch
        call = self.operation(impl, *self.inputs(nt, timing=True))
        for _ in range(EAGER_CALLS):
            call()
        self.sync_all()
        graph = torch.cuda.CUDAGraph()
        with (self.car.capture() if impl == "U_vllm" else nullcontext()):
            with torch.cuda.graph(graph):
                for _ in range(GRAPH_OPS):
                    call()
        for _ in range(WARM_REPLAYS):
            graph.replay()
        self.sync_all()
        clock = self.clocks()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        us = start.elapsed_time(end) * 1000 / (REPLAYS * GRAPH_OPS)
        sm, mem, pstate, temp = clock
        if not math.isfinite(us) or us <= 0 or sm != EXPECTED_SM_MHZ or mem <= 0 or not 0 <= pstate <= 15 or temp <= 0:
            raise ValueError(f"invalid time or GPU state (time={us}, state={clock})")
        summary = self.stamp_summary(nt, sm) if impl.startswith("S_") else None
        return us, clock, summary

    def run_cell(self, impl, nt, order):
        relatives = self.all_ranks(self.check(impl, nt))
        correct = all(value is not None and value <= ERROR_LIMIT for value in relatives)
        worst = max(relatives) if all(value is not None for value in relatives) else None
        if correct:
            try:
                us, clock, summary = self.measure(impl, nt)
                local = (us, clock, summary, "")
            except Exception as exc:
                local = (None, (None,) * 4, None, f"rank {self.rank}: {type(exc).__name__}: {exc}")
        else:
            local = (None, (None,) * 4, None, "per-rank error exceeds the verification limit or is nonfinite")
        ranks = self.all_ranks(local)
        times = [rank[0] for rank in ranks]
        return dict(
            impl=impl, ctas=0 if impl == "U_vllm" else BLOCKS, order=order,
            dtype="float16", hidden=HIDDEN, tokens=nt, bytes=nt * HIDDEN * 2,
            per_rank_us=times, max_us=max(times) if all(value is not None for value in times) else None,
            sm_mhz=[rank[1][0] for rank in ranks], mem_mhz=[rank[1][1] for rank in ranks],
            pstate=[rank[1][2] for rank in ranks], temp_c=[rank[1][3] for rank in ranks],
            stamps=[rank[2] for rank in ranks], per_rank_rel_err=relatives,
            max_rel_err=worst, correct=correct, error=next((rank[3] for rank in ranks if rank[3]), ""),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ext-root", type=Path, required=True)
    args = parser.parse_args()
    bench = Benchmark(args.seed, args.ext_root)
    order = cell_order(args.seed)
    payload = dict(
        args=dict(seed=args.seed, hidden=HIDDEN, dtype="float16", tokens=list(TOKENS), graph_ops=GRAPH_OPS,
                  replays=REPLAYS, warm_replays=WARM_REPLAYS, warmup_ms=int(WARMUP_SECONDS * 1000), eps=EPS,
                  eager_calls=EAGER_CALLS, discard_first=1, expected_sm_mhz=EXPECTED_SM_MHZ, ext_root=str(args.ext_root)),
        torch=bench.torch.__version__, cuda=bench.torch.version.cuda, nccl=bench.torch.cuda.nccl.version(),
        order=[dict(impl=impl, tokens=nt) for impl, nt in order], rows=[], complete=False, error="",
    )
    try:
        bench.warmup()
        payload["discarded"] = bench.run_cell(*order[0], order=-1)
        if payload["discarded"]["error"]:
            raise RuntimeError(f"discarded cell: {payload['discarded']['error']}")
        for index, (impl, nt) in enumerate(order):
            row = bench.run_cell(impl, nt, index)
            payload["rows"].append(row)
            if row["error"]:
                raise RuntimeError(f"{impl} at {nt} tokens: {row['error']}")
            if bench.rank == 0:
                print(f"{impl:12s} t{nt:2d} max {row['max_us']:8.3f} us "
                      f"SM min {min(row['sm_mhz'])} MHz error {row['max_rel_err']:.3g}", flush=True)
        payload["complete"] = True
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if bench.rank == 0:
            with args.out.open("x") as output:
                json.dump(payload, output, indent=1, allow_nan=False)
        bench.dist.destroy_process_group()


if __name__ == "__main__":
    main()
