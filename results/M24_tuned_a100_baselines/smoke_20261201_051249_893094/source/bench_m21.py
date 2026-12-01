"""Run one independent eight-rank M21 performance comparison."""

import argparse
import importlib.util
import itertools
import json
import math
import os
import random
from pathlib import Path

# Snapshot runners place the exact M20 dependency next to this file.
REFERENCE = Path(__file__).resolve().with_name("bench_m20.py")
if not REFERENCE.is_file():
    REFERENCE = REFERENCE.parent.parent / "M20_single_pass_read" / "bench.py"
spec = importlib.util.spec_from_file_location("m20_bench", REFERENCE)
m20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m20)

WORLD, BLOCKS = m20.WORLD, m20.BLOCKS
EXPECTED_SM_MHZ = m20.EXPECTED_SM_MHZ
WIDTHS = (5120, 8192)
DTYPES = ("float16", "bfloat16")
TOKENS = (16, 32, 64)
SEEDS = tuple(range(12))
IMPLS = ("U_vllm", "P_v0_c64", "P_two_c64", "P_one_c64")
MODULES = {
    (impl, hidden): name
    for hidden in WIDTHS
    for impl, name in (
        ("P_v0_c64", "m21_v0"),
        ("P_two_c64", f"m21_two_{hidden}"),
        ("P_one_c64", f"m21_one_{hidden}"),
    )
}


def cell_order(seed):
    cells = list(itertools.product(IMPLS, WIDTHS, DTYPES, TOKENS))
    random.Random(seed).shuffle(cells)
    return cells


def cell_fields(impl, hidden, dtype, nt):
    return dict(impl=impl, hidden=hidden, dtype=dtype, tokens=nt)


def groups_per_row(hidden):
    return math.ceil(math.ceil(hidden / 4 / 15) / 4)


class Benchmark(m20.Benchmark):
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
            raise RuntimeError("M21 requires eight ranks on one host")
        if torch.cuda.device_count() != WORLD:
            raise RuntimeError("M21 requires exactly eight visible CUDA devices")
        self.dev = torch.device("cuda", self.rank)
        torch.cuda.set_device(self.dev)
        dist.init_process_group("nccl", device_id=self.dev)
        self.cpu_group = dist.new_group(backend="gloo")
        self.ext = {name: m20.load_extension(ext_root, name) for name in dict.fromkeys(MODULES.values())}

        pynvml.nvmlInit()
        # The runner verifies that NVML indices follow CUDA's PCI bus order.
        self.nvh = pynvml.nvmlDeviceGetHandleByIndex(self.rank)
        self.car = CustomAllreduce(self.cpu_group, self.dev, max_size=16 << 20)
        if self.car.disabled:
            raise RuntimeError("vLLM custom all-reduce is unavailable")
        self.gammas = {}
        for hidden in WIDTHS:
            gamma = 1 + 0.1 * torch.randn(hidden, generator=torch.Generator().manual_seed(7))
            for dtype in DTYPES:
                self.gammas[hidden, dtype] = gamma.to(getattr(torch, dtype)).to(self.dev)

        max_hidden, max_tokens = max(WIDTHS), max(TOKENS)
        # Both input formats use the same 16-bit peer storage and differ only in interpretation.
        self.x_buf = symm_mem.empty(max_tokens * max_hidden, dtype=torch.int16, device=self.dev)
        land_size = 2 * WORLD * max_tokens * groups_per_row(max_hidden) * 64
        self.land = symm_mem.empty(land_size, dtype=torch.int64, device=self.dev)
        self.flags = symm_mem.empty(m20.MAXB * WORLD, dtype=torch.int32, device=self.dev)
        self.handles = [symm_mem.rendezvous(buf, group=dist.group.WORLD)
                        for buf in (self.x_buf, self.land, self.flags)]
        self.ptrs = [list(handle.buffer_ptrs) for handle in self.handles]
        self.ctr = torch.zeros(m20.MAXB, dtype=torch.int64, device=self.dev)

    def inputs(self, nt, timing):
        torch = self.torch
        seed_base = self.seed * 1_000_000 + nt * 1024 + 128 * timing
        gx = torch.Generator(device=self.dev).manual_seed(seed_base + self.rank + 1)
        gr = torch.Generator(device=self.dev).manual_seed(seed_base + 99)
        dtype = self.dtype if timing else torch.float32
        x = torch.randn(nt, self.hidden, dtype=dtype, device=self.dev, generator=gx).to(self.dtype)
        res = torch.randn(nt, self.hidden, dtype=dtype, device=self.dev, generator=gr).to(self.dtype)
        if timing:
            x.mul_(0.01)
        return x, res

    def operation(self, impl, x, res):
        if impl == "U_vllm":
            return super().operation(impl, x, res)

        nt, hidden = x.shape
        self.sync_all()
        self.x_buf[:nt * hidden].copy_(x.view(-1).view(self.torch.int16))
        self.land.zero_()
        self.flags.zero_()
        self.ctr.zero_()
        self.sync_all()
        out = self.torch.empty_like(x)
        fn = self.ext[MODULES[impl, hidden]].fused_ar_norm
        rows_per_rank, gpr = math.ceil(nt / WORLD), groups_per_row(hidden)

        def call():
            fn(*self.ptrs, self.ctr, res, self.gamma, out, self.rank, nt, hidden,
               m20.EPS, BLOCKS, rows_per_rank, gpr)
            return out
        return call

    def run_cell(self, impl, hidden, dtype, nt, order):
        self.hidden = hidden
        self.dtype = getattr(self.torch, dtype)
        self.gamma = self.gammas[hidden, dtype]
        row = super().run_cell(impl, nt, order)
        row.update(hidden=hidden, dtype=dtype, bytes=nt * hidden * 2)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--ext-root", type=Path, required=True)
    args = parser.parse_args()
    cells = cell_order(args.seed)
    payload = dict(
        args=dict(seed=args.seed, hidden=list(WIDTHS), dtype=list(DTYPES), tokens=list(TOKENS),
                  graph_ops=m20.GRAPH_OPS, replays=m20.REPLAYS, warm_replays=m20.WARM_REPLAYS,
                  warmup_ms=int(m20.WARMUP_SECONDS * 1000), eps=m20.EPS, eager_calls=m20.EAGER_CALLS,
                  discard_first=1, expected_sm_mhz=EXPECTED_SM_MHZ, ext_root=str(args.ext_root)),
        order=[cell_fields(*cell) for cell in cells], rows=[], complete=False, error="",
    )
    rank = int(os.environ.get("RANK", 0))
    bench = None
    try:
        bench = Benchmark(args.seed, args.ext_root)
        payload.update(torch=bench.torch.__version__, cuda=bench.torch.version.cuda,
                       nccl=bench.torch.cuda.nccl.version())
        bench.warmup()
        payload["discarded"] = bench.run_cell(*cells[0], order=-1)
        if payload["discarded"]["error"]:
            raise RuntimeError(f"discarded cell: {payload['discarded']['error']}")
        for index, (impl, hidden, dtype, nt) in enumerate(cells):
            row = bench.run_cell(impl, hidden, dtype, nt, order=index)
            payload["rows"].append(row)
            if row["error"]:
                raise RuntimeError(f"{impl} at width {hidden}, {dtype}, {nt} tokens: {row['error']}")
            if rank == 0:
                print(f"{impl:12s} h{hidden} {dtype:8s} t{nt:2d} max {row['max_us']:8.3f} us "
                      f"SM min {min(row['sm_mhz'])} MHz error {row['max_rel_err']:.3g}", flush=True)
        payload["complete"] = True
    except BaseException as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rank == 0:
            with args.out.open("x") as output:
                json.dump(payload, output, indent=1, allow_nan=False)
        if bench is not None:
            bench.dist.destroy_process_group()


if __name__ == "__main__":
    main()
