"""One eight-rank E04 G2 operator benchmark launch (S19 sections 0, 1.3, 3)."""

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M20_BENCH = ROOT / "exp/M20_single_pass_read/bench.py"
_m20_spec = importlib.util.spec_from_file_location("e04_m20_bench", M20_BENCH)
m20 = importlib.util.module_from_spec(_m20_spec)
_m20_spec.loader.exec_module(m20)

WORLD, WIDTHS, TOKENS = m20.WORLD, (5120, 8192), (1, 2, 4, 8, 16, 32, 64)
IMPLS = ("fused", "fixed", "wheel", "fixed_ar", "wheel_ar")
EPS, MAX_SIZE = 1e-6, 8 << 20
GRAPH_OPS, REPLAYS, WARM_REPLAYS = m20.GRAPH_OPS, m20.REPLAYS, m20.WARM_REPLAYS
EAGER_CALLS, WARMUP_SECONDS = m20.EAGER_CALLS, m20.WARMUP_SECONDS
BLOCKS, SLOT_ROWS = m20.BLOCKS, 8
EXPECTED_SM_MHZ = m20.EXPECTED_SM_MHZ


def policy(hidden, tokens):
    return "h5120_one" if hidden == 5120 else ("h8192_two_rotated" if tokens == 64 else "h8192_one")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cells():
    return list(itertools.product(IMPLS, WIDTHS, TOKENS))


def cell_order(seed):
    result = cells()
    random.Random(seed).shuffle(result)
    return result


def validate_plan(seed, order):
    expected = set(cells())
    if len(order) != 70 or set(order) != expected:
        raise ValueError("G2 schedule must contain each of the 70 implementation/width/token cells once")
    if order != cell_order(seed):
        raise ValueError("G2 cells are not in the preregistered seed-shuffled order")


def cpu_check():
    """Pure CPU checks for the frozen 5 x 2 x 7 matrix and E04 route policy."""
    for seed in (0, 1, 11):
        order = cell_order(seed)
        validate_plan(seed, order)
    if policy(5120, 64) != "h5120_one" or policy(8192, 63) != "h8192_one" \
            or policy(8192, 64) != "h8192_two_rotated":
        raise AssertionError("unexpected E04 automatic algorithm dispatch")
    print("CPU CHECK PASS: 70 unique cells, deterministic shuffled order, E04 dispatch")


def gather_ipc_handles(dist, group, rank, handle, offset, count=8):
    data = [None] * count
    dist.all_gather_object(data, (handle, offset), group=group)
    return data


class ARContext:
    """vLLM CustomAllreduce storage initialized against an explicit op namespace."""
    def __init__(self, ns, rank, dev, dist, group, torch):
        self.torch, self.dist, self.group, self.rank = torch, dist, group, rank
        self.ops = getattr(torch.ops, ns)
        self.meta = self._shared(self.ops.meta_size() + MAX_SIZE, dev)
        self.buf = self._shared(MAX_SIZE, dev)
        self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=dev)
        self.fa = self.ops.init_custom_ar(self.meta, self.rank_data, rank, True)
        self.ops.register_buffer(self.fa, self.buf)

    def _shared(self, size, dev):
        ptr, handle = self.ops.allocate_shared_buffer_and_handle(size)
        handles = [None] * WORLD
        self.dist.all_gather_object(handles, handle, group=self.group)
        return [ptr if i == self.rank else self.ops.open_mem_handle(h) for i, h in enumerate(handles)]

    def all_reduce(self, x, out):
        self.ops.all_reduce(self.fa, x, out, self.buf[self.rank], MAX_SIZE)

    def registered(self, x, out):
        self.ops.all_reduce(self.fa, x, out, 0, 0)

    def register_graph(self):
        h, off = self.ops.get_graph_buffer_ipc_meta(self.fa)
        peers = gather_ipc_handles(self.dist, self.group, self.rank, h, off)
        self.ops.register_graph_buffers(self.fa, [x[0] for x in peers], [x[1] for x in peers])


class FusedContext:
    """E04 fused kernel storage; graph inputs are registered by independent IPC slots."""
    def __init__(self, rank, dev, dist, group, torch, symm_mem, ext):
        self.rank, self.dev, self.dist, self.group, self.torch, self.ext = rank, dev, dist, group, torch, ext
        max_h, max_t = max(WIDTHS), max(TOKENS)
        self.land = symm_mem.empty(2 * WORLD * SLOT_ROWS * math.ceil(max_h / 240) * BLOCKS,
                                   dtype=torch.int64, device=dev)
        self.flags = symm_mem.empty(BLOCKS * WORLD, dtype=torch.int32, device=dev)
        self.x_buf = symm_mem.empty(max_t, max_h, dtype=torch.float16, device=dev)
        self.ptrs = [[h.buffer_ptrs[i] for i in range(WORLD)] for h in
                     (symm_mem.rendezvous(self.land, group=dist.group.WORLD),
                      symm_mem.rendezvous(self.flags, group=dist.group.WORLD))]
        x_ptrs = list(symm_mem.rendezvous(self.x_buf, group=dist.group.WORLD).buffer_ptrs)
        self.ctr = torch.zeros(2, dtype=torch.int64, device=dev)
        self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=dev)
        self.ext.fill_slots(self.rank_data, 0, [x_ptrs])
        self.pending = []

    def launch(self, x, residual, gamma, out, hidden, nt):
        if self.torch.cuda.is_current_stream_capturing():
            slot = 1 + len(self.pending)
            self.pending.append(x.data_ptr())
        else:
            # Eager setup only; never part of replay timing.
            self.x_buf.view(-1)[:nt * hidden].copy_(x.view(-1))
            slot = 0
        rows = math.ceil(nt / WORLD)
        route = 0 if hidden == 5120 else (2 if nt == 64 else 1)
        self.ext.fused_ar_norm(self.rank_data.data_ptr() + slot * 128, *self.ptrs, self.ctr, residual, gamma,
                               out, self.rank, nt, hidden, EPS, BLOCKS, rows,
                               math.ceil(hidden / 240), SLOT_ROWS, route)

    def register_graph(self):
        if not self.pending:
            raise RuntimeError("fused graph captured without an input pointer")
        handles, offsets = self.ext.get_graph_ipc_meta(self.pending)
        all_meta = [None] * WORLD
        self.dist.all_gather_object(all_meta, (handles, offsets), group=self.group)
        peer_slots = []
        for j in range(len(self.pending)):
            peers = []
            for r in range(WORLD):
                h, off = all_meta[r][0][j], all_meta[r][1][j]
                base = self.pending[j] - off if r == self.rank else self.ext.open_ipc_handle(h)
                peers.append(base + off)
            peer_slots.append(peers)
        self.ext.fill_slots(self.rank_data, 1, peer_slots)
        self.pending.clear()


class Benchmark:
    def __init__(self, seed, build):
        import pynvml
        import torch
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem
        import vllm._custom_ops  # noqa: F401

        self.torch, self.dist, self.nvml, self.seed = torch, dist, pynvml, seed
        self.rank = int(os.environ["RANK"])
        if int(os.environ["WORLD_SIZE"]) != WORLD or int(os.environ["LOCAL_RANK"]) != self.rank \
                or torch.cuda.device_count() != WORLD:
            raise RuntimeError("E04 G2 requires eight local CUDA ranks")
        self.dev = torch.device("cuda", self.rank)
        torch.cuda.set_device(self.dev)
        dist.init_process_group("nccl", device_id=self.dev)
        self.group = dist.new_group(backend="gloo")
        pynvml.nvmlInit()
        self.nvh = pynvml.nvmlDeviceGetHandleByIndex(self.rank)
        manifest = json.loads((build / "manifest.json").read_text())
        if manifest.get("implementation") != "e04_bi_fused_v1":
            raise RuntimeError("unexpected E04 build manifest")
        self.extensions = {}
        for name, info in manifest["libraries"].items():
            path = build / info["path"]
            if sha256(path) != info["sha256"]:
                raise RuntimeError(f"E04 extension checksum mismatch: {name}")
            self.extensions[name] = m20.load_extension(path.parent, path.stem)
        self.ar = {
            "fixed": ARContext("e04_ar_fixed", self.rank, self.dev, dist, self.group, torch),
            "wheel": ARContext("_C_custom_ar", self.rank, self.dev, dist, self.group, torch),
        }
        self.fused = FusedContext(self.rank, self.dev, dist, self.group, torch, symm_mem,
                                  self.extensions["e04_fused_bi"])
        self.gamma = {}
        for h in WIDTHS:
            g = 1 + 0.1 * torch.randn(h, generator=torch.Generator().manual_seed(7))
            self.gamma[h] = g.to(torch.float16).to(self.dev)

    def all_ranks(self, value):
        result = [None] * WORLD
        self.dist.all_gather_object(result, value, group=self.group)
        return result

    def clocks(self):
        nv = self.nvml
        return (nv.nvmlDeviceGetClockInfo(self.nvh, nv.NVML_CLOCK_SM),
                nv.nvmlDeviceGetClockInfo(self.nvh, nv.NVML_CLOCK_MEM),
                nv.nvmlDeviceGetPerformanceState(self.nvh),
                nv.nvmlDeviceGetTemperature(self.nvh, nv.NVML_TEMPERATURE_GPU))

    def sync(self):
        self.torch.cuda.synchronize()
        self.dist.barrier(group=self.group)

    def warmup(self):
        torch, dist = self.torch, self.dist
        mat = torch.randn(4096, 4096, dtype=torch.float16, device=self.dev)
        big = torch.randn(8 << 20, dtype=torch.float16, device=self.dev)
        go = torch.ones(1, dtype=torch.int32, device=self.dev)
        self.sync()
        start = time.monotonic()
        while True:
            for _ in range(10):
                mat = (mat @ mat).clamp_(-1, 1)
            dist.all_reduce(big)
            go.fill_(time.monotonic() - start < WARMUP_SECONDS)
            dist.all_reduce(go, op=dist.ReduceOp.MIN)
            if int(go.item()) == 0:
                break
        self.sync()

    def inputs(self, hidden, nt):
        torch = self.torch
        base = self.seed * 1_000_000 + hidden * 131 + nt * 1024
        gx = torch.Generator(device=self.dev).manual_seed(base + self.rank + 1)
        gr = torch.Generator(device=self.dev).manual_seed(base + 99)
        x = torch.randn(nt, hidden, dtype=torch.float16, device=self.dev, generator=gx).mul_(0.01)
        residual = torch.randn(nt, hidden, dtype=torch.float16, device=self.dev, generator=gr)
        return x, residual

    def cell(self, impl, hidden, nt, order):
        torch = self.torch
        x, res0 = self.inputs(hidden, nt)
        res = res0.clone()
        out = torch.empty_like(x)
        gamma = self.gamma[hidden]
        ar = self.ar.get(impl.removesuffix("_ar"))
        if impl == "fused":
            def call():
                self.fused.launch(x, res, gamma, out, hidden, nt)
        elif impl in ("fixed", "wheel"):
            def call():
                ar.registered(x, out)
                torch.ops._C.fused_add_rms_norm(out, res, gamma, EPS)
        else:
            def call():
                ar.registered(x, out)

        # Eager setup, including any input staging, precedes graph timing.
        for _ in range(EAGER_CALLS):
            if impl == "fused":
                self.fused.launch(x, res, gamma, out, hidden, nt)
            else:
                ar.all_reduce(x, out)
                if impl in ("fixed", "wheel"):
                    torch.ops._C.fused_add_rms_norm(out, res, gamma, EPS)
        self.sync()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(GRAPH_OPS):
                call()
        if impl == "fused":
            self.fused.register_graph()
        else:
            ar.register_graph()
        for _ in range(WARM_REPLAYS):
            graph.replay()
        self.sync()
        clock = self.clocks()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        us = start.elapsed_time(end) * 1000 / (REPLAYS * GRAPH_OPS)
        sm, mem, pstate, temp = clock
        error = ""
        if not math.isfinite(us) or us <= 0 or sm != EXPECTED_SM_MHZ or mem <= 0 \
                or not 0 <= pstate <= 15 or temp <= 0:
            error = f"invalid time or GPU state: us={us}, clock={clock}"
        local = dict(rank=self.rank, us=us if not error else None, sm_mhz=sm, mem_mhz=mem,
                     pstate=pstate, temp_c=temp, error=error)
        ranks = self.all_ranks(local)
        times = [r["us"] for r in ranks]
        return dict(impl=impl, hidden=hidden, tokens=nt, order=order, policy=policy(hidden, nt),
                    dtype="float16", graph_ops=GRAPH_OPS, replays=REPLAYS,
                    rank_ids=list(range(WORLD)),
                    per_rank_us=times, max_us=max(times) if all(x is not None for x in times) else None,
                    sm_mhz=[r["sm_mhz"] for r in ranks], mem_mhz=[r["mem_mhz"] for r in ranks],
                    pstate=[r["pstate"] for r in ranks], temp_c=[r["temp_c"] for r in ranks],
                    error=next((r["error"] for r in ranks if r["error"]), ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--build", type=Path, default=HERE / "build")
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
        return
    if args.seed is None or args.out is None:
        parser.error("--seed and --out are required unless --cpu-check is used")
    order = cell_order(args.seed)
    validate_plan(args.seed, order)
    rank = int(os.environ.get("RANK", 0))
    bench = None
    payload = dict(seed=args.seed, args=dict(hidden=list(WIDTHS), tokens=list(TOKENS), impls=list(IMPLS),
                      dtype="float16", graph_ops=GRAPH_OPS, replays=REPLAYS, warm_replays=WARM_REPLAYS,
                      warmup_ms=int(WARMUP_SECONDS * 1000), discard_first=1, expected_sm_mhz=EXPECTED_SM_MHZ,
                      ar_namespaces={"fixed": "e04_ar_fixed", "wheel": "_C_custom_ar"},
                      input_formula="seed*1000000 + hidden*131 + tokens*1024 (+ rank+1 for x, +99 for residual)",
                      build=str(args.build.resolve()), build_manifest_sha256=sha256(args.build / "manifest.json")),
                   order=[dict(impl=i, hidden=h, tokens=t) for i, h, t in order], rows=[], complete=False, error="")
    try:
        bench = Benchmark(args.seed, args.build)
        bench.warmup()
        discarded = bench.cell(*order[0], order=-1)
        payload["discarded"] = discarded
        if discarded["error"]:
            raise RuntimeError("discarded first cell failed: " + discarded["error"])
        for index, (impl, hidden, nt) in enumerate(order):
            row = bench.cell(impl, hidden, nt, index)
            payload["rows"].append(row)
            if row["error"]:
                raise RuntimeError(f"{impl} h{hidden} t{nt}: {row['error']}")
            if rank == 0:
                print(f"{impl:8s} h{hidden} t{nt:2d} max {row['max_us']:8.3f} us "
                      f"SM min {min(row['sm_mhz'])} MHz", flush=True)
        payload["complete"] = True
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rank == 0:
            with args.out.open("x") as f:
                json.dump(payload, f, indent=2, allow_nan=False)
                f.write("\n")
        if bench is not None:
            bench.dist.destroy_process_group()


if __name__ == "__main__":
    main()
