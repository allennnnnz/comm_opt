"""Measure one M24 process-local set of paired eight-GPU cells."""

import argparse
from contextlib import contextmanager, nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile

from config import SYSTEM_NCCL, SYSTEM_NCCL_VERSION, TOKENS, WIDTHS, cell_order, prototype_config


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "bench_m21.py"
if not REFERENCE.is_file():
    REFERENCE = HERE.parent / "M21_concurrent_decode" / "bench.py"
m21 = load_source("m21_bench", REFERENCE)
m20 = m21.m20
KEY = "VLLM_CUSTOM_ALLREDUCE_ALGO"


@contextmanager
def vllm_algorithm(impl):
    prior = os.environ.pop(KEY, None)
    try:
        if impl in ("vllm_1stage", "vllm_2stage"):
            os.environ[KEY] = impl.rsplit("_", 1)[1]
        yield
    finally:
        os.environ.pop(KEY, None)
        if prior is not None:
            os.environ[KEY] = prior


class NcclPath:
    def __init__(self, bench, path, *, version=None, symmetric=False):
        from vllm.distributed.device_communicators import pynccl

        self.bench = bench
        self.path = path
        self.symmetric = symmetric
        # Forced symmetric kernels accept registered buffers. The communicator's
        # default unregistered FP32 probe occurs before any window exists.
        deferred = pynccl._warmup_deferred()
        try:
            pynccl._warmup_tls.deferred = symmetric or deferred
            self.comm = pynccl.PyNcclCommunicator(bench.cpu_group, bench.dev, library_path=path)
        finally:
            pynccl._warmup_tls.deferred = deferred
        if self.comm.disabled:
            raise RuntimeError(f"could not initialize NCCL from {path}")
        if version is not None and self.comm.nccl_version != version:
            raise RuntimeError(f"unexpected NCCL version for {path}: {self.comm.nccl_version}")
        self.windows = []
        if symmetric:
            alloc = m20.load_extension(bench.ext_root, "m24_nccl_buffers")
            extent = max(WIDTHS) * max(TOKENS)
            self.x = alloc.allocate(path, extent, bench.rank)
            self.out = alloc.allocate(path, extent, bench.rank)
            for tensor in (self.x, self.out):
                window = self.comm.register_comm_window(tensor)
                if not window:
                    raise RuntimeError(f"NCCL did not register {path} buffer")
                self.windows.append(window)

    def operation(self, x, res, *, copy=False):
        if self.symmetric:
            registered = self.x[:x.numel()].view_as(x)
            out = self.out[:x.numel()].view_as(x)
            if not copy:
                registered.copy_(x)
                self.bench.sync_all()
        else:
            registered = x
            out = self.bench.torch.empty_like(x)

        def call():
            if copy:
                registered.copy_(x)
            out_reduced = self.comm.all_reduce(registered, out_tensor=out)
            return self.bench.norm(out_reduced, res)

        return call

    def close(self):
        for window in reversed(self.windows):
            self.comm.deregister_comm_window(window)
        self.windows.clear()
        if self.symmetric:
            del self.x, self.out
        self.comm.destroy()


class Benchmark(m21.Benchmark):
    def __init__(self, seed, ext_root, group):
        from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
        import torch.distributed._symmetric_memory as symm_mem

        m21.MODULES = {("prototype", hidden): prototype_config(hidden, 32) for hidden in WIDTHS}
        m21.MODULES[("prototype_rotated", 8192)] = prototype_config(8192, 64)
        super().__init__(seed, ext_root)
        self.ext_root = ext_root
        self.group = group
        self.vllm = CudaCommunicator(self.cpu_group, device=self.dev, device_group=self.dist.group.WORLD,
                                     unique_name="tp:m24")
        self.kernel_probe = None
        self.nccl = None
        self.external = {}
        if any(name.startswith("nccl_") for name in group["impls"]):
            path = group.get("nccl_path", SYSTEM_NCCL)
            symmetric = group.get("nccl_symmetric", any(name.startswith("nccl_sym_") for name in group["impls"]))
            version = group.get("nccl_version", SYSTEM_NCCL_VERSION if path == SYSTEM_NCCL else None)
            self.nccl = NcclPath(self, path, version=version, symmetric=symmetric)
        if any(name.startswith("torch_symm_") for name in group["impls"]):
            extent = max(WIDTHS) * max(TOKENS)
            self.symm_in = symm_mem.empty(extent, dtype=self.torch.bfloat16, device=self.dev)
            self.symm_out = symm_mem.empty(extent, dtype=self.torch.bfloat16, device=self.dev)
            self.symm_handles = [symm_mem.rendezvous(tensor, group=self.dist.group.WORLD)
                                 for tensor in (self.symm_in, self.symm_out)]
            self.symm_group = self.dist.group.WORLD.group_name
        if "adapter" in group:
            module = load_source("m24_external", Path(group["adapter"]))
            for impl in group["impls"]:
                self.external[impl] = module.create(self, group["options"][impl])

    def eligible(self, impl, hidden, nt):
        return self.external[impl].eligible(hidden, nt) if impl in self.external else None

    def norm(self, out, residual):
        if out is None:
            raise RuntimeError("collective did not return an output")
        self.torch.ops._C.fused_add_rms_norm(out, residual, self.gamma, m20.EPS)
        return out

    def operation(self, impl, x, res):
        if impl == "prototype":
            variant = "prototype_rotated" if x.shape == (64, 8192) else "prototype"
            return super().operation(variant, x, res)
        if impl == "vllm_default":
            return lambda: self.norm(self.vllm.all_reduce(x), res)
        if impl in ("vllm_1stage", "vllm_2stage"):
            return lambda: self.norm(self.car.custom_all_reduce(x), res)
        if impl == "torch_nccl":
            out = self.torch.empty_like(x)

            def call():
                out.copy_(x)
                self.dist.all_reduce(out)
                return self.norm(out, res)

            return call
        if impl in ("torch_symm_one", "torch_symm_two"):
            registered = self.symm_in[:x.numel()].view_as(x)
            out = self.symm_out[:x.numel()].view_as(x)
            registered.copy_(x)
            self.sync_all()
            operation = (self.torch.ops.symm_mem.one_shot_all_reduce_out if impl == "torch_symm_one" else
                         self.torch.ops.symm_mem.two_shot_all_reduce_out)
            return lambda: self.norm(operation(registered, "sum", self.symm_group, out), res)
        if impl.startswith("nccl_"):
            return self.nccl.operation(x, res, copy=impl.endswith("_copy"))
        return self.external[impl].operation(x, res)

    def capture(self, impl):
        if impl == "vllm_default" and self.vllm.ca_comm is not None:
            return self.vllm.ca_comm.capture()
        if impl in ("vllm_1stage", "vllm_2stage"):
            return self.car.capture()
        if impl in self.external and hasattr(self.external[impl], "capture"):
            return self.external[impl].capture()
        return nullcontext()

    def check(self, impl, nt):
        x, res = self.inputs(nt, timing=False)
        total = x.float()
        self.dist.all_reduce(total)
        reference = res.float() + total
        normalized = reference * self.torch.rsqrt(reference.square().mean(-1, keepdim=True) + m20.EPS)
        normalized *= self.gamma.float()
        self.sync_all()
        out = self.operation(impl, x, res)()
        norm_error = float((out.float() - normalized).abs().max() / normalized.abs().max())
        owner = impl == "prototype" or (impl in self.external and self.external[impl].residual_sharded)
        rows_per_rank = math.ceil(nt / m20.WORLD)
        rows = slice(self.rank * rows_per_rank, min(nt, (self.rank + 1) * rows_per_rank)) if owner else slice(nt)
        res_error = 0.0
        if res[rows].numel():
            res_error = float((res[rows].float() - reference[rows]).abs().max() / reference[rows].abs().max())
        return max(norm_error, res_error) if math.isfinite(norm_error) and math.isfinite(res_error) else None

    def probe(self, graph):
        # The graph was already timed. Profile rank 0 while every rank replays it.
        torch = self.torch
        self.sync_all()
        kernels = None
        if self.rank == 0:
            replayed = False
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                         torch.profiler.ProfilerActivity.CUDA]) as profiler:
                    graph.replay()
                    replayed = True
                    torch.cuda.synchronize()
                with tempfile.TemporaryDirectory(prefix="m24-prof-") as temp:
                    trace = Path(temp) / "trace.json"
                    profiler.export_chrome_trace(str(trace))
                    entries = json.loads(trace.read_text())["traceEvents"]
                pairs = {(entry["name"], tuple(entry.get("args", {}).get("grid") or ()))
                         for entry in entries if entry.get("cat") == "kernel"}
                kernels = [{"kernel": name, "grid": list(grid)} for name, grid in sorted(pairs)]
            except Exception as error:
                if not replayed:
                    graph.replay()
                kernels = [{"error": f"{type(error).__name__}: {error}"}]
        else:
            graph.replay()
        self.sync_all()
        return kernels

    def measure(self, impl, nt):
        torch = self.torch
        call = self.operation(impl, *self.inputs(nt, timing=True))
        for _ in range(m20.EAGER_CALLS):
            call()
        self.sync_all()
        graph = torch.cuda.CUDAGraph()
        with self.capture(impl):
            with torch.cuda.graph(graph):
                for _ in range(m20.GRAPH_OPS):
                    call()
        for _ in range(m20.WARM_REPLAYS):
            graph.replay()
        self.sync_all()
        clock = self.clocks()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(m20.REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end) * 1000 / (m20.REPLAYS * m20.GRAPH_OPS)
        sm, mem, pstate, temp = clock
        valid = (math.isfinite(elapsed) and elapsed > 0 and sm == m20.EXPECTED_SM_MHZ and mem > 0 and
                 0 <= pstate <= 15 and temp > 0)
        gathered = self.all_ranks(valid)
        if not all(gathered):
            raise ValueError(f"invalid time or GPU state (time={elapsed}, state={clock})")
        kernels = self.probe(graph) if self.kernel_probe == impl else None
        graph.reset()
        return elapsed, clock, kernels

    def test_cell(self, cell, index, probe):
        impl, hidden, tokens = cell
        self.kernel_probe = impl if probe else None
        with vllm_algorithm(impl):
            row = self.run_cell(impl, hidden, "bfloat16", tokens, index)
        row["ctas"] = m20.BLOCKS if impl == "prototype" else None
        reported = row.pop("stamps")
        row["cuda_kernels_rank0"] = reported[0]
        return row

    def close(self):
        self.sync_all()
        if self.nccl is not None:
            self.nccl.close()
        for handler in self.external.values():
            if hasattr(handler, "close"):
                handler.close()
        self.vllm.destroy()
        self.car.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ext-root", type=Path, required=True)
    parser.add_argument("--entry", type=Path, required=True)
    args = parser.parse_args()
    entry = json.loads(args.entry.read_text())
    seed, group = entry["seed"], entry["group"]
    cells = cell_order(seed, entry["cells"])
    data = dict(entry=entry, order=cells, rows=[], skipped=[], complete=False, error="")
    rank = int(os.environ.get("RANK", 0))
    bench = None
    try:
        bench = Benchmark(seed, args.ext_root, group)
        if bench.nccl is not None:
            data["nccl_runtime"] = dict(path=bench.nccl.path, version=bench.nccl.comm.nccl_version,
                                        registered_windows=len(bench.nccl.windows))
        bench.warmup()
        data["discarded"] = bench.test_cell(("vllm_default", 5120, 32), -1, False)
        if data["discarded"]["error"]:
            raise RuntimeError(f"discarded warmup: {data['discarded']['error']}")
        for index, cell in enumerate(cells):
            if reason := bench.eligible(*cell):
                data["skipped"].append(dict(order=index, cell=cell, reason=reason))
                continue
            row = bench.test_cell(cell, index, entry["probe"])
            data["rows"].append(row)
            if row["error"] and (entry["phase"] == "validation" or cell[0] in ("prototype", "vllm_default")
                                 or row["correct"]):
                raise RuntimeError(f"{cell}: {row['error']}")
            if rank == 0:
                print(f"{cell}: {row['max_us'] if not row['error'] else row['error']}", flush=True)
        data["complete"] = True
    except BaseException as exc:
        data["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rank == 0:
            with args.out.open("x") as output:
                json.dump(data, output, indent=1, allow_nan=False)
        if bench is not None and data["complete"]:
            bench.close()
            bench.dist.destroy_process_group()


if __name__ == "__main__":
    main()
