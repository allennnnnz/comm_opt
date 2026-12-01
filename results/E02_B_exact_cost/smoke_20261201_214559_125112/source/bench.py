"""E02: one independent eight-rank launch comparing stock, prototype (M21/M23) and consistent (M25 v3) kernels."""

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "bench_m21.py"
if not REFERENCE.is_file():
    REFERENCE = HERE.parent / "M21_concurrent_decode" / "bench.py"
spec = importlib.util.spec_from_file_location("m21_bench", REFERENCE)
m21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m21)
m20 = m21.m20

WIDTHS = (5120, 8192)
TOKENS = (1, 2, 4, 8, 16, 32, 64)
DTYPE = "float16"
IMPLS = ("U_vllm", "P_proto", "C_consist")
SEEDS = tuple(range(12))
LAUNCH_SEED = 20261203
SLOT_ROWS = 8  # M25 landing-slot stride: ceil(MAX_TOKENS=64 / 8 ranks), independent of the token count
M25_KEY = {(5120, "any"): "h5120_one", (8192, "one"): "h8192_one", (8192, "two"): "h8192_two_rotated"}


def policy(hidden, tokens):
    """D058 version policy: width 8192 with 64 tokens uses the two-round staggered build, everything else one round."""
    return "two" if hidden == 8192 and tokens == 64 else "one"


def cell_order(seed):
    cells = list(itertools.product(IMPLS, WIDTHS, TOKENS))
    random.Random(seed).shuffle(cells)
    return cells


def launch_order():
    seeds = list(SEEDS)
    random.Random(LAUNCH_SEED).shuffle(seeds)
    return seeds


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_so(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


class Benchmark(m21.Benchmark):
    def __init__(self, seed, m21_ext, m23_ext, m25_build):
        m21.MODULES = {}  # extensions are loaded below from their own build roots
        super().__init__(seed, m21_ext)
        self.fn = {}
        for hidden in WIDTHS:
            self.fn["P_proto", hidden, "one"] = m20.load_extension(m21_ext, f"m21_one_{hidden}").fused_ar_norm
        self.fn["P_proto", 8192, "two"] = m20.load_extension(m23_ext, "m23_d").fused_ar_norm
        manifest = json.loads((m25_build / "manifest.json").read_text())
        for key, info in manifest["libraries"].items():
            path = m25_build / info["path"]
            if sha256(path) != info["sha256"]:
                raise RuntimeError(f"M25 kernel checksum mismatch: {key}")
            fn = load_so(path, info["name"]).fused_ar_norm
            width = 5120 if key == "h5120_one" else 8192
            self.fn["C_consist", width, "two" if key.endswith("rotated") else "one"] = fn

    def operation(self, impl, x, res):
        if impl == "U_vllm":
            return m20.Benchmark.operation(self, impl, x, res)
        nt, hidden = x.shape
        fn = self.fn[impl, hidden, policy(hidden, nt)]
        self.sync_all()
        self.x_buf[:nt * hidden].copy_(x.view(-1).view(self.torch.int16))
        self.land.zero_()
        self.flags.zero_()
        self.ctr.zero_()
        self.sync_all()
        out = self.torch.empty_like(x)
        rows_per, gpr = math.ceil(nt / m20.WORLD), m21.groups_per_row(hidden)
        if impl == "C_consist":
            def call():
                fn(*self.ptrs, self.ctr, res, self.gamma, out, self.rank, nt, hidden, m20.EPS,
                   m20.BLOCKS, rows_per, gpr, SLOT_ROWS)
                return out
        else:
            def call():
                fn(*self.ptrs, self.ctr, res, self.gamma, out, self.rank, nt, hidden, m20.EPS,
                   m20.BLOCKS, rows_per, gpr)
                return out
        return call

    def bitwise(self, nt):
        """Consistent kernel vs stock on identical inputs: normalized output and own-row residual, bit for bit."""
        torch = self.torch
        result = {}
        for timing in (False, True):
            x, res = self.inputs(nt, timing=timing)
            res_s, res_c = res.clone(), res.clone()
            self.sync_all()
            out_s = self.operation("U_vllm", x, res_s)()
            self.sync_all()
            out_c = self.operation("C_consist", x, res_c)()
            torch.cuda.synchronize()
            rows_per = math.ceil(nt / m20.WORLD)
            lo, hi = min(nt, self.rank * rows_per), min(nt, (self.rank + 1) * rows_per)
            same_out = bool(torch.equal(out_s.view(torch.int16), out_c.view(torch.int16)))
            same_res = bool(torch.equal(res_s[lo:hi].view(torch.int16), res_c[lo:hi].view(torch.int16)))
            result["scaled" if timing else "unit"] = dict(out=same_out, residual=same_res, rows=[lo, hi],
                                                          n_diff_out=int((out_s.view(torch.int16) != out_c.view(torch.int16)).sum()))
        return result

    def run_cell(self, impl, hidden, dtype, nt, order):
        self.hidden, self.dtype = hidden, getattr(self.torch, dtype)
        self.gamma = self.gammas[hidden, dtype]
        row = m20.Benchmark.run_cell(self, impl, nt, order)
        row.update(hidden=hidden, dtype=dtype, bytes=nt * hidden * 2, policy=policy(hidden, nt))
        if impl == "C_consist" and not row["error"]:
            row["bitwise"] = self.all_ranks(self.bitwise(nt))
        return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--m21-ext", type=Path, required=True)
    p.add_argument("--m23-ext", type=Path, required=True)
    p.add_argument("--m25-build", type=Path, required=True)
    a = p.parse_args()
    cells = cell_order(a.seed)
    data = dict(seed=a.seed, order=[dict(impl=i, hidden=h, tokens=t) for i, h, t in cells], rows=[],
                complete=False, error="",
                settings=dict(graph_ops=m20.GRAPH_OPS, replays=m20.REPLAYS, warm_replays=m20.WARM_REPLAYS,
                              warmup_ms=int(m20.WARMUP_SECONDS * 1000), discard_first=1, dtype=DTYPE,
                              expected_sm_mhz=m20.EXPECTED_SM_MHZ))
    rank = int(os.environ.get("RANK", 0))
    bench = None
    try:
        bench = Benchmark(a.seed, a.m21_ext, a.m23_ext, a.m25_build)
        bench.warmup()
        data["discarded"] = bench.run_cell(cells[0][0], cells[0][1], DTYPE, cells[0][2], order=-1)
        if data["discarded"]["error"]:
            raise RuntimeError(f"discarded cell: {data['discarded']['error']}")
        for order, (impl, hidden, nt) in enumerate(cells):
            row = bench.run_cell(impl, hidden, DTYPE, nt, order=order)
            data["rows"].append(row)
            if row["error"]:
                raise RuntimeError(f"{impl} h{hidden} t{nt}: {row['error']}")
            if rank == 0:
                print(f"{impl:10s} h{hidden} t{nt:2d} max {row['max_us']:8.3f} us err {row['max_rel_err']:.3g}",
                      flush=True)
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
