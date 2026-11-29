"""Run one eight-GPU comparison of the preregistered send orders."""

import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random

REFERENCE = Path(__file__).resolve().with_name("bench_m21.py")
if not REFERENCE.is_file():
    REFERENCE = REFERENCE.parent.parent / "M21_concurrent_decode" / "bench.py"
spec = importlib.util.spec_from_file_location("m21_bench", REFERENCE)
m21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m21)
m20 = m21.m20

HIDDEN, DTYPE = 8192, "bfloat16"
TOKENS, SEEDS = (32, 64), tuple(range(24))
LAUNCH_SEED = 20261202
CONFIGS = {
    "A": ("m23_a", 512, 0),
    "B": ("m23_b", 1024, 0),
    "C": ("m23_c", 1024, 1),
    "D": ("m23_d", 512, 1),
}
IMPLS = (*CONFIGS, "U_vllm")
cell_fields = m21.cell_fields


def cell_order(seed):
    cells = list(itertools.product(IMPLS, (HIDDEN,), (DTYPE,), TOKENS))
    random.Random(seed).shuffle(cells)
    return cells


def launch_order():
    seeds = list(SEEDS)
    random.Random(LAUNCH_SEED).shuffle(seeds)
    return seeds


def check_routes():
    """Check the offset and wrap arithmetic used by the CUDA write loop."""
    world = m20.WORLD
    routes = {}
    for tokens in TOKENS:
        rows = tokens // world
        rank_routes = []
        for rank in range(world):
            fixed = [(rank + i) % world for i in range(1, world)]
            rotated_rows = []
            for row in range(rows):
                shifted = [i + row % (world - 1) for i in range(1, world)]
                offsets = [i if i < world else i - (world - 1) for i in shifted]
                rotated = [(rank + offset) % world for offset in offsets]
                expected = fixed[row % len(fixed):] + fixed[:row % len(fixed)]
                if (rotated != expected or len(rotated) != world - 1
                        or set(rotated) != set(range(world)) - {rank}):
                    raise ValueError(f"invalid peer order at {tokens=} {rank=} {row=}")
                rotated_rows.append(rotated)
            rank_routes.append(dict(rank=rank, fixed=fixed, rotated_rows=rotated_rows))
        writes_per_row_per_peer = m21.groups_per_row(HIDDEN) * 64 * 8
        routes[str(tokens)] = dict(rows_per_rank=rows, bytes_per_row_per_peer=writes_per_row_per_peer,
                                   bytes_sent_per_rank=rows * (world - 1) * writes_per_row_per_peer,
                                   ranks=rank_routes)
    return routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--ext-root", type=Path, required=True)
    args = parser.parse_args()
    cells = cell_order(args.seed)
    settings = dict(graph_ops=m20.GRAPH_OPS, replays=m20.REPLAYS, warm_replays=m20.WARM_REPLAYS,
                    warmup_ms=int(m20.WARMUP_SECONDS * 1000), discard_first=1)
    data = dict(seed=args.seed, settings=settings, order=[cell_fields(*cell) for cell in cells], rows=[],
                complete=False, error="")
    rank = int(os.environ.get("RANK", 0))
    bench = None
    try:
        m21.MODULES = {(impl, HIDDEN): name for impl, (name, _, _) in CONFIGS.items()}
        bench = m21.Benchmark(args.seed, args.ext_root)
        bench.warmup()
        data["discarded"] = bench.run_cell(*cells[0], order=-1)
        if data["discarded"]["error"]:
            raise RuntimeError(f"discarded cell: {data['discarded']['error']}")
        for order, cell in enumerate(cells):
            row = bench.run_cell(*cell, order=order)
            data["rows"].append(row)
            if row["error"]:
                raise RuntimeError(f"{cell}: {row['error']}")
            if rank == 0:
                print(f"{cell[0]} t{cell[-1]} {row['max_us']:.3f} us, error {row['max_rel_err']:.3g}", flush=True)
        data["complete"] = True
    except BaseException as exc:
        data["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rank == 0:
            with args.out.open("x") as output:
                json.dump(data, output, indent=1, allow_nan=False)
        if bench is not None:
            bench.dist.destroy_process_group()


if __name__ == "__main__":
    main()
