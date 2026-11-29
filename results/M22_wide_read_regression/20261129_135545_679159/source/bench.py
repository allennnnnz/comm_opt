"""Compare one and two read rounds in one independent eight-rank launch."""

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
TOKENS = (32, 64)
SEEDS = tuple(range(12))
MODULES = {("P_two_c64", HIDDEN): "m22_two", ("P_one_c64", HIDDEN): "m22_one",
           ("S_two_c64", HIDDEN): "m22_two_stamped", ("S_one_c64", HIDDEN): "m22_one_stamped"}
IMPLS = tuple(impl for impl, _ in MODULES)


def cell_order(seed):
    cells = list(itertools.product(IMPLS, (HIDDEN,), (DTYPE,), TOKENS))
    random.Random(seed).shuffle(cells)
    return cells


cell_fields = m21.cell_fields


class Benchmark(m21.Benchmark):
    def __init__(self, seed, ext_root, light):
        # This worker has its own M21 module instance and uses only these four extensions.
        m21.MODULES = MODULES
        super().__init__(seed, ext_root)
        self.light = light
        self.stamps = self.torch.zeros(m20.CAP, m20.MAXB, m20.NS, dtype=self.torch.int64, device=self.dev)
        for (impl, _), name in MODULES.items():
            if impl.startswith("S_"):
                self.ext[name].set_stamps(self.stamps)

    def operation(self, impl, x, res):
        if impl.startswith("S_"):
            self.stamps.zero_()
        return super().operation(impl, x, res)

    def stamp_summary(self, nt, sm_mhz):
        torch = self.torch
        first = m20.EAGER_CALLS + m20.WARM_REPLAYS * m20.GRAPH_OPS + 1
        epochs = torch.arange(first, first + m20.REPLAYS * m20.GRAPH_OPS) % m20.CAP
        stamps = self.stamps[epochs, :m20.BLOCKS].cpu()
        phases = stamps[:, :, 1:] - stamps[:, :, :-1]
        totals = stamps[:, :, -1] - stamps[:, :, 0]
        if (stamps == 0).any() or (phases < 0).any() or (totals <= 0).any():
            raise ValueError("missing or invalid CUDA phase timestamps")
        owner_blocks = nt // m20.WORLD
        call = torch.arange(len(epochs))

        def summarize(block):
            samples = phases[call, block]
            result = {key: float(samples[:, index].median()) / sm_mhz for index, key in enumerate(m20.PHASES)}
            result["after_pull"] = float(samples[:, 2:].sum(dim=1).median()) / sm_mhz
            result["send_receive"] = float(samples[:, 4:6].sum(dim=1).median()) / sm_mhz
            result["total"] = float(samples.sum(dim=1).median()) / sm_mhz
            if self.light:
                result["norm_total"] = float(samples[:, 2:4].sum(dim=1).median()) / sm_mhz
            return result

        return dict(
            block0=summarize(0),
            owner_longest=summarize(totals[:, :owner_blocks].argmax(dim=1)),
            other_longest=summarize(totals[:, owner_blocks:].argmax(dim=1) + owner_blocks),
            longest=summarize(totals.argmax(dim=1)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--ext-root", type=Path, required=True)
    parser.add_argument("--light", action="store_true")
    args = parser.parse_args()
    cells = cell_order(args.seed)
    data = dict(seed=args.seed, order=[cell_fields(*cell) for cell in cells], rows=[], complete=False, error="")
    rank = int(os.environ.get("RANK", 0))
    bench = None
    try:
        bench = Benchmark(args.seed, args.ext_root, args.light)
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
