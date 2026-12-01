"""E04 phase-1 development test (G1 checks) for the batch-invariant fused AR + residual + RMSNorm. Not a formal measurement.

  torchrun --nproc-per-node 8 test_bitwise.py --build <E04 build dir> [--control] [--quick]

Reference = "BI original": vLLM 0.33.0 custom all-reduce (6b013f57 summation-order fix swapped in through commopt_e04.bi_ar;
with --control the unfixed 4ba787ec9 header instead) followed by the stock batch-invariant fused_add_rms_norm CUDA kernel.
Checks (fp16, 8 ranks, H in {5120, 8192}, T = 1..64):
  A  fused == BI original, bit for bit (normalized output for all rows, updated residual for this rank's own rows),
     with the all-reduce algorithm forced to 1stage, forced to 2stage and left automatic.
  B  same logical row placed at other positions / in other batch sizes gives identical bits (fused, and the BI original).
  C  BI original: forced 1-stage == forced 2-stage for the whole AR output and for the normalized output.
  D  fused under CUDA-graph capture (zero-copy RankData slot) == eager BI original, and the symmetric input buffer is never touched.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ["VLLM_BATCH_INVARIANT"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.distributed as dist

from commopt_e04 import bi_ar

WORLD, EPS = 8, 1e-6
HIDDENS = (5120, 8192)


def bits(t):
    return t.contiguous().view(torch.int16)


class Ctx:
    def __init__(self, args):
        self.rank = int(os.environ["RANK"])
        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)
        dist.init_process_group("nccl", device_id=self.device)
        self.cpu = dist.new_group(backend="gloo")
        self.variant = "stock" if args.control else "fixed"
        self.module = bi_ar.install(args.build, self.variant)  # before CustomAllReduce is built
        from vllm import _custom_ops as ops
        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllReduce
        self.ops = ops
        self.ca = CustomAllReduce(self.cpu, self.device)
        assert not self.ca.disabled and self.ca.batch_invariant, "vLLM custom AR must be active in BI mode"
        self.failures = []
        self.counts = {}

    def agree(self, ok):
        t = torch.tensor(int(ok), device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return bool(t.item())

    def record(self, check, ok, info):
        self.counts.setdefault(check, [0, 0])
        self.counts[check][0] += 1
        if not ok:
            self.counts[check][1] += 1
            if len(self.failures) < 12:
                self.failures.append({"check": check, **info})

    def first_diff(self, a, b):
        d = (bits(a) != bits(b)).nonzero()
        if not d.numel():
            return None
        r, c = (int(v) for v in d[0])
        return {"row": r, "col": c, "got": float(a[r, c]), "want": float(b[r, c]), "n_diff": int(d.shape[0])}


def data(ctx, hidden, T, seed, kind):
    """Per-rank partials (different on every rank), shared residual and weight. Deterministic from (seed, rank)."""
    gen = torch.Generator(device=ctx.device)
    gen.manual_seed(1000003 * seed + 17 * ctx.rank + 1)
    x = torch.randn(T, hidden, device=ctx.device, generator=gen)
    gen.manual_seed(7000 + seed)
    res = torch.randn(T, hidden, device=ctx.device, generator=gen)
    w = (1 + 0.1 * torch.randn(hidden, device=ctx.device, generator=gen)).half()
    if kind == "heavy":  # wide dynamic range with cancellations between ranks
        x = x * torch.exp(2 * torch.randn(T, hidden, device=ctx.device, generator=gen))
        res = res * 4
    return x.half(), res.half(), w


def rows_owned(rank, T):
    per = (T + WORLD - 1) // WORLD
    return min(T, rank * per), min(T, (rank + 1) * per)


def bi_original(ctx, x, res, w, algo):
    """vLLM custom all-reduce (eager path, input copied to the registered buffer) then the BI fused_add_rms_norm."""
    if algo == "auto":
        os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
    else:
        os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = algo
    ar = ctx.ca.custom_all_reduce(x)
    assert ar is not None
    y, r = ar.clone(), res.clone()
    ctx.ops.fused_add_rms_norm(y, r, w, EPS)
    os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
    return ar, y, r


def check_a(ctx, storage, quick):
    seeds = (1,) if quick else (1, 2)
    for hidden in HIDDENS:
        for T in range(1, 65):
            for seed in seeds:
                for kind in ("normal", "heavy"):
                    x, res, w = data(ctx, hidden, T, seed, kind)
                    lo, hi = rows_owned(ctx.rank, T)
                    fres = res.clone()
                    fy = storage(x, fres, w, EPS)
                    torch.cuda.synchronize()
                    for algo in ("1stage", "2stage", "auto"):
                        _, y, r = bi_original(ctx, x, res, w, algo)
                        same_y, same_r = torch.equal(bits(fy), bits(y)), torch.equal(bits(fres[lo:hi]), bits(r[lo:hi]))
                        info = {"hidden": hidden, "T": T, "seed": seed, "kind": kind, "algo": algo, "rank": ctx.rank}
                        if not same_y:
                            info["out"] = ctx.first_diff(fy, y)
                        if not same_r:
                            info["residual"] = ctx.first_diff(fres[lo:hi], r[lo:hi])
                        ok = ctx.agree(same_y and same_r)
                        ctx.record("A_fused_vs_BI_original", ok, info if not ok else {})
                    # keep every rank in step before the next call overwrites the shared input buffers
                    dist.barrier(ctx.cpu)


def check_b(ctx, storage, quick):
    rng = random.Random(4242)  # identical on every rank
    for hidden in HIDDENS:
        pool_x, pool_res, w = data(ctx, hidden, 64, 5, "heavy")
        _, ref_y, ref_r = bi_original(ctx, pool_x, pool_res, w, "auto")  # T=64: 2-stage in the stock selection
        placements = []
        for T in range(1, 65):
            placements.append((T, rng.sample(range(64), T)))
            if not quick:
                placements.append((T, rng.sample(range(64), T)))
        placements.append((64, list(range(63, -1, -1))))
        for T, perm in placements:
            idx = torch.tensor(perm, device=ctx.device)
            x, res = pool_x[idx].contiguous(), pool_res[idx].contiguous()
            lo, hi = rows_owned(ctx.rank, T)
            fres = res.clone()
            fy = storage(x, fres, w, EPS)
            torch.cuda.synchronize()
            ok_f = torch.equal(bits(fy), bits(ref_y[idx])) and torch.equal(bits(fres[lo:hi]), bits(ref_r[idx][lo:hi]))
            info = {"hidden": hidden, "T": T, "perm": perm[:8], "rank": ctx.rank}
            if not ok_f:
                info["out"] = ctx.first_diff(fy, ref_y[idx])
            ctx.record("B_fused_row_position_batch_invariance", ctx.agree(ok_f), info if not ok_f else {})
            _, by, br = bi_original(ctx, x, res, w, "auto")
            ok_b = torch.equal(bits(by), bits(ref_y[idx])) and torch.equal(bits(br), bits(ref_r[idx]))
            info = {"hidden": hidden, "T": T, "perm": perm[:8], "rank": ctx.rank}
            if not ok_b:
                info["out"] = ctx.first_diff(by, ref_y[idx])
            ctx.record("B_BI_original_row_position_batch_invariance", ctx.agree(ok_b), info if not ok_b else {})
            dist.barrier(ctx.cpu)


def check_c(ctx, quick):
    for hidden in HIDDENS:
        for T in range(1, 65):
            for seed in ((1,) if quick else (1, 2)):
                for kind in ("normal", "heavy"):
                    x, res, w = data(ctx, hidden, T, seed, kind)
                    a1, y1, r1 = bi_original(ctx, x, res, w, "1stage")
                    a2, y2, r2 = bi_original(ctx, x, res, w, "2stage")
                    same = torch.equal(bits(a1), bits(a2)) and torch.equal(bits(y1), bits(y2)) and torch.equal(bits(r1), bits(r2))
                    info = {"hidden": hidden, "T": T, "seed": seed, "kind": kind, "rank": ctx.rank}
                    if not same:
                        info["ar"] = ctx.first_diff(a1, a2)
                    ctx.record("C_BI_original_1stage_vs_2stage", ctx.agree(same), info if not same else {})


def check_d(ctx, build, quick):
    from commopt_e04.kernel import BIFusedStorage
    for hidden in HIDDENS:
        storage = BIFusedStorage(hidden, ctx.device, ctx.rank, dist.group.WORLD, ctx.cpu, build, ctx.ca._ptr)
        sentinel = 0x5A5A
        storage.x.view(torch.int16).fill_(sentinel)
        graphs = {}
        sizes = (1, 8, 17, 33, 64) if quick else (1, 2, 8, 9, 16, 17, 33, 48, 63, 64)
        torch.cuda.synchronize()
        for T in sizes:  # warm-up (eager path, also inside the capture context like vLLM does), then capture
            static_x = torch.zeros(T, hidden, dtype=torch.float16, device=ctx.device)
            static_res = torch.zeros(T, hidden, dtype=torch.float16, device=ctx.device)
            w = (1 + 0.1 * torch.randn(hidden, device=ctx.device, generator=torch.Generator(ctx.device).manual_seed(3))).half()
            graph = torch.cuda.CUDAGraph()
            with ctx.ca.capture():
                with torch.cuda.graph(graph):
                    partial = static_x.clone()  # stands for the GEMM output (allocated from the graph pool)
                    static_out = storage(partial, static_res, w, EPS)
            graphs[T] = (graph, static_x, static_res, static_out, w)
        for T, (graph, static_x, static_res, static_out, w) in graphs.items():
            for seed in (11, 12, 13):
                x, res, _ = data(ctx, hidden, T, seed, "heavy")
                static_x.copy_(x)
                static_res.copy_(res)
                graph.replay()
                torch.cuda.synchronize()
                lo, hi = rows_owned(ctx.rank, T)
                _, y, r = bi_original(ctx, x, res, w, "auto")
                ok = torch.equal(bits(static_out), bits(y)) and torch.equal(bits(static_res[lo:hi]), bits(r[lo:hi]))
                info = {"hidden": hidden, "T": T, "seed": seed, "rank": ctx.rank}
                if not ok:
                    info["out"] = ctx.first_diff(static_out, y)
                ctx.record("D_graph_replay_zero_copy_vs_BI_original", ctx.agree(ok), info if not ok else {})
                dist.barrier(ctx.cpu)
        untouched = bool((storage.x.view(torch.int16) == sentinel).all())
        ctx.record("D_symmetric_input_buffer_untouched_by_graph_replay", ctx.agree(untouched), {"hidden": hidden, "rank": ctx.rank})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--control", action="store_true", help="use the unfixed 4ba787ec9 all-reduce (expected to FAIL check C)")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", default="ABCD")
    args = p.parse_args()
    ctx = Ctx(args)
    from commopt_e04.kernel import BIFusedStorage
    if "A" in args.only or "B" in args.only:
        storages = {h: BIFusedStorage(h, ctx.device, ctx.rank, dist.group.WORLD, ctx.cpu, args.build, ctx.ca._ptr) for h in HIDDENS}
    # storages are per hidden size; the checks pick the right one per call
    class Pick:
        def __call__(self, x, res, w, eps):
            return storages[x.shape[1]](x, res, w, eps)
    if "A" in args.only:
        check_a(ctx, Pick(), args.quick)
    if "B" in args.only:
        check_b(ctx, Pick(), args.quick)
    if "C" in args.only:
        check_c(ctx, args.quick)
    if "D" in args.only:
        check_d(ctx, args.build, args.quick)
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, ctx.failures, group=ctx.cpu)
    if ctx.rank == 0:
        failures = [f for g in gathered for f in g][:12]
        print(json.dumps({"variant": ctx.variant, "counts": {k: {"run": v[0], "failed": v[1]} for k, v in ctx.counts.items()},
                          "first_failures": failures}, indent=1), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
