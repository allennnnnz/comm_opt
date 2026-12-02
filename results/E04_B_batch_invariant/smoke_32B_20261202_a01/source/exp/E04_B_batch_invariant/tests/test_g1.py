"""S17 section 6 development tests T1-T6 (not a formal measurement). Run with all 8 GPUs idle (R13):

  VLLM_BATCH_INVARIANT=1 .venv-vllm/bin/torchrun --nproc-per-node 8 exp/E04_B_batch_invariant/tests/test_g1.py [--only T1,T3]

Every test prints PASS/FAIL and, on failure, the first mismatch (H, T, rank, row, col, two values).
"""
import argparse
import os
import sys
import time

os.environ["VLLM_BATCH_INVARIANT"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.distributed as dist

parser = argparse.ArgumentParser()
parser.add_argument("--only", default="T1,T2,T3,T4,T5,T6")
ARGS = parser.parse_args()
ONLY = set(ARGS.only.split(","))
HS = (5120, 8192)
TS = tuple(range(1, 65))
EPS = 1e-6
MAX_SIZE = 8192 * 1024

rank = int(os.environ["RANK"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))

from vllm import _custom_ops  # noqa: E402,F401  (registers torch.ops._C_custom_ar / _C)
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.distributed.parallel_state import (  # noqa: E402
    get_tp_group, init_distributed_environment, initialize_model_parallel)
from commopt_e04 import ar_swap  # noqa: E402
from commopt_e04.dispatch import select_kernel  # noqa: E402
from commopt_e04.kernel import ROUTES, FusedStorage, hook_graph_registration  # noqa: E402

_ctx = set_current_vllm_config(VllmConfig())
_ctx.__enter__()
ar_swap.load("e04_ar_stock")  # registers torch.ops.e04_ar_stock for T1/T6
ar_swap.install()  # BI original AR for vLLM's own CustomAllreduce (T3-T5 use tp.device_communicator.ca_comm)
init_distributed_environment(world_size=8, rank=rank, local_rank=int(os.environ["LOCAL_RANK"]), backend="nccl")
initialize_model_parallel(tensor_model_parallel_size=8)
tp = get_tp_group()
group = tp.cpu_group
FAILS = []


def log(*a):
    if rank == 0:
        print(*a, flush=True)


def gen_x(H, T, seed, r=None):
    """Partial of rank r (default: this rank): normal values with a random power-of-two scale per element."""
    r = rank if r is None else r
    g = torch.Generator(device=device).manual_seed(seed * 1000003 + H * 131 + T * 7 + r)
    x = torch.randn(T, H, device=device, generator=g)
    e = torch.randint(-6, 6, (T, H), device=device, generator=g).float()
    return (x * torch.exp2(e)).half()


def first_mismatch(a, b):
    d = (a.view(torch.int16) != b.view(torch.int16)).nonzero()
    if not len(d):
        return None
    i = tuple(int(v) for v in d[0])
    return i, float(a[i]), float(b[i]), len(d)


def report(name, ok_flags, details):
    """ok_flags: local bool; details: list of local failure strings. Gather over ranks, print on rank 0."""
    gathered = [None] * 8
    dist.all_gather_object(gathered, (ok_flags, details), group=group)
    ok = all(g[0] for g in gathered)
    if rank == 0:
        print(f"{name}: {'PASS' if ok else 'FAIL'}", flush=True)
        shown = 0
        for r_, (o, d) in enumerate(gathered):
            for line in d:
                if shown < 6:
                    print(f"    first mismatch (rank {r_}): {line}", flush=True)
                shown += 1
        if shown > 6:
            print(f"    ... {shown} failing cases in total", flush=True)
    if not ok:
        FAILS.append(name)


class ArCtx:
    """A CustomAllreduce built exactly like vllm CustomAllreduce.__init__ but over an explicit op namespace."""

    def __init__(self, ns):
        self.ops = getattr(torch.ops, ns)
        size = self.ops.meta_size() + MAX_SIZE
        self.meta = self._shared(size)
        self.buf = self._shared(MAX_SIZE)
        self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=device)
        self.fa = self.ops.init_custom_ar(self.meta, self.rank_data, rank, True)
        self.ops.register_buffer(self.fa, self.buf)

    def _shared(self, size):
        ptr, handle = self.ops.allocate_shared_buffer_and_handle(size)
        handles = [None] * 8
        dist.all_gather_object(handles, handle, group=group)
        return [ptr if i == rank else self.ops.open_mem_handle(h) for i, h in enumerate(handles)]

    def all_reduce(self, x, out=None):
        out = torch.empty_like(x) if out is None else out
        self.ops.all_reduce(self.fa, x, out, self.buf[rank], MAX_SIZE)
        return out

    def all_reduce_registered(self, x, out):  # graph path: input pointer registered by register_graph_buffers
        self.ops.all_reduce(self.fa, x, out, 0, 0)

    def register_graph_buffers(self):
        handle, offset = self.ops.get_graph_buffer_ipc_meta(self.fa)
        data = [[None, None] for _ in range(8)]
        data[rank] = [handle, offset]
        for i in range(8):
            dist.broadcast_object_list(data[i], src=i, group=group, device="cpu")
        self.ops.register_graph_buffers(self.fa, [d[0] for d in data], [d[1] for d in data])


def with_algo(algo, fn):
    if algo:
        os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = algo
    else:
        os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
    try:
        return fn()
    finally:
        os.environ.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)


# ---------------------------------------------------------------- T1
if "T1" in ONLY or "T2" in ONLY:
    wheel = ArCtx("_C_custom_ar") if "T1" in ONLY else None
    stock = ArCtx("e04_ar_stock")
    fixed = ArCtx("e04_ar_fixed")
if "T1" in ONLY:
    bad, n = [], 0
    for algo in ("1stage", "2stage", None):
        for H in HS:
            for T in TS:
                x = gen_x(H, T, 1)
                a = with_algo(algo, lambda: wheel.all_reduce(x))
                b = with_algo(algo, lambda: stock.all_reduce(x))
                n += 1
                m = first_mismatch(a, b)
                if m:
                    bad.append(f"algo={algo} H={H} T={T} rank={rank} (row,col)={m[0]} wheel={m[1]} stock={m[2]}")
    report(f"T1 e04_ar_stock == wheel AR ({n} cases x 8 ranks)", not bad, bad)

# ---------------------------------------------------------------- T2
if "T2" in ONLY:
    bad, n = [], 0
    for H in HS:
        for T in TS:
            x = gen_x(H, T, 2)
            one = with_algo("1stage", lambda: fixed.all_reduce(x))
            two = with_algo("2stage", lambda: fixed.all_reduce(x))
            n += 1
            m = first_mismatch(one, two)
            if m:
                bad.append(f"H={H} T={T} rank={rank} (row,col)={m[0]} 1stage={m[1]} 2stage={m[2]}")
    report(f"T2 e04_ar_fixed 2-stage == 1-stage ({n} cases x 8 ranks)", not bad, bad)
    # control (information only): the unfixed 4ba787ec9 build should show 2-stage != 1-stage, proving T2 can discriminate
    ctl = 0
    for H in HS:
        for T in TS:
            x = gen_x(H, T, 2)
            ctl += first_mismatch(with_algo("1stage", lambda: stock.all_reduce(x)),
                                  with_algo("2stage", lambda: stock.all_reduce(x))) is not None
    tot = torch.tensor([ctl], device=device)
    dist.all_reduce(tot, group=tp.device_group)
    log(f"    T2 control: e04_ar_stock 2-stage != 1-stage in {int(tot)} of {n * 8} (case, rank) pairs (expected > 0)")

storages = {}


def storage_for(H):
    if H not in storages:
        s = FusedStorage(H, torch.float16, device, tp)
        hook_graph_registration(tp.device_communicator.ca_comm, s)
        storages[H] = s
    return storages[H]


def make_weight(H):
    g = torch.Generator(device=device).manual_seed(77 + H)
    return (torch.randn(H, device=device, generator=g) * 0.5 + 1.0).half()


def fused_call(H, T, partial, residual, weight):
    return storage_for(H).run(partial, residual, weight, EPS, ROUTES[select_kernel(H, T, T, True)])


def ref_call(partial, residual, weight):
    """BI original reference: e04_ar_fixed AR (vLLM's own CustomAllreduce) -> stock fused_add_rms_norm (BI launch)."""
    ca = tp.device_communicator.ca_comm
    assert ca is not None and not ca.disabled and ca.should_custom_ar(partial)
    ar = ca.custom_all_reduce(partial)
    res = residual.clone()
    torch.ops._C.fused_add_rms_norm(ar, res, weight, EPS)
    return ar, res


# ---------------------------------------------------------------- T3
if "T3" in ONLY:
    bad, n = [], 0
    for H in HS:
        w = make_weight(H)
        for T in TS:
            x = gen_x(H, T, 3)
            g = torch.Generator(device=device).manual_seed(5000 + H + T)
            res0 = (torch.randn(T, H, device=device, generator=g) * 2).half()
            ref_out, ref_res = ref_call(x, res0, w)
            res = res0.clone()
            out = fused_call(H, T, x, res, w)
            torch.cuda.synchronize()
            rows = (T + 7) // 8
            lo, hi = rank * rows, min(rank * rows + rows, T)
            n += 1
            m = first_mismatch(out, ref_out)
            if m:
                bad.append(f"out H={H} T={T} rank={rank} (row,col)={m[0]} fused={m[1]} ref={m[2]} ({m[3]} elems)")
            if lo < hi:
                m = first_mismatch(res[lo:hi], ref_res[lo:hi])
                if m:
                    bad.append(f"residual H={H} T={T} rank={rank} (row,col)=({m[0][0]+lo},{m[0][1]}) fused={m[1]} ref={m[2]}")
    report(f"T3 fused == BI original ({n} (H,T) x 8 ranks; out all rows, residual own rows)", not bad, bad)

# ---------------------------------------------------------------- T4
if "T4" in ONLY:
    bad, n = [], 0
    for H in HS:
        w = make_weight(H)
        parts = [gen_x(H, 1, 4, r)[0] for r in range(8)]  # the fixed row's partial of every rank
        g = torch.Generator(device=device).manual_seed(4242 + H)
        rr = (torch.randn(H, device=device, generator=g) * 2).half()
        mine = parts[rank]
        ref_out = ref_res = None
        for T in TS:
            for pos in sorted({0, T // 2, T - 1}):
                x = gen_x(H, T, 40 + pos)
                x[pos] = mine
                g2 = torch.Generator(device=device).manual_seed(900 + T * 64 + pos)
                res = (torch.randn(T, H, device=device, generator=g2) * 2).half()
                res[pos] = rr
                out = fused_call(H, T, x, res, w)
                torch.cuda.synchronize()
                if ref_out is None:  # first case (T=1,pos=0): rank 0 owns row 0
                    ref_out = out[pos].clone()
                    ref_res = res[pos].clone()
                    dist.broadcast(ref_res, src=0, group=tp.device_group)
                rows = (T + 7) // 8
                n += 1
                m = first_mismatch(out[pos][None], ref_out[None])
                if m:
                    bad.append(f"out H={H} T={T} pos={pos} rank={rank} col={m[0][1]} {m[1]} vs {m[2]}")
                if pos // rows == rank:
                    m = first_mismatch(res[pos][None], ref_res[None])
                    if m:
                        bad.append(f"residual H={H} T={T} pos={pos} rank={rank} col={m[0][1]} {m[1]} vs {m[2]}")
    report(f"T4 row invariance ({n} (H,T,pos) x 8 ranks)", not bad, bad)

# ---------------------------------------------------------------- T5
if "T5" in ONLY:
    from torch.profiler import ProfilerActivity, profile
    bad, n = [], 0
    ca = tp.device_communicator.ca_comm
    cases = [(5120, 1), (5120, 16), (5120, 64), (8192, 8), (8192, 64)]
    graphs = {}
    stat = {}
    for H, T in cases:
        s = storage_for(H)
        w = make_weight(H)
        route = select_kernel(H, T, T, True)
        rid = ROUTES[route]
        sin = torch.zeros(T, H, dtype=torch.float16, device=device)
        sres = torch.zeros(T, H, dtype=torch.float16, device=device)
        # warm-up (eager) so that allocator pools exist, then capture
        s.run(torch.mul(sin, 1.0), sres.clone(), w, EPS, rid)
        torch.cuda.synchronize()
        graphs[(H, T)] = (torch.cuda.CUDAGraph(), sin, sres, w, rid)
    pend_before = {H: len(storage_for(H)._pending) for H in HS}
    with ca.capture():
        for (H, T), (g, sin, sres, w, rid) in graphs.items():
            with torch.cuda.graph(g):
                partial = torch.mul(sin, 1.0)  # producer kernel; partial lives in the graph pool
                gout = storage_for(H).run(partial, sres, w, EPS, rid)
            stat[(H, T)] = gout
    for H in HS:
        assert not storage_for(H)._pending, "pending partials were not registered at capture exit"
    for (H, T), (g, sin, sres, w, rid) in graphs.items():
        s = storage_for(H)
        gout = stat[(H, T)]
        rows = (T + 7) // 8
        lo, hi = rank * rows, min(rank * rows + rows, T)
        for it in range(100):
            sin.copy_(gen_x(H, T, 600 + it))
            g2 = torch.Generator(device=device).manual_seed(8000 + it * 3 + H + T)
            res0 = (torch.randn(T, H, device=device, generator=g2) * 2).half()
            res_e = res0.clone()
            out_e = s.run(torch.mul(sin, 1.0), res_e, w, EPS, rid)
            sres.copy_(res0)
            g.replay()
            torch.cuda.synchronize()
            n += 1
            m = first_mismatch(gout, out_e)
            if m:
                bad.append(f"out H={H} T={T} iter={it} rank={rank} (row,col)={m[0]} graph={m[1]} eager={m[2]}")
            if lo < hi:
                m = first_mismatch(sres[lo:hi], res_e[lo:hi])
                if m:
                    bad.append(f"residual H={H} T={T} iter={it} rank={rank} (row,col)={m[0]} graph={m[1]} eager={m[2]}")
    report(f"T5a graph replay == eager fused ({n} replays x 8 ranks)", not bad, bad)

    def memcpys(graph):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
        # inside a CUDA graph a device-to-device memcpy node is reported by the profiler as a kernel named "memcpy128_aligned"
        # (checked on a single-GPU control graph) or "Memcpy DtoD"; any CUDA-side event with "memcpy" in its name counts.
        return [e.key for e in prof.key_averages() if "memcpy" in e.key.lower() and "cuda" in str(e.device_type).lower()]

    # positive control: a graph that contains an input copy must be detected by the same check
    ctl_src = torch.zeros(64, 8192, dtype=torch.float16, device=device)
    ctl_dst = torch.zeros(64, 8192, dtype=torch.float16, device=device)
    cg = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(cg):
        ctl_dst[:64].copy_(ctl_src)
    ctl = memcpys(cg)
    found = {k: memcpys(v[0]) for k, v in graphs.items()}
    ok = bool(ctl) and not any(found.values())
    det = [] if ok else [f"control_detected={ctl} found={found}"]
    report("T5b no DtoD memcpy in fused graph replay (positive control with a copy node detected)", ok, det)
    if rank == 0:
        print(f"    control events: {ctl}; fused graphs: {found}", flush=True)

# ---------------------------------------------------------------- T6
if "T6" in ONLY:
    wheel6, stock6 = ArCtx("_C_custom_ar"), ArCtx("e04_ar_stock")
    rows6 = []
    for H in HS:
        for T in (16, 32, 64):
            res = {}
            for name, ctx in (("wheel", wheel6), ("stock", stock6)):
                inp = gen_x(H, T, 6).contiguous()
                out = torch.empty_like(inp)
                ctx.all_reduce(inp, out)  # eager warm-up
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    ctx.all_reduce_registered(inp, out)
                ctx.register_graph_buffers()
                reps = []
                for rep in range(3):
                    for _ in range(5):
                        g.replay()
                    torch.cuda.synchronize()
                    dist.barrier(group=tp.device_group)
                    t0 = torch.cuda.Event(enable_timing=True)
                    t1 = torch.cuda.Event(enable_timing=True)
                    t0.record()
                    for _ in range(20):
                        g.replay()
                    t1.record()
                    torch.cuda.synchronize()
                    reps.append(t0.elapsed_time(t1) / 20 * 1000)  # us per replay
                res[name] = reps
            rows6.append((H, T, res))
    allrows = [None] * 8
    dist.all_gather_object(allrows, rows6, group=group)
    if rank == 0:
        print("T6 AR timing, graph replay, us per replay (3 reps x 20 replays; mean over 8 ranks); report only:")
        for i, (H, T, _) in enumerate(rows6):
            line = {}
            for name in ("wheel", "stock"):
                reps = [sum(allrows[r][i][2][name][k] for r in range(8)) / 8 for k in range(3)]
                line[name] = reps
            med = {k: sorted(v)[1] for k, v in line.items()}
            print(f"  H={H} T={T}: wheel reps={[round(v,2) for v in line['wheel']]} median={med['wheel']:.2f} | "
                  f"stock reps={[round(v,2) for v in line['stock']]} median={med['stock']:.2f} | stock/wheel={med['stock']/med['wheel']:.3f}", flush=True)

log("SUMMARY:", "ALL PASS" if not FAILS else f"FAILED {FAILS}")
dist.barrier(group=group)
os._exit(0)
