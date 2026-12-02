"""Symmetric storage and call wrapper for the batch-invariant fused AR + residual + RMSNorm (S17 section 5.1).

Eager: the partial is copied into a symmetric buffer and the kernel reads peers through a fixed "eager" RankData slot.
Under CUDA-graph capture: no copy. A new RankData slot is reserved for the partial's own address; the peer addresses are
exchanged and written by register_graph_buffers() at the end of CustomAllreduce.capture() (same protocol as vLLM's
register_graph_buffers, R16a lines 32-40, 69), implemented with the helpers in fused_bi.cu.
"""

import torch
import torch.distributed as dist
from torch.distributed import _symmetric_memory as symm_mem

from . import ar_swap
from .dispatch import MAX_TOKENS

WORLD = 8
BLOCKS = 64
SLOT_BYTES = 128  # sizeof(RankData): 16 pointers
ROUTES = {"h5120": 0, "h8192": 1, "h8192_rotated": 2}


class FusedStorage:
    def __init__(self, hidden, dtype, device, tp, build=None):
        if dtype != torch.float16:
            raise ValueError("E04 fused kernel is fp16 only")
        self.hidden, self.dtype, self.tp, self.device = hidden, dtype, tp, device
        self.rank = tp.rank_in_group
        self.ext = ar_swap.load("e04_fused_bi", build)
        self.gpr = (hidden + 239) // 240
        self.slot_rows = (MAX_TOKENS + WORLD - 1) // WORLD
        self.x = symm_mem.empty(MAX_TOKENS, hidden, dtype=dtype, device=device)
        self.land = symm_mem.empty(2 * WORLD * self.slot_rows * self.gpr * 64, dtype=torch.int64, device=device)
        self.flags = symm_mem.empty(BLOCKS * WORLD, dtype=torch.int32, device=device)
        handles = [symm_mem.rendezvous(buf, tp.device_group) for buf in (self.x, self.land, self.flags)]
        self.ptrs = [list(h.buffer_ptrs) for h in handles]
        self.epoch = torch.zeros(2, dtype=torch.int64, device=device)
        self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=device)  # 65536 slots of 128 bytes
        self.ext.fill_slots(self.rank_data, 0, [self.ptrs[0]])  # slot 0 = eager slot: peer addresses of the symmetric x
        self._next_slot = 1
        self._pending = []  # partial.data_ptr() of calls captured since the last registration
        self._handle_cache = {}
        self.land.zero_()
        self.flags.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=tp.cpu_group)

    def check(self, partial, residual, norm):
        t, h = partial.shape
        if (h != self.hidden or t > MAX_TOKENS or t < 1 or partial.dtype != self.dtype
                or residual.shape != partial.shape or residual.dtype != self.dtype
                or not residual.is_contiguous() or not partial.is_contiguous()
                or norm.weight.dtype != self.dtype or not norm.weight.is_contiguous()
                or norm.variance_size_override is not None or residual.data_ptr() % 16
                or norm.weight.data_ptr() % 16 or partial.data_ptr() % 16):
            raise RuntimeError("unexpected tensor shape, dtype or layout on E04 fused path")

    def __call__(self, partial, residual, norm, route, layer=None, location=None):
        self.check(partial, residual, norm)
        return self.run(partial, residual, norm.weight, norm.variance_epsilon, ROUTES[route])

    def run(self, partial, residual, weight, eps, route_id):
        t, h = partial.shape
        if torch.cuda.is_current_stream_capturing():
            if self._next_slot >= self.rank_data.numel() // SLOT_BYTES:
                raise RuntimeError("E04 rank data buffer is full")
            slot = self.rank_data.data_ptr() + self._next_slot * SLOT_BYTES
            self._next_slot += 1
            self._pending.append(partial.data_ptr())
        else:
            self.x[:t].copy_(partial)
            slot = self.rank_data.data_ptr()
        rows = (t + WORLD - 1) // WORLD
        out = torch.empty((t, h), dtype=self.dtype, device=partial.device)
        self.ext.fused_ar_norm(slot, self.ptrs[1], self.ptrs[2], self.epoch, residual, weight, out, self.rank, t, h,
                               eps, BLOCKS, rows, self.gpr, self.slot_rows, route_id)
        return out

    def register_graph_buffers(self):
        """Exchange IPC handles of the captured partials and write their RankData slots. Collective over tp.cpu_group."""
        ptrs, self._pending = self._pending, []
        handles, offsets = self.ext.get_graph_ipc_meta(ptrs)
        group = self.tp.cpu_group
        all_data = [[None, None] for _ in range(dist.get_world_size(group=group))]
        all_data[self.rank] = [handles, offsets]
        for i, src in enumerate(sorted(dist.get_process_group_ranks(group=group))):
            dist.broadcast_object_list(all_data[i], src=src, group=group, device="cpu")
        slots = []
        for i, ptr in enumerate(ptrs):
            peers = []
            for k in range(WORLD):
                if k == self.rank:
                    peers.append(ptr)
                    continue
                handle = tuple(all_data[k][0][i])
                if handle not in self._handle_cache:
                    self._handle_cache[handle] = self.ext.open_ipc_handle(list(handle))
                peers.append(self._handle_cache[handle] + all_data[k][1][i])
            slots.append(peers)
        self.ext.fill_slots(self.rank_data, self._next_slot - len(ptrs), slots)


def hook_graph_registration(ca_comm, storage):
    """CustomAllreduce.capture() calls self.register_graph_buffers() on exit: run ours right after vLLM's."""
    if ca_comm is None or ca_comm.disabled:
        raise RuntimeError("E04 fused arm needs vLLM's custom all-reduce to be active (batch-invariant mode)")
    original = ca_comm.register_graph_buffers

    def wrapped():
        original()
        storage.register_graph_buffers()

    ca_comm.register_graph_buffers = wrapped
