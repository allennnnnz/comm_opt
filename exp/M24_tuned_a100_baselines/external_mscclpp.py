"""MSCCL++'s NCCL shim with only the operations M24 requires."""

import ctypes as c
import os

from external_buffers import view_registered_bf16


class UniqueId(c.Structure):
    _fields_ = [("internal", c.c_byte * 128)]


_USES_SYMMETRIC_MEMORY = None


class Shim:
    def __init__(self, library):
        self.lib = c.CDLL(library)
        self.lib.ncclGetErrorString.argtypes = (c.c_int,)
        self.lib.ncclGetErrorString.restype = c.c_char_p
        ptr, number = c.c_void_p, c.c_int
        signatures = {
            "ncclGetVersion": (c.POINTER(number),),
            "ncclGetUniqueId": (c.POINTER(UniqueId),),
            "ncclCommInitRank": (c.POINTER(ptr), number, UniqueId, number),
            "ncclAllReduce": (ptr, ptr, c.c_size_t, number, number, ptr, ptr),
            "ncclCommDestroy": (ptr,),
            "ncclMemAlloc": (c.POINTER(ptr), c.c_size_t),
            "ncclMemFree": (ptr,),
        }
        for name, signature in signatures.items():
            export = getattr(self.lib, name)
            export.argtypes = signature
            export.restype = c.c_int

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            description = self.lib.ncclGetErrorString(status).decode()
            raise RuntimeError(f"MSCCL++ {name} failed ({status}): {description}")


class MscclppAR:
    residual_sharded = False

    def __init__(self, benchmark, config):
        global _USES_SYMMETRIC_MEMORY

        self.benchmark = benchmark
        self.symmetric = bool(config.get("symmetric", False))
        self.eps = float(config.get("eps", 1e-6))
        if _USES_SYMMETRIC_MEMORY is not None and _USES_SYMMETRIC_MEMORY != self.symmetric:
            raise ValueError("MSCCL++ symmetric selections require distinct worker processes")
        if os.environ.get("MSCCLPP_NCCL_LIB_PATH"):
            raise RuntimeError("MSCCL++ comparison requires NCCL fallback to be disabled")
        os.environ["MSCCLPP_NCCL_SYMMETRIC_MEMORY"] = str(int(self.symmetric))
        _USES_SYMMETRIC_MEMORY = self.symmetric
        self.shim = Shim(config["library"])
        self.buffers = {}
        group = benchmark.cpu_group
        world = benchmark.dist.get_world_size(group)
        group_rank = benchmark.dist.get_rank(group)
        identifier = UniqueId()
        if group_rank == 0:
            self.shim.call("ncclGetUniqueId", c.byref(identifier))
        payload = [bytes(identifier) if group_rank == 0 else None]
        benchmark.dist.broadcast_object_list(payload, src=benchmark.dist.get_process_group_ranks(group)[0], group=group)
        self.comm = c.c_void_p()
        self.shim.call("ncclCommInitRank", c.byref(self.comm), world, UniqueId.from_buffer_copy(payload[0]), group_rank)

    def eligible(self, hidden, nt):
        return None

    def _allocate(self, x):
        ptr = c.c_void_p()
        self.shim.call("ncclMemAlloc", c.byref(ptr), x.nbytes)
        try:
            return view_registered_bf16(self.benchmark.torch, ptr.value, x.shape, x.device)
        except Exception:
            self.shim.call("ncclMemFree", ptr)
            raise

    def operation(self, x, res):
        bench = self.benchmark
        gamma = bench.gamma
        if self.symmetric:
            key = tuple(x.shape)
            if key not in self.buffers:
                send = self._allocate(x)
                try:
                    out = self._allocate(x)
                except Exception:
                    self.shim.call("ncclMemFree", send.data_ptr())
                    raise
                self.buffers[key] = (send, out)
            send, out = self.buffers[key]
            send.copy_(x)
        else:
            send, out = x, bench.torch.empty_like(x)

        def call():
            stream = bench.torch.cuda.current_stream(bench.dev).cuda_stream
            self.shim.call("ncclAllReduce", send.data_ptr(), out.data_ptr(), x.numel(), 9, 0, self.comm, stream)
            bench.torch.ops._C.fused_add_rms_norm(out, res, gamma, self.eps)
            return out

        return call

    def close(self):
        if self.comm.value:
            self.benchmark.torch.cuda.synchronize(self.benchmark.dev)
            self.shim.call("ncclCommDestroy", self.comm)
            for pair in self.buffers.values():
                for tensor in pair:
                    self.shim.call("ncclMemFree", tensor.data_ptr())
            self.buffers.clear()
            self.comm = c.c_void_p()


def create(benchmark, config):
    return MscclppAR(benchmark, config)
