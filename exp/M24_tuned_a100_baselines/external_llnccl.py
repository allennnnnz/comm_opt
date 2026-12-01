"""NCCL 2.29.2 fork through its native registered-window API."""

import ctypes as c

from external_buffers import view_registered_bf16
from external_mscclpp import Shim, UniqueId


class LowLatencyLibrary(Shim):
    def __init__(self, library):
        super().__init__(library)
        ptr = c.c_void_p
        self.lib.ncclCommWindowRegister.argtypes = (ptr, ptr, c.c_size_t, c.POINTER(ptr), c.c_int)
        self.lib.ncclCommWindowRegister.restype = c.c_int
        self.lib.ncclCommWindowDeregister.argtypes = (ptr, ptr)
        self.lib.ncclCommWindowDeregister.restype = c.c_int
        version = c.c_int()
        self.call("ncclGetVersion", c.byref(version))
        if version.value != 22902:
            raise RuntimeError(f"expected low-latency NCCL 2.29.2, got {version.value}")

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            description = self.lib.ncclGetErrorString(status).decode()
            raise RuntimeError(f"low-latency NCCL {name} failed ({status}): {description}")


class LowLatencyNcclAR:
    residual_sharded = False

    def __init__(self, benchmark, config):
        self.benchmark = benchmark
        self.eps = float(config.get("eps", 1e-6))
        self.shim = LowLatencyLibrary(config["library"])
        self.buffers = []
        group = benchmark.cpu_group
        world = benchmark.dist.get_world_size(group)
        rank = benchmark.dist.get_rank(group)
        uid = UniqueId()
        if rank == 0:
            self.shim.call("ncclGetUniqueId", c.byref(uid))
        values = [bytes(uid) if rank == 0 else None]
        benchmark.dist.broadcast_object_list(values, src=benchmark.dist.get_process_group_ranks(group)[0],
                                             group=group)
        self.comm = c.c_void_p()
        self.shim.call("ncclCommInitRank", c.byref(self.comm), world, UniqueId.from_buffer_copy(values[0]), rank)

    def eligible(self, hidden, nt):
        return None

    def _register(self, nbytes):
        address = c.c_void_p()
        window = c.c_void_p()
        self.shim.call("ncclMemAlloc", c.byref(address), nbytes)
        try:
            # NCCL_WIN_COLL_SYMMETRIC from the pinned fork's nccl.h.
            self.shim.call("ncclCommWindowRegister", self.comm, address, nbytes, c.byref(window), 0x01)
            if not window.value:
                raise RuntimeError("low-latency NCCL did not return a symmetric window")
        except Exception:
            self.shim.call("ncclMemFree", address)
            raise
        self.buffers.append((address, window))

    def operation(self, x, res):
        bench = self.benchmark
        gamma = bench.gamma
        if not self.buffers:
            extent = 64 * 8192 * 2
            self._register(extent)
            self._register(extent)
        send, out = (view_registered_bf16(bench.torch, address.value, x.shape, x.device)
                     for address, _ in self.buffers)
        send.copy_(x)

        def call():
            stream = bench.torch.cuda.current_stream(bench.dev).cuda_stream
            self.shim.call("ncclAllReduce", send.data_ptr(), out.data_ptr(), x.numel(), 9, 0,
                           self.comm, stream)
            bench.torch.ops._C.fused_add_rms_norm(out, res, gamma, self.eps)
            return out

        return call

    def close(self):
        if self.comm.value:
            self.benchmark.torch.cuda.synchronize(self.benchmark.dev)
            for address, window in reversed(self.buffers):
                self.shim.call("ncclCommWindowDeregister", self.comm, window)
                self.shim.call("ncclMemFree", address)
            self.buffers.clear()
            self.shim.call("ncclCommDestroy", self.comm)
            self.comm = c.c_void_p()


def create(benchmark, config):
    return LowLatencyNcclAR(benchmark, config)
