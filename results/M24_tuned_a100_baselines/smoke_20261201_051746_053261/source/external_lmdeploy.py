"""TurboMind's CUDA IPC all-reduce with its production residual/RMSNorm operation."""

import ctypes as c
import os

from external_buffers import view_registered_bf16


class LmdeployAR:
    def __init__(self, benchmark, config):
        self.benchmark = benchmark
        self.eps = float(config.get("eps", 1e-6))
        self.force = bool(config.get("forced", False))
        self.lib = c.CDLL(config["library"])
        self.lib.m24_lmd_error.argtypes = ()
        self.lib.m24_lmd_error.restype = c.c_char_p
        ptr = c.c_void_p
        signatures = {
            "m24_lmd_group_id": (ptr, c.c_size_t),
            "m24_lmd_create": (c.c_char_p, c.c_int, c.c_int, c.c_size_t, c.POINTER(ptr), c.POINTER(ptr)),
            "m24_lmd_reduce": (ptr, ptr, ptr, c.c_int, c.c_int, c.c_float, ptr),
            "m24_lmd_destroy": (ptr,),
        }
        for name, args in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = args
            function.restype = c.c_int
        self.handle = c.c_void_p()
        self.input = c.c_void_p()
        self.store = None
        self.residual_sharded = False

    def _call(self, method, *args):
        if getattr(self.lib, method)(*args):
            raise RuntimeError(self.lib.m24_lmd_error().decode())

    def _initialize(self):
        bench = self.benchmark
        group = bench.cpu_group
        world = bench.dist.get_world_size(group)
        rank = bench.dist.get_rank(group)
        info = c.create_string_buffer(4096)
        if rank == 0:
            self.store = bench.dist.TCPStore(host_name="127.0.0.1", port=0, world_size=None,
                                             is_master=True, wait_for_workers=False)
            endpoint = {"LMDEPLOY_DIST_INIT_ADDR": "127.0.0.1",
                        "LMDEPLOY_DIST_INIT_PORT": str(self.store.port)}
            prior = {name: os.environ.get(name) for name in endpoint}
            try:
                os.environ.update(endpoint)
                self._call("m24_lmd_group_id", info, len(info))
            finally:
                for name, value in prior.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        message = [info.value if rank == 0 else None]
        bench.dist.broadcast_object_list(message, src=bench.dist.get_process_group_ranks(group)[0], group=group)
        self._call("m24_lmd_create", message[0], world, rank, 64 * 8192 * 2, c.byref(self.handle), c.byref(self.input))

    def eligible(self, hidden, nt):
        return None

    def operation(self, x, res):
        if not self.handle.value:
            self._initialize()
        bench = self.benchmark
        self.residual_sharded = self.force or x.nbytes > 1 << 19
        nt, hidden = x.shape
        gamma = bench.gamma
        out = view_registered_bf16(bench.torch, self.input.value, x.shape, x.device)

        def call():
            # TurboMind uses its input allocation for its output. Refresh it
            # from the producer so every replay reduces the same operands.
            out.copy_(x)
            stream = bench.torch.cuda.current_stream(bench.dev).cuda_stream
            self._call("m24_lmd_reduce", self.handle, res.data_ptr(), gamma.data_ptr(), hidden, nt, self.eps, stream)
            return out

        return call

    def close(self):
        if self.handle.value:
            self.benchmark.torch.cuda.synchronize(self.benchmark.dev)
            self._call("m24_lmd_destroy", self.handle)
            self.handle = c.c_void_p()
            self.input = c.c_void_p()


def create(benchmark, config):
    return LmdeployAR(benchmark, config)
