"""SGLang CUDA custom all-reduce v2 followed by the shared vLLM RMSNorm."""

from pathlib import Path
import sys


_VARIANTS = {"auto": None, "one_push": "ONE_SHOT_PUSH", "one_pull": "ONE_SHOT_PULL",
             "two_pull": "TWO_SHOT_PULL"}


class SGLangCustomAR:
    residual_sharded = False

    def __init__(self, benchmark, config):
        self.benchmark = benchmark
        self.eps = float(config.get("eps", 1e-6))
        self.variant = config["variant"]
        if self.variant not in _VARIANTS:
            raise ValueError(f"Unknown SGLang custom AR variant: {self.variant}")
        source = str(Path(config["python_source"]).resolve(strict=True))
        if source not in sys.path:
            sys.path.insert(0, source)
        from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2, choose_algo,
        )
        from sglang.srt.distributed.parallel_state import init_distributed_environment

        # Publish SGLang's WORLD coordinator on top of the existing Torch PG.
        # Its public topology check uses that coordinator to share P2P results.
        init_distributed_environment(world_size=benchmark.dist.get_world_size(),
                                     rank=benchmark.dist.get_rank(),
                                     local_rank=benchmark.dev.index,
                                     backend=benchmark.dist.get_backend())

        self.choose_algo = choose_algo
        actual_world = benchmark.dist.get_world_size(benchmark.cpu_group)
        settings = {}
        if self.variant != "auto":
            max_bytes = 2 << 20
            settings.update(max_size=max_bytes, max_pull_size=max_bytes,
                            max_push_size=actual_world * max_bytes)
        self.comm = CustomAllReduceV2(benchmark.cpu_group, benchmark.dev, **settings)
        if not self.comm.disabled and self.variant != "auto":
            self.comm.forced_algo = AllReduceAlgo[_VARIANTS[self.variant]]

    def eligible(self, hidden, nt):
        if self.comm.disabled:
            return "SGLang custom all-reduce v2 rejected the current rank group or device topology"
        if self.variant == "auto":
            nbytes = hidden * nt * 2
            if any(self.choose_algo(self.comm.config, nbytes, can_use_graph=graph) is None
                   for graph in (False, True)):
                return "SGLang custom all-reduce automatic dispatch delegates this size to NCCL"
        return None

    def operation(self, x, res):
        bench = self.benchmark
        if not self.comm.should_custom_ar(x):
            raise ValueError("SGLang custom all-reduce rejected the input")
        gamma = bench.gamma

        def call():
            out = self.comm.custom_all_reduce(x)
            bench.torch.ops._C.fused_add_rms_norm(out, res, gamma, self.eps)
            return out

        return call

    def capture(self):
        return self.comm.capture()

    def close(self):
        self.comm.close()


def create(benchmark, config):
    return SGLangCustomAR(benchmark, config)
