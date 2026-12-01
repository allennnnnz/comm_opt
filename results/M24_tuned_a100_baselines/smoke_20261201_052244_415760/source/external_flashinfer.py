"""FlashInfer's TRT-LLM fused baseline, rebuilt offline for SM80 as in M9."""

from pathlib import Path
from types import SimpleNamespace


_loaded_library = None


def _load_module(library):
    global _loaded_library

    import flashinfer.comm.trtllm_ar as fi
    import tvm_ffi

    library = Path(library).resolve(strict=True)
    if _loaded_library is None:
        if fi.get_trtllm_comm_module.cache_info().currsize:
            raise RuntimeError("FlashInfer already loaded a different trtllm_comm module")
        module = tvm_ffi.load_module(str(library))
        original = fi.gen_trtllm_comm_module
        try:
            fi.gen_trtllm_comm_module = lambda: SimpleNamespace(build_and_load=lambda: module)
            fi.get_trtllm_comm_module()
        finally:
            fi.gen_trtllm_comm_module = original
        _loaded_library = library
    elif _loaded_library != library:
        raise ValueError("use one prebuilt FlashInfer TRT-LLM library per worker")
    return fi


class FlashInferTRT:
    residual_sharded = False

    def __init__(self, benchmark, config):
        self.benchmark = benchmark
        self.variant = config["variant"]
        if self.variant not in ("one", "two"):
            raise ValueError(f"Unknown TRT-LLM variant: {self.variant}")
        self.max_tokens = int(config.get("max_tokens", 64))
        self.eps = float(config.get("eps", 1e-6))
        self.library = config["library"]
        self.fi = None
        self.workspace = None
        self.world = benchmark.dist.get_world_size(benchmark.cpu_group)

    def eligible(self, hidden, nt):
        if hidden != 5120:
            return "SM80 TRT-LLM fusion at width 8192 exceeded launch resources in M9"
        if self.variant == "two" and nt <= self.world:
            return "TRT-LLM two-shot fusion requires token count above TP width"
        if nt > self.max_tokens:
            return "token count exceeds the registered TRT-LLM workspace"
        return None

    def operation(self, x, res):
        nt, hidden = x.shape
        if reason := self.eligible(hidden, nt):
            raise ValueError(reason)
        bench = self.benchmark
        if self.workspace is None:
            self.fi = _load_module(self.library)
            self.workspace = self.fi.trtllm_create_ipc_workspace_for_all_reduce_fusion(
                bench.rank, self.world, self.max_tokens, hidden, group=bench.cpu_group)
        _, workspace_ptrs = self.workspace
        out = bench.torch.empty_like(x)

        def call():
            self.fi.trtllm_allreduce_fusion(
                allreduce_in=x, world_size=self.world, world_rank=bench.rank,
                token_num=nt, hidden_dim=hidden, workspace_ptrs=workspace_ptrs,
                launch_with_pdl=False, trigger_completion_at_end=True, fp32_acc=True,
                pattern_code=self.fi.AllReduceFusionPattern.kARResidualRMSNorm,
                use_oneshot=self.variant == "one", allreduce_out=None,
                residual_in=res, residual_out=res, norm_out=out, quant_out=None,
                scale_out=None, rms_gamma=bench.gamma, rms_eps=self.eps,
                scale_factor=None, layout_code=None)
            return out

        return call

    def close(self):
        if self.workspace is not None:
            handles, _ = self.workspace
            self.fi.trtllm_destroy_ipc_workspace_for_all_reduce_fusion(handles, group=self.benchmark.cpu_group)
            self.workspace = None


def create(benchmark, config):
    return FlashInferTRT(benchmark, config)
