"""Out-of-tree MRV1 worker using the stock scheduler and optional Qwen2 fusion."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path

import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from .dispatch import CAPTURE_SIZES, MAX_TOKENS, MIN_TOKENS, choose_step, pure_decode
from .kernel import FusedStorage
from .model import install_forward


class M25Runner(GPUModelRunner):
    def __init__(self, config, device):
        super().__init__(config, device)
        self.m25_fused = os.environ.get("COMMOPT_M25_FUSED", "0") == "1"
        self.m25_verify = os.environ.get("COMMOPT_M25_VERIFY", "0") == "1"
        trace_directory = os.environ.get("COMMOPT_M25_TRACE")
        self.m25_rank = get_tp_group().rank_in_group
        self.m25_trace_path = None
        if trace_directory:
            basepath = Path(trace_directory)
            basepath.mkdir(parents=True, exist_ok=True)
            self.m25_trace_path = basepath / f"rank-{self.m25_rank}.jsonl"
        self.m25_hidden = 0
        self.m25_step = None
        compilation = config.compilation_config
        if compilation.mode != CompilationMode.NONE:
            raise ValueError("M25 requires compilation mode NONE in both arms")
        if compilation.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
            raise ValueError("M25 requires NONE or FULL_DECODE_ONLY CUDA graphs")
        if compilation.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
            if tuple(compilation.cudagraph_capture_sizes or ()) != CAPTURE_SIZES:
                raise ValueError("M25 requires the preregistered explicit capture sizes including 63 and 64")
        if self.m25_verify and (compilation.cudagraph_mode != CUDAGraphMode.NONE or not self.m25_trace_path):
            raise ValueError("M25 operator checks require eager mode and COMMOPT_M25_TRACE")

    def m25_trace(self, event):
        if self.m25_trace_path is None:
            return
        with self.m25_trace_path.open("a") as stream:
            stream.write(json.dumps({"rank": self.m25_rank, **event}, sort_keys=True) + "\n")

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        model = self.get_model()
        tp, pp = get_tp_group(), get_pp_group()
        eligible = (
            isinstance(model, Qwen2ForCausalLM) and tp.world_size == 8 and pp.world_size == 1
            and self.model_config.dtype == torch.float16 and self.speculative_config is None
            and self.parallel_config.data_parallel_size == 1 and not self.parallel_config.enable_dbo
            and not self.use_aux_hidden_state_outputs and self.vllm_config.lora_config is None
            and not getattr(self.model_config, "enable_prompt_embeds", False)
        )
        width = int(model.config.hidden_size) if eligible else 0
        if width not in (5120, 8192) or torch.cuda.get_device_capability(self.device) != (8, 0):
            width = 0
        self.m25_hidden = width
        if width:
            build = Path(os.environ["COMMOPT_M25_BUILD_DIR"]) if self.m25_fused else None
            self.m25_storage = FusedStorage(width, torch.float16, self.device, tp, build,
                                            self.m25_verify, self.m25_trace)
            if self.m25_fused:
                on_forward = self.m25_record_fused_forward if self.m25_trace_path else None
                install_forward(model.model, self.m25_storage, lambda: self.m25_step, on_forward)
        self.m25_trace({"event": "model", "hidden": width, "fused": self.m25_fused,
                        "graph_config": self.vllm_config.compilation_config.cudagraph_mode.name,
                        "o_proj_quant": type(model.model.layers[0].self_attn.o_proj.quant_method).__name__
                        if width else None,
                        "down_proj_quant": type(model.model.layers[0].mlp.down_proj.quant_method).__name__
                        if width else None})

    def m25_record_fused_forward(self, step):
        self.m25_trace({"event": "fused_forward", "capture": torch.cuda.is_current_stream_capturing(),
                        **asdict(step)})

    def _determine_batch_execution_and_padding(
        self, num_tokens, num_reqs, num_scheduled_tokens_np, max_num_scheduled_tokens, **kwargs
    ):
        simulated_decode = kwargs.get("force_uniform_decode")
        dummy = simulated_decode is not None
        if dummy:
            decode = bool(simulated_decode)
        else:
            computed = self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs]
            prompt = self.input_batch.num_prompt_tokens_cpu_tensor[:num_reqs]
            decode = pure_decode(num_scheduled_tokens_np, computed.tolist(), prompt.tolist())
            if self.m25_hidden and (not decode or not MIN_TOKENS <= num_tokens <= MAX_TOKENS):
                # Apply in both arms. This keeps stock prefill or short steps
                # distinct from pre-captured eligible decode graphs.
                kwargs["force_eager"] = True
        result = super()._determine_batch_execution_and_padding(
            num_tokens, num_reqs, num_scheduled_tokens_np, max_num_scheduled_tokens, **kwargs
        )
        graph, descriptor, should_ubatch, _, _ = result
        if should_ubatch:
            raise RuntimeError("M25 single-node runs cannot use microbatching")
        step = choose_step(self.m25_hidden, num_tokens, descriptor.num_tokens, decode, graph.name, dummy)
        self.m25_step = step if self.m25_fused else replace(step, kernel=None)
        if self.m25_trace_path is not None:
            self.m25_trace({"event": "dispatch", "hidden": self.m25_hidden,
                            "fused": self.m25_fused, "strategy": self.m25_step.kernel or "stock",
                            "planned_kernel": step.kernel, **asdict(self.m25_step)})
        return result

    def _model_forward(self, *args, **kwargs):
        replay = None
        if self.m25_trace_path is not None:
            context = get_forward_context()
            entries = getattr(self.model, "concrete_cudagraph_entries", {})
            entry = entries.get(context.batch_descriptor)
            if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
                replay = {"event": "graph_replay", "fused": self.m25_fused,
                          "present": entry is not None and entry.cudagraph is not None,
                          **asdict(self.m25_step)}
        try:
            result = super()._model_forward(*args, **kwargs)
            if replay is not None:
                self.m25_trace(replay)
            return result
        finally:
            self.m25_step = None


class M25Worker(Worker):
    def _make_model_runner(self):
        if self.use_v2_model_runner:
            raise ValueError("start both M25 arms with VLLM_USE_V2_MODEL_RUNNER=0")
        return M25Runner(self.vllm_config, self.device)
