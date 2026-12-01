"""Out-of-tree MRV1 worker using the stock scheduler and optional Qwen2 fusion."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path

import torch
import vllm.envs as envs
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from .dispatch import CAPTURE_SIZES, MAX_TOKENS, MIN_TOKENS, choose_step, pure_decode
from . import ar_swap
from .kernel import FusedStorage, hook_graph_registration
from .model import install_forward


class E04Runner(GPUModelRunner):
    def __init__(self, config, device):
        super().__init__(config, device)
        self.e04_fused = os.environ.get("COMMOPT_E04_FUSED", "0") == "1"
        trace_directory = os.environ.get("COMMOPT_E04_TRACE")
        self.e04_rank = get_tp_group().rank_in_group
        self.e04_trace_path = None
        if trace_directory:
            basepath = Path(trace_directory)
            basepath.mkdir(parents=True, exist_ok=True)
            self.e04_trace_path = basepath / f"rank-{self.e04_rank}.jsonl"
        self.e04_hidden = 0
        self.e04_step = None
        compilation = config.compilation_config
        if compilation.mode != CompilationMode.NONE:
            raise ValueError("E04 requires compilation mode NONE in both arms")
        if compilation.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
            raise ValueError("E04 requires NONE or FULL_DECODE_ONLY CUDA graphs")
        if compilation.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
            if tuple(compilation.cudagraph_capture_sizes or ()) != CAPTURE_SIZES:
                raise ValueError("E04 requires the preregistered explicit capture sizes including 63 and 64")

    def e04_trace(self, event):
        if self.e04_trace_path is None:
            return
        with self.e04_trace_path.open("a") as stream:
            stream.write(json.dumps({"rank": self.e04_rank, **event}, sort_keys=True) + "\n")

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
        self.e04_hidden = width
        if width:
            if self.e04_fused:
                if not envs.VLLM_BATCH_INVARIANT or ar_swap.mode() != "fixed":
                    raise RuntimeError("E04 fused arm requires VLLM_BATCH_INVARIANT=1 and COMMOPT_E04_AR=fixed")
                storage = FusedStorage(width, torch.float16, self.device, tp)
                hook_graph_registration(tp.device_communicator.ca_comm, storage)
                install_forward(model.model, storage, lambda: self.e04_step,
                                self.e04_record_fused_forward if self.e04_trace_path else None)
        self.e04_trace({"event": "model", "hidden": width, "fused": self.e04_fused,
                        "graph_config": self.vllm_config.compilation_config.cudagraph_mode.name,
                        "o_proj_quant": type(model.model.layers[0].self_attn.o_proj.quant_method).__name__
                        if width else None,
                        "down_proj_quant": type(model.model.layers[0].mlp.down_proj.quant_method).__name__
                        if width else None})

    def e04_record_fused_forward(self, step):
        self.e04_trace({"event": "fused_forward", "capture": torch.cuda.is_current_stream_capturing(),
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
            if self.e04_hidden and (not decode or not MIN_TOKENS <= num_tokens <= MAX_TOKENS):
                # Apply in both arms. This keeps stock prefill or short steps
                # distinct from pre-captured eligible decode graphs.
                kwargs["force_eager"] = True
        result = super()._determine_batch_execution_and_padding(
            num_tokens, num_reqs, num_scheduled_tokens_np, max_num_scheduled_tokens, **kwargs
        )
        graph, descriptor, should_ubatch, _, _ = result
        if should_ubatch:
            raise RuntimeError("E04 single-node runs cannot use microbatching")
        step = choose_step(self.e04_hidden, num_tokens, descriptor.num_tokens, decode, graph.name, dummy)
        self.e04_step = step if self.e04_fused else replace(step, kernel=None)
        if self.e04_trace_path is not None:
            self.e04_trace({"event": "dispatch", "hidden": self.e04_hidden,
                            "fused": self.e04_fused, "strategy": self.e04_step.kernel or "stock",
                            "planned_kernel": step.kernel, **asdict(self.e04_step)})
        return result

    def _model_forward(self, *args, **kwargs):
        replay = None
        if self.e04_trace_path is not None:
            context = get_forward_context()
            entries = getattr(self.model, "concrete_cudagraph_entries", {})
            entry = entries.get(context.batch_descriptor)
            if context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
                replay = {"event": "graph_replay", "fused": self.e04_fused,
                          "present": entry is not None and entry.cudagraph is not None,
                          **asdict(self.e04_step)}
        try:
            result = super()._model_forward(*args, **kwargs)
            if replay is not None:
                self.e04_trace(replay)
            return result
        finally:
            self.e04_step = None


class E04Worker(Worker):
    def init_device(self):
        # S17 3.2: the AR swap must precede CustomAllreduce construction (done inside init_device) and model loading.
        assert envs.VLLM_BATCH_INVARIANT, "E04 requires VLLM_BATCH_INVARIANT=1"
        ar_swap.install()
        return super().init_device()

    def _make_model_runner(self):
        if self.use_v2_model_runner:
            raise ValueError("start both E04 arms with VLLM_USE_V2_MODEL_RUNNER=0")
        return E04Runner(self.vllm_config, self.device)
