"""S17 step 0 item 3: is vLLM 0.33.0 AWQ-Marlin GEMM batch-invariant?
Run: CUDA_VISIBLE_DEVICES=0 VLLM_BATCH_INVARIANT=1 .venv-vllm/bin/python <this file>
Goes through AutoAWQMarlinLinearMethod (create_weights -> process_weights_after_loading -> apply),
i.e. vLLM's own AWQ->Marlin repack and MarlinLinearKernel.apply_weights.
Shapes = Qwen2.5-32B-AWQ per TP=8 rank (hidden 5120, inter 27648, 40 q heads, 8 kv heads, hd 128, group 128).
"""
import json, os, sys, torch
os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig, AutoAWQMarlinLinearMethod

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
_vc = VllmConfig()
_ctx = set_current_vllm_config(_vc); _ctx.__enter__()
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29571")
init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://", backend="nccl")
initialize_model_parallel(1, 1)  # TP group of size 1 only so parameter classes can be built; shapes are given per-rank explicitly

SHAPES = {  # name: (in_per_rank, out_per_rank)
    "qkv": (5120, 896), "o_proj": (640, 5120), "gate_up": (5120, 6912), "down": (3456, 5120)}
MS = [2, 4, 8, 16, 32, 48, 63, 64]
N_FILL = 5  # different random filler contents per (M, position)
dev = "cuda:0"
torch.manual_seed(0)
cfg = AutoAWQConfig(weight_bits=4, group_size=128, zero_point=True, lm_head_quantized=False)
out = {"vllm_env_BI": os.environ["VLLM_BATCH_INVARIANT"], "results": {}}
for name, (K, N) in SHAPES.items():
    m = AutoAWQMarlinLinearMethod(cfg)
    layer = torch.nn.Module()
    m.create_weights(layer, K, [N], K, N, torch.float16, weight_loader=None)
    g = torch.Generator(device=dev).manual_seed(123)
    for pn in ("qweight", "qzeros"):
        p = getattr(layer, pn)
        p.data = torch.randint(-2**31, 2**31 - 1, p.data.shape, dtype=torch.int32, device=dev, generator=g)
    layer.scales.data = (torch.rand(layer.scales.data.shape, device=dev, generator=g) * 0.02 + 0.005).half()
    m.process_weights_after_loading(layer)
    row = torch.randn(1, K, device=dev, generator=g).half()
    ref = m.apply(layer, row).clone()
    res = {}
    for M in MS:
        positions = sorted({0, 1, M // 2, M - 1})
        for pos in positions:
            same = True
            for f in range(N_FILL):
                x = torch.randn(M, K, device=dev, generator=g).half()
                x[pos] = row[0]
                y = m.apply(layer, x)
                same &= bool(torch.equal(y[pos], ref[0]))
            res[f"M={M},pos={pos}"] = same
    res["M=1,repeat"] = bool(torch.equal(m.apply(layer, row), ref))
    out["results"][name] = res
    print(name, res, flush=True)
os.makedirs("figures/E04_B_batch_invariant/step0", exist_ok=True)
json.dump(out, open("figures/E04_B_batch_invariant/step0/marlin_bi.json", "w"), indent=1)
