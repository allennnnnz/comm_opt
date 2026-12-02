"""Preallocated symmetric storage and optional per-operation stock checks."""

import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import _symmetric_memory as symm_mem
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce

from .dispatch import KERNELS, MAX_TOKENS


def filesha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_libraries(build, hidden):
    manifest = json.loads((build / "manifest.json").read_text())
    if manifest["implementation"] != "vllm_0_33_tp8_ar_and_rms_rounding":
        raise RuntimeError("unexpected M25 arithmetic or storage revision")
    functions = {}
    for key, (width, stride, rotated) in KERNELS.items():
        if width != hidden:
            continue
        info = manifest["libraries"][key]
        flags = [f"-DFUSED_HIDDEN={width}", f"-DREAD_STRIDE={stride}", f"-DFUSED_ROTATE_PEERS={rotated}"]
        if not set(flags).issubset(info["flags"]):
            raise RuntimeError(f"wrong build flags for {key}")
        file = build / info["path"]
        if filesha(file) != info["sha256"]:
            raise RuntimeError(f"compiled M25 kernel checksum mismatch: {file}")
        spec = importlib.util.spec_from_file_location(info["name"], file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        functions[key] = module.fused_ar_norm
    return functions


class FusedStorage:
    def __init__(self, hidden, dtype, device, tp, build: Path | None, verify, trace):
        self.hidden, self.dtype, self.tp = hidden, dtype, tp
        self.verify = verify
        self.trace = trace
        self.rank = tp.rank_in_group
        self.blocks = 64
        self.gpr = (hidden + 239) // 240
        self.slot_rows = (MAX_TOKENS + tp.world_size - 1) // tp.world_size
        self.functions = load_libraries(build, hidden) if build is not None else {}
        self.x = symm_mem.empty(MAX_TOKENS, hidden, dtype=dtype, device=device)
        self.land = symm_mem.empty(2 * tp.world_size * self.slot_rows * self.gpr * 64,
                                  dtype=torch.int64, device=device)
        self.flags = symm_mem.empty(self.blocks * tp.world_size, dtype=torch.int32, device=device)
        self.handles = [symm_mem.rendezvous(buf, tp.device_group) for buf in (self.x, self.land, self.flags)]
        self.ptrs = [list(handle.buffer_ptrs) for handle in self.handles]
        self.epoch = torch.zeros(2, dtype=torch.int64, device=device)
        self.land.zero_()
        self.flags.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=tp.cpu_group)

    def __call__(self, partial, residual, norm, route, layer, location):
        t, h = partial.shape
        if (h != self.hidden or t > MAX_TOKENS or partial.dtype != self.dtype
                or residual.shape != partial.shape or residual.dtype != self.dtype
                or not residual.is_contiguous() or norm.weight.dtype != self.dtype
                or not norm.weight.is_contiguous() or norm.variance_size_override is not None
                or residual.data_ptr() % 16 or norm.weight.data_ptr() % 16
                or t < 1 or partial.device != self.x.device or residual.device != self.x.device
                or norm.weight.device != self.x.device):
            raise RuntimeError("unexpected tensor shape, dtype or layout on M25 fused path")
        rows = (t + self.tp.world_size - 1) // self.tp.world_size
        begin = self.rank * rows
        end = min(begin + rows, t)
        if self.verify:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("M25 stock verification is eager only")
            # Each rank's own rows are valid from the previous fused operation.
            reference_x = tensor_model_parallel_all_reduce(partial)[begin:end].contiguous()
            if begin < end:
                reference_y, reference_residual = norm(reference_x, residual[begin:end].clone())
            else:
                reference_y = reference_residual = reference_x
        self.x[:t].copy_(partial)
        out = torch.empty((t, h), dtype=self.dtype, device=partial.device)
        self.functions[route](*self.ptrs, self.epoch, residual, norm.weight, out,
                              self.rank, t, h, norm.variance_epsilon, self.blocks,
                              rows, self.gpr, self.slot_rows)
        if self.verify:
            padded = torch.zeros((rows, h), dtype=self.dtype, device=partial.device)
            padded[:reference_y.shape[0]].copy_(reference_y)
            global_y = torch.empty((rows * self.tp.world_size, h), dtype=self.dtype, device=partial.device)
            dist.all_gather_into_tensor(global_y, padded, group=self.tp.device_group)
            metrics = dict(hidden=error(out, global_y[:t]),
                           residual=error(residual[begin:end], reference_residual))
            self.trace({"event": "op_verify", "layer": layer, "location": location,
                        "rank": self.rank, "route": route, "rows": t, **metrics})
            invalid = any(not item["finite"] or item["relative_max"] > 2**-5 for item in metrics.values())
            failed = torch.tensor(int(invalid), dtype=torch.int32, device=partial.device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.tp.device_group)
            if int(failed):
                raise RuntimeError(f"M25 operator differs from stock at {layer=} {location=}")
        return out


def error(actual, expected):
    if not actual.numel():
        return {"absolute_max": 0., "relative_max": 0., "bitwise": True, "finite": True}
    a, b = actual.float(), expected.float()
    if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
        return {"absolute_max": None, "relative_max": None, "bitwise": False, "finite": False}
    absolute = float((a - b).abs().max())
    return {"absolute_max": absolute, "relative_max": absolute / max(float(b.abs().max()), 1e-12),
            "bitwise": bool(torch.equal(actual.view(torch.int16), expected.view(torch.int16))), "finite": True}
