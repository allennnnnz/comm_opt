"""Validation-only engine step admission and post-reorder worker evidence."""

from collections import defaultdict
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from commopt_m25.worker import M25Runner, M25Worker


def external_id(internal, registered):
    if internal in registered:
        return internal
    name = internal.rsplit("-", 1)[0]
    return name if name in registered else None


def request_rows(ids, counts, computed, prompt, boundaries, discard):
    rows = []
    for i, (req, n, start, p, skip) in enumerate(zip(ids, counts, computed, prompt, discard, strict=True)):
        n, start, p = int(n), int(start), int(p)
        row_start, row_end = int(boundaries[i]), int(boundaries[i + 1])
        if n <= 0 or n != row_end - row_start or start < 0:
            raise ValueError("worker query boundaries differ from actual request counts")
        prefill = min(n, max(0, p - start))
        rows.append(dict(request=req, row=[row_start, row_end], computed=start, prompt=p,
                         scheduled=n, prefill=prefill, decode=n - prefill, emits=not bool(skip)))
    return rows


def configuration():
    return json.loads(Path(os.environ["COMMOPT_M26_INPUT"]).read_text())


class ControlledScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.m26 = configuration()
        self.m26_admit = self.m26["steps"]
        self.m26_pending = defaultdict(dict)
        self.m26_received = set()
        self.m26_step = 0

    def add_request(self, request):
        name = external_id(request.request_id, self.m26_admit)
        if name is None:
            return super().add_request(request)
        if name in self.m26_received:
            raise RuntimeError(f"duplicate M26 request {name}")
        self.m26_received.add(name)
        self.m26_pending[self.m26_admit[name]][name] = request
        if len(self.m26_received) == len(self.m26_admit):
            self.release(0)

    def release(self, step):
        requests = self.m26_pending.pop(step, {})
        if requests:
            names = sorted(requests)
            for name in names:
                super().add_request(requests[name])
            with (Path(self.m26["output"]) / "admissions.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(step=step, requests=names), separators=(",", ":")) + "\n")

    def schedule(self, throttle_prefills=False):
        if len(self.m26_received) == len(self.m26_admit):
            self.release(self.m26_step)
        output = super().schedule(throttle_prefills)
        if len(self.m26_received) == len(self.m26_admit) and output.total_num_scheduled_tokens:
            self.m26_step += 1
        return output


class M26Runner(M25Runner):
    def __init__(self, config, device):
        super().__init__(config, device)
        self.m26 = configuration()
        self.m26_ids = {r["request_id"] for r in self.m26["case"]["inputs"]}
        self.m26_trace = []
        self.m26_rows = None
        self.m26_cursor = 0
        total = len(self.m26_ids) * (128 + 32)
        if self.m25_rank == 0:
            self.m26_tokens = torch.empty(total, dtype=self.input_ids.gpu.dtype, device="cpu", pin_memory=True)
            self.m26_positions = torch.empty(total, dtype=self.positions.dtype, device="cpu", pin_memory=True)

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        result = super()._prepare_inputs(scheduler_output, num_scheduled_tokens)
        self.m26_rows = None
        internal = self.input_batch.req_ids
        ids = [external_id(req, self.m26_ids) for req in internal]
        if any(ids):
            if not all(ids) or self.speculative_config is not None or self.uses_mrope:
                raise RuntimeError("M26 needs only the pinned non-speculative text requests in a measured batch")
            n = len(ids)
            rows = request_rows(ids, num_scheduled_tokens, self.input_batch.num_computed_tokens_cpu[:n],
                                self.input_batch.num_prompt_tokens_cpu_tensor[:n].tolist(),
                                self.query_start_loc.np[:n + 1], self.discard_request_mask.np[:n])
            self.m26_rows = rows, dict(zip(ids, internal, strict=True))
        return result

    def _model_forward(self, *args, **kwargs):
        measured = self.m26_rows
        self.m26_rows = None
        entry = None
        if measured is not None:
            rows, aliases = measured
            context = get_forward_context()
            desc = context.batch_descriptor
            step = self.m25_step
            captured = getattr(self.model, "concrete_cudagraph_entries", {}).get(desc)
            entry = dict(step=len(self.m26_trace), rows=rows, aliases=aliases, dispatch=asdict(step),
                         graph_key=asdict(desc) if is_dataclass(desc) else None,
                         graph_present=(captured is not None and captured.cudagraph is not None)
                         if context.cudagraph_runtime_mode == CUDAGraphMode.FULL else None)
            if self.m25_rank == 0:
                end = self.m26_cursor + step.effective
                if end > self.m26_tokens.numel():
                    raise RuntimeError("M26 request tokens exceeded the fixed trace budget")
                self.m26_tokens[self.m26_cursor:end].copy_(kwargs["input_ids"][:step.effective], non_blocking=True)
                self.m26_positions[self.m26_cursor:end].copy_(kwargs["positions"][:step.effective], non_blocking=True)
                entry["capture_slice"] = [self.m26_cursor, end]
                self.m26_cursor = end
        result = super()._model_forward(*args, **kwargs)
        if entry is not None:
            self.m26_trace.append(entry)
        return result

    def dump(self):
        torch.cuda.synchronize(self.device)
        trace = Path(self.m26["output"]) / f"rank-{self.m25_rank}.jsonl"
        with trace.open("x") as stream:
            for event in self.m26_trace:
                if self.m25_rank == 0:
                    begin, end = event.pop("capture_slice")
                    event["input_ids"] = self.m26_tokens[begin:end].tolist()
                    event["positions"] = self.m26_positions[begin:end].tolist()
                stream.write(json.dumps(event, separators=(",", ":")) + "\n")
        return len(self.m26_trace)


class M26Worker(M25Worker):
    def _make_model_runner(self):
        if self.use_v2_model_runner:
            raise ValueError("M26 requires MRV1, matching M25")
        return M26Runner(self.vllm_config, self.device)

    def m26_dump(self):
        return self.model_runner.dump()
