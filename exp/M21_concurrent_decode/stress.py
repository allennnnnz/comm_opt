"""Run one eight-rank BF16 stress test with a shared communication epoch."""

import argparse
import importlib.util
import json
import math
import os
import time
from pathlib import Path

WORLD, BLOCKS, MAXB = 8, 64, 128
TOKENS = (16, 32, 64)
INPUT_SETS, SEED = 4, 21
BATCH_CALLS = len(TOKENS) * INPUT_SETS
EPS, ERROR_LIMIT = 1e-6, 2 ** -5
TARGET_SECONDS, TARGET_CALLS, LIMIT_SECONDS = 60, 10_000, 180
GEMM_SIZE = 2048


def checkpoint(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as output:
        json.dump(payload, output, indent=1, allow_nan=False)
        output.write("\n")
    temporary.replace(path)


class Stress:
    def __init__(self, hidden, ext_root):
        import pynvml
        import torch
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.torch, self.dist, self.nvml = torch, dist, pynvml
        self.rank, self.hidden = int(os.environ["RANK"]), hidden
        if int(os.environ["WORLD_SIZE"]) != WORLD or int(os.environ["LOCAL_RANK"]) != self.rank:
            raise RuntimeError("M21 stress requires eight ranks on one host")
        if torch.cuda.device_count() != WORLD:
            raise RuntimeError("M21 stress requires exactly eight visible CUDA devices")
        self.device = torch.device("cuda", self.rank)
        torch.cuda.set_device(self.device)
        dist.init_process_group("nccl", device_id=self.device)
        self.cpu_group = dist.new_group(backend="gloo")

        name = f"m21_one_{hidden}"
        spec = importlib.util.spec_from_file_location(name, ext_root / name / f"{name}.so")
        extension = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(extension)
        self.call_kernel = extension.fused_ar_norm

        self.gpr = math.ceil(hidden / (4 * 15 * 4))
        max_tokens = max(TOKENS)
        self.x_buf = symm_mem.empty(max_tokens * hidden, dtype=torch.bfloat16, device=self.device)
        land = symm_mem.empty(2 * max_tokens * self.gpr * 64, dtype=torch.int64, device=self.device)
        flags = symm_mem.empty(MAXB * WORLD, dtype=torch.int32, device=self.device)
        self.buffers = (self.x_buf, land, flags)
        self.handles = [symm_mem.rendezvous(buf, group=dist.group.WORLD) for buf in self.buffers]
        self.ptrs = [list(handle.buffer_ptrs) for handle in self.handles]
        self.counter = torch.zeros(MAXB, dtype=torch.int64, device=self.device)
        land.zero_()
        flags.zero_()
        self.gamma = (1 + 0.1 * torch.randn(hidden, generator=torch.Generator().manual_seed(SEED))).to(
            device=self.device, dtype=torch.bfloat16
        )
        self.residuals = {nt: torch.empty_like(self.x_buf[:nt * hidden]).view(nt, hidden) for nt in TOKENS}
        self.outputs = {nt: torch.empty_like(residual) for nt, residual in self.residuals.items()}
        self.decisions = torch.zeros((BATCH_CALLS, WORLD), dtype=torch.int32)
        self.action = torch.zeros(1, dtype=torch.int32)
        self.gemm_stream = torch.cuda.Stream()
        gemm_rng = torch.Generator(device=self.device).manual_seed(SEED + self.rank)
        self.gemm_inputs = tuple(torch.randn(GEMM_SIZE, GEMM_SIZE, device=self.device,
                                             dtype=torch.bfloat16, generator=gemm_rng) for _ in range(2))
        self.gemm_out = torch.empty_like(self.gemm_inputs[0])
        self.gemm_done = torch.cuda.Event()
        self.gemm_submitted = self.gemm_completed = 0
        if self.rank == 0:
            pynvml.nvmlInit()
            self.gpu_handles = [pynvml.nvmlDeviceGetHandleByIndex(rank) for rank in range(WORLD)]
        torch.cuda.synchronize()
        dist.barrier(group=self.cpu_group)

    def gather(self, value):
        received = [None] * WORLD
        self.dist.all_gather_object(received, value, group=self.cpu_group)
        return received

    def clocks(self):
        nv = self.nvml
        return [
            dict(sm_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                 mem_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM),
                 temp_c=nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
                 pstate=nv.nvmlDeviceGetPerformanceState(handle))
            for handle in self.gpu_handles
        ]

    def submit_gemm(self):
        # Allow at most one GEMM in flight so work cannot accumulate at exit.
        if self.gemm_submitted != self.gemm_completed:
            if not self.gemm_done.query():
                return
            self.gemm_completed += 1
        with self.torch.cuda.stream(self.gemm_stream):
            self.torch.mm(*self.gemm_inputs, out=self.gemm_out)
            self.gemm_done.record()
        self.gemm_submitted += 1

    def finish_gemm(self):
        if self.gemm_submitted != self.gemm_completed:
            self.gemm_done.synchronize()
            self.gemm_completed += 1

    def call(self, nt, x, residual):
        self.x_buf[:nt * self.hidden].copy_(x.view(-1))
        res = self.residuals[nt]
        res.copy_(residual)
        out = self.outputs[nt]
        out.fill_(float("nan"))
        rows_per_rank = nt // WORLD
        # Keep the actual landing pointers fixed across token counts. The start
        # handshake for the next call requires peer entry after its previous kernel.
        self.call_kernel(*self.ptrs, self.counter, res, self.gamma, out, self.rank,
                         nt, self.hidden, EPS, BLOCKS, rows_per_rank, self.gpr)
        begin = self.rank * rows_per_rank
        return out, res[begin:begin + rows_per_rank]

    def calibrate(self, payload, path):
        torch = self.torch
        cases = {}
        for variant in range(INPUT_SETS):
            for nt in TOKENS:
                seed = SEED * 1_000_000 + variant * 100_000 + nt * 1024
                gx = torch.Generator(device=self.device).manual_seed(seed + self.rank + 1)
                gr = torch.Generator(device=self.device).manual_seed(seed + 99)
                x = torch.randn(nt, self.hidden, device=self.device, generator=gx).to(torch.bfloat16)
                residual = torch.randn(nt, self.hidden, device=self.device, generator=gr).to(torch.bfloat16)
                total = x.float()
                self.dist.all_reduce(total)
                ref_residual = total + residual.float()
                ref_out = ref_residual * torch.rsqrt(ref_residual.square().mean(-1, keepdim=True) + EPS)
                ref_out = ref_out * self.gamma.float()
                rows_per_rank = nt // WORLD
                begin = self.rank * rows_per_rank
                ref_residual = ref_residual[begin:begin + rows_per_rank]
                out, res = self.call(nt, x, residual)
                errors = {}
                for name, actual, expected in (("output", out, ref_out), ("residual", res, ref_residual)):
                    error = float((actual.float() - expected).abs().max() / expected.abs().max())
                    errors[name] = error if math.isfinite(error) else None
                all_errors = self.gather(errors)
                payload["calibration"].append(dict(tokens=nt, variant=variant, per_rank_error=all_errors))
                failed = [
                    int(any(value is None or value > ERROR_LIMIT for value in error.values()))
                    for error in all_errors
                ]
                if any(failed):
                    payload.update(status="incorrect", error="FP32 calibration failed", rank_errors=failed,
                                   failure=dict(tokens=nt, variant=variant, phase="calibration"))
                    return None
                # Exact repeat checks use the BF16 kernel outputs validated against FP32 above.
                cases[nt, variant] = x, residual, out.clone(), res.clone()
                if self.rank == 0:
                    checkpoint(path, payload)
        return cases

    def snapshot(self, payload, phase, elapsed):
        gemm_counts = self.gather((self.gemm_submitted, self.gemm_completed))
        payload["gemm_submitted"] = [item[0] for item in gemm_counts]
        payload["gemm_completed"] = [item[1] for item in gemm_counts]
        payload["elapsed_s"] = elapsed
        if self.rank == 0:
            payload["clocks"].setdefault(phase, []).append(dict(elapsed_s=elapsed, ranks=self.clocks()))

    def run(self, payload, path):
        torch = self.torch
        payload["status"] = "calibrating"
        if self.rank == 0:
            checkpoint(path, payload)
        cases = self.calibrate(payload, path)
        if cases is None:
            return
        self.snapshot(payload, "start", 0.0)
        if self.rank == 0:
            payload["status"] = "running"
            checkpoint(path, payload)
        self.dist.barrier(group=self.cpu_group)
        start = time.monotonic()
        next_snapshot = 1.0

        local_failure = None
        while True:
            first = payload["attempted_calls"]
            self.decisions.zero_()
            for index in range(BATCH_CALLS):
                call_index = first + index
                nt = TOKENS[call_index % len(TOKENS)]
                variant = (call_index // len(TOKENS)) % INPUT_SETS
                x, residual, expected_out, expected_res = cases[nt, variant]
                epoch = len(cases) + call_index + 1
                self.submit_gemm()
                out, res = self.call(nt, x, residual)
                error_flags = (
                    int(not torch.equal(out, expected_out))
                    | (int(not torch.equal(res, expected_res)) << 1)
                    | (int(self.counter[:2].tolist() != [epoch, 0]) << 2)
                )
                self.decisions[index, self.rank] = error_flags
                if error_flags and local_failure is None:
                    local_failure = dict(rank=self.rank, tokens=nt, variant=variant, epoch=epoch,
                                         output=bool(error_flags & 1), residual=bool(error_flags & 2),
                                         counter=bool(error_flags & 4))
                    # Preserve the first observed mismatch if a later call hangs.
                    failure_path = path.with_name(f"{path.stem}.rank{self.rank}.failure.json")
                    with failure_path.open("x") as output:
                        json.dump(local_failure, output)
                        output.write("\n")

            # Coordinate only at batch boundaries so ranks can progress independently
            # through the shared buffers and epochs within each batch.
            self.dist.all_reduce(self.decisions, op=self.dist.ReduceOp.MAX, group=self.cpu_group)
            payload["attempted_calls"] += BATCH_CALLS
            for index, errors in enumerate(self.decisions.tolist()):
                call_index = first + index
                nt = TOKENS[call_index % len(TOKENS)]
                variant = (call_index // len(TOKENS)) % INPUT_SETS
                epoch = len(cases) + call_index + 1
                if any(errors):
                    for rank, error in enumerate(errors):
                        payload["rank_errors"][rank] += int(bool(error))
                    if payload["failure"] is None:
                        payload.update(status="incorrect", error="Per-call verification failed",
                                       failure=dict(phase="stress", tokens=nt, variant=variant, epoch=epoch,
                                                    output_ranks=[rank for rank, flag in enumerate(errors) if flag & 1],
                                                    residual_ranks=[rank for rank, flag in enumerate(errors) if flag & 2],
                                                    counter_ranks=[rank for rank, flag in enumerate(errors) if flag & 4]))
                else:
                    payload["calls"] += 1
                    payload["counts"][str(nt)] += 1
            if payload["status"] == "incorrect":
                break

            if self.rank == 0:
                elapsed = time.monotonic() - start
                self.action.zero_()
                if elapsed >= LIMIT_SECONDS or (elapsed >= TARGET_SECONDS and payload["calls"] >= TARGET_CALLS):
                    self.action[0] = 2
                elif elapsed >= next_snapshot:
                    self.action[0] = 1
            self.dist.broadcast(self.action, src=0, group=self.cpu_group)
            action = int(self.action.item())
            if action == 2:
                break
            if action == 1:
                elapsed = time.monotonic() - start
                self.snapshot(payload, "periodic", elapsed)
                next_snapshot = elapsed + 1
                if self.rank == 0:
                    checkpoint(path, payload)

        elapsed = time.monotonic() - start
        if self.rank == 0:
            payload["elapsed_s"] = elapsed
            checkpoint(path, payload)
        self.finish_gemm()
        self.snapshot(payload, "finish", elapsed)
        if payload["status"] == "incorrect":
            return
        if (TARGET_SECONDS <= elapsed <= LIMIT_SECONDS and payload["calls"] >= TARGET_CALLS
                and all(payload["counts"].values()) and all(payload["gemm_completed"])):
            payload.update(status="complete", complete=True)
        else:
            payload.update(status="incomplete", error="Stress coverage or time limit was not met")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, choices=(5120, 8192), required=True)
    parser.add_argument("--ext-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    payload = dict(hidden=args.hidden, dtype="bfloat16", seed=SEED, status="initializing", complete=False,
                   error="", calls=0, attempted_calls=0, counts={str(nt): 0 for nt in TOKENS}, rank_errors=[0] * WORLD,
                   elapsed_s=0.0, gemm_submitted=[0] * WORLD, gemm_completed=[0] * WORLD,
                   clocks={}, calibration=[], failure=None, target_calls=TARGET_CALLS,
                   target_seconds=TARGET_SECONDS, limit_seconds=LIMIT_SECONDS, input_sets=INPUT_SETS,
                   gemm_size=GEMM_SIZE, batch_calls=BATCH_CALLS, eps=EPS, error_limit=ERROR_LIMIT)
    if rank == 0:
        with args.out.open("x") as output:
            json.dump(payload, output, indent=1, allow_nan=False)
            output.write("\n")
    try:
        stress = Stress(args.hidden, args.ext_root)
        stress.run(payload, args.out)
        stress.dist.destroy_process_group()
    except Exception as exc:
        if payload["status"] != "incorrect":
            payload.update(complete=False, status="environment_error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if rank == 0:
            checkpoint(args.out, payload)
    return 0 if payload["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
