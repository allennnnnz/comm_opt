"""Build and run the preregistered eight-A100 M21 comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M20 = EXP.parent / "M20_single_pass_read"
sys.path.insert(0, str(M20))
from run import (  # noqa: E402
    BUILD_CODE, VISIBLE, WORLD, check_output, compatible_environment, gpu_inventory, require_idle, utc_now, write_json,
)
sys.path.pop(0)

WIDTHS = (5120, 8192)
LAUNCHES = 12
LAUNCH_SEED = 20261130
ENV_KEYS = (
    "CUDA_DEVICE_ORDER", "CUDA_HOME", "CUDA_LAUNCH_BLOCKING", "CUDA_MODULE_LOADING", "CUDA_VISIBLE_DEVICES",
    "NCCL_ALGO", "NCCL_PROTO", "NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE", "OMP_NUM_THREADS",
    "TORCH_CUDA_ARCH_LIST", "VLLM_SKIP_P2P_CHECK",
)
SOURCES = {
    "v0.cu": ROOT / "exp/M18_incremental/kernels/v0.cu",
    "controlled.cu": M20 / "kernels/controlled.cu",
    "bench_m20.py": M20 / "bench.py",
    "run_m20.py": M20 / "run.py",
    "bench.py": EXP / "bench.py",
    "stress.py": EXP / "stress.py",
    "run.py": EXP / "run.py",
    "analyze.py": EXP / "analyze.py",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_config():
    yield "m21_v0", "v0.cu", []
    for width in WIDTHS:
        for mode, stride in (("two", 512), ("one", width // 8)):
            yield f"m21_{mode}_{width}", "controlled.cu", [f"-DFUSED_HIDDEN={width}", f"-DREAD_STRIDE={stride}"]


def build_extensions(python, work, env, software, *, configs=None, sources=None):
    work.mkdir(exist_ok=True)
    configs = list(build_config() if configs is None else configs)
    sources = SOURCES if sources is None else sources
    source_dir = work / "source"
    source_dir.mkdir()
    for source in sorted({source for _, source, _ in configs}):
        shutil.copyfile(sources[source], source_dir / source)

    def build(config):
        name, source, defines = config
        target = work / "ext" / name
        target.mkdir(parents=True)
        flags = ["-O3", "-gencode=arch=compute_80,code=sm_80", *defines]
        command = [str(python), "-c", BUILD_CODE, name, str(source_dir / source), str(target), *flags]
        write_json(work / f"build_{name}.command.json", command)
        with (work / f"build_{name}.log").open("x") as log:
            subprocess.run(command, check=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        print(f"Compiled and loaded {name}", flush=True)
        return name, sha256(target / f"{name}.so")

    with ThreadPoolExecutor(max_workers=2) as workers:
        extensions = dict(workers.map(build, configs))
    metadata = dict(
        software=software, extensions=extensions,
        sources={path.name: sha256(path) for path in sorted(source_dir.iterdir())},
    )
    write_json(work / "build.json", metadata)


def verify_build(work, software, *, configs=None, sources=None):
    metadata = json.loads((work / "build.json").read_text())
    if metadata["software"] != software:
        raise RuntimeError("the prepared build used a different software environment")
    configs = list(build_config() if configs is None else configs)
    sources = SOURCES if sources is None else sources
    current_sources = {source: sha256(sources[source]) for _, source, _ in configs}
    if metadata["sources"] != current_sources:
        raise RuntimeError("the prepared build used different CUDA source files")
    current_extensions = {name: sha256(work / "ext" / name / f"{name}.so") for name, _, _ in configs}
    if metadata["extensions"] != current_extensions:
        raise RuntimeError("the prepared extension files differ from their build manifest")


def benchmark_module():
    spec = importlib.util.spec_from_file_location("m21_bench", SOURCES["bench.py"])
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    return benchmark


def launch_command(python, timeout, worker, *args):
    return ["timeout", "--kill-after=10", str(timeout), str(python), "-m", "torch.distributed.run",
            "--standalone", "--nproc-per-node", str(WORLD), str(worker), *map(str, args)]


def execute(out, tag, command, expected_inventory, env):
    def checked_inventory():
        actual = gpu_inventory()
        expected = [(gpu["uuid"], gpu["driver_version"]) for gpu in expected_inventory]
        if [(gpu["uuid"], gpu["driver_version"]) for gpu in actual] != expected:
            raise RuntimeError(f"{tag}: GPU identities or drivers changed")
        return actual

    before = checked_inventory()
    write_json(out / f"{tag}.gpu_before.json", before)
    started = utc_now()
    clock = time.monotonic()
    with (out / f"{tag}.log").open("x") as log:
        require_idle(before)
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    write_json(out / f"{tag}.execution.json", dict(started_utc=started, seconds=time.monotonic() - clock,
                                                    rc=result.returncode))
    after = checked_inventory()
    write_json(out / f"{tag}.gpu_after.json", after)
    require_idle(after)
    if result.returncode:
        raise RuntimeError(f"{tag} exited {result.returncode}; inspect the saved log")


def measure(python, build, out, env, inventory, software, benchmark):
    completed = 0
    stress_completed = []
    error = ""
    try:
        for source in ("build.json", *[p.name for p in sorted(build.glob("build_*.json"))],
                       *[p.name for p in sorted(build.glob("build_*.log"))]):
            shutil.copyfile(build / source, out / source)
        source_dir = out / "source"
        source_dir.mkdir()
        for name, original in SOURCES.items():
            shutil.copyfile(original, source_dir / name)
        write_json(out / "source_hashes.json", {str(original.relative_to(ROOT)): sha256(source_dir / name)
                                                for name, original in SOURCES.items()})
        write_json(out / "gpu_initial.json", inventory)
        write_json(out / "environment.json", dict(
            software, started_utc=utc_now(), hostname=socket.gethostname(),
            commit=check_output(["git", "rev-parse", "HEAD"]).strip(),
            topology=check_output(["nvidia-smi", "topo", "-m"]),
            nvlink=check_output(["nvidia-smi", "nvlink", "--status"]),
            benchmark_env={key: env[key] for key in ENV_KEYS if key in env},
        ))
        seeds = list(range(LAUNCHES))
        random.Random(LAUNCH_SEED).shuffle(seeds)
        ext_root = build / "ext"
        benchmark_orders = {seed: [benchmark.cell_fields(*cell) for cell in benchmark.cell_order(seed)]
                            for seed in seeds}
        timings = {
            seed: launch_command(python, 600, source_dir / "bench.py", "--seed", seed, "--ext-root", ext_root,
                                 "--out", out / f"launch_{seed:02d}.json")
            for seed in seeds
        }
        stresses = {
            width: launch_command(python, 240, source_dir / "stress.py", "--hidden", width, "--ext-root", ext_root,
                                  "--out", out / f"stress_{width}.json")
            for width in WIDTHS
        }
        write_json(out / "schedule.json", dict(seed=LAUNCH_SEED, launch_order=seeds, benchmark_orders=benchmark_orders,
                                               timings=timings, stresses=stresses))
        for seed, command in timings.items():
            tag = f"launch_{seed:02d}"
            execute(out, tag, command, inventory, env)
            data = json.loads((out / f"{tag}.json").read_text())
            if (data["complete"] is not True or data["error"] or data["args"]["seed"] != seed
                    or data["order"] != benchmark_orders[seed] or len(data["rows"]) != 48):
                raise RuntimeError(f"{tag}: incomplete or inconsistent data")
            completed += 1
            print(f"Performance launch {completed}/{LAUNCHES} complete", flush=True)
        for width, command in stresses.items():
            tag = f"stress_{width}"
            execute(out, tag, command, inventory, env)
            data = json.loads((out / f"{tag}.json").read_text())
            if data["complete"] is not True or data["error"] or data["hidden"] != width:
                raise RuntimeError(f"{tag}: did not complete validation")
            stress_completed.append(width)
            print(f"Stress validation for width {width} complete", flush=True)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(out / "status.json", dict(
            complete=completed == LAUNCHES and len(stress_completed) == len(WIDTHS) and not error,
            benchmark_complete=completed == LAUNCHES, completed_launches=completed,
            completed_stress_widths=stress_completed, error=error, ended_utc=utc_now(),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv-vllm/bin/python")
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="compile in /tmp with CUDA devices hidden")
    mode.add_argument("--prepared", type=Path, help="run using the verified output of --prepare")
    options = parser.parse_args()
    python, cuda_home = options.python.absolute(), options.cuda_home.absolute()
    env = dict(os.environ)
    env.update(CUDA_HOME=str(cuda_home), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=VISIBLE,
               PATH=f"{python.parent}:{cuda_home / 'bin'}:{os.environ.get('PATH', '')}",
               TORCH_CUDA_ARCH_LIST="8.0", PYTHONDONTWRITEBYTECODE="1", MAX_JOBS="1")
    build_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    software = compatible_environment(python, cuda_home, build_env)
    if options.prepare:
        work = Path(tempfile.mkdtemp(prefix="m21-prepare-", dir="/tmp"))
        print(f"CPU preparation output: {work}", flush=True)
        build_extensions(python, work, build_env, software)
        return

    build = options.prepared.absolute()
    verify_build(build, software)
    benchmark = benchmark_module()
    inventory = gpu_inventory()
    require_idle(inventory)
    out = ROOT / "results" / EXP.name / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Raw output: {out}", flush=True)
    measure(python, build, out, env, inventory, software, benchmark)


if __name__ == "__main__":
    main()
