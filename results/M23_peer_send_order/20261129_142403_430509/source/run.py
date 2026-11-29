"""Prepare and execute the preregistered M23 eight-A100 comparison."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M20 = EXP.parent / "M20_single_pass_read"
M21 = EXP.parent / "M21_concurrent_decode"
spec = importlib.util.spec_from_file_location("m21_runner", M21 / "run.py")
m21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m21)
worker_spec = importlib.util.spec_from_file_location("m23_bench", EXP / "bench.py")
worker = importlib.util.module_from_spec(worker_spec)
worker_spec.loader.exec_module(worker)

SOURCES = {
    "controlled.cu": M20 / "kernels/controlled.cu",
    "bench_m20.py": M20 / "bench.py",
    "run_m20.py": M20 / "run.py",
    "analyze_m20.py": M20 / "analyze.py",
    "bench_m21.py": M21 / "bench.py",
    "run_m21.py": M21 / "run.py",
    "run.py": EXP / "run.py",
    "bench.py": EXP / "bench.py",
    "analyze.py": EXP / "analyze.py",
    "preregistration.md": EXP / "README.md",
    "requirements-vllm.txt": ROOT / "requirements-vllm.txt",
}


def build_configs():
    return [(name, "controlled.cu", [f"-DFUSED_HIDDEN={worker.HIDDEN}", f"-DREAD_STRIDE={stride}",
             f"-DFUSED_ROTATE_PEERS={rotate}", "-DM20_STAMPS=0"])
            for name, stride, rotate in worker.CONFIGS.values()]


def prepare(python, env, software):
    routes = worker.check_routes()
    work = Path(tempfile.mkdtemp(prefix="m23-prepare-", dir="/tmp"))
    m21.write_json(work / "route_check.json", routes)
    print(f"CPU peer-order check passed. CPU preparation output: {work}", flush=True)
    m21.build_extensions(python, work, env, software, configs=build_configs(), sources=SOURCES)


def measure(python, build, env, software):
    m21.verify_build(build, software, configs=build_configs(), sources=SOURCES)
    if json.loads((build / "route_check.json").read_text()) != worker.check_routes():
        raise RuntimeError("prepared peer-order check differs from current worker")
    inventory = m21.gpu_inventory()
    m21.require_idle(inventory)
    out = ROOT / "results" / EXP.name / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"Raw output: {out}", flush=True)
    completed, error = 0, ""
    try:
        for path in (build / "build.json", build / "route_check.json", *sorted(build.glob("build_*.json")),
                     *sorted(build.glob("build_*.log"))):
            shutil.copyfile(path, out / path.name)
        source = out / "source"
        source.mkdir()
        for name, original in SOURCES.items():
            shutil.copyfile(original, source / name)
        m21.write_json(out / "source_hashes.json", {str(original.relative_to(ROOT)): m21.sha256(source / name)
                                                   for name, original in SOURCES.items()})
        m21.write_json(out / "gpu_initial.json", inventory)
        m21.write_json(out / "environment.json", dict(
            software, started_utc=m21.utc_now(), hostname=socket.gethostname(),
            commit=m21.check_output(["git", "rev-parse", "HEAD"]).strip(),
            topology=m21.check_output(["nvidia-smi", "topo", "-m"]),
            nvlink=m21.check_output(["nvidia-smi", "nvlink", "--status"]),
            benchmark_env={key: env[key] for key in m21.ENV_KEYS if key in env},
        ))
        seeds = worker.launch_order()
        orders = {seed: [worker.cell_fields(*cell) for cell in worker.cell_order(seed)] for seed in seeds}
        commands = {seed: m21.launch_command(python, 240, source / "bench.py", "--seed", seed,
                    "--ext-root", build / "ext", "--out", out / f"launch_{seed:02d}.json") for seed in seeds}
        m21.write_json(out / "schedule.json", dict(seed=worker.LAUNCH_SEED, launch_order=seeds, orders=orders,
                                                  commands=commands))
        for seed in seeds:
            tag = f"launch_{seed:02d}"
            m21.execute(out, tag, commands[seed], inventory, env)
            data = json.loads((out / f"{tag}.json").read_text())
            if (data["complete"] is not True or data["error"] or data["seed"] != seed
                    or data["order"] != orders[seed] or len(data["rows"]) != len(orders[seed])):
                raise RuntimeError(f"{tag}: incomplete or inconsistent data")
            completed += 1
            print(f"Launch {completed}/{len(seeds)} complete", flush=True)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        m21.write_json(out / "status.json", dict(complete=completed == len(worker.SEEDS) and not error,
                       completed_launches=completed, error=error, ended_utc=m21.utc_now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv-vllm/bin/python")
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    python, cuda_home = args.python.absolute(), args.cuda_home.absolute()
    env = dict(os.environ, CUDA_HOME=str(cuda_home), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=m21.VISIBLE,
               PATH=f"{python.parent}:{cuda_home / 'bin'}:{os.environ.get('PATH', '')}", PYTHONDONTWRITEBYTECODE="1",
               MAX_JOBS="1", TORCH_CUDA_ARCH_LIST="8.0")
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
    software = m21.compatible_environment(python, cuda_home, cpu_env)
    if args.prepare:
        prepare(python, cpu_env, software)
    else:
        measure(python, args.prepared.absolute(), env, software)


if __name__ == "__main__":
    main()
