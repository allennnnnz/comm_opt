"""Prepare and run the preregistered wide-row A100 diagnosis."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import tempfile

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M20 = EXP.parent / "M20_single_pass_read"
M21 = EXP.parent / "M21_concurrent_decode"

spec = importlib.util.spec_from_file_location("m21_runner", M21 / "run.py")
m21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m21)

SOURCES = {
    "controlled.cu": M20 / "kernels/controlled.cu",
    "bench_m20.py": M20 / "bench.py",
    "run_m20.py": M20 / "run.py",
    "bench_m21.py": M21 / "bench.py",
    "run_m21.py": M21 / "run.py",
    "run.py": EXP / "run.py",
    "bench.py": EXP / "bench.py",
    "analyze.py": EXP / "analyze.py",
    "preregistration.md": EXP / "README.md",
    "light_prior.md": EXP / "light_prior.md",
}


def build_configs(stamp_level):
    for mode, stride in (("two", 512), ("one", 1024)):
        for stamped in (False, True):
            name = f"m22_{mode}{'_stamped' if stamped else ''}"
            yield name, ["-O3", "-gencode=arch=compute_80,code=sm_80", "-DFUSED_HIDDEN=8192",
                         f"-DREAD_STRIDE={stride}", f"-DM20_STAMPS={stamp_level if stamped else 0}"]


def prepare(python, env, software, stamp_level):
    work = Path(tempfile.mkdtemp(prefix="m22-prepare-", dir="/tmp"))
    print(f"CPU preparation output: {work}", flush=True)
    source = work / "controlled.cu"
    shutil.copyfile(SOURCES[source.name], source)

    def build(config):
        name, flags = config
        target = work / "ext" / name
        target.mkdir(parents=True)
        command = [str(python), "-c", m21.BUILD_CODE, name, str(source), str(target), *flags]
        m21.write_json(work / f"build_{name}.command.json", command)
        with (work / f"build_{name}.log").open("x") as log:
            subprocess.run(command, check=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        print(f"Compiled and loaded {name}", flush=True)
        return name, m21.sha256(target / f"{name}.so")

    with ThreadPoolExecutor(max_workers=2) as workers:
        extensions = dict(workers.map(build, build_configs(stamp_level)))
    m21.write_json(work / "build.json", dict(software=software, extensions=extensions, source=m21.sha256(source),
                                            stamp_level=stamp_level))


def verify_build(build, software):
    metadata = json.loads((build / "build.json").read_text())
    stamp_level = metadata.get("stamp_level", 1)
    extensions = {name: m21.sha256(build / "ext" / name / f"{name}.so")
                  for name, _ in build_configs(stamp_level)}
    if (metadata["software"] != software or metadata["source"] != m21.sha256(SOURCES["controlled.cu"])
            or metadata["extensions"] != extensions):
        raise RuntimeError("prepared software, extension binaries, or CUDA source differ from the build manifest")
    return stamp_level


def measure(python, build, env, software):
    worker_spec = importlib.util.spec_from_file_location("m22_bench", SOURCES["bench.py"])
    worker = importlib.util.module_from_spec(worker_spec)
    worker_spec.loader.exec_module(worker)

    stamp_level = verify_build(build, software)
    inventory = m21.gpu_inventory()
    m21.require_idle(inventory)
    out = ROOT / "results" / EXP.name / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"Raw output: {out}", flush=True)
    completed, error = 0, ""
    try:
        for path in (build / "build.json", *sorted(build.glob("build_*.json")), *sorted(build.glob("build_*.log"))):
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
        seeds = list(worker.SEEDS)
        random.Random(20261201).shuffle(seeds)
        orders = {seed: [worker.cell_fields(*cell) for cell in worker.cell_order(seed)] for seed in seeds}
        trace_args = ["--light"] if stamp_level == 2 else []
        commands = {seed: m21.launch_command(python, 240, source / "bench.py", "--seed", seed,
                    "--ext-root", build / "ext", "--out", out / f"launch_{seed:02d}.json", *trace_args) for seed in seeds}
        m21.write_json(out / "schedule.json", dict(seed=20261201, launch_order=seeds, orders=orders, commands=commands))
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
    parser.add_argument("--light", action="store_true", help="compile with low-overhead tracing during --prepare")
    args = parser.parse_args()
    python, cuda_home = args.python.absolute(), args.cuda_home.absolute()
    env = dict(os.environ, CUDA_HOME=str(cuda_home), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=m21.VISIBLE,
               PATH=f"{python.parent}:{cuda_home / 'bin'}:{os.environ.get('PATH', '')}", PYTHONDONTWRITEBYTECODE="1",
               MAX_JOBS="1", TORCH_CUDA_ARCH_LIST="8.0")
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
    software = m21.compatible_environment(python, cuda_home, cpu_env)
    if args.prepare:
        prepare(python, cpu_env, software, 2 if args.light else 1)
    else:
        if args.light:
            parser.error("--light is only used with --prepare")
        measure(python, args.prepared.absolute(), env, software)


if __name__ == "__main__":
    main()
