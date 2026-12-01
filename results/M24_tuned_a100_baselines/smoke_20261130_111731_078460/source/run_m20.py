"""Prepare or run the 12 independent M20 launches on an idle eight-A100 host."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from bench import EXPECTED_SM_MHZ, IMPLS, MODULES, TOKENS, WORLD, cell_order

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
ORIGINAL = ROOT / "exp/M18_incremental/kernels/v0.cu"
CONTROLLED = EXP / "kernels/controlled.cu"
LAUNCH_SEED = 20261129
LAUNCHES = 12
VISIBLE = ",".join(map(str, range(WORLD)))
PACKAGES = ("torch", "vllm", "nvidia-ml-py", "nvidia-nccl-cu13", "ninja")
GPU_FIELDS = (
    "index", "name", "uuid", "pci.bus_id", "driver_version", "clocks.sm", "clocks.max.sm",
    "clocks.mem", "temperature.gpu", "pstate", "pcie.link.gen.max", "pcie.link.width.max", "mig.mode.current",
)
BUILD_CODE = """
import sys
from torch.utils.cpp_extension import load
name, source, out, *flags = sys.argv[1:]
load(name=name, sources=[source], build_directory=out, extra_cuda_cflags=flags, verbose=True)
"""
PACKAGE_CODE = """
import importlib.metadata as md
import json
import sys
import torch
print(json.dumps(dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                      nccl=torch.cuda.nccl.version(), packages={name: md.version(name) for name in sys.argv[1:]})))
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def check_output(command, env=None):
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
    if result.returncode or result.stderr.strip():
        raise RuntimeError(f"{command!r} failed ({result.returncode}): {(result.stderr or result.stdout).strip()}")
    return result.stdout


def gpu_inventory():
    output = check_output(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"])
    records = [dict(zip(GPU_FIELDS, map(str.strip, row), strict=True))
               for row in csv.reader(output.splitlines())]
    records.sort(key=lambda row: int(row["index"]))
    indices = [int(row["index"]) for row in records]
    uuids = {row["uuid"] for row in records}
    buses = [row["pci.bus_id"] for row in records]
    if (indices != list(range(WORLD)) or buses != sorted(set(buses)) or len(uuids) != WORLD
            or not all(re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid) for uuid in uuids)
            or any(not re.fullmatch(r"(?:NVIDIA )?A100(?:[- ].*)?", row["name"]) for row in records)
            or any(row["mig.mode.current"] != "Disabled" for row in records)):
        raise RuntimeError(f"expected eight whole A100 GPUs in PCI bus order, got {records!r}")
    for row in records:
        for key in ("clocks.sm", "clocks.max.sm", "clocks.mem", "temperature.gpu",
                    "pcie.link.gen.max", "pcie.link.width.max"):
            number = float(row[key])
            if not math.isfinite(number) or number <= 0:
                raise RuntimeError(f"invalid GPU state for {key}: {row!r}")
        if not re.fullmatch(r"P(?:[0-9]|1[0-5])", row["pstate"]) or not re.fullmatch(
                r"\d+(?:\.\d+)+", row["driver_version"]):
            raise RuntimeError(f"invalid GPU driver or performance state: {row!r}")
        if float(row["clocks.max.sm"]) != EXPECTED_SM_MHZ:
            raise RuntimeError(f"unexpected maximum SM clock: {row!r}")
    return records


def require_idle(inventory):
    # Check the explicit compute query and the XML tables for graphics/other contexts.
    active = check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader,nounits"]).strip()
    if active:
        raise RuntimeError(f"GPUs have running compute processes (R13):\n{active}")
    root = ET.fromstring(check_output(["nvidia-smi", "-q", "-x"]))
    gpus = root.findall("gpu")
    if (root.tag != "nvidia_smi_log" or len(gpus) != WORLD
            or {gpu.findtext("uuid") for gpu in gpus} != {row["uuid"] for row in inventory}):
        raise RuntimeError("could not confirm GPU process tables for all eight cards")
    for gpu in gpus:
        processes = gpu.find("processes")
        if processes is None or (processes.text or "").strip():
            raise RuntimeError(f"GPU process table unavailable for {gpu.findtext('uuid')}")
        if len(processes):
            raise RuntimeError(f"GPU process table is not empty for {gpu.findtext('uuid')}")


def build_extensions(python, ext_root, logs, env, sources):
    hashes = {}
    for impl, name in MODULES.items():
        flags = ["-O3", "-gencode=arch=compute_80,code=sm_80"]
        source = sources["v0"] if impl == "P_v0_c64" else sources["controlled"]
        if source == sources["controlled"]:
            flags.append("-DREAD_STRIDE=512" if "_two_" in impl else "-DREAD_STRIDE=640")
        if impl.startswith("S_"):
            flags.append("-DM20_STAMPS=1")
        target = ext_root / name
        target.mkdir(parents=True)
        cmd = [str(python), "-c", BUILD_CODE, name, str(source), str(target), *flags]
        write_json(logs / f"build_{name}.command.json", cmd)
        with (logs / f"build_{name}.log").open("x") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT, check=True, timeout=1800)
        shared_object = target / f"{name}.so"
        if not shared_object.is_file():
            raise RuntimeError(f"missing built extension {name}")
        hashes[impl] = hashlib.file_digest(shared_object.open("rb"), "sha256").hexdigest()
    write_json(logs / "extension_hashes.json", hashes)


def launch_schedule(python, out, ext_root, worker):
    seeds = list(range(LAUNCHES))
    random.Random(LAUNCH_SEED).shuffle(seeds)
    return [
        dict(seed=seed, tag=f"launch_{seed:02d}",
             command=["timeout", "--kill-after=10", "1500", str(python), "-m", "torch.distributed.run",
                      "--standalone", "--nproc-per-node", str(WORLD), str(worker), "--seed", str(seed),
                      "--out", str(out / f"launch_{seed:02d}.json"), "--ext-root", str(ext_root)],
             cells=[dict(impl=impl, tokens=tokens) for impl, tokens in cell_order(seed)])
        for seed in seeds
    ]


def compatible_environment(python, cuda_home, env):
    data = json.loads(check_output([str(python), "-c", PACKAGE_CODE, *PACKAGES], env))
    requirements = dict(line.split("==", 1) for line in
                        (ROOT / "requirements-vllm.txt").read_text().splitlines() if "==" in line)
    for package, version in data["packages"].items():
        if version != requirements[package]:
            raise RuntimeError(f"{package} version {version} differs from the frozen {requirements[package]}")
    if data["cuda"] != "13.0":
        raise RuntimeError(f"expected the CUDA 13.0 PyTorch build, got {data['torch']}")
    data["nvcc"] = check_output([str(cuda_home / "bin/nvcc"), "--version"], env)
    return data


def snapshot_sources(out):
    directory = out / "source"
    directory.mkdir()
    sources = {"v0": ORIGINAL, "controlled": CONTROLLED, "bench": EXP / "bench.py", "run": Path(__file__).resolve()}
    copies = {}
    for name, src in sources.items():
        copies[name] = directory / src.name
        shutil.copyfile(src, copies[name])
    write_json(out / "source_hashes.json", {str(sources[key].relative_to(ROOT)):
               hashlib.sha256(path.read_bytes()).hexdigest() for key, path in copies.items()})
    return copies


def measure(python, cuda_home, env, build_env, out, ext_root):
    completed, error = 0, ""
    try:
        inventory = gpu_inventory()
        write_json(out / "gpu_initial.json", inventory)
        require_idle(inventory)
        data = compatible_environment(python, cuda_home, build_env)
        data.update(started_utc=utc_now(), hostname=socket.gethostname(),
                    commit=check_output(["git", "rev-parse", "HEAD"]).strip(),
                    git_status=check_output(["git", "status", "--short", "--untracked-files=all"]),
                    topology=check_output(["nvidia-smi", "topo", "-m"]),
                    nvlink=check_output(["nvidia-smi", "nvlink", "--status"]),
                    build_env={"CUDA_VISIBLE_DEVICES": build_env["CUDA_VISIBLE_DEVICES"]},
                    benchmark_env={key: value for key, value in env.items()
                                   if key.startswith(("CUDA", "NCCL", "TORCH", "VLLM", "OMP"))
                                   or key in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH")})
        write_json(out / "environment.json", data)
        sources = snapshot_sources(out)
        schedule = launch_schedule(python, out, ext_root, sources["bench"])
        write_json(out / "schedule.json", dict(seed=LAUNCH_SEED, executions=schedule))
        build_extensions(python, ext_root, out, build_env, sources)
        for item in schedule:
            tag = item["tag"]
            before = gpu_inventory()
            if [(row["uuid"], row["driver_version"]) for row in before] != [
                    (row["uuid"], row["driver_version"]) for row in inventory]:
                raise RuntimeError(f"{tag}: GPU identities or drivers changed")
            write_json(out / f"{tag}.gpu_before.json", before)
            started = utc_now()
            t0 = time.monotonic()
            with (out / f"{tag}.log").open("x") as log:
                require_idle(before)
                result = subprocess.run(item["command"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            write_json(out / f"{tag}.execution.json",
                       dict(started_utc=started, seconds=time.monotonic() - t0, rc=result.returncode))
            if result.returncode:
                raise RuntimeError(f"{tag} exited {result.returncode}")
            with (out / f"{tag}.json").open() as output:
                data = json.load(output)
            if (data["complete"] is not True or data["error"] or data["args"]["seed"] != item["seed"]
                    or len(data["rows"]) != len(IMPLS) * len(TOKENS) or data["order"] != item["cells"]):
                raise RuntimeError(f"{tag} emitted incomplete or inconsistent data")
            after = gpu_inventory()
            write_json(out / f"{tag}.gpu_after.json", after)
            if [(row["uuid"], row["driver_version"]) for row in after] != [
                    (row["uuid"], row["driver_version"]) for row in inventory]:
                raise RuntimeError(f"{tag}: GPU identities or drivers changed during measurement")
            require_idle(after)
            completed += 1
            print(f"[{completed}/{LAUNCHES}] {tag} complete", flush=True)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(out / "status.json", dict(complete=completed == LAUNCHES and not error,
                                            completed_launches=completed, error=error, ended_utc=utc_now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv-vllm/bin/python",
                        help="Python binary from the frozen vLLM environment")
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the seeded schedule without drivers or builds")
    mode.add_argument("--prepare", action="store_true", help="compile extensions under /tmp with no visible GPUs")
    args = parser.parse_args()
    python = args.python.absolute()
    cuda_home = args.cuda_home.absolute()
    if args.dry_run:
        out = ROOT / "results" / EXP.name / "<timestamp>"
        print(json.dumps(launch_schedule(python, out, Path("/tmp/m20-<build>"), out / "source/bench.py"), indent=2))
        return

    env = {**os.environ, "CUDA_HOME": str(cuda_home), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": VISIBLE, "PATH": f"{cuda_home / 'bin'}:{os.environ.get('PATH', '')}",
           "TORCH_CUDA_ARCH_LIST": "8.0", "PYTHONDONTWRITEBYTECODE": "1"}
    build_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    if args.prepare:
        work = Path(tempfile.mkdtemp(prefix="m20-prepare-", dir="/tmp"))
        print(f"CPU preparation logs and extensions: {work}", flush=True)
        write_json(work / "environment.json", compatible_environment(python, cuda_home, build_env))
        sources = snapshot_sources(work)
        build_extensions(python, work / "ext", work, build_env, sources)
        return

    inventory = gpu_inventory()
    require_idle(inventory)
    out = ROOT / "results" / EXP.name / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Raw output: {out}", flush=True)
    with tempfile.TemporaryDirectory(prefix="m20-measure-", dir="/tmp") as ext_root:
        measure(python, cuda_home, env, build_env, out, Path(ext_root))


if __name__ == "__main__":
    main()
