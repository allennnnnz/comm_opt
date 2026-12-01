"""Orchestrate isolated M25 validation and paired AsyncLLM service launches."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from analyze import read_arm, read_json, validate_runs
from build import IMPLEMENTATION
from commopt_m25.dispatch import KERNELS
from workload import ARM_ORDER_SEED, MODELS, planned_arms

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M20 = EXP.parent / "M20_single_pass_read"
spec = importlib.util.spec_from_file_location("m25_m20_runner", M20 / "run.py")
m20 = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(M20))
try:
    spec.loader.exec_module(m20)
finally:
    sys.path.pop(0)

ENV = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
           VLLM_USE_V2_MODEL_RUNNER="0", VLLM_WORKER_MULTIPROC_METHOD="spawn", PYTHONDONTWRITEBYTECODE="1",
           VLLM_BATCH_INVARIANT="0")
CXX_RUNTIME = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_model(base, model):
    basename, revision, width = MODELS[model]
    path = (base / basename).resolve(strict=True)
    ready = read_json(path / "commopt_model_ready.json")
    manifest = read_json(path / "commopt_model_manifest.json")
    identity = dict(repo_id=f"Qwen/{basename}", revision=revision)
    if ready != identity or any(manifest[k] != value for k, value in identity.items()):
        raise ValueError(f"model {model} has no completed pinned checkpoint")
    for name, descriptor in manifest["files"].items():
        if Path(name).name != name or (path / name).stat().st_size != descriptor["size"]:
            raise ValueError(f"model {model} has an invalid ready file {name!r}")
    config = read_json(path / "config.json")
    if config["hidden_size"] != width or config["quantization_config"]["quant_method"].lower() != "awq":
        raise ValueError(f"model {model} is not the registered Qwen AWQ configuration")
    return path, dict(identity, width=width, manifest_sha256=sha256(path / "commopt_model_manifest.json"),
                      config_sha256=sha256(path / "config.json"))


def check_build(build):
    manifest = read_json(build / "manifest.json")
    if (manifest["implementation"] != IMPLEMENTATION or set(manifest["libraries"]) != set(KERNELS)
            or manifest["snapshot_sha256"] != sha256(build / "controlled_m25.cu")):
        raise ValueError("the CUDA build does not contain the registered M25 variants")
    for kernel, record in manifest["libraries"].items():
        library = build / record["path"]
        if (not library.resolve().is_relative_to(build) or sha256(library) != record["sha256"]):
            raise ValueError(f"the M25 CUDA library for {kernel} is missing or changed")
        width, stride, rotation = KERNELS[kernel]
        required_flags = {f"-DFUSED_HIDDEN={width}", f"-DREAD_STRIDE={stride}", f"-DFUSED_ROTATE_PEERS={rotation}"}
        if not required_flags.issubset(record["flags"]):
            raise ValueError(f"the M25 CUDA flags for {kernel} do not match the policy")
    return sha256(build / "manifest.json")


def source_snapshot():
    names = ("workload.py", "run.py", "analyze.py", "build.py", "README.md")
    paths = [EXP / name for name in names] + sorted((EXP / "commopt_m25").glob("*.py"))
    return {str(path.relative_to(EXP)): sha256(path) for path in paths}


def check_validation(validation, model, identity):
    status, gate = (read_json(validation / name) for name in ("status.json", "validation.json"))
    if (status.get("complete") is not True or gate.get("ok") is not True or gate.get("model") != model
            or gate.get("identity") != identity):
        raise ValueError("formal run requires completed validation of this exact model, overlay and CUDA build")
    return dict(directory=str(validation), sha256=sha256(validation / "validation.json"))


def execute_arm_command(out, tag, command, inventory, env):
    identities = [(g["uuid"], g["driver_version"]) for g in inventory]

    def checked_inventory():
        result = m20.gpu_inventory()
        if [(g["uuid"], g["driver_version"]) for g in result] != identities:
            raise RuntimeError(f"{tag}: GPU identities or driver changed")
        return result

    before = checked_inventory()
    m20.write_json(out / f"{tag}.gpu_before.json", before)
    start_utc, start = m20.utc_now(), time.monotonic()
    with (out / f"{tag}.log").open("x") as log:
        m20.require_idle(before)
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    m20.write_json(out / f"{tag}.execution.json", dict(started_utc=start_utc, seconds=time.monotonic() - start,
                                                        rc=result.returncode))
    after = checked_inventory()
    m20.write_json(out / f"{tag}.gpu_after.json", after)
    m20.require_idle(after)
    if result.returncode:
        raise RuntimeError(f"{tag} exited {result.returncode}; inspect the saved log")


def single_arm(out, entry, phase, model, model_path, build, python, cuda_home, inventory, source, runtime):
    tag = entry["tag"]
    arm_env = dict(os.environ, **ENV)
    for key in ("COMMOPT_M25_TRACE", "COMMOPT_M25_VERIFY", "COMMOPT_M25_DEBUG"):
        arm_env.pop(key, None)
    arm_env.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
    arm_env.update(PYTHONPATH=str(source), COMMOPT_M25_FUSED="1" if entry["arm"] == "fused" else "0",
                   COMMOPT_M25_BUILD_DIR=str(build), CUDA_HOME=str(cuda_home),
                   PATH=f"{python.parent}:{cuda_home / 'bin'}:{arm_env.get('PATH', '')}",
                   LD_PRELOAD=runtime["path"])
    if sha256(Path(runtime["path"])) != runtime["sha256"]:
        raise ValueError("M25 C++ runtime changed after preflight")
    if phase == "validation":
        arm_env["COMMOPT_M25_TRACE"] = str(out / f"{tag}.trace")
        if entry["arm"] == "fused" and not entry["graph"]:
            arm_env["COMMOPT_M25_VERIFY"] = "1"
    command = ["timeout", "--kill-after=40", "1800", str(python), "-B", str(source / "workload.py"),
               "--phase", phase, "--model", model, "--model-path", str(model_path), "--seed", str(entry["seed"]),
               "--out", str(out / f"{tag}.json")]
    if entry["graph"]:
        command.append("--graph")
    recorded = tuple(ENV) + ("PYTHONPATH", "COMMOPT_M25_FUSED", "COMMOPT_M25_BUILD_DIR",
                             "COMMOPT_M25_TRACE", "COMMOPT_M25_VERIFY", "CUDA_HOME", "LD_PRELOAD")
    m20.write_json(out / f"{tag}.launch.json", dict(command=command, environment={k: arm_env[k] for k in recorded
                                                                                 if k in arm_env}))
    execute_arm_command(out, tag, command, inventory, arm_env)
    read_arm(out, entry, model, phase)


def execute(args, model_path, identity, build, approval, python, cuda_home, software):
    inventory = m20.gpu_inventory()
    m20.require_idle(inventory)
    result_root = ROOT / "results" / EXP.name
    out = args.out or result_root / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    if out.parent != result_root.resolve():
        raise ValueError("M25 output must be a new direct child of the run results directory")
    out.mkdir(parents=True, exist_ok=False)
    print(f"M25 raw output: {out}", flush=True)
    entries = planned_arms(args.phase)
    schedule = dict(phase=args.phase, model=args.model, entries=entries, identity=identity, validation=approval,
                    arm_order_seed=ARM_ORDER_SEED)
    completed, error = 0, ""
    try:
        source = out / "source"
        for name, digest in identity["source_hashes"].items():
            destination = source / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(EXP / name, destination)
            if sha256(destination) != digest:
                raise RuntimeError(f"source snapshot changed: {name}")
        shutil.copyfile(build / "manifest.json", out / "build_manifest.json")
        shutil.copyfile(build / "controlled_m25.cu", out / "cuda_source.cu")
        shutil.copyfile(model_path / "commopt_model_manifest.json", out / "model_manifest.json")
        m20.write_json(out / "environment.json", dict(
            **software, started_utc=m20.utc_now(), hostname=socket.gethostname(), gpu_initial=inventory,
            repository=m20.check_output(["git", "rev-parse", "HEAD"]).strip(),
            topology=m20.check_output(["nvidia-smi", "topo", "-m"]),
        ))
        m20.write_json(out / "schedule.json", schedule)
        for entry in entries:
            single_arm(out, entry, args.phase, args.model, model_path, build, python, cuda_home, inventory, source,
                       identity["cxx_runtime"])
            completed += 1
            print(f"M25 {args.model} {args.phase}: {completed}/{len(entries)} arms complete", flush=True)
        if args.phase == "validation":
            gate = validate_runs(out, schedule)
            m20.write_json(out / "validation.json", gate)
            if not gate["ok"]:
                raise RuntimeError(f"M25 validation gate failed: {gate['error']}")
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        m20.write_json(out / "status.json", dict(complete=completed == len(entries) and not error,
                       completed_arms=completed, expected_arms=len(entries), error=error, ended_utc=m20.utc_now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("validation", "formal"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--models-dir", type=Path, default=Path("/tmp/commopt-m25-models"))
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--validated", type=Path)
    parser.add_argument("--preflight", action="store_true", help="verify inputs and software without starting GPU work")
    parser.add_argument("--identity-file", type=Path, help="require the exact identity frozen by the workflow")
    parser.add_argument("--out", type=Path, help="assign a new raw results directory for a recorded attempt")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv-vllm/bin/python")
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    args = parser.parse_args()
    if (args.phase == "formal") != (args.validated is not None):
        parser.error("--validated is required only for --phase formal")
    build = args.build_dir.resolve(strict=True)
    model_path, model_identity = check_model(args.models_dir, args.model)
    python, cuda_home = args.python.absolute(), args.cuda_home.absolute()
    runtime = CXX_RUNTIME.resolve(strict=True)
    cpu_env = dict(os.environ, CUDA_HOME=str(cuda_home), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                   LD_PRELOAD=str(runtime))
    software = m20.compatible_environment(python, cuda_home, cpu_env)
    identity = dict(model=model_identity, build_sha256=check_build(build), source_hashes=source_snapshot(),
                    torch=software["torch"], vllm=software["packages"]["vllm"],
                    cxx_runtime=dict(path=str(runtime), sha256=sha256(runtime)))
    if args.identity_file and read_json(args.identity_file) != identity:
        raise ValueError("M25 software, assets or source changed after workflow identity was frozen")
    approval = check_validation(args.validated.resolve(strict=True), args.model, identity) if args.validated else None
    if args.preflight:
        print(json.dumps(dict(model_path=str(model_path), identity=identity, arms=planned_arms(args.phase)), indent=2))
        return
    if args.out:
        args.out = args.out.resolve()
    execute(args, model_path, identity, build, approval, python, cuda_home, software)


if __name__ == "__main__":
    main()
