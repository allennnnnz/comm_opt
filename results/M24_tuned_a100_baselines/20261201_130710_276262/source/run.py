"""Prepare on CPU or run the frozen M24 paired experiment on eight idle A100s."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import socket
import tempfile

from config import ANCHORS, CALIBRATION_SEEDS, SCHEDULE_SEED, SYSTEM_NCCL, TUNING_KEYS, VALIDATION_SEEDS
from config import calibration_cells, configurations, validation_cells


EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M20 = EXP.parent / "M20_single_pass_read"
M21 = EXP.parent / "M21_concurrent_decode"
spec = importlib.util.spec_from_file_location("m21_runner", M21 / "run.py")
m21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m21)
SOURCES = {
    "controlled.cu": M20 / "kernels/controlled.cu",
    "nccl_buffers.cpp": EXP / "nccl_buffers.cpp",
    "bench_m20.py": M20 / "bench.py",
    "bench_m21.py": M21 / "bench.py",
    "run_m20.py": M20 / "run.py",
    "run_m21.py": M21 / "run.py",
    "analyze_m20.py": M20 / "analyze.py",
    "run.py": EXP / "run.py",
    "bench.py": EXP / "bench.py",
    "config.py": EXP / "config.py",
    "analyze.py": EXP / "analyze.py",
    "preregistration.md": EXP / "README.md",
    "requirements-vllm.txt": ROOT / "requirements-vllm.txt",
}
BUILDS = [
    (name, "controlled.cu", [f"-DFUSED_HIDDEN={hidden}", f"-DREAD_STRIDE={stride}",
                             f"-DFUSED_ROTATE_PEERS={rotate}", "-DM20_STAMPS=0"])
    for name, hidden, stride, rotate in (("m24_h5120_one", 5120, 640, 0), ("m24_h8192_one", 8192, 1024, 0),
                                         ("m24_h8192_rotated", 8192, 512, 1))
]
BUILDS.append(("m24_nccl_buffers", "nccl_buffers.cpp", []))


def selected_groups(extras, excluded):
    matrix = configurations()
    core_names = set(matrix)
    if extras is not None:
        supplied = json.loads(extras.read_text())
        taken = {*ANCHORS, *(impl for group in matrix.values() for impl in group["impls"])}
        for key, group in supplied.items():
            if key in matrix or not re.fullmatch(r"[a-z0-9_]+", key):
                raise ValueError(f"invalid extra group {key!r}")
            for impl in group["impls"]:
                if impl in taken or not re.fullmatch(r"[a-z0-9_]+", impl):
                    raise ValueError(f"invalid extra implementation {impl!r}")
                taken.add(impl)
            matrix[key] = group
    if unknown := set(excluded) - (set(matrix) - core_names):
        raise ValueError(f"only declared external groups can be excluded: {sorted(unknown)!r}")
    for key in set(excluded):
        del matrix[key]
    return matrix


def frozen_hash(groups):
    sha = hashlib.sha256(json.dumps(groups, sort_keys=True).encode())
    files = {**SOURCES, SYSTEM_NCCL: Path(SYSTEM_NCCL)}
    for group in groups.values():
        for name in ("adapter", "nccl_path"):
            if path := group.get(name):
                files[path] = Path(path)
        for path in [*group.get("dependencies", ()), *group.get("artifacts", ())]:
            files[path] = Path(path)
        for options in group.get("options", {}).values():
            if path := options.get("library"):
                files[path] = Path(path)
    for name, src in sorted(files.items()):
        sha.update(name.encode())
        sha.update(m21.sha256(src).encode())
    return sha.hexdigest()


def snapshot(out, build, software, env, groups, frozen, inventory):
    source = out / "source"
    source.mkdir()
    dependencies = {**SOURCES}
    libraries = {SYSTEM_NCCL}
    for group in groups.values():
        paths = list(group.get("dependencies", ()))
        adapter = group.get("adapter")
        if adapter:
            paths.append(adapter)
        for path in paths:
            path = Path(path).resolve()
            if path.name in dependencies and dependencies[path.name] != path:
                raise ValueError(f"duplicate adapter filename {path.name}")
            dependencies[path.name] = path
        if adapter:
            group["adapter"] = str(source / Path(adapter).name)
        libraries.update(group.get("artifacts", ()))
        if path := group.get("nccl_path"):
            libraries.add(path)
        for options in group.get("options", {}).values():
            if "library" in options:
                libraries.add(options["library"])
    for name, path in dependencies.items():
        shutil.copyfile(path, source / name)
    for path in (build / "build.json", *sorted(build.glob("build_*.json")), *sorted(build.glob("build_*.log"))):
        shutil.copyfile(path, out / path.name)
    m21.write_json(out / "source_hashes.json", {name: m21.sha256(path) for name, path in dependencies.items()})
    m21.write_json(out / "environment.json", dict(
        software, commit=m21.check_output(["git", "rev-parse", "HEAD"]).strip(),
        hostname=socket.gethostname(), started_utc=m21.utc_now(), approved_sha256=frozen,
        topology=m21.check_output(["nvidia-smi", "topo", "-m"]),
        nvlink=m21.check_output(["nvidia-smi", "nvlink", "--status"]),
        libraries={path: m21.sha256(Path(path)) for path in sorted(libraries)},
        benchmark_env={key: env[key] for key in (*m21.ENV_KEYS, "LD_PRELOAD") if key in env},
    ))
    m21.write_json(out / "inventory.json", inventory)
    m21.write_json(out / "configurations.json", groups)
    return source


def group_schedule(groups, phase, winners=()):
    if phase == "smoke":
        shapes = {(5120, 1), (5120, 32), (8192, 64)}
        for name, group in groups.items():
            cells = [cell for cell in calibration_cells(group) if cell[1:] in shapes]
            yield dict(phase=phase, seed=2391, name=name, group=group, cells=cells, probe=True)
        return
    seeds = list(CALIBRATION_SEEDS if phase == "calibration" else VALIDATION_SEEDS)
    rng = random.Random(SCHEDULE_SEED if phase == "calibration" else SCHEDULE_SEED + 1)
    rng.shuffle(seeds)
    for seed in seeds:
        names = list(groups)
        rng.shuffle(names)
        for name in names:
            group = groups[name]
            cells = calibration_cells(group) if phase == "calibration" else validation_cells(name, winners)
            if cells:
                yield dict(phase=phase, seed=seed, name=name, group=group, cells=cells,
                           probe=phase == "calibration" and seed == CALIBRATION_SEEDS[0])


def execute_phase(python, build, out, source, env, inventory, groups, phase, winners=()):
    target = out / phase
    target.mkdir()
    schedule = list(group_schedule(groups, phase, winners))
    m21.write_json(target / "schedule.json", schedule)
    for position, entry in enumerate(schedule, start=1):
        key = f"{entry['seed']}_{entry['name']}"
        input_path = target / f"{key}.input.json"
        m21.write_json(input_path, entry)
        cutoff = 120 if phase == "smoke" else 420
        command = m21.launch_command(python, cutoff, source / "bench.py", "--entry", input_path,
                                     "--ext-root", build / "ext", "--out", target / f"{key}.json")
        launch_env = {**env, **entry["group"]["env"]}
        if entry["probe"] and entry["name"].startswith("nccl_normal_"):
            launch_env.update(NCCL_DEBUG="TRACE", NCCL_DEBUG_SUBSYS="TUNING,ENV")
        try:
            m21.execute(target, key, command, inventory, launch_env)
        except RuntimeError:
            record = target / f"{key}.execution.json"
            after = target / f"{key}.gpu_after.json"
            if (phase == "validation" or entry["name"] == "core" or not after.is_file() or not record.is_file()
                    or not json.loads(record.read_text())["rc"]):
                raise
            m21.require_idle(m21.gpu_inventory())
            print(f"{phase} {position}/{len(schedule)} {key}: candidate launch failed", flush=True)
            continue
        payload = json.loads((target / f"{key}.json").read_text())
        if payload["complete"] is not True or payload["error"]:
            raise RuntimeError(f"{key}: worker returned incomplete data")
        print(f"{phase} {position}/{len(schedule)} {key} complete", flush=True)


def measure(args, env, software, groups):
    build = args.prepared.resolve()
    m21.verify_build(build, software, configs=BUILDS, sources=SOURCES)
    frozen = frozen_hash(groups)
    if args.approved_sha != frozen:
        raise ValueError(f"experiment digest has not been approved: {frozen}")
    if missing := set(args.smoke_group) - set(groups):
        raise ValueError(f"unknown smoke groups: {sorted(missing)!r}")
    inventory = m21.gpu_inventory()
    m21.require_idle(inventory)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "results" / EXP.name / (f"smoke_{timestamp}" if args.smoke_group else timestamp)
    out.mkdir(parents=True)
    print(f"Raw output: {out}", flush=True)
    complete = False
    error = ""
    try:
        source = snapshot(out, build, software, env, groups, frozen, inventory)
        if args.smoke_group:
            subset = {name: groups[name] for name in dict.fromkeys(args.smoke_group)}
            execute_phase(args.python, build, out, source, env, inventory, subset, "smoke")
        else:
            execute_phase(args.python, build, out, source, env, inventory, groups, "calibration")
            from analyze import freeze_winners

            frozen_selection = freeze_winners(out)
            m21.write_json(out / "winners.json", frozen_selection)
            print("Calibration winner map frozen", flush=True)
            execute_phase(args.python, build, out, source, env, inventory, groups, "validation",
                          winners=frozen_selection["winners"])
        complete = True
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        m21.write_json(out / "status.json", dict(complete=complete, error=error, smoke=bool(args.smoke_group),
                                                ended_utc=m21.utc_now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=ROOT / ".venv-vllm/bin/python")
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    parser.add_argument("--extras", type=Path)
    parser.add_argument("--exclude-extra", action="append", default=[])
    parser.add_argument("--approved-sha")
    parser.add_argument("--smoke-group", action="append", default=[])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--show-plan", action="store_true")
    mode.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    if args.smoke_group and not args.prepared:
        parser.error("--smoke-group requires --prepared and the approved digest")
    groups = selected_groups(args.extras, args.exclude_extra)
    if args.show_plan:
        print(json.dumps(dict(groups=groups, frozen_sha256=frozen_hash(groups)), indent=2))
        return
    args.python, cuda_home = args.python.absolute(), args.cuda_home.absolute()
    scrub = {*TUNING_KEYS, "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE", "MSCCLPP_NCCL_LIB_PATH"}
    env = {key: value for key, value in os.environ.items() if key not in scrub}
    env.update(CUDA_HOME=str(cuda_home), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=m21.VISIBLE,
               PATH=f"{args.python.parent}:{cuda_home / 'bin'}:{env.get('PATH', '')}", PYTHONDONTWRITEBYTECODE="1",
               MAX_JOBS="1", TORCH_CUDA_ARCH_LIST="8.0")
    includes = [str(cuda_home / "include"), env.get("CPLUS_INCLUDE_PATH")]
    env["CPLUS_INCLUDE_PATH"] = os.pathsep.join(path for path in includes if path)
    if any(group.get("system_libstdcxx") for group in groups.values()):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
    software = m21.compatible_environment(args.python, cuda_home, cpu_env)
    if args.prepare:
        work = Path(tempfile.mkdtemp(prefix="m24-prepare-", dir="/tmp"))
        print(f"CPU preparation output: {work}", flush=True)
        m21.build_extensions(args.python, work, cpu_env, software, configs=BUILDS, sources=SOURCES)
    else:
        measure(args, env, software, groups)


if __name__ == "__main__":
    main()
