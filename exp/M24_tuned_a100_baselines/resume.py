"""Resume the frozen M24 schedule in a sibling run without changing prior raw files."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

from analyze import freeze_winners, good, read_phase, validate_row
from config import TUNING_KEYS, cell_order
spec = importlib.util.spec_from_file_location("m24_original_runner", Path(__file__).with_name("run.py"))
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
m21 = original.m21
EVIDENCE = ("input.json", "execution.json", "json", "log", "gpu_before.json", "gpu_after.json")


def read(path):
    return json.loads(path.read_text())


def normalized(value):
    return json.loads(json.dumps(value))


def job_key(entry):
    return f"{entry['seed']}_{entry['name']}"


def path_for(directory, key, suffix):
    return directory / f"{key}.{suffix}"


def fingerprint(inventory):
    return [(row["uuid"], row["driver_version"]) for row in inventory]


def can_reuse(directory, entry, inventory):
    key = job_key(entry)
    try:
        files = {suffix: path_for(directory, key, suffix) for suffix in EVIDENCE}
        if not all(path.is_file() for path in files.values()) or read(files["execution.json"])["rc"] != 0:
            return False
        if read(files["input.json"]) != entry:
            return False
        if any(fingerprint(read(files[suffix])) != fingerprint(inventory)
               for suffix in ("gpu_before.json", "gpu_after.json")):
            return False
        data = read(files["json"])
        cells = normalized(cell_order(entry["seed"], entry["cells"]))
        if (data["complete"] is not True or data["error"] or data["entry"] != entry or data["order"] != cells):
            return False
        positions = []
        for row in data["rows"]:
            position = row["order"]
            if not 0 <= position < len(cells):
                return False
            validate_row(row, cells[position], position)
            if not good(row) and (entry["phase"] != "calibration" or row["impl"] in ("prototype", "vllm_default")):
                return False
            positions.append(position)
        for skip in data["skipped"]:
            position = skip["order"]
            if entry["phase"] != "calibration" or not 0 <= position < len(cells):
                return False
            if skip["cell"] != cells[position] or not skip["reason"]:
                return False
            positions.append(position)
        return sorted(positions) == list(range(len(cells)))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def verify(args):
    raw, build = args.raw, args.prepared
    original_env = read(raw / "environment.json")
    if original_env["approved_sha256"] != args.approved_sha:
        raise ValueError("recovery digest differs from original approved M24 digest")
    if (raw / "status.json").is_file() and read(raw / "status.json")["complete"]:
        raise ValueError("original M24 run is already complete")
    source_hashes = read(raw / "source_hashes.json")
    for name, digest in source_hashes.items():
        if m21.sha256(raw / "source" / name) != digest:
            raise ValueError(f"original snapshot file failed hash validation: {name}")
    for name, path in original.SOURCES.items():
        if name != "preregistration.md" and m21.sha256(path) != source_hashes[name]:
            raise ValueError(f"current verification dependency differs from original snapshot: {name}")
    for name, digest in original_env["libraries"].items():
        if m21.sha256(Path(name)) != digest:
            raise ValueError(f"original library failed hash validation: {name}")
    if read(raw / "build.json") != read(build / "build.json"):
        raise ValueError("prepared build manifest differs from original run")
    fixed = original_env["benchmark_env"]
    ignored = {*m21.ENV_KEYS, *TUNING_KEYS, "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE",
               "MSCCLPP_NCCL_LIB_PATH", "LD_PRELOAD"}
    env = {key: value for key, value in os.environ.items() if key not in ignored}
    env.update(fixed)
    cuda_home = Path(fixed["CUDA_HOME"])
    env.update(PATH=f"{args.python.parent}:{cuda_home / 'bin'}:{env.get('PATH', '')}",
               PYTHONDONTWRITEBYTECODE="1", MAX_JOBS="1", CPLUS_INCLUDE_PATH=str(cuda_home / "include"))
    software = m21.compatible_environment(args.python, cuda_home, dict(env, CUDA_VISIBLE_DEVICES=""))
    if any(original_env[key] != value for key, value in software.items()):
        raise ValueError("installed software differs from original recorded versions")
    m21.verify_build(build, software, configs=original.BUILDS, sources=original.SOURCES)
    groups = read(raw / "configurations.json")
    schedule = read(raw / "calibration/schedule.json")
    if schedule != normalized(list(original.group_schedule(groups, "calibration"))):
        raise ValueError("calibration schedule differs from the frozen candidate matrix")
    return env, groups, schedule, read(raw / "inventory.json")


def perform(args, env, out, inventory, entries, phase, reuse):
    target = out / phase
    target.mkdir()
    m21.write_json(target / "schedule.json", entries)
    original_phase = args.raw / phase
    old_keys = [job_key(entry) for entry in entries if reuse and can_reuse(original_phase, entry, inventory)]
    m21.write_json(target / "attempts.json", {job_key(entry): str(original_phase if job_key(entry) in old_keys else target)
                                             for entry in entries})
    for index, entry in enumerate(entries, 1):
        key = job_key(entry)
        if key in old_keys:
            for suffix in EVIDENCE:
                path_for(target, key, suffix).symlink_to(path_for(original_phase, key, suffix))
            continue
        planned = path_for(target, key, "input.json")
        m21.write_json(planned, entry)
        command = m21.launch_command(args.python, 420, args.raw / "source/bench.py", "--entry", planned,
                                     "--ext-root", args.prepared / "ext", "--out", path_for(target, key, "json"))
        launch_env = {**env, **entry["group"]["env"]}
        if entry["probe"] and entry["name"].startswith("nccl_normal_"):
            launch_env.update(NCCL_DEBUG="TRACE", NCCL_DEBUG_SUBSYS="TUNING,ENV")
        try:
            m21.execute(target, key, command, inventory, launch_env)
        except RuntimeError:
            record, after = (path_for(target, key, suffix) for suffix in ("execution.json", "gpu_after.json"))
            if (phase != "calibration" or entry["name"] == "core" or not record.is_file() or not after.is_file()
                    or not read(record)["rc"]):
                raise
            m21.require_idle(m21.gpu_inventory())
        else:
            if not can_reuse(target, entry, inventory):
                raise RuntimeError(f"{key}: recovery worker returned invalid metadata or rows")
        print(f"{phase} {index}/{len(entries)} {key}", flush=True)
    print(f"{phase}: reused {len(old_keys)} of {len(entries)} prior launches", flush=True)


def resume(args, env, groups, schedule, inventory):
    out = args.out
    if out.parent != args.raw.parent or not out.name.startswith(args.raw.name + "_recovery_"):
        raise ValueError("recovery output must be a distinct sibling with a recovery suffix")
    if out.exists() and set(path.name for path in out.iterdir()) != {"resume.runner.log"}:
        raise ValueError("recovery directory is already in use")
    out.mkdir(exist_ok=True)
    m21.write_json(out / "resume_process.json", dict(pid=os.getpid(), sid=os.getsid(0), command=sys.argv,
                                                  original=str(args.raw), stdout=str(out / "resume.runner.log")))
    for name in ("source", "source_hashes.json", "build.json", "environment.json", "inventory.json",
                 "configurations.json"):
        (out / name).symlink_to(args.raw / name)
    error = ""
    try:
        current = m21.gpu_inventory()
        if fingerprint(current) != fingerprint(inventory):
            raise RuntimeError("eight-card recovery hardware differs from original")
        m21.require_idle(current)
        perform(args, env, out, inventory, schedule, "calibration", reuse=True)
        selected = freeze_winners(out)
        m21.write_json(out / "winners.json", selected)
        print("Calibration winner map frozen", flush=True)
        validation = normalized(list(original.group_schedule(groups, "validation", selected["winners"])))
        perform(args, env, out, inventory, validation, "validation", reuse=False)
        read_phase(out, "validation")
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        m21.write_json(out / "status.json", dict(complete=not error, error=error, smoke=False,
                                                 recovered_from=str(args.raw), ended_utc=m21.utc_now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--approved-sha", required=True)
    parser.add_argument("--python", type=Path, default=original.ROOT / ".venv-vllm/bin/python")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.raw, args.prepared = args.raw.resolve(), args.prepared.resolve()
    args.python = args.python.absolute()
    env, groups, schedule, inventory = verify(args)
    if args.check:
        reusable = sum(can_reuse(args.raw / "calibration", entry, inventory) for entry in schedule)
        print(f"Verified original source, shared libraries, compiled extensions and schedule. Reuse {reusable}/{len(schedule)}.")
    else:
        args.out = args.out.resolve()
        resume(args, env, groups, schedule, inventory)


if __name__ == "__main__":
    main()
