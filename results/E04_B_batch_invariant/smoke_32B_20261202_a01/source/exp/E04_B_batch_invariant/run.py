"""Durable E04 stage-2 host orchestrator. GPU phases require explicit user approval."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import subprocess
import sys
import time

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
RESULTS = ROOT / "results" / EXP.name
MODELS = {
    "32B": dict(path=Path.home() / "models/Qwen2.5-32B-Instruct", revision="5ede1c97",
                hidden=5120, index_sha256="0183543f2e6e40d3d1e863ed0b2a8c9cdaf2ee4045ce724a45cea30e9995a0af"),
    "72B": dict(path=Path.home() / "models/Qwen2.5-72B-Instruct", revision="495f3936",
                hidden=8192, index_sha256="6c1d85cad4513d35273d05a4c7206c04b4c8aea0ebd35ef2b26cb88ec56dfe66"),
}
PAIR_SEEDS = tuple(range(2511, 2519))
OPERATOR_SEEDS = tuple(range(12))
ARM_ORDER_SEED = 20261205
WORLD = 8
DEFAULT_PYTHON = ROOT / ".venv-vllm/bin/python"
DEFAULT_CUDA = Path("/usr/local/cuda")
DEFAULT_M25_BUILD = Path("/tmp/commopt-m25-build-20261201-v3")
CXX_RUNTIME = Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
SOURCE_FILES = (
    ROOT / "docs/specs/S19_E04_formal_measurement.md",
    EXP / "README.md", EXP / "build.py", EXP / "tests/test_g1.py",
    EXP / "commopt_e04/ar_swap.py", EXP / "commopt_e04/dispatch.py",
    EXP / "commopt_e04/kernel.py", EXP / "commopt_e04/model.py", EXP / "commopt_e04/worker.py",
    ROOT / "exp/M25_vllm_decode/commopt_m25/dispatch.py",
    ROOT / "exp/M25_vllm_decode/commopt_m25/kernel.py",
    ROOT / "exp/M25_vllm_decode/commopt_m25/model.py",
    ROOT / "exp/M25_vllm_decode/commopt_m25/worker.py",
    ROOT / "exp/M25_vllm_decode/workload.py",
    ROOT / "exp/M20_single_pass_read/run.py", ROOT / "exp/M20_single_pass_read/bench.py",
    EXP / "verify_smoke.py",
)

spec = importlib.util.spec_from_file_location("e04_m20_runner", ROOT / "exp/M20_single_pass_read/run.py")
m20 = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT / "exp/M20_single_pass_read"))
try:
    spec.loader.exec_module(m20)
finally:
    sys.path.pop(0)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def write_json(path, value):
    """Atomic durable metadata write; raw attempt outputs are never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.pending")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_output(command, env=None):
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
    if result.returncode or result.stderr.strip():
        raise RuntimeError(f"{command!r} failed ({result.returncode}): {(result.stderr or result.stdout).strip()}")
    return result.stdout


def model_identity(model, override=None):
    pinned = MODELS[model]
    path = Path(override).expanduser().resolve(strict=True) if override else pinned["path"].resolve(strict=True)
    index = path / "model.safetensors.index.json"
    config = path / "config.json"
    expected = pinned["index_sha256"]
    if sha256(index) != expected:
        raise ValueError(f"{model} safetensors index checksum is not the registered pinned file")
    config_data = read_json(config)
    if config_data.get("hidden_size") != pinned["hidden"] or config_data.get("model_type") != "qwen2":
        raise ValueError(f"{model} config does not identify the pinned Qwen2 hidden size")
    if config_data.get("quantization_config"):
        raise ValueError(f"{model} must be the registered non-quantized FP16 checkpoint")
    index_data = read_json(index)
    shards = sorted(set(index_data["weight_map"].values()))
    missing = [name for name in shards if not (path / name).is_file()]
    if missing:
        raise ValueError(f"{model} index references missing weight shards: {missing[:3]}")
    checksums_path = ROOT / "results/MANIFEST_large_files.txt"
    manifest = checksums_path.read_text()
    records = {}
    for line in manifest.splitlines():
        fields = line.split(None, 1)
        if len(fields) != 2:
            continue
        digest, name = fields
        name = Path(name.replace("~/", str(Path.home()) + "/")).expanduser()
        if name.parent == path:
            records[name.name] = digest
    required = {"model.safetensors.index.json", "config.json", *shards}
    if required - records.keys():
        raise ValueError(f"large-file manifest lacks registered model assets: {sorted(required-records.keys())[:3]}")
    for name in required:
        target = path / name
        if not target.is_file():
            raise ValueError(f"missing model asset {target}")
        # The pre-existing checksum manifest is the pinned shard digest record. Hash the small
        # index/config now; shard bytes were verified at download and are recorded by manifest.
        if name in ("model.safetensors.index.json", "config.json") and sha256(target) != records[name]:
            raise ValueError(f"model asset differs from the pinned checksum manifest: {target}")
    return dict(model=model, path=str(path), revision=pinned["revision"], hidden=pinned["hidden"],
                index_sha256=sha256(index), config_sha256=sha256(config),
                asset_manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                shards=[dict(name=name, bytes=(path / name).stat().st_size, sha256=records[name]) for name in shards])


def check_e04_build(build):
    build = Path(build).resolve(strict=True)
    manifest_path = build / "manifest.json"
    manifest = read_json(manifest_path)
    expected = {"e04_ar_stock", "e04_ar_fixed", "e04_fused_bi"}
    if manifest.get("implementation") != "e04_bi_fused_v1" or set(manifest.get("libraries", {})) != expected:
        raise ValueError("E04 build manifest is not the registered S17 build")
    libs = {}
    for name, record in manifest["libraries"].items():
        library = (build / record["path"]).resolve(strict=True)
        if not library.is_relative_to(build) or sha256(library) != record["sha256"]:
            raise ValueError(f"E04 library is missing or has changed: {name}")
        libs[name] = dict(path=str(library), sha256=record["sha256"])
    return dict(path=str(build), manifest_sha256=sha256(manifest_path), libraries=libs,
                manifest=manifest)


def check_m25_build(build):
    build = Path(build).resolve(strict=True)
    manifest = read_json(build / "manifest.json")
    if set(manifest.get("libraries", {})) != {"h5120_one", "h8192_one", "h8192_two_rotated"}:
        raise ValueError("M25 build manifest does not contain all registered v3 routes")
    if sha256(build / "controlled_m25.cu") != manifest.get("snapshot_sha256"):
        raise ValueError("M25 CUDA source snapshot checksum differs from its build manifest")
    libs = {}
    for name, record in manifest["libraries"].items():
        library = (build / record["path"]).resolve(strict=True)
        if not library.is_relative_to(build) or sha256(library) != record["sha256"]:
            raise ValueError(f"M25 library is missing or has changed: {name}")
        libs[name] = dict(path=str(library), sha256=record["sha256"])
    return dict(path=str(build), manifest_sha256=sha256(build / "manifest.json"), libraries=libs)


def source_identity():
    sources = {str(path.relative_to(ROOT)): sha256(path) for path in SOURCE_FILES if path.is_file()}
    for folder in (EXP / "csrc", EXP / "vendor"):
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                sources[str(path.relative_to(ROOT))] = sha256(path)
    for required in ("service.py", "bench.py"):
        if not (EXP / required).is_file():
            raise FileNotFoundError(f"E04 {required} is not available yet")
        sources[str((EXP / required).relative_to(ROOT))] = sha256(EXP / required)
    sources[str(Path(__file__).relative_to(ROOT))] = sha256(__file__)
    return sources


def env_for(mode, arm, e04_build, m25_build, attempt_trace, python, cuda_home, *, trace):
    env = dict(os.environ)
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, range(WORLD))),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
               VLLM_USE_V2_MODEL_RUNNER="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
               PYTHONDONTWRITEBYTECODE="1", VLLM_BATCH_INVARIANT="1" if mode == "bi" else "0")
    env.pop("VLLM_CUSTOM_ALLREDUCE_ALGO", None)
    env.pop("COMMOPT_E04_TRACE", None)
    env.pop("COMMOPT_M25_TRACE", None)
    env.update(CUDA_HOME=str(cuda_home.absolute()), LD_PRELOAD=str(CXX_RUNTIME.resolve(strict=True)),
               PATH=f"{python.absolute().parent}:{cuda_home.absolute() / 'bin'}:{env.get('PATH', '')}")
    if trace:
        env["COMMOPT_E04_TRACE" if mode == "bi" else "COMMOPT_M25_TRACE"] = str(attempt_trace)
    if mode == "bi":
        env.update(COMMOPT_E04_BUILD_DIR=str(e04_build), COMMOPT_E04_FUSED="1" if arm == "fused" else "0",
                   COMMOPT_E04_AR="wheel" if arm == "wheel" else "fixed")
        env.pop("COMMOPT_M25_BUILD_DIR", None)
    else:
        env.update(COMMOPT_M25_BUILD_DIR=str(m25_build), COMMOPT_M25_FUSED="1" if arm == "fused" else "0")
        env.pop("COMMOPT_E04_BUILD_DIR", None)
        env.pop("COMMOPT_E04_FUSED", None)
        env.pop("COMMOPT_E04_AR", None)
    return env


def planned_entries(phase, model_filter=None, smoke_case=None):
    entries = []
    if phase == "smoke":
        models = [model_filter or "32B"]
        for model in models:
            for arm in ("stock1", "fused"):
                for eager in (True, False):
                    entries.append(dict(tag=f"{model}_bi_{arm}_{'eager' if eager else 'graph'}",
                                        kind="service", model=model, mode="bi", arm=arm, seed=2510,
                                        eager=eager, smoke_case=smoke_case, align_cohorts=False))
    elif phase == "operator":
        entries.append(dict(tag="g1_t1_t5", kind="g1", tests=["T1", "T2", "T3", "T4", "T5"]))
        seeds = list(OPERATOR_SEEDS)
        random.Random(20261203).shuffle(seeds)
        for seed in seeds:
            entries.append(dict(tag=f"bench_{seed:02d}", kind="bench", seed=seed))
    else:
        models = [model_filter] if model_filter else ["32B", "72B"]
        rng = random.Random(ARM_ORDER_SEED)
        modes = [phase]
        for model in models:
            for seed in PAIR_SEEDS:
                arms = ["stock1", "stock2", "fused", "wheel"] if phase == "bi" else ["stock1", "stock2", "fused"]
                rng.shuffle(arms)
                entries.extend(dict(tag=f"{model}_{phase}_{seed}_{arm}", kind="service", model=model,
                                    mode=phase, arm=arm, seed=seed, eager=False, smoke_case=None,
                                    align_cohorts=False) for arm in arms)
    return entries


def expected_config(args, e04, m25, models, sources):
    return dict(schema=1, phase=args.phase, model_filter=args.model, smoke_case=args.smoke_case,
                e04_build=e04, m25_build=m25, models=models, sources=sources,
                arm_order_seed=ARM_ORDER_SEED, operator_seeds=list(OPERATOR_SEEDS),
                service_seeds=list(PAIR_SEEDS), timeout_seconds=args.timeout,
                python=str(args.python.absolute()), cuda_home=str(args.cuda_home.absolute()))


def verify_mark(out, entry, mark):
    result = out / mark["result"]
    if not result.is_file() or sha256(result) != mark.get("sha256"):
        raise ValueError(f"committed result is missing or changed: {entry['tag']}")
    if entry["kind"] in ("service", "bench"):
        data = read_json(result)
        if data.get("complete") is not True or data.get("error"):
            raise ValueError(f"committed result is incomplete: {entry['tag']}")
        if entry.get("seed") is not None and data.get("seed") != entry["seed"]:
            raise ValueError(f"committed result seed changed: {entry['tag']}")
    elif entry["kind"] == "g1":
        payload = read_json(result)
        if payload.get("complete") is not True or payload.get("tests") != entry["tests"]:
            raise ValueError("committed G1 result is incomplete or has a different test plan")
        text = (out / payload["log"]).read_text()
        if sha256(out / payload["log"]) != payload.get("log_sha256"):
            raise ValueError("committed G1 result log changed")
        for test in entry["tests"]:
            if not any(line.startswith(f"{test} ") and line.endswith(": PASS") for line in text.splitlines()):
                raise ValueError(f"committed G1 log is missing pass evidence for {test}")


def make_schedule(out, config, entries):
    schedule = dict(**config, entries=[])
    for entry in entries:
        schedule["entries"].append({**entry, "state": "pending", "attempts": [], "committed": None})
    write_json(out / "schedule.json", schedule)
    write_json(out / "status.json", dict(complete=False, phase=config["phase"], results={},
                                         started_utc=utc_now(), updated_utc=utc_now(), error=""))
    return schedule


def status_payload(out):
    schedule = read_json(out / "schedule.json")
    status = read_json(out / "status.json") if (out / "status.json").is_file() else {}
    for entry in schedule["entries"]:
        mark = entry.get("committed")
        if mark:
            verify_mark(out, entry, mark)
    return dict(directory=str(out), status=status,
                entries=[dict(tag=e["tag"], kind=e["kind"], state=e["state"], attempts=len(e["attempts"]),
                              result=e.get("committed")) for e in schedule["entries"]])


def write_state(out, schedule, status):
    schedule["updated_utc"] = utc_now()
    status["updated_utc"] = schedule["updated_utc"]
    write_json(out / "schedule.json.pending", schedule)
    (out / "schedule.json.pending").replace(out / "schedule.json")
    write_json(out / "status.json.pending", status)
    (out / "status.json.pending").replace(out / "status.json")


def service_command(entry, model_paths, attempt_dir, python):
    trace_dir = attempt_dir / "trace"
    command = [str(python), "-B", str(EXP / "service.py"), "--model", entry["model"],
               "--model-path", model_paths[entry["model"]], "--arm", entry["arm"], "--mode", entry["mode"],
               "--phase", "smoke" if entry["kind"] == "service" and entry.get("smoke_case") is not None
               else ("smoke" if entry["seed"] == 2510 else "formal"),
               "--seed", str(entry["seed"]), "--out", str(attempt_dir / "result.json")]
    if entry.get("eager"):
        command.append("--eager")
    if entry.get("smoke_case"):
        command.extend(("--smoke-case", entry["smoke_case"]))
    if entry.get("align_cohorts"):
        command.append("--align-cohorts")
    return command, trace_dir


def run_process(out, entry, attempt, command, env, timeout_seconds, expected_inventory, result_path):
    tag = entry["tag"]
    attempt_dir = result_path.parent
    log_path = attempt_dir / "runner.log"
    before = m20.gpu_inventory()
    fingerprint = lambda rows: [(g["uuid"], g["driver_version"]) for g in rows]
    if fingerprint(before) != fingerprint(expected_inventory):
        raise RuntimeError(f"{tag}: A100 identities or drivers changed")
    m20.require_idle(before)
    write_json(attempt_dir / "gpu_before.json", before)
    recorded_env = {key: value for key, value in env.items()
                    if key.startswith(("CUDA", "NCCL", "TORCH", "VLLM", "COMMOPT", "OMP"))
                    or key in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    write_json(attempt_dir / "launch.json", dict(command=list(map(str, command)), environment=recorded_env,
                                                  started_utc=utc_now(), timeout_seconds=timeout_seconds,
                                                  cwd=str(ROOT), process_group="new session"))
    started = time.monotonic()
    rc = None
    timed_out = False
    proc = None
    with log_path.open("x") as log:
        try:
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    rc = proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    rc = proc.wait(timeout=10)
        except BaseException:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=10)
            raise
    after = m20.gpu_inventory()
    same = fingerprint(after) == fingerprint(expected_inventory)
    write_json(attempt_dir / "gpu_after.json", after)
    idle_error = ""
    try:
        m20.require_idle(after)
    except Exception as exc:
        idle_error = f"{type(exc).__name__}: {exc}"
    execution = dict(pid=proc.pid if proc else None, process_group=proc.pid if proc else None, rc=rc,
                     timed_out=timed_out, seconds=time.monotonic() - started, ended_utc=utc_now(),
                     gpu_identity_unchanged=same, idle_error=idle_error)
    write_json(attempt_dir / "execution.json", execution)
    if timed_out or rc != 0 or not same or idle_error:
        raise RuntimeError(f"{tag}: subprocess failed (rc={rc}, timeout={timed_out}, gpu_same={same}, idle={idle_error})")
    if not result_path.is_file() and entry["kind"] != "g1":
        raise RuntimeError(f"{tag}: subprocess returned without its expected result file")
    return execution


def command_for(entry, args, out, models, e04, m25, attempt_dir):
    trace_dir = attempt_dir / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    if entry["kind"] == "service":
        command, _ = service_command(entry, {name: data["path"] for name, data in models.items()}, attempt_dir,
                                     args.python.absolute())
        smoke = entry["seed"] == 2510
        env = env_for(entry["mode"], entry["arm"], e04["path"], m25["path"], trace_dir,
                      args.python, args.cuda_home, trace=smoke)
        return command, env, attempt_dir / "result.json"
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, range(WORLD))),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
               VLLM_BATCH_INVARIANT="1", COMMOPT_E04_BUILD_DIR=e04["path"],
               PYTHONDONTWRITEBYTECODE="1", CUDA_HOME=str(args.cuda_home.resolve()))
    env["PATH"] = f"{args.python.absolute().parent}:{args.cuda_home.absolute() / 'bin'}:{env.get('PATH', '')}"
    env["CUDA_HOME"] = str(args.cuda_home.absolute())
    env["LD_PRELOAD"] = str(CXX_RUNTIME.resolve(strict=True))
    env["PYTHONPATH"] = str(EXP)
    if entry["kind"] == "g1":
        test = EXP / "tests/test_g1.py"
        command = [str(args.python.absolute()), "-B", "-m", "torch.distributed.run", "--standalone",
                   "--nproc-per-node", str(WORLD), str(test), "--only", ",".join(entry["tests"])]
        result_path = attempt_dir / "result.json"
    else:
        bench = EXP / "bench.py"
        command = [str(args.python.absolute()), "-B", "-m", "torch.distributed.run", "--standalone",
                   "--nproc-per-node", str(WORLD), str(bench), "--seed", str(entry["seed"]),
                   "--out", str(attempt_dir / "result.json"), "--build", e04["path"]]
        result_path = attempt_dir / "result.json"
    return command, env, result_path


def execute(args):
    out = args.out.resolve()
    if not out.is_relative_to(RESULTS.resolve()):
        raise ValueError(f"output must be inside {RESULTS}")
    out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out.parent / f".{out.name}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        entries = planned_entries(args.phase, args.model, args.smoke_case)
        models = {model: model_identity(model, args.model_path if args.model else None)
                  for model in sorted({e["model"] for e in entries if e.get("model")})}
        e04 = check_e04_build(args.e04_build_dir)
        m25 = check_m25_build(args.m25_build_dir) if args.phase == "default" else {"path": str(args.m25_build_dir)}
        if args.phase == "default":
            # M25 libraries are required for the default-mode fusion path; freeze their exact hashes.
            pass
        sources = source_identity()
        config = expected_config(args, e04, m25, models, sources)
        if out.exists():
            if not (out / "schedule.json").is_file():
                raise FileExistsError("output exists without a schedule; preserve it and choose a fresh --out")
            schedule = read_json(out / "schedule.json")
            if schedule.get("config") != config or schedule.get("entries") is None:
                raise ValueError("resume refused: immutable run identity differs from schedule.json")
            for old, expected in zip(schedule["entries"], entries, strict=True):
                if {k: v for k, v in old.items() if k not in ("state", "attempts", "committed")} != expected:
                    raise ValueError("resume refused: immutable planned entry differs")
                if old.get("committed"):
                    verify_mark(out, old, old["committed"])
            status = read_json(out / "status.json")
            # The schedule is the commit point. Rebuild the status index if a crash landed
            # after schedule.json was atomically replaced but before status.json was updated.
            status["results"] = {
                entry["tag"]: dict(kind=entry["kind"], result=entry["committed"]["result"],
                                   sha256=entry["committed"]["sha256"],
                                   result_sha256=entry["committed"]["sha256"],
                                   attempt=entry["committed"]["attempt"],
                                   trace=entry["committed"].get("trace"),
                                   trace_dir=entry["committed"].get("trace"))
                for entry in schedule["entries"] if entry.get("committed")
            }
            write_json(out / "status.json.pending", status)
            (out / "status.json.pending").replace(out / "status.json")
        else:
            out.mkdir(parents=True, exist_ok=False)
            schedule = dict(config=config, entries=[])
            for entry in entries:
                schedule["entries"].append({**entry, "state": "pending", "attempts": [], "committed": None})
            schedule["started_utc"] = utc_now()
            schedule["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            write_json(out / "schedule.json", schedule)
            write_json(out / "status.json", dict(complete=False, phase=args.phase, results={}, error="",
                                                 started_utc=utc_now(), updated_utc=utc_now()))
            software_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUDA_HOME=str(args.cuda_home.absolute()),
                                LD_PRELOAD=str(CXX_RUNTIME.resolve(strict=True)),
                                PATH=f"{args.python.absolute().parent}:{args.cuda_home.absolute() / 'bin'}:{os.environ.get('PATH', '')}")
            software = m20.compatible_environment(args.python.absolute(), args.cuda_home.absolute(), software_env)
            software["cxx_runtime"] = dict(path=str(CXX_RUNTIME.resolve(strict=True)),
                                          sha256=sha256(CXX_RUNTIME.resolve(strict=True)))
            write_json(out / "environment.json", dict(hostname=socket.gethostname(), git_head=check_output(
                ["git", "rev-parse", "HEAD"]).strip(), git_status=check_output(
                ["git", "status", "--short", "--untracked-files=all"]), started_utc=utc_now(), software=software,
                topology=check_output(["nvidia-smi", "topo", "-m"]), e04_build=e04, m25_build=m25,
                models=models, source_sha256=sources))
            source_dir = out / "source"
            source_dir.mkdir()
            for name, digest in sources.items():
                src = ROOT / name
                destination = source_dir / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, destination)
                if sha256(destination) != digest:
                    raise RuntimeError(f"source snapshot did not verify: {name}")
        if args.preflight:
            print(json.dumps(dict(output=str(out), phase=args.phase, entries=schedule["entries"], models=models,
                                  e04=e04, m25=m25), indent=2))
            return
        inventory = m20.gpu_inventory()
        m20.require_idle(inventory)
        write_json(out / "gpu_initial.json", inventory) if not (out / "gpu_initial.json").exists() else None
        status = read_json(out / "status.json")
        status["gpu_initial"] = inventory
        error = ""
        try:
            for entry in schedule["entries"]:
                if entry["committed"]:
                    verify_mark(out, entry, entry["committed"])
                    continue
                attempt_number = len(entry["attempts"]) + 1
                attempt_dir = out / "attempts" / entry["tag"] / f"attempt-{attempt_number:03d}"
                attempt_dir.mkdir(parents=True, exist_ok=False)
                command, env, result_path = command_for(entry, args, out, models, e04, m25, attempt_dir)
                started_utc = utc_now()
                try:
                    execution = run_process(out, entry, attempt_number, command, env, args.timeout, inventory,
                                            result_path)
                    if entry["kind"] == "g1":
                        text = (attempt_dir / "runner.log").read_text()
                        if any(not any(line.startswith(f"{name} ") and line.endswith(": PASS")
                                       for line in text.splitlines()) for name in entry["tests"]):
                            raise RuntimeError("formal operator gate T1-T5 did not all pass")
                        if "SUMMARY: ALL PASS" not in text:
                            raise RuntimeError("formal operator log lacks SUMMARY: ALL PASS")
                        write_json(result_path, dict(kind="g1", complete=True, error="", tests=entry["tests"],
                                                     log=str((attempt_dir / "runner.log").relative_to(out)),
                                                     log_sha256=sha256(attempt_dir / "runner.log")))
                    elif entry["kind"] in ("service", "bench"):
                        payload = read_json(result_path)
                        if payload.get("complete") is not True or payload.get("error"):
                            raise RuntimeError("child emitted incomplete result or error")
                        got_seed = payload.get("seed", payload.get("args", {}).get("seed"))
                        if entry.get("seed") is not None and got_seed != entry["seed"]:
                            raise RuntimeError("child result has the wrong seed")
                    digest = sha256(result_path)
                    rel_result = str(result_path.relative_to(out))
                    attempt_record = dict(number=attempt_number, status="complete", started_utc=started_utc,
                                          ended_utc=utc_now(), result=rel_result, sha256=digest,
                                          log=str((attempt_dir / "runner.log").relative_to(out)), execution=execution)
                    entry["attempts"].append(attempt_record)
                    entry["state"] = "complete"
                    entry["committed"] = dict(result=rel_result, sha256=digest, attempt=attempt_number,
                                               log=str((attempt_dir / "runner.log").relative_to(out)),
                                               trace=str((attempt_dir / "trace").relative_to(out)) if entry["kind"] == "service" else None)
                    status.setdefault("results", {})[entry["tag"]] = dict(kind=entry["kind"],
                                                                           result=rel_result, sha256=digest,
                                                                           result_sha256=digest,
                                                                           attempt=attempt_number,
                                                                           trace=entry["committed"]["trace"],
                                                                           trace_dir=entry["committed"]["trace"])
                    write_state(out, schedule, status)
                    print(f"E04 {args.phase}: committed {entry['tag']} ({len(status['results'])}/{len(entries)})",
                          flush=True)
                except BaseException as exc:
                    attempt_record = dict(number=attempt_number, status="failed", started_utc=started_utc,
                                          ended_utc=utc_now(), error=f"{type(exc).__name__}: {exc}",
                                          log=str((attempt_dir / "runner.log").relative_to(out)),
                                          result=str(result_path.relative_to(out)) if result_path.exists() else None,
                                          result_sha256=sha256(result_path) if result_path.is_file() else None)
                    entry["attempts"].append(attempt_record)
                    entry["state"] = "failed"
                    status["error"] = attempt_record["error"]
                    error = status["error"]
                    write_state(out, schedule, status)
                    raise
        except BaseException:
            raise
        finally:
            status["complete"] = all(entry["state"] == "complete" for entry in schedule["entries"])
            status["error"] = error
            if status["complete"] and args.phase == "smoke":
                verify_path = out / "smoke_verification.json"
                try:
                    if verify_path.exists():
                        prior = status.get("smoke_verification", {})
                        if prior.get("sha256") != sha256(verify_path):
                            raise ValueError("saved smoke verification checksum changed")
                    else:
                        verified = subprocess.run([str(args.python.absolute()), "-B", str(EXP / "verify_smoke.py"),
                                                   str(out)], cwd=ROOT, text=True, capture_output=True, timeout=120)
                        if verified.returncode:
                            raise RuntimeError((verified.stderr or verified.stdout).strip())
                        with verify_path.open("x") as stream:
                            stream.write(verified.stdout)
                        status["smoke_verification"] = dict(path=verify_path.name, sha256=sha256(verify_path))
                except Exception as exc:
                    status["complete"] = False
                    status["error"] = f"smoke verification failed: {type(exc).__name__}: {exc}"
                    error = status["error"]
            status["error"] = error
            status["ended_utc"] = utc_now() if status["complete"] or error else None
            write_state(out, schedule, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "operator", "bi", "default"))
    parser.add_argument("--status", type=Path, help="verify and print a saved stage output directory")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", choices=MODELS, help="smoke defaults to 32B; BI/default run both if omitted")
    parser.add_argument("--model-path", type=Path, help="override the pinned model path (same model identity required)")
    parser.add_argument("--smoke-case", help="request one named minimal smoke case")
    parser.add_argument("--e04-build-dir", type=Path, default=EXP / "build")
    parser.add_argument("--m25-build-dir", type=Path, default=DEFAULT_M25_BUILD)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--cuda-home", type=Path, default=DEFAULT_CUDA)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--preflight", "--plan", dest="preflight", action="store_true",
                        help="freeze/check inputs and print schedule without GPU work")
    args = parser.parse_args()
    if args.status:
        out = args.status.resolve(strict=True)
        print(json.dumps(status_payload(out), indent=2))
        return
    if not args.phase or not args.out:
        parser.error("--phase and --out are required unless --status is used")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.phase == "smoke" and args.model_path and not args.model:
        parser.error("--model-path requires --model")
    if args.phase == "operator" and args.model:
        parser.error("--model is not used by --phase operator")
    execute(args)


if __name__ == "__main__":
    main()
