"""Run the ordered M26 diagnostics with pinned inputs and a resumable raw journal."""

import argparse
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from analyze import compare, failure_identity, load_attempt
from cases import HERE, ROOT, digest, freeze, load, save

RESULTS = ROOT / "results/M26_output_mismatch"
PYTHON = ROOT / ".venv-vllm/bin/python"
MODE = ("native", "fixed")
ARMS = ("stock1", "stock2", "fused")
M20 = ROOT / "exp/M20_single_pass_read"
spec = importlib.util.spec_from_file_location("m26_m20_runner", M20 / "run.py")
m20 = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(M20))
try:
    spec.loader.exec_module(m20)
finally:
    sys.path.pop(0)


def store(path, state):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def verify(data):
    base = Path(data["m25_build"])
    manifest = load(base / "manifest.json")
    if digest(base / "controlled_m25.cu") != manifest["snapshot_sha256"]:
        raise ValueError("M25 CUDA source changed")
    for name in manifest["libraries"].values():
        if digest(base / name["path"]) != name["sha256"]:
            raise ValueError("M25 library changed")
    paths = {}
    environments = {tuple(ident["cxx_runtime"].items()) for ident in data["identities"].values()}
    if len(environments) != 1:
        raise ValueError("M25 models used different runtime libraries")
    runtime = dict(next(iter(environments)))
    if digest(Path(runtime["path"])) != runtime["sha256"]:
        raise ValueError("C++ runtime has changed")
    software = m20.compatible_environment(PYTHON, Path("/usr/local/cuda"),
                                          dict(os.environ, CUDA_VISIBLE_DEVICES="", LD_PRELOAD=runtime["path"]))
    for model, identity in data["identities"].items():
        if (identity["build_sha256"] != digest(base / "manifest.json") or identity["torch"] != software["torch"]
                or identity["vllm"] != software["packages"]["vllm"]):
            raise ValueError("M25 software or build identity changed")
        model_id = identity["model"]
        path = Path("/tmp/commopt-m25-models") / model_id["repo_id"].split("/")[-1]
        manifest_path = path / "commopt_model_manifest.json"
        if (digest(manifest_path) != model_id["manifest_sha256"]
                or digest(path / "config.json") != model_id["config_sha256"]):
            raise ValueError(f"M25 checkpoint metadata changed: {model}")
        for name, entry in load(manifest_path)["files"].items():
            if (path / name).stat().st_size != entry["size"]:
                raise ValueError(f"M25 checkpoint file has changed: {name}")
        src = Path(data["m25_sources"][model]) / "source"
        for name, checksum in identity["source_hashes"].items():
            if digest(src / name) != checksum:
                raise ValueError(f"M25 archived source changed: {model}/{name}")
        paths[model] = str(path)
    return paths, runtime, software


def prepare():
    data = load(HERE / "cases.json")
    if freeze() != data:
        raise ValueError("pinned cases do not match the frozen M25 evidence")
    paths, runtime, software = verify(data)
    path = RESULTS / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True)
    source = path / "source"
    source.mkdir()
    sources = {}
    for item in sorted([*HERE.glob("*.py"), HERE / "cases.json", HERE / "README.md"]):
        shutil.copyfile(item, source / item.name)
        sources[item.name] = digest(item)
    m25 = Path(data["m25_sources"]["32B"]) / "source"
    shutil.copytree(m25, path / "m25_source")
    state = dict(state="prepared", case_sha256=sources["cases.json"], source_hashes=sources,
                 paths=paths, runtime=runtime, software=software, attempts={}, comparisons={}, active=None)
    store(path / "manifest.json", state)
    print(path, flush=True)


def planned(case, stage):
    if stage == "native":
        return None
    steps = dict(case["fixed_steps"])
    if stage.startswith("split"):
        target = case["historical_first"]["request"]
        start = steps[target]
        wave = sorted(r for r, step in steps.items() if step == start)
        for name in wave[len(wave) // 2:]:
            steps[name] = start + 1
    return steps


def get_attempt(path, state, data, case, stage, label, retry):
    journal = path / "manifest.json"
    key = f"{case['id']}/{stage}/{label}"
    attempts = state["attempts"].setdefault(key, [])
    if attempts:
        previous = attempts[-1]
        if previous["state"] == "complete":
            return load_attempt(previous)
        if previous["state"] == "running" and "pid" in previous:
            proc = Path(f"/proc/{previous['pid']}/cmdline")
            controller = previous["command"][2].encode()
            if proc.exists() and controller in proc.read_bytes():
                raise RuntimeError(f"earlier M26 arm still running: {previous['pid']}")
        if previous["state"] == "running":
            try:
                existing = load_attempt(previous)
            except (OSError, ValueError, KeyError) as error:
                previous.update(state="failed", error=f"{type(error).__name__}: {error}")
            else:
                previous["state"] = "complete"
                store(journal, state)
                return existing
        if retry != key:
            raise RuntimeError(f"previous arm failed: {key}; use --retry with this exact arm after diagnosis")
    directory = path / case["id"] / stage / f"{label}_{len(attempts) + 1:02d}"
    directory.mkdir(parents=True)
    arm = "fused" if label == "fused" else "stock"
    record = dict(case=case, stage=stage, arm=arm, output=str(directory), steps=planned(case, stage),
                  model_path=state["paths"][case["model"]])
    save(directory / "input.json", record)
    inventory = m20.gpu_inventory()
    m20.require_idle(inventory)
    m24_inventory = load(ROOT / "results/M24_tuned_a100_baselines/20261201_130710_276262/inventory.json")
    key_fields = ("uuid", "driver_version")
    if [{k: r[k] for k in key_fields} for r in inventory] != [{k: r[k] for k in key_fields} for r in m24_inventory]:
        raise ValueError("eight GPUs differ from the pinned measured inventory")
    save(directory / "gpu_before.json", inventory)
    env = {**os.environ, "CUDA_HOME": "/usr/local/cuda", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "VLLM_USE_V2_MODEL_RUNNER": "0",
           "VLLM_BATCH_INVARIANT": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "LD_PRELOAD": state["runtime"]["path"], "COMMOPT_M25_FUSED": "1" if arm == "fused" else "0",
           "COMMOPT_M25_BUILD_DIR": data["m25_build"], "COMMOPT_M26_INPUT": str(directory / "input.json"),
           "PATH": f"{PYTHON.parent}:/usr/local/cuda/bin:{os.environ.get('PATH', '')}",
           "PYTHONPATH": str(path / "m25_source")}
    for name in ("VLLM_CUSTOM_ALLREDUCE_ALGO", "COMMOPT_M25_TRACE", "COMMOPT_M25_VERIFY", "COMMOPT_M25_DEBUG"):
        env.pop(name, None)
    command = [str(PYTHON), "-B", str(path / "source/m26_arm.py")]
    launch = ["timeout", "--kill-after=40", "1800", *command]
    log_path = directory / "arm.log"
    attempt = dict(state="running", directory=str(directory), log=str(log_path), command=command,
                   started_utc=m20.utc_now())
    state["active"] = key
    attempts.append(attempt)
    store(journal, state)
    start = time.monotonic()
    try:
        with log_path.open("x") as log:
            process = subprocess.Popen(launch, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        attempt["pid"] = process.pid
        store(journal, state)
        result = process.wait()
        attempt.update(rc=result, seconds=time.monotonic() - start)
        after = m20.gpu_inventory()
        save(directory / "gpu_after.json", after)
        m20.require_idle(after)
        if result:
            raise RuntimeError(f"M26 arm exited {result}: {log_path}")
        evidence = load_attempt(attempt)
        attempt["state"] = "complete"
        state["active"] = None
        print(f"M26 complete {key}", flush=True)
        return evidence
    except Exception as error:
        attempt.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        store(journal, state)


def run(path, retry):
    journal = path / "manifest.json"
    state = load(journal)
    for name, checksum in state["source_hashes"].items():
        if digest(path / "source" / name) != checksum:
            raise ValueError(f"M26 source snapshot changed: {name}")
    data = load(path / "source/cases.json")
    paths, runtime, software = verify(data)
    if (paths, runtime, software) != (state["paths"], state["runtime"], state["software"]):
        raise ValueError("M26 pinned environment changed since preparation")
    state.update(state="running", supervisor=dict(pid=os.getpid(), sid=os.getsid(0), command=sys.argv))
    store(journal, state)
    try:
        for case in data["cases"]:
            results = {}
            for stage in MODE:
                arms = [get_attempt(path, state, data, case, stage, label, retry) for label in ARMS]
                results[stage] = {label: compare(arms[0], other) for label, other in zip(ARMS[1:], arms[1:], strict=True)}
                state["comparisons"][case["id"]] = results
                store(journal, state)
            if not all(x["aligned"] and x["output_equal"] for x in results["fixed"].values()):
                results["status"] = "fixed_mismatch" if all(x["aligned"] for x in results["fixed"].values()) else "unaligned"
            elif case["control"]:
                results["status"] = "passing_control"
            else:
                split = get_attempt(path, state, data, case, "split", "stock1", retry)
                effect = compare(arms[0], split)
                results["split"] = effect
                natural = [failure_identity(check) for check in results["native"].values()]
                same = failure_identity(effect)
                if same is not None and same in natural:
                    replicate = get_attempt(path, state, data, case, "fixed_repeat", "stock1", retry)
                    split_rep = get_attempt(path, state, data, case, "split_repeat", "stock1", retry)
                    repeated = compare(replicate, split_rep)
                    results["replication"] = repeated
                    results["fixed_replication"] = compare(arms[0], replicate)
                    results["status"] = ("split_reproduced" if results["fixed_replication"]["aligned"]
                                         and results["fixed_replication"]["output_equal"]
                                         and failure_identity(repeated) == same else "split_not_replicated")
                else:
                    results["status"] = "split_sensitive" if same else "split_unchanged"
            state["comparisons"][case["id"]] = results
            store(journal, state)
        pending = any(row["status"] == "fixed_mismatch" for row in state["comparisons"].values())
        state.update(state="needs_layer_diagnosis" if pending else "complete", active=None)
        figures = ROOT / "figures/M26_output_mismatch" / path.name
        figures.mkdir(parents=True, exist_ok=True)
        store(figures / "summary.json", state["comparisons"])
    except Exception as error:
        state.update(state="needs_repair", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        store(journal, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", type=Path)
    action.add_argument("--status", type=Path)
    parser.add_argument("--retry")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.status:
        state = load(args.status / "manifest.json")
        print(json.dumps(dict(state=state["state"], active=state["active"], attempts=len(state["attempts"]),
                              comparisons={k: v.get("status") for k, v in state["comparisons"].items()})))
    else:
        with (RESULTS / "supervisor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.run.resolve(), args.retry)


if __name__ == "__main__":
    main()
