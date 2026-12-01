"""Continue the pinned M24 recovery and the two M25 models from a durable journal."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run as m25

ROOT, EXP = m25.ROOT, m25.EXP
RESULTS = ROOT / "results" / EXP.name
M24 = EXP.parent / "M24_tuned_a100_baselines"
ORIGINAL = ROOT / "results" / M24.name / "20261201_130710_276262"
RECOVERY = ORIGINAL.with_name(ORIGINAL.name + "_recovery_01")
APPROVED = "fe893747f7c88b3ff6fc9da5dd6dda15cf2829b281d30d7e2aba5732b0f31731"
PYTHON = ROOT / ".venv-vllm/bin/python"
STAGES = ("m24_analysis", "validation_32B", "validation_72B", "formal_32B", "formal_72B",
          "analysis_32B", "analysis_72B")
READ = m25.read_json


def fixed_manifest(directory, data):
    pending = directory / "manifest.pending.json"
    with pending.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(directory / "manifest.json")


def pinned_m24(recovery):
    record = READ(recovery / "resume_process.json")
    if (recovery.parent != ORIGINAL.parent or not recovery.name.startswith(ORIGINAL.name + "_recovery_")
            or Path(record["original"]).resolve() != ORIGINAL or record["command"][1] != str(ORIGINAL.relative_to(ROOT))
            or record["command"][record["command"].index("--approved-sha") + 1] != APPROVED
            or (ROOT / record["command"][record["command"].index("--out") + 1]).resolve() != recovery
            or READ(ORIGINAL / "environment.json")["approved_sha256"] != APPROVED):
        raise ValueError("M24 recovery does not belong to the approved original run")
    for name in ("environment.json", "source_hashes.json", "configurations.json", "inventory.json"):
        if m25.sha256(recovery / name) != m25.sha256(ORIGINAL / name):
            raise ValueError(f"M24 recovery metadata differs from original: {name}")
    if m25.sha256(recovery / "calibration/schedule.json") != m25.sha256(ORIGINAL / "calibration/schedule.json"):
        raise ValueError("M24 recovery calibration schedule differs from original")
    return record


def m25_command(model, phase, build):
    return [str(PYTHON), "-B", str(EXP / "run.py"), "--phase", phase, "--model", model,
            "--build-dir", str(build)]


def initialize(directory, recovery, build, predecessor):
    process = pinned_m24(recovery)
    identities = {}
    for model in m25.MODELS:
        output = subprocess.check_output([*m25_command(model, "validation", build), "--preflight"], cwd=ROOT, text=True)
        identities[model] = json.loads(output)["identity"]
    data = dict(m24_original=str(ORIGINAL), approved_sha256=APPROVED, m24_recovery=str(recovery),
                m24_process=process, build=str(build), identities=identities,
                stages={stage: dict(state="pending", attempts=[]) for stage in STAGES},
                state="prepared")
    if predecessor:
        previous = READ(predecessor)
        m24_stage = previous["stages"]["m24_analysis"]
        evidence = m24_stage["attempts"][-1]["evidence"]
        if (previous["state"] != "needs_repair" or m24_stage["state"] != "complete"
                or previous["m24_recovery"] != str(recovery)
                or m25.sha256(Path(evidence["summary"])) != evidence["sha256"]):
            raise ValueError("new workflow version requires the preceding failed workflow and unchanged M24 analysis")
        data["predecessor"] = dict(manifest=str(predecessor), sha256=m25.sha256(predecessor))
        data["stages"]["m24_analysis"] = m24_stage
    fixed_manifest(directory, data)
    return data


def process_alive(pid, command):
    try:
        proc = Path(f"/proc/{pid}")
        actual = [os.fsdecode(part) for part in (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
        return actual[-len(command):] == command
    except (FileNotFoundError, ProcessLookupError):
        return False


def await_m24(directory, data):
    directory_m24 = Path(data["m24_recovery"])
    record = pinned_m24(directory_m24)
    if record != data["m24_process"]:
        raise ValueError("M24 recovery process identity changed")
    data.update(state="waiting_m24", current_stage="m24_analysis")
    fixed_manifest(directory, data)
    while process_alive(record["pid"], record["command"]):
        time.sleep(20)
    status = READ(directory_m24 / "status.json")
    if (status.get("complete") is not True or status.get("error") or status.get("smoke") is not False
            or Path(status["recovered_from"]).resolve() != ORIGINAL):
        raise ValueError(f"M24 recovery did not complete: {status!r}")
    return directory_m24


def check_m24_analyzer():
    hashes = READ(ORIGINAL / "source_hashes.json")
    files = {"analyze.py": M24 / "analyze.py", "config.py": M24 / "config.py",
             "analyze_m20.py": EXP.parent / "M20_single_pass_read/analyze.py"}
    for name, source in files.items():
        if m25.sha256(source) != hashes[name]:
            raise ValueError(f"M24 analyzer dependency changed since the original run: {source}")


def completed_raw(data, stage):
    return Path(data["stages"][stage]["raw"])


def gpu_ready():
    inventory = m25.m20.gpu_inventory()
    fingerprint = lambda rows: [(g["uuid"], g["driver_version"]) for g in rows]
    if fingerprint(inventory) != fingerprint(READ(ORIGINAL / "inventory.json")):
        raise ValueError("M25 A100 inventory differs from the approved M24 run")
    m25.m20.require_idle(inventory)


def plan(directory, data, stage, attempt_id):
    if stage == "m24_analysis":
        raw = await_m24(directory, data)
        check_m24_analyzer()
        return raw, [str(PYTHON), "-B", str(M24 / "analyze.py"), str(raw)]
    phase, model = stage.split("_")
    if phase == "analysis":
        raw = completed_raw(data, f"formal_{model}")
        return raw, [str(PYTHON), "-B", str(EXP / "analyze.py"), str(raw)]
    identity_path = directory / f"{model}.identity.json"
    identity = data["identities"][model]
    if identity_path.exists():
        if READ(identity_path) != identity:
            raise ValueError(f"frozen M25 identity file changed: {identity_path}")
    else:
        m25.m20.write_json(identity_path, identity)
    raw = RESULTS / attempt_id
    command = [*m25_command(model, phase, data["build"]), "--identity-file", str(identity_path), "--out", str(raw)]
    if phase == "formal":
        validation = completed_raw(data, f"validation_{model}")
        m25.check_validation(validation, model, identity)
        command.extend(["--validated", str(validation)])
    gpu_ready()
    return raw, command


def evidence(data, stage, attempt):
    raw = Path(attempt["raw"])
    if stage == "m24_analysis" or stage.startswith("analysis_"):
        summary = ROOT / "figures" / raw.parent.name / raw.name / "summary.json"
        # Existing summaries from earlier attempts do not establish this launch's completion.
        if summary.stat().st_mtime_ns < attempt["started_ns"]:
            raise ValueError(f"analysis did not produce a fresh summary: {summary}")
        result = READ(summary)
        if stage == "m24_analysis":
            pairs = summary.with_name("paired_launches.csv")
            if (result["source"] != str(raw) or len(result["validation_seeds"]) != 12
                    or pairs.stat().st_mtime_ns < attempt["started_ns"]):
                raise ValueError("M24 analysis does not cover the recovered held-out dataset")
        elif result["model"] != stage.split("_")[1]:
            raise ValueError("M25 analysis summary identifies the wrong model")
        return dict(summary=str(summary), sha256=m25.sha256(summary))

    phase, model = stage.split("_")
    identity = data["identities"][model]
    status, schedule = (READ(raw / name) for name in ("status.json", "schedule.json"))
    if (status.get("complete") is not True or status.get("error")
            or status["completed_arms"] != len(m25.planned_arms(phase))
            or schedule["model"] != model or schedule["phase"] != phase or schedule["identity"] != identity
            or schedule["entries"] != m25.planned_arms(phase)):
        raise ValueError(f"incomplete or mismatched M25 attempt: {status!r}")
    if phase == "validation":
        return m25.check_validation(raw, model, identity)
    validation = completed_raw(data, f"validation_{model}")
    if schedule["validation"] != m25.check_validation(validation, model, identity):
        raise ValueError("formal attempt used a different validation result")
    return dict(status_sha256=m25.sha256(raw / "status.json"))


def advance(directory, data, stage, retry):
    record = data["stages"][stage]
    attempts = record["attempts"]
    if record["state"] == "complete":
        return
    if record["state"] == "needs_repair" and retry != stage:
        raise RuntimeError(f"{stage} needs repair; inspect the workflow manifest before retrying")
    attempt = attempts[-1] if record["state"] in ("launching", "running") else None
    try:
        data.update(state="running", current_stage=stage)
        if attempt is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            attempt_id = f"{stamp}_{stage}"
            raw, command = plan(directory, data, stage, attempt_id)
            log = directory / f"{attempt_id}.log"
            attempt = dict(raw=str(raw), command=command, log=str(log), started_ns=time.time_ns())
            attempts.append(attempt)
            record.update(state="launching", error=None)
            data["state"] = "running"
            fixed_manifest(directory, data)
            with log.open("x") as output:
                child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            attempt.update(pid=child.pid, sid=child.pid)
            record["state"] = "running"
            fixed_manifest(directory, data)
            attempt["rc"] = child.wait()
            if attempt["rc"]:
                raise RuntimeError(f"stage exited {attempt['rc']}: {log}")
        elif "pid" in attempt:
            while process_alive(attempt["pid"], attempt["command"][1:]):
                time.sleep(20)
        elif stage == "m24_analysis" or stage.startswith("analysis_"):
            # No recorded PID can establish that a just-spawned analyzer has exited.
            raise RuntimeError("supervisor stopped before recording the stage PID; inspect the attempt log")
        result = evidence(data, stage, attempt)
        attempt.update(evidence=result, finished_ns=time.time_ns())
        record.update(state="complete", raw=attempt["raw"], error=None)
        fixed_manifest(directory, data)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        cause = f"{type(exc).__name__}: {exc}"
        if attempt is not None:
            attempt.update(error=cause, finished_ns=time.time_ns())
        record.update(state="needs_repair", error=cause)
        data.update(state="needs_repair", current_stage=stage)
        fixed_manifest(directory, data)
        raise


def audit_rejected_analysis(directory, data, stage):
    if not stage.startswith("analysis_"):
        return False
    attempts = data["stages"][stage]["attempts"]
    if not attempts or "formal output diverged:" not in Path(attempts[-1]["log"]).read_text():
        return False
    model = stage.split("_")[1]
    raw = completed_raw(data, f"formal_{model}")
    command = [str(PYTHON), "-B", str(EXP / "audit_formal.py"), str(raw)]
    output = subprocess.check_output(command, cwd=ROOT, text=True)
    path, digest = output.strip().rsplit(" ", 1)
    data["stages"][stage]["diagnostic"] = dict(command=command, summary=path, sha256=digest)
    fixed_manifest(directory, data)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare", action="store_true", help="freeze CPU-verified identities without starting a stage")
    actions.add_argument("--run", action="store_true", help="wait for M24 and continue the validated GPU workflow")
    parser.add_argument("--retry", choices=STAGES, help="retry only this diagnosed failed stage, retaining its prior attempt")
    parser.add_argument("--m24-recovery", type=Path, default=RECOVERY)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/commopt-m25-build-20261201"))
    parser.add_argument("--version", type=int, default=1, help="start a new immutable identity after code repair")
    parser.add_argument("--queue", action="store_true", help="wait for the existing supervisor lock before continuing")
    args = parser.parse_args()
    if args.retry and not args.run:
        parser.error("--retry requires --run")
    if args.queue and not args.run:
        parser.error("--queue requires --run")
    if args.version < 1:
        parser.error("--version must be a positive integer")
    recovery, build = args.m24_recovery.resolve(), args.build_dir.resolve()
    base = RESULTS / f"workflow_{recovery.name}"
    directory = base if args.version == 1 else base.with_name(f"{base.name}_v{args.version}")
    predecessor = None
    if args.version > 1:
        previous = base if args.version == 2 else base.with_name(f"{base.name}_v{args.version - 1}")
        predecessor = previous / "manifest.json"
    manifest = directory / "manifest.json"
    if not (args.prepare or args.run):
        if not manifest.exists():
            print(f"Uninitialized workflow: {manifest}")
        else:
            data = READ(manifest)
            print(json.dumps(dict(manifest=str(manifest), state=data["state"], stage=data.get("current_stage"),
                                  stages={k: v["state"] for k, v in data["stages"].items()}), indent=2))
        return
    directory.mkdir(parents=True, exist_ok=True)
    with (base / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if args.queue else fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = READ(manifest) if manifest.exists() else initialize(directory, recovery, build, predecessor)
        if data["m24_recovery"] != str(recovery) or data["build"] != str(build):
            raise ValueError("workflow inputs differ from the existing journal")
        if args.run:
            data["supervisor"] = dict(pid=os.getpid(), sid=os.getsid(0), command=[sys.executable, *sys.argv])
            fixed_manifest(directory, data)
            output_rejected = []
            for stage in STAGES:
                try:
                    advance(directory, data, stage, args.retry)
                except RuntimeError:
                    if not audit_rejected_analysis(directory, data, stage):
                        raise
                    output_rejected.append(stage)
            data.update(state="output_mismatch" if output_rejected else "complete",
                        current_stage=None, output_rejected=output_rejected)
            fixed_manifest(directory, data)
        print(manifest)


if __name__ == "__main__":
    main()
