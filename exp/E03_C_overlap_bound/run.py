"""E03 orchestrator: 32B, stock vs fused, fixed 16/32/64; TPOT launches, nsys launches, gpu-metrics launches."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import sys

EXP = Path(__file__).resolve().parent
M25 = EXP.parent / "M25_vllm_decode"
sys.path.insert(0, str(M25))
import run as m25  # noqa: E402
sys.modules.pop("analyze", None)  # our own analyze.py must not be shadowed
sys.path.remove(str(M25))

m20 = m25.m20
ROOT = m25.ROOT
SIZES = (16, 32, 64)
KINDS = {"tpot": dict(tokens=32, nsys=False, gm=False, reps=3),
         "nsys": dict(tokens=96, nsys=True, gm=False, reps=3),
         "gm": dict(tokens=96, nsys=True, gm=True, reps=1)}
ORDER_SEED = 20261202


def plan(kinds):
    entries = []
    for kind in kinds:
        for rep in range(KINDS[kind]["reps"]):
            for size in SIZES:
                for arm in ("stock", "fused"):
                    entries.append(dict(tag=f"{kind}_{size}_{arm}_r{rep}", kind=kind, size=size, arm=arm, rep=rep,
                                        seed=3100 + 10 * rep + SIZES.index(size)))
    rng = random.Random(ORDER_SEED)
    out = []
    for kind in kinds:  # kinds run in the given order; shuffled within a kind
        group = [e for e in entries if e["kind"] == kind]
        rng.shuffle(group)
        out.extend(group)
    return out


def command_for(out, e, model_path, python):
    k = KINDS[e["kind"]]
    cmd = [str(python), "-B", str(EXP / "e03_workload.py"), "--model-path", str(model_path), "--seed", str(e["seed"]),
           "--size", str(e["size"]), "--output-tokens", str(k["tokens"]), "--out", str(out / f"{e['tag']}.json")]
    if k["nsys"]:
        nsys = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--sample=none",
                "--cpuctxsw=none", "--trace-fork-before-exec=true", "--force-overwrite=false",
                "-o", str(out / f"{e['tag']}")]
        if k["gm"]:
            nsys += ["--gpu-metrics-devices=all", "--gpu-metrics-set=ga100", "--gpu-metrics-frequency=20000"]
        cmd = nsys + cmd
    return ["timeout", "--kill-after=60", "2400"] + cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kinds", default="tpot,nsys,gm")
    p.add_argument("--only", help="comma list of tags (smoke)")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/commopt-m25-build-20261201-v3"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    python, cuda_home = ROOT / ".venv-vllm/bin/python", Path("/usr/local/cuda")
    build = a.build_dir.resolve(strict=True)
    model_path, model_id = m25.check_model(Path("/tmp/commopt-m25-models"), "32B")
    runtime = m25.CXX_RUNTIME.resolve(strict=True)
    build_sha = m25.check_build(build)
    inventory = m20.gpu_inventory()
    m20.require_idle(inventory)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = a.out or ROOT / "results" / "E03_C_overlap_bound" / (("smoke_" if a.smoke else "") + stamp)
    out.mkdir(parents=True, exist_ok=False)
    entries = plan(a.kinds.split(","))
    if a.only:
        keep = a.only.split(",")
        entries = [e for e in entries if e["tag"] in keep]
    m20.write_json(out / "schedule.json", dict(entries=entries, order_seed=ORDER_SEED, kinds=KINDS))
    src = out / "source"
    src.mkdir()
    for f in ("run.py", "e03_workload.py", "README.md"):
        shutil.copyfile(EXP / f, src / f)
    m20.write_json(out / "environment.json", dict(
        model=model_id, build_sha256=build_sha, build=str(build), source_hashes=m25.source_snapshot(),
        cxx_runtime=dict(path=str(runtime), sha256=m25.sha256(runtime)), started_utc=m20.utc_now(),
        repository=m20.check_output(["git", "rev-parse", "HEAD"]).strip(), gpu_initial=inventory,
        nsys=m20.check_output(["nsys", "--version"]).strip(),
        clocks=m20.check_output(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem",
                                 "--format=csv"]),
        topology=m20.check_output(["nvidia-smi", "topo", "-m"])))
    done = 0
    err = ""
    try:
        for e in entries:
            env = dict(os.environ, **m25.ENV)
            for key in ("COMMOPT_M25_TRACE", "COMMOPT_M25_VERIFY", "COMMOPT_M25_DEBUG", "VLLM_CUSTOM_ALLREDUCE_ALGO"):
                env.pop(key, None)
            env.update(PYTHONPATH=str(M25), COMMOPT_M25_FUSED="1" if e["arm"] == "fused" else "0",
                       COMMOPT_M25_BUILD_DIR=str(build), CUDA_HOME=str(cuda_home),
                       PATH=f"{python.parent}:{cuda_home / 'bin'}:{env.get('PATH', '')}", LD_PRELOAD=str(runtime))
            cmd = command_for(out, e, model_path, python)
            m20.write_json(out / f"{e['tag']}.launch.json", dict(command=cmd, entry=e))
            m25.execute_arm_command(out, e["tag"], cmd, inventory, env)
            done += 1
            print(f"E03 {done}/{len(entries)} {e['tag']}", flush=True)
    except BaseException as exc:
        err = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        m20.write_json(out / "status.json", dict(complete=done == len(entries) and not err, completed=done,
                                                  expected=len(entries), error=err, ended_utc=m20.utc_now()))


if __name__ == "__main__":
    main()
