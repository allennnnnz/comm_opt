"""E02 orchestrator: 12 independent eight-GPU launches of the three-way (stock / prototype / consistent) benchmark."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import sys

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M21 = EXP.parent / "M21_concurrent_decode"
M23 = EXP.parent / "M23_peer_send_order"
M20 = EXP.parent / "M20_single_pass_read"
s = importlib.util.spec_from_file_location("m21_run", M21 / "run.py")
m21r = importlib.util.module_from_spec(s)
s.loader.exec_module(m21r)

SRC = {"bench.py": EXP / "bench.py", "run.py": EXP / "run.py", "analyze.py": EXP / "analyze.py",
       "bench_m21.py": M21 / "bench.py", "bench_m20.py": M20 / "bench.py",
       "controlled.cu": M20 / "kernels/controlled.cu", "m25_kernel.cu": None}
M21_RESULT = ROOT / "results/M21_concurrent_decode/20261129_113627_953781"
M23_RESULT = ROOT / "results/M23_peer_send_order/20261129_142403_430509"


def check_prebuilt(root, result, names):
    recorded = json.loads((result / "build.json").read_text())["extensions"]
    current = json.loads((root / "build.json").read_text())["extensions"]
    out = {}
    for n in names:
        h = m21r.sha256(root / "ext" / n / f"{n}.so")
        if not (h == current[n] == recorded[n]):
            raise RuntimeError(f"prebuilt extension {n} differs from the recorded M21/M23 build")
        out[n] = h
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m21-prepared", type=Path, default=Path("/tmp/m21-prepare-ek6axkrf"))
    p.add_argument("--m23-prepared", type=Path, default=Path("/tmp/m23-prepare-57wbejnp"))
    p.add_argument("--m25-build", type=Path, default=Path("/tmp/commopt-m25-build-20261201-v3"))
    p.add_argument("--python", type=Path, default=ROOT / ".venv-vllm/bin/python")
    p.add_argument("--launches", type=int, default=12)
    p.add_argument("--smoke", action="store_true", help="one launch only, output under smoke_<time>")
    p.add_argument("--seeds", help="comma list overriding launch seeds (smoke)")
    a = p.parse_args()
    python, cuda_home = a.python.absolute(), Path("/usr/local/cuda")
    env = dict(os.environ)
    env.update(CUDA_HOME=str(cuda_home), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=m21r.VISIBLE,
               PATH=f"{python.parent}:{cuda_home / 'bin'}:{os.environ.get('PATH', '')}",
               TORCH_CUDA_ARCH_LIST="8.0", PYTHONDONTWRITEBYTECODE="1")
    software = m21r.compatible_environment(python, cuda_home, {**env, "CUDA_VISIBLE_DEVICES": ""})
    m21_ext = a.m21_prepared / "ext"
    m23_ext = a.m23_prepared / "ext"
    m25 = a.m25_build.resolve(strict=True)
    hashes = dict(m21=check_prebuilt(a.m21_prepared, M21_RESULT, ["m21_one_5120", "m21_one_8192"]),
                  m23=check_prebuilt(a.m23_prepared, M23_RESULT, ["m23_d"]),
                  m25_manifest=m21r.sha256(m25 / "manifest.json"))
    inventory = m21r.gpu_inventory()
    m21r.require_idle(inventory)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "results" / EXP.name / (("smoke_" if a.smoke else "") + stamp)
    out.mkdir(parents=True, exist_ok=False)
    src = out / "source"
    src.mkdir()
    SRC["m25_kernel.cu"] = m25 / "controlled_m25.cu"
    for name, path in SRC.items():
        shutil.copyfile(path, src / name)
    shutil.copyfile(m25 / "manifest.json", out / "m25_build_manifest.json")
    m21r.write_json(out / "source_hashes.json", {n: m21r.sha256(src / n) for n in SRC})
    m21r.write_json(out / "environment.json", dict(
        software, started_utc=m21r.utc_now(), hostname=socket.gethostname(), ext_hashes=hashes,
        commit=m21r.check_output(["git", "rev-parse", "HEAD"]).strip(), gpu_initial=inventory,
        topology=m21r.check_output(["nvidia-smi", "topo", "-m"]),
        clocks=m21r.check_output(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.max.sm", "--format=csv"])))
    spec = importlib.util.spec_from_file_location("e02_bench", src / "bench.py")
    sys.path.insert(0, str(src))
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else bench.launch_order()[:a.launches]
    cmds = {sd: m21r.launch_command(python, 900, src / "bench.py", "--seed", sd, "--m21-ext", m21_ext,
                                    "--m23-ext", m23_ext, "--m25-build", m25, "--out", out / f"launch_{sd:02d}.json")
            for sd in seeds}
    m21r.write_json(out / "schedule.json", dict(launch_order=seeds, commands=cmds, launch_seed=bench.LAUNCH_SEED))
    done, err = 0, ""
    try:
        for sd, cmd in cmds.items():
            tag = f"launch_{sd:02d}"
            m21r.execute(out, tag, cmd, inventory, env)
            d = json.loads((out / f"{tag}.json").read_text())
            if d["complete"] is not True or d["error"] or len(d["rows"]) != 42:
                raise RuntimeError(f"{tag}: incomplete data")
            done += 1
            print(f"E02 launch {done}/{len(cmds)} ({tag}) complete", flush=True)
    except BaseException as exc:
        err = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        m21r.write_json(out / "status.json", dict(complete=done == len(cmds) and not err, completed=done,
                                                   expected=len(cmds), error=err, ended_utc=m21r.utc_now()))


if __name__ == "__main__":
    main()
