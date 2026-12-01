"""M27 part 2 orchestrator: 12 independent eight-GPU launches of bench_overlap.py (+ optional one nsys overlap launch)."""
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
M21, M23, M20, E02 = (EXP.parent / n for n in ("M21_concurrent_decode", "M23_peer_send_order", "M20_single_pass_read", "E02_B_exact_cost"))
s = importlib.util.spec_from_file_location("m21_run", M21 / "run.py")
m21r = importlib.util.module_from_spec(s)
s.loader.exec_module(m21r)
s = importlib.util.spec_from_file_location("e02_run", E02 / "run.py")
e02r = importlib.util.module_from_spec(s)
s.loader.exec_module(e02r)

SRC = {"bench_overlap.py": EXP / "bench_overlap.py", "run.py": EXP / "run.py", "bench_e02.py": E02 / "bench.py",
       "bench_m21.py": M21 / "bench.py", "bench_m20.py": M20 / "bench.py",
       "controlled.cu": M20 / "kernels/controlled.cu", "m25_kernel.cu": None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m21-prepared", type=Path, default=Path("/tmp/m21-prepare-ek6axkrf"))
    p.add_argument("--m23-prepared", type=Path, default=Path("/tmp/m23-prepare-57wbejnp"))
    p.add_argument("--m25-build", type=Path, default=Path("/tmp/commopt-m25-build-20261201-v3"))
    p.add_argument("--python", type=Path, default=ROOT / ".venv-vllm/bin/python")
    p.add_argument("--launches", type=int, default=12)
    p.add_argument("--smoke", action="store_true", help="one launch, output under smoke_<time>")
    p.add_argument("--ar-priority", action="store_true")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--nsys-cells", help="one nsys-profiled launch of only these cells (mode:kind:tokens,...)")
    a = p.parse_args()
    python, cuda_home = a.python.absolute(), Path("/usr/local/cuda")
    env = dict(os.environ)
    env.update(CUDA_HOME=str(cuda_home), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=m21r.VISIBLE,
               PATH=f"{python.parent}:{cuda_home / 'bin'}:{os.environ.get('PATH', '')}",
               TORCH_CUDA_ARCH_LIST="8.0", PYTHONDONTWRITEBYTECODE="1")
    software = m21r.compatible_environment(python, cuda_home, {**env, "CUDA_VISIBLE_DEVICES": ""})
    m25 = a.m25_build.resolve(strict=True)
    hashes = dict(m21=e02r.check_prebuilt(a.m21_prepared, e02r.M21_RESULT, ["m21_one_5120", "m21_one_8192"]),
                  m23=e02r.check_prebuilt(a.m23_prepared, e02r.M23_RESULT, ["m23_d"]),
                  m25_manifest=m21r.sha256(m25 / "manifest.json"))
    inventory = m21r.gpu_inventory()
    m21r.require_idle(inventory)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    prefix = "smoke_" if a.smoke else ("nsys_" if a.nsys_cells else "")
    out = ROOT / "results" / EXP.name / (prefix + stamp)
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
    spec = importlib.util.spec_from_file_location("bench_overlap", src / "bench_overlap.py")
    sys.path.insert(0, str(src))
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    seeds = bench.launch_order()[:1 if (a.smoke or a.nsys_cells) else a.launches]
    cmds = {}
    for sd in seeds:
        extra = (["--nsys-cells", a.nsys_cells] if a.nsys_cells else []) + (["--ar-priority"] if a.ar_priority else [])
        cmd = m21r.launch_command(python, a.timeout, src / "bench_overlap.py", "--seed", sd, "--m21-ext", a.m21_prepared / "ext",
                                  "--m23-ext", a.m23_prepared / "ext", "--m25-build", m25,
                                  "--out", out / f"launch_{sd:02d}.json", *extra)
        if a.nsys_cells:
            cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none",
                   "--trace-fork-before-exec=true", "-o", str(out / f"nsys_launch_{sd:02d}")] + cmd
        cmds[sd] = cmd
    m21r.write_json(out / "schedule.json", dict(launch_order=seeds, commands=cmds, launch_seed=bench.LAUNCH_SEED))
    done, err = 0, ""
    try:
        for sd, cmd in cmds.items():
            tag = f"launch_{sd:02d}"
            m21r.execute(out, tag, cmd, inventory, env)
            d = json.loads((out / f"{tag}.json").read_text())
            if d["complete"] is not True or d["error"]:
                raise RuntimeError(f"{tag}: incomplete data")
            done += 1
            print(f"M27 launch {done}/{len(cmds)} ({tag}) complete -> {out}", flush=True)
    except BaseException as exc:
        err = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        m21r.write_json(out / "status.json", dict(complete=done == len(cmds) and not err, completed=done,
                                                   expected=len(cmds), error=err, ended_utc=m21r.utc_now()))


if __name__ == "__main__":
    main()
