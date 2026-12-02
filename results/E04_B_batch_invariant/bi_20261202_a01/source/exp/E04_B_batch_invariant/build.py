"""Build the three E04 extensions (S17 section 1) and write manifest.json.

  e04_ar_stock : csrc/bi_custom_ar.cu, E04_FIXED=0 (vLLM 4ba787ec9 header as shipped in 0.33.0)
  e04_ar_fixed : csrc/bi_custom_ar.cu, E04_FIXED=1 (6b013f57 header: absolute rank order)  -> "BI original" all-reduce
  e04_fused_bi : csrc/fused_bi.cu (batch-invariant fused AR + residual + RMSNorm)
Pattern follows exp/M25_vllm_decode/build.py (child python + torch.utils.cpp_extension.load, no GPU needed).
nvcc 13.5, TORCH_CUDA_ARCH_LIST=8.0, -O3, no --use_fast_math, no -fmad=false.
Usage: python build.py [output_dir]   (default: ./build)
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CSRC, VENDOR = HERE / "csrc", HERE / "vendor"
LIBRARIES = {  # name -> (source, extra defines)
    "e04_ar_stock": ("bi_custom_ar.cu", ["-DE04_FIXED=0", "-DE04_NS=e04_ar_stock"]),
    "e04_ar_fixed": ("bi_custom_ar.cu", ["-DE04_FIXED=1", "-DE04_NS=e04_ar_fixed"]),
    "e04_fused_bi": ("fused_bi.cu", []),
}
BUILD_COMMAND = """
import sys
from torch.utils.cpp_extension import load
name, source, work, *flags = sys.argv[1:]
load(name=name, sources=[source], extra_cuda_cflags=flags,
     extra_cflags=[f for f in flags if f.startswith('-I') or f.startswith('-D')],
     extra_ldflags=['-L/usr/local/cuda/lib64/stubs', '-lcuda'],
     build_directory=work, verbose=True, is_python_module=True)
"""


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=HERE / "build")
    parser.add_argument("--cuda-home", default="/usr/local/cuda")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"already built: {output}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TORCH_CUDA_ARCH_LIST": "8.0", "MAX_JOBS": "2",
           "CUDA_HOME": args.cuda_home}
    libraries = {}
    for name, (source, defines) in LIBRARIES.items():
        target = output / name
        target.mkdir(exist_ok=True)
        flags = ["-O3", f"-I{VENDOR}", *defines]
        command = [sys.executable, "-B", "-c", BUILD_COMMAND, name, str(CSRC / source), str(target), *flags]
        with (output / f"{name}.build.log").open("w") as log:
            subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        library = target / f"{name}.so"
        libraries[name] = {"path": str(library.relative_to(output)), "sha256": sha256(library),
                           "source": f"csrc/{source}", "flags": flags + ["-lcuda"]}
        print(f"Built {library}", flush=True)
    sources = {str(p.relative_to(HERE)): sha256(p) for p in sorted(CSRC.rglob("*.cu")) + sorted(VENDOR.rglob("*"))
               if p.is_file() and p.suffix in (".cu", ".cuh", ".h")}
    nvcc = subprocess.run([f"{args.cuda_home}/bin/nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    import torch
    manifest = {"implementation": "e04_bi_fused_v1", "nvcc": nvcc, "torch": torch.__version__,
                "arch": "TORCH_CUDA_ARCH_LIST=8.0", "sources": sources, "libraries": libraries}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
