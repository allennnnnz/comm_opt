"""Build reproducible M25-only snapshots of the tested A100 variants."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from commopt_m25.dispatch import KERNELS

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "M20_single_pass_read/kernels/controlled.cu"
BUILD_COMMAND = """
import sys
from torch.utils.cpp_extension import load
name, source, work, *flags = sys.argv[1:]
load(name=name, sources=[source], extra_cuda_cflags=flags,
     build_directory=work, verbose=True, is_python_module=True)
"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"M25 source patch anchor is missing or duplicated: {old}")
    return source.replace(old, new)


def integration_source(source):
    source = replace_once(source, "int rank, T, H, rows_per, gpr;",
                          "int rank, T, H, rows_per, gpr, slot_rows;")
    source = replace_once(source, "(size_t)a.rows_per * a.gpr * 64",
                          "(size_t)a.slot_rows * a.gpr * 64")
    source = replace_once(source, "int64_t ctas, int64_t rows_per, int64_t gpr)",
                          "int64_t ctas, int64_t rows_per, int64_t gpr, int64_t slot_rows)")
    source = replace_once(source, "  a.gpr = (int)gpr;",
                          "  a.gpr = (int)gpr;\n"
                          "  TORCH_CHECK(rows_per > 0 && slot_rows >= rows_per, \"invalid landing slot\");\n"
                          "  a.slot_rows = (int)slot_rows;")
    source = replace_once(
        source,
        "        add8<T>(f, *rp);",
        "        // Match the dtype cast between stock all-reduce and residual addition.\n"
        "        const uint4 ar = pack8<T>(f);\n"
        "#pragma unroll\n"
        "        for (int i = 0; i < 8; ++i) f[i] = 0.f;\n"
        "        add8<T>(f, ar);\n"
        "        add8<T>(f, *rp);",
    )
    return source


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda-home", default="/usr/local/cuda")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"already built: {output}")
    source = output / "controlled_m25.cu"
    source.write_text(integration_source(SOURCE.read_text()))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TORCH_CUDA_ARCH_LIST": "8.0",
           "MAX_JOBS": "1", "CUDA_HOME": args.cuda_home}
    libraries = {}
    for key, (hidden, stride, rotated) in KERNELS.items():
        name = f"commopt_m25_{key}"
        target = output / name
        target.mkdir(exist_ok=True)
        flags = ["-O3", "-DM20_STAMPS=0", f"-DFUSED_HIDDEN={hidden}",
                 f"-DREAD_STRIDE={stride}", f"-DFUSED_ROTATE_PEERS={rotated}"]
        command = [sys.executable, "-B", "-c", BUILD_COMMAND, name, str(source), str(target), *flags]
        with (output / f"{name}.build.log").open("w") as log:
            subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        library = target / f"{name}.so"
        libraries[key] = {"name": name, "path": str(library.relative_to(output)),
                          "sha256": sha256(library), "flags": flags}
        print(f"Built {library}", flush=True)
    manifest = {"implementation": "rounded_ar_fixed_landing_stride",
                "source_sha256": sha256(SOURCE), "snapshot_sha256": sha256(source),
                "libraries": libraries}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
