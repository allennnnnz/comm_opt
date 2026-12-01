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
IMPLEMENTATION = "vllm_0_33_tp8_ar_and_rms_rounding"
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
    source = replace_once(source, "#include <cuda_fp16.h>",
                          "#include <cuda_fp16.h>\n#include <cub/block/block_reduce.cuh>\n"
                          "#include <cuda/std/functional>")
    source = replace_once(source, "constexpr int THREADS = ROW_UNITS;",
                          "constexpr int THREADS = 1024;  // Stock RMSNorm block width for decode.")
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
    unpack = r"""template <typename T>
__device__ __forceinline__ void unpack8(float* f, const uint4& v) {
  const typename Pair<T>::t* h = reinterpret_cast<const typename Pair<T>::t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = Pair<T>::f2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}
"""
    source = replace_once(source, "template <typename T>\n__device__ __forceinline__ uint4 pack8",
                          unpack + "template <typename T>\n__device__ __forceinline__ uint4 pack8")
    source = replace_once(source, "const int lane = threadIdx.x & 31, part = lane & 7, sub = lane >> 3, warp = threadIdx.x >> 5;",
                          "const int lane = threadIdx.x & 31, part = lane & 7, sub = lane >> 3, warp = threadIdx.x >> 5;\n"
                          "  const bool stock_two_stage = a.T * H * sizeof(T) >= 256 * 1024;\n"
                          "  const int stock_packs_per_rank = a.T * ROW_UNITS / NG;")
    source = replace_once(source, "  __shared__ float red[THREADS / 32];",
                          "  using StockReduce = cub::BlockReduce<float, THREADS>;\n"
                          "  __shared__ typename StockReduce::TempStorage stock_reduce;\n"
                          "  __shared__ float second_variance[READ_ROUNDS == 2 ? READ_STRIDE : 1];")
    source = replace_once(source, "    // Extra warps contribute zero in the two-round build and still enter the block reduction.\n", "")
    source = replace_once(
        source,
        """        uint4 v[NG];
#pragma unroll
        for (int k = 0; k < NG; ++k) v[k] = reinterpret_cast<const uint4*>(a.x[k] + (size_t)row * H)[u];
        float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < NG; ++k) add8<T>(f, v[k]);
        uint4* rp = reinterpret_cast<uint4*>(a.residual + (size_t)row * H) + u;
        add8<T>(f, *rp);""",
        """        // Reconstruct the stock flattened pack owner before summing the TP shards.
        const int owner = stock_two_stage ? (row * ROW_UNITS + u) / stock_packs_per_rank : 0;
        uint4 v[NG];
#pragma unroll
        for (int k = 0; k < NG; ++k) {
          const int peer = (owner + k) & (NG - 1);
          v[k] = reinterpret_cast<const uint4*>(a.x[peer] + (size_t)row * H)[u];
        }
        float f[8];
        unpack8<T>(f, v[0]);
#pragma unroll
        for (int k = 1; k < NG; ++k) add8<T>(f, v[k]);
        uint4* rp = reinterpret_cast<uint4*>(a.residual + (size_t)row * H) + u;
        const uint4 ar = pack8<T>(f);
        unpack8<T>(f, ar);
        add8<T>(f, *rp);""",
    )
    source = replace_once(source,
                          """        float z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        add8<T>(z, rv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[q][i] = z[i];
          ss += z[i] * z[i];
        }""",
                          """        float* z = acc[q];
        unpack8<T>(z, rv);
        float squares = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          squares += z[i] * z[i] + z[i + 1] * z[i + 1];
        }
        if (q == 0) ss = squares;
        else second_variance[threadIdx.x] = squares;""")
    source = replace_once(source,
                          """    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();""",
                          """    if constexpr (READ_ROUNDS == 2) {
      // Keep two read rounds while giving CUB the stock lane mapping.
      __syncthreads();
      if (threadIdx.x >= READ_STRIDE) ss = second_variance[threadIdx.x - READ_STRIDE];
    }
    const float variance = StockReduce(stock_reduce).Reduce(ss, cuda::std::plus<>{}, THREADS);""")
    source = replace_once(source,
                          """    if (warp == 0) {
      float t = lane < THREADS / 32 ? red[lane] : 0.f;
      t = warp_sum(t);
      if (lane == 0) s_rstd = rsqrtf(t / H + a.eps);
    }""",
                          "    if (threadIdx.x == 0) s_rstd = rsqrtf(variance / H + a.eps);")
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
    manifest = {"implementation": IMPLEMENTATION,
                "source_sha256": sha256(SOURCE), "snapshot_sha256": sha256(source),
                "libraries": libraries}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
