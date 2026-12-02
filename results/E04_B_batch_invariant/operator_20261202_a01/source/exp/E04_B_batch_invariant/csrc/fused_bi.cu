// E04 batch-invariant fused all-reduce + residual + RMSNorm (S17 section 4 + section 8).
// Base: exp/M25_vllm_decode/build.py integration_source() applied to exp/M20_single_pass_read/kernels/controlled.cu, snapshot
// csrc/base/controlled_m25_snapshot.cu, sha256 a428bcd66b750830a42e95a4e3d95959eb2e148f9215231b844c9ec5ca34f61c.
// Kept from the base unchanged: start barrier, epoch/flags/landing parity, LL128 push and receive, last-block epoch advance,
// THREADS=1024, BLOCKS=64, slot_rows, READ_STRIDE and peer rotation (D058). Changed (design numbers):
//   4.1 peer input pointers come from a RankData slot in device memory (no input copy under CUDA graphs);
//   4.2 cross-rank sum in absolute rank order k=0..7 (I1);  4.3 residual add via float, rounded once (I2), row kept in smem;
//   4.4 sum of squares per thread idx=t,t+1024,.. with fmaf (SASS of stock kernel: single FFMA), cub::BlockReduce<float,1024>
//       with CubAddOp, IEEE division then separate FADD of eps then rsqrtf (I3);  4.5 out = (z*s)*w (I4).
// Also hosts the two graph-registration helpers of section 5.1: get_graph_ipc_meta, fill_slots.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <tuple>
#include <vector>

#include "vllm_4ba787ec9/cub_helpers.h"  // CubAddOp, verbatim from vLLM 4ba787ec9

namespace {

constexpr int NG = 8, BLOCKS = 64, THREADS = 1024, TRANSFER_WARPS = 16;

struct __align__(16) RankData {  // same definition as vLLM custom_collective_common.cuh:64
  const void* __restrict__ ptrs[16];
};

__device__ __forceinline__ uint32_t ldv32(const uint32_t* p) { return *(const volatile uint32_t*)p; }
__device__ __forceinline__ void stv32(uint32_t* p, uint32_t v) { *(volatile uint32_t*)p = v; }
__device__ __forceinline__ void st_v2(unsigned long long* p, unsigned long long a, unsigned long long b) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" ::"l"(p), "l"(a), "l"(b) : "memory");
}
__device__ __forceinline__ void ld_v2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}

struct Args {
  const RankData* rd;  // 4.1
  unsigned long long* land[NG];
  uint32_t* flags[NG];
  unsigned long long* ctr;
  __half* residual;
  const __half* gamma;
  __half* out;
  int rank, T, H, rows_per, gpr, slot_rows;
  float eps;
};

template <int HIDDEN, int READ_STRIDE, bool ROTATE>
__global__ void __launch_bounds__(THREADS, 1) fused_bi_kernel(Args a) {
  constexpr int ROW_UNITS = HIDDEN / 8;  // 16-byte units
  constexpr int READ_ROUNDS = (ROW_UNITS + READ_STRIDE - 1) / READ_STRIDE;
  static_assert(HIDDEN == 5120 || HIDDEN == 8192, "unsupported fused hidden size");
  static_assert(READ_STRIDE == 512 || READ_STRIDE == ROW_UNITS, "unsupported read stride");
  const RankData dp = *a.rd;  // 4.1
  const unsigned long long epoch = *reinterpret_cast<volatile unsigned long long*>(a.ctr) + 1;
  if (threadIdx.x < NG) {  // start barrier: peers' inputs are ready before anyone pulls
    stv32(&a.flags[threadIdx.x][blockIdx.x * NG + a.rank], (uint32_t)epoch);
    while (ldv32(&a.flags[a.rank][blockIdx.x * NG + threadIdx.x]) != (uint32_t)epoch) {
    }
  }
  __syncthreads();
  const int r = a.rank, H = a.H, PR = H / 4;  // PR: payload u64 per row
  const size_t slot = (size_t)a.slot_rows * a.gpr * 64;  // u64 per source in a landing half
  const size_t off = (epoch & 1) * (size_t)NG * slot;
  const int lane = threadIdx.x & 31, part = lane & 7, sub = lane >> 3, warp = threadIdx.x >> 5;
  const int first = r * a.rows_per;
  const int my_rows = max(0, min(a.T - first, a.rows_per));
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ typename BlockReduce::TempStorage reduce_store;
  __shared__ __align__(16) __half zrow[HIDDEN];  // 4.3
  __shared__ float s_rstd;

  for (int j = blockIdx.x; j < my_rows; j += gridDim.x) {
    const int row = first + j;
    // ---- 4.2 / 4.3: pull all 8 peers, sum in rank order 0..7, round, add residual, keep z in smem
#pragma unroll
    for (int q = 0; q < READ_ROUNDS; ++q) {
      const int u = threadIdx.x + q * READ_STRIDE;
      if (threadIdx.x < READ_STRIDE && u < ROW_UNITS) {
        uint4 v[NG];
#pragma unroll
        for (int k = 0; k < NG; ++k)
          v[k] = reinterpret_cast<const uint4*>(static_cast<const __half*>(dp.ptrs[k]) + (size_t)row * H)[u];
        float acc[8];
#pragma unroll
        for (int k = 0; k < NG; ++k) {  // acc = float(x_0); acc += float(x_k), k = 1..7 (absolute rank order)
          const __half2* h = reinterpret_cast<const __half2*>(&v[k]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 t = __half22float2(h[i]);
            if (k == 0) {
              acc[2 * i] = t.x;
              acc[2 * i + 1] = t.y;
            } else {
              acc[2 * i] += t.x;
              acc[2 * i + 1] += t.y;
            }
          }
        }
        uint4* rp = reinterpret_cast<uint4*>(a.residual + (size_t)row * H) + u;
        const uint4 rv_in = *rp;
        const __half* rh = reinterpret_cast<const __half*>(&rv_in);
        uint4 zv;
        __half* zh = reinterpret_cast<__half*>(&zv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const __half y = __float2half_rn(acc[i]);  // AR output dtype
          zh[i] = __float2half_rn(__half2float(y) + __half2float(rh[i]));  // I2: float add, one rounding
        }
        *rp = zv;
        *(reinterpret_cast<uint4*>(zrow) + u) = zv;
      }
    }
    __syncthreads();
    // ---- 4.4: sum of squares, thread t owns idx = t, t+1024, ...
    float v = 0.f;
    for (int idx = threadIdx.x; idx < H; idx += THREADS) {
      const float x = __half2float(zrow[idx]);
      v = __fmaf_rn(x, x, v);
    }
    v = BlockReduce(reduce_store).Reduce(v, CubAddOp{}, THREADS);
    if (threadIdx.x == 0) {
      const float q = __fdiv_rn(v, (float)H);
      const float d = __fadd_rn(q, a.eps);
      s_rstd = rsqrtf(d);
    }
    __syncthreads();
    const float s = s_rstd;
    // ---- 4.5: out = (z * s) * w
#pragma unroll
    for (int q = 0; q < READ_ROUNDS; ++q) {
      const int u = threadIdx.x + q * READ_STRIDE;
      if (threadIdx.x < READ_STRIDE && u < ROW_UNITS) {
        const uint4 zv = *(reinterpret_cast<const uint4*>(zrow) + u);
        const uint4 wv = reinterpret_cast<const uint4*>(a.gamma)[u];
        const __half* zh = reinterpret_cast<const __half*>(&zv);
        const __half* wh = reinterpret_cast<const __half*>(&wv);
        uint4 ov;
        __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          oh[i] = __float2half_rn(__fmul_rn(__fmul_rn(__half2float(zh[i]), s), __half2float(wh[i])));
        reinterpret_cast<uint4*>(a.out + (size_t)row * H)[u] = ov;
      }
    }
    __syncthreads();  // the whole row is in the local output before it is pushed (and zrow is free for the next row)
    const unsigned long long* src = reinterpret_cast<const unsigned long long*>(a.out + (size_t)row * H);
    const int peer_rotation = ROTATE ? j % (NG - 1) : 0;
    for (int g = warp; warp < TRANSFER_WARPS && g < a.gpr; g += TRANSFER_WARPS) {
      const int i0 = (g * 4 + sub) * 15 + part * 2;
      const unsigned long long va = i0 < PR ? src[i0] : 0ull;
      const unsigned long long vb = part == 7 ? epoch : (i0 + 1 < PR ? src[i0 + 1] : 0ull);
#pragma unroll
      for (int i = 1; i < NG; ++i) {
        int k;
        if (ROTATE) {
          const int shifted = i + peer_rotation;
          const int peer_offset = shifted < NG ? shifted : shifted - (NG - 1);
          k = (r + peer_offset) % NG;
        } else {
          k = (r + i) % NG;
        }
        st_v2(a.land[k] + off + (size_t)r * slot + ((size_t)j * a.gpr + g) * 64 + 2 * lane, va, vb);
      }
    }
  }

  // phase 2 (unchanged from the base): all-gather receive, polling the epoch flags in this rank's landing area
  const int gw = blockIdx.x * TRANSFER_WARPS + warp, nw = gridDim.x * TRANSFER_WARPS;
  const int per_src = a.rows_per * a.gpr;
  for (int idx = gw; warp < TRANSFER_WARPS && idx < (NG - 1) * per_src; idx += nw) {
    const int s = (r + 1 + idx / per_src) % NG, rem = idx % per_src, jl = rem / a.gpr, g = rem % a.gpr;
    const int row = s * a.rows_per + jl;
    if (row >= a.T) continue;  // warp-uniform
    const unsigned long long* gp = a.land[r] + off + (size_t)s * slot + (size_t)rem * 64;
    unsigned long long va, vb;
    do {
      ld_v2(gp + 2 * lane, va, vb);
    } while (!__all_sync(0xffffffffu, part != 7 || vb == epoch));
    unsigned long long* dst = reinterpret_cast<unsigned long long*>(a.out + (size_t)row * H);
    const int i0 = (g * 4 + sub) * 15 + part * 2;
    if (i0 < PR) dst[i0] = va;
    if (part != 7 && i0 + 1 < PR) dst[i0 + 1] = vb;
  }
  __syncthreads();
  if (threadIdx.x == 0) {  // the last block of this call advances the global epoch for the next call
    unsigned int* done = reinterpret_cast<unsigned int*>(a.ctr + 1);
    if (atomicAdd(done, 1u) == gridDim.x - 1) {
      *done = 0u;
      a.ctr[0] = epoch;
    }
  }
}

}  // namespace

// rd: device address of the RankData slot (8 peer input pointers). route: 0 = H5120 one round, 1 = H8192 one round,
// 2 = H8192 two rounds with rotated push (same three variants as M25 dispatch.KERNELS).
void fused_ar_norm(int64_t rd, const std::vector<int64_t>& land_ptrs, const std::vector<int64_t>& flag_ptrs,
                   torch::Tensor ctr, torch::Tensor residual, torch::Tensor gamma, torch::Tensor out, int64_t rank,
                   int64_t T, int64_t H, double eps, int64_t ctas, int64_t rows_per, int64_t gpr, int64_t slot_rows,
                   int64_t route) {
  TORCH_CHECK(land_ptrs.size() == NG && flag_ptrs.size() == NG && ctas == BLOCKS, "needs 8 ranks and 64 blocks");
  TORCH_CHECK(residual.scalar_type() == torch::kHalf && out.scalar_type() == torch::kHalf &&
                  gamma.scalar_type() == torch::kHalf,
              "fp16 only");
  TORCH_CHECK(rows_per > 0 && slot_rows >= rows_per, "invalid landing slot");
  Args a{};
  a.rd = reinterpret_cast<const RankData*>(rd);
  for (int k = 0; k < NG; ++k) {
    a.land[k] = reinterpret_cast<unsigned long long*>(land_ptrs[k]);
    a.flags[k] = reinterpret_cast<uint32_t*>(flag_ptrs[k]);
  }
  a.ctr = reinterpret_cast<unsigned long long*>(ctr.data_ptr<int64_t>());
  a.residual = reinterpret_cast<__half*>(residual.data_ptr());
  a.gamma = reinterpret_cast<const __half*>(gamma.data_ptr());
  a.out = reinterpret_cast<__half*>(out.data_ptr());
  a.rank = (int)rank;
  a.T = (int)T;
  a.H = (int)H;
  a.rows_per = (int)rows_per;
  a.gpr = (int)gpr;
  a.slot_rows = (int)slot_rows;
  a.eps = (float)eps;
  const at::cuda::OptionalCUDAGuard guard(residual.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (route == 0) {
    TORCH_CHECK(H == 5120, "route 0 needs H=5120");
    fused_bi_kernel<5120, 640, false><<<BLOCKS, THREADS, 0, stream>>>(a);
  } else if (route == 1) {
    TORCH_CHECK(H == 8192, "route 1 needs H=8192");
    fused_bi_kernel<8192, 1024, false><<<BLOCKS, THREADS, 0, stream>>>(a);
  } else if (route == 2) {
    TORCH_CHECK(H == 8192, "route 2 needs H=8192");
    fused_bi_kernel<8192, 512, true><<<BLOCKS, THREADS, 0, stream>>>(a);
  } else {
    TORCH_CHECK(false, "unknown route");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Section 5.1 helper 1: for each pointer (a captured partial), the IPC handle of its allocation base and the offset into it
// (same as vllm::CustomAllreduce::get_graph_buffer_ipc_meta).
std::tuple<std::vector<std::vector<int64_t>>, std::vector<int64_t>> get_graph_ipc_meta(const std::vector<int64_t>& ptrs) {
  std::vector<std::vector<int64_t>> handles;
  std::vector<int64_t> offsets;
  for (int64_t p : ptrs) {
    void* base = nullptr;
    TORCH_CHECK(cuPointerGetAttribute(&base, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, (CUdeviceptr)p) == CUDA_SUCCESS,
                "failed to get pointer attr");
    cudaIpcMemHandle_t h;
    C10_CUDA_CHECK(cudaIpcGetMemHandle(&h, base));
    const char* b = reinterpret_cast<const char*>(&h);
    handles.emplace_back(b, b + sizeof(h));
    offsets.push_back((int64_t)((char*)p - (char*)base));
  }
  return {handles, offsets};
}

// Section 5.1 helper 2: open a peer's IPC handle (lazy peer access); returns the base pointer in this process.
int64_t open_ipc_handle(const std::vector<int64_t>& handle) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(handle.size() == sizeof(h), "bad handle size");
  char* b = reinterpret_cast<char*>(&h);
  for (size_t i = 0; i < handle.size(); ++i) b[i] = (char)handle[i];
  void* p = nullptr;
  C10_CUDA_CHECK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(p);
}

// Section 5.1 helper 3: write the RankData slots [slot_base_index, ...) with one cudaMemcpy. peer_ptrs: [n][8].
void fill_slots(torch::Tensor rank_data, int64_t slot_base_index, const std::vector<std::vector<int64_t>>& peer_ptrs) {
  TORCH_CHECK(rank_data.scalar_type() == torch::kUInt8, "rank_data must be uint8");
  const size_t n = peer_ptrs.size();
  TORCH_CHECK((size_t)(slot_base_index + n) * sizeof(RankData) <= (size_t)rank_data.numel(), "rank data overflow");
  std::vector<RankData> host(n);
  for (size_t i = 0; i < n; ++i) {
    TORCH_CHECK(peer_ptrs[i].size() == NG, "need 8 peers");
    for (int k = 0; k < 16; ++k) host[i].ptrs[k] = k < NG ? reinterpret_cast<const void*>(peer_ptrs[i][k]) : nullptr;
  }
  if (n == 0) return;
  C10_CUDA_CHECK(cudaMemcpy(rank_data.data_ptr<uint8_t>() + slot_base_index * sizeof(RankData), host.data(),
                            n * sizeof(RankData), cudaMemcpyHostToDevice));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_ar_norm", &fused_ar_norm);
  m.def("get_graph_ipc_meta", &get_graph_ipc_meta);
  m.def("open_ipc_handle", &open_ipc_handle);
  m.def("fill_slots", &fill_slots);
}
