// Adapted from M19 v0_stamped: start barrier -> pull reduce-scatter by token rows -> residual add + RMSNorm on the
// rows this GPU owns -> push all-gather of the normalized rows with LL128 lines (8-byte epoch flag per 128-byte line),
// no mid barrier. TP=8, fp16 or bf16 (one kernel instance per type). Built as a PyTorch extension (torch.utils.cpp_extension.load).
//
// Buffers (all but ctr/residual/gamma/out are PyTorch symmetric memory, addressed through per-rank pointer lists):
//   x[k]      rank k's input, T x H fp16 (peers pull from it)
//   land[k]   rank k's landing area: 2 (epoch parity) x 8 sources x rows_per x gpr groups x 64 u64
//   flags[k]  rank k's start-barrier flags: one slot per block index and peer
//   ctr       local: ctr[0] = global epoch (u64), ctr[1] = number of blocks finished in this call (u32). Every
//             block reads the same epoch; the last block to finish resets the count and advances the epoch, so
//             the epoch no longer depends on how many blocks a call uses (M14/M15 counted per block, which
//             diverges when calls with different block counts are interleaved, e.g. one CUDA graph per batch size)
//   residual  local T x H fp16; only this rank's rows are read and written (residual kept sharded, as LMDeploy)
//   out       local T x H fp16, normalized output for all rows
// Why no mid barrier is needed: a rank finishes only after receiving all 7 peers' all-gather data, and every peer
// sends it only after it has pulled from every rank's input; so no one is still reading x when the next call's
// producer overwrites it, and landing halves alternate by epoch parity (epoch e+2 is written only after the receiver
// finished e, since every rank receives from every rank each epoch).
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/block/block_reduce.cuh>
#include <cuda/std/functional>
#include <torch/extension.h>

#include <vector>

#ifndef M20_STAMPS
#define M20_STAMPS 0
#endif
#ifndef FUSED_HIDDEN
#define FUSED_HIDDEN 5120
#endif
#ifndef FUSED_ROTATE_PEERS
#define FUSED_ROTATE_PEERS 0
#endif

namespace {

constexpr int NG = 8, BLOCKS = 64, HIDDEN = FUSED_HIDDEN;
constexpr int ROW_UNITS = HIDDEN / 8;  // 16-byte units
constexpr int THREADS = 1024;  // Stock RMSNorm block width for decode.
constexpr int TRANSFER_WARPS = 16;  // same LL128 assignment as the 512-thread prototype
static_assert(HIDDEN == 5120 || HIDDEN == 8192, "unsupported fused hidden size");
static_assert(READ_STRIDE == 512 || READ_STRIDE == ROW_UNITS, "unsupported read stride");
constexpr int READ_ROUNDS = (ROW_UNITS + READ_STRIDE - 1) / READ_STRIDE;

#if M20_STAMPS
constexpr int MAXB = 128, CAP = 2048, NS = 8;  // stamps: [CAP][MAXB][NS]
long long* g_stamps = nullptr;
#endif

#if M20_STAMPS == 2
#define M20_CLOCK_AT(point) do { if (threadIdx.x == 0) st[point] = clock64(); } while (0)
#elif M20_STAMPS
#define M20_CLOCK_AT(point) do { st[point] = clock64(); } while (0)
#endif

// the only type-dependent code: 16-bit pairs <-> fp32
template <typename T>
struct Pair;
template <>
struct Pair<half> {
  using t = __half2;
  static __device__ __forceinline__ float2 f2(t v) { return __half22float2(v); }
  static __device__ __forceinline__ t pk(float a, float b) { return __floats2half2_rn(a, b); }
};
template <>
struct Pair<__nv_bfloat16> {
  using t = __nv_bfloat162;
  static __device__ __forceinline__ float2 f2(t v) { return __bfloat1622float2(v); }
  static __device__ __forceinline__ t pk(float a, float b) { return __floats2bfloat162_rn(a, b); }
};

struct Args {  // element pointers are 16-bit; the kernel moves them as raw 16-byte units
  const uint16_t* x[NG];
  unsigned long long* land[NG];
  uint32_t* flags[NG];
  unsigned long long* ctr;
  uint16_t* residual;
  const uint16_t* gamma;
  uint16_t* out;
  int rank, T, H, rows_per, gpr, slot_rows;
  float eps;
#if M20_STAMPS
  long long* stamps;
#endif
};

__device__ __forceinline__ uint32_t ldv32(const uint32_t* p) { return *(const volatile uint32_t*)p; }
__device__ __forceinline__ void stv32(uint32_t* p, uint32_t v) { *(volatile uint32_t*)p = v; }
__device__ __forceinline__ void st_v2(unsigned long long* p, unsigned long long a, unsigned long long b) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" ::"l"(p), "l"(a), "l"(b) : "memory");
}
__device__ __forceinline__ void ld_v2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
template <typename T>
__device__ __forceinline__ void add8(float* f, const uint4& v) {
  const typename Pair<T>::t* h = reinterpret_cast<const typename Pair<T>::t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = Pair<T>::f2(h[i]);
    f[2 * i] += t.x;
    f[2 * i + 1] += t.y;
  }
}
template <typename T>
__device__ __forceinline__ void unpack8(float* f, const uint4& v) {
  const typename Pair<T>::t* h = reinterpret_cast<const typename Pair<T>::t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = Pair<T>::f2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}
template <typename T>
__device__ __forceinline__ uint4 pack8(const float* f) {
  uint4 v;
  typename Pair<T>::t* h = reinterpret_cast<typename Pair<T>::t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = Pair<T>::pk(f[2 * i], f[2 * i + 1]);
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <typename T>
__global__ void __launch_bounds__(THREADS, 1) fused_ar_norm_kernel(Args a) {
  const unsigned long long epoch = *reinterpret_cast<volatile unsigned long long*>(a.ctr) + 1;
#if M20_STAMPS
  long long st[NS];
  M20_CLOCK_AT(0);  // entry
#endif
  if (threadIdx.x < NG) {  // start barrier: peers' inputs are ready before anyone pulls
    stv32(&a.flags[threadIdx.x][blockIdx.x * NG + a.rank], (uint32_t)epoch);
    while (ldv32(&a.flags[a.rank][blockIdx.x * NG + threadIdx.x]) != (uint32_t)epoch) {
    }
  }
  __syncthreads();
#if M20_STAMPS
  M20_CLOCK_AT(1);  // after start barrier
  if (M20_STAMPS != 2 || threadIdx.x == 0)
    st[2] = st[3] = st[4] = st[5] = st[1];  // blocks without a row skip phase 1
#endif
  const int r = a.rank, H = a.H, PR = H / 4;  // PR: payload u64 per row
  const size_t slot = (size_t)a.slot_rows * a.gpr * 64;  // u64 per source in a landing half
  const size_t off = (epoch & 1) * (size_t)NG * slot;
  const int lane = threadIdx.x & 31, part = lane & 7, sub = lane >> 3, warp = threadIdx.x >> 5;
  const bool stock_two_stage = a.T * H * sizeof(T) >= 256 * 1024;
  const int stock_packs_per_rank = a.T * ROW_UNITS / NG;
  const int first = r * a.rows_per;
  const int my_rows = max(0, min(a.T - first, a.rows_per));
  using StockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ typename StockReduce::TempStorage stock_reduce;
  __shared__ float second_variance[READ_ROUNDS == 2 ? READ_STRIDE : 1];
  __shared__ float s_rstd;

  // phase 1: reduce-scatter (pull) + residual + RMSNorm for this rank's rows, then push them
  for (int j = blockIdx.x; j < my_rows; j += gridDim.x) {
    const int row = first + j;
    float acc[READ_ROUNDS][8];
    float ss = 0.f;
#pragma unroll
    for (int q = 0; q < READ_ROUNDS; ++q) {
      const int u = threadIdx.x + q * READ_STRIDE;
      if (threadIdx.x < READ_STRIDE && u < ROW_UNITS) {
        // Reconstruct the stock flattened pack owner before summing the TP shards.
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
        add8<T>(f, *rp);
        const uint4 rv = pack8<T>(f);  // residual is stored in fp16; the norm uses the stored values (as vLLM)
        *rp = rv;
        float* z = acc[q];
        unpack8<T>(z, rv);
        float squares = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          squares += z[i] * z[i] + z[i + 1] * z[i + 1];
        }
        if (q == 0) ss = squares;
        else second_variance[threadIdx.x] = squares;
      }
    }
    if constexpr (READ_ROUNDS == 2) {
      // Keep two read rounds while giving CUB the stock lane mapping.
      __syncthreads();
      if (threadIdx.x >= READ_STRIDE) ss = second_variance[threadIdx.x - READ_STRIDE];
    }
    const float variance = StockReduce(stock_reduce).Reduce(ss, cuda::std::plus<>{}, THREADS);
#if M20_STAMPS
    if (j == (int)blockIdx.x) { M20_CLOCK_AT(2); }  // pull + sum + residual + partial sum of squares
#endif
    if (threadIdx.x == 0) s_rstd = rsqrtf(variance / H + a.eps);
    __syncthreads();
#if M20_STAMPS
    if (j == (int)blockIdx.x) { M20_CLOCK_AT(3); }  // block reduce -> rstd
#endif
    const float rstd = s_rstd;
#pragma unroll
    for (int q = 0; q < READ_ROUNDS; ++q) {
      const int u = threadIdx.x + q * READ_STRIDE;
      if (threadIdx.x < READ_STRIDE && u < ROW_UNITS) {
        float g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        add8<T>(g, reinterpret_cast<const uint4*>(a.gamma)[u]);
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = acc[q][i] * rstd * g[i];
        reinterpret_cast<uint4*>(a.out + (size_t)row * H)[u] = pack8<T>(o);
      }
    }
    __syncthreads();  // the whole row is in the local output before it is pushed
#if M20_STAMPS
    if (j == (int)blockIdx.x) { M20_CLOCK_AT(4); }  // normalized row written
#endif
    const unsigned long long* src = reinterpret_cast<const unsigned long long*>(a.out + (size_t)row * H);
#if FUSED_ROTATE_PEERS
    const int peer_rotation = j % (NG - 1);
#endif
    for (int g = warp; warp < TRANSFER_WARPS && g < a.gpr; g += TRANSFER_WARPS) {
      const int i0 = (g * 4 + sub) * 15 + part * 2;
      const unsigned long long va = i0 < PR ? src[i0] : 0ull;
      const unsigned long long vb = part == 7 ? epoch : (i0 + 1 < PR ? src[i0 + 1] : 0ull);
#pragma unroll
      for (int i = 1; i < NG; ++i) {
#if FUSED_ROTATE_PEERS
        const int shifted = i + peer_rotation;
        const int peer_offset = shifted < NG ? shifted : shifted - (NG - 1);
        const int k = (r + peer_offset) % NG;
#else
        const int k = (r + i) % NG;
#endif
        st_v2(a.land[k] + off + (size_t)r * slot + ((size_t)j * a.gpr + g) * 64 + 2 * lane, va, vb);
      }
    }
#if M20_STAMPS == 1
    __syncthreads();  // legacy stamped build waits for the whole block
#endif
#if M20_STAMPS
    if (j == (int)blockIdx.x) { M20_CLOCK_AT(5); }  // light mode marks only warp 0's progress
#endif
  }

  // phase 2: all-gather receive (poll the epoch flags in this rank's landing area)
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
#if M20_STAMPS
  M20_CLOCK_AT(6);  // all-gather receive done
#endif
  if (threadIdx.x == 0) {  // the last block of this call advances the global epoch for the next call
    // M17: no __threadfence(). Every block read the epoch at kernel start and used it in the start barrier, so the
    // read completed before this atomicAdd; the next call starts only after this kernel ends (stream order).
    unsigned int* done = reinterpret_cast<unsigned int*>(a.ctr + 1);
    if (atomicAdd(done, 1u) == gridDim.x - 1) {
      *done = 0u;
      a.ctr[0] = epoch;
    }
#if M20_STAMPS
    M20_CLOCK_AT(7);
    if (a.stamps) {
      long long* o = a.stamps + ((size_t)(epoch % CAP) * MAXB + blockIdx.x) * NS;
      for (int i = 0; i < NS; ++i) o[i] = st[i];
    }
#endif
  }
}

}  // namespace

void fused_ar_norm(const std::vector<int64_t>& x_ptrs, const std::vector<int64_t>& land_ptrs,
                   const std::vector<int64_t>& flag_ptrs, torch::Tensor ctr, torch::Tensor residual,
                   torch::Tensor gamma, torch::Tensor out, int64_t rank, int64_t T, int64_t H, double eps,
                   int64_t ctas, int64_t rows_per, int64_t gpr, int64_t slot_rows) {
  TORCH_CHECK(x_ptrs.size() == NG && land_ptrs.size() == NG && flag_ptrs.size() == NG, "needs 8 ranks");
  TORCH_CHECK(H == HIDDEN, "expected hidden size ", HIDDEN);
  TORCH_CHECK(ctas == BLOCKS, "expected ", BLOCKS, " blocks");
  const auto dt = residual.scalar_type();
  TORCH_CHECK((dt == torch::kHalf || dt == torch::kBFloat16) && out.scalar_type() == dt && gamma.scalar_type() == dt,
              "fp16 or bf16, same type for residual, gamma, out");
  Args a{};
  for (int k = 0; k < NG; ++k) {
    a.x[k] = reinterpret_cast<const uint16_t*>(x_ptrs[k]);
    a.land[k] = reinterpret_cast<unsigned long long*>(land_ptrs[k]);
    a.flags[k] = reinterpret_cast<uint32_t*>(flag_ptrs[k]);
  }
  a.ctr = reinterpret_cast<unsigned long long*>(ctr.data_ptr<int64_t>());
  a.residual = reinterpret_cast<uint16_t*>(residual.data_ptr());
  a.gamma = reinterpret_cast<const uint16_t*>(gamma.data_ptr());
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.rank = (int)rank;
  a.T = (int)T;
  a.H = (int)H;
  a.rows_per = (int)rows_per;
  a.gpr = (int)gpr;
  TORCH_CHECK(rows_per > 0 && slot_rows >= rows_per, "invalid landing slot");
  a.slot_rows = (int)slot_rows;
  a.eps = (float)eps;
#if M20_STAMPS
  a.stamps = g_stamps;
#endif
  auto stream = at::cuda::getCurrentCUDAStream();
  if (dt == torch::kHalf)
    fused_ar_norm_kernel<half><<<BLOCKS, THREADS, 0, stream>>>(a);
  else
    fused_ar_norm_kernel<__nv_bfloat16><<<BLOCKS, THREADS, 0, stream>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#if M20_STAMPS
void set_stamps(torch::Tensor t) {  // int64 [CAP][MAXB][NS] on this rank's GPU
  TORCH_CHECK(t.numel() == (int64_t)CAP * MAXB * NS && t.scalar_type() == torch::kInt64, "stamps: int64 [2048,128,8]");
  g_stamps = reinterpret_cast<long long*>(t.data_ptr<int64_t>());
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_ar_norm", &fused_ar_norm);
#if M20_STAMPS
  m.def("set_stamps", &set_stamps);
#endif
}
