// E04 phase 1 extension (one PyTorch extension, built twice by ../build.py):
//   (1) vLLM custom all-reduce op set, compiled from the UNMODIFIED upstream header selected by -I
//       (6b013f57 = absolute rank order in the 2-stage kernel; 4ba787ec9 = control that ships in vLLM 0.33.0).
//       Same op names/semantics as torch.ops._C_custom_ar so ../commopt_e04/bi_ar.py can swap them into vllm._custom_ops
//       without rebuilding vLLM. The wrapper mirrors csrc/custom_all_reduce.cu (6b013f57) with plain ATen types.
//   (2) (-DE04_FUSED) batch-invariant fused all-reduce + residual + RMSNorm. Derived from
//       exp/M20_single_pass_read/kernels/controlled.cu (pull reduce-scatter, LL128 epoch push all-gather) but with the
//       arithmetic of vLLM's batch-invariant path:
//         * per element, fp32 sum over ranks 0..7 in absolute order (packed_reduce), rounded once to fp16;
//         * z = fp16 add of residual (stock `scalar_t z += residual`);
//         * thread t owns elements t, t+1024, ... of the row (stock generic fused_add_rms_norm_kernel, block 1024),
//           `variance += x*x`, then cub::BlockReduce<float,1024>, y = (x * rstd) * w rounded to fp16.
//       The input is addressed through a RankData slot (8 peer pointers in device memory): either a slot registered by
//       CustomAllreduce during CUDA-graph capture (graph_slot) or an eager slot owned by the caller.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <tuple>
#include <vector>

#include "custom_all_reduce.cuh"  // found through -I <vendor dir>

#ifdef E04_FUSED
#include <cub/block/block_reduce.cuh>
#include <cuda/std/functional>
#endif

using fptr_t = int64_t;

fptr_t init_custom_ar(const std::vector<fptr_t>& fake_ipc_ptrs, torch::Tensor rank_data, int64_t rank,
                      bool fully_connected) {
  int world_size = fake_ipc_ptrs.size();
  TORCH_CHECK(world_size <= vllm::kMaxCustomCollectiveRanks && world_size % 2 == 0 && rank >= 0 && rank < world_size,
              "bad world size / rank");
  vllm::Signal* ipc_ptrs[vllm::kMaxCustomCollectiveRanks];
  for (int i = 0; i < world_size; i++) ipc_ptrs[i] = reinterpret_cast<vllm::Signal*>(fake_ipc_ptrs[i]);
  return (fptr_t) new vllm::CustomAllreduce(ipc_ptrs, rank_data.data_ptr(), rank_data.numel() * rank_data.element_size(),
                                            rank, world_size, fully_connected);
}

static bool weak_contiguous(const torch::Tensor& t) {
  if (t.is_contiguous()) return true;
  return (int64_t)t.storage().nbytes() - t.storage_offset() * t.element_size() == (int64_t)(t.numel() * t.element_size());
}

void all_reduce(fptr_t _fa, torch::Tensor inp, torch::Tensor out, fptr_t _reg_buffer, int64_t reg_buffer_sz_bytes) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  const at::cuda::OptionalCUDAGuard guard(inp.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && inp.numel() == out.numel());
  TORCH_CHECK(weak_contiguous(out) && weak_contiguous(inp));
  auto input_size = inp.numel() * inp.element_size();
  auto reg_buffer = reinterpret_cast<void*>(_reg_buffer);
  if (reg_buffer) {
    TORCH_CHECK(input_size <= reg_buffer_sz_bytes);
    C10_CUDA_CHECK(cudaMemcpyAsync(reg_buffer, inp.data_ptr(), input_size, cudaMemcpyDeviceToDevice, stream));
  } else {
    reg_buffer = inp.data_ptr();
  }
  switch (out.scalar_type()) {
    case at::ScalarType::Float:
      fa->allreduce<float>(stream, reinterpret_cast<float*>(reg_buffer), reinterpret_cast<float*>(out.data_ptr()),
                           out.numel());
      break;
    case at::ScalarType::Half:
      fa->allreduce<half>(stream, reinterpret_cast<half*>(reg_buffer), reinterpret_cast<half*>(out.data_ptr()),
                          out.numel());
      break;
    case at::ScalarType::BFloat16:
      fa->allreduce<nv_bfloat16>(stream, reinterpret_cast<nv_bfloat16*>(reg_buffer),
                                 reinterpret_cast<nv_bfloat16*>(out.data_ptr()), out.numel());
      break;
    default:
      throw std::runtime_error("custom allreduce only supports float32, float16 and bfloat16");
  }
}

void dispose(fptr_t _fa) { delete reinterpret_cast<vllm::CustomAllreduce*>(_fa); }
int64_t meta_size() { return sizeof(vllm::Signal); }

void register_buffer(fptr_t _fa, const std::vector<fptr_t>& fake_ipc_ptrs) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  TORCH_CHECK((int)fake_ipc_ptrs.size() == fa->world_size_);
  void* ipc_ptrs[vllm::kMaxCustomCollectiveRanks];
  for (size_t i = 0; i < fake_ipc_ptrs.size(); i++) ipc_ptrs[i] = reinterpret_cast<void*>(fake_ipc_ptrs[i]);
  fa->register_buffer(ipc_ptrs);
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>> get_graph_buffer_ipc_meta(fptr_t _fa) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  auto [handle, offsets] = fa->get_graph_buffer_ipc_meta();
  std::vector<int64_t> bytes(handle.begin(), handle.end());
  return std::make_tuple(bytes, offsets);
}

void register_graph_buffers(fptr_t _fa, const std::vector<std::vector<int64_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  std::vector<std::string> bytes;
  bytes.reserve(handles.size());
  for (size_t i = 0; i < handles.size(); i++) bytes.emplace_back(handles[i].begin(), handles[i].end());
  fa->register_graph_buffers(bytes, offsets);
}

std::tuple<fptr_t, torch::Tensor> allocate_shared_buffer_and_handle(int64_t size) {
  int device_index;
  C10_CUDA_CHECK(cudaGetDevice(&device_index));
  void* buffer;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  auto stream = at::cuda::getCurrentCUDAStream(device_index).stream();
  C10_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  C10_CUDA_CHECK(cudaMalloc((void**)&buffer, size));
  C10_CUDA_CHECK(cudaMemsetAsync(buffer, 0, size, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  C10_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  auto handle = torch::empty({(int64_t)sizeof(cudaIpcMemHandle_t)}, torch::dtype(torch::kUInt8).device(torch::kCPU));
  C10_CUDA_CHECK(cudaIpcGetMemHandle((cudaIpcMemHandle_t*)handle.data_ptr(), buffer));
  return std::make_tuple(reinterpret_cast<fptr_t>(buffer), handle);
}

fptr_t open_mem_handle(torch::Tensor mem_handle) {
  void* ipc_ptr;
  C10_CUDA_CHECK(cudaIpcOpenMemHandle((void**)&ipc_ptr, *((const cudaIpcMemHandle_t*)mem_handle.data_ptr()),
                                      cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<fptr_t>(ipc_ptr);
}

void free_shared_buffer(fptr_t buffer) { C10_CUDA_CHECK(cudaFree(reinterpret_cast<void*>(buffer))); }

#ifdef E04_FUSED
namespace {

constexpr int NG = 8, BLOCKS = 64, THREADS = 1024, TRANSFER_WARPS = 16;
static_assert(offsetof(vllm::RankData, ptrs) == 0, "RankData layout (16 pointers, first 8 used)");

__device__ __forceinline__ uint32_t ldv32(const uint32_t* p) { return *(const volatile uint32_t*)p; }
__device__ __forceinline__ void stv32(uint32_t* p, uint32_t v) { *(volatile uint32_t*)p = v; }
__device__ __forceinline__ void st_v2(unsigned long long* p, unsigned long long a, unsigned long long b) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" ::"l"(p), "l"(a), "l"(b) : "memory");
}
__device__ __forceinline__ void ld_v2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}

struct Args {
  const void* const* xslot;  // device pointer to the 8 peer input pointers (a vllm::RankData)
  unsigned long long* land[NG];
  uint32_t* flags[NG];
  unsigned long long* ctr;
  __half* residual;
  const __half* gamma;
  __half* out;
  int rank, T, rows_per, gpr, slot_rows;
  float eps;
};

template <int H, bool ROTATE>
__global__ void __launch_bounds__(THREADS, 1) fused_bi_kernel(Args a) {
  constexpr int ELEMS = H / THREADS, PR = H / 4;
  static_assert(H % THREADS == 0, "hidden must be a multiple of 1024");
  const unsigned long long epoch = *reinterpret_cast<volatile unsigned long long*>(a.ctr) + 1;
  if (threadIdx.x < NG) {  // start barrier: peers' inputs are ready before anyone pulls
    stv32(&a.flags[threadIdx.x][blockIdx.x * NG + a.rank], (uint32_t)epoch);
    while (ldv32(&a.flags[a.rank][blockIdx.x * NG + threadIdx.x]) != (uint32_t)epoch) {
    }
  }
  __syncthreads();
  const __half* x[NG];
#pragma unroll
  for (int k = 0; k < NG; ++k) x[k] = reinterpret_cast<const __half*>(a.xslot[k]);

  const int r = a.rank;
  const size_t slot = (size_t)a.slot_rows * a.gpr * 64;
  const size_t off = (epoch & 1) * (size_t)NG * slot;
  const int lane = threadIdx.x & 31, part = lane & 7, sub = lane >> 3, warp = threadIdx.x >> 5;
  const int first = r * a.rows_per;
  const int my_rows = max(0, min(a.T - first, a.rows_per));
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ typename BlockReduce::TempStorage reduce_store;
  __shared__ float s_rstd;

  for (int j = blockIdx.x; j < my_rows; j += gridDim.x) {
    const int row = first + j;
    float zf[ELEMS];
    float variance = 0.0f;
#pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      const size_t idx = (size_t)row * H + threadIdx.x + e * THREADS;
      float s = __half2float(x[0][idx]);
#pragma unroll
      for (int k = 1; k < NG; ++k) s += __half2float(x[k][idx]);  // fp32, absolute rank order 0..7
      __half z = __float2half_rn(s);                              // AR output dtype
      z = __hadd(z, a.residual[idx]);                             // stock: scalar_t z += residual
      a.residual[idx] = z;
      const float xv = __half2float(z);
      variance += xv * xv;
      zf[e] = xv;
    }
    variance = BlockReduce(reduce_store).Reduce(variance, cuda::std::plus<>{}, THREADS);
    if (threadIdx.x == 0) s_rstd = rsqrtf(variance / H + a.eps);
    __syncthreads();
    const float rstd = s_rstd;
#pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      const int c = threadIdx.x + e * THREADS;
      a.out[(size_t)row * H + c] = __float2half_rn(zf[e] * rstd * __half2float(a.gamma[c]));
    }
    __syncthreads();  // the whole row is in the local output before it is pushed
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

  // all-gather receive (poll the epoch flags in this rank's landing area)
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

// Reserve a RankData slot for `ptr` while a CUDA graph is being captured; the peer pointers are filled in by
// register_graph_buffers() at the end of vLLM's capture context (same mechanism as CustomAllreduce::allreduce).
fptr_t graph_slot(fptr_t _fa, fptr_t ptr) {
  auto fa = reinterpret_cast<vllm::CustomAllreduce*>(_fa);
  cudaStreamCaptureStatus status;
  C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream().stream(), &status));
  TORCH_CHECK(status == cudaStreamCaptureStatusActive, "graph_slot outside CUDA graph capture");
  fa->check_rank_data_capacity(fa->graph_unreg_buffers_.size() + 1);
  auto* slot = fa->d_rank_data_base_ + fa->graph_unreg_buffers_.size();
  fa->graph_unreg_buffers_.push_back(reinterpret_cast<void*>(ptr));
  return reinterpret_cast<fptr_t>(slot);
}

void fused_ar_norm(fptr_t xslot, const std::vector<int64_t>& land_ptrs, const std::vector<int64_t>& flag_ptrs,
                   torch::Tensor ctr, torch::Tensor residual, torch::Tensor gamma, torch::Tensor out, int64_t rank,
                   int64_t T, int64_t H, double eps, int64_t ctas, int64_t rows_per, int64_t gpr, int64_t slot_rows,
                   bool rotate) {
  TORCH_CHECK(land_ptrs.size() == NG && flag_ptrs.size() == NG && ctas == BLOCKS, "needs 8 ranks and 64 blocks");
  TORCH_CHECK(residual.scalar_type() == torch::kHalf && out.scalar_type() == torch::kHalf &&
                  gamma.scalar_type() == torch::kHalf,
              "fp16 only");
  TORCH_CHECK(rows_per > 0 && slot_rows >= rows_per, "invalid landing slot");
  Args a{};
  a.xslot = reinterpret_cast<const void* const*>(xslot);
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
  a.rows_per = (int)rows_per;
  a.gpr = (int)gpr;
  a.slot_rows = (int)slot_rows;
  a.eps = (float)eps;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (H == 5120 && !rotate)
    fused_bi_kernel<5120, false><<<BLOCKS, THREADS, 0, stream>>>(a);
  else if (H == 8192 && !rotate)
    fused_bi_kernel<8192, false><<<BLOCKS, THREADS, 0, stream>>>(a);
  else if (H == 8192 && rotate)
    fused_bi_kernel<8192, true><<<BLOCKS, THREADS, 0, stream>>>(a);
  else
    TORCH_CHECK(false, "unsupported (hidden, rotate)");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init_custom_ar", &init_custom_ar);
  m.def("all_reduce", &all_reduce);
  m.def("dispose", &dispose);
  m.def("meta_size", &meta_size);
  m.def("register_buffer", &register_buffer);
  m.def("get_graph_buffer_ipc_meta", &get_graph_buffer_ipc_meta);
  m.def("register_graph_buffers", &register_graph_buffers);
  m.def("allocate_shared_buffer_and_handle", &allocate_shared_buffer_and_handle);
  m.def("open_mem_handle", &open_mem_handle);
  m.def("free_shared_buffer", &free_shared_buffer);
#ifdef E04_FUSED
  m.def("graph_slot", &graph_slot);
  m.def("fused_ar_norm", &fused_ar_norm);
#endif
}
