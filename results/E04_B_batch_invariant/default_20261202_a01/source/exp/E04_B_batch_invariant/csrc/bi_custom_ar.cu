// E04 custom all-reduce op set (S17 section 3). Line-by-line port of vLLM 4ba787ec9 csrc/custom_all_reduce.cu
// (vendor/vllm_4ba787ec9/custom_all_reduce.cu, sha256 in vendor/SHA256SUMS.txt) with ATen types instead of the stable ABI.
// Only two changes vs. upstream: (a) the vendored header is chosen by E04_FIXED (0 = 4ba787ec9 as shipped in vLLM 0.33.0,
// 1 = 6b013f57: 2-stage reads peers in absolute rank order); (b) the ops are registered with TORCH_LIBRARY(E04_NS) where
// E04_NS = e04_ar_stock | e04_ar_fixed, schemas identical to torch.ops._C_custom_ar (R16a lines 4-10).
// No algorithm, threshold or block-count change.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <tuple>
#include <vector>

#ifndef E04_FIXED
#error "define E04_FIXED=0 or 1"
#endif
#ifndef E04_NS
#error "define E04_NS"
#endif
#if E04_FIXED
#include "vllm_6b013f57/custom_all_reduce.cuh"
#else
#include "vllm_4ba787ec9/custom_all_reduce.cuh"
#endif

using fptr_t = int64_t;

fptr_t init_custom_ar(const std::vector<fptr_t>& fake_ipc_ptrs, torch::Tensor rank_data, int64_t rank,
                      bool fully_connected) {
  int world_size = fake_ipc_ptrs.size();
  TORCH_CHECK(world_size <= vllm::kMaxCustomCollectiveRanks && world_size % 2 == 0 && rank >= 0 && rank < world_size,
              "bad world size / rank");
  vllm::Signal* ipc_ptrs[vllm::kMaxCustomCollectiveRanks];
  for (int i = 0; i < world_size; i++) ipc_ptrs[i] = reinterpret_cast<vllm::Signal*>(fake_ipc_ptrs[i]);
  return (fptr_t) new vllm::CustomAllreduce(ipc_ptrs, rank_data.data_ptr(), rank_data.numel(),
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


#define E04_LIB(ns, m) TORCH_LIBRARY(ns, m)
E04_LIB(E04_NS, m) {
  m.def("init_custom_ar(int[] ipc_tensors, Tensor rank_data, int rank, bool fully_connected) -> int", &init_custom_ar);
  m.def("all_reduce(int fa, Tensor inp, Tensor(a!) out, int reg_buffer, int reg_buffer_sz_bytes) -> ()", &all_reduce);
  m.def("dispose(int fa) -> ()", &dispose);
  m.def("meta_size() -> int", &meta_size);
  m.def("register_buffer(int fa, int[] ipc_tensors) -> ()", &register_buffer);
  m.def("get_graph_buffer_ipc_meta(int fa) -> (int[], int[])", &get_graph_buffer_ipc_meta);
  m.def("register_graph_buffers(int fa, int[][] handles, int[][] offsets) -> ()", &register_graph_buffers);
  m.def("allocate_shared_buffer_and_handle(int size) -> (int, Tensor)", &allocate_shared_buffer_and_handle);
  m.def("open_mem_handle(Tensor mem_handle) -> int", &open_mem_handle);
  m.def("free_shared_buffer(int ptr) -> ()", &free_shared_buffer);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
