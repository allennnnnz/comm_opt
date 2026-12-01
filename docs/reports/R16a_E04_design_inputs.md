# R16a E04 design inputs (facts only; Sonnet 5.5 helper)
Sources: vLLM 0.33.0 in .venv-vllm (PY = .venv-vllm/lib/python3.12/site-packages/vllm/). The wheel ships no csrc; CUDA sources below were fetched verbatim from GitHub commit 4ba787ec9 (local copies: scratchpad `src/4ba787ec9_*`, and vendored in exp/E04_B_batch_invariant/vendor/vllm_4ba787ec9/{custom_all_reduce.cuh,custom_collective_common.cuh,layernorm_kernels.cu}; vendor/vllm_6b013f57 has the fixed header). Line numbers of CUDA files refer to those files.
## 1. Python side of custom all-reduce
Custom op schemas (queried from torch.ops._C_custom_ar, registered by `PY_C_stable_libtorch.abi3.so`; Python wrappers `PY_custom_ops.py:3271-3400`):
```
init_custom_ar(int[] ipc_tensors, Tensor rank_data, int rank, bool fully_connected) -> int
all_reduce(int fa, Tensor inp, Tensor(a!) out, int reg_buffer, int reg_buffer_sz_bytes) -> ()
dispose(int fa); meta_size() -> int; register_buffer(int fa, int[] ipc_tensors) -> ()
get_graph_buffer_ipc_meta(int fa) -> (int[], int[]); register_graph_buffers(int fa, int[][] handles, int[][] offsets) -> ()
allocate_shared_buffer_and_handle(int size) -> (int, Tensor); open_mem_handle(Tensor) -> int; free_shared_buffer(int ptr)
```
(Eager registered buffers: `self.meta_ptrs = create_shared_buffer(ops.meta_size()+max_size, uncached=True)` at py:295; `self.buffer_ptrs = create_shared_buffer(max(max_size, max_all_gather_size, max_reduce_scatter_size))` at py:303-311 = cudaMalloc + cudaIpcGetMemHandle, handles exchanged with dist.all_gather_object, peers opened with ops.open_mem_handle (py:732-750); max_size default 8192*1024.)
```  PY custom_all_reduce.py:316-318
        self.rank_data = torch.empty(
            8 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
// ---- PY custom_all_reduce.py:334-337
        self._ptr = ops.init_custom_ar(
            self.meta_ptrs, self.rank_data, rank, self.fully_connected
        )
        ops.register_buffer(self._ptr, self.buffer_ptrs)
// ---- PY custom_all_reduce.py:496-511
def should_custom_ar(self, inp):
    if self.disabled or self.world_size > 8: return False
    inp_size = inp.numel() * inp.element_size()
    if self.world_size == 2 or self.fully_connected:
        return self.batch_invariant or inp_size < self.max_size
    return False
```
BI flag: `PY custom_all_reduce.py:184 self.batch_invariant = envs.VLLM_BATCH_INVARIANT` (`PY envs.py:638` reads env at call).
```  PY custom_all_reduce.py:464-476
    def capture(self):
        `register_graph_buffers` call at the end of the context.
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled:
                self.register_graph_buffers()
// ---- PY custom_all_reduce.py:536-563
    def _all_reduce_chunk(
        self, inp: torch.Tensor, out: torch.Tensor, registered: bool
    ) -> None:
        if registered:
            ops.all_reduce(self._ptr, inp, out, 0, 0)
        else:
            ops.all_reduce(
                self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size
            )
    def custom_all_reduce(self, input: torch.Tensor) -> torch.Tensor | None:
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.all_reduce(input, registered=self._capture_registered)
            else:
                return torch.empty_like(input)
        else:
            return self.all_reduce(input, registered=False)
// ---- PY model_executor/layers/linear.py:1815-1819
        output_parallel = self.quant_method.apply(self, input_parallel, bias_)
        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output_parallel)
        else:
```
`PY distributed/device_communicators/cuda_communicator.py:407-413`: `ca_comm = self.ca_comm; ... ca_comm.should_custom_ar(input_) ... out = ca_comm.custom_all_reduce(input_)`; `self.ca_comm` created at `cuda_communicator.py:159`.
- C++ CustomAllreduce::allreduce (custom_all_reduce.cuh:250-262 at 4ba787ec9): if the stream is capturing, `ptrs = d_rank_data_base_ + graph_unreg_buffers_.size(); graph_unreg_buffers_.push_back(input);` (input = the tensor's own pointer, no copy, Python passes reg_buffer=0 because `_capture_registered` is True); otherwise `buffers_.find(input)` must hit a registered buffer.
- The RankData slot (device memory, 16 ptrs, header `struct __align__(16) RankData { const void* ptrs[16]; }`, common.cuh:64) is filled later: `CustomAllReduce.capture()` context exit calls `register_graph_buffers()` (py:464-495) -> `ops.get_graph_buffer_ipc_meta` (cuPointerGetAttribute range start + cudaIpcGetMemHandle on the allocation base, offset = ptr - base) -> broadcast_object_list across ranks -> `ops.register_graph_buffers` (cudaIpcOpenMemHandle peers, writes RankData rows via cudaMemcpy, clears the vector). Replay therefore reads peer pointers from device memory; the kernel gets `RankData*`.
- Eager (not capturing): python passes `reg_buffer=self.buffer_ptrs[self.rank]` -> cudaMemcpyAsync(inp -> registered buffer), then allreduce on the registered buffer (looked up in `buffers_`, filled by `register_buffer` in __init__).
## 2. CUDA all-reduce kernels (commit 4ba787ec9)
1-stage (custom_all_reduce.cuh:7-28):
```  4ba787ec9 custom_all_reduce.cuh:7-28
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}
template <typename P>
DINLINE P* get_tmp_buf(Signal* sg) {
  return (P*)(((Signal*)sg) + 1);
}
```
2-stage (cuh:30-76); NOTE the rotation is by the executing rank: `ptrs[i] = _dp->ptrs[(rank+i)%ngpus]`, each rank reduces slice [rank*part, rank*part+part) (last rank takes the remainder), size is in 16-byte packs:
```  4ba787ec9 custom_all_reduce.cuh:38-57
  int part = size / ngpus;
  int start = rank * part;
  int end = rank == ngpus - 1 ? size : start + part;
  int largest_part = part + size % ngpus;
  const P* ptrs[ngpus];
  P* tmps[ngpus];
  for (int i = 0; i < ngpus; i++) {
    int target = (rank + i) % ngpus;
    ptrs[i] = (const P*)_dp->ptrs[target];
    tmps[i] = get_tmp_buf<P>(sg.signals[target]);
  }
  auto tmp_out = tmps[0];
  barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = start + tid; idx < end; idx += stride) {
    tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
  }
  barrier_at_end<ngpus>(sg, self_sg, rank);
// ---- 4ba787ec9 custom_all_reduce.cuh:66-76
    for (int i = 0; i < ngpus; i++) {
      int gather_from_rank = ((rank + i) % ngpus);
      if (gather_from_rank == ngpus - 1 || idx < part) {
        int dst_idx = gather_from_rank * part + idx;
        ((P*)result)[dst_idx] = tmps[i][idx];
      }
    }
  }
}
```
Fix at 6b013f57 (only diff in both files; common.cuh identical): line 47 becomes `ptrs[i] = (const P*)_dp->ptrs[i];` (+2 comment lines); `tmps[i]` keeps `target=(rank+i)%ngpus`. Diff: exp/E04_B_batch_invariant/vendor/upstream_fix.diff.
Helpers (custom_collective_common.cuh): packed_t (P = 16-byte pack, A = array of float), upcast_s(half)=__half2float, downcast_s=__float2half (RN), half add = `__hadd`, kMaxBlocks=36, defaultBlockLimit=36 (CUDA), kMaxCustomCollectiveRanks=16, Signal{start[36][16], end[36][16], _flag[36]} each alignas(128).
```  4ba787ec9 custom_collective_common.cuh:292-299
DINLINE P packed_reduce(const P* ptrs[], int idx) {
  A tmp = upcast(ptrs[0][idx]);
  for (int i = 1; i < ngpus; i++) {
    packed_assign_add(tmp, upcast(ptrs[i][idx]));
  }
  return downcast<P>(tmp);
}
```
Dispatch (custom_all_reduce.cuh): `size /= d` (d = 8 elements per 16-byte pack for fp16), `bytes = size*sizeof(P)` (= original bytes), `blocks = min(block_limit=36, ceil(size/threads))`, threads=512 (`__launch_bounds__(512,1)`), ngpus switch 2/4/6/8.
```  4ba787ec9 custom_all_reduce.cuh:291-318
#define REDUCE_CASE(ngpus)                              \
  case ngpus: {                                         \
    if (force_1stage) {                                 \
      KL(ngpus, cross_device_reduce_1stage);            \
    } else if (force_2stage) {                          \
      KL(ngpus, cross_device_reduce_2stage);            \
    } else {                                            \
      if (world_size_ == 2) {                           \
        KL(ngpus, cross_device_reduce_1stage);          \
      } else if (fully_connected_) {                    \
        if ((world_size_ <= 4 && bytes < 512 * 1024) || \
            (world_size_ <= 8 && bytes < 256 * 1024)) { \
          KL(ngpus, cross_device_reduce_1stage);        \
        } else {                                        \
          KL(ngpus, cross_device_reduce_2stage);        \
        }                                               \
      }                                                 \
    }                                                   \
    break;                                              \
  }
    switch (world_size_) {
      REDUCE_CASE(2)
      REDUCE_CASE(4)
      REDUCE_CASE(6)
      REDUCE_CASE(8)
      default:
        throw std::runtime_error(
```
## 3. BI-mode RMSNorm path
Python: `PY model_executor/layers/layernorm.py:104-120` forward_cuda: in BI mode calls `rms_norm_batch_invariant(x, weight, eps, residual=residual)`; `PY model_executor/determinism/batch_invariant.py:1065-1091` with residual calls `ops.fused_add_rms_norm(input, residual, weight, eps)` (in place: input<-normalized, residual<-sum), which is `torch.ops._C.fused_add_rms_norm` (`PY _custom_ops.py:332-339`). Without residual: Triton kernel (first layer input norm).
CUDA (4ba787ec9 csrc/layernorm_kernels.cu, local vendor/vllm_4ba787ec9/layernorm_kernels.cu). Generic kernel, width=0 forced in BI mode:
```  layernorm_kernels.cu:183-216
    const int64_t input_stride,
    scalar_t* __restrict__ residual,      // [..., hidden_size]
    const scalar_t* __restrict__ weight,  // [hidden_size], null if !HasWeight
    const float epsilon, const int num_tokens, const int hidden_size,
    const int64_t residual_stride) {
  __shared__ float s_variance;
  float variance = 0.0f;
  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    scalar_t z = input[blockIdx.x * input_stride + idx];
    z += residual[blockIdx.x * residual_stride + idx];
    float x = (float)z;
    variance += x * x;
    residual[blockIdx.x * residual_stride + idx] = z;
  }
  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);
  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float x = (float)residual[blockIdx.x * residual_stride + idx];
    if constexpr (HasWeight) {
      float w = (float)weight[idx];
      input[blockIdx.x * input_stride + idx] = (scalar_t)(x * s_variance * w);
    } else {
      input[blockIdx.x * input_stride + idx] = (scalar_t)(x * s_variance);
    }
  }
```
Launch and dispatch (same file):
```  layernorm_kernels.cu:337-340
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 block(std::min(hidden_size, max_block_size));
// ---- layernorm_kernels.cu:357-362
    if (ptrs_are_aligned && offsets_are_multiple_of_vector_width &&
        !batch_invariant_launch) {
      LAUNCH_FUSED_ADD_RMS_NORM(8, true);
    } else {
      LAUNCH_FUSED_ADD_RMS_NORM(0, true);
    }
```
Dtype/rounding chain per element (fp16): (1) AR output fp16 (already rounded from the fp32 pack sum in the AR kernel, `__float2half`); (2) `z += residual` = fp16 `__hadd` (one rounding), z written back to residual in fp16; (3) `x=(float)z`, `variance += x*x` fp32 per thread in order idx = tid, tid+blockDim, ... ; (4) cub::BlockReduce<float,1024>::Reduce(variance, CubAddOp{}, blockDim.x); (5) `s_variance = rsqrtf(variance/hidden_size + eps)` fp32; (6) output `(scalar_t)(x * s_variance * w)` where x is re-read as float of the stored fp16 residual and w=(float)weight[idx]; evaluation order (x*s)*w, one rounding to fp16. blockDim = min(hidden, 1024) (=1024 for H=5120, 8192). CubAddOp defined in the same file (not excerpted). `vllm_is_batch_invariant()` is in csrc/core/batch_invariant.hpp (curl of that path returned nothing; not read; R15 cites `:34-40` env var VLLM_BATCH_INVARIANT).
## 4. Replacing AR + RMSNorm call sites (M25 approach, copy in exp/E04_B_batch_invariant/commopt_e04/)
Qwen2 decoder layer (`PY model_executor/models/qwen2.py:290-311`): after `self_attn` (o_proj = RowParallelLinear, all-reduce at linear.py:1817) comes `post_attention_layernorm(hidden, residual)`; after `mlp` (down_proj, same) the next layer input_layernorm(hidden, residual); model end `self.norm(hidden_states, residual)` (qwen2.py:445). Stock layer 0: `residual = hidden_states; hidden_states = self.input_layernorm(hidden_states)` (no residual -> Triton BI rms_norm).
M25 patch points (exp/M25_vllm_decode/commopt_m25/):
- `model.py:6-14 local_projection`: sets `linear.reduce_results=False` around the call so the row-parallel linear returns the local partial (no all-reduce).
- `model.py:16-45 install_forward`: replaces `model.model.forward` (MethodType). Per layer: `attn = local_projection(o_proj, layer.self_attn, positions=..., hidden_states=hidden)`; `hidden = storage(attn, residual, layer.post_attention_layernorm, step.kernel, idx, "attention")`; `mlp = local_projection(down_proj, layer.mlp, hidden)`; `next_norm = layers[idx+1].input_layernorm if idx+1<end else self.norm`; `hidden = storage(mlp, residual, next_norm, step.kernel, idx, "mlp")`. Initial residual = token embedding, first norm = stock `input_layernorm(token_embeddings)`.
- `worker.py` M25Runner: `load_model` (line 52-) builds FusedStorage and calls install_forward when COMMOPT_M25_FUSED=1; `_determine_batch_execution_and_padding` picks a `Step` (effective/padded tokens, graph mode, kernel route) via dispatch.py (`select_kernel`, :21); fused only for pure decode with 1<=tokens<=64, otherwise `force_eager` stock path.
- `kernel.py:65-105 FusedStorage.__call__(partial, residual, norm, route, layer, location)`: shape/dtype/alignment checks, `self.x[:t].copy_(partial)` (line 87, the per-call input copy, D070), `out = torch.empty(...)`, `self.functions[route](*self.ptrs, self.epoch, residual, norm.weight, out, rank, t, h, eps, blocks, rows, gpr, slot_rows)` (line 89). Storage (kernel.py:44-63): torch symm_mem buffers x[64,H] fp16, land (2*8*slot_rows*gpr*64 int64), flags (64*8 int32), rendezvous on tp.device_group, epoch int64[2], barrier on tp.cpu_group.
## 5. M25 v3 kernel structure
Source = `exp/M20_single_pass_read/kernels/controlled.cu` (326 lines) patched in memory by `exp/M25_vllm_decode/build.py:31-135 integration_source` and written to `<build>/controlled_m25.cu`. Patch effects: THREADS=1024 (build.py:36 -> `constexpr int THREADS = 1024`), slot_rows arg, peer rotation by stock owner (build.py:62-84), fp16 round before residual add (:91-96), per-thread 8-element square sums (:106-109), `cub::BlockReduce<float,1024>` (:65-66,122).
Original line ranges in controlled.cu (before patch):
```
121        kernel fused_ar_norm_kernel<T>(Args a), __launch_bounds__(THREADS,1); launch <<<BLOCKS=64, THREADS, 0, stream>>> (:305-311).
           Args (:76-91): x[8] peer input ptrs, land[8], flags[8], ctr, residual, gamma, out, rank,T,H,rows_per,gpr,eps.
122-135    epoch = *ctr + 1; start barrier: threads<8 write flag epoch to peer flags[blk*8+rank], spin on own flags[blk*8+peer].
139-146    slot=rows_per*gpr*64 u64 per source; off=(epoch&1)*8*slot (landing parity); lane/part/sub/warp; first=rank*rows_per; my_rows.
148        phase 1 loop: for j=blockIdx.x; j<my_rows; j+=gridDim.x  (row = first+j; 64 blocks stride over this rank's rows).
156-175    pull reduce-scatter: per thread 16-byte unit u; v[k]=x[k][row*H][u] for k=0..7 (:157-160); f=sum_k add8 (fp32, :161-162); residual add (:163-165);
           pack8 -> fp16 stored to residual (:165-166); z=float(rv); ss += z*z (:167-175).
176-188    warp_sum, red[warp], block reduce via warp 0 (stock M25 replaces with cub::BlockReduce); s_rstd = rsqrtf(t/H+eps) (:185).
189-203    out = acc*rstd*gamma, pack8, write local out row (:195-202).
207-232    LL128 push: warps<16 (TRANSFER_WARPS), per group g: 15 u64 payload + 1 u64 epoch flag per 16-u64 line, st.volatile.v2.u64 to 7 peers
           land[k] + off + r*slot + (j*gpr+g)*64 + 2*lane (:225); peer order (r+i)%8, or rotated by j%7 with FUSED_ROTATE_PEERS (:216-224).
236-255    phase 2 receive: warps<16 poll ld.volatile.v2 of own land until all epoch flags == epoch (:246-247), copy payload into out rows of other ranks.
257-266    last block (atomicAdd on ctr[1]) resets count and sets ctr[0]=epoch (global epoch, independent of block count).
```
## 6. Build mechanism
M25 `build.py:16-27,138-172`: for each key in dispatch.KERNELS, runs a child `python -B -c` doing `torch.utils.cpp_extension.load(name, sources=[controlled_m25.cu], extra_cuda_cflags=flags, build_directory=..., is_python_module=True)` with env CUDA_VISIBLE_DEVICES="", TORCH_CUDA_ARCH_LIST=8.0, MAX_JOBS=1, CUDA_HOME=/usr/local/cuda; flags `-O3 -DM20_STAMPS=0 -DFUSED_HIDDEN=H -DREAD_STRIDE=s -DFUSED_ROTATE_PEERS=r`; manifest.json records sha256 of source/snapshot/.so and flags. Load (`commopt_m25/kernel.py:25-42`): manifest check, sha256 of .so, `importlib.util.spec_from_file_location(name, file)` + `exec_module`, uses `module.fused_ar_norm`. No GPU needed to build.
## 7. Environment
- torch 2.14.0+cu130 (`torch.version.cuda` 13.0); /usr/local/cuda -> nvcc 13.5.37 (also cuda-13 .. 13.5 dirs); `vllm/_C_stable_libtorch.abi3.so` links libcudart.so.13 (/usr/local/cuda/targets). My extension (nvcc 13.5, torch cu130) compiled and linked without error (needs `-lcuda` for cuPointerGetAttribute; stub at /usr/local/cuda/lib64/stubs).
- Installed vLLM has no csrc, no CMake/setup sources, no `_C.abi3.so` (custom ops live in `_C_stable_libtorch.abi3.so`, `_moe_C_stable_libtorch.abi3.so`); rebuilding vLLM`s _C from source was not attempted (no source tree locally; sources only via GitHub). CUB headers come from the CUDA toolkit (nvcc 13.5), which may differ from the toolkit the wheel was built with (wheel build toolkit not determined).
- GPU state when stopped: 8 compute processes of another job were present on all GPUs; no GPU use by this helper.
## 8. Code written before the stop (not run; no GPU test run; two CPU-only nvcc builds were done into /tmp/commopt-e04-build-20261201)
```
exp/E04_B_batch_invariant/{vendor/ (verbatim upstream + sha256 + upstream_fix.diff), bi_ar/bi_ext.cu (custom_ar op wrapper over unmodified header + fused BI kernel + graph_slot), build.py (e04_bi_fixed with 6b013f57 + fused, e04_bi_stock with 4ba787ec9)}
exp/E04_B_batch_invariant/commopt_e04/{bi_ar,kernel,dispatch,model,worker}.py (loader/patcher of vllm._custom_ops, storage, edited M25 copies); test_bitwise.py (G1 A-D); dev_tests/run_when_idle.sh (killed before running anything)
```
Build hashes (/tmp/commopt-e04-build-20261201/manifest.json): bi_ext.cu sha256 00a64118c9767aa6419f558199372fbd7aec14fed5dcfaabe171b6b92881339f; e04_bi_fixed.so 381cf8a2d3e27eb7911793ca9490cb7d674366ad275c8933ae6672c0db7d9543; e04_bi_stock.so fc2f1315c730de4d9cff05d74dec0b58d6b9e33ee970faaf129513119c286a2b; 6b013f57 custom_all_reduce.cuh 02cde1e6f32d5228c25cbbc3076a8f2a0ccf06ff16954425792aa06f1730f045; 4ba787ec9 f1a564bebed668818bb7b423058d3308ae696154b74f292a4144c29cdfb94ff8; common.cuh 42ea189bad64b6e49fdf9c733d402bfea9f62bfd8ae2b3dee9fb437b3904adb9.




