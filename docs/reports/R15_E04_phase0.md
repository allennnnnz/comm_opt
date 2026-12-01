# R15 E04 第 0 階段：批次不變模式的 AR 與 RMSNorm 路徑（讀程式，只陳述事實）

來源：本機 vLLM 0.33.0（`vllm/_version.py` commit_id `g4ba787ec9`，下稱 4ba787e）；CUDA 原始碼自 GitHub 取 `4ba787ec9` 與 `6b013f57`（下稱 6b013f5）。PY = `.venv-vllm/lib/python3.12/site-packages/vllm/`。專案 HEAD 4c5f756。CUDA 檔為 `csrc/` 下，本機未存檔（暫存於 scratchpad `vllm_src/`）。

## 1. 自訂 all-reduce（CUDA，NVLink 全連接的 TP=8）
- 模式旗標：`PY envs.py:638`；`custom_all_reduce.py:184` 設 `self.batch_invariant`。
- `should_custom_ar`（`custom_all_reduce.py:496-510`）：fully_connected（或 world=2）時回傳 `self.batch_invariant or inp_size < max_size`，即批次不變模式下略過大小上限；dtype 限 fp32/fp16/bf16、位元組數須為 16 的倍數。
- 分派順序（`cuda_communicator.py:361-420`）：NCCL symm_mem、FlashInfer、AITER、QuickReduce 在 BI 下皆被關（`all_reduce_utils.py:137`；`cuda_communicator.py:71-80,189,334`；`symm_mem.py:114`）；自訂 AR 在 `cuda_communicator.py:407-412`。`all_reduce_batch_invariant`（固定順序 Triton 加總）僅在 `current_platform.is_rocm()` 時用（`cuda_communicator.py:417`、`batch_invariant.py:1166-1199`），CUDA 不走。
- NCCL fallback：`should_custom_ar` 為 False（非 fully_connected 且 world>2、非 16 倍數、dtype 不符等）時落到 `pynccl_comm.all_reduce`（`cuda_communicator.py:437-439`）；此路徑的加總順序由 NCCL 依大小決定（`batch_invariant.py:1171-1173` docstring 自述）。
- 大訊息：`custom_all_reduce.py:524-530` 以 `max_size//element_size` 為單位切塊，各塊獨立呼叫 kernel。`max_size` 預設 8 MiB（`:138`）；`CUSTOM_ALL_REDUCE_MAX_SIZES` 只列 cc 9.0、10.0（`all_reduce_utils.py:31-43`），A100（8.0）不在表內。
- 演算法選擇（4ba787e `custom_all_reduce.cuh:288-310`）：world=2 → 1-stage；fully_connected 且 world≤8 且 `bytes<256 KiB`（world≤4 為 512 KiB）→ 1-stage，否則 2-stage。`bytes` 是該次 kernel 呼叫（該塊）的資料量，BI 模式沒有改這段；環境變數 `VLLM_CUSTOM_ALLREDUCE_ALGO`（`:271-286`）可強制。
- 每元素加總順序：`packed_reduce`（`custom_collective_common.cuh:292-299`）以 fp32 累加、從 ptrs[0] 起逐一相加，最後一次降精度。
  - 1-stage（`.cuh:7-23`）：ptrs 為絕對 rank 順序 0..7，註解明言各 rank 相同。順序與資料量無關。
  - 2-stage 階段一（`.cuh:30-57`）：資料依 `part=size/ngpus` 切給各 rank 負責；4ba787e 第 46-47 行 `target=(rank+i)%ngpus; ptrs[i]=_dp->ptrs[target]`，即由負責 rank 起輪轉相加。某元素的負責 rank = idx/part，而 part 隨總封包數 size 變化，所以該元素的加總順序隨訊息大小（批次大小 T）改變。
  - 6b013f5 差異：同處改為 `ptrs[i]=_dp->ptrs[i]`（絕對順序，註解 "same as 1-stage; tmps keeps the (rank + i) rotation for stage 2"）。故在 6b013f5，兩種演算法都是絕對順序，加總順序與大小無關；4ba787e 則否。
- 結論（事實）：4ba787e 的 BI 模式下，一個元素在 ≥256 KiB 塊（2-stage）的加總順序取決於總資料量；<256 KiB（1-stage）則固定。A100 bf16/fp16 H=8192 時 256 KiB 約為 T=16（H=5120 約 T=26）。

## 2. RMSNorm（BI）
- `layernorm.py:104-120` `forward_cuda`：BI 時無 residual 走 Triton `_rms_norm_kernel`（`batch_invariant.py:1014-1062`，`BLOCK_SIZE=1024`，每列一個 program，依 1024 欄一段迴圈累加 `tl.sum`，`:1109`）；有 residual 走 `ops.fused_add_rms_norm`（`batch_invariant.py:1091`；`_custom_ops.py:338` 註「this func is batch invariant」）。
- CUDA kernel（`csrc/layernorm_kernels.cu` 4ba787e）：`fused_add_rms_norm` 啟動（`:329-371`）；BI 時 `max_block_size=1024`（與 num_tokens 無關，`:337-340`，註解說明原因；非 BI 為 token<256 用 1024、否則 256），`block=min(hidden,1024)`；BI 時 `!batch_invariant_launch` 條件強制走 width=0 的泛型 kernel（`:357-371`，非 BI 對齊時用 width=8 向量版）。
- 泛型 kernel（`:179-216`）：每個執行緒依 `idx=threadIdx.x; idx+=blockDim.x` 逐元素累加 `x*x`（`z += residual` 先以 scalar_t 相加並寫回，再轉 float 平方，`:191-197`），再 `cub::BlockReduce<float,1024>::Reduce(..., CubAddOp, blockDim.x)`（`:199-201`）。每列獨立、block 寬度固定 → 歸約順序與批次大小無關。
- `rms_norm`（無 residual 的 CUDA 版，`:253-257`）同樣 BI 時 block 上限 1024。
- 前提：此路徑是 `RMSNorm.forward_cuda`，只在 CustomOp 啟用時用（`custom_op.py:183,269-300`；Inductor 時預設 custom_ops=none）；IR 預設優先序為 Inductor 時 `["native"]`、否則 `["vllm_c","native"]`（`platforms/cuda.py:712-733`）。M25 兩臂都是 compilation mode NONE（`commopt_m25/worker.py:35-37`），故走 vllm_c／forward_cuda。
- 6b013f5 差異：僅 `:77` 改 `token_idx` 為 int64，無算術差異。

## 3. BI 下被關閉或改變的其他項目（與 AR/norm/residual 相關）
- 融合 AR+RMSNorm 關閉：`config/vllm.py:185-186`（`enable_allreduce_rms_fusion` 回 False）。
- reduce-scatter 自訂後端關閉：`custom_all_reduce.py:624-625`；ROCm 才用固定順序 RS（`cuda_communicator.py:513,588,642`）。
- 矩陣乘法走 `linear_batch_invariant`（`layers/utils.py:334-339`、`linear.py:238-241`），並自動開 breakable cudagraph（`config/vllm.py:853-861`）。
- csrc 以環境變數 `VLLM_BATCH_INVARIANT` 判斷（`csrc/core/batch_invariant.hpp:34-40`）。

## 4. 與 M25 v3 核心（`exp/M25_vllm_decode/build.py`、`commopt_m25/`、`exp/M20_single_pass_read/kernels/controlled.cu`）
M25 對照的是「非 BI」的 4ba787e 原版（`run.py:35` 設 `VLLM_BATCH_INVARIANT="0"`；`worker.py:58` 限 fp16、TP=8、Qwen2）。
| 項目 | BI 路徑 | M25 v3 | 
|---|---|---|
| AR <256 KiB | 1-stage 絕對順序 0..7 | `owner=0` 時 `peer=k`，絕對順序（`build.py:79-84`）：相同 |
| AR ≥256 KiB | 2-stage，輪轉起點=idx/(size/8) 的負責 rank（隨 T 變） | `stock_two_stage = T*H*2 >= 256K`（`build.py:62`），`owner=(row*ROW_UNITS+u)/(T*ROW_UNITS/8)`，輪轉 `(owner+k)&7`（`:80-84`）：複製 4ba787e 的順序，同樣隨 T 變 |
| AR 後取整 | AR 輸出降精度到 fp16 再與 residual 相加 | `pack8` 再 `unpack8`（`build.py:92-93`）：相同 |
| 平方和每執行緒 | width=0：每執行緒取元素 t, t+1024, … 逐一累加 | 每執行緒取 8 個連續元素、兩兩相加（`build.py:106-109`），等同非 BI 的 width=8 向量版：不同 |
| 歸約 block | `cub::BlockReduce<float,1024>`，blockDim=min(H,1024)=1024 | `cub::BlockReduce<float,THREADS=1024>`（`build.py:36,65,122`）：寬度相同，但輸入的每執行緒部分和不同（H=5120 僅 640 執行緒有值，其餘為 0） |
| residual 加法 | scalar_t 加法並寫回 | fp32 加後 `pack8` 寫回（`build.py:91-96`）：逐元素結果相同 |
| 非 BI 時 norm 的 block | token<256 為 1024，否則 256 | 固定 1024（decode T≤64 時與原版一致） |
| 範圍 | 任意 T、任意 dtype | T 1–64、fp16、TP=8、H∈{5120,8192}、純 decode（`dispatch.py:7-27`、`worker.py:58`） |
| H=8192 T=64 | 見上 | 另用 `h8192_two_rotated` 版（READ_STRIDE=512、傳輸 peer 輪轉；`dispatch.py:11,25`）：此版的輸出推送輪轉不影響加總順序，但屬不同 kernel 組態 |

## 5. 未確認事項
- 實際在 A100 上的 `max_size`、fully_connected 與 NCCL fallback 是否觸發，需執行時日誌確認（本階段未執行）。
- 4ba787e 與 0.33.0 tag 的對應只靠 `_version.py` 的 commit id；未另核對 tag。
