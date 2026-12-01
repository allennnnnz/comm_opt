# R17a E04 步驟 0（S17 第 2 節）事實確認

只描述事實，不下結論。SASS 全文：`figures/E04_B_batch_invariant/step0/fused_add_rms_norm_half_w0_hasweight_sm80.sass`（1693 行）。

## 1. 原版 SASS（`vllm/_C_stable_libtorch.abi3.so`，sm_80 cubin，`cuobjdump -sass -arch sm_80 -fun <mangled>`）
符號 `_ZN4vllm25fused_add_rms_norm_kernelIN3c104HalfELi0ELb1EE...`（width=0、Half、HasWeight=true）。
- residual 加法：`HADD2.F32 R0,-RZ,R8.H0_H0` ×2 → `FADD R0,R0,R7`（float 加）→ `F2FP.PACK_AB R0,RZ,R0`（捨入成 half）→ `HADD2.F32`（轉回 float）。
- 平方和累加：**單一 `FFMA R3,R0,R0,R3`**（0x0210），不是 FMUL＋FADD。
- 平均：`I2F R3,c[0x0][0x188]`（hidden_size 轉 float）；**IEEE 除法序列**：`MUFU.RCP` + `FCHK P0` + 兩次 Newton `FFMA` 修正，`FCHK` 失敗走 `CALL.REL.NOINC 0xf80` 慢路徑（非近似 `__fdividef`）。
- `+ epsilon`：`FADD R2,R2,c[0x0][0x180]`（除法結果與 eps 分開的 FADD，未融合）。
- rsqrt：`FSETP.GEU |R2|,1.17549435e-38` → `@!P0 FMUL R2,R2,16777216` → `MUFU.RSQ R0,R2` → `@!P0 FMUL R0,R0,4096`（`MUFU.RSQ` 加次正規數縮放）。
- 輸出：`HADD2.F32` ×2 → `FMUL R9,R0,R7`（x*s）→ `FMUL R9,R8,R9`（w*(x*s)）→ `F2FP.PACK_AB`。乘法順序：先 s 後 w（w 乘在後，交換律不影響單次乘法的位元結果）。
- BlockReduce 為全展開的 `FADD` 樹（SASS 0x0300–0x0aF0 一帶）。
- 摘錄（除法至 rsqrt，行 0c60–0d90）：`I2F; MUFU.RCP R2,R3; FCHK P0,R0,R3; FFMA R5,-R3,R2,1; FFMA R5,R2,R5,R2; FFMA R2,R5,R0,RZ; FFMA R4,-R3,R2,R0; FFMA R2,R5,R4,R2; @!P0 BRA; ... CALL.REL.NOINC 0xf80; FADD R2,R2,c[0x0][0x180]; FSETP.GEU...; MUFU.RSQ R0,R2`。
- 與預設浮點設定：未見需要偏離（FFMA 為 nvcc 預設 `-fmad=true` 結果；除法為預設 IEEE；rsqrtf 為 MUFU.RSQ）。未檢查 .so 的實際編譯旗標（.so 內無法直接讀取）。

## 2. 4ba787ec9 原始碼（GitHub raw）
- `CubAddOp`：`csrc/cub_helpers.h:5-7`：`#if CUB_VERSION >= 200800 … using CubAddOp = cuda::std::plus<>;`，否則 `using CubAddOp = cub::Sum;`（行 10）。`layernorm_kernels.cu` 以 `#include "cub_helpers.h"` 引入。**找到。**（定義在 cub_helpers.h，不在 layernorm_kernels.cu 本身；用到處 layernorm_kernels.cu:70,144,201。）
- 泛型 kernel（width==0）：`layernorm_kernels.cu` 約 177–215 行；累加 `variance += x * x;`（行 195）；`s_variance = rsqrtf(variance / hidden_size + epsilon);`（行 204）；輸出 `(scalar_t)(x * s_variance * w)`。
- `csrc/custom_all_reduce.cu`：**找到**，7830 bytes，已下載到 `/tmp/claude-1001045/s0/custom_all_reduce.cu`（暫存區；另 `layernorm_kernels.cu` 16262 bytes、`cub_helpers.h`）。內含 `init_custom_ar`(17)、`all_reduce`(70)、`dispose`(118)、`register_buffer`(124)、`get_graph_buffer_ipc_meta`(136)、`register_graph_buffers`(144)、`allocate_shared_buffer_and_handle`(157)、`open_mem_handle`(191)、`free_shared_buffer`(200)；`#include "custom_all_reduce.cuh"`（行 10）。這份檔案沒有 TORCH_LIBRARY 註冊（註冊在別處，Python 端為 `torch.ops._C_custom_ar.all_reduce`，`_custom_ops.py:3289`）。vendor 已有 `exp/E04_B_batch_invariant/vendor/vllm_4ba787ec9/{layernorm_kernels.cu,custom_all_reduce.cuh,custom_collective_common.cuh}`，**未含** `cub_helpers.h`、`custom_all_reduce.cu`。

## 3. Marlin 批次不變測試（GPU 0，BI=1，`exp/E04_B_batch_invariant/tests/step0_marlin_bi.py`）
- 入口：`AutoAWQMarlinLinearMethod.apply`（`auto_awq.py:516`）→ `MarlinLinearKernel.apply_weights`（`kernels/linear/mixed_precision/marlin.py:181`）→ `apply_gptq_marlin_linear`（`marlin_utils.py:752`）→ `ops.gptq_marlin_gemm`。權重走 vLLM 自己的 `create_weights`→`_convert_awq_to_standard_format`→`kernel.process_weights_after_loading`（隨機 AWQ 格式的 qweight/qzeros/scales，FP16，group 128）。M25 log 確認實際使用 `MarlinLinearKernel`。`should_use_atomic_add_reduce` 預設關（`marlin_utils.py:692-699`），`USE_FP32_REDUCE_DEFAULT=True`（行 42）。
- 為建構參數類別，在 world_size=1 初始化了 TP 群組（只為了建立物件；形狀以 TP=8 每 rank 值手動指定）。
- 形狀（in,out）：qkv (5120,896)、o_proj (640,5120)、gate_up (5120,6912)、down (3456,5120)。
- 方法：固定列 r；參考為 M=1；M∈{2,4,8,16,32,48,63,64}；位置 {0,1,M/2,M-1}；每格 5 組不同的隨機其他列；比較 r 的輸出逐位元。結果：`figures/E04_B_batch_invariant/step0/marlin_bi.json`。

| 形狀 | M=2,4,8,16（所有位置） | M=32,48,63,64（所有位置） | M=1 重複 |
|---|---|---|---|
| qkv | 相同 | 相同 | 相同 |
| o_proj | 相同 | **不同** | 相同 |
| gate_up | 相同 | **不同** | 相同 |
| down | 相同 | **不同** | 相同 |

不同與否與位置無關（M≥32 該列全部位置皆與 M=1 不同）；M≤16 全相同。未探 17–31 之間的邊界。

## 4. Attention backend（vLLM 0.33.0）
- M25 log：`Using FLASH_ATTN attention backend`、`Using FlashAttention version 2`（`results/M25_vllm_decode/20261201_173320_874057_validation_32B/graph_stock.log:78-79`，A100，無 BI 設定時）。
- `flash_attn.py:394-395` `supports_batch_invariance()` 回傳 True；基底類別 `backend.py:209` 回傳 False；`backend.py:340` BI 模式下排除不支援的後端。
- BI 處理：`flash_attn.py:836` BI 時不用 aot_schedule；`:867-868` BI 時 `max_num_splits = 1`；`:1127` 記下 `batch_invariant_enabled`；`:1710` 呼叫 `num_splits=1 if self.batch_invariant_enabled or self.fa4_hd256 else 0`。
- `config/vllm.py:185-186`：BI 模式下融合 all-reduce+RMSNorm pass 被關閉（"The fused all-reduce + RMSNorm path is not batch-invariant"）；`:854-859` BI 自動啟用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`。

## 和規格不同／未解決
- 測試腳本需初始化 world_size=1 的 TP 群組（規格未提）。
- 未測 17–31 的邊界；未用真實 checkpoint（隨機權重）；未重複不同權重種子。
- 開始時八張卡被另一個已核准的工作佔用，等待約 ~25 分鐘後空閒才跑；未中斷他人。
