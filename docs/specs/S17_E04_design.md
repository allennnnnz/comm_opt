# S17 E04 設計書：批次不變融合 AR＋RMSNorm（取代 S16 的設計部分）

> 依 D072：設計由主對話（Opus）完成，小助手**嚴格照本書實作**。本書沒寫到的選擇，一律停下回報，不自行決定。
> 依據：`docs/reports/R15_E04_phase0.md`、`docs/reports/R16a_E04_design_inputs.md`（以下簡稱 R16a，行號引用其中的 vendored 原始碼）、`exp/E04_B_batch_invariant/README.md`（判準 G1–G5，不得修改）。
> 使用者核准：第 1 階段（D071）。第 2 階段（正式量測）另行核准。

## 0. 目標與不變量

在 vLLM 0.33.0、`VLLM_BATCH_INVARIANT=1`、TP=8、FP16、8×A100 下，做出兩樣東西：

1. **BI 原版基準**（「BI 原版」）：vLLM 自己的路徑，只把自訂 all-reduce 的 2-stage 換成上游 6b013f57 的絕對 rank 順序。
2. **批次不變融合版**（「融合版」）：一個 kernel 完成 AR＋residual＋RMSNorm，輸出與 BI 原版**逐位元相同**，且每列結果與批次大小、列位置無關；圖模式下不做輸入複製。

不變量（所有程式都必須維持）：

- **I1**：每個元素 e 的跨卡加總為 `acc = float(x_0[e]); for k=1..7: acc += float(x_k[e]);` 再 `y = __float2half_rn(acc)`。k 是**絕對 rank 編號**，與執行的 rank、總大小、列位置無關。
- **I2**：residual 加法為 `z = __float2half_rn(__half2float(y) + __half2float(r))`。**不得用 `__hadd`**（c10::Half 的 `+=` 是先轉 float 相加再捨入；兩者在極端情況可能差一位）。
- **I3**：RMSNorm 的平方和照 BI 泛型 kernel：block 有 1024 個執行緒，執行緒 t 依序累加 idx = t, t+1024, t+2048, … 的 `x*x`（x = float(z)），運算形式（是否 FMA）照第 2 節步驟 0 查到的原版 SASS；再用 `cub::BlockReduce<float,1024>(…).Reduce(v, CubAddOp{}, 1024)`；`s = rsqrtf(v / (float)H + eps)`。
- **I4**：輸出 `out[e] = __float2half_rn((float(z[e]) * s) * float(w[e]))`，先乘 s 再乘 w。
- **I5**：數值路徑不受讀取輪數、寄送順序、block 數、列分配影響（這些只影響效能）。

## 1. 整體結構（三個 .so，同一個 build）

```
exp/E04_B_batch_invariant/
  vendor/                      已有：4ba787ec9 與 6b013f57 原始碼（含 sha256）
  csrc/
    bi_custom_ar.cu            自訂 AR 的 op 綁定（照 vLLM 4ba787ec9 的 csrc/custom_all_reduce.cu 逐行移植），
                               以巨集 E04_FIXED 選擇 include vendor/vllm_4ba787ec9 或 vendor/vllm_6b013f57 的 custom_all_reduce.cuh
    fused_bi.cu                融合版 kernel（由 M25 build 產生的 controlled_m25.cu 快照改寫，見第 4 節）
  build.py                     產生三個 .so 與 manifest.json（仿 exp/M25_vllm_decode/build.py:16-27,138-172）
  commopt_e04/                 由 exp/M25_vllm_decode/commopt_m25/ 複製後依第 5 節修改
  tests/test_g1.py             第 6 節的開發測試
```

三個 .so：

| 名稱 | 內容 | 用途 |
|---|---|---|
| `e04_ar_stock` | bi_custom_ar.cu，E04_FIXED=0（未修改的 4ba787ec9 header） | 只用於驗證「自己編的 AR」與 wheel 內建 AR 逐位元相同、速度相當 |
| `e04_ar_fixed` | bi_custom_ar.cu，E04_FIXED=1（6b013f57 header） | **BI 原版**的 AR |
| `e04_fused_bi` | fused_bi.cu | **融合版** |

編譯：nvcc 13.5、`TORCH_CUDA_ARCH_LIST=8.0`、`-O3`，**不加** `--use_fast_math`，不加 `-fmad=false`（除非步驟 0 查到原版是以不同設定編譯，則停下回報）。連結 `-lcuda`。

## 2. 步驟 0：實作前的事實確認（小助手做，交回後由 Opus 決定是否繼續）

寫入 `docs/reports/R17a_E04_step0.md`（≤ 80 行）：

1. 原版 `fused_add_rms_norm` width=0、`c10::Half`、`HasWeight=true` 實例的 SASS（`cuobjdump -sass vllm/_C_stable_libtorch.abi3.so`，找對應 mangled 名稱）：平方和累加是 `FFMA` 還是 `FMUL`＋`FADD`；`variance / hidden_size` 是 IEEE 除法序列還是 `MUFU.RCP` 近似；`rsqrtf` 是否為 `MUFU.RSQ`。貼出相關 SASS 片段（≤ 30 行）。
2. 4ba787ec9 的 `CubAddOp` 定義（`layernorm_kernels.cu` 或其 include），與 `csrc/custom_all_reduce.cu`（op 綁定）全文的位置與大小。抓不到就停下。
3. **Marlin 是否批次不變（GPU 小測試，八卡空閒時才做，R13）**：在 GPU 0 上，以 Qwen2.5-32B-AWQ 的 o_proj、gate_up、down、qkv 每 rank 形狀與 vLLM 實際使用的 AWQ Marlin GEMM 呼叫（取自 E03 trace 的 kernel 名稱；隨機權重以 vLLM 的 AWQ→Marlin 轉換流程產生），計算一個固定輸入列 r：(a) 單獨（M=1）；(b) 放在 M=2,4,8,16,32,48,63,64 的批次中不同位置。報該列輸出在各情況是否逐位元相同。
4. vLLM 0.33.0 BI 模式下 Qwen2 使用的 attention backend 與其 BI 處理（`v1/attention/backends/flash_attn.py:867` 附近），只列事實。

**決策規則（本書預先固定）**：
- 若 3 的結果為「逐位元相同」：G3／G4 沿用 M25 的 AWQ 模型。
- 若「不相同」：AWQ 模型在 BI 模式下本來就不可能批次不變，G3／G4 改用非量化 FP16 的 Qwen2.5-32B-Instruct 與 Qwen2.5-72B-Instruct（磁碟目前約 400 GB 可用，下載約 210 GB）。**下載與換模型前由 Opus 向使用者確認。** 第 1 階段的程式與測試不受影響（AR＋norm 與 GEMM 無關）。
- 若 1 查到原版用了非預設的浮點設定：停下，由 Opus 決定對齊方式。

## 3. BI 原版基準（`e04_ar_fixed`）

1. `bi_custom_ar.cu`：逐行移植 4ba787ec9 `csrc/custom_all_reduce.cu` 的 op 實作（`init_custom_ar`、`all_reduce`、`dispose`、`meta_size`、`register_buffer`、`get_graph_buffer_ipc_meta`、`register_graph_buffers`、`allocate_shared_buffer_and_handle`、`open_mem_handle`、`free_shared_buffer`），只改兩處：(a) `#include` 依 `E04_FIXED` 選擇 vendored header；(b) op 名稱空間改為 `e04_ar_stock`／`e04_ar_fixed`（以 `TORCH_LIBRARY`，簽名與 R16a 第 4–10 行完全相同）。不得修改任何演算法、門檻、block 數。
2. 替換方式（`commopt_e04/ar_swap.py`）：在 worker 載入模型**之前**，把 `vllm._custom_ops` 模組中這 10 個 Python 包裝函式（R16a：`_custom_ops.py:3271-3400`）改為呼叫 `torch.ops.e04_ar_fixed.*`。`CustomAllreduce` 類別本身（buffer 配置、capture、register_graph_buffers、should_custom_ar）完全不動。由環境變數 `COMMOPT_E04_AR=fixed|stock|wheel` 控制，預設 `fixed`。
3. 兩臂都用 `e04_ar_fixed`：BI 原版臂所有 AR 走它；融合版臂中**未被融合的 AR**（例如 vocab embedding 的 AR）也走它，以確保兩臂除了被融合的地方完全相同。

## 4. 融合版 kernel（`fused_bi.cu`）

起點：M25 建置時產生的 `controlled_m25.cu`（`exp/M25_vllm_decode/build.py:31-135` 的輸出；複製一份到 `csrc/` 當作基底，並在檔頭註記來源 sha256）。保留 M25 的：start barrier、epoch／flags／landing parity、LL128 push 與 receive、last-block epoch 推進、`THREADS=1024`、`BLOCKS=64`、`slot_rows`、D058 的讀取輪數與錯開寄送政策（`READ_STRIDE`、`FUSED_ROTATE_PEERS` 編譯旗標照 M25 dispatch）。只做以下修改：

**4.1 Peer 指標改為由 RankData 讀取（為了去除複製）**
- Args 中的 `x[8]`（對稱記憶體輸入）改為 `const RankData* rd`（`struct __align__(16) RankData { const void* ptrs[16]; }`，與 vLLM common.cuh:64 相同定義）。kernel 開頭 `RankData dp = *rd;`，之後 `const __half* xk = (const __half*)dp.ptrs[k]`。
- 其他 Args 不變。

**4.2 加總順序（I1）**
- 刪除 M25 的「依原版 owner 輪轉」加總（build.py:62-84 的 patch）。改為對每個 16-byte 單位 u：`float acc[8]`；`acc[j] = __half2float(x_0[u][j])`；`for k=1..7: acc[j] += __half2float(x_k[u][j])`；`y[j] = __float2half_rn(acc[j])`。k 固定 0..7。讀取（load）的發出順序可以照 M25 的 `READ_STRIDE` 與 peer 輪轉，但**累加順序必須是 k=0..7**：先把 8 個 peer 的 16-byte 值全部載入暫存器 `v[8]`，再依 k=0..7 累加。

**4.3 residual 與共享記憶體列緩衝（I2）**
- 每個 block 處理一列時，配置 `__shared__ __half zrow[FUSED_HIDDEN]`（5120 或 8192；8192×2 = 16 KB）。
- 對每個單位 u：`z[j] = __float2half_rn(__half2float(y[j]) + __half2float(r[u][j]))`；寫回 global residual（只寫本 rank 負責的列，同 M25）並寫入 `zrow`。
- `__syncthreads()`。

**4.4 平方和（I3）**
- 刪除 M25 的「每執行緒 8 個連續元素兩兩相加」（build.py:106-109 的 patch）。
- 改為：`float v = 0.f; for (int idx = threadIdx.x; idx < H; idx += 1024) { float x = __half2float(zrow[idx]); v = <步驟 0 查到的形式>(x, x, v); }`。若原版是 FFMA，寫 `v = __fmaf_rn(x, x, v);`；若是 FMUL＋FADD，寫 `v = __fadd_rn(v, __fmul_rn(x, x));`。不得寫成 `v += x*x` 交給編譯器決定。
- `v = cub::BlockReduce<float,1024>(tmp).Reduce(v, CubAddOp{}, 1024);`，`CubAddOp` 逐字複製步驟 0 取得的定義。
- thread 0：`s = rsqrtf(<步驟 0 查到的除法形式>(v, (float)H) + eps)`；若原版是 IEEE 除法，寫 `__fdiv_rn(v, (float)H)`。寫入 `__shared__ float s_rstd`，`__syncthreads()`。

**4.5 輸出（I4）**
- 對本列每個單位 u：`out[j] = __float2half_rn(__fmul_rn(__fmul_rn(__half2float(zrow[8u+j]), s), __half2float(w[8u+j])))`；寫入本地輸出列並交給 LL128 push（M25 原有流程，只換資料來源）。

**4.6 不改的部分**
- LL128 push／receive、epoch、flags、landing buffer、start barrier、last-block 推進：完全照 M25。這些只搬運位元，不影響數值。

## 5. Python 整合（`commopt_e04/`）

由 `exp/M25_vllm_decode/commopt_m25/` 複製（kernel.py、model.py、worker.py、dispatch.py），修改如下：

**5.1 `kernel.py` 的 FusedStorage**
- 新增裝置記憶體 `rank_data = torch.empty(8*1024*1024, uint8)`，用來存放 RankData 槽（每槽 128 bytes）。
- **Eager（非擷取中）**：保留 `self.x[:t].copy_(partial)`；使用一個固定的「eager 槽」，其 `ptrs[k]` = 各 rank 對稱記憶體 `x` 的位址（初始化時由 symm_mem 取得 peer 位址並寫入一次）。
- **擷取中（`torch.cuda.is_current_stream_capturing()`）**：不複製。配置下一個槽 `slot = base + n*128`，把 `partial.data_ptr()` 記入 `self._pending.append(partial.data_ptr())`，kernel 以 `rd = slot` 啟動。
- `register_graph_buffers()`：仿 vLLM（R16a 第 69 行）：對 `_pending` 中每個指標，用 `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_RANGE_START_ADDR)` 取分配起點與 offset，`cudaIpcGetMemHandle(起點)`；以 `tp.cpu_group` 的 `broadcast_object_list`／`all_gather_object` 交換 (handle, offset)；對每個 peer `cudaIpcOpenMemHandle(cudaIpcMemLazyEnablePeerAccess)`（同一 handle 只開一次，用 dict 快取）；把每槽 8 個 peer 位址以一次 `cudaMemcpy` 寫入 `rank_data`；清空 `_pending`。這些 C 呼叫實作在 `fused_bi.cu` 的兩個 host 函式（`get_graph_ipc_meta(ptrs) -> (handles, offsets)`、`fill_slots(rank_data, slot_base_index, peer_ptrs)`），Python 只負責交換。
- 觸發時機：在 worker 初始化後包裝 `ca_comm.register_graph_buffers`（`cuda_communicator.py:159` 的 `self.ca_comm`）：新函式先呼叫原函式，再呼叫 `FusedStorage.register_graph_buffers()`。`CustomAllreduce.capture()` 結束時一定會呼叫它（R16a 第 32–40 行）。
- 若 `ca_comm` 為 None 或 disabled：停下回報（BI 模式下應為啟用）。

**5.2 `model.py`、`dispatch.py`、`worker.py`**
- 沿用 M25 的接點（R16a 第 217–219 行）。`dispatch.KERNELS` 的路由沿用 D058 政策。
- `worker.py` 在 `load_model` 前呼叫 `ar_swap.install()`（第 3 節），並斷言 `envs.VLLM_BATCH_INVARIANT` 為真。
- 第一層 input_layernorm（無 residual，Triton）與 lm_head 前的流程不變。

## 6. 開發測試（`tests/test_g1.py`；八卡空閒時才跑，R13；不是正式量測）

每項輸出通過／不通過、首個不一致的（H, T, rank, row, col, 兩值）。H ∈ {5120, 8192}，T ∈ {1..64}，FP16，輸入以固定 seed 產生。

- **T1 自編 AR 等於 wheel AR**：`e04_ar_stock` 對 wheel 的 `torch.ops._C_custom_ar.all_reduce`，所有 (H,T) 逐位元相同；另以 `force_1stage`／`force_2stage` 都測。
- **T2 修正後基準批次不變**：`e04_ar_fixed` 的 2-stage 結果等於其 1-stage 結果（逐位元），所有 (H,T)。
- **T3 融合版等於 BI 原版**：BI 原版參考 = `e04_ar_fixed` all_reduce → `torch.ops._C.fused_add_rms_norm`（BI 模式下啟動，即 width=0、block 1024）。比較融合版的 out（所有列、所有 rank）與 residual（各 rank 負責的列）。
- **T4 列不變性**：固定一列 r 的 8 份 partial 與 residual，把它放在 T=1..64 的批次、不同列位置（其他列隨機），融合版對該列的 out 與 residual 全部逐位元相同。
- **T5 圖模式無複製且正確**：以一個前置 kernel 產生 partial（例如 `torch.mul` 到圖池中的張量），擷取 CUDA graph（包在 `ca_comm.capture()` 內以觸發登記），重播 100 次（每次換輸入值），每次與 eager 融合版結果逐位元相同；並用 `torch.profiler` 確認重播期間沒有 DtoD memcpy。
- **T6 效能健全性（只報數，不判定）**：`e04_ar_stock` 對 wheel AR 在 H×T 16／32／64 的中位時間比（20 次重播 ×3），供 Opus 判斷自編基準有沒有變快或變慢。

## 7. 交付與停下條件

- 交付：上述檔案、`build/manifest.json`（所有原始檔與 .so 的 sha256、編譯旗標）、`docs/reports/R17_E04_impl.md`（≤ 80 行：每節實作對照本書的位置、T1–T6 結果、偏離）。不 commit。
- 先完成第 2 節並回報，**等 Opus 回覆後**才開始第 3–6 節。
- 停下：本書沒規定的選擇；任何測試失敗且原因不在本書的不變量內；需要改 vLLM 其他 kernel；GPU 不空閒時只做 CPU 工作，不搶用。
- 之前未經審查的程式（R16a 第 8 節列的檔案）：只可在完全符合本書時沿用；不符合的部分改寫。報告中列出沿用與改寫了哪些。

## 8. 步驟 0 結果與定案（Opus，2026-12-01，依 R17a；本節優先於第 4 節中「依步驟 0」的佔位）

- **4.4 平方和**：原版 SASS 為單一 `FFMA R3, R0, R0, R3`（`figures/E04_B_batch_invariant/step0/fused_add_rms_norm_half_w0_hasweight_sm80.sass:234`）。融合版寫 `v = __fmaf_rn(x, x, v);`。
- **4.4 除法與 eps**：原版為 IEEE 除法（MUFU.RCP＋FCHK＋Newton，失敗走慢路徑），之後**獨立的 FADD** 加 eps。融合版寫 `float q = __fdiv_rn(v, (float)H); float d = __fadd_rn(q, eps); s = rsqrtf(d);`。
- **4.4 rsqrt**：原版為 `rsqrtf` 的預設編譯（MUFU.RSQ 含次正規數縮放）。融合版呼叫 `rsqrtf(d)`，不加 fast-math，並在 T3 驗證。
- **4.5 輸出**：原版 `FMUL(x,s)` 再 `FMUL(·,w)` 再轉 half，與 I4 相同。
- **CubAddOp**：4ba787ec9 `csrc/cub_helpers.h:5-7`：`CUB_VERSION >= 200800` 用 `cuda::std::plus<>`，否則 `cub::Sum`。把 `cub_helpers.h` 放進 `vendor/vllm_4ba787ec9/`（附 sha256），融合版 `#include` 它並使用 `CubAddOp`。
- **op 綁定**：`csrc/custom_all_reduce.cu` 沒有 `TORCH_LIBRARY`；註冊在 vLLM 的綁定檔。`bi_custom_ar.cu` 照第 3 節自行以 `TORCH_LIBRARY(e04_ar_stock|e04_ar_fixed, m)` 註冊，簽名照 R16a 第 4–10 行；函式本體照 `custom_all_reduce.cu`。把 `custom_all_reduce.cu` 放進 vendor（附 sha256）。
- **Marlin 不具批次不變性**：AWQ Marlin 的 o_proj、gate_up、down 在 M ≥ 32 時與 M=1 不同（任意位置），qkv 全部相同（`figures/E04_B_batch_invariant/step0/marlin_bi.json`）。依第 2 節預先固定的規則，G3／G4 改用非量化 FP16 模型；**下載前向使用者確認**。第 1 階段（第 3–6 節）不受影響，照常進行。
- 測試腳本初始化 world_size=1 的 TP 群組：允許（測試用途）。
