# R17 E04 第 1 階段實作報告（S17 第 3–6 節；只描述事實）

最終完整測試：`results/E04_B_batch_invariant/dev_tests/20261201_181251_full/log.txt`（`torchrun --nproc-per-node 8 tests/test_g1.py`，`VLLM_BATCH_INVARIANT=1`；開跑前 `nvidia-smi --query-compute-apps` 為空，結束後無殘留）。同目錄另有較早的分段執行（含一次失敗：shared memory 未對齊 16 位元組造成 misaligned address，已修；一次 T5b 偵測方式錯誤，已修）。build：`exp/E04_B_batch_invariant/build/manifest.json`（10 個原始檔與 3 個 .so 的 sha256、旗標、nvcc 13.5、torch 版本）。**沒有 commit。**

## 結果（T1–T6）
| 測試 | 結果 |
|---|---|
| T1 e04_ar_stock = wheel AR（1stage／2stage／預設 × H∈{5120,8192} × T=1..64，8 rank） | 通過（384 組） |
| T2 e04_ar_fixed 2-stage = 1-stage | 通過（128 組）；對照：e04_ar_stock 2-stage ≠ 1-stage 出現在 1024 個（組,rank）中的 680 個，證明測試有鑑別力 |
| T3 融合版 = BI 原版（e04_ar_fixed → `_C.fused_add_rms_norm`；out 全列、residual 各 rank 自己的列） | 通過（128 個 (H,T)） |
| T4 列不變性（固定列放在 T=1..64、位置 {0,T/2,T-1}，其他列隨機） | 通過（378 組） |
| T5a 圖重播 = eager 融合版（5 個 (H,T)×100 次，每次換輸入） | 通過（500 次） |
| T5b 重播期間無 DtoD memcpy（torch.profiler，5 次重播） | 通過；對照圖（含一次 copy_）偵測到 `memcpy128_aligned`，融合圖皆無 |
| T6 效能（只報數） | 見下 |

任何測試皆無不一致（無「首個不一致」可報）。

T6（圖重播，每次重播 μs，3 組×20 次重播取中位，8 rank 平均；比值 = 自編 stock ÷ wheel）：
H=5120：T16 24.75/23.71 = 0.958；T32 29.64/27.19 = 0.917；T64 30.04/31.97 = 1.064。
H=8192：T16 29.67/30.63 = 1.032；T32 31.69/32.91 = 1.039；T64 35.39/38.66 = 1.092。
三組之間離散不小（例如 wheel H=5120 T=16 為 24.75、39.22、23.02），中位數的差異多在組間雜訊範圍內。「H×T 16／32／64」我解讀為 T∈{16,32,64}×H∈{5120,8192}。

## 實作對照（本書位置 → 檔案）
- 第 1 節三個 .so：`build.py` → `build/`（e04_ar_stock、e04_ar_fixed、e04_fused_bi）；nvcc `-O3`，無 fast-math、無 `-fmad=false`，`-lcuda`。
- 第 3 節：`csrc/bi_custom_ar.cu`（移植自 vendor/vllm_4ba787ec9/custom_all_reduce.cu；`E04_FIXED` 選 header；`TORCH_LIBRARY(E04_NS)`，schema 照 R16a 第 4–10 行）；`commopt_e04/ar_swap.py`（換 `vllm._custom_ops` 的 10 個函式；`COMMOPT_E04_AR=fixed|stock|wheel`，預設 fixed）；`worker.py` 的 `E04Worker.init_device` 先斷言 BI 再 `ar_swap.install()`。
- 第 4 節：`csrc/fused_bi.cu`（基底快照 `csrc/base/controlled_m25_snapshot.cu`，sha256 a428bcd6…f61c，由 M25 build.py 的 `integration_source` 產生）。4.1 `RankData` 槽；4.2 k=0..7 絕對順序；4.3 `__float2half_rn(float(y)+float(r))`、`__shared__ zrow`；4.4 `__fmaf_rn`、`cub::BlockReduce<float,1024>`＋`CubAddOp`（include vendor 的 `cub_helpers.h`）、`__fdiv_rn`＋`__fadd_rn`＋`rsqrtf`（第 8 節）；4.5 `(z*s)*w`。LL128／epoch／barrier 未動。
- 第 5.1 節：`commopt_e04/kernel.py`（`FusedStorage`：自有 `rank_data` 8 MiB、槽 0 為 eager 槽、擷取中不複製且記入 `_pending`；`register_graph_buffers` 用 `broadcast_object_list` 交換 handle/offset，handle 以 dict 快取只開一次；`hook_graph_registration` 包裝 `ca_comm.register_graph_buffers`，ca_comm 為 None 或 disabled 時 raise）。host 輔助函式在 `fused_bi.cu`。
- 第 5.2 節：`dispatch.py`、`model.py` 沿用 M25 接點與 D058 路由（h5120／h8192／h8192_rotated）；`worker.py` 見上。
- 第 6 節：`tests/test_g1.py`。

## 沿用與改寫（R16a 第 8 節列出的未審查程式）
- 改寫（不符本書）：`bi_ar/bi_ext.cu`（單檔、以 vLLM 的 graph_unreg_buffers_ 取槽、殘差用 `__hadd`、逐元素讀取）→ 改為 `csrc/bi_custom_ar.cu`＋`csrc/fused_bi.cu`；`commopt_e04/bi_ar.py` → `ar_swap.py`；`commopt_e04/kernel.py`（`BIFusedStorage`，用 vLLM 的 RankData 登記）→ 重寫成 5.1；`build.py` 重寫。
- 沿用（與本書相符）：`dispatch.py`（原樣）、`model.py`（只有 E04 字串；呼叫簽名沿用 M25）、`worker.py` 大部分（M25 `GPUModelRunner` 流程、capture sizes、trace），只改 `load_model` 內建構儲存／hook 與新增 `init_device`。
- 淘汰的舊檔移到 `exp/E04_B_batch_invariant/superseded/`（bi_ar/、dev_tests/、test_bitwise.py），未刪、未 commit。

## 偏離與需要 Opus 決定的點
1. 本書表格只列一個 `e04_fused_bi.so`，但 M25 dispatch 有三種編譯變體（H5120／H8192／H8192 兩輪＋旋轉）。我用 template 參數在同一個 .so 內放三個 kernel 實例，以 `route` 整數選擇；算術完全相同。
2. 5.1 說 host 函式有兩個；因為開啟對方 IPC handle 也需要 C 呼叫，我多加第三個 `open_ipc_handle`。
3. `bi_custom_ar.cu` 用 ATen 型別（非 stable ABI）且 `PYBIND11_MODULE` 為空殼（ops 於載入時註冊）；`init_custom_ar` 的檢查合併成一個 `TORCH_CHECK`（原版為三個 `throw`）。
4. 擷取圖中 `partial` 要求 `is_contiguous()` 且 16 位元組對齊，否則 raise（本書未明說）。
5. 測試用 vLLM 自己的 `CustomAllreduce`（經 `ar_swap` 換成 e04_ar_fixed）做 T3 參考與 T5 的 capture，T1／T2／T6 用自己照 `CustomAllreduce.__init__` 寫的 `ArCtx`。T3 參考的 AR 走預設演算法選擇（T2 已證明 1/2-stage 相同）。
## 未做／未解決
- `E04Worker`／`install_forward` 在真實 vLLM 引擎（Qwen2 模型）中**未**執行（未下載模型，依指示）；只確認模組可 import。
- 圖模式端到端（`FULL_DECODE_ONLY` 下 capture 的所有層）未測，T5 只測單層 kernel 的圖行為。
- T6 離散大，未做更多重複。
