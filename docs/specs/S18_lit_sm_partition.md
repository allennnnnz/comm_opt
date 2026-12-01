# S18 文獻：通訊與計算之間的 GPU 資源（SM）自動分配

使用者 2026-12-01 同意（D076）。報告 `docs/reports/R18_lit_sm_partition.md`（≤ 80 行），筆記 `lit/notes/dirC_sm_partition.md`。沿用 `docs/specs/S08_lit_A_cost_model.md` 的「共同規則」（只用 arXiv MCP／DOI、記錄搜尋字串、事實與推論分開、不判定方向存廢、不讀 ~/flux 等目錄）。

## 背景（本研究已量到的事，供比對）

- 融合 AR＋norm 的延遲幾乎不隨 CTA 數變化（M18 步驟 b，固定 64 blocks）；時間主要是跨卡等待。
- 生成階段 decode GEMM（AWQ Marlin，grid 108、持續型、每 block 166,912 B 共享記憶體）主要受權重讀取限制（E03）。
- 兩者在兩個 stream 天真重疊會不定時卡死（D074），推測為跨卡自旋等待與持續型 GEMM 的共同駐留問題。

## 要回答的問題（每篇工作都填涵蓋表）

1. 哪些工作在**同一張 GPU 上**分配 SM（或 warp、CTA）給通訊與計算？分配是固定、手動、離線剖析，還是線上自動？依據什麼量（頻寬飽和、延遲曲線、成本模型）？
2. 是否處理通訊 kernel 自旋等待與持續型／鎖式 kernel 共同駐留造成的**死結**？用什麼保證（例如 cooperative launch、SM 保留、grid 上限）？
3. 是否利用「decode GEMM 受記憶體頻寬限制，不需要全部 SM」與「同步主導的通訊不需要很多 SM」這類特性？有沒有量化曲線？
4. 平台（A100／H100…）、場景（訓練／prefill／decode）、通訊型態（AR、AG/RS、all-to-all）、端到端改善。
5. NCCL／vLLM／SGLang 可用來限制通訊 SM 數的參數（例如 NCCL 的 CTA 上限、vLLM 自訂 AR 的 block 上限）與限制 GEMM grid 的方式（Marlin、cuBLAS、Triton 是否能指定 SM 數）：只列文件或原始碼事實與行號。

## 種子（需查證）

NanoFlow、Comet、Liger、FlashOverlap、TileLink、Triton-distributed、DeepEP（SM 數控制）、Centauri、Lancet、NCCL `NCCL_MAX_CTAS`／`NCCL_MIN_CTAS`、Green Contexts（CUDA 的 SM 分區功能）、MPS／MIG 的 SM 限制、SiFAR（§8.4）、MegaOps。已有筆記（`lit/notes/dirC_overlap.md`、`sifar_2607_08973.md`、`tokenweave_2505_11329.md`、`flash_comm_2611_06634.md`）只補「資源分配」角度，不重讀。

## 停下回報

找到幾乎相同的工作（A100 decode、AR 與 GEMM 共駐、以頻寬飽和與延遲曲線自動分配 SM）時，放在報告最前面並停下。
