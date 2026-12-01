# 方向 C 文獻筆記：通訊與計算的 SM 分配（S18 / R18）

2026-12-01，Sonnet 小助手整理。只記事實；「推論」另標。不判定方向存廢。
全文來源：arXiv MCP `download_paper` 已快取於 `papers/arxiv/<id>.md`；行號指該 md 檔行號（章節名取自原文）。
**限制**：今日 arXiv MCP 的 `search_papers`／`get_abstract`／`export_citations` 全部回 HTTP 403，故無法新增搜尋，也無法新匯出 BibTeX；本次只讀已快取全文，並沿用 `lit/refs.bib` 既有條目（皆為先前 MCP 匯出）。`lit/refs.bib` 未改動。

## 搜尋紀錄（2026-12-01）

| 搜尋字串 | 結果 | 備註 |
|---|---|---|
| NanoFlow towards optimal LLM serving throughput | 403 錯誤 | 改用快取 2408.12757 |
| "SM" partition communication computation overlap GPU kernel fine-grained | 403 錯誤 | 未取得新結果 |
| Comet fine-grained computation-communication overlapping MoE | 403 錯誤 | 改用快取 2502.19811 |
| `get_abstract` 2502.19811、`export_citations` 2504.19519/2609.11562 | 403 錯誤 | refs.bib 已有條目 |
| 對 11 份快取全文 grep：SM／thread block／deadlock／partition／budget／controller | 命中見下 | 本地搜尋 |
| Liger、Centauri、Lancet | 未查證 | 前次 S10 也查不到 Centauri、Lancet；今日 API 403 |

## 1. MegaOps（2611.16248，refs 鍵 lin2026megaops）
- 事實：把運算與通訊寫成分開的 kernel，放不同 stream 重疊（圖 1c，第 120–148 行）。單 GPU 含 A100 40GB、L40、H100；多 GPU 含 4×A100（NVLink 100 GB/s 單向）與 8×H100（第 808 行）；A100 的多卡結果在附錄 C.5（第 808 行）。
- 事實：以 Green Contexts 把一小部分 SM 劃給通訊 kernel，「a few SMs are sufficient to supply sufficient bandwidth」，並引 (28, 31) 為依據（第 724–731 行）。本文未列劃給通訊的 SM 數。
- 事實：防死結用 CuSync 的「wait kernel」：同 stream 上先發 wait kernel，等前一個 kernel 的任一 CTA 開始執行才排後一個，使先發 kernel 先取得硬體資源（第 720–721 行）。原文自述依據為「Empirically, CUDA schedules all CTAs of a kernel before scheduling the next」。
- 事實：持續型 GEMM 且波數少時，CUDA 會把 CTA 全排到剩餘 SM，前一 kernel 結束後釋出的 SM 閒置（第 767 行）。作法是 SMEM padding 限制每 SM 共駐 CTA 數，上限參數 c，SMEM 設為 C/(c+1)+1（C 為 SMEM 容量），由 graph pass 自動調 c（第 767–776 行（c 參數第 769 行起））。
- 事實：圖層級自動調參，一次只變一個參數，候選值預先定義，實測選最佳；亦調 stream 數、chunk 數、SMEM stage 數（第 783–790 行）。依據是實測，不是頻寬飽和模型。
- 事實：decode 用 AR（第 844 行）；decode 吞吐為最佳基準的 1.09–1.10 倍，vLLM 的 1.14–1.48 倍（H100 短 context，第 6、875 行）。
- 推論：原文把 AR 與 GEMM 分開 kernel、跨 stream 共駐，與 D074 的情境同類；原文未提「自旋等待跨卡」造成的死結，只處理 CTA 排程順序。
- 未載明：Green Context 的 SM 數如何選；A100 是否也走 Green Context 路徑。

## 2. FlashOverlap（2504.19519，hong2025efficient）
- 事實：通訊 kernel 優先；通訊佔用 SM 數確定後，剩餘 SM 給 GEMM，GEMM 延遲依新的波數（wave）調整估計（第 432 行）。
- 事實：離線階段取得 GEMM 設定、通訊頻寬曲線（隨資料量取樣內插，圖 8）、以及 NCCL 通訊佔用的 SM 數（第 571–582 行）；線上階段以延遲預測搜尋最佳分組（第 571 行）。
- 事實：NCCL 佔用的 SM 數「can be derived」，即被當作已知常數，不是調整旋鈕（第 582 行）。
- 事實：實測平台 A800、RTX 4090（第 1198 行）；場景為 GEMM+AR／RS／All2All 運算子，訓練與推論；原文提及 LLM 推論用「預先搜尋代表性 GEMM 大小再最近鄰匹配」（第 610 行）。
- 事實：自述限制：若資源爭用型態變化太快或不可控，預測精度下降，但重排保證正確（第 613 行）。未討論死結。

## 3. NanoFlow（2408.12757，zhu2024nanoflow）
- 事實：單機 8×A100 DGX、LLaMA-2-70B；分配 GPU 資源給各 nano-operation，兩階段自動搜尋；第二階段實測 kernel 互相干擾後重排（摘要、§5.1.2–5.1.3）。
- 事實：NVIDIA GPU 不提供對算力、記憶體、網路頻寬的明確控制，故用 GEMM 效能當資源比例 R 的代理，量 GEMV／網路 kernel 在不同 R 下的效能 P，建成 R→P 對照表（§5.1.1，表 3：網路 kernel R=0.1→P=0.3、0.2→0.5、0.8→0.9）。
- 事實：以 thread block 數、warp 數、tile 大小掃出各 kernel 最佳實作；GEMV 與網路 kernel 的 block 數限制在 8–128（步長 8），因 128 blocks 即飽和（§5.1.1）。
- 事實：實作用 CUDA events 管順序（§6）。未見 SM 保留或死結討論（對全文搜尋 deadlock 無命中）。場景為 prefill＋decode 混批的吞吐，非 decode 延遲；A100，TP 的 AR／AG。
- 事實：稱「端到端為 compute bound」（摘要），與本研究量到的 decode GEMM 受權重讀取限制不同；兩者場景不同（大批次吞吐 vs 小批次）。此為事實對照，非判斷。

## 4. mKernel（2609.13585，mao2026mkernel）
- 事實：持續型單一 kernel，把 SM 分成計算與通訊角色；晶片上控制器在執行期自適應調整分割，因「the best SM partition varies with the kernel and input shape」（摘要第 23–25 行）。
- 事實：控制器以 thread block 累計的 cycle counter 估兩種角色每任務成本，令預測完成時間相等：n_s* = B·R_sC_s/(R_pC_p+R_sC_s)（第 359 行，式 2）。block 在任務邊界檢查共享目標並切換角色（第 353–354 行）。
- 事實：靜態掃描的最佳通訊 SM 數範圍 2–64（第 267 行，圖 3）。測試平台 2 節點×8 H200；單節點掃描用 8 H100；GEMM+AllReduce 為五個 kernel 之一；自適應僅在單節點測（第 140、351、630 行）。
- 事實：全文搜尋 deadlock／co-resident 無命中。非 A100。

## 5. Entwine（2609.11562，ma2026entwine）
- 事實：GEMM–ReduceScatter；共用 SM 池，以「通訊預算」限制同時駐留的通訊 block 數（第 154–174 行）。
- 事實：「Communication blocks retain their SM resources while waiting for inputs. The budget must therefore leave capacity for computation to produce those inputs」；grid 大小全程不變，駐留中的通訊 block 數隨 admitted／complete 變化（第 564–568 行）。這是對「通訊 block 佔住 SM 自旋、卡住產生輸入的計算」的明確處理（以預算保證），但原文未用「deadlock」一詞（搜尋無命中）。
- 事實：預算與 reducer grid（128／256／512 threads）由離線端到端剖析選擇（第 835–838 行）。
- 事實：平台 A800-SXM4-80GB ×2/4/8，單機 NVLink（第 852 行）；場景訓練與推論的 GEMM+RS，非 AR、非 decode。

## 6. Comet（2502.19811，zhang2025comet）
- 事實：MoE 層融合 kernel；thread block 特化，通訊與計算在不同 block；「adaptive thread block assignment」（第 111、384–420 行）。Hopper 上每 SM 僅容一個 block，總 block 數等於 SM 數（132）（第 382、444 行）。
- 事實：最佳 n_c（通訊 block 數）隨輸入長度與並行策略改變：TP=8 時 M 由 4096 到 16384，最佳 n_c 由 18 變 26（第 420–424 行，圖 8）。
- 事實：H800、L20；MoE All2All；訓練（第 132 行）。A100 不在主文結果（第 1198 行說明可在 RTX 3090／A100 上跑，但未報告結果）。
- 事實：未見死結討論。

## 7. TileLink（2503.20313）與 Triton-distributed（2504.19442）
- TileLink 事實：GEMM+ReduceScatter、AllGather+MoE 範例皆寫死「use 20 SMs for communication」（第 641、648 行）；另有「hybrid resource mapping」（DMA 引擎＋SM）（第 858、900 行）。固定、手動。
- Triton-distributed 事實：通訊與計算放不同 stream，「both require SMs」（第 249 行）；資源分割原則為「make sure all the async-tasks … complete at the same time」，H800 上 GEMM 用 116 SM、跨節點 P2P 1 SM、第一個本地 reduce 16 SM（第 954–958 行）；本地 reduce 頻寬需超過 470 GB/s 才能完全重疊，故「no more than 15」SM 即足（第 816–828 行）。手動，依 H800 頻寬算式；intra-node 通訊走 copy engine（第 955 行）。
- 兩者皆未見死結討論。

## 8. ParallelKittens（2511.13940）、Flux（2406.06858）
- ParallelKittens 事實：區分 inter-SM 與 intra-SM 兩種重疊排程；GEMM+AR 用 inter-SM 搭配網內加總快 3.62 倍（H100/B200）（第 102–111 行）。依賴 NVSwitch 加總；A100 無此硬體（推論）。
- Flux：既有 dirC_overlap.md 已記；未重讀。

## 9. 其他種子
- DeepEP（GitHub README main 分支，抓取 2026-12-01）：dispatch／combine 呼叫可傳 `num_sms` 手動覆寫；範例用 `get_theoretical_num_sms(num_experts, num_topk)` 依拓撲與通訊量估 SM 數；NVLink-only 傳輸可走 copy engine（num_sms=0），RDMA 與混合須佔 SM。屬 MoE All2All；未取得 commit 號與行號。
- NCCL-BOT（2611.11303）：只改 algorithm／protocol，不動 channel 數（第 234 行）；與 SM 分配無直接關係。
- SiFAR（§8.4）、TokenWeave、flash-comm：既有筆記未含 SM 分配內容（grep 無命中）；未重讀原文。
- Liger、Centauri、Lancet、MPS／MIG 的 SM 限制文獻：未查證。

## 10. 旋鈕事實（公開來源）

通訊側：
- NCCL：`NCCL_MAX_CTAS`／`NCCL_MIN_CTAS`（自 2.17），預設未定義，上限 64（2.25 以前 32）；`NCCL_MAX_NCHANNELS`／`NCCL_MIN_NCHANNELS` 自 2.17 起棄用，兩者並存取較嚴格者。來源：https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html 。
- vLLM 自訂 AR（commit 4ba787ec9，v0.33.0，檔案 `csrc/custom_all_reduce.cuh` 與 `custom_collective_common.cuh`，本地副本 `exp/E04_B_batch_invariant/vendor/vllm_4ba787ec9/`）：`kMaxBlocks = 36`（common 第 35 行）、`defaultBlockLimit = 36`（第 39 行）；`allreduce(..., threads=512, block_limit=defaultBlockLimit)`（cuh 第 238 行），超過 kMaxBlocks 即丟例外（第 245–248 行）；註解稱 36 blocks 在 A100、A10、A30、T4、V100 上最佳或接近最佳（第 230–236 行）。Python 層（`vllm/distributed/device_communicators/custom_all_reduce.py`）未見 block_limit 參數（grep 無命中）。
- DeepEP：`num_sms`（見上）。

GEMM 側：
- vLLM Marlin（commit 4ba787ec9，`csrc/quantization/marlin/marlin.cu`，WebFetch 轉述行號，需對原檔核對）：SM 數由 `cudaDevAttrMultiProcessorCount` 取得（約第 556 行），grid = `sms * blocks_per_sm`（約第 356 行，blocks_per_sm 為 1），kernel 以該 grid 啟動（約第 399 行），鎖／工作區至少 sms 項（約第 691 行）。無使用者參數可指定 SM 數（本次未見）；Python 端 `marlin_make_workspace_new` 以 `num_compute_units(device) * max_blocks_per_sm` 設工作區大小（`vllm/model_executor/layers/quantization/utils/marlin_utils.py` 第 408–415 行，已核對本地 v0.33.0）。
- cuBLAS：`cublasSetSmCountTarget()` 可覆寫 library 執行時可用的 multiprocessor 數，用於與其他 stream 並行工作；值不得超過裝置 SM 數，0 為預設（cuBLAS 文件 §2.4.24，https://docs.nvidia.com/cuda/cublas/index.html ）。
- Triton：本次未查證是否有指定 SM 數的參數。
- 通用：CUDA Green Contexts（https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html ）。以 `cudaDevSmResourceSplitByCount`／`cudaDevSmResourceSplit` 分割；CUDA 13.1 起 runtime 直接提供；「concurrent execution of independent GPU work is not guaranteed」；分割可重疊（oversubscription）；頁面未討論死結；未列 sm_80 的最小分割與對齊（附錄 Table 33 只見 2／4／8 三個值，無法對應架構）。Hopper 例：最小 8 SM、SM 數須為 8 的倍數（useFlags=0）。
