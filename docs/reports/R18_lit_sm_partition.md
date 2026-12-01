# R18 文獻報告：通訊與計算的 SM 分配（對應 S18）

2026-12-01，Sonnet 小助手。細節與行號見 `lit/notes/dirC_sm_partition.md`。只陳述事實與缺口，不判斷新穎性或方向存廢。

## 最前面標記（規格書「停下回報」條件）
**MegaOps（2611.16248）在多項條件上與本研究情境重疊**：含 A100（單卡與 4×A100）、decode 使用 AR、通訊與 GEMM 為分開 kernel 並跨 stream 共駐、用 Green Contexts 劃小塊 SM 給通訊、有針對 CTA 排程順序的防死結機制、持續型 GEMM 的共駐 CTA 數上限（SMEM padding）。差別（事實）：SM 數與參數由圖層級實測自動調（一次調一個參數），不是由頻寬飽和或延遲曲線推出；原文未列通訊 SM 數；A100 結果在附錄 C.5，未確認其是否用 Green Context；未處理跨卡自旋等待造成的死結。是否「幾乎相同」由 Opus 判斷。

## 事實限制
今日 arXiv MCP 的 search／get_abstract／export_citations 全回 HTTP 403，無新搜尋；只讀已快取全文，refs.bib 未修改（所列條目均已存在）。

## 涵蓋表
| 工作 | 硬體與連線 | 場景／通訊 | A100 可用性與依據 | SM 分配方式與重疊機制 | 留下的缺口 | 原文位置 |
|---|---|---|---|---|---|---|
| MegaOps 2611.16248 | A100/L40/H100；4×A100 NVLink、8×H100 | 訓練無；prefill＋decode；AR（decode）、AG-RS | 有 A100 結果（附錄 C.5）；Green Context 在 A100 是否使用未載明 | Green Context 劃小塊 SM 給通訊；圖層級實測自動調 SMEM 上限 c、stage、stream 數；wait kernel 防排程死結 | 未列通訊 SM 數；無自旋等待死結討論；無 SM 數 vs 延遲曲線 | md 第 720–790、808、844 行 |
| FlashOverlap 2504.19519 | A800、RTX 4090 | 訓練與推論運算子；GEMM+AR/RS/A2A | 實測 A800（A100 同代）第 1198 行 | 通訊優先；NCCL 佔 SM 數視為已知；離線測頻寬曲線，線上延遲預測選分組 | SM 數不可調；無死結；無 decode 端到端 | 第 432、571–613 行 |
| NanoFlow 2408.12757 | 8×A100 DGX | prefill＋decode 混批吞吐；AR/AG | A100 實測 | 離線剖析 R→P 對照表，兩階段自動搜尋；block 數 8–128 | 無死結；非 decode 延遲場景；無 SM 保留 | §5.1.1–5.1.3、§6 |
| mKernel 2609.13585 | 8×H100、2×8 H200 | GEMM+AR 等五個 kernel | 非 A100；未載明 | 持續型 kernel 內分角色；on-GPU 控制器依 cycle counter 線上調（式 2） | 無死結討論；自適應只測單節點 | 第 23–25、267、353–359、630 行 |
| Entwine 2609.11562 | A800×2/4/8，單機 NVLink | GEMM+ReduceScatter | 實測 A800 | 共用 SM 池；通訊預算；離線端到端剖析選 | 非 AR、非 decode；未用「deadlock」詞，但以預算保留算力 | 第 154–174、564–568、835–852 行 |
| Comet 2502.19811 | H800、L20 | MoE 訓練；A2A | 主文無 A100 結果 | block 特化；n_c 隨 M／TP 變（18→26） | 無死結；非 AR | 第 111、420–424、1198 行 |
| TileLink 2503.20313 | （見原文） | GEMM+RS、AG+MoE | 未核對 | 範例寫死 20 SM 給通訊 | 固定手動；無死結 | 第 641、648 行 |
| Triton-distributed 2504.19442 | H800 | AG-GEMM、GEMM-RS | 未核對 | 手動；依頻寬算式（本地 reduce 470 GB/s，≤15 SM） | 手動；無死結 | 第 249、816–828、954–958 行 |
| ParallelKittens 2511.13940 | H100/B200 | GEMM+AR 等 | 依賴 NVSwitch 網內加總（推論：A100 無） | inter-SM vs intra-SM 兩種排程 | 無自動分配 | 第 102–111 行 |
| DeepEP（README） | 多卡/RDMA | MoE A2A | — | `num_sms` 手動覆寫；`get_theoretical_num_sms` 依拓撲與量估算 | 非 AR/GEMM 共駐 | GitHub main，無行號 |

## 最接近的三篇
1. MegaOps：Green Context 固定劃分＋實測自動調，處理共駐排程順序（見上）。
2. FlashOverlap：離線頻寬曲線＋延遲預測，線上搜尋分組；通訊 SM 數為給定常數。
3. mKernel：唯一線上自適應調 SM 分割，依 cycle counter 求完成時間相等；H100/H200，非 AR 共駐死結議題。
（NanoFlow 為離線剖析；Entwine 為離線預算，也相近。）

## 死結處理（問題 2）
- 只有 MegaOps 明確處理：wait kernel 保證先發 kernel 先取得資源；依據為經驗觀察「CUDA 先排完一個 kernel 的全部 CTA 再排下一個」。
- Entwine 以通訊預算保證留算力給計算（因通訊 block 佔 SM 等輸入），但未稱死結。
- 其餘（FlashOverlap、NanoFlow、mKernel、Comet、TileLink、Triton-distributed）全文搜尋無 deadlock 相關內容。
- Green Contexts 文件：不保證並行執行；未討論死結。

## 旋鈕（問題 5，公開來源）
- NCCL：`NCCL_MAX_CTAS`／`NCCL_MIN_CTAS`（自 2.17，上限 64，2.25 以前 32；預設未定義）；MAX／MIN_NCHANNELS 自 2.17 棄用。
- vLLM 自訂 AR（commit 4ba787ec9）：C++ `allreduce(..., block_limit)`，`kMaxBlocks = defaultBlockLimit = 36`（`custom_collective_common.cuh` 第 35、39 行；`custom_all_reduce.cuh` 第 238、245 行）；Python 層未暴露。
- Marlin：grid = SM 數 × blocks_per_sm（=1）（`marlin.cu` 約第 356 行，WebFetch 轉述行號待核對）；無 SM 數參數。
- cuBLAS：`cublasSetSmCountTarget()` 可降低可用 SM 數；Triton：未查證。
- Green Contexts（CUDA 13.1 起 runtime 直接提供）：Hopper 最小分割 8 SM；sm_80 最小分割與對齊值未取得。

## 查不到或無法存取的缺口
- 問題 3：沒有一篇給出「decode GEMM 受權重頻寬限制、SM 少仍飽和」或「同步主導的通訊只需少數 SM」的 SM 數–延遲曲線（A100）。NanoFlow 只有 GEMV／網路 kernel 在 block 數 128 飽和的說法；mKernel 有 2–64 SM 的掃描圖但為 H100。
- Liger、Centauri、Lancet、MPS／MIG SM 限制文獻：未查證（API 403；Centauri、Lancet 前次亦查不到）。
- Triton 能否指定 SM 數；Green Context 在 A100（sm_80）的最小分割；cuBLASLt 是否另有 SM 數偏好屬性；NCCL 原始碼行號與 commit（只引文件）；Marlin 行號為轉述；DeepEP 無 commit。
- TileLink、Triton-distributed 的 A100 可用性與完整硬體：未核對。
