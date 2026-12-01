# R10 方向 C 文獻：TP 推論的通訊與計算重疊

對應規格 S10。2026-12-01，Sonnet 小助手。細節與搜尋紀錄見 `lit/notes/dirC_overlap.md`。只陳述事實與缺口，不判定方向存廢。讀過全文（arXiv HTML）者：FLUX、SiFAR、Every µs、ParallelKittens、mKernel、MegaOps、TileLink、Triton-distributed、FlashOverlap、Entwine、NanoFlow；只讀摘要：ISO、Domino、T3、Comet、PRESERVE。

## 最前面提示（最接近本研究原型的工作）

- **沒有找到**「A100 decode、AR＋norm 與相鄰 GEMM 重疊、以資料內旗標驅動」三者同時成立的工作。
- **最接近的一篇是 MegaOps（2611.16248）**：4×A100（NVLink P2P、無 NVLS）上 decode 用 AllReduce 方案，各算子 kernel 以資料 tile 上的 semaphore 重疊（含 GEMM 的下游算子），長上下文 decode 對 vLLM 平均 1.15x。差異：旗標是獨立 semaphore 不是嵌在資料內；離線吞吐不是單 token 延遲；未見 AR＋residual＋RMSNorm 融合；1.15x 中屬於 AR 重疊的比例未拆解（未讀其 A100 多卡消融）。
- 反向證據：SiFAR（2607.08973 §8.4 圖 26）在 H200、Llama-3.1-8B TP=8 down-proj 量到，小 batch 下 GEMM+通訊融合（ParallelKittens）延遲相近或更差，BS=2048 才有幫助。

## 涵蓋表

| 工作 | 硬體與連線 | 階段 | A100 可否使用（所需硬體功能；依據） | 與本方向重疊的機制 | 仍留下的缺口 | 原文位置 |
|---|---|---|---|---|---|---|
| FLUX 2406.06858 | A100 PCIe／NVLink、H800 NVLink | 訓練、prefill、decode | 可；CUTLASS＋P2P，Hopper 才用 TMA，跨節點才用 NVSHMEM；A100 實測（§5 開頭、§4.2） | GEMM 與 RS／AG tile 融合；decode 對 vLLM 0.2.1 在 A100 NVLink 最高 1.30x，H800 無加速 | AG／RS 型非 AR＋norm；批次 64／512；基準為舊版 vLLM | §5.2、§6 Discussion |
| TokenWeave 2505.11329 | H100、B200；multimem（SM90+） | prefill 為主，附錄有 decode | 否；需 multimem／NVLS（既有筆記 §逐項對照） | 微批次重疊＋融合 RS／norm／AG；decode fuse-only 1.01–1.05x（B200） | A100 不可直接用；decode 重疊無獨立收益數字 | 既有筆記；§4.1–4.3、附錄 C.2 |
| flash-comm 2611.06634 | Hopper／Blackwell 單機 | decode | 發行版限 Hopper／Blackwell（既有筆記） | 資料內 sentinel、零穩態 barrier、PDL 串接 | 既有筆記未提延伸到相鄰 GEMM；本次未重讀 | 既有筆記 |
| Every µs 2607.16100 | GB200（4 卡，圖 1）、8 GPU 單節點；NCCL 裝置端 API | decode | LL／sentinel／double buffer 只需 P2P 存取（作者原文），multimem 為選項；全文無 `A100`（零命中） | 無 barrier 的 AllReduce；vLLM ITL −7–13%（4 卡）、−9–11%（8 卡） | 無 GEMM 重疊（`overlap` 零命中）；未融合 norm | §1、§2.2、§15.1 |
| SiFAR 2607.08973 | 8×H200，Megakernels；NVSwitch 內加總 | decode（低批次） | 部分；redundant pull／驗證 buffer 需 multimem，dual buffering 不需；全文無 `A100` | dual buffering、投機讀取＋驗證旗標；吞吐 +18.6%／+13.1% | 主張重疊在小批次無效，只用一種融合驗證 | §1、§2.5、§8.4 |
| MegaOps 2611.16248 | 4×A100 NVLink P2P；8×H100 NVLS | decode、prefill（離線） | 可；Triton／peer memory，A100 實測（§5.1、附錄 C.5） | 資料 tile semaphore 重疊 AR 與前後算子 | 非資料內旗標；吞吐非延遲；AR 重疊貢獻未拆 | §1、§5.1、附錄 C.5 |
| ParallelKittens 2511.13940 | H100、B200；TMA、register multimem | 算子層級 | 否；TMA 與 in-network reduction 為 Hopper 以後（§1、§3.1） | inter／intra-SM 重疊；GEMM+AR 3.62x（靠 in-network） | 無 decode；無 A100 | §1、圖 5、圖 7 |
| mKernel 2609.13585 | 2×8 H200；TMA、NVSwitch reduction | 算子層級 | 否；TMA 與 NVSwitch 加總（Table 1、§4） | tile 級 GEMM+AR 1.72x | 未見 decode；無 A100 | 摘要、§2.2、§4 |
| TileLink 2503.20313 | 8×H800、2×8 H800；NVSHMEM | 算子、端到端 | 未驗證；依賴 NVSHMEM，文中僅提 FLUX 有 A100 實作（§10） | tile 級 signal 融合；平均 1.32x vs PyTorch | 無 decode、無 A100 評估 | §1、§10 |
| Triton-distributed 2504.19442 | H800、AMD；NVSHMEM、含 multimem primitive | 算子 | 未驗證；`A100` 零命中 | signal_wait／putmem_signal | 無 AR+norm、無 decode | 表 1、§4.1 |
| FlashOverlap 2504.19519 | A800、RTX 4090；NCCL | 算子、LLM serving | 可（A800 為 SM80）；不用 TMA／multimem | GEMM 發訊號觸發 NCCL；GEMM+AR 占端到端 31.6–42.2% | 運算元尺寸遠大於 decode；`decode` 零命中 | 摘要、§2.3.1、附錄表 3 |
| Entwine 2609.11562 | A800 NVLink 單機（SM80） | 算子（GEMM+RS） | 可；CUTLASS＋CUDA IPC 旗標 | tile 級發布旗標、SM 預算 | 只做 RS；訓練／prefill 級尺寸；無 decode | §4.1、§5.1 |
| NanoFlow 2408.12757 | 8×A100 DGX | serving 吞吐 | 可；無特殊硬體 | nano-batch 重疊 | compute-bound 前提；非小批次延遲 | §1 |
| ISO 2409.11155（摘要） | 4090、A800 | prefill | 可（A800）；其餘未查證 | 序列內切分重疊 | decode 未涉及 | 摘要 |
| Domino 2409.15241（摘要） | DGX-H100 | 訓練 | 不適用 | 單批次切片 | 非推論 | 摘要 |
| T3 2401.16677（摘要） | 需新增硬體 track／trigger 與計算增強記憶體 | 訓練與推論子層 | 否；要改硬體 | 生產者輸出與通訊透明融合 | 無法在現有 A100 使用 | 摘要 |
| Comet 2502.19811（摘要） | 未查證 | MoE 訓練 | 未查證 | MoE tile 級重疊 | 非 TP AR | 搜尋片段、mKernel §2.2（二手） |
| PRESERVE 2501.08192 | 未查證 | decode | 未查證 | AR 期間預取權重（二手） | 原文未讀 | SiFAR §9（二手） |

Centauri、Lancet、PyTorch Async TP：未查證（見下）。

## 最接近的三篇

1. **MegaOps（2611.16248）**：同為 A100 NVLink（無 multimem）、decode、TP AR，以 tile 級訊號重疊；差在獨立 semaphore、吞吐指標、未融合 norm。
2. **FLUX（2406.06858）**：A100 NVLink 上唯一有 decode 端到端實測（1.30x vs vLLM 0.2.1，批次 64／512）的 GEMM 融合重疊；但對象是 AG／RS，不是 AR＋norm。
3. **flash-comm（2611.06634）＋Every µs（2607.16100）**：資料內旗標、無 barrier 的 decode AR，與本研究原型機制最近，但皆未延伸到相鄰 GEMM，且硬體為 Hopper 以上；SiFAR（2607.08973）另提供「小批次下重疊無益」的反向證據。

## 問題對照

1. 硬體依賴：TMA／multimem 的有 TokenWeave、ParallelKittens、mKernel、SiFAR（部分）；SM80 可用的有 FLUX、FlashOverlap、Entwine、MegaOps、NanoFlow。TileLink／Triton-distributed 依賴 NVSHMEM，A100 未驗證。
2. 批次切分：TokenWeave、NanoFlow 在 compute-bound 下有效；SiFAR 與 TokenWeave 自身 fuse-only 設定都指出小 decode batch 不用切分。
3. 資料內旗標：flash-comm、Every µs、SiFAR 做在 AR 本身，三篇都未延伸到相鄰 GEMM（Every µs 搜尋 `overlap` 零命中；flash-comm 依既有筆記）。
4. decode 端到端：FLUX A100 NVLink 1.30x（舊 vLLM）；MegaOps 4×A100 1.15x；TokenWeave B200 fuse-only 1.01–1.05x；Every µs 7–13%；SiFAR 13–19%（吞吐，皆為各自基準）。

## 查不到或無法存取的缺口

- Centauri、Lancet：arXiv 搜尋未命中；PyTorch Async TP 非 arXiv 論文。
- ISO、Domino、T3、Comet、PRESERVE 只讀摘要或二手引用；T3 是否為模擬未查證。
- MegaOps 附錄 C.5／圖 13 的 4×A100 數字僅讀文字，未讀圖與 AR 重疊消融；FLUX 的 prologue readiness 機制只有二手引述。
- 頁碼無法取得，以章節與圖表代替。
- 新增書目 10 筆已附加到 `lit/refs.bib`（arXiv MCP 匯出）。
