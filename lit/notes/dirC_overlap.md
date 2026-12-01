# 方向 C 文獻筆記：TP 推論的通訊與計算重疊（S10 / R10）

2026-12-01，Sonnet 小助手整理。只記原文直接支持的事實；「推論」另行標示。已有筆記的 TokenWeave、flash-comm 只補缺漏，不重述。全文以 arXiv MCP `download_paper`（HTML 版）取得，用 `search_paper_text` 查關鍵字。章節編號取自 MCP 回傳的 section_id，頁碼無法取得，以章節與圖表代替。

## 搜尋紀錄（arXiv MCP，2026-12-01）

| 搜尋字串 | 結果 | 命中 |
|---|---|---|
| Domino: Eliminating Communication in LLM Training... | 3 | 2409.15241 |
| T3: Transparent Tracking and Triggering... | 3 | 2401.16677；另得 Comet 2502.19811 |
| TileLink: Generating Efficient Compute-Communication Overlapping Kernels... | 3 | 2503.20313；FlashOverlap 2504.19519 |
| Triton-distributed compute communication overlapping kernels | 3 | 2504.19442 |
| Centauri: Enabling Efficient Scheduling...；ti:Centauri communication-computation overlap | 3+3 | 未找到 Centauri（只得無關論文） |
| ti:Lancet iteration-level communication overlapping | 3 | 未找到 Lancet |
| Comet: Fine-grained Computation-communication Overlapping for MoE | 3 | 2502.19811 |
| decode all-reduce GEMM overlap tensor parallel inference small batch latency fused（2025 起） | 8 | SiFAR 2607.08973、Shift Parallelism 2509.16495 等 |
| overlap all-reduce with GEMM tensor parallel LLM inference A100 NVLink fused kernel decode | 8 | mKernel 2609.13585 |
| ParallelKittens multi-GPU kernels simplified | 3 | 2511.13940 |
| PRESERVE prefetching model weights L2 cache overlap collective | 3 | 2501.08192 |
| megakernel multi-GPU tensor parallel low-latency decoding fused all-reduce persistent kernel（2025-03 起） | 6 | MegaOps 2611.16248、Event Tensor 2604.13327 |
| "flash-comm" self-synchronizing collective communication | 2 | 2611.06634（已有筆記） |

PyTorch Async TP 不在 arXiv，未查證（只在 TileLink §2.2、Entwine §5.1 被引用為 baseline）。種子清單其餘（FLUX、NanoFlow、ISO、TokenWeave、Every µs）見下。

## FLUX（arXiv:2406.06858v5）

- 事實：把 GEMM 與 ReduceScatter／AllGather 切成 tile，融合進單一 CUTLASS kernel（摘要、§1、§3–4）。
- 硬體：評估叢集為 A100 PCIe、A100 NVLink、H800 NVLink；A100 用 NVCC 11.8、H800 用 NVCC 12.2，CUTLASS 3.4.1、NVSHMEM 2.10.1（§5 開頭）。節點內只需 P2P，NVSHMEM 用於跨節點（§3.1、§4.2）。Hopper 上的寫出用 `cp.async.bulk.tensor`（TMA）變體（§4.2）。結論：A100 上有實測，TMA 只在 H800 路徑。
- 推論 decode：§5.2 以 vLLM 0.2.1，prefill batch 8、seq 2048，decode batch 64 或 512，模型 GPT-3 175B 與 Llama-2 70B。
- 結果（§5.2 文字）：對 vLLM／Megatron-LM，A100 NVLink decode 最高 1.30x，A100 PCIe 1.28x，H800 NVLink「no decoding speedups」；對 TransformerEngine，A100 NVLink decode 最高 2.10x。
- 小 m（§6 Discussion「Small m sizes and decoding」）：m ≤ 1024 時 Flux 勝 TransformerEngine 1.03–4.68x，唯一退步是 H800 的 ReduceScatter m=64（0.95x）。運算元層級 m 掃 64 與 512 以模擬 decode（§5.1）。
- 限制：評估的是 AllGather／ReduceScatter 型（§2 的 sharded activation 切法），不是 AllReduce＋norm；批次 ≥ 64。
- 就緒信號機制：mKernel 引言（二手）稱 Flux 在 GEMM prologue 做 readiness check；本筆記未直接核對 FLUX 原文此點。

## TokenWeave（arXiv:2505.11329）— 補缺漏

- 已有 `lit/notes/tokenweave_2505_11329.md`。補充：Every µs（2607.16100）與 SiFAR（2607.08973 §2.5）都把 TokenWeave 列為「靠微批次拆分藏通訊」，SiFAR 稱其在 compute-bound（prefill 或大批次 decode）有效，低延遲小批次下無足夠計算可藏（SiFAR §2.5，原文）。這是 SiFAR 對 TokenWeave 的描述，不是 TokenWeave 自己的主張。

## flash-comm（arXiv:2611.06634）— 補缺漏

- 已有筆記。未補新內容；題名核對為「flash-comm: Self-Synchronizing Collective Communication for LLM Decoding」，cs.DC，2026-11-04，與已有筆記一致。已將 BibTeX 加入 refs.bib（key `wang2026flashcomm`）。

## Every Microsecond Matters（arXiv:2607.16100v1；refs.bib 已有 `shen2026every`）

- 事實：NCCL 裝置端 API 之上的低延遲 AllReduce kernel：LL、sentinel 同步、double buffering、新的 two-shot LL128 atomic 設計，消除全域 barrier（§1 Introduction、§12 Low-Latency API Design）。
- 硬體：摘要／§2.2 說明 LSA（peer 直接 load/store，NVLink 或 PCIe）與 multimem（NVSwitch+NVLink SHARP）兩條路；作者主張 LL、sentinel、double buffering 只需 GPU 發起的 peer 存取、遠端寫入可被輪詢看見、緩衝重用前的裝置端排序（§2.2 末，原文）。圖 1 微基準在 4 張 GB200。全文搜尋 `A100` 零命中。
- decode：vLLM 實測 ITL 降 7–13%（4 GPU）、9–11%（8 GPU），涵蓋 Llama、DeepSeek、Qwen3-Next（§15.1、§17）。Llama-3.1-70B 在 4 GB200：AllReduce 小訊息 11.0 µs → 2.37 µs，ITL 降 8.7%（§1）。
- 與 GEMM 重疊：全文搜尋 `overlap` 零命中；未做 AR 與相鄰 GEMM 重疊。
- 差異：沒有融合 residual／RMSNorm（§1 貢獻清單未列；`fus` 搜尋只命中參考文獻）。

## SiFAR（arXiv:2607.08973v1；refs.bib 已有 `taneja2026sifar`）

- 事實：低延遲 TP 推論下，AllReduce 的前後 barrier 佔 32–62% 延遲（摘要）。三個手段：dual buffering 去掉 bottom barrier；redundant pull（每張卡用 `multimem.ld_reduce` 在交換器上做完整 payload 加總）；speculative reduction 去掉 top barrier，靠驗證 buffer（隨 payload 一起加總，結果等於 N×flag 才算成功，否則重跑）（§1）。
- 硬體：評估在 H200，整合 Megakernels（Spector et al. 2025）；redundant pull 與驗證 buffer 加總都依賴 NVSwitch 內加總（multimem）。dual buffering 不需特殊硬體（§1 原文：「well known」）。全文搜尋 `A100` 零命中。
- decode：AllReduce 延遲最多降 52%（≤32 KB），TP=8 端到端吞吐 +18.6%（Llama-3.1-8B）、+13.1%（Qwen3.5-397B-17B）（摘要）。
- 與重疊的關係（原文，§1 與 §2.5）：融合（FLUX、Triton-distributed、TileLink）與微批次（TokenWeave、DeepEP、NanoFlow）都「依賴大批次的計算來藏通訊」，低批次下無效。§8.4 圖 26：以 ParallelKittens 的細粒度 GEMM+通訊融合做 Llama-3.1-8B TP=8 的 down-projection，小 batch 下融合版延遲相近或更差，只有 BS=2048 才有幫助。
- 推論（非原文）：這一節是目前找到唯一直接在 decode 尺寸量到「GEMM 融合重疊無益」的資料，但硬體是 H200 且只測 ParallelKittens 一種融合。

## ParallelKittens（arXiv:2511.13940）

- 事實：ThunderKittens 擴充的 8 個多 GPU primitive；比較三種傳輸機制（copy engine、TMA、register 指令）與 inter-SM／intra-SM 排程（§1、§3.1）。
- 硬體：評估在 Hopper（H100）與 Blackwell（B200）；使用 TMA、register 層級 multimem（in-network reduction 只有 register 指令支援，§1）。A100 只在引言比較硬體規格時出現。
- GEMM+AllReduce：inter-SM 重疊搭配 in-network reduction 比 intra-SM 快 3.62x（§1，圖 5）；此優勢依賴 NVSwitch 加總。
- decode：未見。工作負載是 data／tensor／sequence／expert parallel 的算子層級。
- 原文稱 Triton Distributed、Flux、CUTLASS 的 intra-node all-gather GEMM 使用 copy engine，在較小矩陣上慢於非重疊基準（§1，圖 7）。

## mKernel（arXiv:2609.13585v1）

- 事實：persistent kernel 內把 SM 分成計算與通訊角色，並在執行期自適應調整分配；tile 粒度重疊 NVLink 與跨節點 RDMA（摘要、§1）。
- 硬體：2 個 16-GPU H200 叢集（IB 與 AWS EFA）；GEMM+AllReduce 用 NVSwitch reduction 加 multicast broadcast，傳輸用 TMA（§1 Table 1、§4 表）。無 A100。
- 結果：GEMM+AllReduce 最高 1.72x（vs cuBLAS+NCCL）（摘要）。全文搜尋 `batch size`、`decode` 零命中；未見 decode 尺寸。
- 附帶：§2.2 式 (1) 給出融合 kernel 時間近似 max(T_compute·S/(S−S_c), T_NVLink, T_network)+T_fill/drain+T_sync，可當成本模型素材（原文公式）。

## MegaOps（arXiv:2611.16248v1）— 最需注意

- 事實：各算子保持獨立 kernel、放在不同 CUDA stream，改以「資料 tile 上的 semaphore」同步，生產者寫完該 tile 即發訊號，消費者等訊號後才讀（§1、圖 1）。與 CuSync、FlashOverlap 的差別：同步在資料 tile 上而非生產者 CTA（§1）。訊號是獨立 semaphore，不是嵌在資料內。
- 硬體：單卡 H100／A100／L40；多卡 4×A100（NVLink P2P 全連接，單向 100 GB/s）與 8×H100（NVLS，450 GB/s）；CUDA 13.1、PyTorch 2.11.0（§5.1）。通訊 kernel 為自行實作，「依賴 peer memory 存取或 multicast memory」（附錄 B）。
- decode：多卡 TP 時 decode 用 AllReduce 方案（§5.1，原文「AR is used for decode, which has a smaller batch」）；tile 同步涵蓋 MLP 的 gate/up、silu、attention 輸出，使消費者可在部分產出時開始（附錄 C.1）。
- 結果：8×H100 主文數字為整體對最佳基準 decode 平均 1.09x（多卡）（§1）；4×A100 長上下文 decode 對 vLLM 平均 1.15x（1.10–1.20x）（附錄 C.5，圖 13）。Llama-3.1-70B 在 4×A100 BS>2 即 OOM（圖 13 註）。
- 附註（原文，附錄 C 圖 18 說明）：vLLM 在 BS ≤ 8 時把 AllReduce 與後續 RMSNorm 融合。
- 限制：離線吞吐（prefill+decode 批次），不是單 token 延遲；未讀「無重疊」消融在 A100 多卡上的拆解，故 1.15x 中屬於 AR 重疊的部分未知。未見 AR 與 RMSNorm 融合 kernel 內以資料內旗標取代 barrier 的描述。

## TileLink（arXiv:2503.20313v3）與 Triton-distributed（arXiv:2504.19442v3）

- 事實：以 tile 為中心的 primitive 描述通訊與計算的重疊並編譯成融合 kernel；後端轉成 NVSHMEM/ROCSHMEM（TileLink §1、Triton-distributed §1、圖 2）。Triton-distributed 的 primitive 清單含 `signal_wait_until`、`putmem_signal`、`multimem_ld_reduce`、`multimem_st`、`ld_acquire`（表 1）。
- 硬體：TileLink 評估 8×H800（單機）與 2×8 H800（§1）；Triton-distributed 文中 GPU 為 H800（§4.1、§4.5）。兩篇全文搜尋 `A100` 僅命中 TileLink 相關工作一句描述 FLUX 在 A100/H800 上實作。依賴 NVSHMEM（需 NVLink/IB 對稱記憶體）。
- 範圍：AG+GEMM、GEMM+RS、MoE；TileLink 以 PyTorch 為基準端到端平均 1.32x（8 個模型）。兩篇搜尋 `decod` 零命中。無 GEMM+AllReduce 的 decode 評估。

## FlashOverlap（arXiv:2504.19519v2；refs.bib 已有 `hong2025efficient`）

- 事實：GEMM kernel 在完成一個 wave 或 tile 後發訊號，觸發 NCCL 對該部分的通訊（signaling-based）；配合通訊前後的重排確保位址連續（摘要、§1）。不改 GEMM 運算邏輯，不必自寫通訊。
- 硬體：A800（SXM，NVLink）與 RTX 4090（PCIe）（§2.2 圖 4、§16.1）。依賴 NCCL 與 CUTLASS 模板；未用 TMA／multimem。A800 為 A100 同代（SM80）。
- 尺寸：運算元評估每卡 M×N = 64–256 ×1024²、K = 2–8 ×1024（附錄表 3，A800 AllReduce），遠大於 decode 的 M 小於 64 列；推論案例含 LLM serving 與文生影片，GEMM+AR 佔端到端 31.6%–42.2%（§2.3.1，A800 剖析）。
- 結果：運算元層級最高 1.65x（摘要）。全文搜尋 `decode` 零命中。
- 後續工作（MegaOps §1，原文）稱 FlashOverlap 只支援一個 matmul 接一個集合通訊。

## Entwine（arXiv:2609.11562v1；refs.bib 已有 `ma2026entwine`）

- 事實：GEMM–ReduceScatter 的 tile 計算順序交錯，tile 級通訊，共用 SM 池並以通訊預算平衡（摘要、§1）。
- 硬體：A800-SXM4-80GB 單節點 NVLink，2／4／8 卡；原型為 CUTLASS GEMM 加 CUDA reduction kernel，目標 SM80，在 CUDA IPC 對稱堆積內放 partial output 與發布旗標（§4.1、§5.1）。A100 同代；不用 TMA／multimem。
- 結果：相對 cuBLAS+NCCL geomean 1.232x（最大 1.433x），勝其他重疊基準 3.1–9.8%（摘要）。工作負載為 Llama 3 70B 與 3.1 405B 的 MLP 輸出寬度（§5.1）；全文搜尋 `decode` 零命中。
- 限制：只做 ReduceScatter，不做 AllReduce＋norm；尺寸為訓練／prefill 級（MN 範圍 6x，具體值未取）。

## NanoFlow（arXiv:2408.12757v2；refs.bib 已有 `zhu2024nanoflow`）

- 事實：把批次切成 nano-batch，各 nano-operation 在 GPU 資源的一部分上並行，使計算、記憶體、網路型算子同時進行（摘要、§1）。
- 硬體：8×A100 DGX 節點，LLaMA-2-70B 為主（§1）。
- 結果：吞吐平均 1.91x 優於 vLLM、DeepSpeed-FastGen、TensorRT-LLM；與最佳基準 TensorRT-LLM 在低請求率延遲相近（§1）。
- 限制：作者論點是服務整體在 compute-bound 下才成立（§1）；評估指標為吞吐，不是小批次單 token 延遲。SiFAR 認為其在低批次無效（SiFAR §2.5，非 NanoFlow 自述）。

## ISO（arXiv:2409.11155；refs.bib 已有 `xiao2024iso`）

- 事實（僅讀摘要）：序列內切分的重疊，針對 prefill；30b／70b 模型，4090 降 ~35%、A800 降 ~15% 時間（prefill 階段）。未讀內文，decode 與機制細節未查證。

## Domino（arXiv:2409.15241）

- 事實（僅讀摘要）：訓練，單批次切成獨立片段做 pipeline，DGX-H100 上比 Megatron-LM 最高 1.3x。與推論 decode 無關。

## T3（arXiv:2401.16677）

- 事實（僅讀摘要）：硬體軟體協同設計：在硬體加入 track & trigger 機制與計算增強記憶體，使生產者算子與後續通訊透明融合；子層加速 geomean 30%（最大 47%），模型為 T-NLG、PALM、MT-NLG。依賴新增硬體（非現有 A100 功能）。未讀內文；評估環境（模擬或實機）未查證。

## Comet（arXiv:2502.19811）

- 事實（僅讀摘要與搜尋片段）：MoE 層的細粒度計算通訊重疊，被 mKernel 引為 tile 級融合（§2.2，二手）。專對 MoE，非 TP AllReduce。內文未讀，硬體與數字未查證。

## PRESERVE（arXiv:2501.08192）

- 事實（二手，SiFAR §9）：推論時在 AllReduce 期間把權重自 HBM 預取到 L2，使記憶體存取與通訊重疊；SiFAR 指出其評估環境已用 Megakernel 預取到 shared memory，且 MoE 因專家選擇依賴 AllReduce 輸出而無法預取。PRESERVE 原文未讀。

## 查不到或未查證

- Centauri、Lancet：arXiv 兩次搜尋未命中，未查證；PyTorch Async TP：非論文，僅見二手引用。
- Shift Parallelism（2509.16495）、SwiftSpec（2506.11309）、Event Tensor（2604.13327）：搜尋出現但與本題關聯未核對，未納入。
