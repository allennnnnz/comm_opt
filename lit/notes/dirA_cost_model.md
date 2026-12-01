# 方向 A 文獻筆記：集合通訊效能模型與做法選擇（S08）

2026-12-01，Sonnet 小助手整理。只陳述事實；「原文」＝我讀到的段落；「推論」＝我的推論，另行標示。不判定方向存廢（D049）。

## 搜尋紀錄（arXiv MCP `search_papers`，2026-12-01）

| # | 搜尋字串 | 結果數（顯示／總數） |
|---|---|---|
| 1 | TACCL guiding collective algorithm synthesis using communication sketches | 3／1.78M，命中 2111.04867 |
| 2 | TE-CCL collective communication schedules time-expanded network | 3／560K，**未命中 TE-CCL**（出現 ForestColl 2402.06787） |
| 2b | "TE-CCL" collective communication | 3／253K，未命中 |
| 3 | GC3 MSCCLang domain-specific language collective algorithms GPUs | 3／645K，命中 GC3 2201.11840（MSCCLang 未單獨命中） |
| 4 | Blink fast and generic collectives for distributed ML | 3／1.39M，命中 1910.04940 |
| 5 | all-reduce performance model small message latency GPU NVLink LLM inference（2022 起） | 8／812K |
| 6 | "one-shot" "two-shot" all-reduce decode tensor parallel kernel | 8／262K，全為無關結果 |
| 7 | NCCL performance model alpha-beta LL LL128 Simple protocol prediction accuracy | 8／284K，命中 NCCL-BOT 2611.11303 |
| 8 | collective communication algorithm selection autotuning machine learning NCCL tuner | 8／650K |
| 9 | LogGP model GPU-GPU communication NVLink NVSwitch latency model | 8／886K，無 LogGP 類 GPU 論文 |
| 10 | performance model fused all-reduce RMSNorm kernel tensor parallel inference | 8／693K，命中 mKernel 2609.13585 |
| 11 | LLM inference simulator predicts latency tensor parallel all-reduce profiled communication model Vidur | 6／716K |
| 12 | analytical latency model GPU all-reduce intra-node NVSwitch number of synchronizations cache line write contention | 8／21K，全為無關結果 |
| 13 | NCCL tuning model latency prediction error intra-node all-reduce LLM decode … | 8／118K |

另：讀 GitHub 原始碼（見下）。`search_paper_text` 對已下載論文回 0 筆，改用 `read_paper_section`。TE-CCL、MSCCLang、Hockney／LogP／LogGP 原論文未在 arXiv MCP 找到，標「未查證」，未寫入 refs.bib。

---

## 1. flash-comm（arXiv:2611.06634v1，已在 refs.bib：wang2026flashcomm）

- 硬體：單機 NVLink／NVSwitch，H100、H200、B300（NVLink 4／5），2／4／8 GPU；對照 SGLang custom AR v2；188 個訊息大小（§5.4 表 6）。
- 原文（§3.2 式 (1)）：`T_p(S;N,H) = a_p(N,H) + b_p(N,H)·S`；截距含「launch、readiness handling、protocol round trips」，斜率含每 byte 傳輸與記憶體成本；各平台離線校準 a、b。
- 原文（§3.2、§6.3）：解析式交叉點只用來「定位搜尋區間」，最後邊界放在相鄰的實測點；執行期是依「GPU 架構、群組大小、訊息大小」查表（constant-time lookup）。
- 原文（§5.4、§6.3）：H100／H200 上 multicast 約為 unicast 吞吐的 1/3，B300 上相近，所以同一邊界不能跨世代照搬；需各架構一張表。表 6 為相對 custom AR v2 的 median 降幅 4.2–28.8%。
- 選擇的選項：readiness 編碼（sentinel／sequence number）、one-hop／two-hop（分片）、launch shape（§3.2、§4.1）。
- 在我取得的 HTML 全文做文字搜尋：「norm／fused／accuracy」0 筆（`error`、`within` 各 5 筆，未逐一核對是否為預測誤差）。**我沒有找到「預測時間誤差」或「選對率」的報告**；推論：未報告，但未逐段確認。
- A100：§4.1、§6.1 限定 Hopper／Blackwell（見既有筆記 `lit/notes/flash_comm_2611_06634.md`）；原文 §6.3 說方法可跨世代、邊界需重新校準。
- 不涵蓋（原文未見）：RMSNorm 融合、hidden 寬度對齊、push／pull 順序、多卡同寫同一目的地。

## 2. SiFAR（arXiv:2607.08973v1，refs：taneja2026sifar）

- 硬體 8×H200，TP=2/4/8，payload 8–32 KB（§5 評估方法）；基線取「one-shot 與 two-shot 中較佳者」（§5），**無預測模型，是實測取最佳**。
- 原文（§3.2＝大綱 5.2）：以 vLLM 的 one-shot／two-shot 有無 barrier 對照，同步占 one-shot 延遲 32–50%、two-shot 49–62%（8–32 KB）；TP=4、8 KB：4.66 µs（有 barrier）對 2.33 µs；two-shot TP=8、8 KB：總 5.11 µs 其中 barrier 3.15 µs。
- 機制：雙緩衝去掉下方 barrier、交換器內歸約（需 NVLS）、推測式歸約（§5.3–5.5）。
- A100：交換器內歸約不可用（原文機制，推論：A100 無 multimem）；雙緩衝與推測式歸約未見硬體限定，但原文只在 H200 驗證。
- 範圍：batch size 1，Megakernel 框架（§5）；§4.5 明說 microbatching／GEMM 融合重疊在小 batch 無效。

## 3. Every Microsecond Matters（arXiv:2607.16100v1，refs：shen2026every）

- 硬體 GB200 NVL72，2–64 GPU，10 次平均（§14.1＝大綱 VII-A）。
- 原文（§13＝大綱 VI）：延遲下界 `L_SoL = 2·L_L2_RTT + L_remote_store`，GB200 量得 0.306 µs 與 0.792 µs，SoL 1.404 µs；只考慮單一 128 B cache line；對 N 個 peer 同時送出時延遲與 N 無關（假設各 peer 的 store 同時發出、貢獻同時到達）。
- 原文（§14.3 Obs. 1–3）：LLBuffer one-shot 在 2 GPU 離 SoL 約 7%；LL 與 sentinel 同步有交叉點（LL 在極小訊息略佳，訊息與 rank 變大時 sentinel 較佳）；兩個 LL128 atomic 與 two-shot 的相對優劣隨 GPU 數變化；LLBuffer kernel「不能完全取代」NCCL two-shot（polling 成本隨 GPU 數與大小增加）。
- 是「下界公式」不是選擇規則；§14.3 的選擇以經驗觀察陳述，沒有可預測的閾值公式（我只讀 §4.1、§13、§14.1、§14.3）。
- 同論文也說：小訊息延遲主要由同步次數（通訊階段數）決定（§4.1＝大綱 III-A）。
- A100：無；全文實驗為 GB200。

## 4. MSCCL++（arXiv:2504.09014v4，refs：hwang2025msccl）

- 硬體 A100、H100、MI300x（§1）；單機 A100 屬於其測試範圍。
- 原文（§6）：1PA（one-phase all-pairs）「適合同步成本比重複歸約與流量更重要的小訊息」，2PA 為雙階段；2PA 可用「rotating buffers 減少同步」與「單一 thread group 同時讀多個 GPU」。
- 原文（§7.1）：「We did not do sophisticated autotuning beyond picking the best configuration for a given platform and input size ranges … by offline profiling」，TACCL、TE-CCL 的自動化列為未來工作。**選擇＝離線實測表，無模型。**
- 小訊息（≤1 MB）視為 decode 情境（§7.1）；vLLM 解碼比 NCCL 快 1.11×（§1）。
- 不涵蓋：norm 融合、預測。

## 5. NCCL-BOT（arXiv:2611.11303v1，新增 refs：shteingart2026ncclbot）

- 原文（摘要、§1）：NCCL 以解析式成本模型（AUTO）對每個 collective 選 algorithm-protocol 組；在 H100 forced-arm sweep 上「約 80% 的 context 選到實測最佳」（§3＝大綱 4，n=300），平均損失 5.04%、p99 75.4%；19/154 個 held-out context 損失 >10%，皆為「協定／演算法交叉點的位置與模型預測不同」。
- 原文（§3）：模型的「預測次佳／最佳比」m 可當信心訊號（m≥0.5 留 45.3% 的 context，錯誤率 3.7%）。
- 範圍：多節點（訓練 4–8 節點調整、16–32 節點評分）、H100／GB200；「小於 1 MiB 時 learner 輸給 stock」，「H100 上離線 cost model 在該區間是準的」。（單機 NVLink 內的 decode 尺寸不是其範圍；§1 邊界 (i)–(vii)。）
- 與本方向相關的事實：NCCL 的模型選擇誤差集中在「交叉點位置」；他們的修正是線上 bandit，不是改模型形式。

## 6. NCCL 原始碼：成本模型與 symmetric kernel 模型（公開 GitHub，master @ `351f33fd`，commit 日期 2026-11-24）

- `src/tuning/sym_model/lsa_base.cc`：對 symmetric AllReduce kernel（AGxLL、RSxLD_AGxST、RSxLDMC_AGxSTMC 等）算 `time = baseLat + softplus(busBytes/bw − 1)`；`bw = softMin(nBlocks·smBw·busMultiplier, peakBw, smBw)`。busBytes：LL 版 `nRanks·nBytes·9`（`LL_BusFactor = 9`，註解「2X the bytes, plus some processing, plus no unrolling」，第 19、32 行）；two-shot 版 `2·nBytes·(nRanks−1)/nRanks`（第 40 行）。
- 同檔第 86–88 行：`cudaArch < 1000`（含 A100 的 sm80）分支：`baseLat = LL ? 4.5 : 7.8 µs`；`smBw = AR ? 65 : 44 GB/s`；`peakBw = 320 GB/s`（multicast 版 480）。常數來源未註明（推論：實測校準，原始碼無出處）。
- `src/tuning/sym_model/lsa.cc`：枚舉 CTA 數，取「在最佳估計 1.025 倍內最少的 CTA 數」（第 90 行）；每多一個 CTA 加 2.5% 的選擇成本（第 19 行）。
- `src/tuning/sym_model/lsa_a2a.cc`：更細的模型（每 rank 延遲 `(nRanks−1)·rankLatencyUs`、每 CTA 頻寬、peak 頻寬），**只有 SM100／SM103／Rubin 的參數表**（第 70、180–182 行）；A100 不走這條路，走 lsa_base.cc。
- `docs/contrib/architecture/learning/en/topology-and-tuning.md` §8–9：傳統 collective 以 `ncclTopoTuneModel`（`src/tuning/tuning.cc`）為每個（collective、algorithm、protocol）建延遲與頻寬表；tuner plugin 可改 cost table。
- 未見：norm 融合、hidden 寬度對齊、多卡同寫競爭項；沒有已發表的預測誤差。
- 未驗證：A100 上 symmetric kernel 是否被實際選用（需要 symmetric memory 註冊與 NCCL 版本）；我沒有跑。

## 7. NCCL 協定與演算法分析：Demystifying NCCL（arXiv:2507.04786v3，refs：hu2025demystifying）

- 基於 NCCL 2.19.1（§1）。§8.4：NCCL 以「tuning model（拓撲、GPU 架構、訊息大小、預定義效能指標）」選演算法-協定，LL／LL128 用於小訊息、Simple 用於大訊息。
- §13.3：GH200 測試；單機 LL128 在各大小表現穩定，小訊息與 LL 相當、大訊息比 Simple 慢 5%；這是定性結論，未給預測公式。
- 本文為 ATLAHS 模擬器的基礎（摘要）；不是 decode 尺寸、不是 A100。

## 8. PICO（arXiv:2508.16809v2，refs：pasqualoni2025pico）— 只讀摘要

- 基準框架；在三台超算上顯示預設 collective 演算法最多比最佳選擇慢 5×；以 ATLAHS 重播 LLM 訓練 trace，訓練時間最多降 44%。非效能模型，非 decode、未確認 A100。

## 9. 演算法合成／DSL：TACCL、GC3、Blink、TE-CCL — 只讀摘要

- TACCL（2111.04867，新增 shah2021taccl）：以 communication sketch 引導合成器，在 DGX-2、NDv2 上比 NCCL 最多快 6.7×；對象為訓練（Transformer-XL、BERT）。
- GC3（2201.11840，新增 cowan2022gc3）：集合通訊 DSL＋編譯器，AllReduce 最多比手工快 1.9×。
- Blink（1910.04940，新增 wang2019blink）：spanning tree packing；資料平行訓練。
- TE-CCL：arXiv 搜尋未命中；僅由 NCCL-BOT §3（背景）與 MSCCL++ §7.1 提到（Liu et al. 2024），**原文未查證**。
- 這幾篇都是為「拓撲＋collective」合成排程；摘要中未見「小訊息 decode、同步次數、norm 融合」。未讀內文，是否建模同步次數／寫入競爭：**未查證**。

## 10. NVRAR／Singhania et al.（arXiv:2511.09557v4，refs：singhania2025understanding）— 只讀摘要

- 多節點、Slingshot／InfiniBand；NVRAR（NVSHMEM recursive doubling）在 128 KB–2 MB 比 NCCL 低 1.9–3.6× 延遲。多節點，非單機 A100，非效能模型。

## 11. mKernel（arXiv:2609.13585v1，refs：mao2026mkernel）— 只讀摘要

- 兩個 16-GPU H200 叢集；融合 GEMM+AllReduce 最多 1.72×；on-GPU controller「依 kernel 與輸入形狀在執行期調整 SM 分割」。是融合計算＋通訊，不含 RMSNorm；調參為執行期自適應，不是預測模型。

## 12. 自訂 all-reduce 的大小切換規則（原始碼，讀取日 2026-12-01）

**vLLM main @ `6b013f57`**（`csrc/custom_all_reduce.cuh`、`vllm/distributed/device_communicators/custom_all_reduce.py`）：
- one-shot／two-shot：world_size==2 一律 1stage；NVLink 全連接時 `(world_size ≤ 4 && bytes < 512 KiB) || (world_size ≤ 8 && bytes < 256 KiB)` 用 1stage，否則 2stage（`.cuh` 第 299–307 行）。環境變數 `VLLM_CUSTOM_ALLREDUCE_ALGO` 可強制（第 274–286 行）。`bytes` 為 packed 後位元組數（第 269 行）。
- 預設 `threads=512`、`blocks=min(block_limit,⌈size/threads⌉)`（第 240、270 行）；註解：36 個 block 在 A100、A10、A30、T4、V100 上最佳或接近最佳，「too many SMs will cause contention on NVLink bus」是作者推測（第 230–236 行）。
- `max_size` 預設 8192×1024（`.py` 第 141 行）；輸入需 16 B 對齊（第 518 行）。
- 切換點是固定常數，與 hidden 寬度、融合 norm 無關；`.cuh` 內未見 push／pull 或寄送順序參數。

**vLLM 融合 AR+RMSNorm（FlashInfer 路徑）**（`vllm/compilation/passes/fusion/allreduce_rms_fusion.py` 第 104–149 行）：以 `device_capability` × `world_size` 的查表決定 one-shot 上限：sm90：2/4/8 GPU＝32/2/0.5 MB；sm100：32/4/1 MB；sm103、107：32/4/2 MB。**表中沒有 sm80**；對沒有表項的組合，函式回傳 `use_oneshot = True`（`max_one_shot_size is None` 分支，第 149 行）。（推論：A100 在此路徑沒有校準過的邊界；此路徑在 A100 是否可用未查證。）

**SGLang main @ `259ec905`**（`python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh`）：同樣的固定閾值：`kAllReduceSmallThreshold = 512 KB`（≤4 GPU）、`kAllReduceLargeThreshold = 256 KB`（≤8 GPU）（第 35–36、746–747、762–763 行）；`kDefaultThreads = 1024`（第 27 行）。融合 AR+RMSNorm 走 FlashInfer（`srt/layers/flashinfer_comm_fusion.py`），其 README 說明 benchmark 腳本「用來調 ipc workspace size」。

（原始碼閾值取自 `curl` 後的檔案與行號，由我本人核對；`WebFetch` 的摘要僅作初步參考。）

## 13. 其他僅在搜尋結果出現、未精讀

- Vidur（2405.05465）：LLM 推論模擬器，搜尋摘要僅見其目標；**其 all-reduce 延遲如何建模未讀**。
- ForestColl（2402.06787）、ATLAHS：只在搜尋或引用中出現，未讀。
