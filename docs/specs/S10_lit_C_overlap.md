# S10 方向 C 文獻：TP 推論的通訊與計算重疊

使用者 2026-12-01 要求（D059）。對應報告 R10，筆記 `lit/notes/dirC_overlap.md`。

## 目標

判斷「利用帶呼叫編號的資料，讓 AR＋norm 與相鄰 GEMM 或跨呼叫重疊，在 A100 生成階段取得更大端到端改善」是否已被涵蓋，並找出最接近的做法及其在 A100 與 decode 尺寸的限制。

## 要回答的問題

1. GEMM 與集合通訊融合或重疊的工作：各自依賴哪些硬體功能（TMA、multimem、cluster、PDL、NVSHMEM），是否支援 A100？針對訓練、prefill 還是 decode？decode 小批次的實測結果？
2. 以批次切分或 micro-batch 交替重疊通訊的推論系統：在 decode 的效益與限制。
3. 去掉 barrier 或以資料內旗標驅動下游計算的工作（含 flash-comm、Every µs Matters），是否已延伸到相鄰 GEMM。
4. 這些工作報告的 decode 端到端改善幅度與對照組。

## 種子（需查證）

FLUX（arXiv:2406.06858）、TokenWeave（arXiv:2505.11329，已有筆記 `lit/notes/tokenweave_2505_11329.md`）、flash-comm（arXiv:2611.06634，已有筆記）、NanoFlow、Domino、T3、Centauri、PyTorch Async TP、TileLink、Triton-distributed、FlashOverlap、ISO、Lancet、Comet、Every µs Matters。已有筆記的只補缺漏，不重讀。

## 共同規則（三份文獻規格相同）

- 只用 CPU 與公開文獻；不跑任何 GPU 工作，不改 `results/`、`exp/`、決策與狀態文件。
- 搜尋與引用只用 arXiv MCP（`mcp__arxiv__*`）或 DOI 匯出的 BibTeX（W3）；不憑記憶寫書目。下方「種子」只是搜尋起點，未查到原文者標「未查證」，不得當事實。新增書目附加到 `lit/refs.bib`（只新增）。
- 記錄每次搜尋的字串、日期、結果數；每個論點附 arXiv 編號或 DOI 加章節／頁碼／圖表位置，或原始碼網址與行號。原文直接支持的事實與推論分開標示。
- 讀 `docs/method_design.md` 與 `docs/convergence_plan_20261201.md` 了解本研究原型與本方向假說；不讀 `~/TP_opt`、`~/tp_opt`、`~/flux`（CLAUDE.md 規則 1）。
- 只陳述事實與缺口，不判定方向存廢、不推薦結論（D049）。
- 產出：`lit/notes/<筆記>.md`（每篇相關工作 5–15 行事實筆記）與 `docs/reports/<報告>.md`（≤ 80 行），報告必含「涵蓋表」：工作 × {硬體與連線、訓練／prefill／decode、A100 可否使用及依據、與本方向重疊的機制、仍留下的缺口、原文位置}，以及「最接近的三篇」與「查不到或無法存取的缺口」。
- 停下回報：原文無法取得、範圍明顯大於 20 篇、或發現與本研究原型幾乎相同的工作（立即在報告最前面標出）。
