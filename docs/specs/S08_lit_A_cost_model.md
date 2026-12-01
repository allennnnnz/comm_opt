# S08 方向 A 文獻：集合通訊效能模型與做法選擇

使用者 2026-12-01 要求（D059）。對應報告 R08，筆記 `lit/notes/dirA_cost_model.md`。

## 目標

判斷「在沒有交換器加總（multimem／NVLS）的 NVSwitch GPU 上，依 hidden 寬度與 decode token 數預測 AR＋RMSNorm 最佳做法（讀取輪數、push／pull、寄送順序、one-shot／two-shot 切換）」是否已有文獻涵蓋。

## 要回答的問題

1. 既有的集合通訊效能模型（alpha-beta、LogP／LogGP 類、NCCL 內部成本模型與 tuner、演算法合成工具）如何預測小訊息延遲？是否建模同步次數、block／thread 對資料單位的對齊、多卡同時寫同一目的地的競爭？
2. 有沒有針對 LLM 推論 decode 尺寸（約 10 KB–2 MB）的 all-reduce 做法選擇規則？誰用什麼參數、在哪些硬體驗證、預測準確度如何報告？
3. 有沒有對「融合通訊＋正規化」核心建效能模型或自動選版本的工作？
4. 這些模型在 A100（NVLink3、NVSwitch、無 multimem）上的適用性與已知誤差。

## 種子（需查證）

Demystifying NCCL（arXiv:2507.04786）、PICO（arXiv:2508.16809）、NCCL tuner plugin、TACCL、TE-CCL、MSCCL／MSCCLang、Blink、GC3；vLLM／SGLang 自訂 all-reduce 的大小切換規則（讀原始碼）。

## 共同規則（三份文獻規格相同）

- 只用 CPU 與公開文獻；不跑任何 GPU 工作，不改 `results/`、`exp/`、決策與狀態文件。
- 搜尋與引用只用 arXiv MCP（`mcp__arxiv__*`）或 DOI 匯出的 BibTeX（W3）；不憑記憶寫書目。下方「種子」只是搜尋起點，未查到原文者標「未查證」，不得當事實。新增書目附加到 `lit/refs.bib`（只新增）。
- 記錄每次搜尋的字串、日期、結果數；每個論點附 arXiv 編號或 DOI 加章節／頁碼／圖表位置，或原始碼網址與行號。原文直接支持的事實與推論分開標示。
- 讀 `docs/method_design.md` 與 `docs/convergence_plan_20261201.md` 了解本研究原型與本方向假說；不讀 `~/TP_opt`、`~/tp_opt`、`~/flux`（CLAUDE.md 規則 1）。
- 只陳述事實與缺口，不判定方向存廢、不推薦結論（D049）。
- 產出：`lit/notes/<筆記>.md`（每篇相關工作 5–15 行事實筆記）與 `docs/reports/<報告>.md`（≤ 80 行），報告必含「涵蓋表」：工作 × {硬體與連線、訓練／prefill／decode、A100 可否使用及依據、與本方向重疊的機制、仍留下的缺口、原文位置}，以及「最接近的三篇」與「查不到或無法存取的缺口」。
- 停下回報：原文無法取得、範圍明顯大於 20 篇、或發現與本研究原型幾乎相同的工作（立即在報告最前面標出）。
