# S09 方向 B 文獻：數值一致的融合核心與推論確定性

使用者 2026-12-01 要求（D059）。對應報告 R09，筆記 `lit/notes/dirB_exact_fusion.md`。

## 目標

判斷「融合 all-reduce＋residual＋RMSNorm，且與原版分開執行逐位元相同」是否已被既有工作做到或主張，以及推論系統對數值一致性的既有要求與做法。

## 要回答的問題

1. TensorRT-LLM、FlashInfer、LMDeploy、SGLang、vLLM 的 AR＋norm 融合，是否改變加總順序或平方和歸約順序？文件或原始碼是否宣稱與非融合路徑數值相同？（讀原始碼，附行號與 commit）
2. LLM 推論非確定性的既有研究：batch invariance、批次組成造成的輸出差異、確定性 all-reduce／可重現浮點加總。vLLM 的 `VLLM_BATCH_INVARIANT` 做了什麼、代價多少？
3. 有沒有工作量測「保持逐位元一致」的效能代價？
4. 本研究 M25 v3 的作法（還原原版平方和、CUB reduce、≥256 KiB 的循環加總順序，見 `docs/reports/R05_M25_vllm_decode.md`）在上述文獻中是否已有對應。

## 種子（需查證）

vLLM batch invariance 相關 PR 與文件；Thinking Machines「Defeating Nondeterminism in LLM Inference」（非 arXiv，僅記為灰色文獻並附網址）；可重現浮點加總（ReproBLAS 一類）；TRT-LLM／FlashInfer allreduce fusion 原始碼。

## 共同規則（三份文獻規格相同）

- 只用 CPU 與公開文獻；不跑任何 GPU 工作，不改 `results/`、`exp/`、決策與狀態文件。
- 搜尋與引用只用 arXiv MCP（`mcp__arxiv__*`）或 DOI 匯出的 BibTeX（W3）；不憑記憶寫書目。下方「種子」只是搜尋起點，未查到原文者標「未查證」，不得當事實。新增書目附加到 `lit/refs.bib`（只新增）。
- 記錄每次搜尋的字串、日期、結果數；每個論點附 arXiv 編號或 DOI 加章節／頁碼／圖表位置，或原始碼網址與行號。原文直接支持的事實與推論分開標示。
- 讀 `docs/method_design.md` 與 `docs/convergence_plan_20261201.md` 了解本研究原型與本方向假說；不讀 `~/TP_opt`、`~/tp_opt`、`~/flux`（CLAUDE.md 規則 1）。
- 只陳述事實與缺口，不判定方向存廢、不推薦結論（D049）。
- 產出：`lit/notes/<筆記>.md`（每篇相關工作 5–15 行事實筆記）與 `docs/reports/<報告>.md`（≤ 80 行），報告必含「涵蓋表」：工作 × {硬體與連線、訓練／prefill／decode、A100 可否使用及依據、與本方向重疊的機制、仍留下的缺口、原文位置}，以及「最接近的三篇」與「查不到或無法存取的缺口」。
- 停下回報：原文無法取得、範圍明顯大於 20 篇、或發現與本研究原型幾乎相同的工作（立即在報告最前面標出）。
