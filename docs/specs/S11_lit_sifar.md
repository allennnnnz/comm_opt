# S11 精讀 SiFAR，與本研究原型逐項比對

依使用者 2026-12-01 的文獻精讀要求（D059、D060）。對應筆記 `lit/notes/sifar_2607_08973.md`，報告 `docs/reports/R11_lit_sifar.md`（≤ 60 行）。S10 發現 SiFAR（arXiv:2607.08973）針對 decode all-reduce 的同步開銷，與本研究主方法高度相關，但 S10 只當作方向 C 的反向證據。

## 要回答的問題（每項附章節、圖表或式子位置）

1. 硬體、TP、payload 範圍、模型、對照組、端到端設定。
2. one-shot：如何拿掉 bottom barrier（雙份緩衝、與模型執行共同設計），對重用安全的論證。
3. two-shot：原文對「bottom barrier 無法避免」的確切敘述與理由；redundant pull 是否必須依賴 in-switch reduction（multimem／NVLS）；沒有 in-switch reduction 時原文怎麼處理或是否討論。
4. speculative reduction：如何在 top barrier 前送資料、如何驗證、失敗重試的成本（§8 圖 25 附近）。
5. 是否融合 residual／RMSNorm；資料單位與就緒訊號格式；FP16／BF16。
6. 與本原型（`docs/method_design.md`：保留 start barrier、pull reduce-scatter、就地 RMSNorm、LL128 帶 epoch push all-gather、無 mid barrier）逐項對照表：相同、不同、原文未涉及。

## 規則

沿用 `docs/specs/S08_lit_A_cost_model.md` 的「共同規則」。只陳述事實，不判定新意。
