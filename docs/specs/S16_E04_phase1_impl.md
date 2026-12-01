# S16 E04 第 1 階段：BI 原版基準與批次不變融合版的實作

使用者 2026-12-01 核准（D071）。實驗卡 `exp/E04_B_batch_invariant/README.md`（含第 0 階段後補登的對齊目標與判準，不得修改）。第 0 階段事實見 `docs/reports/R15_E04_phase0.md`。報告 `docs/reports/R16_E04_phase1.md`（≤ 60 行）。程式放 `exp/E04_B_batch_invariant/`，以 `exp/M25_vllm_decode/` 的 build／kernel／harness 為基礎，不修改 M25 已用於正式結果的檔案（複製後再改）。

## 要做的

1. **BI 原版基準**：讓 vLLM 0.33.0 的自訂 all-reduce 使用上游 6b013f57 的絕對 rank 順序（只改 `ptrs[i]` 那一行的語意）。優先用不重建整個 vLLM 的方式（例如以獨立擴充提供修正後的 custom AR op 並在 BI 模式下替換），記錄方法與雜湊。
2. **批次不變融合版**：依實驗卡「對齊目標」實作（絕對 rank 順序 fp32 累加 → fp16 → 加 residual → BI RMSNorm 的逐元素跨步累加與 `cub::BlockReduce<float,1024>`）。保留 pull reduce-scatter、LL128 epoch push、D058 的讀取輪數政策只在不影響數值時沿用（若與對齊衝突，以數值對齊為先並在報告說明）。
3. **去除輸入複製**：比照 vLLM 圖模式登記 GEMM 輸出位址（或讓輸出直接位於對稱記憶體），使圖重播時不再執行 `self.x[:t].copy_(partial)`；eager 模式可保留複製。
4. **正確性單元測試**（`test_bitwise.py`）：G1 的三項檢查，H 5120／8192 × T 1–64，FP16，八卡。這是開發測試，不是正式量測；只報通過與否與首個不一致位置。

## 規則

- GPU 目前可能被 M27 第 2 部分占用。任何 GPU 使用前確認 `nvidia-smi` 無其他 compute 程序（R13）；有就先做 CPU 部分，等待，不搶用。
- 不跑效能量測（第 2 階段另行核准）。不改 `results/` 既有資料。不 commit。CLAUDE.md 規則 2、3、4、8 與 research_rules 第八節。
- 停下回報：無法在不重建 vLLM 的情況下替換 custom AR；數值對齊需要改動模型其他 kernel；或單元測試出現無法解釋的不一致。
