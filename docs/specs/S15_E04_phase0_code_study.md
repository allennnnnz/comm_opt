# S15 E04 第 0 階段：vLLM 批次不變模式的 AR 與 RMSNorm 路徑（讀程式）

待使用者核准（D067 之後）。實驗卡 `exp/E04_B_batch_invariant/README.md`。報告 `docs/reports/R15_E04_phase0.md`（≤ 60 行）。只讀程式，不用 GPU，不改任何程式。

## 以本機 `.venv-vllm` 中安裝的 vLLM 0.33.0 原始碼為準（與 M25 相同）；另對照 GitHub vllm@6b013f57，版本差異要標出。

1. `VLLM_BATCH_INVARIANT=1` 時：自訂 all-reduce 是否被使用、走哪個演算法（one-shot／two-shot）、每個元素的跨 rank 加總順序是否與總資料量或批次大小無關（引 `custom_all_reduce.py` 與 `csrc/custom_all_reduce.cuh` 行號）；NCCL fallback 條件。
2. 此模式下 RMSNorm（含 residual 版）用哪個 kernel、平方和的歸約順序與 block 大小是否與批次大小無關（引行號）。
3. 此模式下被關閉或改變的其他融合與 kernel（只列與 AR、norm、residual 相關者）。
4. 對照 M25 v3 一致版核心（`exp/M25_vllm_decode/build.py`、`commopt_m25/kernel.py` 與其 CUDA 原始碼）：逐項列出與批次不變路徑相同／不同之處，特別是 ≥256 KiB 的輪轉加總、CUB reduce 的 block 大小。
5. 只陳述事實與行號，不提出設計或判斷可行性。
