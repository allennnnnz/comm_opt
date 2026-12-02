# S14 M27 執行（空檔來源 → 互相拖慢 → 讀入／混合／72B）

使用者已核准第 1、2 部分（D068b）；第 3 部分未核准。實驗卡 `exp/M27_interference_gaps/README.md`（預期已固定，不得修改）。報告 `docs/reports/R14_M27_interference_gaps.md`（≤ 80 行）。本機 8× A100，不經 Slurm。

- 依卡片三部分順序執行；第 1 部分純 CPU，可在 GPU 被占用時先做。
- 第 2 部分：寫 `exp/M27_interference_gaps/bench_overlap.py`。GEMM 使用 E03 trace 中 vLLM 實際的 AWQ GEMM kernel 與形狀（先從 trace 確認 kernel 名稱與參數，記在報告）；AR＋norm 使用 M25 v3 已編譯核心（E02 已示範如何單獨呼叫）。同時啟動以兩個 stream＋事件計時，量 makespan；另以 nsys 抽一次確認真的重疊。
- 第 3 部分：沿用 `exp/E03_C_overlap_bound/` harness，新增讀入與混合到達序列，72B 使用 M25 已凍結的 72B 設定。
- 共同規則同 S13（R13 檢查、試跑、results／figures 位置、原始資料不改、失敗停下回報、不 commit、不判定）。
- 停下回報：第 1 部分完成後先回報一次（≤ 15 行），再進行 GPU 部分；GEMM kernel 無法單獨呼叫、或兩 stream 無法真的重疊時停下。
