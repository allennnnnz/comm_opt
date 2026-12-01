# Session 交接

更新於 2026-12-01。以目前工作區 `/home/rogerlee/comm_opt` 的 `main` 和本機八張 A100 為準。

## 使用者已核准

按 D058 的順序完成三步驗證，再由主對話整理 G2 定題。文獻閱讀完成，現正在跑 M24。M25 已有 CPU 準備，GPU 工作排在 M24 完成後。

版本政策是寬度 5120 用一輪。8192 的有效 decode token 恰為 64 用兩輪錯開，其他相容 decode 批次用一輪。63／64 要按有效 token 區分，CUDA Graph padding 另記。子代理做大量檢索與執行，主對話做規格、抽查、理解與決策。遵循 `docs/specs/S06_execution_handoff.md` 節省 token。

## M24 正式執行

- 原始目錄 `results/M24_tuned_a100_baselines/20261201_130710_276262/`。
- 已固定 30 個程序群組，校準三個種子共 90 次，之後凍結逐形狀勝者，以獨立 12 次種子重測。實驗卡 `exp/M24_tuned_a100_baselines/README.md`。
- 準備好的建置 `/tmp/m24-prepare-ao72hmb7`，啟動前由程式核對來源與編譯雜湊。
- 原正式指紋 `fe893747f7c88b3ff6fc9da5dd6dda15cf2829b281d30d7e2aba5732b0f31731`。原量測程式及配置快照在上述原始目錄的 `source/`。
- 2026-12-01 接續檢查時已有 25 次 calibration execution，退出碼皆為零。此數量是過去一次檢查的快照，後續須讀原始目錄驗證現況。
- 接續時發現原 runner 已不存在，GPU 空閒，`status.json` 尚未產生。已按原快照及排程恢復至 `results/M24_tuned_a100_baselines/20261201_130710_276262_recovery_01/`，25 份既有成功紀錄以連結重用，未完成的第 26 項在新目錄重跑。
- 背景 runner 的 PID 及 session ID 啟動時均為 `1357989`。身份與指令在恢復目錄的 `resume_process.json`，輸出在 `resume.runner.log`，各測項的來源在 `calibration/attempts.json`。程式入口 `exp/M24_tuned_a100_baselines/resume.py`。跨 session 以該 JSON 的命令和實際 PID 命令列核對，不依賴對話工具 session。
- 原始檔、已編譯核心、七份 library 的 SHA256、軟體版本和 90 項排程均在恢復前通過驗證。恢復目錄的 `status.json` 在 runner 結束後產生。成功後對恢復目錄執行 `exp/M24_tuned_a100_baselines/analyze.py`，原始中斷目錄不作完整資料集解讀。
- 原互動工具 session `99898` 僅為歷史索引。程序是否仍活著應以實際 PID、命令列和原始結果進度核對。

## M24 的覆蓋與限制

已通過功能試跑的候選包括 vLLM、PyTorch NCCL／對稱記憶體、系統 NCCL 2.32.6 一般和強制對稱核心、SGLang AR v2、MSCCL++、FlashInfer 可用形狀，以及低延遲 NCCL 兩個強制模式。外部候選的來源、建置及限制在 `exp/M24_tuned_a100_baselines/candidates.md`。

LMDeploy 自動與強制融合的 bridge 在八 rank 初始化後逾時，正式矩陣排除。低延遲 NCCL 自動模式功能試跑出現數值錯誤，校準逐形狀記錄錯誤，錯誤者不能進排名。`smoke_` 資料僅為功能檢查，不是正式速度證據。全矩陣的同機結果仍待產生。

## M25 接續位置

- **接續流程已在背景啟動**。supervisor 的啟動 PID／SID 為 `1388104`，指令 `.venv-vllm/bin/python -B exp/M25_vllm_decode/workflow.py --run`。實際命令與狀態在 `results/M25_vllm_decode/workflow_20261201_130710_276262_recovery_01/manifest.json`。最近核對狀態為 `waiting_m24`，M24 校準已完成 58／90。
- 執行順序固定為 M24 分析、32B 校驗、72B 校驗、32B 正式量測與分析、72B 正式量測與分析。正式驗證／量測依據凍結的程式及模型身分。失敗時狀態改為 `needs_repair`，保留該次結果與日誌。接手者先讀 manifest，修復後才對明確失敗的階段使用 `--run --retry <stage>`。一般查看只需執行 `workflow.py`，不帶旗標。
- 規格 `docs/specs/S05_M25_vllm_decode.md`、實驗卡 `exp/M25_vllm_decode/README.md`、接點說明 `OVERLAY.md`。
- 已下載 `/tmp/commopt-m25-models/Qwen2.5-32B-Instruct-AWQ` 和 `Qwen2.5-72B-Instruct-AWQ`，各自有完成與 checksum 紀錄。磁碟約餘 38 GiB，沿用現有權重。
- 三份 CUDA 核心已建置在 `/tmp/commopt-m25-build-20261201`，manifest 核對程式與 library 雜湊。模型與核心都不在 Git 中保存。
- Overlay 在 `exp/M25_vllm_decode/commopt_m25/`，11 項 CPU 測試通過。來源已存為本機 commit `69e69ad`。模型殘差路徑與 63／64 分派尚待實際八卡驗證。
- `workload.py`、`run.py`、`analyze.py` 已由子代理產生，需讀 S05 和 CPU 測試交付驗收後再執行。M25 尚無正式 GPU 或端到端結果。
- 準備入口為 `.venv-vllm/bin/python -B exp/M25_vllm_decode/run.py --phase validation --model 32B --build-dir /tmp/commopt-m25-build-20261201`，72B 依序。正式計時需把成功的 validation 目錄傳入 `--validated`。
- GPU 一次交給一個執行者，啟動前查核全機空閒。執行身份和長程序採可恢復的背景程序，將 PID、命令、日誌及結果路徑存檔。

## 文獻與決策

`lit/notes/a100_novelty_20261130.md` 整理主對話的逐項比較。TokenWeave 已有分列融合與生成小批結果，flash-comm 已有按塊就緒同步。系統貢獻須由 A100 最強對照與真實推論支持。兩項尚未完成，G2 保持待定。

本機提交可由 `git log` 查詢。`main` 領先遠端，需如實區分本機保存與遠端同步。工作樹的 `.visualizations/`、M20 的 `__pycache__` 是既有檔案。不要混入研究提交。
