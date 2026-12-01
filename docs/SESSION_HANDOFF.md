# Session 交接

更新於 2026-12-01。以目前工作區 `/home/rogerlee/comm_opt` 的 `main` 和本機八張 A100 為準。

## 每階段交接要求

使用者要求每個階段完成後先寫交接，再開始下一階段。每筆保留完成成果、證據與重算路徑、未解問題、接下來的工作及程序／續跑位置。總索引在本檔，詳細結果在對應 R 報告，實際程序狀態以原始目錄 manifest 為準。

## 使用者已核准

按 D058 的順序完成三步驗證，再由主對話整理 G2 定題。文獻閱讀、M24 正式比較、M25 八卡校驗與兩模型正式配對量測均已執行完畢。M25 在正式原生排程下有逐 token 失配，系統論文門檻未成立。

版本政策是寬度 5120 用一輪。8192 的有效 decode token 恰為 64 用兩輪錯開，其他相容 decode 批次用一輪。63／64 要按有效 token 區分，CUDA Graph padding 另記。子代理做大量檢索與執行，主對話做規格、抽查、理解與決策。遵循 `docs/specs/S06_execution_handoff.md` 節省 token。

## M24 正式執行

- 原始目錄 `results/M24_tuned_a100_baselines/20261201_130710_276262/`。
- 已固定 30 個程序群組，校準三個種子共 90 次，之後凍結逐形狀勝者，以獨立 12 次種子重測。實驗卡 `exp/M24_tuned_a100_baselines/README.md`。
- 準備好的建置 `/tmp/m24-prepare-ao72hmb7`，啟動前由程式核對來源與編譯雜湊。
- 原正式指紋 `fe893747f7c88b3ff6fc9da5dd6dda15cf2829b281d30d7e2aba5732b0f31731`。原量測程式及配置快照在上述原始目錄的 `source/`。
- 2026-12-01 接續檢查時已有 25 次 calibration execution，退出碼皆為零。此數量是過去一次檢查的快照，後續須讀原始目錄驗證現況。
- 接續時發現原 runner 已不存在，GPU 空閒，`status.json` 尚未產生。已按原快照及排程恢復至 `results/M24_tuned_a100_baselines/20261201_130710_276262_recovery_01/`，25 份既有成功紀錄以連結重用，未完成的第 26 項在新目錄重跑。
- 背景 runner 的 PID 及 session ID 啟動時均為 `1357989`。身份與指令在恢復目錄的 `resume_process.json`，輸出在 `resume.runner.log`，各測項的來源在 `calibration/attempts.json`。程式入口 `exp/M24_tuned_a100_baselines/resume.py`。跨 session 以該 JSON 的命令和實際 PID 命令列核對，不依賴對話工具 session。
- 原始檔、已編譯核心、七份 library 的 SHA256、軟體版本和 90 項排程均在恢復前通過驗證。恢復已完成並以 `exp/M24_tuned_a100_baselines/analyze.py` 重算，結果在 `figures/M24_tuned_a100_baselines/20261201_130710_276262_recovery_01/summary.json`。
- 原互動工具 session `99898` 僅為歷史索引。程序是否仍活著應以實際 PID、命令列和原始結果進度核對。

## M24 的覆蓋與限制

已通過功能試跑的候選包括 vLLM、PyTorch NCCL／對稱記憶體、系統 NCCL 2.32.6 一般和強制對稱核心、SGLang AR v2、MSCCL++、FlashInfer 可用形狀，以及低延遲 NCCL 兩個強制模式。外部候選的來源、建置及限制在 `exp/M24_tuned_a100_baselines/candidates.md`。

LMDeploy 自動與強制融合的 bridge 在八 rank 初始化後逾時，正式矩陣排除。低延遲 NCCL 自動模式功能試跑出現數值錯誤，校準逐形狀記錄錯誤，錯誤者不能進排名。正式結果顯示兩個寬度在 16／32／64 tokens 都快於各形狀校準選出的對照。

## M25 接續位置

- **v4 的 32B 與 72B Eager／Graph 校驗均通過，兩模型各完成正式八組配對**。流程目錄 `results/M25_vllm_decode/workflow_20261201_130710_276262_recovery_01_v4/` 保存 `manifest.json`、`supervisor.launch.json`、`supervisor.log` 和各階段日誌。執行 `.venv-vllm/bin/python -B exp/M25_vllm_decode/workflow.py --version 4` 可查最終 `output_mismatch`。
- 原 supervisor PID／SID `1492664` 完成兩模型校驗與 32B 正式取得，接手 PID／SID `1529591` 完成 72B 和描述性審計。命令與日誌見 `supervisor.launch.json` 和 `supervisor.continuation.json`。兩模型正式嚴格分析因 token 失配而拒絕，R05 保存完整描述性結果及原始證據。審計雜湊已核對，R13 八卡空閒。
- v1 在 32B eager stock 初始化時，FlashInfer `sampling.so` 需要 Conda C++ runtime 缺少的 `GLIBCXX_3.4.32`。失敗原始資料 `results/M25_vllm_decode/20261201_140950_674610_validation_32B/` 保留。v2 兩臂預載相同系統 C++ 程式庫，CPU 已驗證該符號並凍結實際檔案雜湊。v2 核對並沿用已完成的 M24 分析。
- v2 四臂完成且分派／圖路徑皆通過，eager 與 graph 的逐 token 輸出均有失配。v3 重建 M25 CUDA 核心，匹配原生 vLLM 的向量平方和、CUB reduction 和分塊循環加總順序。詳見 `docs/reports/R05_M25_vllm_decode.md`。v2 的原始校驗保存在 `results/M25_vllm_decode/20261201_173320_874057_validation_32B/`。
- v3 的 32B eager 八卡 388,096 次算子比較逐位一致，graph 兩臂逐 token 一致。Eager 剩餘失配出在原生 prefill 的首 token，stock 重跑亦可失配。v4 僅在正確性驗證對齊同波抵達與混合分批，正式效能沿用原先到達序列和原生 async scheduler。v3 原始校驗保存在 `results/M25_vllm_decode/20261201_175038_312184_validation_32B/`。
- 依序通過 32B、72B 校驗後才進 32B、72B 正式量測與分析。失敗為 `needs_repair`，保留原始結果及日誌。同身分的失敗依診斷可加 `--retry <stage>`，更動身分時以新 `--version` 預檢並建立新 manifest。
- 規格 `docs/specs/S05_M25_vllm_decode.md`、實驗卡 `exp/M25_vllm_decode/README.md`、接點說明 `OVERLAY.md`。
- 已下載 `/tmp/commopt-m25-models/Qwen2.5-32B-Instruct-AWQ` 和 `Qwen2.5-72B-Instruct-AWQ`，各自有完成與 checksum 紀錄。磁碟約餘 38 GiB，沿用現有權重。
- v3 的三份 CUDA 核心在 `/tmp/commopt-m25-build-20261201-v3`。manifest 核對程式與 library 雜湊。v1／v2 建置仍留在 `/tmp/commopt-m25-build-20261201`。模型與核心都不在 Git 中保存。
- Overlay 在 `exp/M25_vllm_decode/commopt_m25/`，11 項 CPU 測試通過。來源已存為本機 commit `69e69ad`。模型殘差路徑與 63／64 分派尚待實際八卡驗證。
- `workload.py`、`run.py`、`analyze.py` CPU 驗收見 `docs/reports/R05b_workload_readiness.md`。M25 最終資料在 `docs/reports/R05_M25_vllm_decode.md`。
- 手動續接以 v4 manifest 記錄的命令為準。`run.py` 正式計時要求用 `--validated` 指向同一凍結身分的成功校驗原始目錄。
- GPU 一次交給一個執行者，啟動前查核全機空閒。執行身份和長程序採可恢復的背景程序，將 PID、命令、日誌及結果路徑存檔。

## M26 失配因果診斷

- 使用者核准開跑，實驗卡 `exp/M26_output_mismatch/README.md` 與規格 `docs/specs/S07_M26_output_mismatch.md`。`exp/M26_output_mismatch/cases.json` 以 SHA256 `d9516a2c8e5060349aa4c9868c26591838a2b624f50efc94be6539410ed696cf` 固定五案、prompt、歷史輸出和證據。沿用 M25 v4 的快照及資產。
- 初次 R13 空閒通過後啟動 PID／SID `1594530`。目錄 `results/M26_output_mismatch/20261201_192807_404343/` 保存 `supervisor.launch.json`、`supervisor.log`、`manifest.json` 和每次程序的輸入、輸出、八 rank trace。至啟動時來源彙總 SHA256 `2a7670e9cf8d57d7d3bee2a312b43a2f616bc5b4bb2d162439c9ba2f3d2e479e`。
- 狀態指令 `.venv-vllm/bin/python -B exp/M26_output_mismatch/launch.py --status results/M26_output_mismatch/20261201_192807_404343`。持久啟動命令見 `supervisor.launch.json`。以同樣 `--run` 路徑續接只採用已通過驗證的完整程序。失敗保留原始目錄，解決後用 `--retry` 加 manifest 的案例／階段／臂。
- 每案先自然 stock1／stock2／fused，再固定同一進入批次與順序，核對實際 request rows、每列 positions 和 token IDs、圖與核心。固定一致但介入未重現同一首失配者保留未解。這輪不採速度證據。
- 最近核對三個 32B 案均完成，固定重播三臂逐步對齊且全 token 相同。固定 32 與交錯的自然原版重跑出現失配。固定 16 與交錯的原版分批介入出現輸出差異。72B 固定 64 正在接續，正式判讀以最後的 R07 為準。

## 文獻與決策

M25 後使用者已核准 **M26 輸出失配原因實驗**（D059）。規格是 `docs/specs/S07_M26_output_mismatch.md`。子代理 `/root/s03_token` 負責新的案例清單和執行，主對話驗收。先查原版對原版的自然排程，再固定實際 request row 順序與步進，最後以原版介入分批重現失配。既有 M25 結果保持原狀，M26 的執行位置完成後在此補記。

### M26 已啟動

- 原始目錄 `results/M26_output_mismatch/20261201_192807_404343/`，目前啟動狀態為 `running`，第一臂進行實際驗收。
- supervisor PID／SID 在啟動時為 `1594530`。命令及身份見該目錄的 `supervisor.launch.json`，日誌 `supervisor.log`，逐次程序及比較結果見 `manifest.json`。
- 入口 `.venv-vllm/bin/python -B exp/M26_output_mismatch/launch.py --run <上述原始目錄>`。先核對 PID 命令、manifest 與日誌，避免重複啟動。續跑規則以入口的參數與 manifest 為準。
- 來源指紋 `2a7670e9cf8d57d7d3bee2a312b43a2f616bc5b4bb2d162439c9ba2f3d2e479e`，案例指紋 `d9516a2c8e5060349aa4c9868c26591838a2b624f50efc94be6539410ed696cf`。實驗卡 `exp/M26_output_mismatch/README.md`，案例 manifest `cases.json`。

`lit/notes/a100_novelty_20261130.md` 整理主對話的逐項比較。TokenWeave 已有分列融合與生成小批結果，flash-comm 已有按塊就緒同步。A100 最強對照已完成，M25 正式輸出門檻未達。G2 定題由主對話接續。

本機提交可由 `git log` 查詢。`main` 領先遠端，需如實區分本機保存與遠端同步。工作樹的 `.visualizations/`、M20 的 `__pycache__` 是既有檔案。不要混入研究提交。
