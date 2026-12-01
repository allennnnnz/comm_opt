# R05b｜M25 工作負載 CPU 驗收與交接

- `.venv-vllm/bin/python -B exp/M25_vllm_decode/workflow.py --prepare` 通過，核對 M24 原始核准摘要、接續 PID 和校準排程，並執行 32B／72B 的 `run.py --phase validation --model <32B|72B> --build-dir /tmp/commopt-m25-build-20261201 --preflight`，凍結來源、套件與資產身分。
- `CUDA_VISIBLE_DEVICES='' PYTHONPATH=exp/M25_vllm_decode .venv-vllm/bin/python -B /tmp/commopt-m25-workload-cpu-check.py` 通過四組安裝版引擎參數、DELTA 分塊、交錯請求、排程統計、逐 token 輸出差異、八 rank 63／64 圖鍵與故障拒絕，以及八組配對與有效批量門檻。
- `workload.py`、`run.py`、`analyze.py`、`workflow.py` 的 AST 檢查通過。工作流 CPU 測試確認失敗停止、保留先前紀錄、重試新建目錄、重複執行略過完成階段，以及接收已退出階段的輸出。
- vLLM 0.33.0 將官方 AWQ 配置讀為 `auto_awq`。驗證接受這個名稱，並要求兩臂實際量化後端一致、每個 rank 的分派與圖重播相符，以及 eager 兩個算子位置通過容差。
- 核准後執行 `.venv-vllm/bin/python -B exp/M25_vllm_decode/workflow.py --run`。工作流等待 M24 完成並重算，核對八張 GPU 空閒，依序驗證 32B／72B，通過後才執行各模型正式量測和分析。以同一指令續接，失敗診斷後可加 `--retry <stage>`。
- 不帶參數顯示狀態。`results/M25_vllm_decode/workflow_20261201_130710_276262_recovery_01/manifest.json` 保存凍結身分、各階段命令、PID、原始目錄及日誌位置。
- 截至 CPU 驗收，尚待八卡確認 checkpoint 載入、真實逐 token 一致性、圖重播與延遲吞吐。G2 由主對話依正式結果定題。
