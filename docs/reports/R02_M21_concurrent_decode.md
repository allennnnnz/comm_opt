# R02 多請求生成實作及量測紀錄

## 實作與驗證

- `exp/M20_single_pass_read/kernels/controlled.cu` 保留預設寬度 5120，並加入 8192 編譯設定。同寬度兩種版本的實體區塊大小一致。讀取步幅隨版本切換，回傳及接收仍由前 16 個 warp 處理。
- `exp/M21_concurrent_decode/bench.py` 沿用 M20 校驗及 CUDA Graph 計時。CPU 模擬驗證 12 組排程、完整 48 格及錯誤停止。兩種資料格式的輸入及參考程式也通過 CPU 模擬。
- `exp/M21_concurrent_decode/stress.py` 讓不同大小交錯使用相同緩衝區與呼叫編號，每 12 次才跨 rank 彙總。本機 CPU 模擬驗證成功及注入錯誤路徑。矩陣運算在獨立串流，每張卡同時最多一個矩陣工作在途。
- `exp/M21_concurrent_decode/run.py` 在 CPU、遮蔽 GPU 時完成五個擴充套件的 A100 編譯及載入。正式啟動前逐一驗證擴充套件和原始碼雜湊，以及套件、編譯器版本。每個程序開始前、結束後皆由八卡程序檢查確認空閒。
- `exp/M21_concurrent_decode/analyze.py` 已用合成資料測試完整、部分失敗、有逐卡錯誤以及缺漏輸入的情況。正式資料另外由原始逐卡耗時抽取最慢者，核對各設定的中位數及配對區間。

## 證據

- `results/M21_concurrent_decode/20261129_113627_953781/status.json` 記錄 12 次效能及兩個壓力測試完成。各 `launch_NN.json` 逐卡保留時脈、時間、數值誤差及執行順序。
- 同目錄的 `stress_5120.json` 與 `stress_8192.json` 包含 66,684／69,432 個完整校驗，各卡零錯誤。每個大小分別通過 22,228／23,144 次。兩份 `execution.json` 的退出碼皆為 0。
- 同目錄的 `source_hashes.json`、`build.json` 與編譯日誌記錄來源、擴充套件及環境。`figures/M21_concurrent_decode/20261129_113627_953781/summary.json` 保留正式統計。

## 環境差異與剩餘範圍

- 本工具環境未提供 Sonnet，執行工作由可用的子代理負責，主對話維持規格、驗收與判讀。
- 壓力段用 eager 呼叫，效能段用 CUDA Graph。矩陣乘法的提交與完成均已記錄，兩種運算的實際時間重疊比例未量測。
