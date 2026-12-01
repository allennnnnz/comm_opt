# M24｜調校後的八卡 A100 現成對照

- **狀態**　功能檢查完成，正式校準與驗證的候選矩陣待主對話核定。
- **範圍**　同一台八張 A100，TP=8、BF16、寬度 5120／8192，單步 1、2、4、8、16、32、64 token。依 [S04](../../docs/specs/S04_M24_tuned_a100_baselines.md) 執行。

## 要回答的問題

針對每個生成形狀，先找出同機可驗證的最快現成策略，再以另一批資料重測它。比較項目是完整的跨卡加總、殘差相加及 RMSNorm。原型固定採用選定服務策略。5120 一輪，8192／64 token 兩輪錯開送出，其餘一輪。

## 候選矩陣

| 類別 | 設定 |
| --- | --- |
| vLLM 0.33.0 | 原版 `CudaCommunicator.all_reduce`，另用原版 raw custom AR 各強制 one-stage、two-stage |
| PyTorch 2.14.0 | ProcessGroup NCCL 2.30.7，另試 SymmetricMemory one-shot、two-shot out-of-place |
| 系統 NCCL 2.32.6 | 自動，一般 Ring／Tree × LL／LL128／Simple |
| 系統 NCCL 2.32.6 對稱記憶體 | 自動直接／含輸入拷貝，強制 `AllReduce_AGxLL_R`／`AllReduce_RSxLD_AGxST` × CTA 1／2／4／8／16／32／64 |
| 外部候選 | MSCCL++ CUDA shim 的一般與登記記憶體模式、低延遲 NCCL 2.29.2 fork 的自動與兩種受控模式、SGLang AR v2 自動／one-shot push／one-shot pull／two-shot pull，以及 FlashInfer 0.7.2.post1 同源 TRT-LLM 的 SM80 融合 one-shot／two-shot |

系統 NCCL 直接路徑以絕對路徑載入 `/usr/lib/x86_64-linux-gnu/libnccl.so.2.32.6`。用同庫 `ncclMemAlloc` 配置輸入／輸出，驗證兩個 `ncclCommWindowRegister` 均成功。對直接登記的 PyTorch、NCCL 和原型，輸入就定位於登記記憶體時開始量。NCCL 自動策略另量包含輸入拷貝的版本。Torch ProcessGroup NCCL 本身為 in-place，為每次重播保留穩定的來源值，將輸入複製納入該版計時。vLLM 原版的後端選擇、資料拷貝與登記沿用原始機制。非原型通訊路徑都在同一個 graph 執行 `fused_add_rms_norm`，外部融合版核對相同語意。原型的殘差只在負責的列更新，驗收區分完整與分片殘差。

## 量測與凍結規則

- 校準種子 2401、2402、2403。每個啟動群組同進程保留原型與 vLLM 預設，與該群組的候選執行全形狀。讓必要的 NCCL 環境變數在獨立程序設定，避免程序內的參數快取。校準 2401 在完成計時後額外 replay 一次，用 rank 0 記錄實際 GPU kernel 與 grid。系統 NCCL 一般路徑另用同次 TUNING log 核實 kernel 名稱未標註的協定。在原始資料保留未驗證的強制路徑及原因。
- 強制組合需由 kernel 證實，對稱組合需在實際配對 rank 登記成功。對沒有 CUDA graph 證據、已知不相容、數值核對失敗或專屬程序報錯的候選，該大小不進排名並保留排除原因。若多個對稱直接配置實際的 kernel 與 grid 相同，用候選名稱字典序取一個代表。若額外 NCCL 參數改變 vLLM 預設的實際 GPU 路徑，這個程序群組不能提供同程序的三方比較，不進排名。
- 以每個大小的三次校準中位數選擇最快的合格現成設定。完全同值時按名稱排序。將各形狀選定結果和完整候選狀態寫入 `winners.json` 後再重測。正式種子 2411–2422。每個形狀的選定對照、原型及 vLLM 預設在同一程序量測，固定獨立於校準的 12 次配對。啟動順序使用 `20261203` 與下一個整數分別亂序，各程序內再用該種子亂序。
- 每個程序全卡暖機 2 秒，丟棄共同暖跑形狀。CUDA Graph 每張 20 個操作，暖重播 50 次、計時 20 次，SM 時脈須為 1410 MHz。每次採八卡最慢值。用 FP32 參考驗完整輸出及應更新的殘差，相對最大誤差上限 2⁻⁵。R13 每次啟動前後檢查全機空閒。詳細紀錄 GPUs、程式版本和候選環境。校準排除只限候選能力或正確性缺失。核心對照與正式資料出錯保留紀錄並停止。
- 報所有形狀的中位數、最大值與精確 99% 二項選序區間。報延遲區間是否落於中位數 ±5%，及同次配對 `最佳現成耗時 − 原型耗時` 與 `vLLM 預設耗時 − 原型耗時`。區間全正視為原型較快，全負為原型較慢，跨零保留未定。結論限定實際通過與納入的候選。

## 執行

先用 `.venv-vllm/bin/python -B exp/M24_tuned_a100_baselines/run.py --prepare` 在隱藏 GPU 的 CPU 程序編譯。追加外部設定時透過 `--extras` 供應獨立 JSON。請使用 `--show-plan` 核對實際矩陣及雜湊。主對話核定後才用 `--prepared <編譯目錄> --approved-sha <核定雜湊>` 啟動量測，並在同一輸出目錄凍結獲勝者。分析使用 `.venv-vllm/bin/python -B exp/M24_tuned_a100_baselines/analyze.py <原始資料目錄>`。

可先用 `--smoke-group <群組>`（可重複）驗證實際 GPU 數值與 graph 路徑。使用獨立種子 2391、形狀 5120／1、5120／32 與 8192／64。這些資料保存在 `smoke_` 目錄，校準及正式分析均不讀取。

### 正式納入範圍

使用 `--extras exp/M24_tuned_a100_baselines/extras.json --exclude-extra lmdeploy_auto --exclude-extra lmdeploy_force`。共 30 個程序群組，三個校準種子共 90 次程序啟動。外部候選全組使用系統 `libstdc++.so.6` 修正 ABI，核心對照程序用同一個載入設定。外部建置資訊見 `candidates.md`，各庫及 adapter 的雜湊在啟動時保存。

- `results/M24_tuned_a100_baselines/smoke_20261201_051037_032074/` 驗證系統 NCCL Ring/LL 路徑與兩種強制對稱 BF16 kernel。對稱路徑先登記窗口，再開始 GPU 功能驗證，避免 pre-window 的 FP32 wrapper 冷啟動 probe 誤觸強制對稱配置。
- `results/M24_tuned_a100_baselines/smoke_20261201_051249_893094/` 驗證 MSCCL++ 兩種設定、FlashInfer 支援形狀及低延遲 NCCL 兩種強制設定。FlashInfer 8192 已在 M9 遇到 SM80 launch 資源限制，two-shot 的 token 數不能小於或等於八。低延遲 NCCL 自動模式在三個功能檢查形狀均不符合數值要求，正式校準仍逐形狀記錄正確性，只有合格者可計時。
- `results/M24_tuned_a100_baselines/smoke_20261201_052244_415760/` 驗證 SGLang 官方 P2P 檢查、原生 GPU kernel 及全部 12 個候選功能格。定向選擇時按 profiler 核對確切 kernel。
- `results/M24_tuned_a100_baselines/smoke_20261201_051746_053261/` 中 LMDeploy 自動及強制 bridge 在八個 Gloo ranks 已連線後仍未完成首個候選形狀，兩組均達 120 秒上限。這兩個模式從正式矩陣排除。M9 已量到 LMDeploy 的歷史結果，其原生程式不具這輪要求的同程序 CUDA Graph 計時與數值驗證。
