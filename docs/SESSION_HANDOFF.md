# Session 交接

更新於 2026-12-02（E04 完成見 D083）。以目前工作區 `/home/rogerlee/comm_opt` 的 `main` 和本機八張 A100 為準。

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
- Overlay 在 `exp/M25_vllm_decode/commopt_m25/`，11 項 CPU 測試通過。初版來源在本機 commit `69e69ad`，v4 的正式身分及逐檔指紋在其 manifest。兩模型的殘差路徑與 72B 的 63／64 圖鍵均已通過八卡校驗。
- `workload.py`、`run.py`、`analyze.py` CPU 驗收見 `docs/reports/R05b_workload_readiness.md`。M25 最終資料在 `docs/reports/R05_M25_vllm_decode.md`。
- 手動續接以 v4 manifest 記錄的命令為準。`run.py` 正式計時要求用 `--validated` 指向同一凍結身分的成功校驗原始目錄。
- GPU 一次交給一個執行者，啟動前查核全機空閒。執行身份和長程序採可恢復的背景程序，將 PID、命令、日誌及結果路徑存檔。

## M26 失配因果診斷

- 使用者核准開跑，實驗卡 `exp/M26_output_mismatch/README.md` 與規格 `docs/specs/S07_M26_output_mismatch.md`。`exp/M26_output_mismatch/cases.json` 以 SHA256 `d9516a2c8e5060349aa4c9868c26591838a2b624f50efc94be6539410ed696cf` 固定五案、prompt、歷史輸出和證據。沿用 M25 v4 的快照及資產。
- 初次 R13 空閒通過後啟動 PID／SID `1594530`。目錄 `results/M26_output_mismatch/20261201_192807_404343/` 保存 `supervisor.launch.json`、`supervisor.log`、`manifest.json` 和每次程序的輸入、輸出、八 rank trace。至啟動時來源彙總 SHA256 `2a7670e9cf8d57d7d3bee2a312b43a2f616bc5b4bb2d162439c9ba2f3d2e479e`。
- 狀態指令 `.venv-vllm/bin/python -B exp/M26_output_mismatch/launch.py --status results/M26_output_mismatch/20261201_192807_404343`。持久啟動命令見 `supervisor.launch.json`。以同樣 `--run` 路徑續接只採用已通過驗證的完整程序。失敗保留原始目錄，解決後用 `--retry` 加 manifest 的案例／階段／臂。
- 每案先自然 stock1／stock2／fused，再固定同一進入批次與順序，核對實際 request rows、每列 positions 和 token IDs、圖與核心。固定一致但介入未重現同一首失配者保留未解。這輪不採速度證據。
- 四個歷史失配案均已完成，固定重播三臂的逐步列順序、位置、GPU 輸入與輸出均一致。固定 16 的原版分批重現歷史同位置、前綴和候選，方向相反，且自然臂本輪一致。32B 固定 32 的自然原版 1→2 與原版 1→融合同為 `fixed_32-029` 第 3 token，652→694；原版分批輸出相同。32B 交錯兩項自然比較同為 `staggered-010` 第 2 token，1→28；原版分批是另一請求。72B 固定 64 的自然原版 1→2 是 `fixed_64-010` 第 22 token，871→2834；原版 1→融合一致，原版分批是另一請求。只確認排程敏感與原版可重現性，未閉合原失配因果。
- 最後一案 `72B_fixed_32_2511` 的自然三臂全 token 一致，兩次原版的實際列排程有差。固定三臂的列、位置、GPU 輸入與輸出一致。**M26 已完成 34／34 次，五案固定計畫均完全一致，未觸發逐層診斷。** 已重算 272 份 rank trace，R13 八卡空閒。逐階段成果在 `docs/reports/R07_M26_output_mismatch.md`，摘要在 `figures/M26_output_mismatch/20261201_192807_404343/summary.json`，SHA256 `4d7404e1be065c7982125c03fc76748e054db8825b94e75585cb8206c4228715`。

## 文獻與決策

`lit/notes/a100_novelty_20261130.md` 整理主對話的逐項比較。TokenWeave 已有分列融合與生成小批結果，flash-comm 已有按塊就緒同步。A100 最強對照已完成，M25 正式輸出門檻未達。G2 定題由主對話接續。

本機提交可由 `git log` 查詢。`main` 領先遠端，需如實區分本機保存與遠端同步。工作樹的 `.visualizations/`、M20 的 `__pycache__` 是既有檔案。不要混入研究提交。


## 三方向收斂（D059b–D066、D078）

- 計畫 `docs/convergence_plan_20261201.md`：A 設計規則、B 逐位元一致的融合、C 擴大重疊；門檻在任何結果前固定。
- 文獻 R08（A）、R09（B）、R10（C）、R11（SiFAR）、R18（SM 分配）；筆記在 `lit/notes/dir*.md`、`sifar_2607_08973.md`。關鍵事實：vLLM 在 BI 模式關閉融合 AR＋RMSNorm（`config/vllm.py:185`）；flash-comm 已以資料內 sentinel 取消 two-hop 的中間互等（D061 更正）；MegaOps（`papers/arxiv/2611.16248.md:720-731,905`）已有 SM 空間切分、wait kernel 避免死結、自動調參，並指出 decode AR 難以靠重疊藏住。
- 探針：E01（A）未過，淘汰（D064、D065；`exp/E01_A_holdout_model/`，模型於 `316a178` 凍結後才評估）；E02（B）保留率 0.967、2688／2688 逐位元一致；E03（C）融合臂可藏上限 27.2–27.6%（樂觀值）。原始資料 `results/E0{2,3}_*`，分析 `figures/E0{1,2,3}_*`，報告 R13。

## M27（C 的量測；D068b、D070、D074）

- 第 1 部分（CPU）完成：融合臂每步多約 0.3 ms 是 `exp/M25_vllm_decode/commopt_m25/kernel.py:87` 每次呼叫的 `self.x[:t].copy_(partial)`（nsys memcpy 表確認）。程式 `exp/M27_interference_gaps/part1_gaps.py`，輸出 `figures/M27_interference_gaps/20261201_172545_part1/`。
- 第 2 部分中止：融合 AR 與 Marlin GEMM 在兩個 stream 同時執行時不定時死結（含同時格子的 4 次啟動中 2 次）。單次參考值（不採用）扣除後可藏 12.2／9.2／8.7%。程式 `bench_overlap.py`、`run.py`、`part2_overlap_check.py`；資料 `results/M27_interference_gaps/`。
- 第 3 部分（讀入／混合／72B）未核准。
- C 的後續待使用者決定；若做精簡檢查點，須先寫設計書（D072），死結以 CuSync／MegaOps 的 wait kernel 先後順序處理，GEMM 端 Marlin 無 SM 數參數（R18，待核對原始碼行號）。

## E04（B 主線，D067–D083）

- **基準（D071，使用者選 A）**：vLLM 0.33.0（4ba787ec9）`VLLM_BATCH_INVARIANT=1`，自訂 AR 2-stage 換成上游 6b013f57 的絕對 rank 順序。投稿前在最新 vLLM 正式版抽驗一組端到端。
- **設計書** `docs/specs/S17_E04_design.md`（含第 8 節步驟 0 定案：平方和 `__fmaf_rn`、IEEE 除法後獨立加 eps、`rsqrtf`、CubAddOp 來自 `cub_helpers.h`）。事實來源 R15、R16a、R17a。
- **實作**（`exp/E04_B_batch_invariant/`）：`csrc/bi_custom_ar.cu`（e04_ar_stock／e04_ar_fixed）、`csrc/fused_bi.cu`（批次不變融合版，RankData 槽＋IPC 登記取代輸入複製）、`build.py` → `build/manifest.json`（雜湊與旗標）、`commopt_e04/`（AR 替換在 `worker.py:134-138` 的 `init_device` 開頭）、`tests/test_g1.py`。舊的未審查程式在 `superseded/`。vendored 上游原始碼與 `SHA256SUMS.txt` 在 `vendor/`。
- **開發測試** T1–T6 全過：`results/E04_B_batch_invariant/dev_tests/20261201_181251_full/log.txt`。T6 自編 AR 對 wheel AR 時間比 0.92–1.09（離散大），第 2 階段須正式量測並一併報告（D079）。
- **第一階段的整合缺口已補驗**。32B 與 72B 整模型的 eager、完整解碼圖擷取與重播皆見下方試跑紀錄。
- **模型**：AWQ Marlin 在 BI 模式於 M≥32 不具批次不變性（`figures/E04_B_batch_invariant/step0/marlin_bi.json`），端到端改用 FP16：`~/models/Qwen2.5-32B-Instruct`（revision 5ede1c97）、`~/models/Qwen2.5-72B-Instruct`（revision 495f3936），完整性已對照 index，sha256 在 `results/MANIFEST_large_files.txt`。磁碟約餘 206 GB。
- **第 2 階段已核准（D082）**。主對話已定稿 `docs/specs/S19_E04_formal_measurement.md`，沿用實驗卡 G1–G5 與 D079 公平性對照。先做 32B、72B 整引擎試跑，接著是算子 G1/G2、BI 服務 G3/G4、預設模式 G5。
- **設計交接**：已確認兩個 FP16 模型與 E04 建置都在本機。小模型按 S19 分別負責服務採集及試跑驗證、算子計時、持久化執行入口。
- **最小試跑交接**：首次 32B 融合圖試跑使用不存在的 CUDA 12.4 編譯器而失敗，保存於 `results/E04_B_batch_invariant/probe_32B_graph_20261202_053945_892877/`。明確指定 `CUDA_HOME=/usr/local/cuda`、虛擬環境與 CUDA 編譯器路徑後，重跑 `probe_32B_graph_20261202_054240_890636/` 退出碼為 0。16 請求完整生成，八 rank trace 驗證實際融合及圖重播。程式接點補傳 `step.kernel` 給 `FusedStorage`。此試跑僅含融合臂，後續完整原版／融合試跑才檢驗逐 token 一致。命令、環境及雜湊在兩個目錄的 `launch.json`。
- **完整 32B 試跑已通過**：目錄 `results/E04_B_batch_invariant/smoke_32B_20261202_a01/`，四臂退出碼皆 0，兩臂 eager 與圖模式的 463 個請求全都逐 token 一致，八 rank trace 證明圖擷取、重播與讀入回退。初版驗收器讀錯排程欄位，故原始 `status.json` 整體為 false，四臂資料皆已封存。以 `.venv-vllm/bin/python -B exp/E04_B_batch_invariant/verify_smoke.py <目錄>` 重算通過，證據 `figures/E04_B_batch_invariant/smoke_32B_20261202_a01/verification.json`。原始狀態不改寫。下一步 72B，特別查實際 63／64 解碼路徑。
- **完整 72B 試跑已通過**：目錄 `results/E04_B_batch_invariant/smoke_72B_20261202_a01/`，四臂皆完成，每臂 463 請求逐 token 一致。八張卡在原版與融合圖臂均實際重播 63／64，融合分派分別為 `h8192`／`h8192_rotated`。證據 `smoke_verification.json`，重算同 32B 指令。R19 有兩模型的完整試跑摘要。下一步八卡正式算子 G1／G2，入口 `exp/E04_B_batch_invariant/run.py --phase operator`。
- **正式算子 G1、G2 已通過**：`results/E04_B_batch_invariant/operator_20261202_a02/` 對應完整 G1 與 12 次正式計時，摘要 `figures/E04_B_batch_invariant/operator_20261202_a02/summary.json`。六個 16／32／64 token 測點比修正 BI 原版少用 36.02–44.94% 時間，六格 99% 配對區間下界皆正。與未修正 wheel 相比少用 33.02–43.87%。R19 有絕對延遲、兩種 AR 的比值、重算指令和首次失敗的兩個原因。下一步執行 `run.py --phase bi`，全矩陣應有 64 臂。
- **BI 正式服務 G3、G4 已通過**：`results/E04_B_batch_invariant/bi_20261202_a01/` 64／64 臂完整。原版重跑、融合對原版各 3,328 個請求，逐 token 零失配。固定 16／32／64 六格 TPOT 改善 4.90–8.03%，六格 99% 配對區間下界皆正，固定格吞吐配對改善 4.19–5.23%。原始、重算與完整表見 R19、`figures/E04_B_batch_invariant/bi_20261202_a01/summary.json`。PID `1936706` 已結束。下一步非 BI 的 48 臂 G5。
- **預設模式 G5 已通過**。`results/E04_B_batch_invariant/default_20261202_a01/` 48／48 臂完整。原版重跑 47／3,328（1.41%）失配，融合對原版 41／3,328（1.23%）。32B 為 26→25，72B 為 21→16。32B 固定 32、72B 固定 16 的個別失配增加，完整分層及首差異見 `figures/E04_B_batch_invariant/default_20261202_a01/summary.json`。重算 `analyze.py default <原始目錄> --out <新分析檔>`。PID `2064275` 已結束，八卡空閒。
- **依 D082 核准執行的 E04 已完成**。正式五項判準皆通過，完整證據與範圍在 R19。試跑、算子及兩種服務資料已分段保存在本機 Git。自動審核拒絕推送研究資料到公開 `origin/main`，遠端同步需使用者明確核准。研究流程的 G2 定題交使用者裁決，投稿前依 D071 補最新正式版的一組抽驗。

## 分工與執行注意（本工作階段新增）

- D072：方法與核心設計由 Opus 依小助手蒐集的事實寫成完整設計書，小助手只照書實作（`docs/research_rules.md` 第八節規則 0、CLAUDE.md 規則 8）。
- D067：會改變計算結果的 C 程式放 `dir-c-reorder` 分支（尚未建立），研究紀錄只放 `main`（CLAUDE.md「慣例／Git」）。
- 使用者層 systemd 的 `llm-serve-start.timer`（sglang）已停用（D051）；八卡現在不會被它自動佔用。
- 寫 `docs/decisions.md`、`status.md`、本檔前先 `git pull`，避免再出現 D080 的編號重複。
