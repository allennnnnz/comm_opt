# 目前狀態

> 每次 session 開始先讀本檔，結束時更新「目前狀態」與「下一步」。

## 目前狀態（2026-12-01，本機 A100）

- **Session 交接入口**：`docs/SESSION_HANDOFF.md` 保存執行位置、模型與核心、恢復方式、已知缺口及下一步。分工依 `docs/specs/S06_execution_handoff.md`。
- **M26 已完成**（D059）：34 次新服務，五案固定重播逐 token 一致。三案自然原版重跑不同，原版分批介入四案中三案輸出改變。S07 對原首失配的精確因果條件未達，詳見 `docs/reports/R07_M26_output_mismatch.md`。
- **G2 三步驗證已有結果**（D058）：精讀完成。M24 的 90 次校準、12 次獨立驗證與分析均完成，六格多人設定快於本輪最強有效對照。M25 兩模型的受控校驗通過、各八組正式配對完成，但自然排程的部分 token 不一致，系統正確性門檻未達。詳見 R04、R05。依 M26 結果再判定原因與定題。
- **M23 完成**（D056、D057）：64 token 的固定一輪逆轉重現（+0.197 µs）。按列錯開傳送的一輪版未達採用門檻，但 64 token 的兩輪版使用同一改法可省 0.329 µs。見 `exp/M23_peer_send_order/README.md`。
- **M22 完成**（D054、D055）：寬度 8192、BF16 的 64 token 逆轉在第二次未打點量測重現，一輪版較兩輪版多 0.186 µs。輕量打點顯示最一致的退化位置在送出到接收完成，讀取段的方向依區塊而異。見 `exp/M22_wide_read_regression/README.md`。
- **M21 完成**（D052、D053）：BF16 在每步 16／32／64 token，兩種寬度的一輪版都較 vLLM 少用 26–44% 的單一步驟時間。相對兩輪控制，5120 過 3／3，8192 過 1／3，8192／64 token 略慢。兩個寬度各約 60 秒、合計 136,116 次壓力檢查零錯誤。D058 已確定 M25 整合的版本政策。見 `exp/M21_concurrent_decode/README.md`。
- **M20 完成**（D050、D051）：一列資料分兩輪讀是小批次落後主因。改一輪讀後 1 token 整步快 1.31 µs，解釋對 vLLM 差距約 79%；2、4 token 已快於 vLLM；1 token 仍慢約 0.35 µs。見 `exp/M20_single_pass_read/README.md`。
- **本機 GPU**：佔用八卡的 sglang 自動啟動已停用（D051），之後量測不再受其影響。
- **M18 後續仍暫停**：步驟 b 之後完成全面盤點與策略提案，待使用者決定。見 `docs/strategy_review_20261104.md`。
- **階段**：1 找現象 → 選題前。原型可行性已通過，尚未過 G2（題目）／G3（claims）
- **研究主線**：生成階段 TP=8 的 all-reduce＋residual＋RMSNorm，8×A100（沒有 NVLS）
- **原型**（`exp/M17_epoch_ab/fused_ar_norm_nf.cu`，fp16／bf16，全域 epoch）：start barrier → pull reduce-scatter → residual＋RMSNorm → LL128 push all-gather。1410 MHz、同一次量測：16／32／64／128 tokens 比 vLLM 快 1.23／1.70／1.39／1.38 倍；1–4 tokens 較慢（0.87–0.98）；固定 64 blocks（依大小選 block 數無效，M18 步驟 b）
- **量測方法**：M18 起先全體暖機 2 秒（時脈 1410 MHz）、丟掉每次第一個設定、比較一律同一次量測內交錯
- **稽核阻擋項**（D040）：M21 已補八卡 BF16 的逐呼叫壓力測試，範圍為兩寬度及三批次。最強現成對照組、可達水準重新定義、vLLM 整合仍待做。步驟 a 已完成。
- **已完成的量測**：M0–M17、M18 步驟 a／b；摘要見 `docs/findings_overview.md`、`docs/progress_log.md`
- **對照組（D046，2026-11-09）**：之後以 vLLM 為主要對照（報「比 vLLM 快幾倍」）；最強現成做法為次要對照；「可達水準」只當參考，不當論據
- **方法文件**：`docs/method_design.md`（新方法與無中間 barrier 的正確性論證，D047）
- **GitHub**：已設定並同步（每次 commit 後 push）

## 已核准的實驗

| ID | 核准日期 | 狀態 |
|---|---|---|
| M0_baseline | 2026-11-02（D004） | 完成 |
| M4_repeat | 2026-11-02（D006） | 完成 |
| M2_p2p_channels | 2026-11-02（D006） | 完成 |
| M5_e2e_comm_share | 2026-11-02（D009） | 完成 |
| M6_allreduce_bakeoff | 2026-11-03（D012） | 完成 |
| M7_where_slow | 2026-11-03（D014） | 完成 |
| M8_ll128_atomic_a100 | 2026-11-03（D016） | 完成 |
| M9_fused_baselines | 2026-11-04（D019） | 完成 |
| M10_why_fused_slow | 2026-11-04（D021） | 完成 |
| M11_before_prototype | 2026-11-04（D023） | 完成 |
| M12_push_vs_pull | 2026-11-04（D025） | 完成 |
| M13_push_retest | 2026-11-04（D027） | 完成 |
| M14_fused_prototype | 2026-11-04（D029） | 完成 |
| M15_bf16 | 2026-11-04（D031） | 完成 |
| M16_epoch_fix | 2026-11-04（D033） | 完成（修好但變慢，D035） |
| M17_epoch_ab | 2026-11-04（D036） | 完成（採用 m16nf，D037） |
| M18_incremental | 2026-11-04（D038） | 暫停（步驟 a、b 完成；D041、D042） |
| M19_small_batch | 2026-11-04（D044） | 完成（D045） |
| M20_single_pass_read | 2026-11-29（D050） | 完成（D051） |
| E01_A_holdout_model | 2026-12-01（D063） | 已核准，待執行（純 CPU） |
| E02_B_exact_cost | 2026-12-01（D063） | 已核准，E03 後執行 |
| E03_C_overlap_bound | 2026-12-01（D063） | 已核准，待執行 |
| M21_concurrent_decode | 2026-11-29（D052） | 完成，整合判準未達（D053） |
| M22_wide_read_regression | 2026-11-29（D054） | 完成，定位收發段退化（D055） |
| M23_peer_send_order | 2026-11-29（D056） | 完成，一輪錯開傳送未達採用門檻（D057） |
| M24_tuned_a100_baselines | 2026-11-30（D058） | 完成，逐形狀結果與候選限制見 `docs/reports/R04_M24_tuned_a100_baselines.md` |
| M25_vllm_decode | 2026-11-30（D058） | 完成兩模型受控驗證與正式八組配對，正式輸出門檻未達 |
| M26_output_mismatch | 2026-12-01（D059） | 完成五案與 34 次服務，固定一致、可重現性與排程敏感已驗證，原失配根因未完全確定 |

## 下一步

1. **M24 已完成**：保留各形狀配對結果、校準候選覆蓋與低延遲 NCCL、LMDeploy 的適用限制，見 `docs/reports/R04_M24_tuned_a100_baselines.md`。
2. **G2 定題**：依 M24、M25、M26 報告及文獻比較審核。M25 的正式輸出門檻維持，M26 補充了受控一致、原版可重現性與分批敏感的證據。
3. **等待使用者**：`docs/strategy_review_20261104.md` 的整體策略與其他待裁決事項。
4. 是否清除 git 裡未被引用的殘留物件（約 2.5 GB，本機）。
