# R19 E04 第 2 階段正式量測

規格 S19，基準與門檻沿用 D071、D079、D082。以下按完成順序更新。

## 白話結論

- 兩個模型都已在八張卡上跑通。相同請求在原版和融合版、一般執行和圖重播下，都生成完全相同的內容。
- 大模型在同時生成 63 與 64 個 token 時確實切到各自的做法，八張卡都留下實際重播證據。
- 接下來才開始正式比較每步運算和整體服務延遲。

## 完整引擎試跑

每個模型各 4 臂、每臂 463 請求、每請求 32 個生成 token。每個模型以原版 eager 為同一參考，三項比較共 44,448 個 token 位置，零失配。輸入、時間戳、自然排程紀錄及八 rank 的分派、圖擷取／重播和讀入回退均通過。

| 模型 | 原始資料 | 重算與狀態 |
|---|---|---|
| 32B | `results/E04_B_batch_invariant/smoke_32B_20261202_a01/` | 四臂均退出 0。原始 supervisor 的整體驗收因讀錯排程欄位而未標通過。修正驗收器後獨立重算，`figures/E04_B_batch_invariant/smoke_32B_20261202_a01/verification.json` |
| 72B | `results/E04_B_batch_invariant/smoke_72B_20261202_a01/` | 四臂及 `smoke_verification.json` 均通過。原版與融合的圖臂在每 rank 均有 63、64 實際重播 |

重算使用 `.venv-vllm/bin/python -B exp/E04_B_batch_invariant/verify_smoke.py <原始資料目錄>`。初次 32B 最小試跑的 CUDA 編譯器路徑錯誤與修復保留在 SESSION_HANDOFF。正式算子與服務判準依 S19 另跑，不用試跑計時作結論。
