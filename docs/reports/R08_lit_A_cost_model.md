# R08 方向 A 文獻報告：集合通訊效能模型與做法選擇

規格：`docs/specs/S08_lit_A_cost_model.md`。筆記：`lit/notes/dirA_cost_model.md`（含搜尋字串、原文位置）。2026-12-01，Sonnet 小助手。只陳述事實與缺口，不判定方向存廢。

**與原型幾乎相同的工作：沒有發現。** 沒有任何一篇同時涵蓋「無 multimem 的 NVSwitch、decode 尺寸、融合 norm、預測選擇規則」。

## 白話結論

1. 找到的「選做法」方式有三類：離線實測後查表（MSCCL++、flash-comm 的最終邊界、vLLM／SGLang 固定位元組閾值）、兩參數直線模型（flash-comm）、NCCL 內建的成本公式。
2. 最接近的是 flash-comm：它用「固定成本＋每位元組成本」的直線預測，但只用來找搜尋區間，最後仍放在實測點，而且沒有報告預測誤差，也不含正規化。
3. NCCL 最新原始碼（2026-11-24）已有一個給 A100 這代用的 symmetric all-reduce 公式，但常數沒有出處、沒有發表的誤差，也不含同步次數以外的細項。
4. 查到的所有選擇規則，都只看訊息大小與卡數；沒有一個把隱藏層寬度、讀取輪數、寄送順序、多卡同時寫同一處當成參數。
5. A100 上這方面公開的校準資料很少：vLLM 的融合路徑查表沒有 A100 的項目。

## 涵蓋表

| 工作 | 硬體與連線 | 訓練／prefill／decode | A100 可否使用（依據） | 與本方向重疊的機制 | 仍留下的缺口 | 原文位置 |
|---|---|---|---|---|---|---|
| flash-comm 2611.06634 | H100／H200／B300，單機 NVLink，2/4/8 GPU | decode | 限定 Hopper／Blackwell（§4.1、§6.1）；方法可跨世代，邊界需重校準（§6.3） | `T=a+b·S` 兩參數模型、離線校準、查表選 readiness 編碼／one-hop／two-hop／launch shape | 未見預測誤差或選對率；無 norm；未見 push／pull 順序、寬度對齊、同寫競爭 | §3.2 式(1)、§5.4 表 6、§6.3、附錄 A |
| NCCL symmetric 模型（原始碼 master@351f33f） | NVLink／LSA；細模型只有 SM100／103／Rubin | 通用 | A100 走 `lsa_base.cc` 的 `cudaArch<1000` 分支（baseLat 4.5／7.8 µs、peak 320 GB/s）；實際是否選用 symmetric kernel 未驗證 | `time=baseLat+busBytes/bw`；LL 因子 9；CTA 數取 2.5% 內最少 | 常數無出處；無發表誤差；無 norm、寬度、寄送順序 | `src/tuning/sym_model/lsa_base.cc` 第 19–88 行；`lsa.cc` 第 19、90 行；`lsa_a2a.cc` 第 70、180–182 行 |
| NCCL-BOT 2611.11303 | H100、GB200，多節點 | 訓練 trace、通用 | 未涵蓋（單機 NVLink 不是其範圍） | NCCL 成本模型挑選誤差分析：約 80% 選對，錯處集中在交叉點位置；信心訊號 m | 小於 1 MiB 的區間、單機、融合 | 摘要；§1、§3（大綱 4） |
| Every Microsecond Matters 2607.16100 | GB200 NVL72，2–64 GPU | decode | 否（只有 GB200） | 延遲下界 `2·L2_RTT+L_remote_store`；同步次數決定小訊息延遲；LL／sentinel 交叉點 | 非選擇規則；無預測公式；無 norm | §4.1、§13、§14.3 |
| SiFAR 2607.08973 | 8×H200，TP2/4/8 | decode（8–32 KB，batch 1） | 交換器內歸約不可用；雙緩衝與推測式未見硬體限定但只在 H200 驗證 | 同步占比量化（one-shot 32–50%、two-shot 49–62%）；基線取實測較佳者 | 無預測模型；範圍 8–32 KB；無 norm | §4.5、§5（評估）、§5.2（大綱 3.2） |
| MSCCL++ 2504.09014 | A100／H100／MI300x | 小訊息≤1 MB＝decode；大訊息＝訓練／prefill | 是（A100 在其測試內） | 1PA／2PA、rotating buffers、單 thread group 同時讀多 GPU；離線實測選配置 | 選擇靠離線表、無模型；無 norm | §6、§7.1 |
| vLLM／SGLang 自訂 AR（原始碼） | NVLink 全連接 | decode／通用 | 是（註解以 A100 調過 36 blocks） | 固定閾值：≤4 GPU＜512 KiB、≤8 GPU＜256 KiB 用 one-shot | 不含寬度、norm；閾值來源無說明 | vLLM `custom_all_reduce.cuh` 第 270–307 行；SGLang `custom_all_reduce.cuh` 第 35–36、746–763 行 |
| vLLM 融合 AR+RMSNorm 選擇表（原始碼） | sm90／100／103／107 | decode | 表中無 sm80；無表項時一律 one-shot | 以 capability×world_size 查 one-shot 上限（0.5–32 MB） | A100 無校準邊界；A100 是否可走此路徑未查證 | `allreduce_rms_fusion.py` 第 104–149 行 |
| Demystifying NCCL 2507.04786 | GH200 等，NCCL 2.19.1 | 訓練為主 | 非 A100 | 描述 LL／LL128／Simple 與 tuning model 的定性選擇 | 無公式、無誤差 | §8.4、§13.3 |
| PICO 2508.16809 | 三台超算 | 訓練 | 未涵蓋 | 基準框架；預設演算法最多慢 5× | 非模型（只讀摘要） | 摘要 |
| TACCL／GC3／Blink／TE-CCL | DGX-2、NDv2 等 | 訓練 | 未涵蓋 | 排程合成／DSL | 同步次數、寫入競爭是否建模：未查證（只讀摘要）；TE-CCL 原文未取得 | 各自摘要 |
| NVRAR 2511.09557 | 多節點 | decode 多節點 | 否 | 遞迴加倍 all-reduce | 非模型（只讀摘要） | 摘要 |
| mKernel 2609.13585 | 2×16 H200 | TP 融合 GEMM+AR | 否 | 依形狀自適應 SM 分割 | 無 RMSNorm；非預測（只讀摘要） | 摘要 |

## 最接近的三篇（依對問題 1–3 的相似度，客觀排序）

1. **flash-comm（2611.06634）**：唯一公開「固定成本＋每位元組成本」選擇器、含 one-hop／two-hop，並在 decode 驗證；在 Hopper／Blackwell 上。
2. **NCCL symmetric 成本模型原始碼（master@351f33f）**：唯一涵蓋 A100 代（`cudaArch<1000`）參數的公開解析模型；無發表、無 norm。
3. **Every Microsecond Matters（2607.16100）**：最完整的小訊息延遲分解（SoL 下界、同步次數、LL 與 sentinel 交叉點），但只有下界公式，GB200。

（SiFAR 與 MSCCL++ 提供同步占比與 A100 實測，但沒有預測模型，未排進前三。）

## 針對 S08 四個問題的事實摘要

1. 既有模型：NCCL 的 alpha-beta 式公式（含協定因子）、flash-comm 直線模型、Every µs 的下界；同步次數在 Every µs（§4.1）與 SiFAR（§5.2）被當成主因，但只在 flash-comm 的截距中以「round trips」合併計入。我在已讀章節沒有找到「block／thread 對資料單位對齊」或「多卡同寫同一目的地競爭」的建模；vLLM 的註解（`.cuh` 第 230–236 行）只把 NVLink 競爭當作作者推測。
2. decode 尺寸的選擇規則：vLLM／SGLang 為固定位元組閾值；flash-comm 為查表；MSCCL++ 為離線表；沒有一篇報告「選對率」。flash-comm 報告的是降幅，不是預測準確度。
3. 融合通訊＋正規化的模型：沒有找到。vLLM 的融合路徑有 capability×卡數的查表（無 sm80）。
4. A100 適用性與已知誤差：NCCL 原始碼有 A100 代的常數但無誤差報告；NCCL-BOT 報 NCCL AUTO 在 H100 多節點約 80% 選對（含 p99 損失 75.4%），這是 NCCL 的誤差，不是 A100 單機的。A100 單機 decode 尺寸的預測誤差：我沒有找到公開數字。

## 查不到或無法存取的缺口

- TE-CCL、MSCCLang 原文：arXiv MCP 搜尋未命中，只有二手引用（NCCL-BOT §3、MSCCL++ §7.1）。
- LogP／LogGP／Hockney 原論文與 GPU 版本：未找到 arXiv 論文，未納入。
- TACCL、GC3、Blink、PICO、NVRAR、mKernel、Vidur 只讀摘要或搜尋摘要，其內文有無同步次數或競爭項的建模，未查證。
- flash-comm：作者實作碼未找到（既有筆記 `lit/notes/flash_comm_2611_06634.md`）；預測誤差是否在附錄，我只做了關鍵字搜尋，未逐頁讀。
- NCCL symmetric kernel 在 A100 上是否真的會被選用，需要實機 NCCL 版本與註冊，我沒有驗證（不跑 GPU）。
- vLLM／SGLang 原始碼為 2026-12-01 的 main 快照（vLLM `6b013f57`、SGLang `259ec905`、NCCL `351f33fd`），舊版行為可能不同。

## 產出

- `lit/notes/dirA_cost_model.md`；`docs/reports/R08_lit_A_cost_model.md`；`lit/refs.bib` 新增 4 筆（shah2021taccl、cowan2022gc3、wang2019blink、shteingart2026ncclbot，皆由 arXiv MCP 匯出）。`refs.bib` 中另有他方向小助手同時附加的條目，非我所加。
- 影響決策的論點請 Opus 回原始碼抽查：NCCL `lsa_base.cc` 第 86–88 行；vLLM `allreduce_rms_fusion.py` 第 104–149 行；flash-comm §3.2 式(1)。
