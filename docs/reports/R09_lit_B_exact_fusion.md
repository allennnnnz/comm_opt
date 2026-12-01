# R09｜方向 B 文獻：數值一致的融合核心與推論確定性

規格 S09；細節與逐行出處見 `lit/notes/dirB_exact_fusion.md`。日期 2026-12-01。只陳述事實與缺口，不判定方向（D049）。原文＝直接讀到；推論已標明。

## 最前面：是否已有工作主張融合 AR＋RMSNorm 與未融合逐位元相同

**沒有找到。** 查了 TRT-LLM、FlashInfer、LMDeploy、SGLang、vLLM 原始碼與 arXiv 搜尋（`fused all-reduce RMSNorm kernel bitwise identical unfused numerics` 等 6 筆無相關），沒有任何一個融合 AR＋norm 宣稱或驗證與非融合路徑逐位元相同。vLLM 反過來明文標示：融合路徑「not batch-invariant」，要求批次不變時直接關閉它（`vllm/config/vllm.py` L227–L233 @6b013f57）。未見與本研究原型（M25 v3 還原原版運算順序並逐算子驗證）幾乎相同的工作。

## 回答 S09 的四個問題（摘要）

1. **加總／歸約順序**（原文）：TRT-LLM 與 FlashInfer 的融合核心跨 rank 固定依 rank 遞增相加，one-shot 與 two-shot 共用同一函式，可選 fp32 累加；平方和＝每執行緒依序累加再 `blockReduceSumV2`（warp xor shuffle）。LMDeploy 以「負責該 token 的 rank 起算的旋轉順序」相加，NVLS 路徑用硬體 `multimem_ld_reduce_sum`。五個框架的原始碼與文件都沒有「與非融合路徑數值相同」的宣稱。是否等於 NCCL 或 vLLM 原版順序，本次未比對（推論：平方和歸約形狀與 R05 所述 vLLM 原版〔成對平方和＋CUB〕不同）。
2. **既有確定性研究**：He et al.（灰色文獻）把非決定性歸因於缺乏 batch invariance，改 RMSNorm／matmul／attention。vLLM `VLLM_BATCH_INVARIANT`：換 Triton 的 RMSNorm、固定順序自訂 all-reduce、關閉 FlashInfer／AITER／QuickReduce all-reduce 與融合 AR＋norm；官方文件只說「可能影響效能」，未給數字。TBIK（2511.17826）做跨 TP 大小的位元一致；Unimatch（2611.37869）做 RL 訓練／推論位元一致。
3. **一致性的效能代價**（原文，皆非融合 AR＋norm 本身）：He et al. 單卡 Qwen3-8B 26→55 s（改進後 42 s），matmul 約 -20%；LLM-42 稱 SGLang 確定模式最多 -56%；TBIK 在 4×H20 上 BIO 加 10–33%、TBIK 再加 5–30%，tree all-reduce 最大約 10%；Unimatch 稱統一順序最多損失 91% 訓練吞吐、自身 0.98–1.04x；Yang et al. 稱固定順序最多損失 20%。
4. **M25 v3 的對應**：文獻有「順序不隨批次變」（batch invariant）與「順序跨 TP 配置一致」（TBIK、Unimatch），沒找到「融合核心重現既有未融合核心的順序並逐位元驗證」。

## 涵蓋表

| 工作 | 硬體與連線 | 訓練／prefill／decode | A100 可否使用及依據 | 與本方向重疊的機制 | 仍留下的缺口 | 原文位置 |
|---|---|---|---|---|---|---|
| TRT-LLM `allReduceFusionKernels.cu` | NVLink 節點內 | 皆可（推論） | 有 `#else` 非 cluster 路徑；先前筆記 `fused_ar_rmsnorm_a100.md` 判可編譯，本次未重驗 | 融合 AR＋residual＋RMSNorm；rank 遞增加總 | 無一致性宣稱；未與未融合比對 | @4a2fcb7a L379–L414、L297–L326 |
| FlashInfer `trtllm_allreduce_fusion.cuh` | 同上 | 同上 | vLLM 只在 SM90／SM100 啟用（`vllm.py` L236–L244） | 同源碼 | 同上；未讀 Python 文件 | @25878c03 L1437、L1591 |
| LMDeploy `fused_allreduce.cu` | IPC、NVLS | decode／prefill | 先前筆記：A100 小訊息關閉融合；NVLS 需硬體支援（未重驗） | 融合；加總起點依負責 rank 旋轉 | 順序可能隨 token 數變（推論）；無一致性宣稱 | @37e6f278 L317–L363、L238、L431 |
| SGLang `fused_all_reduce/` | NVLS pull／push | decode | 自動啟用僅限 SM100（`overrides.py` L1172–L1182）；pull 為 NVLS | 融合；對齊 HF 層（非未融合） | 一致性比對對象是 HF，不是未融合 AR＋norm | @259ec905 `rms_norm_residual.cuh` L1–L2 |
| vLLM batch invariance＋融合閘 | NVLink／PCIe | decode／prefill | 文件稱 CC ≥ 8.0 支援（`batch_invariance.md` L18–L22） | 固定順序自訂 all-reduce、Triton RMSNorm；融合 AR＋norm 於此模式關閉 | 無數字的開銷；未提供一致的融合版 | @6b013f57 `vllm.py` L227–L233 等 |
| He et al.（灰色） | 單 GPU | decode 為主 | 通用（未限硬體） | batch-invariant RMSNorm／matmul／attention | 不涉 TP／all-reduce | 部落格 2025-09-10 |
| TBIK 2511.17826 | 4×H20、L40S | 推論＋RL | 以 Triton 實作，A100 未測 | 跨 TP 大小位元一致的 tree all-reduce | 不含融合 AR＋norm；未與融合核心比較 | §4.2、§8.1、附錄 H.1 |
| LLM-42 2601.17768 | SGLang | decode | 未限定 | 驗證回滾取代全域不變核心 | 無 TP 通訊核心 | §2.3、§9 |
| Unimatch 2611.37869 | 多 GPU（RL） | 訓練＋rollout | 未查 | 去除不結合律歸約，開銷 0.98–1.04x | 目標為跨並行配置一致；RMSNorm 沿用 BI 核心 | §4.3、§6.5 |
| Yuan et al. 2506.09501 | 多型號 GPU | 推論 | — | 量化 GPU 數／批次造成的差異；LayerCast | 只讀摘要；非融合 | 摘要 |
| HEAL 2606.21023 | 異質 GPU | 推論 | — | 降精度邊界誤差 | 只讀摘要 | 摘要 |
| Pape et al. 2605.19537 | 五個引擎 | 評測 | — | 引擎差異即輸出差異 | 只讀摘要 | 摘要 |
| Yang et al. 2609.11356 | H100、GB300 | GEMM／歸約 | 未測 A100 | 位元等價的靜態檢查器 | 針對 GEMM，非集合通訊 | 摘要 |
| RepDL 2510.09180；Shanmugavelu 2408.05148；Müller 1802.09883 | — | 通用 | — | 可重現歸約的一般原理 | 只讀摘要 | 摘要 |

## 最接近的三篇（依機制重疊，不含取捨建議）

1. **vLLM batch invariance 與融合閘**（@6b013f57）：同為「TP all-reduce＋RMSNorm 的數值順序」議題，且明文把融合路徑視為不一致。
2. **TBIK 2511.17826**：位元一致的 all-reduce，有開銷數字（tree all-reduce 最大約 10%）；目標是跨 TP 大小。
3. **TRT-LLM／FlashInfer 融合核心**：與本研究的融合核心同類，順序固定但未主張一致。

（Unimatch 2611.37869 為最新相關工作，目標為 RL 的位元一致，未涉融合通訊。）

## 查不到或無法存取的缺口

- 未讀：TRT-LLM／FlashInfer 的 Python 或文件層一致性宣稱；NCCL 內部加總順序；vLLM 原版 `csrc` RMSNorm 實作（用 R05 的描述代替）；SGLang 確定性模式是否關閉融合。
- 未跑：`benchmarks/benchmark_batch_invariance.py`（無 GPU 作業）；vLLM 官方文件沒有 batch invariance 的效能數字。
- 只讀摘要：2506.09501、2606.21023、2605.19537、2609.11356、2510.09180、2408.05148、1802.09883。Unimatch 提到的 IsoExec、RL-Kernel、vLLM Kimi K3.1 recipe 未讀。ReproBLAS 在 arXiv 查不到本體。Thinking Machines 文章為 WebFetch 摘要，未核對全文。
- 沒有找到在 A100 或 PCIe-無 NVLS 環境量「融合 AR＋norm 的位元一致代價」的任何數字。

## 新增書目

`lit/refs.bib` 附加 10 筆（arXiv MCP 匯出）：zhang2025deterministic、gond2026llm42、yuan2025understanding、zhu2026demystifying、pape2026the、xie2025repdl、shanmugavelu2024impacts、muller2018reproducible、yang2026taming、zhu2026different。Thinking Machines 文章無 DOI／arXiv，未入 bib，網址在筆記。
