# 方向 B 事實筆記：融合 AR＋RMSNorm 的數值一致性與推論確定性（S09，2026-12-01）

只記事實與缺口，不做方向判斷（D049）。「原文」＝直接讀到的文字或程式；「推論」＝我的推演，已標明。

## 搜尋紀錄（2026-12-01）

- arXiv：`nondeterminism LLM inference batch size invariant kernels deterministic`（兩次逾時，改用下列）；`abs:"batch invariant" LLM inference determinism`（8 筆）；`nondeterminism LLM inference numerical precision reproducibility`（8 筆）；`deterministic inference tensor parallel all-reduce ...`（改寫為 `tensor parallel size invariant deterministic LLM inference tree-based all-reduce`，6 筆）；`fused all-reduce RMSNorm kernel bitwise identical unfused numerics`（6 筆，無相關）；`reproducible floating-point summation all-reduce reproducible reduction`（8 筆）；`ReproBLAS OR "reproducible BLAS" ...`（5 筆，查不到 ReproBLAS 本身）。
- 原始碼（皆 2026-12-01 `HEAD`）：TensorRT-LLM `4a2fcb7a`、FlashInfer `25878c03`、LMDeploy `37e6f278`、SGLang `259ec905`、vLLM `6b013f57`（完整 40 碼見報告）。

## 一、原始碼（問題 1）

### TensorRT-LLM `cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu` @4a2fcb7a
- 原文：跨 rank 加總為固定迴圈 `r = 1..NRanks-1` 依 rank 編號遞增相加（L379–L414 `allreduce_sum`）。`Fp32Acc=true` 時轉 fp32 累加、最後一次轉回 DType（L381–L405）；否則用 `add128<DType>` 逐步在 DType 加（L407–L414）。
- 原文：one-shot（L516）與 two-shot（L570）都呼叫同一個 `allreduce_sum`；two-shot 由每個 rank 負責一段 token 加總後寫回全部 rank（L540–L594）。
- 原文：RMSNorm 的平方和＝每執行緒 `kMathCount` 個元素依序累加 `acc += v*v`，再 `blockReduceSumV2`（L297–L303）；SM90+ 且 cluster 大於 1 時再跨 block 依序加（L304–L320）；之後 `rsqrtf(acc/hidden_dim+eps)`（L326）。
- 原文：檔內搜尋 `determin|bitwise|bit-exact` 無結果；沒有宣稱與非融合路徑相同。
- 推論：加總「順序」是固定的 rank 遞增，是否與 NCCL 或 vLLM 原版相同未比對（未讀 NCCL 內部）。

### FlashInfer `include/flashinfer/comm/trtllm_allreduce_fusion.cuh` @25878c03
- 原文：結構與上檔同源：`allreduce_sum`（L1591）、`blockReduceSumV2`（L1437、定義 L471；warp 內 `__shfl_xor_sync` 由 mask 16 往下，L443–L450）、`rsqrtf`（L1456）。one-shot L1712、two-shot L1764。
- 原文：搜尋 `determin|bitwise` 在此檔無結果；無一致性宣稱。（未檢查 FlashInfer 的 Python 文件，見缺口。）

### LMDeploy `src/turbomind/comm/cuda_ipc/fused_allreduce.cu` @37e6f278
- 原文：兩種路徑。IPC 路徑每個 rank 負責一段 token（`slice=ceil(token_num/n_ranks)`，L431），對自己負責的 token 以 `p = rank+i（取模）` 的**旋轉順序**逐一相加到 `Vec acc`（L317–L363；`acc = acc + tmp`，L363）。NVLS 路徑用 `multimem_ld_reduce_sum`（L238），為硬體端歸約。
- 原文：平方和用 `detail::GroupSum`（`group_sum.h` L12–L24：warp 內 xor shuffle 再跨 warp）＋`rsqrtf`（L125、L253、L380）。
- 推論：每個 token 的加總起點由「負責它的 rank」決定，而負責者由 `ceil(token_num/n_ranks)` 決定，所以加總順序可能隨 token 數改變；未實測。
- 原文：檔內無 determinism／bitwise 字樣。

### SGLang `python/sglang/kernels/jit/csrc/distributed/fused_all_reduce/` @259ec905
- 原文：`pull/rms_norm_residual.cuh` 首行註解稱「rounded as Hugging Face's layer」（L1–L2），針對 Gemma 4 的 NVLS pull 路徑；比對對象是 HF 模型層，不是未融合的 all-reduce＋norm。
- 原文：`arg_groups/overrides.py` L1172–L1182：FlashInfer allreduce fusion 自動啟用僅限 `is_sm100`，註解稱 SM90 上自訂 all-reduce＋add-RMSNorm 一樣快或更快。
- 原文：SGLang 有 `--enable-deterministic-inference`（「batch invariant ops」，`arg_groups/fields/exec_.py` L1355）。未查它是否關閉融合（未讀完）。

### vLLM @6b013f57
- 原文：`vllm/config/vllm.py` L227–L233：`enable_allreduce_rms_fusion` 在 `VLLM_BATCH_INVARIANT` 時回傳 False，註解「The fused all-reduce + RMSNorm path is not batch-invariant」；其餘條件 TP>1、CUDA、有 flashinfer、SM90 或 SM100 家族（L236–L244）。
- 原文：`vllm/distributed/device_communicators/cuda_communicator.py` L68–L72：「FlashInfer all-reduce does not provide a fixed reduction order」，batch invariant 時關閉。
- 原文：`custom_all_reduce.py` L188 起以 `batch_invariant` 旗標；L525 batch invariant 時一律走自訂 all-reduce（`inp_size < max_size` 閘被繞過）；L639 reduce-scatter 後端也在此模式下關閉（避免「size gates would switch backends per batch」，L637）。
- 原文：`docs/features/batch_invariance.md` L157：TP 下「keeps custom all-reduce on with a fixed reduction order（兩個自訂核心以相同順序加各 rank、大輸入以固定大小區塊歸約）」，並關閉 FlashInfer／AITER／QuickReduce；L171：可能影響效能，「trade-off is intentional」，**文件未給數字**。
- 原文：`model_executor/determinism/batch_invariant.py` L1247–L1280：ROCm 路徑 `all_reduce_batch_invariant`＝all-gather 後以 `_fixed_order_sum_kernel`（L1217）加總；RMSNorm 有 Triton `rms_norm_batch_invariant`（L1085）。
- 原文：`benchmarks/benchmark_batch_invariance.py` 存在，量 `VLLM_BATCH_INVARIANT` 0/1 的額外開銷（未執行，無數字）。
- 結論（原文支持）：vLLM 在要求批次不變時**把融合 AR＋RMSNorm 關掉**，而不是讓它滿足一致性。

## 二、論文與灰色文獻（問題 2、3）

### He et al.（Thinking Machines）〈Defeating Nondeterminism in LLM Inference〉2025-09-10（灰色文獻，非 arXiv）
- 網址：https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/（WebFetch 摘要，未逐字核對全文）。
- 原文（摘要）：非決定性主因是核心缺乏 batch invariance（輸出隨批次大小變），非單純原子加；改造 RMSNorm、matmul（不用 split-K）、attention（固定大小 split-KV）。
- 數字：Qwen-3-8B 單卡 1000 序列：vLLM 預設 26 s、未優化確定版 55 s、改進 attention 後 42 s；matmul 對 cuBLAS 約 -20%。
- 文中未討論 TP／all-reduce（僅腳註提到 NVLink-Sharp 歸約在 Blackwell 及 CUDA 12.8+ 的 Hopper 為確定性）。

### Yuan et al. 2506.09501〈Understanding and Mitigating Numerical Sources of Nondeterminism〉
- 原文（摘要）：批次大小、GPU 數、GPU 型號改變即造成 bf16 greedy 輸出差異（R1-Distill-Qwen-7B 準確率最多差 9%）；提出 LayerCast（權重 16-bit、運算 FP32）。
- 只讀摘要。處理的是精度，不是融合核心。

### Zhang et al. 2511.17826 TBIK〈Deterministic Inference across Tensor Parallel Sizes〉
- 原文（§1、§4.2）：Tree-Based Invariant Kernels，matmul 與自製 tree all-reduce 依同一棵二元樹，TP 大小不同仍逐位元相同；整合進 vLLM 與 FSDP。
- 原文（§5/§8.1、附錄 H.1）：Qwen3-8B、4×H20 NVLink、batch 64：BIO（batch-invariant ops）加 10–33%，TBIK 再加 5–30%，合計 22–63%；matmul 核心約為 cuBLAS 的 63%（BF16）；tree all-reduce 最大約 10%。
- 原文：目標是跨 TP 大小的一致，不是「融合版對未融合版」。未見 fused AR＋norm。

### Gond et al. 2601.17768 LLM-42
- 原文（§1、§2.3）：批次不變核心耦合核心設計並帶固定開銷；SGLang 確定模式最多 -56%（單一確定性請求使整批改走慢核心，吞吐 845→415 tokens/s 的例子）；LLM-42 用快路徑＋驗證回滾。
- 原文（§9）：引 TBIK 為 TP 不變的相關工作。文中 `tensor parallel` 只出現在相關工作。

### Zhu et al. 2611.37869 Unimatch（2026-11-27）
- 原文（摘要）：RL 的 rollout／trainer 位元一致；以「結構性消除」（各 GPU 算完整輸出，歸約變成 gather）與「算術消除」（整數加）去掉不結合律歸約；步時間為未修改引擎的 0.98–1.04x。
- 原文（§4.3）：強制統一加總順序最多損失 91% 訓練吞吐；TBIK、IsoExec、RL-Kernel、vLLM Kimi K3.1 recipe 皆用一棵平衡二元樹（IsoExec 等未讀原文）。
- 原文（§6.5）：GPU 內 RMSNorm 沿用 batch-invariant 核心。目標是訓練／推論位元一致（跨並行配置），不涉融合 AR＋norm。

### Zhu et al. 2606.21023 HEAL；Pape et al. 2605.19537
- HEAL（摘要）：跨異質 GPU 的 16-bit 輸出發散，主因為核心邊界降精度；用 INT16 KV 與誤差補償 matmul，較全 FP32 開銷降至 1/6.0。
- Pape et al.（摘要）：五個推論引擎（含 vLLM、SGLang、llama.cpp）僅換後端即使基準分數差最多 16.6 個百分點；歸因於 prefix caching、CUDA graph、自訂核心等。
- 兩篇只讀摘要。

### Yang et al. 2609.11356〈Taming Bitwise Behavior in GPU Kernels with Tensor Core〉
- 原文（摘要）：以黑箱還原 cuBLAS 的歸約順序，Triton GEMM 在 Hopper／Blackwell 與之位元相同；強制平衡樹歸約，27 個核心中 19 個在 GB300／H100 上距自由順序 10% 內；靜態檢查器比較兩個編譯後核心是否位元等價。「保持固定順序最多可損失 20%」。
- 只讀摘要；與本研究最近的「位元等價驗證」，但針對 GEMM／歸約，非集合通訊。

### 可重現浮點加總（問題 3 的背景）
- Müller et al. 1802.09883（RDBMS 的可重現浮點聚合）、Shanmugavelu et al. 2408.05148（非結合律對 HPC／DL 可重現性的影響）、Xie et al. 2510.09180 RepDL（強制 correct rounding 與 order invariance）：皆只讀摘要。ReproBLAS 在 arXiv 搜尋查不到本體（未查證）。

## 三、本研究 M25 v3 作法的對應（問題 4）

- 本研究（`docs/reports/R05_M25_vllm_decode.md`）：還原 vLLM 原版的成對平方和與 CUB block reduce；TP8 自訂 all-reduce 達 256 KiB 後依原版「扁平資料區段」的循環加總順序；以八卡逐算子比較殘差與正規化輸出，v4 32B 381,952 次、72B 478,720 次逐位元一致。
- 文獻中：batch-invariant（He、vLLM、SGLang）是「讓順序不隨批次變」；TBIK／Unimatch 是「讓順序跨 TP 配置一致」。本筆記未找到「讓融合核心重現**既有未融合核心**的順序」並逐位元驗證的工作。
- vLLM 對 FlashInfer 融合的處理是關閉（見上），不是修成一致。
