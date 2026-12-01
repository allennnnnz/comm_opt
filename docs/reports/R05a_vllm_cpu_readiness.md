# R05a｜M25 vLLM CPU 整合預查

2026-11-30，依 [S05](../specs/S05_M25_vllm_decode.md) 檢查目前 `main`、實際的 vLLM 0.33.0 安裝及公開模型 metadata。以下是實作前查核，實際 GPU 路徑與生成結果待 M24 完成後驗證。

## 真實模型與空間

以匿名 Hugging Face API 查核，兩模型均為公開、ungated 的 `Qwen2ForCausalLM`。固定 revision 的 `config.json` 都無 `auto_map`，可用原生模型類別與 `trust_remote_code=False`。兩個 checkpoint 都是 GEMM AWQ 4-bit、group size 128、zero point，發布的 activation dtype 為 FP16。

| 模型 | 固定 revision | 寬度 | MLP intermediate ／ TP8 每卡 | 權重 |
| --- | --- | ---: | ---: | ---: |
| [Qwen2.5-32B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-AWQ/tree/5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c) | `5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c` | 5120 | 27648 ／ 3456 | 5 片，19,328,993,904 bytes |
| [Qwen2.5-72B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct-AWQ/tree/698703eae6604af048a3d2f509995dc302088217) | `698703eae6604af048a3d2f509995dc302088217` | 8192 | 29696 ／ 3712 | 11 片，41,595,756,104 bytes |

72B 這個 AWQ 版本的 `intermediate_size` 已在 checkpoint 裡補齊。只讀取第一片 safetensors 的 10,592-byte JSON header 證實第 0 層 `mlp.down_proj.qweight` 為 `[29696, 1024]`、`scales` 為 `[232, 8192]`、`qzeros` 為 `[232, 1024]`；`gate_proj.qweight` 為 `[8192, 3712]`。兩個模型每卡的 down projection reduced dimension 都可被 128 整除，分組不跨 rank。安裝版 `marlin_utils.py:306–325` 只允許補齊 GEMM tile，AWQ 後備權重配置也會拒絕 TP shard 分組跨界。就這些已核對的形狀，兩個官方 Qwen 都可保留。兩者的 Q heads（40／64）與 KV heads（8／8）也可分成八組。[72B 固定 config](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct-AWQ/resolve/698703eae6604af048a3d2f509995dc302088217/config.json) · [72B 固定權重索引](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct-AWQ/resolve/698703eae6604af048a3d2f509995dc302088217/model.safetensors.index.json)

工作區、`/tmp` 都在相同根檔案系統，查核時可用 113,622,634,496 bytes（約 105.82 GiB）。兩套權重共 60,924,750,008 bytes（56.74 GiB），單份落地後約餘 49 GiB，空間足夠使用一份隔離的暫存副本。應以低並發且可續傳的方式抓取並監控剩餘空間。查核時既有 Hugging Face 快取未找到此兩套 revision。

2026-12-01 查核時，兩套模型已由單一隔離下載程序完成並逐檔比對官方雜湊。兩個目錄的 ready metadata、revision 及所有正式檔案大小一致，且沒有 `.partial` 或運行中的下載程序。資料與 manifest 保存在 `/tmp/commopt-m25-models`，查核時磁碟仍有約 38 GiB。

可保留一個替代模型供官方 72B 實際載入失敗時另議。Hugging Face 提供的 [Llama 3.1 70B AWQ](https://huggingface.co/hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4/tree/2123003760781134cfc31124aa6560a45b491fdf) 為公開 ungated、固定 revision `2123003760781134cfc31124aa6560a45b491fdf`、寬度 8192、`28672 / 8 = 3584` 恰好切成 28 個 group，權重 39,767,996,256 bytes。它走 `LlamaForCausalLM`，正式採用時需要額外核對模型接點。

## 模型接點與精度

1. 以本地 import 路徑提供實驗用 worker／model overlay。0.33.0 `engine/arg_utils.py:1370` 和 `v1/worker/worker_base.py:298–305` 支援用 `--worker-cls` 指定 module 路徑。建議兩臂都使用同一 overlay，僅切換融合；在可用的實驗路徑固定 `VLLM_USE_V2_MODEL_RUNNER=0`，因 0.33.0 預設在符合條件時會走 MRV2。worker 啟動時核對實際類別及設定。
2. `qwen2.py:98–115,166–172,208–235` 的 `o_proj`、`down_proj` 都是無 bias 的 `RowParallelLinear`。保留同一 `quant_method.apply`，只在候選 decode 分支取得 `linear.py:1811–1820` 裡的 `output_parallel`，送入融合核。attention 後接當層 `post_attention_layernorm`，MLP 後接下一層 `input_layernorm`，最後一層接 `Qwen2Model.norm`。第 0 層輸入的單獨 RMSNorm 和初始 residual 照原本路徑。對應 `qwen2.py:291–311,402–446`。
3. 在 worker 初始化配置 GPU 對稱輸入／落地區、使用正確 TP group rendezvous、固定裝置地址，保持所有 rank 相同的 kernel 呼叫數與順序，將局部 GEMM 結果拷入對稱輸入的成本計入效能。融合後 `out` 每 rank 都有完整正規化輸出，`residual` 只有本 rank 的列有效。整個 forward 的兩個融合位置保持同一列所有權，下一層直接消費前一步的 normalize 輸出。逐 batch 在模型入口先決定融合或框架原路徑，避免同一 forward 中間才交給會讀全列 residual 的原生 `RMSNorm`。PP 中間張量、aux hidden states／EAGLE、沒有前置殘差等情況需要恢復等價 residual 或沿用完整原路徑。
4. 安裝版 `auto_awq.py:224–234,310–335` 將 CUDA AWQ／AWQ-Marlin / auto_awq 綁入同一 AutoAWQConfig，表面列出 FP16 和 BF16、最低 SM75。配置會依 layer 形狀和後端選擇 Marlin。形狀不合時退回一般 AWQ，`_custom_ops.py:566–611` 在預設未啟用 Triton 的情況下走 C++。該後備 C++ GEMM／dequant 的 data pointers 明確要求 Half。兩臂明確指定 `--dtype half` 符合發布設定和後備支援，實際啟動記錄 AWQ backend；若後續嘗試 BF16，須實測所有實際使用的後端。[vLLM 0.33.0 AWQ CUDA](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/csrc/quantization/awq/gemm_kernels.cu#L445-L496)

## 有效 token、純 decode 與圖鍵

- 以 `GPUModelRunner.execute_model` 在 padding 前的 `scheduler_output.total_num_scheduled_tokens` 為有效列數。用 `input_batch.num_computed_tokens_cpu_tensor[:num_reqs] >= num_prompt_tokens_cpu_tensor[:num_reqs]` 確認所有真實請求已進入 decode，並核對每個 scheduled count 為 1、無 speculative decode。MRV1 現有 `_is_uniform_decode` 只查每個請求的 scheduled token 數，單 token prefill 也可能符合。證據為 `v1/worker/gpu_model_runner.py:2316–2330,3620–3637,3980–4007`。
- 預設 graph list 在這段以 8 為級距。dispatcher 向上補到下一個捕捉大小，`BatchDescriptor.num_tokens` 及 FULL decode 的 `num_reqs` 使用補齊後值，所以 63、64 預設可用同一鍵。graph replay 不重跑 Python 決策，`ForwardContext.batch_descriptor.num_tokens` 不能單獨作為實際有效列數。證據為 `config/vllm.py:2559–2586`、`v1/cudagraph_dispatcher.py:71–90,130–154,300–316`、`compilation/cuda_graph.py:239–267,350–362`。
- 先在兩臂同樣的 eager 設定演證有效 32／48／63／64 及 fallback。圖模式可以固定兩臂的 `mode=0`（不開 Inductor）、`cudagraph_mode=FULL_DECODE_ONLY`，明列捕捉尺寸含 63 和 64，例如 `[1,2,4,8,16,24,32,40,48,56,63,64]`。關閉會重整圖尺寸的額外功能，從解析後 keys 驗證 64 只能從有效 64 命中，63 或更小不會命中 64。用 runtime 的純 decode CPU 判定將真正 prefill／混合排入兩臂相同的框架原路徑，必要時在 graph dispatcher 前設 `force_eager`。capture warmup 由 `_dummy_run(desc.num_tokens, uniform_decode=desc.uniform)` 另明確傳入同一策略，不能套用 runtime CPU prompt 判斷去猜 dummy 的真實階段。進一步確認八張卡實際 replay、有效／padding／策略三個欄位。
- 安裝版會依 attention backend 重解 graph mode；若實際 A100 backend 不成立，需報兩臂對等 eager 的結果與圖測試缺口，不能以配置宣稱 replay。證據為 `v1/worker/gpu_model_runner.py:6523–6568,6760–6799`。

## 殘差捨入與驗收

不能從 M21／M23 的 FP32 誤差門檻推得真實 vLLM bitwise 或相同 greedy。令 `Q` 為輸出 dtype 捨入、`s` 為 FP32 peer sum、`r` 為舊 residual。原型目前更新 residual 的順序為 `Q(s+r)`，一般 vLLM 分兩步時是 `Q(Q(s)+r)`。FP16 的簡單例子是 `s=1+2^-11`、`r=2^-11`，兩式分別為 1.0009765625 與 1。另有兩個需要驗證的差異。

- vLLM custom AR 單段使用原 rank 指標順序，雙段對各扁平分片以 owner rank 起頭輪轉。原型固定按 rank 0–7 累加。若 bitwise 需要模仿雙段，應讀取基準實際 AR 入口與每個元素分片 owner，不能假設同一 token 列都由基準同一 rank 求和。不同尺寸 vLLM 可能切換後端或演算法。[vLLM 0.33.0 custom AR](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/csrc/custom_all_reduce.cuh#L7-L74)
- `platforms/cuda.py:712–732` 在不開 Inductor 時優先 `vllm_c`，有 codegen 時預設 `native`。C++ packed fused RMS 像原型一樣使用捨入後的 residual 作平方和，但用 CUB block reduce。native IR `ir/ops/layernorm.py:43–62` 用捨入前的 FP32 residual 計算平方和，還會先轉到 weight dtype 再乘 gamma。原型的行內 reduce tree 也會隨一輪／兩輪讀取改變。選擇與兩臂的啟動設定綁定。[vLLM 0.33.0 RMS kernel](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/csrc/layernorm_kernels.cu#L106-L173) · [本機 controlled.cu](../../exp/M20_single_pass_read/kernels/controlled.cu#L147)

先對固定輸入驗證每層的 pre-norm、post-norm、本 rank residual 及最後 logits，再以固定 prompt 比對全部貪婪 token ID。若初步 mismatch，保存第一層／第一 token 與 top-2 logit margin，先補齊可定位的 AR→residual cast，並在相同實際 AR／norm 後端下重測。任何修補都需保存被測 kernel、版本與獨立的正確性證據。以上 CPU 查核沒有啟動 GPU 或修改安裝套件。
