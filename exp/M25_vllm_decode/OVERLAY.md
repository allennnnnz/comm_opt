# M25 本地模型整合

以固定的 vLLM 0.33.0 安裝啟動兩臂。overlay 由程序自己的 import path 載入。候選先將 row-parallel projection 原有的本地輸出拷入共用輸入，再依有效 token 數呼叫對應融合 kernel。每個 forward 的起始 residual 取自嵌入，同一張卡負責的列一直沿用到最終 norm。在 prefill、混合或不支援的 token 範圍，模型沿用原整個 forward。有支援的純 decode 範圍為 1–64 個有效 token。長度相同的序列 scheduler 必須在每步實際安排下一個 token 才命中候選。

```bash
CUDA_VISIBLE_DEVICES='' .venv-vllm/bin/python -B exp/M25_vllm_decode/build.py /tmp/commopt-m25-build-20261201
.venv-vllm/bin/python -B exp/M25_vllm_decode/test_overlay.py -v
CUDA_VISIBLE_DEVICES='' .venv-vllm/bin/python -B exp/M25_vllm_decode/test_worker_cpu.py -v
```

服務程序使用 `PYTHONPATH=<repo>/exp/M25_vllm_decode`，兩臂均設定 `VLLM_USE_V2_MODEL_RUNNER=0`，並指定 `--worker-cls commopt_m25.worker.M25Worker`、`--tensor-parallel-size 8`、`--dtype half`。候選 `COMMOPT_M25_FUSED=1` 和 `COMMOPT_M25_BUILD_DIR=<核對的編譯目錄>`，對照使用 `COMMOPT_M25_FUSED=0`。兩臂配置相同容量的輸入、落地區與 flags。實際模型目錄見 [ASSETS.md](ASSETS.md)。

Eager 兩臂都以 compilation mode 0 和 cudagraph mode NONE 啟動。圖模式同樣用 compilation mode 0，cudagraph mode FULL_DECODE_ONLY 及捕捉大小 `[1,2,4,8,16,24,32,40,48,56,63,64]`。兩臂禁用推測解碼、LoRA 及 microbatching。使用 `COMMOPT_M25_TRACE=<新目錄>` 蒐集每 rank 的模型、派發、融合捕捉和圖重播 JSONL。每步派發有有效 token、padded token、純 decode、graph mode、是否 dummy 與實際策略欄位。真實圖重播完成後的 `graph_replay.present` 應為 true。候選 capture 的 `fused_forward.capture` 為 true 時，該圖的步數與 kernel 也一併寫入。Eager 逐算子校驗另開 `COMMOPT_M25_VERIFY=1`，保存本 rank residual 與各卡完整結果的數值比較。正式效能不開逐步 trace 或逐算子校驗。

編譯快照保留兩個 M25 專用差異。先把歸約結果轉成 activation dtype，再做殘差相加，以對應 stock AR 和 RMSNorm 之間的 dtype 邊界。落地區 parity stride 固定為最大支援容量，在不同 token 數連續執行時保持物理區段分離。各 width / stride / 傳送順序的 flags 和 CUDA source、binary 雜湊均存於編譯目錄的 manifest。由於歸約順序與 CTA 內平方和樹可能有別，端到端 greedy 校驗是取得效能數據的前提。
