# TokenWeave 精讀與 A100 原型對照

Raja Gond、Nipun Kwatra、Ramachandran Ramjee，MLSys 2026。arXiv v1 公開於 2025-05-16，v5 修訂於 2026-05-01。以正式 PDF 與 v5 全文核對，圖 6 的標示在早期版本曾有誤，本筆記採 v5。2026-11-30 查詢 arXiv `2505.11329` 及 DBLP `TokenWeave Efficient Compute-Communication Overlap for Distributed LLM Inference Raja Gond`，DBLP 查到預印本索引，會議資訊由正式論文集核對。[MLSys 論文頁](https://proceedings.mlsys.org/paper_files/paper/2026/hash/73ba81c7b25134a559c8a9c39ec1a4c3-Abstract-Conference.html) · [正式 PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/73ba81c7b25134a559c8a9c39ec1a4c3-Paper-Conference.pdf) · [arXiv 版本紀錄](https://arxiv.org/abs/2505.11329) · [DBLP](https://dblp.org/rec/journals/corr/abs-2505-11329)

附錄 D.3 指定公開的 `artifact-evaluation` 分支，查閱時對應 `3609259d1d55f861146982f31b883c57c5eb8da1`。另查作者 `main` 為 `f483d1c431f55734f38b1c039f3ca0e44f465d05`。以下程式行號使用固定的 artifact 版本，本機方法以 `main` 的 `0d5e57f` 核對。[固定 artifact 版本](https://github.com/microsoft/tokenweave/tree/3609259d1d55f861146982f31b883c57c5eb8da1) · [作者存檔 DOI](https://doi.org/10.5281/zenodo.18844243)

## 逐項對照

| 項目 | TokenWeave | 本機 A100 原型 |
| --- | --- | --- |
| 融合來源與分工 | §4.2–4.3、附錄 A.1 圖 18 已有按 token 列分給各 rank、單一 CUDA kernel 做 ReduceScatter → residual addition 與 RMSNorm → AllGather。Python 端按 rank 切出連續 token 子區段，對應 CTA 循環處理該子區段的列。 | 同樣把完整 token 列分給 rank，並在單一 kernel 內融合相同步驟。現有布局用 `rows_per` 和 `a.T` 讓尾端 rank 也能按實際列數處理。 |
| 加總與分發位置 | DGX NVSwitch 的 NVSHARP 完成跨卡加總。GPU 發出 `multimem_ld_reduce_add<16>`，對本 rank 的結果做正規化後，以 `multimem_st<16>` 寫至 multicast 地址，讓交換器分發結果。 | GPU 透過每個 peer 的指標拉取向量並在 SM 上做 FP32 加總。正規化後以 LL128 格式分別推送至其餘七張 GPU。M23 的改法循環錯開各列的首個單播目的地。 |
| 起點與收尾同步 | 圖 18 與公開 kernel 使用依 `blockIdx.x` 對應 across-rank 的起點 relaxed 同步及寫完後的 acquire/release 同步。在同一 CTA 以共享統計量同步局部 RMSNorm。兩個跨卡同步使用分離於 payload 的 `signal_pads`，以 system-scope CAS 將格位從 0 發成 1，接收端等待並清回 0。 | 起點同樣有 across-rank 的 CTA 旗標等待。寫完結果後由各接收 warp 輪詢 payload 攜帶的 epoch 來收齊資料，並依 epoch 奇偶使用雙份落地區。源碼最後由完成的 CTA 推進本卡共用 epoch。 |
| 殘差與數值 | 只更新本 rank 的 residual 子區段。需要分發的是正規化後的 hidden states，透過 multicast 寫回原 staging tensor。kernel 從 BF16 向量取得加總結果，做 residual addition 與 FP32 平方和，再從更新的 residual 向量讀值做縮放。 | 同樣僅更新本 rank 負責列的 residual，另外形成完整且各 rank 可讀的 `out`。本機先以 FP32 將 peer 向量與 residual 相加，寫回低精度 residual，再以該低精度值計算平方和。由於運算與捨入路徑具差異，真實模型仍需要核對逐層數值及生成輸出。 |
| 硬體及資料型別 | 正式版主文為 H100，附錄 C 為 B200；artifact kernel 的 Multimem 分支要求 SM90 以上且 CUDA Runtime 12.1 以上，還需要可用的 multicast memory。當前融合入口為 BF16 及 16-byte 對齊。 | 本機驗證為八張 A100、TP=8、FP16／BF16、hidden 5120／8192。走 peer memory 的單播 load/store。 |
| 融合之外的系統設計 | §4.1 依 GEMM 的 wave 拆成最多兩個 token 子批，用 CUDA streams 重疊一批的通訊與正規化、另一批的 attention 或 FFN。小 decode batch 使用 fuse-only。 | M21／M23 比較融合算子的讀取分派和結果傳送順序，沒有在這些實驗中測試完整的跨子批 compute/communication overlap。 |

原文位置為正式 PDF pp.6–8 的 §4.1–4.3、圖 7／10、表 1，以及 p.15 的附錄 A.1 圖 18。實作與互證位置為 [CUDA kernel](https://github.com/microsoft/tokenweave/blob/3609259d1d55f861146982f31b883c57c5eb8da1/csrc/tokenweave_fused_kernels.cu#L84-L154) · [同步與 signal pad](https://github.com/microsoft/tokenweave/blob/3609259d1d55f861146982f31b883c57c5eb8da1/csrc/tokenweave_multimem_utils.cuh#L157-L207) · [依 rank 切 hidden states 及 residual](https://github.com/microsoft/tokenweave/blob/3609259d1d55f861146982f31b883c57c5eb8da1/vllm/model_executor/models/tokenweave_utils.py#L61-L90) · [RMSNorm 呼叫與 multicast 指標](https://github.com/microsoft/tokenweave/blob/3609259d1d55f861146982f31b883c57c5eb8da1/vllm/model_executor/layers/layernorm.py#L70-L86) · [本機 kernel](../../exp/M20_single_pass_read/kernels/controlled.cu#L122)。

## 評估範圍

- 作者以 8×H100 DGX 為主，另有 4×H100 與 8×B200。H100 主實驗是 vLLM 0.8.5 V1、PyTorch 2.6.0、CUDA 12.4。模型包含 Llama-3.3-70B、Qwen2.5-72B、Mixtral-8x22B。測 ShareGPT、arXiv 和合成固定長度 trace。對照包含 vLLM-Default、使用 NVSHARP 的 vLLM-Multimem，以及當作分析參考且不會產生正確輸出的 vLLM-nocomm。TileLink 與 NanoFlow 的比較範圍另見 §5.2.3–5.2.4。[§5.1–5.2](https://arxiv.org/html/2505.11329v5#S5)
- 表 1 的 8×H100、BF16、hidden 8192、64 tokens，分別列出 AR＋RMSNorm 24.64 µs、簡單融合 24.74 µs、TokenWeave 的融合 kernel 17.70 µs。完整方案在會議摘要報告最高 1.28× latency speedup 與 1.19× throughput。圖 16 的 fuse-only 是 prefill ablation，報 1.04–1.09×，需保留此工作負載標記。[表 1](https://arxiv.org/html/2505.11329v5#S4.T1) · [圖 16](https://arxiv.org/pdf/2505.11329v5#page=12) · [會議摘要](https://proceedings.mlsys.org/paper_files/paper/2026/hash/73ba81c7b25134a559c8a9c39ec1a4c3-Abstract-Conference.html)
- v5 附錄 C.2／圖 26 已實測 8×B200 的 **decode-only** batch 64／128／256。使用 vLLM 0.14.1，雙方開 CUDA Graph、關 torch.compile。以 vLLM-Multimem 為對照，Llama-3.3-70B 與 Qwen3-235B-A22B 的 fuse-only latency speedup 報 1.01–1.05×，測試背景包含 2K、對 Llama 另有 4K context。這是 decode 前例，不能以 decode 使用本身作為差異。[附錄 C.2](https://arxiv.org/html/2505.11329v5#A3.SS2) · [正式 PDF pp.19–20](https://proceedings.mlsys.org/paper_files/paper/2026/file/73ba81c7b25134a559c8a9c39ec1a4c3-Paper-Conference.pdf#page=19)

## 本機互證與可主張範圍

原文與實作共同支持的重疊是 rank-level token 列分工、分片殘差與正規化、同一融合 kernel，以及小批次 decode 的應用。可據程式對照陳述的差異是，TokenWeave 使用交換器加總及 multicast，首尾保留獨立同步。本機 A100 使用 SM 軟體加總和帶 epoch 的 LL128 單播收齊，並且驗證列內一輪／兩輪讀取與錯開傳送。TokenWeave 的 H100／B200 數字可作背景，A100 強基準應使用本機可執行且輸出語意等價的算子。[M21 實驗卡](../../exp/M21_concurrent_decode/README.md) · [M23 實驗卡](../../exp/M23_peer_send_order/README.md)

此閱讀未重跑作者 GPU artifact。公開 artifact 說明列出的重現硬體為 8×H100 DGX，因此 B200 相關結果引用正式論文附錄。由這一篇的差異無法單獨推得全領域的新穎性，也不能用跨機器絕對延遲推得本機優劣。
