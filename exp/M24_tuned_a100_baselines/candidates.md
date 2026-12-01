# M24 現成對照的 CPU 可行性

使用目前 `main`、鎖定的 vLLM 0.33.0 環境與本機 CUDA。來源建置和載入都遮蔽 GPU。下列是候選的介面與建置證據，八卡正式涵蓋範圍以 M24 的正確性及執行結果為準。

| 候選 | 已完成的準備 | 同機驗證條件 |
| --- | --- | --- |
| vLLM custom AR | 安裝的 `_C_stable_libtorch.abi3.so` 包含 `VLLM_CUSTOM_ALLREDUCE_ALGO`、`1stage`、`2stage`，上游 C++ 在呼叫時讀取 | 自動、強制一輪、強制兩輪。沿用 vLLM 的 graph 註冊與 `fused_add_rms_norm` |
| NCCL 2.32.6 | 系統套件位於 `/usr/lib/x86_64-linux-gnu/libnccl.so.2.32.6` | 一般與對稱視窗由 M24 主 runner 管理，須核對實際 kernel |
| SGLang custom AR v2 | 官方 commit `bc9968e1bd53f7b8538bd3185770a3cb32af7a33` 以鎖定 venv 匯入。BF16／TP8 的 SM80 JIT、communicator、IPC manager 皆已編譯和載入 | `external_sglang.py` 的 `auto`、`one_push`、`one_pull`、`two_pull`。直接使用官方 communicator 及 CUDA Graph 註冊，再接共用正規化。SM80 用 SGLang 的通用硬體預設 |
| MSCCL++ 0.9.0 | 官方 commit `d5ce6c725cb732e746ceb802701ab6cc3192ae65` 的 CUDA-only SM80 產物通過 CPU ABI 載入。vLLM 的通用 wrapper 需要 shim 缺少的 `ncclCommSuspend` | `external_mscclpp.py` 直接呼叫 BF16 sum，再接共用正規化。`symmetric=false` 使用 Torch 緩衝，`true` 使用 shim 配置的緩衝。兩設定分程序，`MSCCLPP_NCCL_LIB_PATH` 須維持空值以排除轉走 NCCL |
| FlashInfer／TRT-LLM 同源融合 | FlashInfer 0.7.2.post1 的上游 CUDA 檔另編 SM80，TVM FFI 及融合 wrapper CPU 載入成功 | 5120 的一輪及兩輪。兩輪要求 token 數大於 8。8192 在 M9 為 `cudaErrorLaunchOutOfResources`，本次 SM80 BF16 實例每執行緒用 74（兩輪）／76（一輪）個暫存器，1024 執行緒的發射仍超出暫存器上限 |
| LMDeploy | 官方 commit `3228395546dfb2f6427faf39ec0c0c285f4c378a`，原版和強制融合測試執行檔以及兩種 BF16 C ABI bridge 都已編譯及 CPU 載入。舊 `test_comm` 的 FP16 與 host back-to-back 紀錄獨立保存 | `external_lmdeploy.py` 呼叫 TurboMind 的 `CreateDeviceCommunicator`、註冊配置和 `AllreduceResidualBiasRMSnorm`。原版保留 512 KiB 切換，強制版沿用 M9 的編譯旗標。原生核心就地覆寫輸入，每次 graph 呼叫都包含用原始 producer 輸出更新註冊輸入的複製 |
| low-latency NCCL 2.29.2 | commit `5357eff325eddf978137de7140195a5568fa8a11` 的 `libnccl.so.2` 已由 CUDA 13.4 建置。含 `ncclMemAlloc` 和 `ncclCommWindowRegister`，缺 `ncclCommSuspend`，vLLM 通用 wrapper 因此拒絕載入 | 若透過舊 ABI 進行補測，只納入 M7 在 A100 上校驗通過的 AGxLL_R／RSxLD_AGxST。Lamport／LLBuffer 在 M7 已出現錯誤，既有數字不能替代本次 BF16 驗證 |

FlashInfer 等在系統 GCC13 建置的擴充需要共用的 `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6`。鎖定 venv 所用 conda C++ runtime 只提供至 `GLIBCXX_3.4.29`，FlashInfer 要求 `GLIBCXX_3.4.32`。同一程序的候選與原型共用這項設定，系統及套件檔案維持原狀。

初次 SGLang 試跑的 P2P 檢查需要自身的 WORLD coordinator。改用 SGLang 公開初始化入口，重用既有 Torch process group。初次 LMDeploy 試跑需要原生 Gloo rendezvous。rank 0 以 Torch TCPStore 在本機回環位址開動態埠，再透過既有 CPU 群組廣播 native group ID。兩個修正都在計時前完成。

## 產物與重建證據

| 產物 | 路徑及 SHA256 |
| --- | --- |
| FlashInfer | `/tmp/m24-candidate-flashinfer/.cache/flashinfer/0.7.2.post1/80/cached_ops/trtllm_comm_sm80/trtllm_comm_sm80.so` · `50fbc0416236b45bfff434d298252984a9e868ee32a448ccf2fcbe71cffec085` |
| MSCCL++ | `/tmp/m24-candidate-mscclpp-cuda134/mscclpp/build_cuda_only/lib/libmscclpp_nccl.so` · `ff82848a12b458e47c284b599406e985a300cba9315944381fdbc1f937a1cec2` |
| LMDeploy 原版 | `/tmp/m24-candidate-lmdeploy-cuda134/lmdeploy/build/lib/m24_lmdeploy_auto.so` · `1370f1606f7a10632d6147a880eb196e4bbb61c9d7227c97c934283e74dc31f9` |
| LMDeploy 強制融合 | `/tmp/m24-candidate-lmdeploy-cuda134/lmdeploy/build_force/lib/m24_lmdeploy_force.so` · `0d55fe01d8b271c7e87f0cdb5341a783022f634319ce39e367b6cd0814647506` |
| Low-latency NCCL | `/tmp/m24-candidate-low-latency-nccl-cuda134/low-latency-nccl/build/lib/libnccl.so.2` · `bde19c82b3a16f579097e52b1fa40fd7ee5882b089d29d244892a0080a12cea3` |
| SGLang BF16／TP8 | `/tmp/m24-candidate-sglang-jit/sm80/sgl_kernel_jit_custom_all_reduce_bf16_t_8_false/build-6e08607cbf8142a8/deps-2cac41a9a9d5d18c/sgl_kernel_jit_custom_all_reduce_bf16_t_8_false.so` · `79d2cf6fe629a7a9d7fdc418a25ba2861910e6d17e001a87ea91bf6b1502e372` |
| SGLang communicator | `/tmp/m24-candidate-sglang-jit/sm80/sgl_kernel_jit_communicator/build-42d8c0dce056a3cb/deps-666471f17c9260e7/sgl_kernel_jit_communicator.so` · `a4094528ad364ee9e3e5a0ca79da831e6e4c1d21476e6934395e9b23c74a36b9` |
| SGLang IPC manager | `/tmp/m24-candidate-sglang-jit/sm80/sgl_kernel_jit_cuda_ipc/build-57f523e4cb820030/deps-1b18cef17665eb20/sgl_kernel_jit_cuda_ipc.so` · `64798bebd8499bb9f45a2d4cca3b11be765a7b5e7426649f4a8f87239450fec9` |

- FlashInfer 沿用 M9 `gen_jit_spec` 及 `-gencode=arch=compute_80,code=sm_80`。編譯使用 CUDA 13.4，`FLASHINFER_CUDA_ARCH_LIST=8.0`，`FLASHINFER_WORKSPACE_BASE=/tmp/m24-candidate-flashinfer`。執行過的命令在產物旁的 `build.ninja`。
- SGLang 源碼在 `/tmp/m24-candidate-sglang/python`。設 `SGLANG_JIT_CACHE_DIR=/tmp/m24-candidate-sglang-jit` 及 `CUDA_HOME=/usr/local/cuda-13.4`，CPU 建置用 `CompileArch.for_capability(8,0)`，PDL 關閉。執行過的命令在各產物旁的 `build.ninja`。
- MSCCL++ 與其他兩個 CMake 項目最早繼承無效的 `CUDA_HOME=/usr/local/cuda-12.4`。改到 CUDA 13.4 後，MSCCL++ 另遇到缺 `hipcc` 的 ROCm 探測，最後用 `MSCCLPP_BYPASS_GPU_CHECK=ON`、`MSCCLPP_USE_CUDA=ON`、`MSCCLPP_GPU_ARCHS=80` 及關閉 Python bindings、tests、EP 的建置成功。完整命令和記錄在對應 `CMakeCache.txt` 和 `/tmp/m24-candidate-mscclpp-cuda134/*cuda-only.log`。
- LMDeploy 用 CUDA 13.4 執行 `env/build_third_party.sh lmdeploy`。接著將 `lmdeploy_bridge.cc` 以同一組 `test_comm` 靜態庫連結，建置命令在原版和強制版各自的 `m24_bridge_command.txt`，工作目錄為各 build 下的 `src/turbomind/comm`。
- Low-latency NCCL 用 `THIRD_PARTY=/tmp/m24-candidate-low-latency-nccl-cuda134 CUDA_HOME=/usr/local/cuda-13.4 JOBS=4 bash env/build_third_party.sh low-latency-nccl`。第一次使用無效的 CUDA 12.4 報找不到 `cuda_runtime.h`。成功紀錄在 `/tmp/m24-candidate-low-latency-nccl-cuda134/llnccl-build.log`。

上游來源 [vLLM custom all-reduce](https://github.com/vllm-project/vllm/blob/main/csrc/custom_all_reduce.cuh) ・ [SGLang custom AR v2](https://github.com/sgl-project/sglang/blob/bc9968e1bd53f7b8538bd3185770a3cb32af7a33/python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py) ・ [MSCCL++ shim](https://github.com/microsoft/mscclpp/tree/d5ce6c725cb732e746ceb802701ab6cc3192ae65/src/ext/nccl) ・ [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ・ [LMDeploy TurboMind](https://github.com/InternLM/lmdeploy/tree/3228395546dfb2f6427faf39ec0c0c285f4c378a/src/turbomind/comm) ・ [Low-latency NCCL](https://github.com/ss16118/low-latency-nccl/tree/5357eff325eddf978137de7140195a5568fa8a11)。
