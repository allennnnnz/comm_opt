# M25 模型權重準備

在工作區執行以下指令。使用 Hugging Face API 的公開 pinned revision，控制每次只有一個下載程序。程序下載模型 index、config、tokenizer 與 safetensors。每片完結時計算發布的雜湊，驗證後才由 `.partial` 更名。續傳時沿用隔離目錄。下載每 MiB 查核 25 GiB 根檔案系統保留空間。

```bash
.venv-vllm/bin/python exp/M25_vllm_decode/stage_models.py --model 32B --probe-mib 16
nice -n 15 ionice -c 2 -n 7 .venv-vllm/bin/python exp/M25_vllm_decode/stage_models.py --max-rate-mib 48
```

預設寫入 `/tmp/commopt-m25-models`。兩個模型各有 manifest，記錄精確 revision、檔案大小與官方雜湊。服務只使用存在 `commopt_model_ready.json` 的模型目錄。正式量測前確認下載程序已結束或停止，以避免非工作負載 I/O。
