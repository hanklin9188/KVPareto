# Llama 3.2-3B 一鍵實驗

在 WSL2 使用現有 nanovllm 環境、單張 RTX 4080 SUPER 和本機 Llama-3.2-3B base。請勿同時啟動舊的 pipeline.sh。

```bash
cd ~/projects/recoverable-kv-graph && bash llama_suite.sh
```

首行會印出報告的完整路徑。開啟 **review/index.html** 即可離線查看。長時間搜尋每分鐘更新檔案，重新整理瀏覽器可讀取進度。中斷後重下相同命令。若有多個工作，使用 LLAMA_RUN 指定完整目錄。預設沿用名稱排序最新的 artifacts/transformer-full-20*，沒有時才建立。請勿在同一目錄變更權重、資料、程式版本、軟硬體環境或候選集。

| 執行順序 | 範圍 |
|---|---|
| 原生固定批次 | BF16、QC7 Offline、QC7 Interactive。Batch 1、4、8、12，每條 8,064 輸入、128 輸出。暖機兩次、計時五次，另跑記憶體量測、512 位置品質與 Nsight Systems。容量不足標示 OOM。 |
| 動態請求 | 使用 repo 的歷史 Azure trace，BF16 Token × Layer 與 QC7 Interactive 各重播 1× 與 4×。每組 16 個請求。 |
| TransformerPareto | Batch 1、4、8，依序執行 full all，64 組配置，各有 validation 和 test。沿用已完成的原始紀錄與校準檔。詳見[評估方法](experiments/transformer_pareto/README.md)。 |
| 歷史對照 | 官方引擎、QC7 Mask 59 校準、舊量化與敏感度、原生核心拆解等結果從 repo 匯入，單獨呈現。沒有重新訓練 QC7 或重跑舊研究的每個版本。 |

review 另有 run.log、原生表 native.csv、搜尋表 transformer.csv、Azure JSON、各批次決策與配對消融。完成對應階段後才產生相關檔案。archive 內含歷史摘要。大檔案、模型輸出與 Nsight trace 留在工作目錄，不必開啟。各實驗的 TTFT、品質樣本、記憶體口徑不同，請在同表比較。有失敗時看 run.log 和 native 下該組的 log，缺少結果會停止。

```bash
# 只重建報告，不執行 GPU 實驗
bash llama_suite.sh --report-only
# 指定新的獨立工作
LLAMA_RUN="$PWD/artifacts/transformer-full-$(date +%Y%m%d-%H%M%S)" bash llama_suite.sh
```

可選 --skip-native 只續跑 TransformerPareto。可選 --official 會另外啟動 vLLM BF16、FP8、SGLang、TensorRT-LLM 的固定批次及原有官方 BF16 動態重播。需要事先提供 VL、SG、TRT 各自的 Python 絕對路徑及相容的 CUDA、MPI 與動態函式庫環境，參見[原始方法](experiments/recoverable_kv/FLAGSHIP.md#reproduce)。此選項不會自動安裝框架。若環境未備妥，請使用預設指令。歷史數據不會代填本次空白欄位。
