# 完整維度混合精度 KV 與 CUDA Graph

[KVPareto](../../README.md) · [繁體中文首頁](../../README.zh-TW.md) · [研究索引](README.md)

完整維度 V 已接入 nano-vLLM 的原生串流推論。使用單卡 RTX 4080 SUPER，Qwen3-0.6B、BF16 權重、TP=1、每頁 256 tokens。BF16 對照同樣開啟 CUDA Graph。所有設定與紀錄在 [results/full](results/full)，[核對程式](report_full.py) 只需 Python 標準函式庫。

## 如何使用

從專案根目錄安裝套件後，提供本機模型路徑。

```python
from nanovllm import LLM, SamplingParams

engine = LLM(
    "/path/to/Qwen3-0.6B",
    metric_cache="experiments/recoverable_kv/results/full/compact",
    metric_stream=True,
    max_num_seqs=4,
    max_model_len=8192,
    max_num_batched_tokens=32768,
)
outputs = engine.generate(["Summarize the following document.\n" + "Example text. " * 500],
                          SamplingParams(max_tokens=128))
```

替換目錄名稱即可切換方案。max_model_len 必須為 256 的倍數，保護 3 個額外近期頁的配置至少需要 1536。沿用原生排程器與固定槽位，串流模式停用 prefix 共用，請求長度含 decode 寫入不得超過配置。預設 BF16 路徑維持原樣。

## 變更與實驗設計

- [封頁](../../nanovllm/recoverable/stream.py)直接讀取 prefill QKV，或在跨頁時從環形緩衝區讀取舊頁。保留首頁、當頁和每層指定的額外近期頁。歷史 K 在 RoPE 後依頁、head、通道量化。完整維度 V 依 token、head 量化。對稱量化使用 FP32 scale，INT4 範圍 ±7，相鄰兩個通道打包成一個 byte。
- [讀取](../../nanovllm/recoverable/kernels.py)在 Triton attention 內解碼為 BF16，以 Tensor Core 做矩陣乘法，合併各頁 softmax。量化降低讀取量，乘法使用 BF16。Graph 位址與拓撲固定，線上無須動態求解配置。
- direct 沿用原先 8 層做完整維度 V INT4、K BF16。direct_k 另將其中 7 層 K 改成 INT8，1 層 K 改成 INT4。recent 在 direct_k 的 8 層各延遲 3 頁封存。其餘 20 層都保留原生 BF16。
- [離線校準](mixed_calibrate.py)採用 WikiText-2 validation 第二段 8192 tokens 的最後 128 個 query。每層比較原生 BF16 與 16 種完整維度配置。K、V 各選 BF16、INT8 或 INT4，量化層可額外保留 0 或 3 頁。以一層 batch 4、8K 的讀取時間代表同配置的所有層。預熱 250 次後取 60 次 CUDA events 中位數。
- [配置器](mixed_plan.py)用 MILP 在容量和讀取時間限制下最小化各層輸出投影的相對平方誤差。另可選用 [檢索風險限制](PREDICTIVE.md)。
- 此處為版本 `87070b0` 的實測快照。Compact 和 Adaptive 使用當時保存的配置，重播只需 allocation.json。新求解器的評分方式已變更，重新搜尋可能選出不同配置。移除閒置緩衝區後，以原始容量估計作為重播上限。

## 測量定義

1. PPL 用 [causal teacher forcing](corpus_eval.py) 模擬頁面封存，量化後還原到 BF16 做 attention。完整 WikiText-2 raw test 共 299,077 個預測，C4 前 65,536 個預測，兩者每 4096 tokens 重置。PG-19 test 首 8 本各取最多 16,385 tokens，共 121,366 個預測，逐書重置。按 token 數加權計算。PG-19 樣本曾用於前一輪研究選題，配置校準僅用 validation。
2. 原生 serving 用 [LLM.generate](serve_bench.py)，每請求輸入 N−128 tokens，固定輸出 128 tokens，關閉 prefix 命中。每配置獨立程序，第一輪暖機，後三輪取各指標中位數。TTFT 從呼叫到第一步返回，含 prompt 排程及 prefill。Pack 為壓縮層封頁 CUDA events 總和。TPOT 為後續 127 步平均時間，P95 為每輪這 127 個間隔的第 121 小值。Total 包含排程、prefill、decode 及輸出整理，排除模型載入、編譯和 graph capture。只反映單機同步批次。
3. KV MiB 為配置長度及 batch 對應的快取、量化參數與 metadata，Scratch 為額外 reader 工作區。BF16 引擎會依可用顯存預留更大的區塊池。表中列出該工作負載所需的 BF16 區塊，與完整模型的顯存峰值意義不同。原始檔另列 PyTorch peak_allocated。固定 3584 MiB KV 加 reader 預算，8K BF16 可放 4 條，compact 測 6 條。此上限排除模型和 prefill 暫存。
4. Native PPL、KL 與 Top-1 在[原生引擎](serve_quality.py)以同一批 WikiText token 強制給定後續答案，每次 4×128 個預測。KL 為 BF16 到候選的平均 KL，Top-1 為相對 BF16 的 argmax 一致率。這些分數和語料 PPL 的輸入與推論流程不同。
5. [長文生成](long_eval.py)沿用同一組 prompt hashes、batch 1、貪婪解碼，最後 16 個 prompt tokens 走 decode，再產生 32 tokens。LongBench 每項 24 題，前兩項為 F1×100，第三項為數字匹配分數×100。另測 3 段文本、3 種長度、5 種插入深度的 45 題六位密碼。都是小樣本，單題會明顯改變結果。

## 數據

| PG-19 (24–39) | PPL | Δ vs BF16 (%) | Books with higher PPL /16 |
|---|---:|---:|---:|
| dense | 26.3513 | +0.0000 | 0 |
| adaptive | 26.3527 | +0.0053 | 10 |
| projected | 26.3555 | +0.0161 | 10 |
| compact | 26.3565 | +0.0197 | 9 |

| Mode | WikiText-2 | C4 | PG-19 |
|---|---:|---:|---:|
| dense | 19.1674 | 30.3585 | 33.0720 |
| direct | 19.1705 | 30.3535 | 33.0990 |
| direct_k | 19.1741 | 30.3512 | 33.1105 |
| recent | 19.1682 | 30.3644 | 33.0656 |
| adaptive | 19.1679 | 30.3537 | 33.0640 |
| projected | 19.1658 | 30.3612 | 33.0607 |
| compact | 19.1698 | 30.3519 | 33.0601 |

| Mode | N | B | KV MiB | Scratch MiB | TTFT ms | Pack ms | TPOT ms | P95 ms | Decode tok/s | Total tok/s | Native PPL | KL | Top-1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 8192 | 4 | 3584.00 | 0.00 | 689.98 | 0.00 | 8.80 | 8.94 | 454.80 | 283.39 | 16.6579 | 0.000000 | 100.00 |
| direct_k | 8192 | 4 | 2980.41 | 8.44 | 692.30 | 2.54 | 8.85 | 9.15 | 452.13 | 281.83 | 16.6529 | 0.001156 | 98.44 |
| adaptive | 8192 | 4 | 2920.75 | 16.88 | 693.12 | 5.69 | 8.21 | 8.64 | 487.16 | 294.89 | 16.6696 | 0.001024 | 98.63 |
| compact | 8192 | 4 | 2121.42 | 28.49 | 693.96 | 9.41 | 7.33 | 7.50 | 545.66 | 315.03 | 16.6138 | 0.001409 | 98.83 |
| direct | 8192 | 4 | 3231.66 | 8.44 | 693.91 | 2.71 | 8.89 | 9.16 | 449.79 | 280.95 | 16.6636 | 0.001242 | 99.02 |
| recent | 8192 | 4 | 3040.78 | 8.44 | 698.02 | 2.52 | 8.88 | 9.53 | 450.59 | 280.39 | 16.6334 | 0.001281 | 98.63 |
| compact | 8192 | 6 | 3182.13 | 42.73 | 1041.90 | 13.88 | 9.07 | 9.72 | 661.86 | 350.14 | — | — | — |
| dense | 16384 | 4 | 7168.00 | 0.00 | 2013.57 | 0.00 | 14.79 | 15.10 | 270.46 | 131.63 | 20.7709 | 0.000000 | 100.00 |
| direct_k | 16384 | 4 | 5920.56 | 16.63 | 2040.22 | 4.76 | 14.51 | 15.08 | 275.71 | 132.08 | 20.7072 | 0.001026 | 98.63 |
| adaptive | 16384 | 4 | 5725.56 | 33.26 | 2029.29 | 11.46 | 12.90 | 13.22 | 310.03 | 139.58 | 20.7656 | 0.001027 | 98.63 |
| compact | 16384 | 4 | 4112.45 | 56.12 | 2038.79 | 18.31 | 10.72 | 11.08 | 372.98 | 149.65 | 20.7496 | 0.001249 | 97.66 |

| Mode | HotpotQA | MultiFieldQA-en | Passage retrieval | Needle /45 |
|---|---:|---:|---:|---:|
| dense | 16.42 | 32.26 | 71.53 | 6 |
| direct_k | 16.42 | 32.44 | 66.67 | 6 |
| adaptive | 16.42 | 32.26 | 66.67 | 6 |
| compact | 16.45 | 32.26 | 64.58 | 6 |

## 驗證與限制

- [12 組完整維度對照](results/full/test_full.txt)使用原生 CUDA Graph 比較獨立的 PyTorch 解碼結果，測試 slot 重排、重用、零值、換頁與環形緩衝區。容差為 atol 0.004、rtol 0.025。
- [Continuous batching](results/full/continuous_direct_k.json) 使用 direct_k、2 slots、5 個長度不同的請求、共 313 個強制輸出 tokens。測試到達、等待、釋放、重新排序和跨頁。序列逐一處理與線上排程的中位數分別為 279.16、300.21 tok/s，僅 3 輪且時間範圍重疊。固定相同 prefill 分組時 Top-1 全部一致。改成聯合 prefill 後一條請求的一致率為 97.04%，其餘為 100%。這是排程回歸測試，無法外推線上服務的延遲分布。
- 加速取決於長度、並行數、GPU 和輸出長度。固定容量的 6 條測試與 4 條測試包含不同請求量。短 prompt、不同 GPU、多卡、更大模型及線上 SLA 仍未驗證。

## 重現

在 experiments/recoverable_kv 內執行。前兩行核對已發布結果。GPU 重跑需要安裝本專案、FlashAttention、Transformers、PyArrow、requests，以及本機模型和 WikiText-2 raw Arrow 檔案。其餘資料由腳本下載並核對 SHA-256。

```bash
python report_full.py results/full
python book_intervals.py results/full/full_pg.json
export MODEL=/path/to/Qwen3-0.6B
export DATA=/path/to/wikitext-2-raw-v1
bash run_full.sh
```

使用新目錄校準自己的 GPU。求解需要 NumPy 與支援 milp 的 SciPy。

```bash
export PYTHONPATH="$(cd ../.. && pwd):$PYTHONPATH"
OUT=../../artifacts/projection
python mixed_calibrate.py "$MODEL" "$DATA" "$OUT"
python mixed_plan.py "$OUT" --capacity 0.60 --latency 0.78
python export_stream.py "$OUT/projected" "$OUT/projected.json"
```
