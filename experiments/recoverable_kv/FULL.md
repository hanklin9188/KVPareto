# 完整維度混合精度 KV 與 CUDA Graph

本輪將 [PG-19 消融](PRIORITIES.md) 的完整維度 V 接入 nano-vLLM 的原生串流推論。使用單卡 RTX 4080 SUPER，Qwen3-0.6B、BF16 權重、TP=1、每頁 256 tokens。BF16 對照同樣開啟 CUDA Graph。所有設定與紀錄在 [results/full](results/full)，[核對程式](report_full.py) 只需 Python 標準函式庫。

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

替換目錄名稱即可切換方案。省略全域 metric_bits。max_model_len 必須為 256 的倍數，保護 3 個額外近期頁的配置至少需要 1536。沿用原生排程器與固定槽位，串流模式停用 prefix 共用，請求長度含 decode 寫入不得超過配置。預設 BF16 路徑維持原樣。

## 變更與實驗設計

- [封頁](../../nanovllm/recoverable/stream.py)直接讀取 prefill QKV，或在跨頁時從環形緩衝區讀取舊頁。保留首頁、當頁和每層指定的額外近期頁。歷史 K 在 RoPE 後依頁、head、通道量化。完整維度 V 依 token、head 量化。對稱量化使用 FP32 scale，INT4 範圍 ±7，相鄰兩個通道打包成一個 byte。
- [讀取](../../nanovllm/recoverable/kernels.py)在 Triton attention 內解碼為 BF16，以 Tensor Core 做矩陣乘法，合併各頁 softmax。完整維度路徑跳過均值、投影矩陣與低秩重建。量化降低讀取量，乘法使用 BF16。Graph 位址與拓撲固定，線上無須動態求解配置。
- direct 沿用原先 8 層做完整維度 V INT4、K BF16。direct_k 另將其中 7 層 K 改成 INT8，1 層 K 改成 INT4。recent 在 direct_k 的 8 層各延遲 3 頁封存。其餘 20 層都保留原生 BF16。
- [離線校準](mixed_calibrate.py)沿用 WikiText-2 validation 第二段 8192 tokens 最後 128 個 query。每層比較 1 個原生 BF16、27 個低秩、16 個完整維度和 6 個延遲封存的低秩候選，共 1,400 筆。以一層的 batch 4、8K reader GPU 時間代表同配置的所有層。預熱 250 次，60 次 CUDA events 中位數，每輪計時前清寫 128 MiB。容量含 packed cache、encoder 與 reader 工作區。預測限制只適用於校準形狀，不保證整體服務延遲。
- [配置器](full_search.py)用 MILP 最小化各層的相對誤差之和。adaptive 取 Metric Head 與輸出投影誤差的較大者，metric_full 只用 Metric Head，projected 只用輸出投影誤差。這三組上限均為 BF16 容量 82%、reader 時間 87.5%。compact 使用前述較大值及 60%、78% 的上限。這些上限是本次指定的工程目標。Metric Head 的形式見 [MIXED.md](MIXED.md)。
- 四個求解結果都選擇完整維度。adaptive 有 16 層 V INT8，其餘 12 層維持 BF16。compact 有 25 層 V INT8、2 層 V INT4、1 層 BF16。這幾組配置的 codec.safetensors 是空的合法容器，部署不需要訓練權重。低秩與補讀仍由原有選項支援。

## 測量定義

1. PPL 用 [causal teacher forcing](corpus_eval.py) 模擬頁面封存，量化後還原到 BF16 做 attention。完整 WikiText-2 raw test 共 299,077 個預測，C4 前 65,536 個預測，兩者每 4096 tokens 重置。PG-19 test 首 8 本各取最多 16,385 tokens，共 121,366 個預測，逐書重置。按 token 數加權計算。PG-19 樣本曾用於前一輪研究選題，配置校準僅用 validation。
2. 原生 serving 用 [LLM.generate](serve_bench.py)，每請求輸入 N−128 tokens，固定輸出 128 tokens，關閉 prefix 命中。每配置獨立程序，第一輪暖機，後三輪取各指標中位數。TTFT 從呼叫到第一步返回，含 prompt 排程及 prefill。Pack 為壓縮層封頁 CUDA events 總和。TPOT 為後續 127 步平均時間，P95 為每輪這 127 個間隔的第 121 小值。Total 包含排程、prefill、decode 及輸出整理，排除模型載入、編譯和 graph capture。只反映單機同步批次。
3. KV MiB 為配置長度及 batch 對應的快取、量化參數與 metadata，Scratch 為額外 reader 工作區。BF16 引擎會依可用顯存預留更大的區塊池。表中列出該工作負載所需的 BF16 區塊，與完整模型的顯存峰值意義不同。原始檔另列 PyTorch peak_allocated。固定 3584 MiB KV 加 reader 預算，8K BF16 可放 4 條，compact 測 6 條。此上限排除模型和 prefill 暫存。
4. Native PPL、KL 與 Top-1 在[原生引擎](serve_quality.py)以同一批 WikiText token 強制給定後續答案，每次 4×128 個預測。KL 為 BF16 到候選的平均 KL，Top-1 為相對 BF16 的 argmax 一致率。這些分數和語料 PPL 的輸入與推論流程不同。
5. [長文生成](long_eval.py)沿用同一組 prompt hashes、batch 1、貪婪解碼，最後 16 個 prompt tokens 走 decode，再產生 32 tokens。LongBench 每項 24 題，前兩項為 F1×100，第三項為數字匹配分數×100。另測 3 段文本、3 種長度、5 種插入深度的 45 題六位密碼。都是小樣本，單題會明顯改變結果。

## 數據

先列出獨立複驗，再列出原語料、原生速度與長文測試。複驗使用 PG-19 test 第 24–39 筆，16 本書最多各 16,385 tokens，共 249,291 個預測。與首組及早期消融的資料沒有交集。表中 Books with higher PPL 為逐書 PPL 比 BF16 高的本數。主語料表 PG-19 只有首組 8 本。

| PG-19 (24–39) | PPL | Δ vs BF16 (%) | Books with higher PPL /16 |
|---|---:|---:|---:|
| dense | 26.3513 | +0.0000 | 0 |
| adaptive | 26.3527 | +0.0053 | 10 |
| projected | 26.3555 | +0.0161 | 10 |
| metric_full | 26.3546 | +0.0126 | 11 |
| compact | 26.3565 | +0.0197 | 9 |

| Mode | WikiText-2 | C4 | PG-19 |
|---|---:|---:|---:|
| dense | 19.1674 | 30.3585 | 33.0720 |
| direct | 19.1705 | 30.3535 | 33.0990 |
| direct_k | 19.1741 | 30.3512 | 33.1105 |
| recent | 19.1682 | 30.3644 | 33.0656 |
| adaptive | 19.1679 | 30.3537 | 33.0640 |
| projected | 19.1658 | 30.3612 | 33.0607 |
| metric_full | 19.1686 | 30.3564 | 33.0650 |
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

段落檢索有代價。與 BF16 逐題比較，compact 在索引 3、15 由滿分降至 0、1/3，另 22 題不變。adaptive 和 direct_k 在索引 14、15 由滿分降到 1/2、1/3。四種方法在密碼測試都只答對同樣 6 題，基準本身偏低。對文件定位有硬性要求時應保留 BF16，並擴大配對檢索驗證後再部署。

### 逐書配對分析

使用 [book_intervals.py](book_intervals.py) 對上述 16 本書有放回重抽 10,000 次，每次兩個方案使用相同書目，以總 NLL 和總 token 數重算相對差異。下列百分位區間用來觀察樣本敏感性，無法涵蓋模型、資料集與 GPU 的差異。

| 方案 | 對照 | PPL 相對差 | 2.5% 分位 | 97.5% 分位 |
|---|---|---:|---:|---:|
| adaptive | dense | +0.0053% | -0.0313% | +0.0443% |
| compact | dense | +0.0197% | -0.0146% | +0.0552% |
| adaptive | projected | -0.0108% | -0.0435% | +0.0206% |
| metric_full | projected | -0.0035% | -0.0262% | +0.0224% |

相同預算下，加入 Metric Head 的 adaptive 在新樣本比 projected 低 0.0108%，區間跨過零。這次沒有足夠證據將品質增益歸因於 Metric Head。完整維度的候選、量化與延遲封頁都可以獨立使用。

8K 的 direct 和 direct_k 雖然節省空間，但整體吞吐都低於 BF16。compact 在 8K 和 16K 的三輪吞吐範圍為 313.94–319.31 和 147.99–150.54 tok/s，對照為 282.29–283.83 和 131.24–131.89 tok/s。主要改善來自 decode，首次輸出延遲分別增加 0.58% 與 1.25%。所有配置分開執行，未控制時脈，三次重測仍不足以量化長時間的波動。

## 驗證與限制

- [12 組完整維度對照](results/full/test_full.txt)使用原生 CUDA Graph 比較獨立的 PyTorch 解碼結果，測試 slot 重排、重用、零值、換頁與環形緩衝區。容差為 atol 0.004、rtol 0.025。另有 [25 組既有低秩測試](results/full/test_stream.txt)。
- [Continuous batching](results/full/continuous_direct_k.json) 使用 direct_k、2 slots、5 個長度不同的請求、共 313 個強制輸出 tokens。測試到達、等待、釋放、重新排序和跨頁。序列逐一處理與線上排程的中位數分別為 279.16、300.21 tok/s，僅 3 輪且時間範圍重疊。固定相同 prefill 分組時 Top-1 全部一致。改成聯合 prefill 後一條請求的一致率為 97.04%，其餘為 100%。這是排程回歸測試，無法外推線上服務的延遲分布。
- 加速取決於長度、並行數、GPU 和輸出長度。固定容量的 6 條測試與 4 條測試包含不同請求量。短 prompt、不同 GPU、多卡、更大模型及線上 SLA 仍未驗證。

## 重現

在 experiments/recoverable_kv 目錄中執行。可直接用前兩條命令核對附帶結果。重新跑 GPU 實驗需要與 [MIXED.md](MIXED.md) 相同的環境、模型及資料。腳本將下載 [固定版本](results/full/sources.json) 的評估資料並寫入 OUT。原始資料與模型未上傳。語料 BF16 和長文 BF16 使用先前相同設定的 [對照](results/mixed)，原生速度和 forced-token KL 的 BF16 本輪重測。

```bash
python report_full.py results/full
python book_intervals.py results/full/full_pg.json
export MODEL=/path/to/Qwen3-0.6B
export DATA=/path/to/wikitext-2-raw-v1
export OUT=../../artifacts/full-replay
bash run_full.sh
```

重做配置搜尋可直接執行下列前三條指令，輸出寫入指定目錄。若要重新量測候選與重跑所有測試，依 [KL_SERVING.md](KL_SERVING.md) 先準備 OUT 同層的 kl/fit.pt 與 kl/metric_geo.pt，再執行最後一條。GPU 計時波動可能改變配置，請使用獨立的 OUT 保存新結果。

```bash
mkdir -p "$OUT"
cp results/full/candidates.json "$OUT/"
python full_search.py "$OUT"
RECALIBRATE=1 SOLVER_PYTHON=python bash run_full.sh
```
