# 依層選擇 K 精度、V 精度與 Rank

RTX 4080 SUPER 單卡，Qwen3-0.6B BF16。模型權重不變。以 WikiText-2 raw validation 校準，評估資料獨立。完整 WikiText-2 test 的混合 K/V PPL 與 BF16 相差約 +0.055%，但 PG-19 八本書的開頭全部出現 PPL 上升，合計 +3.11%。長文本使用者應留意這個取捨。

## 直接執行

從 repo 根目錄安裝此專案後執行。需要同款本機模型。隨附 [主配置與參數](results/mixed/checkpoint) 及 [只用 Metric Head 的配置與參數](results/mixed/metric)，不需要另做訓練。

```python
from nanovllm import LLM, SamplingParams

engine = LLM("/path/to/Qwen3-0.6B",
             metric_cache="experiments/recoverable_kv/results/mixed/checkpoint",
             metric_stream=True, max_model_len=8192,
             max_num_seqs=4, max_num_batched_tokens=32768)
out = engine.generate(["請解釋 attention 的作用。"], SamplingParams(max_tokens=128))
```

位寬由配置載入，請省略全域 metric_bits。沿用[串流模式限制](QUANT.md)，TP=1、CUDA Graph、256-token 頁、無 prefix 共用。短於 513 個位置的請求不會讀取已壓縮頁。K 在 RoPE 之後編碼，保留完整維度。首尾頁以 BF16 保留，進入新頁前封存前一頁。每個封存頁、每個 KV head、每個 K 通道有自己的 FP32 scale。INT8 和 INT4 分別使用對稱範圍 ±127 和 ±7，INT4 的相鄰兩個通道共用一個 byte。基礎 attention 和補讀都在 Triton 內解碼。V 仍以低秩碼儲存。BF16 層保留原生 FlashAttention。

## 配置演算法

1. 從 [KL 校準](KL_SERVING.md) 載入凍結基底、係數與 per-head encoder/decoder。取 validation 第二段 8192 tokens 的最後 128 個 query。每層比較完整 BF16 與 27 種組合。K 位寬、V 係數位寬各為 4、8、16，V rank 為 16、32、64。共 28 × 28 = 784 筆[候選數據](results/mixed/candidates.json)。完整層的 K、V 皆保留 BF16。此次配置器在壓縮層使用固定 rank，補讀預算為零，既有串流 reader 仍支援補讀。
2. [校準](mixed_calibrate.py) 將候選 K 帶入 causal softmax，再以候選 V 求輸出。令 e 為相對 dense 的 attention 輸出差，使用原有 D(q,e) = s²[Σ ((Wq)ₖ (Bᵀe)ₖ)² + ε‖e‖²]。每層成本是 ΣD(q,e)/ΣD(q,y) 和 Σ‖Wₒe‖²/Σ‖Wₒy‖² 兩者較大值，y 是 dense 輸出。Metric Head 影響離線位寬選擇，線上量化 scale 使用通道最大絕對值。這是逐層近似，沒有全模型誤差保證。
3. 每種候選在 batch 4、8K 量測一次代表性層的 reader 成本，沿用至所有層。編譯後先重播 250 輪，再以 CUDA events 量 60 輪中位數，每次先寫入 128 MiB 暫存以降低 L2 命中的影響。使用 [SciPy MILP](mixed_plan.py) 每層選一種配置，以總成本最小化，限制總容量及 reader 時間為 dense 的 82% 及 87.5%。這是手動指定的工程預算。選定配置估計使用 81.91% 容量及 86.14% reader 時間。後者不含換頁、整個模型或服務排程。
4. [主配置](results/mixed/allocation.json) 的 8 個壓縮層均選 rank 64。其他 20 層完整保留。消融時單用 Wₒ 誤差得到相同主配置，故無法把這一組收益歸因於動態度量。單獨使用 D 的配置有 8 個層的決策改變，壓縮 9 層。[額外預算掃描](results/mixed/frontier.json) 在 75% 容量及 84% reader 時間限制下選出 9 個 rank 64 與 1 個 rank 32 層。這些額外預算只做離線求解。

| 層編號，從 0 開始 | K | V 低秩碼 | rank |
|---|---|---|---:|
| 0、5、7、10、15 | INT8 | INT4 | 64 |
| 1、2 | INT8 | INT8 | 64 |
| 27 | INT4 | INT4 | 64 |
| 其餘 20 層 | BF16 | BF16 完整 V | 128 |

## 語料 PPL

| 評測 | 預測位置 | dense | 只壓 V | 混合 K/V | 單用 D 選配置 |
|---|---:|---:|---:|---:|---:|
| 完整 WikiText-2 raw test | 299,077 | 19.1674 | 19.1750 | 19.1780 | 19.1667 |
| C4 English validation 抽樣 | 65,536 | 30.3585 | 30.4518 | 30.4640 | 30.4524 |
| PG-19 test 抽樣 | 121,366 | 33.0720 | 34.0881 | 34.1018 | 34.0940 |

[逐頁 teacher forcing](corpus_eval.py) 使用凍結的 Hugging Face 模型與 causal FlashAttention。只壓 V 控制組沿用主配置的 V 和 rank，將 K 改成 BF16。每個 query tile 僅讀取已結束的壓縮歷史頁，當頁與首頁保留 BF16。用張量重建歷史 K/V，再平行計算整頁 query。這能涵蓋完整 test，但運算次序不同於原生 Triton 逐 token replay，兩者分開報告。一般一次性 prefill 不會測到壓縮歷史造成的偏差。

WikiText-2 將所有 test 行含空行以兩個換行字元串接，不加 BOS，包含最後不滿視窗的尾段。C4 取第一個英文 validation shard 的開頭，以兩個換行分隔文件，取 65,537 tokens。兩者用 4096 個預測位置一段，邊界共用一個輸入 token，跨段清空歷史。PG-19 取 test 檔案順序前 8 本，各最多 16,385 tokens，不跨書，其中一本只有 6,678 個預測位置。PPL 為所有位置 NLL 總和除以位置數再取 exp。PG-19 從只壓 V 改為混合 K/V 增加 0.0137，主要落差在只壓 V 時已出現。

## 長文本與推理測試

| 項目 | 數量 | dense | 只壓 V | 混合 K/V |
|---|---:|---:|---:|---:|
| LongBench HotpotQA F1 | 24 | 16.42 | 13.12 | 13.08 |
| LongBench MultiFieldQA-en F1 | 24 | 32.26 | 32.26 | 32.03 |
| LongBench Passage Retrieval-en | 24 | 71.53 | 68.06 | 70.14 |
| Needle 2,048 | 15 | 6/15 | 6/15 | 6/15 |
| Needle 8,192 | 15 | 0/15 | 3/15 | 3/15 |
| Needle 16,352 | 15 | 0/15 | 1/15 | 1/15 |

[原生解碼](long_eval.py) 使用 Qwen3 chat template，關閉 thinking，最後 16 個 prompt tokens 強制逐步輸入，確保第一個答案 token 也讀取壓縮 KV。greedy 生成至多 32 tokens，取第一行。LongBench v1 各取檔案順序中前 24 個套用模板後長度在 600 至 16,352 的例子。自訂短答提示，兩個 QA 任務取英文標準化詞袋 F1 的最佳參考答案，檢索取輸出數字中答對的比例。表列為百分制，屬子集實驗，沒有官方全套排名意義。

Needle 是合成測試，使用 PG-19 第 9 至 11 本書，每種長度與 10%、30%、50%、70%、90% 插入深度各 3 個案例，固定種子生成六位數暗碼，要求第一行完整相符。混合版共 10/45，與只壓 V 相同。樣本很少，尤其長文本的絕對正確率很低。

[HellaSwag](hellaswag.py) 完整 validation 10,042 題，零樣本，對四個選項分別加總條件 log 機率。原始正確率 37.57%（3773 題），除以選項字元數後為 47.24%（4744 題）。最長題目含選項 148 tokens，沒有封存頁。只跑一次 BF16 作為短文本基準，沒有推論 K 量化對短題有額外增益。

## 原生 nano-vLLM 比較

| 方法 | KV MiB | 打包 ms | decode tok/s | generate tok/s | 512 位置 PPL | KL | top-1 一致率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 完整 BF16 | 3584.00 | 0 | 448.43 | 278.47 | 16.6579 | 0 | 100% |
| 只壓 V | 3187.03 | 2.63 | 473.33 | 288.75 | 16.6664 | 0.002133 | 98.05% |
| 混合 K/V | 2935.78 | 2.22 | 467.79 | 286.32 | 16.6786 | 0.002096 | 97.46% |

相對完整 BF16，混合版節省 18.09% KV，decode 吞吐多 4.32%，generate 多 2.82%。相對相同 V 配置，K 量化額外節省 251.25 MiB（7.88%），generate 低 0.84%。只有三輪暖機後測量，差距小，不足以證明穩定的速度優勢。

[serve_bench.py](serve_bench.py) 使用 8K 視窗、batch 4、每筆輸入 8064 個 token、生成 128 步，捨棄第一次後取三輪中位數。generate 包含 prefill、打包、排程、取樣和文字解碼，初始化、首次編譯、capture 及輸入分詞另計。KV 是同長度邏輯容量，含 BF16 首尾頁、壓縮碼、scale、解碼器與索引，不含模型、encoder、工作區、graph 或多預留的 pool。原生品質另用每筆 8065 個 prompt tokens、128 個 teacher-forced 目標。第一個位置是完整 prefill，其餘走原生 graph。KL 自 dense 指向候選。這裡的 PPL 只用 512 個位置。

[test_stream.py](test_stream.py) 包含 25 組測試，涵蓋 K 和 V 的實體打包、反量化、跨頁、重排與補讀。比對 PyTorch 重建 attention，輸出容許 atol 0.003、rtol 0.02，整數量化取整容許差一級。

[連續批次](results/mixed/continuous_mixed.json) 也用主配置跑過五筆合成請求。控制 prefill 批次形狀後，與逐筆執行的 top-1 全部一致。改變 prefill 批次形狀時，長請求的一致率為 97.04%，其他四筆皆為 100%。

## 重現

[原始資料索引](results/mixed/sources.json) 含固定 revision 和 SHA256。[測量結果](results/mixed) 保留文本雜湊、每段 NLL、任務得分、實際時間和校準表。未上傳原始語料、模型或 teacher logits。

從 repo 根目錄安裝專案與 GPU 依賴，另需 PyArrow、requests。使用本機 Qwen3-0.6B 與 WikiText-2 raw Arrow 檔案。標準函式庫可直接重算報表。

```bash
cd experiments/recoverable_kv
python report_mixed.py results/mixed
export MODEL=/path/to/Qwen3-0.6B
export DATA=/path/to/wikitext-2-raw-v1
export OUT=../../artifacts/mixed
bash run_mixed.sh
```

預設使用已發布的兩組參數，會更新 OUT 下的同名檔案。若要重新校準，先依 [KL_SERVING.md](KL_SERVING.md) 在 OUT 同層建立 kl/fit.pt 和 kl/metric_geo.pt，準備含 scipy.optimize.milp 的 Python，再執行下方命令。GPU 延遲重新量測後可能產生不同配置。

```bash
RECALIBRATE=1 SOLVER_PYTHON=python bash run_mixed.sh
```

也可只用現成的候選表重算預算。使用新目錄以免覆蓋原配置。以下例子限制容量 75%、reader 時間 84%，並使用先前校準的完整 KL 參數匯出相應 encoder/decoder。

```bash
mkdir -p ../../artifacts/alternate
cp results/mixed/candidates.json ../../artifacts/alternate/
python mixed_plan.py ../../artifacts/alternate --capacity 0.75 --latency 0.84
python export_stream.py ../../artifacts/kl ../../artifacts/alternate/checkpoint ../../artifacts/alternate/allocation.json
```
