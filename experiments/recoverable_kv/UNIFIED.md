# QC7 逐層排程

[Nsight GPU 時間分析](NSIGHT.md) · [逐 token 時間戳](results/unified_execution) · [完整摘要](results/unified_execution/summary.json) · [品質實驗](results/unified_execution/unified_quality.json) · [重現腳本](unified_runs.sh) · [上一輪排程](INTERLEAVE.md)

**需要把停頓控制在 100 ms 內時，選 4,032 tokens × 14 層。** 每輪 24 條中有 6 條同時通過首 token 與間隔限制，吞吐 345.80 tok/s。對照上一輪 2,016-token 排程，吞吐增加 2.89%，達標速率從 0.547 提升至 0.675 請求/s。對照原版 QC7，吞吐下降 19.91%，首 token P95 增加約 1.78 秒。

**同輪對照的改善較小。** 兩種切法都讓每條 prompt 提供四次 decode 機會。4,032 × 14 的吞吐比 2,016 × 28 高 0.99%，三輪最差停頓從 93.81 降至 83.63 ms，兩者均有 6 條請求達標。三輪不足以證明吞吐有穩定差異。

![混合執行架構與實測比較](../../assets/research/unified.svg)

## 在同一張 GPU 上能服務多少請求？

RTX 4080 SUPER 16 GB、Qwen3-0.6B、QC7。24 條請求同時抵達，各有 8,064 個輸入與 128 個輸出 token。把首 token 在 1.5 秒內到達、後續 127 個間隔全部不超過 100 ms 的請求計為達標。每輪 goodput 等於達標數除以整批秒數。

| 配置 | tok/s ↑ | 首 token P95 秒 ↓ | 最長間隔 ms ↓ | 最差停頓 ms ↓ | 達標數 | goodput 請求/s ↑ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 QC7 | 431.77 | 4.140 | 3867.17 | 3899.51 | 0 | 0.000 | 100.00% |
| 上一輪 2,016 | 336.08 | 6.177 | 90.77 | 91.60 | 5 | 0.547 | 100.00% |
| 2,016 × 28 | 342.41 | 6.016 | 88.12 | 93.81 | 6 | 0.669 | 100.00% |
| **4,032 × 14** | 345.80 | 5.923 | 80.97 | 83.63 | 6 | 0.675 | 100.00% |

每個配置先暖機一次，再計時三次。各欄分別取中位數，最差停頓取三輪最大值。首兩列引用[前一輪原始時間戳](results/interleave)。本輪每次處理一個 prompt 的一段，原版 QC7 每次處理兩個。兩輪的 Python 執行路徑與非最終段採樣成本不同，跨輪差距不能全歸因於切點選擇。

**首 token 的限制。** 24 條請求全部在 1.5 秒內收到首 token，至少需要 193,536 / 1.5 = 129,024 input tok/s。[獨立 prefill 測試](results/unified_execution/prefill.json)每次處理一條或兩條時，中位數為 46,342 和 46,593 input tok/s，最佳單次 46,829，距需求約 2.76 倍。計時包含 QC7 打包、排程與第一個 token 採樣，沒有後續 decode。這只代表本次兩種實作的觀測值。全部達標與 P95 達標也有不同的要求。

## 如何切分工作

[執行器](unified_engine.py)把 prompt 的 BF16 hidden state 與 residual 留在原來的 GPU tensor。切到指定層時，已完成 prefill 的請求先用獨立的 24-slot CUDA Graph 各生成一個 token，再接著跑下一層。尚未完成的 slot 長度為零，直到最後一層的最後一段完成才加入 decode。每層在收齊整個 prompt 後封存一次 QC7 頁面。

[選擇器](unified_report.py)會排除三輪最差停頓超過 100 ms、PyTorch 配置峰值超過 14 GiB、平均 KL 超過 0.002、PPL 增幅超過 0.5% 或 Top-1 低於 99.9% 的方案，再比較中位 goodput。兩者皆不合格時，串流介面會回報無可用配置。完整消融與未通過的方案可從[先前版本](https://github.com/hanklin9188/KVPareto/tree/aff8fb114bdaf0ef3093b91ecc1e09b24ef48686/experiments/recoverable_kv)查閱。

## 品質與限制

[品質檢查](unified_quality.py)以原版雙請求 QC7 為參考，強制餵入相同後續 token。兩種切法在 WikiText-2 test 的 3,072 個位置都得到 PPL 20.18866、平均 KL 約 1.17 × 10⁻¹⁰，Top-1 全部一致。此結果僅適用於這批位置，未涵蓋完整測試集或自由生成。

常駐壓縮頁配置沿用 QC7。研究執行器另為一條進行中的 prompt 預留 882 MiB BF16 前綴空間。計時從 GPU 上已有 token IDs 開始，包含切分、打包、採樣、CPU 收到輸出及最後的 decode，排除載入、編譯暖機、圖捕獲、離線決策建表和網路傳輸。時間戳記錄每個輸出批次回到主機的時間。三輪在同一程序內重複，各組實驗分程序執行。

## 重現及使用

在本目錄依[前一輪環境說明](INTERLEAVE.md)設定 MODEL、DATA、GPU 與全新的 OUT。可指定 QC 指向既有 QC31 的 geometry.pt 與 decision.json 所在目錄。腳本會建立 QC7 佈局，已完成的試次會沿用。更換硬體、程式或資料時請換新的 OUT。

```bash
export PYTHONPATH=../..:.
bash unified_runs.sh
UNIFIED_SMOKE=1 "$GPU" -m unittest test_unified test_interleave
python unified_report.py && python unified_plot.py
```

最後一行從倉庫內已發表的資料重建摘要和 SVG。使用本機結果時執行 `python unified_report.py "$OUT"`。需安裝 Matplotlib 和本專案的 CUDA 推論依賴，並設定 `PYTHONPATH=../..:.`。在獨立程序中使用[串流介面](unified_serve.py)，傳入 24 × 8,064 的 token IDs。回呼會同步收到一批 (slot, token_id)，慢速回呼會增加延遲。

```python
from unified_serve import UnifiedQC7

service = UnifiedQC7()  # use the published traces
outputs = service.generate(prompts, on_tokens=consume)
```

每條固定產生 128 個 token，忽略 EOS。這是固定批次研究介面，尚未整合到預設 LLM.generate 或動態抵達的 continuous batching。
