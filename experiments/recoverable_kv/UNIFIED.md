# QC7 的 prefill 與 decode 聯合執行

[逐 token 時間戳](results/unified_execution) · [完整摘要](results/unified_execution/summary.json) · [品質實驗](results/unified_execution/unified_quality.json) · [重現腳本](unified_runs.sh) · [上一輪排程](INTERLEAVE.md)

**需要把停頓控制在 100 ms 內時，選 4,032 tokens × 14 層。** 每輪 24 條中有 6 條同時通過首 token 與間隔限制，吞吐 345.80 tok/s。對照上一輪 2,016-token 排程，吞吐增加 2.89%，達標速率從 0.547 提升至 0.675 請求/s。對照原版 QC7，吞吐下降 19.91%，首 token P95 增加約 1.78 秒。

跨段切點達 354.78 tok/s，前兩輪各有 6 條達標。第三輪一次 102.57 ms 的停頓使早期請求全部違反間隔上限，當輪達標數歸零。若只看中位數，會漏掉這次失敗。

![混合執行架構與實測比較](../../assets/research/unified.svg)

## 在同一張 GPU 上能服務多少請求？

RTX 4080 SUPER 16 GB、Qwen3-0.6B、QC7。24 條請求同時抵達，各有 8,064 個輸入與 128 個輸出 token。把首 token 在 1.5 秒內到達、後續 127 個間隔全部不超過 100 ms 的請求計為達標。每輪 goodput 等於達標數除以整批秒數。

| 配置 | tok/s ↑ | 首 token P95 秒 ↓ | 最長間隔 ms ↓ | 最差停頓 ms ↓ | 達標數 | goodput 請求/s ↑ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 QC7 | 431.77 | 4.140 | 3867.17 | 3899.51 | 0 | 0.000 | 100.00% |
| 上一輪 2,016 | 336.08 | 6.177 | 90.77 | 91.60 | 5 | 0.547 | 100.00% |
| 本輪單請求序列 | 428.47 | 4.086 | 4140.60 | 4166.33 | 0 | 0.000 | 98.21% |
| 每 7 層 | 352.20 | 5.785 | 68.89 | 70.00 | 6 | 0.688 | 98.21% |
| 每 10 層 | 356.69 | 5.591 | 93.80 | 94.53 | 6 | 0.697 | 98.21% |
| 每 14 層 | 381.80 | 4.978 | 114.26 | 116.55 | 0 | 0.000 | 98.21% |
| 2,688 × 28 | 350.31 | 5.720 | 116.68 | 116.95 | 0 | 0.000 | 97.98% |
| 2,016 × 28 | 342.41 | 6.016 | 88.12 | 93.81 | 6 | 0.669 | 100.00% |
| 共用 GEMM 2,016 | 344.19 | 5.961 | 87.31 | 87.99 | 6 | 0.672 | 98.47% |
| 共用 GEMM 4,032 | 383.38 | 4.998 | 135.15 | 137.09 | 0 | 0.000 | 98.47% |
| 聯合 grid 2,016 | 299.29 | 7.159 | 110.75 | 112.76 | 0 | 0.000 | 98.31% |
| 查表 100 ms | 340.95 | 6.026 | 72.23 | 74.10 | 6 | 0.661 | 98.31% |
| 查表 200 ms | 377.20 | 5.116 | 137.69 | 137.75 | 0 | 0.000 | 98.24% |
| **4,032 × 14** | 345.80 | 5.923 | 80.97 | 83.63 | 6 | 0.675 | 100.00% |
| 跨段切點 | 354.78 | 5.645 | 91.15 | 102.57 | 6 | 0.693 | 100.00% |

每個配置先暖機一次，再計時三次。各欄分別取中位數，最差停頓取三輪最大值，動態排程的一致率取最低值。首兩列引用[前一輪原始時間戳](results/interleave)。本輪的單請求序列基準每次 prefill 一個 prompt，原版 QC7 每次處理兩個。兩輪的 Python 執行路徑與非最終段採樣成本不同，跨輪差距不能全歸因於切點選擇。

**首 token 的限制。** 24 條請求全部在 1.5 秒內收到首 token，至少需要 193,536 / 1.5 = 129,024 input tok/s。[獨立 prefill 測試](results/unified_execution/prefill.json)每次處理一條或兩條時，中位數為 46,342 和 46,593 input tok/s，最佳單次 46,829，距需求約 2.76 倍。計時包含 QC7 打包、排程與第一個 token 採樣，沒有後續 decode。這只代表本次兩種實作的觀測值。全部達標與 P95 達標也有不同的要求。

## 如何切分工作

[執行器](unified_engine.py)把 prompt 的 BF16 hidden state 與 residual 留在原來的 GPU tensor。切到指定層時，已完成 prefill 的請求先用獨立的 24-slot CUDA Graph 各生成一個 token，再接著跑下一層。尚未完成的 slot 長度為零，直到最後一層的最後一段完成才加入 decode。每層在收齊整個 prompt 後封存一次 QC7 頁面。

- **共用 GEMM** 把一段 prompt 與 24 個固定 decode 位置串起來，共用 RMSNorm、QKV、輸出投影與 FFN。不同位置各自套用 RoPE。第一條請求沒有 decode，之後遮蔽空位並略過其輸出。混合步驟採 eager 執行，每次跑完整 28 層。一般版本分別呼叫 causal FlashAttention 與壓縮快取讀取器。2,016-token 版本比同長度分開執行高 0.52%，三輪範圍重疊，且 Top-1 低於目標。
- **[聯合 Triton grid](unified_pod.py)** 在 25 層 K8/V8 的同一次 launch 內，部分 CTA 處理 decode 的 head 與頁，另一部分以 64 × 64 分塊和線上 softmax 計算 BF16 causal attention。寫入、跨頁歸約仍各自執行，另 3 層保留聚合專用讀取器。此版本同時換掉 prompt attention 的實作，沒有測量 SM 重疊率，無法只靠計時判定慢在哪一個階段。
- **[實測成本查表](unified_plan.py)** 用最早進入 decode 的請求重建其他 23 次 prefill 各段的時間。每次接收新 prompt 時，依活躍數、最早到期時間與三輪最差間隔選擇 token 數、連續層數及 kernel。先最小化預估超時，再最小化整個 prompt 的中位時間。100 和 200 ms 是兩個獨立實驗。固定 QC7，每次服務所有就緒請求。此批次的活躍數也反映請求順序，不能直接外推到任意抵達流量。
- **跨段切點** 用 4,032 × 14 的量測建立成本表。兩段各跑 28 層，總共 56 次 layer forward。在每個 14 層區間內扣掉一次尾端 graph replay 的估計成本，再均分到各層。枚舉兩個切點，把 56 次工作分為三組，最小化三輪中最慢一組加上 replay 的時間。若估計超過 97 ms，保留 3 ms 餘裕並回退到原本四組。例如切點 25、41、56 代表第一段最後 3 層和第二段前 13 層之間可以略過一次 decode。實際停頓仍須逐 token 驗證。

## 品質與選擇

[品質檢查](unified_quality.py)使用 WikiText-2 test 的固定 24 段文本，強制餵入相同後續 token。每個位置保留完整詞彙分布，計算原版雙請求 QC7 到候選方案的 KL、Top-1 和 3,072 個位置的 PPL。動態方案逐輪重播決策，避免蒐集 logits 改變排程。這是小樣本配對檢查，不能當作完整測試集 PPL 或自由生成一致率。即使維持相同 QC7，改變執行形狀仍可觀察到數值差異。

[離線 MILP](unified_report.py)只在本輪 13 個已量測方案中選一個，以中位 goodput 最大化。每個方案須符合三輪最差停頓 ≤100 ms、PyTorch 配置峰值 ≤14 GiB、平均 KL ≤0.002、相對 PPL 增幅 ≤0.5% 與 Top-1 ≥99.9%。14 GiB 是這次設定的配置預算，保留空間給 CUDA 等額外開銷。以枚舉核對最優值。這是同一批資料上的離線選擇，未保證未來請求的延遲。沒有一個方案同時達到 480 tok/s、最長停頓 ≤200 ms 及 P95 首 token ≤3.5 秒。

常駐壓縮頁配置沿用 QC7。研究執行器另為一條進行中的 prompt 預留 882 MiB BF16 前綴空間，包括不切 token 的對照組。計時從 GPU 上已有 token IDs 開始，包含切分、打包、採樣、CPU 收到輸出及最後的 decode，排除載入、編譯暖機、圖捕獲、離線決策建表和網路傳輸。時間戳記錄每個輸出批次回到主機的時間。三輪在同一程序內重複，各組實驗分程序執行。

## 重現及使用

在本目錄依[前一輪環境說明](INTERLEAVE.md)設定 MODEL、DATA、GPU 與全新的 OUT。可指定 QC 指向既有 QC31 的 geometry.pt 與 decision.json 所在目錄。腳本會建立 QC7 佈局，已完成的試次會沿用。更換硬體、程式或資料時請換新的 OUT。

```bash
export PYTHONPATH=../..:.
bash unified_runs.sh
UNIFIED_SMOKE=1 "$GPU" -m unittest test_unified test_interleave
python unified_report.py && python unified_plot.py
```

最後一行從倉庫內已發表的資料重建摘要和 SVG。使用本機結果時執行 `python unified_report.py "$OUT"`。需安裝 SciPy、Matplotlib 和本專案的 CUDA 推論依賴，並設定 `PYTHONPATH=../..:.`。在獨立程序中使用[串流介面](unified_serve.py)，傳入 24 × 8,064 的 token IDs。回呼會同步收到一批 (slot, token_id)，慢速回呼會增加延遲。

```python
from unified_serve import UnifiedQC7

service = UnifiedQC7()  # use the published traces
outputs = service.generate(prompts, on_tokens=consume)
```

每條固定產生 128 個 token，忽略 EOS。這是固定批次研究介面，尚未整合到預設 LLM.generate 或動態抵達的 continuous batching。
