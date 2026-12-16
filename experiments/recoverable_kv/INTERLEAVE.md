# QC7 · 把 prefill 插在 decode 之間

[首頁](../../README.zh-TW.md) · [排程](interleave.py) · [分段前綴](interleave_chunk.py) · [逐 token 時間戳](results/interleave) · [重算](interleave_report.py)

**最划算的調整是每完成兩條 prompt 就讓所有已就緒的請求各生成一個 token。** 吞吐降低 2.22%，每輪最長間隔的中位數從 3,867 降到 372 ms。若希望生成過程的每次停頓低於 100 ms，這個設定仍太慢。

![七種排程的吞吐、最長間隔與第一條請求的進度](../../assets/research/interleave.svg)

## 24 個請求中，有多少適合互動？

這裡用一組示範條件。24 條請求同時抵達，每條請求必須在 1.5 秒內收到第一個 token，之後 127 個間隔都不超過 100 ms。每段 2,016 tokens 時，三輪分別有 **5、5、5 條**達標。只看生成間隔，24 條全部達標。縮到每段 1,008 tokens 時只剩 4 條同時達標。其他設定均為 0 條。

這是突發抵達時的達標數，無法推論可持續服務的並行用戶數。所有配置的首 token P95 都超過 4 秒。若要求整批 P95 首 token 低於 1.5 秒，選擇器會回報無解。

## 速度與等待

每列為三輪正式測量各自算出指標後的中位數。TTFT 是從整批抵達到第一個 token。第二欄等待指標只看第一個到第二個 token 的時間差。最長間隔涵蓋全部 24 × 127 個間隔。時間單位為 ms。

| 排程 | tok/s | 吞吐變化 | TTFT P95 | 第二個 token 等待 P95 | 間隔 P95 | 最長間隔 | 超過 100 ms 次數 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部 prefill 再 decode | 431.77 | 基準 | 4,140 | 3,815 | 23 | 3,867 | 22 |
| 每兩波插一步 | 426.26 | −1.28% | 4,238 | 374 | 23 | 723 | 72 |
| 每波插一步 | 422.21 | −2.22% | 4,332 | 23 | 24 | 372 | 132 |
| 每條完整 prompt 插一步 | 406.74 | −5.80% | 4,443 | 23 | 197 | 198 | 276 |
| 每段 4,032 tokens | 375.53 | −13.03% | 5,142 | 23 | 137 | 141 | 276 |
| 每段 2,016 tokens | 336.08 | −22.16% | 6,177 | 23 | 88 | 91 | 0 |
| 每段 1,008 tokens | 275.18 | −36.27% | 8,309 | 21 | 60 | 61 | 0 |

基準只發生 22 次超過 100 ms 的等待，因此即使有近四秒停頓，整體間隔 P99 也只有 23.33 ms。每波插一步改善了最壞等待，卻將長於 100 ms 的次數提高到 132 次。第二個 token 提早到達也不能保證後續 token 同樣平順。

## 控制變因

- RTX 4080 SUPER，Qwen3-0.6B，QC7，24 條 WikiText-2 test 序列，各 8,064 輸入、128 輸出。固定 24-slot CUDA Graph、權重、聚合、量化、讀取與注意力核心。基準在本輪重測，與[前一輪容量實驗](EXECUTION.md)分開報告。
- 前三列只改插入頻率，每波兩條。第四列改為一次一條。後三列才真正切分單一 prompt。只要已有請求就緒，每完成一段就重播一次 decode。尚未開始或已完成的 slot 以零長度遮罩。此時活躍數可能很小，仍需重播同一張圖。
- 切分時，單一尚未完成的 prompt 使用每層一組 BF16 暫存，總計 882 MiB。每段 query 對已累積的前綴執行原本的 causal FlashAttention。完整 prompt 寫完才執行一次 QC7 打包。此設計增加暫存與拷貝成本，也可能因矩陣形狀不同產生數值差異。現有引擎在非最終段仍執行輸出頭與採樣，這些 token 被丟棄，耗時已包含在計時內。
- 完整 prompt 與切段組各用一個程序，組內輪替順序，每個配置暖機一次，再量三次。時間戳取自 ModelRunner 返回的時刻，未計網路和客戶端。吞吐使用 generate 的端到端時間，含文字解碼。圖中曲線採用各配置吞吐中位數那一輪的首條請求。沒有估計跨硬體、混合長度或長期到達的穩定性。

## 品質核對

另用相同的 24 條測試文本進行 teacher forcing，每條 128 個位置。參考分布為本輪 QC7 原排程，不是 BF16。[原始比較](results/interleave/quality.json)保留完整詞彙分布計算出的平均及最大 KL、top-1 一致率與 PPL。

- 每兩波或每波插一步的 3,072 個 log-softmax 向量皆與參考逐元素相同。
- 每次一條完整 prompt 的 PPL 從 20.18866 變為 20.21583，平均 KL 0.001129，top-1 一致率 98.21%。此組改變了 prefill 的矩陣形狀，結果不足以定位數值差異的具體來源。
- 三種切段方式的 PPL 皆為 20.18866，top-1 皆一致，平均 KL 均低於 0.000000001。這次只比較固定文本下的條件分布，隨機採樣順序不同仍可產生不同文字。

## 使用

在本目錄使用專案 GPU 環境，設定 MODEL 指向 Qwen3-0.6B、DATA 指向 WikiText-2 raw Arrow 目錄。QC 可指向既有 QC31 幾何與決策資料夾，執行時固定改用 mask 7。未指定時腳本建立幾何。請使用新的 OUT，重跑同目錄會續跑尚未完成的輪次。

```bash
export OUT=../../artifacts/interleave-replay
export QC="${QC:-$OUT/layout}"
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
bash interleave_runs.sh
python -m unittest test_interleave
python interleave_report.py
python interleave_plot.py
```

[串流介面](interleave_serve.py)從三輪觀測最差值滿足限制的方案中選擇吞吐最高者。只支援單批 24 條、每條 8,064 個 token ID，輸出固定 128 個 token。呼叫者若暫停迭代，整批也會暫停。量測條件是篩選依據，沒有即時延遲保證。

```python
from interleave_serve import InteractiveQC7

service = InteractiveQC7(gap_ms=100, ttft95_ms=7000)

def stream_batch(token_lists):
    for updates in service.stream(token_lists):
        yield updates  # (request index, token ID) pairs
```
