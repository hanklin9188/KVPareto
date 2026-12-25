# URTC · Llama 3.2-3B 與開源框架比較

**Batch 4 的結果最有說服力。** 驗證集選出 QC7 搭配 INT8 共享詞表，測試端到端吞吐達 122.91 tok/s，比同輪 BF16 高 10.9%，比同輪 QC7 高 2.8%。Batch 8 的吞吐與 QC7 接近。Batch 1 選型的穩健 KL 超標。

![End-to-end and steady decode throughput](throughput.svg)

[框架比較 CSV](frameworks.csv) · [驗證與測試全表](ablations.csv) · [預測誤差](prediction-mae.csv) · [下載互動報告後用瀏覽器開啟](comparison.html)

## 設定與選型

RTX 4080 SUPER 16 GB，8,064 輸入和 128 輸出，暖機兩次、測量五次，取中位數。三個 Batch 分別評估 52、50、51 組，測試通過 29、29、30 組。依驗證集實測吞吐在可行方案中選出一組，鎖定後才在 WikiText-2 test 評估所有候選。三個 Batch 共用相同的品質樣本。品質通過條件見[研究設計](../../UNIFIED.md)。

| Batch | 事先選定的配置 | 驗證穩健 KL | 測試穩健 KL | 測試 ΔPPL | Top-1 一致率 | PyTorch 峰值 MiB | 通過 |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | QC7 + MLP8 + Attention8 + Head8 | 0.001931 | 0.002090 | +0.168% | 98.34% | 4,259 | 否 |
| 4 | QC7 + Head8 | 0.001362 | 0.001610 | +0.141% | 98.44% | 8,313 | 是 |
| 8 | KV192 K8/V8 + Head8 | 0.001592 | 0.001665 | −0.182% | 98.14% | 10,148 | 是 |

Head8 量化共享 embedding 與輸出詞表。KV192 只調整原有聚合層。三組均保留八題 BF16 命中，樣本不足以判斷低機率檢索錯誤。PPL 來自八個視窗各 128 個位置，非完整語料。Batch 1 平均 KL 為 0.001977，留一法最差值超過 0.002。事後觀察到 KV224 K8/V4 搭配三項 INT8 達 72.09 tok/s 並通過限制，仍需另取資料確認。

## 吞吐與延遲

| Batch | URTC 相對同輪 BF16 的 E2E | 相對同輪 QC7 | 相對歷史 vLLM FP8 KV | URTC 平均 TTFT | 完成時間 P95 | 最長 token 間隔 |
|---|---:|---:|---:|---:|---:|---:|
| 1（品質未過） | +21.13% | +16.81% | +17.80% | 859 ms | 1.78 s | 8.5 ms |
| 4 | +10.88% | +2.81% | +3.05% | 1,549 ms | 4.17 s | 1,887 ms |
| 8 | +8.80% | −0.15% | +3.55% | 2,782 ms | 6.99 s | 4,397 ms |

Batch 8 五次 E2E 範圍為 145.74–148.03，QC7 為 145.82–149.44 tok/s。兩者範圍重疊。歷史 vLLM FP8 KV 最長停頓 666 ms，明顯短於 URTC。沿用首 token ≤ 1.5 秒且最長間隔 ≤ 100 ms 的雙重 SLO，URTC 在 Batch 4、8 的達標吞吐中位數均為零。這輪屬於離線固定批次，沒有動態請求或新 Nsight 測量。

跨輪次比較已核對模型 revision 和所有 27 組歷史輸入 token 雜湊。外部框架未重跑，量化方式、執行環境時間點與記憶體池策略不同。歷史 BF16 在 Batch 8 為 128.08 tok/s，本輪為 134.60，差幅約 5.1%，大於 URTC 對歷史 vLLM FP8 KV 的差幅。無法據此判定框架固有優勢。歷史品質只測 512 個位置，不與本輪直接排名。

## 消融

- Batch 8 將 MLP8 加到 QC7，穩態 Decode 從 485.79 提升至 592.61 tok/s，但平均 TTFT 從 2.75 增至 3.65 秒，E2E 從 146.67 降至 124.30 tok/s。優先量測 Prefill 成本，再評估階段分離。
- 固定 QC7 + Head8 在 Batch 8 已達 146.12 tok/s。正式選型僅高 0.23%。Batch 4 的選型本身就是預設配對。現有證據不足以把對 BF16 的提升歸因給 MILP。
- 各方法在相同候選實測前預測穩健 KL。加法加實測交互修正在三批的 MAE 分別為 0.000462、0.000438、0.000413，均低於動態 Metric Head 的 0.000614、0.000643、0.000610。共用量測池，尚未做各方法等預算獨立搜尋。逐次預測見 [B1](b1-predictions.csv)、[B4](b4-predictions.csv)、[B8](b8-predictions.csv)。
- Batch 1 動態合併為 59.10 tok/s，rank 8、16、32 補償落在 58.44–59.70，BF16 為 59.41。全層每層合併或刪減 128 通道已使 ΔPPL 超過 1.8%。目前缺乏擴大結構壓縮的實驗支持。

## 重建報告

完成 [full 實驗](../../UNIFIED.md) 後在 repo 根目錄執行。原始時間線與本機模型、資料快取需保留。輸出寫入 review 目錄，無需重新推論。

```bash
OUT="$PWD/artifacts/unified-full" bash experiments/transformer_pareto/run.sh unified/compare.py
```

[歷史端到端測量](../../../recoverable_kv/FLAGSHIP.md) · [穩態 Decode 與 KV 計量](../../../recoverable_kv/RESIDENCY.md)。TTFT、TPOT 每輪先取請求平均，P95 每輪先取請求分位數，再取五輪中位數。最長間隔取五輪最大。SGLang Batch 8 缺少全批活躍的 64 步視窗。KV 為指派容量，PyTorch allocated 峰值不等於整張卡的峰值。
