# 用同一個動態度量配置 V cache 與 CUDA Graph 工作量

這是 Qwen3-0.6B 單卡研究後端。完整模型與 teacher 都凍結，K 保持 BF16。與 [逐層配置](DEPTH.md) 一樣，每張圖支援相同長度的獨立 batch，最後 128 步可增量寫入。預設推論 API 未改動。

## 從梯度到執行圖

對每個層的 query head 取 post-RoPE query q 和 128 維 attention 輸出誤差 e。每層共享 32 個基底方向 B 與線性係數 W，使用以下二次型。

    D(q,e) = s² [ Σ_k (Wq)_k² (Bᵀe)_k² + 0.001 ‖e‖² ]

1. fit_metric.py 使用 WikiText-2 raw train 的第 2 至第 5 段，每段 8192 tokens。最後 128 個位置各從 teacher 分布抽樣一次，將 log 機率加總後，對各層輸出投影之前的 attention 求梯度。s 為該層梯度 RMS，B 為梯度二階矩的前 32 個方向。以 AdamW 擬合標準化梯度的投影平方與係數平方的 log1p 誤差，最後校準各方向平均能量。單次抽樣、後續位置的梯度與忽略跨 head 交互作用都會影響估計。正定性無法保證預測 KL 準確。
2. unified.py 使用 train 第一段估計每個 KV head 的期望度量。依 GQA 分組平均係數平方，限制特徵值條件數至 100，在變換後的頁內殘差上做 PCA，再逆變換 decoder。寫入時不需要未來的 query。完整保留第一頁和可變的最後一頁。
3. 在 validation 第一段上掃描 28×7 個選項。使用逐層相對度量誤差與 W_o 投影相對誤差的較大值作為配置成本，兩者皆取平方和比值的平方根。使用各選項跨層 GPU 延遲中位數求解動態規劃，限制 RMS 5%、單層 12%、容量 95%。這些是實驗門檻。rank 與每頭最多補讀頁數於 capture 前決定。
4. 對有補讀的頁，預先儲存基礎表示與補讀後的投影誤差平方差，以及 ε 加權的 L2 平方差，按頁內 token 平均。GPU 每步用係數平方加權並乘以頁面 attention mass 平方，除以 K 重讀、係數讀取與投影的工作量估計。s² 在同層排序時抵消。只選高於最佳正收益 1% 的候選，最多取配置上限。這是啟發式門檻。圖的工作槽固定，未選槽略過重讀。沒有逐 token 重新 capture，也沒有即時延遲保證。

## 公平比較與限制

所有組別使用同一個完整模型 CUDA Graph 解碼器，固定 128 步 greedy，含 KV 寫入、LM head、argmax、輸入回填與同步。每組先做 teacher forcing 和一次暖機，再輪換次序測五輪取中位數。PPL、top-1 與 KL 使用真實文字逐 token 餵入，KL 方向為 dense 到候選。8K batch 1 和 batch 4 取自 test 跳過 116000 tokens 後的五個不重疊區段。16K batch 4 跳過 167000 tokens。不同列的文本不同。

- dense 使用完整 BF16 KV 與 paged FlashAttention。
- original 使用先前 results/depth/decode.json 的逐層配置，重新以相同 train 第一段建立舊版基底，按 mass 補讀。
- geometry 只換成期望度量基底。
- routed 再換成動態度量選頁，保持舊 rank 與預算。
- unified 再依新驗證集掃描結果重新分配 rank 與預算。相較 routed，配置差異也受重新量測延遲影響。

常駐容量包括 K、打包 V、decoder、頁面索引、摘要及實際用到的 W。Reader 暫存另列。實驗同時持有多份對照資料與訓練參數，程序峰值會更高。速度不含校準、prefill、打包、graph capture 或 serving 排程。未測跨頁生成與連續 batch。每組樣本有限，小幅差異不宜外推。

## 獨立單層干預

intervention.py 用 test 偏移 158000 的另一段文字，在 128 個位置逐次替換單一壓縮層的 attention 輸出，其他層用完整 KV 並重新計算後續輸出。每個位置結束後以完整模型重新寫回當前 KV，驗證 log 機率與干預前完全相同。對同一組誤差比較動態二次型、固定係數為 1 的相同基底、L2 平方和 cosine distance。分層計算與實際 KL 的 Spearman 排名相關再取等權平均。這檢驗排序，沒有把二次型直接解讀成 KL 數值。

## RTX 4080 SUPER 實測

以下為每秒生成 token 數。各列使用相同輸入比較五種方法。最後一欄是 unified 相對 dense 的吞吐增幅。

| 長度 × batch | dense | original | geometry | routed | unified | 增幅 |
|---|---:|---:|---:|---:|---:|---:|
| 8192 × 1 | 182.88 | 185.78 | 185.90 | 185.70 | 185.54 | 1.46% |
| 8192 × 4 | 395.61 | 417.25 | 417.16 | 417.14 | 416.89 | 5.38% |
| 16384 × 4 | 254.12 | 274.02 | 273.93 | 273.97 | 273.75 | 7.72% |

16K × 4 的容量與品質如下。補讀量按啟用補讀的層、每個 query head 每步計算。

| 方法 | KV MiB | 暫存 MiB | PPL | top-1 一致率 | 平均 KL | 補讀頁數 |
|---|---:|---:|---:|---:|---:|---:|
| dense | 7168.00 | 0 | 20.6740 | 100% | 0 | 0 |
| original | 6371.06 | 16.75 | 20.8530 | 95.12% | 0.006235 | 4 |
| geometry | 6371.06 | 16.75 | 20.7126 | 95.70% | 0.006430 | 4 |
| routed | 6371.34 | 16.75 | 20.7289 | 95.70% | 0.006487 | 3.65 |
| unified | 6386.90 | 16.66 | 20.6899 | 95.31% | 0.006428 | 1 |

[配置結果](results/unified/allocation.json) 的校準 RMS 為 4.75%。28 層中有 20 層保留完整 V，層 0、1、5、10、27 用 rank 16，層 2、7 用 rank 32，只有層 15 使用 rank 16 並可補讀一頁至 rank 64。因此動態選頁在整體工作量中佔比很小。

[8K](results/unified/comparison.json) 與 [16K](results/unified/long.json) 三組速度都接近舊版。unified 相對 original 的 KL 在 8K × 1 下降，在兩組 batch 4 上升。16K × 4 的 PPL 更接近 dense，平均 KL 仍略高於 original，兩者衡量的分別是真實 token 的機率與整體分布的偏差。

[1024 次單層干預](results/unified/interventions.json) 的平均 Spearman 相關為動態度量 0.1215、固定係數 0.1056、L2 平方 0.1192、cosine distance 0.0789。動態度量只比 L2 高 0.0023，現有證據不足以宣稱穩定優勢。

## 重現

沿用 DEPTH.md 的環境。從本目錄執行，替換三個路徑。模型權重和 Arrow 檔需本機提供。同名輸出會更新。

```bash
MODEL=/path/to/Qwen3-0.6B
DATA=/path/to/wikitext
OUT=../../artifacts/unified
python fit_metric.py "$MODEL" "$DATA" "$OUT"
python unified.py "$MODEL" "$DATA" "$OUT"
python compare_metric.py "$MODEL" "$DATA" "$OUT"
python compare_metric.py "$MODEL" "$DATA" "$OUT" --long
python intervention.py "$MODEL" "$DATA" "$OUT"
python metric_report.py "$OUT"
```

直接執行 `python metric_report.py results/unified` 即可用標準函式庫重算本次報告。重新量測硬體成本可能改變選定的配置。
