# 多請求與長上下文解碼

延續 [28 層實驗](DEPTH.md) 的配置，固定 Qwen3-0.6B 的 20 層完整 KV 與 8 層壓縮 KV。沿用 8K 校準資料決定的 rank 與修正預算，16K 沒有重新調參。各請求用獨立 K、V、頁面偏移和統計值，同層共用 decoder 基底。打包改成批次矩陣投影，最後一頁保持 BF16，GPU 每步寫入每筆請求各自的 K、V。

## 實測結果

| 上下文 / batch | dense tok/s | split tok/s | refine tok/s | fused tok/s | split 相對 dense | PPL dense → split | split top-1 一致率 |
|---|---:|---:|---:|---:|---:|---:|---:|
|8192 / 1|183.98|187.07|186.93|187.14|+1.68%|38.236 → 39.345|93.75%|
|8192 / 4|394.17|418.03|416.02|416.19|+6.05%|14.789 → 14.851|96.09%|
|16384 / 2|197.38|209.34|208.66|206.35|+6.06%|10.800 → 10.974|97.27%|
|16384 / 4|255.17|275.22|275.18|275.34|+7.86%|12.749 → 12.828|96.88%|

16K / batch 4 將 KV 從 7168 降到 6371.06 MiB，省 11.12%。split 額外使用 16.75 MiB，refine 和 fused 各 20.75 MiB。fused 比 split 快約 0.04%，其餘配置也沒有穩定的融合收益。只需一層修正，儲存權重和合併修正的額外流量可能抵銷減少的工作，尚未用硬體計數器驗證原因。建議保留 split 預設。所有測試的 split PPL 都略高於 dense，不能視為無損。

## 消融

- dense 全層使用 paged FlashAttention。
- split 沿用逐層配置，第 15 層依 attention mass 選擇最多四頁，再重讀 K 修正，最後合併。
- refine 只改第 15 層。計算頁面時保存頁內正規化權重，將選中頁面的補讀係數乘上各頁的 attention mass 後加總，最後共用一次投影並合併基本輸出。這用額外的 FP32 權重暫存換取少讀一次選中頁面的 K。
- fused 在 refine 之外，對其他七個無補讀的壓縮層合併正規化與輸出彙總。這條快速路徑不提供每頁 mass 或誤差界診斷，對應欄位標為 NaN。

同一組校準和輸入下比較四種路徑。所有路徑都 capture 完整 28 層、KV 寫入、LM head、greedy argmax 與下一步輸入回填。不同路徑依序共用相同前綴與部分緩衝區，每次從相同位置開始，逐步覆寫可見尾頁，禁止同時重播這些圖。融合改變浮點加總順序，因此另外記錄與 split 的 top-1 一致率。

## 測試範圍

RTX 4080 SUPER，BF16，固定長度 batch。從 WikiText-2 raw test 跳過前 50000 tokens，取四段 16385-token 文字。不同配置取相同資料的前 B 段及前 N+1 tokens，跨配置的樣本有重疊。每次先完整 prefill N−128 tokens，再固定解碼 128 步。每個配置先做 teacher forcing 和一次 greedy 暖機，再輪換順序計時四輪，報告中位數。總吞吐量為 B×128 除以解碼秒數，包含 graph replay 和結尾同步。排除 prefill、CPU 暫存、壓縮打包、capture、字串處理和服務排程。

品質使用同一批文字的真實 token 逐步餵入，PPL 取自所有 B×128 個預測位置。只能在同列比較。KV 容量計入壓縮表示的 metadata、基底和 anchors。Reader 工作區另外列出，不含模型權重、共用的推論暫存或 CUDA Graph 記憶體池。測試程序同時持有基準與壓縮資料，實際程序峰值會更高。這是固定視窗的研究後端，尚未涵蓋跨頁生成、不同長度連續批次或正式 nano-vLLM 服務。

## 重現

沿用 DEPTH.md 的環境及 depth.py 產生的 geo.pt 和 validation.json，在本目錄執行。scale.py 會更新實驗輸出目錄中的 scale.json。

```bash
python test_reader.py
python test_scale.py
python scale.py /path/to/Qwen3-0.6B /path/to/wikitext ../../artifacts/depth
python report_scale.py ../../artifacts/depth/scale.json
```

已保存的原始數據可用 `python report_scale.py results/depth/scale.json` 直接讀取。輸出依序是 tok/s、相對 dense 的速度倍數、配對輪次最小與最大倍數、KV MiB、額外工作區 MiB、PPL、與 dense 及 split 的一致率、相對 split 的最大單步 batch 平均 NLL 差。最後兩欄僅適用於融合路徑。
