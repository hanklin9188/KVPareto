# Qwen3-0.6B 全 28 層的 KV 預算配置

這是單卡、batch 1、固定解碼視窗的實驗後端。沿用本目錄的 packed KV 和 Triton Reader。模型權重取自 Hugging Face，逐層呼叫 Qwen3 的原始投影、正規化與 FFN。完整頁路徑使用 paged FlashAttention。沒有修改 nano-vLLM 預設排程或推論 API。

## RTX 4080 SUPER 實測

| 配置 | KV MiB | Reader 暫存 MiB | 第一輪 tok/s | 第二輪 tok/s | 合併 tok/s | PPL | 相對 dense 的 top-1 一致率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense |896.00|0|184.20|184.33|184.26|20.736|100%|
| adaptive |800.29|2.14|187.48|187.59|187.54|20.658|95.51%|
| uniform64 |696.64|7.39|187.20|187.22|187.21|21.486|92.58%|

adaptive 的 KV 減少 10.68%，穩態解碼快 1.78%。四段共 512 個預測位置中，23 個 top-1 與 dense 不同。dense 與 HF 整段前向的一致率為 98.05%，不同執行路徑本身就有差異。短樣本的 PPL 差距無法證明品質提升。第二輪另測 pooled，KV 795.11 MiB，187.12 tok/s，PPL 14.648，一致率 93.75%。同輪 dense 的 PPL 為 14.650。兩輪文本不同，不能直接跨輪比較 PPL。

## 校準與配置

WikiText-2 raw train 開頭 8192 tokens 用來建立各層的 residual-sensitive 基底。另取 validation 開頭 8192 tokens 的最後 128 個 causal queries 評估每層的 7 種配置。每頁 256 tokens，K 全部保留 BF16，第一頁和最後一頁 V 也保持 BF16。前一次選頁實驗中學習式排序沒有穩定改善，所以這次在可補讀頁中使用 attention mass 排序。

| 選項編號 | 基礎 rank | 儲存 rank | 每頭最多補讀頁數 |
|---|---:|---:|---:|
|0|完整|完整|0|
|1|16|16|0|
|2|32|32|0|
|3|64|64|0|
|4|16|64|1|
|5|16|64|4|
|6|32|64|4|

每個候選用同一組完整模型的 Q/K/V，量測 attention 經輸出投影後相對 L2 誤差。個別計時使用最後一個 query，先寫入 128 MiB 暫存區，再以 GPU event 計時 CUDA Graph，取最後 20 次中位數。這只是選擇配置的成本估計，各層時間不能直接當作完整模型延遲。

動態規劃最小化校準時間加總。實驗設定各層誤差的均方根上限 5%、單層上限 12%、總 KV 不超過完整版本的 95%。平方誤差與容量比例分別以 0.0001 和 0.001 向上取整。若無解則保持全層完整。這些門檻是研究假設，無法保證生成品質。

adaptive 選到索引 0、1、5、7、10、27 使用 rank 16，索引 2 使用 rank 32，索引 15 使用 rank 16 並保留 64 維供最多四頁補讀。其餘 20 層保持完整，校準 RMS 為 4.75%。個別 kernel 校準有離群值，因此另測 pooled，對同一選項跨層取時間中位數後重新求解。兩個配置都只依 validation 選擇。

## 解碼與驗證

跳過先前實驗看過的 test 前 16384 tokens。兩輪各用兩個相鄰且互不重疊的 8193-token 視窗。每個視窗先完整 prefill 8064 tokens，再將已封頁的 KV 轉成選定格式。每步寫入一組新 KV，頁尾在 GPU 上持續更新。最後一頁的原始資料只來自 prefill 和先前的 decode。所有方法都使用完整 28 層、LM head、argmax 與下一步輸入回填的 CUDA Graph。

速度用固定 128 步 greedy 自回歸，不因 EOS 中止。各模式先暖機兩輪，再輪換測試順序計六輪，含 CPU replay、GPU 執行與結尾同步。每個視窗取中位數，跨視窗按相同 token 數計算總時間。品質另用真實 token 逐步餵入，合併平均 NLL 後取指數。top-1 一致率對照同一解碼器的 dense 路徑，另記錄與 HF 一次完整 forward 的一致率。

容量計入 K、V、基底、頁面摘要和索引。Reader 暫存另列。測試程序會同時持有多份配置、校準幾何與原始前綴，容量數字不代表整個程序的顯存峰值。計時排除模型載入、prefill、逐頁打包、graph capture、字串處理和服務排程。打包仍有逐頁 CPU 同步。固定 128 步內沒有跨頁配置、回收或連續批次。這組數據無法推估整份請求的延遲、長時間生成或高併發吞吐量。

## 重現

在本目錄使用含 PyTorch 2.8.0+cu128、Transformers 4.57.6、FlashAttention、Triton、PyArrow 的環境執行。資料夾需有 wikitext-train.arrow、wikitext-validation.arrow 和 wikitext-test.arrow。輸出目錄中的同名結果會更新。

```bash
python depth.py /path/to/Qwen3-0.6B /path/to/wikitext ../../artifacts/depth
python decode.py /path/to/Qwen3-0.6B /path/to/wikitext ../../artifacts/depth
python decode.py /path/to/Qwen3-0.6B /path/to/wikitext ../../artifacts/depth --replicate
python report_depth.py ../../artifacts/depth
```

可直接用 `python report_depth.py results/depth` 重算已存的數據。validation.json 每列對應一個層索引，decode.json 和 replication.json 含實際配置、測試 token 雜湊與原始測量值。重跑校準時 GPU 時脈與負載可能改變入選配置。
