# Llama 3.2-3B 聯合壓縮實驗

研究問題是，在相同的品質、記憶體與首 token 時間限制下，把部分壓縮預算從 KV 移到權重或 MLP 通道，能否超過原始 BF16 CUDA Graph 和固定 QC7 的端到端吞吐。

## 執行

使用既有的 nanovllm 環境、Llama 3.2-3B 和 WikiText-2 本機快取。請在儲存庫根目錄執行。預設路徑見 [run.sh](run.sh)，可用 LARGE、DATA 和 PY 覆寫。

```bash
BATCHES=1 ROUNDS=1 bash unified.sh quick
BATCHES="1 4 8" ROUNDS=3 bash unified.sh full
```

兩行各自獨立。quick 只檢查流程。full 每批次先測 BF16 和所有單項，再測七組指定配對，每輪最多新增六組，重複提案只執行一次。每組重新載入模型並建立 CUDA Graph。實驗中斷後重跑相同指令會重用已完成的測量。變更預算、輪數、程式或資料時請用新的 `UNIFIED_RUN` 絕對路徑。若 GPU 記憶體不足，子程序會停止並留下日誌。

## 設計

- 在 train 擬合 MLP 通道合併和低秩補償。比較同一層移除 128 個通道時的中性、靜態和動態度量。動態合併可再用 rank 8、16、32 預測遺失的輸出，rank 0 對應 metric_dynamic。另測全層與自適應刪減。動態度量在校準時決定固定結構。
- 每個方案可分別選 KV、MLP 權重、Attention 權重、共享詞表和 MLP 結構。保留原始 QC7，另在既有聚合層測不同容量與 K/V 位寬。權重候選含 BF16、INT8、INT4。這是有限候選的聯合最佳化，並未逐層自由搜尋全部組合。
- 在 validation 用相同續文量每個單項的末端正規化隱狀態偏移。動態度量用 train 的抽樣輸出分數梯度擬合低秩基底與輸入相關的方向權重。以單項平均 KL 校準各向量長度，兩個向量內積的兩倍作為交互項，允許抵消與放大。這是局部近似，尤其可能漏掉輸出權重本身的誤差，因此另測抽樣的輸出 Fisher。
- no_feedback 只加總單項。additive 從加法開始，以實測組合的殘差做嶺迴歸。residual、static、dynamic 和 fisher 分別加入原始隱狀態、固定度量、動態度量與輸出分數的交互項，沿用相同回饋。六者共用量測池，預測誤差可配對比較，無法據此推論六次獨立搜尋的勝率。
- MILP 最小化預測整批耗時，排除已測組合。最後只在通過限制的實測方案中選端到端吞吐最高者，寫入 frozen-b*.json 後才測 test。即使測試未通過也保留原選擇。此流程使用離線研究後端，未修改預設服務策略。

## 判讀

每完成一個 batch，開啟 `artifacts/unified-full/review/index.html`。先看選中方案有沒有通過 test，再與 bf16、qc7、mlp8 和 qc7__mlp8 比較。從 predictions.csv 比較各方法在相同新組合上的 KL 預測絕對誤差。從 test.csv 比較 metric_neutral、metric_static、metric_dynamic 和各 rank 的實際品質與速度。單次結果不足以證明統計顯著性。

full 的速度測量使用 8,064 輸入和 128 輸出，暖機兩次、正式五次取中位數，排除校準及建圖時間。Decode 使用全批活躍的穩態區間。預設 BUDGET=16000 限制 PyTorch 已配置峰值 MiB，TTFT=10000 限制每次最慢請求首 token 毫秒數的中位數。

品質使用各 split 的八個視窗，各評估 128 個續文位置，並非完整語料 PPL。ΔPPL 和 KL 取整體與留一法最差值，分別限制在 0.5% 和 0.002。檢索以八題合成探針量 BF16 命中後遺失的比例，5% 門檻在此樣本量下代表不得遺失任何命中，不能證明母體風險低於 5%。BF16 無命中時停止。quick 僅測一個視窗的 32 個位置、一題探針及一次正式計時。
