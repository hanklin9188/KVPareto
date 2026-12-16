# Metric Head 選頁實驗

本次把動態二次型直接放進 CUDA Graph 內的 Triton 選頁 kernel。原本的 Reader 預設仍使用誤差界。實驗在 RTX 4080 SUPER、PyTorch 2.8.0+cu128 上使用 Qwen3-0.6B 與 WikiText-2 raw。模型層索引從 0 開始。

## 設計

每層取 5 個不重疊的 8192-token train 前綴，第一個估計 residual 幾何，另外 4 個各用最後 128 個 causal queries 訓練。測試使用 test 開頭兩個不重疊前綴，共 256 個 queries，每層 4096 個 query-head。完整保留首尾頁和所有 K，避免未來 token 污染最後一頁的摘要。中間 30 頁固定保留 64 維，先讀 16 維，修正時補讀其餘 48 維。每頁 256 tokens。此配置刻意固定各頁容量，以便隔離排序的影響。與先前自適應 rank 實驗的配置和評估樣本不同。

用 post-RoPE query q 取代隱藏狀態作為輸入，D=128、r=32。B 取各 query-head 的輸出投影區塊 W_i 所形成的 Σ_i W_iᵀW_i 的前 32 個特徵向量。令 δ_t 為補讀第 17 至 64 維後能恢復的 V 增量，每頁預存 a_j=mean_t[(Bᵀδ_t)²] 與 b_j=0.001 mean_t[‖δ_t‖²]。平方後再平均可避免正負抵銷。以 m_j 表示頁面 attention mass。

    priority_j = m_j² (a_j · (Wq)² + b_j) / cost_j

所有候選頁修正成本相同。保留原 reader 的正收益界篩選，並在測試中確認每個 head 都選滿指定頁數。每層共享一個 W。以完整 V 產生逐 head 的訓練標籤，量測單獨補讀某頁前後經 W_i 投影的平方誤差下降量，截去負值並正規化。用交叉熵訓練 W 共 240 次更新。基底與原模型凍結。線上不讀標籤。分數為預測代理，同頁內各 token 的注意力分布和不同頁面或 head 間的誤差交互作用都可能影響排序。

## 結果

誤差為所有測試 query 合併後 ‖(Ô−O)W_oᵀ‖_F / ‖OW_oᵀ‖_F。時間以微秒表示，使用 CUDA Graph，包含 base、選頁、補讀和 merge。每個前綴只計最後一個 query 的時間，熱快取與每次寫入 128 MiB 後的時間分開報告。每個前綴各 5 輪，表列 10 輪中位數。CUDA event 不含清洗時間。各配置依固定順序測量，小差距可能來自時脈與量測波動。

| 層 | 每頭補讀頁數 | 方法 | 局部誤差 | 熱快取 μs | 清洗後 μs |
|---|---:|---|---:|---:|---:|
|14|—|完整 FlashAttention|參考|38.36|78.77|
|14|0|只讀基礎表示|22.878%|28.32|58.55|
|14|1|mass|17.272%|35.03|66.87|
|14|1|Metric Head|17.403%|36.16|68.25|
|14|4|原誤差界|15.368%|36.47|68.76|
|14|4|mass|15.066%|36.58|68.94|
|14|4|Metric Head|15.021%|38.15|70.68|
|27|—|完整 FlashAttention|參考|36.85|78.34|
|27|0|只讀基礎表示|3.186%|29.42|58.44|
|27|1|mass|2.821%|35.15|67.23|
|27|1|Metric Head|2.823%|36.26|68.35|
|27|4|原誤差界|2.500%|36.61|69.02|
|27|4|mass|2.503%|36.54|68.04|
|27|4|Metric Head|2.505%|38.26|70.02|

完整 KV 為 32 MiB，每層 packed cache 26,088,448 bytes，另加 W 和摘要 50,176 bytes，共 24.93 MiB，省 22.1%。這部分收益來自壓縮格式。四頁模式另需單 query 工作區 309,636 bytes。離線打包、摘要生成、訓練和 graph capture 排除於計時外。原始快照、訓練基底、測試用完整 V 也未計入 reader 常駐容量。沒有測量增量寫入成本或整個推論服務的峰值記憶體。

離線消融以固定 c=1 或直接按完整 V 算出的單頁收益排序。第 14 層四頁的誤差分別為 15.043% 和 14.882%，第 27 層為 2.504% 和 2.483%。後者只用來診斷，單頁收益排序不保證多頁組合最優。Metric Head 在此設定未穩定勝過 mass，建議保留簡單路徑。只讀基礎表示的對照仍配置 64 維容量，並未回收未讀係數。

## 重現

在本目錄執行。檔名需為 wikitext-train.arrow 和 wikitext-test.arrow。以下命令會更新指定目錄中的實驗檔案。需要 torch、Triton、transformers 4.57.6、flash-attn 與 pyarrow。

```bash
python collect.py /path/to/Qwen3-0.6B /path/to/arrow-directory ../../artifacts/metric-kv
python routing.py ../../artifacts/metric-kv
python ablate.py ../../artifacts/metric-kv
python summarize.py
python test_reader.py
```

routing.py 檢查 GPU 與 PyTorch top-k 完全相同、局部誤差界、每頭修正數量、同一 graph 重播不同 query/length。ablate.py 另用 PyTorch 重建修正量核對 mass 路徑。原始資料見 routing_results.json 和 ablation.json。快照與訓練後權重存放在本機 artifacts/metric-kv。結果只適用於此次單層快照實驗，未涵蓋完整模型生成、任務準確率或服務吞吐量。
