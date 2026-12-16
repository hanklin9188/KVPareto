# Recoverability-Guided Hash Aggregation

[KVPareto](../../README.md) · [繁體中文首頁](../../README.zh-TW.md) · [研究索引](README.md)

[分組與實體打包](hash_groups.py) · [GPU 實驗](hash_study.py) · [MILP](hash_plan.py) · [原始量測](results/hash) · [完整比較表](results/hash/comparison.md)

**結論是保留純量化作為部署基準。** 在 8K、batch 1 的離線比較中，Joint 比純 INT8 少存 35.16% 的 attention 向量，兩者的 KV 資料量只差 2.55 MiB。Joint 在 8 個區塊的輸出 KL 都較高。這組資料支持繼續研究選擇性聚合，尚未證明可以提高服務吞吐。

![不同聚合方法的輸出 KL，以及資料量和 KL 的關係](../../assets/research/hash.svg)

| 配置 | KV MiB | 相對 BF16 容量 | 輸出 KL ↓ | 尾段 PPL ↓ | 檢索答對 |
|---|---:|---:|---:|---:|---:|
| Dense BF16 | 896.00 | 100% | 0 | 22.576 | 3/8 |
| Compact | 530.22 | 59.18% | 0.00110 | 22.620 | 3/8 |
| Quant only | 485.84 | 54.22% | 0.00114 | 22.614 | 3/8 |
| Joint | 483.29 | 53.94% | 0.02708 | 22.650 | 3/8 |
| Tight | 309.95 | 34.59% | 0.09588 | 22.782 | 1/8 |
| Guided 224 | 792.44 | 88.44% | 0.00985 | 22.559 | 4/8 |
| Guided 128 | 476.82 | 53.22% | 0.31006 | 28.599 | 2/8 |
| Gated | 881.66 | 98.40% | 0.00114 | 22.598 | 3/8 |

## 能否把每頁的 256 個 KV 減到 128 個？

全層固定 128 時，七個方法中 K-Means 的 KL 最低，仍達 0.11056，尾段 PPL 為 24.566。單純 Query Hash 的 KL 為 0.39917，接近 SimHash 的 0.40432。加入距離與 Value 檢查後降到 0.31006，仍比 K-Means 高。固定 224 時 Guided 與 K-Means 的 KL 分別為 0.00985 和 0.00996，差距很小。此處沒有跨模型或跨種子顯著性證據。

**層別差異值得追蹤。** Guided 128 在第 27、5、0 層的平均 attention 相對誤差為 2.22%、2.76%、2.85%，第 24、21、25 層則為 28.28%、25.76%、25.08%。層號從 0 開始。[逐層資料](results/hash/windows.json)記錄每個區塊的 28 個值。下一輪可用獨立校準集選出可接受失真的層，再測量縮短讀取長度是否足以抵銷分組成本。

## 分組與可恢復性

每個 KV head 的每個完整歷史頁獨立處理。首頁和當前頁保持 BF16。先用 WikiText-2 validation 前 8,192 tokens 的最後 128 個查詢，在每層每個 KV head 合併兩個 GQA query heads，得到 256 個 post-RoPE 查詢。令 Q 每列是一筆查詢，d 為 128。

$$
F = Q^\top / \sqrt{256d}, \qquad
D(i,j) = \lVert (k_i-k_j)^\top F\rVert_2^2
$$

此距離等於校準查詢上 scaled logits 差值的均方。使用未中心化二階矩。以下皆以固定種子 812 加層號執行。

- Random 用隨機排列。SimHash 用高斯超平面。PCA Hash 使用校準 Key 的前 16 個主成分。Query Hash 使用 $\operatorname{sign}(k^\top F R)$，R 為高斯矩陣。三種雜湊以 16 位元碼排序，相鄰切組可跨越碼值邊界。
- K-Means 與 Query Cluster 分別在原始 Key 空間及投影後的查詢空間執行 3 輪 Lloyd 指派與更新。每個起始點固定屬於對應群，確保沒有空群。
- Guided 以 Query Hash 排序，成本為 $D(i,j)(1+\operatorname{mean}((v_i-v_j)^2)/\operatorname{mean}(V_{page}^2))$，分母下限為 $10^{-12}$。224 與 192 分別合併成本最低的 32 與 64 個相鄰候選對。128、64、32 在每 16 個排序鄰居中，以第一個未使用向量為中心，按成本貪婪選出 2、4、8 人群組。固定數量的方案會強制達標。
- Gated 額外檢查 Guided 128 的每一對。成本超過 1 就保留兩個獨立 KV。門檻是探索設定，沒有品質保證。平均節省 1.60% KV，反映保守拒絕的代價。

每群儲存平均 K、平均 V 與一個 uint8 count。注意力分數為 $q^\top\bar k / \sqrt{d}+\log c$。同群 Key 相同時，在精確算術下可保留原始輸出，即使 Value 不同。一般情況仍有近似誤差。[測試](test_hash_groups.py)驗證直接計算及等價展開。模型評估使用按原群大小重複代表向量的 FlashAttention，沿用原始位置與因果遮罩，所有聚合頁都早於被評分的查詢。

## 逐層選擇與記憶體

在 validation 的第二段 8,192 tokens 評估每層 30 種配置，共 840 筆。候選數量為 256、224、192、128、64、32，K/V 位寬為 16/16、8/8、8/4、4/8、4/4。256 代表不合併，其餘使用 Guided。MILP 最小化各層經輸出投影後的相對平方誤差總和。

| 配置 | KV 預算 | 向量預算 | 實際向量占比 |
|---|---:|---:|---:|
| Quant only | 55% | 100%，禁止聚合 | 100% |
| Joint | 55% | 65% | 64.84% |
| Tight | 35% | 55% | 54.80% |

Quant only 選出所有歷史頁 K/V INT8。Joint 有 4 層維持 256 個向量，另有 5 層選到 32 個。詳見[逐層配置](results/hash/plans.json)。向量數只代表理論讀取工作量。求解器重用既有第二項限制，傳入向量數，沒有使用 GPU 延遲預測。

容量依實際打包 tensor 的位元組計算，含 BF16 保護頁、INT4 雙通道打包、INT8、K 每頁每通道和 V 每代表向量的 FP32 scale、聚合 count，以及 Gated 的 int32 offsets。未聚合頁省略 count。Compact 沿用發布配置的額外近期頁。排除模型、離線查詢基底、分組暫存、展開副本、allocator 和 reader 工作區。這些數字描述可保存的 KV 資料，無法代表執行時顯存峰值。

## 測量與重現

- RTX 4080 SUPER、Qwen3-0.6B BF16。WikiText-2 raw test 前 8 個互不重疊的 8,193-token 區塊，各用 8,192 個輸入及下一 token 標籤。每段先 dense prefill 7,936 tokens，替換歷史 KV，再對最後一頁做 teacher forcing，取最後 128 個預測，共 1,024 個。PPL 由合併平均 NLL 取指數。KL 為 BF16 到候選模型的全詞表平均 KL。不同於完整 WikiText PPL。
- Attention 相對誤差固定 BF16 查詢，計算輸出投影前的 Frobenius 誤差除以參考輸出範數，再平均各層和區塊。輸出 KL 與 PPL 則讓最後一頁的誤差跨層傳播。
- LongBench passage_retrieval_en 第 40–47 題沿用固定提示格式，最後一個提示 token 前壓縮歷史頁，貪婪生成最多 4 個 token，比較完整段落編號。這 8 題與既有評估有重疊，且 BF16 只答對 3 題，不能據此確立檢索安全性。
- 本輪為離線研究。未修改推論 API、CUDA Graph 或 Triton 核心。結果不可直接推估服務加速。

從 experiments/recoverable_kv 執行。CPU 核對需要 NumPy、SciPy，繪圖需要 Matplotlib。GPU 實驗沿用 [Full 環境](FULL.md#重現)，另需 LongBench 的 long.zip，可由 fetch_eval.py 下載。

```bash
python report_hash.py results/hash
MPLBACKEND=Agg python report_hash.py results/hash ../../assets/research/hash.svg
export PYTHONPATH="$(cd ../.. && pwd):$PYTHONPATH"
export MODEL=/path/to/Qwen3-0.6B
export DATA=/path/to/wikitext-2-raw-v1
export LONG_DIR=../../artifacts/hash-data
export SOLVER_PYTHON=python
python fetch_eval.py "$LONG_DIR"
python test_hash_groups.py
python hash_study.py "$MODEL" "$DATA" ../../artifacts/hash-run
python report_hash.py ../../artifacts/hash-run
```

[後續實驗](SELECTIVE.md)已完成選擇性聚合與原生 CUDA Graph 測試。
