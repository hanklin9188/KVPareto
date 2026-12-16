# Selective Recoverability-Guided KV Aggregation

[KVPareto](../../README.md) · [繁體中文首頁](../../README.zh-TW.md) · [研究索引](README.md)

[逐層求解](selective_plan.py) · [品質審核](report_selective.py) · [Triton 核心](selective_kernel.py) · [原始數據](results/selective) · [重跑腳本](run_selective.sh)

**部署建議維持 Compact。** 只對四層聚合，能減少 3.18% KV 向量，且通過本輪品質門檻。原生 CUDA Graph 測試卻顯示打包多花 48.78 ms，端到端吞吐下降 3.41%。三輪的 decode 差異方向不一致。

![Compact and Select 3 packing time, decode and end-to-end throughput](../../assets/research/selective.svg)

## 如何選層

1. 凍結 [Compact](results/full/compact/allocation.json) 全部 28 層的 K/V 位寬和近期保護頁數。保留 BF16 第 21 層。歷史頁沿用 [Guided 分組](HASH.md)。
2. 使用 WikiText-2 validation 第一段 8K 建立 Query 投影，後續四段各取最後 128 個查詢。每層以原本的 Compact 輸出為參考，計算輸出投影後的相對平方誤差。每頁從 256 降到 128 時，四段平均誤差最低的七層依序為 5、0、27、7、10、15、17。層號從 0 開始。
3. [MILP](results/selective/grid.json) 最小化各層平均誤差之和，只允許這七層在 256、224、192、128 中選擇。首尾 BF16 頁也納入向量預算。主方案 Select 3 目標是全模型至少減少 3%，另測 1% 和 6%。向量數沒有換算成延遲。

| Select 3 層號 | 每歷史頁代表數 | K / V | 額外近期 BF16 頁 |
|---|---:|---|---:|
| 0 | 192 | INT8 / INT8 | 0 |
| 5 | 128 | INT8 / INT4 | 3 |
| 7 | 224 | INT8 / INT8 | 0 |
| 27 | 224 | INT8 / INT4 | 0 |

其餘 24 層保留 Compact 路徑。[全部逐層配置](results/selective/plans.json)

## 第一階段　品質門檻

在 GPU 核心開發前設定三項條件。相對 Compact 的 PPL 增幅上限 0.5%，對 BF16 的平均輸出 KL 增量上限 0.0005，並且不能失去任何 Compact 答對的檢索題。以點估計判斷。這是開發門檻，無法證明統計等效或保證部署安全。

| 方案 | 減少向量 | 8K 離線 KV MiB | PPL ↓ | KL ↓ | 檢索 |
|---|---:|---:|---:|---:|---:|
| BF16 | 0% | 896.00 | 19.2566 | 0 | 19/32 |
| Compact | 0% | 530.22 | 19.2584 | 0.001141 | 19/32 |
| Select 1 | 1.17% | 525.83 | 19.2667 | 0.001093 | 19/32 |
| **Select 3** | **3.18%** | **518.08** | **19.2622** | **0.001201** | **19/32** |
| Select 6 | 6.11% | 505.34 | 19.2515 | 0.001551 | 19/32 |

- [WikiText-2 raw test](results/selective/windows.json) 從第 9 至 24 個不重疊的 8,193-token 區塊取最後 128 個預測，共 2,048 個。與前次 Hash 研究的前八段分開。沿用 dense prefill、群組等價展開及末頁 teacher forcing，PPL 僅代表這些尾段。容量是單一請求的資料量，含量化尺度和顯式 count。
- [配對 bootstrap](results/selective/summary.json) 以區塊為單位重抽 20,000 次。Select 3 的 PPL 相對差為 +0.0196%，95% 區間為 −0.2019% 至 +0.2526%。KL 差為 +0.000060，區間為 −0.000013 至 +0.000152。Select 6 的 KL 差上界 0.000568 超過工程門檻。
- [LongBench passage retrieval](results/selective/retrieval.json) 取第 104–135 題，固定格式後生成完整段落編號。三組均未丟失 Compact 的 19 個正確答案。樣本有限，這些題目曾出現在較早的專案實驗。

## 第二階段　固定批次原生推論

[測量程式](serve_bench.py)只在指定 Select 模式的獨立程序替換選定層。PyTorch 在 prefill 期間完成雜湊、分組與打包。Triton 在 decode 時直接讀取 INT8 K 及 INT8 或 INT4 V，將歷史代表向量連續分成 256 筆一組，跨頁讀取對應的量化尺度。前 256−N 組為配對，其他組為單一 token，因此可直接推知哪些 logits 應加 log(2)，免存 count。BF16 首尾頁獨立讀取，套用分塊 softmax 歸併。輸入、工作區與輸出都由固定地址的 CUDA Graph 重播。

限定 Qwen3-0.6B、RTX 4080 SUPER、batch 4、8K、等長輸入 8,064 tokens、固定輸出 128 tokens。Select 只支援最後一頁內追加，未支援跨頁生成或連續批次。一般推論 API 維持原狀。

| 方案 | 常駐 KV MiB | 打包 ms | Decode tok/s | 端到端 tok/s | 原生 PPL | 原生 KL |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 3584.00 | 0 | 445.84 | 279.01 | 16.6579 | 0 |
| Compact | 2121.21 | 9.40 | 556.99 | 318.45 | 16.6195 | 0.001298 |
| Select 1 | 2103.23 | 31.90 | 571.09 | 318.08 | 16.6740 | 0.001072 |
| **Select 3** | **2071.89** | **58.18** | **553.20** | **307.59** | **16.6735** | **0.001165** |
| Select 6 | 2020.41 | 96.09 | 565.55 | 304.07 | 16.6837 | 0.001561 |

每個程序先暖機一輪，再取三輪中位數。Compact 與 Select 3 交錯跑三個獨立程序，表列各程序中位數的中位數。其他方案各一個程序，僅供探索。原生品質測量以同一批四段 WikiText 強制輸入，共 512 個預測，與離線樣本部分重疊。吞吐包含排程、prefill 及輸出整理，排除模型載入、離線校準、編譯和 graph capture。打包事件包含在 prefill 中。

| 程序輪次 | Compact decode | Select 3 decode | Compact 端到端 | Select 3 端到端 |
|---|---:|---:|---:|---:|
| 1 | 556.99 | 526.47 | 318.45 | 299.48 |
| 2 | 535.74 | 553.20 | 311.42 | 307.59 |
| 3 | 558.63 | 582.52 | 318.56 | 315.99 |

[完整量測](results/selective/profile.json)顯示 Select 3 常駐 KV 少 49.31 MiB，PyTorch 峰值配置卻由 4,221.41 增至 5,009.59 MiB。常駐 KV 排除投影、分組暫存及 reader 工作區。峰值包含初始化與暫存。Prefill 中位數由 695.51 增至 746.11 ms。建議下一輪先減少分組中間張量及封頁時間，再考慮跨頁支援。

## 重現與驗證

在 experiments/recoverable_kv 目錄執行。CPU 核對需 SciPy、NumPy，繪圖另需 Matplotlib。GPU 環境沿用 [Hash 實驗](HASH.md)，LONG_DIR 必須含 long.zip。

```bash
python test_selective.py
python report_selective.py results/selective
MPLBACKEND=Agg python selective_benchmark.py results/selective ../../assets/research/selective.svg

export MODEL=/path/to/Qwen3-0.6B
export DATA=/path/to/wikitext-2-raw-v1
export LONG_DIR=/path/to/longbench
export SOLVER_PYTHON=python
export OUT=../../artifacts/selective-replay
bash run_selective.sh
```

[CUDA Graph 對照測試](test_selective_gpu.py)涵蓋七種格式、逆序槽位以及 128 步追加。第 1、64、128 步對照展開後的 PyTorch attention，最大絕對誤差為 [0.000281](results/selective/kernel.txt)。

[後續研究](FUSED.md)已融合歷史頁寫入，並在 Tight MILP 中加入實測 GPU 成本。
