# KVPareto · 滿載 attention 與推論 API

[彙總](results/live/summary.json) · [每輪資料](results/live) · [重現](live_runs.sh) · [核心](../../nanovllm/recoverable/kernels.py) · [前一輪空槽實驗](ACTIVE.md)

**Batch 24 離線模式達 440.75 tok/s，超過先前的 431.77。** 同輪固定模型、QC7、排程與 sampling，只切換讀取器，431.41 → 440.75 tok/s（+2.16%）。互動模式達 406.07 tok/s，三輪最差 token 間隔 80.09 ms，首 token P95 仍達 5.28 秒。

![對照](../../assets/research/live-results.svg)

## 分開看系統收益與核心收益

| 實驗 | 端到端 tok/s（範圍） | Decode tok/s | PyTorch 配置峰值 |
|---|---:|---:|---:|
| B8 BF16 CUDA Graph | 309.54（308.65–313.94） | 534.37 | 8.58 GiB |
| B8 QC7 | 391.70（391.38–392.07） | 841.54 | 5.33 GiB |
| B24 QC7 查表 | 431.41（430.86–432.67） | 1,040.58 | 12.80 GiB |
| B24 QC7 直接定址 | 440.75（440.18–442.11） | 1,100.90 | 12.80 GiB |
| B24 QC7 交錯 | 406.07（405.04–406.74） | 與 prefill 交錯 | 13.35 GiB |

B8 的 26.54% 包括整個快取、排程和核心路徑。BF16 使用原生 CUDA Graph 且每輪清除 prefix 命中。兩者分程序執行，使用相同的八條輸入、batch 容量及 prefill 預算。B24 的 BF16 KV 理論需求為 24 × 8192 × 28 × 8 × 128 × 2 × 2 bytes = 21 GiB，超過這張卡的 16 GiB，因此不列 B24 BF16 推估速度。

B24 離線對照在同一程序建立兩份 graph，交替測量。兩者都啟用空槽提前退出；直接定址版還更換了 grid 順序及完整頁的載入路徑。互動模式另開程序，額外預留一條進行中 prompt 的每層 BF16 暫存。配置峰值含權重及工作區，並非 KV 大小。離線 decode 速率從最後一個請求拿到首 token 起，計算剩下 127 步，包含採樣與排程。

## 為什麼滿載也有效

![架構](../../assets/research/live-architecture.svg)

[空槽提前退出](ACTIVE.md)在所有槽都有請求時無法省去工作。本輪讓 25 個全寬 K8/V8 層沿頁號排列 Triton grid。每個 block 根據請求長度 L 判斷第 p 頁是否已封存。頁號從 0 開始，條件如下。

$$
p > 0 \quad \land \quad 256(p+1)<L.
$$

因此最後一頁即使剛好填滿，仍然保留 BF16，直到下一個 token 開啟新頁。設 g 是實體槽位與 KV head 的合併索引，P 是容量頁數。已壓縮頁的索引為 g(P−2)+p−1。直接定址不必讀取 packed flag 或 offset，也不用逐 token 遮罩已填滿的歷史頁。兩個 BF16 邊界頁仍檢查有效長度。沒有改動量化尺度和 attention 累加精度。

| 獨立量測 | 查表 | 直接定址 |
|---|---:|---:|
| [Nsight Systems](results/live/full.json) 每步 25 個 _mma_base 合計中位數 | 18.012 ms | 16.594 ms |
| [CUDA events](results/live/sweep.json) 固定位置整個 B24 graph replay | 20.697 ms | 19.561 ms |

Nsight 各捕捉一次完整 decode，每種共 127 步、3,175 個核心，核心中位時間降低 **7.87%**。未量測硬體計數器，不能據此推算實際 DRAM 利用率。另在開發用固定批次後端做[六組消融](live_sweep.py)，資料中的 config 依序表示頁號優先、直接定址、warp 數。每組 8 次 replay，排除暖機後取 5 組中位數。只換 grid 為 20.516 ms，只直接定址為 19.679 ms。4 warps 版本較慢且單次 hidden state 出現差異，採用 8 warps。

## 品質與使用限制

- **B8 對 BF16。** [BF16](results/live/bf16.json) 和 [QC7](results/live/qc7.json) 在 1,024 個固定位置的 PPL 為 22.78131 和 22.72365，KL 0.000995，Top-1 一致率 98.14%。兩者有輸出差異，這個抽樣不足以推論整體 PPL 改善。
- **B24 對 QC7 查表版。** 固定相同後續 token，在 3,072 個位置比對完整詞彙分布。[直接定址](results/live/quality.json)的 log-softmax 逐值相同，PPL 20.18866。[交錯版](results/live/pair.json) Top-1 一致率 100%，平均 KL 約 1.17 × 10⁻¹⁰。這些是配對檢查，不能當作完整 WikiText-2 測量。
- **使用方式。** 支援單卡 Qwen3-0.6B BF16、256-token 頁、1,536 至 8,192 的整頁視窗容量及 CUDA Graph。允許短 prompt、不同長度、跨頁、提早 EOS 與槽位重用。預設 4 槽，可指定 `max_num_seqs`。不指定 `kv_policy` 時維持 dense。互動版使用 `kv_schedule="interactive"`，可從 `add_request`、`step` 或 `generate` 進入。某些 step 只執行部分 prefill，回傳空的完成清單和零計數。`generate` 仍在全批結束後回傳結果。
- **互動代價。** 兩個 4,032-token 切片各執行兩個 14 層區間，保存 hidden state 與 residual。已完成的請求先解碼，未完成的槽位不參與解碼。三輪每輪只有 7/24 條同時符合首 token ≤1.5 秒和後續間隔 ≤100 ms。這些是引擎產出 token 的時間，不含網路。
- **分層資料。** 第 0、5、27 層各聚合為 192、128、192 個向量，第 5 層使用 K8/V4，其餘 K8/V8。這三層的 BF16 尾頁依延遲長度輪轉，換頁前先封存最舊頁。其餘 25 層保留完整向量數。套件內的 [96 KiB 投影](../../nanovllm/recoverable/qc7.bf16)取自既有校準，使用 `python live_export.py /path/to/geometry.pt /tmp/qc7.bf16` 可由相同校準資料重建。

## 重現

RTX 4080 SUPER，PyTorch 2.8.0+cu128，Nsight Systems 2025.6.3，WikiText-2 test。每條輸入 8,064 個 token，忽略 EOS 產生 128 個 token，從同一份前置分詞序列取樣。每種配置在一個程序內先暖機一輪、正式測三輪，報告中位數與最小到最大值。含 CPU token IDs 提交、prefill、打包、decode、採樣、回傳和文字解碼。排除初始分詞、載入、編譯與 capture。三輪範圍不是信賴區間。

在本目錄設定 MODEL、DATA、GPU 與新的 OUT。DATA 指向含 wikitext-test.arrow 的目錄，GPU 指向已安裝本專案、PyArrow 及研究依賴的 Python。完整重測需 nsys 支援 graph node tracing。B8 品質對照會暫存完整 BF16 參考分布。開發用六組消融另需舊 QC 校準資料，獨立於正式測試腳本。

```bash
bash live_runs.sh
python live_report.py
python live_figures.py
```

最後兩行以已發表的資料更新摘要與 SVG。原始數據包含暖機，正式比較一律排除第 0 輪。
