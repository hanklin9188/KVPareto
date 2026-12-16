<img src="assets/research/overview.svg" width="100%" alt="Recoverable KV Graph。16K、batch 4 下 Compact 相對 BF16，端到端吞吐增加 13.70%，解碼吞吐增加 37.91%，KV 快取減少 42.63%。">

[English](README.md) · [完整實驗報告](experiments/recoverable_kv/FULL.md) · [原始數據](experiments/recoverable_kv/results/full) · [本機執行](#本機執行) · [圖表原始碼](docs/figures)

**如果 CUDA Graph 的執行流程固定，減少 attention 讀取的 KV 資料量，能讓推論快多少？** 本專案以 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 為基礎，離線替 Qwen3-0.6B 的每一層選擇快取格式。推論時，Triton 核心把已封存的頁面打包，並在 attention 內直接解碼。BF16 基準與壓縮方案都使用 CUDA Graph。

## 效能提升

在 16K 上下文，Compact 讓**端到端吞吐從 131.63 提升到 149.65 tok/s**。單看解碼，吞吐從 270.46 升至 372.98 tok/s。代價是首個 token 的等待時間從 2.014 秒增至 2.039 秒。

<img src="assets/research/performance.svg" width="100%" alt="8K 與 16K 下比較 BF16、Adaptive 和 Compact。Compact 的端到端和解碼吞吐最高，KV 用量最低。">

| Compact 相對 BF16 | 端到端吞吐 | 解碼吞吐 | KV 用量 | 解碼單步 P95 |
|---|---:|---:|---:|---:|
| 8K | +11.16% | +19.98% | −40.81% | 8.94 → 7.50 ms |
| 16K | **+13.70%** | **+37.91%** | **−42.63%** | **15.10 → 11.08 ms** |

測試使用單張 RTX 4080 SUPER、BF16 模型權重、4 個並行請求，每個輸入長度為視窗長度減 128，固定生成 128 tokens。暖機後取三輪中位數。端到端時間包含排程、prefill、打包與解碼，排除模型載入、編譯及 graph capture。KV 用量不含讀取工作區與模型權重。[計時程式](experiments/recoverable_kv/serve_bench.py) · [16K 基準](experiments/recoverable_kv/results/full/serving_16384_4_dense.json) · [16K Compact](experiments/recoverable_kv/results/full/serving_16384_4_compact.json)

**同樣的容量能多服務多少請求？** 在 8K、KV 加讀取工作區上限 3,584 MiB 下，BF16 能放 4 個請求。[Compact 實測同時服務 6 個](experiments/recoverable_kv/results/full/serving_8192_6_compact.json)，使用 3,224.86 MiB，端到端達 350.14 tok/s。這組比較改變了 batch size，預算不含 prefill 暫存。

## 架構與資料流

<img src="assets/research/architecture.svg" width="100%" alt="離線校準 476 筆候選配置並決定每層格式。線上 prefill 與解碼共用分頁快取，保留 BF16 首尾頁，經 CUDA Graph 重播 attention。">

1. **離線選擇每層格式。** [校準程式](experiments/recoverable_kv/mixed_calibrate.py)對 28 層各評估 17 個候選，共 476 筆。以代表層量到的 GPU 讀取時間估算各配置成本。[整數規劃求解器](experiments/recoverable_kv/mixed_plan.py)在容量與讀取時間限制下，決定 K、V 位寬及近期頁數。
2. **封頁時打包一次。** [串流核心](nanovllm/recoverable/stream.py)保留 BF16 首頁與環形緩衝區內的近期頁。每頁有 256 tokens，離開緩衝區時，各 KV head 的 K 按頁內通道量化，完整維度 V 按 token 量化。
3. **重播時直接讀取。** [Attention 核心](nanovllm/recoverable/kernels.py)在 GPU 內解碼為 BF16，使用 Tensor Core 做矩陣乘法，再合併各頁結果。連續批次排程時，每個請求持有固定的緩衝區位址。

以下數據來自版本 `87070b0`。Compact 和 Adaptive 沿用當時的逐層配置。現行校準使用輸出投影誤差，另可選擇 [Fisher 與檢索限制](experiments/recoverable_kv/PREDICTIVE.md)。

<img src="assets/research/layers.svg" width="100%" alt="Compact 的 28 層配置。第 5 與 27 層的 V 使用 INT4，五層額外保留 3 頁 BF16。">

[Compact](experiments/recoverable_kv/results/full/compact.json) 的 V 有 25 層使用 INT8，第 5、27 層使用 INT4，第 21 層保留 BF16。另有五層多保留 768 個近期 tokens。[Adaptive](experiments/recoverable_kv/results/full/adaptive.json) 的容量預算較寬，12 層完整保留 BF16。若只把原本 8 層的 V 改成完整維度 INT4，[8K 吞吐為 280.95 tok/s](experiments/recoverable_kv/results/full/serving_8192_4_direct.json)，略低於 BF16 的 283.39。

## 品質與限制

| 評估項目 | BF16 | Adaptive | Compact |
|---|---:|---:|---:|
| WikiText-2 raw 完整 test PPL ↓ | 19.1674 | 19.1679 | 19.1698 |
| C4 樣本 65,536 個預測 PPL ↓ | 30.3585 | 30.3537 | 30.3519 |
| PG-19 新增 16 本書片段 PPL ↓ | 26.3513 | 26.3527 | 26.3565 |
| LongBench 段落檢索 ↑ | **71.53** | 66.67 | 64.58 |
| Needle 完全答對題數 ↑ | 6/45 | 6/45 | 6/45 |

**主要風險在段落檢索。** Compact 在 24 題中有兩題退步。三組方案在密碼檢索都只答對相同的六題。若產品高度依賴精確定位文件，建議先保留 BF16，再用實際文件驗證。語料 PPL 以分塊 teacher forcing 模擬封頁並還原至 BF16，生成與吞吐測試則走原生引擎。[完整任務、樣本數與限制](experiments/recoverable_kv/FULL.md)

## 檢索風險

新方案 Guarded 在 Fisher 目標上加入檢索限制。相對只限制容量與時間的 Predictive，另外 64 題平均分數漂移下降 10.5%，兩組答對同樣的 37 題。漂移差的配對區間跨過零。[原始數據與核實紀錄](experiments/recoverable_kv/results/predictive)

<img src="assets/research/predictive.svg" width="100%" alt="校準風險、實測漂移">

[離線 Hash 聚合實驗](experiments/recoverable_kv/HASH.md)在 55% 容量預算下減少了 35.16% 的 KV 向量。純 INT8 在 8 個測試區塊的輸出 KL 都較低。

[選擇性聚合與 Triton、CUDA Graph 實測](experiments/recoverable_kv/SELECTIVE.md)通過離線品質門檻。8K、batch 4 下，四層聚合比 Compact 少用 49.31 MiB KV，打包從 9.40 ms 增至 58.18 ms，端到端吞吐下降 3.41%。

[Triton 封頁融合與 GPU Tight MILP](experiments/recoverable_kv/FUSED.md)在 8K、batch 4 下達到 **372.38 tok/s**，比 Compact 快 15.74%，常駐 KV 減少 49.31%。原生 Top-1 與 BF16 的一致率由 99.41% 降至 85.35%，品質敏感時仍建議使用 Compact。

## 加入品質限制的 GPU 搜尋

[校準與原生實驗](experiments/recoverable_kv/QC.md) · [理論與證明](experiments/recoverable_kv/QC_THEORY.md) · [比較圖](assets/research/qc.svg)

新一輪 8K 對照中，9 條線性限制精確排除 64 種配置中的 29 種違規組合。配置 31 相對 Compact 吞吐提高 **4.25%**（319.5 → 333.1 tok/s），常駐 KV 減少 **14.02%**。原生 PPL 增幅 0.694% 超過 0.5% 門檻，檢索流失上界也超過 5%，因此保留 Compact。

## 本機執行

需要 Python 3.10–3.12、相容的 NVIDIA GPU、FlashAttention 和本機 Qwen3-0.6B BF16 權重。在 repo 根目錄執行 `pip install -e .`。串流模式使用單卡、256-token 頁，停用 prefix 共用。

```python
from nanovllm import LLM, SamplingParams

llm = LLM(
    "/path/to/Qwen3-0.6B",
    metric_cache="experiments/recoverable_kv/results/full/compact",
    metric_stream=True,
    max_model_len=8192,
    max_num_seqs=4,
    max_num_batched_tokens=32768,
)
prompt = "Summarize this document.\n" + "Example text. " * 500
print(llm.generate([prompt], SamplingParams(max_tokens=128))[0]["text"])
```

僅用 Python 標準函式庫即可在 CPU 核對數據。在 repo 根目錄執行下列命令。

```bash
cd experiments/recoverable_kv
python report_full.py results/full
python book_intervals.py results/full/full_pg.json
```

[GPU 重現步驟](experiments/recoverable_kv/FULL.md#重現) · [實驗腳本](experiments/recoverable_kv/run_full.sh) · [上游說明](UPSTREAM.md) · [MIT 授權](LICENSE)
