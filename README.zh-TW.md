# KVPareto

[English](README.md) · [本機執行](#本機執行) · [完整實測](experiments/recoverable_kv/LIVE.md) · [研究歷程](RESEARCH.zh-TW.md) · [圖表程式](docs/figures)

**KVPareto 壓縮長文本的 KV 頁面，讓單張 GPU 容納更多請求，並在 CUDA Graph 重播時直接讀取壓縮資料。** 這份 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 分支已將 QC7 整合至 `LLM.generate`。

![Batch 8 對照 BF16 CUDA Graph 提升 26.54%，Batch 24 直接定址比原讀取器提升 2.16%。](assets/research/live-results.svg)

**改善來自哪裡？** Batch 8 相較 BF16 CUDA Graph，QC7 吞吐提升 **26.54%**，PyTorch 配置峰值從 8.58 降到 5.33 GiB。Batch 24 固定 QC7 配置，只換讀取路徑再提升 **2.16%**。先前離線的 431.77 tok/s 保留在[歷史測量](experiments/recoverable_kv/INTERLEAVE.md)。

**品質代價。** Batch 8 的 WikiText-2 樣本共 1,024 個預測位置，BF16 與 QC7 的 PPL 分別為 22.7813、22.7237，KL 為 0.000995，Top-1 一致率 98.14%。樣本不足以推論整體品質提升。Batch 24 單獨更換讀取器，3,072 個位置的完整對數機率向量逐值相同。[原始數據](experiments/recoverable_kv/results/live)

## QC7 如何運作

[品質限制搜尋](experiments/recoverable_kv/QC.md)選擇在哪些層聚合相似的 Key。其餘 25 層將完整歷史頁存為 INT8，首尾頁保留 BF16。讀取器根據槽位、KV head 和頁號直接推算位址，省去兩次中繼資料讀取。空槽提前退出，有效頁在 attention 內反量化。

![QC7 資料路徑與 Nsight 滿載分析，25 個 attention 核心耗時從 18.01 降至 16.59 ms。](assets/research/live-architecture.svg)

## 如何選擇排程

| Batch 24 | 輸出 tok/s ↑ | 首 token P95 ↓ | 最差 token 間隔 ↓ |
|---|---:|---:|---:|
| 離線 | **440.75** | **4.14 秒** | 3,882 ms |
| 互動 | 406.07 | 5.28 秒 | **80.09 ms** |

互動模式會暫停 prefill，讓已就緒的請求繼續生成，代價是吞吐降低 7.87%。24 條請求同時抵達時，每輪只有 7 條同時達到首 token ≤1.5 秒、後續間隔 ≤100 ms。吞吐與 P95 取暖機後三輪中位數，最差間隔涵蓋所有三輪。

## 本機執行

使用 Python 3.10–3.12、CUDA GPU、相容的 PyTorch 和 FlashAttention，以及本機 Qwen3-0.6B BF16 權重。請在獨立環境執行 `pip install -e .`。

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-0.6B", kv_policy="qc7", kv_schedule="offline")
outputs = llm.generate(["為什麼要壓縮 KV Cache？"], SamplingParams(max_tokens=128))
print(outputs[0]["text"])
```

改用 `kv_schedule="interactive"` 即可交錯執行。QC7 預設 4 個槽位、8,192 tokens 視窗。顯存足夠時可設 `max_num_seqs=24` 重現大批次實驗。QC7 限單卡，套件已包含校準投影。省略 `kv_policy` 會沿用原始 dense 路徑。

[重現腳本](experiments/recoverable_kv/live_runs.sh) · [實驗索引](experiments/recoverable_kv) · [上游說明](UPSTREAM.md) · [MIT 授權](LICENSE)
