# KVPareto

[English](README.md) · [本機執行](#本機執行) · [完整實測](experiments/recoverable_kv/LIVE.md) · [研究歷程](RESEARCH.zh-TW.md) · [圖表程式](docs/figures)

**KVPareto 壓縮長文本的 KV 頁面，讓單張 GPU 容納更多請求，並在 CUDA Graph 重播時直接讀取壓縮資料。** 這份 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 分支已將 QC7 整合至 `LLM.generate`。

![Batch 8 四組 CUDA Graph 比較。QC7 加 Token × Layer 排程達 365.80 tok/s。](assets/research/live-four-way.svg)

**Batch 8 的主要收益來自 QC7。** 同樣使用 Token × Layer 排程，換成 QC7 後吞吐提升 **23.47%**。相較原版 BF16 CUDA Graph，整體吞吐提升 **16.69%**，PyTorch 配置峰值下降 **31.50%**。Early Exit 讓空槽提前退出，這次未觀察到額外加速。

**排程讓輸出更連續。** 相較原版，第三組最長停頓從 1,057 降到 68 ms，代價是 P95 首 token 多等 180 ms。首 token 在 1.5 秒內且後續間隔都在 100 ms 內的請求從 2/8 增至 7/8。

[逐請求時間線](assets/research/live-four-timeline.svg) · [四組實驗與品質](experiments/recoverable_kv/FOUR.md) · [原始數據](experiments/recoverable_kv/results/four_way)

## Qwen3-0.6B 的 QC7 如何運作

[品質限制搜尋](experiments/recoverable_kv/QC.md)選擇在哪些層聚合相似的 Key。其餘 25 層將完整歷史頁存為 INT8，首尾頁保留 BF16。讀取器根據槽位、KV head 和頁號直接推算位址，省去兩次中繼資料讀取。空槽提前退出，有效頁在 attention 內反量化。

![QC7 資料路徑與 Nsight 滿載分析，25 個 attention 核心耗時從 18.01 降至 16.59 ms。](assets/research/live-architecture.svg)

## 如何選擇排程

| Batch 24 | 輸出 tok/s ↑ | 首 token P95 ↓ | 最差 token 間隔 ↓ |
|---|---:|---:|---:|
| 離線 | **440.75** | **4.14 秒** | 3,882 ms |
| 互動 | 406.07 | 5.28 秒 | **80.09 ms** |

互動模式會暫停 prefill，讓已就緒的請求繼續生成，代價是吞吐降低 7.87%。24 條請求同時抵達時，每輪只有 7 條同時達到首 token ≤1.5 秒、後續間隔 ≤100 ms。吞吐與 P95 取暖機後三輪中位數，最差間隔涵蓋所有三輪。

## Llama 3.2-3B · QC7 重新校準

**同樣採用交錯排程與空槽提前退出，QC7 比 K8/V8 再省 6.95% KV 空間。** 四條 8K 請求的吞吐中位數提高 1.59%，三輪測量範圍重疊。4 倍到達率時 K8/V8 較快。QC7 在留出樣本的 PPL 比 BF16 高 0.264%，KL 為 0.001849。

![Llama 逐層配置、KV 容量、吞吐與品質](assets/research/live-llama-qc7.svg)

[校準、MILP 與執行方式](experiments/recoverable_kv/LLAMA_QC.md) · [Nsight Systems 耗時分解](experiments/recoverable_kv/LLAMA_PROFILE.md) · [原始數據](experiments/recoverable_kv/results/llama_qc)

### 先前的 K8/V8 與官方引擎對照（獨立測試）

四條 8K 請求同時抵達時，K8/V8 搭配交錯排程與空槽提前退出達 **116.77 tok/s**，vLLM 為 **112.11**。Azure 到達率提高至 4 倍時，vLLM 吞吐較高，KVPareto 同時符合兩項延遲門檻的請求有 **13/16**，vLLM 為 **10/16**。每種動態負載只重播一次。

[比較 vLLM、SGLang 與 TensorRT-LLM](experiments/recoverable_kv/SCALE.md) · [各組延遲表](experiments/recoverable_kv/SCALE_TABLES.md)

## 本機執行

使用 Python 3.10–3.12、CUDA GPU、相容的 PyTorch 和 FlashAttention，以及本機 Qwen3-0.6B BF16 權重。請在獨立環境執行 `pip install -e .`。

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-0.6B", kv_policy="qc7", kv_schedule="offline")
outputs = llm.generate(["為什麼要壓縮 KV Cache？"], SamplingParams(max_tokens=128))
print(outputs[0]["text"])
```

BF16 與 QC7 都支援 `kv_schedule="interactive"`。重現第三組時設 `max_num_seqs=8`、`kv_early_exit=False`，第四組使用預設值 `True`。QC7 預設 4 個槽位、8,192 tokens 視窗。顯存足夠時可設 `max_num_seqs=24` 重現大批次實驗。QC7 限單卡，套件已包含校準投影。省略 `kv_policy` 會沿用原始 dense 路徑。

[四組重測](experiments/recoverable_kv/four_runs.sh) · [大批次重測](experiments/recoverable_kv/live_runs.sh) · [實驗索引](experiments/recoverable_kv) · [上游說明](UPSTREAM.md) · [MIT 授權](LICENSE)
