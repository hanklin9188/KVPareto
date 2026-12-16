<img src="assets/research/overview.svg" width="100%" alt="KVPareto。8K 下 QC 31 相對 Compact 的吞吐提高 4.25%，常駐 KV 減少 14.02%，原生 PPL 增加 0.694%。">

[English](README.md) · [本機執行](#本機執行) · [研究索引](experiments/recoverable_kv) · [原始數據](experiments/recoverable_kv/results) · [繪圖原始碼](docs/figures)

## KVPareto · 在品質限制下選擇 KV 配置

**能否在保留 Compact 品質的同時，提高 CUDA Graph 推論吞吐？** KVPareto 基於 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)，量測跨層壓縮的交互作用，把不合格的組合轉成線性限制，再用混合整數線性規劃（MILP）選出記憶體預算內預估 GPU 耗時最低的配置。

| 8K · Batch 4 | 端到端吞吐 ↑ | KV MiB ↓ | 原生 KL ↓ | 檢索流失 ↓ |
|---|---:|---:|---:|---:|
| Compact · 基準 | 319.5 tok/s | 2,121 | 0.00130 | 0/78 |
| **QC 31 · 聯合搜尋** | **333.1 tok/s** | **1,824** | **0.00159** | **3/78** |
| GPU Tight · 速度最高 | 382.3 tok/s | 1,075 | 0.08272 | 41/78 |

<img src="assets/research/frontier.svg" width="100%" alt="左圖比較三輪端到端吞吐，右圖顯示 128 個預測位置的累積平均 KL。GPU Tight 最終達 0.08272，超過 0.002 上限。">

左圖圓點為三個程序各自的中位數，長條取三者中位數。右圖以對數刻度呈現四條固定序列的累積平均 KL，每八個預測位置取樣一次。虛線是最終平均值的上限。檢索測試另取 LongBench 128 題，計算 Compact 答對的 78 題中有多少流失。

**GPU Tight 最快，但流失 41 題。QC 31 只流失 3 題**，相對 Compact 吞吐提高 4.25%，KV 減少 14.02%。不過原生 PPL 增幅 0.694% 超過 0.5% 目標，檢索流失率的單側 95% 上界 9.64% 也高於 5%。建議先以 Compact 作為實測起點。

## 為什麼要量測跨層交互作用？

<img src="assets/research/qc_pipeline.svg" width="100%" alt="完整量測 64 組配置與 GPU Tight，加入品質限制，最小化 GPU 成本，再用原生引擎和留出資料驗證。">

只加總單組誤差會誤判 **64 種配置中的 21 種**，加入成對交互作用後仍誤判 15 種。完整量測六組開關的所有組合後，可用 **9 條線性限制**精確排除 29 種校準失敗的配置。

<details>
<summary>展開 64 種配置與一條限制式的實例</summary>

<img src="assets/research/search.svg" width="100%" alt="綠色為 35 個通過校準的配置，橘色為 29 個失敗配置。單一限制式排除八個框選配置。">

配置 8 未通過校準，多開一組壓縮操作後，配置 9 反而通過。若排除配置 8 的所有超集合便會錯失配置 9。九條限制式完整保留已測範圍內的 35 種合格配置，其中 QC 31 的預估 GPU 成本最低。能否泛化仍須由原生實驗另行驗證。

</details>

[理論與證明](experiments/recoverable_kv/QC_THEORY.md) · [求解器](experiments/recoverable_kv/qc_solve.py) · [消融與驗證](experiments/recoverable_kv/QC.md) · [原始紀錄](experiments/recoverable_kv/results/qc)

## Compact 在 8K 與 16K 的效能

以下是另一輪 Compact 與 BF16 的測試，兩者都使用 CUDA Graph。16K 下，**端到端吞吐由 131.63 增至 149.65 tok/s**，常駐 KV 從 7,168 降至 4,112 MiB，首個 token 的等待時間增加約 25 ms。

<img src="assets/research/performance.svg" width="100%" alt="比較 BF16、Adaptive 與 Compact 的端到端吞吐、Decode 吞吐和 KV 用量。">

| Compact 相對 BF16 | 端到端 | Decode | 常駐 KV | P95 解碼步長 |
|---|---:|---:|---:|---:|
| 8K | +11.16% | +19.98% | −40.81% | 8.94 → 7.50 ms |
| 16K | **+13.70%** | **+37.91%** | **−42.63%** | 15.10 → 11.08 ms |

單張 RTX 4080 SUPER，Qwen3-0.6B BF16 權重，四筆請求各產生 128 tokens。暖機後取三輪中位數。計時涵蓋排程、prefill、打包與解碼，排除載入、編譯與 graph capture。KV 用量不含讀取暫存。[測試方法](experiments/recoverable_kv/FULL.md) · [16K BF16](experiments/recoverable_kv/results/full/serving_16384_4_dense.json) · [16K Compact](experiments/recoverable_kv/results/full/serving_16384_4_compact.json)

## 從逐層配置到注意力運算

下圖為 Compact 的執行架構。QC 31 在部分層加入[融合聚合核心](experiments/recoverable_kv/FUSED.md)，並在執行前校準完整配置。

<img src="assets/research/architecture.svg" width="100%" alt="離線決定逐層精度。Prefill 與解碼共用固定緩衝區，注意力核心在 CUDA Graph 重播時直接解包。">

1. **選擇精度**　[校準程式](experiments/recoverable_kv/mixed_calibrate.py)為 28 層各評估 17 種格式。[求解器](experiments/recoverable_kv/mixed_plan.py)依記憶體和讀取時間預算決定 K、V 位元數與保護頁數。
2. **每頁打包一次**　頁面離開 BF16 尾段時，[串流核心](nanovllm/recoverable/stream.py)按通道量化 K、按 token 量化 V，保留全部 128 個通道。
3. **直接讀取**　[Triton 注意力核心](nanovllm/recoverable/kernels.py)在運算中解包，交由 BF16 Tensor Core 相乘。Graph 重播期間緩衝區位址固定。

<details>
<summary>展開 Compact 的 28 層配置與容量測試</summary>

<img src="assets/research/layers.svg" width="100%" alt="第 5、27 層使用 INT4 的 V，另有五層額外保護三頁。">

[Compact](experiments/recoverable_kv/results/full/compact.json) 只有兩層使用 INT4 的 V，五層額外保護最近 768 個 tokens。另一項 8K 測試將 KV 和讀取暫存限制在 3,584 MiB，可容納四筆 BF16 或[六筆 Compact 請求](experiments/recoverable_kv/results/full/serving_8192_6_compact.json)。這項比較改變了批次大小，未計入 prefill 工作區。

</details>

## 壓縮後的品質

Compact 的完整 WikiText-2 PPL 接近 BF16，但在 24 題 LongBench 段落檢索中有兩題失分。**重視檢索的工作負載建議先用 BF16**，再以實際文件驗證壓縮方案。

| 評估 | BF16 | Adaptive | Compact |
|---|---:|---:|---:|
| WikiText-2 raw · 完整測試 PPL ↓ | 19.1674 | 19.1679 | 19.1698 |
| C4 · 65,536 個預測 PPL ↓ | 30.3585 | 30.3537 | 30.3519 |
| PG-19 · 額外 16 篇節錄 PPL ↓ | 26.3513 | 26.3527 | 26.3565 |
| LongBench · 段落檢索分數 ↑ | 71.53 | 66.67 | 64.58 |
| Needle · 完全命中 ↑ | 6/45 | 6/45 | 6/45 |

語料 PPL 使用重建頁面與固定正確前文，生成和計時則用原生引擎。[評估方法與限制](experiments/recoverable_kv/FULL.md)

## 本機執行

```bash
git clone https://github.com/hanklin9188/KVPareto.git
cd KVPareto
```

請在獨立環境安裝，套件沿用上游的 `nanovllm` 匯入名稱。需要 Python 3.10–3.12、相容的 NVIDIA GPU、FlashAttention 和本機 Qwen3-0.6B BF16 權重。在 repo 根目錄執行 `pip install -e .`。串流模式使用單卡、256-token 頁，停用 prefix 共用。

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

在另一個 CPU 環境安裝 NumPy 和 SciPy 後，可從專案根目錄重算 QC 決策和核對 Compact 數據。

```bash
cd experiments/recoverable_kv
python report_qc.py results/qc > /tmp/kvpareto-qc.json
diff results/qc/summary.json /tmp/kvpareto-qc.json
python report_full.py results/full
python book_intervals.py results/full/full_pg.json
```

[GPU 重現步驟](experiments/recoverable_kv/FULL.md#重現) · [實驗腳本](experiments/recoverable_kv/run_full.sh) · [上游說明](UPSTREAM.md) · [MIT 授權](LICENSE)
