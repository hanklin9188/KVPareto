> 歷史研究資料 · [目前推論成果](README.zh-TW.md)

<img src="assets/research/overview.svg" width="100%" alt="KVPareto · 8K 下 QC 31 相對 BF16 CUDA Graph 的端到端吞吐提高 22.80%，解碼吞吐提高 40.89%，常駐 KV 減少 49.11%。">

[專案首頁](README.zh-TW.md) · [English](RESEARCH.md) · [本機執行](#本機執行) · [研究索引](experiments/recoverable_kv) · [原始數據](experiments/recoverable_kv/results) · [繪圖原始碼](docs/figures)

## KVPareto · 在品質限制下選擇 KV 配置

**相較原生 BF16 CUDA Graph，QC 31 將端到端吞吐從 271.2 提升至 333.1 tok/s。** 兩者均使用同一份 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 分支與 CUDA Graph 重播。基準保留未壓縮的 BF16 K、V，KVPareto 則離線選擇層群配置，並用融合 Triton 核心打包 KV 頁面。

| 8K · Batch 4 | 端到端吞吐 ↑ | 解碼吞吐 ↑ | KV MiB ↓ | 原生 PPL ↓ | KL ↓ |
|---|---:|---:|---:|---:|---:|
| BF16 CUDA Graph | 271.2 tok/s | 432.7 tok/s | 3,584 | 16.6579 | 0 |
| Compact | 319.5 tok/s | 568.1 tok/s | 2,121 | 16.6195 | 0.00130 |
| **QC MILP · 31** | **333.1 tok/s** | **609.6 tok/s** | **1,824** | **16.7349** | **0.00159** |
| GPU Tight | 382.3 tok/s | 804.6 tok/s | 1,075 | 17.8501 | 0.08272 |

<img src="assets/research/frontier.svg" width="100%" alt="BF16 CUDA Graph 端到端吞吐為 271.2 tok/s，QC 31 達 333.1 tok/s，相對 BF16 的最終平均 KL 為 0.00159。">

[BF16](experiments/recoverable_kv/results/qc/serving_8192_4_dense.json) 測一個獨立程序，其餘各三個。圓點為各程序暖機後三次計時的中位數，長條再取程序間中位數。每筆請求輸入 8,064、輸出 128 tokens，計時包含 prefill、打包與解碼，排除 graph capture。右圖呈現四條固定序列的累積平均 KL。BF16 對自身的 KL 為零，無法畫在對數軸上。[QC 31 紀錄](experiments/recoverable_kv/results/qc/serving_8192_4_qc.json) · [比較數據](experiments/recoverable_kv/results/qc/summary.json)

**系統與配置的收益分開看。** 相對 BF16 的 22.80% 提升來自整套快取設計。以已經壓縮的 Compact 為對照，QC 31 再提高 4.25% 吞吐，常駐 KV 再減少 14.02%。

**品質限制。** 原生 PPL 相對 BF16 增加 0.462%，相對 Compact 增加 0.694%，未能同時滿足兩者的 0.5% 上限。128 題檢索中，Compact 答對 78 題，QC 31 流失其中 3 題，GPU Tight 流失 41 題。QC 31 流失率的單側 95% 上界 9.64% 高於 5% 目標。本輪未測 BF16 檢索。

### 讓 24 槽 CUDA Graph 跳過空槽的 attention

**[活躍請求實驗](experiments/recoverable_kv/ACTIVE.md)** · [核心計時](experiments/recoverable_kv/results/active_graph/attention.json) · [串流介面](experiments/recoverable_kv/active_serve.py)

在 4,032 tokens × 14 層的排程中，空槽提前退出讓同輪 QC7 吞吐中位數從 **335.86 提升至 389.38 tok/s（+15.94%）**。3,072 個位置的 Top-1 全部與原版 QC7 一致。三輪各有 7/24 條請求同時達到兩項延遲要求，首 token P95 仍需 5.51 秒。

<img src="assets/research/active.svg" width="100%" alt="單請求 graph replay 與不同活躍數的 decode attention 成本。">

### 生成更平順，要付出多少吞吐量？

固定 QC7 與 batch 24，每完成兩條 prompt 就執行一次 decode，最長停頓的中位數從 **3,867 降到 372 ms**，吞吐降低 **2.22%**。改用 2,016-token 分段，24 條請求的 token 間隔都在 100 ms 內，但只有 5 條也在 1.5 秒內收到第一個 token。

[排程實驗](experiments/recoverable_kv/INTERLEAVE.md) · [逐 token 時間戳](experiments/recoverable_kv/results/interleave) · [串流介面](experiments/recoverable_kv/interleave_serve.py)

<img src="assets/research/interleave.svg" width="100%" alt="七種 QC7 排程的吞吐與停頓時間。">

**[逐層排程實驗](experiments/recoverable_kv/UNIFIED.md)** 將 prompt 分成兩段，每 14 層執行一次 decode，達 **345.80 tok/s**，三輪最差停頓為 83.63 ms。24 條中同時達標的請求從上一輪的 5 條增至 6 條，3,072 個位置的 Top-1 全部與 QC7 一致。首 token P95 仍達 5.92 秒。

### 放大 batch 後，哪些配置能通過品質門檻？

相同 batch 8，**QC7 達 392.22 tok/s，較 BF16 CUDA Graph 的 322.07 提升 21.78%**。QC31 更快，但壓力 KL 超標。QC7 在 batch 24 達 431.37 tok/s，觀測最大 token 間隔達 3.95 秒，適合離線處理。

[容量、核心與選擇方法](experiments/recoverable_kv/EXECUTION.md) · [效能數據](experiments/recoverable_kv/results/execution/summary.json) · [原生圖形複驗](experiments/recoverable_kv/results/execution/verification.json)

<details>
<summary>展開吞吐量、顯存與第二個 token 等待時間</summary>

<img src="assets/research/execution.svg" width="100%" alt="各批次的吞吐量、峰值保留顯存與 QC31 的 token 間隔。">

</details>

### 直接測最終 logits 能預測生成品質嗎？

八個探針位置預測四個模型的 KL 都會下降，第一輪原生測試只有 Llama 3.2 3B 改善。沒有交換方案通過事前驗證門檻。[實驗設計與 3B 追加測試](experiments/recoverable_kv/OUTPUT.md) · [逐層敏感度](experiments/recoverable_kv/results/output/summary.json)

### 逐層配置能超越固定 K8/V4 嗎？

**Llama 3.2 3B、4K** 下，逐層方案節省 **53.65%** 常駐 KV，吞吐量從 BF16 CUDA Graph 的 184.74 提升至 **188.66 tok/s**。相同容量下，固定 K8/V4 達到 187.93 tok/s 且 KL 更低。兩者的 0.39% 速度差距不足以證明逐層搜尋有獨立優勢。四個模型在同容量下，都是固定 K8/V4 的平均測試 KL 較低。

[四模型研究](experiments/recoverable_kv/LAYER.md) · [原始數據](experiments/recoverable_kv/results/layer) · [MILP](experiments/recoverable_kv/layer_solver.py)

<details>
<summary>展開實際逐層配置與同容量 KL 比較</summary>

<img src="assets/research/layer.svg" width="100%" alt="四模型逐層位元分配與固定 K8/V4 的測試 KL。">

</details>

### K8/V4 能跨模型保留品質嗎？

同樣 KV 容量下，K4/V8 的驗證 KL 是 K8/V4 的 **5.6–9.3 倍**。相對各自的 BF16 CUDA Graph，K8/V4 節省 **56.7–57.5%** KV，吞吐量提升 **3.1–5.3%**。Llama 和 Qwen 通過語言品質檢查，SmolLM2 的兩項壓力測試都超標。段落檢索的 BF16 答對樣本太少，三者都未通過檢索風險門檻。

[三模型實驗與限制](experiments/recoverable_kv/PORTABLE.md) · [原始數據](experiments/recoverable_kv/results/portable) · [自適應搜尋](experiments/recoverable_kv/portable_lazy.py)

<img src="assets/research/portable.svg" width="100%" alt="三模型的原生吞吐量、同容量驗證 KL 與最差測試批次 PPL 變化。">

### 原生批次驗證改變了什麼？

[原生 CUDA Graph 搜尋](experiments/recoverable_kv/LOOP.md)發現，QC 31 的平均 KL 合格，但其中一批超標。收緊驗證門檻後選出 **QC 7**。相對各自同輪的 BF16，QC 7 在探索性測試與追加文本的端到端吞吐分別提高 **16.06%** 和 **19.49%**，常駐 KV 減少 **47.41%**。重用檢索樣本中，Compact 原本答對的 78 題均保留。此處與頁首為不同輪測試。

<details>
<summary>展開稀疏交互作用與三模型量化比較</summary>

<img src="assets/research/loop.svg" width="100%" alt="一階模型的未見配置誤判率最低，QC 7 追加兩批均通過 KL 目標，三模型在 2K 下 K8/V4 都通過。">

V、T、C 分別代表驗證、測試與追加確認批次。這組早期 8K 交互作用實驗只測 Qwen3，2K 比較涵蓋 Qwen3、Llama 3.2、SmolLM2 的重建 KV 語言品質。

</details>

## 為什麼要量測跨層交互作用？

<img src="assets/research/qc_pipeline.svg" width="100%" alt="完整量測 64 組配置與 GPU Tight，加入品質限制，最小化 GPU 成本，再用原生引擎和留出資料驗證。">

只加總單組誤差會誤判 **64 種配置中的 21 種**，加入成對交互作用後仍誤判 15 種。完整量測六組開關的所有組合後，可用 **9 條線性限制**精確排除 29 種校準失敗的配置。

<details>
<summary>展開 64 種配置與一條限制式的實例</summary>

<img src="assets/research/search.svg" width="100%" alt="綠色為 35 個通過校準的配置，橘色為 29 個失敗配置。單一限制式排除八個框選配置。">

配置 8 未通過校準，多開一組壓縮操作後，配置 9 反而通過。若排除配置 8 的所有超集合便會錯失配置 9。九條限制式完整保留已測範圍內的 35 種合格配置，其中 QC 31 的預估 GPU 成本最低。能否泛化仍須由原生實驗另行驗證。

</details>

[理論與證明](experiments/recoverable_kv/QC_THEORY.md) · [求解器](experiments/recoverable_kv/qc_solve.py) · [消融與驗證](experiments/recoverable_kv/QC.md) · [原始紀錄](experiments/recoverable_kv/results/qc)

### 自適應 MILP 搜尋

**離線校準平均耗時從 110.30 秒降到 23.60 秒**。兩輪 GPU 實驗反轉執行順序，除了必要的 Compact、BF16 基準，只查詢 GPU Tight、63、31 三個候選，就找回完整校準選出的 QC 31。這項節省只適用於離線搜尋。

<details>
<summary>為何單調模型在 64 種配置中至少會誤判 15 種？</summary>

<img src="assets/research/adaptive.svg" width="100%" alt="跨層交互作用階數、不同 KL 門檻的查詢次數與未見配置誤判率。">

有 15 對互不重疊的配置在新增開關後由失敗變成通過，單調模型每對至少錯一個。另有剛好修改 15 個標籤就能符合單調性的構造。主動選樣未能穩定勝過隨機選樣，搜尋因此只排除已證實違規的候選。

</details>

[證明與實驗](experiments/recoverable_kv/ADAPTIVE.md) · [GPU 搜尋](experiments/recoverable_kv/adaptive_search.py) · [計時紀錄](experiments/recoverable_kv/results/adaptive/timing.json)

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
