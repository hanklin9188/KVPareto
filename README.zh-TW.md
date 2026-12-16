# KVPareto

[English](README.md) · [實驗方法](experiments/recoverable_kv/FLAGSHIP.md) · [完整數據](experiments/recoverable_kv/FLAGSHIP_TABLES.md) · [CSV](experiments/recoverable_kv/results/flagship/summary.csv) · [本機執行](#本機執行) · [研究歷程](RESEARCH.zh-TW.md)

KVPareto 壓縮長文本推論的歷史 KV，並在 CUDA Graph 的 attention 核心內直接讀取。這份 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 分支整合 K8/V8 量化核心、逐層校準的 QC7 配置，以及交錯執行 Prefill 和 Decode 的排程器。

## 單張 RTX 4080 SUPER 上的 Llama 3.2-3B

**Batch 8 時，K8/V8 Offline 達 141.58 tok/s，比原版 BF16 CUDA Graph 提高 10.54%。** QC7 Offline 達 141.13 tok/s，取樣顯存峰值比 BF16 低 23.0%。vLLM FP8 KV 為 141.44 tok/s。三組的五輪測量範圍重疊。

![不同批次的端到端吞吐、純 Decode、整卡顯存峰值和 KV 池容量](assets/research/curves/overview.svg)

[九組架構完整折線圖](experiments/recoverable_kv/CURVES.md) · [20 頁 PDF](assets/research/curves/benchmark.pdf) · [原始端到端比較](assets/research/live-flagship.svg)

**排除 Prefill 後**，Batch 8 的 QC7 Offline 達 469.65 tok/s，比 BF16 的 354.44 提高 32.5%。vLLM FP8 為 475.91 tok/s。QC7 的 KV 池從 BF16 的 7,168 MiB 降至 3,617 MiB。[64 步純 Decode 圖與記憶體實測](experiments/recoverable_kv/RESIDENCY.md)

每組先暖機兩輪，再取五輪中位數。每條請求輸入 8,064 tokens，貪婪解碼 128 tokens。計時包含 Prefill、KV 打包和生成。Batch 12 僅原版 BF16 容量不足。vLLM BF16 和 TensorRT-LLM 各有 4 條、SGLang 有 5 條請求在其他請求完成後才收到首 token。vLLM FP8 和 KVPareto 四組壓縮配置都沒有這種延後開始的情形。

[逐輪時間與品質](experiments/recoverable_kv/results/flagship) · [延遲、顯存、SLO 與 GPU 數據](experiments/recoverable_kv/FLAGSHIP_TABLES.md) · [測試腳本](experiments/recoverable_kv/flagship.sh)

## 三項設計與實測

![從品質校準、KV 打包到圖重播，以及 Llama 的 28 層配置](assets/research/live-flagship-architecture.svg)

**Algorithm｜哪些層適合聚合？** 品質限制 MILP 選出 10 層做聚合。Batch 12 時 QC7 比 K8/V8 再省 405 MiB 常駐 KV，離線吞吐幾乎相同。代價是品質略降。在 512 個固定目標位置，BF16、K8/V8 Offline、QC7 Offline 的 PPL 依序為 5.95281、5.95294、5.98185。[校準、搜尋與檢索限制](experiments/recoverable_kv/LLAMA_QC.md)

**GPU Computing｜哪些運算變快？** 壓縮讀取核心在 attention 內進行反量化。在獨立的 Batch 4 分析中，QC7 將滿載 Decode 每步的 KV 讀取與歸約從 BF16 的 5.82 ms 降至 3.13 ms，MLP 投影仍需 6.55 ms。[Nsight 逐層分析](experiments/recoverable_kv/LLAMA_PROFILE.md)

**ML Systems｜誰在等待？** Batch 4 時，QC7 從 Offline 切換至 Interactive，最長 token 間隔從 1,919 降到 200 ms。首 token P95 從 2.41 升至 2.62 秒，吞吐從 118.42 降至 113.73 tok/s。這個負載下，所有引擎的達標請求數中位數都是零。門檻為 1.5 秒內收到首 token，且後續每次間隔都在 100 ms 內。

![Batch 4 九組延遲與達標率](assets/research/live-flagship-latency.svg)

**動態請求** 獨立使用 Azure 到達時間重播。先前的 K8/V8 官方引擎比較與 QC7 重播，在每種到達率下各有 16 條請求。[Azure 動態測試](experiments/recoverable_kv/SCALE.md) · [QC7 動態結果](experiments/recoverable_kv/LLAMA_QC.md#native-execution)

## 本機執行

使用 Python 3.10–3.12、相容的 CUDA、PyTorch、FlashAttention 與本機 BF16 權重。在獨立環境執行 `pip install -e .`。

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/path/to/Llama-3.2-3B", kv_policy="qc7", kv_schedule="interactive",
          max_num_seqs=4, max_model_len=8192)
print(llm.generate(["為什麼要壓縮 KV Cache？"], SamplingParams(max_tokens=128)))
```

設定 `kv_policy="k8v8"` 可使用統一量化，省略該參數則使用 BF16。設為 `kv_schedule="offline"` 可優先處理 Prefill。[重現實驗](experiments/recoverable_kv/FLAGSHIP.md#reproduce)另有貪婪解碼與串流測量腳本。

## 跨模型補充

先前的 Qwen3-0.6B 實驗採用獨立校準的 QC7 配置，Batch 8 端到端吞吐比原版 BF16 提升 **16.69%**。保留原本的[四組對照](experiments/recoverable_kv/FOUR.md)、[Batch 24 研究](experiments/recoverable_kv/LIVE.md)與[架構圖](assets/research/live-architecture.svg)。

[實驗索引](experiments/recoverable_kv) · [圖表程式](docs/figures) · [上游說明](UPSTREAM.md) · [MIT 授權](LICENSE)
