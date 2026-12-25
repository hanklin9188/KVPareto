# KVPareto

[Llama 3.2-3B 一鍵實驗與離線報告](LLAMA_SUITE.md)

[English](README.md) · [實驗方法](experiments/recoverable_kv/FLAGSHIP.md) · [完整數據](experiments/recoverable_kv/FLAGSHIP_TABLES.md) · [CSV](experiments/recoverable_kv/results/flagship/summary.csv) · [本機執行](#本機執行) · [研究歷程](RESEARCH.zh-TW.md)

KVPareto 壓縮長文本推論的歷史 KV，並在 CUDA Graph 的 attention 核心內直接讀取。這份 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 分支整合 K8/V8 量化核心、逐層校準的 QC7 配置，以及交錯執行 Prefill 和 Decode 的排程器。

[第二階段研究設計](experiments/transformer_pareto/phase2/) · [URTC 與開源框架比較](experiments/transformer_pareto/results/unified/) · [全模型壓縮研究與消融結果](experiments/transformer_pareto/RESULTS.md) · [重現指令](experiments/transformer_pareto/README.md)

## 單張 RTX 4080 SUPER 上的 Llama 3.2-3B

每條固定批次請求輸入 8,064 tokens，生成 128 tokens。每組暖機兩輪，再量五輪。吞吐取中位數，最長間隔取最大值。品質與 Nsight 各自獨立測量。

[八張圖 PDF](assets/research/findings/findings.pdf) · [完整圖集](experiments/recoverable_kv/CURVES.md) · [架構圖](#系統架構)

### 1. 交錯排程讓最長 token 間隔縮短 96.98%

![交錯排程讓最長 token 間隔縮短 96.98%](assets/research/findings/gap.svg)

Batch 12 時，QC7 從 Offline 切到 Interactive，最長間隔從 7,061 ms 降至 **214 ms**。vLLM FP8 為 670 ms。代價是端到端吞吐下降 6.26%，首 token 的 P95 等待時間從 7.26 秒升到 8.12 秒。 [實驗紀錄](experiments/recoverable_kv/FLAGSHIP_TABLES.md)

### 2. QC7 的 KV 池容量比 BF16 少 49.54%

![QC7 的 KV 池容量比 BF16 少 49.54%](assets/research/findings/kv.svg)

Batch 8 時，兩種 QC7 模式都預留 **3,617 MiB**，BF16 為 7,168 MiB。vLLM FP8 的 KV 池有 7,624 MiB，實際分配峰值為 3,584 MiB。各框架預留策略不同，QC7 Offline 相對 BF16 的整卡取樣峰值降幅為 23.0%。 [實驗紀錄](experiments/recoverable_kv/RESIDENCY_TABLES.md)

### 3. 壓縮對困惑度有多少影響？

![壓縮對困惑度有多少影響？](assets/research/findings/quality.svg)

七組架構在相同的 512 個位置預測下一個 token。BF16 的 PPL 為 5.95281，兩種 QC7 模式都是 **5.98185**，SGLang 為 5.95469，vLLM FP8 為 5.98702。這份短樣本只能比較本次續文。 [實驗紀錄](experiments/recoverable_kv/FLAGSHIP_TABLES.md#teacher-forced-quality)

### 4. KV 讀取與歸約耗時降低 46.31%

![KV 讀取與歸約耗時降低 46.31%](assets/research/findings/kernel.svg)

Batch 4 滿載時，每次重播的 KV 讀取與歸約從 5.822 ms 降至 **3.126 ms**。整張圖的核心總耗時降低 17.15%。此處只比較有相同核心分類的兩條原生路徑，圖 6 再比較各框架的重播時間。 [實驗紀錄](experiments/recoverable_kv/LLAMA_PROFILE.md)

### 5. 穩態 Decode 吞吐比 BF16 提高 32.5%

![穩態 Decode 吞吐比 BF16 提高 32.5%](assets/research/findings/decode.svg)

等全部請求完成 Prefill 後，量測連續 64 步。Batch 8 的 QC7 Offline 達 **469.65 tok/s**，BF16 為 354.44，vLLM FP8 為 475.91。SGLang 在 Batch 8 分波執行，曲線止於 Batch 4。計入 Prefill 與打包後，QC7 對 BF16 的增幅為 10.2%。 [實驗紀錄](experiments/recoverable_kv/RESIDENCY.md)

### 6. 各框架的 CUDA Graph 重播需要多久？

![各框架的 CUDA Graph 重播需要多久？](assets/research/findings/replay.svg)

Batch 4 時，QC7 Offline 的重播中位數為 **12.30 ms**，vLLM FP8 為 12.17 ms，BF16 為 14.84 ms。Nsight 計時從第一個核心開始到最後一個核心結束，各框架擷取進圖內的工作範圍不同。 [實驗紀錄](experiments/recoverable_kv/FLAGSHIP.md)

### 7. Batch 12 的 QC7 Offline 達 150.27 tok/s

![Batch 12 的 QC7 Offline 達 150.27 tok/s](assets/research/findings/serving.svg)

vLLM FP8 達 **149.81 tok/s**。兩者五輪實測範圍重疊，尚無法判定誰穩定領先。原版 BF16 超出顯存預算。vLLM BF16、TensorRT-LLM 和 SGLang 分波完成請求，端到端時間包含排隊。 [實驗紀錄](experiments/recoverable_kv/FLAGSHIP_TABLES.md#batch-12)

### 8. 整體 PPL 增幅掩蓋了哪些差異？

![整體 PPL 增幅掩蓋了哪些差異？](assets/research/findings/windows.svg)

獨立評估器在 WikiText‑2 的 12 個測試視窗評分，共 1,536 個位置。依全部位置的平均負對數似然換算，PPL 從 5.18860 升至 5.20227，增加 **0.264%**。圖 3 使用另一組資料，兩張圖的 PPL 絕對值不能直接比較。 [實驗紀錄](experiments/recoverable_kv/LLAMA_QC.md#frozen-quality-checks)

## 系統架構

![從品質校準、KV 打包到圖重播，以及 Llama 的 28 層配置](assets/research/live-flagship-architecture.svg)

**動態請求** 獨立使用 Azure 到達時間重播。先前的引擎比較與 QC7 重播，在每種到達率下各有 16 條請求。[Azure 動態測試](experiments/recoverable_kv/SCALE.md) · [QC7 動態結果](experiments/recoverable_kv/LLAMA_QC.md#native-execution)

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
