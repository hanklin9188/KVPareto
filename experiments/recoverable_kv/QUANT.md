# 量化 V Cache、Prefill 融合與連續批次

在 RTX 4080 SUPER 上以 Qwen3-0.6B BF16、WikiText-2 raw、原生 nano-vLLM API 測試。建議先試 INT8。相同串流後端從 BF16 改用 INT8，8K 和 16K 的 generate 吞吐中位數各增加 3.87% 和 1.07%。16K 的 INT4 又比 INT8 少用約 50 MiB，但速度略低。樣本量有限，這些小差異仍可能受量測波動影響。

## 直接使用

安裝此 repo 的套件與 GPU 相依項後，從 repo 根目錄執行。已附 [推論用參數](results/quant/checkpoint)，只需自行提供同款 Qwen3-0.6B 模型。省略 metric_cache 時沿用原生完整 KV。

```python
from nanovllm import LLM, SamplingParams

engine = LLM("/path/to/Qwen3-0.6B", max_model_len=8192,
             max_num_seqs=4, max_num_batched_tokens=32768,
             metric_cache="experiments/recoverable_kv/results/quant/checkpoint",
             metric_stream=True, metric_bits=8)
engine.add_request("請說明 KV cache 的用途。", SamplingParams(max_tokens=320))
engine.step()
engine.add_request("解釋量化的優缺點。", SamplingParams(max_tokens=64))
while not engine.is_finished():
    finished, _ = engine.step()
    for seq_id, ids in finished:
        print(seq_id, engine.tokenizer.decode(ids))
```

也支援一次將不同長度的請求傳給 engine.generate。metric_bits 可選 16、8、4。串流模式一律使用 BF16 Tensor Core reader。單 GPU，TP=1，需啟用 CUDA Graph。長度上限 N 是 256 的倍數，至少 768。每筆非空 prompt 與最大生成長度之和減一不得超過 N。max_num_batched_tokens 至少須為 N，若不足以一次處理最大批次 B，排程器分批接納完整 prompt。記憶體依 B 與 N 預留，沒有自動依顯存縮減。可在 step 之間加入請求，空槽可立即重用。prefill 優先，與 decode 分開排程。未支援 chunked prefill、prefix 共享及同一步內混合 prefill 與 decode。少量活躍請求仍會重播完整 B 列的圖。

## 實作

- [StreamWindow](../../nanovllm/recoverable/stream.py) 直接從 QKV 投影切片讀取 K、V。每個 Triton 程式處理一頁及一個 KV head，融合 K 寫入、V 去均值、低秩投影、可選量化與選頁特徵計算。FlashAttention prefill 仍單獨執行。舊版使用 FP32 壓縮投影，新版以 BF16 輸入及 FP32 累加，兩者的數值會有差異。
- 首頁與可寫尾頁保持 BF16。進入下一頁前只封存上一個完整的非首尾頁，再用同一個尾頁緩衝區寫入新 token。跨頁無須重新捕捉圖。所有 K、模型權重與其他 20 層的 V 維持 BF16。8 個壓縮層沿用 [KL 版](KL_SERVING.md) 的配置，第 15 層有一頁修正預算。
- 每個已封存頁面、每個 KV head、每個低秩方向各存一個 FP32 scale。令 L 為 127 或 7，s = max(max(abs(z))/L, 1e-12)，q = clip(floor(z/s+0.5), −L, L)。INT4 以相鄰方向兩個有號值共用一個 byte。[讀取與補讀](../../nanovllm/recoverable/kernels.py) 在暫存器反量化，直接用壓縮碼執行 BF16 MMA，沒有使用原生 INT4/8 矩陣乘法。
- [Scheduler](../../nanovllm/engine/scheduler.py) 在請求期間固定槽位，結束時釋放。[ModelRunner](../../nanovllm/engine/model_runner.py) 將每步活躍列送至對應圖槽，空列長度設為零，最後按排程順序取回 logits。

## 原生生成比較

固定 batch 4。每個視窗長度取四個不同 WikiText-2 test 區段，同列方法共用輸入。效能測試每筆輸入 N−128 個 token IDs，temperature 0.7，生成 128 個 tokens。每組獨立程序，首次執行暖機，接續三次取各欄中位數。打包以 CUDA events 測量，包含在 prefill 內。decode 計算剩下 127 步。generate 包含提交 token IDs、排程、prefill、取樣、同步與輸出文字解碼。排除初始化、JIT 暖機、graph capture、輸入分詞與網路。原始 JSON 保留初始化、capture、首輪及每輪量測。

| 視窗 | 方法 | KV MiB | 打包 ms | prefill ms | decode tok/s | generate tok/s | 相對 dense |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K | dense | 3584.00 | 0 | 684.8 | 448.83 | 281.92 | — |
| 8K | 舊 KL MMA | 3206.61 | 28.73 | 712.7 | 467.28 | 284.43 | +0.89% |
| 8K | 串流 BF16 | 3206.61 | 3.14 | 689.5 | 451.64 | 282.16 | +0.08% |
| 8K | 串流 INT8 | 3158.62 | 2.98 | 689.8 | 480.74 | 293.09 | +3.96% |
| 8K | 串流 INT4 | 3134.25 | 2.96 | 693.1 | 471.19 | 289.12 | +2.55% |
| 16K | dense | 7168.00 | 0 | 2009.1 | 269.58 | 131.48 | — |
| 16K | 舊 KL MMA | 6386.90 | 51.62 | 2060.8 | 296.39 | 135.64 | +3.16% |
| 16K | 串流 BF16 | 6386.90 | 6.45 | 2016.0 | 291.52 | 136.16 | +3.56% |
| 16K | 串流 INT8 | 6287.72 | 6.21 | 2022.7 | 298.40 | 137.62 | +4.67% |
| 16K | 串流 INT4 | 6237.35 | 6.10 | 2031.6 | 295.27 | 136.50 | +3.81% |

容量採用相同 B×N 的邏輯 KV 加解碼用常駐資料，包括索引、均值、decoder、scale、選頁特徵與實際路由權重。排除預留未使用的 dense block pool、prefill encoder、模型、graph 及暫存。dense 依形狀計算，舊 KL MMA 使用前次相同配置的容量紀錄。其餘以實際張量大小統計。全模型僅有部分 V 係數量化，因此完整 KV 的節省率小於單獨壓縮碼的節省率。首次執行 Triton JIT 成本明顯，勿將穩態結果當作首次請求延遲。

## Teacher forcing 品質

每組輸入 N−127 個 tokens，再強制餵入相同 128 個標籤。每個視窗共 512 個預測位置，KL 方向為 dense 到候選。各視窗文本不同。

| 方法 | 8K PPL | 8K KL | 8K top-1 一致率 | 16K PPL | 16K KL | 16K top-1 一致率 |
|---|---:|---:|---:|---:|---:|---:|
| dense | 16.6579 | 0 | 100% | 20.7709 | 0 | 100% |
| 舊 KL MMA | 16.4955 | 0.009074 | 94.92% | 20.7160 | 0.007024 | 94.92% |
| 串流 BF16 | 16.5852 | 0.009367 | 95.70% | 20.6999 | 0.006770 | 94.34% |
| 串流 INT8 | 16.4900 | 0.009338 | 94.53% | 20.7033 | 0.006872 | 95.12% |
| 串流 INT4 | 16.5527 | 0.009338 | 95.90% | 20.6983 | 0.006668 | 94.73% |

這些結果未證明量化能改善模型品質，也未測量更長的自由生成對任務正確率的影響。

## 跨頁與連續批次

[test_stream.py](test_stream.py) 以兩個重排槽位、512 和 768 的換頁位置測試三種位寬與 rank 16、32、16→64 共九組，均通過。檢查 K、首尾 V、均值、量化 scale、打包碼、修正佇列與 PyTorch 重建的 attention。量化碼容許四捨五入造成 1 級差異，輸出容許 atol 0.003、rtol 0.02。

[test_continuous.py](test_continuous.py) 用兩個槽位處理五筆合成請求，輸入長度 254、510、765、43、512，分別強制產生 6、270、17、5、15 個相同 token，涵蓋兩次連續換頁、等待、新請求進場、槽位回收及排程順序反轉。序列和連續批次共用同一張雙列圖，序列組仍有一個空槽。每種方式交錯跑三輪取中位數。此處為排程與換頁壓力測試，不含隨機採樣或文字解碼，與上方 generate 的分母不同。

| 位寬 | 逐筆 tok/s | 連續批次 tok/s | 混合 prefill 最低單筆 top-1 一致率 | 控制 prefill 後最低一致率 |
|---|---:|---:|---:|---:|
| BF16 | 299.08 | 318.01 | 93.70% | 100% |
| INT8 | 261.65 | 307.11 | 95.56% | 100% |
| INT4 | 245.88 | 303.59 | 94.44% | 100% |

混合 prefill 的第二筆長請求沒有達到原先 98% 的一致率檢查。保留該結果，另做兩個對照。[完整 KV 測試](check_prefill.py) 在兩筆首步 logits 上重現相同的平均絕對差 0.077655、0.058441，差異在讀取壓縮 V 之前就已存在。將前兩筆請求分次 prefill，之後仍連續插入、交錯解碼，三種精度的 313 個位置均與逐筆執行的 top-1 一致。實際使用中，改變批次形狀仍可能改變生成內容。

## 重現

從 repo 根目錄執行。只看已存檔的[原始數據](results/quant)時，執行以下兩行即可。

```bash
cd experiments/recoverable_kv
python report_quant.py results/quant
```

完整 GPU 測試需使用前述模型與 WikiText Arrow 檔。從 repo 根目錄另開 shell，每個引擎分開執行，避免同時占用上游 NCCL 連接埠 2333。報表可在新參數目錄重算，舊紀錄缺少容量欄位時會回讀相鄰的 results/kl。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
cd experiments/recoverable_kv
MODEL=/path/to/Qwen3-0.6B
DATA=/path/to/wikitext
OUT=../../artifacts/replay
mkdir -p "$OUT/checkpoint"
cp results/quant/checkpoint/* "$OUT/checkpoint/"
cp "$OUT/checkpoint/"* "$OUT/"
python test_stream.py
for n in 8192 16384; do
  for mode in dense kl_mma stream16 stream8 stream4; do
    python serve_bench.py "$MODEL" "$DATA" "$OUT" "$mode" --length "$n" --quality
  done
done
for bits in 16 8 4; do
  python test_continuous.py "$MODEL" "$OUT/checkpoint" "$bits"
done
python check_prefill.py "$MODEL" "$OUT"
python report_quant.py "$OUT"
```

如需重訓，先按 [KL_SERVING.md](KL_SERVING.md) 建立 artifacts/kl，再以 `python export_stream.py ../../artifacts/kl "$OUT/checkpoint"` 匯出。隨附約 1.7 MiB 的 safetensors 只含壓縮層用到的 encoder、decoder、選頁基底與係數。未附原始模型、teacher logits 或語料。
