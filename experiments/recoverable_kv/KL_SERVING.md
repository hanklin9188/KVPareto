# KL 監督、Tensor Core 與原生 nano-vLLM serving

已在 RTX 4080 SUPER、PyTorch 2.8、Qwen3-0.6B BF16 與 WikiText-2 raw 上測試。原生入口沿用 nano-vLLM 的 scheduler、Qwen3、FlashAttention prefill、sampler 和 CUDA Graph。省略 metric_cache 時使用原本的完整 KV 路徑。

## 啟用方式

從 repo 根目錄執行，先依下方指令產生 artifacts/kl。例子以同一段 token IDs 展示批次尺寸，實驗使用四段獨立文本。

```python
from nanovllm import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-0.6B", max_model_len=8192,
          max_num_seqs=4, max_num_batched_tokens=32768,
          metric_cache="artifacts/kl", metric_mma=True)
prompts = [[i] * 8064 for i in range(100,104)]
out = llm.generate(prompts, SamplingParams(max_tokens=128, ignore_eos=True))
```

- 單 GPU，TP=1，每頁 256 tokens，context 上限 N 必須為 256 的倍數且至少 768。固定 batch B 必須等於 max_num_seqs，max_num_batched_tokens 至少為 B×N。容量依 B 和 N 預留，沒有依 gpu_memory_utilization 自動縮小。顯存還需容納整批 prefill 的峰值。
- 一批的 prompt 長度 L 相同，N−256 ≤ L < N，生成長度相同且最多 N−L+1。prefill 產生第一個 token，其餘寫入最後一頁。多請求必須使用 ignore_eos=True。超出範圍會被拒絕。停用 prefix 重用，未支援連續加入請求、chunked prefill、跨頁解碼或 TP。
- 使用 artifacts/unified 可載入原本的梯度度量。metric_mma 預設關閉。K 與首尾 V 頁維持 BF16。請使用與校準時相同的模型及權重。

## 學習與計算

[訓練程式](fit_kl.py) 沿用 [原始度量](UNIFIED.md) 的基底與配置，在 train 跳過前 5×8192 tokens 後取四段各 8193 tokens。每段 128 個位置、8 個壓縮層，共 4096 次單層替換，以完整輸出分布計算 y = KL(dense || intervention)。每個位置復原 dense KV 並驗證輸出一致。每層微調 W 與一個正比例因子，固定模型、基底與補讀預算。

    predicted = s² Σ_heads [Σ_k (Wq)_k² (Bᵀe)_k² + ε ‖e‖²]
    loss = mean((log(max(predicted,1e-10)) − log(max(y,1e-10)))²)
           + 0.1 ‖W−W_initial‖² / ‖W_initial‖²

這是用實測 KL 監督的回歸。沒有對離散選頁作端到端反向傳播。微調後重建期望度量與壓縮基底。allocation.json 沿用舊校準檔案，僅讀取 plan，舊檔案中的成本與誤差不代表新基底。第 15 層最多補讀一頁，另七個壓縮層沒有補讀。固定原本的誤差樣本，在獨立 test 區段做 1024 次干預後，分層 Spearman 的平均從 0.12147 變成 0.13323，6 層提高、2 層下降。

[GPU 核心](../../nanovllm/recoverable/kernels.py) 每個程式處理一個 KV head 的兩個 query heads。MMA 版本把暫存器中的列補到 16，直接計算 QKᵀ、softmax 權重乘 BF16 壓縮碼 Z、再乘 decoder。累加為 FP32，矩陣乘法之間會轉回 BF16。沒有重建整頁 V。修正頁沿用原本的 reduction kernel。兩個有效 query rows 限制了矩陣利用率。[測試](test_mma.py) 會檢查 PTX 的 BF16 mma.sync，並在同一張圖重填不同內容、寫入非連續 V 與最後一個位置，再比對 PyTorch oracle。

## 原生 LLM.generate 實測

每組以獨立程序執行，固定 batch 4，8K 與 16K 各取四段不同的 test 文本。每筆輸入 N−128 個 token IDs，temperature 0.7，生成 128 個 token。暖機一輪後三輪取各指標中位數。吞吐單位為每秒生成 token 數。

| 視窗 | 方法 | 初始化秒 | 其中 capture 秒 | prefill 秒 | 其中打包 ms | decode | generate 全程 | 相對 dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | dense | 5.72 | 3.15 | 0.691 | 0 | 446.69 | 279.86 | — |
| 8K | gradient | 3.13 | 0.53 | 0.714 | 25.02 | 487.73 | 291.56 | +4.18% |
| 8K | kl | 3.23 | 0.58 | 0.719 | 29.03 | 467.38 | 283.54 | +1.32% |
| 8K | kl_mma | 7.94 | 2.12 | 0.713 | 25.61 | 466.05 | 283.99 | +1.48% |
| 16K | dense | 6.48 | 1.58 | 2.017 | 0 | 274.98 | 132.49 | — |
| 16K | gradient | 4.69 | 0.60 | 2.092 | 52.18 | 302.43 | 135.23 | +2.06% |
| 16K | kl | 4.68 | 0.64 | 2.072 | 53.04 | 296.02 | 135.27 | +2.10% |
| 16K | kl_mma | 4.55 | 0.57 | 2.085 | 50.60 | 297.35 | 134.81 | +1.75% |

初始化只測一次，包含模型載入、暖機、分配與 capture。dense 使用上游的多個 batch 圖，固定批次只捕捉一張圖。編譯快取也影響初始化時間。generate 全程從提交 token IDs 到回傳文字，包含排程、prefill、打包、採樣、同步與 detokenization，排除初始化、輸入分詞、離線訓練和網路。prefill 含第一個 token，打包為 CUDA event 區間加總，decode 計量剩餘 127 步。樣本有限，小幅差異無法證明穩定加速。

### 原生 16K 品質

[品質程式](serve_quality.py) 改用 teacher forcing，使每個方法讀到相同歷史。輸入 N−127 個 token，接續 128 個位置，首個位置使用完整 prefill。逐 token 儲存 KL，核對輸入雜湊與回傳 token。

| 方法 | PPL | dense → 候選 KL | top-1 一致率 |
|---|---:|---:|---:|
| dense | 20.7709 | 0 | 100% |
| gradient | 20.7223 | 0.006356 | 95.12% |
| kl | 20.6949 | 0.006998 | 95.51% |
| kl_mma | 20.7160 | 0.007024 | 94.92% |

單層排序提升沒有轉化成整體 KL 降低。這一小段文字的 PPL 較低也不代表模型普遍改善。

### 獨立研究後端對照

[compare_kl.py](compare_kl.py) 使用相同樣本與固定配置，測量 128 步 greedy replay，輪換順序四輪取中位數，另以 teacher forcing 記錄品質。此處的 KV 含解碼常駐資料與選頁權重，不含 prefill 暫存、encoder、CUDA Graph 及模型。研究後端與原生執行圖、採樣和首步處理不同，僅適合在同一後端內比較。

| 視窗 | dense | gradient | kl | kl_mma | KV MiB 完整 → 壓縮 |
|---|---:|---:|---:|---:|---:|
| 8K | 394.70 | 416.12 | 416.08 | 414.21 | 3584 → 3206.61 |
| 16K | 254.06 | 273.75 | 273.80 | 272.21 | 7168 → 6386.90 |

## 重現

在 repo 根目錄先安裝相依套件，依 [UNIFIED.md](UNIFIED.md) 產生 artifacts/unified 的 fit.pt、metric_geo.pt 和 allocation.json。使用本機模型與 Arrow 檔。下列命令會更新同名輸出，teacher 檔案僅保留在本機。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
cd experiments/recoverable_kv
MODEL=/path/to/Qwen3-0.6B
DATA=/path/to/wikitext
OUT=../../artifacts/kl
python fit_kl.py "$MODEL" "$DATA" "$OUT"
python test_reader.py
python test_scale.py
python test_mma.py
python test_serving.py "$MODEL" "$OUT"
python compare_kl.py "$MODEL" "$DATA" "$OUT"
python compare_kl.py "$MODEL" "$DATA" "$OUT" --long
for mode in dense gradient kl kl_mma; do
  python serve_quality.py "$MODEL" "$DATA" "$OUT" "$mode"
  for n in 8192 16384; do
    python serve_bench.py "$MODEL" "$DATA" "$OUT" "$mode" --length "$n"
  done
done
python report_kl.py "$OUT"
```

以標準函式庫執行 `python report_kl.py results/kl` 可直接重算[本次數據](results/kl)。
