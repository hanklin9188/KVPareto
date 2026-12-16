# Fused KV Aggregation · GPU-aware Tight MILP

[KVPareto](../../README.md) · [繁體中文首頁](../../README.zh-TW.md) · [研究索引](README.md)

[融合核心](fused_page.py) · [解碼核心](selective_kernel.py) · [GPU 校準](fused_calibrate.py) · [MILP](fused_plan.py) · [原始數據](results/fused) · [重現腳本](fused_runs.sh)

**GPU Tight 比 Compact 少用 49.31% 常駐 KV，端到端吞吐提高 15.74%。** 代價是原生 Top-1 與 BF16 的一致率從 99.41% 降至 85.35%。品質敏感的服務建議維持 Compact。優先延伸 Fused 3 的封頁核心，暫不把 Tight 設為服務預設。

![Memory, end-to-end throughput and output KL for Compact and Tight layouts](../../assets/research/fused.svg)

## 端到端結果

RTX 4080 SUPER，Qwen3-0.6B BF16，batch 4，8K 長度，每筆輸入 8,064 tokens，輸出 128 tokens。所有方案皆使用原生 nano-vLLM CUDA Graph decode。KV 是四筆請求所需的常駐資料，排除 reader 工作區、投影與暫存。端到端計時含排程、prefill、封頁與生成，排除模型載入、離線校準、編譯及 graph capture。

| 方案 | 程序數 | KV MiB | 封頁 ms | Decode tok/s | 端到端 tok/s |
|---|---:|---:|---:|---:|---:|
| BF16 | 1 | 3584.00 | — | 440.12 | 277.10 |
| Compact | 3 | 2121.21 | 9.39 | 564.74 | 321.74 |
| Select 3 | 1 | 2071.89 | 58.04 | 581.53 | 316.48 |
| Fused 3 | 1 | 2071.89 | 9.74 | 569.83 | 322.93 |
| GPU Select | 1 | 2035.66 | 9.87 | 592.55 | 329.57 |
| Original Tight | 1 | 1236.86 | 304.22 | 685.40 | 293.58 |
| Fused Tight | 3 | 1236.86 | 15.14 | 689.15 | 355.57 |
| Quality Tight | 3 | 1253.61 | 16.11 | 694.58 | 356.37 |
| **GPU Tight** | **3** | **1075.14** | **16.49** | **759.97** | **372.38** |

每個程序暖機一輪並取後三輪中位數。多程序欄位再取各程序的中位數。單程序結果僅供探索。GPU Tight 的三次端到端中位數為 360.30、372.38、384.29 tok/s，Compact 為 321.74、313.97、322.60 tok/s。沒有進行跨 GPU 或跨模型驗證。[完整統計](results/fused/summary.json)

- **比較分組實作**　Original Tight 和 Fused Tight 沿用[先前的 Tight 配置](results/hash/plans.json)，每層向量數、位寬相同。封頁時間下降約 95%。融合版同時簡化了分組演算法，單看這兩行無法分離演算法和核心的效果。
- **比較求解目標**　Quality Tight 與 GPU Tight 使用相同融合演算法、失真資料與容量上限。加入實測成本限制後，常駐 KV 再降 14.24%，端到端吞吐提高 4.49%，尾段 PPL 增加 1.04%。兩者的程序間吞吐有波動，不能據此保證其他環境有同樣增益。
- **比較低敏感度層**　Fused 3 保留 Select 3 原本四層配置。打包從 58.04 降至 9.74 ms，PyTorch 峰值配置由 5,010 降至 4,170 MiB。端到端與 Compact 接近，尚未確認穩定優勢。

## 品質代價

| 方案 | 尾段 PPL | 尾段 KL | 原生 PPL | 原生 KL | 原生 Top-1 一致率 |
|---|---:|---:|---:|---:|---:|
| BF16 | 19.2566 | 0 | 16.6579 | 0 | 100% |
| Compact | 19.2584 | 0.001141 | 16.6195 | 0.001298 | 99.41% |
| Select 3 | 19.2622 | 0.001201 | 16.6735 | 0.001165 | 98.24% |
| Fused 3 | 19.2439 | 0.001204 | 16.6617 | 0.001236 | 98.24% |
| GPU Select | 19.2269 | 0.001627 | 16.6284 | 0.002342 | 98.05% |
| Original Tight | 19.4379 | 0.111794 | 17.5224 | 0.067547 | 87.30% |
| Fused Tight | 19.3177 | 0.101874 | 17.7733 | 0.079862 | 86.13% |
| Quality Tight | 19.0617 | 0.090518 | 17.5802 | 0.072464 | 87.50% |
| GPU Tight | 19.2602 | 0.110664 | 17.8501 | 0.082717 | 85.35% |

[尾段評估](fused_quality.py)沿用 WikiText-2 raw test 第 9–24 段，每段取最後 128 個預測，總計 2,048 個。以還原代表向量的方式進行 teacher forcing，Select 3 複用[相同區塊的舊紀錄](results/selective/windows.json)。[原生測量](serve_quality.py)在引擎中強制輸入 4 × 128 個 token，兩組文本部分重疊。KL 方向為 BF16 到候選分布。Top-1 一致率表示和 BF16 的最高分 token 相同，並非答題正確率。

GPU Tight 的尾段 PPL 接近 Compact，KL 卻高約 97 倍。PPL 只對真實下一個 token 計分，KL 衡量整個輸出分布。Tight 各版本均超出[先前的 KL 門檻](SELECTIVE.md)。本輪沒有重跑長文檢索或完整語料 PPL，不能據此宣稱品質等效。

## 融合了哪些操作

```mermaid
flowchart LR
    A[Prefill post-RoPE K and V] --> B[FlashAttention]
    A --> C[Triton page write]
    C --> D[BF16 first and recent pages]
    C --> E[Hash and sort in one block]
    E --> F[Group means and quantization]
    F --> G[Packed K and V]
    D --> H[CUDA Graph decode]
    G --> H
```

每個 Triton program 處理一個請求、一個 KV head 的一頁。直接讀取 prefill 的 K 和具 stride 的 V，寫出首尾 BF16 或歷史量化資料。雜湊、排序、分組、K/V 均值、scale 與位元打包都在同一個 program 中完成。無須另外配置全尺寸投影、群組標籤或均值張量。**融合邊界是 prefill 的 KV 寫入路徑**，FlashAttention 的 causal attention 計算仍獨立啟動。

- 投影由 validation 第一段的查詢分布產生，使用 16 個 BF16 投影方向。每頁依 16-bit sign hash 和原始位置排序。224、192 組依投影差異乘上 Value 變異懲罰，選最低成本的 32 或 64 對。128、64、32 組各取排序後相鄰的 2、4、8 個 KV，省略舊版鄰域貪婪配對。
- 解碼核心由位置推知群組大小，加入 log(count)，直接讀取 BF16、INT8 或 INT4。只允許固定 8K、batch 4、最後一頁內追加。沒有跨頁或連續批次支援。一般 serving API 不變。

### 同演算法對照

[單層消融](fused_ablation.py)採用相同分組公式、INT8 K/V、合成整數輸入與可精確表示的投影，逐項核對兩版輸出。每個配置暖機 10 次，再取 25 次 CUDA events 中位數。下表額外配置為預分配輸出以外的 PyTorch allocator 峰值增量，不含暫存器、共享記憶體或編譯器 spill。[原始量測](results/fused/ablation.json)

| 每頁組數 | PyTorch ms | Triton ms | 封頁加速 | 額外配置 MiB |
|---|---:|---:|---:|---:|
| 32 | 2.940 | 0.909 | 3.23× | 406.9 → 0 |
| 128 | 5.204 | 0.552 | 9.43× | 497.6 → 0 |
| 192 | 8.497 | 0.644 | 13.19× | 623.7 → 0 |
| 224 | 9.137 | 0.666 | 13.73× | 689.5 → 0 |

## GPU 成本如何進入 MILP

[校準表](results/fused/fused_grid.json)包含 36 種硬體配置、852 筆逐層候選。以一個代表層量測 batch 4 的封頁、單步追加及讀取，使用 CUDA Graph，編譯後每種配置暖機 250 次，每次清寫 128 MiB，再取 25 個有效 CUDA events 樣本的中位數。用 validation 第二段最後 128 次查詢量測各層經輸出投影的相對平方誤差。

$$
C(x)=\sum_{l,j} x_{lj}\left(t_{\mathrm{pack},j}+127t_{\mathrm{decode},j}\right)
$$

Tight 每層從六種組數與五種位寬選一種。常駐 KV 上限是 BF16 的 35%，向量數上限為 55%。這裡用原生快取位元組，包含必要的索引與 scale，群組數量可推知，省略了舊離線表的 count。GPU Select 保留 Compact 位寬、保護頁和原本低敏感度七層的範圍，容量與向量上限分別為 60% 和 97%。

先解最小失真與最低成本，取得兩個可行解。由最小失真解往最低成本解縮短 25% 的成本差距，作為第三個上限，再最小化失真。25% 是探索設定。此成本僅涵蓋 KV 操作，不代表完整服務延遲。[求解結果](results/fused/gpu_plans.json)

| 配置 | 常駐 KV / BF16 | 向量 / 原始 | 預測 KV 成本 |
|---|---:|---:|---:|
| Quality Tight | 34.98% | 54.80% | 396.05 ms |
| GPU Tight | 30.00% | 52.71% | 340.52 ms |
| GPU Select | 56.80% | 94.73% | 607.57 ms |

## 重現

在 experiments/recoverable_kv 內執行，環境沿用 [Selective](SELECTIVE.md)。CPU 核對使用 NumPy、SciPy 及 Matplotlib。GPU 重跑需額外安裝 Triton、PyTorch、FlashAttention 與模型依賴。GPU 計時隨硬體與時脈改變，重新求解可能選到不同配置。

```bash
python test_fused_plan.py
MPLBACKEND=Agg python report_fused.py results/fused ../../assets/research/fused.svg
export MODEL=/path/to/Qwen3-0.6B
export DATA=/path/to/wikitext-2-raw-v1
export SOLVER_PYTHON=python
export OUT=../../artifacts/fused-replay
bash fused_runs.sh
```

[GPU 測試](test_fused_gpu.py)包含五種聚合量和五種位寬，覆蓋零頁、槽位置換、解碼追加及圖重播。對照展開後的 PyTorch attention，25 組最大絕對誤差為 [0.000251 以內](results/fused/kernel.txt)。
