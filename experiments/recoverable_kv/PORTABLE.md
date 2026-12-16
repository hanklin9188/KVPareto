# 三模型原生 CUDA Graph 校準

[首頁](../../README.zh-TW.md) · [逐批數據](results/portable) · [核對程式](portable_report.py) · [GPU 重跑](portable_runs.sh)

**先保留 K 精度。** 三個模型在相同容量下，K8/V4 的驗證 KL 都低於 K4/V8。三者均有加速，但只有 Llama 和 Qwen 通過測試集的語言品質條件。檢索證據仍不足以推薦全面部署。

![三模型原生測試](../../assets/research/portable.svg)

## 同一模型內與 BF16 CUDA Graph 配對

| 模型 | 端到端 tok/s | Decode tok/s | 常駐 KV 變化 | PPL | 平均 KL | 最差批次 ΔPPL | 壓力 KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama 3.2 1B | 290.74 → 305.19 (+4.97%) | 587.54 → 652.24 (+11.01%) | −56.74% | 7.8277 → 7.8256 | .001222 | +0.365% | .001387 |
| SmolLM2 360M Instruct | 486.85 → 501.85 (+3.08%) | 854.00 → 899.25 (+5.30%) | −56.74% | 13.2671 → 13.3449 | .001785 | **+0.955%** | **.002112** |
| Qwen3 0.6B | 268.36 → 282.51 (+5.27%) | 425.75 → 462.44 (+8.62%) | −57.49% | 19.7455 → 19.7332 | .001603 | +0.313% | .001804 |

箭頭左側為原生 BF16，右側為 K8/V4。單張 RTX 4080 SUPER，batch 4，每條 8,064 輸入加 128 輸出。每模型、配置、切分各啟一個程序，第一批暖機一次、計時三次取中位數。端到端含排程、prefill、打包和生成，排除載入、編譯和 capture。Decode 從第一個 token 起算 127 次間隔。常駐 KV 依相同上下文容量比較，含量化中繼資料，排除工作區、權重和引擎多預留的空頁。單程序結果無法確立小幅速度差的統計顯著性。

## 從實測成本到鎖定配置

[引擎](../../nanovllm/recoverable/stream.py)以 256 token 為一頁，8K 容量保留兩頁 BF16，其餘 30 頁以全維度打包，直接由 [Triton reader](../../nanovllm/recoverable/kernels.py) 讀取。每層使用相同 K/V 位元組合。此實驗隔離量化效果，未加入先前 QC 31 的搜尋空間或向量聚合。三種幾何的 KV 頭數、head dimension、每 KV 頭對應的 query 頭數分別為 Llama (8,64,4)、SmolLM2 (5,64,3)、Qwen (8,128,2)。SmolLM2 的非二次方寬度使用遮罩。[36 組環形快取測試](results/portable/ring_tests.txt)涵蓋混合位元和跨頁位移。

令 $x_i$ 表示是否選取配置 $i$，$t_i$ 為 GPU 實測總耗時中位數，$M_i$ 為常駐 KV。固定生成量下最大化吞吐量等價於

$$
\min_{x_i\in\{0,1\}}\sum_i t_i x_i,\quad
\sum_i x_i=1,\quad \sum_i M_i x_i\le0.60 M_{BF16}.
$$

[搜尋器](portable_search.py)每次要求原生引擎驗證目前最快的可行候選。若任一門檻失敗，加入 $x_i=0$，只排除這個點。耗時表固定時，第一個通過者必為表內最快可行解。四個候選可直接排序，MILP 在這個規模沒有求解速度優勢。若無解就回傳空值。檢索在鎖定後另作部署檢查，沒有拿測試答案調參。

令 $d_b=\log(\mathrm{PPL}_{i,b}/\mathrm{PPL}_{BF16,b})$，$k_{br}$ 為同批第 $r$ 條請求上 128 個位置的平均 $D_{KL}(p_{BF16}\Vert p_i)$。壓力條件為

$$
\max_b d_b\le\log(1.005),\qquad
\max_{b,r}\frac{1}{3}\sum_{s\ne r}k_{bs}\le0.002.
$$

每批輪流移除一條請求重算 KL，檢查少數容易樣本是否掩蓋誤差。這是有限樣本敏感度檢查，沒有分布外保證。PPL 用等長批次的平均 NLL 取指數。

| 驗證 KL | K8/V8 | K8/V4 | K4/V8 | K4/V4 | 平均門檻 → 最差批次 → 壓力條件 |
|---|---:|---:|---:|---:|---|
| Llama | .000817 | .001291 | .012062 | .012155 | 8/4 → 8/4 → 8/4 |
| SmolLM2 | .000999 | .001759 | .015429 | .017019 | 8/4 → 8/4 → 8/4 |
| Qwen | .001045 | .001592 | .008836 | .009410 | 8/8 → 8/4 → 8/4 |

Qwen 的 K8/V8 雖然平均 KL 更低，最差驗證批次 PPL 卻增加 0.703%，K8/V4 僅增加 0.315%。這個反例支持保留非單調候選。逐批門檻改變了 Qwen 的選擇，額外的 KL 壓力條件沒有再改變選擇。SmolLM2 在測試集最差整批 KL 為 .001846，移除一條請求後升至 .002112，顯示校準仍可能漏判。

WikiText-2 raw 以各自 tokenizer 從頭切成 8,193 token 區塊，編號由 0 起算。validation 用 12–19，先鎖定各模型配置，再用 test 的 0–11 和 20–23。每配置驗證 1,024、測試 2,048 個 teacher-forced 預測，含 prefill 的第一個預測。這是抽樣 PPL，部分測試資料曾用於早期研究。首批驗證另用 Transformers BF16 SDPA 檢查原生 BF16，依表順序 KL 為 .001051、.001430、.001475，top-1 一致率 98.05%、97.07%、98.63%。兩套引擎有數值差異，表中壓縮誤差一律相對原生 BF16 計算。

## 檢索風險必須看配對損失

條件風險為 BF16 原本答對而壓縮後答錯的比例。用單側 95% Clopper–Pearson 上界與 5% 比較，新增答對的題目不能抵銷損失。每項測試 80 題，固定前綴，讓 graph decode 在數字 1–5 中選最大 logit。

| 模型 | 段落題答對數 BF16 → 8/4 | 段落風險上界 | 查表答對數 BF16 → 8/4 | 查表損失 | 查表風險上界 |
|---|---:|---:|---:|---:|---:|
| Llama | 14 → 14 | 19.26% | 74 → 75 | 0/74 | 3.97% |
| SmolLM2 | 14 → 14 | 19.26% | 20 → 19 | 1/20 | 21.61% |
| Qwen | 15 → 16 | 18.10% | 66 → 66 | 0/66 | 4.44% |

[段落題](portable_probe.py)取 LongBench passage_retrieval_en 前 80 題，每題保留正解和四個干擾項，每段最多 1,000 tokens。這是改編題型。BF16 分別有 80、80、79 次選第一項，嚴重偏向單一選項。即使零損失也無法證明檢索安全。

發現偏差後另加[合成查表](portable_lookup.py)，每題 300 組不同鍵，答案均衡，目標列為 30、90、150、210。Llama、Qwen 通過查表門檻。此探索結果不能取代原段落測試。上界按獨立二項試驗計算，固定模板與相依性可能影響解讀。[報告](results/portable/summary.json)要求兩項上界皆通過且各自有多種輸出，因此三者部署判定均為否。

## 重現

從本目錄執行。使用專案 GPU 環境，另需 SciPy 和 Matplotlib。MODEL、LLAMA、SMOL 分別指向上述三份本地權重中的 Qwen、Llama、SmolLM2。DATA 須含 wikitext-validation.arrow 與 wikitext-test.arrow，LONG_DIR 須含 long.zip。重跑請使用新目錄，原始教師 logits 留在本機。

```bash
python portable_report.py
python portable_plot.py
python -m unittest test_portable
OUT=../../artifacts/new-grid bash portable_runs.sh
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
for model in llama smol qwen; do
  OUT=../../artifacts/new-lazy python portable_lazy.py "$model"
done
```

[按需校準](portable_lazy.py)使用已發布的各模型成本表，重新執行原生 BF16 和 MILP 提出的候選。[獨立 GPU 重跑](results/portable/lazy)對 Llama、SmolLM2、Qwen 分別查詢 3、1、3 個候選，三者均重現 K8/V4。相對 12 個候選共少查 5 個（41.7%）。跨硬體必須重新量測成本。完整枚舉用於消融與核對，按需校準的呼叫節省不包含建立成本表或 BF16 教師。可用下列方式載入研究配置，請讓模型路徑和配置目錄相符。

```python
import os
from nanovllm import LLM

engine = LLM(os.environ["LLAMA"], metric_stream=True,
             metric_cache="results/portable/llama/test/k8v4",
             max_model_len=8192, max_num_seqs=4, max_num_batched_tokens=32768)
```
