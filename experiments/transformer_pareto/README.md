# TransformerPareto · Llama 3.2-3B

[Phase 2 · 輸出長度、前綴品質與精度選型](phase2/) 可用根目錄的 `phase2.sh` 執行。

[新版聯合搜尋與消融實驗](UNIFIED.md) 可用根目錄的 `unified.sh` 執行。

這個獨立研究後端沿用 [KVPareto](../../README.zh-TW.md) 的 Llama、離線排程和 CUDA Graph，擴充可替換的模型元件。目標是在品質限制內最大化整批端到端輸出吞吐。原版 serving API 不會自動套用搜尋結果。[本機實驗結果](RESULTS.md)

## 一鍵執行

在儲存庫根目錄執行。使用一張空閒 GPU，單一程序獨占 2333 連接埠。每個候選會重新載入未修改的原始權重。下列命令預設使用本機 nanovllm 環境與 Hugging Face 快取。第一次跑請指定新的輸出路徑，續跑同一實驗則沿用原路徑。

```bash
cd experiments/transformer_pareto
export OUT="$PWD/../../artifacts/tp-core-quick"
bash run.sh -m unittest discover tests
bash pipeline.sh quick core
cat "$OUT"/selection-b1-quick.json
cat "$OUT"/report-b1-quick.md
```

其他機器先安裝本 repo 及相容的 CUDA、PyTorch、Triton、FlashAttention、Transformers、tokenizers、PyArrow、NumPy 和 SciPy（含 milp）。用 PY 指定 Python 執行檔，LARGE 指向 Llama-3.2-3B **base** 的本機 snapshot，DATA 指向含 wikitext-{train,validation,test}.arrow 的 WikiText-2 raw 目錄。run.sh 列出本機預設值。實測使用 RTX 4080 SUPER 16 GB、PyTorch 2.8.0+cu128、Transformers 4.57.6。僅支援單 GPU、BF16、28 層、共享詞表權重。

| Suite | 配置數 | 用途 |
|---|---:|---|
| confirm | 4 | BF16、QC7、詞表 W8、MLP W8 |
| factorial | 4 | BF16、QC7、MLP W8、QC7 + MLP W8，固定 2 × 2 因子設計 |
| core | 16 | 主要消融，包含每層縮減、選層、量化及聯合壓縮 |
| geometry | 8 | BF16、QC7、固定寬度的三個敏感度對照，分別搭配兩種 KV |
| all | 64 | 展開所有預定義的候選，包括四個寬度、兩種權重精度、跨組件與 Metric Head 對照 |

```bash
# 較小的五輪實驗
OUT="$PWD/../../artifacts/tp-confirm" bash pipeline.sh full confirm

# 分離 KV 和 MLP 的個別與交互效應
OUT="$PWD/../../artifacts/tp-interaction" bash pipeline.sh full factorial

# 獨立檢查 Metric Head
OUT="$PWD/../../artifacts/tp-metric" bash pipeline.sh quick geometry

# 完整矩陣會逐一載入大量模型，先確認磁碟與 GPU 空間
OUT="$PWD/../../artifacts/tp-all" BATCHES="1 4 8" BUDGET=16000 TTFT=10000 bash pipeline.sh full all
```

模式、批次分開記錄。不同 suite、硬體、模型、資料、預算或程式版本請用不同 OUT。腳本會重用已完成的 JSON 和校準檔。中斷後重下同一指令。OOM 或缺檔會中止，避免靜默丟棄失敗配置。BUDGET 是量測後的峰值限制，無法事先阻止 OOM。請勿載入不受信任的本機校準檔。

## 分階段實驗

```bash
export OUT="$PWD/../../artifacts/tp-manual"
bash run.sh study.py prepare
bash run.sh study.py search --mode full --batch 1 --suite core --budget 16000 --ttft 10000
bash run.sh study.py test --mode full --batch 1
bash run.sh study.py test --mode full --batch 1 --all-test
```

1. **訓練資料校準**。[calibrate.py](compression/calibrate.py) 用 8,064 個 train tokens，在每層 Down Projection 前每四個位置取一次 SwiGLU 啟動。前一半擬合，後一半估計代理失真。輸出 activations.pt 和 bank.pt。QC7 沿用 [已校準的 Mask 59](../recoverable_kv/LLAMA_QC.md)，沒有重新搜尋 KV 每頁的設定。
2. **結構壓縮**。[layout.py](compression/layout.py) 以啟動能量或其乘上 Down 權重列向量範數來選保留通道。對每個移除通道 j，找絕對餘弦最大的保留通道 i，令 α = ⟨zᵢ,zⱼ⟩ / ⟨zᵢ,zᵢ⟩。把 αwⱼ 加到 wᵢ，同步實際裁減 Gate、Up 的列與 Down 的欄。直接剪枝使用相同移除集合並令 α = 0。
3. **層級 MILP**。[allocate.py](search/allocate.py) 每層從移除 0、128、256、512、1,024 通道選一項，總移除數固定為 128 × units。最小化保留資料上各層正規化的逐通道加權殘差平方和。這個代理略去通道間交互，最終品質另以整體 logits 驗證。adaptive_prune 和 adaptive_output 共用層分配。
4. **權重量化**。[weights.py](compression/weights.py) 每 128 個元素一組對稱量化，BF16 scale，實際封裝 4 或 8 位元權重。Triton 在矩陣乘法內解量化，BF16 輸入、FP32 累加。Attention 包含 QKV 和 O。MLP 包含 Gate、Up 和 Down。Embedding 與 LM Head 共用同一份壓縮權重。RMSNorm、RoPE、殘差及注意力頭數不變。mixed 只量化 MILP 選到的 MLP。joint 將所有上述權重量化為 INT8，並每層移除 128 通道。weights 提供無裁減對照。這是 weight-only 核心，沒有聲稱原生 INT4 Tensor Core 運算。
5. **原生整合**。[worker.py](evaluation/worker.py) 在獨立研究程序載重後、暖機和 graph capture 前套用固定配置。採相同 greedy sampling、重設 prefix 快取，保留所有計時軌跡。模型載入、離線校準、graph capture、tokenization 不列入吞吐。LM Head 仍在原引擎的 graph 外執行。
6. **整體選擇**。[choose.py](search/choose.py) 每個實測完整配置對應一個二元變數，限制總和為 1，最大化 validation E2E tok/s。用窮舉核對有限菜單的解。這一階段等價於在可行實測列中取最大值。沒有假設各組件 KL 線性相加，也不保證菜單外最優。selection 檔案凍結後才讀 test。test 預設只測 BF16、QC7 和入選者。--all-test 加入全部消融。不可依 test 重新挑選勝者。

## Metric Head

[metric.py](compression/metric.py) 以第一階段單一 128 通道預算所選層為目標。在 train 的短序列上用凍結 BF16 模型、依模型分布抽樣的 log probability 對 MLP 輸出求梯度。取梯度未中心化二階矩的 16 個主方向 V。以 64 維隨機投影和 ridge regression 擬合非負截斷的平方係數。對每個通道使用

```math
s_j(h)=\epsilon\|w_j\|^2+\sum_k c_k(h)^2(v_k^\top w_j)^2,\qquad
\alpha_{ij}=\frac{\sum_t s_j(h_t)z_{it}z_{jt}}{\sum_t s_j(h_t)z_{it}^2}.
```

neutral 使用權重範數；static 使用固定平均平方係數；dynamic 使用輸入相依的係數。三者共用層、寬度與前 1,024 個校準位置。係數只用於離線合併。這是局部經驗 Fisher 近似，未建立整個模型的完整 Jacobian。跨組件效果用實測組合補充。

## 量測協定

| 項目 | quick | full |
|---|---:|---:|
| 每個配置暖機 / 計時 | 1 / 1 | 2 / 5 |
| 每個 split 的評分視窗 | 1 | 8 |
| 每視窗強制續文位置 | 32 | 128 |
| 每 split 合成三位數檢索 | 1 | 8 |

- 每條效能請求 8,064 輸入、128 輸出。E2E 包含 Prefill、打包和 Decode。穩態吞吐取全部首 token 到達後的 [64 步固定並行視窗](../recoverable_kv/RESIDENCY.md)。TTFT 是每輪最晚首 token 的中位數。peak_mib 是工作程序 PyTorch allocated 峰值，非 NVML 整卡峰值。model_mib 是去重的參數及 buffer 儲存，kv_mib 單獨讀取引擎快取。
- 品質以單條請求逐步強制相同 gold 續文。PPL 取平均 NLL 的指數。KL 使用 BF16 到候選的全詞表分布。agreement 是 Top-1 一致率。針對全體和各留一視窗平均值的最壞結果，限制 PPL 增幅 ≤ 0.5%、KL ≤ 0.002。另限制 BF16 成功題中的遺失率 ≤ 5%。只有 8 題時實際要求零遺失，無法證明母體風險低於 5%。這些成績不代表完整 WikiText-2 或真實長文本理解。
- quick 和 full 的樣本有重疊。固定單一 checkpoint 與文字前綴，配置依序執行。正式發表應另取未使用的資料、輪替執行順序，跨種子與工作負載重複。不同 batch 的品質分數不可當作獨立樣本。
- 每個 split 的 summary.csv 含品質、耗時、五輪範圍、顯存和 passes。contrasts.csv 提供配對差值。interaction_kl = KL(QC7 + X) − KL(QC7) − KL(X)，負值只表示低於相加預測。單次結果不能證明統計顯著性。診斷先比較同寬剪枝與聚合，再比較同預算分層，最後看 Joint 能否通過所有門檻。
