# Predictive Recoverability of KV Cache Compression

[原始數據](results/predictive) · [自動求解](predictive_plan.py) · [配對消融](head_ablation.py) · [重現腳本](run_predictive.sh)

本輪研究兩件事。給定 KV 容量和 GPU 讀取預算，能否在部署前估計壓縮會改變多少輸出？若再限制檢索風險，是否真的能保住 BF16 原本答對的題目？

![Predicted risk, observed drift and paired Metric Head effect](../../assets/research/predictive.svg)

**目前結論**　新的求解器可以約束校準集上的分數漂移代理值。獨立測試的平均漂移也下降，但尚未證明實際答對率提升。建議保留 Compact 作為速度對照，對文件定位要求嚴格時先保留 BF16。

## 1　部署前的三項限制

每層從 [50 個候選](results/full/candidates.json) 選一個，包含 BF16、不同 K/V 位寬、V rank 與近期 BF16 頁數。沿用 Qwen3-0.6B 的 28 層，共 1,400 個選項。[離線求解器](mixed_plan.py)使用二元變數，最小化預測失真。

$$
\min_x \sum_{l,c}x_{lc}D_{lc}
\quad\text{s.t.}\quad
\sum_c x_{lc}=1,\quad
\sum_{l,c}x_{lc}M_{lc}\le B,\quad
\sum_{l,c}x_{lc}T_{lc}\le T,\quad
\sum_{l,c}x_{lc}R_{lc}\le\epsilon.
$$

- **容量** 包含 KV、常駐量化及重建參數與 reader 工作區。以 8K、batch 4 的 BF16 需求 3,584 MiB 為基準，上限 60%，即 2,150.40 MiB。
- **時間** 沿用同一張 RTX 4080 SUPER 上各候選的代表層 CUDA events 讀取時間，按層相加，上限為 BF16 的 78%，約 5,949 μs。這個限制無法保證端到端延遲或線上 P95。
- **檢索風險** 使用下方無量綱的答案分數漂移代理值。預設上限為只最小化風險與只最小化失真兩個可行解的風險中點，完全取自校準集。可手動設定。求解器在無解時報錯，沒有自動放寬預算。

### 預測幾何

[校準程式](predictive_calibrate.py)凍結模型和前綴。在 WikiText-2 validation 的第 2–9 段，每段 8,192 tokens，取最後一個 query。從 BF16 的下一 token 分布各抽 8 次，對每層輸出投影前的 attention 向量求 log probability 梯度。令候選引起的該層 attention 變化為 $e_{lc}$，使用經驗 Fisher 二次型。

$$
D_{lc}=\frac12\mathbb E_{q,y\sim p_{\rm BF16}}[(\nabla_{a_l}\log p(y\mid q)^\top e_{lc})^2].
$$

計算內積即可，無須建立完整矩陣。此近似忽略層間交叉項、較高階效應及前綴誤差傳播。預測值是用來排序的局部近似，不能直接當成原生多步 KL。**Predictive 與 Guarded 的目標都沒有加上舊 Metric Head 的分數。** 原先 low-rank 候選沿用同一套訓練基底，但兩個新解都只選完整維度。

### 檢索風險

使用 LongBench passage_retrieval_en 第 24–39 筆校準，索引從 0 起算。固定回答開頭為 `Paragraph `，令 $m$ 為答案首位數字的 logit 減去 BF16 得分最高的其他數字 logit。候選風險為

$$
R_{lc}=\mathbb E_q\left[\frac{\left|\nabla_{a_l}m(q)^\top e_{lc}(q)\right|}{\max(1,|m(q)|)}\right].
$$

各層取絕對值後加總，避免正負抵消。分母設下限 1，防止極小差距主導配置。這只約束校準樣本的一階近似。相同首位的多位數、數字以外的競爭 token、回答格式及後續生成錯誤都可能被漏掉。原生驗證會比較完整段落編號。

## 2　相同預算下的 GPU 實測

單卡 RTX 4080 SUPER，Qwen3-0.6B BF16，8K、batch 4。每請求輸入 8,064 tokens，輸出 128 tokens。四個配置均在本輪重測，啟用 CUDA Graph。每組獨立程序，暖機一輪後取三輪中位數。總吞吐含排程、prefill、打包與解碼，不含模型載入、編譯與 graph capture。[原生計時](serve_bench.py)和[強制相同輸出比較](serve_quality.py)分開執行。

| 方案 | KV + 工作區 MiB | 讀取估計 μs | 端到端 tok/s | Decode tok/s | P95 步長 ms | 原生 KL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 3584.00 | 7626.8 | 280.97 | 451.25 | 9.19 | 0 |
| Compact | 2149.91 | 4954.1 | **320.08** | **561.95** | 7.54 | 0.001409 |
| Predictive | 2149.34 | 5000.2 | 316.49 | 551.27 | 7.60 | **0.001119** |
| Guarded | 2149.34 | 5000.2 | 312.33 | 538.09 | 7.90 | 0.001240 |

Guarded 比 BF16 吞吐高 11.16%，比 Predictive 低 1.31%。兩個新解的估計成本一樣，實測有波動。兩者都是 23 層 INT8 K、5 層 BF16 K、25 層 INT8 V、3 層 INT4 V，14 層額外保護 3 頁。風險約束改變了第 0、6、15、21、22、25 層的 K 位寬或近期頁配置。

| 方案 | 預測失真 ↓ | 校準風險 ↓ | 獨立實測漂移 ↓ | 完整編號答對 | 舊版自由生成分數 ↑ |
|---|---:|---:|---:|---:|---:|
| BF16 | 0 | 0 | 0 | 37/64 | 71.53 |
| Compact | 1.402e−5 | 0.04998 | 0.04648 | 37/64 | 64.58 |
| Predictive | 3.162e−6 | 0.04999 | 0.03595 | 37/64 | 64.58 |
| Guarded | 3.593e−6 | 0.03843 | 0.03218 | 37/64 | 65.28 |

- [獨立驗證](retrieval_probe.py)取第 40–103 筆，原生引擎固定格式，最後一個提示 token 經 decode，接著貪婪生成，解析開頭完整數字。與 BF16 使用同一競爭數字計算實際漂移。風險上限 0.039023，最低可行風險約 0.028061。Guarded 比 Predictive 校準風險低 23.12%，實測平均漂移低 10.50%。逐題配對重抽 20,000 次，漂移差 −0.00378 的 95% 區間為 [−0.01760, +0.00956]。
- [舊版自由生成](long_eval.py)取第 0–23 筆，沿用原有 16 個強制提示 token、32 個生成 token 及數字匹配得分。BF16、Compact 沿用先前輸出，另兩組重新測量。兩種協定的分數不可直接相減。
- [答對題流失檢查](retrieval_audit.py)另計算原本答對、壓縮後答錯的條件機率。Guarded 在原本 37 題答對中流失 0 題。假設獨立且同分布，以單側 95% Clopper–Pearson 計算上限為 **7.78%**。示範門檻 5% 未通過。門檻是本次示例，與 MILP 的 ε 單位不同。若持續零流失，至少需 59 題基準答對才可能通過。索引切分沒有保證題目獨立，正式部署前應使用獨立且代表目標工作負載的資料，預先固定方案與門檻。

| 語料 PPL | BF16 | Compact | Predictive | Guarded |
|---|---:|---:|---:|---:|
| WikiText-2 完整 test | 19.1674 | 19.1698 | 19.1670 | 19.1700 |
| C4 前 65,536 個預測 | 30.3585 | 30.3519 | 30.3563 | 30.3601 |
| PG-19 首 8 本片段 | 33.0720 | 33.0601 | 33.0587 | 33.0638 |

PPL 沿用 [FULL.md](FULL.md) 的分頁 teacher forcing 模擬及 BF16、Compact 數據。原生 KL 使用 4×128 個相同目標 token。

## 3　Metric Head 獨立貢獻核實

**未能證明獨立增益。** 這個結論僅適用於此模型、候選表、預算與工作負載。未檢出顯著差異無法證明兩個方法等效，也無法排除其他硬體或壓縮預算上的效益。

### 固定其他條件，移除 Metric Head 評分

[重新求解](head_ablation.py)保留原先 Compact 的 1,400 筆候選、容量 60%、讀取時間 78%、同一組校準查詢和相同求解器。只將逐層目標由 $\max(D_{\rm head},D_{W_o})$ 改成 $D_{W_o}$。兩組均無低秩層，不需訓練基底做推論。差異只在第 6、8、14、25 層，兩者估計成本同為 2,254,341,740 bytes 與 4,954.11 μs。再將風險上限 0.039023 套用到上述兩個舊目標，[兩個解](results/predictive/head_pairs.json)連位寬與保護頁數都一樣。這個對照和新的 Fisher 目標分開計算。

| 新增配對測試 | Compact 含 Head | 只用輸出投影 | 雙側檢定 |
|---|---:|---:|---:|
| PG-19 60 本書片段 PPL ↓ | 27.105941 | 27.106491 | p = 0.768 |
| 96 題段落編號完全答對 ↑ | 56 | 57 | p = 1.000 |

- [逐書紀錄](results/predictive/head_pg.json)使用 PG-19 第 40–99 筆，每本最多 16,385 tokens，共 949,133 個預測。加入 Head 後 33 本改善、27 本退步。以總 NLL 除以總預測數計算整組 PPL，變化 **−0.00203%**。20,000 次逐書配對重抽樣 95% 區間 **[−0.01565%, +0.01108%]**。以書為單位隨機交換兩組標籤 100,000 次計算雙側 p 值。另重算 [原本 16 本的比較](FULL.md)，較寬預算下 Adaptive 對 projected 的區間也跨過零。
- [有 Head](results/predictive/head_compact.json)與[無 Head](results/predictive/head_nohead.json)使用第 104–199 筆段落檢索題，沿用固定格式與完整編號計分。同一題目只有 1 題由對轉錯，0 題由錯轉對，採 exact McNemar 雙側檢定。只有一對不一致，檢定力有限。

### 預測幾何是否能預測實際 KL？

[單層干預](predictive_validate.py)使用 WikiText-2 test 開頭 8 個獨立的 8K 區塊。每次只替換一層歷史 KV，首尾 BF16，記錄最後一個查詢的實際輸出 KL。共 8 × 28 × 3 = 672 次干預。按層和位寬對 8 個區塊取平均。表中為 Spearman 相關，越高表示越能預測實測 KL 排序。

| 排序訊號 | K8 V8 | K8 V4 | K4 V8 | 合併 84 個選項 |
|---|---:|---:|---:|---:|
| Metric Head | 0.096 | 0.051 | 0.487 | 0.407 |
| 輸出投影 | 0.215 | 0.129 | 0.537 | 0.446 |
| 經驗 Fisher | −0.015 | 0.144 | 0.492 | 0.409 |

位寬差異會提高合併相關。Fisher 和舊訊號的校準樣本數、查詢位置不同，以上只比較現成預測器，不能據此宣稱某種幾何普遍更好。尤其 K8 V8 排序仍不可靠。

[額外資訊分析](report_head.py)在每種位寬內分別對分數與實測 KL 取秩，控制輸出投影與 Fisher 排序後，合併殘差得到偏秩相關 −0.170。以整層為單位、三種位寬同步置換 20,000 次，探索性 p = 0.186。Transformer 各層未必可交換，此 p 值只供參考。再以每次保留一層的方式，僅在其他 27 層擬合排名迴歸。加入 Head 前後，K8 V8 的樣本外相關 0.101 → 0.104，K8 V4 為 −0.240 → −0.096，K4 V8 為 0.473 → 0.402。效果方向不一致。建議保留 Head 作研究對照，尚無依據把它列為必要元件。

## 4　重現與部署

從 experiments/recoverable_kv 目錄執行。離線核對僅需 Python、NumPy 與支援 milp 的 SciPy。畫圖另需 Matplotlib。CPU 腳本會從原始候選資料、敏感度及配對記錄重算，核對配置、限制、題目雜湊和 NLL。請勿使用 python -O 停用檢查。

```bash
python test_predictive.py
python report_predictive.py results/predictive
python report_head.py results/predictive
python book_intervals.py results/full/full_pg.json
MPLBACKEND=Agg python predictive_plot.py results/predictive ../../assets/research/predictive.svg
```

以下部署前檢查預期以狀態碼 2 結束，表示目前樣本無法確認流失率低於示例門檻。它只檢查這組固定的 Guarded 與 BF16 配對資料，不會自動更換服務配置。

```bash
python retrieval_audit.py results/predictive --max-loss-rate 0.05
```

重新求解時，建立獨立輸出目錄。校準資料與候選表以 SHA-256 綁定，若重新量測候選需重做敏感度。自訂方案若選出低秩候選，匯出需保有相符的 KL 基底。

```bash
mkdir -p ../../artifacts/new-plan
cp results/predictive/sensitivities.json ../../artifacts/new-plan/
python predictive_plan.py ../../artifacts/new-plan --capacity 0.60 --latency 0.78 --epsilon 0.039
python export_stream.py ../../artifacts/kl ../../artifacts/new-plan/guarded ../../artifacts/new-plan/guarded.json
```

GPU 完整重跑沿用 [FULL.md](FULL.md) 環境及原始資料版本。預設載入已發布的方案。若要重新計算梯度並求解，另依 [KL_SERVING.md](KL_SERVING.md) 準備 P 同層的 kl/metric_geo.pt、kl/fit.pt，設定 RECALIBRATE=1。此流程沿用 [原始時間表](results/full/candidates.json)，不會自動校準其他 GPU 的讀取時間。

```bash
export MODEL=/path/to/Qwen3-0.6B
export DATA=/path/to/wikitext-2-raw-v1
export SOLVER_PYTHON=python
export P=../../artifacts/predictive-replay
bash run_predictive.sh
```

在 [原生 LLM 範例](FULL.md#如何使用) 的 metric_cache 改用下列任一目錄，搭配 metric_stream=True 即可測試。服務預設值維持原狀。

| 目錄（相對 repo 根目錄） | 用途 |
|---|---|
| experiments/recoverable_kv/results/predictive/predictive | 經驗 Fisher 目標，限制記憶體與讀取時間 |
| experiments/recoverable_kv/results/predictive/guarded | 新增檢索風險限制 |
| experiments/recoverable_kv/results/predictive/nohead | 在原 Compact 預算只用輸出投影誤差 |
