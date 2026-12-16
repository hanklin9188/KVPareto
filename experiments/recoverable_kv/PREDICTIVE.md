# Predictive Recoverability of KV Cache Compression

[KVPareto](../../README.md) · [繁體中文首頁](../../README.zh-TW.md) · [研究索引](README.md)

[原始數據](results/predictive) · [自動求解](predictive_plan.py) · [重現腳本](run_predictive.sh)

本輪研究兩件事。給定 KV 容量和 GPU 讀取預算，能否在部署前估計壓縮會改變多少輸出？若再限制檢索風險，是否真的能保住 BF16 原本答對的題目？

![Predicted risk and observed drift](../../assets/research/predictive.svg)

**目前結論**　新的求解器可以約束校準集上的分數漂移代理值。獨立測試的平均漂移也下降，但尚未證明實際答對率提升。建議保留 Compact 作為速度對照，對文件定位要求嚴格時先保留 BF16。

## 1　部署前的三項限制

每層從 [17 個候選](results/full/candidates.json) 選一個，包含 BF16、不同 K/V 位寬 與近期 BF16 頁數。沿用 Qwen3-0.6B 的 28 層，共 476 個選項。[離線求解器](mixed_plan.py)使用二元變數，最小化預測失真。

$$
\min_x \sum_{l,c}x_{lc}D_{lc}
\quad\text{s.t.}\quad
\sum_c x_{lc}=1,\quad
\sum_{l,c}x_{lc}M_{lc}\le B,\quad
\sum_{l,c}x_{lc}T_{lc}\le T,\quad
\sum_{l,c}x_{lc}R_{lc}\le\epsilon.
$$

- **容量** 包含 KV、常駐量化參數與 reader 工作區。以 8K、batch 4 的 BF16 需求 3,584 MiB 為基準，上限 60%，即 2,150.40 MiB。
- **時間** 沿用同一張 RTX 4080 SUPER 上各候選的代表層 CUDA events 讀取時間，按層相加，上限為 BF16 的 78%，約 5,949 μs。這個限制無法保證端到端延遲或線上 P95。
- **檢索風險** 使用下方無量綱的答案分數漂移代理值。預設上限為只最小化風險與只最小化失真兩個可行解的風險中點，完全取自校準集。可手動設定。求解器在無解時報錯，沒有自動放寬預算。

### 預測幾何

[校準程式](predictive_calibrate.py)凍結模型和前綴。在 WikiText-2 validation 的第 2–9 段，每段 8,192 tokens，取最後一個 query。從 BF16 的下一 token 分布各抽 8 次，對每層輸出投影前的 attention 向量求 log probability 梯度。令候選引起的該層 attention 變化為 $e_{lc}$，使用經驗 Fisher 二次型。

$$
D_{lc}=\frac12\mathbb E_{q,y\sim p_{\rm BF16}}[(\nabla_{a_l}\log p(y\mid q)^\top e_{lc})^2].
$$

計算內積即可，無須建立完整矩陣。此近似忽略層間交叉項、較高階效應及前綴誤差傳播。預測值是用來排序的局部近似，不能直接當成原生多步 KL。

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

### 預測幾何是否能預測實際 KL？

[單層干預](predictive_validate.py)使用 WikiText-2 test 開頭 8 個獨立的 8K 區塊。每次只替換一層歷史 KV，首尾 BF16，記錄最後一個查詢的實際輸出 KL。共 8 × 28 × 3 = 672 次干預。按層和位寬對 8 個區塊取平均。表中為 Spearman 相關，越高表示越能預測實測 KL 排序。

| 排序訊號 | K8 V8 | K8 V4 | K4 V8 | 合併 84 個選項 |
|---|---:|---:|---:|---:|
| 輸出投影 | 0.215 | 0.129 | 0.537 | 0.446 |
| 經驗 Fisher | −0.015 | 0.144 | 0.492 | 0.409 |

位寬差異會提高合併相關。Fisher 和輸出投影的校準樣本數、查詢位置不同，以上只比較現成預測器，不能據此宣稱某種幾何普遍更好。尤其 K8 V8 排序仍不可靠。

## 3　重現與部署

從 experiments/recoverable_kv 目錄執行。離線核對僅需 Python、NumPy 與支援 milp 的 SciPy。畫圖另需 Matplotlib。CPU 腳本會從原始候選資料、敏感度及配對記錄重算，核對配置、限制、題目雜湊和 NLL。請勿使用 python -O 停用檢查。

```bash
python test_predictive.py
python report_predictive.py results/predictive
python book_intervals.py results/full/full_pg.json
MPLBACKEND=Agg python predictive_plot.py results/predictive ../../assets/research/predictive.svg
```

以下部署前檢查預期以狀態碼 2 結束，表示目前樣本無法確認流失率低於示例門檻。它只檢查這組固定的 Guarded 與 BF16 配對資料，不會自動更換服務配置。

```bash
python retrieval_audit.py results/predictive --max-loss-rate 0.05
```

GPU 重跑需要 [FULL.md](FULL.md) 的環境。預設重播已發布的配置。設定 RECALIBRATE=1 會重新計算敏感度並求解。腳本優先使用輸出目錄內的 candidates.json，否則使用已發布的時間表。更換候選表後必須重算敏感度，兩者以 SHA-256 綁定。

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
