# Quality-Constrained GPU-aware MILP

[KVPareto](../../README.md) · [繁體中文首頁](../../README.zh-TW.md) · [研究索引](README.md)

[理論與證明](QC_THEORY.md) · [配置](qc_design.py) · [求解器](qc_solve.py) · [校準](results/qc/cal.json) · [決策](results/qc/decision.json) · [留出測試](results/qc/test.json) · [結果摘要](results/qc/summary.json)

**QC 31 相對原生 BF16 CUDA Graph 的端到端吞吐提高 22.80%，解碼吞吐提高 40.89%，常駐 KV 減少 49.11%。** [同輪 BF16 紀錄](results/qc/serving_8192_4_dense.json)與 [QC 31 紀錄](results/qc/serving_8192_4_qc.json)皆使用 CUDA Graph。[基準路徑](serve_bench.py)使用同一分支的 dense 模式，關閉壓縮。P95 解碼步耗時由 9.60 降到 6.94 ms，減少 27.70%。

以 Compact 隔離既有壓縮帶來的收益後，QC 31 另外提高 4.25% 吞吐並減少 14.02% 常駐 KV。原生 PPL 相對 BF16 增加 0.462%，相對 Compact 增加 0.694%，因此保留較嚴格的原始品質判定，仍建議先用 Compact。

![左圖比較一階預測與校準實測 KL，右圖比較原生 BF16 CUDA Graph 與三組壓縮方案](../../assets/research/qc.svg)

左圖虛線是 KL 上限，顏色依所有限制共同判定。右圖圓點是各程序的中位數，長條取各程序中位數的中位數，BF16 一個程序，其餘各三個。兩圖使用不同評估流程。

[後續實驗](ADAPTIVE.md)在相同成本表與限制下，只查詢三個候選就找回配置 31，另需 Compact 與 BF16 基準。

## 選擇流程

![聯合校準、品質限制、GPU 成本最佳化與原生驗證](../../assets/research/qc_pipeline.svg)

1. 以 Compact 為起點，開關六組互不重疊的層。先測 32 種配置，全部通過校準 KL，再加入第六組，於測試前固定 64 種組合及獨立的 GPU Tight。編號是開關的二進位值，31 開啟第 0 至 4 組，保留第 5 組的原始設定。
2. 以 BF16 常駐 KV 的 60% 即 2,150.4 MiB 為上限。PPL 相對 BF16 與 Compact 中較低者最多增加 0.5%，平均 KL 由 BF16 指向候選，上限 0.002 nats。檢索流失上限本輪設為 5%，只計 Compact 原本答對的題目。
3. 以六段校準平均及逐一移除一段的結果檢查品質。兩者都留下 35 個組合。把 29 個違規組合編成 9 條線性排除式，保留原始可行集合。採用[實測 GPU 分層成本](results/fused/fused_grid.json)最小的解，並以枚舉核對。35% 的 Tight 預算下，已測候選無可行解。
4. 凍結配置再做兩種測試。完整組合量測選出 31，一階近似選出 55。後者的校準 KL 預測為 0.001973，實測為 0.002136。這項偏差在留出尾段仍足以影響是否放行。

![64 種配置的可行集合與排除式](../../assets/research/search.svg)

## 原生 CUDA Graph

Qwen3-0.6B，RTX 4080 SUPER，batch 4，每請求 8,064 輸入加 128 輸出。端到端計入排程、prefill、打包及 decode，排除載入、編譯及 capture。KV 不含權重、工作區與讀取暫存。每程序暖機一次後計時三次。BF16 和 55 各跑一個程序，其餘各三個。品質另以固定序列評估 512 個預測位置。

| 配置 | KV MiB | 打包 ms | Decode tok/s | 端到端 tok/s | PPL | KL |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 3584.0 | 0 | 432.7 | 271.2 | 16.6579 | 0 |
| Compact | 2121.2 | 9.40 | 568.1 | 319.5 | 16.6195 | 0.001298 |
| 一階 55 | 1839.1 | 10.69 | 571.0 | 321.1 | 16.7028 | 0.001681 |
| **聯合 31** | **1823.9** | 10.92 | **609.6** | **333.1** | 16.7349 | 0.001592 |
| GPU Tight | 1075.1 | 16.56 | 804.6 | 382.3 | 17.8501 | 0.082717 |

31 的 decode 增加 7.31%，打包多花 1.52 ms。三輪端到端分別為 333.1、325.8、336.0 tok/s，Compact 為 308.1、320.9、319.5。樣本有限，尚無跨機器或負載的加速保證。31 的 PPL 相對 BF16 增加 0.462%，相對 Compact 增加 **0.694%**，超過預定上限。

## WikiText-2 尾段與 LongBench 檢索

每段 8,193 個 token，測最後 128 個預測位置。校準使用 validation 第 6 至 11 段，留出使用 test 第 24 至 35 段，共 1,536 個預測。段落從 0 編號。重用稠密前綴，聚合頁經 Triton 打包後按群大小展開供模型評估。原生測試使用另一組文本與實際讀取核心，因此兩組 PPL 的差距無法單獨歸因於核心。兩者都沒有涵蓋完整 WikiText-2。

| 配置 | 尾段 PPL | KL | 檢索答對 / 128 | 流失 / 78 |
|---|---:|---:|---:|---:|
| BF16 | 21.6566 | 0 | 未測 | — |
| Compact | 21.6312 | 0.001156 | 78 | 0 |
| 一階 55 | 21.5614 | 0.002047 | 76 | 2 |
| **聯合 31** | **21.6238** | **0.001673** | **76** | **3** |
| GPU Tight | 21.3745 | 0.067384 | 38 | 41 |

以 12 段配對重抽樣 20,000 次，31 的 PPL 相對變化為 −0.034%，95% 區間為 −0.305% 至 +0.249%。KL 區間為 0.001459 至 0.001918。這些區間只描述尾段抽樣變異。

LongBench passage_retrieval_en 固定答案前綴 Paragraph，模型貪婪生成段號。校準題號 24–39，測試題號 40–103 與 136–199。31 在第 80、151、169 題流失，另答對一題 Compact 錯的題目。流失率 3.85% 的單側 95% 上界為 **9.64%**，不足以確認低於 5%。本輪校準與測試互斥，部分資料在歷史研究用過。

**下一個可否證的實驗**　用相同文本、相同預測位置配對比較展開與原生讀取，先分離文本差異與執行誤差。再將原生校準納入失敗模式，保留全新測試集。另有[整批隨機路由推導](QC_THEORY.md)，估計 51.86% 批次使用 31 時理想吞吐為 326.4 tok/s，尚未量測雙 Graph 的總顯存和切換成本。

## 重現

在本目錄以 Python、NumPy、SciPy、Matplotlib 執行，可離線重算決策與圖表。

```bash
python test_qc.py
MPLBACKEND=Agg python report_qc.py results/qc /tmp/qc.svg > /tmp/qc.json
diff results/qc/summary.json /tmp/qc.json
```

重新量測需使用專案 GPU 環境及既有 GPU 成本表。MODEL 指向 Qwen3-0.6B，DATA 指向含 WikiText-2 Arrow 檔案的目錄，LONG_DIR 指向含 LongBench long.zip 的目錄。若 GPU 環境缺 SciPy，可設定 SOLVER_PYTHON 指向另一個 Python。結果預設寫入 artifacts/qc-replay。

```bash
export MODEL DATA LONG_DIR
bash qc_runs.sh
```
