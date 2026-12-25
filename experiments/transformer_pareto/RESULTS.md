# Llama 3.2-3B · 全模型壓縮初步實驗

[URTC 三批次與開源框架完整比較](results/unified/)

[研究步驟與執行指令](README.md) · [原始計時、逐窗分數與消融](results)

單張 RTX 4080 SUPER 16 GB，Llama-3.2-3B base，Batch 1，8,064 輸入與 128 greedy 輸出。以下為 Offline CUDA Graph 的本機結果。模型與 KV 均在 GPU，顯存欄是 PyTorch allocated 峰值。實驗版本與先前的固定批次比較不同，請在每組內比較。

## QC7 × MLP INT8

[Validation](results/factorial/validation/summary.csv) · [Test](results/factorial/test/summary.csv) · [配對消融](results/factorial/test/contrasts.csv) · [凍結決策](results/factorial/selection.json)

沿用下節的三組基準，再實測聯合配置。只用驗證資料選擇此四組內的最高可行吞吐。這是同一硬體上的後續分析，沒有增加基準樣本數。

| 測試配置 | E2E tok/s | 穩態 tok/s | TTFT ms | Peak MiB | PPL | KL |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 59.93 | 82.55 | 603 | 7,722 | 5.95621 | 0 |
| QC7 | 60.47 | 83.08 | 606 | 7,290 | 5.95720 | .001381 |
| MLP INT8 | 65.08 | 108.44 | 797 | 5,737 | 5.96463 | .000922 |
| QC7 + MLP INT8 | 67.77 | 116.41 | 799 | 5,306 | 5.96384 | .001777 |

聯合配置在本輪通過限制。相對 BF16，E2E +13.08%、Decode +41.01%、峰值 −31.29%，TTFT 增加 32.45%。五輪 E2E 為 67.58–68.78 tok/s。PPL 增加 0.128%，最壞留一增幅 0.214%，最壞 KL .001883，接近 .002 限制。Top-1 一致率 99.02%，簡單檢索 8/8。實測 KL 比兩個單獨 KL 的總和低 .000526。這個配置保留原始 MLP 寬度，沒有使用神經元聚合或 Metric Head。

## 五輪測量

[Validation](results/confirm/validation/summary.csv) · [Test](results/confirm/test/summary.csv) · [凍結決策](results/confirm/selection.json)

每組暖機兩輪。測試集評分 8 個視窗共 1,024 個位置，另有 8 題三位數檢索。所有四組都答對 8 題。

| 配置 | E2E tok/s | Decode tok/s | 首 token ms | 峰值 MiB | PPL | KL | Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 59.93 | 82.55 | 603 | 7,722 | 5.95621 | 0 | 100% |
| QC7 | 60.47 | 83.08 | 606 | 7,290 | 5.95720 | .001381 | 99.22% |
| 共享詞表 INT8 | 62.59 | 88.32 | 607 | 7,349 | 5.94783 | .000632 | 99.12% |
| MLP INT8 | 65.08 | 108.44 | 797 | 5,737 | 5.96463 | .000922 | 98.83% |

**MLP INT8** 在這四組中由驗證集選出。相對 BF16，測試吞吐增加 8.59%，穩態解碼增加 31.36%，峰值下降 1,985 MiB，首 token 多等約 193 ms。PPL 增加 0.141%，留一視窗的最壞增幅為 0.246%。若應用對首 token 延遲敏感，請在搜尋前把 TTFT 約束設到實際目標。例如 700 ms 會排除這次的 MLP INT8。

## 結構縮減與量化消融

[16 組驗證](results/core/validation/summary.csv) · [16 組測試](results/core/test/summary.csv) · [配對差異](results/core/test/contrasts.csv)

本節與下節各自使用 quick，只有一輪計時、32 個預測與 1 題檢索。優先檢查明顯失真與程式路徑。兩節與五輪實驗的樣本重疊，不能將它們合併成獨立重複結果。

| 每層寬度 8,064 | 測試 PPL 相對變化 | KL |
|---|---:|---:|
| 直接剪枝 | +4.35% | .009534 |
| 依啟動能量聚合 | +4.13% | .007655 |
| 依輸出權重聚合 | +4.99% | .009211 |

同一批移除通道加入最小平方補償後，KL 略降，PPL 增幅卻更高。全模型投影與詞表 INT8 加每層聚合再疊加 QC7，雖達 72.90 tok/s，PPL 增幅 4.74%、KL .009324，超出品質限制。單獨 MLP INT4 也只有 26.97 tok/s，KL .046087。這是本實作的結果，不能推論其他 INT4 核心的效能。

快測選出的詞表 INT8 在 test 的 PPL 增加 0.596%，未通過。較多樣本的評估改變了選擇，也顯示單一視窗不足以定案。

## Metric Head 消融

[八組驗證](results/geometry/validation/summary.csv) · [八組測試](results/geometry/test/summary.csv) · [配對差異](results/geometry/test/contrasts.csv)

在第 27 層（從 0 起算）移除 128 通道，三組的寬度和訓練資料相同。

| 度量 | BF16 KV 下測試 KL | BF16 KV 下 PPL 增幅 | QC7 下測試 KL | QC7 下 PPL 增幅 |
|---|---:|---:|---:|---:|
| 權重範數 | .001381 | 0.303% | .001783 | 1.340% |
| 靜態 Fisher | .000318 | 0.180% | .000682 | 0.456% |
| 動態係數 | .000309 | 0.448% | .000654 | 1.085% |

動態係數稍微降低測試 KL，但兩組 PPL 都比靜態係數高。三個搭配 QC7 的合併方案在 validation 全部超出 KL 預算。凍結的 QC7 基準也未通過短測試集的 PPL 門檻。這些結果不足以主張 Metric Head 有獨立、穩定收益。
