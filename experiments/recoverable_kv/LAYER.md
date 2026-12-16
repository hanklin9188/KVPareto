# 逐層 K/V 量化與原生 CUDA Graph 搜尋

[首頁](../../README.zh-TW.md) · [數據](results/layer) · [逐層預測](layer_native.py) · [兩階段 MILP](layer_solver.py) · [驗證](layer_report.py)

![實際逐層配置與同容量 KL](../../assets/research/layer.svg)

## 實測結果

| 模型 | 驗證選擇 | BF16 → 選定 tok/s | KV 節省 | BF16 → 選定 PPL | 最差批次 ΔPPL | 壓力 KL | 測試門檻 |
|---|---|---:|---:|---:|---:|---:|---|
| Qwen3 0.6B | mix14 | 495.62 → 540.08 (+8.97%) | 48.18% | 18.4213 → 18.4870 | +0.681% | 0.001485 | 失敗 |
| Llama 3.2 3B | mix12 | 184.74 → 188.66 (+2.12%) | 53.65% | 6.9027 → 6.8929 | -0.037% | 0.001306 | 通過 |
| Llama 3.2 1B | mix12 | 475.50 → 504.23 (+6.04%) | 52.96% | 8.8291 → 8.8469 | +0.402% | 0.001289 | 通過 |
| SmolLM2 360M | mix14 | 847.74 → 934.45 (+10.23%) | 47.49% | 11.5938 → 11.6387 | +0.421% | 0.001356 | 通過 |

base 表示固定 K8/V4。mix 後面的數字為每層 K 加 V 的平均位元上限。下表固定容量，比較 base 與 mix12，另列四種位元對在兩組 prompt 上的逐層敏感度排名相關。

| 模型 | 平均 KL 固定 → 逐層 | 8/4 ρ | 4/8 ρ | 4/4 ρ | 8/8 ρ |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 0.001688 → 0.002039 | 0.677 | 0.678 | 0.759 | 0.560 |
| Llama 3.2 3B | 0.001000 → 0.001170 | 0.174 | 0.610 | 0.487 | 0.448 |
| Llama 3.2 1B | 0.001162 → 0.001188 | -0.129 | 0.615 | 0.541 | 0.324 |
| SmolLM2 360M | 0.001632 → 0.002171 | 0.830 | 0.891 | 0.891 | 0.810 |

## 結論與失敗案例

**相同容量的四組對照，固定 K8/V4 平均 KL 都較低。** 逐層局部誤差無法充分反映後續層傳播。Llama 1B 的 K8/V4 敏感度排名相關甚至為負，單一末端 query 不足以穩定辨識關鍵層。

- Llama 3B 的逐層配置含 13 層 K8/V4、1 層 K4/V8、7 層 K4/V4 和 7 層 K8/V8。固定 K8/V4 已達 187.93 tok/s，逐層方案只多 0.39%。這次沒有證據支持 3B 預設改成逐層配置。
- SmolLM2 的固定方案及 mix12 都未通過測試，放寬到 mix14 後通過。容量增加與配置改變同時發生，無法歸因於逐層選擇本身。
- Qwen 的 mix14 驗證最差批次 PPL 增加 0.391%，測試增至 0.681%。固定 K8/V4 測試反而通過。保留事先選擇可看出搜尋在小樣本下仍會選錯。

[原生環形快取回歸](results/layer/ring_tests.txt)涵蓋四種模型幾何，與逐頁量化的 PyTorch 計算對照。執行 `python test_full.py` 可重測。Qwen3.5 4B 混合注意力與 8B 量化權重尚未納入本輪。

## 實驗問題

在相同 KV 容量下，把部分層從 K8/V4 降至 K4/V4，把省下的空間分配給 K8/V8，是否能降低整個模型的輸出失真？我們分開報告同容量對照與允許增加容量的搜尋結果。每個模型先跑原生 BF16 CUDA Graph，保留相同 prompt 的逐 token 教師分布。

## 逐層預測

對每層 $l$、位元對 $a$ 與校準請求 $s$，取 prefill 最後一個 query，計算

$$
e_{las}=\frac{\|\mathrm{Attn}(q,K_a,V_a)-\mathrm{Attn}(q,K,V)\|_2^2}
{\max(\|\mathrm{Attn}(q,K,V)\|_2^2,10^{-10})}.
$$

保留第一頁與最後一頁，其他 14 頁各 256 tokens。K 按頁及通道取 scale，V 按 token 取 scale。四種選項依次為 K8/V4、K4/V8、K4/V4、K8/V8。相同演算法在各模型重新量測，無需共享層數或訓練權重。用另一組 prompt 比較每種配置的逐層平均誤差排名。Spearman 相關衡量局部誤差排名能否重現，無法直接證明最終 KL 可預測。

## 兩階段求解

第一階段令 $x_{la}$ 為二元變數，求解

$$
\min t,\quad
\sum_{l,a} e_{las}x_{la}\le t\quad\forall s,\quad
\sum_a x_{la}=1,\quad
\sum_{l,a}(b^K_a+b^V_a)x_{la}\le Lc.
$$

從平均 $c=12$ bits 開始，固定 K8/V4 作為獨立對照。對每個已測配置 $p$ 加入 $\sum_l x_{l,p_l}\le L-1$，避免重測。若當前逐層方案未通過驗證，依次放寬至 14、15 bits。每輪重新分配 GPU 快取並重新 capture，透過引擎的 generate 與 teacher forcing 分別評估速度及品質。決策不假定位元增加必會改善 PPL。

第二階段在實測集合中選一個方案 $p$，最大化 $\sum_p y_p\,\mathrm{TPS}_p$。使用 one-hot 變數與三條硬限制。

- 常駐 KV 不超過同容量 BF16 的 60%，含 scales、索引及 BF16 邊界。
- 任一驗證批次的 PPL 相對增加不超過 0.5%。
- 每批四條請求輪流移除一條後，其餘三條的平均 KL 最大值不超過 0.002。

無解時回傳空值。每個模型先寫入 locked.json，再評估壓縮測試集。報告程式以完整列舉與 MILP 交叉核對已測方案。這套有限預算搜尋無法保證取得全部 $4^L$ 個配置的全域最快解。語言門檻不涵蓋檢索風險。

## 環境與資料

RTX 4080 SUPER 16GB，BF16 權重，4,096 tokens，batch 4。每模型使用自己的 tokenizer。WikiText-2 raw 從頭切為 4,097-token 區塊。validation 區塊 8–11 估計敏感度，12–15 檢查排名，0–7 作為兩批原生校準。test 區塊 0–7 共 1,024 個預測位置，PPL 由平均 NLL 取指數。測試文本與較早研究部分重疊。

計時使用第一批 3,968 tokens 輸入、128 tokens 輸出，含排程、prefill、打包及 decode。每配置暖機一次，計時三次取中位數。單程序、無併發，排除權重載入、搜尋和 graph capture。品質測量使用 3,969 tokens 前綴和 128 個 teacher-forced 預測。顯存節省只計常駐 KV，排除工作區、權重及預留空頁。單次實驗的小幅差距可能受時脈和系統負載影響。

## 重現

從本目錄執行，GPU 環境另需 SciPy。將 MODEL、LARGE、LLAMA、SMOL 分別指向 Qwen3-0.6B、Llama-3.2-3B、Llama-3.2-1B、SmolLM2-360M-Instruct。DATA 指向含 wikitext-validation.arrow 及 wikitext-test.arrow 的目錄。使用新的 OUT 路徑以免混入舊檔。教師 logits 僅存本機。

```bash
OUT=../../artifacts/layer-new bash layer_runs.sh
python layer_report.py
python layer_plot.py
python -m unittest test_layer test_portable
```

最後三行針對已發布數據執行，繪圖另需 Matplotlib。每個配置的 allocation.json 可透過 LLM 的 metric_cache 目錄與 metric_stream=True 載入。使用相同模型、max_model_len=4096、max_num_seqs=4、max_num_batched_tokens=16384。
