# 最終 logits 敏感度與等容量交換

[首頁](../../README.zh-TW.md) · [探針](output_probe.py) · [候選與門檻](output_select.py) · [原始數據](results/output) · [重算](output_report.py)

![八個探針對比原生驗證與測試](../../assets/research/output.svg)

## 主要結果

四個模型都預測改善，**只有 Llama 3.2 3B 在原生測試的平均 KL 下降**。以下均為交換相對固定 K8/V4 的變化。層號從零開始，左層改 K4/V4，右層改 K8/V8。兩方案常駐 KV 等大。

| 模型 | 層號 | 探針 ΔKL | 驗證 ΔKL | 測試 ΔKL | 測試 ΔPPL | 測試吞吐變化 | 事前選擇 |
|---|---|---:|---:|---:|---:|---:|---|
| Qwen3 0.6B | 6 → 26 | −65.8% | +16.69% | +3.80% | −0.168% | +1.11% | 無解 |
| Llama 3.2 1B | 2 → 8 | −44.6% | +4.22% | +15.00% | +0.043% | −1.42% | 固定 |
| Llama 3.2 3B | 3 → 13 | −56.9% | −0.46% | −7.86% | −0.180% | +0.33% | 固定 |
| SmolLM2 360M | 14 → 11 | −45.0% | +8.34% | +9.36% | +0.070% | −2.02% | 無解 |

這是四組候選的診斷結果，沒有任何交換通過事前採用條件。Qwen 和 SmolLM2 的固定方案本身也未達驗證門檻。Llama 3B 驗證 PPL 相對固定方案略增約 0.015%，因此沒有用測試表現改寫原先的選擇。若嚴守品質條件，無解時應保留 BF16 或另找方案。

### 3B 追加確認

觀察到首輪結果後，固定第 3 層 K4/V4、第 13 層 K8/V8，其餘 K8/V4。用 test 區塊 24–39 的 2,048 個新預測位置再測一次，並在新程序中反轉原本的測試計時順序。計時仍使用原本第一批 prompt。這屬於探索性追加檢查。[原始檔](results/output/confirmation)

| 3B | BF16 | 固定 | 交換 |
|---|---:|---:|---:|
| 吞吐 tok/s | 183.29 | 187.15 | 187.12 |
| PPL | 5.56844 | 5.57990 | 5.57110 |
| 平均 KL | 0 | 0.000930 | 0.000912 |
| 壓力 KL | 0 | 0.001184 | 0.001247 |

交換相對固定的平均 KL 降 1.94%，PPL 降 0.158%，方向與首輪一致。吞吐差 −0.015%，壓力 KL 升 5.28%。平均品質有改善跡象，沒有穩定全面優勢。維持原先驗證決策。

### 成對計算有比單層相加可靠嗎？

把八條探針分成兩半，用一半估計所有有序配對的 KL 排名，另一半用實測配對 KL 排名作參考，交換兩半再取平均。相加預測為兩個單層 KL 之和扣除一次固定基準。表中為 Spearman 相關，越高越好。

| 模型 | 單層相加 | 直接成對 |
|---|---:|---:|
| Qwen3 0.6B | −0.009 | 0.056 |
| Llama 3.2 1B | 0.452 | 0.512 |
| Llama 3.2 3B | 0.116 | 0.142 |
| SmolLM2 360M | 0.028 | 0.013 |

三個模型的相關略升，仍難以穩定排序。每個模型從數百至上千個情境中挑選，只用八個位置評估，容易高估獲選方案的改善。單一位置的輸出也無法涵蓋多步生成後的快取差異。

[逐層結果](results/output/summary.json)的 layer_effects 報告各層單獨改動後的平均 KL 差及八次中改善的次數。[共享前綴數值檢查](results/output/attention_check.txt)按 KV 頭數、頭寬、分組、前綴長度、最大絕對誤差排列。八組均通過與逐情境 PyTorch 計算的容差檢查。探針以最近偶數捨入，實際 Triton 以加半後向下取整，兩者在半整數可能不同。

## 研究問題

[前一輪](LAYER.md)以各層 attention 的重建誤差配置位元，四個模型的同容量平均 KL 都比固定 K8/V4 高。本輪直接估計同一輸入上完整模型的最後輸出，檢查少量樣本能否預測原生 decode 的失真。固定 K8/V4 是配置對照，所有 KL 均以對應的未壓縮 BF16 分布為教師。

## 共享前綴，直接量測成對干預

在同一條前綴上，只做一次 BF16 prefill，保留各層 RoPE 後的 K 和 V。把不同配置當作平行的末端 query，每一層依位元組合重新分組，重用量化的歷史頁。不同配置在前面各層產生不同 hidden states，故當前 token 的 Q、K、V 都要重新計算。

若共享歷史的 attention 結果為 $u$、log-sum-exp 為 $L$，自身分數 $s=q^\top k/\sqrt d$，合併結果為

$$
o=u+\sigma(s-L)(v-u).
$$

由 softmax 分母分拆即可得到這個等式。每個配置繼續通過後續 Transformer 層和完整 LM head。探針在解量化後使用 FlashAttention，與原生 Triton 的捨入及計算順序可能不同。這個共享方法適用於第一個 decode 位置，後續生成的 KV 會隨配置分歧。

令 $D_s(C)=D_{KL}(p_{BF16,s}\Vert p_{C,s})$，基準 $C_0$ 為固定 K8/V4。對每一層量測改為 K4/V8、K4/V4、K8/V8 的單層輸出。另窮舉有序配對，把第 $i$ 層改為 K4/V4、第 $j$ 層改為 K8/V8。對每個配對直接計算 $D_s(C_{ij})$，可由下式分離交互作用。

$$
I_{ij}=D_s(C_{ij})-D_s(C_i)-D_s(C_j)+D_s(C_0).
$$

共 $2+3L+L(L-1)$ 個情境，含 BF16 與固定配置。候選限於同容量單層反轉或一次交換。分兩批各四條 prompt，最小化兩批中較大的平均 KL 比值，分母是該批固定配置的平均 KL。每個模型只選一個挑戰者。

## 原生驗證與拒絕條件

RTX 4080 SUPER、BF16 權重、4K、batch 4。使用 WikiText-2 raw，依各模型 tokenizer 從頭切成 4,097-token 區塊。validation 區塊 8–15 各取 3,968-token 前綴後的一個 query。原生 validation 與 test 各用該切分的區塊 0–7，兩批各 512 個 teacher-forced 預測。重用前輪 BF16 教師並核對 token 雜湊。這些文本曾參與早期研究。

固定和交換配置都重新 capture CUDA Graph。首批計時包含 prefill、打包、排程和 128 tokens 生成，排除搜尋、載入及 capture。暖機一次，正式三次取中位數。驗證先跑固定，測試先跑交換。微小速度差異可能源於時脈或順序。

只有交換配置在驗證集吞吐不減、平均 KL 與 PPL 不升、最差批次相對 BF16 的 PPL 增幅不超過 0.5%、逐批移除任一請求後的最大平均 KL 不超過 0.002，才採用交換。否則保留符合後兩項限制的固定配置，兩者均不合格就回傳空值。先寫入 locked.json，再測兩套方案，拒絕的結果也公開。測試結果不回填選擇。未評估檢索或長時間服務穩定性。

## 重現

從本目錄執行。沿用 [四模型環境變數](LAYER.md)，OUT 指向新目錄，GPU 可指定 Python 直譯器。沒有教師檔時腳本會先執行原生 BF16。已發布的 JSON 可在 CPU 上重算。

```bash
OUT=../../artifacts/output-replay bash output_runs.sh
PYTHONPATH=../.. python output_check.py
python output_report.py
python output_plot.py
python -m unittest test_output
```

使用已發布的 3B 配置追加測量時，另指定 CONFIRM 目錄。

```bash
export CONFIRM=../../artifacts/output-confirmation
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
python output_confirm.py dense
python output_confirm.py packed
```
