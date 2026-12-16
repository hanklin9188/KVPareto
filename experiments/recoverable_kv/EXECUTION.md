# QC31 執行配置與容量實驗

[首頁](../../README.zh-TW.md) · [原始量測](results/execution) · [MILP](execution_select.py) · [選擇紀錄](results/execution/choices.json) · [實際圖形複驗](results/execution/verification.json)

![容量與第二個 token 等待時間](../../assets/research/execution.svg)

## 一次決策涵蓋四個環節

以一個候選 $(C,R,F,B,W)$ 描述壓縮配置、讀取運算、預填融合、解碼圖形大小與單次預填請求數。輸入長度固定，將 $B$ 個請求分成每次 $W$ 個做 prefill，各自寫入固定 slot。完成所有 prefill 後，以同一張 batch $B$ 的 CUDA Graph 重播 127 次。這能降低 prefill 活化值峰值，代價是先處理的請求要等後面的請求完成 prefill 才能產生第二個 token。

1. **寫入**。QC31 的 17 層完整 K8/V8 頁可將 K 的 RoPE 與打包合為一個 Triton kernel，並寫回旋轉後的 K 供原生 FlashAttention prefill 使用。Q 單獨旋轉。另 11 層沿用雜湊、聚合與量化融合。沒有把整個 FlashAttention prefill 合進同一個 kernel。
2. **讀取**。原版 QC31 已在頁內反量化，計算局部 softmax 並跨頁歸併。新路徑把完整 K8/V8 頁的 scale 移至 Q 與 attention 權重，避免在每個 K/V 元素上乘 scale。
3. **運算**。以 BF16 或 INT8 執行頁內矩陣乘法。INT8 路徑動態量化每列 Q 和權重，使用 INT32 累加，保留 BF16 邊界頁。聚合層不變。這是 KV attention 的局部 INT8，模型權重仍為 BF16。
4. **排程**。每個配置分開建立圖形，固定預填波次，測量可完成的 batch、吞吐、首 token 和 token 間隔。將品質不合格、延遲超標及顯存不足的候選排除。

## 計算等價性與誤差

每頁令 $K=K_c\operatorname{diag}(s_K)$、$V=\operatorname{diag}(s_V)V_c$。$s_K$ 為逐通道 scale，$s_V$ 為逐 token scale。

$$
S=(Q\odot s_K)K_c^T/\sqrt d,\qquad
u=\frac{(w\odot s_V)V_c}{\sum_j w_j},\qquad w=\exp(S-\max S).
$$

分母必須使用原本的 $w$。實數運算下可直接移動 scale，但 BF16 捨入位置會改變，INT8 還要額外量化兩個左運算元。[GPU 檢查](execution_check.py)以 PyTorch 對照兩條新路徑，另檢查 896、897、1024 三種預填長度。[編譯紀錄](results/execution/check.txt)確認產生 signed INT8 MMA 指令，未據此推論加速。

## 隔離核心貢獻

RTX 4080 SUPER、Qwen3-0.6B、batch 4，每條 8,064 輸入加 128 輸出。各配置用單獨程序，暖機一次、正式三次取中位數。端到端含排程、prefill、打包、decode 與生成 API 的文字輸出，排除載入、編譯、搜尋和 capture。下表使用同一輪消融，與容量掃描的獨立重跑分列。

| 配置 | 端到端 tok/s | Decode tok/s | 測試 PPL | 平均 KL | 壓力 KL |
|---|---:|---:|---:|---:|---:|
| BF16 Graph | 284.27 | 453.87 | 22.5980 | 0 | 0 |
| QC31 | 347.04 | 640.38 | 22.5759 | .001491 | .002023 |
| QC31 + RoPE 打包 | 340.32 | 617.31 | 22.5759 | .001491 | .002023 |
| QC31 + 移動 scale | 328.44 | 582.30 | 22.6396 | .001614 | .002183 |
| QC31 + INT8 MMA | 348.12 | 645.24 | 22.5718 | .001762 | .002412 |
| QC31 + 移動 scale + RoPE 打包 | 333.02 | 593.89 | 22.6396 | .001614 | .002183 |
| QC31 + INT8 MMA + RoPE 打包 | 334.28 | 597.14 | 22.5718 | .001762 | .002412 |
| QC7 | 333.19 | 596.33 | 22.5506 | .000999 | .001131 |

原版 QC31 平均 KL 過關，但壓力 KL 超過 .002。INT8 相對原版的端到端差距只有 +0.31%，壓力 KL 進一步升高。沒有證據支持預設啟用新核心。QC7 保留更多完整頁，作為同一系列的品質對照。

## 容量與延遲

| B | W | BF16 tok/s | QC31 tok/s | QC7 tok/s |
|---:|---:|---:|---:|---:|
| 4 | 4 | 282.16 | 337.07 | 333.19 |
| 8 | 4 | 322.07 | 396.98 | 392.22 |
| 8 | 2 | 315.59 | 382.00 | — |
| 12 | 2 | 333.68 | 414.03 | — |
| 16 | 2 | 顯存預算不足 | 425.93 | — |
| 20 | 2 | — | 435.24 | — |
| 24 | 2 | — | 441.63 | 431.37 |

BF16 按相同上下文容量配置頁。在 batch 16 需 512 個區塊，引擎預設 90% 顯存預算與預填峰值估算只允許 416 個，故停止 BF16 掃描。24 為掃描上限。空格為未測，無法據此確定硬體絕對上限。相同 batch 8 時，QC31 把 W 從 4 改為 2，PyTorch 峰值保留顯存從 6.16 降至 5.61 GiB，但吞吐降至 382.00 tok/s。

## 依照延遲限制選圖

[選擇器](execution_select.py)針對實測候選以二元變數最大化 $\sum_i x_i\,\mathrm{TPS}_i$，且 $\sum_i x_i=1$。所有限制使用同一候選的成本。MILP 結果以直接列舉核對，保證只適用於已量測的候選集合。未做所有核心與所有 batch 的笛卡兒積。下列目標為研究用的假設，使用者可修改。

- PyTorch 峰值保留顯存不超過 14 GiB。這個計數不含全部 CUDA 驅動與程序開銷。
- P95 token 間隔不超過 25 ms，首 token P95 上限見下表。另提供限制觀測最大間隔的選項。
- 最差批次 PPL 相對 BF16 增幅不超過 0.5%，每批輪流移除一條請求後的最大平均 KL 不超過 .002。

先在 batch 4 校準各運算方式，用驗證資料選擇並寫入 choices.json。再以所選圖形的實際 batch 和 prefill 波次複驗。若驗證或測試超標，[載入器](execution_serve.py)拒絕該配置。這是離線研究流程，沒有以測試結果反覆重選。

| 設定 | 首 token 上限 | 選定 B/W | tok/s | 首 token P95 | P95 間隔 | 最大間隔 | 測試壓力 KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| no_stall | 4.5 s，另限最大間隔 100 ms | QC7 4/4 | 333.19 | 689 ms | 6.90 ms | 7.31 ms | .001131 |
| short | 1.5 s | QC7 8/4 | 392.22 | 1400 ms | 10.23 ms | 728 ms | .001102 |
| balanced | 3 s | QC7 8/4 | 392.22 | 1400 ms | 10.23 ms | 728 ms | .001102 |
| bulk | 4.5 s | QC7 24/2 | 431.37 | 4225 ms | 23.01 ms | 3947 ms | .001141 |

同 batch 8，QC7 相較 BF16 提高 21.78% 端到端吞吐，常駐 KV 由 7168 降至 3769.77 MiB。不同 batch 下，QC7 的 431.37 相對本輪最快 BF16 的 333.68 高 29.28%。這個數字同時包含容量差異。QC31 最高 441.63 tok/s 是速度量測，batch 4 的驗證壓力 KL 已超標，未將高 batch 的 QC31 視為品質合格。

### 數據範圍

時間戳記取自引擎產生 token 的時刻，包含排程與等待後續波次的間隔。公開 generate 在完成後整批返回，這些延遲沒有量測網路、串流傳輸或外部排隊。首 token 樣本按波次統計，每波等大。最大間隔是三次正式量測中所見，未來工作負載不保證相同。

使用 WikiText-2 raw，按 8,193 tokens 切分，validation 區塊 12–19，test 區塊 0–7，每一切分為 8 條文本、1,024 個預測位置。教師由本輪 BF16 重建。大圖形複驗時重複四條序列填滿 slots，檢查所有副本的 logits，一條序列只計一次。這是抽樣語言品質，沒有測檢索、動態到達、混長或跨頁續寫。每配置一個程序，沒有跨機器信賴區間。

## 重現與使用

從本目錄執行。GPU 環境需安裝專案相依套件、SciPy 與 PyArrow。MODEL 指向 Qwen3-0.6B，DATA 指向 WikiText-2 raw 的兩個 Arrow 檔所在目錄。QC 可指向既有含 geometry.pt 和 decision.json 的 QC31 實驗目錄。未設定時腳本重新建立雜湊幾何並使用已發布決策。請使用新 OUT 目錄，腳本會重用已完成的紀錄。

```bash
export OUT=../../artifacts/exec-replay
export PYTHONPATH="$PWD/../..:$PWD:${PYTHONPATH:-}"
export QC="${QC:-$OUT/layout}"
bash execution_all.sh
python execution_select.py
python execution_plot.py
python -m unittest test_execution
```

後三行以已發布資料在 CPU 重算，繪圖需 Matplotlib。實際推論時保留上述 MODEL、OUT、QC 和 PYTHONPATH，若沒有另設 QC 則指定為 $OUT/layout。每個程序載入一台引擎。以下程式接收已編碼的整批輸入。

```python
import os
from pathlib import Path
from execution_serve import Cohort

service = Cohort(Path(os.environ["OUT"]), "short")

def generate_batch(token_lists):
    # Exactly service.batch prompts, each with 8,064 token IDs.
    return service.generate(token_lists)
```
