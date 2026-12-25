# URTC Phase 2 · 在品質限制下，壓縮何時能省下時間？

[第一階段](../results/unified/)的 Batch 8 測試中，QC7 加 MLP INT8 讓穩態 Decode 從 485.79 升至 592.61 tok/s，端到端吞吐卻從 146.67 降至 124.30。這一輪研究在已知請求輸出預算時，能否用少量短測推估值得使用的精度配置，同時避免長輸出的平均值掩蓋前段失真。

## 一鍵執行

在已配置的本機環境執行。正式資料獨立於 Phase 1。

```bash
cd ~/projects/recoverable-kv-graph && conda activate nanovllm && bash phase2.sh
```

重跑同一行會沿用完成的工作。開啟 `artifacts/phase2-full/review/index.html`。每次完成一批與各官方框架後會更新。執行途中可讀取已寫入的報告，停止後可以用 `bash phase2.sh --report-only` 重新整理。所有明細和 CSV 存在同一個 review 目錄。工作記錄在 jobs。缺測與 OOM 在報告頂端列出，不使用歷史數據補值。正式測量可能需要過夜。請保留足夠磁碟空間，光是六份教師分布就約 9 GiB。

預設使用本機 Llama 3.2-3B、WikiText-2、PyTorch 2.8.0+cu128 和 SM89。路徑由 [run.sh](../run.sh) 與 [phase2.sh](../../../phase2.sh) 設定。其他機器需先備妥相容的獨立環境，用 PY、VL、SG、TRT 指定 Python。此機官方環境為 vLLM 0.26.0、SGLang 1.0.0 和 TensorRT-LLM 1.3.0，搭配 CUDA 13、Open MPI 4.1.8 及 Nsight Systems 2025.6.3。權重、快取、工具與虛擬環境不進版控。變更模型、程式或研究設定後使用新的 PHASE2_RUN 絕對路徑。

## 研究假說與推導

固定批次、相同輸入長度、所有請求同步到達，輸出固定為 $L$ 個 token。令 $P_c$ 為配置 $c$ 在全部請求中最晚出現首 token 的時間。令 $D_c$ 為隨後每個生成步驟的平均整批時間。用 128 步短測估計

$$
D_c=(T_c(128)-P_c)/127,\qquad \widehat T_c(L)=P_c+(L-1)D_c.
$$

$P_c$ 包含排程與打包，$D_c$ 包含取樣與交付。這是離線同批次的一階模型。若 $D_b<D_a$，則 $b$ 的預測時間不高於 $a$ 的最短整數長度為

$$
L^*=1+\max\left(0,\left\lceil\frac{P_b-P_a}{D_a-D_b}\right\rceil\right).
$$

[第一階段原始時間線](../results/unified/)的 QC7 與 QC7 + MLP8 給出約 76、235、554 的估計值。這些是以 8,064 輸入、128 輸出擬合的參考值。在 8K 容量下，後兩者超過可用輸出預算。因此這輪改用固定 7,168 輸入重新擬合。不同輸入長度不共用門檻。

### 將時間波動、前綴失真與部署數量放入同一決策

每個配置使用三次 validation 短測。對每次測量的成對 $(P,D)$ 計算長度 $L$ 的預測，取最小與最大值 $[l_{cL},u_{cL}]$。配置 $b$ 的持續領先起點，是最後一次 $u_{bL}>l_{aL}$ 之後的第一個長度，若 1,024 時仍未領先則留空。這只是觀察區間，沒有統計覆蓋率保證。

令 $C$ 為 validation 已通過整體安全裕度的配置。給定所有時間都落在上述區間，對配置 $c$ 的最壞相對時間損失是

$$
R_{cL}=\max\left(0,\frac{u_{cL}}{\min_{j\in C,\ j\ne c}l_{jL}}-1\right).
$$

證明很直接。令自身耗時達上界，其他候選耗時達下界，即可在區間笛卡兒積中達到最差值。若自身仍最快，或池中只有一組，損失為零。比較對象包含所有通過整體裕度的方案，故額外的前綴保護可能增加時間代價。

把續文檢查點設為 $H=\{32,128,256,512,1024\}$。令 $A_{cL}=1$ 表示通過整體限制，且所有 $h\in H, h\le L$ 的累計前綴 KL 和相對 PPL 增幅都在 validation 裕度內。若前 128 個 token 出現過大失真，後面 token 即使容易預測，也不能使這個配置重新合格。這只保護量過的檢查點。

對任意容許的最壞時間損失 $r$，可用以下集合覆蓋 MILP 判定可行性。

$$
\sum_c z_c\le K,\qquad
\sum_{c:A_{cL}=1,\ R_{cL}\le r}z_c\ge1\quad(\forall L\in H),\qquad z_c\in\{0,1\}.
$$

由小到大檢查各個有限的 $R_{cL}$。若一組路由符合限制，它使用的配置一定覆蓋所有長度。反之，任何可行覆蓋都可逐長度挑選已覆蓋的候選。因此第一個可行值就是該離散候選池與模型的精確最小最壞損失。這不保證真實 GPU 速度，也不保證找出未量測配置中的最佳者。測試會記錄超出預測區間與反轉的案例。

這裡的 $K$ 限制需維護的離線配置數，預設為 2。每次載入一種配置，不假定兩份模型同時駐留，也不計入跨配置重新載入成本。每個分階段方案內的兩份投影權重都會駐留，計入峰值。推論階段以 CUDA Graph 捕捉 Decode 分支，Prefill 走另一分支。這份實作適合固定輸出長度的離線工作，尚未驗證未知 EOS 或跨配置線上切換。

## 測量與消融

- 先在 train 取 28 層 MLP 的輸入輸出，計算量化後局部相對平方誤差，對兩種階段取較差值。safe7、safe14 使用較低誤差層，first7 為固定位置對照。局部誤差只用來產生候選。
- 保留 BF16、QC7、KV192 K8/V8、KV224 K8/V4、INT8 共享詞表。ai、mi 是 Attention、MLP 的 INT8 權重和 BF16 啟用值。af、mf 是 E4M3 W8A8。split 是 MLP 的 FP8 Prefill 和 INT8 Decode，asplit 對應 Attention，dual 保留 BF16 Prefill。原生 FP8 使用 Triton 動態逐張量縮放和 torch._scaled_mm。af__mf 只量化區塊內線性層。完整清單見 [policies.py](policies.py)。
- 不繼續搜尋 INT4 權重、神經元剪枝與聚合、低秩補償或 Metric Head。KV 的 V4 是既有對照。先測單項及固定配對，三輪 MILP 使用加法與帶實測交互修正的兩種提案。兩者共用測量池，無法視為兩次獨立搜尋。
- 主實驗 Batch 1、4、8，各 8,064 + 128，暖機 2 次，正式 5 次取中位數。先記錄 fixed、plain、winner，分別代表固定候選、全部候選、全部候選加安全裕度。每個 batch 鎖定後才執行 test。Batch 12、16 是額外容量壓力測試，沿用 Batch 8 策略，只量效能。
- 主品質探針含八段各 128 個續文位置。第二組使用同一 split 第 65,536 個 token 之後的兩段 7,168 + 1,024，保留前綴分數。使用各組整體與留一法最差值。ΔPPL ≤ 0.5%、KL ≤ 0.002、BF16 命中遺失 ≤ 5%、PyTorch allocated ≤ 16,000 MiB、最慢首 token 的中位數 ≤ 10 秒。validation 額外留 10% 裕度，即 0.45% 和 0.0018。小樣本不支持對母體風險的保證。標準 test 視窗與 Phase 1 重疊。額外視窗只用於本輪品質評估。品質採單請求 teacher forcing，未測所有併發下的輸出失真。
- 於 test 對 validation 通過裕度的每個方案獨立重播每種輸出長度。另從最長重播取得每個 token 的整批完成曲線，對照預測的持續領先起點。曲線和固定長度重播各自報告。
- 官方同場比較含 vLLM BF16、FP8 KV、FP8 權重、FP8 權重加 FP8 KV，SGLang BF16、FP8 權重，以及 TensorRT-LLM BF16。使用相同模型、輸入 token、greedy、無前綴快取。外部品質另用 Batch 1 的 logits processor 對齊續文，無外部檢索風險排名。不同框架可能切換執行後端。NVML 間隔 20 ms。原生 KV 顯存按實際配置計算，不混入外部池估算。Nsight 獨立採樣並核對輸出雜湊。
- Azure 的 16 筆到達時間和輸入輸出長度以本機語料重播，原速與四倍到達率各三次。對照 QC7 和驗證選型的離線及互動排程（後者需使用 KV 壓縮），外部引擎使用各自排程。該測量獨立於固定長度策略。

## 如何判定假說失敗

先看 strategy.csv。short、decode、winner 分別固定使用短輸出、最快邊際 Decode、主實驗 E2E 選型。one、nominal、two 分別限制一種配置、忽略時間波動、保留波動但不檢查前綴。prefix 再加入累計前綴限制。檢查 complete、audited、prefix_failures 和 measured_worst_pct。若 two 沒有降低 one 的最壞損失，就沒有證據支持維護第二套配置。若 prefix 的品質失敗次數沒有減少，卻犧牲速度，應優先保留簡化方案。若 crossings.csv 的 stable_violation 反覆出現，應拒絕線性時間估計。任何測試資料的事後最佳值僅作比較分母，不會回填到選型。
