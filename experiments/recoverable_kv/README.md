# Recoverable KV Graph：可恢復性與固定執行圖的共同設計

[K/V 混合精度與六項評測](MIXED.md) 包含自動配置、完整 WikiText-2 test PPL、長文本與原生 API 測量。

[串流與量化測試](QUANT.md) 已支援原生 API 的跨頁封存、混合長度與請求進出。

[多請求與 16K 解碼實驗](SCALE.md) 包含融合修正的對照測試。

[全 28 層解碼實驗與重現方式](DEPTH.md) 已加入固定視窗的增量寫入和完整模型測試。以下早期單層結果適用於快照 reader。

[Metric Head 訓練、GPU 選頁與實測數據](ROUTING.md)

這是可執行的研究原型：真實 Qwen3 Q/K/V、實際 packed cache、Triton kernels、CUDA Graph replay、
FlashAttention 對照與預算選擇器。模型權重保持凍結。[原生 serving 與 KL 實驗](KL_SERVING.md) 已支援固定批次的 LLM.generate。

**目前結論：表示與圖執行機制可運作，但已測的兩個真實 layer snapshots 尚無設定同時通過預設的容量、品質、速度門檻。**
不能宣稱已完成超越 CUDA Graph / FlashAttention 的推論引擎。

## 三個概念如何落地

| reference 概念 | 實作 | 能檢驗的問題 |
|---|---|---|
| 對齊 residual update | 使用 teacher attention 的讀取權重、output projection 與 frozen residual variance，建立 V 的幾何度量；另有普通 PCA 對照 | 相比單純 V 方差，是否更能保住 block attention-residual 輸出？ |
| 有限 rank 可恢復性 | 每頁選 16 / 32 / 64 維係數或完整 BF16 V；每頁保留 mean anchor；真正變長打包 | 無法以有限 rank 恢復的頁，是否應保留原值，而非一律壓縮？ |
| 固定預算配置 | rank 配置、每 query-head 的 correction page 上限、GPU 工作量 proxy、實測延遲共同決定候選；`plan.py` 篩選 | 壓縮、誤差與時間是否存在共同可接受的點？ |

這是 FAD-inspired 系統設計，不是論文中 FFN shared-bank 蒸餾的重現。
`reference/ICML2027投稿/ICML2027_FAD_sources.zip` 的 `sections/method.tex`、`sections/theory.tex`、
`appendix/e_scope.tex` 分別提供局部 residual、可恢復性與全序列品質界線的出發點。

## 表示與執行

保持完整、post-RoPE 的 K，因此本次近似不改變既定 Q/K 的 softmax 權重。
對第 j 頁 V：

```text
V_j ≈ mean_j + Z_j[:, :rank_j] @ decoder[:rank_j]
rank_j ∈ {16, 32, 64}; 0 代表直接儲存原始 BF16 V
```

K 使用 paged layout。V 使用一個連續 arena，頁面以 offsets / ranks 索引；
16 維頁真的只佔 16 維 payload，不以 64 或 128 維 padding 假裝壓縮。
memory report 包含 K、V payload、decoder、page anchors、offsets、ranks、誤差 metadata。
encoder 與 metric 僅供 snapshot 建立使用；若日後放進 serving writer，其常駐成本須另外計入。

執行圖包含四個階段（budget=0 時省略 correction kernel）：

```text
base：各頁讀 K + 最初 16 維係數，或完整頁的 V
  ↓
select：GPU 算 page attention mass、局部誤差界、gain / work proxy
  ↓
correct：GPU queue 指定的頁才重讀 K 與剩餘係數
  ↓
merge：合併頁面輸出與修正
```

各階段 buffer 位址與 graph topology 固定。query、context length、tolerance、頁面 rank / offset 是 device 資料。
`Reader.run()` 沒有 `.item()`、`.tolist()`、CPU routing 或 tensor allocation。
correction kernel 啟動固定上限的工作槽，未使用槽會 early-return；這些空槽仍有 launch/scheduling 成本，並非完全免費。
同一 graph 可在 replay 時改變修正頁與工作量；沒有使用或宣稱發明 CUDA conditional nodes。

對每個 query-head，若 page mass 為 m_j，儲存的 residual norm 上界為 ρ_j：

```text
attention output L2 error ≤ Σ_j m_j ρ_j
```

這個分解在固定 Q/K 下成立。metadata 使用實際 BF16 codes 和 FP32 decoder 計算，GPU 測試另外留 floating-point slack。
它是局部的數學界限加數值檢查，不是經 interval arithmetic 證明的 machine-level certificate，更不是生成品質保證。
每頁還有讀完完整 retained rank 後的 fine bound；因為沒有保留被丟棄的 V residual，即使補讀所有係數也未必滿足 tolerance。
此時 `reader.bounds > reader.tolerance` 明確表示未滿足要求。不得把輸出當成已通過驗證；本原型不自動提供不存在的原值 fallback。
rank=0 的頁則一直保留原值。

## 重現

沿用專案 CUDA / torch / Triton / flash-attn 環境。讀本地 Arrow 資料另需 `pyarrow`；文字檔亦可。
以下命令在 repository root 執行：

```bash
python experiments/recoverable_kv/test_reader.py

python experiments/recoverable_kv/snapshot.py \
  --model /path/to/Qwen3-0.6B \
  --calibration-text /path/to/wikitext-train.arrow \
  --test-text /path/to/wikitext-test.arrow \
  --layer 14 --context 8192 \
  --output artifacts/recoverable-kv/layer14-8192.pt

python experiments/recoverable_kv/benchmark.py \
  --snapshot artifacts/recoverable-kv/layer14-8192.pt \
  --output experiments/recoverable_kv/results/my-run.json

python experiments/recoverable_kv/plan.py \
  --reports experiments/recoverable_kv/results/my-run.json \
  --max-cache-ratio 0.95 --max-relative-error 0.05 --min-speedup 1.05 \
  --output experiments/recoverable_kv/results/my-plan.json
```

`snapshot.py` 不覆寫既有輸出。`plan.py` 預設要求 runtime cache 至少省 5%、
測得的 attention block residual 相對 RMS 誤差不超過 5%、flushed graph latency 至少快 5%。
這些是可修改的實驗篩選門檻，不是使用者已接受的品質標準。
它只選擇已有測量的配置，不預測未測 GPU latency，也不構成對 unseen queries 的認證。

## 正確性與測量範圍

- GPU tests：混合 full / rank16 / rank32 / rank64 pages、GQA、partial pages、context masking、不同修正預算、
  PyTorch codec oracle、dense fallback、局部誤差界與 queue 無重複。
- capture 後改 query / context length / tolerance，修正工作跟著改變；另測位址不變下將一頁從 full 改成 rank16。
- 真實資料：Qwen3-0.6B，zero-based layers 14、27，WikiText train 2048-token calibration context，
  WikiText test 8192-token cache，各取最後 32 個 causal queries 評估。
- 性能：單層、單個 decode query，RTX 4080 SUPER 16 GB、PyTorch 2.8.0+cu128。
  與同樣 graph capture 的 `flash_attn_with_kvcache` 比較。GQA、K/V、context length 相同。
- `graph_hot` 是重複讀同一 snapshot，可能受 L2 命中幫助。
  `graph_flushed` 在每次之前寫入 128 MiB buffer；GPU event 排除 scrub 時間，wall time 包含 scrub。
  flushed 模式只是對 cache locality 的敏感度測試，不代表完整模型的真實記憶體流量。
- 計入 base、GPU selection、重讀 K、correction、merge 的全部 reader kernel 時間。
  snapshot fitting/sealing 與 graph capture 不計入 steady-state latency；sealing 毫秒數另外列出。
- cache 容量按實際 tensor bytes 計算，workspace 另列。benchmark 保留的原始 V / oracle 不屬於部署表示，未計入 runtime cache。
- logical payload bytes 是公式計數，排除 basis / metadata / intermediate traffic，也未模擬 FlashAttention 的 GQA reuse；
  **不是 Nsight DRAM counter，不能直接當作硬體頻寬節省。**
- 未實作增量 KV append、arena 回收、CPU offload、long-running serving scheduler、多 GPU 或全模型生成。
  因此沒有 end-to-end tokens/s、TTFT、PPL / 任務品質的改善結論。
- `block_residual_relative_rms_error` 量測的是 attention 經 W_o 投影的 residual increment，
  不含 residual stream 本身，也不含後續 FFN；不能將它解讀為任務準確率損失。

## 結果與後續方向

正式比較見 `results/*anchors-v2.json`。`results/layer14-8192.json` 是早期 shared-mean / 較弱暖機的探索結果，
其 FlashAttention 前後計時漂移明顯，不應引用其中 speedup 宣稱勝出。

layer 14、8192-token cache 的部分結果（同樣啟用 CUDA Graph；速度使用 flushed 模式）：

| 表示 / 修正頁上限 | KV 容量減少 | 相對 FlashAttention 速度 | attention residual 相對 RMS 誤差 |
|---|---:|---:|---:|
| PCA、distortion 0.2、0 頁 | 20.2% | 1.23× | 77.5% |
| residual-sensitive、distortion 0.2、0 頁 | 12.7% | 1.05× | 47.1% |
| residual-sensitive、distortion 0.2、4 頁 | 12.7% | 0.94× | 38.3% |

這些列展示取捨，不是推薦配置。兩種 geometry 選出的容量不同，這張表也不能當作 matched-memory 的幾何優勢證明。
layer 27 在相同掃描中幾乎全部保留 full pages，metadata 開銷使總容量略增。
`results/plan.json` 對兩個 snapshots 都回報 `accepted: false`。

可恢復性檢查確實會把大量難以低秩表示的頁留成 full，尤其 layer 27；
這驗證了「不能假設所有層都可壓縮」，同時暴露實際容量收益不足。
放寬 distortion 可減少 cache，但某些設定的 block residual 誤差很大。
修正 queue 能降低部分誤差，但重讀 K 和增加 kernel 會抵銷速度收益。

下一步應優先解決這兩個已量到的瓶頸，而非直接接進正式 engine：

1. **恢復能力：**對無法低 rank 表示的頁，研究 full-rank 低精度表示或獨立 correction tier；
   與 uniform quantized KV 做同品質對照，不能將一般量化的收益算成幾何方法的新貢獻。
2. **修正成本：**把可預測的修正提前融合到讀取 kernel，或保存可重用的 score 工作資料；
   後者增加 workspace 與寫流量，必須計入完整成本。
3. **配置泛化：**在獨立 validation traces 選 rank / correction / latency 配置，再以未參與選擇的 context 驗證。
   現有 `plan.py` 是已測 snapshots 的 feasibility screen，尚未完成這項泛化實驗。

這些元件本身已有相關先例：
[DepthWeave-KV](https://arxiv.org/abs/2607.06523)、
[ReadKV](https://arxiv.org/abs/2610.11245)、
[Runtime-Certified Quantized Attention](https://arxiv.org/abs/2605.20868)、
[CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)。
本研究假說的差異在於 residual-sensitive 表示、可恢復性判斷和 graph 執行成本的共同配置；
目前尚未證明相對這些工作的研究新穎性或性能優勢。
