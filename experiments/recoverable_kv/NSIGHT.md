# QC7 GPU 時間分析

[逐 kernel 統計](results/unified_execution/nsight.json) · [執行腳本](unified_profile.sh) · [時間戳與品質](UNIFIED.md)

**優先驗證 decode 空槽能否跳過計算。** 兩種排程中，25 層 K8/V8 的壓縮 KV 讀取與 attention 核心 `_mma_base` 都占約 40% 的 kernel 總時間。相較之下，prefill 封存 KV 頁面的 kernel 不到 1%。此數字不含前綴暫存拷貝。

![GPU 時間與活躍請求數](../../assets/research/nsight.svg)

| GPU kernel 耗時 | 4,032 × 14 | 2,016 × 28 |
|---|---:|---:|
| 全部 kernel 加總 | 8,647.99 ms | 8,759.57 ms |
| Decode graph 合計 | 4,226.44 ms | 4,234.75 ms |
| ↳ 其中 _mma_base | 3,437.61 ms | 3,444.45 ms |
| Prefill 不含打包與輸出 | 4,207.65 ms | 4,305.54 ms |
| ↳ 其中 FlashAttention | 1,953.83 ms | 2,091.31 ms |
| Prefill 打包 | 65.43 ms | 70.46 ms |
| 輸出及狀態更新 | 147.36 ms | 147.70 ms |

兩輪各有 219 次 graph replay、5,475 次 `_mma_base` 與 672 次 prefill 封存。4,032 × 14 的 FlashAttention 呼叫從 2,688 減到 1,344 次，累計時間下降 137.48 ms。其他 kernel 的成本抵銷部分收益。兩輪 graph 耗時只差約 8 ms。

**為什麼值得看空槽？** 4,032 × 14 只有一條請求在 decode 時，每次 replay 的 25 個 `_mma_base` 平均合計 13.34 ms，滿載時為 17.60 ms。固定 24 槽的[現有核心](../../nanovllm/recoverable/kernels.py)以長度遮罩無效位置，仍啟動整個 grid。這個現象支持測試空槽提前退出或依活躍數選 graph，尚不能把時間差直接換算成可回收的吞吐。

活躍數由固定排程推算。從 0 編號的第 i 條請求在第 4i+1 至 4i+127 次 replay 中參與 decode。1 至 23 條各有 8 個樣本，滿載有 35 個。活躍數也與上下文長度及執行順序相關。

## 如何讀這份資料

RTX 4080 SUPER，WSL2，PyTorch 2.8.0+cu128，Nsight Systems 2025.6.3。兩種排程各自啟動一個程序，使用 Qwen3-0.6B、QC7 和相同的 24 條 WikiText-2 輸入，每條 8,064 個輸入 token 與 128 個輸出 token。先完成一次整批暖機，再用 CUDA Profiler API 擷取一輪。每次擷取都包含全部 3,072 個輸出位置。

[標記程式](unified_profile.py)只在 profiling 程序內加入 NVTX。[分析程式](unified_trace.py)依 CUDA correlation ID，將非 graph kernel 對應到 CPU 提交時所在執行緒的最內層 NVTX 區間。每個 kernel 只計一次。Graph 節點獨立歸類。打包涵蓋 prompt 完成時的 seal，decode 期間的 KV 更新則包含在 graph。輸出包括 logits、採樣與狀態更新。

表內為 GPU kernel 耗時加總，排除獨立 memcpy、memset、CPU 等待與 kernel 間空檔。可能重疊的 kernel 各自計時。Profiler 的節點追蹤也會帶來額外負擔，請使用[未掛 profiler 的三輪結果](UNIFIED.md)比較吞吐與延遲。單次 trace 只能定位成本，無法證明兩種排程的微小差異能穩定重現。

## 本機重現

在本目錄設定 MODEL、DATA、GPU，並讓 QC 指向含 geometry.pt 和 QC31 decision.json 的目錄。使用新的 OUT 目錄，以免覆寫報告。將適用的 nsys 與 ncu 放入 PATH。

```bash
export OUT=../../artifacts/nsight-run
bash unified_profile.sh
python unified_trace.py "$OUT"
python -m unittest test_unified_trace
```

每種排程會產生 .nsys-rep 與 SQLite。可用 Nsight Systems GUI 開啟 .nsys-rep，查看 NVTX、CUDA API 與 GPU 時間軸。倉庫只保存彙總 JSON。

Nsight Compute 2025.4.1 的硬體計數器權限測試回報 `ERR_NVGPUCTRPERM`，本次沒有 SM 或 DRAM 利用率數據。若主機允許計數器存取，可用下列指令單獨抽查一個符合名稱的 kernel。

```bash
FILTER=flash_fwd bash unified_profile.sh compute
```
