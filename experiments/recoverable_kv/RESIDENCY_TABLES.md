# Llama 3.2-3B · Decode and memory measurements

[Protocol](RESIDENCY.md) · [CSV](results/residency/summary.csv) · [JSON](results/residency/summary.json) · [End-to-end study](FLAGSHIP.md)

Decode is the median rate over five 64-step windows. The repeat uses independent runs with allocation probes enabled. A smaller active count identifies a final wave. Memory columns show the highest reading across the five instrumented runs in MiB.

## Batch 1

| Engine | Active | Full decode tok/s | Final wave tok/s | Range | Repeat tok/s |
|---|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_1.json) | 1 | 80.79 | — | 80.01–81.97 | 84.29 |
| [K8/V8 Offline](results/flagship/k_off_1.json) | 1 | 84.06 | — | 82.12–85.19 | 85.78 |
| [QC7 Offline](results/flagship/q_off_1.json) | 1 | 85.39 | — | 83.33–86.70 | 86.62 |
| [K8/V8 Interactive](results/flagship/exit_1.json) | 1 | 82.28 | — | 80.97–84.29 | 86.29 |
| [QC7 Interactive](results/flagship/qc7_1.json) | 1 | 83.50 | — | 78.49–84.77 | 85.96 |
| [vLLM BF16](results/flagship/vllm_1.json) | 1 | 83.50 | — | 83.40–83.54 | 85.87 |
| [vLLM FP8 KV](results/flagship/fp8_1.json) | 1 | 85.84 | — | 84.48–86.71 | 88.50 |
| [TensorRT-LLM](results/flagship/trt_1.json) | 1 | 83.44 | — | 83.35–83.48 | 86.78 |
| [SGLang](results/flagship/sglang_1.json) | 1 | 85.59 | — | 85.45–85.62 | 87.77 |

| Engine | Device peak | Torch allocated | Torch reserved | KV pool | Peak assigned KV | Poll mean ms | Max interval ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/residency/dense_1.json) | 8624.3 | 7722.0 | 7972.0 | 896.00 | 896.00 | 1.19 | 2.27 |
| [K8/V8 Offline](results/residency/k_off_1.json) | 8366.3 | 7323.1 | 7714.0 | 485.93 | 485.93 | 1.18 | 1.68 |
| [QC7 Offline](results/residency/q_off_1.json) | 8284.3 | 7290.4 | 7630.0 | 452.16 | 452.16 | 1.18 | 1.98 |
| [K8/V8 Interactive](results/residency/exit_1.json) | 8854.3 | 7911.4 | 8202.0 | 485.93 | 485.93 | 1.19 | 2.28 |
| [QC7 Interactive](results/residency/qc7_1.json) | 8754.3 | 7878.7 | 8100.0 | 452.16 | 452.16 | 1.20 | 1.90 |
| [vLLM BF16](results/residency/vllm_1.json) | 15226.3 | 14350.5 | 14574.0 | 7623.00 | 896.00 | 1.18 | 1.82 |
| [vLLM FP8 KV](results/residency/fp8_1.json) | 15622.3 | 14761.5 | 14968.0 | 7623.88 | 448.00 | 1.19 | 1.74 |
| [TensorRT-LLM](results/residency/trt_1.json) | 8859.6 | 6882.9 | 6994.0 | 942.00 | 896.00 | 1.18 | 636.67 |
| [SGLang](results/residency/sglang_1.json) | 14600.3 | 13759.4 | 13942.0 | 6966.64 | 895.89 | 1.20 | 13.83 |

## Batch 4

| Engine | Active | Full decode tok/s | Final wave tok/s | Range | Repeat tok/s |
|---|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_4.json) | 4 | 240.08 | — | 236.89–243.15 | 248.20 |
| [K8/V8 Offline](results/flagship/k_off_4.json) | 4 | 280.17 | — | 271.96–281.98 | 286.27 |
| [QC7 Offline](results/flagship/q_off_4.json) | 4 | 281.46 | — | 276.66–285.98 | 288.53 |
| [K8/V8 Interactive](results/flagship/exit_4.json) | 4 | 276.56 | — | 273.96–279.24 | 291.14 |
| [QC7 Interactive](results/flagship/qc7_4.json) | 4 | 284.11 | — | 282.60–285.78 | 288.08 |
| [vLLM BF16](results/flagship/vllm_4.json) | 4 | 244.63 | — | 244.46–244.92 | 250.88 |
| [vLLM FP8 KV](results/flagship/fp8_4.json) | 4 | 284.59 | — | 279.79–288.82 | 295.31 |
| [TensorRT-LLM](results/flagship/trt_4.json) | 4 | 241.70 | — | 241.08–241.86 | 246.97 |
| [SGLang](results/flagship/sglang_4.json) | 4 | 249.20 | — | 248.97–249.49 | 255.59 |

| Engine | Device peak | Torch allocated | Torch reserved | KV pool | Peak assigned KV | Poll mean ms | Max interval ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/residency/dense_4.json) | 11320.3 | 10410.0 | 10660.0 | 3584.00 | 3584.00 | 1.19 | 2.21 |
| [K8/V8 Offline](results/residency/k_off_4.json) | 9730.3 | 8827.7 | 9078.0 | 1943.70 | 1943.70 | 1.19 | 564.00 |
| [QC7 Offline](results/residency/q_off_4.json) | 9592.3 | 8687.4 | 8938.0 | 1808.63 | 1808.63 | 1.19 | 2.67 |
| [K8/V8 Interactive](results/residency/exit_4.json) | 10200.3 | 9416.1 | 9548.0 | 1943.70 | 1943.70 | 1.20 | 662.84 |
| [QC7 Interactive](results/residency/qc7_4.json) | 10082.3 | 9275.7 | 9428.0 | 1808.63 | 1808.63 | 1.20 | 713.79 |
| [vLLM BF16](results/residency/vllm_4.json) | 15262.3 | 14358.1 | 14600.0 | 7623.00 | 3584.00 | 1.18 | 2.29 |
| [vLLM FP8 KV](results/residency/fp8_4.json) | 15926.3 | 14793.1 | 15264.0 | 7623.88 | 1792.00 | 1.19 | 1.62 |
| [TensorRT-LLM](results/residency/trt_4.json) | 11701.6 | 6885.0 | 6996.0 | 3776.00 | 3584.00 | 1.20 | 1.84 |
| [SGLang](results/residency/sglang_4.json) | 14866.3 | 13768.1 | 14200.0 | 6966.64 | 3583.56 | 1.20 | 2.94 |

## Batch 8

| Engine | Active | Full decode tok/s | Final wave tok/s | Range | Repeat tok/s |
|---|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_8.json) | 8 | 354.44 | — | 350.22–359.52 | 367.83 |
| [K8/V8 Offline](results/flagship/k_off_8.json) | 8 | 451.79 | — | 438.93–466.54 | 472.92 |
| [QC7 Offline](results/flagship/q_off_8.json) | 8 | 469.65 | — | 461.20–473.29 | 480.83 |
| [K8/V8 Interactive](results/flagship/exit_8.json) | 8 | 456.30 | — | 447.88–464.28 | 468.07 |
| [QC7 Interactive](results/flagship/qc7_8.json) | 8 | 470.89 | — | 448.66–472.41 | 473.40 |
| [vLLM BF16](results/flagship/vllm_8.json) | 8 | 362.75 | — | 362.08–363.41 | 371.75 |
| [vLLM FP8 KV](results/flagship/fp8_8.json) | 8 | 475.91 | — | 472.14–476.35 | 487.92 |
| [TensorRT-LLM](results/flagship/trt_8.json) | 8 | 360.39 | — | 360.21–360.53 | 369.36 |
| [SGLang](results/flagship/sglang_8.json) | 1 | — | 85.51 | 85.48–85.61 | 87.77 |

| Engine | Device peak | Torch allocated | Torch reserved | KV pool | Peak assigned KV | Poll mean ms | Max interval ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/residency/dense_8.json) | 14908.3 | 13994.0 | 14244.0 | 7168.00 | 7168.00 | 1.19 | 634.88 |
| [K8/V8 Offline](results/residency/k_off_8.json) | 11722.3 | 10823.7 | 11070.0 | 3887.41 | 3887.41 | 1.19 | 2.11 |
| [QC7 Offline](results/residency/q_off_8.json) | 11478.3 | 10548.0 | 10824.0 | 3617.27 | 3617.27 | 1.19 | 673.85 |
| [K8/V8 Interactive](results/residency/exit_8.json) | 12212.3 | 11412.0 | 11560.0 | 3887.41 | 3887.41 | 1.19 | 665.69 |
| [QC7 Interactive](results/residency/qc7_8.json) | 11948.3 | 11136.4 | 11294.0 | 3617.27 | 3617.27 | 1.19 | 682.12 |
| [vLLM BF16](results/residency/vllm_8.json) | 15494.3 | 14364.4 | 14828.0 | 7623.00 | 7168.00 | 1.18 | 2.01 |
| [vLLM FP8 KV](results/residency/fp8_8.json) | 15948.3 | 14807.4 | 15282.0 | 7623.88 | 3584.00 | 1.19 | 5.48 |
| [TensorRT-LLM](results/residency/trt_8.json) | 15285.6 | 6887.1 | 7124.0 | 7224.00 | 7168.00 | 1.20 | 619.32 |
| [SGLang](results/residency/sglang_8.json) | 14888.3 | 13770.8 | 14222.0 | 6966.64 | 6271.23 | 1.19 | 678.82 |

## Batch 12

| Engine | Active | Full decode tok/s | Final wave tok/s | Range | Repeat tok/s |
|---|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_12.json) | OOM | — | — | — | — |
| [K8/V8 Offline](results/flagship/k_off_12.json) | 12 | 570.48 | — | 552.48–587.22 | 587.59 |
| [QC7 Offline](results/flagship/q_off_12.json) | 12 | 585.11 | — | 576.06–596.32 | 603.17 |
| [K8/V8 Interactive](results/flagship/exit_12.json) | 12 | 569.59 | — | 563.95–570.95 | 582.21 |
| [QC7 Interactive](results/flagship/qc7_12.json) | 12 | 592.52 | — | 585.23–595.06 | 607.14 |
| [vLLM BF16](results/flagship/vllm_12.json) | 4 | — | 244.35 | 243.69–244.39 | 250.46 |
| [vLLM FP8 KV](results/flagship/fp8_12.json) | 12 | 608.61 | — | 605.79–609.43 | 620.90 |
| [TensorRT-LLM](results/flagship/trt_12.json) | 4 | — | 241.80 | 241.59–241.86 | 247.15 |
| [SGLang](results/flagship/sglang_12.json) | 5 | — | 285.29 | 283.62–286.63 | 292.73 |

| Engine | Device peak | Torch allocated | Torch reserved | KV pool | Peak assigned KV | Poll mean ms | Max interval ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 CUDA Graph | OOM | — | — | — | — | — | — |
| [K8/V8 Offline](results/residency/k_off_12.json) | 13716.3 | 12801.4 | 13064.0 | 5831.11 | 5831.11 | 1.20 | 714.18 |
| [QC7 Offline](results/residency/q_off_12.json) | 13316.3 | 12389.5 | 12662.0 | 5425.90 | 5425.90 | 1.19 | 2.14 |
| [K8/V8 Interactive](results/residency/exit_12.json) | 14186.3 | 13389.8 | 13534.0 | 5831.11 | 5831.11 | 1.19 | 691.29 |
| [QC7 Interactive](results/residency/qc7_12.json) | 13806.3 | 12977.8 | 13152.0 | 5425.90 | 5425.90 | 1.19 | 669.89 |
| [vLLM BF16](results/residency/vllm_12.json) | 15518.3 | 14370.3 | 14848.0 | 7623.00 | 7168.00 | 1.18 | 2.24 |
| [vLLM FP8 KV](results/residency/fp8_12.json) | 15718.3 | 14821.4 | 15052.0 | 7623.88 | 5376.00 | 1.18 | 1.88 |
| [TensorRT-LLM](results/residency/trt_12.json) | 15285.6 | 6887.1 | 7124.0 | 7216.00 | 7168.00 | 1.19 | 2.58 |
| [SGLang](results/residency/sglang_12.json) | 14892.3 | 13773.6 | 14222.0 | 6966.64 | 6271.23 | 1.20 | 639.85 |
