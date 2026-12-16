# Llama 3.2-3B · All fixed-batch measurements

[Method](FLAGSHIP.md) · [JSON summary](results/flagship/summary.json) · [CSV](results/flagship/summary.csv) · [All trial records](results/flagship) · [Separate Azure study](SCALE.md)

Each cell uses the median of five trial statistics after two warmups unless marked otherwise. Rates count output tokens only. TTFT and TPOT are request means within a run. Completion P95 and TTFT P95 use linear interpolation within each run. The worst gap and memory peak are maxima across the five trials. Small batches give unstable tail estimates.

Streaming includes competing prefill and waits. For decode without prefill, GPU worker peaks and direct KV pool measurements, see the [separate measurements](RESIDENCY_TABLES.md). The original device readings below use 20 ms polling and some KV figures use estimates.

## Teacher-forced quality

Each engine uses the same 512 positions in a separate batch-one pass. KL is in nats. Top-1 is agreement with the original BF16 CUDA Graph.

| Engine | PPL | KL | Top-1 |
|---|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/quality_dense.json) | 5.95281 | 0.000000 | 100.00% |
| [K8/V8 Offline](results/flagship/quality_k_off.json) | 5.95294 | 0.000576 | 98.63% |
| [QC7 Offline](results/flagship/quality_q_off.json) | 5.98185 | 0.001512 | 97.07% |
| [K8/V8 Interactive](results/flagship/quality_exit.json) | 5.95294 | 0.000576 | 98.63% |
| [QC7 Interactive](results/flagship/quality_qc7.json) | 5.98185 | 0.001512 | 97.07% |
| [vLLM BF16](results/flagship/quality_vllm.json) | 5.97774 | 0.000634 | 98.63% |
| [vLLM FP8 KV](results/flagship/quality_fp8.json) | 5.98702 | 0.004751 | 95.70% |
| [TensorRT-LLM](results/flagship/quality_trt.json) | 5.95899 | 0.000552 | 98.83% |
| [SGLang](results/flagship/quality_sglang.json) | 5.95469 | 0.000574 | 98.83% |

## Batch 1

| Engine | E2E tok/s | Min–max | Streaming tok/s | TTFT ms | TTFT P95 ms | TPOT ms | Completion P95 ms | Worst gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_1.json) | 58.83 | 58.47–59.45 | 80.78 | 603.6 | 603.6 | 12.38 | 2175.8 | 14.4 |
| [K8/V8 Offline](results/flagship/k_off_1.json) | 60.45 | 60.28–61.35 | 84.00 | 605.9 | 605.9 | 11.90 | 2117.4 | 12.8 |
| [QC7 Offline](results/flagship/q_off_1.json) | 61.08 | 59.83–61.27 | 85.72 | 616.2 | 616.2 | 11.67 | 2095.7 | 13.1 |
| [K8/V8 Interactive](results/flagship/exit_1.json) | 58.86 | 58.07–59.86 | 82.06 | 627.1 | 627.1 | 12.19 | 2174.7 | 14.0 |
| [QC7 Interactive](results/flagship/qc7_1.json) | 59.02 | 57.63–59.65 | 83.26 | 637.5 | 637.5 | 12.01 | 2168.8 | 15.9 |
| [vLLM BF16](results/flagship/vllm_1.json) | 59.34 | 59.16–59.44 | 83.53 | 636.7 | 636.7 | 11.97 | 2157.0 | 13.2 |
| [vLLM FP8 KV](results/flagship/fp8_1.json) | 61.09 | 60.06–61.35 | 86.20 | 621.8 | 621.8 | 11.60 | 2095.2 | 14.4 |
| [TensorRT-LLM](results/flagship/trt_1.json) | 59.60 | 59.53–59.65 | 83.50 | 625.4 | 625.4 | 11.98 | 2147.6 | 13.2 |
| [SGLang](results/flagship/sglang_1.json) | 58.26 | 58.21–58.44 | 85.57 | 712.1 | 712.1 | 11.69 | 2197.1 | 13.1 |

| Engine | Peak GPU MiB | KV demand MiB | KV pool MiB | SLO met | Good req/s | Good tok/s | Late starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 CUDA Graph | 8624.3 | 896.0 | 896.0 | 1/1 (100.0%) | 0.460 | 58.8 | 0 |
| K8/V8 Offline | 8366.3 | 485.9 | 485.9 | 1/1 (100.0%) | 0.472 | 60.5 | 0 |
| QC7 Offline | 8284.3 | 452.2 | 452.2 | 1/1 (100.0%) | 0.477 | 61.1 | 0 |
| K8/V8 Interactive | 8854.3 | 485.9 | 485.9 | 1/1 (100.0%) | 0.460 | 58.9 | 0 |
| QC7 Interactive | 8754.3 | 452.2 | 452.2 | 1/1 (100.0%) | 0.461 | 59.0 | 0 |
| vLLM BF16 | 15226.3 | 896.0 | 7623.0 | 1/1 (100.0%) | 0.464 | 59.3 | 0 |
| vLLM FP8 KV | 15622.3 | 448.0 | 7623.9 | 1/1 (100.0%) | 0.477 | 61.1 | 0 |
| TensorRT-LLM | 8859.6 | 896.0 | 941.5 | 1/1 (100.0%) | 0.466 | 59.6 | 0 |
| SGLang | 14600.3 | 896.0 | 6966.5 | 1/1 (100.0%) | 0.455 | 58.3 | 0 |

| Engine | Kernel sum ms | Graph launches | Replay span sum ms | Median replay ms | Output hash matched |
|---|---:|---:|---:|---:|---|
| [BF16 CUDA Graph](results/flagship/capture_dense_1.json) | 2094.0 | 127 | 1344.6 | 10.587 | yes |
| [K8/V8 Offline](results/flagship/capture_k_off_1.json) | 2041.8 | 127 | 1284.1 | 10.107 | yes |
| [QC7 Offline](results/flagship/capture_q_off_1.json) | 2033.5 | 127 | 1277.8 | 10.060 | yes |
| [K8/V8 Interactive](results/flagship/capture_exit_1.json) | 2040.5 | 127 | 1282.3 | 10.090 | yes |
| [QC7 Interactive](results/flagship/capture_qc7_1.json) | 2024.9 | 127 | 1271.8 | 10.006 | yes |
| [vLLM BF16](results/flagship/capture_vllm_1.json) | 2113.2 | 127 | 1351.4 | 10.640 | yes |
| [vLLM FP8 KV](results/flagship/capture_fp8_1.json) | 2023.8 | 127 | 1264.0 | 9.952 | yes |
| [TensorRT-LLM](results/flagship/capture_trt_1.json) | 2098.3 | 127 | 1491.8 | 11.746 | yes |
| [SGLang](results/flagship/capture_sglang_1.json) | 2124.3 | 127 | 1445.3 | 11.380 | yes |

## Batch 4

| Engine | E2E tok/s | Min–max | Streaming tok/s | TTFT ms | TTFT P95 ms | TPOT ms | Completion P95 ms | Worst gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_4.json) | 112.80 | 112.11–113.39 | 129.14 | 1513.8 | 2331.4 | 23.82 | 4539.1 | 1836.1 |
| [K8/V8 Offline](results/flagship/k_off_4.json) | 120.40 | 118.93–120.92 | 139.36 | 1520.5 | 2342.6 | 21.51 | 4252.4 | 1843.5 |
| [QC7 Offline](results/flagship/q_off_4.json) | 118.42 | 117.93–119.40 | 137.15 | 1563.9 | 2415.0 | 21.68 | 4323.7 | 1919.2 |
| [K8/V8 Interactive](results/flagship/exit_4.json) | 112.86 | 112.69–114.35 | 130.08 | 1666.0 | 2600.1 | 22.00 | 4529.0 | 201.8 |
| [QC7 Interactive](results/flagship/qc7_4.json) | 113.73 | 113.70–114.01 | 131.33 | 1677.2 | 2621.8 | 21.65 | 4494.7 | 199.8 |
| [vLLM BF16](results/flagship/vllm_4.json) | 109.54 | 109.28–110.34 | 126.06 | 1629.2 | 2511.0 | 23.82 | 4672.4 | 663.0 |
| [vLLM FP8 KV](results/flagship/fp8_4.json) | 119.26 | 117.90–119.40 | 138.93 | 1585.3 | 2434.8 | 21.19 | 4291.5 | 643.8 |
| [TensorRT-LLM](results/flagship/trt_4.json) | 110.34 | 109.31–110.67 | 126.95 | 1591.5 | 2453.1 | 23.85 | 4638.6 | 651.2 |
| [SGLang](results/flagship/sglang_4.json) | 105.52 | 105.47–105.60 | 122.53 | 1762.1 | 2707.6 | 24.33 | 4852.2 | 2123.8 |

| Engine | Peak GPU MiB | KV demand MiB | KV pool MiB | SLO met | Good req/s | Good tok/s | Late starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 CUDA Graph | 11320.3 | 3584.0 | 3584.0 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| K8/V8 Offline | 9730.3 | 1943.7 | 1943.7 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| QC7 Offline | 9592.3 | 1808.6 | 1808.6 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| K8/V8 Interactive | 10200.3 | 1943.7 | 1943.7 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| QC7 Interactive | 10082.3 | 1808.6 | 1808.6 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| vLLM BF16 | 15262.3 | 3584.0 | 7623.0 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| vLLM FP8 KV | 15926.3 | 1792.0 | 7623.9 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| TensorRT-LLM | 11701.6 | 3584.0 | 3773.0 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |
| SGLang | 14866.3 | 3584.0 | 6966.5 | 0/4 (0.0%) | 0.000 | 0.0 | 0 |

| Engine | Kernel sum ms | Graph launches | Replay span sum ms | Median replay ms | Output hash matched |
|---|---:|---:|---:|---:|---|
| [BF16 CUDA Graph](results/flagship/capture_dense_4.json) | 4469.6 | 127 | 1884.2 | 14.835 | yes |
| [K8/V8 Offline](results/flagship/capture_k_off_4.json) | 4231.7 | 127 | 1585.0 | 12.473 | yes |
| [QC7 Offline](results/flagship/capture_q_off_4.json) | 4218.2 | 127 | 1562.9 | 12.301 | yes |
| [K8/V8 Interactive](results/flagship/capture_exit_4.json) | 4357.8 | 139 | 1690.1 | 12.401 | yes |
| [QC7 Interactive](results/flagship/capture_qc7_4.json) | 4368.2 | 139 | 1682.1 | 12.332 | yes |
| [vLLM BF16](results/flagship/capture_vllm_4.json) | 4578.9 | 127 | 1898.4 | 15.012 | yes |
| [vLLM FP8 KV](results/flagship/capture_fp8_4.json) | 4168.7 | 127 | 1541.1 | 12.167 | yes |
| [TensorRT-LLM](results/flagship/capture_trt_4.json) | 4548.6 | 127 | 2061.2 | 16.295 | yes |
| [SGLang](results/flagship/capture_sglang_4.json) | 4708.5 | 127 | 1982.4 | 15.608 | yes |

## Batch 8

| Engine | E2E tok/s | Min–max | Streaming tok/s | TTFT ms | TTFT P95 ms | TPOT ms | Completion P95 ms | Worst gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_8.json) | 128.08 | 126.43–128.76 | 137.96 | 2878.5 | 4905.0 | 40.31 | 7994.9 | 4555.6 |
| [K8/V8 Offline](results/flagship/k_off_8.json) | 141.58 | 140.33–144.84 | 153.49 | 2797.7 | 4769.5 | 35.04 | 7232.8 | 4429.9 |
| [QC7 Offline](results/flagship/q_off_8.json) | 141.13 | 141.00–142.19 | 153.33 | 2844.1 | 4847.2 | 34.61 | 7256.0 | 4492.4 |
| [K8/V8 Interactive](results/flagship/exit_8.json) | 133.32 | 132.59–133.74 | 144.09 | 3080.1 | 5300.0 | 34.74 | 7664.4 | 212.5 |
| [QC7 Interactive](results/flagship/qc7_8.json) | 133.51 | 133.07–133.97 | 144.38 | 3094.7 | 5327.4 | 34.54 | 7653.0 | 212.7 |
| [vLLM BF16](results/flagship/vllm_8.json) | 127.72 | 127.15–127.93 | 138.04 | 2963.1 | 5040.8 | 39.37 | 8013.6 | 673.2 |
| [vLLM FP8 KV](results/flagship/fp8_8.json) | 141.44 | 140.00–141.89 | 154.09 | 2908.9 | 4925.7 | 33.80 | 7236.3 | 665.7 |
| [TensorRT-LLM](results/flagship/trt_8.json) | 127.76 | 127.48–128.35 | 137.73 | 2930.9 | 5002.0 | 39.65 | 8011.0 | 668.7 |
| [SGLang](results/flagship/sglang_8.json) | 104.89 | 103.96–105.38 | 112.18 | 3528.4 | 7121.0 | 34.00 | 8996.6 | 4359.5 |

| Engine | Peak GPU MiB | KV demand MiB | KV pool MiB | SLO met | Good req/s | Good tok/s | Late starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 CUDA Graph | 14908.3 | 7168.0 | 7168.0 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| K8/V8 Offline | 11722.3 | 3887.4 | 3887.4 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| QC7 Offline | 11478.3 | 3617.3 | 3617.3 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| K8/V8 Interactive | 12212.3 | 3887.4 | 3887.4 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| QC7 Interactive | 11948.3 | 3617.3 | 3617.3 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| vLLM BF16 | 15494.3 | 7168.0 | 7623.0 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| vLLM FP8 KV | 15698.3 | 3584.0 | 7623.9 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| TensorRT-LLM | 15285.6 | 7168.0 | 7224.0 | 0/8 (0.0%) | 0.000 | 0.0 | 0 |
| SGLang | 14888.3 | 7168.0 | 6966.5 | 0/8 (0.0%) | 0.000 | 0.0 | 1 |

| Engine | Kernel sum ms | Graph launches | Replay span sum ms | Median replay ms | Output hash matched |
|---|---:|---:|---:|---:|---|
| [BF16 CUDA Graph](results/flagship/capture_dense_8.json) | 7685.8 | 127 | 2610.2 | 20.555 | yes |
| [K8/V8 Offline](results/flagship/capture_k_off_8.json) | 7181.4 | 127 | 1991.8 | 15.679 | yes |
| [QC7 Offline](results/flagship/capture_q_off_8.json) | 7124.0 | 127 | 1951.8 | 15.365 | yes |
| [K8/V8 Interactive](results/flagship/capture_exit_8.json) | 7448.8 | 155 | 2255.6 | 15.614 | yes |
| [QC7 Interactive](results/flagship/capture_qc7_8.json) | 7401.2 | 155 | 2218.3 | 15.314 | yes |
| [vLLM BF16](results/flagship/capture_vllm_8.json) | 7791.6 | 127 | 2586.9 | 20.671 | yes |
| [vLLM FP8 KV](results/flagship/capture_fp8_8.json) | 6992.5 | 127 | 1887.7 | 15.018 | yes |
| [TensorRT-LLM](results/flagship/capture_trt_8.json) | 7738.7 | 127 | 2733.2 | 21.823 | yes |
| [SGLang](results/flagship/capture_sglang_8.json) | 9400.9 | 254 | 3956.7 | 15.563 | yes |

## Batch 12

| Engine | E2E tok/s | Min–max | Streaming tok/s | TTFT ms | TTFT P95 ms | TPOT ms | Completion P95 ms | Worst gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [BF16 CUDA Graph](results/flagship/dense_12.json) | OOM | — | — | — | — | — | — | — |
| [K8/V8 Offline](results/flagship/k_off_12.json) | 150.28 | 148.75–151.11 | 158.71 | 4081.9 | 7201.0 | 48.37 | 10220.9 | 7042.6 |
| [QC7 Offline](results/flagship/q_off_12.json) | 150.27 | 148.82–151.25 | 158.89 | 4123.3 | 7264.7 | 48.02 | 10221.9 | 7060.5 |
| [K8/V8 Interactive](results/flagship/exit_12.json) | 139.91 | 139.28–141.06 | 147.32 | 4528.8 | 8106.8 | 48.10 | 10951.0 | 217.8 |
| [QC7 Interactive](results/flagship/qc7_12.json) | 140.86 | 139.93–141.55 | 148.39 | 4548.1 | 8118.3 | 47.50 | 10878.7 | 213.5 |
| [vLLM BF16](results/flagship/vllm_12.json) | 121.00 | 120.76–121.25 | 126.58 | 5184.9 | 10248.3 | 42.04 | 12687.7 | 680.0 |
| [vLLM FP8 KV](results/flagship/fp8_12.json) | 149.81 | 149.64–150.93 | 158.79 | 4254.9 | 7477.3 | 46.62 | 10247.1 | 670.1 |
| [TensorRT-LLM](results/flagship/trt_12.json) | 120.86 | 120.57–121.01 | 126.30 | 5171.6 | 10244.8 | 42.22 | 12702.2 | 671.6 |
| [SGLang](results/flagship/sglang_12.json) | 113.50 | 112.88–114.02 | 118.96 | 5809.1 | 10927.1 | 33.91 | 13532.7 | 4400.4 |

| Engine | Peak GPU MiB | KV demand MiB | KV pool MiB | SLO met | Good req/s | Good tok/s | Late starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 CUDA Graph | OOM | — | — | — | — | — | — |
| K8/V8 Offline | 13716.3 | 5831.1 | 5831.1 | 0/12 (0.0%) | 0.000 | 0.0 | 0 |
| QC7 Offline | 13316.3 | 5425.9 | 5425.9 | 0/12 (0.0%) | 0.000 | 0.0 | 0 |
| K8/V8 Interactive | 14186.3 | 5831.1 | 5831.1 | 0/12 (0.0%) | 0.000 | 0.0 | 0 |
| QC7 Interactive | 13806.3 | 5425.9 | 5425.9 | 0/12 (0.0%) | 0.000 | 0.0 | 0 |
| vLLM BF16 | 15518.3 | 10752.0 | 7623.0 | 0/12 (0.0%) | 0.000 | 0.0 | 4 |
| vLLM FP8 KV | 15968.3 | 5376.0 | 7623.9 | 0/12 (0.0%) | 0.000 | 0.0 | 0 |
| TensorRT-LLM | 15285.6 | 10752.0 | 7213.5 | 0/12 (0.0%) | 0.000 | 0.0 | 4 |
| SGLang | 14892.3 | 10752.0 | 6966.5 | 0/12 (0.0%) | 0.000 | 0.0 | 5 |

| Engine | Kernel sum ms | Graph launches | Replay span sum ms | Median replay ms | Output hash matched |
|---|---:|---:|---:|---:|---|
| BF16 CUDA Graph | OOM | — | — | — | — |
| [K8/V8 Offline](results/flagship/capture_k_off_12.json) | 10120.6 | 127 | 2404.0 | 18.906 | yes |
| [QC7 Offline](results/flagship/capture_q_off_12.json) | 10024.9 | 127 | 2337.6 | 18.401 | yes |
| [K8/V8 Interactive](results/flagship/capture_exit_12.json) | 10583.9 | 171 | 2824.0 | 18.183 | yes |
| [QC7 Interactive](results/flagship/capture_qc7_12.json) | 10568.9 | 171 | 2765.4 | 17.751 | yes |
| [vLLM BF16](results/flagship/capture_vllm_12.json) | 12292.4 | 248 | 4388.8 | 15.007 | yes |
| [vLLM FP8 KV](results/flagship/capture_fp8_12.json) | 9815.9 | 127 | 2219.8 | 17.842 | yes |
| [TensorRT-LLM](results/flagship/capture_trt_12.json) | 12297.8 | 248 | 4712.0 | 16.309 | yes |
| [SGLang](results/flagship/capture_sglang_12.json) | 12947.4 | 254 | 4713.4 | 18.545 | yes |
