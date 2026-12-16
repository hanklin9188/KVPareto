# Per-engine latency and throughput

[Protocol and interpretation](SCALE.md) · [Raw data](results/scale)

Rates use output tokens per second. All times are milliseconds. Pass counts use the 1,500 ms first-token and 100 ms maximum-gap limits together. The last column counts overlapping starts after at least one completion.

## Llama 3.2-3B · Four long prompts

| Engine | tok/s | P95 first | P95 completion | P95 gap | Worst gap | Pass | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BF16](results/scale/llama_dense.json) | 112.55 | 2320.9 | 4549.3 | 17.2 | 1826.2 | 0/4 | 0 |
| [BF16 + T × L](results/scale/llama_layer.json) | 110.04 | 2502.8 | 4645.7 | 17.2 | 185.2 | 0/4 | 0 |
| [K8/V8 + T × L](results/scale/llama_packed.json) | 115.90 | 2509.6 | 4410.3 | 15.2 | 184.3 | 0/4 | 0 |
| [K8/V8 + T × L + Exit](results/scale/llama_exit.json) | 116.77 | 2500.9 | 4377.6 | 15.2 | 188.5 | 0/4 | 0 |
| [vLLM](results/scale/llama_vllm.json) | 112.11 | 2415.2 | 4565.2 | 16.7 | 634.3 | 0/4 | 0 |
| [SGLang](results/scale/llama_sglang.json) | 105.97 | 2697.5 | 4831.7 | 16.1 | 2115.6 | 0/4 | 0 |
| [TensorRT-LLM](results/scale/llama_trt.json) | 111.56 | 2411.4 | 4587.9 | 17.2 | 628.7 | 0/4 | 0 |

## Llama 3.2-3B · Azure 1×

| Engine | tok/s | P95 first | P95 completion | P95 gap | Worst gap | Pass | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BF16 + T × L](results/scale/llama_layer.json) | 103.51 | 338.1 | 2256.3 | 12.4 | 89.7 | 16/16 | 12 |
| [K8/V8 + T × L + Exit](results/scale/llama_exit.json) | 103.95 | 323.2 | 2153.3 | 12.0 | 88.6 | 16/16 | 12 |
| [vLLM](results/scale/llama_vllm.json) | 103.87 | 274.2 | 2074.4 | 11.6 | 154.4 | 13/16 | 11 |
| [SGLang](results/scale/llama_sglang.json) | 104.23 | 313.0 | 2059.2 | 12.1 | 170.7 | 12/16 | 12 |
| [TensorRT-LLM](results/scale/llama_trt.json) | 103.75 | 255.4 | 2097.7 | 11.8 | 155.8 | 13/16 | 11 |

## Llama 3.2-3B · Azure 4×

| Engine | tok/s | P95 first | P95 completion | P95 gap | Worst gap | Pass | Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BF16 + T × L](results/scale/llama_layer.json) | 203.02 | 1921.8 | 3501.7 | 29.8 | 90.6 | 12/16 | 14 |
| [K8/V8 + T × L + Exit](results/scale/llama_exit.json) | 211.29 | 1687.0 | 3144.6 | 21.0 | 91.0 | 13/16 | 14 |
| [vLLM](results/scale/llama_vllm.json) | 216.22 | 1616.3 | 2988.1 | 11.7 | 156.8 | 10/16 | 14 |
| [SGLang](results/scale/llama_sglang.json) | 216.06 | 1633.4 | 3016.7 | 12.8 | 171.8 | 9/16 | 14 |
| [TensorRT-LLM](results/scale/llama_trt.json) | 213.52 | 1669.5 | 3088.5 | 13.4 | 148.0 | 10/16 | 14 |
