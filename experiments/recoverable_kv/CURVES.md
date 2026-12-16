# KVPareto · Llama 3.2-3B comparison charts

[Download the PDF](../../assets/research/curves/benchmark.pdf) · [Fixed batches](FLAGSHIP_TABLES.md) · [Decode and memory](RESIDENCY_TABLES.md) · [Azure replay](SCALE.md) · [QC7 replay](LLAMA_QC.md)

At batch 8, QC7 Offline increased steady decode by **32.5%** over BF16 CUDA Graph. End-to-end throughput rose **10.2%**. vLLM FP8 had the highest full-batch decode rate at batches 8 and 12.

Read each row across the three panels. BF16 CUDA Graph appears in both native panels. Each line connects measured batches only. The tables under each plot preserve overlapping values. OOM means the memory budget refused the batch. Queue marks a smaller final wave in the [decode tables](RESIDENCY_TABLES.md).

[Overview](#overview) · [Throughput](#throughput) · [Streaming](#streaming) · [Waves](#waves) · [KV](#kv) · [Memory](#memory) · [Allocator](#allocator) · [Sampling](#sampling) · [First token](#first-token) · [Latency](#latency) · [Gaps](#gaps) · [Service](#service) · [Goodput](#goodput) · [GPU](#gpu) · [Replay](#replay) · [Spread](#spread) · [Quality](#quality) · [Azure Rate](#azure-rate) · [Azure Time](#azure-time) · [Azure Gaps](#azure-gaps)

## Overview

![Overview](../../assets/research/curves/overview.svg)

## Throughput

![Throughput](../../assets/research/curves/throughput.svg)

## Streaming

![Streaming and repeat measurements](../../assets/research/curves/streaming.svg)

## Waves

![Concurrency and final waves](../../assets/research/curves/waves.svg)

## KV

![KV cache memory](../../assets/research/curves/kv.svg)

## Memory

![GPU memory](../../assets/research/curves/memory.svg)

## Allocator

![Worker allocations and sampling](../../assets/research/curves/allocator.svg)

## Sampling

![NVML sampling coverage](../../assets/research/curves/sampling.svg)

## First token

![Time to first token](../../assets/research/curves/first.svg)

## Latency

![Request and token latency](../../assets/research/curves/latency.svg)

## Gaps

![Token delivery](../../assets/research/curves/gaps.svg)

## Service

![Service targets and queuing](../../assets/research/curves/service.svg)

## Goodput

![Goodput](../../assets/research/curves/goodput.svg)

## GPU

![GPU execution time](../../assets/research/curves/gpu.svg)

## Replay

![CUDA Graph execution](../../assets/research/curves/replay.svg)

## Spread

![Five-trial variability](../../assets/research/curves/spread.svg)

## Quality

![Quality](../../assets/research/curves/quality.svg)

## Azure Rate

![Azure replay  /  Throughput and service](../../assets/research/curves/azure-rate.svg)

## Azure Time

![Azure replay  /  Request latency](../../assets/research/curves/azure-time.svg)

## Azure Gaps

![Azure replay  /  Token delivery](../../assets/research/curves/azure-gaps.svg)
