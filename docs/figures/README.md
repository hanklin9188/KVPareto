# Rebuild the research figures

[English overview](../../README.md) · [繁體中文](../../README.zh-TW.md) · [Llama measurements](../../experiments/recoverable_kv/results/flagship)

KVPareto uses the committed benchmark files. Rendering needs no GPU or model weights. The [8K search](../../experiments/recoverable_kv/QC.md) and [Compact benchmark](../../experiments/recoverable_kv/FULL.md) are separate runs.

| Figure | Source | What to check |
|---|---|---|
| [Eight findings](../../assets/research/findings/findings.pdf) | [Matplotlib](../../experiments/recoverable_kv/paper_figures.py) | Run `python experiments/recoverable_kv/paper_figures.py` with Matplotlib. The SVGs and PDF use the flagship, residency, llama_profile and llama_qc records. |
| [Comparison charts](../../experiments/recoverable_kv/CURVES.md) · [PDF](../../assets/research/curves/benchmark.pdf) | [Matplotlib](../../experiments/recoverable_kv/benchmark_curves.py) | Run `python experiments/recoverable_kv/benchmark_curves.py` with Matplotlib and NumPy. The script reads the flagship, residency, scale and llama_qc summaries. |
| [Steady decode](../../assets/research/live-residency.svg) | [Python SVG](../../experiments/recoverable_kv/residency_figures.py) | Run `python experiments/recoverable_kv/residency_figures.py` using [64-step windows and worker counters](../../experiments/recoverable_kv/results/residency). |
| [Throughput](../../assets/research/live-flagship.svg) · [Latency](../../assets/research/live-flagship-latency.svg) · [Architecture](../../assets/research/live-flagship-architecture.svg) | [Python SVG](../../experiments/recoverable_kv/flagship_figure.py) | Run `python experiments/recoverable_kv/flagship_figure.py` using the [nine-arm measurements](../../experiments/recoverable_kv/results/flagship) and [Llama MILP](../../experiments/recoverable_kv/results/llama_qc/decision.json). |
| [Llama decode profile](../../assets/research/live-llama-profile.svg) | [Python SVG](../../experiments/recoverable_kv/llama_profile_figure.py) | Run `python experiments/recoverable_kv/llama_profile_figure.py` using the [Nsight Systems summary](../../experiments/recoverable_kv/results/llama_profile/summary.json). |
| [Llama QC7](../../assets/research/live-llama-qc7.svg) | [Python SVG](../../experiments/recoverable_kv/llama_report.py) | Run `python experiments/recoverable_kv/llama_report.py` using [calibration and native runs](../../experiments/recoverable_kv/results/llama_qc). |
| [Llama fixed](../../assets/research/live-scale-fixed.svg) · [Azure arrivals](../../assets/research/live-scale-trace.svg) | [Python SVG](../../experiments/recoverable_kv/scale_figures.py) | Run `python experiments/recoverable_kv/scale_figures.py` using [committed timelines](../../experiments/recoverable_kv/results/scale). |
| [Four configurations](../../assets/research/live-four-way.svg) · [Token timelines](../../assets/research/live-four-timeline.svg) | [Python SVG](../../experiments/recoverable_kv/four_report.py) | Run `python experiments/recoverable_kv/four_report.py` to rebuild both from [the batch 8 runs](../../experiments/recoverable_kv/results/four_way). |
| [Earlier search](../../assets/research/overview.svg) | [Python SVG](build.py) | QC 31 vs uncompressed BF16 CUDA Graph, end-to-end and decode throughput and resident KV. The 64 cells encode the calibration decisions. |
| [Throughput and KL](../../assets/research/frontier.svg) | [Matplotlib](frontier.py) | One BF16 process and three per compressed layout. Cumulative KL from four sequences sampled every eight positions. BF16 self-KL is zero and omitted on the log scale. |
| [Search workflow](../../assets/research/qc_pipeline.svg) | [Python SVG](build.py) | Candidate count, constraints, decision and native audit. |
| [Feasibility map](../../assets/research/search.svg) | [LaTeX TikZ](search.tex) · [data and export](frontier.py) | Check every cell against all nine constraints. Highlight mask 13 and value 8. |
| [Architecture](../../assets/research/architecture.svg) | [Python SVG](build.py) | Illustrative 256-token pages, with an extra three pages of recent context. |
| [Performance](../../assets/research/performance.svg) | [Matplotlib](build.py) | All bars start at zero. The two context lengths share a scale within each metric. |
| [Layer map](../../assets/research/layers.svg) | [Typst + CeTZ](layers.typ) | Zero-based layer IDs and the exact widths and page counts from [compact.json](../../experiments/recoverable_kv/results/full/compact.json). |

Install pdfLaTeX with TikZ and geometry for the feasibility map. Typst downloads CeTZ 0.4.2 and its dependencies on the first build. Run from the repository root with Python 3.13.

```bash
python -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r docs/figures/requirements.txt
MPLBACKEND=Agg python docs/figures/build.py
MPLBACKEND=Agg python docs/figures/frontier.py
```

The builder writes to [assets/research](../../assets/research). Check both READMEs when the benchmark changes. Their prose and comparison tables are edited separately from the generated figures.

## Predictive study

The [predictive figure](../../assets/research/predictive.svg) uses the [retrieval study](../../experiments/recoverable_kv/PREDICTIVE.md). From the repository root, run the following with SciPy and Matplotlib installed.

```bash
MPLBACKEND=Agg python experiments/recoverable_kv/predictive_plot.py experiments/recoverable_kv/results/predictive assets/research/predictive.svg
```

The [offline hash study](../../experiments/recoverable_kv/HASH.md) includes a separate [quality comparison](../../assets/research/hash.svg). Rebuild it from the repository root with SciPy and Matplotlib.

```bash
MPLBACKEND=Agg python experiments/recoverable_kv/report_hash.py experiments/recoverable_kv/results/hash assets/research/hash.svg
```

The [selective aggregation study](../../experiments/recoverable_kv/SELECTIVE.md) includes an [end-to-end comparison](../../assets/research/selective.svg). Run `MPLBACKEND=Agg python experiments/recoverable_kv/selective_benchmark.py experiments/recoverable_kv/results/selective assets/research/selective.svg` from the repository root.

The [Tight MILP figure](../../assets/research/fused.svg) uses [native throughput and window quality measurements](../../experiments/recoverable_kv/FUSED.md). Run `MPLBACKEND=Agg python experiments/recoverable_kv/report_fused.py experiments/recoverable_kv/results/fused assets/research/fused.svg` from the repository root.

## Quality-constrained search

The [joint calibration and timing comparison](../../assets/research/qc.svg) uses the [frozen decision and native samples](../../experiments/recoverable_kv/results/qc). Run from the repository root.

```bash
cd experiments/recoverable_kv
MPLBACKEND=Agg python report_qc.py results/qc ../../assets/research/qc.svg > /tmp/qc.json
diff results/qc/summary.json /tmp/qc.json
```

## Adaptive MILP

The [interaction and calibration comparison](../../assets/research/adaptive.svg) uses [65 measured candidates](../../experiments/recoverable_kv/ADAPTIVE.md). From the repository root, run the following with NumPy, SciPy and Matplotlib installed.

```bash
cd experiments/recoverable_kv
OPENBLAS_NUM_THREADS=1 python adaptive_study.py results
MPLBACKEND=Agg python adaptive_plot.py
```

## Native quality and transfer

[Batch-level and cross-model figure](../../assets/research/loop.svg) · [Experiment protocol](../../experiments/recoverable_kv/LOOP.md)

```bash
cd experiments/recoverable_kv
OPENBLAS_NUM_THREADS=1 python sparse_interactions.py
python loop_report.py
MPLBACKEND=Agg python loop_plot.py
```

### Native K/V comparison

Run `python portable_report.py && python portable_plot.py` in `experiments/recoverable_kv` with NumPy, SciPy and Matplotlib. [The chart](../../assets/research/portable.svg) separates validation KL from test throughput and worst-batch PPL.

### Layer-wise allocations

Run `python layer_report.py && python layer_plot.py` in `experiments/recoverable_kv` to rebuild the [matched-capacity comparison](../../assets/research/layer.svg). Each colored cell comes from the corresponding mix12 allocation file.

### Final-logit probes

Run `python output_report.py && python output_plot.py` from `experiments/recoverable_kv` to rebuild the [probe and replay comparison](../../assets/research/output.svg).

### Execution planning

Run `python execution_select.py && python execution_plot.py` from `experiments/recoverable_kv` for the [capacity and latency figure](../../assets/research/execution.svg).

### Prefill interleaving

Run `python interleave_report.py && python interleave_plot.py` in `experiments/recoverable_kv` to rebuild the [seven-schedule comparison](../../assets/research/interleave.svg) from the per-request timestamps.

## QC7 layer scheduling

Run `python unified_report.py && python unified_plot.py` in `experiments/recoverable_kv` to rebuild the [layer scheduling diagram and comparison](../../assets/research/unified.svg) from both scheduling studies.

Run `python unified_trace_plot.py` in `experiments/recoverable_kv` to render the [Nsight Systems profile](../../assets/research/nsight.svg) from the published kernel timings.

Run `python active_plot.py` in `experiments/recoverable_kv` to render the [active-request comparison](../../assets/research/active.svg) from CUDA events and Nsight Systems.

## QC7 serving API

Run `python live_report.py && python live_figures.py` in `experiments/recoverable_kv` to rebuild the [matched comparisons](../../assets/research/live-results.svg) and [reader architecture](../../assets/research/live-architecture.svg) from the published JSON.
