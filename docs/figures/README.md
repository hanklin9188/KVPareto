# Rebuild the research figures

[English overview](../../README.md) · [繁體中文](../../README.zh-TW.md) · [Published run](../../experiments/recoverable_kv/results/full)

The two READMEs share five self-contained SVGs. The main builder generates four, and the predictive study has a separate script. Regeneration uses the committed results and runs the CPU report checks first. No model weights or GPU are needed.

| Figure | Source | What to check |
|---|---|---|
| [Headline comparison](../../assets/research/overview.svg) | [Python SVG](build.py) | Relative changes from unrounded Compact and dense 16K medians, batch 4. KV excludes reader scratch. |
| [Architecture](../../assets/research/architecture.svg) | [Python SVG](build.py) | Illustrative 256-token pages, with an extra three pages of recent context. |
| [Performance](../../assets/research/performance.svg) | [Matplotlib](build.py) | All bars start at zero. The two context lengths share a scale within each metric. |
| [Layer map](../../assets/research/layers.svg) | [Typst + CeTZ](layers.typ) | Zero-based layer IDs and the exact widths and page counts from [compact.json](../../experiments/recoverable_kv/results/full/compact.json). |

Typst downloads CeTZ 0.4.2 and its dependencies on the first build. Run from the repository root with Python 3.13.

```bash
python -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r docs/figures/requirements.txt
MPLBACKEND=Agg python docs/figures/build.py
```

The builder writes to [assets/research](../../assets/research). Check both READMEs when the benchmark changes. Their prose and comparison tables are edited separately from the generated figures.

## Predictive study

The [fifth figure](../../assets/research/predictive.svg) uses the [retrieval study](../../experiments/recoverable_kv/PREDICTIVE.md). From the repository root, run the following with SciPy and Matplotlib installed.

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
