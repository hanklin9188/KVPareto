"""Plot signed changes relative to the same fixed KV allocation."""

import matplotlib.pyplot as plt

from output_report import ROOT, read


def main():
    data = read(ROOT / "summary.json")
    plt.rcParams.update(
        {
            "svg.hashsalt": "kv-logits",
            "font.size": 10,
            "text.color": "#193553",
            "xtick.color": "#536980",
            "ytick.color": "#193553",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    fig.subplots_adjust(left=0.145, right=0.965, top=0.69, bottom=0.21, wspace=0.11)
    fig.text(
        0.034,
        0.88,
        "Do final-logit probes predict native decode quality?",
        weight="bold",
        size=17,
    )
    fig.text(
        0.034,
        0.79,
        "Change in mean KL vs fixed K8/V4 at equal KV capacity     •     lower is better     •     4K context",
        color="#526880",
    )
    rows = [data[k] for k in ["qwen", "llama", "large", "smol"]]
    values = [[r["probe_delta"], r["validation"]["kl"], r["test"]["kl"]] for r in rows]
    left = min(-10, min(map(min, values))) - 22
    right = max(10, max(map(max, values))) + 20
    for i, (ax, title) in enumerate(
        zip(
            axes,
            [
                "01    Eight probe tokens",
                "02    Native validation",
                "03    Native test",
            ],
        )
    ):
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", weight="bold", size=12, pad=12, color="#193553")
        ax.axvline(0, color="#6d8292", lw=1)
        ax.set_xlim(left, right)
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks(
            range(4), ["SmolLM2 360M", "Llama 3.2 3B", "Llama 3.2 1B", "Qwen3 0.6B"]
        )
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", color="#e3eaf0")
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter("{x:g}%")
        for j, row in enumerate(values):
            value = row[i]
            color = "#087a70" if value < 0 else "#b74924"
            ax.barh(3 - j, value, height=0.48, color=color)
            ax.text(
                value + (2 if value > 0 else -2),
                3 - j,
                f"{value:+.1f}%",
                ha="left" if value > 0 else "right",
                va="center",
                color=color,
                weight="bold",
                size=9,
            )
    fig.text(
        0.034,
        0.032,
        "Native scores use 1,024 predictions per split. Both configurations are shown even when the gate rejected the exchange.",
        size=9,
        color="#526880",
    )
    path = ROOT.parents[3] / "assets/research/output.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(x.rstrip() for x in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
