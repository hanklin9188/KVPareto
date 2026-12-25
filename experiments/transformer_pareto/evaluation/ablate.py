"""Matched contrasts with signed changes. A negative KL change is favorable."""

import csv

PAIRS = [
    ("KV only", "bf16", "qc7"),
    ("MLP int8", "bf16", "mlp8"),
    ("MLP int4 vs int8", "mlp8", "mlp4"),
    ("QKV and O", "bf16", "attention8"),
    ("Tied vocabulary", "bf16", "head8"),
    ("All weight groups", "bf16", "weights"),
    ("Add merging", "weights", "joint"),
    ("Add QC7 to joint", "joint", "qc7_joint"),
    ("Select layers", "output128", "adaptive_output28"),
    ("Compensate one block", "adaptive_prune1", "adaptive_output1"),
    ("Add KV to selective", "adaptive_output1", "qc7_adaptive_output1"),
    ("Selective weight packing", "adaptive_output4", "mixed8"),
]


def report(records, folder):
    pairs = PAIRS.copy()
    for prefix in ("", "qc7_"):
        pairs.extend(
            [
                ("Static metric", prefix + "metric_neutral", prefix + "metric_static"),
                (
                    "Dynamic coefficients",
                    prefix + "metric_static",
                    prefix + "metric_dynamic",
                ),
            ]
        )
    for k in (128, 256, 512, 1024):
        for prefix in ("", "qc7_"):
            p = f"{prefix}prune{k}"
            a = f"{prefix}activation{k}"
            o = f"{prefix}output{k}"
            pairs.extend([("Fixed mask compensation", p, o), ("Channel ranking", a, o)])
    pairs.extend(
        ("Conditional KV effect", key, "qc7_" + key)
        for key in records
        if "qc7_" + key in records and key != "joint"
    )
    with (folder / "contrasts.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "contrast",
                "reference",
                "candidate",
                "tps_change_pct",
                "decode_change_pct",
                "peak_change_mib",
                "ppl_change_pct",
                "kl_change",
                "agreement_change_pp",
            ]
        )
        for label, a, b in pairs:
            if a in records and b in records:
                x, y = records[a], records[b]
                w.writerow(
                    [
                        label,
                        a,
                        b,
                        100 * (y["tps"] / x["tps"] - 1),
                        100 * (y["decode"] / x["decode"] - 1),
                        y["peak_mib"] - x["peak_mib"],
                        100 * (y["ppl"] / x["ppl"] - 1),
                        y["kl"] - x["kl"],
                        100 * (y["agreement"] - x["agreement"]),
                    ]
                )
