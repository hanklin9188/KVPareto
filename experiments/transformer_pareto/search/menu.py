def menu():
    entries = {"bf16": {}, "qc7": {"kv": True}}
    for method in ["prune", "activation", "output"]:
        for count in [128, 256, 512, 1024]:
            for kv in [False, True]:
                entries[("qc7_" if kv else "") + method + str(count)] = {
                    "kv": kv,
                    "method": method,
                    "count": count,
                }
    for k in ["mlp", "attention", "head"]:
        for bits in [4, 8]:
            for kv in [False, True]:
                entries[("qc7_" if kv else "") + k + str(bits)] = {"kv": kv, k: bits}
    for kv in [True, False]:
        entries[("qc7_" if kv else "") + "joint"] = {
            "kv": kv,
            "mlp": 8,
            "attention": 8,
            "head": 8,
            "method": "output",
            "count": 128,
        }
    for kv in [False, True]:
        prefix = "qc7_" if kv else ""
        for units in (1, 4, 28):
            for method in ("prune", "output"):
                entries[f"{prefix}adaptive_{method}{units}"] = {
                    "kv": kv,
                    "units": units,
                    "method": method,
                }
        for bits in (4, 8):
            entries[f"{prefix}mixed{bits}"] = {
                "kv": kv,
                "units": 4,
                "method": "output",
                "mlp": bits,
                "selective": True,
            }
        entries[prefix + "weights"] = {"kv": kv, "mlp": 8, "attention": 8, "head": 8}
    for name in ("neutral", "static", "dynamic"):
        for kv in (False, True):
            entries[("qc7_" if kv else "") + "metric_" + name] = {
                "metric": name,
                "kv": kv,
            }
    return entries
