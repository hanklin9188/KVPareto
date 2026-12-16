"""Compare all graph schedules with original QC7 on identical teacher tokens."""

import torch

from active_bench import load
from active_graph import MODES, Active
from interleave_quality import measure
from portable_search import read, save
from unified_engine import PLANS, B, P, T
from unified_quality import compare


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    root, engine, ids = load()
    ids = ids.cpu()
    ref = measure(engine, ids, "serial")
    path = root / "active_quality.json"
    results = read(path) if path.exists() else {}
    results["qc7"] = compare(ref, ref, ids)
    u = Active(engine)
    s = torch.empty_like(ref)
    for plan in PLANS:
        for mode in MODES:
            key = f"{mode}_{plan}"
            if key in results:
                continue
            u.mode = mode
            seen = torch.zeros(B, T, dtype=torch.bool)

            def collect(slots, steps, lp, seen=seen):
                assert not seen[slots, steps].any()
                s[slots, steps] = lp
                seen[slots, steps] = True

            u.run(ids, plan, collect)
            assert seen.all() and u.outputs == ids[:, P:].tolist()
            results[key] = compare(ref, s, ids)
            print(key, results[key], flush=True)
            save(path, results)


if __name__ == "__main__":
    main()
