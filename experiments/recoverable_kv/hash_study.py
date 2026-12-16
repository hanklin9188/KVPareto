"""Qwen3 offline page aggregation study. No serving configuration is modified."""

import copy
import json
import math
import os
import re
import subprocess
from pathlib import Path

import torch
from flash_attn import flash_attn_func
from transformers import AutoTokenizer

from calibration import STEPS, N, digest, setup, trace
from hash_groups import (
    METHODS,
    SIZES,
    aggregate,
    gated_pairs,
    geometry,
    labels_for,
    take,
)
from retrieval_probe import probes


def pages(x, stop):
    return x[256:stop].transpose(0, 1).reshape(8, -1, 256, 128).float()


def restore(original, centers, labels, stop):
    # Repeating each representative exactly count times implements log(count).
    history = take(centers, labels).flatten(1, 2).transpose(0, 1)
    return torch.cat([original[:256], history, original[stop:]])


def outputs(q, k, v):
    return flash_attn_func(q[None], k[None], v[None], causal=True)[0].float().flatten(1)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def calibrate(model, traces, gs):
    rows = []
    for i, (k, v, q) in enumerate(traces):
        stop = N - 256
        a, b = pages(k, stop), pages(v, stop)
        ref = outputs(q, k, v)
        w = model.model.layers[i].self_attn.o_proj.weight.float()
        norm = (ref @ w.T).square().sum()
        row = []
        for n in (256, *SIZES):
            labels = labels_for(a, b, gs[i], "guided", n)
            for kb, vb in [(16, 16), (8, 8), (8, 4), (4, 8), (4, 4)]:
                ck, cv, _, size = aggregate(a, b, labels, n, kb, vb)
                y = outputs(
                    q, restore(k, ck, labels, stop), restore(v, cv, labels, stop)
                )
                row.append(
                    {
                        "groups": n,
                        "k": kb,
                        "v": vb,
                        "bytes": size + 512 * 4096,
                        "vectors": 512 + 30 * n,
                        "projected": (((y - ref) @ w.T).square().sum() / norm).item(),
                    }
                )
        rows.append(row)
        print("calibrated", i, flush=True)
    return rows


def modes(root):
    yield "dense", [(256, 16, 16, 0)] * 28
    yield "gated", [(128, 16, 16, 0)] * 28
    for method in METHODS:
        for n in SIZES:
            yield f"{method}-{n}", [(n, 16, 16, 0)] * 28
    for name, p in json.loads((root / "plans.json").read_text()).items():
        yield name, list(zip(p["groups"], p["k"], p["v"], [0] * 28, strict=True))
    p = json.loads(
        (Path(__file__).parent / "results/full/compact/allocation.json").read_text()
    )
    yield (
        "compact",
        list(
            zip(
                [256] * 28,
                p["key_bits"],
                p["value_bits"],
                p["delay_pages"],
                strict=True,
            )
        ),
    )


def compress(past, gs, mode, plan, traces=None):
    state = copy.copy(past)
    state.layers = [copy.copy(layer) for layer in past.layers]
    errors = []
    total = 0
    for i, (layer, (n, kb, vb, delay)) in enumerate(
        zip(state.layers, plan, strict=True)
    ):
        k, v = [x[0].transpose(0, 1) for x in (layer.keys, layer.values)]
        stop = max(256, (len(k) // 256 - delay) * 256)
        total += (len(k) - stop + 256) * 4096
        if mode == "gated" and stop > 256:
            ck, cv, size = gated_pairs(pages(k, stop), pages(v, stop), gs[i])
            total += size

            def join(x, c, stop=stop):
                return torch.cat([x[:256], c.flatten(1, 2).transpose(0, 1), x[stop:]])

            k, v = join(k, ck), join(v, cv)
            layer.keys, layer.values = [x.transpose(0, 1)[None] for x in (k, v)]
        elif stop > 256:
            a, b = pages(k, stop), pages(v, stop)
            method = mode.split("-")[0] if "-" in mode else "guided"
            labels = labels_for(a, b, gs[i], method, n)
            ck, cv, _, size = aggregate(a, b, labels, n, kb, vb)
            total += size
            k, v = restore(k, ck, labels, stop), restore(v, cv, labels, stop)
            layer.keys, layer.values = [x.transpose(0, 1)[None] for x in (k, v)]
        if traces is not None:
            tk, tv, q = traces[i]
            ref = outputs(q, tk, tv)
            y = outputs(q, torch.cat([k, tk[len(k) :]]), torch.cat([v, tv[len(v) :]]))
            errors.append(((y - ref).norm() / ref.norm()).item())
    return state, total, errors


def wiki(model, ids, gs, root, *, cases=None):
    traces, _ = trace(model, ids[:N])
    prefix = N - 256
    past = model.model(ids[None, :prefix], use_cache=True).past_key_values
    result = {}
    for name, plan in modes(root) if cases is None else cases:
        cache, size, errors = compress(past, gs, name, plan, traces)
        logits = (
            model(
                ids[None, prefix:N],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=STEPS,
            )
            .logits[0]
            .float()
        )
        logp = logits.log_softmax(-1)
        if name == "dense":
            base = logp
        nll = -logp.gather(1, ids[N - STEPS + 1 : N + 1, None]).mean().item()
        kl = (base.exp() * (base - logp)).sum(1).mean().item()
        result[name] = {
            "bytes": size + len(plan) * 256 * 4096,
            "per_layer": errors,
            "relative": sum(errors) / 28,
            "ppl": math.exp(nll),
            "kl": kl,
        }
        print(name, round(math.exp(nll), 4), round(kl, 5), flush=True)
        del cache
    return result


def retrieval(model, tok, gs, root, *, cases=None, indices=None):
    results = []
    folder = Path(os.environ.get("LONG_DIR", "../../artifacts/mixed"))
    for index, ids, gold in probes(
        folder,
        tok,
        indices
        if indices is not None
        else range(40, 40 + int(os.environ.get("PROBES", "8"))),
    ):
        ids = torch.tensor(ids, device="cuda")
        past = model.model(ids[None, :-1], use_cache=True).past_key_values
        answers = {}
        for name, plan in modes(root) if cases is None else cases:
            cache, _, _ = compress(past, gs, name, plan)
            x = ids[-1:].view(1, 1)
            pred = []
            for _ in range(4):
                x = (
                    model(x, past_key_values=cache, use_cache=True)
                    .logits[:, -1]
                    .argmax(-1, keepdim=True)
                )
                pred.append(x.item())
                if not tok.decode(pred).isdigit():
                    break
            match = re.match(r"(\d+)", tok.decode(pred))
            answers[name] = int(match[1]) if match else None
            del cache
        results.append(
            {
                "index": index,
                "hash": digest(ids),
                "length": len(ids),
                "gold": gold,
                "answers": answers,
            }
        )
        write(root / "retrieval.json", results)
        print("probe", index, len(ids), gold, answers["dense"], flush=True)
    return results


@torch.inference_mode()
def main():
    args, model, read = setup()
    root = args.out
    val = read("validation", 2 * N)
    fit, _ = trace(model, val[:N])
    gs = [geometry(k, q, 812 + i) for i, (k, v, q) in enumerate(fit)]
    del fit
    write(root / "grid.json", calibrate(model, trace(model, val[N:])[0], gs))
    subprocess.run(
        [
            os.environ.get("SOLVER_PYTHON", "python"),
            str(Path(__file__).with_name("hash_plan.py")),
            str(root),
        ],
        check=True,
    )
    blocks = read("test", 8 * (N + 1)).view(8, N + 1)
    write(
        root / "meta.json",
        {
            "validation": digest(val),
            "test": digest(blocks),
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "predictions_per_block": STEPS,
        },
    )
    results = []
    for ids in blocks:
        results.append({"hash": digest(ids), "modes": wiki(model, ids, gs, root)})
        write(root / "windows.json", results)
    retrieval(model, AutoTokenizer.from_pretrained(args.model), gs, root)


if __name__ == "__main__":
    main()
