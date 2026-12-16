"""Reference prefill for the grouped-page experiments."""

import torch
from nanovllm.recoverable.grouped import GroupedBase

from hash_groups import centers, labels_for, pack


class GroupedWindow(GroupedBase):
    def seal(self, k, v, cu, lengths):
        b = len(self.slots)
        if cu is None or len(cu) != b + 1 or len(k) not in (8064 * b, 8065 * b):
            raise ValueError(
                "Requires benchmark batch with equal 8064/8065-token prompts"
            )
        inputs = []
        for x, edge in zip((k, v), self.edges, strict=True):
            x = x.view(b, -1, 8, 128)
            edge[:, :, 0].index_copy_(0, self.slots, x[:, :256].transpose(1, 2))
            tail = x[:, (self.h + 1) * 256 :].transpose(1, 2)
            edge[:, :, 1:].flatten(2, 3)[:, :, : tail.size(2)].index_copy_(
                0, self.slots, tail
            )
            history = (
                x[:, 256 : (self.h + 1) * 256]
                .permute(2, 0, 1, 3)
                .reshape(8, b * self.h, 256, 128)
            )
            inputs.append(history.float())
        labels = labels_for(*inputs, self.g, "guided", self.n)
        for x, bits, axis, codes, scales in zip(
            inputs,
            (self.kb, self.vb),
            (-2, -1),
            (self.k, self.v),
            (self.ks, self.vs),
            strict=True,
        ):
            values, _ = centers(x, labels, self.n)
            y, s = pack(values, bits, axis)
            for src, dest in ((y, codes), (s, scales)):
                if src is None:
                    continue
                src = src.reshape(8, b, *dest.shape[2:]).transpose(0, 1)
                dest.index_copy_(0, self.slots, src)


def install(folder, mode):
    """Override the allocator only in the single-use benchmark process."""
    import json
    import os
    from pathlib import Path

    from nanovllm.recoverable import serving

    root = Path(
        os.environ.get("SELECTIVE_STUDY", Path(__file__).parent / "results/selective")
    )
    if not json.loads((root / "summary.json").read_text())[mode]["passed"]:
        raise ValueError("Offline quality gate failed")
    plan = json.loads((root / "plans.json").read_text())["plans"][mode]
    original = serving.allocate

    def allocate(runner):
        original(runner)
        state = torch.load(
            folder / "geometry.pt", map_location="cpu", weights_only=True
        )
        if state["hash"] != json.loads((root / "grid.json").read_text())["fit_hash"]:
            raise ValueError("Incorrect calibration tokens")
        modules = [m for m in runner.model.modules() if hasattr(m, "window")]
        base = serving.read_plan(folder / "compact")
        for m, layout, g, entry in zip(
            modules, plan, state["layers"], base, strict=True
        ):
            if list(entry[1:]) != layout[1:]:
                raise ValueError("Compact layout mismatch")
            if layout[0] < 256:
                m.window = GroupedWindow(
                    runner.metric_slots, layout, {k: v.cuda() for k, v in g.items()}
                )

    serving.allocate = allocate
