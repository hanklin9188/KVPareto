"""Matched full-width controls on the original eight layers."""

import json
import sys
from pathlib import Path

from safetensors.torch import save_file


def controls(root):
    src = json.loads((root / "checkpoint/allocation.json").read_text())
    for name in ("direct", "direct_k", "recent"):
        plan = [7 if v else 0 for v in src["plan"]]
        spec = {
            "plan": plan,
            "epsilon": {},
            "value_bits": [4 if v else 16 for v in plan],
            "key_bits": [16] * 28 if name == "direct" else src["key_bits"],
            "delay_pages": [3 if v and name == "recent" else 0 for v in plan],
        }
        path = root / name
        path.mkdir(exist_ok=True)
        (path / "allocation.json").write_text(json.dumps(spec, indent=2))
        save_file({}, path / "codec.safetensors")


if __name__ == "__main__":
    controls(Path(sys.argv[1]))
