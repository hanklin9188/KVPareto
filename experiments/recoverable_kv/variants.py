"""Build a matched control with every K kept at BF16."""

import json
import shutil
import sys
from pathlib import Path


def make_control(folder):
    dest = folder / "vonly"
    src = folder / "checkpoint"
    dest.mkdir(exist_ok=True)
    plan = json.loads((src / "allocation.json").read_text())
    plan["key_bits"] = [16] * len(plan["plan"])
    (dest / "allocation.json").write_text(json.dumps(plan, indent=2))
    shutil.copyfile(src / "codec.safetensors", dest / "codec.safetensors")


if __name__ == "__main__":
    make_control(Path(sys.argv[1]))
