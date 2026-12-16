"""Export a solver result as a JSON serving plan."""

import json
import sys
from pathlib import Path


def export(dest, allocation):
    data = json.loads(allocation.read_text())
    plan = {k: data[k] for k in ("plan", "key_bits", "value_bits", "delay_pages")}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "allocation.json").write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
