"""Check the published Nsight extracts against the original serving runs."""

import json
import unittest
from collections import Counter

from llama_trace import ARMS, ROOT, summarize


class LlamaProfile(unittest.TestCase):
    def test_traces(self):
        data = {}
        for arm in ARMS:
            trace = data[arm] = json.loads((ROOT / f"{arm}.json").read_text())
            run = json.loads(
                (ROOT.parent / "llama_qc" / f"llama_{arm}.json").read_text()
            )
            for key in ("revision", "inputs", "arm"):
                self.assertEqual(trace[key], run[key])
            self.assertEqual(trace["outputs"], run["runs"]["fixed"][0]["hash"])
            counts = Counter(s["active"] for s in trace["samples"])
            self.assertEqual(
                counts, {4: 127} if arm == "dense" else {1: 8, 2: 8, 3: 8, 4: 115}
            )
            for s in trace["samples"]:
                self.assertEqual(len(s["layer_ns"]), 28)
                self.assertEqual(
                    sum(s["layer_ns"]),
                    sum(v for k, v in s["ns"].items() if k.startswith("read")),
                )
        self.assertEqual(
            json.loads(json.dumps(summarize(data))),
            json.loads((ROOT / "summary.json").read_text()),
        )
