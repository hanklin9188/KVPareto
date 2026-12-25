from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from phase2 import policies as p
from phase2 import report, run, worker
from unified.layouts import plan


class PhaseTwo(TestCase):
    def test_crossing(self):
        fast = [[2, 0.01]]
        slow = [[1, 0.02]]
        self.assertEqual(p.crossing(slow, fast), 101)
        self.assertIsNone(p.crossing(fast, slow))
        d = p.select(
            {
                "A": {"guard": True, "curve": slow},
                "B": {"guard": True, "curve": fast},
                "bad": {"guard": False, "curve": [[0, 0.001]]},
            }
        )
        self.assertEqual(d["two"]["route"]["32"], "A")
        self.assertEqual(d["two"]["route"]["512"], "B")
        self.assertNotIn("bad", d["two"]["route"].values())
        self.assertEqual(d["two"]["bound"], 0)
        self.assertGreater(d["one"]["bound"], 0)

    def test_robust_matches_enumeration(self):
        curves = {
            "a": [[0.8, 0.032], [0.9, 0.035]],
            "b": [[1.8, 0.01], [2, 0.009]],
            "c": [[2.2, 0.005], [2.7, 0.006]],
        }
        for k in (1, 2):

            def worst(n, l):
                return max(
                    costs[list(curves).index(n)] / min(costs) - 1
                    for costs in product(
                        *[[a + (l - 1) * b for a, b in v] for v in curves.values()]
                    )
                )

            best = min(
                max(min(worst(n, l) for n in s) for l in p.LENGTHS)
                for s in combinations(curves, k)
            )
            sol = p.portfolio(curves, k)
            self.assertAlmostEqual(sol["bound"], best)
            self.assertLessEqual(len(set(sol["route"].values())), k)
            self.assertAlmostEqual(
                max(worst(n, int(l)) for l, n in sol["route"].items()), best
            )
        self.assertEqual(p.portfolio({"a": curves["a"]}, 1)["bound"], 0)

    def test_guard(self):
        sample = {
            "runs": [{"times": [[0.1]], "seconds": 1}],
            "peak_mib": 4000,
            "quality": [
                {"robust_pct": 0, "robust_kl": 0, "lost": 0},
                {"robust_pct": 0, "robust_kl": 0.00195, "lost": 0},
            ],
        }
        self.assertTrue(p.summarize(sample)["pass"])
        self.assertFalse(p.summarize(sample)["guard"])
        sample["quality"][1]["lost"] = 1
        self.assertFalse(p.summarize(sample)["pass"])

    def test_mock_suite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = root / "jobs"
            jobs.mkdir()
            (root / "review").mkdir()
            scores = [{"int8": 28 - i, "fp8-int8": i} for i in range(28)]
            blocks = p.families(scores)
            self.assertEqual(plan(("safei",), blocks)["mlp"].count("int8"), 7)
            for n in p.FIXED:
                plan(p.key(n), blocks)
            worker.save(
                root / "protocol.json",
                {"batches": [1], "device": "CPU fixture", "quick": True},
            )
            for split in ("validation", "test"):
                worker.save(root / f"{split}.ids", [5] * 8064)

            def fake(kind, b, name, config, split="test", interactive=False):
                if split == "test":
                    self.assertTrue((root / "frozen-1.json").exists())
                if name == "af":
                    return None
                f = jobs / f"{split}-{kind}-{name}.job"
                worker.save(
                    f,
                    {
                        "name": name,
                        "batch": b,
                        "kind": kind,
                        "interactive": False,
                        "split": split,
                    },
                )
                t = [0.5 + 0.01 * i for i in range(128)]
                r = {"times": [t], "seconds": t[-1], "sent": [0], "peak_mib": 1000}
                q = {"robust_pct": 0, "robust_kl": 0.0001, "lost": 0}
                data = (
                    {
                        "peak_mib": 1000,
                        "inputs": worker.digest([5] * 8064),
                        "runs": [r],
                        "quality": [q, q],
                        "manifest": {},
                        "curve": [[0.5, 0.01]],
                    }
                    if kind == "fixed"
                    else {"lengths": {str(l): [l * 0.01 + 0.49] for l in p.LENGTHS}}
                )
                worker.save(f.with_suffix(".done"), data)
                return data

            with (
                patch.multiple(run, OUT=root, JOBS=jobs, QUICK=True, job=fake),
                patch.object(report, "OUT", root),
            ):
                run.study(1, blocks)
                run.study(1, blocks)
                self.assertIn("7,168", (root / "review/index.html").read_text())
                self.assertTrue((root / "review/b1-routes.csv").exists())

    def test_dispatch(self):
        from nanovllm.utils.context import reset_context, set_context

        from phase2.precision import Switch

        m = Switch(torch.nn.Identity(), torch.nn.ReLU())
        x = torch.tensor([-1.0])
        set_context(True)
        try:
            self.assertEqual(m(x).item(), -1)
        finally:
            reset_context()
        self.assertEqual(m(x).item(), 0)

    def test_prefix_dilution(self):
        record = {
            "peak_mib": 100,
            "runs": [{"seconds": 2, "times": [[1]]}],
            "quality": [
                {
                    "robust_pct": 0,
                    "robust_kl": 0.001,
                    "lost": 0,
                    "prefixes": {
                        "32": {"robust_pct": 0, "robust_kl": 0.001},
                        "128": {"robust_pct": 0, "robust_kl": 0.003},
                        "512": {"robust_pct": 0, "robust_kl": 0.001},
                    },
                }
            ],
        }
        scores = p.summarize(record)
        self.assertTrue(scores["guard"])
        self.assertTrue(scores["allowed"]["32"])
        self.assertFalse(scores["allowed"]["512"])
        result = p.select(
            {
                "fast": dict(scores, curve=[[1, 0.005]]),
                "safe": {"guard": True, "curve": [[1, 0.01]]},
            }
        )
        self.assertEqual(result["prefix"]["route"]["512"], "safe")
        self.assertEqual(result["two"]["route"]["512"], "fast")

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp8_graph(self):
        from phase2.precision import FP8, encode

        x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        f = FP8(torch.randn(512, 256, device="cuda", dtype=x.dtype))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                f(x)
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = f(x)
        for scale in [0.0, 2.0, 0.003]:
            x.normal_().mul_(scale)
            g.replay()
            q, s = encode(x)
            expected = (q.float() @ f.q.T.float()) * s * f.scale
            self.assertLessEqual(
                (expected - y.float()).norm().item(),
                0.005 * expected.norm().item() + 1e-6,
            )
