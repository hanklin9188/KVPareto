"""Run the actual scheduler without GPU work, including the last partial batch."""

import unittest
from types import SimpleNamespace

from nanovllm import SamplingParams
from nanovllm.engine.sequence import Sequence

from interleave import PLANS, B, Interleaved, P, T
from interleave_report import choose, metrics


class ScheduleTests(unittest.TestCase):
    def make(self, name):
        scheduler = Interleaved(
            SimpleNamespace(
                max_num_seqs=B,
                max_num_batched_tokens=P * 2,
                eos=-1,
                kvcache_block_size=256,
                num_kvcache_blocks=B * 32,
                metric_stream=True,
            ),
            name,
        )
        seqs = [
            Sequence([10] * P, SamplingParams(max_tokens=T, ignore_eos=True))
            for _ in range(B)
        ]
        for s in seqs:
            scheduler.add(s)
        return scheduler, seqs

    def test_slots_and_progress(self):
        for name, (width, every, chunk) in PLANS.items():
            sched, seqs = self.make(name)
            slots = {}
            pre = dec = 0
            while not sched.is_finished():
                batch, prefill = sched.schedule()
                self.assertTrue(batch)
                if prefill:
                    pre += 1
                    self.assertEqual(len(batch), width)
                    self.assertTrue(all(s.num_scheduled_tokens == chunk for s in batch))
                else:
                    dec += 1
                    self.assertTrue(all(s.num_cached_tokens >= P for s in batch))
                for s in batch:
                    self.assertEqual(
                        slots.setdefault(s.seq_id, s.metric_slot), s.metric_slot
                    )
                sched.postprocess(batch, [1] * len(batch), prefill)
                self.assertLess(pre + dec, 600)
            self.assertEqual(pre, B // width * (P // chunk))
            self.assertEqual(dec, T - 1 + ((pre - P // chunk) // every if every else 0))
            self.assertTrue(all(s.num_completion_tokens == T for s in seqs))
            self.assertFalse(sched.block_manager.used_block_ids)

    def test_latency(self):
        rows = {
            "a": {"tps": 400, "worst_gap": 300, "worst_ttft": 4300},
            "b": {"tps": 370, "worst_gap": 90, "worst_ttft": 6000},
        }
        self.assertEqual(choose(rows, 100, 6000), "b")
        self.assertIsNone(choose(rows, 100, 1500))
        with self.assertRaises(ValueError):
            metrics({"times_ms": [[1] * T] * B, "seconds": 1, "peak": 0})

    def test_traces(self):
        import json

        from interleave_report import ROOT, summarize

        rows = summarize(ROOT)
        self.assertEqual(rows, json.loads((ROOT / "summary.json").read_text()))
        self.assertEqual(choose(rows, 100, 7000), "quarter")
        self.assertIsNone(choose(rows, 100, 1500))
        self.assertEqual(choose(rows, 400, 4500), "wave")
        self.assertEqual(rows["quarter"]["interactive_100"], 5)
