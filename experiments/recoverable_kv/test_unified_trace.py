"""Launch attribution must survive nested NVTX ranges and asynchronous GPU work."""

import sqlite3
import unittest

from unified_trace import attribution


class Ranges(unittest.TestCase):
    def test_nesting_and_thread_scope(self):
        db = sqlite3.connect(":memory:")
        db.executescript("""
        create table NVTX_EVENTS(start,end,globalTid,text);
        create table CUPTI_ACTIVITY_KIND_RUNTIME(start,globalTid,correlationId);
        insert into NVTX_EVENTS values(0,100,1,'tile'),(1,99,1,'prefill'),
        (3,5,1,'pack'),(6,12,1,'decode'),(8,10,1,'output');
        insert into CUPTI_ACTIVITY_KIND_RUNTIME values(2,1,1),(3,1,2),(4,2,3),
        (5,1,4),(7,1,5),(9,1,6),(11,1,7),(13,1,8);
        """)
        with self.assertRaises(ValueError):
            attribution(db, "tile")
        for name, count in [("pack", 671), ("prefill", 47), ("output", 242)]:
            db.executemany(
                "insert into NVTX_EVENTS values(?,?,3,?)",
                [(2 * i, 2 * i + 1, name) for i in range(count)],
            )
        _, phases = attribution(db, "tile")
        self.assertEqual(
            list(phases.values()),
            [
                "prefill",
                "pack",
                "other",
                "prefill",
                "decode",
                "output",
                "decode",
                "prefill",
            ],
        )
        db.close()
