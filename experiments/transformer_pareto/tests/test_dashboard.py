import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import dashboard as d


class Dashboard(unittest.TestCase):
    def test_partial_and_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = d.TP / "results/confirm"
            with (
                patch.object(d, "OUT", root),
                patch.object(d, "REVIEW", root / "review"),
            ):
                dst = root / "validation-b1-full"
                dst.mkdir()
                shutil.copy(src / "validation/bf16.json", dst)
                d.build("partial")
                page = d.REVIEW / "index.html"
                self.assertIn("1 / 384", page.read_text())
                self.assertIn("進行中", page.read_text())
                shutil.copytree(src / "validation", dst, dirs_exist_ok=True)
                shutil.copytree(src / "test", root / "test-b1-full")
                shutil.copy(src / "selection.json", root / "selection-b1-full.json")
                d.build("snapshot")
                self.assertEqual(len(d.csvrows(d.REVIEW / "transformer.csv")), 8)
                self.assertIn("data:image/svg+xml;base64,", page.read_text())
                self.assertIn("mlp8", page.read_text())
                with self.assertRaises(RuntimeError):
                    d.build("incomplete", require_complete=True)
