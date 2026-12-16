"""Stream a QC7 cohort with the measured graph policy selected offline."""

from pathlib import Path
from tempfile import TemporaryDirectory

from active_graph import Active
from active_report import ROOT, report
from execution_bench import setup
from unified_engine import B
from unified_serve import UnifiedQC7


class ActiveQC7(UnifiedQC7):
    def __init__(self, measurements=ROOT):
        self.root = Path(measurements)
        selected = report(self.root)["selected"]
        if selected is None:
            raise ValueError("No measured graph schedule met all limits")
        self.mode, self.name = selected.split("_")
        with TemporaryDirectory() as tmp:
            self.engine = setup("qc7", B, 2, Path(tmp))
        self.runner = Active(self.engine, modes=[self.mode])
        self.runner.mode = self.mode
        self.busy = False
