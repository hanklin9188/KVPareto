"""Specialize the 17 ungrouped QC31 K8/V8 layers before graph capture."""

from nanovllm.recoverable import serving
from nanovllm.recoverable.stream import StreamWindow

MODES = {
    "rope": (True, 0),
    "scaled": (False, 1),
    "int8": (False, 2),
    "joint": (True, 2),
    "scaled_rope": (True, 1),
}


def configure(mode):
    fusion, dot = MODES[mode]
    original = serving.allocate

    def allocate(runner):
        original(runner)
        count = 0
        for m in runner.model.modules():
            window = getattr(m, "window", None)
            if type(window) is not StreamWindow:
                continue
            c = window.reader.cache
            if (c.key_bits, c.bits) != (8, 8):
                raise ValueError("Expected K8/V8")
            window.reader.compute_mode = dot
            window.fuse_rope = fusion
            count += 1
        if count != 17:
            raise ValueError("Expected QC31 full-width layers")

    serving.allocate = allocate
