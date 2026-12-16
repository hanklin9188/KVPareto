"""Quality pass only. Save the distribution before forcing each reference token."""

import os
from pathlib import Path

VOCAB = 128256


def teacher(logits):
    import numpy as np

    folder = Path(os.environ["FLAG_TEACHER"])
    path = folder / "scores.bin"
    if not (folder / "targets.bin").exists():
        return logits
    assert logits.numel() == VOCAB, logits.shape
    i = path.stat().st_size // (VOCAB * 4) if path.exists() else 0
    token = int(
        np.fromfile(folder / "targets.bin", dtype=np.int32, count=1, offset=i * 4)[0]
    )
    scores = logits.detach().reshape(-1).float().cpu().numpy()
    with path.open("ab") as f:
        scores.tofile(f)
    logits.fill_(float("-inf"))
    logits[..., token] = 0
    return logits


if os.getenv("FLAG_ENGINE") in ("vllm", "fp8"):
    from vllm.v1.sample.logits_processor.interface import LogitsProcessor

    class VTeacher(LogitsProcessor):
        def __init__(self, vllm_config, device, is_pin_memory):
            pass

        def apply(self, logits):
            return teacher(logits)

        def is_argmax_invariant(self):
            return False

        def update_state(self, batch_update):
            pass


if os.getenv("FLAG_ENGINE") == "sglang":
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

    class STeacher(CustomLogitProcessor):
        def __call__(self, logits, custom_param_list=None):
            return teacher(logits)


class TRTTeacher:
    def __call__(self, req_id, logits, token_ids, stream_ptr, client_id):
        teacher(logits)
