"""Read backing storage and allocator counters inside the GPU process."""

import functools
import importlib.machinery
import json
import os
import sys
import threading
import time
from pathlib import Path

folder = Path(os.environ["RESIDENCY_DIR"])
arm = os.environ["RESIDENCY_ARM"]
peak = (0, 0)
started = False


def store(name, value):
    tmp = folder / f"{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value))
    tmp.replace(folder / name)


def serve():
    import torch

    global peak
    key = None
    path = folder / "command"
    while True:
        time.sleep(0.005)
        try:
            words = path.read_text().split()
        except FileNotFoundError:
            continue
        if len(words) != 2 or words[0] == key:
            continue
        key, cmd = words
        if cmd == "reset":
            torch.cuda.reset_peak_memory_stats(0)
            peak = (0, 0)
        store(
            "reply",
            {
                "key": key,
                "peak": [
                    torch.cuda.max_memory_allocated(0),
                    torch.cuda.max_memory_reserved(0),
                ],
                "blocks": peak,
            },
        )


def publish(tensors, source, **extra):
    global started
    views = list(tensors)
    if not views or not all(t.is_cuda for t in views):
        return
    sizes = {}
    for t in views:
        storage = t.untyped_storage()
        sizes[storage.data_ptr()] = storage.nbytes()
    store(
        "kv.json",
        dict(
            source=source,
            **extra,
            storage_bytes=[extra["quota"]]
            if "quota" in extra
            else list(sizes.values()),
            tensors=len(views),
            shape=list(views[0].shape),
            dtype=str(views[0].dtype),
        ),
    )
    if not started:
        started = True
        threading.Thread(target=serve, daemon=True).start()


def hook(cls, method, after):
    original = getattr(cls, method)

    @functools.wraps(original)
    def measured(obj, *args, **kwargs):
        result = original(obj, *args, **kwargs)
        after(obj, result)
        return result

    setattr(cls, method, measured)


def vllm_alloc(m, result):
    global peak
    p = m.block_pool
    used = p.num_gpu_blocks - 1 - p.get_num_free_blocks()
    peak = max(peak, (used, p.num_gpu_blocks))


def sg_pool(m, result):
    tensors = [*m.k_buffer, *m.v_buffer]
    rows = m.size + m.page_size
    assert len(tensors) == 56 and all(t.nbytes % rows == 0 for t in tensors)
    publish(
        tensors,
        "SGLang K and V buffers",
        token_bytes=sum(t.nbytes // rows for t in tensors),
    )


def sg_alloc(m, result):
    global peak
    peak = max(peak, (m.size - m.available_size(), m.size))


def trt_alloc(m, result):
    global peak
    if not started:
        publish([m.get_unique_primary_pool()], "TensorRT-LLM primary pool")
    total = m.get_max_resource_count()
    peak = max(peak, (total - m.get_num_free_blocks(), total))


last_pool = None


def trt_v2_alloc(m, result):
    global peak
    stats = m.get_kv_cache_stats()
    global last_pool
    signature = (id(m), stats.max_num_blocks, stats.allocated_bytes)
    if stats.max_num_blocks and signature != last_pool:
        # V2 layer views overlap in virtual address space. Only count a block once.
        views = [m.get_buffers(i) for i in m.layer_offsets]
        widths = [t[0].nbytes for t in views]
        publish(
            views,
            "TensorRT-LLM V2 GPU pool",
            quota=stats.allocated_bytes,
            block_widths=widths,
            capacity=stats.max_num_blocks,
        )
        last_pool = signature
    peak = max(peak, (stats.used_num_blocks, stats.max_num_blocks))


def patch(module):
    name = module.__name__
    if name.endswith(".gpu.model_runner"):
        hook(
            module.GPUModelRunner,
            "initialize_kv_cache",
            lambda m, r: publish(m.kv_caches, "vLLM V2 KV tensor storage"),
        )
    elif name.endswith(".gpu_model_runner"):
        hook(
            module.GPUModelRunner,
            "initialize_kv_cache_tensors",
            lambda m, r: publish(r.values(), "vLLM KV tensor storage"),
        )
    elif name.endswith(".kv_cache_manager"):
        hook(module.KVCacheManager, "allocate_slots", vllm_alloc)
    elif name.endswith(".memory_pool"):
        hook(module.MHATokenToKVPool, "__init__", sg_pool)
    elif name.endswith(".token"):
        hook(module.TokenToKVPoolAllocator, "alloc", sg_alloc)
    elif name.endswith(".paged"):
        for method in ("alloc", "alloc_extend", "alloc_decode"):
            hook(module.PagedTokenToKVPoolAllocator, method, sg_alloc)
    elif name.endswith(".kv_cache_manager_v2"):
        hook(module.KVCacheManagerV2, "prepare_resources", trt_v2_alloc)
    elif name.endswith(".resource_manager"):
        hook(module.KVCacheManager, "prepare_resources", trt_alloc)


class Observer:
    def __init__(self, targets):
        self.targets = targets

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.targets:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        execute = spec.loader.exec_module

        def load(module):
            execute(module)
            patch(module)

        spec.loader.exec_module = load
        return spec


def install():
    if arm == "sglang":
        targets = [
            "sglang.srt.mem_cache." + n
            for n in ("memory_pool", "allocator.token", "allocator.paged")
        ]
    elif arm == "trt":
        targets = [
            "tensorrt_llm._torch.pyexecutor.resource_manager",
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2",
        ]
    else:
        targets = [
            "vllm.v1.worker.gpu.model_runner",
            "vllm.v1.worker.gpu_model_runner",
            "vllm.v1.core.kv_cache_manager",
        ]
    sys.meta_path.insert(0, Observer(targets))
