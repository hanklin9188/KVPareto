"""Download pinned public test data to local scratch, checking existing files too."""

import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

import requests


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def fetch(folder, name, source):
    path = folder / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        with requests.get(source["url"], stream=True, timeout=90) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(1048576):
                    f.write(chunk)
        if digest(tmp) != source["sha256"]:
            raise ValueError(f"Bad download for {name}")
        tmp.rename(path)
    if digest(path) != source["sha256"]:
        raise ValueError(f"Wrong cached version of {name}")
    print(name, path.stat().st_size)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    sources = json.loads(
        (Path(__file__).parent / "results/mixed/sources.json").read_text()
    )
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(fetch, folder, name, source) for name, source in sources.items()
        ]
        for job in jobs:
            job.result()
