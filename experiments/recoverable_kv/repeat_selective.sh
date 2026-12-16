#!/usr/bin/env bash
# Run after the first batch of quality/profile runs. Each process warms up once.
set -euo pipefail
: "${MODEL:?}" "${DATA:?}" "${OUT:?}"
for round in 2 3; do
    dest="$OUT/round$round"
    mkdir -p "$dest"
    cp -r "$OUT/compact" "$OUT/geometry.pt" "$dest/"
    modes=(select3 compact)
    if [[ "$round" == 3 ]]; then modes=(compact select3); fi
    for m in "${modes[@]}"; do
        python serve_bench.py "$MODEL" "$DATA" "$dest" "$m"
    done
done
