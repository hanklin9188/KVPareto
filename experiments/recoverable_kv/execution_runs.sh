#!/usr/bin/env bash
set -eu
export PYTHONPATH="$(cd ../.. && pwd):$PWD:${PYTHONPATH:-}"
for mode in "$@"; do
 for pair in 4:4 8:4 12:2 16:2 20:2 24:2;do
    b=${pair%:*}
    w=${pair#*:}
    file="$OUT/${mode}_${b}_${w}/run.json"
    if [[ ! -e $file ]];then
        "${GPU:-python}" execution_bench.py "$mode" "$b" "$w"
    fi
    if grep -q capacity_error "$file" && [[ $w == 2 ]];then break;fi
 done
done
