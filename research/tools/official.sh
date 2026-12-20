#!/usr/bin/env bash
# The lead's official measurement of a handed-in brain: every standard life, then the
# exam, merged into research/results/<name>.json. The builder's own result file is kept
# as <name>-builder.json and compared at the end. Only the project lead runs this (it
# runs the exam). From the repository root:
#
#     research/tools/official.sh steady                      # brain spec = result name
#     JOBS=10 research/tools/official.sh "reflex2:inner='steady'" reflex2-steady
#     CAMERA=1 research/tools/official.sh eyes               # with the camera lives: only for a
#                                                            # brain with a front end for pictures
set -euo pipefail
spec="$1"
name="${2:-$1}"
jobs="${JOBS:-12}"
results=research/results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -f "$results/$name.json" ] && [ ! -f "$results/$name-builder.json" ]; then
    cp "$results/$name.json" "$results/$name-builder.json"
fi
lives=all
if [ "${CAMERA:-0}" = 1 ]; then lives=all,camera; fi
record=()
if [ "${RECORD_FLIGHTS:-0}" = 1 ]; then record+=(--record-flights); fi
uv run -m lab.bench "$spec" --lives "$lives,exam" --jobs "$jobs" --name "$name" --resume "official-$name" "${record[@]}"
if [ -f "$results/$name-builder.json" ]; then
    PYTHONPATH=. uv run python research/tools/compare.py "$name-builder" "$name" --verify
fi
PYTHONPATH=. uv run python research/tools/show.py --seeds "$name"
