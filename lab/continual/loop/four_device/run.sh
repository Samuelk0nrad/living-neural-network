#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
now=$(date +%s)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CKPT=/opt/ml/checkpoints
mkdir -p "$CKPT"
# A restart can reuse the remaining time but never starts a new four-hour allowance.
if [ ! -e "$CKPT/epoch" ]; then
    for prior in progress.json summary.json train score failures epoch.part; do
        if [ -e "$CKPT/$prior" ]; then
            echo "Refusing to reset the clock on a restored run" >&2
            exit 1
        fi
    done
    printf '%s\n' "$now" > "$CKPT/epoch.part"
    mv "$CKPT/epoch.part" "$CKPT/epoch"
fi
start=$(cat "$CKPT/epoch")
[[ "$start" =~ ^[0-9]{10}$ ]]
test "$start" -le "$now"
export RUN_START="$start"
export RUN_DEADLINE=$((start+13780))
if [ "$now" -ge $((start+12900)) ]; then
    echo "No time remains for new work."
    exit 0
fi
if [ "${1:-}" != --bounded ]; then
    budget=$((RUN_DEADLINE-$(date +%s)))
    test "$budget" -gt 30
    exec timeout --signal=TERM --kill-after=5s "${budget}s" bash run.sh --bounded
fi
nvidia-smi
gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader)
if [ "$(grep -cw 'L4' <<< "$gpus")" -ne 4 ] || [ "$(wc -l <<< "$gpus")" -ne 4 ]; then
    echo "Expected exactly four L4 accelerators" >&2
    exit 1
fi
python -B -c 'import sys; print("Image Python", sys.version); assert sys.version_info[:2]==(3,13)'
sha256sum --quiet -c SHA256SUMS
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
unset PYTHONPATH PYTHONHOME
python -m venv "$build/py"
py=$build/py/bin/python
# The base image includes an older torch. Use the same binaries as the desktop.
timeout --foreground --kill-after=10s 640s "$py" -m pip --isolated install --disable-pip-version-check --only-binary=:all: --no-cache-dir --retries 2 --timeout 100 --progress-bar off -r requirements.txt
echo "Installation seconds $(( $(date +%s) - now ))"
# Drop bundled toolkit paths. Keep only the host's driver directory when needed.
driver_dir=$(python -B - <<'PY'
import os
for val in os.getenv("LD_LIBRARY_PATH","").split(":"):
    if val.startswith("/usr/local/nvidia/") and os.path.exists(os.path.join(val,"libcuda.so.1")):
        print(val)
        break
PY
)
unset LD_LIBRARY_PATH
if [ -n "$driver_dir" ]; then export LD_LIBRARY_PATH="$driver_dir"; fi
export INSTALL_SECONDS=$(($(date +%s)-now))
budget=$((RUN_DEADLINE-$(date +%s)))
test "$budget" -gt 30
"$py" -u -B queue_four.py
