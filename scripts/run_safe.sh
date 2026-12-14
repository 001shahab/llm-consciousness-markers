#!/bin/bash
# Run ONE heavy job at a time with MPS memory caps. Usage: scripts/run_safe.sh <logname> <python args...>
cd "$(dirname "$0")/.."
if pgrep -f "scripts/(train_build|run_battery|s0_baseline|feasibility)" >/dev/null; then echo "another heavy job is running; refusing"; exit 2; fi
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 LCM_MEM_LIMIT_GB=21
LOG=logs/$1.log; shift
nohup .venv/bin/python "$@" >> "$LOG" 2>&1 &
echo "started pid $! -> $LOG"
