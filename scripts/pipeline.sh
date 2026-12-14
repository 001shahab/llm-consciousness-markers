#!/bin/bash
# Sequential Phase-3 pipeline (one heavy job at a time): train -> battery -> analysis. Each stage is resumable.
cd "$(dirname "$0")/.."
if pgrep -f "scripts/(train_build|run_battery|s0_baseline|feasibility)" >/dev/null; then echo "another heavy job is running; refusing"; exit 2; fi
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 LCM_MEM_LIMIT_GB=21
TAG=${1:-gemma}
echo "[pipeline] $(date) train start" >> logs/pipeline_$TAG.log
.venv/bin/python scripts/train_build.py --tag $TAG >> logs/train_$TAG.log 2>&1; echo "[pipeline] $(date) train exit $?" >> logs/pipeline_$TAG.log
.venv/bin/python scripts/run_battery.py --tag $TAG >> logs/battery_$TAG.log 2>&1; echo "[pipeline] $(date) battery exit $?" >> logs/pipeline_$TAG.log
.venv/bin/python scripts/analyze_battery.py --run phase3_battery --tag $TAG >> logs/analyze_$TAG.log 2>&1; echo "[pipeline] $(date) analyze exit $?" >> logs/pipeline_$TAG.log
