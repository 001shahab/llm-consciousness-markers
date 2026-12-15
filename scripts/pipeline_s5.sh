#!/bin/bash
# v1.1 extension queue (PROTOCOL_v1.1_extension.md section 8). One heavy job at a time, same memory caps as v1.0.
# Waits for the v1.0 pipeline (scripts/pipeline.sh) to finish, checks the v1.0 S-full checkpoints, then runs:
# engineering smoke (4 steps, separate tags, not analysed) -> S5/C6/C7 training -> battery -> analysis.
# NOT started automatically: launch with  nohup scripts/pipeline_s5.sh gemma > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
TAG=$1; [ -z "$TAG" ] && TAG=gemma
LOG=logs/pipeline_s5_$TAG.log
mkdir -p logs
while pgrep -f "scripts/pipeline.sh" >/dev/null || pgrep -f "scripts/(train_build|run_battery|analyze_battery|s0_baseline|feasibility)" >/dev/null; do
  sleep 300
done
if pgrep -f "scripts/(train_s5|run_s5_battery)" >/dev/null; then echo "another v1.1 heavy job is running; refusing" >> $LOG; exit 2; fi
for s in 0 1 2; do
  if [ ! -f "checkpoints/$TAG/Sfull_s$s""_final.pt" ]; then echo "[pipeline_s5] $(date) missing v1.0 Sfull_s$s; stop" >> $LOG; exit 4; fi
done
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 LCM_MEM_LIMIT_GB=21
echo "[pipeline_s5] $(date) smoke start" >> $LOG
.venv/bin/python scripts/train_s5.py --tag $TAG --smoke >> logs/s5_smoke_$TAG.log 2>&1 || { echo "[pipeline_s5] $(date) smoke train FAILED" >> $LOG; exit 5; }
.venv/bin/python scripts/run_s5_battery.py --tag $TAG --smoke --instances S0,Sfull_s0,S5_s0,C6_s0,C7_s0,S5LS4_s0 >> logs/s5_smoke_$TAG.log 2>&1 || { echo "[pipeline_s5] $(date) smoke battery FAILED" >> $LOG; exit 5; }
echo "[pipeline_s5] $(date) smoke ok; train start" >> $LOG
.venv/bin/python scripts/train_s5.py --tag $TAG >> logs/train_s5_$TAG.log 2>&1; echo "[pipeline_s5] $(date) train exit $?" >> $LOG
.venv/bin/python scripts/run_s5_battery.py --tag $TAG >> logs/battery_s5_$TAG.log 2>&1; BATT_RC=$?; echo "[pipeline_s5] $(date) battery exit $BATT_RC" >> $LOG
# DEVIATIONS_v1.1 #11: never analyse an unfinished battery. Require exit 0 and all 25 instances (json + integrity npz).
MISSING=0
for inst in S0 $(for k in Sfull C1 S5 C6 C7 S5LS4 S5LS3 S5NW; do for s in 0 1 2; do echo $k"_s"$s; done; done); do
  if [ ! -f "results/phase5_battery/$TAG/instances/$inst.json" ] || [ ! -f "results/phase5_battery/$TAG/instances/$inst""_integrity.npz" ]; then MISSING=$((MISSING+1)); fi
done
if [ "$BATT_RC" -ne 0 ] || [ "$MISSING" -ne 0 ]; then
  echo "[pipeline_s5] $(date) battery incomplete; analysis skipped (battery exit $BATT_RC, $MISSING of 25 instances missing)" >> $LOG
  exit 6
fi
.venv/bin/python scripts/analyze_s5.py --tag $TAG >> logs/analyze_s5_$TAG.log 2>&1; echo "[pipeline_s5] $(date) analyze exit $?" >> $LOG

