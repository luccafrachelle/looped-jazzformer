#!/usr/bin/env bash
# Enmienda SCR-32 (PLAN §7.5): 6 corridas desde cero hasta 32 épocas. Se detiene ante error o ALERT.
set -u
cd /home/lfrachelle/jazz-looped
rm -f queues/SCR32_DONE queues/SCR32_STOPPED
if .venv/bin/python -I scripts/run_queue.py queues/scr32.txt && ! ls runs/scr32_*/ALERT* queues/scr32*.ALERT* >/dev/null 2>&1; then
  touch queues/SCR32_DONE; echo "drive: $(date '+%F %T') scr32 done"
else
  touch queues/SCR32_STOPPED; echo "drive: $(date '+%F %T') STOP scr32"
fi
