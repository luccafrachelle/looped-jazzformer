#!/usr/bin/env bash
# Espera a que termine el preentrenamiento (Fase 4) y genera 5 muestras por brazo en CPU,
# para no competir por memoria de GPU con la Fase 5. No toca runs/ ni el driver.
set -u
cd /home/lfrachelle/jazz-looped
log(){ echo "gen: $(date '+%F %T') $*"; }
until [ -f runs/pre_G8s1/DONE ] || [ -f queues/DRIVE_STOPPED ]; do sleep 600; done
for arm in G8 L4 G20 Lr; do
  run=runs/pre_$arm
  [ -f $run/DONE ] || { log "skip $arm (sin DONE)"; continue; }
  [ -f results/gen/pre_$arm/stats.json ] && { log "skip $arm (ya generado)"; continue; }
  log "generando $arm"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
    .venv/bin/python -I scripts/generate.py --run $run --prompts data/prompts/val_prompts.npz \
    --out results/gen/pre_$arm --ckpt final --samples 1 || log "fallo $arm"
done
touch queues/GEN_DONE
log "listo"
