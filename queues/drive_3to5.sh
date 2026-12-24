#!/usr/bin/env bash
# Fases 3-5 del Runbook encadenadas. Se detiene ante cualquier error o ALERT para que decida el usuario.
set -u
cd /home/lfrachelle/jazz-looped
P=".venv/bin/python -I"
log(){ echo "drive: $(date '+%F %T') $*"; }
stop(){ log "STOP: $*"; touch queues/DRIVE_STOPPED; exit 1; }
q(){ log "queue $1"; $P scripts/run_queue.py queues/$1.txt || stop "run_queue $1 exit $?"; }
alerts(){ ls runs/*/ALERT* queues/*.ALERT* 2>/dev/null | grep -q . && stop "ALERT files: $(ls runs/*/ALERT* queues/*.ALERT* 2>/dev/null | tr '\n' ' ')"; true; }
rm -f queues/DRIVE_STOPPED queues/DRIVE_DONE
# Fase 3: barrido
[ -f results/lr_choice.json ] || {
  $P scripts/make_configs.py --phase sweep || stop "make_configs sweep"; q sweep
  for i in 1 2 3 4 5 6; do
    $P scripts/select_lr.py; rc=$?
    case $rc in
      0) break;;
      2) $P scripts/make_configs.py --phase sweep_ext || stop "make_configs sweep_ext"; q sweep_ext;;
      5) $P scripts/make_configs.py --phase sweep_planb || stop "make_configs sweep_planb"; q sweep_planb;;
      *) stop "select_lr exit $rc";;
    esac
  done
  [ -f results/lr_choice.json ] || stop "select_lr did not converge"
  $P scripts/cleanup.py --phase 3 || stop "cleanup 3"
}
log "phase 3 done: $(cat results/lr_choice.json)"
# Fase 4: PRE
$P scripts/make_configs.py --phase pre || stop "make_configs pre"; q pre
alerts
$P scripts/aggregate.py --phase pre || stop "aggregate pre"
log "phase 4 done"
# Fase 5: FT / SCR
$P scripts/make_configs.py --phase ft || stop "make_configs ft"; q ft; alerts
$P scripts/select_ft.py --regime ft || stop "select_ft ft"
$P scripts/cleanup.py --phase 5 || stop "cleanup 5"
$P scripts/make_configs.py --phase ft_seeds || stop "make_configs ft_seeds"; q ft_seeds; alerts
$P scripts/make_configs.py --phase scr || stop "make_configs scr"; q scr; alerts
$P scripts/select_ft.py --regime scr || stop "select_ft scr"
$P scripts/cleanup.py --phase 5 || stop "cleanup 5b"
$P scripts/make_configs.py --phase scr_seeds || stop "make_configs scr_seeds"; q scr_seeds; alerts
log "phase 5 done"; touch queues/DRIVE_DONE
