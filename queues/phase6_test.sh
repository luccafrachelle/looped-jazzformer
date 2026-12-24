#!/usr/bin/env bash
# Phase 6 on test, once, after the prereg commit (runbook row 6). Each finished step leaves a mark in
# queues/f6_marks/, so a restart continues where it stopped and never repeats a finished step.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; M=queues/f6_marks; L=queues/f6_logs; mkdir -p "$M" "$L"
rm -f queues/F6_STOPPED
say() { echo "phase6: $(date '+%F %T') $*"; }
stop() { say "STOPPED: $*"; touch queues/F6_STOPPED; exit 1; }
step() { local n=$1; shift
  [ -e "$M/$n" ] && { say "$n: already done"; return; }
  say "$n: start"; "$@" > "$L/$n.log" 2>&1 </dev/null || stop "$n (see $L/$n.log)"; touch "$M/$n"; say "$n: ok"; }

git diff --quiet HEAD -- results/prereg.md results/prereg.sha256 results/test_runs.txt src scripts configs || stop "uncommitted changes"
git ls-files --error-unmatch results/prereg.md results/prereg.sha256 >/dev/null 2>&1 || stop "prereg not committed"
(cd results && sha256sum -c --quiet prereg.sha256) || stop "prereg sha256"
RSTAR=$($PY -c 'import json;print(json.load(open("results/rstar.json"))["rstar"])') || stop "rstar"
LRS=1,2,3,4,5,6,8,12,16,24
case ",$LRS," in *",$RSTAR,"*) ;; *) LRS=$LRS,$RSTAR ;; esac

step prompts $PY scripts/make_prompts.py --split test
while read -r dir splits rest; do
  case "$dir" in \#*|"") continue ;; esac
  name=$(sed -E 's/.* ([^ ]+)\)$/\1/' <<<"$rest")
  for sp in ${splits//,/ }; do
    extra=()
    if [ "$sp" = test ]; then case "$name" in
      ft_G20_s0) extra=(--per-token) ;;
      ft_Lr_s*)  extra=(--r "$LRS") ;;
      ft_L4_s0)  extra=(--r 2,3,4,5,6,8) ;;
    esac; fi
    step "eval_${name}_$sp" $PY scripts/evaluate.py --run "$dir" --split "$sp" "${extra[@]}"
  done
done < results/test_runs.txt
step h5 $PY scripts/exit_analysis.py --run runs/ft_Lr_s0 --split test --seeds 0,1,2
gen() { local sys=$1 run=$2; shift 2
  step "gen_$sys" $PY scripts/generate.py --run "runs/$run" --prompts data/prompts/test_prompts.npz --out "results/gen/$sys" "$@"
  step "met_$sys" $PY scripts/music_metrics.py --gen "results/gen/$sys" --real data/prompts/test_prompts.npz; }
gen G8 ft_G8_s0; gen G20 ft_G20_s0; gen L4 ft_L4_s0
gen Lr_r1 ft_Lr_s0 --r 1; gen Lr_r4 ft_Lr_s0 --r 4
[ "$RSTAR" = 4 ] || gen Lr_rstar ft_Lr_s0 --r "$RSTAR"
step adaptive $PY scripts/adaptive_decode.py --run runs/ft_Lr_s0
step final $PY scripts/aggregate.py --phase final
touch queues/F6_DONE; say done
