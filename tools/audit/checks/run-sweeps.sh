#!/usr/bin/env bash
# The do-nothing hook sweep over the functions of ls and sort, in the three hook modes,
# each without and with coverage. usage: run-sweeps.sh TRUANT WORKDIR      (inside capped.sh)
#
# First one line for each of the two programs that says which of its functions get a
# hook, then one line for every sweep, then one that counts. The exit status is 0 when
# every sweep ran to its end, no hooked program did something else, and the rewriter
# never went down (a hook that it refuses with a reason is counted and is no failure).
# Settings, in the environment:
#   SWEEP_MAX    at most so many functions of a program get a hook (default 600; 0: every
#                one). The ls and the sort of GNU have fewer and get a hook on every one.
#                Where the two are names of one program that is all of the coreutils
#                (Ubuntu from 25.10 on), a sweep of every function takes days;
#                sweep_funcs.py says how the functions are picked then.
#   SWEEP_SEED   the number that picks them (default: the number of the day)
#   SWEEP_MODES  the kinds of hook (default "pre post return")
#   SWEEP_BIN    the directory that has the ls and the sort (default /usr/bin)
here=$(dirname "$(readlink -f "$0")")
S="${2:?a directory for the results}"; mkdir -p "$S" && cd "$S" || exit 2
max="${SWEEP_MAX:-600}"
seed="${SWEEP_SEED:-$(($(date -u +%s) / 86400))}"
seq 1 400 | awk '{print (($1*7919)%1000), "line", $1}' >| sort.input
from="${SWEEP_BIN:-/usr/bin}"
specs=("ls|$from/ls|-la /usr/lib" "sort|$from/sort|-n -k1,1 -s $S/sort.input")
for spec in "${specs[@]}"; do
  IFS='|' read -r name bin args <<<"$spec"
  python3 -I "$here/fde_funcs.py" "$bin" >| "$name.all" &&
    python3 -I "$here/sweep_funcs.py" "$name.all" "$max" "$seed" "$bin" $args 2>&1 >| "$name.funcs" || exit 2
done
wrong=0; refused=0; died=0; unfinished=0
for mode in ${SWEEP_MODES:-pre post return}; do
  for spec in "${specs[@]}"; do
    IFS='|' read -r name bin args <<<"$spec"
    out="$S/sweep-$name-$mode.txt"
    TRUANT_BIN="$1" HOOK_MODE=$mode SWEEP_WORK="$S/runs" python3 -I "$here/sweep.py" "$bin" "$name.funcs" $args >| "$out" 2>&1
    case "$(tail -n 1 "$out")" in
      "done: "*) ;;
      *) unfinished=$((unfinished + 1)); echo "$mode $name: NOT FINISHED  | $(tail -n 1 "$out")"; continue ;;
    esac
    w=$(grep -c '^MISMATCH' "$out"); r=$(grep -c '^REWRITE-FAIL' "$out"); d=$(grep -c '^REWRITER-DIED' "$out")
    wrong=$((wrong + w)); refused=$((refused + r)); died=$((died + d))
    echo "$mode $name: MISMATCH $w  REWRITE-FAIL $r  REWRITER-DIED $d  timeouts $(grep -c 'timeout' "$out")  | $(tail -n 1 "$out")"
  done
done
echo "$wrong hooked programs do something else, $refused hooks refused, $died times the rewriter went down, $unfinished sweeps not finished"
[ "$wrong" = 0 ] && [ "$died" = 0 ] && [ "$unfinished" = 0 ]
