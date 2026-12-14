#!/usr/bin/env bash
# The do-nothing hook sweep over every function of ls and sort, in the three hook modes,
# each without and with coverage. usage: run-sweeps.sh TRUANT WORKDIR      (inside capped.sh)
here=$(dirname "$(readlink -f "$0")")
S="${2:?a directory for the results}"; mkdir -p "$S" && cd "$S" || exit 2
python3 -I "$here/fde_funcs.py" /usr/bin/ls >| ls.funcs
python3 -I "$here/fde_funcs.py" /usr/bin/sort >| sort.funcs
seq 1 400 | awk '{print (($1*7919)%1000), "line", $1}' >| sort.input
for mode in pre post return; do
  for spec in "ls|/usr/bin/ls|ls.funcs|-la /usr/lib" "sort|/usr/bin/sort|sort.funcs|-n -k1,1 -s $S/sort.input"; do
    IFS='|' read -r name bin funcs args <<<"$spec"
    out="$S/sweep-$name-$mode.txt"
    TRUANT_BIN="$1" HOOK_MODE=$mode SWEEP_WORK="$S/runs" python3 -I "$here/sweep.py" "$bin" "$funcs" $args >| "$out" 2>&1
    echo "$mode $name: MISMATCH $(grep -c '^MISMATCH' "$out")  REWRITE-FAIL $(grep -c '^REWRITE-FAIL' "$out")  timeouts $(grep -c 'timeout' "$out")  | $(tail -1 "$out")"
  done
done
