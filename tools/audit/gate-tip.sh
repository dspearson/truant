#!/usr/bin/env bash
# usage: gate-tip.sh [REVISION] [NAME]
# Brings the gate work tree rv-NAME (default: int) to REVISION (default: the branch work-6)
# by a fast-forward and runs the full gate on it, with two build jobs and a cap of 10 GiB.
# Writes gates/gate-<hash>.txt in the audit directory, with the number of crash records
# before and after.
. "$(dirname "$(readlink -f "$0")")/lib.sh"
rev="${1:-work-6}"; name="${2:-int}"
git -C "$AUDIT/rv-$name" status --short | head -3
git -C "$AUDIT/rv-$name" merge --ff-only "$rev" 2>&1 | tail -1
H=$(git -C "$AUDIT/rv-$name" rev-parse --short HEAD); mkdir -p "$AUDIT/gates"; O="$AUDIT/gates/gate-$H.txt"
{
    printf 'crash records before: %s  started %s  %s\n' "$(coredumpctl list --no-pager --no-legend 2>/dev/null | wc -l)" "$(date '+%F %T')" "$(rustc --version)"
    GATE_MEM=10G CARGO_BUILD_JOBS=2 nice -n 10 bash "$here/gate.sh" "$AUDIT/rv-$name" "$MAIN/target/audit-$name" full
    echo "gate exit=$?"
    printf 'crash records after: %s  finished %s\n' "$(coredumpctl list --no-pager --no-legend 2>/dev/null | wc -l)" "$(date '+%F %T')"
} >| "$O" 2>&1
echo "$O"; cat "$O"
