#!/usr/bin/env bash
# Functions for take-it-out checks: source this file from a script.
#
#   mutation NAME FILE OLD NEW -- CARGO-TEST-ARGUMENTS...
#
# Replaces OLD (which has to be in FILE exactly once) by NEW in the work tree rv-NAME
# (NAME is $MUTATE_NAME, default lead), runs
# `cargo test CARGO-TEST-ARGUMENTS` there, which has to FAIL, and puts the file back, also
# when the script is interrupted. A mutation that no test notices is reported as SURVIVED.
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib.sh"
name="${MUTATE_NAME:-lead}"
T="$AUDIT/rv-$name"; SAVED="$AUDIT/work/saved.$$"; mkdir -p "$SAVED"
export CT_MEM="${CT_MEM:-6G}"
current=""
restore() {
    [ -n "$current" ] && python3 -I -c 'import sys; open(sys.argv[1], "w").write(open(sys.argv[2]).read())' "$T/$current" "$SAVED/$(basename "$current")"
    current=""
}
trap restore EXIT
mutation() {
    local name="$1" file="$2" old="$3" new="$4"; shift 5
    current="$file"
    python3 -I - "$T/$file" "$SAVED/$(basename "$file")" "$old" "$new" <<'PY' || { echo "??? $name: THE TEXT TO CHANGE WAS NOT FOUND ONCE"; current=""; return; }
import sys
src, saved, old, new = sys.argv[1:5]
s = open(src).read()
open(saved, "w").write(s)
assert s.count(old) == 1, s.count(old)
open(src, "w").write(s.replace(old, new))
PY
    nice -n 10 "$here/ct.sh" "$name" test --no-fail-fast "$@" >| "$SAVED/log" 2>&1
    if grep -qE '^error(\[|:) ' "$SAVED/log" && ! grep -q '^test result' "$SAVED/log"; then
        echo "??? $name: DOES NOT COMPILE"; grep -E '^error' "$SAVED/log" | head -3
    elif grep -qE '^test .* FAILED$|^test result: FAILED' "$SAVED/log"; then
        echo "caught   $name"; grep -E '^test .* FAILED$' "$SAVED/log" | sed 's/^/           /' | head -6
    else
        echo "SURVIVED $name"; grep -E '^test result' "$SAVED/log" | head -3
    fi
    restore
}
