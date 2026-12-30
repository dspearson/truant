#!/usr/bin/env bash
# usage: nightly.sh TRUANT [WORKDIR]
#
# The checks on real programs as one command: every one rewrites programs of this machine
# with the release build TRUANT and compares what they do with what the originals do. One
# line for every check (PASS, FAIL, or SKIP when what it needs is not installed), and an
# exit status of 1 when one failed. The details of each check are in WORKDIR (default: a
# directory `nightly` under the audit directory).
#
# Run it inside capped.sh on a desktop: a rewritten program that crashes is then no crash
# report, and one that runs away is killed alone. Settings, all in the environment:
#   NIGHTLY_BULK     how many programs of /usr/bin the bulk check rewrites and starts with
#                    --version and --help (default 250; 0 leaves the check out, which is
#                    right wherever starting any program of /usr/bin is not harmless).
#                    BULK_BIN names another directory than /usr/bin.
#   NIGHTLY_TIMEOUT  seconds one run of a runtime may take (default 300)
#   NIGHTLY_SEEDS    "FIRST COUNT": the programs that the differential check makes at
#                    random (default: 50 from a number of the day on, others every night)
#   NIGHTLY_ONLY     names of the checks to run, separated by spaces (default: all)
#   SWEEP_MAX, SWEEP_SEED, SWEEP_MODES: how many functions the hook sweeps take of a
#                    program, which, and in which kinds of hook (checks/run-sweeps.sh)
here=$(dirname "$(readlink -f "$0")")
. "$here/lib.sh"
T=$(readlink -f "${1:?the release build of truant}")
W="${2:-$AUDIT/nightly}"
mkdir -p "$W/home" && W=$(readlink -f "$W") || exit 2
limit="${NIGHTLY_TIMEOUT:-300}"
failed=0

# A home of its own, and nothing that reports to anyone.
export HOME="$W/home" DO_NOT_TRACK=1 BUN_ENABLE_CRASH_REPORTING=0 NO_COLOR=1

wanted() { [ -z "${NIGHTLY_ONLY:-}" ] || [[ " $NIGHTLY_ONLY " == *" $1 "* ]]; }
say() { printf '%-5s %-10s %s\n' "$1" "$2" "$3"; [ "$1" = FAIL ] && failed=1; return 0; }

# One run of a program: everything it prints, and how it ended.
run() { timeout "$limit" "$@" 2>&1; echo "[exit $?]"; }

# same NAME DIR: the two runs that a check left in DIR are compared. A program that does
# not get through its script as it is installed fails alike after the rewrite; that
# shows nothing, and is no pass.
same() {
    if [ "$(tail -n 1 "$2/original.txt")" != "[exit 0]" ]; then
        say FAIL "$1" "the original does not get through its script ($(tail -n 2 "$2/original.txt" | tr '\n' ' ' | cut -c1-90)), so nothing is compared: see $2/original.txt"
    elif cmp -s "$2/original.txt" "$2/rewritten.txt"; then
        say PASS "$1" "the same output ($(tail -n 2 "$2/rewritten.txt" | tr '\n' ' ' | cut -c1-90))"
    else
        say FAIL "$1" "the rewritten one does something else: diff $2/original.txt $2/rewritten.txt"
    fi
}

# library NAME PROGRAM PATTERN ARGUMENTS...: the library of PROGRAM whose name matches
# PATTERN is rewritten, and PROGRAM ARGUMENTS runs with the installed and with the
# rewritten library. A program that has no such library is rewritten itself.
library() {
    local name="$1" tool="$2" pattern="$3" program lib dir="$W/$1"; shift 3
    wanted "$name" || return 0
    program=$(command -v "$tool") || { say SKIP "$name" "$tool is not installed"; return 0; }
    mkdir -p "$dir"
    lib=$(ldd "$program" 2>/dev/null | awk -v p="$pattern" '$1 ~ p && $3 ~ /^\// {print $3; exit}')
    run "$program" "$@" > "$dir/original.txt"
    if [ -n "$lib" ]; then
        "$T" "$lib" -o "$dir/$(basename "$lib")" > "$dir/rewrite.txt" 2>&1 ||
            { say FAIL "$name" "$lib is not rewritten: see $dir/rewrite.txt"; return 0; }
        LD_LIBRARY_PATH="$dir" run "$program" "$@" > "$dir/rewritten.txt"
    else
        "$T" "$program" -o "$dir/$(basename "$program")" > "$dir/rewrite.txt" 2>&1 ||
            { say FAIL "$name" "$program is not rewritten: see $dir/rewrite.txt"; return 0; }
        run "$dir/$(basename "$program")" "$@" > "$dir/rewritten.txt"
    fi
    same "$name" "$dir"
}

if wanted workloads; then
    python3 -I "$here/checks/workloads.py" "$T" "$W/workloads" > "$W/workloads.txt" 2>&1
    last=$(tail -n 1 "$W/workloads.txt")
    case "$last" in
        *", 0 problems") say PASS workloads "$last" ;;
        *) say FAIL workloads "$last: see $W/workloads.txt" ;;
    esac
fi

if wanted bulk && [ "${NIGHTLY_BULK:-250}" != 0 ]; then
    BULK_OUT="$W/bulk" python3 -I "$here/checks/bulk.py" "$T" "${NIGHTLY_BULK:-250}" > "$W/bulk.txt" 2>&1
    last=$(tail -n 1 "$W/bulk.txt")
    # A program that is as it should be is counted and has no line: OK, SKIP, and UNSTABLE
    # for one that does not print the same every time.
    if [ "${last%%:*}" = "0 binaries" ]; then
        say SKIP bulk "no program for x86-64 in ${BULK_BIN:-/usr/bin}"
    elif grep -qvE "^[0-9]+ binaries: " "$W/bulk.txt"; then
        say FAIL bulk "$last: see $W/bulk.txt"
    else
        say PASS bulk "$last"
    fi
fi

# A hook that does nothing in the functions of ls and of sort, one function at a time:
# checks/run-sweeps.sh, which says in its first two lines which functions it took (all of
# them, or SWEEP_MAX of a program that has more: others every night, from SWEEP_SEED).
if wanted sweeps; then
    if bash "$here/checks/run-sweeps.sh" "$T" "$W/sweeps" > "$W/sweeps.txt" 2>&1; then
        say PASS sweeps "$(grep -E '^(ls|sort): a hook on ' "$W/sweeps.txt" | paste -sd ';' | sed 's/;/; /g'); ${SWEEP_MODES:-pre post return}: $(tail -n 1 "$W/sweeps.txt")"
    else
        say FAIL sweeps "$(tail -n 1 "$W/sweeps.txt"): see $W/sweeps.txt"
    fi
fi

# Programs made at random, each built several ways, rewritten and compared with the
# original: checks/differential.py. They are other programs every night; the line says
# from which seed on, and with that the same programs are made again.
if wanted differential; then
    if command -v gcc > /dev/null; then
        read -r first count <<< "${NIGHTLY_SEEDS:-$(($(date -u +%s) / 86400 * 1000)) 50}"
        DIFF_OUT="$W/differential" python3 -I "$here/checks/differential.py" "$T" "$first" "$count" 4 \
            > "$W/differential.txt" 2>&1
        status=$?
        last=$(tail -n 1 "$W/differential.txt")
        if [ "$status" = 0 ]; then
            say PASS differential "$count programs made at random, seeds from $first on: $last"
        else
            say FAIL differential "seeds $first to $((first + count - 1)): $last: see $W/differential.txt"
        fi
    else
        say SKIP differential "gcc is not installed"
    fi
fi

library node node '^libnode' "$here/checks/runtimes/t.js"
library bun bun '^$' "$here/checks/runtimes/t.js"
library ruby ruby '^libruby' "$here/checks/runtimes/t.rb"
library luajit luajit '^libluajit' "$here/checks/runtimes/t.lua"

# The runtime of SBCL is the program; the Lisp it runs is in a core file beside the
# original, which a copy has to be told about.
if wanted sbcl; then
    if sbcl=$(command -v sbcl); then
        core=$("$sbcl" --noinform --non-interactive --no-sysinit --no-userinit \
            --eval '(progn (princ sb-ext:*core-pathname*) (terpri))' 2>/dev/null | tail -n 1)
        lisp=(--core "$core" --noinform --non-interactive --no-sysinit --no-userinit --load "$here/checks/runtimes/t.lisp")
        mkdir -p "$W/sbcl"
        run "$sbcl" "${lisp[@]}" > "$W/sbcl/original.txt"
        if "$T" "$sbcl" -o "$W/sbcl/sbcl" > "$W/sbcl/rewrite.txt" 2>&1; then
            run "$W/sbcl/sbcl" "${lisp[@]}" > "$W/sbcl/rewritten.txt"
            same sbcl "$W/sbcl"
        else
            say FAIL sbcl "$sbcl is not rewritten: see $W/sbcl/rewrite.txt"
        fi
    else
        say SKIP sbcl "sbcl is not installed"
    fi
fi

exit $failed
