#!/usr/bin/env bash
# usage: blocks2.sh OLD NEW FILE...   block counts of two builds (--dry-run), side by side
old="$1"; new="$2"; shift 2
for f in "$@"; do
    a=$("$old" --dry-run "$f" 2>&1 | sed -n 's/^run: \([0-9]*\) basic blocks detected.*/\1/p')
    b=$("$new" --dry-run "$f" 2>&1 | sed -n 's/^run: \([0-9]*\) basic blocks detected.*/\1/p')
    printf '%s\told=%s new=%s diff=%s\n' "$f" "$a" "$b" "$((a - b))"
done
