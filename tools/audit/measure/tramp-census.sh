#!/usr/bin/env bash
# usage: tramp-census.sh TRUANT LIST   (LIST: output of reppages.py)
# Runs truant --dry-run on every file of the list and says what it took for a table of
# trampolines.
truant="$1"; list="$2"
cut -f1 "$list" | grep -v '^TOTAL' | sort -u | while IFS= read -r f; do
    line=$("$truant" --dry-run "$f" 2>&1 | grep -E 'table of trampolines|^Error|error:' | sed -E 's/^[^ ]+ +//' | cut -c1-110 | head -2 | tr '\n' ' ')
    printf '%s\t%s\n' "$f" "${line:-nothing taken for a table}"
done
