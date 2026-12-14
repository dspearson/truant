#!/usr/bin/env bash
# usage: skips.sh TRUANT FILE   The blocks of FILE that a dry run does not instrument, by reason.
"$1" --dry-run --verbose -o /dev/null "$2" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | awk '
  /found [0-9]+ instrumentable basic blocks/ { for (i = 1; i <= NF; i++) if ($i == "found") blocks = $(i + 1) }
  /skip block 0x/ { sub(/.*skip block 0x[0-9a-f]+: /, ""); n[$0]++; total++ }
  END { printf "%d blocks instrumented, %d skipped (%.1f%% of both)\n", blocks, total, 100 * total / (blocks + total + (blocks + total == 0));
        for (r in n) printf "%9d  %5.1f%%  %s\n", n[r], 100 * n[r] / total, r | "sort -rn" }'
