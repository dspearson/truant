#!/usr/bin/env bash
# usage: capped.sh MEM command...      e.g.  capped.sh 8G truant --dry-run big.so
# Runs a command in a memory-capped scope of its own (no swap) and with a core limit of
# one byte.  A command that runs away is then killed alone instead of taking the machine's
# memory, and a program that crashes starts no crash handler: with a limit of exactly 1
# the kernel does not start the core_pattern helper (systemd-coredump, and DrKonqi behind
# it on a KDE desktop).  `ulimit -c 1` in bash does NOT do that: bash counts in KiB.
# systemd-run expands ${VAR} in the arguments: give scripts as files.
mem="${1:?memory cap, e.g. 8G}"; shift
exec systemd-run --user --scope --quiet -p MemoryMax="$mem" -p MemorySwapMax=0 \
     prlimit --core=1:1 "$@"
