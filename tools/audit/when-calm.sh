#!/usr/bin/env bash
# usage: when-calm.sh MAX_LOAD MIN_FREE_GIB MAX_WAIT_MINUTES command...
# Waits until the 1-minute load is below MAX_LOAD, at least MIN_FREE_GIB of memory are
# available and at least CALM_MIN_SWAP_GIB (default 4) of swap are free, then runs the
# command. Gives up (exit 75, command not run) after the wait. For a machine that other
# work runs on: heavy jobs queue up behind that work instead of adding to it.
max_load="$1"; min_free="$2"; max_wait="$3"; shift 3
min_swap="${CALM_MIN_SWAP_GIB:-4}"
state() { echo "load $(cut -d' ' -f1 /proc/loadavg), $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) GiB available, $(awk '/SwapFree/ {printf "%.1f", $2/1048576}' /proc/meminfo) GiB of swap free"; }
waited=0
until [ "$(awk '{print int($1)}' /proc/loadavg)" -lt "$max_load" ] &&
      [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge "$min_free" ] &&
      [ "$(awk '/SwapFree/ {print int($2/1048576)}' /proc/meminfo)" -ge "$min_swap" ]; do
    if [ "$waited" -ge $((max_wait * 2)) ]; then
        echo "when-calm: still busy after $max_wait minutes ($(state)): NOT started"
        exit 75
    fi
    waited=$((waited + 1)); sleep 30
done
echo "when-calm: started at $(date +%T) after $((waited / 2)) minutes ($(state))"
exec "$@"
