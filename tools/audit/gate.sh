#!/usr/bin/env bash
# Per-commit gate for a git worktree.
# Usage: gate.sh WORKTREE TARGET_DIR [quick|full]
#   quick: build + build --no-default-features + clippy (CI form) + fmt + cross checks
#   full : the same plus the whole test suite
set -u
# The suite crashes programs on purpose. Run everything in a memory-capped scope and with a
# core limit of one byte (capped.sh), so that no crash starts systemd-coredump and the
# desktop's crash handler, and a build or test that runs away is killed alone.
if [ -z "${GATE_CAPPED:-}" ]; then
  exec env GATE_CAPPED=1 "$(dirname "$(readlink -f "$0")")/capped.sh" "${GATE_MEM:-10G}" bash "$0" "$@"
fi
. "$(dirname "$(readlink -f "$0")")/lib.sh"; R="$MAIN"
wt="${1:?worktree path}"; export CARGO_TARGET_DIR="${2:?cargo target dir}"; mode="${3:-full}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
cd "$wt" || exit 2
logs="$CARGO_TARGET_DIR/gate-logs"; mkdir -p "$logs"
cross="$R/target/audit-cross"; fuzzcheck="$R/target/audit-fuzzcheck"
fail=0
step() { local name="$1"; shift; if "$@" >"$logs/$name.log" 2>&1; then echo "PASS  $name"; else echo "FAIL  $name  (see $logs/$name.log)"; fail=1; fi; }
step build            cargo build
step build-nodefault  cargo build --no-default-features
step clippy           cargo clippy --all-targets -- -D warnings
step clippy-nodefault cargo clippy --all-targets --no-default-features -- -D warnings
step fmt              cargo fmt --check
# Type-check the cfg(target_os)-gated code that the Linux build never compiles.
step check-darwin     env CARGO_TARGET_DIR="$cross" cargo check --tests --target aarch64-apple-darwin --no-default-features --features coverage
step check-windows    env CARGO_TARGET_DIR="$cross" cargo check --tests --target x86_64-pc-windows-gnu --no-default-features --features coverage
step check-arm64      env CARGO_TARGET_DIR="$cross" cargo check --tests --target aarch64-unknown-linux-gnu --no-default-features --features coverage
step check-fuzz       env -C fuzz CARGO_TARGET_DIR="$fuzzcheck" cargo check --bins
if [ "$mode" = full ]; then
  step test           cargo test --no-fail-fast -- --test-threads=1
  step test-nodefault cargo test --no-default-features --lib
  grep -E '^test result' "$logs/test.log" | awk '{p+=$4; f+=$6; i+=$8} END {print "      totals: passed="p" failed="f" ignored="i}'
  grep -E '^test .* FAILED' "$logs/test.log" | head -20
fi
exit $fail
