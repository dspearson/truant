#!/usr/bin/env bash
# usage: ct.sh NAME <cargo subcommand and arguments...>
# Runs cargo in the work tree rv-NAME of the audit directory, with the target directory
# target/audit-NAME of the main checkout, in a capped scope with a core limit of one byte
# (capped.sh). EVERY cargo test goes through this, the unit tests too: `cargo test --lib`
# crashes programs on purpose (heap sanitiser, validate), and each crash outside such a
# scope is a crash report where the system hands crashes to a helper.
# CT_MEM (default 6G) is the cap, CARGO_BUILD_JOBS (default 2) the number of build jobs.
. "$(dirname "$(readlink -f "$0")")/lib.sh"
name="${1:?the name of a work tree: rv-NAME in the audit directory}"; shift
cd "$AUDIT/rv-$name" || exit 2
exec env CARGO_TARGET_DIR="$MAIN/target/audit-$name" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" \
     "$here/capped.sh" "${CT_MEM:-6G}" cargo "$@"
