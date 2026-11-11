#!/bin/sh
# Builds prog_*.elf from prog.c: static AArch64 Linux executables, at four optimisation
# levels, with clang and lld (any machine will do). Prints the exit status the program has
# when it is compiled for this machine: tests/aarch64_real_programs.rs expects that status
# from the AArch64 builds.
#
#   sh tests/fixtures/aarch64/build.sh
set -eu
cd "$(dirname "$0")"
LLD=${LLD:-$(command -v ld.lld || command -v rust-lld || true)}
[ -n "$LLD" ] || { echo "no lld found (set LLD)" >&2; exit 1; }
case "$LLD" in *rust-lld) LLD="$LLD -flavor gnu" ;; esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for level in O0 O1 O2 Os; do
    clang --target=aarch64-linux-gnu "-$level" -ffreestanding -fno-stack-protector -fno-builtin \
        -mgeneral-regs-only -fno-pic -nostdlib -c prog.c -o "$tmp/prog.o"
    $LLD -static -e _start --build-id=none -o "prog_$level.elf" "$tmp/prog.o"
done
${CC:-cc} -O1 -DHOSTED prog.c -o "$tmp/hosted"
status=0
"$tmp/hosted" || status=$?
echo "exit status of the hosted build: $status"
