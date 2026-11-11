#!/bin/sh
# Builds prog_*.elf from prog.c: static AArch64 Linux executables at four optimisation
# levels and one position-independent one, with clang and lld (any machine will do). The
# static-pie has its relative relocations applied at link time, so that it is ready to run
# at the addresses in the file (the test interpreter maps it there and relocates nothing).
# Prints the exit status the program has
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
    # Two layouts: with a build-id note (truant turns the PT_NOTE entry into its segment)
    # and without one (no entry to spare, so the program header table has to be moved).
    case "$level" in
        O0 | O2) id=sha1 ;;
        *) id=none ;;
    esac
    $LLD -static -e _start "--build-id=$id" -o "prog_$level.elf" "$tmp/prog.o"
done
clang --target=aarch64-linux-gnu -O2 -ffreestanding -fno-stack-protector -fno-builtin \
    -mgeneral-regs-only -fPIE -nostdlib -c prog.c -o "$tmp/prog.o"
$LLD -static -pie --no-dynamic-linker --apply-dynamic-relocs -e _start --build-id=none \
    -o prog_pie_O2.elf "$tmp/prog.o"
${CC:-cc} -O1 -DHOSTED prog.c -o "$tmp/hosted"
status=0
"$tmp/hosted" || status=$?
echo "exit status of the hosted build: $status"
