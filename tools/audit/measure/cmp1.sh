#!/usr/bin/env bash
# usage: cmp1.sh OLD NEW WORKDIR INPUT [extra truant options...]
# Rewrites INPUT with both builds and says whether the outputs are the same bytes.
old=$1; new=$2; work=$3; in=$4; shift 4
tag=$(printf '%s' "$in $*" | md5sum | cut -c1-12)
a=$work/$tag.old; b=$work/$tag.new
rm -f "$a" "$b"
timeout 900 "$old" "$in" -o "$a" "$@" >"$a.log" 2>&1; ra=$?
timeout 900 "$new" "$in" -o "$b" "$@" >"$b.log" 2>&1; rb=$?
if [ $ra -ne $rb ]; then echo "EXIT-DIFFERS $ra/$rb $in $*"
elif [ $ra -ne 0 ]; then
  # both refuse: the message must be the same (timestamps and output paths cut off)
  if cmp -s <(sed 's/^[0-9T:.Z-]* *//' "$a.log" | sed "s#$a##g") <(sed 's/^[0-9T:.Z-]* *//' "$b.log" | sed "s#$b##g"); then echo "both-refuse   $in $*"; else echo "REFUSAL-DIFFERS $in $*"; fi
elif cmp -s "$a" "$b"; then echo "same         $in $*"
else echo "OUTPUT-DIFFERS $in $*"; fi
rm -f "$a" "$b"
