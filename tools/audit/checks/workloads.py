#!/usr/bin/env python3
"""Run real work through rewritten programs and compare with the originals.

usage: workloads.py TRUANT WORKDIR [extra truant flags...]

Each program is rewritten once (coverage; the given flags) and then runs a deterministic job that
goes deep into its code: interpreters run scripts, compressors round-trip data, and so on.
Exit status, stdout and stderr must be the same bytes as the original's."""
import os
import subprocess
import sys

T = os.path.abspath(sys.argv[1])
W = os.path.abspath(sys.argv[2])
EXTRA = sys.argv[3:]
os.makedirs(W, exist_ok=True)

data = os.path.join(W, "data.txt")
with open(data, "w") as f:
    x = 12345
    for i in range(20000):
        x = (x * 1103515245 + 12345) % (1 << 31)
        f.write(f"{x % 1000:03d} line {i} {'abc' * (x % 7)} {x}\n")
script_py = os.path.join(W, "job.py")
with open(script_py, "w") as f:
    f.write('''
import json, re, hashlib, zlib, struct, collections, itertools, math
d = {str(i): [i, i * 1.5, str(i) * 3, {"k": i % 7}] for i in range(3000)}
s = json.dumps(d, sort_keys=True)
assert json.loads(s) == d
print(hashlib.sha256(s.encode()).hexdigest())
print(len(re.findall(r"(\\d+)\\.5", s)), zlib.crc32(zlib.compress(s.encode())))
print(sum(math.isqrt(i) for i in range(100000)), collections.Counter(s).most_common(3))
class A:
    def __init__(self, n): self.n = n
    def __lt__(self, o): return self.n < o.n
print(sorted([A((i * 7919) % 1000) for i in range(1000)])[500].n)
try:
    {}["missing"]
except KeyError as e:
    print("caught", e)
print(struct.pack("<IdQ", 7, 2.5, 1 << 40).hex(), list(itertools.accumulate(range(10))))
''')
script_pl = os.path.join(W, "job.pl")
with open(script_pl, "w") as f:
    f.write('''
my %h; my $s = 0;
for my $i (1..50000) { $h{$i % 977} .= chr(65 + $i % 26); $s += length($h{$i % 977}) % 13; }
my @k = sort { $h{$a} cmp $h{$b} || $a <=> $b } keys %h;
print "$s $k[0] $k[-1] ", scalar(@k), "\\n";
my $t = join(",", map { sprintf("%05.2f", sqrt($_)) } 1..200); $t =~ s/(\\d)\\.(\\d)/$2.$1/g; print length($t), " ", substr($t, 0, 40), "\\n";
eval { die "boom\\n" }; print "caught $@";
''')
script_awk = 'BEGIN{OFS="|"} {c[$1]++; s+=length($0); if ($3 % 5 == 0) t = t substr($4,1,2)} END{n=asorti(c,k); print n, s, length(t), k[1], k[n], sprintf("%.3f", log(s))}'
script_sh = os.path.join(W, "job.sh")
with open(script_sh, "w") as f:
    f.write('''
f() { local n=$1; if [ "$n" -le 1 ]; then echo 1; else echo $(( n * $(f $((n - 1))) )); fi; }
s=0; for i in $(seq 1 300); do s=$(( (s * 31 + i) % 1000003 )); done
a=(one two three); case "${a[1]}" in t*) w=match;; *) w=no;; esac
echo "$s $(f 12) $w ${#a[@]} $(printf '%05d' 42) $(echo hello | tr a-z A-Z)"
while read -r x y; do t=$((t + ${#y})); done < "$1"; echo "$t"
''')

JOBS = [
    ("ls", ["-laR", "/usr/share/zoneinfo/Europe"], None),
    ("sort", ["-n", "-k1,1", "-s", data], None),
    ("sort", ["-r", "-k3", data], None),
    ("uniq", ["-c", "-w3", data], None),
    ("wc", [data], None),
    ("cut", ["-d", " ", "-f1,3-", data], None),
    ("tr", ["a-c0-4", "x-z5-9"], data),
    ("od", ["-A", "x", "-t", "x1z", data], None),
    ("sha256sum", [data], None),
    ("md5sum", [data], None),
    ("base64", [data], None),
    ("head", ["-c", "100000", data], None),
    ("tail", ["-n", "777", data], None),
    ("expr", ["12345", "*", "6789"], None),
    ("factor", ["1234567890123456789", "600851475143"], None),
    ("seq", ["-f", "%08.3f", "1", "0.37", "500"], None),
    ("date", ["-u", "-d", "@1700000000", "+%Y-%m-%dT%H:%M:%S %A %j"], None),
    ("printf", ["%5.2f|%-8s|%x\\n", "3.14159", "abc", "255"], None),
    ("grep", ["-c", "-E", "line [0-9]*7 (abc){2,}", data], None),
    ("grep", ["-n", "-i", "-o", "ABCABCABC[^a]", data], None),
    ("sed", ["-n", "-E", "s/^([0-9]+) line ([0-9]+)/\\2:\\1/p;/abcabcabc/{=;}", data], None),
    ("gawk", [script_awk, data], None),
    ("find", ["/usr/share/zoneinfo/Europe", "-type", "f", "-size", "+1k", "-name", "*a*"], None),
    ("diff", [data, script_py], None),
    ("cmp", [data, script_py], None),
    ("gzip", ["-9", "-c", data], None),
    ("bzip2", ["-c", data], None),
    ("xz", ["-c", "-T1", data], None),
    ("zstd", ["-c", "-q", "-19", "-T1", data], None),
    ("tar", ["-cf", "-", "--mtime=@0", "--owner=0", "--group=0", "--sort=name", "-C", W, "data.txt", "job.py"], None),
    ("cpio", ["--help"], None),
    ("bash", [script_sh, data], None),
    ("dash", ["-c", "i=0; s=0; while [ $i -lt 2000 ]; do s=$(( (s * 7 + i) % 100003 )); i=$((i + 1)); done; echo $s"], None),
    ("perl", [script_pl], None),
    ("python3", ["-I", script_py], None),
    ("sqlite3", [":memory:", "create table t(a,b); with recursive c(x) as (select 1 union all select x+1 from c where x<5000) insert into t select x, x*x%97 from c; select b, count(*), sum(a) from t group by b order by 2 desc, 1 limit 5; select group_concat(a) from t where a < 20;"], None),
    ("jq", ["-n", "-c", "[range(0;200)] | map(. * . % 17) | group_by(.) | map({k: .[0], n: length}) | sort_by(-.n) | .[0:4]"], None),
    ("bc", ["-l"], "scale=40; a(1)*4; e(10); sqrt(2); 2^200\n"),
    ("openssl", ["dgst", "-sha512", data], None),
    ("openssl", ["enc", "-aes-256-cbc", "-K", "00" * 32, "-iv", "11" * 16, "-in", script_py, "-a"], None),
    ("file", ["-b", "/usr/bin/ls", data, script_py], None),
    ("readelf", ["-S", "-l", "-d", "/usr/bin/ls"], None),
    ("objdump", ["-d", "--stop-address=0x4400", "/usr/bin/true"], None),
    ("nm", ["-D", "/usr/lib/x86_64-linux-gnu/libz.so.1" if os.path.exists("/usr/lib/x86_64-linux-gnu/libz.so.1") else "/usr/lib/aarch64-linux-gnu/libz.so.1"], None),
    ("strings", ["-n", "12", "/usr/bin/sort"], None),
    ("make", ["-n", "-f", "/dev/null", "--print-data-base"], None),
    ("git", ["hash-object", data], None),
    ("git", ["-c", "core.pager=", "diff", "--no-index", "--stat", data, script_py], None),
    ("curl", ["-s", "file://" + script_py], None),
    ("patch", ["--help"], None),
    ("rsync", ["-n", "-r", "--list-only", "/usr/share/zoneinfo/Europe/"], None),
]


def run(path, args, stdin):
    inp = None
    if stdin and os.path.exists(stdin):
        with open(stdin, "rb") as f:
            inp = f.read()
    elif stdin:
        inp = stdin.encode()
    try:
        p = subprocess.run([path] + args, input=inp, capture_output=True, timeout=120, cwd=W,
                           env={"LC_ALL": "C", "PATH": "/usr/bin", "HOME": W, "TZ": "UTC"})
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return "timeout", b"", b""


built = {}
bad = ran = 0
for name, args, stdin in JOBS:
    src = os.path.realpath("/usr/bin/" + name)
    if not os.path.exists(src):
        print(f"ABSENT   {name}")
        continue
    if name not in built:
        out = os.path.join(W, name)
        r = subprocess.run([T, src, "-o", out] + EXTRA, capture_output=True, timeout=900)
        built[name] = out if r.returncode == 0 else None
        if r.returncode != 0:
            bad += 1
            print(f"REWRITE-FAIL {name}: {r.stderr.decode('latin1').strip().splitlines()[-1][:200]}")
    if not built[name]:
        continue
    want = run(src, args, stdin)
    if run(src, args, stdin) != want:
        print(f"UNSTABLE {name} {' '.join(args)[:60]}")
        continue
    got = run(built[name], args, stdin)
    ran += 1
    fix = lambda b: b.replace(built[name].encode(), src.encode())
    if (got[0], fix(got[1]), fix(got[2])) != want:
        bad += 1
        print(f"MISMATCH {name} {' '.join(args)[:70]}: rc {want[0]} -> {got[0]}, "
              f"stdout {len(want[1])} -> {len(got[1])} bytes, stderr {got[2][-160:]!r}")
print(f"{ran} jobs over {len(built)} programs, {bad} problems")
