/* Real compiler output for truant's AArch64 tests.
 *
 * A freestanding program with what hand-written test code does not have: loops, recursion,
 * a switch that becomes a jump table, calls through pointers, data, bit tests, wide
 * multiplies and divisions. It needs no libc: it ends with the exit system call, and its
 * exit status depends on everything it computed, so a rewritten copy that goes wrong
 * anywhere ends with another status (or does not end).
 *
 * build.sh in this directory builds the checked-in prog_*.elf files from it (no AArch64
 * machine is needed for that, only clang and lld). Compiled with -DHOSTED for any other
 * machine it is an ordinary program with the same exit status: that is where the status
 * the tests expect comes from.
 */
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;
typedef unsigned char u8;

#define NOINLINE __attribute__((noinline))

static u32 table[16] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3};
volatile u32 sink;

NOINLINE static u32 collatz(u64 n) {
    u32 steps = 0;
    while (n != 1) {
        n = (n & 1) ? 3 * n + 1 : n >> 1;
        steps++;
    }
    return steps;
}

NOINLINE static u32 fib(u32 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

/* A dense switch: a jump table and an indirect branch. */
NOINLINE static u32 pick(u32 k, u32 v) {
    switch (k) {
    case 0: sink += v; return v + 3;
    case 1: sink ^= v; return v * 7;
    case 2: sink -= v; return v ^ 0x55;
    case 3: sink += 2 * v; return v >> 1;
    case 4: sink |= v; return v + table[v & 15];
    case 5: sink &= ~v; return v - 9;
    case 6: sink += 5; return v << 2;
    case 7: sink ^= 0x1234; return collatz(v + 1);
    case 8: sink += v >> 2; return v + 11;
    case 9: sink ^= v << 1; return v * 3;
    case 10: sink -= 7; return v ^ 0xAA;
    case 11: sink += v & 0xF0; return v >> 2;
    case 12: sink |= 0x100; return v + table[(v >> 4) & 15];
    case 13: sink &= 0xFFFFFF; return v - 3;
    case 14: sink += 9; return v << 1;
    case 15: sink ^= 0x4321; return fib(v & 7);
    default: return k + v;
    }
}

NOINLINE static u32 add3(u32 x) { return x + 3; }
NOINLINE static u32 twice(u32 x) { return x * 2; }
NOINLINE static u32 mix(u32 x) { return (x << 5) ^ (x >> 3) ^ 0x9E3779B9u; }

typedef u32 (*op)(u32);
static const op ops[3] = {add3, twice, mix};

NOINLINE static u32 checksum(const u8 *p, u64 n) {
    u32 h = 2166136261u;
    for (u64 i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

/* Null checks and single-bit tests: compare-and-branch and test-and-branch forms. */
struct node {
    struct node *next;
    u32 value;
};
static struct node nodes[8];

NOINLINE static u32 walk(const struct node *n) {
    u32 sum = 0;
    while (n) {
        if (n->value & 4)
            sum += n->value;
        else
            sum ^= n->value << 1;
        if (n->value & 0x80) sum = ~sum;
        n = n->next;
    }
    return sum;
}

/* The high half of a 64-bit product, division and remainder, counting and swapping. */
NOINLINE static u64 wide(u64 a, u64 b) {
    u64 q = b ? a / b : a;
    u64 r = b ? a % b : b;
    u64 hi = (u64)(((unsigned __int128)a * b) >> 64);
    u32 lz = a ? (u32)__builtin_clzll(a) : 64;
    return q ^ (r << 7) ^ hi ^ lz ^ __builtin_bswap64(a) ^ (u64)__builtin_bswap32((u32)b);
}

/* Signed arithmetic: sign extension, arithmetic shifts, signed division, compare chains. */
NOINLINE static int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

NOINLINE static i64 signed_mix(int a, short b, signed char c) {
    i64 t = (i64)a * b + c;
    t = t / 3 - (t >> 5);
    return clamp((int)t, -100000, 100000) + (a < b && b < c ? 1 : a > c ? 2 : 3);
}

NOINLINE static u32 run(void) {
    u32 total = 0;
    for (u32 i = 1; i < 60; i++) {
        total += collatz(i);
        total = pick(i % 18, total & 0xffff) + (total >> 16);
        total = ops[i % 3](total);
    }
    total += fib(12);

    u8 buf[32];
    for (u32 i = 0; i < 32; i++) buf[i] = (u8)((u8)(total >> (i & 7)) + (u8)i);
    total ^= checksum(buf, sizeof buf);

    for (u32 i = 0; i < 8; i++) {
        nodes[i].next = i + 1 < 8 ? &nodes[i + 1] : 0;
        nodes[i].value = buf[i] * 37u + (total >> i);
    }
    total += walk(&nodes[0]);
    total ^= walk(&nodes[5]);
    total += walk(0);

    u64 w = 0x9E3779B97F4A7C15ull;
    for (u32 i = 0; i < 12; i++) {
        w = wide(w + total, (u64)buf[i] << (i * 3));
        total += (u32)w ^ (u32)(w >> 32);
    }
    for (int i = -6; i < 6; i++)
        total += (u32)signed_mix(i * 1000 + (int)(total & 0xff), (short)(i * 77), (signed char)(total >> 3));

    total += sink;
    return (total ^ (total >> 7) ^ (total >> 14) ^ (total >> 21)) & 0x7f;
}

#ifdef HOSTED
int main(void) { return (int)run(); }
#else
__attribute__((noreturn)) void _start(void) {
    register u64 x0 __asm__("x0") = run();
    register u64 x8 __asm__("x8") = 93; /* exit */
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0));
    for (;;) {}
}
#endif
