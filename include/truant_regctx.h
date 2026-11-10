/*
 * truant RegContext ABI — stable layout for hook handler shellcode.
 *
 * When a hook fires, the handler receives a pointer to a RegContext struct
 * containing saved register values. The handler can read and modify the
 * general-purpose registers and the flags; changes take effect when the hook
 * returns.
 *
 * Two things in the context are information only, and edits to them are
 * IGNORED (the trampoline never loads them back):
 *   - the stack pointer: rsp (x86_64), esp (x86), sp (AArch64). It holds the
 *     value the hooked code had at the hook site. A handler cannot move the
 *     stack by writing it.
 *   - the program counter: rip (x86_64), eip (x86), pc (AArch64). It holds the
 *     hooked address (the target of the hook).
 *
 * The vector registers are not in the context. On x86_64 and x86 a handler may
 * use SSE, AVX and AVX-512 freely, and call library functions that do: the
 * trampoline saves that state of the hooked code around the handler (with
 * XSAVE) and puts it back afterwards, whatever the handler left in the
 * registers. On a CPU or under an OS without XSAVE this covers xmm0-xmm15 on
 * x86_64 and nothing on x86. The x87 stack is never saved.
 *
 * On x86_64: pointer is in RDI (System V) or RCX (Windows).
 * On AArch64: pointer is in X0.
 * On x86 (PE32): pointer is on top of stack [ESP+4].
 *
 * These layouts are ABI-stable. Do not reorder fields. The static assertions
 * below make the compiler reject the header if a struct stops matching its
 * documented size or offsets; truant's tests also compile this header and
 * compare every offset with the constants the trampoline generator uses.
 */

#ifndef TRUANT_REGCTX_H
#define TRUANT_REGCTX_H

#include <stddef.h>
#include <stdint.h>

/* A compile-time assertion that works in C11, C++11 and older C. */
#define TRUANT_CONCAT_(a, b) a##b
#define TRUANT_CONCAT(a, b) TRUANT_CONCAT_(a, b)
#if defined(__cplusplus) && __cplusplus >= 201103L
#define TRUANT_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define TRUANT_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define TRUANT_STATIC_ASSERT(cond, msg) \
    typedef char TRUANT_CONCAT(truant_static_assert_, __LINE__)[(cond) ? 1 : -1]
#endif

/* ================================================================
 * x86_64 RegContext (144 bytes)
 *
 * rsp and rip are information only: edits are ignored (see above).
 * rflags is restored, so a handler may change the flags the hooked
 * code sees.
 * ================================================================ */

struct truant_regctx_x64 {
    uint64_t rax;    /* offset   0 */
    uint64_t rbx;    /* offset   8 */
    uint64_t rcx;    /* offset  16 */
    uint64_t rdx;    /* offset  24 */
    uint64_t rsi;    /* offset  32 */
    uint64_t rdi;    /* offset  40 */
    uint64_t rbp;    /* offset  48 */
    uint64_t rsp;    /* offset  56 — stack pointer at the hook site; edits ignored */
    uint64_t r8;     /* offset  64 */
    uint64_t r9;     /* offset  72 */
    uint64_t r10;    /* offset  80 */
    uint64_t r11;    /* offset  88 */
    uint64_t r12;    /* offset  96 */
    uint64_t r13;    /* offset 104 */
    uint64_t r14;    /* offset 112 */
    uint64_t r15;    /* offset 120 */
    uint64_t rip;    /* offset 128 — the hooked address; edits ignored */
    uint64_t rflags; /* offset 136 — restored when the hook returns */
};

#define TRUANT_X64_RAX      0
#define TRUANT_X64_RBX      8
#define TRUANT_X64_RCX     16
#define TRUANT_X64_RDX     24
#define TRUANT_X64_RSI     32
#define TRUANT_X64_RDI     40
#define TRUANT_X64_RBP     48
#define TRUANT_X64_RSP     56
#define TRUANT_X64_R8      64
#define TRUANT_X64_R9      72
#define TRUANT_X64_R10     80
#define TRUANT_X64_R11     88
#define TRUANT_X64_R12     96
#define TRUANT_X64_R13    104
#define TRUANT_X64_R14    112
#define TRUANT_X64_R15    120
#define TRUANT_X64_RIP    128
#define TRUANT_X64_RFLAGS 136
#define TRUANT_X64_SIZE   144

typedef struct truant_regctx_x64 truant_regctx_x64_t;

TRUANT_STATIC_ASSERT(sizeof(truant_regctx_x64_t) == TRUANT_X64_SIZE,
                     "truant_regctx_x64_t must be 144 bytes");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rax) == TRUANT_X64_RAX, "rax offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rbx) == TRUANT_X64_RBX, "rbx offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rcx) == TRUANT_X64_RCX, "rcx offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rdx) == TRUANT_X64_RDX, "rdx offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rsi) == TRUANT_X64_RSI, "rsi offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rdi) == TRUANT_X64_RDI, "rdi offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rbp) == TRUANT_X64_RBP, "rbp offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rsp) == TRUANT_X64_RSP, "rsp offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r8) == TRUANT_X64_R8, "r8 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r9) == TRUANT_X64_R9, "r9 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r10) == TRUANT_X64_R10, "r10 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r11) == TRUANT_X64_R11, "r11 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r12) == TRUANT_X64_R12, "r12 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r13) == TRUANT_X64_R13, "r13 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r14) == TRUANT_X64_R14, "r14 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, r15) == TRUANT_X64_R15, "r15 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rip) == TRUANT_X64_RIP, "rip offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x64_t, rflags) == TRUANT_X64_RFLAGS, "rflags offset");

/* ================================================================
 * x86 (PE32) RegContext (40 bytes)
 *
 * Layout matches PUSHAD order + EIP + EFLAGS. esp and eip are
 * information only: edits are ignored.
 * ================================================================ */

struct truant_regctx_x86 {
    uint32_t edi;    /* offset  0 */
    uint32_t esi;    /* offset  4 */
    uint32_t ebp;    /* offset  8 */
    uint32_t esp;    /* offset 12 — stack pointer; edits ignored */
    uint32_t ebx;    /* offset 16 */
    uint32_t edx;    /* offset 20 */
    uint32_t ecx;    /* offset 24 */
    uint32_t eax;    /* offset 28 */
    uint32_t eip;    /* offset 32 — the hooked address; edits ignored */
    uint32_t eflags; /* offset 36 — restored when the hook returns */
};

#define TRUANT_X86_EDI     0
#define TRUANT_X86_ESI     4
#define TRUANT_X86_EBP     8
#define TRUANT_X86_ESP    12
#define TRUANT_X86_EBX    16
#define TRUANT_X86_EDX    20
#define TRUANT_X86_ECX    24
#define TRUANT_X86_EAX    28
#define TRUANT_X86_EIP    32
#define TRUANT_X86_EFLAGS 36
#define TRUANT_X86_SIZE   40

typedef struct truant_regctx_x86 truant_regctx_x86_t;

TRUANT_STATIC_ASSERT(sizeof(truant_regctx_x86_t) == TRUANT_X86_SIZE,
                     "truant_regctx_x86_t must be 40 bytes");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, edi) == TRUANT_X86_EDI, "edi offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, esi) == TRUANT_X86_ESI, "esi offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, ebp) == TRUANT_X86_EBP, "ebp offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, esp) == TRUANT_X86_ESP, "esp offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, ebx) == TRUANT_X86_EBX, "ebx offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, edx) == TRUANT_X86_EDX, "edx offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, ecx) == TRUANT_X86_ECX, "ecx offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, eax) == TRUANT_X86_EAX, "eax offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, eip) == TRUANT_X86_EIP, "eip offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_x86_t, eflags) == TRUANT_X86_EFLAGS, "eflags offset");

/* ================================================================
 * AArch64 RegContext (272 bytes)
 *
 * x0-x30 (31 regs), SP, PC (hooked VA), NZCV (flags). sp and pc are
 * information only: edits are ignored. nzcv is restored.
 * ================================================================ */

struct truant_regctx_aarch64 {
    uint64_t x[31]; /* x0 at offset 0, x1 at offset 8, ..., x30 at offset 240 */
    uint64_t sp;    /* offset 248 — original stack pointer; edits ignored */
    uint64_t pc;    /* offset 256 — hooked VA; edits ignored */
    uint64_t nzcv;  /* offset 264 — condition flags (N, Z, C, V in bits 31-28) */
};

#define TRUANT_A64_X(n) ((n) * 8)
#define TRUANT_A64_SP   248
#define TRUANT_A64_PC   256
#define TRUANT_A64_NZCV 264
#define TRUANT_A64_SIZE 272

typedef struct truant_regctx_aarch64 truant_regctx_aarch64_t;

TRUANT_STATIC_ASSERT(sizeof(truant_regctx_aarch64_t) == TRUANT_A64_SIZE,
                     "truant_regctx_aarch64_t must be 272 bytes");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_aarch64_t, x[30]) == TRUANT_A64_X(30), "x30 offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_aarch64_t, sp) == TRUANT_A64_SP, "sp offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_aarch64_t, pc) == TRUANT_A64_PC, "pc offset");
TRUANT_STATIC_ASSERT(offsetof(truant_regctx_aarch64_t, nzcv) == TRUANT_A64_NZCV, "nzcv offset");

/* ================================================================
 * truant_regctx_t: the context of the architecture being compiled for.
 * ================================================================ */

#if defined(__x86_64__) || defined(_M_X64)
typedef truant_regctx_x64_t truant_regctx_t;
#define TRUANT_REGCTX_SIZE TRUANT_X64_SIZE
#elif defined(__i386__) || defined(_M_IX86)
typedef truant_regctx_x86_t truant_regctx_t;
#define TRUANT_REGCTX_SIZE TRUANT_X86_SIZE
#elif defined(__aarch64__) || defined(_M_ARM64)
typedef truant_regctx_aarch64_t truant_regctx_t;
#define TRUANT_REGCTX_SIZE TRUANT_A64_SIZE
#endif

#ifdef TRUANT_REGCTX_SIZE
TRUANT_STATIC_ASSERT(sizeof(truant_regctx_t) == TRUANT_REGCTX_SIZE,
                     "truant_regctx_t does not match the documented size");
#endif

#endif /* TRUANT_REGCTX_H */
