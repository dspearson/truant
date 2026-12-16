/* Does the Windows unwinder still get from any instruction of an instrumented function back
 * to its caller?
 *
 * A 64-bit Windows image describes its frames in a function table (.pdata). A coverage
 * rewrite moves the first instructions of every basic block into a trampoline in a new
 * section; this program checks that the unwinder gets out of those moved instructions as
 * it gets out of the originals. It is built for tests/pe_unwind.rs, which runs it under
 * Wine before and after a rewrite and compares what it prints.
 *
 * `drive` (assembly, below) loads known values into every callee-saved register, records its
 * stack pointer, and calls the function under test. A vectored exception handler then asks
 * the unwinder (`RtlLookupFunctionEntry`, `RtlVirtualUnwind`) to walk from the interrupted
 * instruction back to `drive_ret`, the return address in `drive`, and checks that the walk
 * arrives there with the recorded stack pointer and with the known values back in the
 * callee-saved registers. Two kinds of run:
 *
 *   fault  the function is given a bad pointer and faults at an instruction that the rewrite
 *          moves. The handler unwinds and then *continues the program in `drive`* with the
 *          unwound context, so a wrong unwind does not only print a wrong line, it derails
 *          the rest of the run.
 *   step   the function is given a good pointer and runs under the trap flag. The handler is
 *          called before every instruction, including the trampoline's own save and restore
 *          code, prologues and epilogues, and checks the walk each time.
 *
 * A walk that starts where the unwinder has no entry (or a wrong one) goes on from whatever
 * stands on the stack: sooner or later an address in some function, with registers that are
 * not that function's. The known values in the callee-saved registers are no addresses, so
 * a function that keeps its frame in `rbp` makes the system's unwinder read through one of
 * them, and it faults. Which function a wrong walk comes by depends on what the system left
 * on the stack: Wine 10 faults where Wine 11 does not. In a `step` run that is a walk that
 * went wrong, and is counted as one (`faulted`); the handler is taken up again where it
 * started the walk. In a `fault` run every walk has to be right, and such a fault ends the
 * program.
 *
 * Lines that start with '#' carry details that differ between the original and the rewritten
 * program (how many instructions ran, whether the fault address has a function table entry).
 * Every other line must be the same for both.
 */
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The values `drive` puts in the callee-saved registers. */
#define M_RBX 0x1b1b1b1b1b1b1b1b
#define M_RSI 0x2525252525252525
#define M_RDI 0x3d3d3d3d3d3d3d3d
#define M_R12 0x4c4c4c4c4c4c4c4c
#define M_R13 0x5d5d5d5d5d5d5d5d
#define M_R14 0x6e6e6e6e6e6e6e6e
#define M_R15 0x7f7f7f7f7f7f7f7f
#define M_RBP 0x0b0b0b0b0b0b0b0b
#define STR_(x) #x
#define STR(x) STR_(x)

__attribute__((aligned(16))) const uint8_t magic_xmm6[16] = {0x60, 0x61, 0x62, 0x63, 0x64, 0x65,
                                                             0x66, 0x67, 0x68, 0x69, 0x6a, 0x6b,
                                                             0x6c, 0x6d, 0x6e, 0x6f};
__attribute__((aligned(16))) const uint8_t magic_xmm7[16] = {0x70, 0x71, 0x72, 0x73, 0x74, 0x75,
                                                             0x76, 0x77, 0x78, 0x79, 0x7a, 0x7b,
                                                             0x7c, 0x7d, 0x7e, 0x7f};

uint64_t expect_rsp;       /* drive's stack pointer at the call */
uint32_t step_mode;        /* drive sets the trap flag before the call when this is 1 */
uint64_t last_rax;         /* what the function under test returned */

extern uint64_t drive(void *fn, void *arg);
extern const char drive_ret[];

extern void f_body(void), f_fp(void), f_first(void), f_first0(void), f_firstb(void);
extern void f_save(void), f_leaf(void), f_calltail(void), f_five(void);

__asm__(
    "    .text\n"
    "    .p2align 4\n"
    "    .globl drive\n"
    "    .def drive; .scl 2; .type 32; .endef\n"
    "    .seh_proc drive\n"
    "drive:\n"
    "    pushq %rbp\n"
    "    .seh_pushreg %rbp\n"
    "    pushq %rbx\n"
    "    .seh_pushreg %rbx\n"
    "    pushq %rsi\n"
    "    .seh_pushreg %rsi\n"
    "    pushq %rdi\n"
    "    .seh_pushreg %rdi\n"
    "    pushq %r12\n"
    "    .seh_pushreg %r12\n"
    "    pushq %r13\n"
    "    .seh_pushreg %r13\n"
    "    pushq %r14\n"
    "    .seh_pushreg %r14\n"
    "    pushq %r15\n"
    "    .seh_pushreg %r15\n"
    "    subq $0x48, %rsp\n"
    "    .seh_stackalloc 0x48\n"
    "    movaps %xmm6, 0x20(%rsp)\n"
    "    .seh_savexmm %xmm6, 0x20\n"
    "    movaps %xmm7, 0x30(%rsp)\n"
    "    .seh_savexmm %xmm7, 0x30\n"
    "    .seh_endprologue\n"
    "    movabsq $" STR(M_RBX) ", %rbx\n"
    "    movabsq $" STR(M_RSI) ", %rsi\n"
    "    movabsq $" STR(M_RDI) ", %rdi\n"
    "    movabsq $" STR(M_R12) ", %r12\n"
    "    movabsq $" STR(M_R13) ", %r13\n"
    "    movabsq $" STR(M_R14) ", %r14\n"
    "    movabsq $" STR(M_R15) ", %r15\n"
    "    movabsq $" STR(M_RBP) ", %rbp\n"
    "    movdqa magic_xmm6(%rip), %xmm6\n"
    "    movdqa magic_xmm7(%rip), %xmm7\n"
    "    movq %rsp, expect_rsp(%rip)\n"
    "    movq %rcx, %r10\n"
    "    movq %rdx, %rcx\n"
    "    cmpl $0, step_mode(%rip)\n"
    "    je 1f\n"
    "    pushfq\n"
    "    orl $0x100, (%rsp)\n"          /* the trap flag: a single-step exception after  */
    "    popfq\n"                       /* the instruction that follows the popfq        */
    "1:  callq *%r10\n"
    "    .globl drive_ret\n"
    "drive_ret:\n"
    "    movq %rax, last_rax(%rip)\n"
    "    xorl %eax, %eax\n"
    "    movabsq $" STR(M_RBX) ", %r10\n"
    "    cmpq %r10, %rbx\n"
    "    je 1f\n"
    "    orl $0x1, %eax\n"
    "1:  movabsq $" STR(M_RSI) ", %r10\n"
    "    cmpq %r10, %rsi\n"
    "    je 1f\n"
    "    orl $0x2, %eax\n"
    "1:  movabsq $" STR(M_RDI) ", %r10\n"
    "    cmpq %r10, %rdi\n"
    "    je 1f\n"
    "    orl $0x4, %eax\n"
    "1:  movabsq $" STR(M_R12) ", %r10\n"
    "    cmpq %r10, %r12\n"
    "    je 1f\n"
    "    orl $0x8, %eax\n"
    "1:  movabsq $" STR(M_R13) ", %r10\n"
    "    cmpq %r10, %r13\n"
    "    je 1f\n"
    "    orl $0x10, %eax\n"
    "1:  movabsq $" STR(M_R14) ", %r10\n"
    "    cmpq %r10, %r14\n"
    "    je 1f\n"
    "    orl $0x20, %eax\n"
    "1:  movabsq $" STR(M_R15) ", %r10\n"
    "    cmpq %r10, %r15\n"
    "    je 1f\n"
    "    orl $0x40, %eax\n"
    "1:  movabsq $" STR(M_RBP) ", %r10\n"
    "    cmpq %r10, %rbp\n"
    "    je 1f\n"
    "    orl $0x80, %eax\n"
    "1:  movdqa %xmm6, %xmm0\n"
    "    pcmpeqb magic_xmm6(%rip), %xmm0\n"
    "    pmovmskb %xmm0, %r10d\n"
    "    cmpl $0xffff, %r10d\n"
    "    je 1f\n"
    "    orl $0x100, %eax\n"
    "1:  movdqa %xmm7, %xmm0\n"
    "    pcmpeqb magic_xmm7(%rip), %xmm0\n"
    "    pmovmskb %xmm0, %r10d\n"
    "    cmpl $0xffff, %r10d\n"
    "    je 1f\n"
    "    orl $0x200, %eax\n"
    "1:  cmpq expect_rsp(%rip), %rsp\n"
    "    je 1f\n"
    "    orl $0x400, %eax\n"
    "1:  movaps 0x20(%rsp), %xmm6\n"
    "    movaps 0x30(%rsp), %xmm7\n"
    "    addq $0x48, %rsp\n"
    "    popq %r15\n"
    "    popq %r14\n"
    "    popq %r13\n"
    "    popq %r12\n"
    "    popq %rdi\n"
    "    popq %rsi\n"
    "    popq %rbx\n"
    "    popq %rbp\n"
    "    ret\n"
    "    .seh_endproc\n"

    /* Pushes and a fixed allocation, no frame pointer. The load is the first instruction
     * of a basic block (a jump target), so the rewrite moves it. */
    "    .p2align 4\n"
    "    .globl f_body\n"
    "    .def f_body; .scl 2; .type 32; .endef\n"
    "    .seh_proc f_body\n"
    "f_body:\n"
    "    pushq %rbx\n"
    "    .seh_pushreg %rbx\n"
    "    pushq %rsi\n"
    "    .seh_pushreg %rsi\n"
    "    subq $0x28, %rsp\n"
    "    .seh_stackalloc 0x28\n"
    "    .seh_endprologue\n"
    "    xorl %ebx, %ebx\n"
    "    xorl %esi, %esi\n"
    "    jmp 2f\n"
    "2:  movq (%rcx), %rax\n"
    "    addq $1, %rax\n"
    "    addq $0x28, %rsp\n"
    "    popq %rsi\n"
    "    popq %rbx\n"
    "    ret\n"
    "    .seh_endproc\n"

    /* A frame pointer, and a stack pointer that moves after the prologue. */
    "    .p2align 4\n"
    "    .globl f_fp\n"
    "    .def f_fp; .scl 2; .type 32; .endef\n"
    "    .seh_proc f_fp\n"
    "f_fp:\n"
    "    pushq %rbp\n"
    "    .seh_pushreg %rbp\n"
    "    pushq %rbx\n"
    "    .seh_pushreg %rbx\n"
    "    subq $0x28, %rsp\n"
    "    .seh_stackalloc 0x28\n"
    "    leaq 0x20(%rsp), %rbp\n"
    "    .seh_setframe %rbp, 0x20\n"
    "    .seh_endprologue\n"
    "    xorl %ebx, %ebx\n"
    "    subq $0x40, %rsp\n"
    "    jmp 2f\n"
    "2:  movq (%rcx), %rax\n"
    "    addq $1, %rax\n"
    "    leaq 0x8(%rbp), %rsp\n"
    "    popq %rbx\n"
    "    popq %rbp\n"
    "    ret\n"
    "    .seh_endproc\n"

    /* The load is in the first block, with the prologue half done: rbx is pushed (and
     * already overwritten), the allocation has not happened. */
    "    .p2align 4\n"
    "    .globl f_first\n"
    "    .def f_first; .scl 2; .type 32; .endef\n"
    "    .seh_proc f_first\n"
    "f_first:\n"
    "    pushq %rbx\n"
    "    .seh_pushreg %rbx\n"
    "    xorl %ebx, %ebx\n"
    "    movq (%rcx), %rax\n"
    "    subq $0x20, %rsp\n"
    "    .seh_stackalloc 0x20\n"
    "    .seh_endprologue\n"
    "    addq $1, %rax\n"
    "    addq $0x20, %rsp\n"
    "    popq %rbx\n"
    "    ret\n"
    "    .seh_endproc\n"

    /* The load is the very first instruction: nothing is saved yet. */
    "    .p2align 4\n"
    "    .globl f_first0\n"
    "    .def f_first0; .scl 2; .type 32; .endef\n"
    "    .seh_proc f_first0\n"
    "f_first0:\n"
    "    movq (%rcx), %rax\n"
    "    pushq %rbx\n"
    "    .seh_pushreg %rbx\n"
    "    subq $0x20, %rsp\n"
    "    .seh_stackalloc 0x20\n"
    "    .seh_endprologue\n"
    "    xorl %ebx, %ebx\n"
    "    addq $1, %rax\n"
    "    addq $0x20, %rsp\n"
    "    popq %rbx\n"
    "    ret\n"
    "    .seh_endproc\n"

    /* The load is in the first block but behind the whole (four byte) prologue. */
    "    .p2align 4\n"
    "    .globl f_firstb\n"
    "    .def f_firstb; .scl 2; .type 32; .endef\n"
    "    .seh_proc f_firstb\n"
    "f_firstb:\n"
    "    subq $0x28, %rsp\n"
    "    .seh_stackalloc 0x28\n"
    "    .seh_endprologue\n"
    "    movq (%rcx), %rax\n"
    "    addq $1, %rax\n"
    "    addq $0x28, %rsp\n"
    "    ret\n"
    "    .seh_endproc\n"

    /* Registers saved with moves into the frame instead of pushes, no frame pointer. */
    "    .p2align 4\n"
    "    .globl f_save\n"
    "    .def f_save; .scl 2; .type 32; .endef\n"
    "    .seh_proc f_save\n"
    "f_save:\n"
    "    subq $0x48, %rsp\n"
    "    .seh_stackalloc 0x48\n"
    "    movq %rbx, 0x20(%rsp)\n"
    "    .seh_savereg %rbx, 0x20\n"
    "    movaps %xmm6, 0x30(%rsp)\n"
    "    .seh_savexmm %xmm6, 0x30\n"
    "    .seh_endprologue\n"
    "    xorl %ebx, %ebx\n"
    "    pxor %xmm6, %xmm6\n"
    "    jmp 2f\n"
    "2:  movq (%rcx), %rax\n"
    "    addq $1, %rax\n"
    "    movaps 0x30(%rsp), %xmm6\n"
    "    movq 0x20(%rsp), %rbx\n"
    "    addq $0x48, %rsp\n"
    "    ret\n"
    "    .seh_endproc\n"

    /* A leaf function: no frame, and no function table entry at all. */
    "    .p2align 4\n"
    "    .globl f_leaf\n"
    "    .def f_leaf; .scl 2; .type 32; .endef\n"
    "f_leaf:\n"
    "    movl (%rcx), %eax\n"
    "    addl 4(%rcx), %eax\n"
    "    ret\n"

    /* A call through a pointer as the last instruction of a moved window. The rewrite turns
     * it into a push of the return address and a jump, and it is the jump that faults. */
    "    .p2align 4\n"
    "    .globl f_calltail\n"
    "    .def f_calltail; .scl 2; .type 32; .endef\n"
    "    .seh_proc f_calltail\n"
    "f_calltail:\n"
    "    pushq %rbx\n"
    "    .seh_pushreg %rbx\n"
    "    subq $0x20, %rsp\n"
    "    .seh_stackalloc 0x20\n"
    "    .seh_endprologue\n"
    "    xorl %ebx, %ebx\n"
    "    jmp 2f\n"
    "2:  movq %rcx, %r10\n"
    "    callq *(%r10)\n"
    "    addq $0x20, %rsp\n"
    "    popq %rbx\n"
    "    ret\n"
    "    .seh_endproc\n"

    "    .p2align 4\n"
    "    .globl f_five\n"
    "    .def f_five; .scl 2; .type 32; .endef\n"
    "f_five:\n"
    "    movl $5, %eax\n"
    "    ret\n"
);

/* Compiled code: the same checks on what the compiler itself emits, with and without a
 * frame pointer. `fold` keeps them from being leaf functions. */
__attribute__((noinline)) static int fold(int a, int b) { return a * 31 + b; }

__attribute__((noinline, optimize("O2"))) int c_o2(int *p, int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) acc = fold(acc, i);
    if (n & 1) acc += *p;
    return fold(acc, n);
}

__attribute__((noinline, optimize("O0"))) int c_o0(int *p, int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) acc = fold(acc, i);
    if (n & 1) acc += *p;
    return fold(acc, n);
}

/* A compiled leaf: the compiler still gives it a function table entry, with no unwind codes. */
__attribute__((noinline, optimize("O2"))) int c_leaf(int *p) { return p[1] + p[0]; }

struct c_args {
    int *p;
    int n;
};
static uint64_t call_c_o2(struct c_args *a) { return (uint64_t)c_o2(a->p, a->n); }
static uint64_t call_c_o0(struct c_args *a) { return (uint64_t)c_o0(a->p, a->n); }

/* ---- the handler ---- */

enum { MODE_IDLE, MODE_FAULT, MODE_STEP };
static int mode;
static int in_handler;
/* Where the program was when the handler was entered, for the message of a fault in it. */
static uint64_t handled_rva;

static struct {
    int faults;
    int reached;     /* the walk arrived at drive_ret */
    int rsp_ok;
    int regs_ok;
    int entry;       /* the interrupted address has a function table entry */
    int frames;      /* frames walked */
    uint64_t rva;    /* where the fault was */
} fault;

#define MAX_BAD 96
static struct {
    long steps;
    long ok;
    long with_entry_bad;   /* an entry was found and the walk was wrong: wrong unwind data */
    long no_entry;         /* no entry: the instruction is treated as part of a leaf function */
    long no_entry_bad;     /* ... and that was wrong */
    long faulted;          /* wrong walks in which the unwinder of the system faulted */
    int bad_count;         /* distinct instructions with a wrong walk */
    uint64_t bad[MAX_BAD]; /* their RVAs */
} step;

static uint64_t rva_of(uint64_t address) { return address - (uint64_t)GetModuleHandleA(NULL); }

static void note_bad(uint64_t rva) {
    for (int i = 0; i < step.bad_count; i++)
        if (step.bad[i] == rva) return;
    if (step.bad_count < MAX_BAD) step.bad[step.bad_count++] = rva;
}

static int stack_ok(uint64_t sp) {
    NT_TIB *tib = (NT_TIB *)NtCurrentTeb();
    return (sp & 7) == 0 && sp >= (uint64_t)tib->StackLimit && sp + 8 <= (uint64_t)tib->StackBase;
}

static int regs_match(const CONTEXT *c) {
    return c->Rbx == M_RBX && c->Rsi == M_RSI && c->Rdi == M_RDI && c->R12 == M_R12 &&
           c->R13 == M_R13 && c->R14 == M_R14 && c->R15 == M_R15 && c->Rbp == M_RBP &&
           memcmp(&c->Xmm6, magic_xmm6, 16) == 0 && memcmp(&c->Xmm7, magic_xmm7, 16) == 0;
}

/* A walk of a `step` run that faults is taken up again at `walk_from`, as one that went
 * wrong: RtlCaptureContext comes back a second time then, which the compiler has to be
 * told, and what is read after that is static and volatile. */
NTSYSAPI VOID NTAPI RtlCaptureContext(PCONTEXT) __attribute__((returns_twice));
static CONTEXT walk_from;
static volatile int walk_guarded; /* a fault inside the handler is the walk's */
static volatile int walk_faulted;
static volatile int walk_frames;
static volatile int walk_has_entry;
static int trip_walks;            /* the `trip` run: every walk faults in its first frame */

/* Walk from `c` towards drive_ret. Returns the number of frames walked, or -1. */
static int walk(CONTEXT *c, volatile int *first_has_entry) {
    for (int frames = 0; frames < 8; frames++) {
        if (c->Rip == (uint64_t)drive_ret) return frames;
        if (!stack_ok(c->Rsp)) return -1;
        DWORD64 base = 0;
        PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(c->Rip, &base, NULL);
        if (frames == 0) *first_has_entry = entry != NULL;
        /* What the unwinder does with a frame register that holds no address. */
        if (trip_walks) c->Rip = *(volatile uint64_t *)M_RBP;
        if (entry == NULL) {
            /* What the system does for an address without an entry: a leaf function. */
            c->Rip = *(uint64_t *)c->Rsp;
            c->Rsp += 8;
        } else {
            PVOID handler_data;
            DWORD64 establisher;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c->Rip, entry, c, &handler_data,
                             &establisher, NULL);
        }
    }
    return -1;
}

static LONG CALLBACK on_exception(PEXCEPTION_POINTERS info) {
    DWORD code = info->ExceptionRecord->ExceptionCode;
    CONTEXT *live = info->ContextRecord;
    if (in_handler && walk_guarded) {
        walk_guarded = 0;
        walk_faulted = 1;
        *live = walk_from;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (in_handler) {
        /* Where it happened and what address it was about say whose fault it is: the
         * unwinder of the system's, or an entry that sent it somewhere. */
        const EXCEPTION_RECORD *r = info->ExceptionRecord;
        printf("FAIL: exception 0x%lx inside the handler, at %p (the program is at %p), about "
               "address %p, while unwinding from rva %llx\n",
               code, r->ExceptionAddress, (void *)GetModuleHandleA(NULL),
               r->NumberParameters >= 2 ? (void *)r->ExceptionInformation[1] : NULL,
               (unsigned long long)handled_rva);
        ExitProcess(4);
    }
    handled_rva = rva_of(live->Rip);
    if (mode == MODE_FAULT && code == EXCEPTION_ACCESS_VIOLATION) {
        in_handler = 1;
        CONTEXT c = *live;
        fault.faults++;
        fault.entry = 0;
        fault.rva = rva_of(live->Rip);
        fault.frames = walk(&c, &fault.entry);
        fault.reached = fault.frames >= 0;
        fault.rsp_ok = fault.reached && c.Rsp == expect_rsp;
        fault.regs_ok = fault.reached && regs_match(&c);
        in_handler = 0;
        if (!fault.reached) {
            printf("FAIL: the unwinder did not get from the fault back to the caller\n");
            ExitProcess(3);
        }
        /* Carry on in `drive`, as if the function had returned, with what the unwinder says
         * the caller's registers are. */
        c.Rax = 0x7e57;
        *live = c;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (mode == MODE_STEP && code == EXCEPTION_SINGLE_STEP) {
        if (live->Rip == (uint64_t)drive_ret) return EXCEPTION_CONTINUE_EXECUTION;
        in_handler = 1;
        CONTEXT c = *live;
        walk_has_entry = 0;
        walk_frames = -1;
        walk_faulted = 0;
        RtlCaptureContext(&walk_from);
        if (!walk_faulted) {
            walk_guarded = 1;
            walk_frames = walk(&c, &walk_has_entry);
            walk_guarded = 0;
        } else {
            step.faulted++;
        }
        int has_entry = walk_has_entry;
        int good = walk_frames >= 0 && c.Rsp == expect_rsp && regs_match(&c);
        step.steps++;
        if (!has_entry) step.no_entry++;
        if (good) {
            step.ok++;
        } else {
            if (has_entry) step.with_entry_bad++;
            else step.no_entry_bad++;
            note_bad(rva_of(live->Rip));
        }
        in_handler = 0;
        live->EFlags |= 0x100;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static void run_fault(const char *name, void *fn, void *bad_arg) {
    memset(&fault, 0, sizeof fault);
    mode = MODE_FAULT;
    uint64_t mask = drive(fn, bad_arg);
    mode = MODE_IDLE;
    printf("fault %-10s caught=%d reached=%d rsp=%d regs=%d resumed_rax=%llx clobbered=%llx\n",
           name, fault.faults, fault.reached, fault.rsp_ok, fault.regs_ok,
           (unsigned long long)last_rax, (unsigned long long)mask);
    printf("# fault %-10s entry=%d frames=%d fault_rva=%llx\n", name, fault.entry, fault.frames,
           (unsigned long long)fault.rva);
}

static void run_step(const char *name, void *fn, void *good_arg) {
    memset(&step, 0, sizeof step);
    mode = MODE_STEP;
    step_mode = 1;
    uint64_t mask = drive(fn, good_arg);
    step_mode = 0;
    mode = MODE_IDLE;
    printf("step  %-10s returned=%llx clobbered=%llx wrong_with_entry=%ld\n", name,
           (unsigned long long)last_rax, (unsigned long long)mask, step.with_entry_bad);
    printf("# step  %-10s steps=%ld ok=%ld no_entry=%ld no_entry_bad=%ld faulted=%ld bad=", name,
           step.steps, step.ok, step.no_entry, step.no_entry_bad, step.faulted);
    for (int i = 0; i < step.bad_count; i++)
        printf("%s%llx", i ? "," : "", (unsigned long long)step.bad[i]);
    printf("\n");
}

/* Usage: probe behind | first | step | trip
 *   behind  faults at instructions behind the prologue of their function (and in leaf code)
 *   first   faults in the first block of a function, with the prologue partly run
 *   step    every function single-stepped from its first instruction to its return
 *   trip    one function single-stepped, and every walk made to fault, as the unwinder of
 *           the system does when a walk has gone wrong */
int main(int argc, char **argv) {
    static uint64_t words[2] = {41, 1};
    static int ints[2] = {40, 2};
    static void *good_slot = (void *)f_five;
    static struct c_args c_bad = {NULL, 5};
    static struct c_args c_good = {ints, 5};
    const char *group = argc > 1 ? argv[1] : "";

    setvbuf(stdout, NULL, _IONBF, 0);
    AddVectoredExceptionHandler(1, on_exception);

    if (!strcmp(group, "behind")) {
        run_fault("body", f_body, NULL);
        run_fault("fp", f_fp, NULL);
        run_fault("save", f_save, NULL);
        run_fault("leaf", f_leaf, NULL);
        run_fault("calltail", f_calltail, NULL);
        run_fault("c_leaf", c_leaf, NULL);
        run_fault("c_o2", call_c_o2, &c_bad);
        run_fault("c_o0", call_c_o0, &c_bad);
    } else if (!strcmp(group, "first")) {
        run_fault("first", f_first, NULL);
        run_fault("first0", f_first0, NULL);
        run_fault("firstb", f_firstb, NULL);
    } else if (!strcmp(group, "step")) {
        run_step("body", f_body, words);
        run_step("fp", f_fp, words);
        run_step("first", f_first, words);
        run_step("first0", f_first0, words);
        run_step("firstb", f_firstb, words);
        run_step("save", f_save, words);
        run_step("leaf", f_leaf, ints);
        run_step("calltail", f_calltail, &good_slot);
        run_step("c_leaf", c_leaf, ints);
        run_step("c_o2", call_c_o2, &c_good);
        run_step("c_o0", call_c_o0, &c_good);
    } else if (!strcmp(group, "trip")) {
        trip_walks = 1;
        run_step("body", f_body, words);
        trip_walks = 0;
    } else {
        printf("usage: probe behind|first|step|trip\n");
        return 2;
    }
    printf("done\n");
    return 0;
}
