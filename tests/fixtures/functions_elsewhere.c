/* Code in two sections: what is a function in the other one, and what is a part of one.
 *
 * Each function of `.text` here begins with two instructions of five bytes together and
 * then jumps to a function in the section `cold_parts`, which has a jump of unknown
 * targets (behind its return, where it never runs). If that is a function, the jump is a
 * call of it that does not come back, and the function in `.text` is patched like any
 * other: one patch over its two first instructions. If nothing says that it is a
 * function, it may be a part of the one that jumps to its start, the jump of unknown
 * targets is a jump of both, and the one in `.text` is patched an instruction at a time:
 * no patch at its start, where no instruction is five bytes long.
 *
 * What says that it is a function: the data points at it, the code of `.text` takes its
 * address or calls it, the code of its own section takes its address or calls it.
 *
 * A jump into the middle of a function there makes the two parts of one function, and so
 * on from there: `to_a_chain` is joined with a function that jumps into the middle of a
 * second one, which has the jump of unknown targets.
 */
#include <stdio.h>

/* A function in `cold_parts` that adds `number` to what it is given in eax. */
#define ELSEWHERE(name, number)                   \
    "    .type " name ", @function\n"             \
    name ":\n"                                    \
    "    .cfi_startproc\n"                        \
    "    add  $" number ", %eax\n"                \
    "    ret\n"                                   \
    "    jmp  *%rax\n"                            \
    "    .cfi_endproc\n"                          \
    "    .size " name ", .-" name "\n"

/* A function in `.text` that goes on at `there` with 1 in eax. */
#define IN_TEXT(name, there)                      \
    "    .globl " name "\n"                       \
    "    .type " name ", @function\n"             \
    name ":\n"                                    \
    "    .cfi_startproc\n"                        \
    "    xor  %eax, %eax\n"                       \
    "    add  $1, %eax\n"                         \
    "    jmp  " there "\n"                        \
    "    .cfi_endproc\n"                          \
    "    .size " name ", .-" name "\n"

long to_pointed_at(void);
long to_taken_in_text(void);
long to_taken_elsewhere(void);
long to_called_in_text(void);
long to_called_elsewhere(void);
long to_nothing_refers(void);
long to_the_interior(void);
long to_a_chain(void);
long named(void);
void *get_taken(void);
long calls_it(void);
long helper(void);
extern long (*const in_data[])(void);

__asm__(
    "    .text\n"
    IN_TEXT("to_pointed_at", "pointed_at")
    IN_TEXT("to_taken_in_text", "taken_in_text")
    IN_TEXT("to_taken_elsewhere", "taken_elsewhere")
    IN_TEXT("to_called_in_text", "called_in_text")
    IN_TEXT("to_called_elsewhere", "called_elsewhere")
    IN_TEXT("to_nothing_refers", "nothing_refers")
    /* Into the middle of a function that has no jump of unknown targets. */
    IN_TEXT("to_the_interior", ".Lquiet_inside")
    /* Into the middle of a function that jumps into the middle of one which has. */
    IN_TEXT("to_a_chain", ".Lfirst_inside")
    /* A function whose part in the other section only its name tells. */
    "    .globl named\n"
    "    .type named, @function\n"
    "named:\n"
    "    .cfi_startproc\n"
    "    xor  %eax, %eax\n"
    "    add  $8, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size named, .-named\n"
    "    .globl get_taken\n"
    "    .type get_taken, @function\n"
    "get_taken:\n"
    "    .cfi_startproc\n"
    "    lea  taken_in_text(%rip), %rax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size get_taken, .-get_taken\n"
    "    .globl calls_it\n"
    "    .type calls_it, @function\n"
    "calls_it:\n"
    "    .cfi_startproc\n"
    "    xor  %eax, %eax\n"
    "    call called_in_text\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size calls_it, .-calls_it\n"
    "\n"
    "    .section cold_parts,\"ax\",@progbits\n"
    ELSEWHERE("pointed_at", "10")
    ELSEWHERE("taken_in_text", "20")
    ELSEWHERE("taken_elsewhere", "30")
    ELSEWHERE("called_in_text", "40")
    ELSEWHERE("called_elsewhere", "50")
    ELSEWHERE("nothing_refers", "60")
    ELSEWHERE("named.cold", "70")
    "    .type quiet, @function\n"
    "quiet:\n"
    "    .cfi_startproc\n"
    "    xor  %eax, %eax\n"
    ".Lquiet_inside:\n"
    "    add  $80, %eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size quiet, .-quiet\n"
    "    .type first_link, @function\n"
    "first_link:\n"
    "    .cfi_startproc\n"
    "    xor  %eax, %eax\n"
    ".Lfirst_inside:\n"
    "    add  $90, %eax\n"
    "    ret\n"
    "    jmp  .Lsecond_inside\n"
    "    .cfi_endproc\n"
    "    .size first_link, .-first_link\n"
    "    .type second_link, @function\n"
    "second_link:\n"
    "    .cfi_startproc\n"
    "    xor  %eax, %eax\n"
    ".Lsecond_inside:\n"
    "    ret\n"
    "    jmp  *%rax\n"
    "    .cfi_endproc\n"
    "    .size second_link, .-second_link\n"
    /* Calls one function of its section and takes the address of another. */
    "    .globl helper\n"
    "    .type helper, @function\n"
    "helper:\n"
    "    .cfi_startproc\n"
    "    xor  %eax, %eax\n"
    "    call called_elsewhere\n"
    "    lea  taken_elsewhere(%rip), %rdx\n"
    "    ret\n"
    "    .cfi_endproc\n"
    "    .size helper, .-helper\n"
    "\n"
    "    .section .data.rel.ro,\"aw\",@progbits\n"
    "    .balign 8\n"
    "    .globl in_data\n"
    "in_data:\n"
    "    .quad pointed_at\n"
    "    .text\n");

/* Code with unwind information, so that the file names most of its text as functions when
 * it has no symbols either. */
__attribute__((noinline)) static void lines(long n) {
    for (long i = 0; i < n; i++) {
        printf("%ld: %ld %ld %ld\n", i, named() + i, named() * i, named() - i);
        printf("%ld; %ld %ld %ld\n", i, named() + i, named() * i, named() - i);
        printf("%ld, %ld %ld %ld\n", i, named() ^ i, named() | i, named() & i);
        printf("%ld. %ld %ld %ld\n", i, named() ^ i, named() | i, named() & i);
    }
}

int main(void) {
    lines(2);
    printf("%ld %ld %ld\n", to_pointed_at(), to_taken_in_text(), to_taken_elsewhere());
    printf("%ld %ld %ld\n", to_called_in_text(), to_called_elsewhere(), to_nothing_refers());
    printf("%ld %ld %d\n", to_the_interior(), named(), get_taken() != 0);
    printf("%ld %ld %d\n", calls_it(), helper(), in_data[0] != 0);
    printf("%ld\n", to_a_chain());
    return 0;
}
