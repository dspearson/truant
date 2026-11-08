    .intel_syntax noprefix
    .text
    .globl f
    .type f,@function
f:
    test edi, edi          # 85 ff
    jz   1f                # 74 xx      -> next insn is a block leader at f+4
    add  edi, 1            # 83 c7 01
    imul eax, edi, 3       # 6b c7 03
    ret
1:  xor eax, eax
    ret
    .size f, .-f

    .globl main
    .type main,@function
main:
    push rbx
    mov edi, 5
    call f
    mov ebx, eax
    xor edi, edi
    call f
    add eax, ebx           # f(5)=18, f(0)=0 -> 18
    pop rbx
    ret
    .size main, .-main
    .section .note.GNU-stack,"",@progbits
