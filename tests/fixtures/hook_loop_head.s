    .intel_syntax noprefix
    .text
    .globl g
    .type g,@function
g:                              # int g(int *p, int n): sum of p[0..n)
    xor eax, eax                # 31 c0        (g+0)
1:  add eax, [rdi]              # 03 07        (g+2)  <- loop head: branch target inside a 5-byte window
    add rdi, 4                  # 48 83 c7 04  (g+4)
    dec esi                     # ff ce
    jnz 1b                      # 75 f6
    ret
    .size g, .-g

    .globl main
    .type main,@function
main:
    sub rsp, 24
    mov dword ptr [rsp], 1
    mov dword ptr [rsp+4], 2
    mov dword ptr [rsp+8], 3
    mov dword ptr [rsp+12], 4
    mov rdi, rsp
    mov esi, 4
    call g                      # 10
    add rsp, 24
    ret
    .size main, .-main
    .section .note.GNU-stack,"",@progbits
