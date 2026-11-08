    .intel_syntax noprefix
    .text
    .globl g
    .type g,@function
g:  mov eax, 7
    ret
    .size g, .-g
    # h begins with a five-byte call, so its hook window is exactly that call.
    .globl h
    .type h,@function
h:  call g
    add eax, 1
    ret
    .size h, .-h
    .globl main
    .type main,@function
main:
    push rbx
    call h                     # returns 8
    pop rbx
    ret
    .size main, .-main
    .section .note.GNU-stack,"",@progbits
