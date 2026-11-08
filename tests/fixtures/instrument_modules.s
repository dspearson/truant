    .intel_syntax noprefix
    .text
    .globl alpha_fn
    .type alpha_fn,@function
alpha_fn:
    test edi, edi          # 2
    jz 1f                  # 2
    lea eax, [rdi+rdi*2]   # 3
    add eax, 7             # 3
    ret                    # 1
1:  ret                    # 1 byte block (jz target) immediately followed by beta_fn
    .size alpha_fn, .-alpha_fn
    .globl beta_fn
    .type beta_fn,@function
beta_fn:
    mov eax, 42            # 5 bytes
    ret
    .size beta_fn, .-beta_fn
    .globl main
    .type main,@function
main:
    push rbx
    mov edi, 1
    call alpha_fn          # 10
    mov ebx, eax
    call beta_fn           # 42
    add eax, ebx           # 52
    pop rbx
    ret
    .size main, .-main
    .section .note.GNU-stack,"",@progbits
