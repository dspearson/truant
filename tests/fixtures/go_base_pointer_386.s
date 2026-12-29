#include "textflag.h"

// func load(p *int, n int) int
//
// Code for 32-bit x86 has no frame pointer: BP is a register like the others, and the Go
// compiler uses it as one. The load is where a jump leads, which makes it the start of a
// block.
TEXT ·load(SB), NOSPLIT, $0-12
	MOVL p+0(FP), BP
	MOVL n+4(FP), CX
	XORL AX, AX
again:
	ADDL (BP), AX
	DECL CX
	JNZ  again
	MOVL AX, ret+8(FP)
	RET
