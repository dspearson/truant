#include "textflag.h"

// func load(p *int, n int) int
//
// The routine has a frame, so the assembler saves BP at its start and puts it back at
// its end, and the routine is free to keep a pointer there (the block function of MD5
// does the same). The load is where a jump leads, which makes it the start of a block.
TEXT ·load(SB), NOSPLIT, $8-24
	MOVQ p+0(FP), BP
	MOVQ n+8(FP), CX
	XORQ AX, AX
again:
	ADDQ (BP), AX
	DECQ CX
	JNZ  again
	MOVQ AX, ret+16(FP)
	RET
