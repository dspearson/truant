// A program that runs in FIPS 140 mode. At its start the Go runtime makes a sum over the
// code and the data of its cryptographic module, from its memory, and compares it with the
// one that the linker stored: it ends there if the two differ.

//go:debug fips140=on
package main

import (
	"crypto/fips140"
	"crypto/sha256"
	"fmt"
	"os"
)

func main() {
	text := "truant"
	if len(os.Args) > 1 {
		text = os.Args[1]
	}
	fmt.Printf("fips140 %v %x\n", fips140.Enabled(), sha256.Sum256([]byte(text)))
}
