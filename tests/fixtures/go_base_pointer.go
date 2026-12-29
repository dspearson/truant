// A nil pointer in a routine that is written in assembly and keeps its pointer in the BP
// register: the caller recovers from the panic.
package main

import "fmt"

// load adds up what p points to, n times over (in assembly).
func load(p *int, n int) int

//go:noinline
func try(p *int) (said string) {
	defer func() {
		if r := recover(); r != nil {
			said = fmt.Sprint("recovered: ", r)
		}
	}()
	return fmt.Sprint(load(p, 3))
}

func main() {
	x := 14
	fmt.Println(try(&x))
	fmt.Println(try(nil))
}
