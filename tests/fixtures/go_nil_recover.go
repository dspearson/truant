// Nil-pointer panics in functions of many shapes, each recovered several frames up, with
// deferred calls in between that have to run in order.
package main

import (
	"fmt"
	"os"
	"strings"
)

type node struct {
	next *node
	val  int
	arr  [6]int
	name string
}

var trail []string

//go:noinline
func note(s string) { trail = append(trail, s) }

//go:noinline
func helper(x int) int { return x*3 + 1 }

// The dereference is the first instruction after a branch; nothing was called before it.
//
//go:noinline
func early(n *node, k int) int {
	s := 0
	if k > 2 {
		s = n.val
	}
	return helper(s) + helper(k)
}

// A call comes first, so the link register points into this function when the load faults.
//
//go:noinline
func afterCall(n *node, k int) int {
	s := helper(k)
	if s > 2 {
		s += n.val
	}
	return helper(s)
}

// A large frame.
//
//go:noinline
func bigFrame(n *node, k int) int {
	var buf [40]int
	for i := range buf {
		buf[i] = helper(i + k)
	}
	if buf[3] > 0 {
		buf[1] = n.arr[k%6]
	}
	return buf[1] + buf[39]
}

// A large frame, and the load faults before anything was called.
//
//go:noinline
func earlyBig(n *node, k int) int {
	var buf [40]int
	if k > 2 {
		buf[1] = n.val
	}
	for i := range buf {
		buf[i] += helper(i + k)
	}
	return buf[1] + buf[39]
}

// A store, in a loop.
//
//go:noinline
func storeLoop(n *node, k int) int {
	s := 0
	for i := 0; i < k; i++ {
		if i&1 == 1 {
			n.arr[i%6] = i
		}
		s = helper(s)
	}
	return s
}

// A leaf without a frame.
//
//go:noinline
func leaf(n *node) int { return n.next.val + len(n.name) }

// Through an interface and a method value.
type shape interface{ area(k int) int }

func (n *node) area(k int) int {
	if k > 1 {
		return n.val * k
	}
	return k
}

//go:noinline
func viaInterface(s shape, k int) int { return s.area(k) + helper(k) }

//go:noinline
func middle(name string, f func() int) int {
	defer note("middle " + name)
	var pad [24]int
	pad[5] = helper(len(name))
	r := f()
	return r + pad[5]
}

//go:noinline
func outer(name string, f func() int) (r int, msg string) {
	defer func() {
		note("outer " + name)
		if x := recover(); x != nil {
			msg = fmt.Sprint(x)
		}
	}()
	return middle(name, f) + 1, "no panic"
}

func main() {
	good := &node{val: 7, next: &node{val: 2}, name: "abc"}
	var bad *node
	half := &node{val: 1}
	cases := []struct {
		name string
		f    func() int
	}{
		{"early good", func() int { return early(good, 5) }},
		{"early bad", func() int { return early(bad, 5) }},
		{"afterCall good", func() int { return afterCall(good, 5) }},
		{"afterCall bad", func() int { return afterCall(bad, 5) }},
		{"bigFrame good", func() int { return bigFrame(good, 4) }},
		{"bigFrame bad", func() int { return bigFrame(bad, 4) }},
		{"earlyBig good", func() int { return earlyBig(good, 4) }},
		{"earlyBig bad", func() int { return earlyBig(bad, 4) }},
		{"storeLoop good", func() int { return storeLoop(good, 7) }},
		{"storeLoop bad", func() int { return storeLoop(bad, 7) }},
		{"leaf good", func() int { return leaf(good) }},
		{"leaf half", func() int { return leaf(half) }},
		{"leaf bad", func() int { return leaf(bad) }},
		{"interface good", func() int { return viaInterface(good, 3) }},
		{"interface bad", func() int { return viaInterface(bad, 3) }},
		{"nil interface", func() int { var s shape; return viaInterface(s, 3) }},
		{"nil func", func() int { var f func() int; return f() }},
	}
	for round := 0; round < 3; round++ {
		for _, c := range cases {
			trail = trail[:0]
			r, msg := outer(c.name, c.f)
			fmt.Printf("%d %-15s %4d %-70s %s\n", round, c.name, r, msg, strings.Join(trail, ", "))
		}
	}
	if len(os.Args) > 1 {
		fmt.Println(early(bad, 5))
	}
}
