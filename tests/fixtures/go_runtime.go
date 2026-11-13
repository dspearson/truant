// What a Go program does that a C program does not: goroutines on small stacks that grow,
// a garbage collector that stops them from a signal and walks their frames, threads the
// runtime starts by itself, panics that are recovered. The output does not depend on how
// the goroutines are scheduled.
package main

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

type shape interface{ area() float64 }
type rect struct{ w, h float64 }
type circ struct{ r float64 }

func (r rect) area() float64 { return r.w * r.h }
func (c circ) area() float64 { return 3.25 * c.r * c.r }

func classify(n int) string {
	switch n % 12 {
	case 0:
		return "zero"
	case 1:
		return "one"
	case 2:
		return "two"
	case 3:
		return "three"
	case 4:
		return "four"
	case 5:
		return "five"
	case 6:
		return "six"
	case 7:
		return "seven"
	case 8:
		return "eight"
	case 9:
		return "nine"
	case 10:
		return "ten"
	}
	return "eleven"
}

//go:noinline
func deep(n int, pad [96]byte) int {
	if n == 0 {
		return int(pad[0])
	}
	pad[0]++
	return deep(n-1, pad) + 1
}

var errOdd = errors.New("odd")

func mayPanic(i int) (r int, err error) {
	defer func() {
		if x := recover(); x != nil {
			err = fmt.Errorf("recovered: %v", x)
		}
	}()
	switch i % 4 {
	case 0:
		var a []int
		return a[i], nil
	case 1:
		var m map[string]int
		m["x"] = 1
	case 2:
		return 0, errOdd
	}
	return i, nil
}

func main() {
	var wg sync.WaitGroup
	ch := make(chan int, 16)
	results := make([]int, 8)
	var spins atomic.Int64
	stop := make(chan struct{})
	// A loop without calls: the collector has to stop it from a signal.
	go func() {
		x := int64(0)
		for i := int64(0); ; i++ {
			x += i ^ (x >> 3)
			if i&0xfffff == 0 {
				select {
				case <-stop:
					spins.Store(x | 1)
					return
				default:
				}
			}
		}
	}()
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			s := 0
			keep := map[int][]byte{}
			for i := 0; i < 3000; i++ {
				b := make([]byte, 64+i%512)
				b[0] = byte(i)
				if i%7 == 0 {
					keep[i%97] = b
				}
				s += int(b[0]) + deep(i%300, [96]byte{})
				if i%250 == 0 {
					ch <- i
					runtime.Gosched()
				}
			}
			results[g] = s + len(keep)
		}(g)
	}
	go func() { wg.Wait(); close(ch) }()
	n := 0
	for range ch {
		n++
		runtime.GC()
	}
	close(stop)
	for spins.Load() == 0 {
		runtime.Gosched()
	}
	shapes := []shape{rect{2, 3}, circ{2}, rect{1, 1}}
	sort.Slice(shapes, func(i, j int) bool { return shapes[i].area() < shapes[j].area() })
	var sb strings.Builder
	for i := 0; i < 30; i++ {
		sb.WriteString(classify(i))
		sb.WriteByte(' ')
	}
	perr := 0
	for i := 0; i < 40; i++ {
		if _, err := mayPanic(i); err != nil {
			perr++
		}
	}
	fmt.Println("messages", n, "results", results, "panics", perr)
	fmt.Printf("areas %.2f %.2f %.2f\n", shapes[0].area(), shapes[1].area(), shapes[2].area())
	fmt.Println(sb.String())
	if len(os.Args) > 1 {
		var p *int
		fmt.Println(*p)
	}
}
