# A loop that gets hot, objects, caught exceptions, regular expressions, sorting, a fiber,
# big numbers, a thread, a deep recursion that is caught, and the garbage collector.
def hot(n) = (0...n).reduce(0) { |s, i| (s * 31 + (i ^ (i >> 3))) % 1_000_003 }
out = [hot(600_000)]
caught = 0
2000.times { |i| begin; i % 3 == 0 ? nil.fetch(1) : Integer("bad"); rescue NoMethodError, ArgumentError; caught += 1; end }
out << caught
out << "the quick brown fox".gsub(/(\w)(\w*)/) { $1.upcase + $2 }.split.sort.join("|")
objs = Array.new(100_000) { |i| { k: (i * 7919) % 1009, v: i } }.sort_by { |o| [o[:k], -o[:v]] }
out << "#{objs[0][:v]}:#{objs[-1][:k]}"
fib = Fiber.new { a, b = 0, 1; loop { Fiber.yield a; a, b = b, a + b } }
out << 300.times.map { fib.resume }.last.to_s.length
out << Thread.new { hot(50_000) }.value
def down(n) = down(n + 1)
out << (begin; down(0); rescue SystemStackError; :deep; end)
GC.start
out << (3**200).to_s.length
puts out.join(" ")
