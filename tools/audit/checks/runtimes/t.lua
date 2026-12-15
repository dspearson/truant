local s = 0; for i = 1, 5e6 do s = (s * 31 + bit.bxor(i, bit.rshift(i, 3))) % 1000003 end
local t = {}; for i = 1, 200000 do t[i] = (i * 7919) % 1009 end; table.sort(t)
local ok, err = pcall(function() error({code = 42}) end)
local co = coroutine.wrap(function() for i = 1, 3 do coroutine.yield(i * i) end end)
local ffi = require("ffi"); ffi.cdef("size_t strlen(const char *);")
local function deep(n) return 1 + deep(n + 1) end
local ok2 = pcall(deep, 1)
print(s, t[1], t[200000], err.code, co() + co() + co(), tonumber(ffi.C.strlen("hello")), ok2, ("x"):rep(5):gsub("x", "%0y"), string.format("%5.2f|%x", 3.14159, 255))
