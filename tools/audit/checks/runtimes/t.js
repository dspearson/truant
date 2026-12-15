// A loop that gets hot, objects, caught exceptions, regular expressions, sorting, JSON,
// typed arrays, a generator, promises, a stack overflow that is caught, and WebAssembly.
function hot(n) { let s = 0; for (let i = 0; i < n; i++) { s = (s * 31 + (i ^ (i >>> 3))) % 1000003; } return s; }
let out = [hot(3e6)];
let caught = 0;
for (let i = 0; i < 2000; i++) { try { if (i % 3 === 0) null.x; else JSON.parse("{bad"); } catch (e) { caught++; } }
out.push(caught);
out.push("the quick brown fox".replace(/(\w)(\w*)/g, (m, a, b) => a.toUpperCase() + b).split(" ").sort().join("|"));
const objs = Array.from({ length: 200000 }, (_, i) => ({ k: (i * 7919) % 1009, v: i }));
objs.sort((a, b) => a.k - b.k || b.v - a.v);
out.push(objs[0].v + ":" + objs[199999].k);
const ta = new Float64Array(1e5).map((_, i) => Math.sin(i)); out.push(ta.reduce((a, b) => a + b, 0).toFixed(6));
function* gen() { let a = 0n, b = 1n; for (;;) { yield a; [a, b] = [b, a + b]; } }
let f; let k = 0; for (f of gen()) { if (++k > 300) break; } out.push(String(f).length);
let depth = 0; function down() { depth++; down(); } try { down(); } catch (e) { out.push(e instanceof RangeError); }
const wasm = new Uint8Array([0,97,115,109,1,0,0,0,1,7,1,96,2,127,127,1,127,3,2,1,0,7,7,1,3,97,100,100,0,0,10,9,1,7,0,32,0,32,1,106,11]);
const add = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports.add; let w = 0; for (let i = 0; i < 1e6; i++) w = add(w, i) | 0; out.push(w);
Promise.all([1, 2, 3].map(async (x) => { await null; return x * x; })).then((r) => { out.push(r.join(",")); console.log(out.join(" ")); });
