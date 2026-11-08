#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
struct Guard { int id; ~Guard() { std::fputs("", stdout); counter += id; } static int counter; };
int Guard::counter = 0;
__attribute__((noinline)) int leaf(int x) { if (x % 3 == 0) throw std::runtime_error("leaf " + std::to_string(x)); return x * 2; }
__attribute__((noinline)) int mid(int x)  { Guard g{1}; int r = leaf(x); return r + 1; }
__attribute__((noinline)) int mid2(int x) { Guard g{2}; if (x > 5) return mid(x - 1); return mid(x) + mid(x + 1); }
__attribute__((noinline)) int top(int x)  {
    try { return mid2(x); }
    catch (const std::runtime_error &e) { return -(int)std::string(e.what()).size(); }
}
int main() {
    long sum = 0;
    for (int i = 0; i < 60; i++) {
        try { sum += top(i); } catch (...) { sum += 1000; }
    }
    std::printf("sum=%ld guard=%d\n", sum, Guard::counter);
    return 0;
}
