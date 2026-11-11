// C++ exceptions across instrumented frames of a Windows program.
//
// MinGW's C++ exceptions on x64 are raised with RaiseException and unwound through the
// function table, like structured exceptions. This program throws through several frames
// with destructors, catches by type, rethrows, and throws out of a deep recursion, and
// prints what happened: a rewritten copy has to print the same and return the same.
//
// No header is included, so that the file can be built by any C++ compiler that targets
// MinGW (see tests/pe_unwind.rs).

extern "C" int printf(const char *, ...);

struct Note {
    const char *what;
    int value;
};

struct Guard {
    const char *name;
    int *log;
    Guard(const char *n, int *l) : name(n), log(l) {}
    ~Guard() {
        ++*log;
        printf("  ~%s\n", name);
    }
};

static int destroyed;

__attribute__((noinline)) static int leaf(int x) {
    Guard g("leaf", &destroyed);
    if (x % 3 == 0) throw x * 7;
    if (x % 3 == 1) throw Note{"note", x};
    return x + 1;
}

__attribute__((noinline)) static int middle(int x) {
    Guard g("middle", &destroyed);
    int r = leaf(x);
    return r * 2;
}

__attribute__((noinline)) static int rethrower(int x) {
    Guard g("rethrower", &destroyed);
    try {
        return middle(x);
    } catch (int e) {
        printf("  rethrow %d\n", e);
        throw;
    }
}

__attribute__((noinline)) static int deep(int n, int limit) {
    Guard g("deep", &destroyed);
    if (n == limit) throw Note{"deep", n};
    return deep(n + 1, limit) + 1;
}

int main() {
    int total = 0;
    for (int i = 0; i < 6; i++) {
        try {
            total += rethrower(i);
            printf("%d: returned\n", i);
        } catch (int e) {
            printf("%d: caught int %d\n", i, e);
            total += e;
        } catch (const Note &n) {
            printf("%d: caught %s %d\n", i, n.what, n.value);
            total += n.value * 100;
        }
    }
    try {
        total += deep(0, 9);
    } catch (const Note &n) {
        printf("deep: caught %s %d\n", n.what, n.value);
        total += n.value;
    }
    printf("destroyed %d total %d\n", destroyed, total);
    return total & 0x7f;
}
