/* Blocks the Windows heap sanitiser DLL did not allocate.
 *
 * The DLL replaces malloc, calloc, realloc and free by patching the imports of the program.
 * The C runtime's own functions, _strdup among them, allocate with the runtime's malloc and
 * bypass that patch, so the program ends up resizing and freeing blocks the DLL did not make.
 * The DLL used to take the old size of such a block as 0 when it resized it: the contents
 * were lost and the old block was never freed.
 *
 * Built with the harness prelude, which maps malloc, calloc, realloc and free onto the DLL's
 * exports; _strdup is not mapped, so its blocks come from the runtime. Prints OK or FAIL lines.
 */
#include <stdio.h>
#include <string.h>

static int failures;

static void fail(const char *what)
{
    printf("FAIL: %s\n", what);
    failures++;
}

#define CHECK(cond, what)                                                                      \
    do {                                                                                       \
        if (!(cond))                                                                           \
            fail(what);                                                                        \
    } while (0)

static const char text[] = "a block from the C runtime, not from the sanitiser";

/* 1 MiB of text for a block the runtime gets from the system rather than from its heap. */
static char big[1 << 20];

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    /* Growing keeps the contents. */
    char *p = _strdup(text);
    CHECK(p != NULL, "_strdup");
    if (p) {
        char *q = realloc(p, 5000);
        CHECK(q != NULL, "realloc of a runtime block returned NULL");
        if (q) {
            CHECK(memcmp(q, text, sizeof text) == 0, "realloc of a runtime block lost its data");
            memset(q, 'G', 5000);
            free(q);
        }
    }

    /* So does shrinking. */
    p = _strdup(text);
    CHECK(p != NULL, "_strdup");
    if (p) {
        char *q = realloc(p, 10);
        CHECK(q != NULL && memcmp(q, text, 10) == 0, "shrinking a runtime block lost its data");
        free(q);
    }

    /* A runtime block can be freed through the DLL, and realloc(p, 0) frees it. */
    p = _strdup(text);
    CHECK(p != NULL, "_strdup");
    free(p);
    p = _strdup(text);
    CHECK(p != NULL, "_strdup");
    CHECK(realloc(p, 0) == NULL, "realloc(runtime block, 0) did not return NULL");

    /* A big block of the runtime. */
    memset(big, 'L', sizeof big - 1);
    p = _strdup(big);
    CHECK(p != NULL, "_strdup of 1 MiB");
    if (p) {
        char *q = realloc(p, 2 << 20);
        CHECK(q != NULL && memcmp(q, big, 4096) == 0, "realloc of a large runtime block");
        free(q);
    }

    /* And the DLL's own blocks still work next to them. */
    char *own = malloc(100);
    CHECK(own != NULL, "malloc");
    if (own) {
        memset(own, 'O', 100);
        own = realloc(own, 300);
        int same = own != NULL;
        for (int i = 0; same && i < 100; i++)
            same = own[i] == 'O';
        CHECK(same, "realloc of a block of the DLL lost its data");
        free(own);
    }

    printf(failures ? "FAILED\n" : "OK\n");
    return failures != 0;
}
