/* Harness prelude for the Windows heap sanitiser DLL. Compiled in front of a shared
 * fixture (`gcc -include sanitiser_win_prelude.h -DTRUANT_DLL=... fixture.c`): it loads the
 * DLL and maps malloc, free, calloc and realloc onto the DLL's own exports, so that the
 * fixture exercises the DLL's allocator directly. Run under wine in the test suite. */
#include <windows.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *(*truant_malloc)(size_t);
static void (*truant_free)(void *);
static void *(*truant_calloc)(size_t, size_t);
static void *(*truant_realloc)(void *, size_t);

__attribute__((constructor)) static void load_sanitiser(void)
{
    HMODULE m = LoadLibraryA(TRUANT_DLL);
    if (!m) {
        fprintf(stderr, "cannot load %s (error %lu)\n", TRUANT_DLL, GetLastError());
        exit(97);
    }
    truant_malloc = (void *(*)(size_t))GetProcAddress(m, "truant_malloc");
    truant_free = (void (*)(void *))GetProcAddress(m, "truant_free");
    truant_calloc = (void *(*)(size_t, size_t))GetProcAddress(m, "truant_calloc");
    truant_realloc = (void *(*)(void *, size_t))GetProcAddress(m, "truant_realloc");
    if (!truant_malloc || !truant_free || !truant_calloc || !truant_realloc) {
        fprintf(stderr, "%s does not export the allocator functions\n", TRUANT_DLL);
        exit(98);
    }
}

#define malloc truant_malloc
#define free truant_free
#define calloc truant_calloc
#define realloc truant_realloc
