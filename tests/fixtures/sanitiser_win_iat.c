/* Does the Windows heap sanitiser DLL take over the allocator of a program, whichever C runtime
 * DLL the program imports it from?
 *
 * The DLL patches the import table of the program: the entries for malloc, free, calloc and
 * realloc in the C runtime's DLL. It used to recognise that DLL by the first two letters of its
 * name ("uc" or "ms"). A program built for the Universal CRT (Visual C++ 2015 and later, and
 * MinGW with -mcrtdll=ucrt) imports its allocator from api-ms-win-crt-heap-l1-1-0.dll, which
 * starts with "ap": such a program was left alone, and nothing said so.
 *
 * This program is not built with the harness prelude (which would call the DLL directly): it
 * calls malloc, calloc, realloc and free as ordinary imports, and loads the DLL by hand (the
 * real thing gets it through an import added to the program, which has the same effect: the
 * loader runs the DLL's DllMain). Then it writes one byte past a 16-byte block. With the DLL
 * in charge that byte lands on the guard page and the program dies with exit code 139; if the
 * imports were not taken over it survives and says so.
 *
 * usage: sanitiser_win_iat <function>   malloc, calloc or realloc: how the block is made */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static LONG WINAPI on_fault(EXCEPTION_POINTERS *info)
{
    (void)info;
    ExitProcess(139);
    return EXCEPTION_EXECUTE_HANDLER;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *how = argc > 1 ? argv[1] : "malloc";
    SetUnhandledExceptionFilter(on_fault);
    if (!LoadLibraryA(TRUANT_DLL)) {
        printf("cannot load %s (error %lu)\n", TRUANT_DLL, GetLastError());
        return 97;
    }

    volatile char *p;
    if (strcmp(how, "calloc") == 0)
        p = calloc(1, 16);
    else if (strcmp(how, "realloc") == 0)
        p = realloc(malloc(8), 16);
    else
        p = malloc(16);
    if (!p)
        return 2;
    p[0] = 1;
    p[16] = 1; /* one byte past the end */
    /* Not freed: after an overflow the heap of the C runtime may not be in one piece. */
    printf("SURVIVED\n");
    return 0;
}
