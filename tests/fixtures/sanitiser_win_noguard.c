/* What the Windows heap sanitiser DLL does when the guard page of a new block cannot be
 * protected: say so and stop, not hand out a block without a guard (the DLL used to ignore
 * the result of VirtualProtect, so every overflow of such a block went unnoticed).
 *
 * VirtualProtect hardly ever fails on demand, so the program points the DLL's own import of
 * it at a function that fails (the same way the DLL patches the imports of the program), after
 * one block has been allocated while everything worked. Built with the harness prelude, which
 * maps malloc and free onto the DLL's exports.
 *
 * Exit status 77 means the import could not be found. */
#include <stdio.h>
#include <string.h>

static BOOL WINAPI failing_protect(LPVOID address, SIZE_T size, DWORD protection, PDWORD old)
{
    (void)address;
    (void)size;
    (void)protection;
    (void)old;
    SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    return FALSE;
}

/* Point the import of `function` in `dll`'s import table at `replacement`. */
static int hook_import(HMODULE dll, const char *function, void *replacement)
{
    char *base = (char *)dll;
    IMAGE_DOS_HEADER *dos = (IMAGE_DOS_HEADER *)base;
    IMAGE_NT_HEADERS *nt = (IMAGE_NT_HEADERS *)(base + dos->e_lfanew);
    DWORD rva = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress;
    if (!rva)
        return 0;
    for (IMAGE_IMPORT_DESCRIPTOR *imp = (IMAGE_IMPORT_DESCRIPTOR *)(base + rva); imp->Name; imp++) {
        IMAGE_THUNK_DATA *names =
            (IMAGE_THUNK_DATA *)(base + (imp->OriginalFirstThunk ? imp->OriginalFirstThunk
                                                                  : imp->FirstThunk));
        IMAGE_THUNK_DATA *slots = (IMAGE_THUNK_DATA *)(base + imp->FirstThunk);
        for (; names->u1.AddressOfData; names++, slots++) {
            if (names->u1.Ordinal & IMAGE_ORDINAL_FLAG)
                continue;
            IMAGE_IMPORT_BY_NAME *by_name = (IMAGE_IMPORT_BY_NAME *)(base + names->u1.AddressOfData);
            if (strcmp((const char *)by_name->Name, function) != 0)
                continue;
            DWORD old;
            VirtualProtect(&slots->u1.Function, sizeof(void *), PAGE_READWRITE, &old);
            slots->u1.Function = (ULONG_PTR)replacement;
            VirtualProtect(&slots->u1.Function, sizeof(void *), old, &old);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    /* While VirtualProtect works, blocks are guarded and everything is fine. */
    char *ok = malloc(100);
    if (!ok)
        return 2;
    memset(ok, 1, 100);
    free(ok);
    printf("before\n");

    HMODULE dll = GetModuleHandleA(TRUANT_DLL);
    if (!dll || !hook_import(dll, "VirtualProtect", (void *)failing_protect)) {
        printf("cannot hook the DLL's VirtualProtect\n");
        return 77;
    }

    char *p = malloc(100);
    /* Not reached with the DLL fixed: it ends the process in malloc. */
    printf("SURVIVED %p\n", (void *)p);
    return 0;
}
