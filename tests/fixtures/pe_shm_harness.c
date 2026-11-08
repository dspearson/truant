/* Stand-in for a Windows fuzzer: it plays the part afl-fuzz plays on Linux.
 *
 * It creates the named file mapping "afl_shm_<id>" (64 KiB, the coverage bitmap), puts <id>
 * in __AFL_SHM_ID, runs the target with the remaining arguments, and reports how many bytes
 * of the bitmap the target set, plus the target's exit code:
 *
 *     pe_shm_harness.exe <target.exe> [args...]
 *     -> "edges=<n> exit=<code>"
 *
 * The target is started with CreateProcess and inherits this process's handles, so its
 * stdout/stderr go to the same place as ours.
 */
#include <windows.h>
#include <stdio.h>
#include <string.h>

#define MAP_SIZE 65536

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s target.exe [args...]\n", argv[0]);
        return 2;
    }

    /* Build the command line from argv[1..]. */
    char cmdline[4096];
    cmdline[0] = 0;
    for (int i = 1; i < argc; i++) {
        if (strlen(cmdline) + strlen(argv[i]) + 4 >= sizeof cmdline) {
            fprintf(stderr, "command line too long\n");
            return 2;
        }
        if (i > 1) strcat(cmdline, " ");
        strcat(cmdline, "\"");
        strcat(cmdline, argv[i]);
        strcat(cmdline, "\"");
    }

    DWORD id = GetCurrentProcessId();
    char name[64];
    snprintf(name, sizeof name, "afl_shm_%lu", (unsigned long)id);
    HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, MAP_SIZE, name);
    if (!map) {
        fprintf(stderr, "CreateFileMapping failed: %lu\n", GetLastError());
        return 2;
    }
    volatile unsigned char *bitmap =
        (volatile unsigned char *)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, MAP_SIZE);
    if (!bitmap) {
        fprintf(stderr, "MapViewOfFile failed: %lu\n", GetLastError());
        return 2;
    }
    memset((void *)bitmap, 0, MAP_SIZE);

    char idstr[32];
    snprintf(idstr, sizeof idstr, "%lu", (unsigned long)id);
    SetEnvironmentVariableA("__AFL_SHM_ID", idstr);

    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    memset(&pi, 0, sizeof pi);
    if (!CreateProcessA(NULL, cmdline, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
        fprintf(stderr, "CreateProcess failed: %lu\n", GetLastError());
        return 2;
    }
    DWORD wait = WaitForSingleObject(pi.hProcess, 20000);
    DWORD code = 0;
    if (wait != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 99);
        code = 99;
        fprintf(stderr, "target timed out\n");
    } else {
        GetExitCodeProcess(pi.hProcess, &code);
    }

    int edges = 0;
    for (int i = 0; i < MAP_SIZE; i++)
        if (bitmap[i]) edges++;
    fflush(stdout);
    printf("edges=%d exit=%lu\n", edges, (unsigned long)code);
    fflush(stdout);
    return 0;
}
