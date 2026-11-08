/* Runs one Windows program for many argument lists inside a single wine session.
 *
 * Starting wine costs more than a second, and a test of the sanitiser DLL wants hundreds of
 * runs (a 1-byte overflow at every block size, for two operations). This runner starts the
 * program for every case itself and prints, for each case, what the program wrote followed
 * by a line "[<case>] exit=<code>".
 *
 * usage: runner <program.exe> <case>...
 *   a case is the argument list of one run with the arguments joined by ':'
 *   (for example "17:free:1" runs `program.exe 17 free 1`) */
#include <windows.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv)
{
    HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    for (int i = 2; i < argc; i++) {
        char cmd[512];
        size_t n = (size_t)snprintf(cmd, sizeof cmd, "\"%s\" ", argv[1]);
        for (const char *p = argv[i]; *p && n + 2 < sizeof cmd; p++)
            cmd[n++] = (*p == ':') ? ' ' : *p;
        cmd[n] = '\0';

        /* The program's stdout and stderr both come back through ours, in order. */
        fflush(stdout);
        SetHandleInformation(out, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        STARTUPINFOA si;
        memset(&si, 0, sizeof si);
        si.cb = sizeof si;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = out;
        si.hStdError = out;
        PROCESS_INFORMATION pi;
        if (!CreateProcessA(NULL, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
            printf("[%s] cannot start (error %lu)\n", argv[i], GetLastError());
            continue;
        }
        DWORD code = 0xdead;
        if (WaitForSingleObject(pi.hProcess, 60000) != WAIT_OBJECT_0)
            TerminateProcess(pi.hProcess, 0xdead);
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        printf("[%s] exit=%lu\n", argv[i], code);
        fflush(stdout);
    }
    return 0;
}
