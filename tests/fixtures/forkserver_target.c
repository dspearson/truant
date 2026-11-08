/* Writes one line when it runs. Under a forkserver every execution is a child of the
 * forkserver, so N executions leave N lines. If the forkserver process itself ever runs
 * the program (it used to, when the fuzzer hung up), an extra line shows up. */
#include <unistd.h>

int main(void)
{
    write(1, "run\n", 4);
    return 0;
}
