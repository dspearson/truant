/* Which freed blocks does the Windows heap sanitiser DLL still keep allocated?
 *
 * Windows twin of sanitiser_quarantine.c (which reads /proc/self/maps): a block counts as
 * kept when VirtualQuery still reports its address as committed memory (the quarantine keeps
 * it inaccessible), and as gone when the range has been released.
 *
 * usage: prog.exe <count> <size> [<last-size>]
 * Allocates <count> blocks of <size> bytes (the last one <last-size> bytes when that is
 * given), frees them in order, and prints one character per block, oldest first: M kept,
 * - gone. Built with the harness prelude, which maps malloc and free onto the DLL. */
#include <stdio.h>

int main(int argc, char **argv)
{
    if (argc < 3)
        return 2;
    int count = atoi(argv[1]);
    size_t size = (size_t)atol(argv[2]);
    size_t last_size = argc > 3 ? (size_t)atol(argv[3]) : size;
    static void *blocks[1024];
    static char verdict[1025];
    if (count < 1 || count > 1024)
        return 2;

    for (int i = 0; i < count; i++) {
        size_t n = i == count - 1 ? last_size : size;
        blocks[i] = malloc(n);
        if (!blocks[i])
            return 3;
        memset(blocks[i], 1, n);
    }
    for (int i = 0; i < count; i++)
        free(blocks[i]);

    for (int i = 0; i < count; i++) {
        MEMORY_BASIC_INFORMATION mbi;
        if (VirtualQuery(blocks[i], &mbi, sizeof mbi) == 0)
            return 4;
        verdict[i] = mbi.State == MEM_FREE ? '-' : 'M';
    }
    verdict[count] = '\0';
    puts(verdict);
    return 0;
}
