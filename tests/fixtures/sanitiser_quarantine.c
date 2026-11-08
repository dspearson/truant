/* Which freed blocks does the allocator still keep mapped?
 *
 * Freed blocks are kept as inaccessible mappings (the quarantine) so that a use after free
 * faults; when the quarantine is full the oldest block is unmapped. The size of the
 * quarantine is set with TRUANT_HEAP_SAN_QUARANTINE_ENTRIES and
 * TRUANT_HEAP_SAN_QUARANTINE_BYTES.
 *
 * usage: sanitiser_quarantine <count> <size> [<last-size>]
 * Allocates <count> blocks of <size> bytes (the last one <last-size> bytes when that is
 * given), frees them in order, and prints one character per block, oldest first: M if the
 * block's memory is still mapped, - if it is gone. The mappings are read once after the last
 * free, without allocating. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Whether `addr` lies in one of the mappings listed in `maps` ("start-end perms ..."). */
static int is_mapped(const char *maps, uintptr_t addr)
{
    const char *line = maps;
    while (*line) {
        char *end;
        uintptr_t lo = (uintptr_t)strtoull(line, &end, 16);
        uintptr_t hi = (uintptr_t)strtoull(end + 1, NULL, 16);
        if (addr >= lo && addr < hi)
            return 1;
        const char *nl = strchr(line, '\n');
        if (!nl)
            break;
        line = nl + 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3)
        return 2;
    int count = atoi(argv[1]);
    size_t size = (size_t)atol(argv[2]);
    size_t last_size = argc > 3 ? (size_t)atol(argv[3]) : size;
    static void *blocks[1024];
    static char maps[1 << 20];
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

    int fd = open("/proc/self/maps", O_RDONLY);
    if (fd < 0)
        return 4;
    size_t used = 0;
    ssize_t n;
    while (used < sizeof maps - 1 && (n = read(fd, maps + used, sizeof maps - 1 - used)) > 0)
        used += (size_t)n;
    close(fd);
    maps[used] = '\0';

    for (int i = 0; i < count; i++)
        verdict[i] = is_mapped(maps, (uintptr_t)blocks[i]) ? 'M' : '-';
    verdict[count] = '\n';
    ssize_t w = write(1, verdict, (size_t)count + 1);
    (void)w;
    return 0;
}
