/* Allocate and free in a loop, and report how much memory the process holds on to.
 *
 * The guard-page allocator never unmapped freed blocks: it made them PROT_NONE and kept
 * them (to catch use-after-free), so a long-running program grew without bound, in resident
 * memory, in address space and in the number of mappings. The quarantine of freed blocks is
 * bounded now; the oldest block is unmapped when a limit is reached.
 *
 * usage: sanitiser_churn <iterations> <size> <live>
 *   each iteration allocates <size> bytes, touches them, and frees the block that was
 *   allocated <live> iterations ago (with <live> = 0 the new block is freed at once). A few
 *   live blocks between the freed ones keep their mappings apart, so that the count of
 *   mappings reflects the number of freed blocks.
 * Prints a "mid" line at one fifth of the way and an "end" line at the end:
 *   <name> rss_kb=<n> vsize_kb=<n> maps=<n>
 * The numbers are read without allocating, so that measuring does not disturb them. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Value (in kB) of a "Key:   123 kB" line of /proc/self/status. */
static long status_kb(const char *key)
{
    static char buf[8192];
    int fd = open("/proc/self/status", O_RDONLY);
    if (fd < 0)
        return -1;
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    if (n <= 0)
        return -1;
    buf[n] = '\0';
    char *p = strstr(buf, key);
    if (!p)
        return -1;
    return strtol(p + strlen(key), NULL, 10);
}

/* Number of lines of /proc/self/maps: one per mapping. */
static long count_maps(void)
{
    static char buf[65536];
    int fd = open("/proc/self/maps", O_RDONLY);
    if (fd < 0)
        return -1;
    long lines = 0;
    ssize_t n;
    while ((n = read(fd, buf, sizeof buf)) > 0)
        for (ssize_t i = 0; i < n; i++)
            lines += buf[i] == '\n';
    close(fd);
    return lines;
}

static void report(const char *name)
{
    char line[160];
    int n = snprintf(line, sizeof line, "%s rss_kb=%ld vsize_kb=%ld maps=%ld\n", name,
                     status_kb("VmRSS:"), status_kb("VmSize:"), count_maps());
    ssize_t w = write(1, line, (size_t)n);
    (void)w;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s <iterations> <size> <live>\n", argv[0]);
        return 2;
    }
    long iterations = atol(argv[1]);
    size_t size = (size_t)atol(argv[2]);
    int live = atoi(argv[3]);
    static void *slots[1024];
    if (live < 0 || live > 1024)
        return 2;

    for (long i = 0; i < iterations; i++) {
        char *p = malloc(size);
        if (!p) {
            printf("malloc failed at iteration %ld\n", i);
            return 3;
        }
        memset(p, 1, size);
        if (live > 0) {
            free(slots[i % live]);
            slots[i % live] = p;
        } else {
            free(p);
        }
        if (i == iterations / 5)
            report("mid");
    }
    report("end");
    return 0;
}
