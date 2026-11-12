/* A fork while another thread is inside free().
 *
 * The sanitiser's quarantine has a lock. fork() copies the lock as it is at that moment: if
 * another thread held it, it stays held in the child for ever, because the thread that would
 * release it does not exist there, and the child's next free() never returns. The library
 * takes the lock around a fork (fork handlers) so that this cannot happen.
 *
 * Three threads allocate and free without pause. The test keeps the quarantine tiny, so that
 * every free unmaps an old block while it holds the lock. The main thread forks FORKS times;
 * each child frees a few blocks and exits. A child that is still there after ten seconds is
 * stuck (its alarm ends it).
 *
 * usage: sanitiser_fork_lock
 * Prints "STUCK <n>" for the first child that did not finish, then "DONE <stuck children>". */
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

#define THREADS 3
#define FORKS 300

static volatile int stop;

static void *churn(void *arg)
{
    (void)arg;
    while (!stop)
        free(malloc(64));
    return NULL;
}

int main(void)
{
    pthread_t threads[THREADS];
    for (int i = 0; i < THREADS; i++)
        if (pthread_create(&threads[i], NULL, churn, NULL) != 0)
            return 2;

    int stuck = 0;
    for (int i = 0; i < FORKS && !stuck; i++) {
        pid_t pid = fork();
        if (pid < 0)
            return 3;
        if (pid == 0) {
            alarm(10);
            for (int k = 0; k < 8; k++)
                free(malloc(64));
            _exit(0);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) != pid)
            return 4;
        if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) {
            /* One is enough: each costs ten seconds. */
            printf("STUCK %d\n", i);
            stuck++;
        } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            return 5;
        }
    }
    stop = 1;
    for (int i = 0; i < THREADS; i++)
        pthread_join(threads[i], NULL);
    printf("DONE %d\n", stuck);
    return 0;
}
