/* Test runner: forks one child per registered test and prints one line per test,
 *   RESULT <name> PASS | FAIL <message> | CRASH <signal> | TIMEOUT
 * then "SUMMARY <passed> <total>". An optional argument runs only the test of that name. */
#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "test.h"

#define MAX_TESTS 256
#define TEST_TIMEOUT_S 5

typedef struct {
    const char *name;
    test_fn fn;
} test_entry;

static test_entry tests[MAX_TESTS];
static int ntests;
static int fail_pipe = -1;

void test_register(const char *name, test_fn fn) {
    if (ntests < MAX_TESTS) tests[ntests++] = (test_entry){name, fn};
}

void test_fail(const char *file, int line, const char *msg) {
    char buf[512];
    int n = snprintf(buf, sizeof buf, "%s:%d: %s", file, line, msg);
    if (fail_pipe >= 0 && n > 0) {
        ssize_t w = write(fail_pipe, buf, (size_t)n < sizeof buf ? (size_t)n : sizeof buf - 1);
        (void)w;
    }
    _exit(1);
}

static int run_one(const test_entry *t) {
    int fds[2];
    if (pipe(fds) != 0) return 0;
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        fail_pipe = fds[1];
        alarm(TEST_TIMEOUT_S);
        hal_test_reset();
        t->fn();
        _exit(0);
    }
    close(fds[1]);
    char msg[512] = {0};
    ssize_t got = 0, r;
    while ((r = read(fds[0], msg + got, sizeof msg - 1 - (size_t)got)) > 0) got += r;
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    for (char *p = msg; *p; p++)
        if (*p == '\n') *p = ' ';
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        printf("RESULT %s PASS\n", t->name);
        return 1;
    }
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM)
        printf("RESULT %s TIMEOUT\n", t->name);
    else if (WIFSIGNALED(status))
        printf("RESULT %s CRASH signal %d\n", t->name, WTERMSIG(status));
    else if (msg[0])
        printf("RESULT %s FAIL %s\n", t->name, msg);
    else
        printf("RESULT %s CRASH exit %d\n", t->name, WEXITSTATUS(status));
    return 0;
}

int main(int argc, char **argv) {
    int passed = 0, total = 0;
    for (int i = 0; i < ntests; i++) {
        if (argc > 1 && strcmp(argv[1], tests[i].name) != 0) continue;
        total++;
        passed += run_one(&tests[i]);
    }
    printf("SUMMARY %d %d\n", passed, total);
    return passed == total ? 0 : 1;
}
