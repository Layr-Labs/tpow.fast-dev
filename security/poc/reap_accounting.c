/* Does /proc/<pid>/stat (utime+stime+cutime+cstime) see CPU burned by children
 * that were auto-reaped (parent ignores SIGCHLD)?  Compare with wait()ed children.
 * Build: gcc -O2 -o reap_accounting reap_accounting.c */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double ticks_of(pid_t pid) {
    char path[64], buf[4096];
    snprintf(path, sizeof path, "/proc/%d/stat", pid);
    FILE* f = fopen(path, "r"); if (!f) return -1;
    size_t n = fread(buf, 1, sizeof buf - 1, f); fclose(f); buf[n] = 0;
    char* p = strrchr(buf, ')') + 2;
    unsigned long long v[20] = {0}; int i = 0;
    for (char* t = strtok(p, " "); t && i < 20; t = strtok(NULL, " ")) v[i++] = strtoull(t, 0, 10);
    /* same fields as src/harness/procstat.rs: rest[11..=14] */
    return (double)(v[11] + v[12] + v[13] + v[14]) / sysconf(_SC_CLK_TCK);
}
static void burn(double s) {
    struct timespec a, b; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &a);
    volatile unsigned long x = 0;
    do { for (int i = 0; i < 1000000; i++) x += i; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &b); }
    while ((b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9 < s);
}
static double run(int ignore_sigchld, int nchild, double each) {
    signal(SIGCHLD, ignore_sigchld ? SIG_IGN : SIG_DFL);
    double t0 = ticks_of(getpid());
    for (int i = 0; i < nchild; i++) if (fork() == 0) { burn(each); _exit(0); }
    if (ignore_sigchld) { sleep(1); while (wait(NULL) > 0 || 0) ; usleep((useconds_t)(each * 1.5e6)); }
    else while (wait(NULL) > 0) ;
    return ticks_of(getpid()) - t0;
}
int main(void) {
    int n = 3; double each = 1.0;
    printf("children burn %d x %.1f s = %.1f CPU-s\n", n, each, n * each);
    printf("  wait()ed children     : /proc accounting sees %.2f CPU-s\n", run(0, n, each));
    printf("  SIGCHLD=SIG_IGN (auto): /proc accounting sees %.2f CPU-s\n", run(1, n, each));
    return 0;
}
