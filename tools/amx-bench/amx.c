// Intel AMX INT8 peak microbenchmark (register-resident tiles, no memory traffic).
//
//   gcc -O2 -Wall -Wextra -mamx-tile -mamx-int8 -pthread tools/amx-bench/amx.c -o build/amx
//   build/amx <threads> [iters]    prints INT8 GOPS (2 ops per multiply-accumulate)
#define _GNU_SOURCE
#include <errno.h>
#include <immintrin.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
#define MAX_THREADS 256
#define DEFAULT_ITERS 20000000L

typedef struct {
    uint8_t palette, start;
    uint8_t reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} tile_cfg_t;

typedef struct {
    pthread_barrier_t* start_barrier;
    pthread_barrier_t* end_barrier;
    long iters;
    int failed;
    int32_t sink;
} worker_t;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void* run(void* arg) {
    worker_t* w = (worker_t*)arg;
    if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) != 0) {
        perror("arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)");
        w->failed = 1;
        pthread_barrier_wait(w->start_barrier);
        pthread_barrier_wait(w->end_barrier);
        return NULL;
    }

    tile_cfg_t cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.palette = 1;
    for (int i = 0; i < 8; i++) {
        cfg.colsb[i] = 64;
        cfg.rows[i] = 16;
    }
    _tile_loadconfig(&cfg);

    _Alignas(64) int8_t a[16 * 64], b[16 * 64];
    _Alignas(64) int32_t out0[16 * 16], out1[16 * 16], out2[16 * 16], out3[16 * 16];
    for (int i = 0; i < 16 * 64; i++) {
        a[i] = (int8_t)(i * 7);
        b[i] = (int8_t)(i * 13);
    }
    _tile_loadd(4, a, 64);
    _tile_loadd(5, a, 64);
    _tile_loadd(6, b, 64);
    _tile_loadd(7, b, 64);
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);

    pthread_barrier_wait(w->start_barrier);
    // Four independent accumulators keep the AMX unit saturated.
    for (long i = 0; i < w->iters; i++) {
        _tile_dpbssd(0, 4, 6);
        _tile_dpbssd(1, 4, 7);
        _tile_dpbssd(2, 5, 6);
        _tile_dpbssd(3, 5, 7);
    }
    pthread_barrier_wait(w->end_barrier);

    _tile_stored(0, out0, 64);
    _tile_stored(1, out1, 64);
    _tile_stored(2, out2, 64);
    _tile_stored(3, out3, 64);
    _tile_release();
    w->sink = out0[0] ^ out1[0] ^ out2[0] ^ out3[0];
    return NULL;
}

static long parse_pos_long(const char* s, const char* name) {
    char* end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 1) {
        fprintf(stderr, "invalid %s: %s\n", name, s);
        exit(2);
    }
    return v;
}

int main(int argc, char** argv) {
    long threads_l = argc > 1 ? parse_pos_long(argv[1], "threads") : 1;
    long iters = argc > 2 ? parse_pos_long(argv[2], "iters") : DEFAULT_ITERS;
    if (threads_l < 1 || threads_l > MAX_THREADS) {
        fprintf(stderr, "threads must be in [1, %d]\n", MAX_THREADS);
        return 2;
    }
    int threads = (int)threads_l;

    pthread_barrier_t start_barrier, end_barrier;
    if (pthread_barrier_init(&start_barrier, NULL, (unsigned)(threads + 1)) != 0 ||
        pthread_barrier_init(&end_barrier, NULL, (unsigned)(threads + 1)) != 0) {
        perror("pthread_barrier_init");
        return 1;
    }

    pthread_t t[MAX_THREADS];
    worker_t w[MAX_THREADS];
    for (int i = 0; i < threads; i++) {
        w[i].start_barrier = &start_barrier;
        w[i].end_barrier = &end_barrier;
        w[i].iters = iters;
        w[i].failed = 0;
        w[i].sink = 0;
        int rc = pthread_create(&t[i], NULL, run, &w[i]);
        if (rc != 0) {
            fprintf(stderr, "pthread_create failed: %s\n", strerror(rc));
            return 1;
        }
    }

    pthread_barrier_wait(&start_barrier);
    double t0 = now();
    pthread_barrier_wait(&end_barrier);
    double dt = now() - t0;

    int any_failed = 0;
    int32_t sink = 0;
    for (int i = 0; i < threads; i++) {
        pthread_join(t[i], NULL);
        any_failed |= w[i].failed;
        sink ^= w[i].sink;
    }
    pthread_barrier_destroy(&start_barrier);
    pthread_barrier_destroy(&end_barrier);

    if (any_failed) {
        fprintf(stderr, "amx-bench failed: AMX permission request failed on this CPU/kernel\n");
        return 1;
    }
    // Per iteration: 4 tile products of 16x16 outputs, each a 64-deep dot product.
    double ops = (double)threads * (double)iters * 4.0 * 16.0 * 16.0 * 64.0 * 2.0;
    printf("threads=%d  %.1f GOPS total  %.1f GOPS/thread  (sink=%" PRId32 ")\n",
           threads, ops / dt / 1e9, ops / dt / 1e9 / threads, sink);
    return 0;
}
