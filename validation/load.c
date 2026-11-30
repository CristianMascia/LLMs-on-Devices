#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    int pct;
    int core;
    int64_t end_ns;
} worker_arg_t;

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void sleep_ns(int64_t ns) {
    if (ns <= 0) return;
    struct timespec ts = {ns / 1000000000LL, ns % 1000000000LL};
    nanosleep(&ts, NULL);
}

static void *worker(void *arg) {
    worker_arg_t *w = (worker_arg_t *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(w->core, &set);
    sched_setaffinity(0, sizeof(set), &set);

    const int64_t period_ns = 20000000LL;
    const int64_t busy_ns = (period_ns * w->pct) / 100;
    volatile double acc = 1.0;

    while (1) {
        int64_t t0 = now_ns();
        if (t0 >= w->end_ns) break;
        int64_t busy_end = t0 + busy_ns;
        if (busy_end > w->end_ns) busy_end = w->end_ns;
        while (now_ns() < busy_end) {
            for (int k = 0; k < 200; k++) {
                acc = acc * 1.0000001 + 0.0000001;
            }
        }
        int64_t slot_end = t0 + period_ns;
        if (slot_end > w->end_ns) slot_end = w->end_ns;
        sleep_ns(slot_end - now_ns());
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <duty_pct_0_100> <seconds> [threads=1]\n", argv[0]);
        return 1;
    }
    int pct = atoi(argv[1]);
    int secs = atoi(argv[2]);
    int threads = (argc >= 4) ? atoi(argv[3]) : 1;
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    if (threads < 1) threads = 1;
    if (threads > 6) threads = 6;

    if (pct == 0 || secs <= 0) {
        sleep_ns((int64_t)secs * 1000000000LL);
        return 0;
    }

    int64_t end_ns = now_ns() + (int64_t)secs * 1000000000LL;
    pthread_t tids[6];
    worker_arg_t args[6];
    for (int i = 0; i < threads; i++) {
        args[i] = (worker_arg_t){pct, i, end_ns};
        pthread_create(&tids[i], NULL, worker, &args[i]);
    }
    for (int i = 0; i < threads; i++) {
        pthread_join(tids[i], NULL);
    }
    return 0;
}
