// Memory figures of a Linux AArch64 machine, taken the way the Apple M4 and N1X ones in docs/ were, so the three can be compared (site page /compare).
// A test tool: nothing here is shipped.   gcc -O2 -o /tmp/ladder tests/silicon/ladder.c -lpthread && /tmp/ladder [cpu] [line bytes]
//   lat  <size> <ns>    one chain of dependent loads over a random cycle of all lines (best of 5)
//   hop  <a> <b> <ns>   one cache line passed back and forth between two cores
//   read <threads> <GB/s>   LDP Q over 64 MiB a thread
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); if (sched_setaffinity(0, sizeof s, &s)) perror("pin"); }
static char *map(size_t n) { return mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0); }

static double chase(size_t bytes, size_t line) {
    size_t n = bytes / line; char *m = map(bytes); uint32_t *p = malloc(n * 4); uint64_t r = 88172645463325252ull;
    for (size_t i = 0; i < n; i++) p[i] = i;
    for (size_t i = n - 1; i > 0; i--) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; size_t j = r % i; uint32_t t = p[i]; p[i] = p[j]; p[j] = t; }    // Sattolo: a single cycle
    for (size_t i = 0; i < n; i++) *(void **)(m + i * line) = m + (size_t)p[i] * line;
    size_t k = 2000000; if (k < n) k = n; if (k > 6000000) k = 6000000;
    void **q = (void **)m; double best = 1e30;
    for (size_t i = 0; i < k; i++) q = *q;
    for (int t = 0; t < 5; t++) { double a = now(); for (size_t i = 0; i < k; i += 8) { q = *q; q = *q; q = *q; q = *q; q = *q; q = *q; q = *q; q = *q; } a = (now() - a) / k; if (a < best) best = a; }
    __asm__ volatile("" :: "r"(q)); munmap(m, bytes); free(p); return best;
}

static _Alignas(256) volatile uint64_t ball; static int other; enum { HOPS = 400000 };
static void *pong(void *_) { pin(other); for (uint64_t i = 1; i < HOPS; i += 2) { while (__atomic_load_n(&ball, __ATOMIC_ACQUIRE) != i); __atomic_store_n(&ball, i + 1, __ATOMIC_RELEASE); } return 0; }
static double hop(int a, int b) {
    double best = 1e30;
    for (int t = 0; t < 3; t++) {
        pthread_t th; ball = 0; other = b; pin(a); pthread_create(&th, 0, pong, 0); double s = 0;
        for (uint64_t i = 0; i < HOPS; i += 2) { if (i == 2000) s = now(); while (__atomic_load_n(&ball, __ATOMIC_ACQUIRE) != i); __atomic_store_n(&ball, i + 1, __ATOMIC_RELEASE); }
        s = (now() - s) / (HOPS - 2000); pthread_join(th, 0); if (s < best) best = s;
    }
    return best;
}

enum { MB = 64 << 20, PASS = 12 }; static pthread_barrier_t bar; static int order[64];
static void *rd(void *v) {
    int id = (intptr_t)v; pin(order[id]); char *m = map(MB); for (size_t i = 0; i < MB; i += 4096) m[i] = i;
    pthread_barrier_wait(&bar);
    for (int p = 0; p < PASS; p++) {
        char *q = m, *e = m + MB;
        __asm__ volatile("1: ldp q0,q1,[%0]\n ldp q2,q3,[%0,#32]\n ldp q4,q5,[%0,#64]\n ldp q6,q7,[%0,#96]\n add %0,%0,#128\n cmp %0,%1\n b.lo 1b" : "+r"(q) : "r"(e) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory");
    }
    pthread_barrier_wait(&bar); munmap(m, MB); return 0;
}
static double readbw(int n) {
    pthread_t t[64]; pthread_barrier_init(&bar, 0, n + 1); for (int i = 0; i < n; i++) pthread_create(&t[i], 0, rd, (void *)(intptr_t)i);
    pthread_barrier_wait(&bar); double a = now(); pthread_barrier_wait(&bar); a = now() - a; for (int i = 0; i < n; i++) pthread_join(t[i], 0); return (double)MB * PASS * n / a;
}

int main(int c, char **v) {
    static const int kb[] = {4, 16, 64, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 131072, 262144};
    int cpu = c > 1 ? atoi(v[1]) : 6; size_t line = c > 2 ? atoi(v[2]) : 64;
    pin(cpu); for (int i = 0; i < 19; i++) printf("lat %d KiB %.2f ns\n", kb[i], chase((size_t)kb[i] << 10, line)), fflush(stdout);
    int pr[][2] = {{6, 7}, {6, 11}, {12, 13}, {0, 1}, {6, 12}, {11, 17}, {6, 0}, {12, 0}};
    for (int i = 0; i < 8; i++) printf("hop %d %d %.1f ns\n", pr[i][0], pr[i][1], hop(pr[i][0], pr[i][1]));
    int k = 0; for (int i = 6; i < 18; i++) order[k++] = i; for (int i = 0; i < 6; i++) order[k++] = i;
    int ns[] = {1, 6, 12, 18}; for (int i = 0; i < 4; i++) { double b = 0; for (int r = 0; r < 3; r++) { double x = readbw(ns[i]); if (x > b) b = x; } printf("read %d %.1f GB/s\n", ns[i], b); }
}
