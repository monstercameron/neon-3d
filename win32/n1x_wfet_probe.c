// n1x_wfet_probe.c — Measure N1X X925 clock boost & wakeup latency under YIELD vs WFE+SEV vs WFET!
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline uint64_t rdcnt(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline void do_sev(void) {
    __asm__ volatile("sev" ::: "memory");
}

static inline void do_wfe(void) {
    __asm__ volatile("wfe" ::: "memory");
}

static inline void do_wfet(uint64_t deadline) {
    // WFET x0 = 0xD5031000 | Rt
    register uint64_t x0 __asm__("x0") = deadline;
    __asm__ volatile(".inst 0xD5031000" :: "r"(x0) : "memory");
}

static inline void do_yield(void) {
    __asm__ volatile("yield" ::: "memory");
}

// Measure sustained clock frequency (GHz) on current thread via 1-cycle EOR chain
static double measure_ghz(int iters) {
    uint64_t t0 = rdcnt();
    uint64_t a = 1, b = 3;
    for (int i = 0; i < iters; i++) {
        __asm__ volatile(
            "eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n"
            "eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n"
            "eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n"
            "eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n"
            : "+r"(a) : "r"(b));
    }
    uint64_t dt = rdcnt() - t0;
    if (a == 0x123456789ULL) printf("%llu", (unsigned long long)a);
    return (double)((uint64_t)iters * 16ULL) / (double)dt; // 1.000 GHz cntvct -> GHz directly!
}

// Mode: 0=YIELD, 1=WFE+SEV, 2=WFET(500ns), 3=WFET(5000ns), 4=BUSY_COMPUTE, 5=OS_SLEEP
static volatile int g_mode = 0;
static volatile int g_stop = 0;
static volatile uint64_t __attribute__((aligned(64))) g_epoch = 0;
static volatile uint64_t __attribute__((aligned(64))) g_wake_ts = 0;
static volatile uint64_t __attribute__((aligned(64))) g_ack_epoch = 0;

// N1X 4-tier core mapping (matches engine):
// 0..4  -> cpu 15..19 (C1 X925)
// 5..9  -> cpu 5..9   (C0 X925)
// 10..14 -> cpu 10..14 (C1 A725)
// 15..19 -> cpu 0..4   (C0 A725)
static int tier_to_cpu(int tid) {
    if (tid < 5)  return 15 + tid;
    if (tid < 10) return 5 + (tid - 5);
    if (tid < 15) return 10 + (tid - 10);
    return tid - 15;
}

typedef struct { int tid; int active_n; } WorkerArg;

static DWORD WINAPI idle_worker(LPVOID p) {
    WorkerArg *wa = (WorkerArg *)p;
    int cpu = tier_to_cpu(wa->tid);
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << cpu);
    uint64_t x = 1, y = 3;
    while (!g_stop) {
        int m = g_mode;
        if (wa->tid < wa->active_n || m == 4) {
            // Heavy NEON/FP load to simulate active rendering
            __asm__ volatile(
                "eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n"
                "eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n eor %0, %0, %1\n"
                : "+r"(x) : "r"(y));
        } else if (m == 0) {
            do_yield();
        } else if (m == 1) {
            do_wfe();
        } else if (m == 2) {
            do_wfet(rdcnt() + 500);
        } else if (m == 3) {
            do_wfet(rdcnt() + 5000);
        } else {
            Sleep(1);
        }
    }
    return (DWORD)x;
}

typedef struct { int cpu; int mode; } WakeArg;
static DWORD WINAPI wake_worker(LPVOID p) {
    WakeArg *wa = (WakeArg *)p;
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << wa->cpu);
    uint64_t last = 0;
    while (!g_stop) {
        uint64_t e = __atomic_load_n(&g_epoch, __ATOMIC_ACQUIRE);
        if (e != last) {
            uint64_t t = rdcnt();
            __atomic_store_n(&g_wake_ts, t, __ATOMIC_RELEASE);
            __atomic_store_n(&g_ack_epoch, e, __ATOMIC_RELEASE);
            last = e;
            continue;
        }
        if (wa->mode == 0) do_yield();
        else if (wa->mode == 1) do_wfe();
        else if (wa->mode == 2) do_wfet(rdcnt() + 500);
        else if (wa->mode == 3) do_wfet(rdcnt() + 5000);
    }
    return 0;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void bench_wake(const char *label, int dst_cpu, int mode) {
    g_stop = 0; g_epoch = 0; g_ack_epoch = 0;
    WakeArg wa = { dst_cpu, mode };
    HANDLE h = CreateThread(NULL, 0, wake_worker, &wa, 0, NULL);
    Sleep(5);
    const int N = 200;
    uint64_t samples[200];
    for (int i = 0; i < N; i++) {
        // Let worker settle into idle state (15 us)
        uint64_t tw = rdcnt();
        while (rdcnt() - tw < 15000) {}
        uint64_t t0 = rdcnt();
        __atomic_store_n(&g_epoch, (uint64_t)(i + 1), __ATOMIC_RELEASE);
        if (mode == 1) do_sev();
        while (__atomic_load_n(&g_ack_epoch, __ATOMIC_ACQUIRE) != (uint64_t)(i + 1)) {}
        uint64_t t1 = __atomic_load_n(&g_wake_ts, __ATOMIC_ACQUIRE);
        samples[i] = (t1 > t0) ? (t1 - t0) : 0;
    }
    g_stop = 1;
    if (mode == 1) do_sev();
    WaitForSingleObject(h, INFINITE);
    CloseHandle(h);
    qsort(samples, N, sizeof(uint64_t), cmp_u64);
    printf("  %-26s : p50=%5llu ns  p90=%5llu ns  p99=%5llu ns  min=%4llu ns\n",
           label,
           (unsigned long long)samples[N / 2],
           (unsigned long long)samples[(N * 9) / 10],
           (unsigned long long)samples[(N * 99) / 100],
           (unsigned long long)samples[0]);
}

int main(void) {
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << 15); // main = C1 X925 (cpu15)
    printf("=== N1X WFE / WFET / YIELD WAKEUP LATENCY (from C1 X925 cpu15) ===\n");
    const char *mnames[] = { "YIELD", "WFE+SEV", "WFET(500ns)", "WFET(5us)" };
    int targets[] = { 16, 5, 10, 0 };
    const char *tnames[] = { "C1-X925(cpu16)", "C0-X925(cpu5)", "C1-A725(cpu10)", "C0-A725(cpu0)" };
    for (int t = 0; t < 4; t++) {
        for (int m = 0; m < 4; m++) {
            char buf[64];
            snprintf(buf, sizeof(buf), "%s -> %s", mnames[m], tnames[t]);
            bench_wake(buf, targets[t], m);
        }
    }

    printf("\n=== N1X X925 SUSTAINED CLOCKS (GHz) BY IDLE MECHANISM (5 or 10 active X925, rest idle) ===\n");
    const char *cmodes[] = { "YIELD", "WFE", "WFET(500ns)", "WFET(5us)", "ALL20_BUSY", "OS_SLEEP(1ms)" };
    for (int active_n = 5; active_n <= 10; active_n += 5) {
        printf("--- Active cores = %d X925, Idle cores = %d ---\n", active_n, 20 - active_n);
        for (int m = 0; m < 6; m++) {
            g_stop = 0; g_mode = m;
            HANDLE hs[19];
            WorkerArg args[19];
            for (int i = 0; i < 19; i++) {
                args[i].tid = i + 1;
                args[i].active_n = active_n;
                hs[i] = CreateThread(NULL, 0, idle_worker, &args[i], 0, NULL);
            }
            // Warm up 150ms so DVFS settles
            double w = measure_ghz(12000000);
            (void)w;
            double g1 = measure_ghz(8000000);
            double g2 = measure_ghz(8000000);
            double g3 = measure_ghz(8000000);
            g_stop = 1;
            do_sev();
            WaitForMultipleObjects(19, hs, TRUE, INFINITE);
            for (int i = 0; i < 19; i++) CloseHandle(hs[i]);
            printf("  %-15s : %.3f GHz, %.3f GHz, %.3f GHz (med=%.3f GHz)\n",
                   cmodes[m], g1, g2, g3,
                   (g1 > g2) ? ((g2 > g3) ? g2 : (g1 > g3 ? g3 : g1))
                             : ((g1 > g3) ? g1 : (g2 > g3 ? g3 : g2)));
        }
    }
    return 0;
}
