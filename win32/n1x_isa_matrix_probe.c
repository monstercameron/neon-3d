// ============================================================================
// NVIDIA RTX Spark N1X — Exhaustive AArch64 ISA Matrix & neon-3d Task Study
// Companion to docs/oryon_isa_matrix.md:
//   - Measures ~105 EL0 instructions (Latency + Throughput) on BOTH
//     Cortex-X925 (cpu15, 3.61 GHz) and Cortex-A725 (cpu0, 2.80 GHz)
//   - Measures neon-3d Hot-Path Replacement Tasks A-H + FP32/FP16 RPRES=0 accuracy
// Build (Windows 11 ARM64, Clang 23+):
//   clang -O2 -march=armv9.2-a+fp16+fp16fml+dotprod+i8mm+bf16+sha3+crypto+sm4+rcpc+sve2+sve2-bitperm \
//     win32/n1x_isa_matrix_probe.c -o build/n1x_isa_matrix_probe.exe -lkernel32
// ============================================================================
#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int64_t g_qpc_freq = 1;
static inline double now_ns(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e9 / (double)g_qpc_freq;
}

static void pin_cpu(int cpu) {
    SetThreadAffinityMask(GetCurrentThread(), ((DWORD_PTR)1) << cpu);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    Sleep(2);
}

#define REP4(X)  X "\n" X "\n" X "\n" X "\n"
#define REP8(X)  REP4(X) REP4(X)
#define REP16(X) REP8(X) REP8(X)
#define REP32(X) REP16(X) REP16(X)
#define REP64(X) REP32(X) REP32(X)

static double calibrate_ghz(int cpu) {
    pin_cpu(cpu);
    uint64_t a = 1, b = 0x9e3779b97f4a7c15ULL;
    const uint64_t iters = 1500000;
    for (int w = 0; w < 2; w++) {
        uint64_t n = iters;
        __asm__ volatile("1:\n" REP64("eor %0, %0, %1") "subs %2, %2, #1\nb.ne 1b\n"
                         : "+r"(a), "+r"(b), "+r"(n) :: "cc");
    }
    double best = 0.0;
    for (int r = 0; r < 5; r++) {
        uint64_t n = iters;
        double t0 = now_ns();
        __asm__ volatile("1:\n" REP64("eor %0, %0, %1") "subs %2, %2, #1\nb.ne 1b\n"
                         : "+r"(a), "+r"(b), "+r"(n) :: "cc");
        double g = (double)(iters * 64ULL) / (now_ns() - t0);
        if (g > best) best = g;
    }
    volatile uint64_t sink = a; (void)sink;
    return best;
}

typedef struct {
    const char *cat;
    const char *insn;
    double x_lat, x_tp;
    double a_lat, a_tp;
    const char *lanes;
    const char *note;
} Row;

static Row g_rows[160];
static int g_nrows = 0;

static void record_row(int is_x, int idx, const char *cat, const char *insn,
                       double lat, double tp, const char *lanes, const char *note) {
    g_rows[idx].cat = cat;
    g_rows[idx].insn = insn;
    g_rows[idx].lanes = lanes;
    g_rows[idx].note = note;
    if (is_x) { g_rows[idx].x_lat = lat; g_rows[idx].x_tp = tp; }
    else      { g_rows[idx].a_lat = lat; g_rows[idx].a_tp = tp; }
    if (idx + 1 > g_nrows) g_nrows = idx + 1;
}

// ============================================================================
// Generic Measurement Helpers (Serial Latency + 12-Way Independent Throughput)
// ============================================================================
#define LAT_GP(INSN, IT, NOPS) do { \
    uint64_t a = 0x123456789abcdef1ULL, b = 0x00000000000f4243ULL; \
    double best = 1e9; \
    for (int rep = 0; rep < 4; rep++) { \
        uint64_t n = (IT); double t0 = now_ns(); \
        __asm__ volatile("1:\n" INSN "subs %2, %2, #1\nb.ne 1b\n" : "+r"(a), "+r"(b), "+r"(n) :: "cc"); \
        double c = ((now_ns() - t0) * ghz) / (double)((uint64_t)(IT) * (NOPS)); \
        if (c < best) best = c; \
    } \
    volatile uint64_t _s = a; (void)_s; lat = best; \
} while(0)

#define TP_GP8(I0,I1,I2,I3,I4,I5,I6,I7, IT) do { \
    register uint64_t r0 asm("x9")=999983ULL, r1 asm("x10")=1000003ULL, r2 asm("x11")=999979ULL, r3 asm("x12")=1000033ULL; \
    register uint64_t r4 asm("x13")=999961ULL, r5 asm("x14")=1000037ULL, r6 asm("x15")=999959ULL, r7 asm("x16")=1000039ULL; \
    register uint64_t k  asm("x17")=0x00000000000f4243ULL; \
    double best = 0.0; \
    for (int rep = 0; rep < 4; rep++) { \
        uint64_t n = (IT); double t0 = now_ns(); \
        __asm__ volatile("1:\n" \
            REP4(I0 "\n" I1 "\n" I2 "\n" I3 "\n" I4 "\n" I5 "\n" I6 "\n" I7) \
            "subs %0, %0, #1\nb.ne 1b\n" \
            : "+r"(n), "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7) \
            : "r"(k) : "cc"); \
        double o = (double)((uint64_t)(IT) * 32ULL) / ((now_ns() - t0) * ghz); \
        if (o > best) best = o; \
    } \
    volatile uint64_t _s = r0^r1^r2^r3^r4^r5^r6^r7; (void)_s; tp = best; \
} while(0)

#define LAT_VEC(INSN, IT, NOPS) do { \
    static const uint32_t init0[4] = {0x3f800100u, 0x3f800200u, 0x3f800300u, 0x3f800400u}; \
    static const uint32_t init1[4] = {0x3f7fff00u, 0x3f7ffe00u, 0x3f7ffd00u, 0x3f7ffc00u}; \
    double best = 1e9; \
    for (int rep = 0; rep < 4; rep++) { \
        uint64_t n = (IT); double t0 = now_ns(); \
        __asm__ volatile( \
            "ld1 {v0.4s}, [%1]\nld1 {v1.4s}, [%2]\nmov v2.16b, v1.16b\nmov v3.16b, v1.16b\n" \
            "ptrue p0.s, all\nptrue p1.h, all\nptrue p2.b, all\n" \
            "1:\n" INSN "subs %0, %0, #1\nb.ne 1b\n" \
            : "+r"(n) : "r"(init0), "r"(init1) : "v0","v1","v2","v3","p0","p1","p2","cc","memory"); \
        double c = ((now_ns() - t0) * ghz) / (double)((uint64_t)(IT) * (NOPS)); \
        if (c < best) best = c; \
    } \
    lat = best; \
} while(0)

#define TP_VEC12(OPM, IT) do { \
    static const uint32_t init0[4] = {0x3f800100u, 0x3f800200u, 0x3f800300u, 0x3f800400u}; \
    double best = 0.0; \
    for (int rep = 0; rep < 4; rep++) { \
        uint64_t n = (IT); double t0 = now_ns(); \
        __asm__ volatile( \
            "ld1 {v0.4s}, [%1]\n" \
            "mov v1.16b,v0.16b\nmov v2.16b,v0.16b\nmov v3.16b,v0.16b\n" \
            "mov v4.16b,v0.16b\nmov v5.16b,v0.16b\nmov v6.16b,v0.16b\n" \
            "mov v7.16b,v0.16b\nmov v16.16b,v0.16b\nmov v17.16b,v0.16b\n" \
            "mov v18.16b,v0.16b\nmov v19.16b,v0.16b\nmov v20.16b,v0.16b\n" \
            "mov v21.16b,v0.16b\nmov v22.16b,v0.16b\nmov v23.16b,v0.16b\n" \
            "ptrue p0.s, all\nptrue p1.h, all\nptrue p2.b, all\n" \
            "1:\n" \
            OPM("0","20","21") "\n" OPM("1","20","21") "\n" OPM("2","20","21") "\n" OPM("3","20","21") "\n" \
            OPM("4","20","21") "\n" OPM("5","20","21") "\n" OPM("6","20","21") "\n" OPM("7","20","21") "\n" \
            OPM("16","20","21") "\n" OPM("17","20","21") "\n" OPM("18","20","21") "\n" OPM("19","20","21") "\n" \
            OPM("0","20","21") "\n" OPM("1","20","21") "\n" OPM("2","20","21") "\n" OPM("3","20","21") "\n" \
            OPM("4","20","21") "\n" OPM("5","20","21") "\n" OPM("6","20","21") "\n" OPM("7","20","21") "\n" \
            OPM("16","20","21") "\n" OPM("17","20","21") "\n" OPM("18","20","21") "\n" OPM("19","20","21") "\n" \
            "subs %0, %0, #1\nb.ne 1b\n" \
            : "+r"(n) : "r"(init0) \
            : "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","p0","p1","p2","cc","memory"); \
        double o = (double)((uint64_t)(IT) * 24ULL) / ((now_ns() - t0) * ghz); \
        if (o > best) best = o; \
    } \
    tp = best; \
} while(0)

// ============================================================================
// Part 1: Measure ALL ~105 Instructions on a Given Core (X925 or A725)
// ============================================================================
static void measure_isa_core(int cpu, int is_x, double ghz) {
    pin_cpu(cpu);
    int idx = 0;
    double lat = 0.0, tp = 0.0;

    // --- 2.1 Scalar ALU, Bit-Ops, Atomics & Barriers ---
    LAT_GP(REP32("add %0, %0, %1"), 600000, 32);
    TP_GP8("add x9,x9,x17","add x10,x10,x17","add x11,x11,x17","add x12,x12,x17",
           "add x13,x13,x17","add x14,x14,x17","add x15,x15,x17","add x16,x16,x17", 500000);
    record_row(is_x, idx++, "Scalar", "ADD (reg, 64b)", lat, tp, "1", "Full ALU width");

    LAT_GP(REP32("add %0, %0, #1"), 600000, 32);
    TP_GP8("add x9,x9,#1","add x10,x10,#1","add x11,x11,#1","add x12,x12,#1",
           "add x13,x13,#1","add x14,x14,#1","add x15,x15,#1","add x16,x16,#1", 500000);
    record_row(is_x, idx++, "Scalar", "ADD #imm (64b)", lat, tp, "1", "Check rename-stage folding");

    LAT_GP(REP16("mul %0, %0, %1"), 500000, 16);
    TP_GP8("mul x9,x9,x17","mul x10,x10,x17","mul x11,x11,x17","mul x12,x12,x17",
           "mul x13,x13,x17","mul x14,x14,x17","mul x15,x15,x17","mul x16,x16,x17", 400000);
    record_row(is_x, idx++, "Scalar", "MUL (64b)", lat, tp, "1", "Int multiply pipes");

    LAT_GP(REP16("mul %w0, %w0, %w1"), 500000, 16);
    TP_GP8("mul w9,w9,w17","mul w10,w10,w17","mul w11,w11,w17","mul w12,w12,w17",
           "mul w13,w13,w17","mul w14,w14,w17","mul w15,w15,w17","mul w16,w16,w17", 400000);
    record_row(is_x, idx++, "Scalar", "MUL (32b)", lat, tp, "1", "32b int multiply");

    LAT_GP(REP16("madd %0, %1, %1, %0"), 500000, 16);
    TP_GP8("madd x9,x17,x17,x9","madd x10,x17,x17,x10","madd x11,x17,x17,x11","madd x12,x17,x17,x12",
           "madd x13,x17,x17,x13","madd x14,x17,x17,x14","madd x15,x17,x17,x15","madd x16,x17,x17,x16", 400000);
    record_row(is_x, idx++, "Scalar", "MADD (64b, acc-fwd)", lat, tp, "1", "Accum-forward latency");

    // Non-trivial UDIV/SDIV (re-add constant so quotient stays large!)
    {
        uint64_t a = 0x7fffffffULL, b = 1000003ULL, c0 = 0x7000000000000000ULL;
        double best = 1e9;
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 150000; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("orr %0, %0, %3\nudiv %0, %0, %1") "subs %2, %2, #1\nb.ne 1b\n"
                             : "+r"(a), "+r"(b), "+r"(n) : "r"(c0) : "cc");
            double cyc = ((now_ns() - t0) * ghz) / (double)(150000ULL * 8ULL) - 1.0;
            if (cyc < best) best = cyc;
        }
        lat = best;
    }
    TP_GP8("udiv x9,x17,x9","udiv x10,x17,x10","udiv x11,x17,x11","udiv x12,x17,x12",
           "udiv x13,x17,x13","udiv x14,x17,x14","udiv x15,x17,x15","udiv x16,x17,x16", 60000);
    record_row(is_x, idx++, "Scalar", "UDIV (64b)", lat, tp, "1", "Integer divider");

    {
        uint32_t a = 0x7fffffffU, b = 10007U, c0 = 0x70000000U;
        double best = 1e9;
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 150000; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("orr %w0, %w0, %w3\nudiv %w0, %w0, %w1") "subs %2, %2, #1\nb.ne 1b\n"
                             : "+r"(a), "+r"(b), "+r"(n) : "r"(c0) : "cc");
            double cyc = ((now_ns() - t0) * ghz) / (double)(150000ULL * 8ULL) - 1.0;
            if (cyc < best) best = cyc;
        }
        lat = best;
    }
    TP_GP8("udiv w9,w17,w9","udiv w10,w17,w10","udiv w11,w17,w11","udiv w12,w17,w12",
           "udiv w13,w17,w13","udiv w14,w17,w14","udiv w15,w17,w15","udiv w16,w17,w16", 60000);
    record_row(is_x, idx++, "Scalar", "UDIV (32b)", lat, tp, "1", "32b integer divider");

    LAT_GP(REP32("clz %0, %0"), 500000, 32);
    TP_GP8("clz x9,x9","clz x10,x10","clz x11,x11","clz x12,x12",
           "clz x13,x13","clz x14,x14","clz x15,x15","clz x16,x16", 400000);
    record_row(is_x, idx++, "Scalar", "CLZ (64b)", lat, tp, "1", "Bit-scan");

    LAT_GP(REP32("rbit %0, %0"), 500000, 32);
    TP_GP8("rbit x9,x9","rbit x10,x10","rbit x11,x11","rbit x12,x12",
           "rbit x13,x13","rbit x14,x14","rbit x15,x15","rbit x16,x16", 400000);
    record_row(is_x, idx++, "Scalar", "RBIT (64b)", lat, tp, "1", "Bit-reverse (light bitmask)");

    LAT_GP(REP32("rev %0, %0"), 500000, 32);
    TP_GP8("rev x9,x9","rev x10,x10","rev x11,x11","rev x12,x12",
           "rev x13,x13","rev x14,x14","rev x15,x15","rev x16,x16", 400000);
    record_row(is_x, idx++, "Scalar", "REV (64b)", lat, tp, "1", "Byte-swap");

    LAT_GP(REP32("bfi %0, %1, #8, #16"), 500000, 32);
    TP_GP8("bfi x9,x17,#8,#16","bfi x10,x17,#8,#16","bfi x11,x17,#8,#16","bfi x12,x17,#8,#16",
           "bfi x13,x17,#8,#16","bfi x14,x17,#8,#16","bfi x15,x17,#8,#16","bfi x16,x17,#8,#16", 400000);
    record_row(is_x, idx++, "Scalar", "BFI / UBFX", lat, tp, "1", "Bitfield insert/extract");

    LAT_GP(REP32("csel %0, %0, %1, ne"), 500000, 32);
    TP_GP8("csel x9,x9,x17,ne","csel x10,x10,x17,ne","csel x11,x11,x17,ne","csel x12,x12,x17,ne",
           "csel x13,x13,x17,ne","csel x14,x14,x17,ne","csel x15,x15,x17,ne","csel x16,x16,x17,ne", 400000);
    record_row(is_x, idx++, "Scalar", "CSEL (64b)", lat, tp, "1", "Conditional select");

    LAT_GP(REP16("crc32cx %w0, %w0, %1"), 400000, 16);
    TP_GP8("crc32cx w9,w9,x17","crc32cx w10,w10,x17","crc32cx w11,w11,x17","crc32cx w12,w12,x17",
           "crc32cx w13,w13,x17","crc32cx w14,w14,x17","crc32cx w15,w15,x17","crc32cx w16,w16,x17", 300000);
    record_row(is_x, idx++, "CRC32", "CRC32CX (8B)", lat, tp, "8 B", "Frame CRC32C verify");

    // Atomics & Barriers (L1-resident)
    static uint64_t atom_mem[16] __attribute__((aligned(64)));
    uint64_t *ap = atom_mem;
    atom_mem[0] = 0; atom_mem[8] = 0;
    {
        double best;
        // LDADD relaxed
        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 100000, one = 1; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("ldadd %0, xzr, [%2]") "subs %1, %1, #1\nb.ne 1b\n"
                             : "+r"(one), "+r"(n) : "r"(ap) : "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (100000.0 * 8.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "LDADD (relaxed, L1)", best, 1.0/best, "1", "Uncontended L1 atomic");

        // LDADDAL
        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 100000, one = 1; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("ldaddal %0, xzr, [%2]") "subs %1, %1, #1\nb.ne 1b\n"
                             : "+r"(one), "+r"(n) : "r"(ap) : "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (100000.0 * 8.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "LDADDAL (L1)", best, 1.0/best, "1", "Tile bin / completion atomic");

        // CASAL
        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 100000, exp = 0, nw = 0; atom_mem[0] = 0; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("casal %0, %1, [%3]") "subs %2, %2, #1\nb.ne 1b\n"
                             : "+r"(exp), "+r"(nw), "+r"(n) : "r"(ap) : "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (100000.0 * 8.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "CASAL (L1)", best, 1.0/best, "1", "Work-queue claim atomic");

        // SWPAL
        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 100000, v = 1; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("swpal %0, %0, [%2]") "subs %1, %1, #1\nb.ne 1b\n"
                             : "+r"(v), "+r"(n) : "r"(ap) : "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (100000.0 * 8.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "SWPAL (L1)", best, 1.0/best, "1", "Atomic swap");

        // LDXR+ADD+STXR
        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 100000, tmp, st; double t0 = now_ns();
            __asm__ volatile("1:\n2:\nldxr %0, [%3]\nadd %0, %0, #1\nstxr %w1, %0, [%3]\ncbnz %w1, 2b\n"
                             "subs %2, %2, #1\nb.ne 1b\n"
                             : "=&r"(tmp), "=&r"(st), "+r"(n) : "r"(ap) : "cc","memory");
            double c = ((now_ns() - t0) * ghz) / 100000.0;
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "LDXR+ADD+STXR (L1)", best, 1.0/best, "1", "LL/SC uncontended");

        // LDAR, LDAPR, STLR, DMB ISH, ISB
        static void *ptr_self;
        ptr_self = (void *)&ptr_self;
        void *p = &ptr_self;
        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; double t0 = now_ns();
            __asm__ volatile("1:\n" REP16("ldar %0, [%0]") "subs %1, %1, #1\nb.ne 1b\n" : "+r"(p), "+r"(n) :: "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (300000.0 * 16.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "LDAR (L1 ptr-chase)", best, 0.0, "1", "Acquire load latency");

        p = &ptr_self; best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; double t0 = now_ns();
            __asm__ volatile("1:\n" REP16("ldapr %0, [%0]") "subs %1, %1, #1\nb.ne 1b\n" : "+r"(p), "+r"(n) :: "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (300000.0 * 16.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "LDAPR (LRCPC, L1)", best, 0.0, "1", "RCpc acquire load");

        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 200000, z = 0; double t0 = now_ns();
            __asm__ volatile("1:\n" REP16("stlr %0, [%2]") "subs %1, %1, #1\nb.ne 1b\n" : "+r"(z), "+r"(n) : "r"(ap) : "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (200000.0 * 16.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Atomic", "STLR (L1)", best, 1.0/best, "1", "Release store");

        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 200000; double t0 = now_ns();
            __asm__ volatile("1:\n" REP16("dmb ish") "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (200000.0 * 16.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Barrier", "DMB ISH", best, 1.0/best, "1", "Inner-shareable barrier");

        best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 100000; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("isb") "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "cc","memory");
            double c = ((now_ns() - t0) * ghz) / (100000.0 * 8.0);
            if (c < best) best = c;
        }
        record_row(is_x, idx++, "Barrier", "ISB", best, 1.0/best, "1", "Pipeline flush");
    }

    // --- 2.2 FP32 Scalar & 4-Wide NEON (.4S) ---
    #define OP_FADD_S(D,A,B)  "fadd s" D ", s" D ", s" A
    #define OP_FMUL_S(D,A,B)  "fmul s" D ", s" D ", s" A
    #define OP_FMADD_S(D,A,B) "fmadd s" D ", s" A ", s" B ", s" D
    #define OP_FDIV_S(D,A,B)  "fdiv s" D ", s" A ", s" B
    #define OP_FSQRT_S(D,A,B) "fsqrt s" D ", s" A
    #define OP_FCSEL_S(D,A,B) "fcsel s" D ", s" A ", s" B ", ne"
    #define OP_FRINT32_S(D,A,B) "frint32z s" D ", s" A
    #define OP_FADD_4S(D,A,B) "fadd v" D ".4s, v" D ".4s, v" A ".4s"
    #define OP_FMUL_4S(D,A,B) "fmul v" D ".4s, v" D ".4s, v" A ".4s"
    #define OP_FMLA_4S(D,A,B) "fmla v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_FMAXNM_4S(D,A,B) "fmaxnm v" D ".4s, v" D ".4s, v" A ".4s"
    #define OP_FMAXV_4S(D,A,B) "fmaxv s" D ", v" A ".4s"
    #define OP_FADDP_4S(D,A,B) "faddp v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_FDIV_4S(D,A,B) "fdiv v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_FSQRT_4S(D,A,B) "fsqrt v" D ".4s, v" A ".4s"
    #define OP_FRECPE_4S(D,A,B) "frecpe v" D ".4s, v" A ".4s"
    #define OP_FRECPS_4S(D,A,B) "frecps v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_FRSQRTE_4S(D,A,B) "frsqrte v" D ".4s, v" A ".4s"
    #define OP_FRSQRTS_4S(D,A,B) "frsqrts v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_FCVTZS_4S(D,A,B) "fcvtzs v" D ".4s, v" A ".4s"
    #define OP_SCVTF_4S(D,A,B) "scvtf v" D ".4s, v" A ".4s"
    #define OP_FRINTN_4S(D,A,B) "frintn v" D ".4s, v" A ".4s"
    #define OP_FRINT32_4S(D,A,B) "frint32z v" D ".4s, v" A ".4s"

    LAT_VEC(REP16("fadd s0, s0, s1"), 400000, 16); TP_VEC12(OP_FADD_S, 400000);
    record_row(is_x, idx++, "FP32-Sc", "FADD (S)", lat, tp, "1", "Scalar FP32 add");

    LAT_VEC(REP16("fmul s0, s0, s1"), 400000, 16); TP_VEC12(OP_FMUL_S, 400000);
    record_row(is_x, idx++, "FP32-Sc", "FMUL (S)", lat, tp, "1", "Scalar FP32 mul");

    LAT_VEC(REP16("fmadd s0, s1, s2, s0"), 400000, 16); TP_VEC12(OP_FMADD_S, 400000);
    record_row(is_x, idx++, "FP32-Sc", "FMADD (S, acc-fwd)", lat, tp, "1", "Scalar FMA accum");

    LAT_VEC(REP8("fdiv s0, s0, s1"), 120000, 8); TP_VEC12(OP_FDIV_S, 80000);
    record_row(is_x, idx++, "FP32-Sc", "FDIV (S)", lat, tp, "1", "Scalar FP32 div");

    LAT_VEC(REP8("fsqrt s0, s0"), 120000, 8); TP_VEC12(OP_FSQRT_S, 80000);
    record_row(is_x, idx++, "FP32-Sc", "FSQRT (S)", lat, tp, "1", "Scalar FP32 sqrt");

    LAT_VEC(REP16("fcsel s0, s0, s1, ne"), 400000, 16); TP_VEC12(OP_FCSEL_S, 400000);
    record_row(is_x, idx++, "FP32-Sc", "FCSEL (S)", lat, tp, "1", "FP conditional select");

    LAT_VEC(REP16("frint32z s0, s0"), 400000, 16); TP_VEC12(OP_FRINT32_S, 400000);
    record_row(is_x, idx++, "FP32-Sc", "FRINT32Z (S)", lat, tp, "1", "FEAT_FRINTTS");

    LAT_VEC(REP16("fadd v0.4s, v0.4s, v1.4s"), 400000, 16); TP_VEC12(OP_FADD_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FADD.4S", lat, tp, "4", "4x FP32 add");

    LAT_VEC(REP16("fmul v0.4s, v0.4s, v1.4s"), 400000, 16); TP_VEC12(OP_FMUL_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FMUL.4S", lat, tp, "4", "4x FP32 mul");

    LAT_VEC(REP16("fmla v0.4s, v1.4s, v2.4s"), 400000, 16); TP_VEC12(OP_FMLA_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FMLA.4S (acc-fwd)", lat, tp, "4", "Accum-forward latency!");

    LAT_VEC(REP16("fmla v1.4s, v0.4s, v2.4s\nfmla v0.4s, v1.4s, v2.4s"), 200000, 32);
    record_row(is_x, idx++, "NEON-F32", "FMLA.4S (mul-in)", lat, tp, "4", "Multiplicand-in latency");

    LAT_VEC(REP16("fmaxnm v0.4s, v0.4s, v1.4s"), 400000, 16); TP_VEC12(OP_FMAXNM_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FMAXNM.4S", lat, tp, "4", "FP32 clamp/max");

    LAT_VEC(REP16("fmaxv s0, v0.4s"), 400000, 16); TP_VEC12(OP_FMAXV_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FMAXV.4S", lat, tp, "4", "Horizontal FP32 max");

    LAT_VEC(REP16("faddp v0.4s, v0.4s, v1.4s"), 400000, 16); TP_VEC12(OP_FADDP_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FADDP.4S", lat, tp, "4", "Pairwise add (PCF)");

    LAT_VEC(REP8("fdiv v0.4s, v0.4s, v1.4s"), 100000, 8); TP_VEC12(OP_FDIV_4S, 60000);
    record_row(is_x, idx++, "NEON-F32", "FDIV.4S", lat, tp, "4", "CRITICAL: 0.25/c on X925!");

    LAT_VEC(REP8("fsqrt v0.4s, v0.4s"), 100000, 8); TP_VEC12(OP_FSQRT_4S, 60000);
    record_row(is_x, idx++, "NEON-F32", "FSQRT.4S", lat, tp, "4", "CRITICAL: 0.25/c on X925!");

    LAT_VEC(REP16("frecpe v0.4s, v0.4s"), 300000, 16); TP_VEC12(OP_FRECPE_4S, 300000);
    record_row(is_x, idx++, "NEON-F32", "FRECPE.4S", lat, tp, "4", "8x faster tp than FDIV!");

    LAT_VEC(REP16("frecps v0.4s, v0.4s, v1.4s"), 300000, 16); TP_VEC12(OP_FRECPS_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FRECPS.4S", lat, tp, "4", "Newton-Raphson rcp step");

    LAT_VEC(REP16("frsqrte v0.4s, v0.4s"), 300000, 16); TP_VEC12(OP_FRSQRTE_4S, 300000);
    record_row(is_x, idx++, "NEON-F32", "FRSQRTE.4S", lat, tp, "4", "8x faster tp than FSQRT!");

    LAT_VEC(REP16("frsqrts v0.4s, v0.4s, v1.4s"), 300000, 16); TP_VEC12(OP_FRSQRTS_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FRSQRTS.4S", lat, tp, "4", "Newton-Raphson rsqrt step");

    LAT_VEC(REP16("fcvtzs v0.4s, v0.4s"), 400000, 16); TP_VEC12(OP_FCVTZS_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FCVTZS.4S", lat, tp, "4", "Float->Int32");

    LAT_VEC(REP16("scvtf v0.4s, v0.4s"), 400000, 16); TP_VEC12(OP_SCVTF_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "SCVTF.4S", lat, tp, "4", "Int32->Float");

    LAT_VEC(REP16("frintn v0.4s, v0.4s"), 400000, 16); TP_VEC12(OP_FRINTN_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FRINTN.4S", lat, tp, "4", "Round-to-nearest");

    LAT_VEC(REP16("frint32z v0.4s, v0.4s"), 400000, 16); TP_VEC12(OP_FRINT32_4S, 400000);
    record_row(is_x, idx++, "NEON-F32", "FRINT32Z.4S", lat, tp, "4", "FEAT_FRINTTS 4x");

    // --- 2.3 FP16 (.8H), FHM, DotProd, I8MM, BF16, RDM, FCMA, PMULL, SHA3, AES, SM3/SM4 ---
    #define OP_FADD_8H(D,A,B)    "fadd v" D ".8h, v" D ".8h, v" A ".8h"
    #define OP_FMUL_8H(D,A,B)    "fmul v" D ".8h, v" D ".8h, v" A ".8h"
    #define OP_FMLA_8H(D,A,B)    "fmla v" D ".8h, v" A ".8h, v" B ".8h"
    #define OP_FDIV_8H(D,A,B)    "fdiv v" D ".8h, v" A ".8h, v" B ".8h"
    #define OP_FSQRT_8H(D,A,B)   "fsqrt v" D ".8h, v" A ".8h"
    #define OP_FRECPE_8H(D,A,B)  "frecpe v" D ".8h, v" A ".8h"
    #define OP_FRECPS_8H(D,A,B)  "frecps v" D ".8h, v" A ".8h, v" B ".8h"
    #define OP_FRSQRTE_8H(D,A,B) "frsqrte v" D ".8h, v" A ".8h"
    #define OP_FCVTN_4H(D,A,B)   "fcvtn v" D ".4h, v" A ".4s"
    #define OP_FCVTL_4S(D,A,B)   "fcvtl v" D ".4s, v" A ".4h"
    #define OP_FMLAL_4S(D,A,B)   "fmlal v" D ".4s, v" A ".4h, v" B ".4h"
    #define OP_UDOT_4S(D,A,B)    "udot v" D ".4s, v" A ".16b, v" B ".16b"
    #define OP_SDOT_4S(D,A,B)    "sdot v" D ".4s, v" A ".16b, v" B ".16b"
    #define OP_USDOT_4S(D,A,B)   "usdot v" D ".4s, v" A ".16b, v" B ".16b"
    #define OP_UMMLA(D,A,B)      "ummla v" D ".4s, v" A ".16b, v" B ".16b"
    #define OP_SMMLA(D,A,B)      "smmla v" D ".4s, v" A ".16b, v" B ".16b"
    #define OP_BFDOT(D,A,B)      "bfdot v" D ".4s, v" A ".8h, v" B ".8h"
    #define OP_BFMMLA(D,A,B)     "bfmmla v" D ".4s, v" A ".8h, v" B ".8h"
    #define OP_SQRDMLAH_8H(D,A,B) "sqrdmlah v" D ".8h, v" A ".8h, v" B ".8h"
    #define OP_SQRDMLAH_4S(D,A,B) "sqrdmlah v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_FCMLA_4S(D,A,B)   "fcmla v" D ".4s, v" A ".4s, v" B ".4s, #0"
    #define OP_PMULL_8H(D,A,B)   "pmull v" D ".8h, v" A ".8b, v" B ".8b"
    #define OP_PMULL_1Q(D,A,B)   "pmull v" D ".1q, v" A ".1d, v" B ".1d"
    #define OP_EOR3(D,A,B)       "eor3 v" D ".16b, v" D ".16b, v" A ".16b, v" B ".16b"
    #define OP_BCAX(D,A,B)       "bcax v" D ".16b, v" D ".16b, v" A ".16b, v" B ".16b"
    #define OP_RAX1(D,A,B)       "rax1 v" D ".2d, v" A ".2d, v" B ".2d"
    #define OP_AES_PAIR(D,A,B)   "aese v" D ".16b, v" A ".16b\naesmc v" D ".16b, v" D ".16b"
    #define OP_SM4E(D,A,B)       "sm4e v" D ".4s, v" A ".4s"
    #define OP_SM3SS1(D,A,B)     "sm3ss1 v" D ".4s, v" A ".4s, v" B ".4s, v" D ".4s"

    LAT_VEC(REP16("fadd v0.8h, v0.8h, v1.8h"), 400000, 16); TP_VEC12(OP_FADD_8H, 400000);
    record_row(is_x, idx++, "FP16", "FADD.8H", lat, tp, "8", "8-wide FP16 add");

    LAT_VEC(REP16("fmul v0.8h, v0.8h, v1.8h"), 400000, 16); TP_VEC12(OP_FMUL_8H, 400000);
    record_row(is_x, idx++, "FP16", "FMUL.8H", lat, tp, "8", "8-wide FP16 mul");

    LAT_VEC(REP16("fmla v0.8h, v1.8h, v2.8h"), 400000, 16); TP_VEC12(OP_FMLA_8H, 400000);
    record_row(is_x, idx++, "FP16", "FMLA.8H (acc-fwd)", lat, tp, "8", "48 FP16 FMA/c on X925!");

    LAT_VEC(REP8("fdiv v0.8h, v0.8h, v1.8h"), 80000, 8); TP_VEC12(OP_FDIV_8H, 40000);
    record_row(is_x, idx++, "FP16", "FDIV.8H", lat, tp, "8", "TRAP: 0.13/c on X925!");

    LAT_VEC(REP8("fsqrt v0.8h, v0.8h"), 80000, 8); TP_VEC12(OP_FSQRT_8H, 40000);
    record_row(is_x, idx++, "FP16", "FSQRT.8H", lat, tp, "8", "TRAP: 0.13/c on X925!");

    LAT_VEC(REP16("frecpe v0.8h, v0.8h"), 300000, 16); TP_VEC12(OP_FRECPE_8H, 300000);
    record_row(is_x, idx++, "FP16", "FRECPE.8H", lat, tp, "8", "15x faster than FDIV.8H!");

    LAT_VEC(REP16("frecps v0.8h, v0.8h, v1.8h"), 300000, 16); TP_VEC12(OP_FRECPS_8H, 400000);
    record_row(is_x, idx++, "FP16", "FRECPS.8H", lat, tp, "8", "FP16 NR rcp step");

    LAT_VEC(REP16("frsqrte v0.8h, v0.8h"), 300000, 16); TP_VEC12(OP_FRSQRTE_8H, 300000);
    record_row(is_x, idx++, "FP16", "FRSQRTE.8H", lat, tp, "8", "15x faster than FSQRT.8H!");

    LAT_VEC(REP16("fcvtn v0.4h, v0.4s\nfcvtl v0.4s, v0.4h"), 200000, 32); TP_VEC12(OP_FCVTN_4H, 400000);
    record_row(is_x, idx++, "FP16", "FCVTN (4S->4H)", lat, tp, "4", "FP32->FP16 convert");

    TP_VEC12(OP_FCVTL_4S, 400000);
    record_row(is_x, idx++, "FP16", "FCVTL (4H->4S)", lat, tp, "4", "FP16->FP32 convert");

    LAT_VEC(REP16("fmlal v0.4s, v1.4h, v2.4h"), 400000, 16); TP_VEC12(OP_FMLAL_4S, 400000);
    record_row(is_x, idx++, "FHM", "FMLAL (4H->4S)", lat, tp, "4", "Widening FP16->FP32 FMA");

    LAT_VEC(REP16("udot v0.4s, v1.16b, v2.16b"), 400000, 16); TP_VEC12(OP_UDOT_4S, 400000);
    record_row(is_x, idx++, "DotProd", "UDOT.4S (16 MAC)", lat, tp, "16 MAC", "1c accum lat! 64 MAC/c X925");

    LAT_VEC(REP16("sdot v0.4s, v1.16b, v2.16b"), 400000, 16); TP_VEC12(OP_SDOT_4S, 400000);
    record_row(is_x, idx++, "DotProd", "SDOT.4S (16 MAC)", lat, tp, "16 MAC", "Signed 8-bit dot product");

    LAT_VEC(REP16("usdot v0.4s, v1.16b, v2.16b"), 400000, 16); TP_VEC12(OP_USDOT_4S, 400000);
    record_row(is_x, idx++, "I8MM", "USDOT.4S (16 MAC)", lat, tp, "16 MAC", "Mixed u8*s8 dot product");

    LAT_VEC(REP16("ummla v0.4s, v1.16b, v2.16b"), 400000, 16); TP_VEC12(OP_UMMLA, 400000);
    record_row(is_x, idx++, "I8MM", "UMMLA (32 MAC)", lat, tp, "32 MAC", "2x2 u8 matmul (128 MAC/c)");

    LAT_VEC(REP16("smmla v0.4s, v1.16b, v2.16b"), 400000, 16); TP_VEC12(OP_SMMLA, 400000);
    record_row(is_x, idx++, "I8MM", "SMMLA (32 MAC)", lat, tp, "32 MAC", "2x2 s8 matmul (128 MAC/c)");

    LAT_VEC(REP16("bfdot v0.4s, v1.8h, v2.8h"), 400000, 16); TP_VEC12(OP_BFDOT, 400000);
    record_row(is_x, idx++, "BF16", "BFDOT.4S (8 FMA)", lat, tp, "8 FMA", "BF16 dot product");

    LAT_VEC(REP16("bfmmla v0.4s, v1.8h, v2.8h"), 300000, 16); TP_VEC12(OP_BFMMLA, 300000);
    record_row(is_x, idx++, "BF16", "BFMMLA (16 FMA)", lat, tp, "16 FMA", "2x2 BF16 matmul");

    LAT_VEC(REP16("sqrdmlah v0.8h, v1.8h, v2.8h"), 400000, 16); TP_VEC12(OP_SQRDMLAH_8H, 400000);
    record_row(is_x, idx++, "RDM", "SQRDMLAH.8H", lat, tp, "8", "Q15 saturating FMA");

    LAT_VEC(REP16("sqrdmlah v0.4s, v1.4s, v2.4s"), 400000, 16); TP_VEC12(OP_SQRDMLAH_4S, 400000);
    record_row(is_x, idx++, "RDM", "SQRDMLAH.4S", lat, tp, "4", "Q31 saturating FMA");

    LAT_VEC(REP16("fcmla v0.4s, v1.4s, v2.4s, #0"), 400000, 16); TP_VEC12(OP_FCMLA_4S, 400000);
    record_row(is_x, idx++, "FCMA", "FCMLA.4S", lat, tp, "2 cplx", "Complex/2D rotation FMA");

    LAT_VEC(REP16("pmull v0.8h, v0.8b, v1.8b"), 400000, 16); TP_VEC12(OP_PMULL_8H, 400000);
    record_row(is_x, idx++, "PMULL", "PMULL (8B->8H)", lat, tp, "8", "Carry-less Morton spread");

    LAT_VEC(REP16("pmull v0.1q, v0.1d, v1.1d"), 400000, 16); TP_VEC12(OP_PMULL_1Q, 400000);
    record_row(is_x, idx++, "PMULL", "PMULL (1D->1Q)", lat, tp, "1", "64x64->128b poly mul");

    LAT_VEC(REP16("eor3 v0.16b, v0.16b, v1.16b, v2.16b"), 400000, 16); TP_VEC12(OP_EOR3, 400000);
    record_row(is_x, idx++, "SHA3", "EOR3.16B", lat, tp, "16 B", "3-input XOR");

    LAT_VEC(REP16("bcax v0.16b, v0.16b, v1.16b, v2.16b"), 400000, 16); TP_VEC12(OP_BCAX, 400000);
    record_row(is_x, idx++, "SHA3", "BCAX.16B", lat, tp, "16 B", "Bit-clear and XOR");

    LAT_VEC(REP16("rax1 v0.2d, v0.2d, v1.2d"), 400000, 16); TP_VEC12(OP_RAX1, 400000);
    record_row(is_x, idx++, "SHA3", "RAX1.2D", lat, tp, "2", "Rotate-1 & XOR");

    LAT_VEC(REP16("aese v0.16b, v1.16b\naesmc v0.16b, v0.16b"), 300000, 16); TP_VEC12(OP_AES_PAIR, 300000);
    record_row(is_x, idx++, "AES", "AESE+AESMC (pair)", lat, tp, "16 B", "Fused AES film grain PRNG");

    LAT_VEC(REP16("sm4e v0.4s, v1.4s"), 300000, 16); TP_VEC12(OP_SM4E, 300000);
    record_row(is_x, idx++, "SM4", "SM4E.4S", lat, tp, "16 B", "Chinese cipher (PRNG alt)");

    LAT_VEC(REP16("sm3ss1 v0.4s, v1.4s, v2.4s, v0.4s"), 300000, 16); TP_VEC12(OP_SM3SS1, 300000);
    record_row(is_x, idx++, "SM3", "SM3SS1.4S", lat, tp, "16 B", "SM3 hash");

    // --- 2.4 NEON Integer, Permute, Cross-Domain & Structure Ld/St ---
    #define OP_ADD_4S(D,A,B)     "add v" D ".4s, v" D ".4s, v" A ".4s"
    #define OP_UMIN_16B(D,A,B)   "umin v" D ".16b, v" D ".16b, v" A ".16b"
    #define OP_MUL_4S(D,A,B)     "mul v" D ".4s, v" D ".4s, v" A ".4s"
    #define OP_MUL_8H(D,A,B)     "mul v" D ".8h, v" D ".8h, v" A ".8h"
    #define OP_MLA_4S(D,A,B)     "mla v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_MLA_8H(D,A,B)     "mla v" D ".8h, v" A ".8h, v" B ".8h"
    #define OP_URHADD_16B(D,A,B) "urhadd v" D ".16b, v" D ".16b, v" A ".16b"
    #define OP_UHADD_16B(D,A,B)  "uhadd v" D ".16b, v" D ".16b, v" A ".16b"
    #define OP_UMAXV_16B(D,A,B)  "umaxv b" D ", v" A ".16b"
    #define OP_CNT_16B(D,A,B)    "cnt v" D ".16b, v" A ".16b"
    #define OP_TBL1(D,A,B)       "tbl v" D ".16b, {v20.16b}, v" B ".16b"
    #define OP_TBL2(D,A,B)       "tbl v" D ".16b, {v20.16b, v21.16b}, v" B ".16b"
    #define OP_TBL3(D,A,B)       "tbl v" D ".16b, {v20.16b, v21.16b, v22.16b}, v" B ".16b"
    #define OP_TBL4(D,A,B)       "tbl v" D ".16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v" B ".16b"
    #define OP_TRN1_4S(D,A,B)    "trn1 v" D ".4s, v" A ".4s, v" B ".4s"
    #define OP_ZIP1_16B(D,A,B)   "zip1 v" D ".16b, v" A ".16b, v" B ".16b"
    #define OP_UZP1_16B(D,A,B)   "uzp1 v" D ".16b, v" A ".16b, v" B ".16b"
    #define OP_EXT_16B(D,A,B)    "ext v" D ".16b, v" A ".16b, v" B ".16b, #4"
    #define OP_UQXTN_8B(D,A,B)   "uqxtn v" D ".8b, v" A ".8h"
    #define OP_DUP_VV(D,A,B)     "dup v" D ".4s, v" A ".s[0]"

    LAT_VEC(REP16("add v0.4s, v0.4s, v1.4s"), 400000, 16); TP_VEC12(OP_ADD_4S, 400000);
    record_row(is_x, idx++, "NEON-Int", "ADD.4S / .8H / .16B", lat, tp, "4-16", "6x NEON ALU on X925");

    LAT_VEC(REP16("umin v0.16b, v0.16b, v1.16b"), 400000, 16); TP_VEC12(OP_UMIN_16B, 400000);
    record_row(is_x, idx++, "NEON-Int", "UMIN / UMAX.16B", lat, tp, "16 B", "TAA 3x3 clamp");

    LAT_VEC(REP16("mul v0.4s, v0.4s, v1.4s"), 400000, 16); TP_VEC12(OP_MUL_4S, 400000);
    record_row(is_x, idx++, "NEON-Int", "MUL.4S", lat, tp, "4", "Vector int32 mul");

    LAT_VEC(REP16("mul v0.8h, v0.8h, v1.8h"), 400000, 16); TP_VEC12(OP_MUL_8H, 400000);
    record_row(is_x, idx++, "NEON-Int", "MUL.8H", lat, tp, "8", "Vector int16 mul");

    LAT_VEC(REP16("mla v0.4s, v1.4s, v2.4s"), 400000, 16); TP_VEC12(OP_MLA_4S, 400000);
    record_row(is_x, idx++, "NEON-Int", "MLA.4S (acc-fwd)", lat, tp, "4", "Bilinear blend accum");

    LAT_VEC(REP16("mla v0.8h, v1.8h, v2.8h"), 400000, 16); TP_VEC12(OP_MLA_8H, 400000);
    record_row(is_x, idx++, "NEON-Int", "MLA.8H (acc-fwd)", lat, tp, "8", "16-bit blend accum");

    LAT_VEC(REP16("urhadd v0.16b, v0.16b, v1.16b"), 400000, 16); TP_VEC12(OP_URHADD_16B, 400000);
    record_row(is_x, idx++, "NEON-Int", "URHADD.16B", lat, tp, "16 B", "TAA 1/8 blend + GTAO upsample");

    LAT_VEC(REP16("uhadd v0.16b, v0.16b, v1.16b"), 400000, 16); TP_VEC12(OP_UHADD_16B, 400000);
    record_row(is_x, idx++, "NEON-Int", "UHADD.16B", lat, tp, "16 B", "TAA 1/8 blend");

    LAT_VEC(REP16("umaxv b0, v0.16b"), 400000, 16); TP_VEC12(OP_UMAXV_16B, 400000);
    record_row(is_x, idx++, "NEON-Int", "UMAXV.16B", lat, tp, "16 B", "Bloom dark-skip reduction");

    LAT_VEC(REP16("cnt v0.16b, v0.16b"), 400000, 16); TP_VEC12(OP_CNT_16B, 400000);
    record_row(is_x, idx++, "NEON-Int", "CNT.16B", lat, tp, "16 B", "Popcount");

    LAT_VEC(REP16("tbl v0.16b, {v1.16b}, v0.16b"), 400000, 16); TP_VEC12(OP_TBL1, 400000);
    record_row(is_x, idx++, "NEON-Perm", "TBL.16B (1-reg)", lat, tp, "16 B", "XRGB pack/unpack & Morton!");

    LAT_VEC(REP16("tbl v0.16b, {v1.16b, v2.16b}, v0.16b"), 300000, 16); TP_VEC12(OP_TBL2, 300000);
    record_row(is_x, idx++, "NEON-Perm", "TBL.16B (2-reg)", lat, tp, "16 B", "2-reg 32B table lookup");

    LAT_VEC(REP16("tbl v0.16b, {v1.16b, v2.16b, v3.16b}, v0.16b"), 200000, 16); TP_VEC12(OP_TBL3, 200000);
    record_row(is_x, idx++, "NEON-Perm", "TBL.16B (3-reg)", lat, tp, "16 B", "Check penalty vs 1/2-reg");

    LAT_VEC(REP16("tbl v0.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v0.16b"), 200000, 16); TP_VEC12(OP_TBL4, 200000);
    record_row(is_x, idx++, "NEON-Perm", "TBL.16B (4-reg)", lat, tp, "16 B", "Check penalty vs 1/2-reg");

    LAT_VEC(REP16("trn1 v0.4s, v0.4s, v1.4s"), 400000, 16); TP_VEC12(OP_TRN1_4S, 400000);
    record_row(is_x, idx++, "NEON-Perm", "TRN1.4S", lat, tp, "16 B", "AoS<->SoA transpose");

    LAT_VEC(REP16("zip1 v0.16b, v0.16b, v1.16b"), 400000, 16); TP_VEC12(OP_ZIP1_16B, 400000);
    record_row(is_x, idx++, "NEON-Perm", "ZIP1.16B", lat, tp, "16 B", "Interleave");

    LAT_VEC(REP16("uzp1 v0.16b, v0.16b, v1.16b"), 400000, 16); TP_VEC12(OP_UZP1_16B, 400000);
    record_row(is_x, idx++, "NEON-Perm", "UZP1.16B", lat, tp, "16 B", "Deinterleave");

    LAT_VEC(REP16("ext v0.16b, v0.16b, v1.16b, #4"), 400000, 16); TP_VEC12(OP_EXT_16B, 400000);
    record_row(is_x, idx++, "NEON-Perm", "EXT.16B", lat, tp, "16 B", "Sliding-window 3x3 TAA/CAS");

    LAT_VEC(REP16("uqxtn v0.8b, v0.8h"), 400000, 16); TP_VEC12(OP_UQXTN_8B, 400000);
    record_row(is_x, idx++, "NEON-Perm", "UQXTN.8B", lat, tp, "8 B", "FP16->u8 narrow saturate");

    LAT_VEC(REP16("dup v0.4s, v0.s[0]"), 400000, 16); TP_VEC12(OP_DUP_VV, 400000);
    record_row(is_x, idx++, "NEON-Xfer", "DUP.4S (V->V)", lat, tp, "4", "Vector broadcast");

    // Cross-domain V->W->V roundtrip + UMOV/INS/DUP(W->V) throughput
    {
        double best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; uint32_t w = 1; double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("ins v0.s[0], %w0\numov %w0, v0.s[0]") "subs %1, %1, #1\nb.ne 1b\n"
                             : "+r"(w), "+r"(n) :: "v0","cc");
            double c = ((now_ns() - t0) * ghz) / (300000.0 * 16.0);
            if (c < best) best = c;
        }
        double xfer_lat = best;
        // UMOV throughput
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; double t0 = now_ns();
            __asm__ volatile("1:\n"
                REP4("umov w9,v0.s[0]\numov w10,v1.s[0]\numov w11,v2.s[0]\numov w12,v3.s[0]\n"
                     "umov w13,v4.s[0]\numov w14,v5.s[0]\numov w15,v6.s[0]\numov w16,v7.s[0]")
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "x9","x10","x11","x12","x13","x14","x15","x16","cc");
            double o = (300000.0 * 32.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "NEON-Xfer", "UMOV (V->W)", xfer_lat, best, "1", "Cross-domain (SVE2 avoids!)");

        // INS throughput
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; uint32_t w = 7; double t0 = now_ns();
            __asm__ volatile("1:\n"
                REP4("ins v0.s[0],%w1\nins v1.s[0],%w1\nins v2.s[0],%w1\nins v3.s[0],%w1\n"
                     "ins v4.s[0],%w1\nins v5.s[0],%w1\nins v6.s[0],%w1\nins v7.s[0],%w1")
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(w) : "v0","v1","v2","v3","v4","v5","v6","v7","cc");
            double o = (300000.0 * 32.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "NEON-Xfer", "INS (W->V)", xfer_lat, best, "1", "GPR->SIMD insert");

        // DUP W->V throughput
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; uint32_t w = 7; double t0 = now_ns();
            __asm__ volatile("1:\n"
                REP4("dup v0.4s,%w1\ndup v1.4s,%w1\ndup v2.4s,%w1\ndup v3.4s,%w1\n"
                     "dup v4.4s,%w1\ndup v5.4s,%w1\ndup v6.4s,%w1\ndup v7.4s,%w1")
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(w) : "v0","v1","v2","v3","v4","v5","v6","v7","cc");
            double o = (300000.0 * 32.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "NEON-Xfer", "DUP.4S (W->V)", xfer_lat, best, "4", "GPR->SIMD broadcast");
    }

    // NEON L1 Load/Store & Structure LD2/ST2, LD3/ST3, LD4/ST4
    static uint8_t l1buf[4096] __attribute__((aligned(64)));
    {
        double best;
        // LDR Q
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 400000; double t0 = now_ns();
            __asm__ volatile("1:\n"
                "ldr q0,[%1,#0]\nldr q1,[%1,#16]\nldr q2,[%1,#32]\nldr q3,[%1,#48]\n"
                "ldr q4,[%1,#64]\nldr q5,[%1,#80]\nldr q6,[%1,#96]\nldr q7,[%1,#112]\n"
                "ldr q0,[%1,#128]\nldr q1,[%1,#144]\nldr q2,[%1,#160]\nldr q3,[%1,#176]\n"
                "ldr q4,[%1,#192]\nldr q5,[%1,#208]\nldr q6,[%1,#224]\nldr q7,[%1,#240]\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(l1buf)
                : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory");
            double o = (400000.0 * 16.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "NEON-LdSt", "LDR Q (16B, L1)", 0.0, best, "16 B", "4x 128b L1 load = 64 B/c!");

        // LD1[lane]
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; uint8_t *p0 = l1buf, *p1 = l1buf + 64; double t0 = now_ns();
            __asm__ volatile("1:\n"
                "ld1 {v0.s}[0],[%1]\nld1 {v1.s}[0],[%2]\nld1 {v2.s}[0],[%1]\nld1 {v3.s}[0],[%2]\n"
                "ld1 {v4.s}[0],[%1]\nld1 {v5.s}[0],[%2]\nld1 {v6.s}[0],[%1]\nld1 {v7.s}[0],[%2]\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(p0), "r"(p1)
                : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory");
            double o = (300000.0 * 8.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "NEON-LdSt", "LD1 {v.s}[lane] (L1)", 0.0, best, "4 B", "Single-lane gather alt");

        // LD2/ST2, LD3/ST3, LD4/ST4
        #define BENCH_LDST_N(NAME, INSN, BYTES, NOTE) do { \
            double b_op = 0.0; \
            for (int r = 0; r < 4; r++) { \
                uint64_t n = 200000; double t0 = now_ns(); \
                __asm__ volatile("1:\n" REP8(INSN) "subs %0, %0, #1\nb.ne 1b\n" \
                    : "+r"(n) : "r"(l1buf) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory"); \
                double o = (200000.0 * 8.0) / ((now_ns() - t0) * ghz); \
                if (o > b_op) b_op = o; \
            } \
            record_row(is_x, idx++, "NEON-LdSt", NAME, 0.0, b_op, BYTES, NOTE); \
        } while(0)

        BENCH_LDST_N("LD2.16B (32B, L1)", "ld2 {v0.16b,v1.16b}, [%1]", "32 B", "2-way deinterleave");
        BENCH_LDST_N("ST2.16B (32B, L1)", "st2 {v0.16b,v1.16b}, [%1]", "32 B", "2-way interleave");
        BENCH_LDST_N("LD3.16B (48B, L1)", "ld3 {v0.16b,v1.16b,v2.16b}, [%1]", "48 B", "3-way RGB deinterleave");
        BENCH_LDST_N("ST3.16B (48B, L1)", "st3 {v0.16b,v1.16b,v2.16b}, [%1]", "48 B", "3-way RGB interleave");
        BENCH_LDST_N("LD4.16B (64B, L1)", "ld4 {v0.16b,v1.16b,v2.16b,v3.16b}, [%1]", "64 B", "4-way RGBA deinterleave");
        BENCH_LDST_N("ST4.16B (64B, L1)", "st4 {v0.16b,v1.16b,v2.16b,v3.16b}, [%1]", "64 B", "TRAP: 0.17/c on X925!");
    }

    // --- 2.5 SVE2 (VL=16B) & N1X-Exclusive SVE2-BitPerm ---
    #define OP_SVE_FADD(D,A,B)    "fadd z" D ".s, p0/m, z" D ".s, z" A ".s"
    #define OP_SVE_FMLA_S(D,A,B)  "fmla z" D ".s, p0/m, z" A ".s, z" B ".s"
    #define OP_SVE_FMLA_H(D,A,B)  "fmla z" D ".h, p1/m, z" A ".h, z" B ".h"
    #define OP_SVE_UDOT(D,A,B)    "udot z" D ".s, z" A ".b, z" B ".b"
    #define OP_SVE_HISTCNT(D,A,B) "histcnt z" D ".s, p0/z, z" A ".s, z" B ".s"
    #define OP_SVE_BEXT(D,A,B)    "bext z" D ".s, z" A ".s, z" B ".s"
    #define OP_SVE_BDEP(D,A,B)    "bdep z" D ".s, z" A ".s, z" B ".s"
    #define OP_SVE_BGRP(D,A,B)    "bgrp z" D ".s, z" A ".s, z" B ".s"
    #define OP_SVE_TBL(D,A,B)     "tbl z" D ".b, {z20.b}, z" B ".b"
    #define OP_SVE_EOR3(D,A,B)    "eor3 z" D ".d, z" D ".d, z" A ".d, z" B ".d"

    LAT_VEC(REP16("fadd z0.s, p0/m, z0.s, z1.s"), 400000, 16); TP_VEC12(OP_SVE_FADD, 400000);
    record_row(is_x, idx++, "SVE2-128", "SVE FADD.S (4xFP32)", lat, tp, "4", "6-wide SVE2 FP32");

    LAT_VEC(REP16("fmla z0.s, p0/m, z1.s, z2.s"), 400000, 16); TP_VEC12(OP_SVE_FMLA_S, 400000);
    record_row(is_x, idx++, "SVE2-128", "SVE FMLA.S (4xFP32)", lat, tp, "4", "Predicated FP32 FMA");

    LAT_VEC(REP16("fmla z0.h, p1/m, z1.h, z2.h"), 400000, 16); TP_VEC12(OP_SVE_FMLA_H, 400000);
    record_row(is_x, idx++, "SVE2-128", "SVE FMLA.H (8xFP16)", lat, tp, "8", "Predicated FP16 FMA");

    LAT_VEC(REP16("udot z0.s, z1.b, z2.b"), 400000, 16); TP_VEC12(OP_SVE_UDOT, 400000);
    record_row(is_x, idx++, "SVE2-128", "SVE UDOT.S (16 MAC)", lat, tp, "16 MAC", "SVE2 dot product");

    LAT_VEC(REP16("histcnt z0.s, p0/z, z1.s, z0.s"), 300000, 16); TP_VEC12(OP_SVE_HISTCNT, 300000);
    record_row(is_x, idx++, "SVE2-128", "SVE2 HISTCNT.S", lat, tp, "4", "Conflict/histogram count");

    LAT_VEC(REP16("bext z0.s, z0.s, z1.s"), 300000, 16); TP_VEC12(OP_SVE_BEXT, 300000);
    record_row(is_x, idx++, "SVE2-BitP", "SVE2 BEXT.S (N1X-only!)", lat, tp, "4", "Bit-extract (absent Oryon)");

    LAT_VEC(REP16("bdep z0.s, z0.s, z1.s"), 300000, 16); TP_VEC12(OP_SVE_BDEP, 300000);
    record_row(is_x, idx++, "SVE2-BitP", "SVE2 BDEP.S (N1X-only!)", lat, tp, "4", "Bit-deposit (Morton test!)");

    LAT_VEC(REP16("bgrp z0.s, z0.s, z1.s"), 300000, 16); TP_VEC12(OP_SVE_BGRP, 300000);
    record_row(is_x, idx++, "SVE2-BitP", "SVE2 BGRP.S (N1X-only!)", lat, tp, "4", "Bit-group (absent Oryon)");

    LAT_VEC(REP16("tbl z0.b, {z1.b}, z0.b"), 300000, 16); TP_VEC12(OP_SVE_TBL, 300000);
    record_row(is_x, idx++, "SVE2-128", "SVE2 TBL.B (1-reg)", lat, tp, "16 B", "SVE2 byte permute");

    LAT_VEC(REP16("eor3 z0.d, z0.d, z1.d, z2.d"), 400000, 16); TP_VEC12(OP_SVE_EOR3, 400000);
    record_row(is_x, idx++, "SVE2-128", "SVE2 EOR3.D", lat, tp, "16 B", "3-input XOR");

    // SVE2 Contig LD1W, Gather LD1W, Gather LD1B, Scatter ST1W, WHILELO
    {
        static uint32_t gidx[4] __attribute__((aligned(16))) = {0, 64, 128, 192};
        double best;
        // Contig LD1W
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; double t0 = now_ns();
            __asm__ volatile("ptrue p0.s, all\n1:\n"
                "ld1w {z0.s}, p0/z, [%1]\nld1w {z1.s}, p0/z, [%1, #1, mul vl]\n"
                "ld1w {z2.s}, p0/z, [%1, #2, mul vl]\nld1w {z3.s}, p0/z, [%1, #3, mul vl]\n"
                "ld1w {z4.s}, p0/z, [%1, #4, mul vl]\nld1w {z5.s}, p0/z, [%1, #5, mul vl]\n"
                "ld1w {z6.s}, p0/z, [%1, #6, mul vl]\nld1w {z7.s}, p0/z, [%1, #7, mul vl]\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(l1buf)
                : "z0","z1","z2","z3","z4","z5","z6","z7","p0","cc","memory");
            double o = (300000.0 * 8.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "SVE2-128", "SVE LD1W contig (16B)", 0.0, best, "16 B", "Predicated vector load");

        // Gather LD1W (4x32b)
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 200000; double t0 = now_ns();
            __asm__ volatile("ptrue p0.s, all\nldr q20, [%2]\n1:\n"
                "ld1w {z0.s}, p0/z, [%1, z20.s, uxtw]\nld1w {z1.s}, p0/z, [%1, z20.s, uxtw]\n"
                "ld1w {z2.s}, p0/z, [%1, z20.s, uxtw]\nld1w {z3.s}, p0/z, [%1, z20.s, uxtw]\n"
                "ld1w {z4.s}, p0/z, [%1, z20.s, uxtw]\nld1w {z5.s}, p0/z, [%1, z20.s, uxtw]\n"
                "ld1w {z6.s}, p0/z, [%1, z20.s, uxtw]\nld1w {z7.s}, p0/z, [%1, z20.s, uxtw]\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(l1buf), "r"(gidx)
                : "z0","z1","z2","z3","z4","z5","z6","z7","z20","p0","cc","memory");
            double o = (200000.0 * 8.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "SVE2-128", "SVE LD1W gather (4x32b)", 0.0, best, "4x4B", "2.5x faster than Oryon!");

        // Gather LD1B (4x8b)
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 200000; double t0 = now_ns();
            __asm__ volatile("ptrue p0.s, all\nldr q20, [%2]\n1:\n"
                "ld1b {z0.s}, p0/z, [%1, z20.s, uxtw]\nld1b {z1.s}, p0/z, [%1, z20.s, uxtw]\n"
                "ld1b {z2.s}, p0/z, [%1, z20.s, uxtw]\nld1b {z3.s}, p0/z, [%1, z20.s, uxtw]\n"
                "ld1b {z4.s}, p0/z, [%1, z20.s, uxtw]\nld1b {z5.s}, p0/z, [%1, z20.s, uxtw]\n"
                "ld1b {z6.s}, p0/z, [%1, z20.s, uxtw]\nld1b {z7.s}, p0/z, [%1, z20.s, uxtw]\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(l1buf), "r"(gidx)
                : "z0","z1","z2","z3","z4","z5","z6","z7","z20","p0","cc","memory");
            double o = (200000.0 * 8.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "SVE2-128", "SVE LD1B gather (4x8b)", 0.0, best, "4x1B", "Shadow occ byte gather");

        // Scatter ST1W (4x32b)
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 200000; double t0 = now_ns();
            __asm__ volatile("ptrue p0.s, all\nldr q20, [%2]\n1:\n"
                "st1w {z0.s}, p0, [%1, z20.s, uxtw]\nst1w {z1.s}, p0, [%1, z20.s, uxtw]\n"
                "st1w {z2.s}, p0, [%1, z20.s, uxtw]\nst1w {z3.s}, p0, [%1, z20.s, uxtw]\n"
                "st1w {z4.s}, p0, [%1, z20.s, uxtw]\nst1w {z5.s}, p0, [%1, z20.s, uxtw]\n"
                "st1w {z6.s}, p0, [%1, z20.s, uxtw]\nst1w {z7.s}, p0, [%1, z20.s, uxtw]\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(l1buf), "r"(gidx)
                : "z0","z1","z2","z3","z4","z5","z6","z7","z20","p0","cc","memory");
            double o = (200000.0 * 8.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "SVE2-128", "SVE ST1W scatter (4x32b)", 0.0, best, "4x4B", "Vector scatter");

        // WHILELO
        best = 0.0;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000, a = 0, b = 100; double t0 = now_ns();
            __asm__ volatile("1:\n"
                REP8("whilelo p0.s, %1, %2") "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) : "r"(a), "r"(b) : "p0","cc");
            double o = (300000.0 * 8.0) / ((now_ns() - t0) * ghz);
            if (o > best) best = o;
        }
        record_row(is_x, idx++, "SVE2-128", "SVE WHILELO.S", 0.0, best, "4", "Loop tail predicate");
    }
}

// ============================================================================
// Part 2: neon-3d Hot-Path Replacement Study (Tasks A-H) on X925 & A725
// ============================================================================
static void run_tasks_a_to_h(int cpu, const char *label, double ghz) {
    pin_cpu(cpu);
    printf("\n=== NEON-3D HOT-PATH TASK REPLACEMENT STUDY (%s, cpu%d @ %.3f GHz) ===\n", label, cpu, ghz);

    // --- Task B: Morton Swizzle (Full 8b->16b Z-order: Shift/OR vs PMULL vs SVE2 BDEP.S) ---
    {
        double c_shift = 1e9, c_pmull = 1e9, c_bdep = 1e9, c_tbl = 1e9;
        static const uint32_t m_lut[4] = {0x14100400u, 0x1c180c08u, 0x34302420u, 0x3c382c28u};
        static const uint32_t m_even[4] = {0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u};
        static const uint32_t m_odd[4]  = {0xAAAAAAAAu, 0xAAAAAAAAu, 0xAAAAAAAAu, 0xAAAAAAAAu};
        for (int r = 0; r < 4; r++) {
            uint64_t n = 400000; double t0 = now_ns();
            // 4x4-tiled TBL Morton (current v_morton for 4 px)
            __asm__ volatile(
                "ldr q10, [%1]\nmovi v11.4s, #3\nmovi v12.4s, #0xff\n"
                "1:\n"
                REP4("and v2.16b, v0.16b, v11.16b\nand v3.16b, v1.16b, v11.16b\nshl v3.4s, v3.4s, #2\norr v2.16b, v2.16b, v3.16b\n"
                     "tbl v2.16b, {v10.16b}, v2.16b\nand v2.16b, v2.16b, v12.16b\n"
                     "ushr v3.4s, v1.4s, #2\nshl v3.4s, v3.4s, #9\nushr v4.4s, v0.4s, #2\norr v3.16b, v3.16b, v4.16b\n"
                     "shl v4.4s, v3.4s, #1\nadd v3.4s, v3.4s, v4.4s\nshl v3.4s, v3.4s, #6\nadd v2.4s, v2.4s, v3.4s\nadd v0.4s, v0.4s, v11.4s")
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) : "r"(m_lut) : "v0","v1","v2","v3","v4","v10","v11","v12","cc");
            double c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_tbl) c_tbl = c;

            // PMULL full 8b->16b Morton (8 pixels per iter -> report c/4px!)
            n = 400000; t0 = now_ns();
            __asm__ volatile(
                "movi v11.8b, #3\n1:\n"
                REP4("pmull v2.8h, v0.8b, v0.8b\npmull v3.8h, v1.8b, v1.8b\nshl v3.8h, v3.8h, #1\norr v2.16b, v2.16b, v3.16b\nadd v0.8b, v0.8b, v11.8b")
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) :: "v0","v1","v2","v3","v11","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 8.0); // per 4 px (since 8 px/op -> *0.5)
            if (c < c_pmull) c_pmull = c;

            // SVE2-BitPerm BDEP full Morton (4 pixels per iter!)
            n = 400000; t0 = now_ns();
            __asm__ volatile(
                "ldr q10, [%1]\nldr q11, [%2]\nmovi v12.4s, #3\n1:\n"
                REP4("bdep z2.s, z0.s, z10.s\nbdep z3.s, z1.s, z11.s\norr v2.16b, v2.16b, v3.16b\nadd v0.4s, v0.4s, v12.4s")
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) : "r"(m_even), "r"(m_odd) : "z0","z1","z2","z3","z10","z11","z12","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_bdep) c_bdep = c;

            // Pure bit-spread shift/OR full Morton (4 pixels per iter)
            n = 400000; t0 = now_ns();
            __asm__ volatile(
                "movi v10.4s, #0x0f\nmovi v11.4s, #0x33\nmovi v12.4s, #0x55\n1:\n"
                REP4("shl v2.4s, v0.4s, #4\norr v2.16b, v2.16b, v0.16b\nand v2.16b, v2.16b, v10.16b\n"
                     "shl v3.4s, v2.4s, #2\norr v2.16b, v2.16b, v3.16b\nand v2.16b, v2.16b, v11.16b\n"
                     "shl v3.4s, v2.4s, #1\norr v2.16b, v2.16b, v3.16b\nand v2.16b, v2.16b, v12.16b\n"
                     "add v0.4s, v0.4s, v10.4s")
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) :: "v0","v2","v3","v10","v11","v12","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_shift) c_shift = c;
        }
        printf("  Task B (Morton / 4px): 4x4-TBL=%.2f c | Full-Shift=%.2f c | PMULL=%.2f c (%.2fx) | SVE2-BDEP=%.2f c (%.2fx)\n",
               c_tbl, c_shift, c_pmull, c_shift/c_pmull, c_bdep, c_shift/c_bdep);
    }

    // --- Task C: 2x2 Bilinear RGBA8 Blend (MLA.4S vs TBL + UDOT.4S) ---
    {
        double c_mla = 1e9, c_udot = 1e9;
        static const uint8_t t_udot[16] = {0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15};
        for (int r = 0; r < 4; r++) {
            uint64_t n = 400000; double t0 = now_ns();
            // Current 4-pixel 16-bit split MLA.4S bilinear (4 px/op)
            __asm__ volatile(
                "movi v22.4s, #0xff\n1:\n"
                REP4("and v5.16b,v0.16b,v22.16b\nushr v6.4s,v0.4s,#8\nand v6.16b,v6.16b,v22.16b\nmul v20.4s,v5.4s,v12.4s\nmul v21.4s,v6.4s,v12.4s\n"
                     "and v5.16b,v1.16b,v22.16b\nushr v6.4s,v1.4s,#8\nand v6.16b,v6.16b,v22.16b\nmla v20.4s,v5.4s,v13.4s\nmla v21.4s,v6.4s,v13.4s\n"
                     "and v5.16b,v2.16b,v22.16b\nushr v6.4s,v2.4s,#8\nand v6.16b,v6.16b,v22.16b\nmla v20.4s,v5.4s,v14.4s\nmla v21.4s,v6.4s,v14.4s\n"
                     "and v5.16b,v3.16b,v22.16b\nushr v6.4s,v3.4s,#8\nand v6.16b,v6.16b,v22.16b\nmla v20.4s,v5.4s,v15.4s\nmla v21.4s,v6.4s,v15.4s\n"
                     "add v0.4s, v0.4s, v20.4s")
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) :: "v0","v1","v2","v3","v5","v6","v12","v13","v14","v15","v20","v21","v22","cc");
            double c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_mla) c_mla = c;

            // TBL + UDOT.4S bilinear (per 4 px = 4x TBL+UDOT!)
            n = 400000; t0 = now_ns();
            __asm__ volatile(
                "ldr q10, [%1]\n1:\n"
                REP4("movi v20.4s, #0\ntbl v5.16b, {v0.16b}, v10.16b\nudot v20.4s, v5.16b, v12.16b\n"
                     "movi v21.4s, #0\ntbl v6.16b, {v1.16b}, v10.16b\nudot v21.4s, v6.16b, v13.16b\n"
                     "movi v22.4s, #0\ntbl v7.16b, {v2.16b}, v10.16b\nudot v22.4s, v7.16b, v14.16b\n"
                     "movi v23.4s, #0\ntbl v8.16b, {v3.16b}, v10.16b\nudot v23.4s, v8.16b, v15.16b\n"
                     "add v0.4s, v0.4s, v20.4s")
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) : "r"(t_udot) : "v0","v1","v2","v3","v5","v6","v7","v8","v10","v12","v13","v14","v15","v20","v21","v22","v23","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_udot) c_udot = c;
        }
        printf("  Task C (2x2 Bilinear / 4px): Current-MLA.4S=%.2f c | TBL+UDOT.4S=%.2f c (%.2fx)\n",
               c_mla, c_udot, c_mla / c_udot);
    }

    // --- Task D: 3x Texture Gather (ALB+ORM+NRM): Scalar UMOV+LDR+INS vs SVE2 LD1W ---
    {
        static uint32_t tex[1024] __attribute__((aligned(64)));
        static uint32_t offs[4] __attribute__((aligned(16))) = {0, 256, 512, 768};
        double c_sc = 1e9, c_sve = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 300000; double t0 = now_ns();
            __asm__ volatile(
                "ldr q2, [%2]\n1:\n"
                "umov w0,v2.s[0]\nadd x3,%1,x0\nldr w4,[x3,#0]\nins v20.s[0],w4\nldr w4,[x3,#64]\nins v14.s[0],w4\nldr w4,[x3,#128]\nins v15.s[0],w4\n"
                "umov w0,v2.s[1]\nadd x3,%1,x0\nldr w4,[x3,#0]\nins v20.s[1],w4\nldr w4,[x3,#64]\nins v14.s[1],w4\nldr w4,[x3,#128]\nins v15.s[1],w4\n"
                "umov w0,v2.s[2]\nadd x3,%1,x0\nldr w4,[x3,#0]\nins v20.s[2],w4\nldr w4,[x3,#64]\nins v14.s[2],w4\nldr w4,[x3,#128]\nins v15.s[2],w4\n"
                "umov w0,v2.s[3]\nadd x3,%1,x0\nldr w4,[x3,#0]\nins v20.s[3],w4\nldr w4,[x3,#64]\nins v14.s[3],w4\nldr w4,[x3,#128]\nins v15.s[3],w4\n"
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) : "r"(tex), "r"(offs) : "x0","x3","x4","v2","v14","v15","v20","cc","memory");
            double c = ((now_ns() - t0) * ghz) / 300000.0;
            if (c < c_sc) c_sc = c;

            n = 300000; t0 = now_ns();
            __asm__ volatile(
                "ptrue p0.s, all\nldr q2, [%2]\nadd x3, %1, #64\nadd x4, %1, #128\n1:\n"
                REP4("ld1w {z20.s}, p0/z, [%1, z2.s, uxtw]\nld1w {z14.s}, p0/z, [x3, z2.s, uxtw]\nld1w {z15.s}, p0/z, [x4, z2.s, uxtw]")
                "subs %0, %0, #1\nb.ne 1b\n"
                : "+r"(n) : "r"(tex), "r"(offs) : "x3","x4","z2","z14","z15","z20","p0","cc","memory");
            c = ((now_ns() - t0) * ghz) / (300000.0 * 4.0);
            if (c < c_sve) c_sve = c;
        }
        printf("  Task D (4-lane ALB+ORM+NRM gather): Scalar-UMOV+LDR+INS=%.2f c | SVE2-LD1W=%.2f c (%.2fx)\n",
               c_sc, c_sve, c_sc / c_sve);
    }

    // --- Task E: TAA 1/8 Blend (10-insn USUBL vs 3-insn UHADD+URHADD) & ACES FP32 vs FP16 ---
    {
        double c_taa_old = 1e9, c_taa_new = 1e9;
        double c_aces32 = 1e9, c_aces16_fdiv = 1e9, c_aces16_rcp0 = 1e9, c_aces16_rcp1 = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 400000; double t0 = now_ns();
            __asm__ volatile("1:\n"
                REP4("usubl v4.8h,v0.8b,v1.8b\nusubl2 v5.8h,v0.16b,v1.16b\nsrshr v4.8h,v4.8h,#3\nsrshr v5.8h,v5.8h,#3\n"
                     "uxtl v6.8h,v1.8b\nuxtl2 v7.8h,v1.16b\nadd v4.8h,v6.8h,v4.8h\nadd v5.8h,v7.8h,v5.8h\nxtn v0.8b,v4.8h\nxtn2 v0.16b,v5.8h")
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v4","v5","v6","v7","cc");
            double c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_taa_old) c_taa_old = c;

            n = 400000; t0 = now_ns();
            __asm__ volatile("1:\n"
                REP4("uhadd v4.16b,v0.16b,v1.16b\nuhadd v4.16b,v4.16b,v1.16b\nurhadd v0.16b,v4.16b,v1.16b")
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v4","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_taa_new) c_taa_new = c;

            // ACES + Gamma (per 8 pixels, 3 channels!)
            static const float k32[4] = {2.51f, 0.03f, 2.43f, 0.59f};
            n = 200000; t0 = now_ns();
            // FP32 4-wide x2 = 8px (with FDIV+FSQRT)
            __asm__ volatile("ld1 {v10.4s},[%1]\n1:\n"
                "mov v12.16b,v10.16b\nfmla v12.4s,v0.4s,v10.4s\nfmul v12.4s,v0.4s,v12.4s\n"
                "mov v13.16b,v10.16b\nfmla v13.4s,v0.4s,v10.4s\nfdiv v0.4s,v12.4s,v13.4s\nfsqrt v0.4s,v0.4s\n"
                "mov v12.16b,v10.16b\nfmla v12.4s,v1.4s,v10.4s\nfmul v12.4s,v1.4s,v12.4s\n"
                "mov v13.16b,v10.16b\nfmla v13.4s,v1.4s,v10.4s\nfdiv v1.4s,v12.4s,v13.4s\nfsqrt v1.4s,v1.4s\n"
                "mov v12.16b,v10.16b\nfmla v12.4s,v2.4s,v10.4s\nfmul v12.4s,v2.4s,v12.4s\n"
                "mov v13.16b,v10.16b\nfmla v13.4s,v2.4s,v10.4s\nfdiv v2.4s,v12.4s,v13.4s\nfsqrt v2.4s,v2.4s\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(k32) : "v0","v1","v2","v10","v12","v13","cc");
            c = ((now_ns() - t0) * ghz) / 200000.0 * 2.0; // scaled to 8px
            if (c < c_aces32) c_aces32 = c;

            // FP16 8-wide with FDIV.8H + FSQRT.8H
            n = 200000; t0 = now_ns();
            __asm__ volatile("fcvtn v10.4h,v10.4s\n1:\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v0.8h,v10.8h\nfmul v12.8h,v0.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v0.8h,v10.8h\nfdiv v0.8h,v12.8h,v13.8h\nfsqrt v0.8h,v0.8h\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v1.8h,v10.8h\nfmul v12.8h,v1.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v1.8h,v10.8h\nfdiv v1.8h,v12.8h,v13.8h\nfsqrt v1.8h,v1.8h\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v2.8h,v10.8h\nfmul v12.8h,v2.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v2.8h,v10.8h\nfdiv v2.8h,v12.8h,v13.8h\nfsqrt v2.8h,v2.8h\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v2","v10","v12","v13","cc");
            c = ((now_ns() - t0) * ghz) / 200000.0;
            if (c < c_aces16_fdiv) c_aces16_fdiv = c;

            // FP16 8-wide with 0-NR FRECPE.8H + x*FRSQRTE.8H (current neon-3d!)
            n = 300000; t0 = now_ns();
            __asm__ volatile("1:\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v0.8h,v10.8h\nfmul v12.8h,v0.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v0.8h,v10.8h\nfrecpe v14.8h,v13.8h\nfmul v0.8h,v12.8h,v14.8h\nfrsqrte v14.8h,v0.8h\nfmul v0.8h,v0.8h,v14.8h\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v1.8h,v10.8h\nfmul v12.8h,v1.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v1.8h,v10.8h\nfrecpe v14.8h,v13.8h\nfmul v1.8h,v12.8h,v14.8h\nfrsqrte v14.8h,v1.8h\nfmul v1.8h,v1.8h,v14.8h\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v2.8h,v10.8h\nfmul v12.8h,v2.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v2.8h,v10.8h\nfrecpe v14.8h,v13.8h\nfmul v2.8h,v12.8h,v14.8h\nfrsqrte v14.8h,v2.8h\nfmul v2.8h,v2.8h,v14.8h\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v2","v10","v12","v13","v14","cc");
            c = ((now_ns() - t0) * ghz) / 300000.0;
            if (c < c_aces16_rcp0) c_aces16_rcp0 = c;

            // FP16 8-wide with 1-NR FRECPE.8H + 0-NR FRSQRTE.8H
            n = 300000; t0 = now_ns();
            __asm__ volatile("1:\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v0.8h,v10.8h\nfmul v12.8h,v0.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v0.8h,v10.8h\nfrecpe v14.8h,v13.8h\nfrecps v15.8h,v13.8h,v14.8h\nfmul v14.8h,v14.8h,v15.8h\nfmul v0.8h,v12.8h,v14.8h\nfrsqrte v14.8h,v0.8h\nfmul v0.8h,v0.8h,v14.8h\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v1.8h,v10.8h\nfmul v12.8h,v1.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v1.8h,v10.8h\nfrecpe v14.8h,v13.8h\nfrecps v15.8h,v13.8h,v14.8h\nfmul v14.8h,v14.8h,v15.8h\nfmul v1.8h,v12.8h,v14.8h\nfrsqrte v14.8h,v1.8h\nfmul v1.8h,v1.8h,v14.8h\n"
                "mov v12.16b,v10.16b\nfmla v12.8h,v2.8h,v10.8h\nfmul v12.8h,v2.8h,v12.8h\n"
                "mov v13.16b,v10.16b\nfmla v13.8h,v2.8h,v10.8h\nfrecpe v14.8h,v13.8h\nfrecps v15.8h,v13.8h,v14.8h\nfmul v14.8h,v14.8h,v15.8h\nfmul v2.8h,v12.8h,v14.8h\nfrsqrte v14.8h,v2.8h\nfmul v2.8h,v2.8h,v14.8h\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v2","v10","v12","v13","v14","v15","cc");
            c = ((now_ns() - t0) * ghz) / 300000.0;
            if (c < c_aces16_rcp1) c_aces16_rcp1 = c;
        }
        printf("  Task E1 (TAA 1/8 / 4px): USUBL-10insn=%.2f c | UHADD+URHADD-3insn=%.2f c (%.2fx)\n",
               c_taa_old, c_taa_new, c_taa_old / c_taa_new);
        printf("  Task E2 (ACES+Gamma / 8px): FP32-FDIV=%.2f c | FP16-FDIV=%.2f c | FP16-0NR=%.2f c (%.2fx) | FP16-1NR=%.2f c (%.2fx)\n",
               c_aces32, c_aces16_fdiv, c_aces16_rcp0, c_aces32/c_aces16_rcp0, c_aces16_rcp1, c_aces32/c_aces16_rcp1);
    }

    // --- Task F: XRGB8888 Unpack/Pack (USHR+AND vs 1-reg TBL vs LD4/ST4) ---
    {
        static uint8_t pbuf[1024] __attribute__((aligned(64)));
        static const uint8_t t_unp[16] = {2,6,10,14, 1,5,9,13, 0,4,8,12, 255,255,255,255};
        double c_sh = 1e9, c_tbl = 1e9, c_ld4 = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 400000; double t0 = now_ns();
            // USHR+AND unpack (16 pixels = 4x LDR Q)
            __asm__ volatile("movi v10.4s, #0xff\n1:\n"
                "ldr q0,[%1,#0]\nushr v1.4s,v0.4s,#16\nand v1.16b,v1.16b,v10.16b\nushr v2.4s,v0.4s,#8\nand v2.16b,v2.16b,v10.16b\nand v3.16b,v0.16b,v10.16b\n"
                "ldr q4,[%1,#16]\nushr v5.4s,v4.4s,#16\nand v5.16b,v5.16b,v10.16b\nushr v6.4s,v4.4s,#8\nand v6.16b,v6.16b,v10.16b\nand v7.16b,v4.16b,v10.16b\n"
                "ldr q0,[%1,#32]\nushr v1.4s,v0.4s,#16\nand v1.16b,v1.16b,v10.16b\nushr v2.4s,v0.4s,#8\nand v2.16b,v2.16b,v10.16b\nand v3.16b,v0.16b,v10.16b\n"
                "ldr q4,[%1,#48]\nushr v5.4s,v4.4s,#16\nand v5.16b,v5.16b,v10.16b\nushr v6.4s,v4.4s,#8\nand v6.16b,v6.16b,v10.16b\nand v7.16b,v4.16b,v10.16b\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(pbuf) : "v0","v1","v2","v3","v4","v5","v6","v7","v10","cc","memory");
            double c = ((now_ns() - t0) * ghz) / 400000.0;
            if (c < c_sh) c_sh = c;

            // 1-reg TBL unpack (16 pixels = 4x LDR Q + 4x TBL)
            n = 400000; t0 = now_ns();
            __asm__ volatile("ldr q10, [%2]\n1:\n"
                "ldr q0,[%1,#0]\ntbl v1.16b,{v0.16b},v10.16b\n"
                "ldr q2,[%1,#16]\ntbl v3.16b,{v2.16b},v10.16b\n"
                "ldr q4,[%1,#32]\ntbl v5.16b,{v4.16b},v10.16b\n"
                "ldr q6,[%1,#48]\ntbl v7.16b,{v6.16b},v10.16b\n"
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(pbuf), "r"(t_unp) : "v0","v1","v2","v3","v4","v5","v6","v7","v10","cc","memory");
            c = ((now_ns() - t0) * ghz) / 400000.0;
            if (c < c_tbl) c_tbl = c;

            // LD4.16B unpack (16 pixels = 1x LD4.16B!)
            n = 400000; t0 = now_ns();
            __asm__ volatile("1:\n"
                REP4("ld4 {v0.16b,v1.16b,v2.16b,v3.16b}, [%1]")
                "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : "r"(pbuf) : "v0","v1","v2","v3","cc","memory");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_ld4) c_ld4 = c;
        }
        printf("  Task F (XRGB8888 Unpack / 16px): USHR+AND=%.2f c | 1-reg-TBL=%.2f c (%.2fx) | LD4.16B=%.2f c (%.2fx)\n",
               c_sh, c_tbl, c_sh/c_tbl, c_ld4, c_sh/c_ld4);
    }

    // --- Task G: Reciprocal & Inv-Sqrt (FDIV vs 0-NR vs 1-NR; FSQRT+FDIV vs FRSQRTE 1-NR) ---
    {
        double c_fdiv=1e9, c_rcp0=1e9, c_rcp1=1e9, c_sqdiv=1e9, c_rsq1=1e9;
        static const float one4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        static const float x4[4]   = {1.37f, 2.41f, 3.89f, 5.13f};
        for (int r = 0; r < 4; r++) {
            uint64_t n = 200000; double t0 = now_ns();
            __asm__ volatile("ld1 {v10.4s},[%1]\nld1 {v11.4s},[%2]\n1:\n"
                "fdiv v0.4s,v10.4s,v11.4s\nfdiv v1.4s,v10.4s,v11.4s\nfdiv v2.4s,v10.4s,v11.4s\nfdiv v3.4s,v10.4s,v11.4s\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) : "r"(one4), "r"(x4) : "v0","v1","v2","v3","v10","v11","cc");
            double c = ((now_ns() - t0) * ghz) / (200000.0 * 4.0);
            if (c < c_fdiv) c_fdiv = c;

            n = 400000; t0 = now_ns();
            __asm__ volatile("ld1 {v11.4s},[%1]\n1:\n"
                "frecpe v0.4s,v11.4s\nfrecpe v1.4s,v11.4s\nfrecpe v2.4s,v11.4s\nfrecpe v3.4s,v11.4s\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) : "r"(x4) : "v0","v1","v2","v3","v11","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_rcp0) c_rcp0 = c;

            n = 300000; t0 = now_ns();
            __asm__ volatile("ld1 {v11.4s},[%1]\n1:\n"
                "frecpe v0.4s,v11.4s\nfrecps v4.4s,v11.4s,v0.4s\nfmul v0.4s,v0.4s,v4.4s\n"
                "frecpe v1.4s,v11.4s\nfrecps v5.4s,v11.4s,v1.4s\nfmul v1.4s,v1.4s,v5.4s\n"
                "frecpe v2.4s,v11.4s\nfrecps v6.4s,v11.4s,v2.4s\nfmul v2.4s,v2.4s,v6.4s\n"
                "frecpe v3.4s,v11.4s\nfrecps v7.4s,v11.4s,v3.4s\nfmul v3.4s,v3.4s,v7.4s\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) : "r"(x4) : "v0","v1","v2","v3","v4","v5","v6","v7","v11","cc");
            c = ((now_ns() - t0) * ghz) / (300000.0 * 4.0);
            if (c < c_rcp1) c_rcp1 = c;

            n = 150000; t0 = now_ns();
            __asm__ volatile("ld1 {v10.4s},[%1]\nld1 {v11.4s},[%2]\n1:\n"
                "fsqrt v0.4s,v11.4s\nfdiv v0.4s,v10.4s,v0.4s\n"
                "fsqrt v1.4s,v11.4s\nfdiv v1.4s,v10.4s,v1.4s\n"
                "fsqrt v2.4s,v11.4s\nfdiv v2.4s,v10.4s,v2.4s\n"
                "fsqrt v3.4s,v11.4s\nfdiv v3.4s,v10.4s,v3.4s\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) : "r"(one4), "r"(x4) : "v0","v1","v2","v3","v10","v11","cc");
            c = ((now_ns() - t0) * ghz) / (150000.0 * 4.0);
            if (c < c_sqdiv) c_sqdiv = c;

            n = 300000; t0 = now_ns();
            __asm__ volatile("ld1 {v11.4s},[%1]\n1:\n"
                "frsqrte v0.4s,v11.4s\nfmul v4.4s,v0.4s,v0.4s\nfrsqrts v4.4s,v11.4s,v4.4s\nfmul v0.4s,v0.4s,v4.4s\n"
                "frsqrte v1.4s,v11.4s\nfmul v5.4s,v1.4s,v1.4s\nfrsqrts v5.4s,v11.4s,v5.4s\nfmul v1.4s,v1.4s,v5.4s\n"
                "frsqrte v2.4s,v11.4s\nfmul v6.4s,v2.4s,v2.4s\nfrsqrts v6.4s,v11.4s,v6.4s\nfmul v2.4s,v2.4s,v6.4s\n"
                "frsqrte v3.4s,v11.4s\nfmul v7.4s,v3.4s,v3.4s\nfrsqrts v7.4s,v11.4s,v7.4s\nfmul v3.4s,v3.4s,v7.4s\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) : "r"(x4) : "v0","v1","v2","v3","v4","v5","v6","v7","v11","cc");
            c = ((now_ns() - t0) * ghz) / (300000.0 * 4.0);
            if (c < c_rsq1) c_rsq1 = c;
        }
        printf("  Task G (Recip/Rsqrt tp c/4): FDIV=%.2f | FRECPE-0NR=%.2f (%.2fx) | FRECPE-1NR=%.2f (%.2fx) | FSQRT+FDIV=%.2f | FRSQRTE-1NR=%.2f (%.2fx)\n",
               c_fdiv, c_rcp0, c_fdiv/c_rcp0, c_rcp1, c_fdiv/c_rcp1, c_sqdiv, c_rsq1, c_sqdiv/c_rsq1);
    }

    // --- Task H: Film Grain PRNG (Wang vs 1-rd AESE+AESMC vs 2-rd AESE+AESMC vs EOR3) ---
    {
        double c_wang=1e9, c_aes1=1e9, c_aes2=1e9, c_eor3=1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 400000; double t0 = now_ns();
            __asm__ volatile("1:\n"
                REP4("ushr v4.4s,v0.4s,#16\neor v0.16b,v0.16b,v4.16b\nmul v0.4s,v0.4s,v10.4s\nushr v4.4s,v0.4s,#15\neor v0.16b,v0.16b,v4.16b\nmul v0.4s,v0.4s,v11.4s")
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) :: "v0","v4","v10","v11","cc");
            double c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_wang) c_wang = c;

            n = 400000; t0 = now_ns();
            __asm__ volatile("1:\n"
                "aese v0.16b,v10.16b\naesmc v0.16b,v0.16b\naese v1.16b,v10.16b\naesmc v1.16b,v1.16b\n"
                "aese v2.16b,v10.16b\naesmc v2.16b,v2.16b\naese v3.16b,v10.16b\naesmc v3.16b,v3.16b\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v2","v3","v10","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 4.0);
            if (c < c_aes1) c_aes1 = c;

            n = 400000; t0 = now_ns();
            __asm__ volatile("1:\n"
                "aese v0.16b,v10.16b\naesmc v0.16b,v0.16b\naese v0.16b,v10.16b\naesmc v0.16b,v0.16b\n"
                "aese v1.16b,v10.16b\naesmc v1.16b,v1.16b\naese v1.16b,v10.16b\naesmc v1.16b,v1.16b\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v10","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 2.0);
            if (c < c_aes2) c_aes2 = c;

            n = 400000; t0 = now_ns();
            __asm__ volatile("1:\n"
                "shl v4.4s,v0.4s,#13\nushr v5.4s,v0.4s,#17\neor3 v0.16b,v0.16b,v4.16b,v5.16b\n"
                "shl v4.4s,v0.4s,#5\neor v0.16b,v0.16b,v4.16b\n"
                "shl v4.4s,v1.4s,#13\nushr v5.4s,v1.4s,#17\neor3 v1.16b,v1.16b,v4.16b,v5.16b\n"
                "shl v4.4s,v1.4s,#5\neor v1.16b,v1.16b,v4.16b\n"
                "subs %0,%0,#1\nb.ne 1b\n" : "+r"(n) :: "v0","v1","v4","v5","cc");
            c = ((now_ns() - t0) * ghz) / (400000.0 * 2.0);
            if (c < c_eor3) c_eor3 = c;
        }
        printf("  Task H (Film Grain PRNG / 16B): Wang=%.2f c | AESE-1rd=%.2f c (%.2fx) | AESE-2rd=%.2f c (%.2fx) | EOR3=%.2f c\n",
               c_wang, c_aes1, c_wang/c_aes1, c_aes2, c_wang/c_aes2, c_eor3);
    }
}

// ============================================================================
// Part 3: FP16 ACES+Gamma Accuracy on N1X (RPRES=0!) — 0-NR vs 1-NR vs Exact
// ============================================================================
static void check_fp16_aces_accuracy(void) {
    printf("\n=== FP16 ACES+GAMMA ACCURACY CHECK ON N1X (RPRES=0) ===\n");
    int max_err0 = 0, exact0 = 0, max_err1 = 0, exact1 = 0, total = 0;
    for (int i = 0; i <= 6400; i++) {
        float x = (float)i * 0.01f;
        double ref = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        if (ref > 1.0) ref = 1.0;
        if (ref < 0.0) ref = 0.0;
        int ref_u8 = (int)(sqrt(ref) * 255.0 + 0.5);

        // Execute real N1X FP16 0-NR & 1-NR ACES+Gamma instructions!
        float xin[4] = {x, x, x, x};
        uint16_t out0[8], out1[8];
        float kbuf[8] = {2.51f, 0.03f, 2.43f, 0.59f, 0.14f, 1.0f, 255.0f, 0.0001f};
        __asm__ volatile(
            "ld1 {v0.4s}, [%2]\nfcvtn v0.4h, v0.4s\n"
            "ld1 {v1.4s, v2.4s}, [%3]\nfcvtn v1.4h, v1.4s\nfcvtn2 v1.8h, v2.4s\n" // h0=2.51,h1=.03,h2=2.43,h3=.59,h4=.14,h5=1,h6=255,h7=1e-4
            "dup v2.8h, v1.h[0]\ndup v3.8h, v1.h[1]\ndup v4.8h, v1.h[2]\ndup v5.8h, v1.h[3]\n"
            "dup v6.8h, v1.h[4]\ndup v7.8h, v1.h[5]\ndup v8.8h, v1.h[6]\ndup v9.8h, v1.h[7]\n"
            // num = x*(2.51*x+0.03), den = x*(2.43*x+0.59)+0.14
            "mov v12.16b, v3.16b\nfmla v12.8h, v0.8h, v2.8h\nfmul v12.8h, v0.8h, v12.8h\n"
            "mov v13.16b, v5.16b\nfmla v13.8h, v0.8h, v4.8h\nmov v14.16b, v6.16b\nfmla v14.8h, v0.8h, v13.8h\n"
            // 0-NR path
            "frecpe v15.8h, v14.8h\nfmul v16.8h, v12.8h, v15.8h\nfmin v16.8h, v16.8h, v7.8h\n"
            "fmax v17.8h, v16.8h, v9.8h\nfrsqrte v17.8h, v17.8h\nfmul v16.8h, v16.8h, v17.8h\n"
            "fmul v16.8h, v16.8h, v8.8h\nfcvtzu v16.8h, v16.8h\nst1 {v16.8h}, [%0]\n"
            // 1-NR path
            "frecps v18.8h, v14.8h, v15.8h\nfmul v15.8h, v15.8h, v18.8h\nfmul v16.8h, v12.8h, v15.8h\nfmin v16.8h, v16.8h, v7.8h\n"
            "fmax v17.8h, v16.8h, v9.8h\nfrsqrte v18.8h, v17.8h\nfmul v19.8h, v18.8h, v18.8h\nfrsqrts v19.8h, v17.8h, v19.8h\nfmul v18.8h, v18.8h, v19.8h\n"
            "fmul v16.8h, v16.8h, v18.8h\nfmul v16.8h, v16.8h, v8.8h\nfcvtzu v16.8h, v16.8h\nst1 {v16.8h}, [%1]\n"
            :: "r"(out0), "r"(out1), "r"(xin), "r"(kbuf)
            : "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v12","v13","v14","v15","v16","v17","v18","v19","memory");
        int e0 = abs((int)out0[0] - ref_u8);
        int e1 = abs((int)out1[0] - ref_u8);
        if (e0 > max_err0) max_err0 = e0;
        if (e1 > max_err1) max_err1 = e1;
        if (e0 == 0) exact0++;
        if (e1 == 0) exact1++;
        total++;
    }
    printf("  FP16 ACES+Gamma [0..64] (RPRES=0): 0-NR max_err=%d/255 (exact=%.1f%%) | 1-NR max_err=%d/255 (exact=%.1f%%)\n",
           max_err0, 100.0*exact0/total, max_err1, 100.0*exact1/total);
}

int main(void) {
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); g_qpc_freq = f.QuadPart;

    double ghz_x = calibrate_ghz(15);
    double ghz_a = calibrate_ghz(0);
    printf("NVIDIA RTX Spark N1X Exhaustive ISA Matrix Probe\n");
    printf("Calibrated Clocks: Cortex-X925 (cpu15) = %.3f GHz | Cortex-A725 (cpu0) = %.3f GHz\n\n", ghz_x, ghz_a);

    measure_isa_core(15, 1, ghz_x);
    measure_isa_core(0,  0, ghz_a);

    printf("%-10s | %-28s | %6s | %6s | %6s | %6s | %-7s | %s\n",
           "Class", "Instruction", "X_Lat", "X_Op/c", "A_Lat", "A_Op/c", "Lanes", "Notes");
    printf("-----------+------------------------------+--------+--------+--------+--------+---------+----------------------------\n");
    for (int i = 0; i < g_nrows; i++) {
        Row *r = &g_rows[i];
        char xl[16], xt[16], al[16], at[16];
        if (r->x_lat > 0) snprintf(xl, sizeof(xl), "%6.2f", r->x_lat); else strcpy(xl, "   -  ");
        if (r->x_tp  > 0) snprintf(xt, sizeof(xt), "%6.2f", r->x_tp);  else strcpy(xt, "   -  ");
        if (r->a_lat > 0) snprintf(al, sizeof(al), "%6.2f", r->a_lat); else strcpy(al, "   -  ");
        if (r->a_tp  > 0) snprintf(at, sizeof(at), "%6.2f", r->a_tp);  else strcpy(at, "   -  ");
        printf("%-10s | %-28s | %s | %s | %s | %s | %-7s | %s\n",
               r->cat, r->insn, xl, xt, al, at, r->lanes, r->note);
    }

    run_tasks_a_to_h(15, "Cortex-X925", ghz_x);
    run_tasks_a_to_h(0,  "Cortex-A725", ghz_a);
    check_fp16_aces_accuracy();
    return 0;
}
