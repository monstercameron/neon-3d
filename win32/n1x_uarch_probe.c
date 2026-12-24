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
    DWORD_PTR mask = ((DWORD_PTR)1) << cpu;
    SetThreadAffinityMask(GetCurrentThread(), mask);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    Sleep(1);
}

// -----------------------------------------------------------------------------
// VEH-guarded single-instruction EL0 trap probe (advances PC += 4 on SIGILL/PRIV)
// -----------------------------------------------------------------------------
static volatile LONG g_trap_active = 0;
static volatile LONG g_trap_hit = 0;
static volatile DWORD g_trap_code = 0;

static LONG CALLBACK probe_veh(EXCEPTION_POINTERS *ep) {
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (g_trap_active &&
        (code == EXCEPTION_ILLEGAL_INSTRUCTION ||
         code == EXCEPTION_PRIV_INSTRUCTION ||
         code == EXCEPTION_ACCESS_VIOLATION)) {
        g_trap_hit = 1;
        g_trap_code = code;
        ep->ContextRecord->Pc += 4;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static void dump_topology(void) {
    printf("=== 1. WINDOWS HARDWARE TOPOLOGY & CACHE HIERARCHY ===\n");
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, NULL, &len);
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        printf("GetLogicalProcessorInformationEx failed\n");
        free(buf);
        return;
    }

    size_t off = 0;
    int core_idx = 0;
    while (off < len) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
        if (p->Relationship == RelationProcessorCore) {
            printf("  CORE %2d: Mask=0x%05llX EfficiencyClass=%u Flags=0x%X\n",
                   core_idx++, (unsigned long long)p->Processor.GroupMask[0].Mask,
                   p->Processor.EfficiencyClass, p->Processor.Flags);
        } else if (p->Relationship == RelationCache) {
            const char *ctype = (p->Cache.Type == CacheUnified) ? "Unified"
                              : (p->Cache.Type == CacheInstruction) ? "Inst"
                              : (p->Cache.Type == CacheData) ? "Data" : "Trace";
            printf("  CACHE L%u %-7s: Size=%6lu KiB  Line=%u B  Assoc=%2u  Mask=0x%05llX\n",
                   p->Cache.Level, ctype, (unsigned long)(p->Cache.CacheSize / 1024u),
                   p->Cache.LineSize, p->Cache.Associativity,
                   (unsigned long long)p->Cache.GroupMask.Mask);
        } else if (p->Relationship == RelationNumaNode) {
            printf("  NUMA Node %lu: Mask=0x%05llX\n",
                   p->NumaNode.NodeNumber, (unsigned long long)p->NumaNode.GroupMask.Mask);
        } else if (p->Relationship == RelationProcessorPackage) {
            printf("  PACKAGE: Mask=0x%05llX\n", (unsigned long long)p->Processor.GroupMask[0].Mask);
        } else if (p->Relationship == RelationProcessorDie) {
            printf("  DIE: Mask=0x%05llX\n", (unsigned long long)p->Processor.GroupMask[0].Mask);
        } else if (p->Relationship == RelationProcessorModule) {
            printf("  MODULE: Mask=0x%05llX\n", (unsigned long long)p->Processor.GroupMask[0].Mask);
        }
        off += p->Size;
    }
    free(buf);

    // Query key PF_ARM_* Windows processor features
    struct { DWORD id; const char *name; } pfs[] = {
        { 18, "PF_ARM_NEON_INSTRUCTIONS_AVAILABLE" },
        { 24, "PF_ARM_V8_INSTRUCTIONS_AVAILABLE" },
        { 25, "PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE" },
        { 26, "PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE" },
        { 34, "PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE" },
        { 43, "PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE" },
        { 44, "PF_ARM_V83_JSCVT_INSTRUCTIONS_AVAILABLE" },
        { 45, "PF_ARM_V83_LRCPC_INSTRUCTIONS_AVAILABLE" },
        { 46, "PF_ARM_SVE_INSTRUCTIONS_AVAILABLE" },
        { 47, "PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE" },
        { 48, "PF_ARM_SVE2_1_INSTRUCTIONS_AVAILABLE" },
        { 49, "PF_ARM_SVE_MAX_SVE_VECTOR_LENGTH" },
        { 50, "PF_ARM_SVE_AES_INSTRUCTIONS_AVAILABLE" },
        { 51, "PF_ARM_SVE_PMULL128_INSTRUCTIONS_AVAILABLE" },
        { 52, "PF_ARM_SVE_BITPERM_INSTRUCTIONS_AVAILABLE" },
        { 53, "PF_ARM_SVE_BF16_INSTRUCTIONS_AVAILABLE" },
        { 54, "PF_ARM_SVE_EBF16_INSTRUCTIONS_AVAILABLE" },
        { 55, "PF_ARM_SVE_B16B16_INSTRUCTIONS_AVAILABLE" },
        { 56, "PF_ARM_SVE_SHA3_INSTRUCTIONS_AVAILABLE" },
        { 57, "PF_ARM_SVE_SM4_INSTRUCTIONS_AVAILABLE" },
        { 58, "PF_ARM_SVE_I8MM_INSTRUCTIONS_AVAILABLE" },
        { 59, "PF_ARM_SVE_F32MM_INSTRUCTIONS_AVAILABLE" },
        { 60, "PF_ARM_SVE_F64MM_INSTRUCTIONS_AVAILABLE" },
        { 61, "PF_ARM_SME_INSTRUCTIONS_AVAILABLE" },
        { 62, "PF_ARM_SME2_INSTRUCTIONS_AVAILABLE" },
        { 64, "PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE" },
        { 65, "PF_ARM_SHA512_INSTRUCTIONS_AVAILABLE" },
        { 66, "PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE" },
        { 67, "PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE" },
    };
    printf("  Windows IsProcessorFeaturePresent:\n");
    for (size_t i = 0; i < sizeof(pfs)/sizeof(pfs[0]); i++) {
        printf("    [%2lu] %-44s = %d\n", pfs[i].id, pfs[i].name, IsProcessorFeaturePresent(pfs[i].id));
    }
}

// -----------------------------------------------------------------------------
// Part 2: Live EL0 Instruction Probes & FPCR.AH Precision Verification
// -----------------------------------------------------------------------------
static int probe_raw_insn(uint32_t word, uint64_t arg0, uint64_t *out0) {
    static uint32_t *page = NULL;
    if (!page) {
        page = (uint32_t *)VirtualAlloc(NULL, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    }
    page[0] = word;
    page[1] = 0xD65F03C0; // ret
    FlushInstructionCache(GetCurrentProcess(), page, 16);
    typedef uint64_t (*fn_t)(uint64_t);
    g_trap_hit = 0;
    g_trap_code = 0;
    g_trap_active = 1;
    uint64_t r = ((fn_t)page)(arg0);
    g_trap_active = 0;
    if (out0) *out0 = r;
    return g_trap_hit ? 0 : 1;
}

static void run_isa_probes(int cpu, const char *label) {
    pin_cpu(cpu);
    printf("\n=== 2. LIVE EL0 INSTRUCTION PROBES (%s, cpu%d) ===\n", label, cpu);

    uint8_t scratch[128] __attribute__((aligned(64)));
    memset(scratch, 0x5A, sizeof(scratch));
    uint64_t out = 0;

    struct { const char *name; uint32_t word; uint64_t arg; } tests[] = {
        { "MRS CNTFRQ_EL0",         0xD53BE000, 0 },
        { "MRS CNTVCT_EL0",         0xD53BE040, 0 },
        { "MRS CTR_EL0",            0xD53B0020, 0 },
        { "MRS DCZID_EL0",          0xD53B00E0, 0 },
        { "MRS FPCR",               0xD53B4400, 0 },
        { "MRS MIDR_EL1 (EL0?)",    0xD5380000, 0 },
        { "DC ZVA, x0 (64B zero)",  0xD50B7420, (uint64_t)(uintptr_t)scratch },
        { "DC CVAU, x0",            0xD50B7B20, (uint64_t)(uintptr_t)scratch },
        { "IC IVAU, x0",            0xD50B7520, (uint64_t)(uintptr_t)scratch },
        { "SVE RDVL x0, #1",        0x04BF5020, 0 },
        { "SME RDSVL x0, #1",       0x04BF5820, 0 },
        { "SME SMSTART (SVCR)",     0xD503477F, 0 },
        { "FP16 FMLA v0.8h",        0x4E400C00, 0 },
        { "FHM FMLAL v0.4s",        0x4E20EC00, 0 },
        { "DotProd UDOT v0.4s",     0x6E809400, 0 },
        { "I8MM USDOT v0.4s",       0x4E809C00, 0 },
        { "I8MM SMMLA v0.4s",       0x4E80A400, 0 },
        { "BF16 BFDOT v0.4s",       0x6E40FC00, 0 },
        { "BF16 BFMMLA v0.4s",      0x6E40EC00, 0 },
        { "RDM SQRDMLAH v0.8h",     0x6E408400, 0 },
        { "FCMA FCMLA v0.4s,#0",    0x6E80C400, 0 },
        { "JSCVT FJCVTZS w0,d0",    0x1E7E0000, 0 },
        { "FRINTTS FRINT32Z s0,s0", 0x1E284000, 0 },
        { "AES AESE v0.16b",        0x4E284800, 0 },
        { "PMULL v0.8h,v0.8b",      0x0E20E000, 0 },
        { "SHA3 EOR3 v0.16b",       0xCE000000, 0 },
        { "SHA512 SHA512H q0",      0xCE608000, 0 },
        { "SM3 SM3SS1 v0.4s",       0xCE400000, 0 },
        { "SM4 SM4E v0.4s",         0xCEC08400, 0 },
        { "CRC32CX w0,w0,x0",       0x9AC05C00, 0 },
        { "LSE LDADDAL x0,x0,[x0]", 0xF8E00000, (uint64_t)(uintptr_t)scratch },
        { "LRCPC LDAPR x0,[x0]",    0xF8BFC000, (uint64_t)(uintptr_t)scratch },
        { "LRCPC2 LDAPUR x0,[x0]",  0xD9400000, (uint64_t)(uintptr_t)scratch },
        { "LRCPC3 LDIAPP x0,x1",    0xD9411800, (uint64_t)(uintptr_t)scratch },
        { "SVE2 BEXT z0.s (BitP)",  0x4580B000, 0 },
        { "SVE F32MM FMMLA z0.s",   0x64A0E400, 0 },
        { "SVE2 HISTCNT z0.s",      0x45A0C000, 0 },
        { "RNDR x0",                0xD53B2400, 0 },
        { "WFET x0",                0xD5031000, 0 },
        { "CSSC SMAX x0,x0,x0",     0x9AC06000, 0 },
        { "CSSC CNT x0,x0",         0xDAC01C00, 0 },
        { "HBC BC.EQ +4",           0x54000030, 0 },
    };

    for (size_t i = 0; i < sizeof(tests)/sizeof(tests[0]); i++) {
        out = 0;
        int ok = probe_raw_insn(tests[i].word, tests[i].arg, &out);
        if (ok) {
            if (strncmp(tests[i].name, "MRS ", 4) == 0 || strstr(tests[i].name, "RDVL") || strstr(tests[i].name, "RDSVL"))
                printf("  %-26s : OK   (val=0x%llX = %llu)\n", tests[i].name, (unsigned long long)out, (unsigned long long)out);
            else
                printf("  %-26s : OK\n", tests[i].name);
        } else {
            printf("  %-26s : TRAP (0x%08lX)\n", tests[i].name, g_trap_code);
        }
    }

    // FPCR writable bits probe + FRECPE/FRSQRTE precision (AH=0 vs AH=1)
    uint64_t orig_fpcr = 0, test_fpcr = 0;
    __asm__ volatile("mrs %0, fpcr" : "=r"(orig_fpcr));
    uint64_t want = 0x03080007ULL; // DN|FZ|FZ16|NEP|AH|FIZ
    __asm__ volatile("msr fpcr, %0" :: "r"(want));
    __asm__ volatile("mrs %0, fpcr" : "=r"(test_fpcr));
    __asm__ volatile("msr fpcr, %0" :: "r"(orig_fpcr));
    printf("  FPCR orig=0x%llX writable_mask(0x3080007)=0x%llX\n",
           (unsigned long long)orig_fpcr, (unsigned long long)test_fpcr);

    // Measure FRECPE & FRSQRTE accuracy with AH=0 vs AH=1 across 65,536 log-uniform floats [1e-4, 1e4]
    for (int ah = 0; ah <= 1; ah++) {
        uint64_t fpv = ah ? (orig_fpcr | 2ULL) : (orig_fpcr & ~2ULL);
        __asm__ volatile("msr fpcr, %0" :: "r"(fpv));
        double max_rel_rcp0 = 0, max_rel_rcp1 = 0, max_rel_rsq0 = 0, max_rel_rsq1 = 0;
        uint32_t max_ulp_rcp0 = 0, max_ulp_rcp1 = 0, max_ulp_rsq0 = 0, max_ulp_rsq1 = 0;
        for (int i = 0; i < 65536; i++) {
            double t = -4.0 + 8.0 * ((double)i / 65535.0);
            float x = (float)pow(10.0, t);
            float r0, r1, q0, q1;
            __asm__ volatile("frecpe %s0, %s1" : "=w"(r0) : "w"(x));
            __asm__ volatile("frecpe %s0, %s1; frecps s2, %s1, %s0; fmul %s0, %s0, s2" : "=&w"(r1) : "w"(x) : "s2");
            __asm__ volatile("frsqrte %s0, %s1" : "=w"(q0) : "w"(x));
            __asm__ volatile("frsqrte %s0, %s1; fmul s2, %s0, %s0; frsqrts s2, %s1, s2; fmul %s0, %s0, s2" : "=&w"(q1) : "w"(x) : "s2");

            float ref_r = 1.0f / x;
            float ref_q = 1.0f / sqrtf(x);
            uint32_t ur0, ur1, urref, uq0, uq1, uqref;
            memcpy(&ur0, &r0, 4); memcpy(&ur1, &r1, 4); memcpy(&urref, &ref_r, 4);
            memcpy(&uq0, &q0, 4); memcpy(&uq1, &q1, 4); memcpy(&uqref, &ref_q, 4);
            uint32_t dr0 = ur0 > urref ? ur0 - urref : urref - ur0;
            uint32_t dr1 = ur1 > urref ? ur1 - urref : urref - ur1;
            uint32_t dq0 = uq0 > uqref ? uq0 - uqref : uqref - uq0;
            uint32_t dq1 = uq1 > uqref ? uq1 - uqref : uqref - uq1;
            if (dr0 > max_ulp_rcp0) max_ulp_rcp0 = dr0;
            if (dr1 > max_ulp_rcp1) max_ulp_rcp1 = dr1;
            if (dq0 > max_ulp_rsq0) max_ulp_rsq0 = dq0;
            if (dq1 > max_ulp_rsq1) max_ulp_rsq1 = dq1;
            double er0 = fabs((double)r0 - (double)ref_r) / fabs((double)ref_r);
            double er1 = fabs((double)r1 - (double)ref_r) / fabs((double)ref_r);
            double eq0 = fabs((double)q0 - (double)ref_q) / fabs((double)ref_q);
            double eq1 = fabs((double)q1 - (double)ref_q) / fabs((double)ref_q);
            if (er0 > max_rel_rcp0) max_rel_rcp0 = er0;
            if (er1 > max_rel_rcp1) max_rel_rcp1 = er1;
            if (eq0 > max_rel_rsq0) max_rel_rsq0 = eq0;
            if (eq1 > max_rel_rsq1) max_rel_rsq1 = eq1;
        }
        printf("  FPCR.AH=%d: FRECPE 0-NR max_ulp=%u (%.2f bits) | 1-NR max_ulp=%u (%.2f bits) | FRSQRTE 0-NR max_ulp=%u (%.2f bits) | 1-NR max_ulp=%u (%.2f bits)\n",
               ah,
               max_ulp_rcp0, -log2(max_rel_rcp0 + 1e-18),
               max_ulp_rcp1, -log2(max_rel_rcp1 + 1e-18),
               max_ulp_rsq0, -log2(max_rel_rsq0 + 1e-18),
               max_ulp_rsq1, -log2(max_rel_rsq1 + 1e-18));
    }
    __asm__ volatile("msr fpcr, %0" :: "r"(orig_fpcr));
}

// -----------------------------------------------------------------------------
// Part 3: Clock Frequency + Exhaustive Latency & Throughput Microbenchmarks
// -----------------------------------------------------------------------------
#define REP8(X) X "\n" X "\n" X "\n" X "\n" X "\n" X "\n" X "\n" X "\n"
#define REP16(X) REP8(X) REP8(X)
#define REP64(X) REP16(X) REP16(X) REP16(X) REP16(X)

static double measure_clock_ghz(int cpu) {
    pin_cpu(cpu);
    // Warm up boost clocks (~50ms)
    uint64_t a = 1, b = 0x9e3779b97f4a7c15ULL;
    const uint64_t iters = 1500000; // 1.5M * 64 = 96M serial 1-cycle EOR ops
    for (int w = 0; w < 2; w++) {
        uint64_t n = iters;
        __asm__ volatile(
            "1:\n"
            REP64("eor %0, %0, %1")
            "subs %2, %2, #1\n"
            "b.ne 1b\n"
            : "+r"(a), "+r"(b), "+r"(n) :: "cc"
        );
    }
    double best_ghz = 0.0;
    for (int r = 0; r < 5; r++) {
        uint64_t n = iters;
        double t0 = now_ns();
        __asm__ volatile(
            "1:\n"
            REP64("eor %0, %0, %1")
            "subs %2, %2, #1\n"
            "b.ne 1b\n"
            : "+r"(a), "+r"(b), "+r"(n) :: "cc"
        );
        double dt = now_ns() - t0;
        double ghz = (double)(iters * 64ULL) / dt;
        if (ghz > best_ghz) best_ghz = ghz;
    }
    volatile uint64_t sink = a; (void)sink;
    return best_ghz;
}

// Generic helper macros for latency & throughput loops (using calibrated GHz!)
#define BENCH_LAT_GP(NAME, INSN_STR, ITERS, OPS_PER_IT) do { \
    uint64_t a = 0x123456789abcdef1ULL, b = 0x3ULL; \
    uint64_t n = (ITERS); \
    double best = 1e9; \
    for (int r = 0; r < 4; r++) { \
        n = (ITERS); \
        double t0 = now_ns(); \
        __asm__ volatile("1:\n" INSN_STR "subs %2, %2, #1\nb.ne 1b\n" : "+r"(a), "+r"(b), "+r"(n) :: "cc"); \
        double c = ((now_ns() - t0) * ghz) / (double)((uint64_t)(ITERS) * (OPS_PER_IT)); \
        if (c < best) best = c; \
    } \
    volatile uint64_t s = a; (void)s; \
    lat_out = best; \
} while(0)

#define BENCH_TP_GP8(INSN0, INSN1, INSN2, INSN3, INSN4, INSN5, INSN6, INSN7, ITERS) do { \
    register uint64_t r0 asm("x9") = 1, r1 asm("x10") = 2, r2 asm("x11") = 3, r3 asm("x12") = 4; \
    register uint64_t r4 asm("x13") = 5, r5 asm("x14") = 6, r6 asm("x15") = 7, r7 asm("x16") = 8; \
    register uint64_t k  asm("x17") = 0x5555555555555555ULL; \
    double best = 0.0; \
    for (int rep = 0; rep < 4; rep++) { \
        uint64_t n = (ITERS) / 4; \
        double t0 = now_ns(); \
        __asm__ volatile( \
            "1:\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            INSN0 "\n" INSN1 "\n" INSN2 "\n" INSN3 "\n" \
            INSN4 "\n" INSN5 "\n" INSN6 "\n" INSN7 "\n" \
            "subs %0, %0, #1\nb.ne 1b\n" \
            : "+r"(n), "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7) \
            : "r"(k) : "cc"); \
        double cyc = (now_ns() - t0) * ghz; \
        double opc = (double)((uint64_t)((ITERS) / 4) * 64ULL) / cyc; \
        if (opc > best) best = opc; \
    } \
    volatile uint64_t s = r0^r1^r2^r3^r4^r5^r6^r7; (void)s; \
    tp_out = best; \
} while(0)

#define BENCH_LAT_VEC(INSN_STR, ITERS, OPS_PER_IT) do { \
    float init[4] = {1.0001f, 1.0002f, 1.0003f, 1.0004f}; \
    float init2[4] = {0.9999f, 0.9998f, 0.9997f, 0.9996f}; \
    double best = 1e9; \
    for (int rep = 0; rep < 4; rep++) { \
        uint64_t n = (ITERS); \
        double t0 = now_ns(); \
        __asm__ volatile( \
            "ld1 {v0.4s}, [%1]\nld1 {v1.4s}, [%2]\nmov v2.16b, v1.16b\nmov v3.16b, v1.16b\n" \
            "1:\n" INSN_STR "subs %0, %0, #1\nb.ne 1b\n" \
            : "+r"(n) : "r"(init), "r"(init2) : "v0","v1","v2","v3","cc","memory"); \
        double c = ((now_ns() - t0) * ghz) / (double)((uint64_t)(ITERS) * (OPS_PER_IT)); \
        if (c < best) best = c; \
    } \
    lat_out = best; \
} while(0)

#define BENCH_TP_VEC12(OP_MACRO, ITERS) do { \
    float init[4] = {1.0001f, 1.0002f, 1.0003f, 1.0004f}; \
    double best = 0.0; \
    for (int rep = 0; rep < 4; rep++) { \
        uint64_t n = (ITERS); \
        double t0 = now_ns(); \
        __asm__ volatile( \
            "ld1 {v0.4s}, [%1]\n" \
            "mov v1.16b, v0.16b\nmov v2.16b, v0.16b\nmov v3.16b, v0.16b\n" \
            "mov v4.16b, v0.16b\nmov v5.16b, v0.16b\nmov v6.16b, v0.16b\n" \
            "mov v7.16b, v0.16b\nmov v16.16b, v0.16b\nmov v17.16b, v0.16b\n" \
            "mov v18.16b, v0.16b\nmov v19.16b, v0.16b\nmov v20.16b, v0.16b\n" \
            "mov v21.16b, v0.16b\nmov v22.16b, v0.16b\nmov v23.16b, v0.16b\n" \
            "1:\n" \
            OP_MACRO("0","20","21") "\n" OP_MACRO("1","20","21") "\n" \
            OP_MACRO("2","20","21") "\n" OP_MACRO("3","20","21") "\n" \
            OP_MACRO("4","20","21") "\n" OP_MACRO("5","20","21") "\n" \
            OP_MACRO("6","20","21") "\n" OP_MACRO("7","20","21") "\n" \
            OP_MACRO("16","20","21") "\n" OP_MACRO("17","20","21") "\n" \
            OP_MACRO("18","20","21") "\n" OP_MACRO("19","20","21") "\n" \
            "subs %0, %0, #1\nb.ne 1b\n" \
            : "+r"(n) : "r"(init) \
            : "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","cc","memory"); \
        double cyc = (now_ns() - t0) * ghz; \
        double opc = (double)((uint64_t)(ITERS) * 12ULL) / cyc; \
        if (opc > best) best = opc; \
    } \
    tp_out = best; \
} while(0)

#define M_FADD4S(d,a,b)   "fadd v" d ".4s, v" d ".4s, v" a ".4s"
#define M_FMUL4S(d,a,b)   "fmul v" d ".4s, v" d ".4s, v" a ".4s"
#define M_FMLA4S(d,a,b)   "fmla v" d ".4s, v" a ".4s, v" b ".4s"
#define M_FDIV4S(d,a,b)   "fdiv v" d ".4s, v" a ".4s, v" b ".4s"
#define M_FSQRT4S(d,a,b)  "fsqrt v" d ".4s, v" a ".4s"
#define M_FRECPE4S(d,a,b) "frecpe v" d ".4s, v" a ".4s"
#define M_FRSQRTE4S(d,a,b) "frsqrte v" d ".4s, v" a ".4s"
#define M_FADD8H(d,a,b)   "fadd v" d ".8h, v" d ".8h, v" a ".8h"
#define M_FMUL8H(d,a,b)   "fmul v" d ".8h, v" d ".8h, v" a ".8h"
#define M_FMLA8H(d,a,b)   "fmla v" d ".8h, v" a ".8h, v" b ".8h"
#define M_FDIV8H(d,a,b)   "fdiv v" d ".8h, v" a ".8h, v" b ".8h"
#define M_FSQRT8H(d,a,b)  "fsqrt v" d ".8h, v" a ".8h"
#define M_FMLAL(d,a,b)    "fmlal v" d ".4s, v" a ".4h, v" b ".4h"
#define M_UDOT(d,a,b)     "udot v" d ".4s, v" a ".16b, v" b ".16b"
#define M_SMMLA(d,a,b)    "smmla v" d ".4s, v" a ".16b, v" b ".16b"
#define M_BFDOT(d,a,b)    "bfdot v" d ".4s, v" a ".8h, v" b ".8h"
#define M_BFMMLA(d,a,b)   "bfmmla v" d ".4s, v" a ".8h, v" b ".8h"
#define M_ADD4S(d,a,b)    "add v" d ".4s, v" d ".4s, v" a ".4s"
#define M_MUL4S(d,a,b)    "mul v" d ".4s, v" d ".4s, v" a ".4s"
#define M_URHADD(d,a,b)   "urhadd v" d ".16b, v" d ".16b, v" a ".16b"
#define M_TBL1(d,a,b)     "tbl v" d ".16b, {v" a ".16b}, v" b ".16b"
#define M_TBL2(d,a,b)     "tbl v" d ".16b, {v20.16b, v21.16b}, v" b ".16b"
#define M_TBL3(d,a,b)     "tbl v" d ".16b, {v20.16b, v21.16b, v22.16b}, v" b ".16b"
#define M_TBL4(d,a,b)     "tbl v" d ".16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v" b ".16b"
#define M_EOR3(d,a,b)     "eor3 v" d ".16b, v" d ".16b, v" a ".16b, v" b ".16b"
#define M_PMULL(d,a,b)    "pmull v" d ".8h, v" a ".8b, v" b ".8b"
#define M_AESE(d,a,b)     "aese v" d ".16b, v" a ".16b\naesmc v" d ".16b, v" d ".16b"
#define M_SQRDMLAH(d,a,b) "sqrdmlah v" d ".8h, v" a ".8h, v" b ".8h"
#define M_FCMLA(d,a,b)    "fcmla v" d ".4s, v" a ".4s, v" b ".4s, #0"
#define M_SVE_FMLA(d,a,b) "fmla z" d ".s, p0/m, z" a ".s, z" b ".s"
#define M_SVE_FMMLA(d,a,b) "fmmla z" d ".s, z" a ".s, z" b ".s"
#define M_SVE_BEXT(d,a,b) "bext z" d ".s, z" a ".s, z" b ".s"

static void run_isa_matrix(int cpu, const char *label, double ghz) {
    pin_cpu(cpu);
    printf("\n=== 3. INSTRUCTION LATENCY & THROUGHPUT MATRIX (%s, cpu%d @ %.3f GHz) ===\n", label, cpu, ghz);
    double lat_out = 0, tp_out = 0;

    // Scalar ALU
    BENCH_LAT_GP("ADD reg",  REP16("add %0, %0, %1"), 1000000, 16);
    BENCH_TP_GP8("add x9,x9,x17","add x10,x10,x17","add x11,x11,x17","add x12,x12,x17","add x13,x13,x17","add x14,x14,x17","add x15,x15,x17","add x16,x16,x17", 1500000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "ADD reg (64b)", lat_out, tp_out);

    BENCH_LAT_GP("ADD imm",  REP16("add %0, %0, #1"), 1000000, 16);
    BENCH_TP_GP8("add x9,x9,#1","add x10,x10,#1","add x11,x11,#1","add x12,x12,#1","add x13,x13,#1","add x14,x14,#1","add x15,x15,#1","add x16,x16,#1", 1500000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "ADD #imm (64b)", lat_out, tp_out);

    BENCH_LAT_GP("MUL 64b",  REP16("mul %0, %0, %1"), 600000, 16);
    BENCH_TP_GP8("mul x9,x9,x17","mul x10,x10,x17","mul x11,x11,x17","mul x12,x12,x17","mul x13,x13,x17","mul x14,x14,x17","mul x15,x15,x17","mul x16,x16,x17", 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "MUL (64b)", lat_out, tp_out);

    BENCH_LAT_GP("MADD 64b", REP16("madd %0, %0, %1, %1"), 600000, 16);
    BENCH_TP_GP8("madd x9,x9,x17,x17","madd x10,x10,x17,x17","madd x11,x11,x17,x17","madd x12,x12,x17,x17","madd x13,x13,x17,x17","madd x14,x14,x17,x17","madd x15,x15,x17,x17","madd x16,x16,x17,x17", 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "MADD (64b)", lat_out, tp_out);

    BENCH_LAT_GP("CLZ 64b",  REP16("clz %0, %0"), 1000000, 16);
    BENCH_TP_GP8("clz x9,x9","clz x10,x10","clz x11,x11","clz x12,x12","clz x13,x13","clz x14,x14","clz x15,x15","clz x16,x16", 1500000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "CLZ (64b)", lat_out, tp_out);

    BENCH_LAT_GP("CRC32CX",  REP16("crc32cx %w0, %w0, %1"), 600000, 16);
    BENCH_TP_GP8("crc32cx w9,w9,x17","crc32cx w10,w10,x17","crc32cx w11,w11,x17","crc32cx w12,w12,x17","crc32cx w13,w13,x17","crc32cx w14,w14,x17","crc32cx w15,w15,x17","crc32cx w16,w16,x17", 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "CRC32CX (64b)", lat_out, tp_out);

    // UDIV 64b
    {
        uint64_t a = 999983ULL * 1000003ULL, b = 1000003ULL;
        double best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 200000;
            double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("udiv %0, %0, %1\nadd %0, %0, %1") "subs %2,%2,#1\nb.ne 1b\n" : "+r"(a), "+r"(b), "+r"(n) :: "cc");
            double c = ((now_ns() - t0) * ghz) / (double)(200000ULL * 8ULL) - 1.0;
            if (c < best) best = c;
        }
        printf("  %-22s Lat=%5.2fc\n", "UDIV (64b)", best);
    }

    // LSE Atomic LDADDAL & LDXR/STXR (uncontended L1)
    {
        uint64_t slot __attribute__((aligned(64))) = 0;
        double best = 1e9;
        for (int r = 0; r < 4; r++) {
            uint64_t n = 400000, one = 1, tmp = 0;
            double t0 = now_ns();
            __asm__ volatile("1:\n" REP8("ldaddal %1, %2, [%3]") "subs %0,%0,#1\nb.ne 1b\n"
                             : "+r"(n), "+r"(one), "+r"(tmp) : "r"(&slot) : "cc", "memory");
            double c = ((now_ns() - t0) * ghz) / (double)(400000ULL * 8ULL);
            if (c < best) best = c;
        }
        printf("  %-22s Lat=%5.2fc  (%.2f ns)\n", "LDADDAL (L1 uncont)", best, best / ghz);
    }

    // NEON FP32
    BENCH_LAT_VEC(REP16("fadd v0.4s, v0.4s, v1.4s"), 600000, 16);
    BENCH_TP_VEC12(M_FADD4S, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP32/c)\n", "FADD.4S", lat_out, tp_out, tp_out * 4.0);

    BENCH_LAT_VEC(REP16("fmul v0.4s, v0.4s, v1.4s"), 600000, 16);
    BENCH_TP_VEC12(M_FMUL4S, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP32/c)\n", "FMUL.4S", lat_out, tp_out, tp_out * 4.0);

    BENCH_LAT_VEC(REP16("fmla v0.4s, v1.4s, v2.4s"), 600000, 16);
    BENCH_TP_VEC12(M_FMLA4S, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FMA/c)\n", "FMLA.4S (accum-fwd)", lat_out, tp_out, tp_out * 4.0);

    BENCH_LAT_VEC(REP16("fdiv v0.4s, v0.4s, v1.4s"), 300000, 16);
    BENCH_TP_VEC12(M_FDIV4S, 400000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP32/c)\n", "FDIV.4S", lat_out, tp_out, tp_out * 4.0);

    BENCH_LAT_VEC(REP16("fsqrt v0.4s, v0.4s"), 300000, 16);
    BENCH_TP_VEC12(M_FSQRT4S, 400000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP32/c)\n", "FSQRT.4S", lat_out, tp_out, tp_out * 4.0);

    BENCH_LAT_VEC(REP16("frecpe v0.4s, v0.4s"), 500000, 16);
    BENCH_TP_VEC12(M_FRECPE4S, 800000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP32/c)\n", "FRECPE.4S", lat_out, tp_out, tp_out * 4.0);

    BENCH_LAT_VEC(REP16("frsqrte v0.4s, v0.4s"), 500000, 16);
    BENCH_TP_VEC12(M_FRSQRTE4S, 800000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP32/c)\n", "FRSQRTE.4S", lat_out, tp_out, tp_out * 4.0);

    // FP16 / FHM / DotProd / I8MM / BF16 / Crypto / Permute
    BENCH_LAT_VEC(REP16("fadd v0.8h, v0.8h, v1.8h"), 600000, 16);
    BENCH_TP_VEC12(M_FADD8H, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP16/c)\n", "FADD.8H", lat_out, tp_out, tp_out * 8.0);

    BENCH_LAT_VEC(REP16("fmla v0.8h, v1.8h, v2.8h"), 600000, 16);
    BENCH_TP_VEC12(M_FMLA8H, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FMA16/c)\n", "FMLA.8H", lat_out, tp_out, tp_out * 8.0);

    BENCH_LAT_VEC(REP16("fdiv v0.8h, v0.8h, v1.8h"), 300000, 16);
    BENCH_TP_VEC12(M_FDIV8H, 400000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP16/c)\n", "FDIV.8H", lat_out, tp_out, tp_out * 8.0);

    BENCH_LAT_VEC(REP16("fsqrt v0.8h, v0.8h"), 300000, 16);
    BENCH_TP_VEC12(M_FSQRT8H, 400000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FP16/c)\n", "FSQRT.8H", lat_out, tp_out, tp_out * 8.0);

    BENCH_LAT_VEC(REP16("fmlal v0.4s, v1.4h, v2.4h"), 600000, 16);
    BENCH_TP_VEC12(M_FMLAL, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FMA/c)\n", "FMLAL (FHM)", lat_out, tp_out, tp_out * 4.0);

    BENCH_LAT_VEC(REP16("udot v0.4s, v1.16b, v2.16b"), 600000, 16);
    BENCH_TP_VEC12(M_UDOT, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f MAC/c)\n", "UDOT.4S (DotProd)", lat_out, tp_out, tp_out * 16.0);

    BENCH_LAT_VEC(REP16("smmla v0.4s, v1.16b, v2.16b"), 600000, 16);
    BENCH_TP_VEC12(M_SMMLA, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f MAC/c)\n", "SMMLA (I8MM)", lat_out, tp_out, tp_out * 32.0);

    BENCH_LAT_VEC(REP16("bfdot v0.4s, v1.8h, v2.8h"), 600000, 16);
    BENCH_TP_VEC12(M_BFDOT, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FMA/c)\n", "BFDOT.4S (BF16)", lat_out, tp_out, tp_out * 8.0);

    BENCH_LAT_VEC(REP16("bfmmla v0.4s, v1.8h, v2.8h"), 600000, 16);
    BENCH_TP_VEC12(M_BFMMLA, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FMA/c)\n", "BFMMLA (BF16)", lat_out, tp_out, tp_out * 16.0);

    BENCH_LAT_VEC(REP16("add v0.4s, v0.4s, v1.4s"), 600000, 16);
    BENCH_TP_VEC12(M_ADD4S, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "ADD.4S (NEON Int)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("mul v0.4s, v0.4s, v1.4s"), 600000, 16);
    BENCH_TP_VEC12(M_MUL4S, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "MUL.4S (NEON Int)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("urhadd v0.16b, v0.16b, v1.16b"), 600000, 16);
    BENCH_TP_VEC12(M_URHADD, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "URHADD.16B (TAA)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("tbl v0.16b, {v1.16b}, v0.16b"), 600000, 16);
    BENCH_TP_VEC12(M_TBL1, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "TBL.16B (1-reg)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("tbl v0.16b, {v1.16b, v2.16b}, v0.16b"), 600000, 16);
    BENCH_TP_VEC12(M_TBL2, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "TBL.16B (2-reg)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("tbl v0.16b, {v1.16b, v2.16b, v3.16b}, v0.16b"), 500000, 16);
    BENCH_TP_VEC12(M_TBL3, 800000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "TBL.16B (3-reg)", lat_out, tp_out);

    BENCH_TP_VEC12(M_TBL4, 800000);
    printf("  %-22s Lat=  N/A   TP=%5.2f ops/c\n", "TBL.16B (4-reg)", tp_out);

    BENCH_LAT_VEC(REP16("eor3 v0.16b, v0.16b, v1.16b, v2.16b"), 600000, 16);
    BENCH_TP_VEC12(M_EOR3, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "EOR3.16B (SHA3)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("pmull v0.8h, v0.8b, v1.8b"), 600000, 16);
    BENCH_TP_VEC12(M_PMULL, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "PMULL (8B->8H)", lat_out, tp_out);

    BENCH_LAT_VEC(REP8("aese v0.16b, v1.16b\naesmc v0.16b, v0.16b"), 600000, 8);
    BENCH_TP_VEC12(M_AESE, 800000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f pairs/c\n", "AESE+AESMC (fused)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("sqrdmlah v0.8h, v1.8h, v2.8h"), 600000, 16);
    BENCH_TP_VEC12(M_SQRDMLAH, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "SQRDMLAH.8H (RDM)", lat_out, tp_out);

    BENCH_LAT_VEC(REP16("fcmla v0.4s, v1.4s, v2.4s, #0"), 600000, 16);
    BENCH_TP_VEC12(M_FCMLA, 1000000);
    printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "FCMLA.4S (FCMA)", lat_out, tp_out);

    // SVE2 128-bit (FMLA.S, FMLA.H, BEXT BitPerm, LD1W gather)
    {
        float init[4] = {1.0001f, 1.0002f, 1.0003f, 1.0004f};
        double best_l = 1e9, best_t = 0;
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 600000;
            double t0 = now_ns();
            __asm__ volatile(
                "ptrue p0.s\nld1 {v0.4s}, [%1]\nmov v1.16b, v0.16b\nmov v2.16b, v0.16b\n"
                "1:\n" REP16("fmla z0.s, p0/m, z1.s, z2.s") "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(init) : "v0","v1","v2","p0","cc","memory");
            double c = ((now_ns() - t0) * ghz) / (double)(600000ULL * 16ULL);
            if (c < best_l) best_l = c;
        }
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 1000000;
            double t0 = now_ns();
            __asm__ volatile(
                "ptrue p0.s\nld1 {v20.4s}, [%1]\nmov v21.16b, v20.16b\n"
                "1:\n"
                M_SVE_FMLA("0","20","21") "\n" M_SVE_FMLA("1","20","21") "\n"
                M_SVE_FMLA("2","20","21") "\n" M_SVE_FMLA("3","20","21") "\n"
                M_SVE_FMLA("4","20","21") "\n" M_SVE_FMLA("5","20","21") "\n"
                M_SVE_FMLA("6","20","21") "\n" M_SVE_FMLA("7","20","21") "\n"
                M_SVE_FMLA("16","20","21") "\n" M_SVE_FMLA("17","20","21") "\n"
                M_SVE_FMLA("18","20","21") "\n" M_SVE_FMLA("19","20","21") "\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(init)
                : "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","p0","cc","memory");
            double opc = (double)(1000000ULL * 12ULL) / ((now_ns() - t0) * ghz);
            if (opc > best_t) best_t = opc;
        }
        printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c  (%5.1f FMA/c)\n", "SVE2 FMLA.S (128b)", best_l, best_t, best_t * 4.0);
    }
    {
        uint32_t gbuf[64] __attribute__((aligned(64)));
        uint32_t idx[4] = {0, 4, 8, 12};
        memset(gbuf, 1, sizeof(gbuf));
        double best_t = 0;
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 400000;
            double t0 = now_ns();
            __asm__ volatile(
                "ptrue p0.s\nld1 {v20.4s}, [%2]\n"
                "1:\n"
                "ld1w {z0.s}, p0/z, [%1, z20.s, uxtw #2]\n"
                "ld1w {z1.s}, p0/z, [%1, z20.s, uxtw #2]\n"
                "ld1w {z2.s}, p0/z, [%1, z20.s, uxtw #2]\n"
                "ld1w {z3.s}, p0/z, [%1, z20.s, uxtw #2]\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(gbuf), "r"(idx) : "v0","v1","v2","v3","v20","p0","cc","memory");
            double opc = (double)(400000ULL * 4ULL) / ((now_ns() - t0) * ghz);
            if (opc > best_t) best_t = opc;
        }
        printf("  %-22s TP=%5.2f ops/c  (%5.1f lanes/c)\n", "SVE2 LD1W Gather (4x)", best_t, best_t * 4.0);
    }
    {
        uint32_t init[4] = {0x55555555u, 0x33333333u, 0x0F0F0F0Fu, 0x00FF00FFu};
        double best_l = 1e9, best_t = 0;
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 600000;
            double t0 = now_ns();
            __asm__ volatile(
                "ld1 {v0.4s}, [%1]\nmov v1.16b, v0.16b\n"
                "1:\n" REP16("bext z0.s, z0.s, z1.s") "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(init) : "v0","v1","cc","memory");
            double c = ((now_ns() - t0) * ghz) / (double)(600000ULL * 16ULL);
            if (c < best_l) best_l = c;
        }
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 1000000;
            double t0 = now_ns();
            __asm__ volatile(
                "ld1 {v20.4s}, [%1]\nmov v21.16b, v20.16b\n"
                "1:\n"
                M_SVE_BEXT("0","20","21") "\n" M_SVE_BEXT("1","20","21") "\n"
                M_SVE_BEXT("2","20","21") "\n" M_SVE_BEXT("3","20","21") "\n"
                M_SVE_BEXT("4","20","21") "\n" M_SVE_BEXT("5","20","21") "\n"
                M_SVE_BEXT("6","20","21") "\n" M_SVE_BEXT("7","20","21") "\n"
                M_SVE_BEXT("16","20","21") "\n" M_SVE_BEXT("17","20","21") "\n"
                M_SVE_BEXT("18","20","21") "\n" M_SVE_BEXT("19","20","21") "\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(init)
                : "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","cc","memory");
            double opc = (double)(1000000ULL * 12ULL) / ((now_ns() - t0) * ghz);
            if (opc > best_t) best_t = opc;
        }
        printf("  %-22s Lat=%5.2fc  TP=%5.2f ops/c\n", "SVE2 BEXT.S (BitPerm)", best_l, best_t);
    }

    // L1 Structure Load/Store: LDR Q, LD2, LD3, LD4, ST4
    {
        uint8_t buf[16384] __attribute__((aligned(64)));
        memset(buf, 1, sizeof(buf));
        double b_ldq = 0, b_ld2 = 0, b_ld3 = 0, b_ld4 = 0, b_st4 = 0;
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 400000;
            double t0 = now_ns();
            __asm__ volatile(
                "1:\n"
                "ldr q0,[%1,#0]\nldr q1,[%1,#16]\nldr q2,[%1,#32]\nldr q3,[%1,#48]\n"
                "ldr q4,[%1,#64]\nldr q5,[%1,#80]\nldr q6,[%1,#96]\nldr q7,[%1,#112]\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(buf) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory");
            double opc = (double)(400000ULL * 8ULL) / ((now_ns() - t0) * ghz);
            if (opc > b_ldq) b_ldq = opc;
        }
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 400000;
            double t0 = now_ns();
            __asm__ volatile(
                "1:\n"
                "ld2 {v0.16b,v1.16b},[%1]\nld2 {v2.16b,v3.16b},[%1]\n"
                "ld2 {v4.16b,v5.16b},[%1]\nld2 {v6.16b,v7.16b},[%1]\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(buf) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory");
            double opc = (double)(400000ULL * 4ULL) / ((now_ns() - t0) * ghz);
            if (opc > b_ld2) b_ld2 = opc;
        }
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 400000;
            double t0 = now_ns();
            __asm__ volatile(
                "1:\n"
                "ld3 {v0.16b,v1.16b,v2.16b},[%1]\nld3 {v4.16b,v5.16b,v6.16b},[%1]\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(buf) : "v0","v1","v2","v4","v5","v6","cc","memory");
            double opc = (double)(400000ULL * 2ULL) / ((now_ns() - t0) * ghz);
            if (opc > b_ld3) b_ld3 = opc;
        }
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 400000;
            double t0 = now_ns();
            __asm__ volatile(
                "1:\n"
                "ld4 {v0.16b,v1.16b,v2.16b,v3.16b},[%1]\nld4 {v4.16b,v5.16b,v6.16b,v7.16b},[%1]\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(buf) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory");
            double opc = (double)(400000ULL * 2ULL) / ((now_ns() - t0) * ghz);
            if (opc > b_ld4) b_ld4 = opc;
        }
        for (int rep = 0; rep < 4; rep++) {
            uint64_t n = 400000;
            double t0 = now_ns();
            __asm__ volatile(
                "1:\n"
                "st4 {v0.16b,v1.16b,v2.16b,v3.16b},[%1]\nst4 {v4.16b,v5.16b,v6.16b,v7.16b},[%1]\n"
                "subs %0,%0,#1\nb.ne 1b\n"
                : "+r"(n) : "r"(buf) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory");
            double opc = (double)(400000ULL * 2ULL) / ((now_ns() - t0) * ghz);
            if (opc > b_st4) b_st4 = opc;
        }
        printf("  %-22s TP=%5.2f ops/c  (%5.1f B/c)\n", "LDR Q (16B L1)", b_ldq, b_ldq * 16.0);
        printf("  %-22s TP=%5.2f ops/c  (%5.1f B/c)\n", "LD2.16B (32B L1)", b_ld2, b_ld2 * 32.0);
        printf("  %-22s TP=%5.2f ops/c  (%5.1f B/c)\n", "LD3.16B (48B L1)", b_ld3, b_ld3 * 48.0);
        printf("  %-22s TP=%5.2f ops/c  (%5.1f B/c)\n", "LD4.16B (64B L1)", b_ld4, b_ld4 * 64.0);
        printf("  %-22s TP=%5.2f ops/c  (%5.1f B/c)\n", "ST4.16B (64B L1)", b_st4, b_st4 * 64.0);
    }
}

// -----------------------------------------------------------------------------
// Part 4: Cache & Memory Latency Ladder (4 KiB -> 256 MiB) + TLB + ROB Window
// -----------------------------------------------------------------------------
static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

static double chase_latency_ns(void *mem, size_t bytes, size_t stride, uint64_t steps) {
    size_t count = bytes / stride;
    if (count < 4) return 0.0;
    size_t *perm = (size_t *)malloc(count * sizeof(size_t));
    for (size_t i = 0; i < count; i++) perm[i] = i;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ bytes;
    // Sattolo single-cycle random permutation!
    for (size_t i = count - 1; i > 0; i--) {
        size_t j = (size_t)(xorshift64(&rng) % i);
        size_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    uint8_t *base = (uint8_t *)mem;
    for (size_t i = 0; i < count; i++) {
        *(void **)(base + i * stride) = (void *)(base + perm[i] * stride);
    }
    free(perm);

    // Warmup
    void *p = base;
    for (size_t i = 0; i < (count < 65536 ? count * 2 : 65536); i++) p = *(void **)p;

    double best = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        uint64_t n = steps / 16;
        double t0 = now_ns();
        __asm__ volatile(
            "1:\n"
            REP16("ldr %0, [%0]")
            "subs %1, %1, #1\nb.ne 1b\n"
            : "+r"(p), "+r"(n) :: "cc", "memory"
        );
        double dt = now_ns() - t0;
        double ns = dt / (double)((steps / 16) * 16);
        if (ns < best) best = ns;
    }
    volatile void *sink = p; (void)sink;
    return best;
}

static void run_cache_and_tlb_ladder(int cpu, const char *label, double ghz, void *big_buf) {
    pin_cpu(cpu);
    printf("\n=== 4A. CACHE & MEMORY LATENCY LADDER (%s, cpu%d @ %.3f GHz, 64B Sattolo) ===\n", label, cpu, ghz);
    size_t sizes[] = {
        4*1024, 8*1024, 16*1024, 32*1024, 48*1024, 64*1024, 96*1024, 128*1024,
        256*1024, 512*1024, 768*1024, 1024*1024, 1536*1024, 2*1024*1024,
        3*1024*1024, 4*1024*1024, 6*1024*1024, 8*1024*1024, 12*1024*1024,
        16*1024*1024, 24*1024*1024, 32*1024*1024, 48*1024*1024, 64*1024*1024,
        128*1024*1024, 256*1024*1024
    };
    for (size_t i = 0; i < sizeof(sizes)/sizeof(sizes[0]); i++) {
        size_t sz = sizes[i];
        uint64_t steps = (sz <= 1024*1024) ? 2000000ULL : (sz <= 16*1024*1024 ? 800000ULL : 300000ULL);
        double ns = chase_latency_ns(big_buf, sz, 64, steps);
        if (sz < 1024*1024)
            printf("  %6zu KiB : %6.2f ns  (%6.1f cycles)\n", sz/1024, ns, ns * ghz);
        else
            printf("  %6zu MiB : %6.2f ns  (%6.1f cycles)\n", sz/(1024*1024), ns, ns * ghz);
    }

    printf("\n=== 4B. 4 KiB-STRIDE TLB REACH LADDER (%s, cpu%d) ===\n", label, cpu);
    size_t pages[] = { 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192 };
    for (size_t i = 0; i < sizeof(pages)/sizeof(pages[0]); i++) {
        size_t pg = pages[i];
        double ns = chase_latency_ns(big_buf, pg * 4096ULL, 4096, 400000ULL);
        printf("  %5zu pages (%5zu KiB span): %6.2f ns  (%6.1f cycles)\n", pg, pg * 4, ns, ns * ghz);
    }
}

// -----------------------------------------------------------------------------
// Part 4C: OoO Reorder Buffer (ROB) Capacity Probe
// Two independent DRAM pointer-chase chains separated by N independent NOPs.
// When N exceeds ROB size, the second miss can no longer overlap with the first!
// -----------------------------------------------------------------------------
static void run_rob_probe(int cpu, const char *label, double ghz, void *big_buf) {
    pin_cpu(cpu);
    printf("\n=== 4C. OoO ROB / WINDOW CAPACITY PROBE (%s, cpu%d) ===\n", label, cpu);
    // Build two disjoint 32 MiB Sattolo chains
    size_t sz = 32 * 1024 * 1024;
    uint8_t *b1 = (uint8_t *)big_buf;
    uint8_t *b2 = (uint8_t *)big_buf + sz;
    size_t cnt = sz / 64;
    size_t *perm = (size_t *)malloc(cnt * sizeof(size_t));
    for (int ch = 0; ch < 2; ch++) {
        for (size_t i = 0; i < cnt; i++) perm[i] = i;
        uint64_t rng = 0x123456789ULL + ch * 77777ULL;
        for (size_t i = cnt - 1; i > 0; i--) {
            size_t j = (size_t)(xorshift64(&rng) % i);
            size_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        uint8_t *base = ch == 0 ? b1 : b2;
        for (size_t i = 0; i < cnt; i++) *(void **)(base + i * 64) = base + perm[i] * 64;
    }
    free(perm);

    // Emit dynamic loop in RWX page with N NOPs between `ldr x0,[x0]` and `ldr x1,[x1]`
    uint32_t *code = (uint32_t *)VirtualAlloc(NULL, 65536, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    int nops_list[] = { 0, 64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536 };
    for (size_t idx = 0; idx < sizeof(nops_list)/sizeof(nops_list[0]); idx++) {
        int nops = nops_list[idx];
        int k = 0;
        // Loop start: ldr x0, [x0]; <nops x nop>; ldr x1, [x1]; <nops x nop>; subs x2, x2, #1; b.ne loop; ret
        int loop_start = k;
        code[k++] = 0xF9400000; // ldr x0, [x0]
        for (int j = 0; j < nops; j++) code[k++] = 0xD503201F; // nop
        code[k++] = 0xF9400021; // ldr x1, [x1]
        for (int j = 0; j < nops; j++) code[k++] = 0xD503201F; // nop
        code[k++] = 0xF1000442; // subs x2, x2, #1
        int delta = loop_start - k;
        code[k++] = 0x54000001 | (((uint32_t)delta & 0x7FFFF) << 5); // b.ne loop_start
        code[k++] = 0xD65F03C0; // ret
        FlushInstructionCache(GetCurrentProcess(), code, (size_t)k * 4);

        typedef void (*rob_fn)(void *, void *, uint64_t);
        double best = 1e9;
        for (int r = 0; r < 3; r++) {
            double t0 = now_ns();
            ((rob_fn)code)(b1, b2, 200000ULL);
            double ns = (now_ns() - t0) / 200000.0;
            if (ns < best) best = ns;
        }
        printf("  N=%4d NOPs : %6.2f ns/pair (%6.1f cyc/pair)\n", nops, best, best * ghz);
    }
    VirtualFree(code, 0, MEM_RELEASE);
}

// -----------------------------------------------------------------------------
// Part 5: Single-Core & Multi-Core Streaming Bandwidth
// -----------------------------------------------------------------------------
static double bw_read_gbs(void *buf, size_t bytes, int iters) {
    double best = 0;
    for (int r = 0; r < 3; r++) {
        double t0 = now_ns();
        for (int it = 0; it < iters; it++) {
            uint8_t *p = (uint8_t *)buf;
            uint8_t *end = p + (bytes & ~127ULL);
            __asm__ volatile(
                "1:\n"
                "ldp q0, q1, [%0, #0]\nldp q2, q3, [%0, #32]\n"
                "ldp q4, q5, [%0, #64]\nldp q6, q7, [%0, #96]\n"
                "add %0, %0, #128\ncmp %0, %1\nb.lo 1b\n"
                : "+r"(p) : "r"(end) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory"
            );
        }
        double gbs = ((double)bytes * (double)iters) / (now_ns() - t0);
        if (gbs > best) best = gbs;
    }
    return best;
}

static double bw_write_gbs(void *buf, size_t bytes, int iters, int nontemp) {
    double best = 0;
    for (int r = 0; r < 3; r++) {
        double t0 = now_ns();
        for (int it = 0; it < iters; it++) {
            uint8_t *p = (uint8_t *)buf;
            uint8_t *end = p + (bytes & ~127ULL);
            if (nontemp) {
                __asm__ volatile(
                    "movi v0.16b, #0\nmovi v1.16b, #0\n"
                    "1:\n"
                    "stnp q0, q1, [%0, #0]\nstnp q0, q1, [%0, #32]\n"
                    "stnp q0, q1, [%0, #64]\nstnp q0, q1, [%0, #96]\n"
                    "add %0, %0, #128\ncmp %0, %1\nb.lo 1b\n"
                    : "+r"(p) : "r"(end) : "v0","v1","cc","memory"
                );
            } else {
                __asm__ volatile(
                    "movi v0.16b, #0\nmovi v1.16b, #0\n"
                    "1:\n"
                    "stp q0, q1, [%0, #0]\nstp q0, q1, [%0, #32]\n"
                    "stp q0, q1, [%0, #64]\nstp q0, q1, [%0, #96]\n"
                    "add %0, %0, #128\ncmp %0, %1\nb.lo 1b\n"
                    : "+r"(p) : "r"(end) : "v0","v1","cc","memory"
                );
            }
        }
        double gbs = ((double)bytes * (double)iters) / (now_ns() - t0);
        if (gbs > best) best = gbs;
    }
    return best;
}

static double bw_dczva_gbs(void *buf, size_t bytes, int iters) {
    double best = 0;
    for (int r = 0; r < 3; r++) {
        double t0 = now_ns();
        for (int it = 0; it < iters; it++) {
            uint8_t *p = (uint8_t *)buf;
            uint8_t *end = p + (bytes & ~255ULL);
            __asm__ volatile(
                "1:\n"
                "dc zva, %0\nadd %0, %0, #64\n"
                "dc zva, %0\nadd %0, %0, #64\n"
                "dc zva, %0\nadd %0, %0, #64\n"
                "dc zva, %0\nadd %0, %0, #64\n"
                "cmp %0, %1\nb.lo 1b\n"
                : "+r"(p) : "r"(end) : "cc","memory"
            );
        }
        double gbs = ((double)bytes * (double)iters) / (now_ns() - t0);
        if (gbs > best) best = gbs;
    }
    return best;
}

typedef struct {
    int cpu;
    void *buf;
    size_t bytes;
    int iters;
    volatile LONG *ready;
    volatile LONG *go;
    double elapsed_ns;
} McBwArg;

static DWORD WINAPI mc_bw_worker(LPVOID p) {
    McBwArg *a = (McBwArg *)p;
    pin_cpu(a->cpu);
    InterlockedIncrement(a->ready);
    while (*a->go == 0) { __asm__ volatile("yield"); }
    double t0 = now_ns();
    for (int it = 0; it < a->iters; it++) {
        uint8_t *ptr = (uint8_t *)a->buf;
        uint8_t *end = ptr + (a->bytes & ~127ULL);
        __asm__ volatile(
            "1:\n"
            "ldp q0, q1, [%0, #0]\nldp q2, q3, [%0, #32]\n"
            "ldp q4, q5, [%0, #64]\nldp q6, q7, [%0, #96]\n"
            "add %0, %0, #128\ncmp %0, %1\nb.lo 1b\n"
            : "+r"(ptr) : "r"(end) : "v0","v1","v2","v3","v4","v5","v6","v7","cc","memory"
        );
    }
    a->elapsed_ns = now_ns() - t0;
    return 0;
}

static double measure_mc_dram_read(const int *cpus, int ncpus, void *big_buf) {
    size_t per_t = 16 * 1024 * 1024; // 16 MiB per thread (20 * 16 = 320 MiB > L3!)
    int iters = 8;
    volatile LONG ready = 0, go = 0;
    McBwArg args[20];
    HANDLE th[20];
    for (int i = 0; i < ncpus; i++) {
        args[i].cpu = cpus[i];
        args[i].buf = (uint8_t *)big_buf + (size_t)i * per_t;
        args[i].bytes = per_t;
        args[i].iters = iters;
        args[i].ready = &ready;
        args[i].go = &go;
        args[i].elapsed_ns = 0;
        th[i] = CreateThread(NULL, 0, mc_bw_worker, &args[i], 0, NULL);
    }
    while (ready < ncpus) Sleep(1);
    double t0 = now_ns();
    InterlockedExchange(&go, 1);
    WaitForMultipleObjects((DWORD)ncpus, th, TRUE, INFINITE);
    double dt = now_ns() - t0;
    for (int i = 0; i < ncpus; i++) CloseHandle(th[i]);
    return ((double)ncpus * (double)per_t * (double)iters) / dt;
}

static void run_bandwidth_suite(double ghz_x925, double ghz_a725, void *big_buf) {
    printf("\n=== 5. SINGLE-CORE & MULTI-CORE STREAMING BANDWIDTH ===\n");
    int dczva_ok = probe_raw_insn(0xD50B7420, (uint64_t)(uintptr_t)big_buf, NULL);
    struct { const char *name; size_t sz; int it; } lvls[] = {
        { "L1d (32 KiB)",   32*1024,          4000 },
        { "L2 (512 KiB)",   512*1024,         400 },
        { "L3 (8 MiB)",     8*1024*1024,      30 },
        { "DRAM (64 MiB)",  64*1024*1024,     6 },
    };
    int cpus[2] = { 5, 0 };
    const char *names[2] = { "Cortex-X925 (cpu5)", "Cortex-A725 (cpu0)" };
    double ghzs[2] = { ghz_x925, ghz_a725 };
    for (int c = 0; c < 2; c++) {
        pin_cpu(cpus[c]);
        printf("  [%s @ %.3f GHz]\n", names[c], ghzs[c]);
        for (size_t i = 0; i < 4; i++) {
            double rd = bw_read_gbs(big_buf, lvls[i].sz, lvls[i].it);
            double wr = bw_write_gbs(big_buf, lvls[i].sz, lvls[i].it, 0);
            double nt = bw_write_gbs(big_buf, lvls[i].sz, lvls[i].it, 1);
            double zv = dczva_ok ? bw_dczva_gbs(big_buf, lvls[i].sz, lvls[i].it) : 0.0;
            printf("    %-14s : LDP=%6.1f GB/s (%5.1f B/c) | STP=%6.1f | STNP=%6.1f | DCZVA=%6.1f\n",
                   lvls[i].name, rd, rd / ghzs[c], wr, nt, zv);
        }
    }

    // Aggregate multi-core DRAM read bandwidth
    int g_1x[]  = { 5 };
    int g_5x[]  = { 5,6,7,8,9 };
    int g_10x[] = { 5,6,7,8,9,15,16,17,18,19 };
    int g_10a[] = { 0,1,2,3,4,10,11,12,13,14 };
    int g_c0[]  = { 0,1,2,3,4,5,6,7,8,9 };
    int g_all[] = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 };
    printf("  [Multi-Core Aggregate DRAM Read Bandwidth (16 MiB/thread)]\n");
    printf("    1T  X925 (cpu5)         : %6.1f GB/s\n", measure_mc_dram_read(g_1x, 1, big_buf));
    printf("    5T  X925 Cluster 0      : %6.1f GB/s\n", measure_mc_dram_read(g_5x, 5, big_buf));
    printf("    10T X925 Both Clusters  : %6.1f GB/s\n", measure_mc_dram_read(g_10x, 10, big_buf));
    printf("    10T A725 Both Clusters  : %6.1f GB/s\n", measure_mc_dram_read(g_10a, 10, big_buf));
    printf("    10T Cluster 0 (5A+5X)   : %6.1f GB/s\n", measure_mc_dram_read(g_c0, 10, big_buf));
    printf("    20T All Cores (10A+10X) : %6.1f GB/s\n", measure_mc_dram_read(g_all, 20, big_buf));
}

// -----------------------------------------------------------------------------
// Part 6: Full 20 x 20 Inter-Core / Inter-Cluster / Inter-Chip Cache-Line Bounce Matrix
// -----------------------------------------------------------------------------
typedef struct {
    int cpu;
    volatile uint32_t *flag;
    int rounds;
    volatile LONG *ready;
} PingArg;

static DWORD WINAPI pong_worker(LPVOID p) {
    PingArg *a = (PingArg *)p;
    pin_cpu(a->cpu);
    InterlockedIncrement(a->ready);
    volatile uint32_t *f = a->flag;
    for (int i = 0; i < a->rounds; i++) {
        uint32_t expect = (uint32_t)(i * 2 + 1);
        while (__atomic_load_n(f, __ATOMIC_ACQUIRE) != expect) {
            __asm__ volatile("yield");
        }
        __atomic_store_n(f, expect + 1, __ATOMIC_RELEASE);
    }
    return 0;
}

static double ping_pong_ns(int cpu_a, int cpu_b) {
    volatile uint32_t flag __attribute__((aligned(64))) = 0;
    volatile LONG ready = 0;
    const int rounds = 15000;
    PingArg arg = { cpu_b, &flag, rounds, &ready };
    pin_cpu(cpu_a);
    HANDLE ht = CreateThread(NULL, 0, pong_worker, &arg, 0, NULL);
    while (ready == 0) Sleep(0);
    // Warmup 500 rounds
    int warm = 500;
    for (int i = 0; i < warm; i++) {
        uint32_t send = (uint32_t)(i * 2 + 1);
        __atomic_store_n(&flag, send, __ATOMIC_RELEASE);
        while (__atomic_load_n(&flag, __ATOMIC_ACQUIRE) != send + 1) { __asm__ volatile("yield"); }
    }
    double t0 = now_ns();
    for (int i = warm; i < rounds; i++) {
        uint32_t send = (uint32_t)(i * 2 + 1);
        __atomic_store_n(&flag, send, __ATOMIC_RELEASE);
        while (__atomic_load_n(&flag, __ATOMIC_ACQUIRE) != send + 1) { __asm__ volatile("yield"); }
    }
    double dt = now_ns() - t0;
    WaitForSingleObject(ht, INFINITE);
    CloseHandle(ht);
    // 2 cache-line hops per round -> ns per single core-to-core hop!
    return dt / (double)((rounds - warm) * 2);
}

static void run_c2c_matrix(void) {
    printf("\n=== 6. 20x20 CORE-TO-CORE CACHE-LINE BOUNCE LATENCY MATRIX (ns per hop) ===\n");
    double mat[20][20];
    memset(mat, 0, sizeof(mat));
    for (int i = 0; i < 20; i++) {
        for (int j = i + 1; j < 20; j++) {
            double v1 = ping_pong_ns(i, j);
            double v2 = ping_pong_ns(i, j);
            double v = v1 < v2 ? v1 : v2;
            mat[i][j] = v;
            mat[j][i] = v;
        }
    }
    printf("     ");
    for (int j = 0; j < 20; j++) printf(" %5d", j);
    printf("\n");
    for (int i = 0; i < 20; i++) {
        printf("C%02d :", i);
        for (int j = 0; j < 20; j++) {
            if (i == j) printf("   -- ");
            else printf(" %5.1f", mat[i][j]);
        }
        printf("\n");
    }

    // Compute cluster summary statistics
    double sum_a_intra = 0, sum_x_intra = 0, sum_ax_intra = 0, sum_inter = 0;
    int cnt_a_intra = 0, cnt_x_intra = 0, cnt_ax_intra = 0, cnt_inter = 0;
    for (int i = 0; i < 20; i++) {
        for (int j = i + 1; j < 20; j++) {
            int ci = i / 10, cj = j / 10;
            int xi = (i % 10) >= 5, xj = (j % 10) >= 5;
            if (ci != cj) { sum_inter += mat[i][j]; cnt_inter++; }
            else if (xi && xj) { sum_x_intra += mat[i][j]; cnt_x_intra++; }
            else if (!xi && !xj) { sum_a_intra += mat[i][j]; cnt_a_intra++; }
            else { sum_ax_intra += mat[i][j]; cnt_ax_intra++; }
        }
    }
    printf("  Summary Averages (ns/hop):\n");
    printf("    Intra-Cluster X925 <-> X925 : %.2f ns (%d pairs)\n", sum_x_intra / cnt_x_intra, cnt_x_intra);
    printf("    Intra-Cluster A725 <-> A725 : %.2f ns (%d pairs)\n", sum_a_intra / cnt_a_intra, cnt_a_intra);
    printf("    Intra-Cluster A725 <-> X925 : %.2f ns (%d pairs)\n", sum_ax_intra / cnt_ax_intra, cnt_ax_intra);
    printf("    Inter-Cluster C0   <-> C1   : %.2f ns (%d pairs)\n", sum_inter / cnt_inter, cnt_inter);
}

int main(void) {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    g_qpc_freq = f.QuadPart;
    AddVectoredExceptionHandler(1, probe_veh);

    dump_topology();

    run_isa_probes(5, "Cortex-X925");
    run_isa_probes(0, "Cortex-A725");

    double ghz_x925 = measure_clock_ghz(5);
    double ghz_a725 = measure_clock_ghz(0);
    printf("\nMeasured Sustained Boost Clocks: Cortex-X925 (cpu5) = %.3f GHz | Cortex-A725 (cpu0) = %.3f GHz\n",
           ghz_x925, ghz_a725);

    run_isa_matrix(5, "Cortex-X925", ghz_x925);
    run_isa_matrix(0, "Cortex-A725", ghz_a725);

    // 320 MiB buffer for cache ladder, ROB probe, and 20-core DRAM bandwidth
    void *big_buf = VirtualAlloc(NULL, 320ULL * 1024 * 1024, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (big_buf) {
        memset(big_buf, 0xA5, 320ULL * 1024 * 1024);
        run_cache_and_tlb_ladder(5, "Cortex-X925 Cluster0 (8MiB L3)", ghz_x925, big_buf);
        run_cache_and_tlb_ladder(15, "Cortex-X925 Cluster1 (16MiB L3)", ghz_x925, big_buf);
        run_cache_and_tlb_ladder(0, "Cortex-A725 Cluster0 (8MiB L3)", ghz_a725, big_buf);
        run_rob_probe(5, "Cortex-X925", ghz_x925, big_buf);
        run_rob_probe(0, "Cortex-A725", ghz_a725, big_buf);
        run_bandwidth_suite(ghz_x925, ghz_a725, big_buf);
        VirtualFree(big_buf, 0, MEM_RELEASE);
    }

    run_c2c_matrix();
    return 0;
}
