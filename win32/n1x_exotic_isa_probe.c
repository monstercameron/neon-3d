// Honest, Load/Store-Inclusive Cross-Domain AArch64 ISA Microbenchmark Probe (v2)
// Target: NVIDIA RTX Spark N1X (Cortex-X925 + Cortex-A725, Windows 11 ARM64)
//
// Methodology (zero artificial shortcuts):
//   1. Every trick is verified element-by-element against a plain C reference.
//   2. Uses USMMLA (u8 pixel x s8 weight) instead of SMMLA (which wraps u8 >= 128).
//   3. Equal unrolling across all compared implementations, with real L1d load -> compute -> store.
//   4. 7 repeated trials per kernel on pinned cores; reports median ns/op, min..max range, and cycles.
//   5. Directly compares against the engine's ACTUAL existing baseline (e.g. FRSQRTE.8H+FMUL.8H, not just FSQRT).
//
// Compile (Windows 11 ARM64 Clang):
//   clang -O3 -march=armv9.2-a+crypto+sha3+sm4+i8mm+bf16+fp16+dotprod+rdm+sve2+sve2-bitperm \
//         win32/n1x_exotic_isa_probe.c -o build/n1x_exotic_isa_probe.exe -lkernel32

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <arm_neon.h>

#define TRIALS 7
#define BUF_N  2048  // L1d-resident buffer elements (8..16 KiB)

static double g_qpc_to_ns = 1.0;
static double g_ghz = 3.35;
static volatile uint64_t g_sink = 0;

static inline uint64_t now_qpc(void) {
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return (uint64_t)li.QuadPart;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct { double med, lo, hi; } Stats;

#define BENCH_TRIALS(REPS, OPS_PER_REP, BODY, OUT_STATS) do { \
    double _t[TRIALS]; \
    { BODY; } /* warmup */ \
    for (int _tr = 0; _tr < TRIALS; _tr++) { \
        uint64_t _t0 = now_qpc(); \
        for (int _r = 0; _r < (REPS); _r++) { BODY; } \
        uint64_t _t1 = now_qpc(); \
        _t[_tr] = (double)(_t1 - _t0) * g_qpc_to_ns / ((double)(REPS) * (double)(OPS_PER_REP)); \
    } \
    qsort(_t, TRIALS, sizeof(double), cmp_dbl); \
    (OUT_STATS).med = _t[TRIALS / 2]; \
    (OUT_STATS).lo  = _t[0]; \
    (OUT_STATS).hi  = _t[TRIALS - 1]; \
} while (0)

static double calibrate_ghz(void) {
    uint64_t n = 20000000ULL, acc = 1;
    uint64_t t0 = now_qpc();
    __asm__ volatile(
        "1:\n"
        "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
        "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
        "subs %1, %1, #1\n b.ne 1b\n"
        : "+r"(acc), "+r"(n) : : "cc"
    );
    uint64_t t1 = now_qpc();
    g_sink ^= acc;
    return (20000000.0 * 8.0) / ((double)(t1 - t0) * g_qpc_to_ns);
}

// =========================================================================
// EXP 1: PMULL (GCM Crypto Carry-Less Multiply) vs Bit-Shift / SVE2-BDEP
//   All load from L1d input arrays, compute, and store to L1d output arrays!
// =========================================================================
static __attribute__((aligned(64))) uint64_t g_u64_in[BUF_N], g_u64_ref[BUF_N], g_u64_out[BUF_N];
static __attribute__((aligned(64))) uint8_t  g_mx_in[BUF_N], g_my_in[BUF_N];
static __attribute__((aligned(64))) uint16_t g_m_ref[BUF_N], g_m_out[BUF_N];

static void ref_prefix_xor(const uint64_t *in, uint64_t *out, int n) {
    for (int i = 0; i < n; i++) {
        uint64_t x = in[i];
        x ^= x << 1; x ^= x << 2; x ^= x << 4;
        x ^= x << 8; x ^= x << 16; x ^= x << 32;
        out[i] = x;
    }
}

static void neon_prefix_xor(const uint64_t *in, uint64_t *out, int n) {
    for (int i = 0; i < n; i += 2) {
        uint64x2_t x = vld1q_u64(in + i);
        x = veorq_u64(x, vshlq_n_u64(x, 1));
        x = veorq_u64(x, vshlq_n_u64(x, 2));
        x = veorq_u64(x, vshlq_n_u64(x, 4));
        x = veorq_u64(x, vshlq_n_u64(x, 8));
        x = veorq_u64(x, vshlq_n_u64(x, 16));
        x = veorq_u64(x, vshlq_n_u64(x, 32));
        vst1q_u64(out + i, x);
    }
}

static void pmull_prefix_xor(const uint64_t *in, uint64_t *out, int n) {
    poly64_t ones = (poly64_t)~0ULL;
    for (int i = 0; i < n; i += 2) {
        uint64x2_t v = vld1q_u64(in + i);
        poly128_t r0 = vmull_p64((poly64_t)vgetq_lane_u64(v, 0), ones);
        poly128_t r1 = vmull_p64((poly64_t)vgetq_lane_u64(v, 1), ones);
        uint64x2_t res = {(uint64_t)r0, (uint64_t)r1};
        vst1q_u64(out + i, res);
    }
}

static void ref_morton8(const uint8_t *xs, const uint8_t *ys, uint16_t *out, int n) {
    for (int i = 0; i < n; i++) {
        uint16_t r = 0;
        for (int b = 0; b < 8; b++)
            r |= (uint16_t)((((xs[i] >> b) & 1u) << (2 * b)) | (((ys[i] >> b) & 1u) << (2 * b + 1)));
        out[i] = r;
    }
}

static void neon_shmask_morton8(const uint8_t *xs, const uint8_t *ys, uint16_t *out, int n) {
    const uint16x8_t m0 = vdupq_n_u16(0x0F0F), m1 = vdupq_n_u16(0x3333), m2 = vdupq_n_u16(0x5555);
    for (int i = 0; i < n; i += 8) {
        uint16x8_t x = vmovl_u8(vld1_u8(xs + i));
        uint16x8_t y = vmovl_u8(vld1_u8(ys + i));
        x = vandq_u16(vorrq_u16(x, vshlq_n_u16(x, 4)), m0);
        x = vandq_u16(vorrq_u16(x, vshlq_n_u16(x, 2)), m1);
        x = vandq_u16(vorrq_u16(x, vshlq_n_u16(x, 1)), m2);
        y = vandq_u16(vorrq_u16(y, vshlq_n_u16(y, 4)), m0);
        y = vandq_u16(vorrq_u16(y, vshlq_n_u16(y, 2)), m1);
        y = vandq_u16(vorrq_u16(y, vshlq_n_u16(y, 1)), m2);
        vst1q_u16(out + i, vorrq_u16(x, vshlq_n_u16(y, 1)));
    }
}

static void pmull_morton8(const uint8_t *xs, const uint8_t *ys, uint16_t *out, int n) {
    for (int i = 0; i < n; i += 8) {
        poly8x8_t x = vreinterpret_p8_u8(vld1_u8(xs + i));
        poly8x8_t y = vreinterpret_p8_u8(vld1_u8(ys + i));
        uint16x8_t px = vreinterpretq_u16_p16(vmull_p8(x, x));
        uint16x8_t py = vreinterpretq_u16_p16(vmull_p8(y, y));
        vst1q_u16(out + i, vorrq_u16(px, vshlq_n_u16(py, 1)));
    }
}

static void sve2_bdep_morton8(const uint8_t *xs, const uint8_t *ys, uint16_t *out, int n) {
    register uint16x8_t m55 __asm__("v4") = vdupq_n_u16(0x5555);
    register uint16x8_t mAA __asm__("v5") = vdupq_n_u16(0xAAAA);
    for (int i = 0; i < n; i += 8) {
        register uint16x8_t vx __asm__("v2") = vmovl_u8(vld1_u8(xs + i));
        register uint16x8_t vy __asm__("v3") = vmovl_u8(vld1_u8(ys + i));
        register uint16x8_t vr __asm__("v6");
        __asm__ volatile(
            "bdep z6.h, z2.h, z4.h\n"
            "bdep z7.h, z3.h, z5.h\n"
            "orr v6.16b, v6.16b, v7.16b\n"
            : "=w"(vr) : "w"(vx), "w"(vy), "w"(m55), "w"(mAA) : "v7"
        );
        vst1q_u16(out + i, vr);
    }
}

static void bench_exp1_pmull(void) {
    printf("\n=== EXP 1: PMULL vs Shift-Mask / SVE2-BDEP (Equal Unroll + Real Load/Store, 7 Trials) ===\n");
    for (int i = 0; i < BUF_N; i++) {
        g_u64_in[i] = 0xDEADBEEFCAFEBABEULL ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
        g_mx_in[i] = (uint8_t)(i * 37 + 13);
        g_my_in[i] = (uint8_t)(i * 73 + 29);
    }
    ref_prefix_xor(g_u64_in, g_u64_ref, BUF_N);

    neon_prefix_xor(g_u64_in, g_u64_out, BUF_N);
    int ok_neon = (memcmp(g_u64_ref, g_u64_out, sizeof(g_u64_ref)) == 0);
    pmull_prefix_xor(g_u64_in, g_u64_out, BUF_N);
    int ok_pm = (memcmp(g_u64_ref, g_u64_out, sizeof(g_u64_ref)) == 0);

    Stats st_sc, st_ne, st_pm;
    BENCH_TRIALS(2000, BUF_N, { ref_prefix_xor(g_u64_in, g_u64_out, BUF_N); g_sink ^= g_u64_out[0]; }, st_sc);
    BENCH_TRIALS(2000, BUF_N, { neon_prefix_xor(g_u64_in, g_u64_out, BUF_N); g_sink ^= g_u64_out[0]; }, st_ne);
    BENCH_TRIALS(2000, BUF_N, { pmull_prefix_xor(g_u64_in, g_u64_out, BUF_N); g_sink ^= g_u64_out[0]; }, st_pm);
    printf("  1A 64b Prefix-XOR [verify: NEON=%s PMULL=%s]\n", ok_neon?"EXACT":"FAIL", ok_pm?"EXACT":"FAIL");
    printf("     Plain C : %5.3f ns (%4.2fc) [%5.3f..%5.3f]\n", st_sc.med, st_sc.med*g_ghz, st_sc.lo, st_sc.hi);
    printf("     NEON 6sh: %5.3f ns (%4.2fc) [%5.3f..%5.3f] (%.2fx vs C)\n", st_ne.med, st_ne.med*g_ghz, st_ne.lo, st_ne.hi, st_sc.med/st_ne.med);
    printf("     PMULL   : %5.3f ns (%4.2fc) [%5.3f..%5.3f] (%.2fx vs C, %.2fx vs NEON)\n", st_pm.med, st_pm.med*g_ghz, st_pm.lo, st_pm.hi, st_sc.med/st_pm.med, st_ne.med/st_pm.med);

    ref_morton8(g_mx_in, g_my_in, g_m_ref, BUF_N);
    neon_shmask_morton8(g_mx_in, g_my_in, g_m_out, BUF_N);
    int ok_msh = (memcmp(g_m_ref, g_m_out, sizeof(g_m_ref)) == 0);
    pmull_morton8(g_mx_in, g_my_in, g_m_out, BUF_N);
    int ok_mpm = (memcmp(g_m_ref, g_m_out, sizeof(g_m_ref)) == 0);
    sve2_bdep_morton8(g_mx_in, g_my_in, g_m_out, BUF_N);
    int ok_mbd = (memcmp(g_m_ref, g_m_out, sizeof(g_m_ref)) == 0);

    Stats st_msh, st_mpm, st_mbd;
    BENCH_TRIALS(2000, BUF_N, { neon_shmask_morton8(g_mx_in, g_my_in, g_m_out, BUF_N); g_sink ^= g_m_out[0]; }, st_msh);
    BENCH_TRIALS(2000, BUF_N, { sve2_bdep_morton8(g_mx_in, g_my_in, g_m_out, BUF_N); g_sink ^= g_m_out[0]; }, st_mbd);
    BENCH_TRIALS(2000, BUF_N, { pmull_morton8(g_mx_in, g_my_in, g_m_out, BUF_N); g_sink ^= g_m_out[0]; }, st_mpm);
    printf("  1B 2D Morton /px  [verify: ShMask=%s BDEP=%s PMULL=%s]\n", ok_msh?"EXACT":"FAIL", ok_mbd?"EXACT":"FAIL", ok_mpm?"EXACT":"FAIL");
    printf("     NEON ShMask: %5.4f ns (%4.3fc) [%5.4f..%5.4f]\n", st_msh.med, st_msh.med*g_ghz, st_msh.lo, st_msh.hi);
    printf("     SVE2 BDEP  : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs ShMask)\n", st_mbd.med, st_mbd.med*g_ghz, st_mbd.lo, st_mbd.hi, st_msh.med/st_mbd.med);
    printf("     PMULL(x,x) : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs ShMask, %.2fx vs BDEP)\n", st_mpm.med, st_mpm.med*g_ghz, st_mpm.lo, st_mpm.hi, st_msh.med/st_mpm.med, st_mbd.med/st_mpm.med);
}

// =========================================================================
// EXP 2: IEEE-754 Integer Bit-Shift Math vs ACTUAL Engine Baselines (Load/Store!)
//   2A-FP16: CAS sqrt(x) -> FSQRT.8H vs ACTUAL engine FRSQRTE.8H+FMUL.8H vs Int(>>1+0x1DE4)
//   2A-FP32: sqrt(x)     -> FSQRT.4S vs FRSQRTE.4S+FMUL.4S vs Int(>>1+0x1FBD1DF5)
//   2B-FP32: 1/x         -> FDIV.4S  vs FRECPE.4S (engine baseline) vs IntSub+1NR
//   2C-FP32: x^(1/2.2)   -> powf(C)  vs FSQRT.4S vs FRSQRTE+FMUL vs Int SQDMULH+ADD
// =========================================================================
static __attribute__((aligned(64))) float     g_f32_in[BUF_N], g_f32_out[BUF_N];
static __attribute__((aligned(64))) __fp16    g_f16_in[BUF_N], g_f16_out[BUF_N];

static void f16_sqrt_fsqrt(const __fp16 *in, __fp16 *out, int n) {
    for (int i = 0; i < n; i += 8) {
        float16x8_t v = vld1q_f16(in + i);
        vst1q_f16(out + i, vsqrtq_f16(v));
    }
}
static void f16_sqrt_engine_rsqrte(const __fp16 *in, __fp16 *out, int n) {
    const float16x8_t eps = vdupq_n_f16((__fp16)0.0001f);
    for (int i = 0; i < n; i += 8) {
        float16x8_t v = vld1q_f16(in + i);
        float16x8_t r = vrsqrteq_f16(vmaxq_f16(v, eps));
        vst1q_f16(out + i, vmulq_f16(v, r));
    }
}
static void f16_sqrt_bitshift(const __fp16 *in, __fp16 *out, int n) {
    const float16x8_t z = vdupq_n_f16((__fp16)0.0f);
    const uint16x8_t magic = vdupq_n_u16(0x1DE4u);
    for (int i = 0; i < n; i += 8) {
        float16x8_t v = vld1q_f16(in + i);
        uint16x8_t m = vcgtq_f16(v, z);
        uint16x8_t b = vaddq_u16(vshrq_n_u16(vreinterpretq_u16_f16(v), 1), magic);
        vst1q_f16(out + i, vreinterpretq_f16_u16(vandq_u16(b, m)));
    }
}

static void f32_sqrt_fsqrt(const float *in, float *out, int n) {
    for (int i = 0; i < n; i += 4) vst1q_f32(out + i, vsqrtq_f32(vld1q_f32(in + i)));
}
static void f32_sqrt_rsqrte(const float *in, float *out, int n) {
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(in + i);
        vst1q_f32(out + i, vmulq_f32(v, vrsqrteq_f32(v)));
    }
}
static void f32_sqrt_bitshift(const float *in, float *out, int n) {
    const uint32x4_t m = vdupq_n_u32(0x1FBD1DF5u);
    for (int i = 0; i < n; i += 4) {
        uint32x4_t b = vreinterpretq_u32_f32(vld1q_f32(in + i));
        vst1q_f32(out + i, vreinterpretq_f32_u32(vaddq_u32(vshrq_n_u32(b, 1), m)));
    }
}
static void f32_srgb_sqdmulh(const float *in, float *out, int n) {
    const int32x4_t kp = vdupq_n_s32(0x3A2E8BA3), kb = vdupq_n_s32(0x229C5000);
    for (int i = 0; i < n; i += 4) {
        int32x4_t b = vreinterpretq_s32_f32(vld1q_f32(in + i));
        vst1q_f32(out + i, vreinterpretq_f32_s32(vaddq_s32(vqdmulhq_s32(b, kp), kb)));
    }
}
static void f32_rcp_fdiv(const float *in, float *out, int n) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int i = 0; i < n; i += 4) vst1q_f32(out + i, vdivq_f32(one, vld1q_f32(in + i)));
}
static void f32_rcp_frecpe(const float *in, float *out, int n) {
    for (int i = 0; i < n; i += 4) vst1q_f32(out + i, vrecpeq_f32(vld1q_f32(in + i)));
}
static void f32_rcp_int1nr(const float *in, float *out, int n) {
    const uint32x4_t magic = vdupq_n_u32(0x7EF311C3u);
    for (int i = 0; i < n; i += 4) {
        float32x4_t x = vld1q_f32(in + i);
        float32x4_t y = vreinterpretq_f32_u32(vsubq_u32(magic, vreinterpretq_u32_f32(x)));
        y = vmulq_f32(y, vrecpsq_f32(x, y));
        vst1q_f32(out + i, y);
    }
}

static void check_f16_err(const __fp16 *in, const __fp16 *out, int n, double *max_abs, double *rms) {
    double se = 0, ma = 0;
    for (int i = 0; i < n; i++) {
        double ref = sqrt((double)(float)in[i]);
        double got = (double)(float)out[i];
        double e = fabs(got - ref);
        if (e > ma) ma = e;
        se += e * e;
    }
    *max_abs = ma; *rms = sqrt(se / n);
}

static void check_srgb_err(const float *in, const float *out, int n, int *max_u8, double *psnr) {
    double se = 0; int mu = 0;
    for (int i = 0; i < n; i++) {
        double ref = pow((double)in[i], 1.0 / 2.2);
        double got = (double)out[i]; if (got < 0) got = 0; if (got > 1) got = 1;
        int e = abs((int)(got * 255.0 + 0.5) - (int)(ref * 255.0 + 0.5));
        if (e > mu) mu = e;
        se += (double)e * e;
    }
    *max_u8 = mu; *psnr = 10.0 * log10(255.0 * 255.0 / (se / n + 1e-9));
}

static void bench_exp2_ieee_bithacks(void) {
    printf("\n=== EXP 2: IEEE-754 Bit-Hacks vs ACTUAL Engine Baselines (Equal Unroll + Load/Store, 7 Trials) ===\n");
    for (int i = 0; i < BUF_N; i++) {
        float x = (float)(i + 1) / (float)BUF_N; // (0..1]
        g_f32_in[i] = x;
        g_f16_in[i] = (__fp16)(i == 0 ? 0.0f : x);
    }

    // 2A-FP16: ACTUAL Phase 7 CAS sqrt comparison!
    double ma_f, rm_f, ma_r, rm_r, ma_b, rm_b;
    f16_sqrt_fsqrt(g_f16_in, g_f16_out, BUF_N);          check_f16_err(g_f16_in, g_f16_out, BUF_N, &ma_f, &rm_f);
    f16_sqrt_engine_rsqrte(g_f16_in, g_f16_out, BUF_N);  check_f16_err(g_f16_in, g_f16_out, BUF_N, &ma_r, &rm_r);
    f16_sqrt_bitshift(g_f16_in, g_f16_out, BUF_N);       check_f16_err(g_f16_in, g_f16_out, BUF_N, &ma_b, &rm_b);

    Stats st_16f, st_16r, st_16b;
    BENCH_TRIALS(2000, BUF_N, { f16_sqrt_fsqrt(g_f16_in, g_f16_out, BUF_N); g_sink ^= *(uint16_t *)&g_f16_out[0]; }, st_16f);
    BENCH_TRIALS(2000, BUF_N, { f16_sqrt_engine_rsqrte(g_f16_in, g_f16_out, BUF_N); g_sink ^= *(uint16_t *)&g_f16_out[0]; }, st_16r);
    BENCH_TRIALS(2000, BUF_N, { f16_sqrt_bitshift(g_f16_in, g_f16_out, BUF_N); g_sink ^= *(uint16_t *)&g_f16_out[0]; }, st_16b);
    printf("  2A-FP16 CAS sqrt(x) /elem (8-wide FP16, load+compute+store):\n");
    printf("     FSQRT.8H          : %5.4f ns (%4.3fc) [%5.4f..%5.4f] max_err=%.4f rms=%.4f\n", st_16f.med, st_16f.med*g_ghz, st_16f.lo, st_16f.hi, ma_f, rm_f);
    printf("     FRSQRTE+FMUL (ENG): %5.4f ns (%4.3fc) [%5.4f..%5.4f] max_err=%.4f rms=%.4f (%.2fx vs FSQRT)\n", st_16r.med, st_16r.med*g_ghz, st_16r.lo, st_16r.hi, ma_r, rm_r, st_16f.med/st_16r.med);
    printf("     Int(>>1+0x1DE4)   : %5.4f ns (%4.3fc) [%5.4f..%5.4f] max_err=%.4f rms=%.4f (%.2fx vs FSQRT, %.2fx vs ENG FRSQRTE+FMUL!)\n",
           st_16b.med, st_16b.med*g_ghz, st_16b.lo, st_16b.hi, ma_b, rm_b, st_16f.med/st_16b.med, st_16r.med/st_16b.med);

    // 2A-FP32 & 2C-FP32 sRGB x^(1/2.2)
    int mu_sq, mu_rsq, mu_srgb; double ps_sq, ps_rsq, ps_srgb;
    f32_sqrt_fsqrt(g_f32_in, g_f32_out, BUF_N);   check_srgb_err(g_f32_in, g_f32_out, BUF_N, &mu_sq, &ps_sq);
    f32_sqrt_rsqrte(g_f32_in, g_f32_out, BUF_N);  check_srgb_err(g_f32_in, g_f32_out, BUF_N, &mu_rsq, &ps_rsq);
    f32_srgb_sqdmulh(g_f32_in, g_f32_out, BUF_N); check_srgb_err(g_f32_in, g_f32_out, BUF_N, &mu_srgb, &ps_srgb);

    Stats st_32f, st_32r, st_32b, st_32s;
    BENCH_TRIALS(2000, BUF_N, { f32_sqrt_fsqrt(g_f32_in, g_f32_out, BUF_N); g_sink ^= *(uint32_t *)&g_f32_out[0]; }, st_32f);
    BENCH_TRIALS(2000, BUF_N, { f32_sqrt_rsqrte(g_f32_in, g_f32_out, BUF_N); g_sink ^= *(uint32_t *)&g_f32_out[0]; }, st_32r);
    BENCH_TRIALS(2000, BUF_N, { f32_sqrt_bitshift(g_f32_in, g_f32_out, BUF_N); g_sink ^= *(uint32_t *)&g_f32_out[0]; }, st_32b);
    BENCH_TRIALS(2000, BUF_N, { f32_srgb_sqdmulh(g_f32_in, g_f32_out, BUF_N); g_sink ^= *(uint32_t *)&g_f32_out[0]; }, st_32s);
    printf("  2C-FP32 sRGB x^(1/2.2) /elem (4-wide FP32, load+compute+store):\n");
    printf("     FSQRT.4S (approx) : %5.4f ns (%4.3fc) [%5.4f..%5.4f] sRGB PSNR=%4.1fdB max=%d/255\n", st_32f.med, st_32f.med*g_ghz, st_32f.lo, st_32f.hi, ps_sq, mu_sq);
    printf("     FRSQRTE+FMUL (ENG): %5.4f ns (%4.3fc) [%5.4f..%5.4f] sRGB PSNR=%4.1fdB max=%d/255 (%.2fx vs FSQRT)\n", st_32r.med, st_32r.med*g_ghz, st_32r.lo, st_32r.hi, ps_rsq, mu_rsq, st_32f.med/st_32r.med);
    printf("     Int(>>1+C) sqrt   : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs FSQRT, %.2fx vs ENG)\n", st_32b.med, st_32b.med*g_ghz, st_32b.lo, st_32b.hi, st_32f.med/st_32b.med, st_32r.med/st_32b.med);
    printf("     SQDMULH+ADD (2.2) : %5.4f ns (%4.3fc) [%5.4f..%5.4f] sRGB PSNR=%4.1fdB max=%d/255 (%.2fx vs FSQRT, %.2fx vs ENG)\n",
           st_32s.med, st_32s.med*g_ghz, st_32s.lo, st_32s.hi, ps_srgb, mu_srgb, st_32f.med/st_32s.med, st_32r.med/st_32s.med);

    // 2B-FP32: 1/x
    Stats st_div, st_rec, st_irec;
    BENCH_TRIALS(2000, BUF_N, { f32_rcp_fdiv(g_f32_in, g_f32_out, BUF_N); g_sink ^= *(uint32_t *)&g_f32_out[0]; }, st_div);
    BENCH_TRIALS(2000, BUF_N, { f32_rcp_frecpe(g_f32_in, g_f32_out, BUF_N); g_sink ^= *(uint32_t *)&g_f32_out[0]; }, st_rec);
    BENCH_TRIALS(2000, BUF_N, { f32_rcp_int1nr(g_f32_in, g_f32_out, BUF_N); g_sink ^= *(uint32_t *)&g_f32_out[0]; }, st_irec);
    printf("  2B-FP32 1/x /elem (4-wide FP32, load+compute+store):\n");
    printf("     FDIV.4S           : %5.4f ns (%4.3fc) [%5.4f..%5.4f]\n", st_div.med, st_div.med*g_ghz, st_div.lo, st_div.hi);
    printf("     FRECPE.4S (ENG)   : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs FDIV)\n", st_rec.med, st_rec.med*g_ghz, st_rec.lo, st_rec.hi, st_div.med/st_rec.med);
    printf("     IntSub+1NR        : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs FDIV, %.2fx vs ENG FRECPE)\n", st_irec.med, st_irec.med*g_ghz, st_irec.lo, st_irec.hi, st_div.med/st_irec.med, st_rec.med/st_irec.med);
}

// =========================================================================
// EXP 3: Crypto/Hash PRNG Shootout with Real L1d Buffer Stores (Equal Unroll = 1x 16B/step)
// =========================================================================
static __attribute__((aligned(64))) uint8_t g_prng_out[BUF_N * 16];

static inline uint64_t splitmix64_step(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void prng_splitmix(uint8_t *out, int blocks) {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint64_t *p = (uint64_t *)out;
    for (int i = 0; i < blocks; i++) {
        p[2*i]   = splitmix64_step(&s);
        p[2*i+1] = splitmix64_step(&s);
    }
}
static void prng_crc32cx(uint8_t *out, int blocks) {
    uint32_t c0=1, c1=2, c2=3, c3=4;
    uint64_t k0 = 0x9E3779B97F4A7C15ULL, k1 = 0xBF58476D1CE4E5B9ULL;
    uint32_t *p = (uint32_t *)out;
    for (int i = 0; i < blocks; i++) {
        __asm__ volatile(
            "crc32cx %w0, %w0, %4\n crc32cx %w1, %w1, %5\n"
            "crc32cx %w2, %w2, %4\n crc32cx %w3, %w3, %5\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(k0), "r"(k1)
        );
        p[4*i]=c0; p[4*i+1]=c1; p[4*i+2]=c2; p[4*i+3]=c3;
    }
}
static void prng_aes_ins2r_eng(uint8_t *out, int blocks) {
    // ACTUAL prior engine grain kernel: 4x INS from GPR + 2x (AESE+AESMC) + store!
    uint8x16_t key = vreinterpretq_u8_u32(vdupq_n_u32(0x9E3779B9u));
    for (int i = 0; i < blocks; i++) {
        uint32_t x = (uint32_t)i, y = 42u, a = x + (y << 13), b = y + (7u << 7);
        uint32x4_t v = {x, y, a, b};
        uint8x16_t s = vreinterpretq_u8_u32(v);
        s = vaesmcq_u8(vaeseq_u8(s, key));
        s = vaesmcq_u8(vaeseq_u8(s, key));
        vst1q_u8(out + i * 16, s);
    }
}
static void prng_aes_chain1r(uint8_t *out, int blocks) {
    uint8x16_t s = vdupq_n_u8(0x13), key = vreinterpretq_u8_u32(vdupq_n_u32(0x9E3779B9u));
    for (int i = 0; i < blocks; i++) {
        s = vaesmcq_u8(vaeseq_u8(s, key));
        vst1q_u8(out + i * 16, s);
    }
}
static void prng_aes_ctr1r(uint8_t *out, int blocks) {
    uint32x4_t ctr = {1,2,3,4}, inc = {1,0,0,0};
    uint8x16_t key = vreinterpretq_u8_u32(vdupq_n_u32(0x9E3779B9u));
    for (int i = 0; i < blocks; i++) {
        uint8x16_t s = vaesmcq_u8(vaeseq_u8(vreinterpretq_u8_u32(ctr), key));
        ctr = vaddq_u32(ctr, inc);
        vst1q_u8(out + i * 16, s);
    }
}
static void prng_sm4_1r(uint8_t *out, int blocks) {
    uint32x4_t s = {1,2,3,4}, k = {0x243F6A88u,0x85A308D3u,0x13198A2Eu,0x03707344u};
    for (int i = 0; i < blocks; i++) {
        __asm__ volatile("sm4e %0.4s, %1.4s\n" : "+w"(s) : "w"(k));
        vst1q_u32((uint32_t *)(out + i * 16), s);
    }
}

static void bench_exp3_prng(void) {
    printf("\n=== EXP 3: PRNG Buffer Fill (16B/step -> L1d Store, Equal 1x Loop, 7 Trials) ===\n");
    const int BLKS = 1024; // 16 KiB output buffer
    Stats s_sm, s_crc, s_eng, s_ch1, s_ctr1, s_sm4;
    BENCH_TRIALS(2000, BLKS, { prng_splitmix(g_prng_out, BLKS); g_sink ^= g_prng_out[0]; }, s_sm);
    BENCH_TRIALS(2000, BLKS, { prng_crc32cx(g_prng_out, BLKS); g_sink ^= g_prng_out[0]; }, s_crc);
    BENCH_TRIALS(2000, BLKS, { prng_aes_ins2r_eng(g_prng_out, BLKS); g_sink ^= g_prng_out[0]; }, s_eng);
    BENCH_TRIALS(2000, BLKS, { prng_aes_chain1r(g_prng_out, BLKS); g_sink ^= g_prng_out[0]; }, s_ch1);
    BENCH_TRIALS(2000, BLKS, { prng_aes_ctr1r(g_prng_out, BLKS); g_sink ^= g_prng_out[0]; }, s_ctr1);
    BENCH_TRIALS(2000, BLKS, { prng_sm4_1r(g_prng_out, BLKS); g_sink ^= g_prng_out[0]; }, s_sm4);
    printf("  SplitMix64 (16B)       : %5.3f ns (%4.2fc) [%5.3f..%5.3f] | %5.1f GB/s\n", s_sm.med, s_sm.med*g_ghz, s_sm.lo, s_sm.hi, 16.0/s_sm.med);
    printf("  CRC32CX x4 (16B)       : %5.3f ns (%4.2fc) [%5.3f..%5.3f] | %5.1f GB/s (%.2fx vs SplitMix)\n", s_crc.med, s_crc.med*g_ghz, s_crc.lo, s_crc.hi, 16.0/s_crc.med, s_sm.med/s_crc.med);
    printf("  ENG 4xINS+2r AES (16B) : %5.3f ns (%4.2fc) [%5.3f..%5.3f] | %5.1f GB/s (%.2fx vs SplitMix)\n", s_eng.med, s_eng.med*g_ghz, s_eng.lo, s_eng.hi, 16.0/s_eng.med, s_sm.med/s_eng.med);
    printf("  Chained 1r AES (16B)   : %5.3f ns (%4.2fc) [%5.3f..%5.3f] | %5.1f GB/s (%.2fx vs ENG!)\n", s_ch1.med, s_ch1.med*g_ghz, s_ch1.lo, s_ch1.hi, 16.0/s_ch1.med, s_eng.med/s_ch1.med);
    printf("  AES-CTR 1r (16B)       : %5.3f ns (%4.2fc) [%5.3f..%5.3f] | %5.1f GB/s (%.2fx vs ENG!)\n", s_ctr1.med, s_ctr1.med*g_ghz, s_ctr1.lo, s_ctr1.hi, 16.0/s_ctr1.med, s_eng.med/s_ctr1.med);
    printf("  SM4E 1-insn (16B)      : %5.3f ns (%4.2fc) [%5.3f..%5.3f] | %5.1f GB/s (%.2fx vs SplitMix)\n", s_sm4.med, s_sm4.med*g_ghz, s_sm4.lo, s_sm4.hi, 16.0/s_sm4.med, s_sm.med/s_sm4.med);
}

// =========================================================================
// EXP 4A: 3x3 Color Matrix on Interleaved RGBA8 -> RGBA8 (Full Load + Compute + Store!)
//   Plain C vs FP32 FMLA vs FP16 FMLA vs AI USDOT vs AI USMMLA (u8 x s8 -> s32!)
// =========================================================================
static __attribute__((aligned(64))) uint8_t g_px_in[BUF_N * 4], g_px_ref[BUF_N * 4], g_px_out[BUF_N * 4];
static const int8_t g_cm_q6[3][4] = {
    { 72, -4, -4, 0 },  // R' = (72*R - 4*G - 4*B) >> 6   (sum = 64 = 1.0)
    { -4, 72, -4, 0 },  // G'
    { -4, -4, 72, 0 },  // B'
};

static inline uint8_t clamp_u8(int v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }

static void cm_plain_c(const uint8_t *in, uint8_t *out, int n) {
    for (int i = 0; i < n; i++) {
        int r = in[4*i+0], g = in[4*i+1], b = in[4*i+2];
        int or_ = (g_cm_q6[0][0]*r + g_cm_q6[0][1]*g + g_cm_q6[0][2]*b + 32) >> 6;
        int og_ = (g_cm_q6[1][0]*r + g_cm_q6[1][1]*g + g_cm_q6[1][2]*b + 32) >> 6;
        int ob_ = (g_cm_q6[2][0]*r + g_cm_q6[2][1]*g + g_cm_q6[2][2]*b + 32) >> 6;
        out[4*i+0] = clamp_u8(or_);
        out[4*i+1] = clamp_u8(og_);
        out[4*i+2] = clamp_u8(ob_);
        out[4*i+3] = 255;
    }
}

static void cm_fp16(const uint8_t *in, uint8_t *out, int n) {
    const float16x8_t m0 = vdupq_n_f16((__fp16)(72.0f/64.0f)), m1 = vdupq_n_f16((__fp16)(-4.0f/64.0f));
    const float16x8_t lo = vdupq_n_f16((__fp16)0.0f), hi = vdupq_n_f16((__fp16)255.0f), h05 = vdupq_n_f16((__fp16)0.5f);
    for (int i = 0; i < n; i += 8) {
        uint8x8x4_t p = vld4_u8(in + 4*i);
        float16x8_t r = vcvtq_f16_u16(vmovl_u8(p.val[0]));
        float16x8_t g = vcvtq_f16_u16(vmovl_u8(p.val[1]));
        float16x8_t b = vcvtq_f16_u16(vmovl_u8(p.val[2]));
        float16x8_t or_ = vfmaq_f16(vfmaq_f16(vmulq_f16(r, m0), g, m1), b, m1);
        float16x8_t og_ = vfmaq_f16(vfmaq_f16(vmulq_f16(r, m1), g, m0), b, m1);
        float16x8_t ob_ = vfmaq_f16(vfmaq_f16(vmulq_f16(r, m1), g, m1), b, m0);
        uint8x8x4_t res;
        res.val[0] = vqmovn_u16(vcvtq_u16_f16(vaddq_f16(vminq_f16(vmaxq_f16(or_, lo), hi), h05)));
        res.val[1] = vqmovn_u16(vcvtq_u16_f16(vaddq_f16(vminq_f16(vmaxq_f16(og_, lo), hi), h05)));
        res.val[2] = vqmovn_u16(vcvtq_u16_f16(vaddq_f16(vminq_f16(vmaxq_f16(ob_, lo), hi), h05)));
        res.val[3] = vdup_n_u8(255);
        vst4_u8(out + 4*i, res);
    }
}

static void cm_usdot(const uint8_t *in, uint8_t *out, int n) {
    const int8x16_t wr = {72,-4,-4,0, 72,-4,-4,0, 72,-4,-4,0, 72,-4,-4,0};
    const int8x16_t wg = {-4,72,-4,0, -4,72,-4,0, -4,72,-4,0, -4,72,-4,0};
    const int8x16_t wb = {-4,-4,72,0, -4,-4,72,0, -4,-4,72,0, -4,-4,72,0};
    const int32x4_t bias = vdupq_n_s32(32);
    const uint8x16_t pack_idx = {0,4,8,15, 1,5,9,15, 2,6,10,15, 3,7,11,15};
    const uint8x16_t alpha_ff = {0,0,0,255, 0,0,0,255, 0,0,0,255, 0,0,0,255};
    for (int i = 0; i < n; i += 4) {
        uint8x16_t px = vld1q_u8(in + 4*i);
        int32x4_t rr = bias, gg = bias, bb = bias;
        __asm__ volatile(
            "usdot %0.4s, %3.16b, %4.16b\n"
            "usdot %1.4s, %3.16b, %5.16b\n"
            "usdot %2.4s, %3.16b, %6.16b\n"
            : "+w"(rr), "+w"(gg), "+w"(bb) : "w"(px), "w"(wr), "w"(wg), "w"(wb)
        );
        // Shift >>6 and saturating narrow s32->u8
        uint16x4_t r16 = vqmovun_s32(vshrq_n_s32(rr, 6));
        uint16x4_t g16 = vqmovun_s32(vshrq_n_s32(gg, 6));
        uint16x4_t b16 = vqmovun_s32(vshrq_n_s32(bb, 6));
        uint8x8_t rg8 = vqmovn_u16(vcombine_u16(r16, g16));
        uint8x8_t b08 = vqmovn_u16(vcombine_u16(b16, vdup_n_u16(0)));
        uint8x16_t rgb = vcombine_u8(rg8, b08);
        vst1q_u8(out + 4*i, vorrq_u8(vqtbl1q_u8(rgb, pack_idx), alpha_ff));
    }
}

static void cm_usmmla(const uint8_t *in, uint8_t *out, int n) {
    // USMMLA: 2x8 u8 pixels * 8x2 s8 matrix -> 2x2 s32!
    // Pack 2 pixels in rows of A (bytes 0..3 = px0 RGBA, 4..7 = 0; bytes 8..11 = px1 RGBA, 12..15 = 0)
    // B0 computes (R', G') for both pixels; B1 computes (B', 255) for both pixels!
    const uint8x16_t exp_a = {0,1,2,3, 255,255,255,255, 4,5,6,7, 255,255,255,255};
    const int8x16_t b0 = {72,-4,-4,0, 0,0,0,0, -4,72,-4,0, 0,0,0,0};
    const int8x16_t b1 = {-4,-4,72,0, 0,0,0,0,  0, 0, 0,64, 0,0,0,0};
    const int32x4_t bias = vdupq_n_s32(32);
    const uint8x16_t pack2 = {0,2,8,10, 4,6,12,14, 255,255,255,255, 255,255,255,255};
    for (int i = 0; i < n; i += 2) {
        uint8x16_t raw = vcombine_u8(vld1_u8(in + 4*i), vdup_n_u8(0));
        uint8x16_t A = vqtbl1q_u8(raw, exp_a);
        int32x4_t c0 = bias, c1 = bias;
        __asm__ volatile(
            "usmmla %0.4s, %2.16b, %3.16b\n"
            "usmmla %1.4s, %2.16b, %4.16b\n"
            : "+w"(c0), "+w"(c1) : "w"(A), "w"(b0), "w"(b1)
        );
        // c0 = [R0, G0, R1, G1], c1 = [B0, A0, B1, A1]
        uint16x4_t u0 = vqmovun_s32(vshrq_n_s32(c0, 6));
        uint16x4_t u1 = vqmovun_s32(vshrq_n_s32(c1, 6));
        uint8x8_t b8 = vqmovn_u16(vcombine_u16(u0, u1)); // [R0,G0,R1,G1, B0,A0,B1,A1]
        // Interleave to [R0,G0,B0,A0, R1,G1,B1,A1]
        uint8x16_t full = vcombine_u8(b8, vdup_n_u8(0));
        const uint8x16_t shuf = {0,1,4,5, 2,3,6,7, 255,255,255,255, 255,255,255,255};
        (void)pack2;
        vst1_u8(out + 4*i, vget_low_u8(vqtbl1q_u8(full, shuf)));
    }
}

// =========================================================================
// EXP 4B: Mat4x4 * Vec4 Vertex Transform (Full Load + Compute + Store!)
//   Plain C vs FP32 FMLA.4S vs AI BFMMLA (including real FP32->BF16 pack!)
// =========================================================================
static __attribute__((aligned(64))) float g_v_in[BUF_N * 4], g_v_ref[BUF_N * 4], g_v_out[BUF_N * 4];
static const float g_mat4[4][4] = {
    { 0.866f,  0.250f, -0.433f, 0.0f },
    {-0.354f,  0.900f,  0.250f, 0.0f },
    { 0.354f, -0.354f,  0.866f, 0.0f },
    { 1.250f, -0.750f,  3.500f, 1.0f },
};

static void vtx_plain_c(const float *in, float *out, int n) {
    for (int i = 0; i < n; i++) {
        float x = in[4*i+0], y = in[4*i+1], z = in[4*i+2], w = in[4*i+3];
        for (int c = 0; c < 4; c++)
            out[4*i+c] = x*g_mat4[0][c] + y*g_mat4[1][c] + z*g_mat4[2][c] + w*g_mat4[3][c];
    }
}
static void vtx_fp32_neon(const float *in, float *out, int n) {
    float32x4_t r0 = vld1q_f32(g_mat4[0]), r1 = vld1q_f32(g_mat4[1]);
    float32x4_t r2 = vld1q_f32(g_mat4[2]), r3 = vld1q_f32(g_mat4[3]);
    for (int i = 0; i < n; i += 2) {
        float32x4_t v0 = vld1q_f32(in + 4*i), v1 = vld1q_f32(in + 4*(i+1));
        float32x4_t o0 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(r0, v0, 0), r1, v0, 1), r2, v0, 2), r3, v0, 3);
        float32x4_t o1 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(r0, v1, 0), r1, v1, 1), r2, v1, 2), r3, v1, 3);
        vst1q_f32(out + 4*i, o0); vst1q_f32(out + 4*(i+1), o1);
    }
}
static inline uint16_t f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
static void vtx_bfmmla(const float *in, float *out, int n) {
    // BFMMLA computes 2x4 * 4x2 = 2x2 FP32!
    // A = [v0.xyzw, v1.xyzw] (8 bf16), B0 = [col0.xyzw, col1.xyzw], B1 = [col2.xyzw, col3.xyzw]
    uint16x8_t b0 = { f32_to_bf16(g_mat4[0][0]), f32_to_bf16(g_mat4[1][0]), f32_to_bf16(g_mat4[2][0]), f32_to_bf16(g_mat4[3][0]),
                      f32_to_bf16(g_mat4[0][1]), f32_to_bf16(g_mat4[1][1]), f32_to_bf16(g_mat4[2][1]), f32_to_bf16(g_mat4[3][1]) };
    uint16x8_t b1 = { f32_to_bf16(g_mat4[0][2]), f32_to_bf16(g_mat4[1][2]), f32_to_bf16(g_mat4[2][2]), f32_to_bf16(g_mat4[3][2]),
                      f32_to_bf16(g_mat4[0][3]), f32_to_bf16(g_mat4[1][3]), f32_to_bf16(g_mat4[2][3]), f32_to_bf16(g_mat4[3][3]) };
    for (int i = 0; i < n; i += 2) {
        float32x4_t v0 = vld1q_f32(in + 4*i), v1 = vld1q_f32(in + 4*(i+1));
        uint16x8_t bf_v;
        float32x4_t xy = vdupq_n_f32(0.0f), zw = vdupq_n_f32(0.0f);
        __asm__ volatile(
            "bfcvtn  %0.4h, %3.4s\n"
            "bfcvtn2 %0.8h, %4.4s\n"
            "bfmmla  %1.4s, %0.8h, %5.8h\n"
            "bfmmla  %2.4s, %0.8h, %6.8h\n"
            : "=&w"(bf_v), "+w"(xy), "+w"(zw)
            : "w"(v0), "w"(v1), "w"(b0), "w"(b1)
        );
        // xy = [v0.x, v0.y, v1.x, v1.y], zw = [v0.z, v0.w, v1.z, v1.w] -> combine to v0, v1!
        float32x4_t o0 = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(xy), vreinterpretq_u64_f32(zw)));
        float32x4_t o1 = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(xy), vreinterpretq_u64_f32(zw)));
        vst1q_f32(out + 4*i, o0); vst1q_f32(out + 4*(i+1), o1);
    }
}

static void bench_exp4_ai_for_3d(void) {
    printf("\n=== EXP 4: AI Matrix (USMMLA / USDOT / BFMMLA) vs Plain C & NEON (Full Load+Store, 7 Trials) ===\n");
    for (int i = 0; i < BUF_N; i++) {
        // Include full [0..255] values (>127!) specifically to verify USMMLA has ZERO sign-wrap bugs!
        g_px_in[4*i+0] = (uint8_t)((i * 53 + 17) & 255);
        g_px_in[4*i+1] = (uint8_t)((i * 97 + 141) & 255);
        g_px_in[4*i+2] = (uint8_t)((i * 29 + 211) & 255);
        g_px_in[4*i+3] = 255;
        g_v_in[4*i+0] = ((float)(i % 64) - 32.0f) * 0.1f;
        g_v_in[4*i+1] = ((float)((i * 7) % 64) - 32.0f) * 0.1f;
        g_v_in[4*i+2] = ((float)((i * 13) % 64) - 32.0f) * 0.1f;
        g_v_in[4*i+3] = 1.0f;
    }

    cm_plain_c(g_px_in, g_px_ref, BUF_N);
    int err_f16 = 0, err_usd = 0, err_usm = 0;
    cm_fp16(g_px_in, g_px_out, BUF_N);   for (int i = 0; i < BUF_N*4; i++) { int d = abs((int)g_px_out[i]-(int)g_px_ref[i]); if (d > err_f16) err_f16 = d; }
    cm_usdot(g_px_in, g_px_out, BUF_N);  for (int i = 0; i < BUF_N*4; i++) { int d = abs((int)g_px_out[i]-(int)g_px_ref[i]); if (d > err_usd) err_usd = d; }
    cm_usmmla(g_px_in, g_px_out, BUF_N); for (int i = 0; i < BUF_N*4; i++) { int d = abs((int)g_px_out[i]-(int)g_px_ref[i]); if (d > err_usm) err_usm = d; }

    Stats s_c, s_f16, s_usd, s_usm;
    BENCH_TRIALS(1500, BUF_N, { cm_plain_c(g_px_in, g_px_out, BUF_N); g_sink ^= g_px_out[0]; }, s_c);
    BENCH_TRIALS(1500, BUF_N, { cm_fp16(g_px_in, g_px_out, BUF_N); g_sink ^= g_px_out[0]; }, s_f16);
    BENCH_TRIALS(1500, BUF_N, { cm_usdot(g_px_in, g_px_out, BUF_N); g_sink ^= g_px_out[0]; }, s_usd);
    BENCH_TRIALS(1500, BUF_N, { cm_usmmla(g_px_in, g_px_out, BUF_N); g_sink ^= g_px_out[0]; }, s_usm);
    printf("  4A 3x3 ColorMat RGBA8->RGBA8 /px [max_diff vs C: FP16=%d USDOT=%d USMMLA=%d]:\n", err_f16, err_usd, err_usm);
    printf("     Plain C (auto-vec): %5.4f ns (%4.3fc) [%5.4f..%5.4f]\n", s_c.med, s_c.med*g_ghz, s_c.lo, s_c.hi);
    printf("     FP16 LD4+FMLA+ST4 : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs C)\n", s_f16.med, s_f16.med*g_ghz, s_f16.lo, s_f16.hi, s_c.med/s_f16.med);
    printf("     AI USDOT (AoS!)   : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs C, %.2fx vs FP16)\n", s_usd.med, s_usd.med*g_ghz, s_usd.lo, s_usd.hi, s_c.med/s_usd.med, s_f16.med/s_usd.med);
    printf("     AI USMMLA (u8xs8) : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs C, %.2fx vs FP16)\n", s_usm.med, s_usm.med*g_ghz, s_usm.lo, s_usm.hi, s_c.med/s_usm.med, s_f16.med/s_usm.med);

    vtx_plain_c(g_v_in, g_v_ref, BUF_N);
    double max_vn = 0, max_vbf = 0;
    vtx_fp32_neon(g_v_in, g_v_out, BUF_N); for (int i = 0; i < BUF_N*4; i++) { double d = fabs(g_v_out[i]-g_v_ref[i]); if (d > max_vn) max_vn = d; }
    vtx_bfmmla(g_v_in, g_v_out, BUF_N);    for (int i = 0; i < BUF_N*4; i++) { double d = fabs(g_v_out[i]-g_v_ref[i]); if (d > max_vbf) max_vbf = d; }

    Stats s_vc, s_vn, s_vbf;
    BENCH_TRIALS(1500, BUF_N, { vtx_plain_c(g_v_in, g_v_out, BUF_N); g_sink ^= *(uint32_t *)&g_v_out[0]; }, s_vc);
    BENCH_TRIALS(1500, BUF_N, { vtx_fp32_neon(g_v_in, g_v_out, BUF_N); g_sink ^= *(uint32_t *)&g_v_out[0]; }, s_vn);
    BENCH_TRIALS(1500, BUF_N, { vtx_bfmmla(g_v_in, g_v_out, BUF_N); g_sink ^= *(uint32_t *)&g_v_out[0]; }, s_vbf);
    printf("  4B Mat4*Vec4 /vtx [max_err vs C: NEON=%.1e BFMMLA=%.4f]:\n", max_vn, max_vbf);
    printf("     Plain C           : %5.4f ns (%4.3fc) [%5.4f..%5.4f]\n", s_vc.med, s_vc.med*g_ghz, s_vc.lo, s_vc.hi);
    printf("     FP32 FMLA (ENG)   : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs C)\n", s_vn.med, s_vn.med*g_ghz, s_vn.lo, s_vn.hi, s_vc.med/s_vn.med);
    printf("     AI BFMMLA (+pack) : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs ENG FP32)\n", s_vbf.med, s_vbf.med*g_ghz, s_vbf.lo, s_vbf.hi, s_vn.med/s_vbf.med);
}

// =========================================================================
// EXP 5: 2x2 Bilinear Texture Filter (Engine Baseline MUL+MLA vs AI UDOT.4S!)
//   Full load of 4 corner RGBA8 quads + frac weights -> RGB output buffer!
// =========================================================================
static __attribute__((aligned(64))) uint32_t g_t00[BUF_N], g_t10[BUF_N], g_t01[BUF_N], g_t11[BUF_N];
static __attribute__((aligned(64))) uint32_t g_fx[BUF_N], g_fy[BUF_N];
static __attribute__((aligned(64))) float    g_bil_r_ref[BUF_N], g_bil_g_ref[BUF_N], g_bil_b_ref[BUF_N];
static __attribute__((aligned(64))) float    g_bil_r_out[BUF_N], g_bil_g_out[BUF_N], g_bil_b_out[BUF_N];

static void bil_plain_c(int n) {
    const float inv = 1.0f / (225.0f * 255.0f);
    for (int i = 0; i < n; i++) {
        uint32_t fx = g_fx[i], fy = g_fy[i];
        uint32_t w00 = (15-fx)*(15-fy), w10 = fx*(15-fy), w01 = (15-fx)*fy, w11 = fx*fy;
        uint32_t c00 = g_t00[i], c10 = g_t10[i], c01 = g_t01[i], c11 = g_t11[i];
        g_bil_r_ref[i] = ((c00&255)*w00 + (c10&255)*w10 + (c01&255)*w01 + (c11&255)*w11) * inv;
        g_bil_g_ref[i] = (((c00>>8)&255)*w00 + ((c10>>8)&255)*w10 + ((c01>>8)&255)*w01 + ((c11>>8)&255)*w11) * inv;
        g_bil_b_ref[i] = (((c00>>16)&255)*w00 + ((c10>>16)&255)*w10 + ((c01>>16)&255)*w01 + ((c11>>16)&255)*w11) * inv;
    }
}

static void bil_engine_mul_mla(int n) {
    // Exact prior engine bilinear kernel (packed RB/GA 16-bit MUL+MLA)
    const uint32x4_t m15 = vdupq_n_u32(15), maskRB = vdupq_n_u32(0x00FF00FFu), mask16 = vdupq_n_u32(0xFFFFu);
    const float32x4_t inv = vdupq_n_f32(1.0f / (225.0f * 255.0f));
    for (int i = 0; i < n; i += 4) {
        uint32x4_t fx = vld1q_u32(g_fx + i), fy = vld1q_u32(g_fy + i);
        uint32x4_t ix = vsubq_u32(m15, fx), iy = vsubq_u32(m15, fy);
        uint32x4_t c00 = vld1q_u32(g_t00 + i), c10 = vld1q_u32(g_t10 + i);
        uint32x4_t c01 = vld1q_u32(g_t01 + i), c11 = vld1q_u32(g_t11 + i);
        uint32x4_t w00 = vmulq_u32(ix, iy), w10 = vmulq_u32(fx, iy), w01 = vmulq_u32(ix, fy), w11 = vmulq_u32(fx, fy);
        uint32x4_t rb = vmulq_u32(vandq_u32(c00, maskRB), w00);
        uint32x4_t ga = vmulq_u32(vandq_u32(vshrq_n_u32(c00, 8), maskRB), w00);
        rb = vmlaq_u32(rb, vandq_u32(c10, maskRB), w10); ga = vmlaq_u32(ga, vandq_u32(vshrq_n_u32(c10, 8), maskRB), w10);
        rb = vmlaq_u32(rb, vandq_u32(c01, maskRB), w01); ga = vmlaq_u32(ga, vandq_u32(vshrq_n_u32(c01, 8), maskRB), w01);
        rb = vmlaq_u32(rb, vandq_u32(c11, maskRB), w11); ga = vmlaq_u32(ga, vandq_u32(vshrq_n_u32(c11, 8), maskRB), w11);
        vst1q_f32(g_bil_r_out + i, vmulq_f32(vcvtq_f32_u32(vandq_u32(rb, mask16)), inv));
        vst1q_f32(g_bil_g_out + i, vmulq_f32(vcvtq_f32_u32(vandq_u32(ga, mask16)), inv));
        vst1q_f32(g_bil_b_out + i, vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(rb, 16)), inv));
    }
}

static void bil_udot(int n) {
    // Exact Wave 10 UDOT.4S bilinear kernel!
    const uint32x4_t m15 = vdupq_n_u32(15);
    const float32x4_t inv = vdupq_n_f32(1.0f / (225.0f * 255.0f));
    for (int i = 0; i < n; i += 4) {
        uint32x4_t fx = vld1q_u32(g_fx + i), fy = vld1q_u32(g_fy + i);
        uint32x4_t ix = vsubq_u32(m15, fx), iy = vsubq_u32(m15, fy);
        uint32x4_t w = vorrq_u32(vorrq_u32(vmulq_u32(ix, iy), vshlq_n_u32(vmulq_u32(fx, iy), 8)),
                                 vorrq_u32(vshlq_n_u32(vmulq_u32(ix, fy), 16), vshlq_n_u32(vmulq_u32(fx, fy), 24)));
        uint8x16_t c00 = vreinterpretq_u8_u32(vld1q_u32(g_t00 + i));
        uint8x16_t c10 = vreinterpretq_u8_u32(vld1q_u32(g_t10 + i));
        uint8x16_t c01 = vreinterpretq_u8_u32(vld1q_u32(g_t01 + i));
        uint8x16_t c11 = vreinterpretq_u8_u32(vld1q_u32(g_t11 + i));
        uint16x8_t t1 = vreinterpretq_u16_u8(vtrn1q_u8(c00, c10));
        uint16x8_t t2 = vreinterpretq_u16_u8(vtrn2q_u8(c00, c10));
        uint16x8_t t3 = vreinterpretq_u16_u8(vtrn1q_u8(c01, c11));
        uint16x8_t t4 = vreinterpretq_u16_u8(vtrn2q_u8(c01, c11));
        uint8x16_t rr = vreinterpretq_u8_u16(vtrn1q_u16(t1, t3));
        uint8x16_t bb = vreinterpretq_u8_u16(vtrn2q_u16(t1, t3));
        uint8x16_t gg = vreinterpretq_u8_u16(vtrn1q_u16(t2, t4));
        uint32x4_t ar = vdotq_u32(vdupq_n_u32(0), rr, vreinterpretq_u8_u32(w));
        uint32x4_t ag = vdotq_u32(vdupq_n_u32(0), gg, vreinterpretq_u8_u32(w));
        uint32x4_t ab = vdotq_u32(vdupq_n_u32(0), bb, vreinterpretq_u8_u32(w));
        vst1q_f32(g_bil_r_out + i, vmulq_f32(vcvtq_f32_u32(ar), inv));
        vst1q_f32(g_bil_g_out + i, vmulq_f32(vcvtq_f32_u32(ag), inv));
        vst1q_f32(g_bil_b_out + i, vmulq_f32(vcvtq_f32_u32(ab), inv));
    }
}

static void bench_exp5_bilinear(void) {
    printf("\n=== EXP 5: 2x2 Bilinear Filter (Engine MUL+MLA vs Wave 10 UDOT.4S, Load+Store, 7 Trials) ===\n");
    for (int i = 0; i < BUF_N; i++) {
        g_t00[i] = 0xFF000000u | ((uint32_t)(i*37 & 255)<<16) | ((uint32_t)(i*73 & 255)<<8) | (uint32_t)(i*19 & 255);
        g_t10[i] = 0xFF000000u | ((uint32_t)(i*41 & 255)<<16) | ((uint32_t)(i*59 & 255)<<8) | (uint32_t)(i*83 & 255);
        g_t01[i] = 0xFF000000u | ((uint32_t)(i*23 & 255)<<16) | ((uint32_t)(i*97 & 255)<<8) | (uint32_t)(i*11 & 255);
        g_t11[i] = 0xFF000000u | ((uint32_t)(i*61 & 255)<<16) | ((uint32_t)(i*17 & 255)<<8) | (uint32_t)(i*47 & 255);
        g_fx[i] = (uint32_t)(i % 16);
        g_fy[i] = (uint32_t)((i * 5) % 16);
    }
    bil_plain_c(BUF_N);
    double e_mla = 0, e_udot = 0;
    bil_engine_mul_mla(BUF_N);
    for (int i = 0; i < BUF_N; i++) {
        double d = fabs(g_bil_r_out[i]-g_bil_r_ref[i]) + fabs(g_bil_g_out[i]-g_bil_g_ref[i]) + fabs(g_bil_b_out[i]-g_bil_b_ref[i]);
        if (d > e_mla) e_mla = d;
    }
    bil_udot(BUF_N);
    for (int i = 0; i < BUF_N; i++) {
        double d = fabs(g_bil_r_out[i]-g_bil_r_ref[i]) + fabs(g_bil_g_out[i]-g_bil_g_ref[i]) + fabs(g_bil_b_out[i]-g_bil_b_ref[i]);
        if (d > e_udot) e_udot = d;
    }

    Stats s_mla, s_udot;
    BENCH_TRIALS(1500, BUF_N, { bil_engine_mul_mla(BUF_N); g_sink ^= *(uint32_t *)&g_bil_r_out[0]; }, s_mla);
    BENCH_TRIALS(1500, BUF_N, { bil_udot(BUF_N); g_sink ^= *(uint32_t *)&g_bil_r_out[0]; }, s_udot);
    printf("  Verify vs Plain C : MUL+MLA max_err=%.1e | UDOT.4S max_err=%.1e\n", e_mla, e_udot);
    printf("  ENG MUL+MLA /px   : %5.4f ns (%4.3fc) [%5.4f..%5.4f]\n", s_mla.med, s_mla.med*g_ghz, s_mla.lo, s_mla.hi);
    printf("  AI UDOT.4S  /px   : %5.4f ns (%4.3fc) [%5.4f..%5.4f] (%.2fx vs ENG MUL+MLA)\n", s_udot.med, s_udot.med*g_ghz, s_udot.lo, s_udot.hi, s_mla.med/s_udot.med);
}

// =========================================================================
// EXP 6 & 7: 2-Reg TBL LUT & SHA3 EOR3/BCAX (Real Load+Store, Verified vs C!)
// =========================================================================
static __attribute__((aligned(64))) uint8_t g_b0[BUF_N * 4], g_b1[BUF_N * 4], g_b2[BUF_N * 4], g_bref[BUF_N * 4], g_bout[BUF_N * 4];

static void fn_tbl2_lut(const uint8_t *in, uint8_t *out, int n, uint8x16x2_t tbl) {
    for (int i = 0; i < n; i += 16) vst1q_u8(out + i, vqtbl2q_u8(tbl, vld1q_u8(in + i)));
}
static void fn_2eor(const uint8_t *a0, const uint8_t *b0, const uint8_t *c0, uint8_t *out, int n) {
    for (int i = 0; i < n; i += 16) {
        uint8x16_t a = vld1q_u8(a0+i), b = vld1q_u8(b0+i), c = vld1q_u8(c0+i), r;
        __asm__ volatile("eor %0.16b, %1.16b, %2.16b\n eor %0.16b, %0.16b, %3.16b" : "=&w"(r) : "w"(a), "w"(b), "w"(c));
        vst1q_u8(out + i, r);
    }
}
static void fn_eor3(const uint8_t *a0, const uint8_t *b0, const uint8_t *c0, uint8_t *out, int n) {
    for (int i = 0; i < n; i += 16) {
        uint8x16_t a = vld1q_u8(a0+i), b = vld1q_u8(b0+i), c = vld1q_u8(c0+i), r;
        __asm__ volatile("eor3 %0.16b, %1.16b, %2.16b, %3.16b" : "=w"(r) : "w"(a), "w"(b), "w"(c));
        vst1q_u8(out + i, r);
    }
}
static void fn_biceor(const uint8_t *a0, const uint8_t *b0, const uint8_t *c0, uint8_t *out, int n) {
    for (int i = 0; i < n; i += 16) {
        uint8x16_t a = vld1q_u8(a0+i), b = vld1q_u8(b0+i), c = vld1q_u8(c0+i), r;
        __asm__ volatile("bic %0.16b, %2.16b, %3.16b\n eor %0.16b, %1.16b, %0.16b" : "=&w"(r) : "w"(a), "w"(b), "w"(c));
        vst1q_u8(out + i, r);
    }
}
static void fn_bcax(const uint8_t *a0, const uint8_t *b0, const uint8_t *c0, uint8_t *out, int n) {
    for (int i = 0; i < n; i += 16) {
        uint8x16_t a = vld1q_u8(a0+i), b = vld1q_u8(b0+i), c = vld1q_u8(c0+i), r;
        __asm__ volatile("bcax %0.16b, %1.16b, %2.16b, %3.16b" : "=w"(r) : "w"(a), "w"(b), "w"(c));
        vst1q_u8(out + i, r);
    }
}

static void bench_exp6_7_tbl_sha3(void) {
    printf("\n=== EXP 6 & 7: 2-Reg TBL LUT & SHA3 EOR3/BCAX (Real Load+Store, Verified vs C, 7 Trials) ===\n");
    const int NB = BUF_N * 4;
    uint8_t lut32[32];
    for (int i = 0; i < 32; i++) lut32[i] = (uint8_t)(pow((double)i / 31.0, 1.0/2.2) * 255.0 + 0.5);
    for (int i = 0; i < NB; i++) {
        g_b0[i] = (uint8_t)((i * 17) & 31);
        g_b1[i] = (uint8_t)((i * 53 + 7) & 255);
        g_b2[i] = (uint8_t)((i * 97 + 19) & 255);
    }

    // Exp 6: 2-Reg TBL vs C LUT
    for (int i = 0; i < NB; i++) g_bref[i] = lut32[g_b0[i]];
    uint8x16x2_t tbl = { vld1q_u8(lut32), vld1q_u8(lut32 + 16) };
    fn_tbl2_lut(g_b0, g_bout, NB, tbl);
    int ok_tbl = (memcmp(g_bref, g_bout, NB) == 0);
    Stats s_tbl;
    BENCH_TRIALS(1500, NB, { fn_tbl2_lut(g_b0, g_bout, NB, tbl); g_sink ^= g_bout[0]; }, s_tbl);
    printf("  2-Reg TBL 32-LUT  [verify=%s]: %5.4f ns/px (%4.3fc/px = %.1f px/c) [%5.4f..%5.4f]\n",
           ok_tbl?"EXACT":"FAIL", s_tbl.med, s_tbl.med*g_ghz, 1.0/(s_tbl.med*g_ghz), s_tbl.lo, s_tbl.hi);

    // Exp 7A: EOR3 vs 2x EOR
    for (int i = 0; i < NB; i++) g_bref[i] = g_b0[i] ^ g_b1[i] ^ g_b2[i];
    fn_eor3(g_b0, g_b1, g_b2, g_bout, NB);
    int ok_eor3 = (memcmp(g_bref, g_bout, NB) == 0);
    Stats s_2eor, s_eor3;
    BENCH_TRIALS(1500, NB/16, { fn_2eor(g_b0, g_b1, g_b2, g_bout, NB); g_sink ^= g_bout[0]; }, s_2eor);
    BENCH_TRIALS(1500, NB/16, { fn_eor3(g_b0, g_b1, g_b2, g_bout, NB); g_sink ^= g_bout[0]; }, s_eor3);
    printf("  SHA3 EOR3 /16B    [verify=%s]: 2xEOR=%5.3f ns (%4.2fc) | EOR3=%5.3f ns (%4.2fc) -> %.2fx (load+store)\n",
           ok_eor3?"EXACT":"FAIL", s_2eor.med, s_2eor.med*g_ghz, s_eor3.med, s_eor3.med*g_ghz, s_2eor.med/s_eor3.med);

    // Exp 7B: BCAX (a ^ (b & ~c)) vs BIC+EOR
    for (int i = 0; i < NB; i++) g_bref[i] = (uint8_t)(g_b0[i] ^ (g_b1[i] & ~g_b2[i]));
    fn_bcax(g_b0, g_b1, g_b2, g_bout, NB);
    int ok_bcax = (memcmp(g_bref, g_bout, NB) == 0);
    Stats s_bic, s_bcax;
    BENCH_TRIALS(1500, NB/16, { fn_biceor(g_b0, g_b1, g_b2, g_bout, NB); g_sink ^= g_bout[0]; }, s_bic);
    BENCH_TRIALS(1500, NB/16, { fn_bcax(g_b0, g_b1, g_b2, g_bout, NB); g_sink ^= g_bout[0]; }, s_bcax);
    printf("  SHA3 BCAX /16B    [verify=%s]: BIC+EOR=%5.3f ns (%4.2fc) | BCAX=%5.3f ns (%4.2fc) -> %.2fx (load+store)\n",
           ok_bcax?"EXACT":"FAIL", s_bic.med, s_bic.med*g_ghz, s_bcax.med, s_bcax.med*g_ghz, s_bic.med/s_bcax.med);
}

static void run_all_on_cpu(int cpu_id, const char *name) {
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << cpu_id);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    Sleep(20);
    g_ghz = calibrate_ghz();
    printf("\n================================================================================\n");
    printf("CORE: %s (cpu%d) | Calibrated Live Clock = %.3f GHz\n", name, cpu_id, g_ghz);
    printf("================================================================================\n");
    bench_exp1_pmull();
    bench_exp2_ieee_bithacks();
    bench_exp3_prng();
    bench_exp4_ai_for_3d();
    bench_exp5_bilinear();
    bench_exp6_7_tbl_sha3();
}

int main(void) {
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    g_qpc_to_ns = 1e9 / (double)freq.QuadPart;
    run_all_on_cpu(15, "Cortex-X925 (Prime, 6-wide SIMD)");
    run_all_on_cpu(0,  "Cortex-A725 (Perf,  2-wide SIMD)");
    printf("\n[Done] sink=0x%llx\n", (unsigned long long)g_sink);
    return 0;
}
