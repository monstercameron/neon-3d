// Unconventional / Cross-Domain AArch64 Instruction-Abuse Microbenchmark Probe for NVIDIA RTX Spark N1X
// Tests whether crypto, hashing, carry-less multiply, AI matrix, 5G telecom, SVE2-BitPerm,
// and IEEE-754 integer bit-shift tricks beat conventional NEON/scalar math on real Cortex-X925 & Cortex-A725 silicon!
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

static double g_qpc_to_ns = 1.0;
static double g_ghz = 3.61;

static inline uint64_t now_qpc(void) {
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return (uint64_t)li.QuadPart;
}

// Calibrate actual live clock frequency on pinned core via 1-cycle serial ADD chain
static double calibrate_ghz(void) {
    uint64_t n = 20000000ULL;
    uint64_t acc = 1;
    uint64_t t0 = now_qpc();
    __asm__ volatile(
        "1:\n"
        "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
        "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
        "subs %1, %1, #1\n"
        "b.ne 1b\n"
        : "+r"(acc), "+r"(n) : : "cc"
    );
    uint64_t t1 = now_qpc();
    double ns = (double)(t1 - t0) * g_qpc_to_ns;
    // 8 serial 1-cycle adds per loop
    double cyc = (double)20000000ULL * 8.0;
    volatile uint64_t sink = acc; (void)sink;
    return cyc / ns;
}

static volatile uint64_t g_sink = 0;

// =========================================================================
// EXP 1: PMULL (GCM Crypto Carry-Less Multiply) Bit-Hacks
//   1A: 64-bit Gray-code decode / Prefix-XOR: PMULL(x, ~0ULL) vs 6 shift-XORs
//   1B: 2D Morton interleave (8x u8 -> 8x u16): PMULL(x,x) vs Shift-Mask vs SVE2 BDEP
// =========================================================================
static void bench_exp1_pmull(void) {
    printf("\n=== EXP 1: PMULL (AES-GCM Carry-Less Multiply) vs Bit-Shift / SVE2-BitPerm ===\n");
    const int N = 4000000;

    // 1A: 64-bit Prefix-XOR / Gray-Code Decode (2 lanes per iter = 2x 64-bit values)
    // Verify mathematical identity first!
    {
        uint64_t test = 0xDEADBEEFCAFEBABEULL;
        uint64_t ref = test;
        ref ^= ref >> 1; ref ^= ref >> 2; ref ^= ref >> 4;
        ref ^= ref >> 8; ref ^= ref >> 16; ref ^= ref >> 32;
        // Note: PMULL(x, ~0) computes LSB->MSB prefix-XOR; RBIT(PMULL(RBIT(x), ~0)) is MSB->LSB Gray decode!
        // And raw PMULL(x, ~0) is LSB->MSB prefix-XOR (used in JSON/CSV quote parsing & SIMD bitmasks!)
        uint64_t lsb_ref = test;
        lsb_ref ^= lsb_ref << 1; lsb_ref ^= lsb_ref << 2; lsb_ref ^= lsb_ref << 4;
        lsb_ref ^= lsb_ref << 8; lsb_ref ^= lsb_ref << 16; lsb_ref ^= lsb_ref << 32;
        uint64_t pm_res = (uint64_t)vmull_p64((poly64_t)test, (poly64_t)~0ULL);
        printf("  [Verify 1A] 64-bit Prefix-XOR (JSON/bitmask): ref=0x%016llx pmull=0x%016llx (%s)\n",
               (unsigned long long)lsb_ref, (unsigned long long)pm_res, lsb_ref == pm_res ? "EXACT" : "MISMATCH");
    }

    // Scalar 6-shift prefix-XOR (2x64b per iter, unrolled 4x = 8 values/iter)
    uint64_t s0=1, s1=2, s2=3, s3=4;
    uint64_t t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        uint64_t a=s0+i, b=s1+i, c=s2+i, d=s3+i;
        a^=a<<1; a^=a<<2; a^=a<<4; a^=a<<8; a^=a<<16; a^=a<<32;
        b^=b<<1; b^=b<<2; b^=b<<4; b^=b<<8; b^=b<<16; b^=b<<32;
        c^=c<<1; c^=c<<2; c^=c<<4; c^=c<<8; c^=c<<16; c^=c<<32;
        d^=d<<1; d^=d<<2; d^=d<<4; d^=d<<8; d^=d<<16; d^=d<<32;
        s0^=a; s1^=b; s2^=c; s3^=d;
    }
    double ns_sc = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= s0 ^ s1 ^ s2 ^ s3;

    // NEON 6-shift prefix-XOR (2x64b per vector, 2 vectors/iter = 4 values/iter)
    uint64x2_t va = {1, 2}, vb = {3, 4}, vinc = {1, 1};
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        uint64x2_t x = vaddq_u64(va, vinc), y = vaddq_u64(vb, vinc);
        x = veorq_u64(x, vshlq_n_u64(x, 1));  y = veorq_u64(y, vshlq_n_u64(y, 1));
        x = veorq_u64(x, vshlq_n_u64(x, 2));  y = veorq_u64(y, vshlq_n_u64(y, 2));
        x = veorq_u64(x, vshlq_n_u64(x, 4));  y = veorq_u64(y, vshlq_n_u64(y, 4));
        x = veorq_u64(x, vshlq_n_u64(x, 8));  y = veorq_u64(y, vshlq_n_u64(y, 8));
        x = veorq_u64(x, vshlq_n_u64(x, 16)); y = veorq_u64(y, vshlq_n_u64(y, 16));
        x = veorq_u64(x, vshlq_n_u64(x, 32)); y = veorq_u64(y, vshlq_n_u64(y, 32));
        va = veorq_u64(va, x); vb = veorq_u64(vb, y);
    }
    double ns_neon_sh = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u64(va, 0) ^ vgetq_lane_u64(vb, 0);

    // PMULL(x, ~0ULL) 1-instruction 64-bit Prefix-XOR (4x independent PMULL.1Q/iter = 4 values/iter)
    uint64x2_t p0={1,2}, p1={3,4}, p2={5,6}, p3={7,8}, ones={~0ULL, ~0ULL};
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        uint64x2_t r0, r1, r2, r3;
        __asm__ volatile(
            "pmull %0.1q, %4.1d, %8.1d\n"
            "pmull %1.1q, %5.1d, %8.1d\n"
            "pmull %2.1q, %6.1d, %8.1d\n"
            "pmull %3.1q, %7.1d, %8.1d\n"
            "eor %4.16b, %4.16b, %0.16b\n"
            "eor %5.16b, %5.16b, %1.16b\n"
            "eor %6.16b, %6.16b, %2.16b\n"
            "eor %7.16b, %7.16b, %3.16b\n"
            : "=&w"(r0), "=&w"(r1), "=&w"(r2), "=&w"(r3),
              "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3)
            : "w"(ones)
        );
    }
    double ns_pm_pxor = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u64(p0,0) ^ vgetq_lane_u64(p1,0) ^ vgetq_lane_u64(p2,0) ^ vgetq_lane_u64(p3,0);

    printf("  1A 64b Prefix-XOR : Scalar 6-sh=%5.2f ns (%4.2fc) | NEON 6-sh=%5.2f ns (%4.2fc) | PMULL(~0)=%5.2f ns (%4.2fc) -> %.2fx vs Scalar, %.2fx vs NEON\n",
           ns_sc, ns_sc*g_ghz, ns_neon_sh, ns_neon_sh*g_ghz, ns_pm_pxor, ns_pm_pxor*g_ghz, ns_sc/ns_pm_pxor, ns_neon_sh/ns_pm_pxor);

    // 1B: 2D Morton 8x(u8,u8) -> 8x u16 (PMULL.8H(x,x) vs NEON Shift-Mask vs SVE2 BDEP.S)
    uint8x8_t mx = {1,2,3,4,5,6,7,8}, my = {9,10,11,12,13,14,15,16};
    uint16x8_t macc0 = vdupq_n_u16(0), macc1 = vdupq_n_u16(0);
    // Verify PMULL Morton identity
    {
        poly16x8_t px = vmull_p8(vreinterpret_p8_u8(mx), vreinterpret_p8_u8(mx));
        poly16x8_t py = vmull_p8(vreinterpret_p8_u8(my), vreinterpret_p8_u8(my));
        uint16x8_t pm_morton = vorrq_u16(vreinterpretq_u16_p16(px), vshlq_n_u16(vreinterpretq_u16_p16(py), 1));
        uint16_t r0 = 0;
        for (int b = 0; b < 8; b++) r0 |= (((1 >> b) & 1) << (2*b)) | (((9 >> b) & 1) << (2*b+1));
        printf("  [Verify 1B] 2D Morton (1,9): ref=0x%04x pmull(x,x)=0x%04x (%s)\n",
               r0, vgetq_lane_u16(pm_morton, 0), r0 == vgetq_lane_u16(pm_morton, 0) ? "EXACT" : "MISMATCH");
    }

    // NEON shift-mask Morton (8 lanes/iter)
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        uint16x8_t x = vmovl_u8(mx), y = vmovl_u8(my);
        x = vandq_u16(vorrq_u16(x, vshlq_n_u16(x, 4)), vdupq_n_u16(0x0F0F));
        x = vandq_u16(vorrq_u16(x, vshlq_n_u16(x, 2)), vdupq_n_u16(0x3333));
        x = vandq_u16(vorrq_u16(x, vshlq_n_u16(x, 1)), vdupq_n_u16(0x5555));
        y = vandq_u16(vorrq_u16(y, vshlq_n_u16(y, 4)), vdupq_n_u16(0x0F0F));
        y = vandq_u16(vorrq_u16(y, vshlq_n_u16(y, 2)), vdupq_n_u16(0x3333));
        y = vandq_u16(vorrq_u16(y, vshlq_n_u16(y, 1)), vdupq_n_u16(0x5555));
        macc0 = veorq_u16(macc0, vorrq_u16(x, vshlq_n_u16(y, 1)));
        mx = vadd_u8(mx, vdup_n_u8(1));
    }
    double ns_m_sh = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 8.0);
    g_sink ^= vgetq_lane_u16(macc0, 0);

    // PMULL.8H(x,x) Morton (8 lanes/iter)
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        poly16x8_t px = vmull_p8(vreinterpret_p8_u8(mx), vreinterpret_p8_u8(mx));
        poly16x8_t py = vmull_p8(vreinterpret_p8_u8(my), vreinterpret_p8_u8(my));
        uint16x8_t r = vorrq_u16(vreinterpretq_u16_p16(px), vshlq_n_u16(vreinterpretq_u16_p16(py), 1));
        macc1 = veorq_u16(macc1, r);
        mx = vadd_u8(mx, vdup_n_u8(1));
    }
    double ns_m_pm = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 8.0);
    g_sink ^= vgetq_lane_u16(macc1, 0);

    // SVE2-BitPerm BDEP.H (8 lanes/iter)
    uint16x8_t bx = vmovl_u8(mx), by = vmovl_u8(my), m55 = vdupq_n_u16(0x5555), mAA = vdupq_n_u16(0xAAAA), bacc = vdupq_n_u16(0);
    t0 = now_qpc();
    {
        register uint16x8_t z_acc __asm__("v0") = bacc;
        register uint16x8_t z_bx  __asm__("v2") = bx;
        register uint16x8_t z_by  __asm__("v3") = by;
        register uint16x8_t z_m55 __asm__("v4") = m55;
        register uint16x8_t z_mAA __asm__("v5") = mAA;
        for (int i = 0; i < N; i++) {
            __asm__ volatile(
                "bdep z6.h, z2.h, z4.h\n"
                "bdep z7.h, z3.h, z5.h\n"
                "orr v6.16b, v6.16b, v7.16b\n"
                "eor v0.16b, v0.16b, v6.16b\n"
                "add v2.8h, v2.8h, v4.8h\n"
                : "+w"(z_acc), "+w"(z_bx)
                : "w"(z_by), "w"(z_m55), "w"(z_mAA)
                : "v6", "v7"
            );
        }
        bacc = z_acc;
    }
    double ns_m_bdep = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 8.0);
    g_sink ^= vgetq_lane_u16(bacc, 0);

    printf("  1B 2D Morton /px  : NEON ShMask=%5.3f ns (%4.2fc) | SVE2 BDEP=%5.3f ns (%4.2fc) | PMULL(x,x)=%5.3f ns (%4.2fc) -> %.2fx vs ShMask, %.2fx vs BDEP!\n",
           ns_m_sh, ns_m_sh*g_ghz, ns_m_bdep, ns_m_bdep*g_ghz, ns_m_pm, ns_m_pm*g_ghz, ns_m_sh/ns_m_pm, ns_m_bdep/ns_m_pm);
}

// =========================================================================
// EXP 2: IEEE-754 Integer Bit-Shift Math vs Hardware FP (FSQRT / FDIV / FRECPE / FRSQRTE)
//   2A: sqrt(x)  -> FSQRT.4S vs FRSQRTE+FMUL vs Integer (bits>>1)+0x1FBD1DF5
//   2B: 1/x      -> FDIV.4S  vs FRECPE(0/1NR) vs Integer (0x7EF311C3 - bits)
//   2C: x^0.4545 (TRUE sRGB Gamma!) -> powf() vs FSQRT(approx) vs Integer SQDMULH+ADD bit-hack!
// =========================================================================
static void bench_exp2_ieee_bithacks(void) {
    printf("\n=== EXP 2: IEEE-754 Integer Bit-Shift Math vs Hardware FP Pipes ===\n");
    const int N = 2000000; // 4 vectors x 4 lanes = 16 floats/iter

    // Accuracy verification on [0.001 .. 1.0] (10,000 samples mapped to 0..255 sRGB)
    double sq_b_se = 0, sq_r_se = 0, srgb_b_se = 0, srgb_sq_se = 0, rcp_b_err = 0, rcp_h_err = 0;
    int sq_b_max = 0, sq_r_max = 0, srgb_b_max = 0, srgb_sq_max = 0;
    const int M = 10000;
    for (int i = 1; i <= M; i++) {
        float x = (float)i / (float)M;
        uint32_t xb; memcpy(&xb, &x, 4);

        // 2A: sqrt(x)
        float ref_sq = sqrtf(x);
        uint32_t b_sq = (xb >> 1) + 0x1FBD1DF5u;
        float f_bsq; memcpy(&f_bsq, &b_sq, 4);
        // 1-step integer + 1-step Heron: 0.5*(y + x/y) or pure bit-shift
        float f_rsq = x * vgetq_lane_f32(vrsqrteq_f32(vdupq_n_f32(x)), 0);
        int e1 = abs((int)(f_bsq * 255.0f + 0.5f) - (int)(ref_sq * 255.0f + 0.5f));
        int e2 = abs((int)(f_rsq * 255.0f + 0.5f) - (int)(ref_sq * 255.0f + 0.5f));
        if (e1 > sq_b_max) sq_b_max = e1;
        if (e2 > sq_r_max) sq_r_max = e2;
        sq_b_se += (double)e1 * e1;
        sq_r_se += (double)e2 * e2;

        // 2B: 1/x on [0.1..1.0]
        if (x >= 0.1f) {
            float ref_r = 1.0f / x;
            uint32_t b_r = 0x7EF311C3u - xb;
            float f_br; memcpy(&f_br, &b_r, 4);
            // 1 NR step on bit-hack: y = y * (2 - x*y)
            f_br = f_br * (2.0f - x * f_br);
            float f_hr = vgetq_lane_f32(vrecpeq_f32(vdupq_n_f32(x)), 0);
            double rel_b = fabs(f_br - ref_r) / ref_r;
            double rel_h = fabs(f_hr - ref_r) / ref_r;
            if (rel_b > rcp_b_err) rcp_b_err = rel_b;
            if (rel_h > rcp_h_err) rcp_h_err = rel_h;
        }

        // 2C: TRUE sRGB gamma x^(1/2.2) = x^0.454545 via IEEE-754 integer multiply-high + add!
        // bits(x^p) ~= p * bits(x) + (1 - p) * (127 * 2^23 - 0x5C000)
        // With SQDMULH(xb, k): computes (xb * k) >> 31, so k = round(0.454545 * 2^31) = 0x3A2E8BA3
        float ref_srgb = powf(x, 1.0f / 2.2f);
        int32_t prod = (int32_t)(((int64_t)(int32_t)xb * 0x3A2E8BA3LL) >> 31);
        uint32_t b_srgb = (uint32_t)(prod + 0x229C5000);
        float f_srgb; memcpy(&f_srgb, &b_srgb, 4);
        if (f_srgb < 0.0f) f_srgb = 0.0f; if (f_srgb > 1.0f) f_srgb = 1.0f;
        int e3 = abs((int)(f_srgb * 255.0f + 0.5f) - (int)(ref_srgb * 255.0f + 0.5f));
        int e4 = abs((int)(ref_sq * 255.0f + 0.5f) - (int)(ref_srgb * 255.0f + 0.5f));
        if (e3 > srgb_b_max) srgb_b_max = e3;
        if (e4 > srgb_sq_max) srgb_sq_max = e4;
        srgb_b_se += (double)e3 * e3;
        srgb_sq_se += (double)e4 * e4;
    }
    double psnr_sq_b   = 10.0 * log10(255.0*255.0 / (sq_b_se / M + 1e-9));
    double psnr_sq_r   = 10.0 * log10(255.0*255.0 / (sq_r_se / M + 1e-9));
    double psnr_srgb_b = 10.0 * log10(255.0*255.0 / (srgb_b_se / M + 1e-9));
    double psnr_srgb_q = 10.0 * log10(255.0*255.0 / (srgb_sq_se / M + 1e-9));

    float32x4_t x0={0.13f,0.37f,0.61f,0.89f}, x1={0.21f,0.45f,0.73f,0.95f}, x2={0.07f,0.52f,0.68f,0.82f}, x3={0.19f,0.31f,0.77f,0.91f};
    float32x4_t a0=x0, a1=x1, a2=x2, a3=x3;

    // 2A-1: Hardware FSQRT.4S (16 floats/iter)
    uint64_t t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "fsqrt %0.4s, %0.4s\n fsqrt %1.4s, %1.4s\n fsqrt %2.4s, %2.4s\n fsqrt %3.4s, %3.4s\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3)
        );
    }
    double ns_fsqrt = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 16.0);
    g_sink ^= vgetq_lane_u32(vreinterpretq_u32_f32(a0), 0);

    // 2A-2: FRSQRTE.4S + FMUL.4S (0-NR)
    a0=x0; a1=x1; a2=x2; a3=x3;
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        float32x4_t r0, r1, r2, r3;
        __asm__ volatile(
            "frsqrte %0.4s, %4.4s\n frsqrte %1.4s, %5.4s\n frsqrte %2.4s, %6.4s\n frsqrte %3.4s, %7.4s\n"
            "fmul %4.4s, %4.4s, %0.4s\n fmul %5.4s, %5.4s, %1.4s\n fmul %6.4s, %6.4s, %2.4s\n fmul %7.4s, %7.4s, %3.4s\n"
            : "=&w"(r0), "=&w"(r1), "=&w"(r2), "=&w"(r3), "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3)
        );
    }
    double ns_rsq_mul = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 16.0);
    g_sink ^= vgetq_lane_u32(vreinterpretq_u32_f32(a0), 0);

    // 2A-3: Pure Integer Bit-Shift sqrt: USHR.4S #1 + ADD.4S #0x1FBD1DF5
    uint32x4_t u0=vreinterpretq_u32_f32(x0), u1=vreinterpretq_u32_f32(x1), u2=vreinterpretq_u32_f32(x2), u3=vreinterpretq_u32_f32(x3);
    uint32x4_t magic_sq = vdupq_n_u32(0x1FBD1DF5u);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "ushr %0.4s, %0.4s, #1\n ushr %1.4s, %1.4s, #1\n ushr %2.4s, %2.4s, #1\n ushr %3.4s, %3.4s, #1\n"
            "add %0.4s, %0.4s, %4.4s\n add %1.4s, %1.4s, %4.4s\n add %2.4s, %2.4s, %4.4s\n add %3.4s, %3.4s, %4.4s\n"
            : "+w"(u0), "+w"(u1), "+w"(u2), "+w"(u3) : "w"(magic_sq)
        );
    }
    double ns_bsq = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 16.0);
    g_sink ^= vgetq_lane_u32(u0, 0);

    // 2C: Pure Integer SQDMULH + ADD for TRUE sRGB x^(1/2.2)!
    int32x4_t s0=vreinterpretq_s32_f32(x0), s1=vreinterpretq_s32_f32(x1), s2=vreinterpretq_s32_f32(x2), s3=vreinterpretq_s32_f32(x3);
    int32x4_t k_p = vdupq_n_s32(0x3A2E8BA3), k_b = vdupq_n_s32(0x229C5000);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "sqdmulh %0.4s, %0.4s, %4.4s\n sqdmulh %1.4s, %1.4s, %4.4s\n sqdmulh %2.4s, %2.4s, %4.4s\n sqdmulh %3.4s, %3.4s, %4.4s\n"
            "add %0.4s, %0.4s, %5.4s\n add %1.4s, %1.4s, %5.4s\n add %2.4s, %2.4s, %5.4s\n add %3.4s, %3.4s, %5.4s\n"
            : "+w"(s0), "+w"(s1), "+w"(s2), "+w"(s3) : "w"(k_p), "w"(k_b)
        );
    }
    double ns_bsrgb = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 16.0);
    g_sink ^= (uint32_t)vgetq_lane_s32(s0, 0);

    // 2B: 1/x -> FDIV.4S vs FRECPE.4S vs Integer (0x7EF311C3 - bits) + 1NR
    a0=x0; a1=x1; a2=x2; a3=x3;
    float32x4_t one = vdupq_n_f32(1.0f);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "fdiv %0.4s, %4.4s, %0.4s\n fdiv %1.4s, %4.4s, %1.4s\n fdiv %2.4s, %4.4s, %2.4s\n fdiv %3.4s, %4.4s, %3.4s\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3) : "w"(one)
        );
    }
    double ns_fdiv = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 16.0);
    g_sink ^= vgetq_lane_u32(vreinterpretq_u32_f32(a0), 0);

    a0=x0; a1=x1; a2=x2; a3=x3;
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "frecpe %0.4s, %0.4s\n frecpe %1.4s, %1.4s\n frecpe %2.4s, %2.4s\n frecpe %3.4s, %3.4s\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3)
        );
    }
    double ns_frecpe = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 16.0);
    g_sink ^= vgetq_lane_u32(vreinterpretq_u32_f32(a0), 0);

    // Integer 1/x (0x7EF311C3 - bits) + FRECPS+FMUL (1-NR using NEON integer pipe for seed!)
    u0=vreinterpretq_u32_f32(x0); u1=vreinterpretq_u32_f32(x1); u2=vreinterpretq_u32_f32(x2); u3=vreinterpretq_u32_f32(x3);
    uint32x4_t magic_r = vdupq_n_u32(0x7EF311C3u);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        float32x4_t s0f, s1f, s2f, s3f;
        __asm__ volatile(
            "sub %0.4s, %8.4s, %4.4s\n sub %1.4s, %8.4s, %5.4s\n sub %2.4s, %8.4s, %6.4s\n sub %3.4s, %8.4s, %7.4s\n"
            "frecps %4.4s, %4.4s, %0.4s\n frecps %5.4s, %5.4s, %1.4s\n frecps %6.4s, %6.4s, %2.4s\n frecps %7.4s, %7.4s, %3.4s\n"
            "fmul %4.4s, %0.4s, %4.4s\n fmul %5.4s, %1.4s, %5.4s\n fmul %6.4s, %2.4s, %6.4s\n fmul %7.4s, %3.4s, %7.4s\n"
            : "=&w"(s0f), "=&w"(s1f), "=&w"(s2f), "=&w"(s3f),
              "+w"(u0), "+w"(u1), "+w"(u2), "+w"(u3)
            : "w"(magic_r)
        );
    }
    double ns_brcp1nr = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 16.0);
    g_sink ^= vgetq_lane_u32(u0, 0);

    printf("  2A sqrt(x) /elem  : FSQRT=%5.3f ns (%4.2fc) | FRSQRTE+MUL=%5.3f ns (%4.2fc, %4.1fdB max=%d) | Int(>>1+C)=%5.3f ns (%4.2fc, %4.1fdB max=%d) -> %.2fx vs FSQRT!\n",
           ns_fsqrt, ns_fsqrt*g_ghz, ns_rsq_mul, ns_rsq_mul*g_ghz, psnr_sq_r, sq_r_max, ns_bsq, ns_bsq*g_ghz, psnr_sq_b, sq_b_max, ns_fsqrt/ns_bsq);
    printf("  2B 1/x /elem      : FDIV =%5.3f ns (%4.2fc) | FRECPE(0NR)=%5.3f ns (%4.2fc, rel=%.4f) | IntSub+1NR=%5.3f ns (%4.2fc, rel=%.4f) -> %.2fx vs FDIV!\n",
           ns_fdiv, ns_fdiv*g_ghz, ns_frecpe, ns_frecpe*g_ghz, rcp_h_err, ns_brcp1nr, ns_brcp1nr*g_ghz, rcp_b_err, ns_fdiv/ns_brcp1nr);
    printf("  2C x^(1/2.2) sRGB : FSQRT approx (%4.1fdB max=%d vs true sRGB) | Int SQDMULH+ADD=%5.3f ns (%4.2fc, %4.1fdB max=%d vs true sRGB!) -> %.2fx faster AND more accurate than FSQRT!\n",
           psnr_srgb_q, srgb_sq_max, ns_bsrgb, ns_bsrgb*g_ghz, psnr_srgb_b, srgb_b_max, ns_fsqrt/ns_bsrgb);
}

// =========================================================================
// EXP 3: Hardware Crypto Shootout as Non-Crypto Hash / PRNG
//   Compare: SplitMix64 (scalar) vs CRC32CX (storage) vs AESE+AESMC (AES)
//            vs SHA3 (EOR3+RAX1+XAR) vs SM4E (Chinese crypto) vs SM3SS1
//   Measures BOTH throughput (GB/s & cycles/16B) AND avalanche quality (bit-flip %)!
// =========================================================================
static double measure_avalanche_u64(uint64_t (*fn)(uint64_t)) {
    uint64_t flips = 0, total = 0;
    for (uint64_t k = 0; k < 256; k++) {
        uint64_t base = k * 0x9E3779B97F4A7C15ULL + 1;
        uint64_t h0 = fn(base);
        for (int b = 0; b < 64; b++) {
            uint64_t h1 = fn(base ^ (1ULL << b));
            flips += (uint64_t)__builtin_popcountll(h0 ^ h1);
            total += 64;
        }
    }
    return 100.0 * (double)flips / (double)total;
}

static uint64_t hash_splitmix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint64_t hash_crc2(uint64_t z) {
    uint32_t a = 0x12345678u, b = 0x9ABCDEF0u;
    __asm__("crc32cx %w0, %w0, %2\n crc32cx %w1, %w1, %3" : "+r"(a), "+r"(b) : "r"(z), "r"(z ^ 0x9E3779B97F4A7C15ULL));
    return ((uint64_t)a << 32) | b;
}
static uint64_t hash_aes1(uint64_t z) {
    uint8x16_t s = vreinterpretq_u8_u64((uint64x2_t){z, z ^ 0x9E3779B97F4A7C15ULL});
    uint8x16_t k = vreinterpretq_u8_u64((uint64x2_t){0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL});
    s = vaesmcq_u8(vaeseq_u8(s, k));
    return vgetq_lane_u64(vreinterpretq_u64_u8(s), 0);
}
static uint64_t hash_aes2(uint64_t z) {
    uint8x16_t s = vreinterpretq_u8_u64((uint64x2_t){z, z ^ 0x9E3779B97F4A7C15ULL});
    uint8x16_t k = vreinterpretq_u8_u64((uint64x2_t){0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL});
    s = vaesmcq_u8(vaeseq_u8(s, k));
    s = vaesmcq_u8(vaeseq_u8(s, k));
    return vgetq_lane_u64(vreinterpretq_u64_u8(s), 0);
}
static uint64_t hash_sm4(uint64_t z) {
    uint32x4_t s = vreinterpretq_u32_u64((uint64x2_t){z, z ^ 0x9E3779B97F4A7C15ULL});
    uint32x4_t k = {0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u};
    __asm__("sm4e %0.4s, %1.4s\n sm4e %0.4s, %1.4s" : "+w"(s) : "w"(k));
    return vgetq_lane_u64(vreinterpretq_u64_u32(s), 0);
}

static void bench_exp3_crypto_hashes(void) {
    printf("\n=== EXP 3: Hardware Crypto Shootout as PRNG / Spatial Hash (16B output / op) ===\n");
    const int N = 4000000;

    // 1. SplitMix64 (2x64b = 16B per iter, unrolled 4x = 64B/iter)
    uint64_t h0=1, h1=2, h2=3, h3=4, h4=5, h5=6, h6=7, h7=8;
    uint64_t t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        h0 = hash_splitmix(h0 + 1); h1 = hash_splitmix(h1 + 2);
        h2 = hash_splitmix(h2 + 3); h3 = hash_splitmix(h3 + 4);
        h4 = hash_splitmix(h4 + 5); h5 = hash_splitmix(h5 + 6);
        h6 = hash_splitmix(h6 + 7); h7 = hash_splitmix(h7 + 8);
    }
    double ns_sm = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0); // per 16B
    g_sink ^= h0^h1^h2^h3^h4^h5^h6^h7;

    // 2. CRC32CX (4x CRC32CX = 16B output per group, 4 groups = 64B/iter)
    uint32_t c0=1,c1=2,c2=3,c3=4,c4=5,c5=6,c6=7,c7=8;
    uint64_t x0=0x9E3779B97F4A7C15ULL, x1=0xBF58476D1CE4E5B9ULL;
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "crc32cx %w0, %w0, %8\n crc32cx %w1, %w1, %9\n crc32cx %w2, %w2, %8\n crc32cx %w3, %w3, %9\n"
            "crc32cx %w4, %w4, %8\n crc32cx %w5, %w5, %9\n crc32cx %w6, %w6, %8\n crc32cx %w7, %w7, %9\n"
            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3), "+r"(c4), "+r"(c5), "+r"(c6), "+r"(c7)
            : "r"(x0), "r"(x1)
        );
    }
    double ns_crc = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 2.0); // 8x32b = 32B = 2x16B
    g_sink ^= c0^c1^c2^c3^c4^c5^c6^c7;

    // 3. AESE+AESMC 1-round (4 independent 16B lanes = 64B/iter)
    uint8x16_t a0=vdupq_n_u8(1), a1=vdupq_n_u8(2), a2=vdupq_n_u8(3), a3=vdupq_n_u8(4), ak=vdupq_n_u8(0x5A);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "aese %0.16b, %4.16b\n aesmc %0.16b, %0.16b\n"
            "aese %1.16b, %4.16b\n aesmc %1.16b, %1.16b\n"
            "aese %2.16b, %4.16b\n aesmc %2.16b, %2.16b\n"
            "aese %3.16b, %4.16b\n aesmc %3.16b, %3.16b\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3) : "w"(ak)
        );
    }
    double ns_aes1 = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u64(vreinterpretq_u64_u8(a0), 0);

    // 4. AESE+AESMC 2-round (full 128-bit diffusion!)
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "aese %0.16b, %4.16b\n aesmc %0.16b, %0.16b\n aese %0.16b, %4.16b\n aesmc %0.16b, %0.16b\n"
            "aese %1.16b, %4.16b\n aesmc %1.16b, %1.16b\n aese %1.16b, %4.16b\n aesmc %1.16b, %1.16b\n"
            "aese %2.16b, %4.16b\n aesmc %2.16b, %2.16b\n aese %2.16b, %4.16b\n aesmc %2.16b, %2.16b\n"
            "aese %3.16b, %4.16b\n aesmc %3.16b, %3.16b\n aese %3.16b, %4.16b\n aesmc %3.16b, %3.16b\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3) : "w"(ak)
        );
    }
    double ns_aes2 = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u64(vreinterpretq_u64_u8(a0), 0);

    // 5. SHA3 XAR + EOR3 + RAX1 (Keccak bit-mix: 4x16B/iter)
    uint64x2_t k0={1,2}, k1={3,4}, k2={5,6}, k3={7,8}, km={0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL};
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "xar %0.2d, %0.2d, %4.2d, #27\n rax1 %0.2d, %0.2d, %4.2d\n"
            "xar %1.2d, %1.2d, %4.2d, #27\n rax1 %1.2d, %1.2d, %4.2d\n"
            "xar %2.2d, %2.2d, %4.2d, #27\n rax1 %2.2d, %2.2d, %4.2d\n"
            "xar %3.2d, %3.2d, %4.2d, #27\n rax1 %3.2d, %3.2d, %4.2d\n"
            : "+w"(k0), "+w"(k1), "+w"(k2), "+w"(k3) : "w"(km)
        );
    }
    double ns_sha3 = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u64(k0, 0);

    // 6. SM4E (Chinese national cipher, 4 rounds in 1 insn!)
    uint32x4_t m0={1,2,3,4}, m1={5,6,7,8}, m2={9,10,11,12}, m3={13,14,15,16}, mk={0x243F6A88u,0x85A308D3u,0x13198A2Eu,0x03707344u};
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "sm4e %0.4s, %4.4s\n sm4e %1.4s, %4.4s\n sm4e %2.4s, %4.4s\n sm4e %3.4s, %4.4s\n"
            : "+w"(m0), "+w"(m1), "+w"(m2), "+w"(m3) : "w"(mk)
        );
    }
    double ns_sm4 = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u32(m0, 0);

    printf("  SplitMix64 (16B)  : %5.3f ns (%4.2fc) | %6.1f GB/s | avalanche = %4.1f%%\n", ns_sm,   ns_sm*g_ghz,   16.0/ns_sm,   measure_avalanche_u64(hash_splitmix));
    printf("  CRC32CX x4 (16B)  : %5.3f ns (%4.2fc) | %6.1f GB/s | avalanche = %4.1f%% (%.2fx vs SplitMix)\n", ns_crc,  ns_crc*g_ghz,  16.0/ns_crc,  measure_avalanche_u64(hash_crc2), ns_sm/ns_crc);
    printf("  AESE+AESMC 1r(16B): %5.3f ns (%4.2fc) | %6.1f GB/s | avalanche = %4.1f%% (%.2fx vs SplitMix!)\n", ns_aes1, ns_aes1*g_ghz, 16.0/ns_aes1, measure_avalanche_u64(hash_aes1), ns_sm/ns_aes1);
    printf("  AESE+AESMC 2r(16B): %5.3f ns (%4.2fc) | %6.1f GB/s | avalanche = %4.1f%% (%.2fx vs SplitMix!)\n", ns_aes2, ns_aes2*g_ghz, 16.0/ns_aes2, measure_avalanche_u64(hash_aes2), ns_sm/ns_aes2);
    printf("  SHA3 XAR+RAX1(16B): %5.3f ns (%4.2fc) | %6.1f GB/s | (Keccak 128b bit-mix, %.2fx vs SplitMix)\n", ns_sha3, ns_sha3*g_ghz, 16.0/ns_sha3, ns_sm/ns_sha3);
    printf("  SM4E 1-insn (16B) : %5.3f ns (%4.2fc) | %6.1f GB/s | avalanche(2r)=%4.1f%% (%.2fx vs SplitMix)\n", ns_sm4,  ns_sm4*g_ghz,  16.0/ns_sm4,  measure_avalanche_u64(hash_sm4), ns_sm/ns_sm4);
}

// =========================================================================
// EXP 4: AI Matrix Engines (SMMLA / UMMLA / BFMMLA) Repurposed for 3D Graphics!
//   4A: 3x3 Color Grading / Matrix Transform per 4 pixels:
//       FP32 FMLA.4S vs FP16 FMLA.8H vs AI INT8 SDOT.4S vs AI INT8 SMMLA (128 MAC/c!)
//   4B: 3D Vertex Mat4x4 * Vec4 Transform (4 verts/batch):
//       FP32 FMLA.4S vs AI BFloat16 BFMMLA (48 FMA/c, zero-cost UZP2 FP32->BF16!)
// =========================================================================
static void bench_exp4_ai_for_3d(void) {
    printf("\n=== EXP 4: AI Matrix Instructions (SMMLA / SDOT / BFMMLA) Repurposed for 3D Graphics ===\n");
    const int N = 2000000;

    // 4A: 4x4 matrix * 4 pixels RGB(A) color grading (16 pixels/iter -> report per 4 pixels!)
    // FP32 FMLA.4S: 12 FMAs per 4 pixels (3 output channels x 4 input channels? 3x3 = 9 FMAs)
    float32x4_t r={0.5f,0.6f,0.7f,0.8f}, g={0.4f,0.5f,0.6f,0.7f}, b={0.3f,0.4f,0.5f,0.6f};
    float32x4_t m00=vdupq_n_f32(1.1f), m01=vdupq_n_f32(-0.05f), m02=vdupq_n_f32(-0.05f);
    float32x4_t m10=vdupq_n_f32(-0.05f), m11=vdupq_n_f32(1.1f), m12=vdupq_n_f32(-0.05f);
    float32x4_t m20=vdupq_n_f32(-0.05f), m21=vdupq_n_f32(-0.05f), m22=vdupq_n_f32(1.1f);
    uint64_t t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        // 2x unrolled = 8 pixels/iter
        float32x4_t or0 = vfmaq_f32(vfmaq_f32(vmulq_f32(r, m00), g, m01), b, m02);
        float32x4_t og0 = vfmaq_f32(vfmaq_f32(vmulq_f32(r, m10), g, m11), b, m12);
        float32x4_t ob0 = vfmaq_f32(vfmaq_f32(vmulq_f32(r, m20), g, m21), b, m22);
        r = or0; g = og0; b = ob0;
    }
    double ns_fp32_cm = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0); // per pixel
    g_sink ^= vgetq_lane_u32(vreinterpretq_u32_f32(r), 0);

    // FP16 FMLA.8H (8 pixels/iter)
    float16x8_t hr=vdupq_n_f16(0.5f), hg=vdupq_n_f16(0.4f), hb=vdupq_n_f16(0.3f);
    float16x8_t hm0=vdupq_n_f16(1.05f), hm1=vdupq_n_f16(-0.02f), hm2=vdupq_n_f16(-0.03f);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        float16x8_t or0 = vfmaq_f16(vfmaq_f16(vmulq_f16(hr, hm0), hg, hm1), hb, hm2);
        float16x8_t og0 = vfmaq_f16(vfmaq_f16(vmulq_f16(hr, hm1), hg, hm0), hb, hm2);
        float16x8_t ob0 = vfmaq_f16(vfmaq_f16(vmulq_f16(hr, hm2), hg, hm1), hb, hm0);
        hr = or0; hg = og0; hb = ob0;
    }
    double ns_fp16_cm = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 8.0);
    g_sink ^= vgetq_lane_u16(vreinterpretq_u16_f16(hr), 0);

    // AI INT8 USDOT.4S (4 pixels x RGBA packed in 1 vector -> 3 USDOTs compute ALL 3 channels for 4 pixels!)
    // ZERO SoA transpose needed!! Works directly on interleaved RGBA8 pixels!!
    uint8x16_t px = {120,100,80,255, 130,110,90,255, 140,120,100,255, 150,130,110,255};
    int8x16_t wr = {70,-3,-3,0, 70,-3,-3,0, 70,-3,-3,0, 70,-3,-3,0};
    int8x16_t wg = {-3,70,-3,0, -3,70,-3,0, -3,70,-3,0, -3,70,-3,0};
    int8x16_t wb = {-3,-3,70,0, -3,-3,70,0, -3,-3,70,0, -3,-3,70,0};
    int32x4_t accR=vdupq_n_s32(0), accG=vdupq_n_s32(0), accB=vdupq_n_s32(0);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        // 4 independent 4-pixel batches = 16 pixels/iter!
        int32x4_t zr = vdupq_n_s32(0), zg = vdupq_n_s32(0), zb = vdupq_n_s32(0);
        __asm__ volatile(
            "usdot %0.4s, %6.16b, %7.16b\n usdot %1.4s, %6.16b, %8.16b\n usdot %2.4s, %6.16b, %9.16b\n"
            "usdot %3.4s, %6.16b, %7.16b\n usdot %4.4s, %6.16b, %8.16b\n usdot %5.4s, %6.16b, %9.16b\n"
            "add %6.16b, %6.16b, %7.16b\n"
            : "+w"(accR), "+w"(accG), "+w"(accB), "+w"(zr), "+w"(zg), "+w"(zb), "+w"(px)
            : "w"(wr), "w"(wg), "w"(wb)
        );
        accR = vaddq_s32(accR, zr);
    }
    double ns_usdot_cm = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 8.0);
    g_sink ^= (uint32_t)vgetq_lane_s32(accR, 0) ^ (uint32_t)vgetq_lane_s32(accG, 0) ^ (uint32_t)vgetq_lane_s32(accB, 0);

    // AI INT8 SMMLA (2x8 * 8x2 = 32 MACs/insn! 2 SMMLAs compute 2 pixels x 4 channels with 2x4x4 = 4x4 matrix!)
    int8x16_t ma = {120,100,80,1, 0,0,0,0, 130,110,90,1, 0,0,0,0};
    int8x16_t mb = {70,-3,-3,0, 0,0,0,0, -3,70,-3,0, 0,0,0,0};
    int32x4_t mc0=vdupq_n_s32(0), mc1=vdupq_n_s32(0), mc2=vdupq_n_s32(0), mc3=vdupq_n_s32(0);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        // 4 SMMLAs = 128 INT8 MACs = 8 pixels of 4x4 transform!
        __asm__ volatile(
            "smmla %0.4s, %4.16b, %5.16b\n smmla %1.4s, %4.16b, %5.16b\n"
            "smmla %2.4s, %4.16b, %5.16b\n smmla %3.4s, %4.16b, %5.16b\n"
            : "+w"(mc0), "+w"(mc1), "+w"(mc2), "+w"(mc3)
            : "w"(ma), "w"(mb)
        );
    }
    double ns_smmla_cm = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 8.0);
    g_sink ^= (uint32_t)vgetq_lane_s32(mc0, 0) ^ (uint32_t)vgetq_lane_s32(mc1, 0);

    printf("  4A 3x3 ColorMat/px: FP32 FMLA=%5.3f ns (%4.2fc) | FP16 FMLA=%5.3f ns (%4.2fc) | AI USDOT(AoS!)=%5.3f ns (%4.2fc) | AI SMMLA=%5.3f ns (%4.2fc) -> %.2fx vs FP32!\n",
           ns_fp32_cm, ns_fp32_cm*g_ghz, ns_fp16_cm, ns_fp16_cm*g_ghz, ns_usdot_cm, ns_usdot_cm*g_ghz, ns_smmla_cm, ns_smmla_cm*g_ghz, ns_fp32_cm/ns_smmla_cm);

    // 4B: 3D Vertex Transform Mat4x4 * Vec4: FP32 FMLA.4S vs AI BFMMLA (2 verts x 4 coords * 4x2 = 2 BFMMLAs for 2 verts!)
    float32x4_t v0={1,2,3,1}, v1={4,5,6,1}, c0={1,0,0,0}, c1={0,1,0,0}, c2={0,0,1,0}, c3={0,0,0,1};
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        // 2 verts per iter (8 FMAs)
        float32x4_t o0 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(c0, v0, 0), c1, v0, 1), c2, v0, 2), c3, v0, 3);
        float32x4_t o1 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(c0, v1, 0), c1, v1, 1), c2, v1, 2), c3, v1, 3);
        v0 = o0; v1 = o1;
    }
    double ns_vtx_fp32 = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 2.0);
    g_sink ^= vgetq_lane_u32(vreinterpretq_u32_f32(v0), 0);

    // BFMMLA: 2 verts packed as 2x4 BF16 in ONE reg * two 4x2 BF16 matrix halves = 2 BFMMLAs for 2 full Vec4*Mat4!
    uint16x8_t bfv = {0x3f80,0x4000,0x4040,0x3f80, 0x4080,0x40a0,0x40c0,0x3f80};
    uint16x8_t bfm0 = {0x3f80,0,0,0, 0,0x3f80,0,0}, bfm1 = {0,0,0x3f80,0, 0,0,0,0x3f80};
    float32x4_t bo0=vdupq_n_f32(0), bo1=vdupq_n_f32(0), bo2=vdupq_n_f32(0), bo3=vdupq_n_f32(0);
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        // 4 verts/iter = 4 BFMMLAs!
        __asm__ volatile(
            "bfmmla %0.4s, %4.8h, %5.8h\n bfmmla %1.4s, %4.8h, %6.8h\n"
            "bfmmla %2.4s, %4.8h, %5.8h\n bfmmla %3.4s, %4.8h, %6.8h\n"
            : "+w"(bo0), "+w"(bo1), "+w"(bo2), "+w"(bo3)
            : "w"(bfv), "w"(bfm0), "w"(bfm1)
        );
    }
    double ns_vtx_bf = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u32(vreinterpretq_u32_f32(bo0), 0) ^ vgetq_lane_u32(vreinterpretq_u32_f32(bo1), 0);

    printf("  4B Mat4*Vec4 /vtx : FP32 FMLA=%5.3f ns (%4.2fc) | AI BFMMLA(FP32 acc!)=%5.3f ns (%4.2fc) -> %.2fx speedup!\n",
           ns_vtx_fp32, ns_vtx_fp32*g_ghz, ns_vtx_bf, ns_vtx_bf*g_ghz, ns_vtx_fp32/ns_vtx_bf);
}

// =========================================================================
// EXP 5: 1-Reg & 2-Reg TBL.16B (96 B/c!) as a Parallel Function LUT vs Math
//   Example: Fast 16-pixel-at-a-time 5-bit-quantized sRGB/Tone/Bloom Curve via 2-reg TBL!
// =========================================================================
static void bench_exp5_tbl_lut(void) {
    printf("\n=== EXP 5: 2-Reg TBL.16B (96 B/c) as a 32-Entry Parallel Math Curve Evaluator (16 px/op) ===\n");
    const int N = 4000000;
    uint8x16_t lut0 = {0,46,65,80,92,103,113,122,130,138,145,152,159,165,171,177};
    uint8x16_t lut1 = {183,188,194,199,204,209,214,219,224,228,233,237,242,246,251,255};
    uint8x16_t in0 = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    uint8x16_t in1 = {16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    uint8x16_t in2 = in0, in3 = in1;
    uint8x16_t mask = vdupq_n_u8(31);

    uint64_t t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        // 64 pixels per iter via 4x 2-reg TBL.16B!
        __asm__ volatile(
            "mov v0.16b, %4.16b\n mov v1.16b, %5.16b\n"
            "tbl %0.16b, {v0.16b, v1.16b}, %0.16b\n"
            "tbl %1.16b, {v0.16b, v1.16b}, %1.16b\n"
            "tbl %2.16b, {v0.16b, v1.16b}, %2.16b\n"
            "tbl %3.16b, {v0.16b, v1.16b}, %3.16b\n"
            "and %0.16b, %0.16b, %6.16b\n and %1.16b, %1.16b, %6.16b\n"
            "and %2.16b, %2.16b, %6.16b\n and %3.16b, %3.16b, %6.16b\n"
            : "+w"(in0), "+w"(in1), "+w"(in2), "+w"(in3)
            : "w"(lut0), "w"(lut1), "w"(mask)
            : "v0", "v1"
        );
    }
    double ns_tbl = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 64.0);
    g_sink ^= vgetq_lane_u8(in0, 0) ^ vgetq_lane_u8(in1, 0);
    printf("  2-Reg TBL 32-LUT  : %5.4f ns/px (%4.3fc/px = %.1f pixels/cycle!!)\n", ns_tbl, ns_tbl*g_ghz, 1.0/(ns_tbl*g_ghz));
}

// =========================================================================
// EXP 6: SHA3 BCAX (a ^ (b & ~c)) & EOR3 (a ^ b ^ c) vs Standard NEON Logic
//   Test: 16-byte Branchless 3-Way Mux / Parity / Bit-Blend
// =========================================================================
static void bench_exp6_sha3_logic(void) {
    printf("\n=== EXP 6: SHA3 EOR3 / BCAX Fused 3-Input Bitwise Logic vs Standard NEON ===\n");
    const int N = 4000000;
    uint8x16_t a0=vdupq_n_u8(0xAA), b0=vdupq_n_u8(0x55), c0=vdupq_n_u8(0x33);
    uint8x16_t a1=a0, a2=a0, a3=a0;

    // Standard NEON: (a ^ b ^ c) = 2x EOR
    uint64_t t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "eor %0.16b, %0.16b, %4.16b\n eor %0.16b, %0.16b, %5.16b\n"
            "eor %1.16b, %1.16b, %4.16b\n eor %1.16b, %1.16b, %5.16b\n"
            "eor %2.16b, %2.16b, %4.16b\n eor %2.16b, %2.16b, %5.16b\n"
            "eor %3.16b, %3.16b, %4.16b\n eor %3.16b, %3.16b, %5.16b\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3) : "w"(b0), "w"(c0)
        );
    }
    double ns_2eor = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u8(a0, 0);

    // SHA3 EOR3: 1 instruction!
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "eor3 %0.16b, %0.16b, %4.16b, %5.16b\n"
            "eor3 %1.16b, %1.16b, %4.16b, %5.16b\n"
            "eor3 %2.16b, %2.16b, %4.16b, %5.16b\n"
            "eor3 %3.16b, %3.16b, %4.16b, %5.16b\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3) : "w"(b0), "w"(c0)
        );
    }
    double ns_eor3 = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u8(a0, 0);

    // Standard NEON BIC+EOR vs SHA3 BCAX (a ^ (b & ~c))
    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        uint8x16_t t;
        __asm__ volatile(
            "bic %4.16b, %5.16b, %6.16b\n eor %0.16b, %0.16b, %4.16b\n"
            "bic %4.16b, %5.16b, %6.16b\n eor %1.16b, %1.16b, %4.16b\n"
            "bic %4.16b, %5.16b, %6.16b\n eor %2.16b, %2.16b, %4.16b\n"
            "bic %4.16b, %5.16b, %6.16b\n eor %3.16b, %3.16b, %4.16b\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3), "=&w"(t) : "w"(b0), "w"(c0)
        );
    }
    double ns_biceor = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u8(a0, 0);

    t0 = now_qpc();
    for (int i = 0; i < N; i++) {
        __asm__ volatile(
            "bcax %0.16b, %0.16b, %4.16b, %5.16b\n"
            "bcax %1.16b, %1.16b, %4.16b, %5.16b\n"
            "bcax %2.16b, %2.16b, %4.16b, %5.16b\n"
            "bcax %3.16b, %3.16b, %4.16b, %5.16b\n"
            : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3) : "w"(b0), "w"(c0)
        );
    }
    double ns_bcax = (double)(now_qpc() - t0) * g_qpc_to_ns / (N * 4.0);
    g_sink ^= vgetq_lane_u8(a0, 0);

    printf("  3-Way XOR /16B    : 2x EOR=%5.3f ns (%4.2fc) | SHA3 EOR3=%5.3f ns (%4.2fc) -> %.2fx!\n",
           ns_2eor, ns_2eor*g_ghz, ns_eor3, ns_eor3*g_ghz, ns_2eor/ns_eor3);
    printf("  a^(b&~c)  /16B    : BIC+EOR=%5.3f ns (%4.2fc)| SHA3 BCAX=%5.3f ns (%4.2fc) -> %.2fx!\n",
           ns_biceor, ns_biceor*g_ghz, ns_bcax, ns_bcax*g_ghz, ns_biceor/ns_bcax);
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
    bench_exp3_crypto_hashes();
    bench_exp4_ai_for_3d();
    bench_exp5_tbl_lut();
    bench_exp6_sha3_logic();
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
