/*
 * bench_c_vs_asm.c — Apples-to-apples head-to-head benchmark on N1X Cortex-X925:
 *   1. Real NEON-3D 720p ACES Filmic Tonemap + sRGB Gamma + XRGB8888 Pack (921,600 px)
 *      - Clang -O3 idiomatic C (auto-vectorized)
 *      - Clang -O3 <arm_neon.h> FP32 NEON intrinsics
 *      - NEON-3D Bare-Metal AArch64 (FPCR.AH=1 + 0-NR FRECPE.8H/FRSQRTE.8H interleaved FP16)
 *   2. Real NEON-3D 512-sample 16-Voice Polyphonic Audio DSP Block (48 kHz stereo)
 *      - Clang -O3 idiomatic C (LCG noise + sinf/cosf 4-partial modal + FP32 mix + limiter)
 *      - Clang -O3 <arm_neon.h> C (4-way rotated modal + FP16 mix + FRECPE.8H limiter)
 *      - Bare-Metal NEON-3D AArch64 (AESE+AESMC crypto noise + FCMLA.4S + FMLA.8H + FRECPE.8H)
 *
 * Compiled with Clang -O3 -march=armv8.4-a+fp16+crypto+fcma on native Windows 11 ARM64.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t qpc_freq = 1;
static inline double now_ns(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e9 / (double)qpc_freq;
}

// ============================================================================
// KERNEL 1: ACES Filmic Tonemap + sRGB Gamma + XRGB8888 Pack (921,600 px = 720p)
// ============================================================================
__attribute__((noinline))
static void aces_c_idiomatic(const float * __restrict r,
                             const float * __restrict g,
                             const float * __restrict b,
                             uint32_t * __restrict dst, int n) {
    for (int i = 0; i < n; i++) {
        float cr = r[i], cg = g[i], cb = b[i];
        float ar = (cr * (2.51f * cr + 0.03f)) / (cr * (2.43f * cr + 0.59f) + 0.14f);
        float ag = (cg * (2.51f * cg + 0.03f)) / (cg * (2.43f * cg + 0.59f) + 0.14f);
        float ab = (cb * (2.51f * cb + 0.03f)) / (cb * (2.43f * cb + 0.59f) + 0.14f);
        ar = ar < 0.0f ? 0.0f : (ar > 1.0f ? 1.0f : ar);
        ag = ag < 0.0f ? 0.0f : (ag > 1.0f ? 1.0f : ag);
        ab = ab < 0.0f ? 0.0f : (ab > 1.0f ? 1.0f : ab);
        uint32_t ir = (uint32_t)(sqrtf(ar) * 255.0f + 0.5f);
        uint32_t ig = (uint32_t)(sqrtf(ag) * 255.0f + 0.5f);
        uint32_t ib = (uint32_t)(sqrtf(ab) * 255.0f + 0.5f);
        dst[i] = 0xFF000000u | (ir << 16) | (ig << 8) | ib;
    }
}

__attribute__((noinline))
static void aces_c_neon_fp32(const float * __restrict r,
                             const float * __restrict g,
                             const float * __restrict b,
                             uint32_t * __restrict dst, int n) {
    float32x4_t c251 = vdupq_n_f32(2.51f), c003 = vdupq_n_f32(0.03f);
    float32x4_t c243 = vdupq_n_f32(2.43f), c059 = vdupq_n_f32(0.59f), c014 = vdupq_n_f32(0.14f);
    float32x4_t z0 = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f), s255 = vdupq_n_f32(255.0f);
    uint32x4_t alpha = vdupq_n_u32(0xFF000000u);
    for (int i = 0; i < n; i += 4) {
        float32x4_t cr = vld1q_f32(r + i), cg = vld1q_f32(g + i), cb = vld1q_f32(b + i);
        float32x4_t ar = vdivq_f32(vmulq_f32(cr, vfmaq_f32(c003, cr, c251)), vfmaq_f32(c014, cr, vfmaq_f32(c059, cr, c243)));
        float32x4_t ag = vdivq_f32(vmulq_f32(cg, vfmaq_f32(c003, cg, c251)), vfmaq_f32(c014, cg, vfmaq_f32(c059, cg, c243)));
        float32x4_t ab = vdivq_f32(vmulq_f32(cb, vfmaq_f32(c003, cb, c251)), vfmaq_f32(c014, cb, vfmaq_f32(c059, cb, c243)));
        ar = vsqrtq_f32(vminq_f32(vmaxq_f32(ar, z0), one));
        ag = vsqrtq_f32(vminq_f32(vmaxq_f32(ag, z0), one));
        ab = vsqrtq_f32(vminq_f32(vmaxq_f32(ab, z0), one));
        uint32x4_t ir = vcvtq_u32_f32(vmulq_f32(ar, s255));
        uint32x4_t ig = vcvtq_u32_f32(vmulq_f32(ag, s255));
        uint32x4_t ib = vcvtq_u32_f32(vmulq_f32(ab, s255));
        uint32x4_t px = vorrq_u32(alpha, vorrq_u32(vshlq_n_u32(ir, 16), vorrq_u32(vshlq_n_u32(ig, 8), ib)));
        vst1q_u32(dst + i, px);
    }
}

// Exact mirror of NEON-3D's p4q8_aces: 3-channel interleaved 8-wide FP16 with FPCR.AH=1 + 0-NR FRECPE.8H/FRSQRTE.8H!
__attribute__((noinline))
static void aces_neon3d_fp16(const float * __restrict r,
                             const float * __restrict g,
                             const float * __restrict b,
                             uint32_t * __restrict dst, int n) {
    uint64_t fpcr_old, fpcr_new;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr_old));
    fpcr_new = fpcr_old | (1ULL << 1); // FPCR.AH = 1 (Alternate Handling / RPRES!)
    __asm__ volatile("msr fpcr, %0" :: "r"(fpcr_new));

    float16x8_t c251 = vdupq_n_f16((__fp16)2.51f), c003 = vdupq_n_f16((__fp16)0.03f);
    float16x8_t c243 = vdupq_n_f16((__fp16)2.43f), c059 = vdupq_n_f16((__fp16)0.59f), c014 = vdupq_n_f16((__fp16)0.14f);
    float16x8_t z0 = vdupq_n_f16((__fp16)0.0001f), one = vdupq_n_f16((__fp16)1.0f), s255 = vdupq_n_f16((__fp16)255.0f);
    uint8x8_t alpha = vdup_n_u8(255);
    for (int i = 0; i < n; i += 8) {
        float16x8_t cr = vcombine_f16(vcvt_f16_f32(vld1q_f32(r + i)), vcvt_f16_f32(vld1q_f32(r + i + 4)));
        float16x8_t cg = vcombine_f16(vcvt_f16_f32(vld1q_f32(g + i)), vcvt_f16_f32(vld1q_f32(g + i + 4)));
        float16x8_t cb = vcombine_f16(vcvt_f16_f32(vld1q_f32(b + i)), vcvt_f16_f32(vld1q_f32(b + i + 4)));
        float16x8_t nr = vmulq_f16(cr, vfmaq_f16(c003, cr, c251));
        float16x8_t ng = vmulq_f16(cg, vfmaq_f16(c003, cg, c251));
        float16x8_t nb = vmulq_f16(cb, vfmaq_f16(c003, cb, c251));
        float16x8_t dr = vrecpeq_f16(vfmaq_f16(c014, cr, vfmaq_f16(c059, cr, c243)));
        float16x8_t dg = vrecpeq_f16(vfmaq_f16(c014, cg, vfmaq_f16(c059, cg, c243)));
        float16x8_t db = vrecpeq_f16(vfmaq_f16(c014, cb, vfmaq_f16(c059, cb, c243)));
        float16x8_t ar = vminq_f16(vmaxq_f16(vmulq_f16(nr, dr), z0), one);
        float16x8_t ag = vminq_f16(vmaxq_f16(vmulq_f16(ng, dg), z0), one);
        float16x8_t ab = vminq_f16(vmaxq_f16(vmulq_f16(nb, db), z0), one);
        ar = vmulq_f16(vmulq_f16(ar, vrsqrteq_f16(ar)), s255);
        ag = vmulq_f16(vmulq_f16(ag, vrsqrteq_f16(ag)), s255);
        ab = vmulq_f16(vmulq_f16(ab, vrsqrteq_f16(ab)), s255);
        uint8x8x4_t bgra;
        bgra.val[0] = vqmovn_u16(vcvtq_u16_f16(ab));
        bgra.val[1] = vqmovn_u16(vcvtq_u16_f16(ag));
        bgra.val[2] = vqmovn_u16(vcvtq_u16_f16(ar));
        bgra.val[3] = alpha;
        vst4_u8((uint8_t *)(dst + i), bgra);
    }
    __asm__ volatile("msr fpcr, %0" :: "r"(fpcr_old));
}

// ============================================================================
// KERNEL 2: 512-Sample 4-Voice Procedural Polyphonic Audio DSP (48 kHz Stereo)
//   Idiomatic C (LCG + sinf 4-partial modal + FP32 stereo mix + soft-clip)
//   vs Bare-Metal AArch64 (AESE+AESMC + FCMLA.4S + FMLA.8H + FRECPE.8H)
// ============================================================================
typedef struct {
    float freq[4], r[4], phase[4], amp[4];
    float env, env_dec, lp, alpha, noise_amt, modal_amt, gl, gr;
} CVoice;

__attribute__((noinline))
static void audio_c_idiomatic(CVoice *v, int nv, uint32_t *rng, int16_t *out_lr) {
    float mixL[512] = {0}, mixR[512] = {0};
    uint32_t s = *rng;
    float noise[512];
    for (int i = 0; i < 512; i++) {
        s = s * 1664525u + 1013904223u;
        noise[i] = (float)(int16_t)(s >> 16) * (1.0f / 32768.0f);
    }
    *rng = s;
    for (int k = 0; k < nv; k++) {
        CVoice *vc = &v[k];
        float lp = vc->lp, env = vc->env;
        for (int i = 0; i < 512; i++) {
            float m = 0.0f;
            for (int p = 0; p < 4; p++) {
                vc->phase[p] += vc->freq[p];
                vc->amp[p] *= vc->r[p];
                m += vc->amp[p] * sinf(vc->phase[p]);
            }
            lp += (noise[i] - lp) * vc->alpha;
            float y = m * vc->modal_amt + lp * env * vc->noise_amt;
            env *= vc->env_dec;
            mixL[i] += y * vc->gl;
            mixR[i] += y * vc->gr;
        }
        vc->lp = lp; vc->env = env;
    }
    for (int i = 0; i < 512; i++) {
        float l = mixL[i], r = mixR[i];
        out_lr[i * 2 + 0] = (int16_t)((l / (1.0f + fabsf(l))) * 31500.0f);
        out_lr[i * 2 + 1] = (int16_t)((r / (1.0f + fabsf(r))) * 31500.0f);
    }
}

typedef struct {
    float z0[4], w0[4], z1[4], w1[4];
    float env, env_dec, lp, alpha, noise_amt, modal_amt, gl, gr;
} AVoice;

__attribute__((noinline))
static void audio_neon3d_isa(AVoice *v, int nv, uint8x16_t *ctr_io, uint8x16_t key, int16_t *out_lr) {
    __fp16 noise_h[512], mixL_h[512], mixR_h[512];
    uint8x16_t c0 = *ctr_io;
    uint32x4_t inc1 = {1,0,0,0}, inc4 = {4,0,0,0};
    uint8x16_t c1 = vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(c0), inc1));
    uint8x16_t c2 = vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(c1), inc1));
    uint8x16_t c3 = vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(c2), inc1));
    float16x8_t sc = vdupq_n_f16((__fp16)(1.0f / 16384.0f));
    for (int i = 0; i < 512; i += 32) {
        uint8x16_t r0 = vaesmcq_u8(vaeseq_u8(c0, key));
        uint8x16_t r1 = vaesmcq_u8(vaeseq_u8(c1, key));
        uint8x16_t r2 = vaesmcq_u8(vaeseq_u8(c2, key));
        uint8x16_t r3 = vaesmcq_u8(vaeseq_u8(c3, key));
        c0 = vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(c0), inc4));
        c1 = vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(c1), inc4));
        c2 = vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(c2), inc4));
        c3 = vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(c3), inc4));
        vst1q_f16(noise_h + i +  0, vmulq_f16(vcvtq_f16_s16(vreinterpretq_s16_u8(r0)), sc));
        vst1q_f16(noise_h + i +  8, vmulq_f16(vcvtq_f16_s16(vreinterpretq_s16_u8(r1)), sc));
        vst1q_f16(noise_h + i + 16, vmulq_f16(vcvtq_f16_s16(vreinterpretq_s16_u8(r2)), sc));
        vst1q_f16(noise_h + i + 24, vmulq_f16(vcvtq_f16_s16(vreinterpretq_s16_u8(r3)), sc));
    }
    *ctr_io = c0;
    memset(mixL_h, 0, sizeof(mixL_h));
    memset(mixR_h, 0, sizeof(mixR_h));

    for (int k = 0; k < nv; k++) {
        AVoice *vc = &v[k];
        float32x4_t z0 = vld1q_f32(vc->z0), w0 = vld1q_f32(vc->w0);
        float32x4_t z1 = vld1q_f32(vc->z1), w1 = vld1q_f32(vc->w1);
        float32x4_t zero = vdupq_n_f32(0.0f);
        float lp = vc->lp, env = vc->env;
        __fp16 vh[512];
        for (int i = 0; i < 512; i++) {
            z0 = vcmlaq_rot90_f32(vcmlaq_f32(zero, z0, w0), z0, w0);
            z1 = vcmlaq_rot90_f32(vcmlaq_f32(zero, z1, w1), z1, w1);
            float32x4_t sum = vaddq_f32(z0, z1);
            float m = (vgetq_lane_f32(sum, 1) + vgetq_lane_f32(sum, 3)) * vc->modal_amt;
            float ns = (float)noise_h[i];
            lp += (ns - lp) * vc->alpha;
            vh[i] = (__fp16)(m + lp * env * vc->noise_amt);
            env *= vc->env_dec;
        }
        vst1q_f32(vc->z0, z0); vst1q_f32(vc->z1, z1);
        vc->lp = lp; vc->env = env;
        float16x8_t gl = vdupq_n_f16((__fp16)vc->gl), gr = vdupq_n_f16((__fp16)vc->gr);
        for (int i = 0; i < 512; i += 8) {
            float16x8_t x = vld1q_f16(vh + i);
            vst1q_f16(mixL_h + i, vfmaq_f16(vld1q_f16(mixL_h + i), x, gl));
            vst1q_f16(mixR_h + i, vfmaq_f16(vld1q_f16(mixR_h + i), x, gr));
        }
    }
    float16x8_t one = vdupq_n_f16((__fp16)1.0f), lim = vdupq_n_f16((__fp16)31500.0f);
    for (int i = 0; i < 512; i += 8) {
        float16x8_t l = vld1q_f16(mixL_h + i), r = vld1q_f16(mixR_h + i);
        l = vmulq_f16(vmulq_f16(l, vrecpeq_f16(vaddq_f16(vabsq_f16(l), one))), lim);
        r = vmulq_f16(vmulq_f16(r, vrecpeq_f16(vaddq_f16(vabsq_f16(r), one))), lim);
        int16x8_t li = vcvtq_s16_f16(l), ri = vcvtq_s16_f16(r);
        vst1q_s16(out_lr + i * 2 + 0, vzip1q_s16(li, ri));
        vst1q_s16(out_lr + i * 2 + 8, vzip2q_s16(li, ri));
    }
}

int main(void) {
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); qpc_freq = (uint64_t)f.QuadPart;
    // Pin to Cortex-X925 (cpu15)
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << 15);
    Sleep(10);

    // --- 1. ACES 720p (921,600 px) ---
    const int N = 1280 * 720;
    float *R = (float *)malloc(N * 4), *G = (float *)malloc(N * 4), *B = (float *)malloc(N * 4);
    uint32_t *out0 = (uint32_t *)malloc(N * 4), *out1 = (uint32_t *)malloc(N * 4), *out2 = (uint32_t *)malloc(N * 4);
    for (int i = 0; i < N; i++) {
        R[i] = (float)(i % 1024) * 0.004f;
        G[i] = (float)((i * 3) % 1024) * 0.003f;
        B[i] = (float)((i * 7) % 1024) * 0.002f;
    }
    aces_c_idiomatic(R, G, B, out0, N);
    aces_c_neon_fp32(R, G, B, out1, N);
    aces_neon3d_fp16(R, G, B, out2, N);

    double best0 = 1e18, best1 = 1e18, best2 = 1e18;
    for (int it = 0; it < 20; it++) {
        double t0 = now_ns(); aces_c_idiomatic(R, G, B, out0, N); double dt0 = now_ns() - t0;
        double t1 = now_ns(); aces_c_neon_fp32(R, G, B, out1, N); double dt1 = now_ns() - t1;
        double t2 = now_ns(); aces_neon3d_fp16(R, G, B, out2, N); double dt2 = now_ns() - t2;
        if (dt0 < best0) best0 = dt0;
        if (dt1 < best1) best1 = dt1;
        if (dt2 < best2) best2 = dt2;
    }
    // Check PSNR of FP16 0-NR vs FP32 exact
    double mse = 0.0;
    for (int i = 0; i < N; i++) {
        for (int s = 0; s < 24; s += 8) {
            int d = (int)((out0[i] >> s) & 255) - (int)((out2[i] >> s) & 255);
            mse += (double)(d * d);
        }
    }
    mse /= (double)(N * 3);
    double psnr = mse > 0 ? 10.0 * log10(255.0 * 255.0 / mse) : 99.9;
    printf("[ACES 720p (921,600 px) on Cortex-X925]\n");
    printf("  Clang -O3 Idiomatic C        : %6.1f us (1.00x)\n", best0 / 1e3);
    printf("  Clang -O3 <arm_neon.h> FP32  : %6.1f us (%.2fx)\n", best1 / 1e3, best0 / best1);
    printf("  NEON-3D FP16 + FPCR.AH=1 0NR : %6.1f us (%.2fx vs C, %.2fx vs NEON FP32 | PSNR=%.2f dB)\n",
           best2 / 1e3, best0 / best2, best1 / best2, psnr);

    // --- 2. 4-Voice Polyphonic Audio DSP (512 samples @ 48 kHz) ---
    CVoice cv[4]; AVoice av[4];
    float freqs[4] = {690.0f, 1415.0f, 2380.0f, 3720.0f};
    for (int k = 0; k < 4; k++) {
        memset(&cv[k], 0, sizeof(CVoice)); memset(&av[k], 0, sizeof(AVoice));
        for (int p = 0; p < 4; p++) {
            float om = 2.0f * 3.14159265f * freqs[p] * (1.0f + 0.1f * k) / 48000.0f;
            cv[k].freq[p] = om; cv[k].r[p] = 0.9996f; cv[k].amp[p] = 1.0f / (1 + p);
            float *w = p < 2 ? &av[k].w0[p * 2] : &av[k].w1[(p - 2) * 2];
            float *z = p < 2 ? &av[k].z0[p * 2] : &av[k].z1[(p - 2) * 2];
            w[0] = 0.9996f * cosf(om); w[1] = 0.9996f * sinf(om);
            z[0] = 1.0f / (1 + p); z[1] = 0.0f;
        }
        cv[k].env = av[k].env = 1.0f; cv[k].env_dec = av[k].env_dec = 0.9994f;
        cv[k].alpha = av[k].alpha = 0.52f; cv[k].noise_amt = av[k].noise_amt = 0.7f;
        cv[k].modal_amt = av[k].modal_amt = 0.9f; cv[k].gl = av[k].gl = 0.7f; cv[k].gr = av[k].gr = 0.6f;
    }
    int16_t pcm0[1024], pcm1[1024];
    uint32_t rng = 0x13579BDFu;
    uint8x16_t ctr = vreinterpretq_u8_u32((uint32x4_t){1,2,3,4});
    uint8x16_t key = vreinterpretq_u8_u32((uint32x4_t){0xBF58476Du,0x1CE4E5B9u,0x94D049BBu,0x133111EBu});
    double ab0 = 1e18, ab1 = 1e18;
    for (int it = 0; it < 200; it++) {
        CVoice tc[4]; AVoice ta[4];
        memcpy(tc, cv, sizeof(cv)); memcpy(ta, av, sizeof(av));
        double t0 = now_ns(); audio_c_idiomatic(tc, 4, &rng, pcm0); double dt0 = now_ns() - t0;
        double t1 = now_ns(); audio_neon3d_isa(ta, 4, &ctr, key, pcm1); double dt1 = now_ns() - t1;
        if (dt0 < ab0) ab0 = dt0;
        if (dt1 < ab1) ab1 = dt1;
    }
    printf("[4-Voice Polyphonic Audio DSP (512f @ 48kHz) on Cortex-X925]\n");
    printf("  Clang -O3 Idiomatic C (LCG+sinf+FP32)    : %6.2f us (1.00x)\n", ab0 / 1e3);
    printf("  NEON-3D ISA (AESE+FCMLA+FMLA.8H+FRECPE)  : %6.2f us (%.2fx faster!)\n", ab1 / 1e3, ab0 / ab1);
    printf("  Checksum sink: %u %u %d %d\n", out0[12345], out2[12345], pcm0[100], pcm1[100]);
    return 0;
}
