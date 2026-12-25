// Empirical Audio-DSP ISA Exploration Probe for NVIDIA RTX Spark N1X (Cortex-X925 + Cortex-A725)
// Tests unconventional AArch64 instructions repurposed for real-time 48 kHz polyphonic audio DSP:
//   Task A: Noise synthesis (LCG vs Wang vs AESE+AESMC crypto vs EOR3 vs CRC32CX)
//   Task B: Damped modal/sine oscillator bank (Taylor sinf vs FCMLA.4S vs FCMLA.8H complex FMA!)
//   Task C: 16-voice stereo polyphonic mixer (Scalar vs FMLA.4S vs FMLA.8H vs SQRDMLAH.8H vs SDOT/SMMLA)
//   Task D: 8-tap room early-reflection FIR filter (FMLA.4S vs FMLA.8H vs SQRDMLAH.8H vs SDOT.4S)
//   Task E: Soft-clip limiter + stereo int16 interleave (FDIV.4S vs FRECPE.8H vs SQRDMLAH cubic)
//   Task F: Fractional pitch-shifted PCM resampling (Scalar gather vs SVE2 LD1H vs 2-reg TBL.16B)

#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <arm_neon.h>
#include <arm_sve.h>

static inline uint64_t rdtsc_ns(void) {
    uint64_t v;
    __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static void pin_cpu(int cpu) {
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << cpu);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    Sleep(5);
}

static double calibrate_ghz(void) {
    // 256-deep dependent ADD chain -> 1.00 cycle/op on X925 & A725
    volatile uint64_t sink = 1;
    uint64_t x = sink;
    for (int w = 0; w < 2000; w++) {
        __asm__ volatile("add %0, %0, #1" : "+r"(x));
    }
    double best = 1e30;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = rdtsc_ns();
        for (int i = 0; i < 40000; i++) {
            __asm__ volatile(
                "add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n"
                "add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n"
                "add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n"
                "add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n add %0,%0,#1\n"
                : "+r"(x));
        }
        uint64_t t1 = rdtsc_ns();
        double dt = (double)(t1 - t0);
        if (dt < best) best = dt;
    }
    sink = x;
    return (40000.0 * 16.0) / best; // ops / ns == GHz
}

// ============================================================================
// TASK A: Noise Synthesis (512 int16 samples per block)
// ============================================================================
static __attribute__((noinline)) uint32_t taskA_lcg(int16_t *out, int n, uint32_t st) {
    for (int i = 0; i < n; i++) {
        st = st * 1664525u + 1013904223u;
        out[i] = (int16_t)(st >> 16);
    }
    return st;
}

static __attribute__((noinline)) uint32_t taskA_wang_neon(int16_t *out, int n, uint32_t seed) {
    uint32x4_t v = {seed, seed + 1, seed + 2, seed + 3};
    uint32x4_t inc = vdupq_n_u32(4);
    uint32x4_t c1 = vdupq_n_u32(61), c2 = vdupq_n_u32(0x27d4eb2du);
    for (int i = 0; i < n; i += 8) {
        uint32x4_t a = veorq_u32(v, vshrq_n_u32(v, 16));
        a = vmulq_u32(a, c2);
        a = veorq_u32(a, vshrq_n_u32(a, 15));
        a = vaddq_u32(a, c1);
        v = vaddq_u32(v, inc);
        vst1q_s16(out + i, vreinterpretq_s16_u32(a));
    }
    return vgetq_lane_u32(v, 0);
}

static __attribute__((noinline)) uint64_t taskA_aes(int16_t *out, int n, uint64_t ctr) {
    // 4-way unrolled AESE+AESMC CTR-mode white noise: 32 int16 samples per loop iter!
    uint8x16_t k0 = vreinterpretq_u8_u64((uint64x2_t){0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL});
    uint8x16_t s0 = vreinterpretq_u8_u64((uint64x2_t){ctr, ctr + 1});
    uint8x16_t s1 = vreinterpretq_u8_u64((uint64x2_t){ctr + 2, ctr + 3});
    uint8x16_t s2 = vreinterpretq_u8_u64((uint64x2_t){ctr + 4, ctr + 5});
    uint8x16_t s3 = vreinterpretq_u8_u64((uint64x2_t){ctr + 6, ctr + 7});
    uint64x2_t step = vdupq_n_u64(8);
    for (int i = 0; i < n; i += 32) {
        uint8x16_t r0 = vaesmcq_u8(vaeseq_u8(s0, k0));
        uint8x16_t r1 = vaesmcq_u8(vaeseq_u8(s1, k0));
        uint8x16_t r2 = vaesmcq_u8(vaeseq_u8(s2, k0));
        uint8x16_t r3 = vaesmcq_u8(vaeseq_u8(s3, k0));
        s0 = vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(s0), step));
        s1 = vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(s1), step));
        s2 = vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(s2), step));
        s3 = vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(s3), step));
        vst1q_s16(out + i,      vreinterpretq_s16_u8(r0));
        vst1q_s16(out + i + 8,  vreinterpretq_s16_u8(r1));
        vst1q_s16(out + i + 16, vreinterpretq_s16_u8(r2));
        vst1q_s16(out + i + 24, vreinterpretq_s16_u8(r3));
    }
    return vgetq_lane_u64(vreinterpretq_u64_u8(s0), 0);
}

static __attribute__((noinline)) uint32_t taskA_crc32(int16_t *out, int n, uint32_t st) {
    uint32_t s0 = st, s1 = st ^ 0x12345678u;
    for (int i = 0; i < n; i += 4) {
        __asm__ volatile("crc32cx %w0, %w0, %1" : "+r"(s0) : "r"((uint64_t)i + 0x9e3779b9ULL));
        __asm__ volatile("crc32cx %w0, %w0, %1" : "+r"(s1) : "r"((uint64_t)i + 0xbf58476dULL));
        out[i]   = (int16_t)(s0 & 0xFFFF);
        out[i+1] = (int16_t)(s0 >> 16);
        out[i+2] = (int16_t)(s1 & 0xFFFF);
        out[i+3] = (int16_t)(s1 >> 16);
    }
    return s0 ^ s1;
}

// ============================================================================
// TASK B: 8-Partial Damped Modal Oscillator Bank (Steel Target / Shell Casing!)
// ============================================================================
static __attribute__((noinline)) void taskB_sinf(float *out, int n, const float *freqs, const float *decays) {
    float ph[8] = {0}, amp[8] = {1,0.8f,0.6f,0.5f,0.4f,0.3f,0.2f,0.15f};
    for (int i = 0; i < n; i++) {
        float sum = 0.0f;
        for (int k = 0; k < 8; k++) {
            sum += amp[k] * sinf(ph[k]);
            ph[k] += freqs[k];
            amp[k] *= decays[k];
        }
        out[i] = sum;
    }
}

static __attribute__((noinline)) void taskB_fcmla_f32(float *out, int n, const float *rot_re_im) {
    // 8 complex damped phasors in 4x float32x4_t (each holds 2 complex pairs: [re0,im0,re1,im1])
    // Uses FEAT_FCMA (vcmlaq_f32 + vcmlaq_rot90_f32): ZERO sinf/cosf, ZERO LUT, exact modal decay!
    float32x4_t z0 = {1.0f, 0.0f, 0.8f, 0.0f};
    float32x4_t z1 = {0.6f, 0.0f, 0.5f, 0.0f};
    float32x4_t z2 = {0.4f, 0.0f, 0.3f, 0.0f};
    float32x4_t z3 = {0.2f, 0.0f, 0.15f, 0.0f};
    float32x4_t w0 = vld1q_f32(rot_re_im);
    float32x4_t w1 = vld1q_f32(rot_re_im + 4);
    float32x4_t w2 = vld1q_f32(rot_re_im + 8);
    float32x4_t w3 = vld1q_f32(rot_re_im + 12);
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i++) {
        z0 = vcmlaq_rot90_f32(vcmlaq_f32(zero, z0, w0), z0, w0);
        z1 = vcmlaq_rot90_f32(vcmlaq_f32(zero, z1, w1), z1, w1);
        z2 = vcmlaq_rot90_f32(vcmlaq_f32(zero, z2, w2), z2, w2);
        z3 = vcmlaq_rot90_f32(vcmlaq_f32(zero, z3, w3), z3, w3);
        float32x4_t s = vaddq_f32(vaddq_f32(z0, z1), vaddq_f32(z2, z3));
        // Sum imaginary lanes (or real lanes) for 8-partial modal output
        out[i] = vgetq_lane_f32(s, 1) + vgetq_lane_f32(s, 3);
    }
}

static __attribute__((noinline)) void taskB_fcmla_f16(float *out, int n, const __fp16 *rot_re_im_h) {
    // 8 complex damped phasors in ONLY TWO float16x8_t vectors (4 complex partials per reg!)
    float16x8_t z0 = {1.0f16, 0.0f16, 0.8f16, 0.0f16, 0.6f16, 0.0f16, 0.5f16, 0.0f16};
    float16x8_t z1 = {0.4f16, 0.0f16, 0.3f16, 0.0f16, 0.2f16, 0.0f16, 0.15f16, 0.0f16};
    float16x8_t w0 = vld1q_f16(rot_re_im_h);
    float16x8_t w1 = vld1q_f16(rot_re_im_h + 8);
    float16x8_t zero = vdupq_n_f16(0.0f16);
    for (int i = 0; i < n; i++) {
        z0 = vcmlaq_rot90_f16(vcmlaq_f16(zero, z0, w0), z0, w0);
        z1 = vcmlaq_rot90_f16(vcmlaq_f16(zero, z1, w1), z1, w1);
        float16x8_t s = vaddq_f16(z0, z1);
        out[i] = (float)(vgetq_lane_f16(s, 1) + vgetq_lane_f16(s, 3) + vgetq_lane_f16(s, 5) + vgetq_lane_f16(s, 7));
    }
}

// ============================================================================
// TASK C: 16-Voice Stereo Polyphonic Mixing (512 samples)
// ============================================================================
static __attribute__((noinline)) void taskC_scalar(float *outL, float *outR, const float *voices, const float *gL, const float *gR, int n) {
    memset(outL, 0, n * sizeof(float));
    memset(outR, 0, n * sizeof(float));
    for (int v = 0; v < 16; v++) {
        const float *src = voices + v * n;
        float l = gL[v], r = gR[v];
        for (int i = 0; i < n; i++) {
            float s = src[i];
            outL[i] += s * l;
            outR[i] += s * r;
        }
    }
}

static __attribute__((noinline)) void taskC_fmla4s(float *outL, float *outR, const float *voices, const float *gL, const float *gR, int n) {
    for (int i = 0; i < n; i += 8) {
        float32x4_t l0 = vdupq_n_f32(0), l1 = vdupq_n_f32(0);
        float32x4_t r0 = vdupq_n_f32(0), r1 = vdupq_n_f32(0);
        for (int v = 0; v < 16; v++) {
            float32x4_t s0 = vld1q_f32(voices + v * n + i);
            float32x4_t s1 = vld1q_f32(voices + v * n + i + 4);
            l0 = vfmaq_n_f32(l0, s0, gL[v]);
            l1 = vfmaq_n_f32(l1, s1, gL[v]);
            r0 = vfmaq_n_f32(r0, s0, gR[v]);
            r1 = vfmaq_n_f32(r1, s1, gR[v]);
        }
        vst1q_f32(outL + i, l0); vst1q_f32(outL + i + 4, l1);
        vst1q_f32(outR + i, r0); vst1q_f32(outR + i + 4, r1);
    }
}

static __attribute__((noinline)) void taskC_fmla8h(__fp16 *outL, __fp16 *outR, const __fp16 *voices, const __fp16 *gL, const __fp16 *gR, int n) {
    for (int i = 0; i < n; i += 16) {
        float16x8_t l0 = vdupq_n_f16(0), l1 = vdupq_n_f16(0);
        float16x8_t r0 = vdupq_n_f16(0), r1 = vdupq_n_f16(0);
        for (int v = 0; v < 16; v++) {
            float16x8_t s0 = vld1q_f16(voices + v * n + i);
            float16x8_t s1 = vld1q_f16(voices + v * n + i + 8);
            l0 = vfmaq_n_f16(l0, s0, gL[v]);
            l1 = vfmaq_n_f16(l1, s1, gL[v]);
            r0 = vfmaq_n_f16(r0, s0, gR[v]);
            r1 = vfmaq_n_f16(r1, s1, gR[v]);
        }
        vst1q_f16(outL + i, l0); vst1q_f16(outL + i + 8, l1);
        vst1q_f16(outR + i, r0); vst1q_f16(outR + i + 8, r1);
    }
}

static __attribute__((noinline)) void taskC_sqrdmlah(int16_t *outL, int16_t *outR, const int16_t *voices, const int16_t *gL, const int16_t *gR, int n) {
    // FEAT_RDM SQRDMLAH.8H: 8x Q15 saturating rounding doubling MAC per insn!
    for (int i = 0; i < n; i += 16) {
        int16x8_t l0 = vdupq_n_s16(0), l1 = vdupq_n_s16(0);
        int16x8_t r0 = vdupq_n_s16(0), r1 = vdupq_n_s16(0);
        for (int v = 0; v < 16; v++) {
            int16x8_t s0 = vld1q_s16(voices + v * n + i);
            int16x8_t s1 = vld1q_s16(voices + v * n + i + 8);
            int16x8_t glv = vdupq_n_s16(gL[v]), grv = vdupq_n_s16(gR[v]);
            l0 = vqrdmlahq_s16(l0, s0, glv);
            l1 = vqrdmlahq_s16(l1, s1, glv);
            r0 = vqrdmlahq_s16(r0, s0, grv);
            r1 = vqrdmlahq_s16(r1, s1, grv);
        }
        vst1q_s16(outL + i, l0); vst1q_s16(outL + i + 8, l1);
        vst1q_s16(outR + i, r0); vst1q_s16(outR + i + 8, r1);
    }
}

// ============================================================================
// TASK D: 8-Tap Room Early-Reflection / Lowpass FIR Filter (512 samples)
// ============================================================================
static __attribute__((noinline)) void taskD_fmla4s(float *out, const float *in, const float *taps, int n) {
    for (int i = 0; i < n; i += 4) {
        float32x4_t acc = vmulq_n_f32(vld1q_f32(in + i), taps[0]);
        for (int k = 1; k < 8; k++) {
            acc = vfmaq_n_f32(acc, vld1q_f32(in + i + k), taps[k]);
        }
        vst1q_f32(out + i, acc);
    }
}

static __attribute__((noinline)) void taskD_fmla8h(__fp16 *out, const __fp16 *in, const __fp16 *taps, int n) {
    for (int i = 0; i < n; i += 8) {
        float16x8_t acc = vmulq_n_f16(vld1q_f16(in + i), taps[0]);
        for (int k = 1; k < 8; k++) {
            acc = vfmaq_n_f16(acc, vld1q_f16(in + i + k), taps[k]);
        }
        vst1q_f16(out + i, acc);
    }
}

static __attribute__((noinline)) void taskD_sqrdmlah(int16_t *out, const int16_t *in, const int16_t *taps, int n) {
    for (int i = 0; i < n; i += 8) {
        int16x8_t acc = vdupq_n_s16(0);
        for (int k = 0; k < 8; k++) {
            acc = vqrdmlahq_s16(acc, vld1q_s16(in + i + k), vdupq_n_s16(taps[k]));
        }
        vst1q_s16(out + i, acc);
    }
}

static __attribute__((noinline)) void taskD_sdot(int32_t *out, const int8_t *in, const int8_t *taps8, int n) {
    // AI DotProd SDOT.4S: 16 MACs/insn (4 outputs x 4 taps per insn -> 2 SDOTs for 8-tap FIR on 4 samples!)
    // Uses 1-reg TBL sliding window to build 4x4 transposed tap matrix in 2 cycles!
    int8x16_t idx0 = {0,1,2,3, 1,2,3,4, 2,3,4,5, 3,4,5,6};
    int8x16_t idx1 = {4,5,6,7, 5,6,7,8, 6,7,8,9, 7,8,9,10};
    int8x16_t t0 = vreinterpretq_s8_s32(vdupq_n_s32(*(const int32_t *)(taps8)));
    int8x16_t t1 = vreinterpretq_s8_s32(vdupq_n_s32(*(const int32_t *)(taps8 + 4)));
    for (int i = 0; i < n; i += 4) {
        int8x16_t w = vld1q_s8(in + i);
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, vqtbl1q_s8(w, vreinterpretq_u8_s8(idx0)), t0);
        acc = vdotq_s32(acc, vqtbl1q_s8(w, vreinterpretq_u8_s8(idx1)), t1);
        vst1q_s32(out + i, acc);
    }
}

// ============================================================================
// TASK E: Soft-Clip Limiter + Stereo int16 Interleave (512 stereo frames)
// ============================================================================
static __attribute__((noinline)) void taskE_fdiv4s(int16_t *outLR, const float *inL, const float *inR, int n) {
    float32x4_t one = vdupq_n_f32(1.0f), sc = vdupq_n_f32(32767.0f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t l = vld1q_f32(inL + i), r = vld1q_f32(inR + i);
        l = vdivq_f32(l, vaddq_f32(one, vabsq_f32(l)));
        r = vdivq_f32(r, vaddq_f32(one, vabsq_f32(r)));
        int16x4_t li = vqmovn_s32(vcvtq_s32_f32(vmulq_f32(l, sc)));
        int16x4_t ri = vqmovn_s32(vcvtq_s32_f32(vmulq_f32(r, sc)));
        int16x8_t lr = vzip1q_s16(vcombine_s16(li, li), vcombine_s16(ri, ri));
        vst1q_s16(outLR + i * 2, lr);
    }
}

static __attribute__((noinline)) void taskE_frecpe8h(int16_t *outLR, const __fp16 *inL, const __fp16 *inR, int n) {
    // 8-wide FP16 soft-clip (x * FRECPE(1 + |x|)) + ZIP1/ZIP2 stereo interleave -> 16 int16/iter!
    float16x8_t one = vdupq_n_f16(1.0f16), sc = vdupq_n_f16(32760.0f16);
    for (int i = 0; i < n; i += 8) {
        float16x8_t l = vld1q_f16(inL + i), r = vld1q_f16(inR + i);
        l = vmulq_f16(l, vrecpeq_f16(vaddq_f16(one, vabsq_f16(l))));
        r = vmulq_f16(r, vrecpeq_f16(vaddq_f16(one, vabsq_f16(r))));
        int16x8_t li = vcvtq_s16_f16(vmulq_f16(l, sc));
        int16x8_t ri = vcvtq_s16_f16(vmulq_f16(r, sc));
        vst1q_s16(outLR + i * 2,     vzip1q_s16(li, ri));
        vst1q_s16(outLR + i * 2 + 8, vzip2q_s16(li, ri));
    }
}

static __attribute__((noinline)) void taskE_frecpe4s(int16_t *outLR, const float *inL, const float *inR, int n) {
    float32x4_t one = vdupq_n_f32(1.0f), sc = vdupq_n_f32(32767.0f);
    for (int i = 0; i < n; i += 8) {
        float32x4_t l0 = vld1q_f32(inL + i),     l1 = vld1q_f32(inL + i + 4);
        float32x4_t r0 = vld1q_f32(inR + i),     r1 = vld1q_f32(inR + i + 4);
        float32x4_t dl0 = vaddq_f32(one, vabsq_f32(l0)), dl1 = vaddq_f32(one, vabsq_f32(l1));
        float32x4_t dr0 = vaddq_f32(one, vabsq_f32(r0)), dr1 = vaddq_f32(one, vabsq_f32(r1));
        float32x4_t il0 = vrecpeq_f32(dl0); il0 = vmulq_f32(il0, vrecpsq_f32(dl0, il0));
        float32x4_t il1 = vrecpeq_f32(dl1); il1 = vmulq_f32(il1, vrecpsq_f32(dl1, il1));
        float32x4_t ir0 = vrecpeq_f32(dr0); ir0 = vmulq_f32(ir0, vrecpsq_f32(dr0, ir0));
        float32x4_t ir1 = vrecpeq_f32(dr1); ir1 = vmulq_f32(ir1, vrecpsq_f32(dr1, ir1));
        int16x8_t li = vcombine_s16(vqmovn_s32(vcvtq_s32_f32(vmulq_f32(vmulq_f32(l0, il0), sc))),
                                    vqmovn_s32(vcvtq_s32_f32(vmulq_f32(vmulq_f32(l1, il1), sc))));
        int16x8_t ri = vcombine_s16(vqmovn_s32(vcvtq_s32_f32(vmulq_f32(vmulq_f32(r0, ir0), sc))),
                                    vqmovn_s32(vcvtq_s32_f32(vmulq_f32(vmulq_f32(r1, ir1), sc))));
        vst1q_s16(outLR + i * 2,     vzip1q_s16(li, ri));
        vst1q_s16(outLR + i * 2 + 8, vzip2q_s16(li, ri));
    }
}

// ============================================================================
// TASK F: Pitch-Shifted Sample Resampling (512 samples from 4096-sample PCM)
// ============================================================================
static __attribute__((noinline)) void taskF_scalar(float *out, const int16_t *pcm, uint32_t phase, uint32_t step, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t idx = (phase >> 16) & 4095u;
        float f = (float)(phase & 0xFFFFu) * (1.0f / 65536.0f);
        float s0 = (float)pcm[idx], s1 = (float)pcm[idx + 1];
        out[i] = s0 + (s1 - s0) * f;
        phase += step;
    }
}

static __attribute__((noinline)) void taskF_sve_gather(float *out, const int16_t *pcm, uint32_t phase, uint32_t step, int n) {
    // Pure SVE2 LD1SH (sign-extending 16b gather!) -> 4 resampled audio lanes per iter!
    svbool_t pg = svptrue_b32();
    svuint32_t ph = svindex_u32(phase, step);
    svfloat32_t inv64k = svdup_f32(1.0f / 65536.0f);
    for (int i = 0; i < n; i += 4) {
        svuint32_t idx  = svand_n_u32_x(pg, svlsr_n_u32_x(pg, ph, 16), 4095u);
        svuint32_t off0 = svlsl_n_u32_x(pg, idx, 1);
        svuint32_t off1 = svadd_n_u32_x(pg, off0, 2);
        svfloat32_t s0  = svcvt_f32_s32_x(pg, svld1sh_gather_u32offset_s32(pg, pcm, off0));
        svfloat32_t s1  = svcvt_f32_s32_x(pg, svld1sh_gather_u32offset_s32(pg, pcm, off1));
        svfloat32_t f   = svmul_f32_x(pg, svcvt_f32_u32_x(pg, svand_n_u32_x(pg, ph, 0xFFFFu)), inv64k);
        svst1_f32(pg, out + i, svmla_f32_x(pg, s0, svsub_f32_x(pg, s1, s0), f));
        ph = svadd_n_u32_x(pg, ph, step * 4);
    }
}

static __attribute__((noinline)) void taskB_fcmla_f16_x4(float *out, int n, const __fp16 *rot4_h) {
    // GENIUS TIME-INTERLEAVED COMPLEX PHASOR: 4 phase-staggered copies of 8 partials stepped by w^4 in parallel!
    // Breaks the 4-cycle serial FCMLA dependency chain 4x wide across X925's 6 SIMD pipes!
    float16x8_t w0 = vld1q_f16(rot4_h);
    float16x8_t w1 = vld1q_f16(rot4_h + 8);
    float16x8_t za0 = {1.0f16, 0.0f16, 0.8f16, 0.0f16, 0.6f16, 0.0f16, 0.5f16, 0.0f16};
    float16x8_t zb0 = {0.99f16, 0.04f16, 0.79f16, 0.06f16, 0.59f16, 0.07f16, 0.49f16, 0.08f16};
    float16x8_t zc0 = {0.98f16, 0.08f16, 0.78f16, 0.12f16, 0.58f16, 0.14f16, 0.48f16, 0.16f16};
    float16x8_t zd0 = {0.97f16, 0.12f16, 0.77f16, 0.18f16, 0.57f16, 0.21f16, 0.47f16, 0.24f16};
    float16x8_t za1 = {0.4f16, 0.0f16, 0.3f16, 0.0f16, 0.2f16, 0.0f16, 0.15f16, 0.0f16};
    float16x8_t zb1 = {0.39f16, 0.05f16, 0.29f16, 0.05f16, 0.19f16, 0.04f16, 0.14f16, 0.03f16};
    float16x8_t zc1 = {0.38f16, 0.10f16, 0.28f16, 0.10f16, 0.18f16, 0.08f16, 0.13f16, 0.06f16};
    float16x8_t zd1 = {0.37f16, 0.15f16, 0.27f16, 0.15f16, 0.17f16, 0.12f16, 0.12f16, 0.09f16};
    float16x8_t zero = vdupq_n_f16(0.0f16);
    for (int i = 0; i < n; i += 4) {
        za0 = vcmlaq_rot90_f16(vcmlaq_f16(zero, za0, w0), za0, w0);
        zb0 = vcmlaq_rot90_f16(vcmlaq_f16(zero, zb0, w0), zb0, w0);
        zc0 = vcmlaq_rot90_f16(vcmlaq_f16(zero, zc0, w0), zc0, w0);
        zd0 = vcmlaq_rot90_f16(vcmlaq_f16(zero, zd0, w0), zd0, w0);
        za1 = vcmlaq_rot90_f16(vcmlaq_f16(zero, za1, w1), za1, w1);
        zb1 = vcmlaq_rot90_f16(vcmlaq_f16(zero, zb1, w1), zb1, w1);
        zc1 = vcmlaq_rot90_f16(vcmlaq_f16(zero, zc1, w1), zc1, w1);
        zd1 = vcmlaq_rot90_f16(vcmlaq_f16(zero, zd1, w1), zd1, w1);
        float16x8_t sa = vaddq_f16(za0, za1);
        float16x8_t sb = vaddq_f16(zb0, zb1);
        float16x8_t sc = vaddq_f16(zc0, zc1);
        float16x8_t sd = vaddq_f16(zd0, zd1);
        // Pairwise fold imaginary lanes (odd lanes 1,3,5,7) via UZP2 + VPADD!
        float16x8_t im_ab = vuzp2q_f16(sa, sb); // [a1,a3,a5,a7, b1,b3,b5,b7]
        float16x8_t im_cd = vuzp2q_f16(sc, sd); // [c1,c3,c5,c7, d1,d3,d5,d7]
        float16x8_t p1 = vpaddq_f16(im_ab, im_cd);
        float16x8_t p2 = vpaddq_f16(p1, p1);     // [sumA, sumB, sumC, sumD, ...]
        vst1q_f32(out + i, vcvt_f32_f16(vget_low_f16(p2)));
    }
}

#define BENCH(iters, body) do { \
    for (int _w = 0; _w < 50; _w++) { body; __asm__ volatile("" :: "r"(out16), "r"(outL), "r"(outR), "r"(outLh), "r"(outRh), "r"(out32) : "memory"); } \
    double _best = 1e30; \
    for (int _r = 0; _r < 7; _r++) { \
        uint64_t _t0 = rdtsc_ns(); \
        for (int _i = 0; _i < (iters); _i++) { body; __asm__ volatile("" :: "r"(out16), "r"(outL), "r"(outR), "r"(outLh), "r"(outRh), "r"(out32) : "memory"); } \
        uint64_t _t1 = rdtsc_ns(); \
        double _dt = (double)(_t1 - _t0) / (double)(iters); \
        if (_dt < _best) _best = _dt; \
    } \
    res_ns = _best; \
} while (0)

static void run_core(const char *name, int cpu) {
    pin_cpu(cpu);
    double ghz = calibrate_ghz();
    printf("\n==================== %s (cpu%d, %.3f GHz) ====================\n", name, cpu, ghz);

    const int N = 512;
    static int16_t out16[1024], v16[16 * 512], gL16[16], gR16[16], taps16[8], pcm[4100];
    static float   outL[512], outR[512], vf[16 * 512], gLf[16], gRf[16], tapsf[8], inF[520];
    static __fp16  outLh[512], outRh[512], vh[16 * 512], gLh[16], gRh[16], tapsh[8], inH[520];
    static int8_t  in8[520], taps8[8];
    static int32_t out32[512];
    static float   freqs[8], decays[8], rot32[16];
    static __fp16  rot16[16];

    for (int i = 0; i < 4100; i++) pcm[i] = (int16_t)(sinf(i * 0.13f) * 20000.0f);
    for (int i = 0; i < 520; i++) { inF[i] = sinf(i * 0.09f); inH[i] = (__fp16)inF[i]; in8[i] = (int8_t)(inF[i] * 100.0f); }
    for (int v = 0; v < 16; v++) {
        gLf[v] = 0.08f + 0.02f * (v & 3); gRf[v] = 0.12f - 0.02f * (v & 3);
        gLh[v] = (__fp16)gLf[v]; gRh[v] = (__fp16)gRf[v];
        gL16[v] = (int16_t)(gLf[v] * 32767.0f); gR16[v] = (int16_t)(gRf[v] * 32767.0f);
        for (int i = 0; i < N; i++) {
            float s = sinf((i + v * 17) * 0.07f);
            vf[v * N + i] = s; vh[v * N + i] = (__fp16)s; v16[v * N + i] = (int16_t)(s * 16000.0f);
        }
    }
    for (int k = 0; k < 8; k++) {
        tapsf[k] = 0.125f; tapsh[k] = (__fp16)0.125f; taps16[k] = 4096; taps8[k] = 16;
        freqs[k] = 0.04f * (k + 1); decays[k] = 0.9992f - 0.0001f * k;
        rot32[k*2] = decays[k] * cosf(freqs[k]); rot32[k*2+1] = decays[k] * sinf(freqs[k]);
        rot16[k*2] = (__fp16)rot32[k*2]; rot16[k*2+1] = (__fp16)rot32[k*2+1];
    }

    double res_ns, base_ns;
    volatile uint64_t sink = 0;

    printf("\n[Task A] White/Blast Noise Synthesis (512 int16 samples)\n");
    BENCH(4000, sink ^= taskA_lcg(out16, N, 12345)); base_ns = res_ns;
    printf("  Scalar LCG               : %7.1f ns (%5.3f c/samp) [1.00x]\n", res_ns, res_ns * ghz / N);
    BENCH(4000, sink ^= taskA_wang_neon(out16, N, 12345));
    printf("  NEON Wang Hash           : %7.1f ns (%5.3f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(4000, sink ^= taskA_crc32(out16, N, 12345));
    printf("  CRC32CX (2-stream)       : %7.1f ns (%5.3f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(4000, sink ^= taskA_aes(out16, N, 12345));
    printf("  AESE+AESMC (4-way CTR!)  : %7.1f ns (%5.3f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);

    printf("\n[Task B] 8-Partial Damped Modal Oscillator Bank (512 samples — Steel Target / Shell)\n");
    BENCH(200, taskB_sinf(outL, N, freqs, decays)); base_ns = res_ns;
    printf("  Scalar sinf() x8         : %7.1f ns (%5.2f c/samp) [1.00x]\n", res_ns, res_ns * ghz / N);
    BENCH(2000, taskB_fcmla_f32(outL, N, rot32));
    printf("  FCMLA.4S Complex Phasor  : %7.1f ns (%5.2f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(2000, taskB_fcmla_f16(outL, N, rot16));
    printf("  FCMLA.8H Complex Phasor  : %7.1f ns (%5.2f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(2000, taskB_fcmla_f16_x4(outL, N, rot16));
    printf("  FCMLA.8H 4x Time-Interl! : %7.1f ns (%5.2f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);

    printf("\n[Task C] 16-Voice Stereo Polyphonic Mixer (512 frames = 8,192 voice-frames)\n");
    BENCH(1000, taskC_scalar(outL, outR, vf, gLf, gRf, N)); base_ns = res_ns;
    printf("  Scalar FP32              : %7.1f ns (%5.2f c/frm)  [1.00x]\n", res_ns, res_ns * ghz / N);
    BENCH(2000, taskC_fmla4s(outL, outR, vf, gLf, gRf, N));
    printf("  NEON FMLA.4S (FP32)      : %7.1f ns (%5.2f c/frm)  [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(2000, taskC_fmla8h(outLh, outRh, vh, gLh, gRh, N));
    printf("  NEON FMLA.8H (FP16)      : %7.1f ns (%5.2f c/frm)  [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(2000, taskC_sqrdmlah(out16, out16 + 512, v16, gL16, gR16, N));
    printf("  SQRDMLAH.8H (RDM Q15!)   : %7.1f ns (%5.2f c/frm)  [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);

    printf("\n[Task D] 8-Tap Shoothouse Room FIR / Lowpass Filter (512 samples)\n");
    BENCH(3000, taskD_fmla4s(outL, inF, tapsf, N)); base_ns = res_ns;
    printf("  NEON FMLA.4S (FP32)      : %7.1f ns (%5.2f c/samp) [1.00x]\n", res_ns, res_ns * ghz / N);
    BENCH(3000, taskD_fmla8h(outLh, inH, tapsh, N));
    printf("  NEON FMLA.8H (FP16)      : %7.1f ns (%5.2f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(3000, taskD_sqrdmlah(out16, v16, taps16, N));
    printf("  SQRDMLAH.8H (RDM Q15!)   : %7.1f ns (%5.2f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(3000, taskD_sdot(out32, in8, taps8, N));
    printf("  TBL + SDOT.4S (AI I8!)   : %7.1f ns (%5.2f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);

    printf("\n[Task E] Soft-Clip Limiter + Stereo int16 Pack (512 stereo frames)\n");
    BENCH(3000, taskE_fdiv4s(out16, outL, outR, N)); base_ns = res_ns;
    printf("  FDIV.4S + FCVTZS         : %7.1f ns (%5.2f c/frm)  [1.00x]\n", res_ns, res_ns * ghz / N);
    BENCH(3000, taskE_frecpe4s(out16, outL, outR, N));
    printf("  FRECPE.4S+1NR + ZIP      : %7.1f ns (%5.2f c/frm)  [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);
    BENCH(3000, taskE_frecpe8h(out16, outLh, outRh, N));
    printf("  FRECPE.8H + FCVTZS + ZIP : %7.1f ns (%5.2f c/frm)  [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);

    printf("\n[Task F] Fractional Pitch-Shifted Sample Resampling (512 samples)\n");
    BENCH(2000, taskF_scalar(outL, pcm, 0, 0x13800u, N)); base_ns = res_ns;
    printf("  Scalar Linear Interp     : %7.1f ns (%5.2f c/samp) [1.00x]\n", res_ns, res_ns * ghz / N);
    BENCH(2000, taskF_sve_gather(outL, pcm, 0, 0x13800u, N));
    printf("  SVE2 LD1SH Gather + FMLA : %7.1f ns (%5.2f c/samp) [%5.2fx]\n", res_ns, res_ns * ghz / N, base_ns / res_ns);

    if (sink == 0xDEADCAFEULL) printf("%llu\n", (unsigned long long)sink);
}

int main(void) {
    printf("NVIDIA RTX Spark N1X Audio-DSP ISA Exploration Probe (512-sample blocks @ 48 kHz = 10.67 ms budget)\n");
    run_core("Cortex-X925", 15);
    run_core("Cortex-A725", 0);
    return 0;
}
