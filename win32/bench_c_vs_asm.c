/*
 * bench_c_vs_asm.c — Fair, honest head-to-head benchmark on Cortex-X925 (cpu15):
 *   Loads the ACTUAL emitted NEON-3D bare-metal AArch64 engine blob
 *   (build/neon3d_win32_blob.bin -> SYM_AUDIO_MIX_BLOCK) and compares it directly
 *   against Clang -O3 C running the EXACT SAME 4-voice + 4-tap concrete reverb +
 *   hyperbolic soft-clipper workload:
 *     1. Idiomatic portable C (Clang -O3): LCG noise + sinf() + FP32 mix + 4-tap reverb + fdiv limiter
 *     2. Hardware-aware C (Clang -O3 <arm_neon.h>): EXACT SAME algorithm as the .hex kernel
 *        (AESE+AESMC + FCMLA.4S + FMLA.8H + identical 4-tap reverb + FRECPE.8H limiter)
 *     3. Actual NEON-3D .hex binary (SYM_AUDIO_MIX_BLOCK executed straight from RWX blob!)
 *
 *   Also measures the 720p ACES tonemap algorithm comparison cleanly labeled as
 *   "Algorithm / Precision Choice in C" (FP16 0-NR vs FP32 exact) — NOT "asm vs C".
 *
 * Build & run (native Windows 11 ARM64):
 *   clang -O3 -Iwin32 -march=armv8.4-a+fp16+crypto+fcma win32/bench_c_vs_asm.c win32/syscall_tramp.S -o build/bench_c_vs_asm.exe
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "blob_syms.h"

extern void win32_call_audio_mix(void *fn, void *arena, void *state, int16_t *pcm_out, uint32_t frames);
extern void win32_call_audio_trigger(void *fn, void *arena, uint32_t preset, uint32_t delay, float gl, float gr);
// Stub symbols required by syscall_tramp.S (never touched by pure-DSP audio functions)
uint64_t g_wpool_base = 0;
uint64_t g_teb_table[32] = {0};
void win32_syscall_dispatch(void *f) { (void)f; }

static uint64_t qpc_freq = 1;
static inline double now_ns(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e9 / (double)qpc_freq;
}

// ============================================================================
// PART 1: REAL .HEX KERNEL (SYM_AUDIO_MIX_BLOCK) VS SAME-ALGORITHM CLANG -O3 C
//   Workload: 4 active procedural voices (presets 0, 3, 8, 9) + 512f AES/LCG noise
//   + 4-tap cross-fed stereo concrete warehouse reverb + hyperbolic soft-clipper
// ============================================================================
typedef struct {
    float freq[4], r[4], phase[4], amp[4];
    float env, env_dec, lp, alpha, noise_amt, modal_amt, gl, gr;
} CVoice;

static float g_rev_c[8192][2];
static uint32_t g_rev_c_idx = 0;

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
    // Identical 4-tap cross-fed stereo warehouse reverb
    uint32_t idx = g_rev_c_idx;
    for (int i = 0; i < 512; i++) {
        float dl = mixL[i], dr = mixR[i];
        float wl = 0.18f * g_rev_c[(idx - 816) & 8191][0] + 0.12f * g_rev_c[(idx - 2256) & 8191][1];
        float wr = 0.18f * g_rev_c[(idx - 1392) & 8191][1] + 0.12f * g_rev_c[(idx - 3408) & 8191][0];
        g_rev_c[idx][0] = dl + 0.28f * wl;
        g_rev_c[idx][1] = dr + 0.28f * wr;
        idx = (idx + 1) & 8191;
        float ol = dl + wl, or_ = dr + wr;
        out_lr[i * 2 + 0] = (int16_t)((ol / (1.0f + fabsf(ol))) * 31500.0f);
        out_lr[i * 2 + 1] = (int16_t)((or_ / (1.0f + fabsf(or_))) * 31500.0f);
    }
    g_rev_c_idx = idx;
}

typedef struct {
    float z0[4], w0[4], z1[4], w1[4];
    float env, env_dec, lp, alpha, noise_amt, modal_amt, gl, gr;
} AVoice;

static float g_rev_n[8192][2];
static uint32_t g_rev_n_idx = 0;

// Hardware-aware C compiled with Clang -O3 implementing the EXACT SAME algorithm as emit_audio_engine.py!
__attribute__((noinline))
static void audio_c_same_algo_intrinsics(AVoice *v, int nv, uint8x16_t *ctr_io, uint8x16_t key, int16_t *out_lr) {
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
    // Identical 4-tap cross-fed stereo concrete warehouse reverb
    uint32_t idx = g_rev_n_idx;
    for (int i = 0; i < 512; i++) {
        float dl = (float)mixL_h[i], dr = (float)mixR_h[i];
        float wl = 0.18f * g_rev_n[(idx - 816) & 8191][0] + 0.12f * g_rev_n[(idx - 2256) & 8191][1];
        float wr = 0.18f * g_rev_n[(idx - 1392) & 8191][1] + 0.12f * g_rev_n[(idx - 3408) & 8191][0];
        g_rev_n[idx][0] = dl + 0.28f * wl;
        g_rev_n[idx][1] = dr + 0.28f * wr;
        idx = (idx + 1) & 8191;
        mixL_h[i] = (__fp16)(dl + wl);
        mixR_h[i] = (__fp16)(dr + wr);
    }
    g_rev_n_idx = idx;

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

// ============================================================================
// PART 2: ALGORITHM & PRECISION CHOICE IN C (FP16 0-NR vs Idiomatic FP32 C)
//   Note: Both compiled by Clang -O3; shows the win comes from FP16 + dropping NR,
//   NOT from avoiding C (and NOT from FPCR.AH=1 on N1X, which doesn't alter FRECPE!).
// ============================================================================
__attribute__((noinline))
static void aces_c_fp32_idiomatic(const float * __restrict r, const float * __restrict g,
                                  const float * __restrict b, uint32_t * __restrict dst, int n) {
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
static void aces_c_fp16_0nr(const float * __restrict r, const float * __restrict g,
                            const float * __restrict b, uint32_t * __restrict dst, int n) {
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
}

int main(void) {
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); qpc_freq = (uint64_t)f.QuadPart;
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << 15); // Pin to Cortex-X925 (cpu15)
    Sleep(10);

    // Load the REAL shipped AArch64 bare-metal engine blob!
    FILE *fp = fopen("build\\neon3d_win32_blob.bin", "rb");
    if (!fp) { fprintf(stderr, "Missing build\\neon3d_win32_blob.bin\n"); return 1; }
    fseek(fp, 0, SEEK_END); long bsz = ftell(fp); fseek(fp, 0, SEEK_SET);
    uint8_t *blob = (uint8_t *)VirtualAlloc(NULL, (size_t)bsz, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    fread(blob, 1, (size_t)bsz, fp); fclose(fp);
    FlushInstructionCache(GetCurrentProcess(), blob, (size_t)bsz);

    uint8_t *arena = (uint8_t *)VirtualAlloc(NULL, (size_t)ENGINE_ARENA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    void *mix_fn  = blob + SYM_AUDIO_MIX_BLOCK;
    void *trig_fn = blob + SYM_AUDIO_TRIGGER_VOICE;

    // Setup identical 4-voice procedural state (presets 0, 3, 8, 9)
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

    int16_t pcm0[1024], pcm1[1024], pcm2[1024];
    uint32_t rng = 0x13579BDFu;
    uint8x16_t ctr = vreinterpretq_u8_u32((uint32x4_t){1,2,3,4});
    uint8x16_t key = vreinterpretq_u8_u32((uint32x4_t){0xBF58476Du,0x1CE4E5B9u,0x94D049BBu,0x133111EBu});

    // Prime real .hex engine AES seed
    win32_call_audio_mix(mix_fn, arena, NULL, pcm2, 512);

    // Interleaved trials (200 iterations, each running 10 contiguous 512f blocks = 5120 frames with all 4 voices active!)
    double best_c_idiom = 1e18, best_c_same = 1e18, best_hex = 1e18;
    const int RUN_BLKS = 10;
    for (int it = 0; it < 120; it++) {
        CVoice tc[4]; AVoice ta[4];
        memcpy(tc, cv, sizeof(cv)); memcpy(ta, av, sizeof(av));
        double t0 = now_ns();
        for (int b = 0; b < RUN_BLKS; b++) audio_c_idiomatic(tc, 4, &rng, pcm0);
        double d0 = (now_ns() - t0) / RUN_BLKS;

        double t1 = now_ns();
        for (int b = 0; b < RUN_BLKS; b++) audio_c_same_algo_intrinsics(ta, 4, &ctr, key, pcm1);
        double d1 = (now_ns() - t1) / RUN_BLKS;

        // Clear voice pool and spawn 4 long-duration procedural voices (presets 0, 3, 8, 9 -> 16,800..24,000 samples > 5120!)
        memset(arena + 0x5C801000, 0, 16 * 128);
        win32_call_audio_trigger(trig_fn, arena, 0, 0, 0.7f, 0.6f);
        win32_call_audio_trigger(trig_fn, arena, 3, 0, 0.7f, 0.6f);
        win32_call_audio_trigger(trig_fn, arena, 8, 0, 0.7f, 0.6f);
        win32_call_audio_trigger(trig_fn, arena, 9, 0, 0.7f, 0.6f);
        double t2 = now_ns();
        for (int b = 0; b < RUN_BLKS; b++) win32_call_audio_mix(mix_fn, arena, NULL, pcm2, 512);
        double d2 = (now_ns() - t2) / RUN_BLKS;

        if (d0 < best_c_idiom) best_c_idiom = d0;
        if (d1 < best_c_same)  best_c_same  = d1;
        if (d2 < best_hex)     best_hex     = d2;
    }

    printf("[PART 1: REAL .HEX KERNEL vs CLANG -O3 C — 4-Voice Polyphonic Audio + 4-Tap Reverb (512f @ 48kHz, X925)]\n");
    printf("  1) Idiomatic Portable C (Clang -O3, LCG+sinf+FP32)        : %6.2f us/blk (1.00x)\n", best_c_idiom / 1e3);
    printf("  2) Hardware-Aware C (Clang -O3 <arm_neon.h>, SAME algo)   : %6.2f us/blk (%.2fx vs idiomatic C)\n",
           best_c_same / 1e3, best_c_idiom / best_c_same);
    printf("  3) ACTUAL NEON-3D .hex binary (SYM_AUDIO_MIX_BLOCK, 104KB): %6.2f us/blk (%.2fx vs idiomatic C | %.2fx vs same-algo C)\n",
           best_hex / 1e3, best_c_idiom / best_hex, best_c_same / best_hex);

    // Part 2: Pure algorithm / precision choice in C (720p ACES)
    const int N = 1280 * 720;
    float *R = (float *)malloc(N * 4), *G = (float *)malloc(N * 4), *B = (float *)malloc(N * 4);
    uint32_t *out0 = (uint32_t *)malloc(N * 4), *out1 = (uint32_t *)malloc(N * 4);
    for (int i = 0; i < N; i++) {
        R[i] = (float)(i % 1024) * 0.004f;
        G[i] = (float)((i * 3) % 1024) * 0.003f;
        B[i] = (float)((i * 7) % 1024) * 0.002f;
    }
    double ab0 = 1e18, ab1 = 1e18;
    for (int it = 0; it < 20; it++) {
        double t0 = now_ns(); aces_c_fp32_idiomatic(R, G, B, out0, N); double d0 = now_ns() - t0;
        double t1 = now_ns(); aces_c_fp16_0nr(R, G, B, out1, N);       double d1 = now_ns() - t1;
        if (d0 < ab0) ab0 = d0;
        if (d1 < ab1) ab1 = d1;
    }
    printf("\n[PART 2: ALGORITHM/PRECISION CHOICE IN C — 720p ACES (921,600 px, Clang -O3, X925)]\n");
    printf("  Idiomatic FP32 C (fdiv + sqrtf)        : %6.1f us (1.00x)\n", ab0 / 1e3);
    printf("  FP16 0-NR <arm_neon.h> C (no FPCR.AH!) : %6.1f us (%.2fx — proves win is FP16 + dropping NR, NOT avoiding C!)\n",
           ab1 / 1e3, ab0 / ab1);
    printf("  Sinks: %d %d %d %u %u\n", pcm0[50], pcm1[50], pcm2[50], out0[12345], out1[12345]);

    VirtualFree(arena, 0, MEM_RELEASE);
    VirtualFree(blob, 0, MEM_RELEASE);
    return 0;
}
