#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dwmapi.h>
#include <mmsystem.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "blob_syms.h"

// Exported to syscall_tramp.S
uint64_t g_wpool_base = 0;
uint64_t g_teb_table[32] = {0};

extern void win32_host_entry(void);
extern void win32_enter_start(void *entry_pc, void *linux_sp);
extern void win32_enter_worker(void *worker_pc, void *child_sp, const uint64_t regs[32]);
extern void win32_call_audio_mix(void *fn, void *arena, void *state, int16_t *pcm_out, uint32_t frames);
extern void win32_call_audio_trigger(void *fn, void *arena, uint32_t preset, uint32_t delay, float gL, float gR);

typedef struct Win32RegFrame {
    uint64_t x[32];
    uint8_t  q[32][16];
    uint64_t fpcr;
    uint64_t reserved;
} Win32RegFrame;

static uint8_t *g_blob_base = NULL;
static uint8_t *g_arena_base = NULL;
static uint8_t *g_state_base = NULL;
static int64_t  g_qpc_freq = 1;
static int      g_trace = 0;

// -----------------------------------------------------------------------------
// Optional 20-Core PC-Sampling Flamegraph Profiler (opt-in via NEON3D_FLAME_OUT)
// Zero overhead when NEON3D_FLAME_OUT is unset.
// -----------------------------------------------------------------------------
#define FLAME_MAX_THREADS 32
static const char   *g_flame_out = NULL;
static volatile LONG g_flame_stop = 0;
static volatile LONG g_flame_ready = 0;
static HANDLE        g_flame_sampler_thread = NULL;
static HANDLE        g_eng_threads[FLAME_MAX_THREADS] = {0};
static volatile int  g_eng_cpu[FLAME_MAX_THREADS];
static __declspec(thread) int t_eng_tid = 0;

// Histogram: per-thread counts indexed by (pc_off >> 2) across the ~150 KiB blob (max 65536 words)
// Slot FLAME_WORDS-1 stores samples outside the engine blob (e.g. Win32 kernel/futex wait).
#define FLAME_WORDS 65536u
static uint32_t *g_flame_hist = NULL; // [FLAME_MAX_THREADS * FLAME_WORDS]

static DWORD WINAPI flame_sampler_proc(LPVOID unused) {
    (void)unused;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

    // Wait until workers are spawned (assets are already loaded!), then skip 30ms warmup
    while (!g_flame_ready && !g_flame_stop) Sleep(1);
    for (int i = 0; i < 3 && !g_flame_stop; i++) Sleep(10);

    HANDLE timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    uint32_t rng = (uint32_t)GetTickCount() ^ 0x9E3779B9u;
    int order[FLAME_MAX_THREADS];
    for (int i = 0; i < FLAME_MAX_THREADS; i++) order[i] = i;

    while (!g_flame_stop) {
        // Randomized 150..350 us interval prevents phase-locking to frame cadence
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        int64_t delay_100ns = -(int64_t)(1500 + (rng % 2000));
        if (timer) {
            LARGE_INTEGER due;
            due.QuadPart = delay_100ns;
            SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE);
            WaitForSingleObject(timer, 5);
        } else {
            Sleep(1);
        }
        if (g_flame_stop) break;

        // Rotate start index each sweep
        int start = (int)(rng % FLAME_MAX_THREADS);
        for (int k = 0; k < FLAME_MAX_THREADS; k++) {
            int tid = order[(start + k) % FLAME_MAX_THREADS];
            HANDLE ht = g_eng_threads[tid];
            if (!ht) continue;
            if (SuspendThread(ht) != (DWORD)-1) {
                CONTEXT ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.ContextFlags = CONTEXT_CONTROL;
                BOOL ok = GetThreadContext(ht, &ctx);
                ResumeThread(ht);
                if (ok && g_blob_base && g_flame_hist) {
                    uintptr_t pc = (uintptr_t)ctx.Pc;
                    uintptr_t base = (uintptr_t)g_blob_base;
                    uint32_t widx = FLAME_WORDS - 1u;
                    if (pc >= base && pc < base + BLOB_TOTAL_SIZE) {
                        uint32_t off = (uint32_t)(pc - base) >> 2;
                        if (off < FLAME_WORDS - 1u) widx = off;
                    }
                    g_flame_hist[(size_t)tid * FLAME_WORDS + widx]++;
                }
            }
        }
    }
    if (timer) CloseHandle(timer);
    return 0;
}

static void stop_and_dump_flame(void) {
    if (!g_flame_out || !g_flame_hist) return;
    InterlockedExchange(&g_flame_stop, 1);
    if (g_flame_sampler_thread) {
        WaitForSingleObject(g_flame_sampler_thread, 2000);
        CloseHandle(g_flame_sampler_thread);
        g_flame_sampler_thread = NULL;
    }
    FILE *fp = fopen(g_flame_out, "a");
    if (fp) {
        uint64_t grand = 0;
        for (int tid = 0; tid < FLAME_MAX_THREADS; tid++) {
            if (!g_eng_threads[tid]) continue;
            int cpu = g_eng_cpu[tid];
            uint32_t *row = g_flame_hist + (size_t)tid * FLAME_WORDS;
            for (uint32_t w = 0; w < FLAME_WORDS; w++) {
                if (row[w] > 0) {
                    uint32_t off = (w == FLAME_WORDS - 1u) ? 0xFFFFFFFFu : (w << 2);
                    fprintf(fp, "%d %d %08x %u\n", tid, cpu, off, row[w]);
                    grand += row[w];
                }
            }
        }
        fclose(fp);
        fprintf(stderr, "[FLAME] wrote %llu PC samples to %s\n", (unsigned long long)grand, g_flame_out);
        fflush(stderr);
    }
}

static LONG CALLBACK neon3d_veh(EXCEPTION_POINTERS *ep) {
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_ILLEGAL_INSTRUCTION || code == EXCEPTION_STACK_OVERFLOW) {
        uintptr_t pc = (uintptr_t)ep->ContextRecord->Pc;
        uintptr_t blob_off = (g_blob_base && pc >= (uintptr_t)g_blob_base && pc < (uintptr_t)g_blob_base + BLOB_TOTAL_SIZE)
                           ? (pc - (uintptr_t)g_blob_base) : 0;
        char msg[512];
        snprintf(msg, sizeof(msg),
                "[CRASH] code=0x%08lX pc=0x%llX (blob+0x%llX) sp=0x%llX lr=0x%llX fault=0x%llX x0=0x%llX x18=0x%llX x19=0x%llX x27=0x%llX\n",
                code, (unsigned long long)pc, (unsigned long long)blob_off,
                (unsigned long long)ep->ContextRecord->Sp,
                (unsigned long long)ep->ContextRecord->Lr,
                (unsigned long long)ep->ExceptionRecord->ExceptionInformation[1],
                (unsigned long long)ep->ContextRecord->X0,
                (unsigned long long)ep->ContextRecord->X18,
                (unsigned long long)ep->ContextRecord->X19,
                (unsigned long long)ep->ContextRecord->X27);
        fputs(msg, stderr);
        fflush(stderr);
        FILE *cf = fopen("build\\neon3d_crash.log", "a");
        if (cf) { fputs(msg, cf); fclose(cf); }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

// Simple FD table for openat/read/write/close (0=stdin, 1=stdout, 2=stderr, 3..239=files)
#define MAX_FDS 256
#define FD_WL_SOCK  250
#define FD_WL_MEMFD 251

static HANDLE g_fds[MAX_FDS];
static CRITICAL_SECTION g_fd_lock;

static int alloc_fd(HANDLE h) {
    EnterCriticalSection(&g_fd_lock);
    int fd = -1;
    for (int i = 3; i < 240; i++) {
        if (g_fds[i] == INVALID_HANDLE_VALUE) {
            g_fds[i] = h;
            fd = i;
            break;
        }
    }
    LeaveCriticalSection(&g_fd_lock);
    return fd;
}

// -----------------------------------------------------------------------------
// Worker thread startup
// -----------------------------------------------------------------------------
typedef struct WorkerStartArgs {
    void    *worker_pc;
    void    *child_sp;
    uint64_t tid;
    uint64_t regs[32];
} WorkerStartArgs;

static DWORD WINAPI win32_worker_thread_proc(LPVOID param) {
    WorkerStartArgs args = *(WorkerStartArgs *)param;
    free(param);
    t_eng_tid = (int)args.tid;
    if (args.tid < 32) {
        g_teb_table[args.tid] = (uint64_t)(uintptr_t)NtCurrentTeb();
    }
    win32_enter_worker(args.worker_pc, args.child_sp, args.regs);
    return 0;
}

// -----------------------------------------------------------------------------
// Wayland-wire <-> Native Win32 Window + Input Bridge
// -----------------------------------------------------------------------------
typedef struct WlBufDesc {
    uint32_t id;
    uint32_t offset;
    uint32_t w;
    uint32_t h;
    uint32_t stride;
} WlBufDesc;

static uint8_t   *g_shm_base = NULL;
static size_t     g_shm_size = 0;
static WlBufDesc  g_wl_bufs[256];
static int        g_wl_buf_count = 0;
static uint32_t   g_pending_buf_id = 0;
static uint32_t   g_last_buf_id = 0;
static uint32_t   g_pending_frame_cb = 0;
static uint32_t   g_serial = 1;

static HWND       g_hwnd = NULL;
static int        g_win_w = 1280;
static int        g_win_h = 720;
static int        g_pending_cfg_w = 0;
static int        g_pending_cfg_h = 0;
static int        g_mouse_locked = 0;
static int        g_fps_mode = 0;
static int        g_win_closed = 0;

// -----------------------------------------------------------------------------
// Live 48 kHz 16-bit Stereo Native Windows Audio Stream (winmm waveOut)
// Calls directly into bare-metal AArch64 SYM_AUDIO_MIX_BLOCK inside engine blob!
// Zero overhead in --bench / --ppm headless modes (only starts when HWND opens).
// -----------------------------------------------------------------------------
#define AUDIO_SR     48000
#define AUDIO_FRAMES 512
#define AUDIO_BUFS   4
#define OFF_AUDIO_CLIPS    0x5C820000ULL
#define OFF_AUDIO_PCM_HEAP 0x5C830000ULL
#define AUDIO_PCM_HEAP_MAX (32ULL * 1024ULL * 1024ULL)

typedef struct {
    uint64_t pcm_off;
    uint32_t num_frames;
    uint32_t flags;     // bit 0 = loop, bit 1 = stereo interleaved L,R
    float    gain;
    uint32_t step_q16;  // 16.16 fixed-point phase step (65536 = 1.0x @ 48 kHz)
    uint32_t pad[2];
} AudioClipDesc;

static const char   *g_bgm_wav_path = NULL;
static int           g_audio_proc_only = 0;
static int           g_no_bgm = 0;
static int           g_no_ambience = 0;
static volatile LONG g_audio_stop = 0;
static HANDLE        g_audio_thread = NULL;
static HANDLE        g_audio_event = NULL;
static HWAVEOUT      g_waveout = NULL;
static WAVEHDR       g_whdr[AUDIO_BUFS];
static int16_t       g_abuf[AUDIO_BUFS][AUDIO_FRAMES * 2];

static int load_wav_into_arena(uint8_t *arena, uint64_t *heap_cur, int slot,
                               const char *path, int loop, float gain, double pitch_mul) {
    if (!arena || !path || slot < 0 || slot >= 48) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fclose(f);
        return 0;
    }
    uint16_t audio_fmt = 0, channels = 0, bps = 0;
    uint32_t sample_rate = 0, data_bytes = 0;
    long data_pos = -1;
    while (!feof(f)) {
        uint8_t chdr[8];
        if (fread(chdr, 1, 8, f) != 8) break;
        uint32_t csz = (uint32_t)chdr[4] | ((uint32_t)chdr[5] << 8) | ((uint32_t)chdr[6] << 16) | ((uint32_t)chdr[7] << 24);
        if (memcmp(chdr, "fmt ", 4) == 0 && csz >= 16) {
            uint8_t fmt[16];
            if (fread(fmt, 1, 16, f) != 16) break;
            audio_fmt   = (uint16_t)(fmt[0] | (fmt[1] << 8));
            channels    = (uint16_t)(fmt[2] | (fmt[3] << 8));
            sample_rate = (uint32_t)fmt[4] | ((uint32_t)fmt[5] << 8) | ((uint32_t)fmt[6] << 16) | ((uint32_t)fmt[7] << 24);
            bps         = (uint16_t)(fmt[14] | (fmt[15] << 8));
            if (csz > 16) fseek(f, (long)(csz - 16), SEEK_CUR);
        } else if (memcmp(chdr, "data", 4) == 0) {
            data_pos = ftell(f);
            data_bytes = csz;
            break;
        } else {
            fseek(f, (long)(csz + (csz & 1u)), SEEK_CUR);
        }
    }
    if (audio_fmt != 1 || bps != 16 || (channels != 1 && channels != 2) || sample_rate == 0 || data_pos < 0 || data_bytes == 0) {
        fclose(f);
        return 0;
    }
    uint64_t off = (*heap_cur + 31ULL) & ~31ULL;
    if (off + data_bytes + 64ULL > AUDIO_PCM_HEAP_MAX) {
        fclose(f);
        return 0;
    }
    fseek(f, data_pos, SEEK_SET);
    size_t got = fread(arena + OFF_AUDIO_PCM_HEAP + off, 1, data_bytes, f);
    fclose(f);
    if (got < 4) return 0;

    uint32_t frame_bytes = (uint32_t)channels * 2u;
    uint32_t num_frames = (uint32_t)(got / frame_bytes);
    double step_d = ((double)sample_rate * 65536.0 / (double)AUDIO_SR) * pitch_mul;
    uint32_t step_q16 = (uint32_t)(step_d + 0.5);
    if (step_q16 == 0) step_q16 = 65536;

    AudioClipDesc *clips = (AudioClipDesc *)(arena + OFF_AUDIO_CLIPS);
    clips[slot].pcm_off    = OFF_AUDIO_PCM_HEAP + off;
    clips[slot].num_frames = num_frames;
    clips[slot].flags      = (loop ? 1u : 0u) | (channels == 2 ? 2u : 0u);
    clips[slot].gain       = gain;
    clips[slot].step_q16   = step_q16;
    *heap_cur = off + got + 32ULL;
    return 1;
}

static int load_shoothouse_audio_bank(uint8_t *arena) {
    if (!arena || g_audio_proc_only) return 0;
    uint64_t heap_cur = 0;
    int loaded = 0;
    static const struct { int slot; const char *path; float gain; } bank[] = {
        {  0, "assets/audio/gunshot.wav",        1.90f },
        {  1, "assets/audio/slide_clack.wav",    0.95f },
        {  2, "assets/audio/shell_ping.wav",     0.90f },
        {  3, "assets/audio/steel_ding.wav",     1.00f },
        {  4, "assets/audio/impact_thud.wav",    0.95f },
        {  5, "assets/audio/reload_mag_out.wav", 0.95f },
        {  6, "assets/audio/reload_rack.wav",    1.00f },
        {  7, "assets/audio/footstep.wav",       0.85f },
        { 11, "assets/audio/land_thud.wav",      0.95f },
        { 12, "assets/audio/reload_mag_in.wav",  0.95f },
        { 17, "assets/audio/glass_break.wav",     1.00f },
        { 18, "assets/audio/glass_break2.wav",    1.00f },
        { 19, "assets/audio/glass_tinkle.wav",    1.00f },
        { 20, "assets/audio/pot_break.wav",       1.00f },
        { 21, "assets/audio/wood_hit.wav",        1.00f },
        { 22, "assets/audio/wood_break.wav",      1.00f },
        { 23, "assets/audio/metal_hit.wav",       1.00f },
        { 24, "assets/audio/metal_clank.wav",     1.00f },
        { 25, "assets/audio/gong.wav",            1.00f },
        { 26, "assets/audio/dry_fire.wav",        1.00f },
        { 27, "assets/audio/chain.wav",           1.00f },
        { 28, "assets/audio/explosion.wav",       1.00f },
        { 29, "assets/audio/whoosh.wav",          1.00f },
        { 30, "assets/audio/gas_jet.wav",         1.00f },
        { 31, "assets/audio/hit_concrete.wav",   1.00f },
        { 32, "assets/audio/hit_concrete2.wav",  1.00f },
        { 33, "assets/audio/hit_wood.wav",       1.00f },
        { 34, "assets/audio/hit_sheet.wav",      1.00f },
        { 35, "assets/audio/hit_can.wav",        1.00f },
        { 36, "assets/audio/hit_card.wav",       1.00f },
        { 37, "assets/audio/hit_plastic.wav",    1.00f },
        { 38, "assets/audio/hit_cloth.wav",      1.00f },
        { 39, "assets/audio/ricochet.wav",       1.00f },
        { 40, "assets/audio/ricochet2.wav",      1.00f },
        { 41, "assets/audio/hit_steel.wav",      1.00f },
    };
    for (int i = 0; i < (int)(sizeof(bank) / sizeof(bank[0])); i++) {
        loaded += load_wav_into_arena(arena, &heap_cur, bank[i].slot, bank[i].path, 0, bank[i].gain, 1.0);
    }
    // Pitch-shifted combo/bounce aliases sharing the same resident PCM buffer (zero extra RAM!)
    AudioClipDesc *clips = (AudioClipDesc *)(arena + OFF_AUDIO_CLIPS);
    if (clips[3].pcm_off) {
        clips[8] = clips[3]; clips[8].step_q16 = (uint32_t)((double)clips[3].step_q16 * 1.122462 + 0.5); // +2 st (Combo x2)
        clips[9] = clips[3]; clips[9].step_q16 = (uint32_t)((double)clips[3].step_q16 * 1.259921 + 0.5); // +4 st (Combo x3+)
    }
    if (clips[2].pcm_off) {
        clips[10] = clips[2]; clips[10].step_q16 = (uint32_t)((double)clips[2].step_q16 * 1.083 + 0.5);
        clips[10].gain = 0.65f;
    }
    // Slot 13: Looping Stereo Warehouse Room Tone Ambience + Slots 15/16: Periodic Ambient Room Accents
    if (!g_no_ambience) {
        loaded += load_wav_into_arena(arena, &heap_cur, 13, "assets/audio/ambience.wav", 1, 0.80f, 1.0);
        loaded += load_wav_into_arena(arena, &heap_cur, 15, "assets/audio/ambient_metal.wav", 0, 0.85f, 1.0);
        loaded += load_wav_into_arena(arena, &heap_cur, 16, "assets/audio/ambient_distant.wav", 0, 0.85f, 1.0);
    }
    // Slot 14: Looping Stereo Background Music (default tactical soundtrack OR custom --bgm / --audio WAV!)
    if (!g_no_bgm) {
        const char *bgm = g_bgm_wav_path ? g_bgm_wav_path : "assets/audio/bgm_tactical.wav";
        float bgm_gain = g_bgm_wav_path ? 0.55f : 0.65f;
        loaded += load_wav_into_arena(arena, &heap_cur, 14, bgm, 1, bgm_gain, 1.0);
    }
    return loaded;
}

static DWORD WINAPI win32_audio_thread_proc(LPVOID unused) {
    (void)unused;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

    WAVEFORMATEX wfx;
    memset(&wfx, 0, sizeof(wfx));
    wfx.wFormatTag      = WAVE_FORMAT_PCM;
    wfx.nChannels       = 2;
    wfx.nSamplesPerSec  = AUDIO_SR;
    wfx.wBitsPerSample  = 16;
    wfx.nBlockAlign     = 4;
    wfx.nAvgBytesPerSec = AUDIO_SR * 4;

    g_audio_event = CreateEventA(NULL, FALSE, FALSE, NULL);
    if (waveOutOpen(&g_waveout, WAVE_MAPPER, &wfx, (DWORD_PTR)g_audio_event, 0, CALLBACK_EVENT) != MMSYSERR_NOERROR) {
        if (g_audio_event) { CloseHandle(g_audio_event); g_audio_event = NULL; }
        return 0;
    }

    void *mix_fn = g_blob_base + SYM_AUDIO_MIX_BLOCK;
    for (int i = 0; i < AUDIO_BUFS; i++) {
        memset(&g_whdr[i], 0, sizeof(WAVEHDR));
        g_whdr[i].lpData = (LPSTR)g_abuf[i];
        g_whdr[i].dwBufferLength = AUDIO_FRAMES * 4;
        waveOutPrepareHeader(g_waveout, &g_whdr[i], sizeof(WAVEHDR));
        memset(g_abuf[i], 0, sizeof(g_abuf[i]));
        waveOutWrite(g_waveout, &g_whdr[i], sizeof(WAVEHDR));
    }

    while (!g_audio_stop) {
        WaitForSingleObject(g_audio_event, 20);
        if (g_audio_stop) break;
        for (int i = 0; i < AUDIO_BUFS; i++) {
            if (g_whdr[i].dwFlags & WHDR_DONE) {
                if (g_arena_base && g_state_base) {
                    win32_call_audio_mix(mix_fn, g_arena_base, g_state_base, g_abuf[i], AUDIO_FRAMES);
                } else {
                    memset(g_abuf[i], 0, sizeof(g_abuf[i]));
                }
                waveOutWrite(g_waveout, &g_whdr[i], sizeof(WAVEHDR));
            }
        }
    }

    waveOutReset(g_waveout);
    for (int i = 0; i < AUDIO_BUFS; i++) {
        waveOutUnprepareHeader(g_waveout, &g_whdr[i], sizeof(WAVEHDR));
    }
    waveOutClose(g_waveout);
    g_waveout = NULL;
    if (g_audio_event) { CloseHandle(g_audio_event); g_audio_event = NULL; }
    return 0;
}

static void win32_start_audio(void) {
    if (g_audio_thread || !g_blob_base || !g_arena_base) return;
    int n_clips = load_shoothouse_audio_bank(g_arena_base);
    if (g_trace || n_clips > 0) {
        fprintf(stderr, "[AUDIO] Loaded %d WAV audio clips into AArch64 arena%s%s\n",
                n_clips, g_bgm_wav_path ? " | BGM=" : "", g_bgm_wav_path ? g_bgm_wav_path : "");
        fflush(stderr);
    }
    g_audio_stop = 0;
    g_audio_thread = CreateThread(NULL, 65536, win32_audio_thread_proc, NULL, 0, NULL);
}

static void win32_stop_audio(void) {
    if (!g_audio_thread) return;
    InterlockedExchange(&g_audio_stop, 1);
    if (g_audio_event) SetEvent(g_audio_event);
    WaitForSingleObject(g_audio_thread, 1500);
    CloseHandle(g_audio_thread);
    g_audio_thread = NULL;
}

static int run_audio_demo_wav(const char *wav_path) {
    uint8_t *arena = (uint8_t *)VirtualAlloc(NULL, (size_t)ENGINE_ARENA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!arena) { fprintf(stderr, "[AUDIO-DEMO] VirtualAlloc failed\n"); return 1; }
    void *mix_fn  = g_blob_base + SYM_AUDIO_MIX_BLOCK;
    void *trig_fn = g_blob_base + SYM_AUDIO_TRIGGER_VOICE;

    // 3.8 seconds = 356 blocks x 512 frames @ 48 kHz (BGM + Ambience + Ambient FX + 14 Action Voices!)
    const int nblocks = 356;
    const int total_frames = nblocks * AUDIO_FRAMES;
    int16_t *pcm = (int16_t *)malloc((size_t)total_frames * 4);
    if (!pcm) { VirtualFree(arena, 0, MEM_RELEASE); return 1; }

    int n_clips = load_shoothouse_audio_bank(arena);

    // Prime AES seed/init + auto-start BOTH looping stereo ambience (13) AND looping stereo BG music (14)!
    win32_call_audio_mix(mix_fn, arena, NULL, pcm, AUDIO_FRAMES);

    // Let BG music + warehouse ambience breathe for 0.65s with a left-panned warehouse metal creak,
    // then fire overlapping 16-voice polyphonic shootout + combo steel dings + 3-stage reload!
    win32_call_audio_trigger(trig_fn, arena, 15,  4800, 0.48f, 0.22f); // Distant warehouse metal creak (LEFT)
    // Shot 1 (t=0.70s) + Steel Target Ding Left + Slide + Brass Shell Ping
    win32_call_audio_trigger(trig_fn, arena, 0, 33600, 0.85f, 0.92f); // Gunshot 1
    win32_call_audio_trigger(trig_fn, arena, 1, 34656, 0.32f, 0.40f); // Slide 1
    win32_call_audio_trigger(trig_fn, arena, 3, 35040, 0.85f, 0.35f); // Steel Ding (panned LEFT!)
    win32_call_audio_trigger(trig_fn, arena, 2, 46080, 0.16f, 0.34f); // Shell bounce 1

    // Shot 2 (t=1.05s) + Combo x2 Steel Target Center (+2st pitch-shifted!) + Slide + Shell
    win32_call_audio_trigger(trig_fn, arena, 0, 50400, 0.85f, 0.92f); // Gunshot 2
    win32_call_audio_trigger(trig_fn, arena, 1, 51456, 0.32f, 0.40f); // Slide 2
    win32_call_audio_trigger(trig_fn, arena, 8, 51840, 0.65f, 0.65f); // Combo x2 Steel Ding (CENTER!)
    win32_call_audio_trigger(trig_fn, arena, 2, 62880, 0.16f, 0.34f); // Shell

    // Shot 3 (t=1.35s) + Combo x3 Bright Steel Target Right (+4st pitch-shifted!) + Impact + Footstep + 3-Stage Reload + Distant Thump!
    win32_call_audio_trigger(trig_fn, arena, 0, 64800, 0.85f, 0.92f); // Gunshot 3
    win32_call_audio_trigger(trig_fn, arena, 9, 66240, 0.35f, 0.88f); // Combo x3 Steel Ding (panned RIGHT!)
    win32_call_audio_trigger(trig_fn, arena, 4, 80000, 0.50f, 0.70f); // Wood/concrete impact
    win32_call_audio_trigger(trig_fn, arena, 7, 88000, 0.28f, 0.20f); // Footstep L
    win32_call_audio_trigger(trig_fn, arena, 5, 100000, 0.55f, 0.60f); // Reload mag out
    win32_call_audio_trigger(trig_fn, arena, 12, 114000, 0.60f, 0.60f); // Reload mag slam in
    win32_call_audio_trigger(trig_fn, arena, 6, 130000, 0.65f, 0.72f); // Reload slide rack
    win32_call_audio_trigger(trig_fn, arena, 16, 146000, 0.24f, 0.50f); // Distant bunker thump (RIGHT)

    LARGE_INTEGER t0, t1;
    QueryPerformanceCounter(&t0);
    for (int b = 0; b < nblocks; b++) {
        win32_call_audio_mix(mix_fn, arena, NULL, pcm + (size_t)b * AUDIO_FRAMES * 2, AUDIO_FRAMES);
    }
    QueryPerformanceCounter(&t1);
    double total_ms = 1000.0 * (double)(t1.QuadPart - t0.QuadPart) / (double)g_qpc_freq;
    double us_per_block = (total_ms * 1000.0) / nblocks;

    int peak = 0;
    double sum_sq = 0.0;
    for (int i = 0; i < total_frames * 2; i++) {
        int v = pcm[i] < 0 ? -pcm[i] : pcm[i];
        if (v > peak) peak = v;
        sum_sq += (double)pcm[i] * (double)pcm[i];
    }
    double rms = 0.0;
    if (total_frames > 0) {
        double mean_sq = sum_sq / (double)(total_frames * 2);
        // Newton sqrt to avoid <math.h> dep
        double g = mean_sq > 0 ? mean_sq : 1.0;
        for (int k = 0; k < 24; k++) g = 0.5 * (g + mean_sq / g);
        rms = mean_sq > 0 ? g : 0.0;
    }

    FILE *wf = fopen(wav_path, "wb");
    if (wf) {
        uint32_t data_bytes = (uint32_t)total_frames * 4;
        uint32_t riff_bytes = 36 + data_bytes;
        uint32_t fmt_sz = 16, sr = AUDIO_SR, br = AUDIO_SR * 4;
        uint16_t pcm_fmt = 1, ch = 2, ba = 4, bps = 16;
        fwrite("RIFF", 1, 4, wf); fwrite(&riff_bytes, 4, 1, wf); fwrite("WAVE", 1, 4, wf);
        fwrite("fmt ", 1, 4, wf); fwrite(&fmt_sz, 4, 1, wf); fwrite(&pcm_fmt, 2, 1, wf);
        fwrite(&ch, 2, 1, wf); fwrite(&sr, 4, 1, wf); fwrite(&br, 4, 1, wf);
        fwrite(&ba, 2, 1, wf); fwrite(&bps, 2, 1, wf);
        fwrite("data", 1, 4, wf); fwrite(&data_bytes, 4, 1, wf);
        fwrite(pcm, 1, data_bytes, wf);
        fclose(wf);
    }

    printf("[AUDIO-DEMO] Rendered %d frames (%.2fs @ 48kHz stereo, 16 polyphonic voices, %d WAV clips%s) -> %s\n",
           total_frames, (double)total_frames / AUDIO_SR, n_clips,
           n_clips > 0 ? " + ambience" : " procedural fallback", wav_path);
    printf("[AUDIO-DEMO] DSP time: %.2f ms total | %.2f us / 512-sample block (%.3f%% of 10.67 ms realtime budget!)\n",
           total_ms, us_per_block, 100.0 * us_per_block / 10666.67);
    printf("[AUDIO-DEMO] Waveform: peak=%d / 32767 (%.1f%%), RMS=%.1f\n",
           peak, 100.0 * peak / 32767.0, rms);
    fflush(stdout);

    free(pcm);
    VirtualFree(arena, 0, MEM_RELEASE);
    return 0;
}

// Outbound queue of synthetic Wayland events delivered to engine on recvfrom()
static uint8_t    g_rx_buf[65536];
static size_t     g_rx_len = 0;

static void rx_append(const void *data, size_t n) {
    if (g_rx_len + n <= sizeof(g_rx_buf)) {
        memcpy(g_rx_buf + g_rx_len, data, n);
        g_rx_len += n;
    }
}

static void rx_u32(uint32_t v) { rx_append(&v, 4); }

static void queue_wl_global(uint32_t name, const char *iface, uint32_t ver) {
    uint32_t slen = (uint32_t)strlen(iface) + 1;
    uint32_t pad = (slen + 3u) & ~3u;
    uint32_t msg_len = 16u + pad + 4u;
    rx_u32(2u); // wl_registry
    rx_u32((msg_len << 16) | 0u);
    rx_u32(name);
    rx_u32(slen);
    rx_append(iface, slen);
    uint8_t zeros[4] = {0};
    if (pad > slen) rx_append(zeros, pad - slen);
    rx_u32(ver);
}

static void queue_wl_callback_done(uint32_t cb_id) {
    rx_u32(cb_id);
    rx_u32((12u << 16) | 0u);
    rx_u32(GetTickCount());
}

static void queue_xdg_configure(uint32_t w, uint32_t h) {
    // xdg_toplevel.configure (obj=14, op=0, len=20: w, h, states_array_len=0)
    rx_u32(14u);
    rx_u32((20u << 16) | 0u);
    rx_u32(w);
    rx_u32(h);
    rx_u32(0u);
    // xdg_surface.configure (obj=13, op=0, len=12: serial)
    rx_u32(13u);
    rx_u32((12u << 16) | 0u);
    rx_u32(g_serial++);
}

static void queue_xdg_close(void) {
    rx_u32(14u);
    rx_u32((8u << 16) | 1u);
}

static void queue_wl_key(uint32_t evdev_code, uint32_t state) {
    rx_u32(17u);
    rx_u32((24u << 16) | 3u);
    rx_u32(g_serial++);
    rx_u32(GetTickCount());
    rx_u32(evdev_code);
    rx_u32(state);
}

static void queue_wl_kbd_leave(void) {
    rx_u32(17u);
    rx_u32((12u << 16) | 2u);
    rx_u32(g_serial++);
}

static void queue_wl_button(uint32_t btn, uint32_t state) {
    rx_u32(18u);
    rx_u32((24u << 16) | 3u);
    rx_u32(g_serial++);
    rx_u32(GetTickCount());
    rx_u32(btn);
    rx_u32(state);
}

static void queue_wl_rel_motion(int32_t dx, int32_t dy) {
    // zwp_relative_pointer_v1.relative_motion (obj=20, op=0, len=32)
    // Engine reads [24]=dx_unaccel (24.8 fixed), [28]=dy_unaccel (24.8 fixed)
    rx_u32(20u);
    rx_u32((32u << 16) | 0u);
    rx_u32(0u);
    rx_u32(GetTickCount());
    rx_u32((uint32_t)(dx * 256));
    rx_u32((uint32_t)(dy * 256));
    rx_u32((uint32_t)(dx * 256));
    rx_u32((uint32_t)(dy * 256));
}

static uint32_t vk_to_evdev(WPARAM vk) {
    switch (vk) {
        case VK_ESCAPE:     return 1;
        case '1':           return 2;
        case '2':           return 3;
        case '3':           return 4;
        case '4':           return 5;
        case '5':           return 6;
        case '6':           return 7;
        case VK_OEM_MINUS:  return 12;
        case VK_OEM_PLUS:   return 13;
        case VK_BACK:       return 14;
        case 'Q':           return 16;
        case 'W':           return 17;
        case 'E':           return 18;
        case 'R':           return 19;
        case 'T':           return 20;
        case 'O':           return 24;
        case VK_OEM_4:      return 26; // [
        case VK_OEM_6:      return 27; // ]
        case VK_CONTROL:
        case VK_LCONTROL:
        case VK_RCONTROL:   return 29;
        case 'A':           return 30;
        case 'S':           return 31;
        case 'D':           return 32;
        case 'F':           return 33;
        case 'G':           return 34;
        case 'L':           return 38;
        case VK_SHIFT:
        case VK_LSHIFT:
        case VK_RSHIFT:     return 42;
        case 'X':           return 45;
        case 'C':           return 46;
        case 'V':           return 47;
        case 'B':           return 48;
        case 'N':           return 49;
        case VK_OEM_COMMA:  return 51;
        case VK_OEM_PERIOD: return 52;
        case VK_SPACE:      return 57;
        case VK_F5:         return 63;
        case VK_UP:         return 103;
        case VK_LEFT:       return 105;
        case VK_RIGHT:      return 106;
        case VK_DOWN:       return 108;
        default:            return 0;
    }
}

static void update_mouse_clip(void) {
    if (!g_mouse_locked || !g_hwnd) return;
    RECT rc;
    GetClientRect(g_hwnd, &rc);
    POINT tl = { rc.left, rc.top }, br = { rc.right, rc.bottom };
    ClientToScreen(g_hwnd, &tl);
    ClientToScreen(g_hwnd, &br);
    RECT clip = { tl.x, tl.y, br.x, br.y };
    ClipCursor(&clip);
}

static void set_mouse_lock(int lock) {
    if (lock == g_mouse_locked) return;
    g_mouse_locked = lock;
    if (lock && g_hwnd) {
        update_mouse_clip();
        while (ShowCursor(FALSE) >= 0) {}
    } else {
        ClipCursor(NULL);
        while (ShowCursor(TRUE) < 0) {}
    }
}

static void win32_present_to_dc(HDC hdc, uint32_t buf_id) {
    if (!g_hwnd || !hdc || !g_shm_base || buf_id == 0) return;
    WlBufDesc *bd = NULL;
    for (int i = g_wl_buf_count - 1; i >= 0; i--) {
        if (g_wl_bufs[i].id == buf_id) {
            bd = &g_wl_bufs[i];
            break;
        }
    }
    if (!bd || bd->w == 0 || bd->h == 0) return;
    if ((size_t)bd->offset + (size_t)bd->stride * (size_t)bd->h > g_shm_size) return;

    RECT rc;
    GetClientRect(g_hwnd, &rc);
    int dst_w = rc.right - rc.left;
    int dst_h = rc.bottom - rc.top;
    if (dst_w <= 0 || dst_h <= 0) return;

    BITMAPINFO bmi;
    memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = (LONG)bd->w;
    bmi.bmiHeader.biHeight = -(LONG)bd->h; // top-down XRGB8888 == native 32bpp DIB
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    SetStretchBltMode(hdc, COLORONCOLOR);
    StretchDIBits(
        hdc, 0, 0, dst_w, dst_h,
        0, 0, (int)bd->w, (int)bd->h,
        g_shm_base + bd->offset, &bmi, DIB_RGB_COLORS, SRCCOPY
    );
}

static void win32_present_buffer(uint32_t buf_id) {
    if (!g_hwnd || !g_shm_base || buf_id == 0) return;
    g_last_buf_id = buf_id;
    HDC hdc = GetDC(g_hwnd);
    if (hdc) {
        win32_present_to_dc(hdc, buf_id);
        ReleaseDC(g_hwnd, hdc);
    }
}

static LRESULT CALLBACK neon3d_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            if (g_last_buf_id) {
                win32_present_to_dc(hdc, g_last_buf_id);
            } else {
                FillRect(hdc, &ps.rcPaint, (HBRUSH)GetStockObject(BLACK_BRUSH));
            }
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_CLOSE:
            set_mouse_lock(0);
            g_win_closed = 1;
            queue_xdg_close();
            return 0;
        case WM_DESTROY:
            set_mouse_lock(0);
            g_win_closed = 1;
            return 0;
        case WM_KILLFOCUS:
            set_mouse_lock(0);
            queue_wl_kbd_leave();
            return 0;
        case WM_MOVE:
            update_mouse_clip();
            return 0;
        case WM_DPICHANGED: {
            RECT *suggested = (RECT *)lp;
            if (suggested) {
                SetWindowPos(hwnd, NULL,
                             suggested->left, suggested->top,
                             suggested->right - suggested->left,
                             suggested->bottom - suggested->top,
                             SWP_NOZORDER | SWP_NOACTIVATE);
            }
            return 0;
        }
        case WM_SIZE: {
            if (wp == SIZE_MINIMIZED) return 0;
            int nw = LOWORD(lp);
            int nh = HIWORD(lp);
            if (nw >= 64 && nh >= 64) {
                g_win_w = nw;
                g_win_h = nh;
                g_pending_cfg_w = nw;
                g_pending_cfg_h = nh;
                update_mouse_clip();
            }
            return 0;
        }
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN: {
            if (wp == VK_TAB || wp == VK_MENU) {
                set_mouse_lock(0);
                return 0;
            }
            if (wp == VK_ESCAPE && g_mouse_locked) {
                set_mouse_lock(0);
                return 0;
            }
            if ((lp & (1 << 30)) == 0) { // ignore key auto-repeat
                uint32_t kc = vk_to_evdev(wp);
                if (kc) queue_wl_key(kc, 1);
            }
            return 0;
        }
        case WM_KEYUP:
        case WM_SYSKEYUP: {
            uint32_t kc = vk_to_evdev(wp);
            if (kc) queue_wl_key(kc, 0);
            return 0;
        }
        case WM_LBUTTONDOWN:
            if (g_fps_mode && !g_mouse_locked) {
                set_mouse_lock(1);
            }
            queue_wl_button(272, 1);
            return 0;
        case WM_LBUTTONUP:
            queue_wl_button(272, 0);
            return 0;
        case WM_RBUTTONDOWN:
            if (g_fps_mode) set_mouse_lock(!g_mouse_locked);
            queue_wl_button(273, 1);
            return 0;
        case WM_RBUTTONUP:
            queue_wl_button(273, 0);
            return 0;
        case WM_INPUT: {
            UINT sz = 0;
            GetRawInputData((HRAWINPUT)lp, RID_INPUT, NULL, &sz, sizeof(RAWINPUTHEADER));
            if (sz > 0 && sz <= 256) {
                uint8_t buf[256];
                if (GetRawInputData((HRAWINPUT)lp, RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) == sz) {
                    RAWINPUT *ri = (RAWINPUT *)buf;
                    if (ri->header.dwType == RIM_TYPEMOUSE &&
                        (ri->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 &&
                        (g_mouse_locked || (GetForegroundWindow() == hwnd && g_fps_mode))) {
                        LONG dx = ri->data.mouse.lLastX;
                        LONG dy = ri->data.mouse.lLastY;
                        if (dx != 0 || dy != 0) {
                            queue_wl_rel_motion((int32_t)dx, (int32_t)dy);
                        }
                    }
                }
            }
            return 0;
        }
        default:
            return DefWindowProcA(hwnd, msg, wp, lp);
    }
}

typedef BOOL (WINAPI *PFN_AdjustWindowRectExForDpi)(LPRECT, DWORD, BOOL, DWORD, UINT);
typedef UINT (WINAPI *PFN_GetDpiForSystem)(void);
typedef BOOL (WINAPI *PFN_SetProcessDpiAwarenessContext)(HANDLE);

static void enable_per_monitor_v2_dpi(void) {
    HMODULE u32 = GetModuleHandleA("user32.dll");
    if (u32) {
        PFN_SetProcessDpiAwarenessContext fn =
            (PFN_SetProcessDpiAwarenessContext)(void *)GetProcAddress(u32, "SetProcessDpiAwarenessContext");
        if (fn && fn((HANDLE)(intptr_t)-4)) { // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return;
        }
    }
    SetProcessDPIAware();
}

static void win32_ensure_window(void) {
    if (g_hwnd) return;
    if (g_state_base) {
        g_win_w = *(uint32_t *)(g_state_base + ENGINE_ST_WIN_W);
        g_win_h = *(uint32_t *)(g_state_base + ENGINE_ST_WIN_H);
        g_fps_mode = (*(uint32_t *)(g_state_base + ENGINE_ST_FPS_ON)) != 0;
    }
    if (g_win_w < 128) g_win_w = 1280;
    if (g_win_h < 128) g_win_h = 720;

    WNDCLASSA wc;
    memset(&wc, 0, sizeof(wc));
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = neon3d_wndproc;
    wc.hInstance = GetModuleHandleA(NULL);
    wc.hCursor = LoadCursorA(NULL, IDC_ARROW);
    wc.hbrBackground = NULL;
    wc.lpszClassName = "NEON3D_WIN64_CLASS";
    RegisterClassA(&wc);

    RECT rc = { 0, 0, g_win_w, g_win_h };
    DWORD style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
    HMODULE u32 = GetModuleHandleA("user32.dll");
    PFN_AdjustWindowRectExForDpi pAdjust = u32 ? (PFN_AdjustWindowRectExForDpi)(void *)GetProcAddress(u32, "AdjustWindowRectExForDpi") : NULL;
    PFN_GetDpiForSystem pSysDpi = u32 ? (PFN_GetDpiForSystem)(void *)GetProcAddress(u32, "GetDpiForSystem") : NULL;
    if (pAdjust && pSysDpi) {
        pAdjust(&rc, style, FALSE, 0, pSysDpi());
    } else {
        AdjustWindowRect(&rc, style, FALSE);
    }

    g_hwnd = CreateWindowExA(
        0, wc.lpszClassName, "NEON-3D (Native Windows ARM64)",
        style, CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top,
        NULL, NULL, wc.hInstance, NULL
    );
    ShowWindow(g_hwnd, SW_SHOW);
    UpdateWindow(g_hwnd);

    // Sync actual physical client dimensions after creation
    RECT cr;
    if (GetClientRect(g_hwnd, &cr) && cr.right >= 64 && cr.bottom >= 64) {
        g_win_w = cr.right;
        g_win_h = cr.bottom;
    }
    g_pending_cfg_w = 0;
    g_pending_cfg_h = 0;

    // Register Raw Input for true 360-deg FPS mouse look
    RAWINPUTDEVICE rid;
    rid.usUsagePage = 0x01;
    rid.usUsage = 0x02; // Mouse
    rid.dwFlags = 0;
    rid.hwndTarget = g_hwnd;
    RegisterRawInputDevices(&rid, 1, sizeof(rid));

    // Start live 48 kHz 16-bit stereo polyphonic AArch64 audio output!
    win32_start_audio();
}

static void wl_parse_tx(const uint8_t *buf, size_t len) {
    size_t pos = 0;
    while (pos + 8 <= len) {
        uint32_t obj = *(const uint32_t *)(buf + pos);
        uint32_t hdr = *(const uint32_t *)(buf + pos + 4);
        uint32_t sz = hdr >> 16;
        uint32_t op = hdr & 0xFFFF;
        if (sz < 8 || pos + sz > len) break;

        if (obj == 8 && op == 0 && sz >= 32) {
            // wl_shm_pool.create_buffer
            WlBufDesc bd;
            bd.id     = *(const uint32_t *)(buf + pos + 8);
            bd.offset = *(const uint32_t *)(buf + pos + 12);
            bd.w      = *(const uint32_t *)(buf + pos + 16);
            bd.h      = *(const uint32_t *)(buf + pos + 20);
            bd.stride = *(const uint32_t *)(buf + pos + 24);
            int replaced = 0;
            for (int i = 0; i < g_wl_buf_count; i++) {
                if (g_wl_bufs[i].id == bd.id) { g_wl_bufs[i] = bd; replaced = 1; break; }
            }
            if (!replaced) {
                if (g_wl_buf_count < 256) {
                    g_wl_bufs[g_wl_buf_count++] = bd;
                } else {
                    memmove(&g_wl_bufs[0], &g_wl_bufs[64], sizeof(WlBufDesc) * 192);
                    g_wl_bufs[192] = bd;
                    g_wl_buf_count = 193;
                }
            }
        } else if (op == 0 && sz == 8 && obj >= 9 && obj != 12 && obj != 13 && obj != 14 && obj != 15) {
            // wl_buffer.destroy
            for (int i = 0; i < g_wl_buf_count; i++) {
                if (g_wl_bufs[i].id == obj) {
                    if (g_last_buf_id == obj) g_last_buf_id = 0;
                    g_wl_bufs[i] = g_wl_bufs[g_wl_buf_count - 1];
                    g_wl_buf_count--;
                    break;
                }
            }
        } else if (obj == 12 && op == 1 && sz >= 12) {
            // wl_surface.attach
            g_pending_buf_id = *(const uint32_t *)(buf + pos + 8);
        } else if (obj == 12 && op == 3 && sz >= 12) {
            // wl_surface.frame
            g_pending_frame_cb = *(const uint32_t *)(buf + pos + 8);
        } else if (obj == 12 && op == 6) {
            // wl_surface.commit
            if (!g_hwnd) {
                win32_ensure_window();
                queue_xdg_configure((uint32_t)g_win_w, (uint32_t)g_win_h);
            }
            if (g_pending_buf_id) {
                win32_present_buffer(g_pending_buf_id);
                g_pending_buf_id = 0;
            }
        } else if (obj == 14 && op == 2 && sz >= 12) {
            // xdg_toplevel.set_title
            uint32_t slen = *(const uint32_t *)(buf + pos + 8);
            if (g_hwnd && slen > 0 && 12 + slen <= sz) {
                char title[256];
                size_t copy = slen < sizeof(title) ? slen : sizeof(title) - 1;
                memcpy(title, buf + pos + 12, copy);
                title[copy] = '\0';
                SetWindowTextA(g_hwnd, title);
            }
        }
        pos += sz;
    }
}

static void win32_pump_messages(void) {
    MSG msg;
    while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    if (g_pending_cfg_w >= 64 && g_pending_cfg_h >= 64) {
        queue_xdg_configure((uint32_t)g_pending_cfg_w, (uint32_t)g_pending_cfg_h);
        g_pending_cfg_w = 0;
        g_pending_cfg_h = 0;
    }
}

// -----------------------------------------------------------------------------
// Linux AArch64 Syscall Dispatcher -> Native Windows APIs
// -----------------------------------------------------------------------------
static uint64_t g_prof_ns[24] = {0};
static uint64_t g_prof_cnt[24] = {0};

static void dump_prof_if_any(void) {
    int any = 0;
    for (int i = 0; i < 24; i++) if (g_prof_cnt[i]) any = 1;
    if (!any) return;
    const char *names[24] = {
        "P0_setup", "P1_vtx", "P2_bin", "P3_shad", "P4_pbr",
        "P5_taa", "P6_mblur", "P7_grade", "P8_dof", "P9_gtao",
        "P10_b0", "P10_b1", "P10_b2", "P10_b3", "P10_b4",
        "P11_fx0", "P11_fx1", "P11_fx2", "P12_cloth", "P19_other",
        "P20_other", "P21_other", "P22_other", "P23_other"
    };
    double tot = 0;
    for (int i = 0; i < 24; i++) if (g_prof_cnt[i]) tot += (double)g_prof_ns[i] / (double)g_prof_cnt[i];
    fprintf(stderr, "=== PHASE PROFILE (avg us/frame, sum=%.1f us) ===\n", tot / 1000.0);
    for (int i = 0; i < 24; i++) {
        if (g_prof_cnt[i]) {
            double avg = (double)g_prof_ns[i] / (double)g_prof_cnt[i] / 1000.0;
            fprintf(stderr, "  %-10s : %7.1f us (%4.1f%%)  [n=%llu]\n",
                    names[i], avg, (tot > 0 ? 100.0 * avg / (tot / 1000.0) : 0.0),
                    (unsigned long long)g_prof_cnt[i]);
        }
    }
    fflush(stderr);
}

void win32_syscall_dispatch(Win32RegFrame *f) {
    uint64_t nr = f->x[8];
    int64_t ret = 0;
    if (g_trace) {
        fprintf(stderr, "[SVC] nr=%llu x0=0x%llX x1=0x%llX x2=0x%llX sp=0x%llX\n",
                (unsigned long long)nr, (unsigned long long)f->x[0],
                (unsigned long long)f->x[1], (unsigned long long)f->x[2],
                (unsigned long long)f->x[31]);
        fflush(stderr);
    }

    switch (nr) {
        case 46: { // ftruncate(fd, len)
            if (f->x[0] == FD_WL_MEMFD) {
                g_shm_size = (size_t)f->x[1];
                ret = 0;
            } else {
                ret = 0;
            }
            break;
        }
        case 56: { // openat(dirfd, path, flags, mode)
            const char *path = (const char *)(uintptr_t)f->x[1];
            uint32_t flags = (uint32_t)f->x[2];
            HANDLE h = INVALID_HANDLE_VALUE;
            if (flags & 0x41) { // O_WRONLY | O_CREAT | O_TRUNC
                h = CreateFileA(path, GENERIC_WRITE, FILE_SHARE_READ, NULL,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
            } else {
                h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            }
            if (h == INVALID_HANDLE_VALUE) {
                ret = -2; // -ENOENT
            } else {
                int fd = alloc_fd(h);
                if (fd < 0) { CloseHandle(h); ret = -24; }
                else ret = fd;
            }
            break;
        }
        case 57: { // close(fd)
            int fd = (int)f->x[0];
            if (fd >= 3 && fd < 240) {
                EnterCriticalSection(&g_fd_lock);
                if (g_fds[fd] != INVALID_HANDLE_VALUE) {
                    CloseHandle(g_fds[fd]);
                    g_fds[fd] = INVALID_HANDLE_VALUE;
                }
                LeaveCriticalSection(&g_fd_lock);
            }
            ret = 0;
            break;
        }
        case 62: { // lseek(fd, offset, SEEK_SET): the texture streamer jumps around its page file
            int fd = (int)f->x[0];
            HANDLE h = (fd >= 3 && fd < 240) ? g_fds[fd] : INVALID_HANDLE_VALUE;
            LARGE_INTEGER to, at;
            to.QuadPart = (LONGLONG)f->x[1];
            if (h == INVALID_HANDLE_VALUE) ret = -9; // -EBADF
            else if (f->x[2] != 0 || !SetFilePointerEx(h, to, &at, FILE_BEGIN)) ret = -22; // -EINVAL
            else ret = (int64_t)at.QuadPart;
            break;
        }
        case 63: { // read(fd, buf, count)
            int fd = (int)f->x[0];
            uint8_t *dst = (uint8_t *)(uintptr_t)f->x[1];
            size_t want = (size_t)f->x[2];
            HANDLE h = (fd == 0) ? GetStdHandle(STD_INPUT_HANDLE)
                     : (fd >= 3 && fd < 240) ? g_fds[fd] : INVALID_HANDLE_VALUE;
            if (h == INVALID_HANDLE_VALUE) {
                ret = -9; // -EBADF
            } else {
                size_t total = 0;
                while (total < want) {
                    DWORD chunk = (want - total > 0x4000000u) ? 0x4000000u : (DWORD)(want - total);
                    DWORD got = 0;
                    if (!ReadFile(h, dst + total, chunk, &got, NULL) || got == 0) break;
                    total += got;
                }
                ret = (int64_t)total;
            }
            break;
        }
        case 64: { // write(fd, buf, count)
            int fd = (int)f->x[0];
            const uint8_t *src = (const uint8_t *)(uintptr_t)f->x[1];
            size_t len = (size_t)f->x[2];
            HANDLE h = (fd == 1) ? GetStdHandle(STD_OUTPUT_HANDLE)
                     : (fd == 2) ? GetStdHandle(STD_ERROR_HANDLE)
                     : (fd >= 3 && fd < 240) ? g_fds[fd] : INVALID_HANDLE_VALUE;
            if (h == INVALID_HANDLE_VALUE) {
                ret = -9;
            } else {
                size_t total = 0;
                while (total < len) {
                    DWORD chunk = (len - total > 0x4000000u) ? 0x4000000u : (DWORD)(len - total);
                    DWORD put = 0;
                    if (!WriteFile(h, src + total, chunk, &put, NULL) || put == 0) break;
                    total += put;
                }
                ret = (int64_t)total;
            }
            break;
        }
        case 67: { // pread64(fd, buf, count, offset) -> thread-safe OVERLAPPED ReadFile
            int fd = (int)f->x[0];
            uint8_t *dst = (uint8_t *)(uintptr_t)f->x[1];
            size_t want = (size_t)f->x[2];
            uint64_t off = f->x[3];
            HANDLE h = (fd >= 3 && fd < 240) ? g_fds[fd] : INVALID_HANDLE_VALUE;
            if (h == INVALID_HANDLE_VALUE) {
                ret = -9; // -EBADF
            } else {
                size_t total = 0;
                while (total < want) {
                    DWORD chunk = (want - total > 0x4000000u) ? 0x4000000u : (DWORD)(want - total);
                    DWORD got = 0;
                    OVERLAPPED ov;
                    memset(&ov, 0, sizeof(ov));
                    uint64_t cur = off + total;
                    ov.Offset = (DWORD)(cur & 0xFFFFFFFFULL);
                    ov.OffsetHigh = (DWORD)(cur >> 32);
                    if (!ReadFile(h, dst + total, chunk, &got, &ov) || got == 0) break;
                    total += got;
                }
                ret = (int64_t)total;
            }
            break;
        }
        case 94: { // exit_group(code)
            win32_stop_audio();
            stop_and_dump_flame();
            dump_prof_if_any();
            set_mouse_lock(0);
            ExitProcess((UINT)f->x[0]);
            break;
        }
        case 98: { // futex(uaddr, op, val, ...)
            volatile uint32_t *uaddr = (volatile uint32_t *)(uintptr_t)f->x[0];
            uint32_t op = ((uint32_t)f->x[1]) & 0x7Fu;
            uint32_t val = (uint32_t)f->x[2];
            if (op == 0) { // FUTEX_WAIT
                WaitOnAddress((volatile VOID *)uaddr, &val, 4, INFINITE);
                ret = 0;
            } else if (op == 1) { // FUTEX_WAKE
                if (val == 1) WakeByAddressSingle((PVOID)uaddr);
                else WakeByAddressAll((PVOID)uaddr);
                ret = (int64_t)val;
            } else {
                ret = 0;
            }
            break;
        }
        case 113: { // clock_gettime(clk_id, timespec*)
            LARGE_INTEGER now;
            QueryPerformanceCounter(&now);
            int64_t *ts = (int64_t *)(uintptr_t)f->x[1];
            ts[0] = now.QuadPart / g_qpc_freq;
            ts[1] = ((now.QuadPart % g_qpc_freq) * 1000000000LL) / g_qpc_freq;
            ret = 0;
            break;
        }
        case 122: { // sched_setaffinity(pid, cpusetsize, mask*) -> real Windows cluster pinning!
            const uint64_t *mask_ptr = (const uint64_t *)(uintptr_t)f->x[2];
            if (mask_ptr && *mask_ptr) {
                DWORD_PTR proc_mask = 0, sys_mask = 0;
                if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
                    DWORD_PTR req = (DWORD_PTR)(*mask_ptr) & proc_mask;
                    if (req) {
                        SetThreadAffinityMask(GetCurrentThread(), req);
                        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                        if (t_eng_tid >= 0 && t_eng_tid < FLAME_MAX_THREADS) {
                            g_eng_cpu[t_eng_tid] = __builtin_ctzll((unsigned long long)req);
                        }
                    }
                }
            }
            ret = 0;
            break;
        }
        case 198: { // socket(AF_UNIX, SOCK_STREAM, 0)
            ret = FD_WL_SOCK;
            break;
        }
        case 203: { // connect(wl_sock, ...)
            g_rx_len = 0;
            queue_wl_global(1, "wl_compositor", 4);
            queue_wl_global(2, "wl_shm", 1);
            queue_wl_global(3, "xdg_wm_base", 1);
            queue_wl_global(4, "wp_viewporter", 1);
            queue_wl_global(5, "wl_seat", 1);
            queue_wl_global(6, "zwp_relative_pointer_manager_v1", 1);
            queue_wl_global(7, "zwp_pointer_constraints_v1", 1);
            queue_wl_callback_done(3);
            ret = 0;
            break;
        }
        case 206: { // sendto(wl_sock, buf, len, ...)
            const uint8_t *buf = (const uint8_t *)(uintptr_t)f->x[1];
            size_t len = (size_t)f->x[2];
            wl_parse_tx(buf, len);
            ret = (int64_t)len;
            break;
        }
        case 207: { // recvfrom(wl_sock, buf, max, flags, ...)
            uint8_t *dst = (uint8_t *)(uintptr_t)f->x[1];
            size_t max_len = (size_t)f->x[2];
            uint32_t flags = (uint32_t)f->x[3];
            int nonblock = (flags & 0x40u) != 0;

            win32_pump_messages();
            if (g_rx_len == 0 && !nonblock) {
                if (g_pending_frame_cb != 0 && !g_win_closed) {
                    DwmFlush();
                    win32_pump_messages();
                    uint32_t cb = g_pending_frame_cb;
                    g_pending_frame_cb = 0;
                    queue_wl_callback_done(cb);
                } else if (!g_win_closed) {
                    Sleep(1);
                    win32_pump_messages();
                }
            }
            if (g_rx_len > 0) {
                size_t n = g_rx_len < max_len ? g_rx_len : max_len;
                memcpy(dst, g_rx_buf, n);
                if (n < g_rx_len) {
                    memmove(g_rx_buf, g_rx_buf + n, g_rx_len - n);
                }
                g_rx_len -= n;
                ret = (int64_t)n;
            } else if (g_win_closed) {
                ret = 0; // EOF -> clean_exit
            } else {
                ret = -11; // -EAGAIN
            }
            break;
        }
        case 211: { // sendmsg(wl_sock, msghdr, 0)
            ret = 16;
            break;
        }
        case 220: { // clone(flags, child_stack, ...)
            WorkerStartArgs *args = (WorkerStartArgs *)malloc(sizeof(WorkerStartArgs));
            args->worker_pc = g_blob_base + SYM_WORKER_ENTRY;
            args->child_sp  = (void *)(uintptr_t)f->x[1];
            args->tid       = f->x[28];
            memcpy(args->regs, f->x, sizeof(args->regs));
            DWORD win_tid = 0;
            HANDLE ht = CreateThread(NULL, 65536, win32_worker_thread_proc, args, 0, &win_tid);
            if (ht) {
                if (g_flame_out && args->tid < FLAME_MAX_THREADS) {
                    g_eng_threads[args->tid] = ht;
                    InterlockedExchange(&g_flame_ready, 1);
                } else {
                    CloseHandle(ht);
                }
                ret = (int64_t)(win_tid ? win_tid : 1);
            } else {
                free(args);
                ret = -12;
            }
            break;
        }
        case 222: { // mmap(addr, len, prot, flags, fd, off)
            size_t len = (size_t)f->x[1];
            uint32_t prot = (uint32_t)f->x[2];
            int fd = (int)(int64_t)f->x[4];
            DWORD win_prot = (prot & 4u) ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE;
            void *p = VirtualAlloc(NULL, len, MEM_COMMIT | MEM_RESERVE, win_prot);
            if (!p) {
                ret = -12; // -ENOMEM
            } else {
                if (len == (size_t)ENGINE_ARENA_BYTES && g_arena_base == NULL) {
                    g_arena_base = (uint8_t *)p;
                    g_state_base = g_arena_base + ENGINE_OFF_STATE;
                    g_wpool_base = (uint64_t)(uintptr_t)(g_arena_base + ENGINE_OFF_WSTACK);
                }
                if (fd == FD_WL_MEMFD) {
                    g_shm_base = (uint8_t *)p;
                    g_shm_size = len;
                }
                ret = (int64_t)(uintptr_t)p;
            }
            break;
        }
        case 233: { // madvise: MADV_DONTNEED (4) drops the pages of an evicted texture tile, the rest are hints
            if (f->x[2] == 4) {
                void *p = (void *)(uintptr_t)f->x[0];
                size_t len = (size_t)f->x[1];
                VirtualFree(p, len, MEM_DECOMMIT);
                VirtualAlloc(p, len, MEM_COMMIT, PAGE_READWRITE);
            }
            ret = 0;
            break;
        }
        case 279: { // memfd_create
            ret = FD_WL_MEMFD;
            break;
        }
        case 900: { // Custom Win32 FlushInstructionCache(ptr, len) for Lua JIT!
            FlushInstructionCache(GetCurrentProcess(), (LPCVOID)(uintptr_t)f->x[0], (SIZE_T)f->x[1]);
            ret = 0;
            break;
        }
        case 905: { // Optional phase profiler: x0 = phase_slot (0..23), x1 = delta_ns
            uint64_t slot = f->x[0];
            if (slot < 24) {
                g_prof_ns[slot] += f->x[1];
                g_prof_cnt[slot]++;
            }
            ret = 0;
            break;
        }
        default: {
            fprintf(stderr, "[neon3d_win64] Unhandled syscall %llu\n", (unsigned long long)nr);
            ret = -38; // -ENOSYS
            break;
        }
    }

    f->x[0] = (uint64_t)ret;
}

int main(int argc, char **argv) {
    // True Per-Monitor V2 DPI awareness for multi-monitor mixed-DPI setups (100% / 150% / 175%)
    enable_per_monitor_v2_dpi();
    AddVectoredExceptionHandler(1, neon3d_veh);
    g_trace = (getenv("NEON3D_TRACE") != NULL);

    InitializeCriticalSection(&g_fd_lock);
    for (int i = 0; i < MAX_FDS; i++) g_fds[i] = INVALID_HANDLE_VALUE;

    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    g_qpc_freq = freq.QuadPart ? freq.QuadPart : 1;

    // Record main thread TEB at slot 0
    t_eng_tid = 0;
    g_teb_table[0] = (uint64_t)(uintptr_t)NtCurrentTeb();
    for (int i = 0; i < FLAME_MAX_THREADS; i++) g_eng_cpu[i] = -1;
    g_flame_out = getenv("NEON3D_FLAME_OUT");
    if (g_flame_out && g_flame_out[0]) {
        g_flame_hist = (uint32_t *)calloc((size_t)FLAME_MAX_THREADS * FLAME_WORDS, sizeof(uint32_t));
        DuplicateHandle(GetCurrentProcess(), GetCurrentThread(),
                        GetCurrentProcess(), &g_eng_threads[0],
                        THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                        FALSE, 0);
        g_flame_sampler_thread = CreateThread(NULL, 65536, flame_sampler_proc, NULL, 0, NULL);
    } else {
        g_flame_out = NULL;
    }

    // Locate neon3d_win32_blob.bin next to executable (or in build/)
    char exe_path[MAX_PATH];
    GetModuleFileNameA(NULL, exe_path, MAX_PATH);
    char *slash = strrchr(exe_path, '\\');
    char blob_path[MAX_PATH];
    if (slash) {
        *(slash + 1) = '\0';
        snprintf(blob_path, sizeof(blob_path), "%sneon3d_win32_blob.bin", exe_path);
    } else {
        snprintf(blob_path, sizeof(blob_path), "build\\neon3d_win32_blob.bin");
    }

    FILE *fp = fopen(blob_path, "rb");
    if (!fp) fp = fopen("build\\neon3d_win32_blob.bin", "rb");
    if (!fp) {
        fprintf(stderr, "Failed to open engine blob: %s\n", blob_path);
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz != (long)BLOB_TOTAL_SIZE) {
        fprintf(stderr, "Blob size mismatch: got %ld, expected %u\n", sz, (unsigned)BLOB_TOTAL_SIZE);
        fclose(fp);
        return 1;
    }

    // Allocate RWX memory for the 98 KiB AArch64 engine blob
    g_blob_base = (uint8_t *)VirtualAlloc(NULL, (size_t)sz, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!g_blob_base) {
        fprintf(stderr, "VirtualAlloc failed for engine blob\n");
        fclose(fp);
        return 1;
    }
    if (fread(g_blob_base, 1, (size_t)sz, fp) != (size_t)sz) {
        fprintf(stderr, "Failed to read engine blob\n");
        fclose(fp);
        return 1;
    }
    fclose(fp);

    // Patch win32_host_entry_ptr inside the blob
    uint64_t entry_ptr = (uint64_t)(uintptr_t)&win32_host_entry;
    memcpy(g_blob_base + SYM_WIN32_HOST_ENTRY_PTR, &entry_ptr, 8);
    FlushInstructionCache(GetCurrentProcess(), g_blob_base, (size_t)sz);

    // Parse host-side audio flags (--bgm <wav>, --audio <wav>, --proc-only, --audio-demo <out.wav>)
    // and forward all other arguments to the AArch64 engine's Linux-format initial stack.
    const char *audio_demo_out = NULL;
    char *fwd_argv[252];
    int fwd_argc = 0;
    fwd_argv[fwd_argc++] = argv[0];
    for (int i = 1; i < argc && fwd_argc < 250; i++) {
        if ((strcmp(argv[i], "--bgm") == 0 || strcmp(argv[i], "--audio") == 0) && i + 1 < argc) {
            g_bgm_wav_path = argv[++i];
        } else if (strcmp(argv[i], "--no-bgm") == 0) {
            g_no_bgm = 1;
        } else if (strcmp(argv[i], "--no-ambience") == 0) {
            g_no_ambience = 1;
        } else if (strcmp(argv[i], "--proc-only") == 0) {
            g_audio_proc_only = 1;
        } else if (strcmp(argv[i], "--audio-demo") == 0 && i + 1 < argc) {
            audio_demo_out = argv[++i];
        } else {
            fwd_argv[fwd_argc++] = argv[i];
        }
    }

    if (audio_demo_out) {
        return run_audio_demo_wav(audio_demo_out);
    }

    // Build Linux-format initial stack frame [argc, argv[0], ..., argv[argc-1], NULL]
    // directly on the pre-committed 4 MiB main stack!
    volatile uint64_t linux_stack[256];
    int n = fwd_argc;
    linux_stack[0] = (uint64_t)n;
    for (int i = 0; i < n; i++) {
        linux_stack[1 + i] = (uint64_t)(uintptr_t)fwd_argv[i];
    }
    linux_stack[1 + n] = 0;

    void *linux_sp = (void *)((uintptr_t)linux_stack & ~(uintptr_t)15);
    if ((uintptr_t)linux_sp != (uintptr_t)linux_stack) {
        memmove(linux_sp, (const void *)linux_stack, (size_t)(n + 2) * 8);
    }

    win32_enter_start(g_blob_base + SYM__START, linux_sp);
    return 0;
}
