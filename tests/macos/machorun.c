/* TEST TOOL ONLY, never shipped: runs build/neon3d_m4 (macOS arm64 Mach-O) in a Linux aarch64 process, so the macOS host code can be
 * checked without a Mac. The system libraries are small stand-ins. It is stricter than macOS where that finds bugs:
 *   - after every library call all registers a callee may destroy ARE destroyed, x18 included
 *   - JIT memory is writable or executable, never both (pthread_jit_write_protect_np)
 *   - an import that has no stand-in stops the run with its name
 *   - a string from stringWithUTF8String: is dead once its autorelease pool is popped; using it afterwards stops the run
 *   - MR_SOUND_WAIT=<s>: AudioQueueStart returns only after that many seconds, as with a sleeping display
 *
 *   gcc -O1 -g -o /tmp/machorun tests/macos/machorun.c -lpthread -lm
 *   MR_FRAMES=120 MR_SHOT=60:/tmp/a.ppm MR_PCM=/tmp/a.raw MR_EVENTS=/tmp/ev.txt /tmp/machorun build/neon3d_m4 <game arguments>
 *
 * MR_EVENTS, one event a line: <frame> <NSEventType> <keyCode or modifierFlags> <dx> <dy>;  "<frame> resize <w> <h>";  "<frame> inactive"
 * The window closes after MR_FRAMES pictures. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
#define LOG(...) do { if (verbose) fprintf(stderr, "[mr] " __VA_ARGS__); } while (0)
static int verbose, frames, max_frames = 120, inactive;
static u8 *image; static u64 text_va, start_time;
static u64 now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }

/* ---- libSystem ---- */
static int m_open(const char *p, int fl) { int r = open(p, fl & 0x200 ? O_WRONLY | O_CREAT | O_TRUNC : O_RDONLY, 0644); LOG("open %s -> %d\n", p, r); return r; }
static void *jit; static size_t jit_len; static int jit_x = -1, jit_flips;
static void *m_mmap(void *a, size_t n, int prot, int fl, int fd, long off) {
    if (fd != -1 || !(fl & 0x1000)) { fprintf(stderr, "mmap flags %x fd %d not expected\n", fl, fd); abort(); }
    if ((prot & 4) && !(fl & 0x800)) { fprintf(stderr, "PROT_EXEC without MAP_JIT: macOS refuses\n"); return MAP_FAILED; }
    void *r = mmap(a, n, prot & 4 ? PROT_READ | PROT_EXEC : prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (prot & 4) { jit = r; jit_len = n; jit_x = 1; }
    LOG("mmap %zu MiB prot %d flags %x -> %p\n", n >> 20, prot, fl, r); return r;
}
static void m_jitwp(int on) { if (jit && jit_x != on) { mprotect(jit, jit_len, on ? PROT_READ | PROT_EXEC : PROT_READ | PROT_WRITE); jit_x = on; jit_flips++; LOG("jit %s\n", on ? "execute" : "write"); } }
static void m_icache(void *p, size_t n) { LOG("icache %p %zu\n", p, n); __builtin___clear_cache((char *)p, (char *)p + n); }
static int m_clock(int id, struct timespec *t) { if (id != 8) { fprintf(stderr, "clock id %d\n", id); abort(); } return clock_gettime(CLOCK_MONOTONIC, t); }
static int m_qos(u32 c, int rel) { LOG("qos %x %d\n", c, rel); return 0; }
static int m_wait(u32 *a, u64 v, size_t n, u32 fl) { if (n != 4) abort(); return syscall(SYS_futex, a, FUTEX_WAIT_PRIVATE, (u32)v, NULL, NULL, 0); }
static int m_wake1(u32 *a, size_t n, u32 fl) { return syscall(SYS_futex, a, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0); }
static int m_wakeall(u32 *a, size_t n, u32 fl) { return syscall(SYS_futex, a, FUTEX_WAKE_PRIVATE, 1 << 30, NULL, NULL, 0); }
static u32 m_self(void) { return 0x100 + (u32)syscall(SYS_gettid); }
static int m_fail(void) { return 5; }
static char *m_getenv(const char *n) { return getenv(n); }
static void pcm_report(void);
static void m_exit(int c) { pcm_report(); fprintf(stderr, "[mr] _exit(%d) after %d pictures, %.2f s, jit flips %d\n", c, frames, (now_ns() - start_time) / 1e9, jit_flips); _exit(c); }

/* ---- a tiny AppKit ---- */
struct obj { const char *name; int dead; };
static struct obj O_app = {"NSApplication"}, O_win = {"NSWindow"}, O_str = {"NSString"}, O_cur = {"NSCursor"}, O_tx = {"CATransaction"}, O_view = {"view"}, O_layer = {"layer"}, O_ev = {"event"}, O_other = {"?"};
static double win_w = 1280, win_h = 720; static int pools, cursor_hidden, contents;
struct ev { int frame, type; u64 code; double dx, dy; int w, h, kind; } evs[4096], cur; static int nev, iev;
struct img { size_t w, h, stride; const u8 *p; int refs; }; struct prov { const u8 *p; size_t n; int refs; };
static struct img *shown; static int shot_at = -1; static char shot_path[512];
static void shot(struct img *i) {
    FILE *f = fopen(shot_path, "wb"); fprintf(f, "P6\n%zu %zu\n255\n", i->w, i->h);
    for (size_t y = 0; y < i->h; y++) for (size_t x = 0; x < i->w; x++) { const u8 *q = i->p + y * i->stride + x * 4; fputc(q[2], f); fputc(q[1], f); fputc(q[0], f); }
    fclose(f); LOG("picture %d saved\n", frames);
}
static void *m_class(const char *n) { struct obj *t[] = {&O_app, &O_win, &O_str, &O_cur, &O_tx}; for (int i = 0; i < 5; i++) if (!strcmp(n, t[i]->name)) return t[i]; fprintf(stderr, "class %s?\n", n); return &O_other; }
static struct obj strs[256]; static int nstrs, live0[64];
static struct obj *new_str(void) { struct obj *o = &strs[nstrs++]; o->name = "string"; return o; }
static const char *m_sel(const char *n) { return n; }
static int drops(struct img *i) { if (--i->refs == 0) { free(i); return 1; } return 0; }
u64 msg_impl(struct obj *o, const char *s, u64 a2, u64 a3, u64 a4, u64 a5, double *d, double d0, double d1, double d2, double d3) {
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
    if (!o) return 0;
#define S(x) (!strcmp(s, x))
    if (S("sharedApplication")) return (u64)&O_app;
    if (o->dead) { fprintf(stderr, "[mr] message %s to a string that was freed with its pool\n", s); abort(); }
    if (S("alloc")) return o == &O_str ? (u64)new_str() : (u64)&O_win;
    if (S("initWithUTF8String:")) { ((struct obj *)o)->dead = 0; o->name = "own string"; return (u64)o; }
    if (S("initWithContentRect:styleMask:backing:defer:")) { win_w = d2; win_h = d3; LOG("window %g x %g at %g,%g style %lu backing %lu\n", d2, d3, d0, d1, a2, a3); return (u64)&O_win; }
    if (S("contentView")) return (u64)&O_view;
    if (S("layer")) return (u64)&O_layer;
    if (S("stringWithUTF8String:")) return (u64)new_str();
    if (S("setTitle:")) return 0;
    if (S("isVisible")) return frames < max_frames;
    if (S("isActive")) return !inactive;
    if (S("bounds")) { d[0] = d[1] = 0; d[2] = win_w; d[3] = win_h; return 0; }
    if (S("setContents:")) { struct img *i = (struct img *)a2; i->refs++; if (shown) drops(shown); shown = i; frames++; if (frames == shot_at) shot(i); contents++; return 0; }
    if (S("hide")) { cursor_hidden++; return 0; }
    if (S("unhide")) { cursor_hidden--; return 0; }
    if (S("nextEventMatchingMask:untilDate:inMode:dequeue:")) {
        if (((struct obj *)a4)->dead) { fprintf(stderr, "[mr] the run loop mode is a string that was freed with its pool\n"); abort(); }
        while (iev < nev && evs[iev].frame <= frames) { cur = evs[iev++]; if (cur.kind == 1) { win_w = cur.w; win_h = cur.h; continue; } if (cur.kind == 2) { inactive = 1; continue; } LOG("event type %d code %lx at picture %d\n", cur.type, cur.code, frames); return (u64)&O_ev; }
        return 0; }
    if (S("type")) return cur.type;
    if (S("keyCode") || S("modifierFlags")) return cur.code;
    if (S("isARepeat")) return 0;
    if (S("deltaX")) { d[0] = cur.dx; return 0; }
    if (S("deltaY")) { d[0] = cur.dy; return 0; }
    if (!S("flush")) { LOG("[%s %s] %lx\n", o->name, s, a2); }
    return 0;
}
__asm__(".globl m_msg\nm_msg:\n stp x29,x30,[sp,#-48]!\n mov x29,sp\n add x6,sp,#16\n bl msg_impl\n ldp d0,d1,[sp,#16]\n ldp d2,d3,[sp,#32]\n ldp x29,x30,[sp],#48\n ret\n"); void m_msg(void);
static void *m_push(void) { live0[pools & 63] = nstrs; pools++; return (void *)0x7001; }
static void m_pop(void *p) { if (p != (void *)0x7001) { fprintf(stderr, "autorelease pool %p popped, never pushed\n", p); abort(); } pools--; for (int i = live0[pools & 63]; i < nstrs; i++) if (!strcmp(strs[i].name, "string")) strs[i].dead = 1; }

/* ---- CoreGraphics ---- */
static void *m_cs(void) { return (void *)0x5001; }
static struct prov *m_prov(void *i, const u8 *p, size_t n) { struct prov *r = malloc(sizeof *r); *r = (struct prov){p, n, 1}; return r; }
static void m_provrel(struct prov *p) { if (--p->refs == 0) free(p); }
static struct img *m_img(size_t w, size_t h, size_t bc, size_t bp, size_t stride, void *cs, u32 info, struct prov *p) {
    if (bc != 8 || bp != 32 || cs != (void *)0x5001 || info != 0x2006 || stride * h > p->n) { fprintf(stderr, "CGImageCreate(%zu %zu %zu %zu %zu %p %x)\n", w, h, bc, bp, stride, cs, info); abort(); }
    struct img *i = malloc(sizeof *i); *i = (struct img){w, h, stride, p->p, 1}; return i;
}
static void m_imgrel(struct img *i) { drops(i); }
static double m_refresh(void) { return getenv("MR_HZ") ? atof(getenv("MR_HZ")) : 100.0; }
static void *m_mode(void) { return (void *)0x6001; }
static u32 m_one(void) { return 1; }
static int m_zero(void) { return 0; }

/* ---- AudioToolbox: a thread that plays at 48 kHz, into a file if MR_PCM is set ---- */
struct aqb { u32 cap, pad; void *data; u32 bytes, pad2; void *user; }; typedef void (*aqcb)(void *, void *, struct aqb *);
static struct { aqcb cb; void *u; struct aqb *q[64]; u32 r, w; int run; pthread_t t; FILE *f; double sum; int peak; u64 n, clip; } aq; static pthread_mutex_t aqm = PTHREAD_MUTEX_INITIALIZER;
static int m_aqnew(const void *d, aqcb cb, void *u, void *rl, void *mode, u32 fl, void **out) {
    double sr; u32 v[8]; memcpy(&sr, d, 8); memcpy(v, (u8 *)d + 8, 32); if (sr != 48000 || v[0] != 0x6C70636D || v[1] != 12 || v[2] != 4 || v[3] != 1 || v[4] != 4 || v[5] != 2 || v[6] != 16) { fprintf(stderr, "bad ASBD\n"); abort(); }
    aq.cb = cb; aq.u = u; *out = &aq; if (getenv("MR_PCM")) aq.f = fopen(getenv("MR_PCM"), "wb"); return 0; }
static int m_aqalloc(void *q, u32 n, struct aqb **o) { *o = calloc(1, sizeof **o); (*o)->cap = n; (*o)->data = aligned_alloc(64, n); return 0; }
static int m_aqenq(void *q, struct aqb *b, u32 n, void *d) { if (!b->bytes || b->bytes > b->cap) { fprintf(stderr, "buffer size %u\n", b->bytes); abort(); } pthread_mutex_lock(&aqm); aq.q[aq.w++ & 63] = b; pthread_mutex_unlock(&aqm); return 0; }
static void *aq_thread(void *x) {
    u64 t = now_ns();
    while (aq.run) { struct aqb *b = NULL; pthread_mutex_lock(&aqm); if (aq.r != aq.w) b = aq.q[aq.r++ & 63]; pthread_mutex_unlock(&aqm);
        if (!b) { usleep(1000); continue; }
        int16_t *s = b->data; for (u32 i = 0; i < b->bytes / 2; i++) { int a = abs(s[i]); aq.sum += (double)s[i] * s[i]; if (a > aq.peak) aq.peak = a; aq.clip += a >= 32767; } aq.n += b->bytes / 2;
        if (aq.f) fwrite(b->data, 1, b->bytes, aq.f);
        t += b->bytes / 4 * 1000000000ull / 48000; u64 n = now_ns(); if (t > n) usleep((t - n) / 1000); aq.cb(aq.u, &aq, b); }
    return NULL; }
static int m_aqstart(void *q, void *t) { if (getenv("MR_SOUND_WAIT")) sleep(atoi(getenv("MR_SOUND_WAIT"))); aq.run = 1; return pthread_create(&aq.t, NULL, aq_thread, NULL); }
static int m_aqstop(void *q, int now) { if (aq.run) { aq.run = 0; pthread_join(aq.t, NULL); } return 0; }
static void pcm_report(void) { if (aq.f) fclose(aq.f); if (aq.n) fprintf(stderr, "[mr] sound: %.2f s, rms %.0f, peak %d, clipped %lu\n", aq.n / 96000.0, __builtin_sqrt(aq.sum / aq.n), aq.peak, aq.clip); fprintf(stderr, "[mr] pools %d, cursor hidden %d\n", pools, cursor_hidden); }

static struct { const char *n; void *f; } T[] = {
    {"open", m_open}, {"close", close}, {"lseek", lseek}, {"read", read}, {"write", write}, {"pread", pread}, {"mmap", m_mmap}, {"munmap", munmap}, {"clock_gettime", m_clock}, {"pthread_create", pthread_create},
    {"pthread_detach", pthread_detach}, {"pthread_set_qos_class_self_np", m_qos}, {"pthread_jit_write_protect_np", m_jitwp}, {"sys_icache_invalidate", m_icache}, {"os_sync_wait_on_address", m_wait},
    {"os_sync_wake_by_address_any", m_wake1}, {"os_sync_wake_by_address_all", m_wakeall}, {"mach_thread_self", m_self}, {"thread_suspend", m_fail}, {"thread_resume", m_fail}, {"thread_get_state", m_fail}, {"usleep", usleep},
    {"getenv", m_getenv}, {"_exit", m_exit}, {"exit", m_exit}, {"objc_getClass", m_class}, {"sel_registerName", m_sel}, {"objc_msgSend", m_msg}, {"objc_autoreleasePoolPush", m_push}, {"objc_autoreleasePoolPop", m_pop},
    {"CGColorSpaceCreateDeviceRGB", m_cs}, {"CGDataProviderCreateWithData", m_prov}, {"CGDataProviderRelease", m_provrel}, {"CGImageCreate", m_img}, {"CGImageRelease", m_imgrel}, {"CGAssociateMouseAndMouseCursorPosition", m_zero},
    {"CGMainDisplayID", m_one}, {"CGDisplayCopyDisplayMode", m_mode}, {"CGDisplayModeGetRefreshRate", m_refresh}, {"CGDisplayModeRelease", m_zero},
    {"NSApplicationLoad", m_one}, {"CFRelease", m_zero}, {"AudioQueueNewOutput", m_aqnew}, {"AudioQueueAllocateBuffer", m_aqalloc}, {"AudioQueueEnqueueBuffer", m_aqenq}, {"AudioQueueStart", m_aqstart}, {"AudioQueueStop", m_aqstop},
    {"AudioQueueDispose", m_zero}, {"CACurrentMediaTime", m_zero}, {0}};

/* calls x16, then destroys what a callee may destroy (x0 and d0-d3 may hold a result) */
__asm__(".globl thunk\nthunk:\n stp x29,x30,[sp,#-16]!\n mov x29,sp\n blr x16\n movz x17,#0xdead\n movk x17,#0xbeef,lsl #48\n"
    " mov x1,x17\n mov x2,x17\n mov x3,x17\n mov x4,x17\n mov x5,x17\n mov x6,x17\n mov x7,x17\n mov x8,x17\n mov x9,x17\n mov x10,x17\n mov x11,x17\n mov x12,x17\n mov x13,x17\n mov x14,x17\n mov x15,x17\n mov x16,x17\n mov x18,x17\n"
    " dup v4.2d,x17\n dup v5.2d,x17\n dup v6.2d,x17\n dup v7.2d,x17\n dup v16.2d,x17\n dup v17.2d,x17\n dup v18.2d,x17\n dup v19.2d,x17\n dup v20.2d,x17\n dup v21.2d,x17\n dup v22.2d,x17\n dup v23.2d,x17\n dup v24.2d,x17\n dup v25.2d,x17\n"
    " dup v26.2d,x17\n dup v27.2d,x17\n dup v28.2d,x17\n dup v29.2d,x17\n dup v30.2d,x17\n dup v31.2d,x17\n ins v8.d[1],x17\n ins v9.d[1],x17\n ins v10.d[1],x17\n ins v11.d[1],x17\n ins v12.d[1],x17\n ins v13.d[1],x17\n ins v14.d[1],x17\n ins v15.d[1],x17\n"
    " ldp x29,x30,[sp],#16\n ret\n"); void thunk(void);

static void crash(int s, siginfo_t *si, void *c) {
    mcontext_t *m = &((ucontext_t *)c)->uc_mcontext; char b[512];
    int n = snprintf(b, sizeof b, "[mr] signal %d, address %p, pc image+0x%llx, lr image+0x%llx, sp %llx, picture %d\n", s, si->si_addr, m->pc - text_va, m->regs[30] - text_va, m->sp, frames); write(2, b, n);
    for (int i = 0; i < 31; i++) { n = snprintf(b, sizeof b, "x%d=%llx%s", i, m->regs[i], i % 6 == 5 || i == 30 ? "\n" : " "); write(2, b, n); } _exit(139); }

int main(int argc, char **argv, char **envp) {
    if (argc < 2) return fprintf(stderr, "machorun <mach-o> [arguments]\n"), 2;
    verbose = getenv("MR_LOG") != NULL; if (getenv("MR_FRAMES")) max_frames = atoi(getenv("MR_FRAMES"));
    if (getenv("MR_SHOT")) sscanf(getenv("MR_SHOT"), "%d:%511s", &shot_at, shot_path);
    if (getenv("MR_EVENTS")) { FILE *f = fopen(getenv("MR_EVENTS"), "r"); char l[256]; while (f && fgets(l, sizeof l, f) && nev < 4096) { struct ev e = {0}; char w[32];
        if (sscanf(l, "%d %31s", &e.frame, w) < 2 || *l == '#') continue;
        if (!strcmp(w, "resize")) { e.kind = 1; sscanf(l, "%*d %*s %d %d", &e.w, &e.h); } else if (!strcmp(w, "inactive")) e.kind = 2; else { long c = 0; sscanf(l, "%*d %d %li %lf %lf", &e.type, &c, &e.dx, &e.dy); e.code = c; } evs[nev++] = e; } }
    int fd = open(argv[1], O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) return perror(argv[1]), 2;
    image = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); u32 *h = (u32 *)image; if (h[0] != 0xFEEDFACF) return fprintf(stderr, "not a Mach-O 64\n"), 2;
    u8 *p = image + 32; u64 entry = 0, fix = 0, seg_va[8] = {0}; int ns = 0; void *tx = NULL; size_t txn = 0;
    for (u32 i = 0; i < h[4]; i++, p += ((u32 *)p)[1]) { u32 *c = (u32 *)p;
        if (c[0] == 0x19) { u64 *q = (u64 *)(p + 24); u64 va = q[0], n = q[1], off = q[2], fn = q[3]; seg_va[ns++] = va; int prot = ((u32 *)(p + 60))[0]; if (!prot) continue;
            void *m = mmap((void *)va, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0); if (m != (void *)va) return perror("segment"), 2;
            memcpy(m, image + off, fn); if (prot & 4) { text_va = va; tx = m; txn = n; } }
        else if (c[0] == 0x80000034) fix = c[2]; else if (c[0] == 0x80000028) entry = *(u64 *)(p + 8); }
    u32 *f = (u32 *)(image + fix); u8 *starts = (u8 *)f + f[1]; u32 *imp = (u32 *)((u8 *)f + f[2]); char *sy = (char *)f + f[3]; u32 nseg = *(u32 *)starts;
    u32 *stubs = mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); int nb = 0;
    for (u32 s = 0; s < nseg; s++) { u32 o = ((u32 *)starts)[1 + s]; if (!o) continue; u8 *ss = starts + o; u16 pc = *(uint16_t *)(ss + 20), psz = *(uint16_t *)(ss + 4);
        for (u32 pg = 0; pg < pc; pg++) { u16 b = *(uint16_t *)(ss + 22 + 2 * pg); if (b == 0xFFFF) continue;
            u64 *w = (u64 *)(seg_va[s] + (u64)pg * psz + b); for (;;) { u64 v = *w, next = (v >> 51) & 0xFFF; if (!(v >> 63)) return fprintf(stderr, "rebase not expected\n"), 2;
                const char *n = sy + (imp[v & 0xFFFFFF] >> 9) + 1; int k = 0; while (T[k].n && strcmp(T[k].n, n)) k++; if (!T[k].n) return fprintf(stderr, "[mr] no stand-in for %s\n", n), 2;
                u32 *t = stubs + nb * 8; t[0] = 0x58000090; t[1] = 0x580000B1; t[2] = 0xD61F0220; t[3] = 0xD503201F; *(void **)(t + 4) = T[k].f; *(void **)(t + 6) = (void *)thunk; *w = (u64)t; nb++;
                if (!next) break;
                w += next / 2; } } }
    mprotect(stubs, 65536, PROT_READ | PROT_EXEC); __builtin___clear_cache((char *)stubs, (char *)stubs + 65536); mprotect(tx, txn, PROT_READ | PROT_EXEC); __builtin___clear_cache(tx, (char *)tx + txn);
    LOG("%d imports bound, entry image+0x%lx\n", nb, entry);
    static u8 alt[65536]; stack_t ss = {.ss_sp = alt, .ss_size = sizeof alt}; sigaltstack(&ss, NULL); struct sigaction sa = {.sa_sigaction = crash, .sa_flags = SA_SIGINFO | SA_ONSTACK}; int sg[] = {SIGSEGV, SIGBUS, SIGILL, SIGTRAP}; for (int i = 0; i < 4; i++) sigaction(sg[i], &sa, NULL);
    start_time = now_ns(); return ((int (*)(int, char **, char **))(text_va + entry))(argc - 1, argv + 1, envp);
}
