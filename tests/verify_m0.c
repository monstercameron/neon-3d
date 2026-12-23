/*
 * tests/verify_m0.c — Differential oracle test harness for Milestone 0 zerolang bundles.
 * Loads raw zero-packed .bin leaves via mmap(PROT_READ|PROT_EXEC) and verifies exact output
 * against reference math for all Tier A and Tier B bundles.
 */
#define _GNU_SOURCE
#include <arm_acle.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void *load_bin(const char *path, size_t *out_sz) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    if (fstat(fd, &st) < 0) { perror("fstat"); exit(1); }
    size_t sz = (size_t)st.st_size;
    size_t map_sz = (sz + 4095) & ~4095ULL;
    void *m = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    if (read(fd, m, sz) != (ssize_t)sz) { perror("read"); exit(1); }
    close(fd);
    if (mprotect(m, map_sz, PROT_READ | PROT_EXEC) < 0) { perror("mprotect"); exit(1); }
    __builtin___clear_cache((char *)m, (char *)m + sz);
    *out_sz = sz;
    return m;
}

typedef uint64_t (*morton_fn)(uint64_t, uint64_t);
typedef uint64_t (*edge_fn)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
typedef uint64_t (*clamp_fn)(uint64_t, uint64_t, uint64_t);
typedef uint64_t (*clear_fn)(void *, uint64_t);
typedef void     (*fmopa_fn)(const float *, const float *, float *);
typedef uint32_t (*crc_fn)(uint32_t, const uint8_t *, uint64_t);

int main(void) {
    size_t sz = 0;

    /* 1. Tier A: morton4x4_encode */
    morton_fn morton = (morton_fn)load_bin("build/morton4x4_encode.bin", &sz);
    uint8_t seen[16] = {0};
    for (uint64_t y = 0; y < 4; y++) {
        for (uint64_t x = 0; x < 4; x++) {
            uint64_t got = morton(x, y);
            uint64_t exp = (x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2);
            if (got != exp || got >= 16) { fprintf(stderr, "morton fail (%llu,%llu)\n", (unsigned long long)x, (unsigned long long)y); return 1; }
            seen[got] = 1;
        }
    }
    for (int i = 0; i < 16; i++) if (!seen[i]) { fprintf(stderr, "morton not bijective\n"); return 1; }
    printf("[PASS] Tier A morton4x4_encode (%zu B): 16/16 bijective exact\n", sz);

    /* 2. Tier A: edge_eval_28_4 */
    edge_fn edge = (edge_fn)load_bin("build/edge_eval_28_4.bin", &sz);
    if (edge(3, -5, 100, 10, 4) != (uint64_t)(3*10 + (-5)*4 + 100)) { fprintf(stderr, "edge fail\n"); return 1; }
    printf("[PASS] Tier A edge_eval_28_4   (%zu B): exact\n", sz);

    /* 3. Tier A: bbox_clamp_u64 */
    clamp_fn clamp = (clamp_fn)load_bin("build/bbox_clamp_u64.bin", &sz);
    if (clamp(5, 10, 20) != 10 || clamp(15, 10, 20) != 15 || clamp(99, 10, 20) != 20) {
        fprintf(stderr, "clamp fail\n"); return 1;
    }
    printf("[PASS] Tier A bbox_clamp_u64   (%zu B): exact\n", sz);

    /* 4. Tier A: tile_clear_neon */
    clear_fn tclear = (clear_fn)load_bin("build/tile_clear_neon.bin", &sz);
    uint8_t tile[1024] __attribute__((aligned(64)));
    memset(tile, 0xaa, sizeof(tile));
    uint64_t cleared = tclear(tile, sizeof(tile));
    if (cleared != 1024) { fprintf(stderr, "clear len fail\n"); return 1; }
    for (int i = 0; i < 1024; i++) if (tile[i] != 0) { fprintf(stderr, "clear byte fail\n"); return 1; }
    printf("[PASS] Tier A tile_clear_neon  (%zu B): cleared 1024/1024 B\n", sz);

    /* 5. Tier B: ext_sme_fmopa_16x16 */
    fmopa_fn fmopa = (fmopa_fn)load_bin("build/ext_sme_fmopa_16x16.bin", &sz);
    float u[16] __attribute__((aligned(64))), v[16] __attribute__((aligned(64))), out[256] __attribute__((aligned(64)));
    for (int i = 0; i < 16; i++) { u[i] = (float)(i + 1); v[i] = (float)(i + 1); }
    memset(out, 0, sizeof(out));
    fmopa(u, v, out);
    for (int r = 0; r < 16; r++) {
        for (int c = 0; c < 16; c++) {
            float exp = (float)((r + 1) * (c + 1));
            if (out[r * 16 + c] != exp) {
                fprintf(stderr, "fmopa mismatch [%d][%d]: got=%f exp=%f\n", r, c, out[r * 16 + c], exp);
                return 1;
            }
        }
    }
    printf("[PASS] Tier B ext_sme_fmopa_16x16 (%zu B): all 256/256 FP32 ZA outputs bit-exact!\n", sz);

    /* 6. Tier B: ext_crc32c_buf vs ACLE __crc32cd reference */
    crc_fn zcrc = (crc_fn)load_bin("build/ext_crc32c_buf.bin", &sz);
    uint32_t got_crc = zcrc(0, (const uint8_t *)out, sizeof(out));
    uint32_t ref_crc = 0;
    for (size_t i = 0; i < sizeof(out); i += 8) {
        uint64_t w; memcpy(&w, (const uint8_t *)out + i, 8);
        ref_crc = __crc32cd(ref_crc, w);
    }
    if (got_crc != ref_crc) { fprintf(stderr, "crc mismatch: got=0x%08x ref=0x%08x\n", got_crc, ref_crc); return 1; }
    printf("[PASS] Tier B ext_crc32c_buf   (%zu B): CRC32C=0x%08x (matches HW oracle!)\n", sz, got_crc);
    return 0;
}
