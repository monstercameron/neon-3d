# neon-3d Public API Design (`include/neon3d.h`)

`neon-3d` is structured as an embeddable C11/C23 library (`libneon3d`) with a clean, zero-global, handle-based ABI so downstream projects — games, CAD/GIS viewers, robotics/vision simulators, headless render farms, or ISA research benchmarks — can integrate and extend it without touching internal scheduler or rasterizer code.

## Core Design Principles

1. **Zero Hidden Globals & Zero Forced Windowing:**
   - Every object belongs to an explicit `n3d_device_t *`.
   - `n3d_target_desc_t.external_pixels` accepts any 64B-aligned caller buffer (`RGBA8_SRGB`, `BGRA8_SRGB`, `RGBA16F`, `DEPTH32F`) so embedding into **Wayland SHM, SDL2/3, Qt, DRM/KMS, FFmpeg, or headless PPM/PNG** is zero-copy.
2. **ABI-Safe Versioned Descriptors & FFI Friendly:**
   - Every `*_desc_t` starts with `struct_size` (and `api_version` on device creation) for forward-compatible field additions.
   - Pure `extern "C"` header with plain 32-bit generational handles (`n3d_mesh_t`, `n3d_texture_t`, `n3d_material_t`, `n3d_shader_t`, `n3d_target_t`) — trivial to bind from C++, Rust (`bindgen`), Zig (`@cImport`), Go (`cgo`), or Python (`ctypes`/`cffi`).
3. **Cache-First Ingestion by Default, Zero-Copy Power-User Escape Hatches:**
   - `n3d_mesh_create()` accepts either SoA or interleaved AoS arrays and packs them internally into 64-vertex SoA meshlets (`N3D_MESH_PRE_MESHLETED` bypasses conversion for offline-baked assets).
   - `n3d_texture_create()` swizzles RGBA8 into 4×4 Morton (64B) blocks and builds mipmaps (`N3D_TEX_MORTON4X4_RGBA8` uploads pre-swizzled textures directly).
4. **Extensible SoA Wavefront Shaders & Stacked Surface Layers:**
   - Downstream users can register custom `n3d_shader_fn` callbacks via `n3d_shader_register()` that operate on **64B-aligned, 16-padded SoA pixel strips** (`n3d_shade_batch_t`), getting full NEON/SVE2/512-bit SSVE vectorization with zero scheduler coupling — or attach verified `zerolang` binary micro-kernels directly.
   - Materials support up to 4 stacked `n3d_material_layer_t` layers blended in attribute space *before* lighting, plus unified premultiplied linear FP16 blend modes (`PREMUL_OVER`, `ADDITIVE`, `MULTIPLY`, `SCREEN`) and selectable `N3D_OIT_SORTED` / `N3D_OIT_WEIGHTED`.
5. **First-Class Silicon Control & Telemetry:**
   - Runtime ISA switching (`n3d_device_set_isa(dev, N3D_ISA_SCALAR | NEON | SVE2 | SME | AUTO)`), core count & cluster pinning, 2 MiB hugepage toggle, and custom `n3d_allocator_t`.
   - Every `n3d_frame_submit()` fills `n3d_frame_stats_t` with per-phase microsecond breakdowns (`geom`, `binning`, `raster SM=1`, `fetch SM=0`, `shade/post SM=1`), culling counts, per-cluster tile counts, cross-cluster steals, and the hardware **`CRC32C`** frame hash.

---

## Minimal Embed Example (Headless or Zero-Copy Window)

```c
#include "neon3d.h"

n3d_device_desc_t ddesc = {
    .struct_size         = sizeof(ddesc),
    .api_version         = N3D_API_VERSION,
    .thread_count        = 0,                /* all 18 cores */
    .isa_override        = N3D_ISA_AUTO,     /* 512b SME + SVE2 + NEON */
    .pin_threads         = true,
    .enable_hugepages    = true,
    .compute_frame_crc32 = true,
};
n3d_device_t *dev = NULL;
n3d_device_create(&ddesc, &dev);

n3d_target_desc_t tdesc = {
    .struct_size = sizeof(tdesc),
    .width = 1920, .height = 1080,
    .format = N3D_FMT_RGBA8_SRGB,
};
n3d_target_t target;
n3d_target_create(dev, &tdesc, &target);

/* Upload mesh/texture/material, then submit frames: */
n3d_frame_desc_t fdesc = {
    .struct_size = sizeof(fdesc),
    .target = target,
    .camera = cam,
    .clear_color = {0.02f, 0.03f, 0.05f, 1.0f},
    .oit_mode = N3D_OIT_WEIGHTED,
    .enable_hiz = true,
    .enable_aces_tonemap = true,
};
n3d_frame_t *frame = NULL;
n3d_frame_begin(dev, &fdesc, &frame);
n3d_frame_add_light(frame, &sun);
n3d_frame_draw_batch(frame, draw_cmds, draw_count);

n3d_frame_stats_t stats = {0};
n3d_frame_submit(frame, &stats);
/* stats.total_us, stats.raster_us, stats.cross_cluster_steals, stats.frame_crc32c */
```

---

## Custom SoA Wavefront Shader Example

```c
static void toon_shader_soa(const n3d_shade_batch_t *b, void *user) {
    const float *light_dir = (const float *)user; /* {lx, ly, lz} */
    /* Arrays are 64B-aligned and padded to multiples of 16 for tail-free NEON/SSVE */
    for (uint32_t i = 0; i < b->count; i++) {
        float ndl = b->nrm_x[i]*light_dir[0] + b->nrm_y[i]*light_dir[1] + b->nrm_z[i]*light_dir[2];
        float band = (ndl > 0.6f) ? 1.0f : (ndl > 0.2f ? 0.55f : 0.2f);
        float a = b->albedo_a[i];
        b->out_r[i] = b->albedo_r[i] * band * a;
        b->out_g[i] = b->albedo_g[i] * band * a;
        b->out_b[i] = b->albedo_b[i] * band * a;
        b->out_a[i] = a;
    }
}

n3d_shader_desc_t sdesc = {
    .struct_size = sizeof(sdesc),
    .name        = "toon_cel",
    .layer       = N3D_LAYER_OPAQUE,
    .blend_mode  = N3D_BLEND_OPAQUE,
    .eval_soa    = toon_shader_soa,
    .user_data   = &sun_dir,
};
n3d_shader_t toon_shader;
n3d_shader_register(dev, &sdesc, &toon_shader);
```
