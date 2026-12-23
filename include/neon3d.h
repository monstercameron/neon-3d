/*
 * neon3d.h — Public C API for the neon-3d AArch64 N-Core NEON/SVE2/SME 3D Rasterizer
 *
 * Design principles:
 *   - Pure C11/C23 ABI (extern "C" safe for C++, Rust, Zig, Go, Python FFI)
 *   - Zero hidden globals, zero forced windowing library (brings-your-own target buffer)
 *   - Opaque handles + versioned descriptor structs (ABI forward-compatible)
 *   - Pluggable SoA wavefront shaders, custom allocators, ISA & thread-topology overrides
 *   - First-class hardware telemetry (per-phase us, cluster steals, CRC32C determinism hash)
 */

#ifndef NEON3D_H
#define NEON3D_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define N3D_API_VERSION_MAJOR 0u
#define N3D_API_VERSION_MINOR 1u
#define N3D_API_VERSION_PATCH 0u
#define N3D_API_VERSION \
    ((N3D_API_VERSION_MAJOR << 16) | (N3D_API_VERSION_MINOR << 8) | N3D_API_VERSION_PATCH)

/* =========================================================================
 * Status Codes & Handles
 * ========================================================================= */

typedef enum n3d_result {
    N3D_OK                    =  0,
    N3D_ERR_INVALID_ARG       = -1,
    N3D_ERR_OUT_OF_MEMORY     = -2,
    N3D_ERR_UNSUPPORTED_ISA   = -3,
    N3D_ERR_INVALID_HANDLE    = -4,
    N3D_ERR_LIMIT_EXCEEDED    = -5,
    N3D_ERR_IO                = -6,
    N3D_ERR_ABI_MISMATCH      = -7
} n3d_result_t;

typedef struct n3d_device n3d_device_t;
typedef struct n3d_scene  n3d_scene_t;
typedef struct n3d_frame  n3d_frame_t;

/* 32-bit generational handles (0 = invalid / null handle) */
typedef uint32_t n3d_mesh_t;
typedef uint32_t n3d_texture_t;
typedef uint32_t n3d_material_t;
typedef uint32_t n3d_shader_t;
typedef uint32_t n3d_target_t;

#define N3D_INVALID_HANDLE 0u

/* =========================================================================
 * ISA Selection, Hardware Capabilities & Topology
 * ========================================================================= */

typedef enum n3d_isa {
    N3D_ISA_AUTO   = 0,  /* Pick fastest verified path per stage on host silicon */
    N3D_ISA_SCALAR = 1,  /* Reference golden oracle (no SIMD) */
    N3D_ISA_NEON   = 2,  /* 128-bit AArch64 NEON + FP16 + optional zerolang leaves */
    N3D_ISA_SVE2   = 3,  /* 128-bit SVE2 predicated + Morton vector gather */
    N3D_ISA_SME    = 4   /* Full 3-phase SM=1/SM=0/SM=1 (512-bit SME/SSVE + ZA 16x16) */
} n3d_isa_t;

typedef enum n3d_hw_flags {
    N3D_HW_NEON       = 1ull << 0,
    N3D_HW_FP16       = 1ull << 1,
    N3D_HW_FP16_FML   = 1ull << 2,
    N3D_HW_DOTPROD    = 1ull << 3,
    N3D_HW_I8MM       = 1ull << 4,
    N3D_HW_BF16       = 1ull << 5,
    N3D_HW_RPRES      = 1ull << 6,
    N3D_HW_SVE        = 1ull << 7,
    N3D_HW_SVE2       = 1ull << 8,
    N3D_HW_SME        = 1ull << 9,
    N3D_HW_SME_F16F32 = 1ull << 10,
    N3D_HW_SME_B16F32 = 1ull << 11,
    N3D_HW_SME_I8I32  = 1ull << 12,
    N3D_HW_ATOMICS    = 1ull << 13,
    N3D_HW_LRCPC3     = 1ull << 14,
    N3D_HW_WFXT       = 1ull << 15,
    N3D_HW_CRC32      = 1ull << 16,
    N3D_HW_RNG        = 1ull << 17,
    N3D_HW_AES        = 1ull << 18,
    N3D_HW_SHA3_EOR3  = 1ull << 19,
    N3D_HW_FCMA       = 1ull << 20
} n3d_hw_flags_t;

#define N3D_MAX_CLUSTERS 16u

typedef struct n3d_cluster_info {
    uint32_t cluster_id;
    uint32_t core_count;
    uint32_t max_freq_khz;
    uint64_t cpu_mask;      /* Bitmask of OS CPU IDs sharing this L2 cluster */
} n3d_cluster_info_t;

typedef struct n3d_caps {
    uint32_t           api_version;
    uint32_t           total_cores;
    uint32_t           cluster_count;
    uint32_t           cache_line_bytes;   /* 64 on Oryon */
    uint32_t           sve_vl_bytes;       /* 16 on Oryon */
    uint32_t           sme_svl_bytes;      /* 64 (512-bit) on Oryon -> 16x16 ZA */
    uint64_t           hw_flags;           /* Bitmask of n3d_hw_flags_t */
    n3d_cluster_info_t clusters[N3D_MAX_CLUSTERS];
} n3d_caps_t;

/* Custom allocator hook (all allocations respect alignment >= 64; hugepage hint optional) */
typedef struct n3d_allocator {
    void *(*alloc)(size_t size, size_t alignment, bool hugepage_hint, void *user);
    void  (*free)(void *ptr, size_t size, void *user);
    void  *user;
} n3d_allocator_t;

typedef struct n3d_device_desc {
    uint32_t               struct_size;          /* Must be sizeof(n3d_device_desc_t) */
    uint32_t               api_version;          /* Must be N3D_API_VERSION */
    uint32_t               thread_count;         /* 0 = all physical cores */
    n3d_isa_t              isa_override;         /* N3D_ISA_AUTO by default */
    bool                   pin_threads;          /* true = pin 1 thread/core + cluster queues */
    bool                   enable_hugepages;     /* true = 2 MiB MADV_HUGEPAGE for arenas */
    bool                   enable_zerolang;      /* true = allow verified zerolang NEON leaves */
    bool                   compute_frame_crc32;  /* true = hash output buffer with HW CRC32C */
    const n3d_allocator_t *allocator;            /* NULL = built-in aligned/hugepage allocator */
} n3d_device_desc_t;

n3d_result_t n3d_query_caps(n3d_caps_t *out_caps);
n3d_result_t n3d_device_create(const n3d_device_desc_t *desc, n3d_device_t **out_dev);
void         n3d_device_destroy(n3d_device_t *dev);
n3d_result_t n3d_device_get_caps(const n3d_device_t *dev, n3d_caps_t *out_caps);
n3d_result_t n3d_device_set_isa(n3d_device_t *dev, n3d_isa_t isa);

/* =========================================================================
 * Math Types (64-bit / SIMD-friendly value types)
 * ========================================================================= */

typedef struct n3d_vec2 { float x, y; } n3d_vec2_t;
typedef struct n3d_vec3 { float x, y, z; } n3d_vec3_t;
typedef struct n3d_vec4 { float x, y, z, w; } n3d_vec4_t;
typedef struct n3d_mat4 { float m[16]; } n3d_mat4_t; /* Column-major 4x4 */

/* =========================================================================
 * Render Targets (Zero-Copy External Buffer or Engine-Owned)
 * ========================================================================= */

typedef enum n3d_pixel_format {
    N3D_FMT_RGBA8_SRGB   = 0,  /* 4 B/px, display-ready sRGB */
    N3D_FMT_BGRA8_SRGB   = 1,  /* 4 B/px, Wayland/DRM/Win32 native */
    N3D_FMT_RGBA16F      = 2,  /* 8 B/px, linear HDR */
    N3D_FMT_DEPTH32F     = 3   /* 4 B/px, depth-only (shadow maps) */
} n3d_pixel_format_t;

typedef struct n3d_target_desc {
    uint32_t           struct_size;
    uint32_t           width;
    uint32_t           height;
    n3d_pixel_format_t format;
    void              *external_pixels; /* NULL = engine allocates; non-NULL = 64B-aligned zero-copy */
    uint32_t           stride_bytes;    /* 0 = tightly packed width * bpp (must be multiple of 64) */
    bool               keep_depth;      /* Retain full-screen depth buffer after frame */
    bool               keep_vis_buffer; /* Retain full-screen vis_id buffer for picking/debug */
} n3d_target_desc_t;

n3d_result_t n3d_target_create(n3d_device_t *dev, const n3d_target_desc_t *desc, n3d_target_t *out);
void         n3d_target_destroy(n3d_device_t *dev, n3d_target_t target);
void        *n3d_target_map_pixels(n3d_device_t *dev, n3d_target_t target, uint32_t *out_stride);
n3d_result_t n3d_target_write_ppm(n3d_device_t *dev, n3d_target_t target, const char *path);

/* =========================================================================
 * Geometry & Textures (Auto-Converted to 64-Vert SoA Meshlets & 4x4 Morton)
 * ========================================================================= */

typedef enum n3d_mesh_flags {
    N3D_MESH_STATIC        = 0,
    N3D_MESH_DYNAMIC       = 1u << 0, /* Re-uploaded every frame (skinning / procedural) */
    N3D_MESH_PRE_MESHLETED = 1u << 1  /* Caller supplies already-packed 64-vert SoA chunks */
} n3d_mesh_flags_t;

typedef struct n3d_mesh_desc {
    uint32_t       struct_size;
    uint32_t       vertex_count;
    uint32_t       index_count;
    /* SoA preferred; if positions_xyz != NULL, engine splits into 64-vert SoA meshlets */
    const float   *pos_x, *pos_y, *pos_z;
    const float   *nrm_x, *nrm_y, *nrm_z; /* Optional (NULL = flat face normals) */
    const float   *uv_u,  *uv_v;          /* Optional */
    const float   *positions_xyz;         /* Optional interleaved AoS alternative (stride 12B) */
    const float   *normals_xyz;           /* Optional interleaved AoS alternative (stride 12B) */
    const float   *uvs_xy;                /* Optional interleaved AoS alternative (stride 8B) */
    const uint32_t *indices;              /* 3 * triangle_count indices */
    uint32_t       flags;                 /* n3d_mesh_flags_t */
} n3d_mesh_desc_t;

n3d_result_t n3d_mesh_create(n3d_device_t *dev, const n3d_mesh_desc_t *desc, n3d_mesh_t *out);
void         n3d_mesh_destroy(n3d_device_t *dev, n3d_mesh_t mesh);

typedef enum n3d_tex_layout {
    N3D_TEX_LINEAR_RGBA8   = 0, /* Engine swizzles to 4x4 Morton blocks + builds mip chain */
    N3D_TEX_MORTON4X4_RGBA8 = 1 /* Pre-swizzled 64B 4x4 Morton blocks (zero-copy upload) */
} n3d_tex_layout_t;

typedef struct n3d_texture_desc {
    uint32_t         struct_size;
    uint32_t         width;
    uint32_t         height;
    n3d_tex_layout_t layout;
    bool             generate_mips;
    bool             srgb;           /* Convert to linear on sample */
    const void      *pixels;
} n3d_texture_desc_t;

n3d_result_t n3d_texture_create(n3d_device_t *dev, const n3d_texture_desc_t *desc, n3d_texture_t *out);
void         n3d_texture_destroy(n3d_device_t *dev, n3d_texture_t tex);

/* =========================================================================
 * Layers, Blending, Materials & Pluggable SoA Wavefront Shaders
 * ========================================================================= */

typedef enum n3d_layer {
    N3D_LAYER_SHADOW      = 0, /* Depth-only directional shadow map */
    N3D_LAYER_OPAQUE      = 1, /* Visibility-buffer opaque pass (early-Z) */
    N3D_LAYER_CUTOUT      = 2, /* Alpha-tested foliage/grates (early-Z + discard) */
    N3D_LAYER_TRANSLUCENT = 3, /* Glass/smoke/particles (read-only Z + blend/OIT) */
    N3D_LAYER_POST        = 4, /* Screen-space lighting, fog, bloom, tonemap */
    N3D_LAYER_UI          = 5  /* 2D HUD / debug overlay composited in-tile */
} n3d_layer_t;

typedef enum n3d_blend_mode {
    N3D_BLEND_OPAQUE      = 0,
    N3D_BLEND_PREMUL_OVER = 1, /* dst = src + dst * (1 - a)  [also additive when a=0!] */
    N3D_BLEND_ADDITIVE    = 2, /* dst = src + dst */
    N3D_BLEND_MULTIPLY    = 3, /* dst = dst * (1 - a + src) */
    N3D_BLEND_SCREEN      = 4  /* dst = src + dst - src * dst */
} n3d_blend_mode_t;

typedef enum n3d_oit_mode {
    N3D_OIT_SORTED   = 0, /* Back-to-front sorted translucent bin (0 extra L1 scratch) */
    N3D_OIT_WEIGHTED = 1  /* McGuire-Bavoil Weighted Blended OIT (+2.5 KiB L1 scratch) */
} n3d_oit_mode_t;

/* Built-in shader IDs (always valid without registration) */
enum {
    N3D_SHADER_PBR_STANDARD      = 1u,
    N3D_SHADER_PBR_LAYERED       = 2u,
    N3D_SHADER_PBR_CUTOUT        = 3u,
    N3D_SHADER_TRANSLUCENT_GLASS = 4u,
    N3D_SHADER_EMISSIVE_ADDITIVE = 5u,
    N3D_SHADER_UNLIT_UI          = 6u
};

/*
 * Contiguous 64B-aligned SoA pixel batch passed to custom wavefront shaders.
 * count is in [1..256]; arrays are padded to multiples of 16 (64B) so callers can
 * safely run 4-wide NEON, 16-wide 512b SSVE, or 32-wide FP16 loops without scalar tails.
 */
typedef struct n3d_shade_batch {
    uint32_t       count;            /* Active pixels in this wavefront (1..256) */
    uint32_t       tile_x, tile_y;   /* Origin of current 16x16 micro-tile */
    n3d_isa_t      active_isa;       /* Active ISA mode for dynamic user dispatch */
    const float   *pos_x, *pos_y, *pos_z;   /* World-space positions (SoA, 64B aligned) */
    const float   *nrm_x, *nrm_y, *nrm_z;   /* Interpolated unit normals (SoA, 64B aligned) */
    const float   *uv_u,  *uv_v;            /* Perspective-correct UVs (SoA, 64B aligned) */
    const float   *albedo_r, *albedo_g, *albedo_b, *albedo_a;
    const float   *roughness, *metallic;
    const uint32_t *mat_ids;                /* Per-pixel material handle */
    /* Output: premultiplied linear HDR RGBA (SoA, 64B aligned) */
    float         *out_r, *out_g, *out_b, *out_a;
} n3d_shade_batch_t;

typedef void (*n3d_shader_fn)(const n3d_shade_batch_t *batch, void *user_data);

typedef struct n3d_shader_desc {
    uint32_t         struct_size;
    const char      *name;
    n3d_layer_t      layer;
    n3d_blend_mode_t blend_mode;
    n3d_shader_fn    eval_soa;         /* Required: SoA wavefront shading callback */
    void            *user_data;
    const void      *zerolang_leaf;    /* Optional: raw verified zerolang ARM64 NEON bytes */
    size_t           zerolang_bytes;
} n3d_shader_desc_t;

n3d_result_t n3d_shader_register(n3d_device_t *dev, const n3d_shader_desc_t *desc, n3d_shader_t *out);
void         n3d_shader_unregister(n3d_device_t *dev, n3d_shader_t shader);

typedef struct n3d_material_layer {
    n3d_vec4_t    base_color;   /* Linear premultiplied RGBA */
    float         roughness;
    float         metallic;
    n3d_texture_t albedo_tex;
    n3d_texture_t normal_tex;
    n3d_texture_t mask_tex;     /* Blend weight mask for stacked surface layers */
} n3d_material_layer_t;

#define N3D_MAX_SURFACE_LAYERS 4u

typedef struct n3d_material_desc {
    uint32_t             struct_size;
    n3d_shader_t         shader;
    n3d_blend_mode_t     blend_mode;
    float                alpha_cutoff;  /* Used for N3D_LAYER_CUTOUT */
    n3d_vec3_t           emissive;
    uint32_t             layer_count;   /* 1..N3D_MAX_SURFACE_LAYERS (blended before lighting) */
    n3d_material_layer_t layers[N3D_MAX_SURFACE_LAYERS];
} n3d_material_desc_t;

n3d_result_t n3d_material_create(n3d_device_t *dev, const n3d_material_desc_t *desc, n3d_material_t *out);
void         n3d_material_destroy(n3d_device_t *dev, n3d_material_t mat);

/* =========================================================================
 * Lights, Camera, Frame Submission & Telemetry
 * ========================================================================= */

typedef enum n3d_light_type {
    N3D_LIGHT_DIRECTIONAL = 0,
    N3D_LIGHT_POINT       = 1
} n3d_light_type_t;

typedef struct n3d_light {
    n3d_light_type_t type;
    n3d_vec3_t       pos_or_dir;
    n3d_vec3_t       color;
    float            intensity;
    float            radius;
    bool             casts_shadow;
} n3d_light_t;

typedef struct n3d_camera {
    n3d_mat4_t view;
    n3d_mat4_t proj;      /* Reversed-Z infinite/finite perspective recommended */
    n3d_vec3_t position;
    float      near_plane;
    float      far_plane;
} n3d_camera_t;

typedef struct n3d_draw_cmd {
    n3d_mesh_t     mesh;
    n3d_material_t material;
    n3d_mat4_t     model;
    n3d_layer_t    layer;
    uint32_t       object_id; /* Targeted ID for tessellation filter, picking & debug */
    uint32_t       sort_key;  /* Optional explicit draw/layer order for translucent/UI */
} n3d_draw_cmd_t;

typedef struct n3d_tess_desc {
    uint32_t struct_size;
    uint32_t object_id;       /* Target object ID (or N3D_OBJECT_ID_ALL = 0xFFFFFFFF) */
    uint32_t level;           /* 0 = OFF; L >= 1 splits edges into (L+1) -> (L+1)^2 sub-tris */
    float    shape_alpha;     /* Phong curvature strength in [0.0..1.0] (default 0.75) */
} n3d_tess_desc_t;

#define N3D_OBJECT_ID_ALL 0xFFFFFFFFu

typedef struct n3d_frame_desc {
    uint32_t       struct_size;
    n3d_target_t   target;
    n3d_camera_t   camera;
    n3d_vec4_t     clear_color;
    n3d_oit_mode_t oit_mode;
    bool           enable_hiz;
    bool           enable_shadows;
    bool           enable_bloom;
    bool           enable_aces_tonemap;
} n3d_frame_desc_t;

typedef struct n3d_frame_stats {
    double   total_us;
    double   geom_transform_us;
    double   binning_us;
    double   raster_us;         /* Phase 2A (SM=1) */
    double   fetch_us;          /* Phase 2B (SM=0) */
    double   shade_post_us;     /* Phase 2C (SM=1) */
    uint64_t tris_submitted;
    uint64_t tris_culled_frustum_backface;
    uint64_t tris_culled_hiz;
    uint64_t pixels_rasterized;
    uint64_t pixels_shaded;
    uint64_t cluster_tiles_done[N3D_MAX_CLUSTERS];
    uint64_t cross_cluster_steals;
    uint32_t frame_crc32c;      /* Hardware CRC32C determinism hash */
    n3d_isa_t effective_isa;
} n3d_frame_stats_t;

n3d_result_t n3d_frame_begin(n3d_device_t *dev, const n3d_frame_desc_t *desc, n3d_frame_t **out_frame);
n3d_result_t n3d_frame_set_tessellation(n3d_frame_t *frame, const n3d_tess_desc_t *tess);
n3d_result_t n3d_frame_add_light(n3d_frame_t *frame, const n3d_light_t *light);
n3d_result_t n3d_frame_draw(n3d_frame_t *frame, const n3d_draw_cmd_t *cmd);
n3d_result_t n3d_frame_draw_batch(n3d_frame_t *frame, const n3d_draw_cmd_t *cmds, uint32_t count);
n3d_result_t n3d_frame_submit(n3d_frame_t *frame, n3d_frame_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* NEON3D_H */
