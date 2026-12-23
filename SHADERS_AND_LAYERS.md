# neon-3d — Layers, Shaders & Blending Architecture

## 1. In-Tile Render Layer Stack (Zero Extra Framebuffer Round-Trips)

All render layers execute **inside the same 64×64 macro-tile (16×16 L1-resident micro-tiles)** while `depth[256]` and `color_hdr[4][256]` are hot in L1d — touching main RAM **once** via non-temporal `stnp` at flush time:

```text
Per 16×16 Micro-Tile (L1d hot scratchpad ~6.7–9.2 KiB):
  Layer 0 — OPAQUE (Visibility Buffer)
    2A (SM=1, 512b SME/SSVE):  Raster → depth[] + vis_id[] (early-Z rejects overdraw)
    2B (SM=0, 128b SVE2/NEON): Material-bucketed attribute eval + 4×4 Morton texture gather
    2C (SM=1, 512b SME/SSVE):  Material-layer blend + 16×16 ZA multi-light PBR → color_hdr[]
  Layer 1 — ALPHA-TEST / CUTOUT (Foliage, Fences, Masked Decals)
    Early-Z against opaque depth[] BEFORE texture fetch; predicated discard (a < cutoff)
  Layer 2 — TRANSLUCENT / PARTICLES / GLASS (Read-only depth test, no depth write)
    Unified premultiplied linear FP16 blend into color_hdr[] (sorted OR Weighted-Blended OIT)
  Layer 3 — SCREEN-SPACE POST & 2D UI / HUD OVERLAY
    Fog/volumetrics → ACES tonemap → premultiplied HUD/UI layer blend → sRGB pack → stnp flush
```

*(Global cross-tile passes like directional **Shadow Maps** reuse Layer 0 in depth-only mode; wide **Bloom** uses a half-res ping-pong buffer with SME `ZA` 16×16 hardware transpose between H and V passes.)*

---

## 2. Shader Layout: Material-Bucketed SoA Kernels (No Per-Pixel Virtual Calls)

Per-pixel function pointers destroy 512-bit SSVE occupancy (`16×FP32 / 32×FP16`) and thrash I-cache. Instead, `neon-3d` uses **static specialized SoA wavefront kernels** fed by the Visibility Buffer:

### A. Shader Dispatch Inside a 16×16 Micro-Tile
1. **Single-shader fast path (~75% of tiles):** If all visible pixels in the 16×16 micro-tile share one `shader_id`, run that shader straight across all 256 pixels (`16 × 16-wide SSVE` or `8 × 32-wide FP16 SSVE` iterations — 100% lane occupancy, zero compaction).
2. **Multi-shader tile compaction:** Build a 64-bit `active_shaders` bitmask + compact L1 pixel-index arrays (`px_idx[0..count-1]`, 256 B) per active `shader_id` (optionally accelerated with SVE2 `HISTCNT`), pack their SoA inputs in 16-pixel strips, and dispatch each active shader once.

### B. Specialized Static Kernel Table (No Bytecode VM Overhead)
Instead of interpreting shader bytecode per pixel, compile a compact table of **register-tuned C23/ACLE + `zerolang` SoA kernels**:
- `SH_PBR_STANDARD` — Albedo + Roughness/Metallic + Normal Map + 16×16 SME deferred lights (FP16/FP32)
- `SH_PBR_LAYERED` — Multi-layer surface blend (base + detail/moss/wetness/decal) blended in attribute space *before* lighting
- `SH_PBR_CUTOUT` — Alpha-tested foliage/grates with predicated discard
- `SH_TRANSLUCENT_GLASS` — Fresnel + specular + premultiplied alpha-over
- `SH_EMISSIVE_ADDITIVE` — Particles, glow, volumetric beams (`alpha = 0` premultiplied additive)
- `SH_UNLIT_UI` — Crisp HUD / debug overlay / wireframe / tile-heatmap visualization

### C. SoA Material Parameter Table
Read-only, 64B-aligned arrays indexed by `mat_id`:
- `mat_base_rgba16f[4][N]`, `mat_rough_metal_ao_emissive[4][N]`, `mat_tex_albedo[N]`, `mat_tex_normal[N]`, `mat_shader_id[N]`, `mat_blend_mode[N]`.

### D. Surface Material Layering (Blend Attributes First, Light Once!)
When a surface stacks layers (e.g., **Base Brick + Moss + Wet Puddle + Bullet Decal**):
- Blend **SoA surface channels** (`albedo`, `normal`, `roughness`, `metallic`) using linear `lerp`:
  `out = base + mask * (top - base)` → **1 single `FMLA` per channel = 32 FP16 pixels/instruction in 512-bit SSVE**.
- Run expensive **16×16 SME PBR lighting only ONCE** on the final blended material attributes.

---

## 3. Blending Architecture (32-Wide FP16 Premultiplied Linear Pipeline)

### Rule 1: Premultiplied Linear FP16 Everywhere (`R*a, G*a, B*a, a`)
- Avoids dark edge halos during bilinear filtering.
- **Unifies Alpha-Over AND Additive Glow in ONE branchless FMA:**
  ```c
  // dst = src_premul + dst * (1.0h - src_a)
  // • Normal alpha-over: src_premul = rgb * a, src_a = a
  // • Pure additive glow: src_premul = rgb,     src_a = 0.0h  (zero branches!)
  dst_c = svmla_f16_x(pg, src_c, dst_c, svsub_f16_x(pg, one, src_a));
  ```
  One 512-bit SSVE `FMLA` blends **32 FP16 pixels per channel** in a single vector op.

### Rule 2: Standard Blend Modes (All Branchless Vector Ops)
| Mode | Premultiplied Formula | 512-bit SSVE Cost (32 FP16 px) |
|---|---|---|
| **Over / Additive** | `src + dst * (1 - a)` | 1 `sub` + 1 `fmla` / channel |
| **Multiply** (stains/AO) | `dst * (1 - a + src)` | 1 `sub` + 1 `add` + 1 `fmul` / channel |
| **Screen** (flares/bloom) | `src + dst - src * dst` | 1 `fmls` + 1 `add` / channel |
| **Alpha-Test Cutout** | `pg = (a >= cutoff)` → `svsel` | 1 `fcmp` + predicated select |

### Rule 3: Overlapping Translucent Layers (Two Selectable Modes)
1. **Sorted Premultiplied Blend (Default):** Back-to-front sorted translucent bin per macro-tile blending directly into L1 `color_hdr[]` (0 extra L1 memory).
2. **Weighted Blended OIT (`--oit`, McGuire & Bavoil):** Zero sorting required for intersecting smoke/glass — adds only **2.5 KiB** to L1 micro-tile scratchpad (`accum_rgba16f[4][256]` = 2 KiB + `reveal_fp16[256]` = 512 B), accumulated order-independently and composited once onto opaque `color_hdr[]`.
