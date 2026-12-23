# neon-3d — Project Goals, Architecture & Cache Blueprint

> **Mission:** Build a **100% `zerolang` + `zero prove` Sort-Middle Tile-Based Visibility-Buffer 3D Rasterizer** on Linux AArch64 — authored directly as hand-crafted machine-code `.hex` bundles (no C compiler, no assembler, no linker) — scaling across **N = 1..18 heterogeneous CPU cores**, formally proving core memory safety & functional correctness via **`zero --experimental=prove` (SMT-LIB2)**, and unleashing **every available silicon extension** (**NEON, SVE2, 512-bit SME/SSVE `ZA` 16×16 matrix tiles, FP16, BF16, DotProd, I8MM, LSE Atomics, `wfxt`, `crc32`, `rndr`, `rpres`, `aes`, `sha3/EOR3`**).

---

## 1. Implementation & Verification Architecture (`zerolang` + `zero prove`)

Every byte of `neon-3d` lives as SHA-256-sealed, instruction-framed `.hex` bundles (following `vercel-labs/zerolang`'s `catalog/` & `examples/render3d` pattern), packed with `zero pack` into:
1. **Standalone Static PIE `W^X` ELF64 executable (`neon3d`)** — zero libc, zero dynamic linker, direct Linux AArch64 syscalls (`clone`, `sched_setaffinity`, `futex`, `mmap`, `madvise`, `write`, `exit_group`).
2. **AAPCS64-compliant embeddable binary bundle / `ET_DYN` (`libneon3d`)** — matching [`include/neon3d.h`](./include/neon3d.h) & [`API.md`](./API.md) so C/C++/Rust/Zig/Go/Python callers can invoke the proven `.hex` engine directly.

### Two-Tier Proof & Audit Model
Because `zero 0.16.0` (`--experimental=prove`) proves ARMv8.0-A scalar + integer NEON (`zerolang-neon-arm64-v1` + `--smt-only`) while newer ARMv8.1–ARMv9.2 extensions & Linux syscalls sit outside the base allowlist, bundles are strictly separated into two tiers:

| Tier | Verification & Proof Gate | Bundles in `neon-3d` |
|---|---|---|
| **Tier A — Formally SMT-Proven (`zero prove`)** | `zero lint-offsets` + `zero verify-leaf` (`zerolang-neon-arm64-v1`) + **`zero --experimental=prove prove --target linux-aarch64`** (`spec.json` + `proof.json` → frozen `zerolang-proof-receipt-v2` via `z3`/`bitwuzla`!) | Fixed-point `28.4`/`16.16` watertight edge & top-left fill kernels, Morton 2D Z-order encode/decode (bijection + bounds), bbox clamp & tile-bin append bounds, 16×16 V-buffer clear/depth-test, Hi-Z integer min/max pyramid (`uminv`/`umaxv`), active-pixel mask compaction, integer color pack & blend reference oracles, **Wayland binary wire packet framer/parser**. |
| **Tier B — Audited Extension & Syscall Primitives (`exceptions.json` + Diff Oracle)** | `zero lint-offsets` + `zero pack` + 100% `objdump` disassembly cross-check + **differential bit-exact / bounded-ULP verification against Tier A proven oracles** | `ext_sme/` (512b `SMSTART`/`SMSTOP`, `FMOPA`/`SMOPA`/`BFMOPA` 16×16 tiles, `ZA` transpose, 512b SSVE), `ext_sve2/` (`SM=0` `LD1W` Morton gather, `WHILELO`, `HISTCNT`), `ext_fp16_mat/` (`FP16`/`FMLAL`, `BFMMLA`, `SMMLA`, `UDOT`, `RPRES`, `AES` PRNG, `EOR3`, `CRC32C`, `RNDR`), `sys_arm64/` (`clone` 18-thread pool, `LDADDAL` 2-level cluster barrier, `WFET`, `mmap`/`MADV_HUGEPAGE`, `STNP`, **raw Wayland socket/SHM syscalls: `socket`, `connect`, `memfd_create`, `ftruncate`, `sendmsg(SCM_RIGHTS)`, `recvmsg`, `poll`**). |

### Native OS Windowing (Omarchy / Hyprland — Zero Dependencies!)
- **Direct Raw Wayland Wire Protocol (`wl_shm` + `xdg_shell`) over `/run/user/1000/wayland-1`:** No `libwayland`, no SDL, no GLFW, no X11, no libc.
- **Zero-Copy Double-Buffered `memfd` SHM:** 18 cores flush finished 64×64 macro-tiles (`WL_SHM_FORMAT_XRGB8888` / `BGRA8`) directly into the back `memfd` buffer via `stnp`, then present with ~48 bytes on the Unix socket (`attach` + `damage_buffer` + `frame` + `commit`).
- **Hyprland-native behavior:** Handles `xdg_wm_base::ping/pong`, `xdg_toplevel::configure` (tiling resize) + `close`, optional `wl_seat` keyboard/mouse (`1..4` live ISA switch, `+/-` threads, orbit), plus `--headless` / `--no-vsync` for uncapped benchmarks.

*(Toolchain prerequisite: `zero 0.16.0` already has `--experimental=prove` built in; install `z3` or `bitwuzla` to discharge `.smt2` proofs live into `zerolang-proof-receipt-v2` receipts — `--solver none --emit-smt2` works immediately.)*

---

## 2. Measured Host Silicon Profile (Qualcomm Oryon, 18 Cores)

| Property | Measured Value | Architectural Implication |
|---|---|---|
| **Topology** | **3 clusters × 6 cores = 18 cores** (1 NUMA node) | Schedule spatially adjacent macro-tiles per cluster to share cluster L2 |
| **Cluster 0 (`cpu0–5`)** | **3.61 GHz**, shared L2 #0, L1d ≈ **64 KiB** (`~1.2 ns`), intra-hop **35–40 ns** | ~19% slower → pre-seed ~29% Morton band + dynamic work-stealing |
| **Cluster 1 (`cpu6–11`)** | **4.45 GHz** Prime, shared L2 #1, near-cache ≤ 512 KiB (`~1.7 ns`), intra-hop **35–37 ns** | Pre-seed ~35.5% Morton band; naturally steals overflow |
| **Cluster 2 (`cpu12–17`)** | **4.45 GHz** Prime, shared L2 #2, near-cache ≤ 512 KiB (`~1.7 ns`), intra-hop **30–35 ns** | Pre-seed ~35.5% Morton band; naturally steals overflow |
| **Inter-Cluster Hop** | **230–247 ns** (**~7× slower** than intra-cluster!) | Zero flat global queues; 2-level cluster tree barrier + rare 4–8 tile batch steals |
| **Cache Line Size** | **64 bytes** | Matches 512-bit SME vector (`SVL = 64 B`) 1:1 — universal alignment unit |
| **DTLB Cliff (4 KiB pages)** | Latency jumps `~12 ns → 160–200 ns` past `4–8 MiB` random access | Allocate mesh, texture, and framebuffer arenas via `mmap` + **2 MiB `MADV_HUGEPAGE`** |
| **NEON (`asimd`)** | 128-bit (`4×FP32 / 8×FP16 / 16×U8`) | Tier A verified & SMT-proven integer NEON + FP16 fast paths |
| **SVE2 (`SM=0`)** | 128-bit (`VL = 16 B`) + **vector gather/scatter** | Phase 2B predicated 4×4 Morton texture gather (disallowed in `SM=1`) |
| **SME / SSVE (`SM=1`)** | **512-bit (`SVL = 64 B` = `16×FP32 / 32×FP16`) + four 16×16 `ZA` tiles** | Live-verified `FMOPA`/`SMOPA` 16×16 tiles + 4× wider SSVE vector ops |
| **Extra Extensions** | `smef32f32`, `smef16f32`, `smeb16f32`, `smei8i32`, `asimddp`, `i8mm`, `bf16`, `fphp`/`asimdhp`/`asimdfhm`, `asimdrdm`, `rpres`, `frint`, `fcma`, `sha3` (`EOR3`/`BCAX`), `aes`/`pmull`, `atomics` (LSE), `lrcpc3`, `wfxt`, `crc32`, `rng` (`rndr`), `bti`, `dcpop`/`dcpodp` | All live-verified on hardware; full mapping in [`ISA_MAP.md`](./ISA_MAP.md) |

---

## 3. Core Architecture: Sort-Middle TBDR + Visibility Buffer (`SM=1 / SM=0 / SM=1`)

```text
Phase 1: GEOMETRY FRONTEND (18 pinned zerolang clone-threads, 64-tri SoA meshlets)
  [SoA Meshlets] ──▶ SME 512b Vertex Transform + Cull + Setup ──▶ Thread-Local 256B Tile Bins (0 locks!)
                                          │
                        [2-Level Cluster Tree Barrier: 3 cross-cluster writes]
                                          ▼
Phase 2: TILE BACKEND (3 cluster-local Morton queues @ 35ns + rare 4–8 tile batch steals @ 235ns)
  For each 64×64 macro-tile (~510 tiles @ 1080p), processed as 16× (16×16 L1-resident micro-tiles):
    ├─ 2A. (SM=1, 512b SME/SSVE)  Raster → 16×16 Visibility Buffer (depth + tri_id, 2 KiB in L1d)
    │        • Medium/large tris (bbox > 8×8): Pixel-parallel SME ZA 16×16 SMOPA/FMOPA
    │        • Micro-tris (bbox ≤ 4×4):        Triangle-parallel 512b SSVE (16 tris/vec AoSoA)
    ├─ 2B. (SM=0, 128b SVE2/NEON) Fetch  → Material compaction + 4×4 Morton texture gather (1×/visible px)
    └─ 2C. (SM=1, 512b SME/SSVE)  Shade  → Stacked surface blend + 16×16 ZA multi-light + OIT + ACES → stnp flush
```

- **In-Tile Layers, Wavefront Shaders & Premultiplied FP16 Blending:** All 4 layers (Opaque V-Buffer → Cutout → Translucent/OIT → Post/UI) run inside L1d before one `stnp` flush; shaders run as static material-bucketed SoA `.hex` kernels with unified 1-FMA premultiplied blending (`src + dst * (1 - a)`). See [`SHADERS_AND_LAYERS.md`](./SHADERS_AND_LAYERS.md).

---

## 4. Cache Layout & Core-to-Core Topology Blueprint

- **L1-Resident 16×16 Micro-Tile Scratchpad (`6,688 B`, `alignas(64)`):** `depth[256]` (1 KiB) + `vis_id[256]` (1 KiB) + `color_hdr[4][256]` FP16 (2 KiB) + `normal[3][256]` FP16 (1.5 KiB) + `albedo[4][256]` (1 KiB) + `active_rows[16]` (32 B). Leaves ~57 KiB L1d free.
- **Hot / Cold Triangle Split:** `HotTriRaster` = **exact 64 B (1 cache line)** for Phase 2A; `ColdTriShade` = **64 B** touched only for winning visible `tri_id`s in Phase 2B; `MicroTriPacket16` = **1,024 B** AoSoA for 16-triangle-parallel 512b SSVE.
- **SoA Meshlets:** 64 verts / ≤ 128 tris (`256 B/channel` = 4 exact 512b SME vectors) in 2 MiB hugepage arena.
- **Thread-Local Tile Bins:** 256 B bump chunks (`60 × uint32_t tri_idx` + `next` + `count`), 64B-padded heads, immutable read-only fan-in across Phase 1 → Phase 2.
- **4×4 Morton Mipmapped Textures:** `4×4 × 4 B = 64 B` (1 cache line/block) inside 2 MiB `MADV_HUGEPAGE` atlas.
- **2-Level Hierarchical Cluster-Local Topology:** `cluster_q[0..2]` (~29% / 35.5% / 35.5% Morton bands), 2-level sense-reversing tree barrier (3 cross-cluster writes instead of 18, `wfe`/`wfet` wake), non-temporal `stnp` 256B-aligned framebuffer flush.

---

## 5. North-Star Performance, Proof & Quality Targets

0. **First End-to-End Visual Goal — Rotating `.obj` Model:** Load a real Wavefront `.obj` 3D mesh, rotate it in 3D across frames, and rasterize it end-to-end in pure `zerolang` AArch64 machine code (depth-buffered, flat/normal-lit, deterministic `CRC32C` per frame, outputting PPM/PNG frames or live display) — serving as the immediate visual sanity check and regression benchmark as we turn on N-core tiling, NEON, SVE2, and 512-bit SME!
1. **100% Hand-Authored `zerolang` Machine Code:** Zero C/C++/Rust/Zig compiler in the engine binary build — every engine bundle packed with `zero pack` and SHA-256-sealed.
2. **Formal Proof Coverage (`zero prove`):** Every Tier A core kernel (fixed-point edge math, Morton index, bbox/bin bounds, V-buffer clear/depth, Hi-Z pyramid, active-mask compaction) carries a verified `zerolang-proof-receipt-v2` JSON receipt.
3. **N-Core Scaling (`--threads 1..18`):** **≥ 14× speedup on 18 cores** vs 1 core.
4. **1080p Real-Time Targets (18 cores):** **≥ 120 FPS** on 100K-tri PBR + shadows; **≥ 60 FPS** on 1M-tri stress scene.
5. **Embeddable ABI (`include/neon3d.h`):** AAPCS64-compliant binary surface + runtime `--isa scalar|neon|sve2|sme|auto` switching + hardware `CRC32C` frame hashes.

---

## 6. Phased Milestones (All `zerolang` + `zero prove`)

- **Milestone 0 — `zerolang` Project Scaffold, `zero prove` Gate & Silicon Smoke Bundles:** *(DONE — 2026-12-22)*
  - Repo layout (`bin/`, `catalog/tier_a_proven/`, `catalog/tier_b_ext/`, `catalog/sys_arm64/`, `src/aarch64/`, `assets/`, `proofs/`, `scripts/`, `tests/`).
  - Verified end-to-end `zero --experimental=prove` (`spec-check` + `prove --target linux-aarch64` → `zerolang-proof-receipt-v2` + `.smt2` VCs) on Tier A bundles (`morton4x4_encode`, `edge_eval_28_4`, `bbox_clamp_u64`) + `tile_clear_neon`.
  - Built Tier B audited `ext_sme_fmopa_16x16` (56 B) + `ext_crc32c_buf` (60 B) and packed a **614-byte pure-`zerolang` static PIE ELF64 (`build/neon3d_m0_smoke`)** executing live 512-bit SME `FMOPA ZA0.S` + hardware `CRC32C` (`0xa8e1a9ce`, bit-exact against oracle via `scripts/verify_m0.sh`).
- **Milestone 1 — First Visual Goal: Rotating `.obj` Model in Native Hyprland Wayland Window (Tier A Proven Golden Oracle):** *(DONE — 2026-12-22)*
  - **6,808-byte pure-`zerolang` static PIE ELF64** (`src/aarch64/neon3d_m1_obj.hex` → `build/neon3d_m1_obj`) with zero libc, zero `libwayland`, zero SDL, zero C compiler/assembler/linker.
  - Configurable internal resolution (`--res WxH` / `-r WxH`, tested `320×240` → `1920×1080`) + **hardware `wp_viewporter` window scaling** (`wp_viewport::set_destination(win_w, win_h)`) with exact 1:1 pixel-aspect projection across arbitrary Hyprland tiled/resized windows.
  - Pure AArch64 `.obj` parser (`assets/torus_knot.obj` + `assets/dual_knots.obj`, `o`/`g` per-object IDs) + **Targeted Per-ID Phong Tessellation pass** (`--tess <0..6>`, `--tess-id <id>:<0..6>`, $S^2=(L+1)^2$ crack-free curved sub-triangles, also exposed in `include/neon3d.h`) + 128-bit NEON clear + wall-clock decoupled 3D rotation (`CLOCK_MONOTONIC_RAW`) + reversed-Z depth buffer + 3-point specular shading + top-right FPS/frametime bitmap HUD + `CRC32C`.
  - Live native Hyprland Wayland window (`neon-3d 1280x720 | 679 FPS` on 1 core, `800×600` at `1,061 FPS`, `xwayland: 0`, triple-buffered uncapped `memfd` `wl_shm`).
- **Milestone 2 — 18-Core `sys_arm64` Cluster Pool & V-Buffer Tiling:** *(Next)*
  - Pure `.hex` Linux `clone` + `sched_setaffinity` + LSE `LDADDAL` 2-level tree barrier + `WFET` worker pool; `HotTriRaster`/`ColdTriShade` split; 256B thread-local bins; 1→18 core scaling benchmark.
- **Milestone 3 — Tier A Proven Integer NEON + FP16 Shader Kernels:**
  - Proven NEON Hi-Z min-Z pyramid, active-mask compaction, 4×-unrolled tile blits/clears; audited FP16 (`asimdhp`/`asimdfhm`) PBR + premultiplied 1-FMA blending + stacked material layers.
- **Milestone 4 — Audited `ext_sve2` Morton Texture Gather & Predicated Shading:**
  - Proven Morton 2D addressing + `SM=0` SVE2 `LD1W` vector-index gather over 4×4 64B texture blocks + `HISTCNT` material bucketing.
- **Milestone 5 — Audited `ext_sme` 512-bit (`ZA` 16×16 Matrix Tile) Engine:**
  - `SM=1` dual-path rasterizer (`SMOPA`/`FMOPA` 16×16 edge/depth tiles + 16-tri AoSoA 512b SSVE), 16-vertex MVP `FMOPA`, 16×16 tiled deferred multi-light (`smef16f32`/`smeb16f32`/`smei8i32`), `ZA` transpose separable bloom, and full differential parity checks against Milestone 1 Tier A proven oracle.
- **Milestone 6 — Embeddable `libneon3d` Surface + 1080p Showcase & Proof/Silicon Report:**
  - Expose AAPCS64 [`include/neon3d.h`](./include/neon3d.h) entry points, run 1080p 100K/1M-tri PBR + OIT + shadow showcase, and publish full proof receipts (`zerolang-proof-receipt-v2`) + ISA & N-core scaling report in `devlog.md`.
