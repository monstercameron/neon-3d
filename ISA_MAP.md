# neon-3d — Complete AArch64 ISA & Extension Map

All extensions below are **present on this 18-core Qualcomm Oryon host** and **verified live** with `gcc -O2 -march=native` (GCC 16.1.1, Linux `7.3.6` aarch64).

### Live Hardware Smoke Test Results
- `SVE2 VL` = **16 B** (`4 × FP32`, `8 × FP16`, `16 × U8`)
- `SME SVL` = **64 B** (`16 × FP32`, `32 × FP16`, `64 × U8` → four **16×16 FP32/INT32 `ZA` tiles**)
- Live execution confirmed: `SME FMOPA` (`96.0`), `CRC32C`, `RNDR`, `DOTPROD`, `FP16`, `I8MM (SMMLA)`, `BF16 (BFMMLA)`.

---

## Tier 1 — Core SIMD, Matrix & Compute Extensions (Primary Performance Multipliers)

| Extension (`lscpu` flag) | Key Instructions / Intrinsics | Mode | Exact Role in `neon-3d` |
|---|---|---|---|
| **SME (`sme`, `smef32f32`)** | `FMOPA ZA0..3.S`, `LD1W`/`ST1W` H/V slices, `MOVA` | `SM=1` | **16×16 tile edge & depth eval** (`E0, E1, E2, Z` for 256 px via rank-2 outer products in `ZA`); **16-vertex MVP transform** (`4×4 × 4×16`); **hardware 16×16 transpose** (AoS↔SoA & separable bloom/blur). |
| **Streaming SVE (`sme`, 512-bit `SVL=64B`)** | All non-gather SVE2 vector ops at **512-bit width** (`16×FP32`, `32×FP16`, `64×U8`) | `SM=1` | **Triangle-parallel micro-tri rasterizer** (16 small tris/vector AoSoA); **16-wide FP32 / 32-wide FP16** PBR lighting, ACES tonemap, gamma/sRGB encode, depth compare & V-buffer blend. |
| **SME Low-Precision Matrix (`smef16f32`, `smeb16f32`, `smei8i32`)** | `FMOPA` (FP16→FP32, 2× k-accum), `BFMOPA` (BF16→FP32, 2× k-accum), `SMOPA`/`UMOPA` (INT8→INT32, 4× k-accum) | `SM=1` | **Tiled deferred multi-light shading** (`16 pixels × 16 lights` `N·L`/`N·H` dot matrices at 2×–4× FP32 rate); **exact fixed-point subpixel edge evaluation** (`SMOPA`); **SSAO / SH irradiance** hemisphere projection. |
| **SVE / SVE2 (`sve`, `sve2`, `svei8mm`, `svebf16`)** | `WHILELO`, `LD1W` vector-index gather, `ST1W` scatter, `TBL`, `MATCH`, `HISTCNT`, `SQRDMULH` | `SM=0` | **Phase 2B texture fetch** (`svld1_gather_u32index` over 4×4 Morton-tiled mipmaps — forbidden in `SM=1`); predicated tail-free active-pixel shading; `HISTCNT` for tile material/triangle histograms. |
| **NEON (`asimd`)** | `LDR Q` / `LDP Q`, `FMLA`, `FMINNM`/`FMAXNM`, `CNT`, `UADDLV`, `TBL`, `XTN` | `SM=0` | Phase 1 binning & bounding boxes, **Hi-Z min-Z pyramid**, fast `16B`/`64B` tile clear & blit, **`zerolang` verified micro-kernels** (`zerolang-neon-arm64-v1`). |
| **FP16 & FP16-FML (`fphp`, `asimdhp`, `asimdfhm`)** | `float16x8_t` (`8×FP16`), `FMLAL`/`FMLAL2` (FP16→FP32 widening FMA) | `SM=0` / `SM=1` | **8-wide (NEON) / 32-wide (SSVE) HDR color & normal shading**; widening `FMLAL` accumulates FP16 light contributions into FP32 without precision loss. |
| **Fixed-Point Rounding Multiply (`asimdrdm`)** | `SQRDMLAH` / `SQRDMLSH` (Q15/Q31 saturating rounding FMA) | `SM=0` | Exact fixed-point bilinear texture blending & sRGB/HDR integer tone-curve interpolation. |
| **DotProd (`asimddp`), `i8mm`, `bf16`** | `UDOT`/`SDOT`, `SMMLA`/`UMMLA`, `BFMMLA`, `BFDOT` | `SM=0` / `SM=1` | Quantized `int8` normal-map / spherical-harmonics lighting & SSAO occlusion kernels; `BF16` light-probe & shadow-filter matrix multiplies outside `ZA`. |
| **Reciprocal Precision & Fast Rounding (`rpres`, `frint`, `afp`)** | `FRECPE`/`FRSQRTE` (12-bit initial accuracy!), `FRINT32Z`/`FRINT64Z`, `FPCR.AH` | `SM=0` / `SM=1` | **1-step Newton-Raphson `1/w` (perspective divide) and `rsqrt(dot(N,N))`** (cuts NR steps in half vs 8-bit ARMv8.0!); branchless float→int32 pixel coord truncation (`frint32z`). |
| **Complex Math (`fcma`)** | `FCMLA`, `FCADD` | `SM=0` / `SM=1` | 2D screen-space / UV rotations, anisotropic filter kernel rotation, and optional FFT bloom/bokeh passes. |

---

## Tier 2 — Concurrency, Synchronization & Memory Hierarchy Extensions

| Extension (`lscpu` flag) | Key Instructions / Intrinsics | Exact Role in `neon-3d` |
|---|---|---|
| **LSE Atomics (`atomics`)** | `LDADDAL`, `CASAL`, `SWPAL`, `LDMAX`/`LDMIN` | Single-instruction lock-free cluster queue pops (`cluster_q[0..2]`), 2-level tree barrier arrival, and cross-cluster batch steals. |
| **Release-Consistent Acquire (`lrcpc`, `lrcpc3`)** | `LDAPR`, `LDAPUR`, `STLUR` (weaker-than-`LDAR` acquire loads) | Faster acquire loads on worker spin/poll loops and Phase 1→2 immutable bin handoff without unnecessary store-load serialization. |
| **Timed Wait-For-Event (`wfxt`)** | `WFET`, `WFIT` | Ultra-low-power, sub-microsecond worker parking between frames (spin via `WFET` for e.g. 50 µs before falling back to OS futex). |
| **Flag Manipulation (`flagm`, `flagm2`)** | `CFINV`, `RMIF`, `SETF8`, `SETF16`, `AXFLAG`, `XAFLAG` | Branchless clip-plane / outcode flag packing in triangle setup. |
| **Cache & Memory (`dcpop`, `dcpodp`, `uscat`)** | `STNP` (non-temporal pair store), `PRFM` (prefetch), unaligned single-copy atomicity | `STNP` on final 64×64 RGBA8 framebuffer flush so finished pixels don't evict hot textures/meshlets from L2; `PRFM PLDL1KEEP` prefetching next `HotTriRaster` cache line. |

---

## Tier 3 — Determinism, Procedural Noise, Hashing & Misc Extensions

| Extension (`lscpu` flag) | Key Instructions / Intrinsics | Exact Role in `neon-3d` |
|---|---|---|
| **Hardware CRC32 (`crc32`)** | `__crc32cd` / `CRC32CX` | **~50+ GB/s hardware framebuffer checksum** at the end of every benchmark frame for instant golden-oracle regression verification. |
| **Hardware RNG (`rng`)** | `__rndr` / `RNDR` | True hardware entropy seed for stochastic TAA subpixel jitter, blue-noise dithering, and Monte Carlo SSAO/soft-shadow sampling. |
| **AES / PMULL (`aes`, `pmull`, `sveaes`, `svepmull`)** | `AESE` / `AESMC`, `PMULL` | **Ultra-fast 1-cycle/block bijective hash & procedural PRNG** (1–2 rounds of `vaeseq_u8` beats PCG/xorshift for high-quality per-pixel blue-noise/dither/hash in shaders!); `PMULL` for fast Morton/bit-mix hashes. |
| **JS Conversion (`jscvt`)** | `FJCVTZS` | Niche (`double → int32 mod 2^32`), not needed for FP32 rasterizer (use `FRINT32Z`/`FCVTZS`). |
| **Crypto Hashes (`sha1`, `sha2`, `sha3`, `sha512`, `sm3`, `sm4`, `svesha3`, `svesm4`)** | `SHA256H`, `EOR3` (`sha3` gives **3-input XOR `EOR3`**, `RAX1`, `BCAX`!) | **Hidden gem in `sha3`:** **`EOR3` (3-way bitwise XOR in 1 instruction!)** and **`BCAX` (`a ^ (b & ~c)`)** are general-purpose NEON/SVE2 bitwise instructions usable for fast pixel/mask blending and PRNGs! |
| **Security / System (`bti`, `dit`, `ssbs`, `sb`, `ecv`, `evtstrm`, `cpuid`)** | `BTI`, `SB`, `CNTVCT_EL0` (`ecv` self-synchronized counter) | `CNTVCT_EL0` / `CLOCK_MONOTONIC_RAW` low-overhead per-stage cycle telemetry; `BTI` branch-target compliance for indirect ISA dispatch tables and `mmap`'d `zerolang` leaves. |

---

## Summary: `zerolang` + `zero prove` Two-Tier Verification Split

Because `neon-3d` is authored **100% in `zerolang` `.hex` machine code** (zero C compiler / assembler / linker in the engine build), extensions split cleanly into two strict verification tiers:

- **Tier A — Formally SMT-Proven (`zero --experimental=prove prove --target linux-aarch64` → `zerolang-proof-receipt-v2`):**
  - Covers **ARMv8.0-A scalar + integer NEON (`zerolang-neon-arm64-v1` & `--smt-only`)**: fixed-point `28.4`/`16.16` edge functions, Morton 2D encode/decode, bbox & bin bounds, V-buffer clear/depth, Hi-Z integer min/max (`uminv`/`umaxv`), active-pixel compaction, integer blend/pack oracles.
- **Tier B — SHA-256-Sealed Audited Extension & Syscall Bundles (`zero lint-offsets` + `zero pack` + `objdump` 100% cross-check + differential parity against Tier A proven oracles):**
  - Covers **SME 512-bit (`FMOPA`/`SMOPA`/`BFMOPA`/`ZA`/SSVE)**, **SVE2 gather (`LD1W`/`HISTCNT`)**, **FP16/BF16/I8MM/DotProd/RPRES/AES/EOR3/CRC32C/RNDR**, and **Linux AArch64 syscalls (`clone`, `futex`, `mmap`/`MADV_HUGEPAGE`, `LDADDAL`, `WFET`, `STNP`)**.
- **Runtime Dispatch (`--isa scalar|neon|sve2|sme|auto`):** Every bundle adheres to AAPCS64, enabling live A/B comparison across ISA tiers and zero-overhead differential verification of Tier B hardware kernels against Tier A SMT-proven math.
