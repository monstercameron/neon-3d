# NEON-3D

### *Are We Ready to Ditch Programming Languages Altogether?*

**A 148,256-byte (`144.8 KiB`) AArch64 AAA 3D game engine — PBR, TAA, GTAO, 5-stage HDR Bloom, CAS, 180° Motion Blur, 2.5D Tiled Lighting, Jolt Rigid-Body Physics + ECS, Skeletal Animation & Skinning, Wayland/Win32 Display Clients, and a 24-Register Native AArch64 Lua JIT — emitted directly into bare machine code via [`zerolang`](https://github.com/vercel-labs/zerolang) + [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md).**

> **Zero C compiler · Zero LLVM · Zero assembler · Zero linker · Zero libc · Zero `libpthread` · Zero `libwayland` · Zero GPU**
>
> **Core Toolchain:** Built and verified with [vercel-labs/zerolang](https://github.com/vercel-labs/zerolang) & [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md) · Interactive report powered by [GoWebFrameWerks](https://github.com/monstercameron/GoWebFrameWerks) + [GoWebFrameWidgets](https://github.com/monstercameron/GoWebFrameWidgets)

![NEON-3D Shoothouse 1920x1080 CPU Render](docs/images/shoothouse_hero.png)
*Captured directly from the `148,256 B` pure-[`zerolang`](https://github.com/vercel-labs/zerolang) binary (`1920×1080 --fx-ultra`, CPU-only on Qualcomm Oryon).*

---

## Live Interactive Report (GoWebFrameWerks + GoWebFrameWidgets)

**Live GitHub Pages Report:** [https://monstercameron.github.io/neon-3d/](https://monstercameron.github.io/neon-3d/)

This repository includes a 5-page interactive **Thesis, Cross-Silicon uArch (Oryon + N1X), Windowing & Engine Microarchitecture Report** built with **[GoWebFrameWerks](https://github.com/monstercameron/GoWebFrameWerks)** and **[GoWebFrameWidgets](https://github.com/monstercameron/GoWebFrameWidgets)** and exported as a static GitHub Pages bundle in [`docs/`](docs/):

- **[Thesis & Causal Precedence (`/#/`)](https://monstercameron.github.io/neon-3d/):** Interactive `widgets.NodeEditor` Precedence DAG (`T0 → T4`, not calendar dates), searchable `widgets.DataTable`, 720p/4K/cross-silicon charts, and full-res `widgets.ImageGallery` Lightbox.
- **[Qualcomm Oryon 18-Core CPU uArch (`/#/uarch`)](https://monstercameron.github.io/neon-3d/#/uarch):** Interactive 18-core silicon die/cache/cluster topology graph (clickable core inspector, cluster hop arcs, and NEON-3D phase overlay), 18-core hardware PMU flamegraph (`425k` samples), Prime vs Perf 2× core asymmetry, Sattolo 64B cache latency cliffs (`256 KiB` vs `64 KiB` L1d), `DC ZVA` / `STNP Q` bandwidth, 6-core SME vs NEON contention, `FDIV.4S` vs `v_rcp` latency, hot-path ISA replacement speedups, and a searchable 24-instruction PMU matrix.
- **[NVIDIA RTX Spark N1X 20-Core CPU uArch (`/#/n1x`)](https://monstercameron.github.io/neon-3d/#/n1x):** Interactive 20-core silicon die/cache/cluster topology graph (clickable `20×20` hop latency arcs + 4-mode DSU phase overlay), 20-core PC-sampled flamegraph (`288.5k` samples across 4 DSU clusters), `10× Cortex-X925` + `10× Cortex-A725` 3× SIMD asymmetry, asymmetric `8 MiB` / `16 MiB` L3 cache cliffs, `20×20` inter-cluster bounce heatmap (`71.6 ns` vs `220.1 ns`), 102-instruction ISA matrix, Tasks B–H study, and `--target n1x` Waves 1–9 optimization ledger (`862 FPS` 360p / `362 FPS` 720p / `62 FPS` Native 4K UHD).
- **[Hyprland Wayland vs Windows 11 Win32 Hooks (`/#/windowing`)](https://monstercameron.github.io/neon-3d/#/windowing):** Side-by-side visual blueprints, 14-subsystem comparison ledger, and real code comparing zero-library Hyprland Wayland IPC (`AF_UNIX`, `SCM_RIGHTS` `memfd`, `wp_viewporter`, `zwp_relative_pointer`) against Windows 11 ARM64's 800-byte `x18` TEB trampoline, Per-Monitor V2 DPI, `StretchDIBits`, `DwmFlush`, and `WM_INPUT`.
- **[Core Engine uArch Infographic (`/#/architecture`)](https://monstercameron.github.io/neon-3d/#/architecture):** Visual SVG blueprints walking through the 10-phase TBDR pipeline, per-phase microsecond budget, `144.8 KiB` ELF64 binary anatomy, 18-core cluster pinning & single-word 64-bit ticket barrier, flat zero-`malloc` `mmap` slabs, and 32-register SIMD pinning.

The source Go/Wasm app lives in [`site/`](site/) and deploys from `main` / `/docs`.

---

## Visual Showcase (100% CPU-Only · Pure Machine Code)

Every pixel below was rasterized, shaded, shadowed, anti-aliased, bloomed, and tonemapped exclusively by [`build/neon3d_m1_obj`](build/neon3d_m1_obj) (`148,256 B` Oryon / `146,752 B` N1X, `zero lint-offsets` clean on both targets).

| Shoothouse Hero (`1920×1080 --fx-ultra`) | Live HDR Muzzle Flash + Jolt Physics + Lua JIT (`1920×1080`) |
| :---: | :---: |
| ![Shoothouse Hero](docs/images/shoothouse_hero.png) | ![Shoothouse Muzzle Flash](docs/images/shoothouse_muzzle_flash.png) |
| The rebuilt shooting range: photoscanned PBR surfaces from a streamed 8K virtual texture, volumetric lamps, screen-space and HDR probe reflections, parallax-mapped detail. | An HDR muzzle flash, different on every shot, that lights the benches and the steel; the spent case is a physics body. |

| 360° Interior Clipping & Warehouse IBL (`1280×720`) | Ferrari 458 Italia High-Poly PBR (`1920×1080 --fx-ultra`) |
| :---: | :---: |
| ![360 Interior](docs/images/shoothouse_360_interior.png) | ![Ferrari 458 Ultra](docs/images/ferrari_458_ultra.png) |
| Looking back from the far end of the hall: target backs, the wheel and light shafts under every strip. | Clearcoat PBR car paint, HDRI reflections, and soft shadows accelerated `2.52×` (`8.68 → 3.45 ms`) by the unified 4-wide SoA NEON shader. |

| Vanguard Soldier Skeletal Skinning (`1280×720 --fx-ultra`) | 10-Vehicle Camaro Fleet (`1280×720`) |
| :---: | :---: |
| ![Soldier Skeletal](docs/images/soldier_skeletal_ultra.png) | ![Camaro Fleet](docs/images/camaro_fleet_10.png) |
| `64 B` cache-line-aligned column-major bone slab, fused 4-wide NEON skinning (`1.64×` faster Phase 1, `84.24 dB` PSNR), and tangent-space normal mapping. | Multi-object instanced TBDR 64×64 tile binning, batched per-worker binlists, and 64-band branchless shadow map rasterization. |

### The Shooting Range, Step by Step

Same spot, same engine, seven stages of the rebuild. The full set is on the [report page](https://monstercameron.github.io/neon-3d/).

| Where it started | New layout, moving targets | Conveyor, props, first materials |
| :---: | :---: | :---: |
| ![Stage 0](docs/images/range_progress_0.jpg) | ![Stage 1](docs/images/range_progress_1.jpg) | ![Stage 2](docs/images/range_progress_2.jpg) |

| Volumetric light, parallax | Photoscans in a streamed 8K texture | HDR room probe |
| :---: | :---: | :---: |
| ![Stage 3](docs/images/range_progress_3.jpg) | ![Stage 4](docs/images/range_progress_4.jpg) | ![Stage 5](docs/images/range_progress_5.jpg) |

| Final lens and hall | Blast wave bending the room | Aiming, with depth of field |
| :---: | :---: | :---: |
| ![Stage 6](docs/images/range_progress_6.jpg) | ![Shockwave](docs/images/range_shockwave.jpg) | ![Aiming](docs/images/range_ads.jpg) |

---

## The Thesis: Are We Ready to Ditch Programming Languages Altogether?

NEON-3D is an empirical systems experiment designed to test what happens when you strip away the entire traditional software stack — C/C++/Rust compilers, LLVM, linkers, standard libraries, and GPU drivers — and emit verified AArch64 machine code straight to an ELF64 executable.

### 1. Where Direct-to-Silicon Wins Decisively
- **Zero abstraction tax:** An entire AAA-featured 3D engine, rigid-body physics engine, skeletal animation system, Wayland compositor client, and native Lua JIT fits in **`148,256 bytes`** (`144.8 KiB`) — smaller than a single JPEG thumbnail.
- **Exact microarchitecture co-design:** Direct instruction emission made it trivial to pin `24` live floating-point Lua variables across `s8..s31`, flip `FPCR.AH=1` for free `22.5-bit` `FRECPE`/`FRSQRTE` precision, pack `64 B` column-major bones onto single L1 cache lines, and empirically prove that Qualcomm Oryon's cluster-shared SME unit is `6×` slower than 18-core NEON before discarding it — while emitting a second `--target n1x` (`146,752 B`) profile tuned for Cortex-X925/A725 SVE2 gather and 4-cluster DSU scheduling from the exact same meta-emitter.
- **Zero external dependencies:** Only raw Linux syscalls (`mmap`, `clone`, `futex`, `socket`/`sendmsg` for Wayland `wl_shm`, `clock_gettime`) — or an 800-byte `x18` TEB syscall trampoline on Windows 11 ARM64.

### 2. Where Programming Languages Still Earn Their Keep
- **No ABI or ISA safety net:** One mistyped encoding — such as AArch64 `ADD Xd, Xn, Xm, LSL #k` interpreting register `31` as `XZR` instead of `SP` — silently corrupts pointers with no compiler error.
- **Portability & team ergonomics:** Hand-maintained raw ISA emitters do not port across x86_64/RISC-V/ARM64 without re-authoring, and debugging subtle concurrency races without type systems or sanitizers demands rigorous formal tooling.

### 3. The Honest Verdict
**We are not ready to hand-write raw hex for general software.**
**We *are* ready to collapse the 20-layer compiler/runtime stack into a two-tier model:**
1. **Verified Meta-Emitters ([`zerolang`](https://github.com/vercel-labs/zerolang) + [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md))** for the ultra-dense silicon kernel (`144.8 KiB`), where high-level intent and formal proofs guarantee zero undefined instructions, exact register invariants, and peak hardware efficiency.
2. **Embedded Self-Hosted JITs (`NLUA → AArch64`, `1.1 KiB`)** for gameplay and orchestration, giving authors readable high-level scripting (`scripts/range_game.lua`) that compiles directly into zero-spill native ARM64 (`3.08 ns/particle`, `39.0×` faster than the VM, `100%` bit-exact).

---

## Causal Optimization Precedence (Not Calendar Dates)

Optimizations did not happen independently — each architectural tier strictly unlocked the next:

| Order | Precedence Tier | Optimization Milestone | Requires | Measured Before → After | Impact | ELF Size |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| `01` | `T0 · Foundation` | **Bare-Metal ELF64 + [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md)** | None | `0 → 614 B` smoke ELF (zero C/LLVM/libc) | Zero toolchain | `0.6 KiB` |
| `02` | `T0 · Foundation` | **18-Core Affinity & Single-Word Barrier** | `N0` | Preemption hangs → `0/93` deadlocks (`64-bit` ticket) | **`11.6×` scale** | `34.2 KiB` |
| `03` | `T1 · Silicon & TBDR` | **64×64 TBDR V-Buffer & Split Shadows** | `N0, N1` | Monolithic → 10-phase tiled deferred pipeline | **`4.8×` overdraw cut** | `48.6 KiB` |
| `04` | `T1 · Silicon & TBDR` | **Oryon ISA Matrix & `FPCR.AH=1`** | `N0` | Drop SME (`6×` cluster bottleneck); `16.9→22.5-bit` rcp | **`1.25×` + branchless** | `54.1 KiB` |
| `05` | `T2 · Shading & Slabs` | **4-Wide SoA PBR + 16-Slot L1d Tri-Cache** | `N2, N3` | Ferrari `8.68 → 3.45 ms`; `75.1%` cache hit rate | **`2.52×` Ferrari** | `68.4 KiB` |
| `06` | `T2 · Shading & Slabs` | **Baked `256 KiB` Floor LUT + Shadow Mask** | `N2, N3` | Full PBR → `1` table load on `88%` floor quads | **`1.71×` floor pass** | `71.0 KiB` |
| `07` | `T2 · Shading & Slabs` | **SoA ECS + `64 B` Physics Body Slab** | `N0, N1` | AoS scatter → cache-line aligned Jolt slab | Zero-copy layout | `76.8 KiB` |
| `08` | `T2 · Shading & Slabs` | **NLUA v2 Optimizing Bytecode Compiler** | `N0` | `115 → 54` VM insns (`95.3 → 77.6 µs`) | **`1.23×` + JIT IR** | `81.2 KiB` |
| `09` | `T2 · Shading & Slabs` | **`64 B` Column-Major Skeletal Bone Slab** | `N0, N2` | Row-major transpose → pre-transposed `3×4` + ping-pong | **`1.35×` skinning** | `84.5 KiB` |
| `10` | `T3 · Fusion & Carmack` | **Decoupled 8px Shade, 2.5D Z-Bands & 3-Barrier Post** | `N4, N5` | 720p `--fx-ultra` `322 → 501 FPS` (`1.99 ms`) | **`1.56×` full frame** | `89.4 KiB` |
| `11` | `T3 · Fusion & Carmack` | **`46×` NEON Jolt Physics & Shared Gfx↔Phys Cull** | `N6, N2` | Chaos `410 → 8.9 µs`; Settled `350 → 4.9 µs`; P1 `1.32×` | **`46× / 71.3×`** | `92.1 KiB` |
| `12` | `T3 · Fusion & Carmack` | **`24-Reg` Zero-Spill AArch64 Lua JIT** | `N7, N3` | `95.3 → 2.50 µs` (`640` particles + `32` calls) | **`39.0×` Lua** | `94.3 KiB` |
| `13` | `T3 · Fusion & Carmack` | **Fused 4-Wide NEON Skinning + 1-Bone Skip** | `N8, N3` | Soldier P1 `1.64×` faster; 720p Ultra `510 → 527 FPS` | **`1.64×` P1 skin** | `96.2 KiB` |
| `14` | `T4 · Triple-A Polish` | **3D Sutherland-Hodgman Near-Plane Clipping** | `N4, N9` | Wall wrap-around skew → exact `z_near = 0.08` clip | Zero clip artifacts | `97.4 KiB` |
| `15` | `T4 · Triple-A Polish` | **Sub-Texel 4×4 NEON PCF + Indoor Warehouse IBL** | `N9–N13` | Smooth penumbra, bay shadows & interior point lights | **AAA @ `462 FPS`** | `95.7 KiB` |
| `16` | `T4 · Flamegraph & Dual-Silicon` | **FP16 Half-Res Depth Pyramid + Always-Fused Bloom0 + `--target n1x`** | `N14` | Oryon `462 → 506–515 FPS` 720p / `68–72 FPS` 4K; N1X `239 → 362 FPS` / `62 FPS` 4K | **>60 FPS 4K on Both CPUs** | **`96.5 KiB`** |

---

## Measured Cross-Silicon Benchmarks (Verified on `8dd4859`)

### Resolution Scaling (`--fx-ultra`, Full PBR + TAA + GTAO + Bloom + CAS + Physics + Lua JIT)

| Resolution | Pixels / Frame | Qualcomm Oryon 18-Core (`-j 17`, Linux, `98,768 B`) | NVIDIA RTX Spark N1X 20-Core (`-j 20`, Win11 ARM64, `98,640 B`) | Oryon Throughput |
| :--- | ---: | ---: | ---: | ---: |
| **640×360 (360p)** | `230,400` | **`1,038 FPS`** med / `1,065` peak (`0.96 ms`) | **`862 FPS`** (`1.15 ms`, `+67.7%` vs Wave 0) | `245 Mpix/s` |
| **1280×720 (720p)** | `921,600` | **`506 FPS`** med / **`515` peak** (`1.97 ms`) | **`362 FPS`** (`2.75 ms`, `+51.5%` vs Wave 0) | `475 Mpix/s` |
| **1600×900 (900p)** | `1,440,000` | **`339 FPS`** med / `346` peak (`2.94 ms`) | **`244 FPS`** (`4.09 ms`, `+34.8%` vs Wave 0) | `498 Mpix/s` |
| **1920×1080 (1080p)** | `2,073,600` | **`249 FPS`** med / `251` peak (`4.00 ms`) | **`193 FPS`** (`5.16 ms`, `+36.9%` vs Wave 0) | `520 Mpix/s` |
| **2560×1440 (1440p)** | `3,686,400` | **`148 FPS`** med / `150` peak (`6.75 ms`) | **`126 FPS`** (`7.92 ms`, `+37.0%` vs Wave 0) | `553 Mpix/s` |
| **3840×2160 (Native 4K UHD)** | `8,294,400` | **`68 FPS`** med / **`72` peak** (`14.62 ms`) | **`62 FPS`** (`16.06 ms`, `+47.6%` vs Wave 0) | **`597 Mpix/s`** |

> The table above is the previous range scene on `8dd4859`. The rebuilt range below shades far more per pixel, so it is slower; the engine itself is within 3 % of `8dd4859` on Ferrari, Soldier and torus knot, with identical `CRC32C`.

### The Rebuilt Shooting Range (`--fx-ultra`, Qualcomm Oryon, `-j 17`)

18 lights, volumetric beams, streamed virtual texture with parallax, screen-space and probe reflections, 255 ECS entities. Not yet measured on N1X.

| Resolution | Median | Frame time |
| :--- | ---: | ---: |
| **640×360** | `376 FPS` | `2.65 ms` |
| **1280×720** | **`145 FPS`** | `6.88 ms` |
| **1600×900** | `98 FPS` | `10.12 ms` |
| **1920×1080** | **`69 FPS`** | `14.43 ms` |
| **2560×1440** | `39 FPS` | `25.21 ms` |
| **3840×2160** | `17 FPS` | `56.44 ms` |

### Secondary Scenes & Cross-Silicon Determinism (`8dd4859`)

| Workload | Qualcomm Oryon 18-Core (Linux) | NVIDIA RTX Spark N1X 20-Core (Win11 ARM64) | Verification |
| :--- | ---: | ---: | :--- |
| **Ferrari 458 (`240K` tris, `--fx-ultra`)** | **`244 FPS`** 720p · **`64 FPS`** 4K (`15.61 ms`) | **`205 FPS`** 720p · **`57 FPS`** 4K | `62–81 dB` PSNR vs reference scalar |
| **Vanguard Soldier (`--anim --fx-ultra`)** | **`846 FPS`** med / `887` peak (`1.18 ms`, 720p) | **`503 FPS`** (`1.98 ms`, 720p) | `84.24 dB` PSNR, 64B col-major bones |
| **10-Car Camaro Fleet (`720p`)** | **`701 FPS`** med / `738` peak (`1.43 ms`, `-j 12`) | — | Multi-object TBDR binning |
| **Jolt Physics + Lua JIT (`--phys-sim 2.0`, previous range)** | **`225 PTS x2`** (`CRC32C=0xcc863367`) | **`225 PTS x2`** (`CRC32C=0xe6f97097`) | Identical physics & Lua score across OSes |
| **Thread Determinism (`-j 1 / 12 / 17`)** | **`CRC32C=0xe2f08550`** (exact match) | `zero lint-offsets: ok` (`1,469` labels) | `0` undefined AArch64 insns on both targets |

### Subsystem Speedups & Verification

| Subsystem | Baseline | Optimized | Speedup | Accuracy / Verification |
| :--- | ---: | ---: | :---: | :--- |
| **Jolt Rigid-Body Physics (Settled, 120 bodies)** | `350.0 µs` | **`4.9 µs`** | **`71.3×`** | Bit-exact sleeping + wake-on-impulse |
| **Jolt Rigid-Body Physics (Chaos, 120 bodies)** | `410.0 µs` | **`8.9 µs`** | **`46.0×`** | 4-wide NEON sequential-impulse solver |
| **Lua Scripting (`640` particles + `32` calls)** | `95.3 µs` | **`2.50 µs`** | **`39.0×`** | `100%` bit-exact checksum (`3.08 ns/particle`) |
| **P9 GTAO (4K UHD, Half-Res FP16 Depth Pyramid)** | `8.79%` | **`2.89%`** | **`3.04×`** | `FCVTAS` rounded taps, `29.5×` cycle ROI |
| **Ferrari 458 Italia (`-j 12`)** | `8.68 ms` | **`3.29 ms`** | **`2.64×`** | `62–81 dB` PSNR vs reference scalar |
| **Camera-Moving `--fx-ultra` (`-j 12`)** | `6.12 ms` | **`3.10 ms`** | **`1.97×`** | Vectorized TAA + motion blur + floor MVs |
| **Vanguard Soldier Skeletal Phase 1** | `1.00×` | **`1.64×`** | **`1.64×`** | `84.24 dB` PSNR vs scalar reference |

---

## Quickstart & Verification

> Requires **Linux AArch64** (NEON required; Wayland compositor for interactive window mode, or `--bench` / `--ppm` for headless operation) or **Windows 11 ARM64** via [`win32/`](win32/). Built with [`vercel-labs/zerolang`](https://github.com/vercel-labs/zerolang) (`zero 0.16.0` + [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md)).

### 1. Emit & Verify the `148,256 B` (Oryon) & `146,752 B` (N1X) Pure-Machine-Code Targets
```bash
# Re-emit Oryon Linux ELF64 and N1X Win64 ARM64 machine-code targets from pure zerolang encoders
python3 scripts/emit_m1_hex.py --target oryon
python3 scripts/emit_m1_hex.py --target n1x

# Verify 0 undefined instructions in code section & check symbol/offset integrity via zerolang
./bin/zero lint-offsets --file src/aarch64/neon3d_m1_obj.hex
./bin/zero lint-offsets --file src/aarch64/neon3d_n1x.hex
objdump -D -b binary -m aarch64 --start-address=0x00b0 --stop-address=0x22000 build/neon3d_m1_obj | grep -c '\.inst'
```

### 2. Play the Shooting Range Live in Wayland
```bash
./build/neon3d_m1_obj assets/pistol_fps.obj --fps \
  --tex assets/pistol_range.n3vt --anim assets/pistol.skl \
  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \
  --fx-ultra --res 1280x720 -j 17
```
*Controls: `WASD` move · `Shift` sprint · `Ctrl` crouch · `Space` jump · Mouse look · `Left Click` fire · `Right Click` aim · `R` reload · `G` grenade · `T` push · `V` moon gravity · `X` / `F5` reset the range · `Esc` quit.*
*15-round magazine and 60 in reserve; walk back to the firing line with an empty gun and pull the trigger to restock.*

### 3. Headless Benchmarks, Tests & High-Res Renders
```bash
# Benchmark the range (change --res for the other rows of the table)
./build/neon3d_m1_obj assets/pistol_fps.obj --fps \
  --tex assets/pistol_range.n3vt --anim assets/pistol.skl \
  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \
  --fx-ultra --res 1280x720 -j 17 --bench

# Play the range by script: 15 scenarios against the real binary on a private Wayland socket (about 6 minutes)
python3 tests/range/test_range.py /tmp/range_captures

# Rebuild the range: scene + virtual texture (fetches 1.1 GB of CC0 photoscans on the first run), then gameplay
python3 scripts/fetch_scans.py && python3 scripts/build_shoothouse_v2.py
python3 scripts/luac_nlua.py scripts/range_game.lua assets/range_game.nlua

# Render Ferrari 458 Italia to out.ppm (1920x1080 --fx-ultra)
./build/neon3d_m1_obj assets/ferrari_458.obj \
  --tex assets/ferrari_mat.ppm --orm assets/ferrari_orm.ppm \
  --normal assets/ferrari_normal.ppm --fx-ultra \
  --res 1920x1080 -j 12 --ppm
```

### 4. Rebuild the GitHub Pages Report Locally
```bash
cd site
fw build --config fw.pages.json --profile release
fw export --config fw.pages.json --target github-pages --out ../docs
touch ../docs/.nojekyll
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`build/neon3d_m1_obj`](build/neon3d_m1_obj) | Verified `148,256 B` (`144.8 KiB`) pure-[`zerolang`](https://github.com/vercel-labs/zerolang) Linux AArch64 ELF64 engine binary |
| [`scripts/emit_m1_hex.py`](scripts/emit_m1_hex.py) | Dual-target AArch64 machine-code emitter (`--target oryon|n1x`: TBDR, PBR, TAA, GTAO, Bloom, CAS, Skinning, Wayland) |
| [`scripts/emit_ecs_jolt.py`](scripts/emit_ecs_jolt.py) | `64 B` SoA ECS + `46×` NEON Jolt rigid-body physics emitter |
| [`scripts/emit_lua_vm.py`](scripts/emit_lua_vm.py) | NLUA bytecode VM + `1.1 KiB` `24-reg` zero-spill native AArch64 Lua JIT emitter |
| [`scripts/luac_nlua.py`](scripts/luac_nlua.py) | Optimizing NLUA v2 bytecode compiler (`scripts/range_game.lua → assets/range_game.nlua`) |
| [`scripts/build_shoothouse_v2.py`](scripts/build_shoothouse_v2.py) | Shooting range builder: geometry, props, mechanisms, animation clips, ECS scene and texture painting |
| [`scripts/vt_pack.py`](scripts/vt_pack.py), [`scripts/env_probe.py`](scripts/env_probe.py), [`scripts/fetch_scans.py`](scripts/fetch_scans.py) | Virtual texture packer (`.n3vt`), HDR light probe baker, CC0 photoscan download (ambientCG) |
| [`tests/range/`](tests/range/) | Scripted play-through of the range against the real binary: private Wayland compositor, input, frame and entity checks |
| [`AGENTS.md`](AGENTS.md) | Mandatory multi-agent engineering, full-test, whole-source update, and re-verification contract |
| [`docs/`](docs/) | Static **GitHub Pages** report ([GoWebFrameWerks](https://github.com/monstercameron/GoWebFrameWerks) + [GoWebFrameWidgets](https://github.com/monstercameron/GoWebFrameWidgets)), showcase images, [`oryon_isa_matrix.md`](docs/oryon_isa_matrix.md), and [`n1x_uarch_matrix.md`](docs/n1x_uarch_matrix.md) |
| [`win32/`](win32/) | Native **Windows 11 ARM64** syscall/Win32 display bridge (`neon3d_win32.c`, `syscall_tramp.S`) + N1X silicon uArch & 102-instruction ISA probes (`n1x_uarch_probe.c`, `n1x_isa_matrix_probe.c`) |
| [`site/`](site/) | Go source for the interactive GitHub Pages thesis & precedence report |
| [`proofs/`](proofs/) & [`catalog/`](catalog/) | [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md) formal verification proofs & verified AArch64 ISA micro-kernels |
| [`devlog.md`](devlog.md) | Complete 58-section engineering log documenting every experiment, bug, and benchmark |
| [`GOALS.md`](GOALS.md), [`API.md`](API.md), [`ISA_MAP.md`](ISA_MAP.md), [`SHADERS_AND_LAYERS.md`](SHADERS_AND_LAYERS.md) | Engine architecture, ISA mapping, shader layout, and public C-ABI/script API docs |
