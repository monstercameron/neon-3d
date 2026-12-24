# NEON-3D

### *Are We Ready to Ditch Programming Languages Altogether?*

**A 98,032-byte Linux AArch64 18-core AAA 3D game engine — PBR, TAA, GTAO, 5-stage HDR Bloom, CAS, 180° Motion Blur, 2.5D Tiled Lighting, Jolt Rigid-Body Physics + ECS, Skeletal Animation & Skinning, Wayland Client, and a 24-Register Native AArch64 Lua JIT — emitted directly into an ELF64 binary via `zerolang` + `zero prove`.**

> **Zero C compiler · Zero LLVM · Zero assembler · Zero linker · Zero libc · Zero `libpthread` · Zero `libwayland` · Zero GPU**

![NEON-3D Shoothouse 1920x1080 CPU Render](docs/images/shoothouse_hero.png)
*Captured directly from the `98,032 B` pure-`zerolang` binary (`1920×1080 --fx-ultra`, CPU-only on Qualcomm Oryon).*

---

## Live Interactive Report (GoWebFrameWerks + GoWebFrameWidgets)

**Live GitHub Pages Report:** [https://monstercameron.github.io/neon-3d/](https://monstercameron.github.io/neon-3d/)

This repository includes a 5-page interactive **Thesis, Cross-Silicon uArch (Oryon + N1X), Windowing & Engine Microarchitecture Report** built with **GoWebFrameWerks** and **GoWebFrameWidgets** and exported as a static GitHub Pages bundle in [`docs/`](docs/):

- **[Thesis & Causal Precedence (`/#/`)](https://monstercameron.github.io/neon-3d/):** Interactive `widgets.NodeEditor` Precedence DAG (`T0 → T4`, not calendar dates), searchable `widgets.DataTable`, 720p/4K/speedup charts, and full-res `widgets.ImageGallery` Lightbox.
- **[Qualcomm Oryon 18-Core CPU uArch (`/#/uarch`)](https://monstercameron.github.io/neon-3d/#/uarch):** Interactive 18-core hardware PMU flamegraph (`425k` samples), Prime vs Perf 2× core asymmetry, Sattolo 64B cache latency cliffs (`256 KiB` vs `64 KiB` L1d), `DC ZVA` / `STNP Q` bandwidth, 6-core SME vs NEON contention, `FDIV.4S` vs `v_rcp` latency, hot-path ISA replacement speedups, and a searchable 24-instruction PMU matrix.
- **[NVIDIA RTX Spark N1X 20-Core CPU uArch (`/#/n1x`)](https://monstercameron.github.io/neon-3d/#/n1x):** Interactive 20-core PC-sampled flamegraph (`288.5k` samples across 4 DSU clusters), `10× Cortex-X925` + `10× Cortex-A725` 3× SIMD asymmetry, asymmetric `8 MiB` / `16 MiB` L3 cache cliffs, `20×20` inter-cluster bounce heatmap (`71.6 ns` vs `220.1 ns`), 102-instruction ISA matrix, Tasks B–H study, and `--target n1x` Waves 1–9 optimization ledger (`862 FPS` 360p / `362 FPS` 720p / `62 FPS` Native 4K UHD).
- **[Hyprland Wayland vs Windows 11 Win32 Hooks (`/#/windowing`)](https://monstercameron.github.io/neon-3d/#/windowing):** Side-by-side visual blueprints, 14-subsystem comparison ledger, and real code comparing zero-library Hyprland Wayland IPC (`AF_UNIX`, `SCM_RIGHTS` `memfd`, `wp_viewporter`, `zwp_relative_pointer`) against Windows 11 ARM64's 800-byte `x18` TEB trampoline, Per-Monitor V2 DPI, `StretchDIBits`, `DwmFlush`, and `WM_INPUT`.
- **[Core Engine uArch Infographic (`/#/architecture`)](https://monstercameron.github.io/neon-3d/#/architecture):** Visual SVG blueprints walking through the 10-phase TBDR pipeline, per-phase microsecond budget, `95.7 KiB` ELF64 binary anatomy, 18-core cluster pinning & single-word 64-bit ticket barrier, flat zero-`malloc` `mmap` slabs, and 32-register SIMD pinning.

The source Go/Wasm app lives in [`site/`](site/) and deploys from `main` / `/docs`.

---

## Visual Showcase (100% CPU-Only · Pure Machine Code)

Every pixel below was rasterized, shaded, shadowed, anti-aliased, bloomed, and tonemapped exclusively by [`build/neon3d_m1_obj`](build/neon3d_m1_obj) (`98,032 B`, `0` undefined AArch64 instructions across `23,514` disassembled lines).

| Shoothouse Hero (`1920×1080 --fx-ultra`) | Live HDR Muzzle Flash + Jolt Physics + Lua JIT (`1920×1080`) |
| :---: | :---: |
| ![Shoothouse Hero](docs/images/shoothouse_hero.png) | ![Shoothouse Muzzle Flash](docs/images/shoothouse_muzzle_flash.png) |
| Cook-Torrance PBR, 4×4 sub-texel NEON PCF shadows, TAA, 2×2 GTAO, 5-stage HDR Bloom, CAS sharpening, and skeletal pistol viewmodel. | Live `--phys-sim 2.0` firing with randomized bright HDR muzzle flash point light, rigid-body physics, recoil animation, and `39.0×` JIT-compiled Lua scoring. |

| 360° Interior Clipping & Warehouse IBL (`1280×720`) | Ferrari 458 Italia High-Poly PBR (`1920×1080 --fx-ultra`) |
| :---: | :---: |
| ![360 Interior](docs/images/shoothouse_360_interior.png) | ![Ferrari 458 Ultra](docs/images/ferrari_458_ultra.png) |
| Exact 3D Sutherland-Hodgman near-plane triangle clipping (`z_near = 0.08`), seamless industrial walls, overhead bay shadows, and full-screen interior point lights. | Clearcoat PBR car paint, HDRI reflections, and soft shadows accelerated `2.52×` (`8.68 → 3.45 ms`) by the unified 4-wide SoA NEON shader. |

| Vanguard Soldier Skeletal Skinning (`1280×720 --fx-ultra`) | 10-Vehicle Camaro Fleet (`1280×720`) |
| :---: | :---: |
| ![Soldier Skeletal](docs/images/soldier_skeletal_ultra.png) | ![Camaro Fleet](docs/images/camaro_fleet_10.png) |
| `64 B` cache-line-aligned column-major bone slab, fused 4-wide NEON skinning (`1.64×` faster Phase 1, `84.24 dB` PSNR), and tangent-space normal mapping. | Multi-object instanced TBDR 64×64 tile binning, batched per-worker binlists, and 64-band branchless shadow map rasterization. |

---

## The Thesis: Are We Ready to Ditch Programming Languages Altogether?

NEON-3D is an empirical systems experiment designed to test what happens when you strip away the entire traditional software stack — C/C++/Rust compilers, LLVM, linkers, standard libraries, and GPU drivers — and emit verified AArch64 machine code straight to an ELF64 executable.

### 1. Where Direct-to-Silicon Wins Decisively
- **Zero abstraction tax:** An entire AAA-featured 3D engine, rigid-body physics engine, skeletal animation system, Wayland compositor client, and native Lua JIT fits in **`98,032 bytes`** — smaller than a single JPEG thumbnail.
- **Exact microarchitecture co-design:** Direct instruction emission made it trivial to pin `24` live floating-point Lua variables across `s8..s31`, flip `FPCR.AH=1` for free `22.5-bit` `FRECPE`/`FRSQRTE` precision, pack `64 B` column-major bones onto single L1 cache lines, and empirically prove that Qualcomm Oryon's cluster-shared SME unit is `6×` slower than 18-core NEON before discarding it.
- **Zero external dependencies:** Only raw Linux syscalls (`mmap`, `clone`, `futex`, `socket`/`sendmsg` for Wayland `wl_shm`, `clock_gettime`).

### 2. Where Programming Languages Still Earn Their Keep
- **No ABI or ISA safety net:** One mistyped encoding — such as AArch64 `ADD Xd, Xn, Xm, LSL #k` interpreting register `31` as `XZR` instead of `SP` — silently corrupts pointers with no compiler error.
- **Portability & team ergonomics:** Hand-maintained raw ISA emitters do not port across x86_64/RISC-V/ARM64 without re-authoring, and debugging subtle concurrency races without type systems or sanitizers demands rigorous formal tooling.

### 3. The Honest Verdict
**We are not ready to hand-write raw hex for general software.**
**We *are* ready to collapse the 20-layer compiler/runtime stack into a two-tier model:**
1. **Verified Meta-Emitters (`zerolang` + `zero prove`)** for the ultra-dense silicon kernel (`98 KiB`), where high-level intent and formal proofs guarantee zero undefined instructions, exact register invariants, and peak hardware efficiency.
2. **Embedded Self-Hosted JITs (`NLUA → AArch64`, `1.1 KiB`)** for gameplay and orchestration, giving authors readable high-level scripting (`scripts/range_game.lua`) that compiles directly into zero-spill native ARM64 (`3.08 ns/particle`, `39.0×` faster than the VM, `100%` bit-exact).

---

## Causal Optimization Precedence (Not Calendar Dates)

Optimizations did not happen independently — each architectural tier strictly unlocked the next:

| Order | Precedence Tier | Optimization Milestone | Requires | Measured Before → After | Impact | ELF Size |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| `01` | `T0 · Foundation` | **Bare-Metal ELF64 + `zero prove`** | None | `0 → 614 B` smoke ELF (zero C/LLVM/libc) | Zero toolchain | `0.6 KiB` |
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
| `15` | `T4 · Triple-A Polish` | **Sub-Texel 4×4 NEON PCF + Indoor Warehouse IBL** | `N9–N13` | Smooth penumbra, bay shadows & interior point lights | **AAA @ `462 FPS`** | **`98.0 KiB`** |

---

## Measured Benchmarks (Qualcomm Oryon 18-Core Linux AArch64)

### Resolution Scaling (`--fx-ultra`, Full PBR + TAA + GTAO + Bloom + CAS + Physics + Lua JIT, `-j 17`)

| Resolution | Pixels / Frame | Peak Pre-Clip FPS | Final AAA Clipped FPS | Throughput |
| :--- | ---: | ---: | ---: | ---: |
| **640×360 (360p)** | `230,400` | `1,057 FPS` | `~920 FPS` | `244 Mpix/s` |
| **1280×720 (720p)** | `921,600` | **`527 FPS`** | **`462 FPS`** | `486 Mpix/s` |
| **1600×900 (900p)** | `1,440,000` | `342 FPS` | `~301 FPS` | `492 Mpix/s` |
| **1920×1080 (1080p)** | `2,073,600` | **`242 FPS`** | **`~214 FPS`** | `502 Mpix/s` |
| **2560×1440 (1440p)** | `3,686,400` | `140 FPS` | `~124 FPS` | `516 Mpix/s` |
| **3840×2160 (Native 4K UHD)** | `8,294,400` | **`72 FPS`** | **`66 FPS`** | **`597 Mpix/s`** |

### Subsystem Speedups & Verification

| Subsystem | Baseline | Optimized | Speedup | Accuracy / Verification |
| :--- | ---: | ---: | :---: | :--- |
| **Jolt Rigid-Body Physics (Settled, 120 bodies)** | `350.0 µs` | **`4.9 µs`** | **`71.3×`** | Bit-exact sleeping + wake-on-impulse |
| **Jolt Rigid-Body Physics (Chaos, 120 bodies)** | `410.0 µs` | **`8.9 µs`** | **`46.0×`** | 4-wide NEON sequential-impulse solver |
| **Lua Scripting (`640` particles + `32` calls)** | `95.3 µs` | **`2.50 µs`** | **`39.0×`** | `100%` bit-exact checksum (`3.08 ns/particle`) |
| **Ferrari 458 Italia (`-j 12`)** | `8.68 ms` | **`3.45 ms`** | **`2.52×`** | `62–81 dB` PSNR vs reference scalar |
| **Camera-Moving `--fx-ultra` (`-j 12`)** | `6.12 ms` | **`3.10 ms`** | **`1.97×`** | Vectorized TAA + motion blur + floor MVs |
| **Vanguard Soldier Skeletal Phase 1** | `1.00×` | **`1.64×`** | **`1.64×`** | `84.24 dB` PSNR vs scalar reference |

---

## Quickstart & Verification

> Requires **Linux AArch64** (NEON required; Wayland compositor for interactive window mode, or `--bench` / `--ppm` for headless operation).

### 1. Emit & Verify the `98,032 B` Pure-Machine-Code Binary
```bash
# Re-emit build/neon3d_m1_obj from pure zerolang encoders (zero C/LLVM/assembler)
python3 scripts/emit_m1_hex.py

# Verify 0 undefined instructions in code section & check symbol/offset integrity
./bin/zero lint-offsets --file src/aarch64/neon3d_m1_obj.hex
objdump -D -b binary -m aarch64 --start-address=0x00b0 --stop-address=0x17000 build/neon3d_m1_obj | grep -c '\.inst'
```

### 2. Play the Triple-A Shoothouse Live in Wayland
```bash
./build/neon3d_m1_obj assets/pistol_fps.obj --fps \
  --tex assets/pistol_albedo.ppm --orm assets/pistol_orm.ppm \
  --normal assets/pistol_normal.ppm --anim assets/pistol.skl \
  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \
  --fx-ultra --res 1280x720 -j 12
```
*Controls: `WASD` move · `Shift` sprint · `Ctrl` crouch · Mouse look · `Left Click` fire · `R` reload · `Esc` quit.*

### 3. Headless Benchmarks & High-Res Renders
```bash
# Benchmark 720p & Native 4K UHD (--fx-ultra, 17 threads)
./build/neon3d_m1_obj assets/pistol_fps.obj --fps \
  --tex assets/pistol_albedo.ppm --orm assets/pistol_orm.ppm \
  --normal assets/pistol_normal.ppm --anim assets/pistol.skl \
  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \
  --fx-ultra --res 1280x720 -j 17 --bench 120

./build/neon3d_m1_obj assets/pistol_fps.obj --fps \
  --tex assets/pistol_albedo.ppm --orm assets/pistol_orm.ppm \
  --normal assets/pistol_normal.ppm --anim assets/pistol.skl \
  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \
  --fx-ultra --res 3840x2160 -j 17 --bench 60

# Render Ferrari 458 Italia to PPM
./build/neon3d_m1_obj assets/ferrari_458.obj \
  --tex assets/ferrari_albedo.ppm --orm assets/ferrari_orm.ppm \
  --turntable --yaw 32 --pitch 18 --dist 6.0 --fx-ultra \
  --res 1920x1080 -j 12 --ppm /tmp/ferrari.ppm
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
| [`build/neon3d_m1_obj`](build/neon3d_m1_obj) | Verified `98,032 B` pure-`zerolang` Linux AArch64 ELF64 engine binary |
| [`scripts/emit_m1_hex.py`](scripts/emit_m1_hex.py) | Main AArch64 machine-code emitter (TBDR, PBR, TAA, GTAO, Bloom, CAS, Skinning, Wayland) |
| [`scripts/emit_ecs_jolt.py`](scripts/emit_ecs_jolt.py) | `64 B` SoA ECS + `46×` NEON Jolt rigid-body physics emitter |
| [`scripts/emit_lua_vm.py`](scripts/emit_lua_vm.py) | NLUA bytecode VM + `1.1 KiB` `24-reg` zero-spill native AArch64 Lua JIT emitter |
| [`scripts/luac_nlua.py`](scripts/luac_nlua.py) | Optimizing NLUA v2 bytecode compiler (`scripts/range_game.lua → assets/range_game.nlua`) |
| [`scripts/build_shoothouse_v2.py`](scripts/build_shoothouse_v2.py) | Procedural PBR Shoothouse range + prop/texture/ECS scene builder |
| [`AGENTS.md`](AGENTS.md) | Mandatory multi-agent engineering, full-test, whole-source update, and re-verification contract |
| [`docs/`](docs/) | Static **GitHub Pages** report (`GoWebFrameWerks` + `GoWebFrameWidgets`), showcase images, [`oryon_isa_matrix.md`](docs/oryon_isa_matrix.md), and [`n1x_uarch_matrix.md`](docs/n1x_uarch_matrix.md) |
| [`win32/`](win32/) | Native **Windows 11 ARM64** syscall/Win32 display bridge (`neon3d_win32.c`, `syscall_tramp.S`) + N1X silicon uArch & 102-instruction ISA probes (`n1x_uarch_probe.c`, `n1x_isa_matrix_probe.c`) |
| [`site/`](site/) | Go source for the interactive GitHub Pages thesis & precedence report |
| [`proofs/`](proofs/) & [`catalog/`](catalog/) | `zero prove` formal verification proofs & verified AArch64 ISA micro-kernels |
| [`devlog.md`](devlog.md) | Complete 55-section engineering log documenting every experiment, bug, and benchmark |
| [`GOALS.md`](GOALS.md), [`API.md`](API.md), [`ISA_MAP.md`](ISA_MAP.md), [`SHADERS_AND_LAYERS.md`](SHADERS_AND_LAYERS.md) | Engine architecture, ISA mapping, shader layout, and public C-ABI/script API docs |
