# NEON-3D

### *Are We Ready to Ditch Programming Languages Altogether?*

**A 223,224-byte (`218.0 KiB`) AArch64 AAA 3D game engine — PBR, TAA, GTAO, 5-stage HDR Bloom, CAS, 180° Motion Blur, 2.5D Tiled Lighting, Jolt Rigid-Body Physics + ECS, Skeletal Animation & Skinning, 16-Voice Hybrid Polyphonic Audio Mixer, Wayland Client, and a 24-Register Native AArch64 Lua JIT — emitted directly into bare machine code via [`zerolang`](https://github.com/vercel-labs/zerolang) (rebuilds byte for byte from source).**

> **Linux AArch64 ELF64 (`build/neon3d_m1_obj`, `223,224 B` / `218.0 KiB`):** Zero C compiler · Zero LLVM · Zero assembler · Zero linker · Zero libc · Zero `libpthread` · Zero `libwayland` · Zero GPU
>
> **Windows 11 ARM64 PE32+ (`build/neon3d_n1x.exe`, `237,056 B` / `231.5 KiB`, [`src/aarch64/neon3d_n1x_pe.hex`](src/aarch64/neon3d_n1x_pe.hex)):** Also **zero C compiler, zero Clang, zero assembler, zero linker, zero CRT** — emitted directly as a standalone `x18`-TEB-pure Windows ARM64 PE32+ binary via [`scripts/emit_win32_pe.py`](scripts/emit_win32_pe.py) with a static 6-DLL Import Table, pure AArch64 Per-Monitor V2 DPI window/Raw Input bridge, VEH crash logger, all 15 rebuilt-range modules, SVE2 hardware gathers, single-pass FP16 NEON NeDO cloth, and live `winmm waveOut` audio (the offline Clang-compiled diagnostic/probe tools remain in [`win32/`](win32/)).
>
> **macOS, Apple M4 (`build/neon3d_m4`, `265,520 B` / `259.3 KiB`, [`src/aarch64/neon3d_m4_macho.hex`](src/aarch64/neon3d_m4_macho.hex)):** no Xcode, no Clang, no linker, no `codesign`. [`scripts/emit_macos_macho.py`](scripts/emit_macos_macho.py) writes the Mach-O file with its chained fixups and ad-hoc signature, and the machine code between the engine and AppKit, Core Animation and Core Audio. Benchmarks and still pictures have run on an M4; the current build with window and sound has so far only run in the test loader ([`tests/macos/machorun.c`](tests/macos/machorun.c), devlog section 87).
>
> **Core Toolchain:** Emitted with [vercel-labs/zerolang](https://github.com/vercel-labs/zerolang) (`zero verify-leaf` + [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md) SMT-LIB2 VC generation; shipped receipts have `solver: none`) · Interactive report powered by [GoWebFrameWerks](https://github.com/monstercameron/GoWebFrameWerks) + [GoWebFrameWidgets](https://github.com/monstercameron/GoWebFrameWidgets) · Code licensed under [MIT](LICENSE) (third-party assets documented in [`ASSETS_LICENSES.md`](ASSETS_LICENSES.md))

### Watch the 4K Showcase on YouTube — Zero GPU, Zero Compiler, Live 20-Core Task Manager Proof

[![Watch NEON-3D 4K UHD Showcase on YouTube](docs/images/youtube_showcase_thumb.jpg)](https://youtu.be/Lf5R0FY-6zA)

**[Watch the 4K UHD Deep-Dive on YouTube (`https://youtu.be/Lf5R0FY-6zA`)](https://youtu.be/Lf5R0FY-6zA)** — Five minutes inside the live 33-meter shoothouse: real Windows 11 Task Manager 20-core CPU capture (`1:10`), Qualcomm Oryon vs. NVIDIA N1X die breakdowns (`1:56`), NEON / SVE2 / SME trade-offs (`2:45`), neural cloth & exotic ISA benchmarks (`3:00`), and moon-gravity blasts (`4:05`).

![NEON-3D Shoothouse 1920x1080 CPU Render](docs/images/shoothouse_hero.png)
*The rebuilt shooting range (`1920×1080 --fx-ultra`, CPU-only on Qualcomm Oryon), captured from the running game.*

---

## Live Interactive Report (GoWebFrameWerks + GoWebFrameWidgets)

**Live GitHub Pages Report:** [https://monstercameron.github.io/neon-3d/](https://monstercameron.github.io/neon-3d/)

This repository includes a 10-page interactive **Thesis, `zerolang` Inspiration, Research Journey, Cross-Silicon uArch (Oryon + N1X + Apple M4), Windowing, Cloth & Engine Microarchitecture Report** built with **[GoWebFrameWerks](https://github.com/monstercameron/GoWebFrameWerks)** and **[GoWebFrameWidgets](https://github.com/monstercameron/GoWebFrameWidgets)** and exported as a static GitHub Pages bundle in [`docs/`](docs/):

- **[Thesis, 4K Video Showcase & Causal Precedence (`/#/`)](https://monstercameron.github.io/neon-3d/):** Front-and-center 4K YouTube showcase, live flamegraph, real `.hex` vs C evidence, interactive `widgets.NodeEditor` Precedence DAG (`T0 → T4`), searchable `widgets.DataTable`, and full-res `widgets.ImageGallery` Lightbox.
- **[`zerolang`: The Inspiration & Machine-Code Toolchain (`/#/zerolang`)](https://monstercameron.github.io/neon-3d/#/zerolang):** How [`vercel-labs/zerolang`](https://github.com/vercel-labs/zerolang) sparked NEON-3D, Day-1 `222 B` `hello.hex` & `112.9 GB/s` `popcount_neon.hex` proofs, how we scaled `.hex` emission to `54k+` instructions with `zero lint-offsets` / `zero pack` / `zero verify-leaf`, and our honest `proofs/` `zero prove` receipt ledger.
- **[Research Journey & Devlog: 10 Built, 7 Thrown Out (`/#/journey`)](https://monstercameron.github.io/neon-3d/#/journey):** The honest benchmarking story behind Waves 10 & 11 — the 8% speedup reverted 34 minutes later after interleaved ABBA exposed a 17% thermal drift swing, why barrier removal & `WFET` backfired on N1X, how 16-bit FP16 shaders + superoptimizer won 25/25 rounds (`+11.44%` 4K), the `FSQRT.8H` big-vs-small-core paradox (`1.30×` A725 vs `0.55×` X925), and our 5 benchmarking rules.
- **[Qualcomm Oryon 18-Core CPU uArch (`/#/uarch`)](https://monstercameron.github.io/neon-3d/#/uarch):** Interactive 18-core silicon die/cache/cluster topology graph (clickable core inspector, cluster hop arcs, and NEON-3D phase overlay), 18-core hardware PMU flamegraph (`425k` samples), Prime vs Perf 2× core asymmetry, Sattolo 64B cache latency cliffs (`256 KiB` vs `64 KiB` L1d), `DC ZVA` / `STNP Q` bandwidth, 6-core SME vs NEON contention, `FDIV.4S` vs `v_rcp` latency, hot-path ISA replacement speedups, and a searchable 24-instruction PMU matrix.
- **[NVIDIA RTX Spark N1X 20-Core CPU uArch (`/#/n1x`)](https://monstercameron.github.io/neon-3d/#/n1x):** Interactive 20-core silicon die/cache/cluster topology graph (clickable `20×20` hop latency arcs + 4-mode DSU phase overlay), 20-core PC-sampled flamegraph (`288.5k` samples across 4 DSU clusters), `10× Cortex-X925` + `10× Cortex-A725` 3× SIMD asymmetry, asymmetric `8 MiB` / `16 MiB` L3 cache cliffs, `20×20` inter-cluster bounce heatmap (`71.6 ns` vs `220.1 ns`), 102-instruction ISA matrix, Tasks B–H study, and `--target n1x` Waves 1–13 optimization ledger.
- **[Apple M4 and macOS (`/#/m4`)](https://monstercameron.github.io/neon-3d/#/m4):** The chip as measured (caches, pages, bandwidth, matrix unit, 72 instructions), what had to change for macOS, the faults found on the way and where a frame's time goes.
- **[Stock Arm, Oryon and Apple M4 compared (`/#/compare`)](https://monstercameron.github.io/neon-3d/#/compare):** One scene on three processors: speed by resolution and threads, memory, instructions per cycle, and every place where the emitter writes different code.
- **[Hyprland Wayland vs Windows 11 Win32 Hooks (`/#/windowing`)](https://monstercameron.github.io/neon-3d/#/windowing):** Side-by-side visual blueprints, 15-subsystem comparison ledger, and real code comparing zero-library Hyprland Wayland IPC (`AF_UNIX`, `SCM_RIGHTS` `memfd`, `wp_viewporter`, `zwp_relative_pointer`) against Windows 11 ARM64's standalone `231.5 KiB` pure-`.hex` PE32+ runtime (`scripts/emit_win32_pe.py`, zero C/Clang, `800 B` `Win32RegFrame` `x18` TEB trampoline, dedicated `64 KiB` `OFF_WSTACK` worker stacks, Per-Monitor V2 DPI, `StretchDIBits`, `DwmFlush`, `WM_INPUT`, and `winmm waveOut` audio; legacy C prototype archived in `win32/`).
- **[Core Engine uArch Infographic (`/#/architecture`)](https://monstercameron.github.io/neon-3d/#/architecture):** Visual SVG blueprints walking through the 10-phase TBDR pipeline, per-phase microsecond budget, `218.0 KiB` ELF64 binary anatomy, 18-core cluster pinning & single-word 64-bit ticket barrier, flat zero-`malloc` `mmap` slabs, and 32-register SIMD pinning.
- **[Cloth Physics on the CPU (`/#/cloth`)](https://monstercameron.github.io/neon-3d/#/cloth):** How seven banners are moved by a 113,574-parameter neural solver in machine code: what a tick is, SME against FP16 NEON kernels, ticks without a barrier, the drawn mesh, bullets and blasts, the two stability limits and the cost. The main page also has a checked list of every rendering feature.

The source Go/Wasm app lives in [`site/`](site/) and deploys from `main` / `/docs`.

---

## Visual Showcase (100% CPU-Only · Pure Machine Code)

Every pixel below was rasterized, shaded, shadowed, anti-aliased, bloomed, and tonemapped exclusively by the `zerolang`-emitted AArch64 engine (`223,224 B` Oryon Linux ELF64 [`build/neon3d_m1_obj`](build/neon3d_m1_obj) / `218,936 B` N1X `.hex` / `237,056 B` pure-`.hex` Win64 PE [`build/neon3d_n1x.exe`](build/neon3d_n1x.exe)).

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

Same spot, same engine, eight stages of the rebuild (six shown here, then the current one). The full set is on the [report page](https://monstercameron.github.io/neon-3d/).

| Where it started | New layout, moving targets | Conveyor, props, first materials |
| :---: | :---: | :---: |
| ![Stage 0](docs/images/range_progress_0.jpg) | ![Stage 1](docs/images/range_progress_1.jpg) | ![Stage 2](docs/images/range_progress_2.jpg) |

| Volumetric light, parallax | Photoscans in a streamed 8K texture | HDR room probe |
| :---: | :---: | :---: |
| ![Stage 3](docs/images/range_progress_3.jpg) | ![Stage 4](docs/images/range_progress_4.jpg) | ![Stage 5](docs/images/range_progress_5.jpg) |

| Final lens and hall, cloth banners | Blast wave bending the room | Aiming, with depth of field |
| :---: | :---: | :---: |
| ![Stage 7](docs/images/range_progress_7.jpg) | ![Shockwave](docs/images/range_shockwave.jpg) | ![Aiming](docs/images/range_ads.jpg) |

**The film grade.** The range is printed like a film: teal in the shadows and the haze, orange in wood, lamps and fire, blacks that sink, lamps that roll off instead of clipping, and a red glow round highlights (halation). Left without, right with it (`--grade off | film | range`, the last being the milder look from before; `--grade-split` shows both halves live):

![Without and with the film grade](docs/images/range_grade.jpg)

### Cloth Banners, Solved by a Neural Network on the CPU

| Silk, linen, velvet, brocade, wool | A gas bottle goes off underneath | Shot through |
| :---: | :---: | :---: |
| ![Banners](docs/images/banners.jpg) | ![Blast](docs/images/banners_blast.jpg) | ![Holes](docs/images/banners_holes.jpg) |

Seven banners hang in the hall. Their motion is solved by NeDO, a learned optimiser that replaces the linear solver of an implicit cloth step (network and physics ported from the WebGPU shader of [dungeonflux](https://github.com/dungeonfluxgame/dungeonfluxGame), upstream [zhojyu/nedo](https://github.com/zhojyu/nedo)), as AArch64 machine code:

- **Solver:** 16 × 24 vertices per banner, 60 ticks a second, 10 network passes a tick (6 while a banner hangs quietly). The matrix products run on Oryon's SME unit (`FMOPA`, FP16 in, FP32 out): `1.18 ms` for a 10-pass tick (394 million multiply-adds) on one Prime core, `3.38 ms` with the FP16 NEON kernels that N1X uses.
- **In the background:** ticks for the next frame run on workers, one per cluster, because a cluster has one SME unit: after the picture is out if the display leaves a long enough pause (Oryon), otherwise while this frame is drawn. All seven banners, drawing included, add about `1.5 ms` to a 1080p frame.
- **Physics you can touch:** bullets leave holes (light shows through the weave, from both sides) and punch the cloth along their path, blasts throw it about, the draught and a passing player stir it. `cloth.shoot`, `cloth.push`, `cloth.wind` and `cloth.mend` are script calls; the game decides when.

### Bullet Marks

![Bullet marks in concrete, wood and steel](docs/images/bullet_marks.jpg)

Every material takes a bullet in its own way: chipped craters with cracks in concrete, splinters along the grain in wood, lead splashes on steel, clean holes in paper and card, torn rims in sheet metal. A mark carries relief that catches the light from the ceiling and changes the lit surface instead of covering it, so it stays dark in a dark corner. Marks ride along on whatever was hit, a swinging gong or a falling target.

![Impacts on concrete, wood, steel and plastic](docs/images/bullet_impacts.jpg)

What flies off depends on the material too, and so does the sound:

| Material | Thrown off | Sound |
| :--- | :--- | :--- |
| Concrete | a jet of dust, grit, a few chunks, some sparks | hard crack with crumbs, two variants |
| Wood | long tumbling splinters, sawdust | dry knock |
| Thick steel | lead splashes out flat along the plate as sparks | dull clank, plus the ring of plate or gong |
| Sheet metal, cans | sparks, flakes of paint, spray from a full can | hollow bang, tinny pop |
| Card, paper | bits that flutter down, on both sides | papery pop |
| Plastic | shards in the colour of the cone | short crack |
| Cloth | lint in the colour of the banner, mostly carried through | soft snap |

Bits leave along the surface normal and lean the way the bullet was travelling. A shallow hit on concrete or steel skips off with a whining ricochet. Sound travels at 343 m/s: a target 8 m away is heard 45 ms after the shot, apart from the blast, and a distant explosion is seen before it is heard.

---

## The Thesis: Are We Ready to Ditch Programming Languages Altogether?

NEON-3D is an empirical systems experiment designed to test what happens when you strip away the entire traditional software stack — C/C++/Rust compilers, LLVM, linkers, standard libraries, and GPU drivers — and emit verified AArch64 machine code straight to an ELF64 executable.

### 1. Where Direct-to-Silicon Wins — and Where It Ties Hardware-Aware C
- **Zero abstraction tax:** An entire AAA-featured 3D engine, rigid-body physics engine, skeletal animation system, 16-voice hybrid polyphonic audio mixer, Wayland compositor client, and native Lua JIT fits in **`223,224 bytes`** (`218.0 KiB`, Linux ELF64) — smaller than a single JPEG thumbnail.
- **Exact microarchitecture co-design (honest attribution):** Direct instruction emission made it trivial to pin `24` live floating-point Lua variables across `s8..s31`, pack `64 B` column-major bones onto single L1 cache lines, flip `FPCR.AH=1` on Oryon (`FEAT_RPRES`, `22.5-bit` `FRECPE`/`FRSQRTE`), and emit a second `--target n1x` (`218,936 B` `.hex` / `237,056 B` pure-PE) profile tuned for Cortex-X925/A725 SVE2 gather, single-pass FP16 NeDO cloth, `LDAXR+WFE` idle sleep, and 4-cluster DSU scheduling (`2.22×` faster at 4K on the rebuilt range: `55.41 → 24.99 ms`). However, head-to-head testing against Clang `-O3` C running the **exact same algorithm** ([`win32/bench_c_vs_asm.c`](win32/bench_c_vs_asm.c)) shows a **3% tie** (`6.22 µs` actual `.hex` binary vs `6.04 µs` `<arm_neon.h>` C). The `4.6×–4.7×` kernel speedups come from **knowing the chip and algorithm**, not from avoiding C.
- **Zero external runtime libraries on BOTH OSes:** On Linux, `build/neon3d_m1_obj` (`218.0 KiB` ELF64) speaks raw Linux syscalls (`mmap`, `clone`, `futex`, `socket`/`sendmsg` for Wayland `wl_shm`, `clock_gettime`). On Windows 11 ARM64, [`scripts/emit_win32_pe.py`](scripts/emit_win32_pe.py) emits a standalone **`237,056 B` (`231.5 KiB`) pure-`.hex` PE32+ `.exe`** ([`src/aarch64/neon3d_n1x_pe.hex`](src/aarch64/neon3d_n1x_pe.hex)) with zero C compiler, zero assembler, zero linker, and `0` writes to Windows's reserved `x18` TEB register — statically importing `KERNEL32`, `USER32`, `GDI32`, `DWMAPI`, `WINMM`, and `API-MS-WIN-CORE-SYNCH-L1-2-0` straight into emitted AArch64 machine code (live speaker playback works on both Linux PulseAudio/PipeWire and Windows `winmm waveOut`).

### 2. Where Programming Languages Still Earn Their Keep
- **No ABI or ISA safety net:** One mistyped encoding — such as AArch64 `ADD Xd, Xn, Xm, LSL #k` interpreting register `31` as `XZR` instead of `SP` — silently corrupts pointers unless the emitter enforces explicit assertions (now guarded in `add_reg`/`sub_reg`).
- **Portability & team ergonomics:** Hand-maintained raw ISA emitters do not port across x86_64/RISC-V/ARM64 without re-authoring, and debugging subtle concurrency races without type systems or sanitizers demands rigorous testing and verification tooling.

### 3. The Honest Verdict
**We are not ready to hand-write raw hex for general software.**
**We *are* ready to collapse the 20-layer compiler/runtime stack into a two-tier model:**
1. **Deterministic Meta-Emitters ([`zerolang`](https://github.com/vercel-labs/zerolang))** for the ultra-dense silicon kernel (`218.0 KiB` Linux ELF64), which rebuilds byte for byte from source with zero undefined AArch64 instructions and explicit register/ABI invariants (`zero prove` emitted SMT-LIB2 VCs for 3 leaf kernels in `proofs/`, currently checked via `zero verify-leaf` + oracle tests; shipped receipts record `solver: none`).
2. **Embedded Self-Hosted JITs (`NLUA → AArch64`, `1.1 KiB`)** for gameplay and orchestration, giving authors readable high-level scripting (`scripts/range_game.lua`) that compiles directly into zero-spill native ARM64 (**`30.7×`** directly measured on `640` particles / `2.50 µs`; `3.08 ns/particle` on `6,400` particles, `100%` bit-exact).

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
| `06` | `T2 · Shading & Slabs` | **Studio Floor `256 KiB` LUT (Non-FPS Scenes)** | `N2, N3` | Studio turntable floors → `1` load on `88%` quads *(not used in Shoothouse)* | **`1.71×` studio floor** | `71.0 KiB` |
| `07` | `T2 · Shading & Slabs` | **SoA ECS + `64 B` Physics Body Slab** | `N0, N1` | AoS scatter → cache-line aligned Jolt slab | Zero-copy layout | `76.8 KiB` |
| `08` | `T2 · Shading & Slabs` | **NLUA v2 Optimizing Bytecode Compiler** | `N0` | `115 → 54` VM insns (`95.3 → 77.6 µs`) | **`1.23×` + JIT IR** | `81.2 KiB` |
| `09` | `T2 · Shading & Slabs` | **`64 B` Column-Major Skeletal Bone Slab** | `N0, N2` | Row-major transpose → pre-transposed `3×4` + ping-pong | **`1.35×` skinning** | `84.5 KiB` |
| `10` | `T3 · Fusion & Carmack` | **Decoupled 8px Shade, 2.5D Z-Bands & 3-Barrier Post** | `N4, N5` | 720p `--fx-ultra` `322 → 501 FPS` (`1.99 ms`) | **`1.56×` full frame** | `89.4 KiB` |
| `11` | `T3 · Fusion & Carmack` | **`46×–71×` NEON Jolt Physics & Shared Gfx↔Phys Cull** | `N6, N2` | Chaos `810.4 → 17.63 µs`; Settled `259–365 → 5.12 µs`; P1 `1.32×` | **`46× / 71×`** | `89.2 KiB` |
| `12` | `T3 · Fusion & Carmack` | **`24-Reg` Zero-Spill AArch64 Lua JIT** | `N7, N3` | `76.82 → 2.50 µs` (`640`p pure Lua); `3.08 ns/p` (`6,400`p JIT) | **`30.7×` measured** | `93.5 KiB` |
| `13` | `T3 · Fusion & Carmack` | **Fused 4-Wide NEON Skinning + 1-Bone Skip** | `N8, N3` | Soldier P1 `1.64×` faster; 720p Ultra `510 → 527 FPS` | **`1.64×` P1 skin** | `93.6 KiB` |
| `14` | `T4 · Triple-A Polish` | **3D Sutherland-Hodgman Near-Plane Clipping** | `N4, N9` | Wall wrap-around skew → exact `z_near = 0.08` clip | Zero clip artifacts | `95.7 KiB` |
| `15` | `T4 · Triple-A Polish` | **Sub-Texel 4×4 NEON PCF + Indoor Warehouse IBL** | `N9–N13` | Smooth penumbra, bay shadows & interior point lights | **AAA @ `462 FPS`** | `95.7 KiB` |
| `16` | `T4 · Flamegraph & Dual-Silicon` | **FP16 Half-Res Depth Pyramid + Always-Fused Bloom0 + `--target n1x`** | `N14` | Oryon `462 → 506–515 FPS` 720p / `68–72 FPS` 4K; N1X `239 → 362 FPS` / `62 FPS` 4K | **>60 FPS 4K on Both CPUs** | `96.5 KiB` |
| `17` | `T4 · Hybrid Audio & Lua 3D SFX` | **`4.5 KiB` 16-Voice Hybrid Audio Engine + Lua 3D Casing Physics** | `N15` | `1.46 µs` / `10.67 ms` block (`7,306×` RT); 25 ElevenLabs WAVs + Win32 `waveOut` | **`7,306×` RT DSP** | **`218.0 KiB`** |
| `18` | `T4 · Wave 11 N1X FP16 + Superopt` | **Specialized 8-Wide `.8H` Shaders + `n1x_superopt.py` 6-ch ACES** | `N16` | N1X 720p `362 → 393 FPS`; 4K `62 → 67 FPS` (`72.5` peak, `+11.4%` ABBA); Oryon `0`-byte diff | **`+11.4%` 4K N1X** | `218.0 KiB` Linux · `202.5 KiB` Win64 |

---

## Measured Cross-Silicon Benchmarks (Oryon `8dd4859` · N1X Wave 11 Pure-PE)

### Resolution Scaling (`--fx-ultra`, Full PBR + TAA + GTAO + Bloom + CAS + Physics + Lua JIT)

| Resolution | Pixels / Frame | Qualcomm Oryon 18-Core (`-j 17`, Linux, `8dd4859`) | NVIDIA RTX Spark N1X 20-Core (`-j 20`, Win11 Pure-PE, Wave 11) | Oryon Throughput |
| :--- | ---: | ---: | ---: | ---: |
| **640×360 (360p)** | `230,400` | **`1,038 FPS`** med / `1,065` peak (`0.96 ms`) | **`912 FPS`** (`1.09 ms`, `+77.4%` vs Wave 0) | `245 Mpix/s` |
| **1280×720 (720p)** | `921,600` | **`506 FPS`** med / **`515` peak** (`1.97 ms`) | **`393 FPS`** (`2.54 ms`, `+64.4%` vs Wave 0) | `475 Mpix/s` |
| **1600×900 (900p)** | `1,440,000` | **`339 FPS`** med / `346` peak (`2.94 ms`) | **`273 FPS`** (`3.65 ms`, `+50.8%` vs Wave 0) | `498 Mpix/s` |
| **1920×1080 (1080p)** | `2,073,600` | **`249 FPS`** med / `251` peak (`4.00 ms`) | **`211 FPS`** (`4.73 ms`, `+49.6%` vs Wave 0) | `520 Mpix/s` |
| **2560×1440 (1440p)** | `3,686,400` | **`148 FPS`** med / `150` peak (`6.75 ms`) | **`140 FPS`** (`7.13 ms`, `+52.2%` vs Wave 0) | `553 Mpix/s` |
| **3840×2160 (Native 4K UHD)** | `8,294,400` | **`68 FPS`** med / **`72` peak** (`14.62 ms`) | **`67 FPS`** med / **`72.5` peak** (`14.73 ms`, `+59.5%` vs Wave 0) | **`597 Mpix/s`** |

> The table above is the previous range scene. The rebuilt range below shades far more per pixel, so it is slower; the engine itself is within 3 % of `8dd4859` on Ferrari, Soldier and torus knot, with identical `CRC32C`.

### The Rebuilt Shooting Range on Three Chips (`--fx-ultra --bench`)

18 lights, volumetric beams, streamed virtual texture with parallax, screen-space and probe reflections, 255 ECS entities.

| Resolution | Oryon, 17 threads | Apple M4, 10 threads | N1X, 20 threads, older build | Oryon, that older build |
| :--- | ---: | ---: | ---: | ---: |
| **640×360** | `311 FPS` (`3.22 ms`) | `152 FPS` (`6.56 ms`) | `132 FPS` (`7.51 ms`) | `279 FPS` (`3.58 ms`) |
| **1280×720** | `227 FPS` (`4.40 ms`) | `120 FPS` (`8.31 ms`) | `127 FPS` (`7.84 ms`) | `218 FPS` (`4.58 ms`) |
| **1600×900** | `181 FPS` (`5.53 ms`) | `97 FPS` (`10.26 ms`) | `117 FPS` (`8.53 ms`) | `176 FPS` (`5.69 ms`) |
| **1920×1080** | `142 FPS` (`7.06 ms`) | `80 FPS` (`12.42 ms`) | `101 FPS` (`9.88 ms`) | `133 FPS` (`7.54 ms`) |
| **2560×1440** | `93 FPS` (`10.72 ms`) | `53 FPS` (`18.68 ms`) | `72 FPS` (`13.72 ms`) | `90 FPS` (`11.06 ms`) |
| **3840×2160** | `49 FPS` (`20.22 ms`) | `27 FPS` (`35.96 ms`) | `38 FPS` (`25.73 ms`) | `47 FPS` (`21.48 ms`) |

> Oryon: median of five runs on 27 December with desktop and browser open. The N1X was last measured with `61f0a40` of 25 December. One thread at 720p: Oryon `44.5 ms`, M4 `42.5 ms`.

### Secondary Scenes & Cross-Silicon Determinism

| Workload | Qualcomm Oryon 18-Core (Linux) | NVIDIA RTX Spark N1X 20-Core (Win11 Pure-PE) | Verification |
| :--- | ---: | ---: | :--- |
| **Ferrari 458 (`240K` tris, `--fx-ultra`)** | **`244 FPS`** 720p · **`64 FPS`** 4K (`15.61 ms`) | **`212 FPS`** 720p · **`57 FPS`** 4K (`17.44 ms`) | `36.7–81 dB` PSNR (Scaled-64× FP16 GGX) |
| **Vanguard Soldier (`--anim --fx-ultra`)** | **`846 FPS`** med / `887` peak (`1.18 ms`, 720p) | **`550 FPS`** (`1.81 ms`, 720p) | `84.24 dB` PSNR, 64B col-major bones |
| **10-Car Camaro Fleet (`720p`)** | **`701 FPS`** med / `738` peak (`1.43 ms`, `-j 12`) | — | Multi-object TBDR binning |
| **Jolt Physics + Lua JIT (`--phys-sim 2.0`, previous range)** | **`225 PTS x2`** (`CRC32C=0xcc863367`) | **`225 PTS x2`** (exit `0`) | Identical physics & Lua score across OSes |
| **Thread Determinism (`-j 1 / 12 / 17`)** | **`CRC32C=0xe2f08550`** (exact match) | `-j 1` `CRC32C=0x436f4d27` · `0` `x18` writes | `0` undefined AArch64 insns on both targets |

### Head-to-Head Evidence: Real `.hex` Binary vs Same-Algorithm Clang `-O3` C ([`win32/bench_c_vs_asm.c`](win32/bench_c_vs_asm.c), [`devlog.md`](devlog.md) §4 & §58)

| Kernel | Idiomatic C (`-O3`) | Same-Algo `<arm_neon.h>` C (`-O3`) | Actual NEON-3D `.hex` Binary | Result | Honest Takeaway |
| :--- | ---: | ---: | ---: | :---: | :--- |
| **4-Voice Polyphonic Audio + 4-Tap Reverb (`512f`, X925)** | `28.50 µs` (`LCG+sinf+FP32`) | **`6.04 µs`** (`AESE+FCMLA+FP16`) | **`6.22 µs`** (`SYM_AUDIO_MIX_BLOCK`) | **`0.97×` Tie** (`4.58×–4.72×` vs idiomatic C) | Actual engine `.hex` ties same-algorithm Clang C within 3%. The `4.6×–4.7×` win is knowing the chip (`AESE`/`FCMLA`/FP16), not avoiding C. |
| **720p ACES Tonemap + Gamma (`921K` px, X925, C-to-C)** | `2,578 µs` (`FP32 fdiv+sqrtf`) | **`586 µs`** (`FP16 0-NR`, no `FPCR.AH`) | *(same FP16 0-NR algorithm)* | **`4.40×` C-to-C** | Plain C reaches the same instructions. Gain comes from FP16 + dropping Newton-Raphson (`FPCR.AH=1` does not change `FRECPE`/`FRSQRTE` on N1X). |
| **16 MiB NEON Popcount (`devlog.md` §4, Oryon)** | `32.4 GB/s` (scalar C) | `352 B` · **`112.6 GB/s`** | `312 B` · **`112.9 GB/s`** | **`1.00×` Tie** | Direct emission buys `218.0 KiB` binary density and exact ABI/register control, not secret instructions C intrinsics cannot reach. |

### Subsystem Speedups & Verification (Matched to `devlog.md` §§51–58)

| Subsystem | Baseline | Optimized | Speedup | Accuracy / Verification |
| :--- | ---: | ---: | :---: | :--- |
| **Jolt Rigid-Body Physics (Settled, 103 ent / 76 dyn)** | `259–365 µs` | **`5.12 µs`** marg. (`6.56 µs` cum.) | **`50×–71×`** | Bit-exact sleeping + wake-on-impulse (`devlog.md` §51) |
| **Jolt Rigid-Body Physics (Chaos, 32–52 flying)** | `810.4 µs` | **`17.63 µs`** | **`46.0×`** | 4-wide NEON sequential-impulse solver (`devlog.md` §51) |
| **Lua JIT (`640` particles + `32` calls, pure Lua)** | `76.82 µs` | **`2.50 µs`** (`2.84 µs` total) | **`30.7×`** | `100%` bit-exact checksum `6674 PTS` (`devlog.md` §52; `6,400`-p JIT stress runs at `19.71 µs` / `3.08 ns/p`) |
| **16-Voice Hybrid Audio Mixer (`512f` @ `48 kHz`)** | `10,667 µs` budget | **`1.46 µs`** WAV / **`2.21 µs`** proc | **`7,306×` RT** | `0.014%` of 1 core; live on Linux (PulseAudio / PipeWire) and Windows (`waveOut`) |
| **P9 GTAO (4K UHD, Half-Res FP16 Depth Pyramid)** | `8.79%` | **`2.89%`** | **`3.04×`** | `FCVTAS` rounded taps, `29.5×` cycle ROI |
| **Ferrari 458 Italia (`-j 12`)** | `8.68 ms` | **`3.29 ms`** | **`2.64×`** | `62–81 dB` PSNR vs reference scalar |
| **Camera-Moving `--fx-ultra` (`-j 12`)** | `6.12 ms` | **`3.10 ms`** | **`1.97×`** | Vectorized TAA + motion blur + floor MVs |
| **Vanguard Soldier Skeletal Phase 1** | `1.00×` | **`1.64×`** | **`1.64×`** | `84.24 dB` PSNR vs scalar reference |

---

## Quickstart & Verification

> Requires **Linux AArch64** (NEON required; Wayland compositor for interactive window mode, or `--bench` / `--ppm` for headless operation) or **Windows 11 ARM64** (`build/neon3d_n1x.exe` emitted directly as a standalone pure-`.hex` PE32+ via [`scripts/emit_win32_pe.py`](scripts/emit_win32_pe.py) with zero C/Clang; offline diagnostic/probe tools live in [`win32/`](win32/)). Core engine emitted & checked with [`vercel-labs/zerolang`](https://github.com/vercel-labs/zerolang) + [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md).

### 1. Emit the `223,224 B` Linux ELF64 Binary & `207,360 B` Pure-`.hex` Windows ARM64 PE32+ Binary
```bash
# Re-emit Oryon .hex + byte-identical Linux ELF64 binary (build/neon3d_m1_obj) & N1X .hex (189,480 B)
python3 scripts/emit_m1_hex.py --target oryon   # writes src/aarch64/neon3d_m1_obj.hex + build/neon3d_m1_obj
python3 scripts/emit_m1_hex.py --target n1x     # writes src/aarch64/neon3d_n1x.hex

# Emit 100% pure-.hex standalone Windows 11 ARM64 PE32+ .exe (207,360 B — ZERO C compiler, ZERO Clang!)
python3 scripts/emit_win32_pe.py                # writes src/aarch64/neon3d_n1x_pe.hex + build/neon3d_n1x.exe

# Apple M4: engine .hex, then the signed Mach-O program (265,520 B, no Xcode needed; runs with the same arguments)
python3 scripts/emit_m1_hex.py --target m4      # writes src/aarch64/neon3d_m4.hex
python3 scripts/emit_macos_macho.py             # writes src/aarch64/neon3d_m4_macho.hex + build/neon3d_m4

# Optional: rebuild Lua gameplay bytecode after editing scripts/range_game.lua
python3 scripts/luac_nlua.py scripts/range_game.lua assets/range_game.nlua

# Verify 0 undefined instructions & check symbol/offset integrity via zerolang (Linux)
./bin/zero lint-offsets --file src/aarch64/neon3d_m1_obj.hex
./bin/zero lint-offsets --file src/aarch64/neon3d_n1x.hex
objdump -D -b binary -m aarch64 --start-address=0x00b0 --stop-address=0x2bb48 build/neon3d_m1_obj | grep -c '\.inst'

# Optional legacy C host bridge on Windows 11 ARM64 (for diagnostic/probe harness only; build\neon3d_n1x.exe above needs ZERO C/Clang)
.\scripts\build_win64.ps1
```

### 2. Play the Shooting Range Live in Wayland
```bash
./build/neon3d_m1_obj assets/pistol_fps.obj --fps \
  --tex assets/pistol_range.n3vt --anim assets/pistol.skl \
  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \
  --fx-ultra --res 1280x720 -j 17
```
*Controls: `WASD` move · `Shift` sprint · `Ctrl` crouch · `Space` jump · Mouse look · `Left Click` fire · `Right Click` aim · `R` reload · `G` grenade · `T` push · `V` moon gravity · `M` music · `K` all sound · `[` / `]` mouse speed · `X` / `F5` reset the range · `Esc` quit.*
> **Note on the textures:** the range's virtual texture is 112 MB and GitHub refuses files over 100 MiB, so it ships in two parts of 57 and 55 MB: `assets/pistol_range.n3vt` and `assets/pistol_range.n3vt.2`. Keep them side by side and pass only the first to `--tex`; the engine opens the second by itself. Nothing to join or unpack.

*15-round magazine and 60 in reserve; walk back to the firing line with an empty gun and pull the trigger to restock.*
*Sound goes straight to the PulseAudio / PipeWire socket in `$XDG_RUNTIME_DIR` (`--audio-socket <path>` for another one, `--no-audio` to leave it out); without a sound server the game simply runs silent.*

*High resolutions: add `--upscale 1.5` (1.35 to 3) to draw a smaller frame and rebuild the window-size one over time. On top of half shading 4K takes 23 % less time with a still camera and 33 % less while moving; native is still the slightly better picture.*

*The range shades half of the pixels per frame and takes the other half from the frame before. `--no-half` shades all of them, every frame: the cleaner picture in motion and next to muzzle flashes, for a fifth to a half more time.*

### 3. Headless Benchmarks, Tests & High-Res Renders
```bash
# Benchmark the range (change --res for the other rows of the table)
./build/neon3d_m1_obj assets/pistol_fps.obj --fps \
  --tex assets/pistol_range.n3vt --anim assets/pistol.skl \
  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \
  --fx-ultra --res 1280x720 -j 17 --bench

# Play the range by script: 22 scenarios against the real binary on a private Wayland socket (about 7 minutes)
python3 tests/range/test_range.py /tmp/range_captures

# Where the time goes, old build against new, and how it scales (test builds with phase timers; the shipped files stay untouched)
NEON3D_PROF=1 NEON3D_OUT=/tmp/new python3 scripts/emit_m1_hex.py
python3 tests/range/bench.py profile /tmp/new --res 1280x720 3840x2160
python3 tests/range/bench.py ab /tmp/old /tmp/new --res 1280x720 --rounds 5
python3 tests/range/scale.py /tmp/new /tmp/sweeps && python3 tests/range/scale.py chart /tmp/sweeps docs/images/scaling.png

# Rebuild the range: scene + virtual texture (fetches 1.1 GB of CC0 photoscans on the first run), then gameplay
python3 scripts/fetch_scans.py && python3 scripts/build_shoothouse_v2.py
python3 scripts/luac_nlua.py scripts/range_game.lua assets/range_game.nlua

# Render Ferrari 458 Italia to build/m1_preview.ppm (1920x1080 --fx-ultra)
./build/neon3d_m1_obj assets/ferrari_458.obj \
  --tex assets/ferrari_mat.ppm --orm assets/ferrari_orm.ppm \
  --normal assets/ferrari_normal.ppm --fx-ultra \
  --res 1920x1080 -j 12 --ppm
```

### 4. Rebuild the GitHub Pages Report Locally
```bash
cd site
go run ./cmd/export   # fw build + fw export, then adds the loading splash and prunes old bundles
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`build/neon3d_m1_obj`](build/neon3d_m1_obj) | Reproducible `223,224 B` (`218.0 KiB`) pure-[`zerolang`](https://github.com/vercel-labs/zerolang) Linux AArch64 ELF64 engine binary |
| [`scripts/emit_m1_hex.py`](scripts/emit_m1_hex.py) | Dual-target AArch64 machine-code emitter (`--target oryon` writes `.hex` + `build/neon3d_m1_obj`; `--target n1x` writes `neon3d_n1x.hex`, `218,936 B`, `x18`-TEB pure, all 15 rebuilt-range modules + SVE2 gathers + single-pass FP16 NeDO cloth + `LDAXR+WFE` + deterministic tile/clip order + half-ray wet floor + row-ahead texel prefetch) |
| [`scripts/emit_win32_pe.py`](scripts/emit_win32_pe.py) | Pure-`.hex` Windows 11 ARM64 PE32+ emitter (`src/aarch64/neon3d_n1x_pe.hex` + standalone `237,056 B` `build/neon3d_n1x.exe` — zero C compiler, zero Clang, zero linker, automated `0`-write `x18` verifier!) |
| [`scripts/emit_macos_macho.py`](scripts/emit_macos_macho.py), [`scripts/macho_builder.py`](scripts/macho_builder.py) | macOS: signed Mach-O program for the Apple M4, with the machine code that serves the engine's system calls, window, input and sound |
| [`scripts/emit_m4_isa_probe.py`](scripts/emit_m4_isa_probe.py), [`emit_m4_mem_probe.py`](scripts/emit_m4_mem_probe.py), [`decode_m4_telemetry.py`](scripts/decode_m4_telemetry.py) | Measuring programs for the M4 and the reader for the Mac's phase timers and samples |
| [`tests/macos/machorun.c`](tests/macos/machorun.c), [`tests/silicon/ladder.c`](tests/silicon/ladder.c) | Test tools, not shipped: runs the finished Mac file on Linux with stand-ins for Apple's libraries; memory figures of a Linux machine |
| [`scripts/n1x_superopt.py`](scripts/n1x_superopt.py) | Real-silicon AArch64 micro-superoptimizer (randomized topological scheduling, 16 FP16 ACES variants, exhaustive `0/65536` TAA proof on pinned X925 & A725) |
| [`scripts/emit_ecs_jolt.py`](scripts/emit_ecs_jolt.py) | `64 B` SoA ECS + `46×–71×` NEON Jolt rigid-body physics emitter |
| [`scripts/emit_lua_vm.py`](scripts/emit_lua_vm.py) | NLUA bytecode VM + `1.1 KiB` `24-reg` zero-spill native AArch64 Lua JIT emitter (with lock-free `audio.play` / `audio.play_3d` / `audio.mode` syscalls) |
| [`scripts/emit_audio_engine.py`](scripts/emit_audio_engine.py) | Pure-zerolang 16-voice AArch64 sound engine: looping music (`--bgm <wav>`) and hall ambience, spatialised one-shot clips ([`assets/audio/`](assets/audio/), `LD2.8H` + `FMLA.8H` + `48.16` pitch resampler), procedural fallback when a clip is missing (`AESE+AESMC` blast noise, `FCMLA` modal synth, `FRECPE.8H` limiter); **`1.46 µs`** per `10.67 ms` block on N1X. Live output on Linux (PulseAudio wire protocol over `AF_UNIX`, answered by PipeWire) and on Windows (`winmm waveOut`) |
| [`scripts/emit_cloth.py`](scripts/emit_cloth.py), [`scripts/cloth_assets.py`](scripts/cloth_assets.py) | NeDO cloth: the neural solver as SME and NEON machine code, background scheduling, mesh, bullet holes and blasts; fabric constants and the cloth chunk of the `.ecs` file. Weights: [`assets/raw/nedo-2026-12-08.bin`](assets/raw/nedo-2026-12-08.bin) |
| [`scripts/emit_decals.py`](scripts/emit_decals.py), [`scripts/decal_assets.py`](scripts/decal_assets.py) | Bullet marks: machine code that draws them on whatever was hit, and the painter of the ten tiles (concrete, wood, steel, paper, sheet metal) |
| `scripts/emit_*.py`: [`texture`](scripts/emit_texture.py), [`shade8`](scripts/emit_shade8.py), [`pack`](scripts/emit_pack.py), [`half`](scripts/emit_half.py), [`taa`](scripts/emit_taa.py), [`mblur`](scripts/emit_mblur.py), [`air`](scripts/emit_air.py), [`contact`](scripts/emit_contact.py), [`floor`](scripts/emit_floor.py), [`grade`](scripts/emit_grade.py), [`sched`](scripts/emit_sched.py) | First person on Oryon (devlog §65): texture taps, half-precision lighting, collecting left-over pixels, half shading (`--no-half` = every pixel, every frame), anti-aliasing and motion blur in blocks, light in the air, contact shadows, floor reflections, grading, tile order |
| [`scripts/emit_upscale.py`](scripts/emit_upscale.py), [`scripts/emit_lod.py`](scripts/emit_lod.py) | Temporal upscaling (`--upscale`), and coarser meshes for dense showroom models far away (`--lod <pixels>`, 0 = off) |
| [`scripts/build_audio_bank.py`](scripts/build_audio_bank.py) | Cuts the 14 extra range clips (glass, pottery, wood, metal, gong, explosion, gas jet) from CC0 recordings |
| [`scripts/gen_elevenlabs_sfx.py`](scripts/gen_elevenlabs_sfx.py) | ElevenLabs Sound Generation API pipeline producing 25 48 kHz 16-bit PCM WAV clips: tactical BG music, stereo warehouse ambience, ambient room creaks/thumps, action SFX, and 11 bullet impacts and ricochets. Impacts and the shot are picked from several takes by measurement, cut at the attack and brought to set loudness levels (`assets/audio/*.wav`) |
| [`LICENSE`](LICENSE) & [`ASSETS_LICENSES.md`](ASSETS_LICENSES.md) | MIT License (source code & docs) + provenance and terms of the third-party 3D models, photoscans, ElevenLabs clips and CC0 recordings |
| [`scripts/luac_nlua.py`](scripts/luac_nlua.py) | Optimizing NLUA v2 bytecode compiler (`scripts/range_game.lua → assets/range_game.nlua`) |
| [`scripts/build_shoothouse_v2.py`](scripts/build_shoothouse_v2.py) | Shooting range builder: geometry, props, mechanisms, animation clips, ECS scene and texture painting |
| [`scripts/vt_pack.py`](scripts/vt_pack.py), [`scripts/env_probe.py`](scripts/env_probe.py), [`scripts/fetch_scans.py`](scripts/fetch_scans.py) | Virtual texture packer (`.n3vt`), HDR light probe baker, CC0 photoscan download (ambientCG) |
| [`tests/range/`](tests/range/) | Scripted play-through of the range against the real binary: private Wayland compositor, input, frame and entity checks; [`bench.py`](tests/range/bench.py) and [`scale.py`](tests/range/scale.py) for profiles, A/B rounds and scaling charts, [`pmu.py`](tests/range/pmu.py) for cycles and cache misses per line of the listing |
| [`AGENTS.md`](AGENTS.md) | Mandatory multi-agent engineering, full-test, whole-source update, and re-verification contract |
| [`docs/`](docs/) | Static **GitHub Pages** report ([GoWebFrameWerks](https://github.com/monstercameron/GoWebFrameWerks) + [GoWebFrameWidgets](https://github.com/monstercameron/GoWebFrameWidgets)), showcase images, [`oryon_isa_matrix.md`](docs/oryon_isa_matrix.md), and [`n1x_uarch_matrix.md`](docs/n1x_uarch_matrix.md) |
| [`win32/`](win32/) | Windows 11 ARM64 silicon uArch, 102-instruction ISA, exotic instruction-abuse (`n1x_exotic_isa_probe.c`), `WFE`/`WFET` wakeup/clock (`n1x_wfet_probe.c`), real `.hex`-vs-C (`bench_c_vs_asm.c`), and legacy C host/debug tools |
| [`site/`](site/) | Go source for the interactive GitHub Pages thesis & precedence report |
| [`proofs/`](proofs/) & [`catalog/`](catalog/) | [`zero prove`](https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md) SMT-LIB2 VCs (`solver: none` in receipts; checked via `zero verify-leaf` + oracle tests) & AArch64 ISA micro-kernels |
| [`devlog.md`](devlog.md) | Complete engineering log (87 sections) of every experiment, bug and benchmark on Oryon, N1X and Apple M4 |
| [`GOALS.md`](GOALS.md), [`API.md`](API.md), [`ISA_MAP.md`](ISA_MAP.md), [`SHADERS_AND_LAYERS.md`](SHADERS_AND_LAYERS.md) | Engine architecture, ISA mapping, shader layout, and public C-ABI/script API docs |
