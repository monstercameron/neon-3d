# AGENTS.md — NEON-3D Multi-Silicon Engineering & Verification Contract

This repository houses **NEON-3D**, a pure-zerolang AArch64 AAA 3D engine targeting **multiple ARM64 silicon architectures** from a single parameterized meta-emitter ([`scripts/emit_m1_hex.py`](scripts/emit_m1_hex.py)):

- **`--target oryon`** (default): Qualcomm Oryon 18-core (`12× Prime + 6× Perf`, Linux Wayland/Hyprland) → [`src/aarch64/neon3d_m1_obj.hex`](src/aarch64/neon3d_m1_obj.hex)
- **`--target n1x`**: NVIDIA RTX Spark N1X 20-core (`10× Cortex-X925 + 10× Cortex-A725`, native Windows 11 ARM64 via [`win32/`](win32/)) → [`src/aarch64/neon3d_n1x.hex`](src/aarch64/neon3d_n1x.hex)

Because two or more agents may work across different ARM64 machines on this repository, **every agent MUST follow the mandatory rules below without exception.**

---

## 1. Mandatory Rule: Always Run the Full Test Suite, Update the ENTIRE Source Code, Never Leave Stale Artifacts Sitting Around, Then Check Again

1. **Always run the real tests after every code or emitter change — never ship untested edits:**
   - Emit **BOTH** targets (`python scripts/emit_m1_hex.py --target oryon` AND `python scripts/emit_m1_hex.py --target n1x`) and verify zero encoder assertions and zero unintended diff on the other silicon's `.hex`.
   - On **Linux / Oryon**: run `./bin/zero lint-offsets` on both `.hex` files, assemble `build/neon3d_m1_obj`, benchmark Shoothouse (`720p`, `4K UHD`), cross-scenes (Ferrari 458, Soldier `--anim`), Lua JIT + Jolt Physics (`--phys-sim 2.0 --ppm`), and verify `CRC32C` / visual PSNR.
   - On **Windows 11 ARM64 / N1X**: run native Windows only (never WSL/Ubuntu): `.\scripts\build_win64.ps1`, benchmark Shoothouse (`360p → 4K UHD`, `-j 20 --fx-ultra --bench`), Ferrari 458 (`720p` + `4K`), Soldier (`--anim` `720p`), and Lua JIT + Jolt Physics (`--phys-sim 2.0 --ppm`), checking exit codes (`0`) and `CRC32C`.
2. **Update the ENTIRE source code & documentation — do NOT leave stale numbers, unbuilt files, or dangling work sitting around:**
   - Whenever an optimization, architectural change, or benchmark shift lands, update **every affected layer in the same pass**:
     - Emitter & hex targets: `scripts/emit_m1_hex.py`, `src/aarch64/neon3d_m1_obj.hex`, `src/aarch64/neon3d_n1x.hex`
     - Windows host generated header: `win32/blob_syms.h` (whenever `build_win32.py` regenerates offsets)
     - Silicon reference docs: `docs/oryon_isa_matrix.md`, `docs/n1x_uarch_matrix.md`, `devlog.md`, `README.md`
     - GitHub Pages Go/WASM source: `site/ui/` (`app.go`, `uarch_page.go`, `flamegraph.go`, `n1x_data.go`, `n1x_flamegraph.go`, `n1x_uarch_page.go`, `windowing_page.go`, `engine_uarch_page.go`)
     - Exported GitHub Pages static bundle: run `go vet ./ui/...` and `go test ./ui ./cmd/export`, then `go run ./cmd/export` from `site/` (it runs `fw build` + `fw export` with `fw.pages.json`, adds the loading splash from `site/splash/`, and **removes all superseded hashed `app.*.wasm` / `loader.*.js` / `wasm_exec.*.js` files**; a bare `fw export` loses the splash, which `go run ./cmd/export -skip-fw` puts back), and keep `docs/index.html` in sync.
   - Never leave untracked temporary dumps (`*.ppm`, scratch logs, `build/*.exe`, `build/*.bin`, `build/*.png`) staged in Git commits.
3. **Check again before finishing (final verification pass):**
   - After all source, docs, and `docs/` bundle updates are complete, **re-check everything**:
     - `git fetch origin` and ensure clean fast-forward/rebase with `origin/main` before committing/pushing.
     - Re-run `go vet ./ui/...` (with `GOOS=js GOARCH=wasm`) and verify `docs/index.html` references only existing assets in `docs/` / `docs/_fw/assets/`.
     - Re-run the engine smoke/benchmark test on the final built binary to confirm `0` crashes, expected `CRC32C` / `225 PTS x2`, and expected FPS.
     - Run `git status --short` and `git diff --stat` to confirm no stray edits, no broken target `.hex`, and a clean repository state.

---

## 2. Multi-Target Emitter & Cross-Silicon Discipline

- **Shared hot paths** (`p4_vx`, `p4_vx8`, `p4q_shadow`, `p5s_x`, `phase7_grade`, `p9_gtao`, `p10_bloom`): Whenever you change register allocations, stack-frame offsets, or loop invariants in shared code, **inspect every `if IS_N1X:` and `else:` block touching that function!** A shared register change (such as `p4_vx` switching to linear `VFADD` depth in `v17`/`v18` + running pointers `x16`/`x17`) will silently break `IS_N1X`-only fast paths (`p4_vx8`) if they aren't updated together.
- **Know the opposite silicon rules:**
  - **Qualcomm Oryon**: `FDIV.4S` (`8c`, `1.0/c`) beats 1-NR `FRECPE`; `FEAT_RPRES` present (`22.5b` 1-NR); `256 KiB` Prime L1d; `LD4`/`ST4` (`0.31/c`) and SVE2 gather (`0.33/c`) are traps; `6-core` NEON beats shared SME by `6×`.
  - **NVIDIA RTX Spark N1X**: `FDIV.4S` (`0.25/c`) & `FDIV.8H` (`0.13/c`) are traps — always use `FRECPE`/`FRSQRTE + 1-NR` (`5.15×`/`8.35×` faster); `FEAT_RPRES=0` (verify visual PSNR!); SVE2 `LD1W`/`LD1B` gather (`0.81/c`) is `3.02×` faster because X925 has a single `1.0/c` `V↔GPR` (`UMOV`/`INS`/`DUP`) pipe; `ST2`/`ST3`/`ST4` (`0.38`/`0.32`/`0.19/c`) are severe traps; Cluster 1 (`16 MiB L3`) beats Cluster 0 (`8 MiB L3`) with a `220.1 ns` C0↔C1 bounce wall (keep interleave `>= 4` tiles = `128 B` to avoid `OFF_GTAO_HALF` false sharing).

---

## 3. Windows 11 ARM64 Host (`win32/`) Rules

- Never use WSL/Ubuntu on the Windows ARM64 machine — build and run natively with Clang (`aarch64-pc-windows-msvc`) via `.\scripts\build_win64.ps1`.
- **ARM64 `x18` TEB invariant**: Linux AArch64 code freely clobbers `x18`; Windows ARM64 stores `NtCurrentTeb()` in `x18`. Every `svc #0` in the Windows blob MUST route through `win32/syscall_tramp.S` (`800 B` `Win32RegFrame` + lockless `tid = (sp - g_wpool_base) >> 16` TEB restore).
- **Per-Monitor V2 DPI**: Keep `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` (`-4`), `AdjustWindowRectExForDpi`, and `WM_DPICHANGED` intact so mixed-DPI displays render edge-to-edge.
- **Opt-in PC flamegraph profiling**: `NEON3D_FLAME_OUT=<path>` enables randomized-interval 20-core `SuspendThread`/`GetThreadContext` sampling with zero overhead when unset.

---

## 4. GitHub Pages (`site/` → `docs/`) & Framework Gotchas

- Keep platform pages cleanly separated to minimize cross-agent merge conflicts:
  - Oryon owns `site/ui/uarch_page.go`, `site/ui/flamegraph.go`, `site/ui/engine_uarch_page.go`.
  - N1X owns `site/ui/n1x_data.go`, `site/ui/n1x_flamegraph.go`, `site/ui/n1x_uarch_page.go`.
  - Cross-OS windowing owns `site/ui/windowing_page.go`.
  - Shared navigation/routing lives only in `site/ui/app.go`.
- **GoWebFrameWerks / GoWebFrameWidgets gotchas**:
  - `widgets.CardOpts.Href` needs `#/...` hash-mode paths (e.g. `#/n1x`, `#/windowing`) for GitHub Pages subpath `/neon-3d/` deployments; `NavLink`, `Action`, and `FooterLink` use `/...`.
  - Wrap reactive `<svg>` trees (e.g. interactive flamegraphs) in `h.ForValues` at the `<svg>` root so DOM updates stay in the `http://www.w3.org/2000/svg` XML namespace.
  - Never use raw `h.Attr("style", ...)` (stripped by CSP hardening); always define `css.Style(css.Decls(...))` sheets via `ds.Lazy`.
