# Apple M4 (10-Core ARMv9.2-A + SME2) — Complete Core, Cache, Inter-Cluster Latency & ISA Microarchitecture Matrix

> **Host Silicon:** 10-core Apple M4 (`Mac16,10`, `MU9D3LL/A`, `4× P-cores` + `6× E-cores`, `16 GiB` unified LPDDR5X), macOS `26.1` (Darwin `25.1.0`, `RELEASE_ARM64_T8132`), **zero Xcode / zero Clang / zero linker**
> **Topology:** Dual-Cluster Heterogeneous Package — **P-Cluster (`perflevel0`, 4 cores, 16 MiB shared L2):** `4.413 GHz` sustained (`192 KiB` L1i, `128 KiB` L1d, `128 B` cache lines) | **E-Cluster (`perflevel1`, 6 cores, 4 MiB shared L2):** `2.730 GHz` sustained (`128 KiB` L1i, `64 KiB` L1d, `128 B` cache lines)
> **Measurement Method:** All 35 live EL0 extension probes, ~72-instruction latency & throughput matrices, 19-point Sattolo 128B pointer-chase cache ladders, 13-point 16 KiB-page TLB ladders, 33 streaming bandwidth runs, P↔P / E↔E / P↔E cache-line bounce tests, and 16 `neon-3d` hot-path micro-kernels were executed directly on bare Apple M4 silicon via our pure-Python ad-hoc signed ARM64 Mach-O probes ([`scripts/emit_m4_isa_probe.py`](../scripts/emit_m4_isa_probe.py), [`scripts/emit_m4_mem_probe.py`](../scripts/emit_m4_mem_probe.py)) timed with `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`, with P-cores pinned via `QOS_CLASS_USER_INTERACTIVE` and E-cores strictly confined via `/usr/sbin/taskpolicy -b`.

---

## Executive Summary — Top Apple M4 Discoveries for `neon-3d`

1. **Shocking Architectural Profile: Apple M4 Matches Oryon's Math ISA — With 2.6× Faster Atomics, 2× Lower DRAM Latency, 6× Wider TLB Reach, and a 1 TFLOP/s Shared SME2 Unit:**
   - **P-Core (`4.413 GHz`):** `6×` Int ALU, `~3×` Int MUL, `1c` `MADD` accum-fwd, **`4×` 128-bit NEON pipes** (`16 FP32/c`, `32 FP16/c`, `4.0/c` `FCVT`/`TBL1`/`TBL2`/`UDOT`/`USDOT`/`URHADD`/`AESE+AESMC`), `3×` 128-bit L1d load pipes (`48.0 B/c`, **`209.8 GB/s`**), `2×` 128-bit store pipes (`32.0 B/c`, **`139.4 GB/s`**), **`128 KiB` L1d (`1.30–1.44 ns`)**, **`16 MiB` shared P-L2 (`4.87–6.72 ns`)**, **`72.0–89.9 ns` DRAM** (nearly **2× lower** than Oryon `~153 ns` and Stock ARM N1X `~142 ns`!).
   - **E-Core (`2.730 GHz`, confined via `taskpolicy -b`):** `4×` Int ALU, `1×` Int MUL, **`2–3×` 128-bit NEON pipes** (`3.0/c` `FADD`/`URHADD`/`TBL1`/`FCVT`, `2.0/c` `FMLA`/`UDOT`/`PMULL`), `2×` 128-bit L1d load pipes (`32 B/c`, `147.4 GB/s`), `1×` store pipe (`16 B/c`, `55.8 GB/s`), **`64 KiB` L1d (`1.13–1.14 ns`)**, **`4 MiB` shared E-L2 (`5.82–6.80 ns`)**, **`267–289 ns` DRAM** (**3.2× slower DRAM latency** than P-cores!).
   - **Inter-Core Coherency Fabric:** P↔P bounce inside the 16 MiB L2 is a blazing **`31.4 ns`** (2.3× faster than N1X's `71.6 ns`, matching Oryon's `30–35 ns`), while P↔E cross-cluster bounce jumps **8.57×** to **`269.1 ns`**.

2. **Critical Silicon Surprises Caught ONLY By Probing Real Hardware:**
   - **`DCZID_EL0 = 0x4` (`64 B`), NOT `128 B`:** Even though `hw.cachelinesize = 128` on Apple M4, **`DC ZVA` zeroes 64 bytes per instruction** — and streams at an astonishing **`271.2 GB/s` (L1), `277.7 GB/s` (L2), `147.0 GB/s` (1P DRAM), `125.8 GB/s` (4P DRAM)**!
   - **`FEAT_RPRES` IS PRESENT (`FPCR_WR = 0x03080007`):** With `FPCR.AH=1`, `FRECPE.4S` jumps from 8-bit (`0x3f3a0000`) to **12-bit (`0x3f3a2800`)**, and 1-NR hits **23-bit precision (`0x3f3a2e8b`, 1 ULP vs exact `0x3f3a2e8c`)** — matching Oryon and beating Stock ARM N1X (`RPRES=0`, 16.99-bit)!
   - **`FDIV.4S` (`8c`, `1.00/c`) AND `FDIV.8H` (`7c`, `1.00/c`, 8 FP16/c!) Crush 1-NR `FRECPE` by `2.31×`:** In our real hot-path kernel test, `K_FDIV_4S` (`724.7 us`) beat `K_FRECPE_1NR` (`1,672.3 us`) by **`2.31×`** on P-core (and **`1.40×`** on E-core: `2,290` vs `3,206 us`) — exact opposite of Stock ARM N1X where `FRECPE+1NR` beat `FDIV.4S` by `5.15×`!
   - **LSE Atomics & Barriers Are Generationally Ahead:** `LDADDAL = 7.0c` (**2.6× faster** than Oryon `18.3c`, **1.9× faster** than N1X `13.0c`), **`CASAL = 3.25c`** (**5.6× faster** than Oryon `18.4c`!), and **`DMB ISH = 1.59c`** (**5.0× faster** than N1X `8.0c`!).
   - **512-bit SME / SME2 Bombshell (Two Sides of One Coin):**
     - **HUGE WIN — `FMOPA` Matrix Outer Products:** Single P-core `FMOPA.S` runs at **`0.88 op/c = 225 FP32 FMA/c` (`992 GFLOP/s` FMA = `1.98 TFLOP/s`)** — **1.78× faster per cycle than Oryon Prime**! In our neural cloth GEMM micro-kernel (`K_CLOTH_SME` vs `K_CLOTH_NEON`), **SME `FMOPA.H->S` beats NEON `FMLAL` by `14.20×` single-core (`2.05` vs `29.04 ns / 1024 FMAs`)** — beating all 4 P-cores running NEON combined by **`3.55×`**!
     - **CRITICAL TRAP 1 — Shared Single SME Unit:** Scaling `FMOPA.S` across `1P → 2P → 4P` takes `1.28 ms → 2.53 ms (1.98×) → 5.00 ms (3.90×)` — **the four P-cores share ONE unit.** From an E-core, SME `FMOPA.S` is **8.0× slower** (the E-cluster has a small unit of its own: the University of Jena measured [2,371 GFLOPS](https://scalable.uni-jena.de/opt/sme/micro.html) with a P-core and an E-core at work together, against 2,009 for the P unit alone) (`4.92 ms` vs `0.62 ms`). **Rule:** Keep `emit_cloth.py` on SME, and feed it from **1 P-core** (never contend multiple threads or E-cores on SME!).
     - **CRITICAL TRAP 2 — Streaming SVE (`SM=1`, 512-bit) Vector Math:** `SSVE FMLA.S` runs at **`0.22 op/c` (`3.55 FP32/c`)** — **4.5× SLOWER than P-core NEON (`16 FP32/c`)**! Never use SSVE for pixel shading!
   - **No Non-Streaming SVE/SVE2 (`RDVL` Traps):** All SVE2 gather paths (`IS_N1X`) are illegal on Apple M4; instead, M4 has **`2.0/c` `UMOV`** and **`3.0/c` `INS`/`DUP`** (2×–3× wider than N1X's `1.0/c` bottleneck!), so scalar+NEON gathers fly!
   - **16 KiB OS Pages = Massive 48 MiB L2 STLB Reach:** `128 × 16 KiB = 2 MiB` L1 dTLB (`0.68 ns`), **`3,072 × 16 KiB = 48 MiB` L2 STLB (`7.6 ns`)** — **6× N1X's 8 MiB STLB reach** without needing `MADV_HUGEPAGE`!

---

## 1. Topology, Caches, EL0 System Registers & Live Extension Matrix

### 1.1 Cluster & Core Summary

| Property | P-Cluster — **P-Cores (`perflevel0`, 4 cores)** | E-Cluster — **E-Cores (`perflevel1`, 6 cores)** |
|---|---|---|
| Core Count & Scheduling | `4 cores` (`QOS_CLASS_USER_INTERACTIVE`) | `6 cores` (`taskpolicy -b` / `PRIO_DARWIN_BG`) |
| Sustained Measured Clock | **`4.413 GHz`** (`32M ADD` in `7.252 ms`) | **`2.730 GHz`** (`32M ADD` in `11.721 ms`) |
| Cache Line / `DC ZVA` Block | `128 B` line / **`64 B` `DC ZVA`** (`DCZID=0x4`) | `128 B` line / **`64 B` `DC ZVA`** (`DCZID=0x4`) |
| L1i / L1d Cache (Private) | **`192 KiB`** / **`128 KiB`** (`1.30–1.44 ns`) | `128 KiB` / `64 KiB` (`1.13–1.14 ns`) |
| Shared Cluster L2 Cache | **`16 MiB`** (`4.87–6.72 ns`, `12.9 ns` @ 16M) | `4 MiB` (`5.82–6.80 ns`, `36.8 ns` @ 2M) |
| DRAM Pointer-Chase Latency (`64–256 MiB`) | **`72.0–89.9 ns`** (`318–397c`) | `275–289 ns` (`750–789c`) |
| Integer ALU / MUL / MADD | `6× ALU`, `~3× MUL`, `1c MADD` | `4× ALU`, `1× MUL`, `1c MADD` |
| 128-bit NEON Pipes | **`4× 128-bit`** (`16 FP32/c`, `32 FP16/c`) | `2–3× 128-bit` (`8–12 FP32/c`, `16–24 FP16/c`) |
| L1d Load / Store Width & BW | `3× 128b` (`48 B/c`, `209.8 GB/s`) / `2× 128b` (`139.4 GB/s`) | `2× 128b` (`32 B/c`, `147.4 GB/s`) / `1× 128b` (`55.8 GB/s`) |
| TLB Reach (`16 KiB` pages) | L1 `128p (2 MiB)` / L2 **`3072p (48 MiB)`** | L1 `128p (2 MiB)` / L2 `2048p (32 MiB)` |
| SME `FMOPA.S` (512-bit `ZA`, Shared) | **`0.88 op/c` (`225 FMA/c`, `992 GFLOP/s`)** | `0.18 op/c` (`46 FMA/c`, `125 GFLOP/s`) |

### 1.2 Live EL0 System Registers & `fork()`-Guarded Extension Matrix

| Register / Extension | Measured Value / Status | Architectural Significance for `neon-3d` |
|---|---|---|
| `CNTFRQ_EL0` / `CNTVCT_EL0` | **`24,000,000 Hz`** (`41.67 ns/tick`), EL0 **OK** | Direct EL0 cycle-free timer (matches `emit_sched.py` & `emit_cloth.py`!) |
| `DCZID_EL0` | **`0x0000000000000004`** (`DZP=0`, `BS=4` → **64 B**) | **64-byte `DC ZVA`!** Identical stride to Oryon & N1X (even with 128 B cache lines!) |
| `FPCR` writable mask | `orig=0x0`, **`wr=0x03080007`** (`DN|FZ|FZ16|NEP|AH|FIZ`) | Full `FEAT_AFP` + `FEAT_RPRES`! `FRECPE(1.375)` w/ `AH=1`: 0-NR `0x3f3a2800` (12b), 1-NR `0x3f3a2e8b` (1 ULP / 23b!) |
| **Present & Executable (EL0)** | **OK** | `FP16 (.8H)`, `FHM (FMLAL)`, `DotProd (UDOT/SDOT)`, `I8MM (USDOT/SMMLA)`, `BF16 (BFDOT/BFMMLA)`, `RDM (SQRDMLAH)`, `FCMA (FCMLA)`, `AES (AESE+AESMC)`, `PMULL`, `SHA3 (EOR3)`, `CRC32CX`, `LSE (LDADDAL/CASAL)`, **`LRCPC` / `LRCPC2`**, **`DC ZVA`**, **`DC CVAU`**, **`IC IVAU`**, **`WFET`**, **`SME` (`RDSVL=64B`, `FMOPA.S`, `FMOPA.H->S`, `BFMOPA`, `SMOPA.I8`)**, **`SME2`** (from `sysctl`, `FEAT_SME2 = 1`; no SME2 instruction timed yet) |
| **Hardware Absent (SIGILL)** | **TRAP** | **`SVE / SVE2` (`RDVL` traps!)**, `RNDR`, `HBC (BC.EQ)` |
| **Unknown: the probe ran the wrong word** | **—** | `LUTI2` (the word was `LUTI6`, a later extension), `CSSC SMAX` (no valid instruction), `LRCPC3 LDIAPP` (the word was `LDAPUR`, `LRCPC2`). Corrected in the probe, not run again yet |
| **macOS EL0 Policy Trap** | **TRAP** | `MRS CTR_EL0`, `MRS MIDR_EL1` (read hardware info via `sysctlbyname` instead) |

---

## 2. Exhaustive Instruction Latency & Throughput Matrix (Apple M4 P-Core vs E-Core)

> Normalized to sustained measured clocks: **P-Core = `4.413 GHz`**, **E-Core = `2.730 GHz`** (`LAT_ADD_R = 1.00c`).

### 2.1 Scalar ALU, Bit-Ops, Atomics & Barriers

| Class | Instruction | P-Core Lat | P-Core Ops/c | E-Core Lat | E-Core Ops/c | Notes |
|---|---|---:|---:|---:|---:|---|
| Scalar | `ADD (reg, 64b)` / `ADD #imm` | **1.00c** | **6.00/c** | **1.00c** | **3.95/c** | 6 ALU pipes (P) vs 4 ALU pipes (E); no imm-add fold |
| Scalar | `EOR (reg, 64b)` | **1.19c** | **5.96/c** | **1.00c** | **3.95/c** | Full ALU width |
| Scalar | `MUL (64b)` | **3.00c** | **2.64/c** | **3.00c** | **1.01/c** | ~3× MUL pipes (P) vs 1× (E) |
| Scalar | `MADD (64b, acc-fwd)` | **1.01c** | **2.81/c** | **0.98c** | **1.01/c** | **1-cycle accumulator forwarding!** |
| Scalar | `UDIV (32b / 64b)` | **7.00c** | **0.50/c** | **7.80c** | **0.11 / 0.06** | 2.5× higher tp than N1X on P-core |
| Scalar | `CLZ / RBIT (64b)` | **1.00c** | **5.98/c** | **0.98c** | **3.95/c** | Full ALU width |
| Scalar | `BFI (64b)` | **1.00c** | **1.00/c** | **0.98c** | **1.02/c** | Single bitfield pipe |
| Scalar | `CSEL (64b)` | **1.00c** | **3.76/c** | **0.98c** | **3.70/c** | 4-wide conditional select on both! |
| CRC32 | `CRC32CX (8B)` | **3.00c** | **1.00/c** | **3.01c** | **1.00/c** | 1 pipe (`8 B/c` = `35.3 GB/s` P-core) |
| Atomic | `LDADD / LDADDAL (L1)` | **7.00c** | **0.14/c** | **5.84c** | **0.17/c** | **2.6× faster than Oryon, 1.9× faster than N1X!** |
| Atomic | `CASAL (L1 uncontended)` | **3.25c** | **0.31/c** | **3.08c** | **0.32/c** | **5.6× faster than Oryon (`18.4c`), 4.3× faster than N1X!** |
| Atomic | `LDXR+ADD+STXR (L1)` | **9.00c** | **0.11/c** | **15.5c** | **0.06/c** | LSE `LDADDAL` & `CASAL` crush LL/SC! |
| Atomic | `STLR (L1)` | **1.00c** | **1.00/c** | **0.98c** | **1.02/c** | 1 release-store/cycle |
| Barrier | `DMB ISH` / `ISB` | **1.59c / 34.0c** | **0.63 / 0.03** | **0.97c / 25.3c** | **1.03 / 0.04** | **`DMB ISH` is 5× faster than N1X (`8.0c`)!** |

### 2.2 FP32 Scalar & 4-Wide NEON (`.4S`)

| Class | Instruction | P-Core Lat | P-Core Ops/c | P-Core Lanes/c | E-Core Lat | E-Core Ops/c | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| FP32-Sc | `FADD / FCSEL (S)` | **2.04c / 2.00c** | **3.71 / 2.00** | 3.7 / 2.0 | **2.48c / 1.96c** | **3.06 / 3.05** | 2-cycle FP add & branchless `FCSEL` |
| FP32-Sc | `FMUL / FMADD (S)` | **3.06c** | **3.19/c** | 3.2 | **4.01c / 2.95c** | **2.02/c** | 3-cycle FMA on P-core |
| FP32-Sc | `FDIV / FSQRT (S)` | **8.00c / 10.0c** | **1.00 / 0.50** | 1.0 / 0.5 | **7.86c / 9.86c** | **1.03 / 0.51** | 1.0/c scalar `FDIV` on both! |
| NEON-F32 | `FADD.4S / FMAXNM.4S` | **2.04c / 2.00c** | **3.72 / 4.00** | **16.0 FP32/c** | **2.51c / 1.95c** | **3.08 / 3.05** | 4× 128b pipes (P) / 3× (E) |
| NEON-F32 | `FMUL.4S / FMLA.4S` | **3.06c** | **3.20/c** | **12.8–16.0/c** | **2.97c (acc)** | **2.06/c** | 4× FP pipes (P), 2× FMA pipes (E) |
| NEON-F32 | `FADDP.4S / FMAXV.4S` | **3.00c** | **4.00 / 1.07** | 16.0 / 4.3 | **2.97c** | **3.08 / 0.82** | Fast 3c `FMAXV` (2× lower lat than N1X) |
| NEON-F32 | **`FDIV.4S` / `FSQRT.4S`** | **8.01c / 9.99c** | **1.00 / 0.50** | **4.0 / 2.0/c** | **8.76c / 12.0c** | **0.51 / 0.24** | **WIN: 4× faster `FDIV.4S` than N1X (`0.25/c`)!** |
| NEON-F32 | `FRECPE.4S / FRSQRTE.4S` | **3.00c** | **1.00/c** | 4.0/c | **4.22c / 3.97c** | **0.50/c** | `AH=1` (`RPRES`): 12b 0-NR, 23b 1-NR! |
| NEON-F32 | `FRECPS.4S` | **3.03c** | **4.00/c** | 16.0/c | **4.02c** | **2.03/c** | Full 4-pipe NR step |
| NEON-F32 | **`FCVTZS / SCVTF .4S`** | **3.00c** | **4.00/c** | **16.0/c** | **2.97c** | **3.08/c** | **2× wider than N1X (`2.0/c`), 6× on E vs A725!** |

### 2.3 FP16 (`.8H`), FHM, DotProd, I8MM, BF16, Permute, Crypto & Memory

| Class | Instruction | P-Core Lat | P-Core Ops/c | P-Core Elem/c | E-Core Lat | E-Core Ops/c | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| FP16 | `FADD.8H / FMLA.8H` | **2.04c / 3.06c** | **3.72 / 3.16** | **25–32 FP16/c** | **2.48c / 2.99c** | **3.08 / 2.04** | Full 8-wide FP16 post-FX & DoF |
| FP16 | **`FDIV.8H` / `FSQRT.8H`** | **7.00c / 7.99c** | **1.00 / 0.50** | **8.0 / 4.0/c** | **7.88c / 9.87c** | **0.51 / 0.26** | **8× faster `FDIV.8H` than N1X (`0.13/c`)!** |
| FP16 | `FRECPE.8H` | **3.00c** | **1.00/c** | 8.0/c | **4.01c** | **0.50/c** | 3c lat; `FDIV.8H` matches tp w/ exact bits |
| FP16 | `FCVTN / FCVTL` | **3.00c** | **4.00/c** | 16.0/c | **2.98c** | **3.08/c** | Zero conversion bottleneck (2× N1X!) |
| FHM | `FMLAL.4S (4H->4S)` | **4.00c** | **3.00/c** | 12.0/c | **2.98c** | **1.98/c** | 3× FHM pipes on P-core |
| DotProd | `UDOT / USDOT .4S` | **3.00c** | **4.00/c** | **64 MAC/c** | **2.97c** | **2.05/c** | Full 4-wide DotProd (matches Oryon/N1X) |
| Matrix | `SMMLA.4S` | **6.00c** | **1.81/c** | 58 MAC/c | **5.96c** | **1.02/c** | Slower than Oryon/N1X (`4.0/c`) |
| BF16 | `BFDOT.4S / BFMMLA` | **2.86c / 4.92c** | **1.00 / 0.50** | 8 / 8 FMA/c | **2.46c / 5.02c** | **0.69 / 0.34** | **TRAP on NEON:** use SME `BFMOPA` instead! |
| RDM/FCMA | `SQRDMLAH.8H / FCMLA.4S` | **3.00c / 4.00c** | **4.00 / 3.00** | 32 / 12/c | **2.95c / 2.99c** | **2.05 / 2.03** | Fast audio mixer complex rotation (`FCMLA`) |
| Int NEON | `URHADD / CNT / VMUL` | **2.00c / 2.00c / 3.00c** | **4.00/c** | **64 B/c** | **1.98c / 1.98c / 3.01c** | **3.08 / 3.08 / 2.05** | 4.00× TAA blend win (`URHADD`) |
| Permute | `TBL.16B (1-reg / 2-reg)` | **2.00c** | **4.00/c** | **64 B/c** | **1.95c** | **3.07 / 2.06** | 3.75× faster XRGB unpack than shift+AND! |
| Permute | `TBL.16B (3-reg / 4-reg)` | **4.00c** | **1.92 / 1.33** | 31 / 21 B/c | **4.00c** | **1.03 / 0.68** | 2–3× slower than 1/2-reg `TBL` |
| Xfer | **`UMOV / INS / DUP`** | **—** | **2.00 / 2.77 / 3.00** | — | **—** | **2.05 / 1.98 / 2.00** | **2×–3× wider than N1X (`1.0/c` wall)!** |
| Crypto | `EOR3 / AESE+AESMC` | **2.00c / 2.07c** | **3.39 / 3.60** | **58 B/c** | **1.95c / 2.21c** | **2.05 / 2.05** | **7.30×** faster film grain PRNG vs Wang! |
| Crypto | `PMULL.8H / PMULL.1Q` | **3.00c** | **4.00/c** | 32 / 4/c | **2.98c** | **2.05/c** | **4.50×** faster Morton encode vs shift! |
| L1 Load | `LDR Q / LD2 / LD3 / LD4` | — | **3.00 / 1.00 / 1.00 / 0.50** | 48 / 32 / 48 / 32 B/c | — | **2.02 / 1.03 / 0.51 / 0.33** | `LD4` is 1.5× slower than `LDR Q + TBL1` |
| L1 Store | `STR Q / ST2 / ST3 / ST4` | — | **2.00 / 1.00 / 0.67 / 0.46** | 32 / 32 / 32 / 29 B/c | — | **1.01 / 0.51 / 0.33 / 0.25** | 2.4× faster `ST4` than N1X (`0.19/c`) |

### 2.4 512-Bit SME / SME2 (`SM=1`, `SVL = 64 B`) & Multi-Core Scaling

| Instruction / Test | P-Core Rate | P-Core Compute | E-Core Rate | Notes |
|---|---:|---:|---:|---|
| `SMSTART` + `SMSTOP` round-trip | **`40.5 c`** (`9.18 ns`) | — | `29.7 c` (`10.89 ns`) | 1.6× faster transition than Oryon (`64.7c`) |
| `SSVE FMLA.S` (512-bit vector, `SM=1`) | **`0.22 op/c`** (`14.4c` lat) | **`3.55 FP32/c`** | `0.25 op/c` (`12.5c` lat) | **SEVERE TRAP:** 4.5× slower than P-core NEON! |
| `SSVE FMLA.H` (512-bit vector, `SM=1`) | **`0.22 op/c`** | `7.1 FP16/c` | `0.25 op/c` | **SEVERE TRAP:** 4.5× slower than P-core NEON! |
| **`SME FMOPA.S` (16×16 FP32 `ZA`)** | **`0.88 op/c`** | **`225 FMA/c` (`992 GFLOP/s`)** | `0.18 op/c` (`46 FMA/c`) | **1.78× faster/cycle than Oryon Prime!** |
| **`SME FMOPA.H->S` (16×16×2 FP16→32)** | **`0.45 op/c`** | **`228 FMA/c` (`1.01 TFLOP/s`)** | `0.10 op/c` (`53 FMA/c`) | **14.20× faster than NEON `FMLAL` on cloth!** |
| `SME BFMOPA.S` (16×16×2 BF16→32) | `0.44 op/c` | `227 FMA/c` (`1.00 TFLOP/s`) | `0.11 op/c` (`54 FMA/c`) | 28× faster than NEON `BFMMLA`! |
| **`SME SMOPA.I8->I32` (16×16×4 INT8)** | **`0.45 op/c`** | **`456 MAC/c` (`4.03 TOPS`)** | `0.11 op/c` (`108 MAC/c`) | 7.9× faster than NEON `SMMLA` |
| **Multi-Core `FMOPA.S` Scaling (`4.8M` ops/thread)** | `1P: 1.28 ms` · `2P: 2.53 ms (1.98×)` · `4P: 5.00 ms (3.90×)` | Shared single unit! | `1E: 2.04 ms (1.60×)` | **The four P-cores share one SME unit.** The E-cluster has its own, smaller one (Jena) |

---

## 3. Cache Latency Ladder, TLB Reach, Streaming Bandwidth & Coherency Fabric

### 3.1 Sattolo 128B-Stride Pointer-Chase Latency Ladder (`4 KiB → 256 MiB`)

| Working Set | P-Core Latency (ns) | P-Core (cycles) | E-Core Latency (ns) | E-Core (cycles) | Level |
|---|---:|---:|---:|---:|---|
| `4 KiB` – `64 KiB` | **`1.44 – 1.46 ns`** | `6.3 – 6.4c` | **`1.13 – 1.14 ns`** | `3.1c` | **L1d Hit (both)** |
| **`128 KiB`** | **`1.30 ns`** | **`5.7c`** | **`5.82 ns`** | **`15.9c`** | **P-Core L1d Hit / E-Core L2 Cliff!** |
| `192 KiB` – `512 KiB` | `5.24 – 6.53 ns` | `23.1 – 28.8c` | `6.24 – 7.00 ns` | `17.0 – 19.1c` | Shared Cluster L2 |
| `1 MiB` – `2 MiB` | **`4.87 – 5.02 ns`** | `21.5 – 22.1c` | `6.80 → 36.8 ns` | `18.6 → 100c` | **P-L2 (16M) vs E-L2 (4M) pressure** |
| `4 MiB` – `8 MiB` | **`6.03 – 6.72 ns`** | `26.6 – 29.6c` | `146.7 → 267.0 ns` | `400 → 729c` | **P-L2 Hit vs E-Core DRAM!** |
| `12 MiB` – `16 MiB` | **`8.96 – 12.91 ns`** | `39.5 – 57.0c` | `268.7 – 269.3 ns` | `734c` | **P-Core 16 MiB L2 edge** |
| `24 MiB` – `32 MiB` | `30.57 – 45.72 ns` | `135 – 202c` | `266.8 – 270.6 ns` | `728 – 739c` | SLC / L2 Spillover |
| **`64 MiB` – `256 MiB`** | **`72.0 – 89.9 ns`** | **`318 – 397c`** | **`274.8 – 289.2 ns`** | **`750 – 789c`** | **Unified LPDDR5X DRAM (2× lower lat than Oryon/N1X!)** |

### 3.2 Streaming Memory Bandwidth & Inter-Cluster Coherency

| Workload | `LDP Q` Read | `STP Q` Write | `STNP Q` Non-Temporal | `DC ZVA` (64B) Zero |
|---|---:|---:|---:|---:|
| **1 P-Core L1 (`32 KiB`)** | **`209.8 GB/s`** | `139.4 GB/s` | `139.7 GB/s` | **`271.2 GB/s`** |
| **1 P-Core L2 (`2 MiB`)** | `122.1 GB/s` | `139.8 GB/s` | `140.1 GB/s` | **`277.7 GB/s`** |
| **1 P-Core DRAM (`64 MiB`)** | `69.2 GB/s` | `94.0 GB/s` | `93.4 GB/s` | **`147.0 GB/s`** |
| **1 E-Core L1 / L2 / DRAM** | `147.4 / 55.4 / 20.8 GB/s` | `55.8 / 35.5 / 37.1 GB/s` | `34.0 / 24.7 / 33.6 GB/s` | `68.1 / 68.2 / 63.4 GB/s` |
| **4 P-Cores DRAM** | `53.1 GB/s` | `82.7 GB/s` | `82.1 GB/s` | **`125.8 GB/s`** |
| **6 E-Cores DRAM** | `90.4 GB/s` | — | — | — |
| **All 10 Cores (`4P + 6E`) DRAM** | **`104.8 GB/s`** | `84.8 GB/s` | `88.5 GB/s` | **`101.0 GB/s`** |

- **Core-to-Core Cache-Line Bounce (`400,000` hops on 128B-isolated line):**
  - **P ↔ P (Intra-P-Cluster, 16 MiB L2):** **`31.4 ns`**
  - **E ↔ E (Intra-E-Cluster, `PRIO_DARWIN_BG`):** `252.2 ns`
  - **P ↔ E (Cross-Cluster Fabric):** **`269.1 ns` (`8.57×` P↔P cliff!)**

---

## 4. Real `neon-3d` Hot-Path Micro-Kernel Verdicts on Apple M4

| Hot-Path Comparison | P-Core Baseline | P-Core Candidate | P-Core Speedup | E-Core Speedup | Verdict for `--target m4` |
|---|---:|---:|---:|---:|---|
| **Reciprocal:** `FDIV.4S` vs `FRECPE+1NR` | `1,672.3 us` (`1-NR`) | **`724.7 us` (`FDIV.4S`)** | **`2.31×` faster!** | **`1.40×` faster** | **KEEP `FDIV.4S`** (exact 24b, beats 1-NR; opposite of N1X!) |
| **Approx Recip:** `FRECPE 0-NR (AH=1)` vs `FDIV.4S` | `724.7 us` (`FDIV.4S`) | **`724.6 us` (`0-NR`)** | **`1.00×` (3c vs 8c lat)** | `1.00×` | **ADOPT `AH=1` 0-NR** for 12-bit ACES/shading |
| **Inv Sqrt:** `FRSQRTE+1NR (AH=1)` vs `FSQRT+FDIV` | `2,189.9 us` | **`1,677.3 us`** | **`1.31×` faster** | **`1.44×` faster** | **ADOPT `FRSQRTE+1NR`** (22-bit w/ `RPRES`) |
| **XRGB Unpack:** `1-reg TBL` vs `USHR+AND` | `452.9 us` | **`120.8 us`** | **`3.75×` faster!** | **`3.33×` faster** | **ADOPT `TBL1`** (beats `LD4` by `1.50×` too!) |
| **TAA 1/8 Blend:** `UHADD+UHADD+URHADD` vs Widen | `543.5 us` | **`135.9 us`** | **`4.00×` faster!** | **`3.71×` faster** | **ADOPT 3-insn `URHADD`** (0/255 error!) |
| **Film Grain PRNG:** `AESE+AESMC` vs Wang Hash | `824.5 us` | **`112.9 us`** | **`7.30×` faster!** | **`7.80×` faster** | **ADOPT `AESE+AESMC`** |
| **Morton 8→16b:** `PMULL.8H` vs Shift-OR | `815.2 us` | **`181.1 us`** | **`4.50×` faster!** | **`3.33×` faster** | **ADOPT `PMULL.8H`** |
| **Neural Cloth GEMM:** `SME FMOPA.H->S` vs `NEON FMLAL` | `29.04 ns/1024 FMA` | **`2.05 ns/1024 FMA`** | **`14.20×` faster!!** | **`6.70×` faster** | **KEEP SME `FMOPA` (1 P-core, zero contention!)** |
