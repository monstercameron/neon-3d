# NVIDIA RTX Spark N1X (20-Core ARMv9.2-A) — Complete Core, Cache, Inter-Cluster Latency & ISA Microarchitecture Matrix

> **Host Silicon:** 20-core NVIDIA RTX Spark N1X (`10× ARM Cortex-X925 r0p1` [`MIDR 0x410FD851`] + `10× ARM Cortex-A725 r0p1` [`MIDR 0x410FD871`]), Windows 11 ARM64 (`28000`, Clang 23.1.5 `aarch64-pc-windows-msvc`)
> **Topology:** Dual-DSU Heterogeneous Package — **Cluster 0 (`cpu0–9`, 8 MiB L3):** `5× A725 (0–4)` + `5× X925 (5–9)` | **Cluster 1 (`cpu10–19`, 16 MiB L3):** `5× A725 (10–14)` + `5× X925 (15–19)`
> **Measurement Method:** All latencies, throughputs, ROB windows, cache/TLB ladders, streaming bandwidths, and the full 20×20 core-to-core bounce matrix were measured directly on silicon via [`win32/n1x_uarch_probe.c`](../win32/n1x_uarch_probe.c) pinned with `SetThreadAffinityMask`, calibrated against `QueryPerformanceCounter` (`CNTFRQ_EL0 = 1.000 GHz`) and serial 1-cycle `EOR` dependency chains, with VEH-guarded live EL0 instruction execution probes.

---

## Executive Summary — N1X vs Qualcomm Oryon

1. **Asymmetric Dual-DSU Topology & 3.08× Cross-Cluster Latency Cliff:**
   - The 20 cores are split into **two 10-core heterogeneous clusters**, each containing `5× Cortex-A725` + `5× Cortex-X925`, with an **asymmetric L3 cache**: **Cluster 0 has 8 MiB L3** (`Mask 0x003FF`), while **Cluster 1 has 16 MiB L3** (`Mask 0xFFC00`), for **51.5 MiB total on-die CPU cache** (`2.5 MiB L1 + 25 MiB L2 + 24 MiB L3`).
   - Core-to-core cache-line ping-pong hops average **71.6 ns** (min `57.3 ns`) between sibling X925 cores inside a cluster, **82.7 ns** between A725↔X925 in the same cluster, **109.3 ns** between sibling A725s, and jump to **220.1 ns (3.08×)** across the **Cluster 0 ↔ Cluster 1 inter-cluster fabric**.
   - Each 10-core cluster saturates a ~49 GB/s memory port (`49.2 GB/s` 10T Cluster 0); engaging both clusters doubles aggregate DRAM read bandwidth to **88.5–91.7 GB/s**.

2. **Massive Core Microarchitecture Gap: Cortex-X925 vs Cortex-A725:**
   - **Cortex-X925 (`3.610 GHz` sustained):** **8× Int ALU** (`7.69 ops/c`), **4× Int MUL** (`2c` lat), **6× 128-bit NEON/FP/SVE2 pipes** (`24 FP32 FMA/c`, `48 FP16 FMA/c`, `6.01/c TBL/URHADD/EOR3`), **4× DotProd/I8MM/BF16 pipes** (`64 UDOT MAC/c`, `128 SMMLA MAC/c`), **4× 128-bit L1d load pipes** (`64.1 B/c`, `183.6 GB/s`), **~768-entry ROB**, **2 MiB private L2**, **2048-entry L2 STLB**.
   - **Cortex-A725 (`2.799 GHz` sustained):** **4× Int ALU**, **2× Int MUL**, **2× 128-bit NEON/FP/SVE2 pipes** (`8 FP32 FMA/c`, `16 FP16 FMA/c`), **3× 128-bit L1d load pipes** (`48.2 B/c`), **~224–256-entry ROB**, **512 KiB private L2**.
   - In real `neon-3d` 720p `--fx-ultra` workloads, 5× X925 (`128–133 FPS`) outperforms 5× A725 (`41 FPS`) by **3.12×–3.24×**, and Cluster 1's 16 MiB L3 (`190 FPS`) beats Cluster 0's 8 MiB L3 (`161 FPS`) by **+18.0%**.

3. **ISA Differences That Directly Affect `neon-3d` (What Is Missing vs Oryon & What Is Faster):**
   - **Absent on N1X silicon:** **No SME / SME2** (`RDSVL`/`SMSTART` trap), **No `FEAT_RPRES`** (`FPCR.AH=1` is writable via `FEAT_AFP`, but `FRECPE`/`FRSQRTE` remain **8.50 / 8.28 bits** 0-NR and **16.99 / 15.98 bits** 1-NR — unlike Oryon's 22.5-bit boost!), **No `SVE F32MM`** (`FMMLA.S` traps), **No `LRCPC3`**, **No `RNDR`**, **No `CSSC`**, **No `HBC`**.
   - **Windows ARM64 EL0 traps:** `IC IVAU`, `MRS CTR_EL0`, and `MRS MIDR_EL1` trap with `STATUS_ILLEGAL_INSTRUCTION` (`0xC000001D`); Lua JIT cache maintenance must call Win32 `FlushInstructionCache`. Meanwhile **`DC ZVA` (64B zero-line)** (`210.5 GB/s` L1d!), **`DC CVAU`**, **`SVE2` (`VL = 16 B`)**, **`SVE2-BitPerm` (`BEXT`)**, **`WFET`**, and **`CNTVCT_EL0` (`1.000 GHz` exact 1 ns tick)** all execute directly in EL0!
   - **Opposite `FDIV` vs `FRECPE` trade-off vs Oryon:** On Oryon, `FDIV.4S` ran at `1.00 op/c` (`8c`) and beat 1-NR `FRECPE`. On **N1X X925**, `FDIV.4S` drops to **`0.25 op/c` (`11c` lat — 4× slower throughput)** while `FRECPE.4S`/`FRSQRTE.4S` run at **`2.00 ops/c` (`4c` lat — 8× higher throughput)**! Because `RPRES=0`, 1-NR `FRECPE` yields 16.99-bit precision (plenty for ACES/shading/Ao), while exact perspective divides still benefit from `FDIV` or 2-NR.

---

## 1. Dual-Cluster Topology, Caches & Hardware ID Registers

### 1.1 Cluster & Core Summary

| Property | Cluster 0 — A725 (`cpu0–4`) | Cluster 0 — X925 (`cpu5–9`) | Cluster 1 — A725 (`cpu10–14`) | Cluster 1 — X925 (`cpu15–19`) |
|---|---|---|---|---|
| `MIDR_EL1` | `0x410FD871` (`r0p1`) | `0x410FD851` (`r0p1`) | `0x410FD871` (`r0p1`) | `0x410FD851` (`r0p1`) |
| Windows `EfficiencyClass` | `0` | `1` | `0` | `1` |
| Sustained Measured Boost | `2.799 GHz` | **`3.610 GHz`** | `2.799 GHz` | **`3.610 GHz`** |
| L1i / L1d Cache (Private) | `64 KiB` / `64 KiB` (4-way, 64B) | `64 KiB` / `64 KiB` (4-way, 64B) | `64 KiB` / `64 KiB` (4-way, 64B) | `64 KiB` / `64 KiB` (4-way, 64B) |
| L1d Hit Latency (4–64 KiB) | `1.52–1.64 ns` (`4.2–4.6c`) | **`1.10–1.19 ns` (`4.0–4.3c`)** | `~1.53 ns` (`4.3c`) | **`1.08–1.21 ns` (`3.9–4.4c`)** |
| Private L2 Cache | `512 KiB` (8-way, 64B) | **`2048 KiB` (8-way, 64B)** | `512 KiB` (8-way, 64B) | **`2048 KiB` (8-way, 64B)** |
| L2 Hit Latency | `3.51–3.93 ns` (`9.8–11.0c`) | `4.27–5.40 ns` (`15.4–19.5c`) | `~3.5 ns` | `4.31–5.16 ns` (`15.6–18.6c`) |
| Shared Cluster L3 Cache | **`8 MiB`** (16-way, `0x003FF`) | **`8 MiB`** (16-way, `0x003FF`) | **`16 MiB`** (16-way, `0xFFC00`) | **`16 MiB`** (16-way, `0xFFC00`) |
| L3 Hit Latency (4–8 / 16 MiB) | `6.42–8.50 ns` (`18–24c`) | `7.06–7.31 ns` (`25.5–26.4c`) | `~7.0 ns` | **`6.66–7.22 ns` @ 16 MiB!** |
| DRAM Latency (64–256 MiB) | `150–181 ns` (`421–506c`) | `140–143 ns` (`507–517c`) | `~155 ns` | `132–146 ns` (`475–526c`) |
| Integer ALU / MUL / MADD | `4× ALU`, `2× MUL`, `1× MADD` | **`8× ALU`, `4× MUL`, `2× MADD`** | `4× ALU`, `2× MUL`, `1× MADD` | **`8× ALU`, `4× MUL`, `2× MADD`** |
| 128-bit NEON / SVE2 Pipes | `2× 128-bit` (`8 FP32/c`, `16 FP16/c`) | **`6× 128-bit`** (`24 FP32/c`, `48 FP16/c`) | `2× 128-bit` | **`6× 128-bit`** |
| L1d Load Width / BW | `3× 128b` (`48.2 B/c`, `85.8 GB/s`) | **`4× 128b` (`64.1 B/c`, `183.6 GB/s`)** | `3× 128b` | **`4× 128b`** |
| OoO ROB Window (Probe) | `~224–256` entries | **`~768` entries** | `~224–256` entries | **`~768` entries** |
| L2 STLB Reach (4 KiB pages) | `~128` fast / `~1536` STLB | **`2048` pages (`8 MiB` @ `6.2 ns`)** | `~128–1536` | **`2048` pages (`8 MiB` @ `6.3 ns`)** |

### 1.2 Hardware ID Registers (Identical Across All 20 Cores Except `MIDR_EL1`)

| Registry / SysReg | Value (Hex) | Decoded Architectural Fields |
|---|---|---|
| `MIDR_EL1` (`CP 4000`) | `0x410FD871` / `0x410FD851` | ARM (`0x41`), `r0p1`, Cortex-A725 (`0xD87`) / Cortex-X925 (`0xD85`) |
| `CTR_EL0` (`CP 5801`) | `0x000000009444C004` | `IminLine=64B`, `DminLine=64B`, `ERG=64B`, `CWG=64B`, `DIC=1`, `IDC=1` (traps in Win EL0) |
| `DCZID_EL0` (EL0 read) | `0x0000000000000004` | `DZP=0` (**EL0 `DC ZVA` enabled**), `BS=4` → **64-byte zero block** |
| `CNTFRQ_EL0` (EL0 read) | `0x000000003B9ACA00` | **`1,000,000,000 Hz`** (`1.000 GHz` architectural timer, **1.00 ns/tick**) |
| `ID_AA64PFR0_EL1` (`CP 4020`) | `0x1101101121111111` | `FP=1` (FP16), `AdvSIMD=1` (FP16), `SVE=1`, `DIT=1`, `AMU=1`, `CSV2=2`, `CSV3=1` |
| `ID_AA64PFR1_EL1` (`CP 4021`) | `0x0000000000000020` | `SSBS=2`, **`SME=0` (Absent)**, `MTE=0` |
| `ID_AA64ZFR0_EL1` (`CP 4024`) | `0x0000110100110011` | `SVEver=1` (**SVE2**, `VL=16B`), `BitPerm=1`, `BF16=1`, `SHA3=1`, `I8MM=1`; `F32MM` trapped |
| `ID_AA64ISAR0_EL1` (`CP 4030`) | `0x0221111110212120` | `AES=2` (+PMULL), `SHA1=1`, `SHA2=2` (+SHA512), `CRC32=1`, `Atomic=2` (LSE), `RDM=1`, `SHA3=1`, `SM3=1`, `SM4=1`, `DP=1`, `FHM=1`, `TS=2` (FLAGM2), `RNDR=0` |
| `ID_AA64ISAR1_EL1` (`CP 4031`) | `0x0010111100211002` | `DPB=2`, `JSCVT=1`, `FCMA=1`, `LRCPC=2` (**RCPC2**, no RCPC3), `FRINTTS=1`, `SB=1`, `SPECRES=1`, `BF16=1`, `DGH=1`, `I8MM=1` |
| `ID_AA64ISAR2_EL1` (`CP 4032`) | `0x0000000000005100` | **`RPRES=0` (Absent!)**, `WFxT=OK` in EL0; `CSSC=0`, `MOPS=0`, `HBC=0` |
| `ID_AA64MMFR0_EL1` (`CP 4038`) | `0x2000011100101022` | `ECV=2`, 4K/16K/64K granules |
| `ID_AA64MMFR1_EL1` (`CP 4039`) | `0x0000101000201002` | **`AFP=1`** (`FPCR.AH/FIZ/NEP` writable), `VH=1` |
| `ID_AA64MMFR2_EL1` (`CP 403A`) | `0x1000001100101011` | `AT=1` (USCAT), `LSE2` |

### 1.3 Live EL0 Instruction Execution & Trap Matrix (Identical on `cpu5` X925 and `cpu0` A725)

| Category | Status | Verified Instructions / Details |
|---|---|---|
| **Present & Executable (EL0)** | **OK** | `NEON FP32/FP16 (.8H)`, `FHM (FMLAL)`, `DotProd (UDOT/SDOT)`, `I8MM (USDOT/SMMLA)`, `BF16 (BFDOT/BFMMLA)`, `RDM (SQRDMLAH)`, `FCMA (FCMLA)`, `JSCVT`, `FRINTTS`, `AES (AESE+AESMC)`, `PMULL`, `SHA1/256/512`, `SHA3 (EOR3)`, `SM3`, `SM4`, `CRC32CX`, `LSE (LDADDAL)`, `LRCPC/LRCPC2 (LDAPR/LDAPUR)`, **`SVE2 (VL=16B)`**, **`SVE2-BitPerm (BEXT)`**, **`SVE2 HISTCNT`**, **`DC ZVA` (64B)**, **`DC CVAU`**, **`WFET`**, `CNTVCT_EL0`, `CNTFRQ_EL0`, `DCZID_EL0`, `FPCR (0x3080007)` |
| **Hardware Absent (Traps `0xC000001D`)** | **ABSENT** | **`SME / SME2`** (`RDSVL`, `SMSTART`), **`FEAT_RPRES`** (`FPCR.AH=1` keeps `FRECPE=8.50b` / `1-NR=16.99b`), **`SVE F32MM`** (`FMMLA.S`), **`LRCPC3`** (`LDIAPP`), **`RNDR`**, **`CSSC`** (`SMAX`, `CNT`), **`HBC`** (`BC.EQ`) |
| **OS Policy Trap (Windows EL0)** | **WIN TRAP** | **`IC IVAU`** (use Win32 `FlushInstructionCache` for JIT!), `MRS CTR_EL0`, `MRS MIDR_EL1` |

---

## 2. Exhaustive 102-Instruction Latency & Throughput Matrix (X925 vs A725 vs Oryon Prime)

> Measured via [`win32/n1x_isa_matrix_probe.c`](../win32/n1x_isa_matrix_probe.c) (`build/n1x_isa_matrix_raw.txt`) on Cortex-X925 (`cpu15`) and Cortex-A725 (`cpu0`). Cycles normalized to true peak pipe clock (`ADD = 1.00c`).

### 2.1 Scalar ALU, Bit-Ops, Atomics & Barriers

| Class | Instruction | X925 Lat | X925 Ops/c | A725 Lat | A725 Ops/c | Oryon Prime Ops/c | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Scalar | `ADD (reg, 64b)` / `ADD #imm` | **1.00c** | **8.0** (8 pipes) | **1.00c** | **4.0** (4 pipes) | 5.85 (0.89c fold) | 8-wide ALU on X925, no imm fold |
| Scalar | `MUL (32b & 64b)` | **2.00c** | **4.0** (4 pipes) | **2.00c** | **2.0** (2 pipes) | 2.00 (`3c`) | 2× MUL pipes, 1c lower lat |
| Scalar | `MADD (64b, acc-fwd)` | **1.00c** | **2.0** (2 pipes) | **1.00c** | **1.0** (1 pipe) | 1.21 (`3c`) | **1-cycle accum forward!** |
| Scalar | `UDIV (32b)` / `UDIV (64b)` | **9c / 17c** | **0.20** | **9c / 15c** | **0.20** | 0.50 (`9c`) | Avoid in hot loops |
| Scalar | `CLZ` / `RBIT` / `REV` | **1.00c** | **8.0** | **1.00c** | **4.0** | 5.85 | Full 8-wide ALU on X925 |
| Scalar | `BFI` / `UBFX` | **2.00c** | **4.0** | **1.00c** | **4.0** | 5.85 (`1c`) | Half-rate on X925 (`2c`) |
| Scalar | `CSEL (64b)` | **1.00c** | **6.0** | **1.00c** | **4.0** | 3.61 | 6-wide conditional select |
| CRC32 | `CRC32CX (8B)` | **1.00c** | **2.0** (`16 B/c`) | **1.00c** | **1.0** (`8 B/c`) | 1.00 (`3c`) | 2× throughput, 3× lower lat |
| Atomic | `LDADD` / `LDADDAL` / `SWPAL` (L1) | **13.0c** | **0.08** | **8–16c** | **0.07–0.13** | 0.05 (`18.3c`) | 1.4× faster LSE than Oryon |
| Atomic | `CASAL` (L1 uncontended) | **14.0c** | **0.07** | **16.0c** | **0.06** | 0.05 (`18.4c`) | Cluster work-queue claim |
| Atomic | `LDXR+ADD+STXR` (L1) | **18.8c** | **0.05** | **19.0c** | **0.05** | 0.14 (`7.0c`) | LSE beats LL/SC even uncontended! |
| Atomic | `LDAR` / `LDAPR` (L1 ptr-chase) | **4.0c** | — | **4.0c** | — | `3.00c` | Identical L1 acquire latency |
| Atomic | `STLR` (L1) | **0.50c** | **2.0** | **0.50c** | **2.0** | 1.00 (`1c`) | 2× Oryon release-store rate |
| Barrier | `DMB ISH` / `ISB` | **8.0c / 24.5c** | **0.13 / 0.04** | **14.0c / 30.7c** | **0.07 / 0.03** | `2.0c / 20.3c` | **`DMB ISH` is 4× slower than Oryon!** |

### 2.2 FP32 Scalar & 4-Wide NEON (`.4S`)

| Class | Instruction | X925 Lat | X925 Ops/c | X925 Lanes/c | A725 Lat | A725 Ops/c | Oryon Prime |
|---|---|---:|---:|---:|---:|---:|---:|
| FP32-Sc | `FADD` / `FMADD (acc)` / `FCSEL` (S) | **2.00c** | **6.0** | 6.0 | **2.00c** | **2.0** | 4.0 (`3c`) |
| FP32-Sc | `FMUL` / `FRINT32Z` (S) | **3.00c** | **4.0** | 4.0 | **3.00c** | **2.0 / 1.0** | 4.0 (`4c/3c`) |
| FP32-Sc | `FDIV` / `FSQRT` (S) | **8.0c / 8.0c** | **1.0 / 1.0** | 1.0 | **8.0c / 8.0c** | **1.0 / 1.0** | 1.0 / 0.5 |
| NEON-F32 | `FADD.4S` / `FMAXNM.4S` | **2.00c** | **6.0** | **24.0 FP32/c** | **2.00c** | **2.0** | 4.0 (`3c/2c`) |
| NEON-F32 | `FMUL.4S` | **3.00c** | **4.0** | **16.0 FP32/c** | **3.00c** | **2.0** | 4.0 (`4c`) |
| NEON-F32 | `FMLA.4S` (acc-fwd / mul-in) | **2.0c / 4.0c** | **6.0** | **24.0 FMA/c** | **2.0c / 4.0c** | **2.0** | 4.0 (`3c/4c`) |
| NEON-F32 | `FADDP.4S` | **3.00c** | **6.0** | **24.0** | **3.00c** | **2.0** | 4.0 (`3c`) |
| NEON-F32 | **`FMAXV.4S`** | **6.00c** | **3.0** | 12.0 | **6.00c** | **1.0** | 4.0 (`3c`) |
| NEON-F32 | **`FDIV.4S` / `FSQRT.4S`** | **11.0c** | **0.25** | **1.0 FP32/c** | **11.0c** | **0.25** | **1.00 / 0.50** |
| NEON-F32 | **`FRECPE.4S` / `FRSQRTE.4S`** | **4.00c** | **2.0** | **8.0 FP32/c** | **4.00c** | **0.50** | 1.00 (`3c`, RPRES) |
| NEON-F32 | `FRECPS.4S` / `FRSQRTS.4S` | **4.00c** | **6.0** | **24.0** | **4.00c** | **2.0** | 4.0 (`4c`) |
| NEON-F32 | **`FCVTZS` / `SCVTF` / `FRINTN` / `FRINT32Z .4S`** | **4.00c** | **2.0** | **8.0** | **4.00c** | **0.50** | **4.0 (`3c`)** |

### 2.3 FP16 (`.8H`), FHM, DotProd, I8MM, BF16, RDM, FCMA, PMULL, SHA3, AES & SM3/SM4

| Extension | Instruction | X925 Lat | X925 Ops/c | X925 Elem/c | A725 Lat | A725 Ops/c | Oryon Prime |
|---|---|---:|---:|---:|---:|---:|---:|
| `asimdhp` | `FADD.8H` / `FMLA.8H` | **2.00c** | **6.0 / 4.5–6.0** | **48 FP16/c** | **2.00c** | **2.0** | 4.0 (`3c`) |
| `asimdhp` | `FMUL.8H` | **3.00c** | **4.0** | **32 FP16/c** | **3.00c** | **2.0** | 4.0 (`4c`) |
| `asimdhp` | **`FDIV.8H` / `FSQRT.8H`** | **13.0c** | **0.13** | **1.0 FP16/c** | **13.0c** | **0.13** | **1.00 / 0.50** |
| `asimdhp` | **`FRECPE.8H` / `FRSQRTE.8H`** | **6.00c** | **1.0** | **8.0 FP16/c** | **6.00c** | **0.25** | 1.00 (`3c`) |
| `asimdhp` | `FRECPS.8H` | **4.00c** | **6.0** | **48.0** | **4.00c** | **2.0** | 4.0 |
| `asimdhp` | `FCVTN (4S→4H)` / `FCVTL (4H→4S)` | **4.00c** | **2.0** | **8.0** | **4.00c** | **0.50** | **4.0 (`3c`)** |
| `asimdfhm` | `FMLAL (4H→4S)` | **2.00c** | **6.0** | **24 FMA/c** | **2.00c** | **2.0** | 4.0 (`3c`) |
| `asimddp` | **`UDOT.4S` / `SDOT.4S` (16 MAC)** | **1.00c** | **4.0** | **64 MAC/c** | **1.00c** | **2.0** | 4.0 (`2c`) |
| `i8mm` | **`USDOT.4S` / `UMMLA` / `SMMLA`** | **1.00c** | **4.0** | **64 / 128 MAC/c** | **1.00c** | **2.0** | 4.0 (`2c`) |
| `bf16` | `BFDOT.4S` / `BFMMLA` | **3.0c / 4.0c** | **4.0 / 3.0** | **32 / 48 FMA/c** | **2.0c / 3.0c** | **2.0 / 2.0** | 4.0 / 2.0 (`8c`) |
| `asimdrdm` | `SQRDMLAH.8H` / `.4S` | **2.00c** | **3.5** | 28 / 14 | **3.00c** | **1.0** | 4.0 (`2c`) |
| `fcma` | `FCMLA.4S` | **2.00c** | **5.0–6.0** | 10–12 cplx | **2.00c** | **2.0** | 4.0 (`3c`) |
| `pmull` | **`PMULL (8B→8H)` / `(1D→1Q)`** | **2.00c** | **4.0** | **32 / 4** | **2.00c** | **1.0** | 4.0 (`3c`) |
| `sha3` | `EOR3.16B` / `BCAX.16B` / `RAX1.2D` | **2.00c** | **6.0** | **96 B/c** | **2.00c** | **2.0** | 4.0 / 2.0 |
| `aes` | **`AESE+AESMC` (fused pair)** | **2.00c** | **4.0 pairs/c** | **64 B/c** | **2.00c** | **2.0 pairs/c** | 3.56 (`3.3c`) |
| `sm3/sm4` | `SM3SS1.4S` / `SM4E.4S` | **2.0c / 4.0c** | **1.0 / 1.0** | 16 B/c | **2.0c / 4.0c** | **1.0 / 1.0** | Present |

### 2.4 NEON Integer, Permute, Cross-Domain Transfer, Structure Ld/St & SVE2 (`VL=16B`)

| Class | Instruction | X925 Lat | X925 Ops/c | X925 Elem/c | A725 Lat | A725 Ops/c | Oryon Prime |
|---|---|---:|---:|---:|---:|---:|---:|
| NEON-Int | `ADD`, `UMIN/UMAX`, `UHADD`, `URHADD`, `CNT` | **2.00c** | **6.0** | **96 B/c** | **2.00c** | **2.0** | 4.0 |
| NEON-Int | `MUL.4S` / `MUL.8H` | **4.00c** | **2.8** | 11 / 22 | **4.00c** | **1.0** | 4.0 (`3c`) |
| NEON-Int | `MLA.4S` / `MLA.8H` (acc-fwd) | **1.50c** | **4.0** | 16 / 32 | **1.00c** | **1.0** | 4.0 (`2c`) |
| NEON-Int | **`UMAXV.16B` / `UMINV.4S`** | **6.00c** | **2.0** | 32 B/c | **6.00c** | **0.50** | **4.0 (`2c`)** |
| NEON-Perm | **`TBL.16B` (1-reg & 2-reg)** | **2.00c** | **6.0** | **96 B/c** | **2.00c** | **2.0** | 4.0 |
| NEON-Perm | `TBL.16B` (3-reg / 4-reg) | **4.00c** | **3.0 / 2.0** | 48 / 32 B/c | **4.00c** | **1.0 / 0.67** | 1.33 |
| NEON-Perm | `TRN1`, `ZIP1`, `UZP1`, `EXT`, `DUP (V→V)` | **2.00c** | **6.0** | **96 B/c** | **2.00c** | **2.0** | 4.0 |
| NEON-Perm | `UQXTN.8B` | **4.00c** | **4.0** | 32 B/c | **4.00c** | **1.0** | 4.0 (`2c`) |
| NEON-Xfer | **`UMOV (V→W)` / `INS (W→V)` / `DUP (W→V)`** | **4.00c** | **1.0** | **1** | **4.00c** | **2.0 / 1.0** | **2.0 (`4.5c`)** |
| NEON-LdSt | `LDR Q` / `LD1[lane]` (L1) | 4.0c | **4.0 / 4.0** | **64 B/c** | 4.3c | **2.8 / 1.9** | 3.81 |
| NEON-LdSt | `LD2` / `LD3` / `LD4.16B` (L1) | — | **2.0 / 1.33 / 0.74** | **64 / 64 / 47.5 B/c** | — | **1.0 / 0.34 / 0.25** | 1.0 / 1.0 / 0.31 |
| NEON-LdSt | **`ST2` / `ST3` / `ST4.16B` (L1 — TRAPS!)** | — | **0.38 / 0.32 / 0.19** | **12 / 15 / 12 B/c** | — | **1.0 / 0.34 / 0.33** | 1.0 / 0.67 / 0.31 |
| SVE2-128 | `SVE FADD/FMLA.S/H`, `TBL`, `EOR3`, `HISTCNT` | **2.00c** | **6.0** | **24–48/c** | **2.00c** | **2.0** | 4.0 |
| SVE2-128 | `SVE UDOT.S` (16 MAC) | **1.00c** | **4.0** | **64 MAC/c** | **1.00c** | **2.0** | 4.0 (`2c`) |
| SVE2-128 | **`SVE LD1W` / `LD1B` Gather (`4×32b`/`4×8b`)** | — | **0.81** | **3.2 lanes/c** | — | **0.26** | **0.33 (2.5× slower)** |
| SVE2-128 | `SVE ST1W` Scatter / `WHILELO.S` | — | **0.28 / 2.0** | 1.1 / 8 | — | **0.25 / 1.0** | 0.48 / 1.0 |
| SVE2-BitP | **`SVE2 BEXT/BDEP/BGRP.S` (N1X-only!)** | **6.00c** | **0.50** | 2.0 | **4.50c** | **0.50** | Absent |

### 2.5 `neon-3d` Hot-Path Task-Replacement Study on N1X Silicon (Tasks B–H)

| Task | Baseline | Candidate Replacement | X925 Speedup | A725 Speedup | Accuracy / Verdict on N1X |
|---|---|---|---:|---:|---|
| **Task B** (Morton / 4px) | `Full-Shift` (`2.93c` X / `5.61c` A) | **`PMULL 8B→8H`** (`1.17c` X / `1.25c` A) vs `SVE2 BDEP` (`3.65c` X) | **`2.49×`** (`BDEP`: `0.80×`) | **`4.48×`** (`BDEP`: `1.41×`) | **`PMULL` beats N1X-only `BDEP` by 3.1×**; keep `1-reg TBL` (`3.10c`) for 4×4-tiled |
| **Task C** (2×2 Bilinear / 4px) | Engine `MUL+MLA` (`2.14c/px` L/S; `16.10c` reg-only) | **`1-reg TBL + UDOT.4S`** (`1.77c/px` L/S; `6.38c` reg-only) | **`1.21×` L/S** (`2.52×` reg-only) | **`1.24×` L/S** | **REVERTED** (see §8): `1.21×` with real load/store, `0.00%` real frame (~6% viewmodel px) |
| **Task D** (ALB+ORM+NRM Gather) | `UMOV+LDR+INS` (`10.95c` X) | **`SVE2 LD1W` Gather** (`3.63c` X / `12.17c` A) | **`3.02×`** | `0.99×` (tie) | **ADOPTED (Wave 2)** — bypasses X925's `1.0/c` `UMOV`/`INS` bottleneck! |
| **Task E1** (TAA 1/8 / 4px) | `USUBL` 10-insn (`10.93c` X) | **`UHADD+URHADD` 3-insn** (`5.44c` X / `6.05c` A) | **`2.01×`** | **`1.98×`** | **ADOPTED** — 0/255 bit-exact across all 65,536 byte pairs |
| **Task E2** (ACES+Gamma / 8px) | `FP32 FDIV` (`57.53c` X) | **`FP16 0-NR`** (`23.09c`) / **`FP16 1-NR`** (`31.42c`) | **`2.49×` / `1.83×`** | **`2.15×` / `1.86×`** | `RPRES=0`: `0-NR` `max_err=2/255` (`52.4 dB` PSNR), `1-NR` `1/255` (`94.6%` exact) |
| **Task F** (XRGB Unpack / 16px) | `USHR+AND` (`3.08c` X) | **`1-reg TBL.16B`** (`0.90c` X) vs `LD4.16B` (`1.22c` X) | **`3.44×`** (`LD4`: `2.53×`) | **`5.03×`** (`LD4`: `2.49×`) | **ADOPTED** — `1-reg TBL` wins; `ST4` (`0.19/c`) is a trap! |
| **Task G** (Recip / Rsqrt tp) | `FDIV` (`3.56c`) / `FSQRT+FDIV` (`7.18c`) | **`FRECPE-1NR`** (`0.69c`) / **`FRSQRTE-1NR`** (`0.86c`) | **`5.15×` / `8.35×`** | **`1.75×` / `3.21×`** | **ADOPTED (Wave 1)** — opposite of Oryon (`FDIV` was faster there!) |
| **Task H** (Film Grain / 16B) | `Wang hash` (`17.53c` X) | **`AESE+AESMC`** (`0.45c` 1-rd / `1.79c` 2-rd) | **`38.6×` / `9.80×`** | **`35.7×` / `8.91×`** | **ADOPTED** — 2-round full 128-bit cryptographic avalanche |

---

## 3. Cache, TLB, ROB Window & Streaming Bandwidth

### 3.1 Pointer-Chasing Latency Ladder (64B Sattolo Cycle, ns / cycles)

| Working Set | X925 C0 (`8M L3`) | X925 C1 (`16M L3`) | A725 C0 (`8M L3`) | Dominant Tier |
|---|---:|---:|---:|---|
| `4–64 KiB` | `1.16–1.19 ns` (`4.2–4.3c`) | `1.08–1.28 ns` (`3.9–4.6c`) | `1.52–1.64 ns` (`4.2–4.6c`) | **L1d (64 KiB)** |
| `128–512 KiB` | `1.43–2.12 ns` (`5.2–7.7c`) | `1.59–1.94 ns` (`5.7–7.0c`) | `3.51–3.93 ns` (`9.8–11.0c`) | **X925 Fast L2 / A725 512K L2** |
| `1–2 MiB` | `4.49–5.40 ns` (`16.2–19.5c`) | `4.49–5.16 ns` (`16.2–18.6c`) | `5.00–5.95 ns` (`14.0–16.7c`) | **X925 2M L2 / A725 L3** |
| `4–8 MiB` | `7.06–7.31 ns` (`25.5–26.4c`) | `6.66–9.26 ns` | `6.42–8.50 ns` (`18.0–23.8c`) | **Shared Cluster L3 (8M)** |
| `12–16 MiB` | `7.92–9.42 ns` (`28.6–34.0c`) | **`7.22–8.08 ns` (`26.1–29.2c`)** | `18.47–45.37 ns` (`52–127c`) | **Cluster 1 16M L3 Advantage!** |
| `48–256 MiB` | `139.5–143.3 ns` (`504–517c`) | `131.7–145.8 ns` (`475–526c`) | `140.6–180.8 ns` (`394–506c`) | **Unified LPDDR5X DRAM** |

### 3.2 Streaming Bandwidth (Single-Core & Multi-Core Aggregate)

| Scope / Level | Read (`LDP Q`) | Store (`STP Q`) | Non-Temp (`STNP Q`) | Hardware Zero (`DC ZVA`) |
|---|---:|---:|---:|---:|
| **X925 L1d (`32 KiB`)** | **`183.6 GB/s`** (`50.9 B/c`) | `112.3 GB/s` | `113.0 GB/s` | **`210.5 GB/s`** |
| **X925 L2 (`512 KiB`)** | `117.7 GB/s` (`32.6 B/c`) | `110.3 GB/s` | `111.8 GB/s` | **`187.9 GB/s`** |
| **X925 L3 (`8 MiB`)** | `61.4 GB/s` (`17.0 B/c`) | `94.0 GB/s` | `81.5 GB/s` | `71.6 GB/s` |
| **X925 DRAM (`64 MiB`)** | `26.3 GB/s` (`7.3 B/c`) | `40.2 GB/s` | **`51.9 GB/s`** | `47.3 GB/s` |
| **A725 L1d (`32 KiB`)** | `85.8 GB/s` (`30.7 B/c`) | `85.2 GB/s` | `86.0 GB/s` | `168.8 GB/s` |
| **A725 L2 (`512 KiB`)** | `55.5 GB/s` (`19.8 B/c`) | `86.2 GB/s` | `85.1 GB/s` | `168.9 GB/s` |
| **Aggregate DRAM (`1T X925`)** | `20.6 GB/s` | — | — | — |
| **Aggregate DRAM (`5T X925 C0`)** | `43.2 GB/s` | — | — | — |
| **Aggregate DRAM (`10T C0: 5A+5X`)** | `49.2 GB/s` *(1-cluster cap)* | — | — | — |
| **Aggregate DRAM (`10T X925 C0+C1`)** | **`88.5 GB/s`** | — | — | — |
| **Aggregate DRAM (`10T A725 C0+C1`)** | **`89.5 GB/s`** | — | — | — |
| **Aggregate DRAM (`20T All Cores`)** | **`91.7 GB/s`** *(dual-cluster peak)* | — | — | — |

---

## 4. Full 20 × 20 Inter-Core / Inter-Cluster Cache-Line Bounce Matrix (ns/hop)

| Domain | Average Hop Latency | Pair Count | Architectural Meaning |
|---|---:|---:|---|
| **Intra-Cluster X925 ↔ X925** | **`71.57 ns`** *(min `57.3 ns`)* | 20 pairs | Fast shared-DSU snoop between sibling X925 cores |
| **Intra-Cluster A725 ↔ X925** | **`82.74 ns`** | 50 pairs | Cross-core-type snoop inside same 10-core DSU |
| **Intra-Cluster A725 ↔ A725** | **`109.26 ns`** | 20 pairs | Lower-clocked A725 snoop path inside same DSU |
| **Inter-Cluster C0 (`0–9`) ↔ C1 (`10–19`)** | **`220.09 ns`** *(range `186–261 ns`)* | 100 pairs | **3.08× cross-DSU / inter-cluster coherent fabric hop** |

---

## 5. Real `neon-3d` Scaling & Cluster Affinity on N1X (Windows ARM64 Native)

| Configuration (`--fx-ultra`, Shoothouse PBR + TAA + GTAO + Bloom + CAS + Jolt + Lua JIT) | FPS | Frame Time | Notes |
|---|---:|---:|---|
| `1280×720`, `-j 1` | `31 FPS` | `31.39 ms` | Single-core baseline |
| `1280×720`, `5× A725 C0 (8 MiB L3)` | `41 FPS` | `23.93 ms` | 5× efficiency cores |
| `1280×720`, `5× X925 C0 (8 MiB L3)` | `128 FPS` | `7.80 ms` | **3.12× faster than 5× A725** |
| `1280×720`, `5× X925 C1 (16 MiB L3)` | `133 FPS` | `7.51 ms` | +3.9% from 2× larger L3 |
| `1280×720`, `10× A725 (C0+C1)` | `117 FPS` | `8.51 ms` | All 10 efficiency cores |
| `1280×720`, `10T C0 (5A+5X, 8 MiB L3)` | `161 FPS` | `6.17 ms` | Cluster 0 full |
| `1280×720`, `10T C1 (5A+5X, 16 MiB L3)` | **`190 FPS`** | **`5.25 ms`** | **+18.0% faster than Cluster 0 (16 MiB L3 win!)** |
| `1280×720`, `10× X925 (C0+C1)` | **`234 FPS`** | **`4.27 ms`** | **2.00× faster than 10× A725** |
| `1280×720`, `-j 16` / `-j 17` (All Cores) | **`250–264 FPS`** | **`3.78–3.98 ms`** | Peak 720p throughput |
| `1920×1080`, `-j 18` | **`136–141 FPS`** | **`7.04–7.34 ms`** | 1080p `--fx-ultra` |
| `2560×1440`, `-j 18` | **`92 FPS`** | **`10.81 ms`** | 1440p `--fx-ultra` |
| `3840×2160`, `-j 18` | **`42–44 FPS`** | **`22.41–23.76 ms`** | Native 4K UHD CPU-only |

---

## 6. N1X-Targeted Meta-Emitter Optimization (`--target n1x` → `src/aarch64/neon3d_n1x.hex`)

Instead of maintaining a divergent fork, `scripts/emit_m1_hex.py` supports `--target oryon` (default, emitting `148,256 B` `src/aarch64/neon3d_m1_obj.hex` with zero unintended diff) and `--target n1x` (emitting `146,752 B` `src/aarch64/neon3d_n1x.hex`). Every optimization directly targets an empirically measured N1X microarchitectural property (plus shared cross-silicon wins merged from `ab28068` + `8dd4859`):

### 6.1 Before vs. After Production Results (Windows 11 ARM64 Native, `--fx-ultra`, `-j 20`)

| Scene / Resolution | Wave 0 (Oryon Hex on N1X) | Wave 8b (`20ad301`) | **Final `8dd4859` (`neon3d_n1x.hex`)** | Total Speedup | Notes |
|---|---:|---:|---:|---:|---|
| **Shoothouse `640×360`** | `514 FPS` (`1.94 ms`) | `716 FPS` (`1.39 ms`) | **`862 FPS` (`1.15 ms`)** | **`+67.7%`** | 100% L3-resident; zero-syscall `CNTVCT_EL0` |
| **Shoothouse `1280×720`** | `239 FPS` (`4.16 ms`) | `319 FPS` (`3.12 ms`) | **`362 FPS` (`2.75 ms`)** | **`+51.5%`** | `CRC32C=0xd2220338`, `288.5k` PC flamegraph |
| **Shoothouse `1600×900`** | `181 FPS` (`5.52 ms`) | `229 FPS` (`4.36 ms`) | **`244 FPS` (`4.09 ms`)** | **`+34.8%`** | Full PBR + TAA + MBlur + GTAO + Bloom + CAS + Grain |
| **Shoothouse `1920×1080`** | `141 FPS` (`7.04 ms`) | `176 FPS` (`5.65 ms`) | **`193 FPS` (`5.16 ms`)** | **`+36.9%`** | Native 1080p `--fx-ultra` CPU-only |
| **Shoothouse `2560×1440`** | `92 FPS` (`10.81 ms`) | `115 FPS` (`8.66 ms`) | **`126 FPS` (`7.92 ms`)** | **`+37.0%`** | Native QHD `--fx-ultra` CPU-only |
| **Shoothouse `3840×2160` (4K)** | `42 FPS` (`23.76 ms`) | `57 FPS` (`17.52 ms`) | **`62 FPS` (`16.06 ms`)** | **`+47.6%`** | **>60 FPS Native 4K UHD CPU-only (`-7.70 ms/frame`)!** |
| **Ferrari 458 (`240K` tris, 720p)** | — | `184 FPS` | **`205 FPS` (`4.86 ms`)** | — | SVE2 `LD1W` 512px + HDRI + baked floor |
| **Ferrari 458 (`240K` tris, 4K)** | — | `52 FPS` | **`57 FPS` (`17.39 ms`)** | — | Native 4K UHD 240K-tri showroom |
| **Soldier (`--anim`, 720p)** | — | `442 FPS` | **`503 FPS` (`1.98 ms`)** | — | Skeletal skinning + `--fx-ultra` |
| **Lua JIT + Jolt Physics (`--phys-sim 2.0`)** | `225 PTS x2` | `225 PTS x2` | **`225 PTS x2`** | Exact | `CRC32C=0xe6f97097`, zero physics divergence |

### 6.2 Wave-by-Wave Architectural Breakthroughs (Measured Phase Telemetry)

1. **Wave 1 — 20-Core Asymmetric Topology & Reciprocal Pipe (`239 → 267 FPS` 720p, `42 → 51 FPS` 4K)**:
   - Raised `MAX_THREADS` to `20`, wired real Win32 `SetThreadAffinityMask` (`sched_setaffinity` syscall `122`) into a 4-tier cluster-first pin map (`tid 0..4` → C1 X925 `16M L3`, `5..9` → C0 X925 `8M L3`, `10..14` → C1 A725, `15..19` → C0 A725), batched `ST_ITEMS_DONE` to 1 `LDADDAL` per thread per phase, replaced `clock_gettime` with 2-instruction `mrs x0, cntvct_el0; ret` (`1.000 GHz` = 1 ns/tick), and replaced `0.25/c` `FDIV.4S`/`FSQRT.4S` hot sites with `2.00/c` `FRECPE`/`FRSQRTE + 1-NR`.
2. **Wave 2 — SVE2 `LD1W`/`LD1B` Hardware Gather, 8-px V-Buffer & Bloom Stage 0 Super-Fusion (`267 → 275 FPS` 720p, `51 → 53 FPS` 4K)**:
   - Replaced scalar `umov` + `ldr` + `ins` loops across all 7 texture, floor, HDRI (direct SoA without `vtrn` transposes!), and shadow-occupancy sites with **SVE2 `LD1W`/`LD1B` gather (`0.81/c` on X925, `3.02×` faster than scalar)**.
   - Unrolled `p4_vx` into 8-pixel (`2×4`) paired `LDP/STP Q` V-Buffer rasterization (`P4_pbr` `-9.2%` on `j=5`, `-10.8%` on `j=10`).
   - Super-fused Bloom Stage 0 across Phase 5 + moving tiles of Phase 6 (`bloom0_one_tile`) — eliminating the standalone `P10_b0` pass (`374 µs` at 720p, `692 µs` at 4K) even when the pistol or camera moves (`4.8×` total Bloom speedup at 720p: `622 → 130 µs`).
3. **Wave 3 — 4-Tile Cache-Isolated Interleave & 4-Mode Heterogeneous Dispatcher (`275 → 284 FPS` 720p)**:
   - *Empirical finding*: 1-tile interleave caused 100% cache-line false sharing on `OFF_GTAO_HALF` (`32 B/row/tile` → adjacent tiles shared every 64B cache line across the `220.1 ns` C0↔C1 fabric, adding `+238 µs` at 720p and `+700 µs` at 4K). Upgrading to **4-tile blocks (`128 B` GTAO / `1 KiB` FB)** eliminated false sharing completely.
   - Added 4-mode per-phase dispatch in queue bits `[39:36]`: **5× C1 X925 only** (`P1_vtx`, `P3_shad`, 720p/1080p `P2_bin`, small Bloom), **10× X925 only** (`91.7 GB/s` 2-cluster BW with zero `3.12×` A725 stragglers on 4K `P2_bin`, `P6_mblur`, ≤1080p `P5_taa`/`P7_grade`), and **All 20 cores + Anti-A725-Tail Guard** (A725 bows out on the final 8 tiles of each cluster on `P4_pbr` and 1440p/4K `P5`/`P7`).
   - Parallelized `sample_shadow_pcf` (all 4 `OFF_SMAP` row loads issued together on X925's 4× 128b load pipes) and hoisted PBR sun RGB constants.
4. **Wave 4 — Same-Texel Single-Load 4×4 PCF Fast Path (`284 → 309 FPS` 720p, `52 → 54 FPS` 4K)**:
   - When all 4 quad lanes share integer shadow texel `(ix, iy) ∈ [3..1019]` (~60% of 720p quads, ~85% of 4K quads), load the 4×4 `OFF_SMAP` block **once** instead of 2×–4×: all-lit/all-shadowed box reject exits in 18 instructions, and penumbra edges evaluate all 4 lanes in-register with zero extra loads or `bl`/`ret` (`PSNR = 77.62 dB`).
5. **Wave 5–8 — Whole-Tile `DC ZVA` Bloom0 Clear, Dual-Light 6-Wide Lockstep, 4-Texel Bloom Upsample, `P7_grade` Hoisting & 1-`FMOV` Shadow Check (`309 → 319 FPS` 720p, `54 → 57 FPS` 4K)**:
   - Tracked whole-tile max RGB (`v15`) in 0.33 cycles inside `p5s_y`; dark tiles (`max < 222`, ~80% of screen) skip reading `ST_FB_PTR` and clear `OFF_BLOOM_0` (`32 × 256 B`) via hardware **`DC ZVA` (`210.5 GB/s`)** (`-316 µs` in 4K `P5_taa`).
   - Added dual-light 6-wide lockstep (`w5 == 15`) in `p4q_lights`, 6-wide tree reduction in `p4_zscan`, 4-texel vectorized `p10_up_x` with zero-write skip (`P10_b4` `-30%` at 4K: `501 → 339 µs`), hoisted `P7_grade` row pointers, and single-`FMOV` Same-Texel-First shadow dispatch (avoiding X925's `1.0/c` `V→GPR` bottleneck).
   - *Empirical lesson*: testing `STNP Q` inside `P4_pbr` regressed `P4_pbr` by `+251 µs` (720p) / `+334 µs` (4K) because bypassing L1/L2 broke write-combining across 3 interleaved output streams and evicted `ST_CUR_PTR`/`ST_DEPTH_PTR` from L3 before `P5_taa`. Keeping paired temporal `STP Q` inside `P4_pbr` (and `STNP Q` only on pure linear writers `P7_grade` & 4K `P5_taa` history) delivered the clean win.
6. **Wave 9 — Cross-Silicon Merged Flamegraph Wins (`ab28068` + `8dd4859`: `319 → 362 FPS` 720p, `57 → 62 FPS` 4K UHD!)**:
   - **L2-Hot Half-Res FP16 Depth Pyramid (`OFF_DEPTH_HALF = 0x59200000`)**: Populated L1d-hot in `p4_tile_done`, collapsing `P9 Tiled GTAO` from `4.67%` down to `3.00%` of 4K silicon samples.
   - **Linear-`VFADD` Running-Pointer `p4_vx8`**: Upgraded N1X's 8-pixel paired V-Buffer rasterizer to share `v17=iz_row`, `v18=diz_dx4`, `v30=diz_dy` and running pointers `x16/x17` (eliminating 6× `vfmul/vfmla` + 3× `add_reg` per 8 pixels and cutting 4K `P4 Raster` from `6.81%` down to `6.04%`).
   - **Separable 2D 3×3 `p5s_x` Min/Max** (preserving `v15` for N1X's `DC ZVA` dark-skip), **3-channel interleaved FP16 `p4q8_aces`**, **hoisted `p4q_lights` constants**, and **unified 192B zero-SP-shift `phase7_grade` stack frame** pushed Native 4K UHD past **62 FPS (`16.06 ms`)** and 720p to **362 FPS (`2.75 ms`)**!

---

## 7. Unconventional AArch64 Audio-DSP ISA Study & 4.5 KiB 16-Voice Hybrid Sound Engine

Following the exact same empirical philosophy ("use the most optimal ISA instruction regardless of what it was originally designed for"), `win32/n1x_audio_isa_probe.c` benchmarked six unconventional audio-DSP primitives on bare N1X silicon (`512`-sample `48 kHz` blocks = `10.67 ms` real-time budget):

| Audio Task (`512` samples @ `48 kHz`) | Baseline | Unconventional ISA Winner | X925 (`3.96 GHz`) | A725 (`2.67 GHz`) | Adopted Role in `emit_audio_engine.py` |
|---|---|---|---:|---:|---|
| **A. Blast / Foley Noise** | Scalar LCG (`390.3 ns`) | **`AESE + AESMC` 4-Way Crypto CTR (`8.3 ns`!)** | **`46.82×`** (`0.064 c/s`) | **`21.79×`** | P320 gunshot blast, concrete impacts, footsteps |
| **B. 8-Partial Damped Modal Osc** | `sinf()` ×8 (`8,183 ns`) | **`FCMLA` 5G Complex FMA (`383.5 ns` 4× interl.)** | **`21.34×`** (`2.96 c/s`) | **`33.74×`** | AR500 steel target dings, brass shell pings, sub-bass punch |
| **C. 16-Voice Stereo Polyphonic Mix** | Scalar FP32 (`1,076 ns`) | **`FMLA.8H` FP16 (`155.7 ns`)** *(RDM `SQRDMLAH`: `201 ns`)* | **`6.91×`** (`1.20 c/frm`) | **`4.04×`** | Simultaneous 16-voice stereo accumulation |
| **D. 8-Tap Shoothouse Room FIR** | `FMLA.4S` (`92.9 ns`) | **`FMLA.8H` (`46.0 ns`)** *(AI `TBL+SDOT`: `57.4 ns`)* | **`2.02×`** (`0.36 c/s`) | **`2.34×`** | Indoor concrete early reflections & lowpass |
| **E. Soft-Clip Limiter + Stereo Pack** | `FDIV.4S` (`271.0 ns`) | **`FABS.8H + FRECPE.8H + FCVTZS.8H + ZIP1/2.8H` (`72.6 ns`)** | **`3.73×`** (`0.56 c/frm`) | **`1.06×`** | Branchless `x/(1+|x|)` limiter + `int16` L/R interleave |
| **F. Fractional Pitch Resampling** | Scalar linear (`393.2 ns`) | **`SVE2 LD1SH` Gather + FMLA (`163.6 ns`)** | **`2.40×`** (`1.26 c/s`) | **`1.51×`** | Pitch-shifted PCM sample resampling |

- **Implemented in `scripts/emit_audio_engine.py` (`~4.5 KiB` in both `neon3d_m1_obj.hex` (`103,864 B`) and `neon3d_n1x.hex` (`113,816 B` in Wave 11 / `129,536 B` Win64 pure-PE)):**
  - **Hybrid Studio WAV + Looping Stereo BGM + Spatialized Ambience + Lua 3D Shell Casing Physics + Zero-Asset Procedural 16-Voice Engine:** Plays `14` ElevenLabs studio shoothouse clips in `assets/audio/` — looping stereo tactical BG music (`bgm_tactical.wav`, overridable via `--bgm <file.wav>`), looping stereo concrete warehouse room tone (`ambience.wav`), periodic AES-entropy-scheduled spatialized ambient room accents (`ambient_metal.wav`, `ambient_distant.wav`), and `10` interactive action SFX (gunshot, slide clack, Lua-simulated 3D bouncing brass shells via lock-free SPSC `audio.play_3d`, AR500 steel target + `+2/+4` semitone Combo x2/x3+, crate impact, 3-stage reload mag-out/mag-in/rack, alternating footsteps & jump landing) — accelerated with AArch64 **`LD2.8H`** stereo de-interleaving loads, **`SCVTF.8H` + `FMLA.8H`** 1:1 bulk mixing, and a `48.16` fixed-point linear resampler, while seamlessly falling back to zero-asset **`AESE+AESMC` + `FCMLA.4S`** procedural synthesis (`--proc-only`).
  - Both looping stereo tracks (`SFX_AMBIENCE` & `SFX_BGM`) are protected from round-robin voice stealing, mixed with `64 KiB` stereo concrete-warehouse early-reflection reverb and `FRECPE.8H` hyperbolic soft-clipper.
  - **Measured Full 16-Voice Polyphonic Showcase (`--audio-demo`, `3.80s` @ `48 kHz` stereo):**
    - **ElevenLabs 14-Clip (BGM + Ambience + Ambient FX + Action SFX):** **`0.52 ms` total (`1.46 µs` per `10.67 ms` block = `7,306×` faster than real time / `0.014%` of 1 core)**, peak `20,160 / 32,767` (`61.5%`, zero clipping), RMS `4,525.0`.
    - **Zero-Asset Procedural Fallback (`--proc-only`, `AESE+FCMLA`):** **`0.79 ms` total (`2.21 µs` / block = `4,826×` realtime / `0.021%` of 1 core)**, peak `22,688 / 32,767` (`69.2%`), RMS `2,965.4`.
  - Live speaker playback runs on Linux (PulseAudio wire protocol over `AF_UNIX`, `devlog.md` §62) and on **Windows 11 ARM64** (`win32/neon3d_win32.c` `winmm waveOut`, `4 × 512` frames, `TIME_CRITICAL` thread, `--bgm <wav>`, `--no-bgm`, `--no-ambience`, zero overhead in `--bench`); Linux ALSA/PipeWire output is not yet wired.


---

## 8. Cross-Domain Exotic Instruction-Abuse Study (v2, Plain-C Verified + Load/Store) & Pure-`.hex` PE32+

Measured directly on pinned **Cortex-X925 (`cpu15`, `3.79 GHz`)** and **Cortex-A725 (`cpu0`, `2.62 GHz`)** with **7 repeated trials (median)**, equal unrolling, real L1d load→compute→store buffers, `USMMLA` (replacing sign-wrapping `SMMLA`), and full verification against plain C ([`win32/n1x_exotic_isa_probe.c`](../win32/n1x_exotic_isa_probe.c)):

| Cross-Domain Trick | Original Domain | Plain-C Verify | X925 (load+store) | A725 (load+store) | Honest Verdict |
|---|---|---|---:|---:|---|
| **`PMULL.1Q(x, ~0)`** | AES-GCM GHASH | **EXACT** | **`0.52c`** (`4.18×` vs C / `2.89×` vs NEON) | **`1.01c`** (`3.71×` vs C / `3.67×` vs NEON) | Real bit-exact 1-insn win |
| **`PMULL.8H(x, x)`** | AES-GCM GHASH | **EXACT** | **`0.159c/px`** (`3.43×` vs ShMask / `3.07×` vs `BDEP`) | **`0.317c/px`** (`4.29×` vs ShMask / `1.91×` vs `BDEP`) | Real win; beats `SVE2 BDEP` |
| **`USDOT.4S` (AoS 3×3 Mat)** | INT8 AI | **EXACT (`max=0`)** | **`0.713c/px`** (`2.56×` vs C / `1.92×` vs FP16) | **`1.991c/px`** (`2.18×` vs C / `1.82×` vs FP16) | Real AoS color-matrix winner |
| **`USMMLA` (`u8 × s8` Mat)** | INT8 AI (`I8MM`) | **EXACT (`max=0`)** | **`1.177c/px`** (`1.55×` vs C / `1.16×` vs FP16) | **`3.032c/px`** (`1.43×` vs C / `1.19×` vs FP16) | Safe `u8` fix for `SMMLA`; `USDOT` faster at 4 px/iter |
| **`UDOT.4S` (2×2 Bilinear)** | INT8 AI | **EXACT (`0.0`)** | **`1.767c/px`** (`1.21×` vs engine `MUL+MLA`) | **`4.011c/px`** (`1.24×` vs engine `MUL+MLA`) | `0.00%` on real frame (only ~6% viewmodel px) → reverted |
| **`2-Reg TBL.16B` (32-LUT)** | Byte permute | **EXACT** | **`0.078c/px` (`12.7 px/c`)** | **`0.102c/px` (`9.8 px/c`)** | Genuine parallel 5-bit curve LUT |
| **FP16 Int `(bits>>1)+0x1DE4`** | Int shift+add | `max=0.0292` (10× worse) | `0.135c` (`1.11×` vs engine `FRSQRTE+FMUL`, `7.21×` vs `FSQRT`) | `0.316c` (`1.58×` vs `FRSQRTE+FMUL`, `3.15×` vs `FSQRT`) | **Reverted:** 10× error for `0.00%` frame gain |
| **FP32 `SQDMULH+ADD` sRGB** | Q31 DSP | **`36.7 dB`** vs `32.5 dB` | `0.270c` (`0.95×` vs engine `FRSQRTE+FMUL`, `3.61×` vs `FSQRT`) | `0.408c` (`1.45×` vs `FRSQRTE+FMUL`, `2.44×` vs `FSQRT`) | Better sRGB curve, slight X925 loss vs `FRSQRTE+FMUL` |
| **Chained 1r `AESE+AESMC`** | AES-128 crypto | 128b PRNG | `1.91c` (**`0.85×` SLOWER** vs engine `4×INS+2r AES` `1.63c`) | `1.96c` (`1.75×` vs `3.42c`) | **Reverted:** loop-carried chain hurts X925 (`-1.2%` frame) |
| **`BFMMLA` (`Mat4 × Vec4`)** | BF16 AI | `max=0.0099` | `1.056c/vtx` (**`0.86×` SLOWER** vs FP32 `FMLA` `0.910c`) | `2.644c/vtx` (**`0.85×` SLOWER** vs FP32 `2.243c`) | **Trap:** `BFCVTN` + `TRN` overhead loses with real load/store |
| **`SHA3 EOR3 / BCAX`** | SHA-3 Keccak | **EXACT** | `1.05×` / `1.01×` | `1.00×` / `0.98×` | **No win** once real 3-input loads + store are included |
| **Int `0x7EF311C3-bits` `1/x`** | Int subtract | `rel=0.0017` | `0.255c` (`0.99×` vs `FRECPE` `0.253c`) | `0.518c` (`0.96×` vs `FRECPE` `0.498c`) | **No win** vs hardware `FRECPE` |

- **Pure-`.hex` Windows 11 ARM64 PE32+ Executable (`scripts/emit_win32_pe.py` → `build/neon3d_n1x.exe` & `src/aarch64/neon3d_n1x_pe.hex`, `119,808 B` / `117.0 KiB`):** Eliminates Clang/C on Windows completely (`0` instructions writing GPR `x18` TEB verified automatically across `.text`, worker `TEB.StackBase`/`StackLimit` sync, pure-AArch64 VEH crash logger, Per-Monitor V2 DPI, Raw Input, and `winmm waveOut` audio). Interleaved & ABBA-alternated real-frame tests (`600` frames/cfg) confirmed all 4 Wave 10 exotic candidates were neutral or slightly slower (`0.00%` at 4K `16.43 ms`, `-0.4%` to `-3.5%` at 720p/1080p) vs the already-optimized engine, so all 4 were reverted — shipping **`372–382 FPS` (`2.61–2.68 ms`)** @ 720p, **`197 FPS` (`5.05 ms`)** @ 1080p, and **`60–61 FPS` (`16.43 ms`)** @ 4K UHD.


---

## 9. Wave 11: Specialized 8-Wide FP16 Shaders, Barrier / `WFE` / A725 Audits & Real-Silicon Superoptimizer

### 9.1 `WFE` / `WFET` Idle Wakeup & Clock Probe (`win32/n1x_wfet_probe.c`, Pinned X925 `cpu15` Signaler)

| Target Worker Core | `YIELD` p50 Wake | `WFE+SEV` p50 Wake | `WFE` / `WFET` p99 Tail | Synthetic X925 Clock Boost (`150 ms`) | Real-Frame ABBA (`SH-720p` / `SH-4K` / `FER-720p`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **C1 X925 (same cluster)** | `64 ns` | `80 ns` | `< 1 µs` | `+151 MHz` (5 active: `3.790→3.941 GHz`) | `WFE`: `-0.73% / -2.47% / -2.67%` → **REVERTED** |
| **C0 X925 (cross cluster)** | `192 ns` | `208 ns` | `< 2 µs` | `+247 MHz` (10 active: `3.739→3.986 GHz`) | `WFET`: `-4.01% / -1.79% / -2.26%` → **REVERTED** |
| **C1 A725 (same cluster)** | `64 ns` | `128 ns` | **`307,120 ns` (`307 µs`!)** | — | Microsecond barriers cannot bank DVFS boost; `307 µs` A725 wake tail hurts frame time |
| **C0 A725 (cross cluster)** | `208 ns` | `272 ns` | `< 3 µs` | — | Keep `YIELD` spin for mid-frame waits |

### 9.2 Real-Silicon Micro-Superoptimizer (`scripts/n1x_superopt.py`, 7 Trials, Real L1d Load→Compute→Store)

| Kernel Candidate | X925 (`cpu15`, `3.594 GHz`) | A725 (`cpu0`, `2.644 GHz`) | Accuracy / Proof | Real-Frame / Silicon Verdict |
| :--- | ---: | ---: | :--- | :--- |
| **`3ch_emitter_cur` (baseline 3-ch ACES)** | `12.13 cyc/8px` (`1.00×`) | `34.13 cyc/8px` (`1.00×`) | Reference | Existing 3-ch FP16 `p4q8_aces` |
| **`3ch_sched_r0..r3` (pure topo reordering)** | `11.75–11.91 cyc` (`1.02–1.03×`) | `33.2–34.0 cyc` (`1.01×`) | Bit-exact | X925's 768-entry ROB absorbs almost all local scheduling |
| **`6ch_16px_par255` (6-ch Even+Odd + par `*255`)** | **`11.00 cyc/8px` (`1.10×`!)** | `31.9 cyc/8px` (`1.07×`) | `50.86 dB` (`max=1`) | **KEPT in `p16_aces`:** **`+0.94%` 4K** (`14.94→14.80 ms`), `60.86 dB` full-frame |
| **`3ch_fsqrt` (`FSQRT.8H` gamma)** | `22.03 cyc/8px` (`0.55×`) | **`26.25 cyc/8px` (`1.30×`!)** | Exact FP16 sqrt | **Opposite silicon winner!** Offloads A725's 2 NEON pipes to dedicated sqrt unit |
| **`3ch_fdiv_fsqrt` (`FDIV.8H + FSQRT.8H`)** | `43.60 cyc/8px` (`0.28×`) | `46.8 cyc/8px` (`0.73×`) | Exact FP16 | Severe `0.13/c` `FDIV.8H` trap |
| **`taa_uhadd_2x` (TAA 1/8 blend)** | **`0.78 cyc/16B` (`3.10×`)** | **`3.37×`** | **`0/65536` proved** | Exhaustively verified bit-exact integer TAA blend |

### 9.3 Wave 11 Controlled ABBA Summary & Final Pure-`.hex` PE32+ Numbers (`129,536 B` / `126.5 KiB`)
- **KEPT — Specialized 8-Wide FP16 Shaders (`p4q16_fps_fp16` + `p4q8_proc_fp16` + `p4q_lights_8h` w/ Scaled-64× GGX & FP32 unit `H`) + Superoptimized `6ch_16px_par255` ACES:** Won **25/25** ABBA rounds (`SH-720p +5.11%`, `SH-1080p +8.38%`, **`SH-4K +11.44%` / `-1.91 ms` + `+0.94%` superopt**, `FER-720p +2.97%`, `FER-4K +3.65%`; `40.0 dB` Shoothouse, `36.7 dB` glossy Ferrari, `999.00 dB` Soldier). Also caught & fixed a pre-existing `IS_N1X` `p4q_lights` dual-light lockstep bug clobbering hoisted `v23/v24/v29`.
- **REJECTED & REVERTED:** `P4→P5` 3×3 tile DAG (`-1.1%` to `-5.7%` from `18,360` cross-cluster `LDADDAL`s + lost `FLAG_INTERLEAVE4` L3 locality), static-TID single-barrier Bloom S1..S4 (`-2.3%` to `-18.0%` from Windows OS preemption stalls), `WFE`/`WFET` idle sleep (`-0.7%` to `-4.0%`), and A725 `tid >= 10` scalar gather split (`-2.09%` 4K due to 16× scalar ROB pressure on A725's 224-entry ROB).
- **Final Verified N1X Pure-`.hex` PE32+ (`build/neon3d_n1x.exe`, `129,536 B` / `126.5 KiB`, `src/aarch64/neon3d_n1x.hex` `113,816 B`, `--fx-ultra -j 20`):**
  - **Shoothouse:** **360p `912 FPS`** (`1.09 ms`) · **720p `393 FPS`** (`2.54 ms`) · **900p `273 FPS`** (`3.65 ms`) · **1080p `211 FPS`** (`4.73 ms`) · **1440p `140 FPS`** (`7.13 ms`) · **4K UHD `67 FPS`** (`14.73 ms`, peak **`72.5 FPS`**).
  - **Secondary:** Ferrari 458 **`212 FPS`** 720p / **`57 FPS`** 4K · Vanguard Soldier **`550 FPS`** 720p · `--phys-sim 2.0 --ppm` **`225 PTS x2`** · `-j 1` `CRC32C=0x436f4d27` · Linux Oryon `build/neon3d_m1_obj` untouched at `103,864 B` (`sha256:0c6a4937e38b...`).
