# Qualcomm Oryon (18-Core) — Complete AArch64 ISA Matrix & `neon-3d` Hot-Path Replacement Study

> **Host Silicon:** 18-core Qualcomm Oryon (`Implementer=0x51`, `Part=0x002`, `Rev=0x1`), Linux AArch64 (`7.3.6`, GCC 16.1.1)
> **Topology:** Cluster 0 = **6× Perf** (`cpu0–5`, `Var=0x2`, max `3.61 GHz`); Cluster 1 = **6× Prime** (`cpu6–11`, `Var=0x1`, max `4.45 GHz`); Cluster 2 = **6× Prime** (`cpu12–17`, `Var=0x1`, max `4.45 GHz`)
> **Measurement Method:** All cycle counts measured directly via Linux hardware PMU (`perf_event_open(PERF_COUNT_HW_CPU_CYCLES, exclude_kernel=1)`), immune to `schedutil` DVFS and immune to Oryon's immediate-`ADD` rename folding (`0.89 c/op` on Prime, `0.75 c/op` on Perf!). Wall-clock bandwidth measured simultaneously via `CLOCK_MONOTONIC_RAW`. Every single test pinned via `sched_setaffinity` to **Prime (`cpu6`)** and **Perf (`cpu0`)**; all 58 newly recommended AArch64 hex encodings machine-verified against `as` + `objdump -d`.

---

## Executive Summary — Top Discoveries for `neon-3d`

1. **Zero ISA Asymmetry, Massive Microarchitectural Asymmetry (Prime vs Perf):**
   Every EL0-readable ID register and all 54 `HWCAP`/`HWCAP2` flags are **100% identical** across all 18 cores (`cpu0`, `cpu6`, `cpu12`). However, **Prime (`cpu6–17`) has 2× the SIMD/FP, MUL, and L1d load width of Perf (`cpu0–5`)**:
   - **Prime:** 6× ALU, 2× MUL, **4× 128-bit NEON/FP/SVE2 pipes** (`16 FP32/c`, `32 FP16/c`), **4× 128-bit L1 load pipes (`60.9 B/c`)**, 2× 128-bit store pipes (`32.0 B/c`), **~256 KiB L1d (`3.0–3.3c`)**.
   - **Perf:** 4× ALU, 1× MUL, **2× 128-bit NEON/FP/SVE2 pipes** (`8 FP32/c`, `16 FP16/c`), **2× 128-bit L1 load pipes (`31.7 B/c`)**, 2× 128-bit store pipes (`31.7 B/c`), **64 KiB L1d (`3.0c`)**.
   - **Shared/Identical on both:** 1× FP div/sqrt/rcp-est pipe (`FDIV.4S`: `8c` lat / `1.0/c`; `FSQRT.4S`: `10c` lat / `0.5/c`; `FRECPE/FRSQRTE`: `3c` lat / `1.0/c`).

2. **8 Immediate High-ROI Wins for `neon-3d` (All Empirically Verified):**
   - **8-Wide FP16 (`.8H`) Post-FX, ACES, GTAO & Bloom:** Exact **2.00×–2.07×** speedup on ACES+Gamma (`max_err = 1/255`), Phase 7 Grading (`2.01×–2.14×`), and GTAO (`1.99×–2.00×`), plus **1.63×** speedup & **half RAM bandwidth** on `RGBA16F` Kawase Bloom!
   - **Bit-Exact 3-Instruction TAA 1/8 Blend (`UHADD` + `UHADD` + `URHADD`):** Exhaustively verified across all 65,536 `(cur, hist)` byte pairs: `URHADD(h, UHADD(h, UHADD(c, h)))` has **0/255 max error and +0.000 bias** vs `h + ((c-h+4)>>3)` — replacing 10 widening/narrowing instructions + 4 temp regs with 3 instructions (**1.21×–1.24×** full TAA speedup!).
   - **`DC ZVA` (64B Hardware Zero-Line):** **1.99×–2.21×** faster on 720p `3.52 MiB` FB/Z-Buffer clears (`216.5 GB/s` single-core!), **3.01×** faster in DRAM (`156 GB/s`), and **1.14×** faster even on L1d-hot `32 KiB` tile clears on Prime!
   - **Oryon `FDIV.4S` vs `v_rcp` (`FRECPE+FRECPS+FMUL`) Bombshell:** On Oryon, `FDIV.4S` is **8.00c latency, 1.00 op/cyc, 0 ULP (24-bit exact)** — **strictly faster AND more accurate** than 1-NR `FRECPE+FRECPS+FMUL` (**11.00c latency**, `1.03 c/4` Prime, **`2.00 c/4` Perf**, 3 ULP)! Meanwhile, **0-NR `FRECPE` (`FPCR.AH=1`)** is **3.00c latency** with **11.7-bit accuracy** (`0/255` error on 99.53% of ACES HDR inputs, max `1/255`), and **`FRSQRTE+1-NR` (`AH=1`)** remains **2.59× faster** than `FSQRT+FDIV`!
   - **4-Pixel Quad-PCF + FP16 Shadow Map:** **1.87×** faster in FP32 (`EXT`-shifted 1.5 loads/px) and **2.29×** faster + half RAM (`2 MiB → 1 MiB`) with an FP16 shadow map (`0.75` loads/px)!
   - **1-Round `AESE+AESMC` Per-Pixel Film Grain PRNG:** **1.44×** faster than the current Wang hash (`2.04` vs `2.94 c/4px`) with cryptographic avalanche quality!
   - **`UDOT.4S` 4-Tap Bilinear Texture Filter:** **1.36×** faster on Prime (`1.23×` on Perf) with `max_sRGB_err = 1/255` (`0.0078` linear).
   - **`STNP Q` Non-Temporal Framebuffer/History Stores:** **1.25×** faster combined FB-write + L2-hot texture re-read (`1.81×` faster raw DRAM write bandwidth: `93.8` vs `51.9 GB/s`).

3. **Critical Traps Avoided (Empirically Proven Slower on Oryon):**
   - **`LD4.16B` / `ST4.16B` Structure Load/Store:** **SLOW on Oryon** (`3.19 c/op` on Prime = `20 B/c`, `4.94 c/op` on Perf = `13 B/c`!). Replacing current `USHR/AND` unpack or `SHL/ORR` pack with `LD4/ST4` is **0.86×–0.90× (slower!)**; instead, **1-reg `TBL.16B`** (`2.00c` lat, `4.00/c`!) gives **1.21×** faster unpack and **1.17×** faster single-pixel `aces_srgb_pack_neon` pack!
   - **3-reg / 4-reg `TBL.16B`:** **3× slower** (`4.06c` lat, `1.33/c` Prime) than 1-reg / 2-reg `TBL.16B` (`2.00c` lat, `4.00/c` Prime).
   - **Streaming SVE (`SM=1`, 512-bit) for Per-Pixel Shaders on Prime:** Runs at `1.0 op/cyc` (`16 FP32/c`, `32 FP16/c`, higher `4.07c` FMA latency, `64.7c` `SMSTART+SMSTOP` round-trip) — **slower (`0.64×`) than Prime's own 4-pipe NEON** (`1.34` vs `2.09 c/px` FP32, `0.66` vs `1.04 c/px` FP16)! Reserve **SME** strictly for **16×16 `ZA` outer-product matrices (`FMOPA` = 128–256 FMA/c, `SMOPA` = 1024 MAC/c)**, NOT general pixel shading!
   - **SVE2 `LD1W` Gather / `ST1W` Scatter:** `3.04 c/op` on Prime (`1.3 lanes/c`), `4.03 c/op` on Perf (`1.0 lane/c`) — slower than scalar/NEON `LDR` + `INS`/`LD1[lane]`.

---

## 1. Complete CPU Hardware & Extension Surface Area

### 1.1 Cluster Topology & Empirically Measured Cache Hierarchy

> Sysfs on this Qualcomm kernel omits cache `size` entries; sizes and latencies below were measured directly via Sattolo random-cycle 64B-stride pointer chasing (`PMU` exact cycles).

| Property | Cluster 0 — **Perf (`cpu0–5`)** | Cluster 1 — **Prime (`cpu6–11`)** | Cluster 2 — **Prime (`cpu12–17`)** |
|---|---|---|---|
| `MIDR_EL1` | `0x512f0021` (`Var=0x2`) | `0x511f0021` (`Var=0x1`) | `0x511f0021` (`Var=0x1`) |
| Max / Min Frequency | `3.6096 GHz` / `0.355 GHz` | `4.4544 GHz` / `0.355 GHz` | `4.4544 GHz` / `0.355 GHz` |
| L1d Cache Line / `DC ZVA` Block | `64 B` / `64 B` (`DZP=0`) | `64 B` / `64 B` (`DZP=0`) | `64 B` / `64 B` (`DZP=0`) |
| L1d Effective Size & Hit Latency | **64 KiB** (`3.00c` @ 16K, `3.16c` @ 64K, `17.2c` @ 128K) | **~256 KiB** (`3.00c` @ 64K, `3.34c` @ 128K, `3.26c` @ 256K) | **~256 KiB** (identical) |
| Shared L2 Cluster Size & Latency | Shared `cpu0–5` (~8–12 MiB; `23.1c` @ 1M, `29.0c` @ 4M, `52.5c` @ 8M) | Shared `cpu6–11` (~4–6 MiB; `18.3c` @ 1M, `30.2c` @ 4M, `303c` @ 8M) | Shared `cpu12–17` (identical) |
| DRAM Pointer-Chase Latency (64 MiB) | `521.9 cycles` | `680.3 cycles` | `~680 cycles` |
| Integer ALU / MUL Pipes | `4× ALU`, `1× MUL` | **`6× ALU`, `2× MUL`** | **`6× ALU`, `2× MUL`** |
| 128-bit NEON / FP / SVE2 Pipes | `2× 128-bit` (`8 FP32/c`, `16 FP16/c`) | **`4× 128-bit`** (`16 FP32/c`, `32 FP16/c`) | **`4× 128-bit`** (`16 FP32/c`, `32 FP16/c`) |
| L1d Load / Store Bandwidth | `31.7 B/c` load / `31.7 B/c` store | **`60.9 B/c` load** / `32.0 B/c` store | **`60.9 B/c` load** / `32.0 B/c` store |
| SVE2 `VL` / SME `SVL` | `16 B` (128b) / `64 B` (512b) | `16 B` (128b) / `64 B` (512b) | `16 B` (128b) / `64 B` (512b) |
| SME `FMOPA` FP32 Rate | `0.23 op/c` (`58.9 FMA/c`) | **`0.49 op/c` (`126.5 FMA/c`)** | **`0.49 op/c` (`126.5 FMA/c`)** |

> **Note for `neon-3d`:** Because Prime L1d holds **256 KiB** at `3.26c`, an entire 256×256 4×4-Morton RGBA8 texture (`256 KiB`) or `tile_z + tile_vbuf` (`32 KiB` × 8) stays **100% L1d-resident** on Prime cores!

### 1.2 EL0 System & ID Registers (Identical Across `cpu0`, `cpu6`, `cpu12` Except `MIDR_EL1`)

| Register | Value (Hex) | Key Decoded Fields & Architectural Significance |
|---|---|---|
| `MIDR_EL1` | `0x512f0021` (Perf) / `0x511f0021` (Prime) | Qualcomm (`0x51`), Part `0x002` (Oryon), Rev `1`, Variant `2` (Perf) / `1` (Prime) |
| `REVIDR_EL1` | `0x0000000000000000` | No implementation-defined revision overrides |
| `CTR_EL0` | `0x00000004b444c004` | `IminLine=64B`, `DminLine=64B`, `ERG=64B`, `CWG=64B`, `DIC=1`, `IDC=1` (coherent I/D cache!) |
| `DCZID_EL0` | `0x0000000000000004` | `DZP=0` (**EL0 `DC ZVA` permitted**), `BS=4` → **64-byte zero block** |
| `CNTFRQ_EL0` | `0x000000000124f800` | `19,200,000 Hz` (`19.200 MHz` architectural timer, `52.08 ns/tick`) |
| `ID_AA64ISAR0_EL1` | `0x1021111110212120` | `AES=2` (+PMULL128), `SHA1=1`, `SHA2=2` (+SHA512), `CRC32=1`, `Atomic=2` (LSE), `RDM=1`, `SHA3=1` (`EOR3`/`BCAX`/`RAX1`), `SM3=1`, `SM4=1`, `DP=1` (`UDOT`/`SDOT`), `FHM=1` (`FMLAL`), `TS=2` (`FLAGM2`), `RNDR=1` |
| `ID_AA64ISAR1_EL1` | `0x0010101100311002` | `DPB=2` (`DC CVADP`), `JSCVT=1`, `FCMA=1`, `LRCPC=3` (`FEAT_LRCPC3`: `LDAPR`/`LDAPUR`/`LDIAPP`), `FRINTTS=1` (`FRINT32Z`/`64Z`), `SB=1`, `BF16=1`, `I8MM=1` (`USDOT`/`UMMLA`/`SMMLA`) |
| `ID_AA64ISAR2_EL1` | `0x0000000000000012` | `WFxT=2` (`WFET`/`WFIT`), `RPRES=1` (**12-bit `FRECPE`/`FRSQRTE` when `FPCR.AH=1`**); **Absent (`0`):** `MOPS`, `CSSC`, `BC`, `LUT`, `RPRFM` |
| `ID_AA64ISAR3_EL1` | `0x0000000000000000` | No ARMv9.4+ ISAR3 extensions (`FAMINMAX=0`, `CPA=0`, `FPRCVT=0`) |
| `ID_AA64PFR0_EL1` | `0x0001000100110011` | `FP=1` (FP16 scalar), `AdvSIMD=1` (FP16 NEON `.8H`), `SVE=1`, `DIT=1` |
| `ID_AA64PFR1_EL1` | `0x0000000001000021` | `BT=1` (BTI), `SSBS=2`, `SME=1`, `MTE=0` |
| `ID_AA64MMFR0_EL1` | `0x20000111ff000000` | `ECV=2` (self-sync `CNTVCT`), `TGran4/16/64` |
| `ID_AA64MMFR1_EL1` | `0x0000100000000000` | **`AFP=1`** (`FEAT_AFP` — enables `FPCR.AH`, `FPCR.FIZ`, `FPCR.NEP`) |
| `ID_AA64MMFR2_EL1` | `0x0000000100000000` | `AT=1` (`USCAT` unaligned single-copy atomicity) |
| `ID_AA64ZFR0_EL1` | `0x0000110100100021` | `SVEver=1` (SVE2), `AES=2`, `BF16=1`, `SHA3=1`, `SM4=1`, `I8MM=1`; **Absent (`0`):** `BitPerm`, `B16B16`, `F32MM`, `F64MM` |
| `ID_AA64SMFR0_EL1` | `0x000000fd00000000` | **SME v1** (`SMEver=0`, **`FA64=0`** — NEON & SVE gathers illegal in `SM=1`!), `F32F32=1`, `B16F32=1`, `F16F32=1`, `I8I32=0xF`; **Absent:** `F64F64`, `I16I64`, `BI32I32`, `SME2` |
| `FPCR` (writable bits) | `orig=0x0`, `wr=0x3080007` | All 6 control bits writable at EL0: `FIZ` (bit 0), **`AH` (bit 1)**, `NEP` (bit 2), **`FZ16` (bit 19)**, **`FZ` (bit 24)**, `DN` (bit 25) |
| Live `SIGILL`-Guarded Probes | Verified on `cpu0,6,12` | `RDVL=16 B`, `RDSVL=64 B`, `SMSTART/SMSTOP=OK (VL=64 B)`, `WFET=OK`, `RNDR=OK`; **`CSSC=NO`**, **`MOPS=NO`**, **`LUTI2=NO`** |

### 1.3 Linux `getauxval` Hardware Capabilities

- **`AT_HWCAP = 0x000000003fffffff`** (all 30 bits 0–29 set):
  `FP`, `ASIMD`, `EVTSTRM`, `AES`, `PMULL`, `SHA1`, `SHA2`, `CRC32`, `ATOMICS`, `FPHP`, `ASIMDHP`, `CPUID`, `ASIMDRDM`, `JSCVT`, `FCMA`, `LRCPC`, `DCPOP`, `SHA3`, `SM3`, `SM4`, `ASIMDDP`, `SHA512`, `SVE`, `ASIMDFHM`, `DIT`, `USCAT`, `ILRCPC`, `FLAGM`, `SSBS`, `SB`.
- **`AT_HWCAP2 = 0x00004000bcbb73ef`** (24 bits set):
  `DCPODP` (0), `SVE2` (1), `SVEAES` (2), `SVEPMULL` (3), `SVESHA3` (5), `SVESM4` (6), `FLAGM2` (7), `FRINT` (8), `SVEI8MM` (9), `SVEBF16` (12), `I8MM` (13), `BF16` (14), `RNG` (16), `BTI` (17), `ECV` (19), `AFP` (20), `RPRES` (21), `SME` (23), `SME_I8I32` (26), `SME_F16F32` (27), `SME_B16F32` (28), `SME_F32F32` (29), `WFXT` (31), `LRCPC3` (46).
- **`AT_HWCAP3 = 0x0000000000000000`** (none).

---

## 2. Exhaustive PMU Instruction Latency & Throughput Matrix (Prime `cpu6` vs Perf `cpu0`)

> **Columns:** **Lat** = serial dependent latency in exact PMU cycles; **Ops/c** = independent throughput (instructions/cycle, measured with 12–16 independent chains); **Lanes/c** = effective element ops or MACs per cycle.

### 2.1 Scalar ALU, Bit-Ops, Atomics & Barriers

| Class | Instruction | Prime Lat | Prime Ops/c | Perf Lat | Perf Ops/c | Notes |
|---|---|---:|---:|---:|---:|---|
| Scalar | `ADD` (reg, 64b) | **1.00** | **5.84** | **1.00** | **3.84** | 6 ALU pipes (Prime) vs 4 ALU pipes (Perf) |
| Scalar | `ADD #imm` (64b) | **0.89** | **5.85** | **0.75** | **3.84** | **Oryon rename-stage immediate-add folding!** |
| Scalar | `MUL` (32b / 64b) | **3.00** | **2.00** | **3.00** | **1.00** | 2× MUL pipes on Prime vs 1× on Perf |
| Scalar | `MADD` (accum / mul-in) | **3.00** | **1.21** | **3.00** | **1.00** | 3c latency either operand |
| Scalar | `UDIV` / `SDIV` (32b & 64b) | **9.00** | **0.50** | **9.00** | **0.50** | Non-trivial operands (`999983×1000003`) |
| Scalar | `CLZ` / `RBIT` / `REV` | **1.00** | **5.85** | **1.00** | **3.84** | Full-width ALU pipes |
| Scalar | `BFI` / `UBFX` | **1.00** | **5.85** | **1.00** | **3.84** | Full-width ALU pipes |
| Scalar | `CSEL` (64b) | **1.00** | **3.61** | **1.00** | **1.92** | ~4/c Prime vs ~2/c Perf |
| CRC32 | `CRC32CB` / `CRC32CX` | **3.00** | **1.00** | **3.00** | **1.00** | 1 pipe (`8 B/c` = `35.6 GB/s` single-core `CRC32CX`) |
| Atomic | `LDADD` (relaxed, L1) | **18.23** | **0.05** | **18.49** | **0.05** | Serialized atomic unit (~18c uncontended) |
| Atomic | `LDADDAL` / `CASAL` / `SWPAL` | **18.2–18.4** | **0.05** | **18.7–18.9** | **0.05** | Same cost as relaxed LSE; avoids LL/SC livelock |
| Atomic | `LDXR` + `ADD` + `STXR` (L1) | **7.00** | **0.14** | **7.00** | **0.14** | 2.6× faster uncontended, livelocks under contention |
| Atomic | `LDR` / `LDAR` / `LDAPR` (L1) | **3.00** | **3.81** | **3.00** | **2.00** | Pointer-chase exact `3.00c` for all 3 |
| Atomic | `STLR` (L1) | **1.00** | **1.00** | **1.00** | **1.00** | 1 release-store/cycle |
| Barrier | `DMB ISH` | **2.00** | **0.50** | **2.00** | **0.50** | Cheap when no conflicting stores in flight |
| Barrier | `ISB` | **20.25** | **0.05** | **20.25** | **0.05** | Pipeline flush (~20c) |

### 2.2 FP32 Scalar & 4-Wide NEON (`.4S`)

| Class | Instruction | Prime Lat | Prime Ops/c | Prime Lane/c | Perf Lat | Perf Ops/c | Perf Lane/c |
|---|---|---:|---:|---:|---:|---:|---:|
| FP32-Sc | `FADD` (S) | **3.00** | **4.00** | 4.0 | **3.00** | **2.00** | 2.0 |
| FP32-Sc | `FMUL` (S) | **4.00** | **4.00** | 4.0 | **4.00** | **2.00** | 2.0 |
| FP32-Sc | `FMADD` (S, accum-fwd) | **3.00** | **4.00** | 4.0 | **3.00** | **2.00** | 2.0 |
| FP32-Sc | `FDIV` (S) | **8.00** | **1.00** | 1.0 | **8.00** | **1.00** | 1.0 |
| FP32-Sc | `FSQRT` (S) | **10.00** | **0.50** | 0.5 | **10.00** | **0.50** | 0.5 |
| FP32-Sc | `FCSEL` (S) | **2.00** | **2.00** | 2.0 | **2.00** | **1.00** | 1.0 |
| FP32-Sc | `FRINT32Z` (S, `FRINTTS`) | **3.00** | **4.00** | 4.0 | **3.00** | **2.00** | 2.0 |
| FP32-Sc | `FJCVTZS` (`JSCVT`) | **6.50** | **1.00** | 1.0 | **6.50** | **0.50** | 0.5 |
| NEON-F32 | `FADD.4S` | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| NEON-F32 | `FMUL.4S` | **4.00** | **4.00** | **16.0** | **4.00** | **2.00** | **8.0** |
| NEON-F32 | `FMLA.4S` (accum-fwd) | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| NEON-F32 | `FMLA.4S` (mul-in) | **4.00** | **4.00** | **16.0** | **4.00** | **2.00** | **8.0** |
| NEON-F32 | `FMAXNM.4S` | **2.00** | **4.00** | **16.0** | **2.00** | **2.00** | **8.0** |
| NEON-F32 | `FMAXV.4S` / `FADDP.4S` | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| NEON-F32 | **`FDIV.4S`** | **8.00** | **1.00** | **4.0** | **8.00** | **1.00** | **4.0** |
| NEON-F32 | **`FSQRT.4S`** | **10.00** | **0.50** | **2.0** | **10.00** | **0.50** | **2.0** |
| NEON-F32 | `FRECPE.4S` (`AH=0` & `AH=1`) | **3.00** | **1.00** | **4.0** | **3.00** | **1.00** | **4.0** |
| NEON-F32 | `FRECPS.4S` / `FRSQRTS.4S` | **4.00** | **4.00** | **16.0** | **4.00** | **2.00** | **8.0** |
| NEON-F32 | `FRSQRTE.4S` (`AH=0` & `AH=1`) | **3.00** | **1.00** | **4.0** | **3.00** | **1.00** | **4.0** |
| NEON-F32 | `FCVTZS.4S` / `SCVTF.4S` | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| NEON-F32 | `FRINTN.4S` / `FRINT32Z.4S` | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |

### 2.3 FP16 (`.8H`), Widening FP16 (`FHM`), DotProd, I8MM, BF16, RDM, FCMA, PMULL, SHA3 & AES

| Extension | Instruction | Prime Lat | Prime Ops/c | Prime Elem/c | Perf Lat | Perf Ops/c | Perf Elem/c |
|---|---|---:|---:|---:|---:|---:|---:|
| `asimdhp` | `FADD.8H` | **3.00** | **4.00** | **32.0** | **3.00** | **2.00** | **16.0** |
| `asimdhp` | `FMUL.8H` | **4.00** | **4.00** | **32.0** | **4.00** | **2.00** | **16.0** |
| `asimdhp` | `FMLA.8H` (accum-fwd) | **3.00** | **4.00** | **32.0** | **3.00** | **2.00** | **16.0** |
| `asimdhp` | `FDIV.8H` | **7.00** | **1.00** | **8.0** | **7.00** | **1.00** | **8.0** |
| `asimdhp` | `FSQRT.8H` | **8.00** | **0.50** | **4.0** | **8.00** | **0.50** | **4.0** |
| `asimdhp` | `FRECPE.8H` / `FRSQRTE.8H` | **3.00** | **1.00** | **8.0** | **3.00** | **1.00** | **8.0** |
| `asimdhp` | `FCVTN` (4S→4H) / `FCVTL` (4H→4S) | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| `asimdfhm` | `FMLAL` (4H→4S widening FMA) | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| `asimddp` | `UDOT.4S` / `SDOT.4S` (16 MACs) | **2.00** | **4.00** | **64 MAC/c** | **2.00** | **2.00** | **32 MAC/c** |
| `i8mm` | `USDOT.4S` (16 MACs) | **2.00** | **4.00** | **64 MAC/c** | **2.00** | **2.00** | **32 MAC/c** |
| `i8mm` | `UMMLA` / `SMMLA` (32 MACs) | **2.00** | **4.00** | **128 MAC/c** | **2.00** | **2.00** | **64 MAC/c** |
| `bf16` | `BFDOT.4S` (8 FMAs) | **3.00** | **4.00** | **32 FMA/c** | **3.00** | **2.00** | **16 FMA/c** |
| `bf16` | `BFMMLA` (16 FMAs) | **8.00** | **2.00** | **32 FMA/c** | **8.00** | **1.00** | **16 FMA/c** |
| `asimdrdm` | `SQRDMLAH.8H` / `.4S` | **2.00** | **4.00** | **32 / 16** | **2.00** | **2.00** | **16 / 8** |
| `fcma` | `FCMLA.4S` | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| `pmull` | `PMULL` (8B→8H) / (1D→1Q) | **3.00** | **4.00** | **32 / 4** | **3.00** | **2.00** | **16 / 2** |
| `sha3` | `EOR3.16B` / `BCAX.16B` | **2.00** | **4.00** | **64 B/c** | **2.00** | **2.00** | **32 B/c** |
| `sha3` | `RAX1.2D` | **2.00** | **4.00** | **8.0** | **2.00** | **1.00** | **2.0** |
| `aes` | `AESE`+`AESMC` (fused pair!) | **3.33** | **3.56** | **57 B/c** | **3.00** | **1.97** | **31.5 B/c** |

### 2.4 NEON Integer, Permute, Cross-Domain Transfer & Structure Load/Store

| Class | Instruction | Prime Lat | Prime Ops/c | Prime Elem/c | Perf Lat | Perf Ops/c | Perf Elem/c |
|---|---|---:|---:|---:|---:|---:|---:|
| NEON-Int | `ADD.4S/.8H/.16B`, `UMIN/UMAX.16B` | **2.00** | **4.00** | 16–64 | **2.00** | **2.00** | 8–32 |
| NEON-Int | `MUL.4S` / `MUL.8H` | **3.00** | **4.00** | 16 / 32 | **3.00** | **2.00** | 8 / 16 |
| NEON-Int | `MLA.4S` / `MLA.8H` | **2.00** | **4.00** | 16 / 32 | **2.00** | **2.00** | 8 / 16 |
| NEON-Int | **`URHADD.16B`** / `UHADD.16B` | **2.00** | **4.00** | **64 B/c** | **2.00** | **2.00** | **32 B/c** |
| NEON-Int | `UMAXV`/`UMINV.16B`, `CNT.16B` | **2.00** | **4.00** | **64 B/c** | **2.00** | **2.00** | **32 B/c** |
| NEON-Perm | **`TBL.16B` (1-reg & 2-reg)** | **2.00** | **4.00** | **64 B/c** | **2.00** | **2.00** | **32 B/c** |
| NEON-Perm | **`TBL.16B` (3-reg & 4-reg)** | **4.06** | **1.33** | 21.3 B/c | **4.00** | **0.67** | 10.7 B/c |
| NEON-Perm | `TRN1.4S`, `ZIP1`, `UZP1.16B`, `EXT.16B` | **2.00** | **4.00** | 16–64 | **2.00** | **2.00** | 8–32 |
| NEON-Perm | `UQXTN.8B` / `SQXTUN.8B` | **2.00** | **4.00** | 32 | **2.00** | **2.00** | 16 |
| NEON-Xfer | `UMOV` (V→W) / `INS` (W→V) / `DUP` (W→V) | **4.50** | **2.00** | 2–8 | **4.50** | **1.00** | 1–4 |
| NEON-Xfer | `DUP.4S` (V→V) | **2.00** | **4.00** | 16 | **2.00** | **2.00** | 8 |
| NEON-LdSt | `LDR Q` (16B, L1 hit) | 3–4 | **3.81** | **60.9 B/c** | 3–4 | **2.00** | **32.0 B/c** |
| NEON-LdSt | `LD1 {v.s}[lane]` (L1 hit) | — | **3.81** | 15.2 B/c | — | **1.88** | 7.5 B/c |
| NEON-LdSt | `LD2.16B` (32B) / `ST2.16B` (32B) | — | **1.00 / 1.00** | **32 / 32 B/c** | — | **0.74 / 0.74** | 23.8 B/c |
| NEON-LdSt | `LD3.16B` (48B) / `ST3.16B` (48B) | — | **1.00 / 0.67** | **48 / 32 B/c** | — | **0.34 / 0.34** | 16.3 B/c |
| NEON-LdSt | **`LD4.16B` (64B) / `ST4.16B` (64B)** | — | **0.31 / 0.31** | **20.0 B/c** | — | **0.20 / 0.20** | **13.0 B/c** |

### 2.5 Memory & Cache Streaming Bandwidth (`LDP` / `LDNP` / `STP` / `STNP` / `DC ZVA`)

| Level | Operation | Prime B/cycle | Prime GB/s (note: ~3.1–3.4 GHz during loop) | Perf B/cycle | Perf GB/s | Prime vs `STP Q` |
|---|---|---:|---:|---:|---:|---:|
| L1 (32 KiB) | `LDP Q` / `LDNP Q` (load) | **60.9 / 61.0** | 194.0 / 183.6 | 31.7 / 31.7 | 113.9 / 113.9 | — |
| L1 (32 KiB) | `STP Q` / `STNP Q` (store) | **32.0 / 29.3** | 99.6 / 91.0 | 31.7 / 27.7 | 113.7 / 87.3 | 1.00× / 0.92× |
| L1 (32 KiB) | **`DC ZVA` (64B zero)** | **37.7** | **117.5** | **36.4** | 101.4 | **1.18×** |
| L2 (1 MiB) | `LDP Q` / `LDNP Q` (load) | 28.5 / 28.6 | 90.9 / 88.8 | 17.2 / 10.6 | 45.9 / 25.2 | — |
| L2 (1 MiB) | `STP Q` / **`STNP Q`** | 26.5 / **29.2** | 82.7 / **93.6** | 22.9 / **28.7** | 41.9 / **84.1** | 1.00× / **1.10×** |
| L2 (1 MiB) | **`DC ZVA` (64B zero)** | **51.9** | **175.2** | **52.8** | **169.2** | **1.96×** |
| DRAM (32 MiB) | `LDP Q` / `LDNP Q` (load) | 17.8 / 17.4 | 59.0 / 55.8 | 12.1 / 13.4 | 24.8 / 32.9 | — |
| DRAM (32 MiB) | `STP Q` / **`STNP Q`** | 17.1 / **30.9** | 51.9 / **93.8** | 12.3 / **24.8** | 31.4 / **58.6** | 1.00× / **1.81×** |
| DRAM (32 MiB) | **`DC ZVA` (64B zero)** | **48.6** | **156.0** | **38.5** | **102.7** | **2.84×** |

### 2.6 Non-Streaming SVE2 (`VL=16B`), Streaming SVE (`SVL=64B`) & SME `ZA` Outer Products

| Mode | Instruction | Prime Lat | Prime Ops/c | Prime Lane/c | Perf Lat | Perf Ops/c | Perf Lane/c |
|---|---|---:|---:|---:|---:|---:|---:|
| SVE2-128 | `FADD.S` / `FMLA.S` (4×FP32) | **3.00** | **4.00** | **16.0** | **3.00** | **2.00** | **8.0** |
| SVE2-128 | `FMLA.H` (8×FP16) | **3.00** | **4.00** | **32.0** | **3.00** | **2.00** | **16.0** |
| SVE2-128 | `UDOT.S` (16 MACs) | **2.00** | **4.00** | **64.0** | **2.00** | **2.00** | **32.0** |
| SVE2-128 | `LD1W` contig (16B, L1) | — | **3.81** | 15.2 | — | **1.88** | 7.5 |
| SVE2-128 | **`LD1W` gather (4×32b, L1)** | — | **0.33** | **1.3** | — | **0.25** | **1.0** |
| SVE2-128 | **`ST1W` scatter (4×32b, L1)** | — | **0.48** | **1.9** | — | **0.28** | **1.1** |
| SVE2-128 | `HISTCNT.S` | **2.00** | **4.00** | **16.0** | **2.00** | **2.00** | **8.0** |
| SVE2-128 | `WHILELO.S` | **1.00** | **1.00** | 4.0 | **1.02** | **0.99** | 4.0 |
| SME-Mode | `SMSTART` + `SMSTOP` (`SM` or `SM+ZA`) | **64.70** | — | — | **75.82** | — | — |
| SSVE-512 | `FADD.S` (16×FP32) | **3.03** | **0.98** | 15.7 | **3.29** | **0.91** | **14.6** |
| SSVE-512 | `FMLA.S` (16×FP32) | **4.07** | **0.99** | 15.8 | **4.36** | **0.90** | **14.5** |
| SSVE-512 | `FMLA.H` (32×FP16) | **4.03** | **1.00** | 31.9 | **4.36** | **0.91** | **29.2** |
| SSVE-512 | `FSQRT.S` / `FDIV.S` (16×FP32) | **15.86** | **0.11 / 0.09** | 1.8 / 1.5 | **17.17** | **0.10 / 0.09** | 1.6 / 1.4 |
| SSVE-512 | `ADD.S` (16×INT32) / `UDOT.S` (64 MAC) | **2.02 / 3.03** | **0.99 / 0.99** | 15.8 / 63.2 | **2.19 / 3.27** | **0.91 / 0.90** | 14.5 / 57.8 |
| SSVE-512 | `LD1W` / `ST1W` contig (64B, L1) | — | **1.15 / 1.09** | 18.5 / 17.4 | — | **0.86 / 0.06** | 13.8 / 1.0 |
| **SME-ZA** | **`FMOPA` FP32 (256 FMA/op)** | **5.05** | **0.49** | **126.5 FMA/c** | **7.57** | **0.23** | **58.9 FMA/c** |
| **SME-ZA** | **`FMOPA` FP16→32 (512 FMA/op)** | **5.07** | **0.49** | **252.5 FMA/c** | **7.58** | **0.23** | **118.4 FMA/c** |
| **SME-ZA** | **`BFMOPA` BF16→32 (512 FMA/op)** | **5.01** | **0.50** | **257.2 FMA/c** | **7.55** | **0.23** | **118.9 FMA/c** |
| **SME-ZA** | **`SMOPA` I8→I32 (1024 MAC/op)** | **3.04** | **0.99** | **1012.5 MAC/c** | **4.35** | **0.46** | **469.7 MAC/c** |
| SME-ZA | `MOVA ZA→Z` (H-slice & V-slice, 64B) | — | **0.99 / 0.99** | 15.8 / 15.9 | — | **0.91 / 0.92** | 14.6 / 14.7 |

---

## 3. Ranked `neon-3d` Hot-Path Task-Replacement Matrix (Tasks A–H)

> Ranked by real end-to-end impact on `neon-3d` (`emit_m1_hex.py`), combining measured PMU speedup on Prime (`cpu6`) & Perf (`cpu0`), numerical accuracy, and implementation effort in `A64HexBuilder`.

| Rank | Task & `emit_m1_hex.py` Site | Baseline (Current) | Candidate Instruction Replacement | Prime Speedup | Perf Speedup | Accuracy / Precision | Effort | Verdict |
|---:|---|---|---|---:|---:|---|---|---|
| **1** | **E1/E3/E4** — ACES + Grading + GTAO (`p7`, `p9`, `p4q`) | 4-wide FP32 (`.4S`) | **8-wide FP16 (`.8H`)** (`FMLA/FADD/FSQRT.8H`) | **1.99×–2.02×** | **2.00×–2.14×** | `max_u8_err = 1/255` (ACES), visually lossless | Med | **ADOPT** |
| **2** | **E5** — TAA Static-Quad 1/8 Blend (`p5`, L5628) | `2×USUBL+2×SRSHR+2×UXTL+2×ADD+2×XTN` (10 insns) | **3× `UHADD`/`URHADD.16B`**: `URHADD(h, UHADD(h, UHADD(c, h)))` | **1.21×** (full TAA) | **1.24×** (full TAA) | **0/255 max error, +0.000 bias (100% BIT-EXACT!)** | Trivial | **ADOPT** |
| **3** | **A2/A1** — FB/Z Clear (`3.52 MiB`) & Tile Clear (`32 KiB`, L4361) | `STP Q` (`32B/iter`) | **`DC ZVA` (64B hardware zero-line)** | **1.99×** (FB) / **1.14×** (L1 tile) | **2.21×** (FB) / **0.98×** (L1) | **100% bit-exact** (zeros) | Trivial | **ADOPT** |
| **4** | **G1** — Perspective `1/w`, Depth `1/z` (`v_rcp`, `fast_rcp`) | `FRECPE+FRECPS+FMUL` (3 insns, **11c lat**, 22.2b) | **`FDIV.4S`** (1 insn, **8c lat**, 24b) for exact; **0-NR `FRECPE (AH=1)`** (**3c lat**, 11.7b) for ACES/CAS | **1.38× lat** (`FDIV`) / **3.67× lat** (`0-NR`) | **1.33× tp** (`FDIV`!) / **3.67× lat** (`0-NR`) | `FDIV`: **0 ULP**; `0-NR AH=1`: `0/255` on 99.53% ACES (max `1/255`) | Trivial | **ADOPT** |
| **5** | **D** — 9-Tap 3×3 Gaussian Shadow PCF (`sample_shadow_pcf`, L2182) | 1-px `3×LDR Q+FCMGE+AND+FADDP` (`3.59 c/px`) | **4-px Quad-PCF `EXT`** (`1.5 ld/px`) / **FP16 ShadowMap** (`0.75 ld/px`) | **1.87×** (FP32) / **2.29×** (FP16) | **1.61×** (FP32) / **1.94×** (FP16) | FP32: **bit-exact**; FP16 SMap: half RAM (`1 MiB`), check shadow bias | Med | **ADOPT** (FP32 Quad) / **COND** (FP16) |
| **6** | **E2** — Dual-Filter Kawase Bloom (`phase10_bloom`, L6742) | `RGBA32F` `.4S` (`3.68 MB` L0) | **`RGBA16F` `.8H` (2 px/iter, `1.84 MB` L0)** | **1.63×** | **1.11×** | FP16 HDR (`65504` max, `10-bit` mantissa — zero bloom banding) | Med | **ADOPT** |
| **7** | **H1** — Phase 7 Film Grain PRNG (`p7_grain_done`, L6311) | Wang hash (`2×USHR+2×EOR+MUL`) | **1-Round `AESE` + `AESMC`** (hardware AES) | **1.44×** (`2.04` vs `2.94 c/4px`) | **1.42×** | Superior (cryptographic-grade 128-bit avalanche, zero banding!) | Trivial | **ADOPT** |
| **8** | **C** — 2×2 Bilinear RGBA8 Texture Blend (`p4_2k_neon_blend`, L4757) | `4×UXTL.8H + 4×DUP + MUL/3×MLA.8H` (`5.19 c/px`) | **1-reg `TBL.16B` + `UDOT.4S`** (`w00=min(ifx*ify,255)`) | **1.36×** (`3.81 c/px`) | **1.23×** (`8.65 c/px`) | `max_lin_err = 0.0078` (`max_sRGB_err = 1/255` at `fx=fy=0` only) | Low | **ADOPT** |
| **9** | **H3** — Write-Only FB / TAA History Stores (`p5`, `p7`, `p4`) | `STP Q` / `STR Q` (write-allocate) | **`STNP Q`** (non-temporal streaming pair store) | **1.25×** (L2-preserve) / **1.81×** (DRAM) | **1.18×** (L2) / **2.02×** (DRAM) | **100% bit-exact** (preserves hot textures in L2!) | Trivial | **ADOPT** (final FB/hist writes) |
| **10** | **F1/F3** — XRGB8888 Unpack & `aces_srgb_pack_neon` (`p7`, L1844) | `USHR+AND` unpack / `3×UMOV+3×ORR` pack | **1-reg `TBL.16B`** (zero shift/AND unpack; single `FMOV` pack) | **1.21×** (unpack) / **1.17×** (1px pack) | **1.01×** / **1.17×** | **100% bit-exact** | Trivial | **ADOPT** |
| **11** | **B2** — Full 8-bit→16-bit Morton (256×256 full Z-order) | Shift/AND/OR bit-spread (`5.50 c/8px`) | **`PMULL` (`pmull v.8h, v.8b, v.8b`)** carry-less square | **4.48×** (`1.23 c/8px`) | **3.99×** (`2.76 c/8px`) | **100% bit-exact** (applies if switching to full Morton!) | Low | **CONDITIONAL** (if full Morton) |
| **12** | **H4** — Q15 Fixed-Point Blend / 2D UV Rotation | `VMULL+VRSHR` / `UZP+FMLA+ZIP` | `SQRDMLAH.8H` / `FCMLA.4S` | **1.19×** / **1.15×** | **1.56×** / **1.00×** | Q15 exact / FP32 exact | Low | **CONDITIONAL** |
| **13** | **H2** — `PRFM PLDL1KEEP` on irregular `HotTriRaster` gather | No prefetch | `PRFM PLDL1KEEP` (+8 ahead) | **0.97×** (Prime HW PF wins) | **1.16×** (helps Perf!) | N/A | Trivial | **CONDITIONAL** (Perf / huge meshes) |
| **14** | **E6** — Streaming SVE-512 (`SM=1`) Per-Pixel Grading | NEON 4-wide FP32 / 8-wide FP16 | `SSVE` 16×FP32 / 32×FP16 | **0.64×** vs NEON32 / **0.63×** vs NEON16 | **1.30×** / **1.29×** | Same | High | **SKIP** (for shaders; use SME for `FMOPA`!) |
| **15** | **B1** — Current 4×4-Tiled Morton (`v_morton`, L5041) | 1-reg `TBL` + `AND 0xFF` (`3.50 c/4px`) | `TBL` (`hiFF`) or Pure Bit-Interleave | **1.00×** / **0.78×** | **1.00×** / **0.78×** | Bit-exact (`v_morton` already optimal!) | — | **SKIP** (keep current `TBL`) |
| **16** | **F1/F2** — `LD4.16B` / `ST4.16B` XRGB8888 SoA Pack/Unpack | `LDR Q + USHR/AND` & `SHL/ORR + STR Q` | `LD4.16B` + `UXTL` / `UQXTN` + `ST4.16B` | **0.86×** / **0.90×** | **0.95×** / **0.92×** | Bit-exact — **SLOWER on Oryon!** | Med | **SKIP** |
| **17** | **H1** — `EOR3` Xorshift Film Grain (`sha3`) | Wang hash (`2.94 c/4px`) | `2× EOR3` Xorshift (`3.19 c/4px`) | **0.92×** | **0.93×** | Lower quality than `AESE` | Low | **SKIP** (use `AESE` instead) |

### 3.1 Deep-Dive Precision Table — Task G (`FPCR.AH=0` vs `FPCR.AH=1` RPRES, 262,144 Log-Uniform Floats `[1e-4, 1e4]`)

| Operation | `FPCR.AH` | Latency (c) | Prime (c/4) | Perf (c/4) | Max ULP | Max Rel Err | Effective Bits | Recommendation in `neon-3d` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `FRECPE` (0-NR) | `0` | 3.00 | 1.02 | 1.50 | 45,499 | `2.85e-3` | 8.5 b | Skip (use `AH=1`) |
| **`FRECPE` (0-NR)** | **`1`** | **3.00** | **1.02** | **1.50** | 4,990 | **`3.00e-4`** | **11.7 b** | **ADOPT for ACES den, CAS weight, DoF CoC (1 insn, 3c!)** |
| `FRECPE` + 1-NR | `0` | 11.00 | 1.03 | 2.00 | 128 | `8.22e-6` | 16.9 b | Skip (strictly worse than `FDIV.4S`!) |
| `FRECPE` + 1-NR (`v_rcp`) | `1` | **11.00** | 1.03 | **2.00** | 3 | `2.04e-7` | 22.2 b | **REPLACE with `FDIV.4S` (faster lat + faster Perf + 0 ULP!)** |
| **`FDIV.4S` (IEEE)** | any | **8.00** | **1.02** | **1.50** | **0** | **`0.00`** | **24.0 b** | **ADOPT for all exact `1/w`, `1/z`, perspective divides!** |
| `FRSQRTE` (0-NR) | `1` | 3.00 | 1.02 | 1.50 | 4,943 | `3.25e-4` | 11.6 b | Conditional (fast specular half-vec) |
| **`FRSQRTE` + 1-NR (`v_rsqrt`)** | **`1`** | **15.00** | **1.18** | **2.25** | **4** | **`2.82e-7`** | **21.8 b** | **KEEP! 2.59× faster than `FSQRT+FDIV` on Prime!** |
| `FSQRT.4S + FDIV.4S` | any | 18.00 | 3.06 | 3.05 | 0 | `0.00` | 24.0 b | Too slow (`FSQRT` is `2.0 c/op`) |

> **Key Note on `emit_m1_hex.py`:** `pin_thread_core` (L1509) already sets `FPCR.AH=1` (`bit 1`)! Consider also setting `FPCR.FZ=1` (bit 24) and `FPCR.FZ16=1` (bit 19) (`0x01080002`) when adopting FP16 `.8H` so FP16 subnormals never trigger microcode assists!

---

## 4. Machine-Verified AArch64 32-Bit Hex Encoding Reference for `A64HexBuilder`

Every single encoding below was assembled with GNU `as` (`.arch armv9.2-a+fp16+fp16fml+dotprod+i8mm+bf16+sha3+crypto+rcpc+sve2+sme+wfxt`) and verified byte-for-byte via `objdump -d`. None of these methods are yet in `A64HexBuilder` (`scripts/emit_m1_hex.py`).

### 4.1 Ready-to-Paste `A64HexBuilder` Methods

```python
# --- Cache Zeroing, Non-Temporal Streaming & Prefetch ---
def dc_zva(self, xn):
    # dc zva, x<xn>  (64B zero-line; DCZID_EL0=0x4, DZP=0)
    self.emit(0xD50B7420 | (xn & 31), f"dc zva, x{xn}")

def stnp_q(self, qt1, qt2, rn, off=0):
    # stnp q<qt1>, q<qt2>, [x<rn>, #<off>]  (off in -1024..1008, multiple of 16)
    assert off % 16 == 0 and -1024 <= off <= 1008
    self.emit(0xAC000000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1,
              f"stnp q{qt1}, q{qt2}, [x{rn}, #{off}]")

def ldnp_q(self, qt1, qt2, rn, off=0):
    # ldnp q<qt1>, q<qt2>, [x<rn>, #<off>]
    assert off % 16 == 0 and -1024 <= off <= 1008
    self.emit(0xAC400000 | (((off // 16) & 0x7F) << 15) | (qt2 << 10) | (rn << 5) | qt1,
              f"ldnp q{qt1}, q{qt2}, [x{rn}, #{off}]")

def prfm_pldl1keep(self, rn, off=0):
    # prfm pldl1keep, [x<rn>, #<off>]  (off multiple of 8, 0..32760)
    assert off % 8 == 0
    self.emit(0xF9800000 | (((off // 8) & 0xFFF) << 10) | (rn << 5) | 0,
              f"prfm pldl1keep, [x{rn}, #{off}]")

def prfm_pldl1strm(self, rn, off=0):
    assert off % 8 == 0
    self.emit(0xF9800000 | (((off // 8) & 0xFFF) << 10) | (rn << 5) | 1,
              f"prfm pldl1strm, [x{rn}, #{off}]")

def ldapr(self, rt, rn, w=False):
    # LRCPC acquire load: ldapr x/w<rt>, [x<rn>]
    self.emit((0xB8BFC000 if w else 0xF8BFC000) | (rn << 5) | rt,
              f"ldapr {'w' if w else 'x'}{rt}, [x{rn}]")

def wfet(self, xn):
    # FEAT_WFxT timed wait-for-event: wfet x<xn>
    self.emit(0xD5031000 | (xn & 31), f"wfet x{xn}")

# --- Bit-Exact 3-Insn TAA 1/8 Blend (UHADD / URHADD) ---
def vuhadd_16b(self, vd, vn, vm):  self._v3(0x6E200400, "uhadd.16b",  vd, vn, vm)
def vurhadd_16b(self, vd, vn, vm): self._v3(0x6E201400, "urhadd.16b", vd, vn, vm)

# --- 4-Wide Exact FP32 Divide (Beats v_rcp 1-NR on Oryon!) ---
def vfdiv(self, vd, vn, vm):       self._v3(0x6E20FC00, "fdiv.4s",    vd, vn, vm)
def vaddv_4s(self, sd, vn):        self.emit(0x4EB1B800 | (vn << 5) | sd, f"addv s{sd}, v{vn}.4s")

# --- 8-Wide FP16 (.8H) NEON Compute + Conversions (asimdhp + asimdfhm) ---
def vfadd_8h(self, vd, vn, vm):    self._v3(0x4E401400, "fadd.8h",    vd, vn, vm)
def vfsub_8h(self, vd, vn, vm):    self._v3(0x4EC01400, "fsub.8h",    vd, vn, vm)
def vfmul_8h(self, vd, vn, vm):    self._v3(0x6E401C00, "fmul.8h",    vd, vn, vm)
def vfmla_8h(self, vd, vn, vm):    self._v3(0x4E400C00, "fmla.8h",    vd, vn, vm)
def vfmls_8h(self, vd, vn, vm):    self._v3(0x4EC00C00, "fmls.8h",    vd, vn, vm)
def vfmax_8h(self, vd, vn, vm):    self._v3(0x4E403400, "fmax.8h",    vd, vn, vm)
def vfmin_8h(self, vd, vn, vm):    self._v3(0x4EC03400, "fmin.8h",    vd, vn, vm)
def vfmaxnm_8h(self, vd, vn, vm):  self._v3(0x4E400400, "fmaxnm.8h",  vd, vn, vm)
def vfminnm_8h(self, vd, vn, vm):  self._v3(0x4EC00400, "fminnm.8h",  vd, vn, vm)
def vfdiv_8h(self, vd, vn, vm):    self._v3(0x6E403C00, "fdiv.8h",    vd, vn, vm)
def vfrecps_8h(self, vd, vn, vm):  self._v3(0x4E403C00, "frecps.8h",  vd, vn, vm)
def vfrsqrts_8h(self, vd, vn, vm): self._v3(0x4EC03C00, "frsqrts.8h", vd, vn, vm)
def vfcmgt_8h(self, vd, vn, vm):   self._v3(0x6EC02400, "fcmgt.8h",   vd, vn, vm)
def vfcmge_8h(self, vd, vn, vm):   self._v3(0x6E402400, "fcmge.8h",   vd, vn, vm)
def vfsqrt_8h(self, vd, vn):       self.emit(0x6EF9F800 | (vn << 5) | vd, f"fsqrt v{vd}.8h, v{vn}.8h")
def vfrecpe_8h(self, vd, vn):      self.emit(0x4EF9D800 | (vn << 5) | vd, f"frecpe v{vd}.8h, v{vn}.8h")
def vfrsqrte_8h(self, vd, vn):     self.emit(0x6EF9D800 | (vn << 5) | vd, f"frsqrte v{vd}.8h, v{vn}.8h")
def vfcvtzs_8h(self, vd, vn):      self.emit(0x4EF9B800 | (vn << 5) | vd, f"fcvtzs v{vd}.8h, v{vn}.8h")
def vfcvtzu_8h(self, vd, vn):      self.emit(0x6EF9B800 | (vn << 5) | vd, f"fcvtzu v{vd}.8h, v{vn}.8h")
def vucvtf_8h(self, vd, vn):       self.emit(0x6E79D800 | (vn << 5) | vd, f"ucvtf v{vd}.8h, v{vn}.8h")
def vscvtf_8h(self, vd, vn):       self.emit(0x4E79D800 | (vn << 5) | vd, f"scvtf v{vd}.8h, v{vn}.8h")
def vfcvtn_4h(self, vd, vn):       self.emit(0x0E216800 | (vn << 5) | vd, f"fcvtn v{vd}.4h, v{vn}.4s")
def vfcvtn2_8h(self, vd, vn):      self.emit(0x4E216800 | (vn << 5) | vd, f"fcvtn2 v{vd}.8h, v{vn}.4s")
def vfcvtl_4s(self, vd, vn):       self.emit(0x0E217800 | (vn << 5) | vd, f"fcvtl v{vd}.4s, v{vn}.4h")
def vfcvtl2_4s(self, vd, vn):      self.emit(0x4E217800 | (vn << 5) | vd, f"fcvtl2 v{vd}.4s, v{vn}.8h")
def vfmlal_4s(self, vd, vn, vm):   self._v3(0x4E20EC00, "fmlal.4s",   vd, vn, vm)  # asimdfhm (4h->4s)
def vfmlal2_4s(self, vd, vn, vm):  self._v3(0x6E20CC00, "fmlal2.4s",  vd, vn, vm)  # asimdfhm (hi 4h->4s)

# --- Hardware AES PRNG, PMULL Morton, SHA3 EOR3/BCAX, RDM, FCMA, FRINTTS, Saturating Narrow ---
def vaese_16b(self, vd, vn):       self.emit(0x4E284800 | (vn << 5) | vd, f"aese v{vd}.16b, v{vn}.16b")
def vaesmc_16b(self, vd, vn):      self.emit(0x4E286800 | (vn << 5) | vd, f"aesmc v{vd}.16b, v{vn}.16b")
def vpmull_8h(self, vd, vn, vm):   self._v3(0x0E20E000, "pmull.8h",   vd, vn, vm)  # 8b*8b -> 8h
def vpmull2_8h(self, vd, vn, vm):  self._v3(0x4E20E000, "pmull2.8h",  vd, vn, vm)  # hi 8b*8b -> 8h
def veor3_16b(self, vd, vn, vm, va):
    self.emit(0xCE000000 | (vm << 16) | (va << 10) | (vn << 5) | vd,
              f"eor3 v{vd}.16b, v{vn}.16b, v{vm}.16b, v{va}.16b")
def vbcax_16b(self, vd, vn, vm, va):
    self.emit(0xCE200000 | (vm << 16) | (va << 10) | (vn << 5) | vd,
              f"bcax v{vd}.16b, v{vn}.16b, v{vm}.16b, v{va}.16b")
def vsqrdmlah_8h(self, vd, vn, vm): self._v3(0x6E408400, "sqrdmlah.8h", vd, vn, vm)
def vfcmla_4s(self, vd, vn, vm, rot=0):
    # rot in {0, 90, 180, 270} -> enc = rot // 90
    self.emit(0x6E80C400 | (vm << 16) | ((rot // 90) << 11) | (vn << 5) | vd,
              f"fcmla v{vd}.4s, v{vn}.4s, v{vm}.4s, #{rot}")
def vfrint32z_4s(self, vd, vn):    self.emit(0x4E21E800 | (vn << 5) | vd, f"frint32z v{vd}.4s, v{vn}.4s")
def frint32z_s(self, sd, sn):      self.emit(0x1E284000 | (sn << 5) | sd, f"frint32z s{sd}, s{sn}")
def vuqxtn_4h(self, vd, vn):       self.emit(0x2E614800 | (vn << 5) | vd, f"uqxtn v{vd}.4h, v{vn}.4s")
def vuqxtn2_8h(self, vd, vn):      self.emit(0x6E614800 | (vn << 5) | vd, f"uqxtn2 v{vd}.8h, v{vn}.4s")
def vuqxtn_8b(self, vd, vn):       self.emit(0x2E214800 | (vn << 5) | vd, f"uqxtn v{vd}.8b, v{vn}.8h")
def vuqxtn2_16b(self, vd, vn):     self.emit(0x6E214800 | (vn << 5) | vd, f"uqxtn2 v{vd}.16b, v{vn}.8h")
def vshl_8h_1(self, vd, vn):       self.emit(0x4F115400 | (vn << 5) | vd, f"shl v{vd}.8h, v{vn}.8h, #1")
```

### 4.2 Quick-Reference Hex Opcode Summary Table

| Mnemonic | Base Word (vd=0, vn=0, vm=0) | Operand Shifts | Extension |
|---|---|---|---|
| `dc zva, xn` | `0xD50B7420` | `xn << 0` | ARMv8.0 (`DCZID.DZP=0`) |
| `stnp qt1, qt2, [rn, #off]` | `0xAC000000` | `((off/16)&0x7F)<<15 \| qt2<<10 \| rn<<5 \| qt1` | ARMv8.0 |
| `ldnp qt1, qt2, [rn, #off]` | `0xAC400000` | `((off/16)&0x7F)<<15 \| qt2<<10 \| rn<<5 \| qt1` | ARMv8.0 |
| `uhadd v.16b, v.16b, v.16b` | `0x6E200400` | `vm<<16 \| vn<<5 \| vd` | ARMv8.0 NEON |
| `urhadd v.16b, v.16b, v.16b` | `0x6E201400` | `vm<<16 \| vn<<5 \| vd` | ARMv8.0 NEON |
| `fdiv v.4s, v.4s, v.4s` | `0x6E20FC00` | `vm<<16 \| vn<<5 \| vd` | ARMv8.0 NEON |
| `fadd / fsub / fmul / fmla .8h` | `0x4E401400` / `0x4EC01400` / `0x6E401C00` / `0x4E400C00` | `vm<<16 \| vn<<5 \| vd` | `asimdhp` |
| `fsqrt / frecpe / frsqrte .8h` | `0x6EF9F800` / `0x4EF9D800` / `0x6EF9D800` | `vn<<5 \| vd` | `asimdhp` |
| `fcvtn / fcvtl` (`4S↔4H`) | `0x0E216800` / `0x0E217800` (`+0x40000000` for `2`) | `vn<<5 \| vd` | ARMv8.0 NEON |
| `fmlal / fmlal2 .4s, .4h, .4h` | `0x4E20EC00` / `0x6E20CC00` | `vm<<16 \| vn<<5 \| vd` | `asimdfhm` |
| `aese / aesmc .16b` | `0x4E284800` / `0x4E286800` | `vn<<5 \| vd` | `aes` |
| `pmull / pmull2 .8h` | `0x0E20E000` / `0x4E20E000` | `vm<<16 \| vn<<5 \| vd` | `pmull` |
| `eor3 / bcax .16b` | `0xCE000000` / `0xCE200000` | `vm<<16 \| va<<10 \| vn<<5 \| vd` | `sha3` |
| `sqrdmlah .8h` | `0x6E408400` | `vm<<16 \| vn<<5 \| vd` | `asimdrdm` |
| `fcmla .4s, #rot` | `0x6E80C400` | `vm<<16 \| (rot/90)<<11 \| vn<<5 \| vd` | `fcma` |
| `frint32z .4s` / `s` | `0x4E21E800` / `0x1E284000` | `vn<<5 \| vd` | `frint` |
| `uqxtn .4h / .8b` | `0x2E614800` / `0x2E214800` (`+0x40000000` for `2`) | `vn<<5 \| vd` | ARMv8.0 NEON |
| `addv sd, vn.4s` | `0x4EB1B800` | `vn<<5 \| sd` | ARMv8.0 NEON |
| `ldapr x/w, [rn]` | `0xF8BFC000` / `0xB8BFC000` | `rn<<5 \| rt` | `lrcpc` |
| `wfet xn` | `0xD5031000` | `xn<<0` | `wfxt` |
