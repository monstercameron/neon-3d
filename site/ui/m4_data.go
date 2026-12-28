package ui

import (
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
)

// M4ISARow captures measured latency & throughput across Apple M4 P-Core (4.413 GHz),
// Apple M4 E-Core (2.730 GHz), Qualcomm Oryon Prime, and Stock ARM Cortex-X925 (N1X).
type M4ISARow struct {
	ID       string
	Category string
	Insn     string
	PLat     string
	PTP      string
	ELat     string
	ETP      string
	OryonTP  string
	X925TP   string
	Verdict  string
	Note     string
}

var m4ISARows = []M4ISARow{
	{ID: "add", Category: "Scalar ALU", Insn: "ADD reg / #imm (64b)", PLat: "1.00c", PTP: "6.00/c", ELat: "1.00c", ETP: "3.95/c", OryonTP: "5.85/c", X925TP: "8.00/c", Verdict: "KEEP", Note: "6 ALU pipes (P) vs 4 ALU pipes (E); sustained 4.413 / 2.730 GHz"},
	{ID: "mul", Category: "Scalar ALU", Insn: "MUL (64b) / MADD (acc-fwd)", PLat: "3c / 1.01c", PTP: "2.64 / 2.81", ELat: "3c / 0.98c", ETP: "1.01 / 1.01", OryonTP: "2.00 / 1.21", X925TP: "4.00 / 2.00", Verdict: "ADOPT", Note: "1-cycle MADD accumulator forwarding on both P and E"},
	{ID: "udiv", Category: "Scalar ALU", Insn: "UDIV (32b / 64b)", PLat: "7.00c", PTP: "0.50/c", ELat: "7.80c", ETP: "0.11 / 0.06", OryonTP: "0.50/c (9c)", X925TP: "0.20/c (17c)", Verdict: "KEEP", Note: "2.5x higher P-core int-div throughput than N1X; avoid on E-cores"},
	{ID: "csel", Category: "Scalar ALU", Insn: "CLZ / RBIT / CSEL (64b)", PLat: "1.00c", PTP: "5.98 / 3.76", ELat: "0.98c", ETP: "3.95 / 3.70", OryonTP: "5.85 / 3.61", X925TP: "8.00 / 6.00", Verdict: "KEEP", Note: "4-wide CSEL on both P and E cores"},
	{ID: "ldadd", Category: "Atomic", Insn: "LDADD / LDADDAL (L1)", PLat: "7.00c", PTP: "0.14/c", ELat: "5.84c", ETP: "0.17/c", OryonTP: "0.05/c (18.3c)", X925TP: "0.08/c (13c)", Verdict: "ADOPT", Note: "2.6x faster LSE LDADDAL than Oryon, 1.9x faster than N1X"},
	{ID: "casal", Category: "Atomic", Insn: "CASAL (L1 uncontended)", PLat: "3.25c", PTP: "0.31/c", ELat: "3.08c", ETP: "0.32/c", OryonTP: "0.05/c (18.4c)", X925TP: "0.07/c (14c)", Verdict: "ADOPT", Note: "5.6x faster CASAL than Oryon — lock-free cluster queues fly!"},
	{ID: "dmb", Category: "Atomic", Insn: "STLR / DMB ISH / ISB", PLat: "1c / 1.59c / 34c", PTP: "1.0 / 0.63", ELat: "1c / 0.97c / 25c", ETP: "1.0 / 1.03", OryonTP: "1.0 / 0.50 (2c)", X925TP: "2.0 / 0.13 (8c)", Verdict: "ADOPT", Note: "DMB ISH is 5.0x faster than Stock ARM N1X (1.59c vs 8.0c)"},
	{ID: "fadd4s", Category: "FP32 NEON", Insn: "FADD.4S / FMAXNM.4S", PLat: "2.04c / 2.00c", PTP: "3.72 / 4.00", ELat: "2.51c / 1.95c", ETP: "3.08 / 3.05", OryonTP: "4.00/c (16/c)", X925TP: "6.00/c (24/c)", Verdict: "KEEP", Note: "4x 128-bit NEON pipes on P-core, 3x FADD/FMAXNM on E-core"},
	{ID: "fmla4s", Category: "FP32 NEON", Insn: "FMUL.4S / FMLA.4S", PLat: "3.06c", PTP: "3.20/c", ELat: "2.97c", ETP: "2.06/c", OryonTP: "4.00/c", X925TP: "6.00/c", Verdict: "KEEP", Note: "12.8–16 FP32/c on P-core, 8.2 FP32/c on E-core"},
	{ID: "fdiv4s", Category: "FP32 NEON", Insn: "FDIV.4S / FSQRT.4S", PLat: "8.01c / 9.99c", PTP: "1.00 / 0.50", ELat: "8.76c / 12.0c", ETP: "0.51 / 0.24", OryonTP: "1.00 / 0.50", X925TP: "0.25 / 0.25", Verdict: "ADOPT", Note: "Beats 1-NR FRECPE by 2.31x (P) and 1.40x (E) with exact 24b IEEE!"},
	{ID: "frecpe", Category: "FP32 NEON", Insn: "FRECPE.4S / FRSQRTE.4S (AH=1)", PLat: "3.00c", PTP: "1.00/c", ELat: "4.22c / 3.97c", ETP: "0.50/c", OryonTP: "1.00/c (RPRES)", X925TP: "2.00/c (no RPRES)", Verdict: "ADOPT", Note: "FEAT_RPRES present: 12b 0-NR, 23b 1-NR (1 ULP); FRSQRTE+1NR beats FSQRT+FDIV 1.31x"},
	{ID: "fcvt", Category: "FP32 NEON", Insn: "FCVTZS / SCVTF / FCVTN / FCVTL", PLat: "3.00c", PTP: "4.00/c", ELat: "2.98c", ETP: "3.08/c", OryonTP: "4.00/c", X925TP: "2.00/c (0.5 A725)", Verdict: "ADOPT", Note: "Zero conversion bottleneck: 2x X925 and 6x A725 conversion width"},
	{ID: "fmla8h", Category: "FP16 / FHM", Insn: "FADD.8H / FMLA.8H / FMLAL", PLat: "2.04c / 3.06c / 4c", PTP: "3.72 / 3.16 / 3.0", ELat: "2.48c / 2.99c", ETP: "3.08 / 2.04 / 2.0", OryonTP: "4.00/c", X925TP: "6.00/c", Verdict: "ADOPT", Note: "Drives 8-wide FP16 DoF, ACES, grading, and Kawase Bloom"},
	{ID: "fdiv8h", Category: "FP16 / FHM", Insn: "FDIV.8H / FSQRT.8H", PLat: "7.00c / 7.99c", PTP: "1.00 / 0.50", ELat: "7.88c / 9.87c", ETP: "0.51 / 0.26", OryonTP: "1.00 / 0.50", X925TP: "0.13 / 0.13", Verdict: "ADOPT", Note: "8x faster FP16 vector divide than Stock ARM N1X (8 FP16/c)"},
	{ID: "udot", Category: "DotProd / Matrix", Insn: "UDOT / USDOT .4S", PLat: "3.00c", PTP: "4.00/c (64 MAC/c)", ELat: "2.97c", ETP: "2.05/c", OryonTP: "4.00/c (2c)", X925TP: "4.00/c (1c)", Verdict: "ADOPT", Note: "4-wide DotProd for bilinear RGBA8 texture filtering"},
	{ID: "bfmmla", Category: "DotProd / Matrix", Insn: "BFDOT.4S / BFMMLA / SMMLA", PLat: "2.9c / 4.9c / 6c", PTP: "1.0 / 0.5 / 1.8", ELat: "2.5c / 5.0c / 6c", ETP: "0.69 / 0.34 / 1.0", OryonTP: "4.0 / 2.0 / 4.0", X925TP: "4.0 / 3.0 / 4.0", Verdict: "TRAP / SKIP", Note: "NEON BF16/I8MM throttled — use 512-bit SME FMOPA/SMOPA instead"},
	{ID: "urhadd", Category: "NEON Int / Perm", Insn: "URHADD / CNT / VMUL", PLat: "2.00c / 3.00c", PTP: "4.00/c (64 B/c)", ELat: "1.98c / 3.01c", ETP: "3.08 / 2.05", OryonTP: "4.00/c", X925TP: "6.00/c", Verdict: "ADOPT", Note: "4.00x speedup on bit-exact 3-insn TAA 1/8 blend"},
	{ID: "tbl12", Category: "NEON Int / Perm", Insn: "TBL.16B (1-reg / 2-reg)", PLat: "2.00c", PTP: "4.00/c (64 B/c)", ELat: "1.95c", ETP: "3.07 / 2.06", OryonTP: "4.00/c", X925TP: "6.00/c", Verdict: "ADOPT", Note: "3.75x faster XRGB8888 unpack than USHR+AND (1.50x vs LD4)"},
	{ID: "umov", Category: "NEON Xfer", Insn: "UMOV (V->W) / INS / DUP (W->V)", PLat: "—", PTP: "2.00 / 2.77 / 3.00", ELat: "—", ETP: "2.05 / 1.98 / 2.00", OryonTP: "2.00/c", X925TP: "1.00/c (wall!)", Verdict: "KEEP", Note: "2x–3x wider cross-domain transfer than N1X; compensates for absent SVE2"},
	{ID: "aese", Category: "Crypto / Hash", Insn: "AESE+AESMC / PMULL / EOR3", PLat: "2.07c / 3c / 2c", PTP: "3.60 / 4.00 / 3.39", ELat: "2.21c / 3c / 2c", ETP: "2.05 / 2.05 / 2.05", OryonTP: "3.56 / 4.00 / 4.00", X925TP: "4.00 / 4.00 / 6.00", Verdict: "ADOPT", Note: "7.30x film grain (AESE) & 4.50x Morton encode (PMULL)"},
	{ID: "sme_fmopa", Category: "SME / SME2 (512b)", Insn: "SME FMOPA.S / FMOPA.H->S (ZA)", PLat: "—", PTP: "0.88 / 0.45 (1.0 TFLOP/s)", ELat: "—", ETP: "0.18 / 0.10 (8x slower)", OryonTP: "0.49 / 0.49", X925TP: "ABSENT", Verdict: "ADOPT", Note: "14.20x faster neural cloth GEMM than NEON! The P-cores share one unit, so one P-core at a time"},
	{ID: "ssve", Category: "SME / SME2 (512b)", Insn: "SSVE-512 FMLA.S / FMLA.H (SM=1)", PLat: "14.4c", PTP: "0.22/c (3.55 FP32/c)", ELat: "12.5c", ETP: "0.25/c", OryonTP: "0.99/c (15.8/c)", X925TP: "ABSENT", Verdict: "TRAP / SKIP", Note: "4.5x SLOWER than P-core NEON (16 FP32/c); never use SSVE for pixel shading"},
	{ID: "ldrq", Category: "L1 Load/Store", Insn: "LDR Q / STR Q / LD4 / ST4", PLat: "—", PTP: "3.0 / 2.0 / 0.50 / 0.46", ELat: "—", ETP: "2.0 / 1.0 / 0.33 / 0.25", OryonTP: "3.8 / 2.0 / 0.31 / 0.31", X925TP: "4.0 / 2.0 / 0.74 / 0.19", Verdict: "KEEP", Note: "209.8 GB/s L1 load, 139.4 GB/s L1 store, 277.7 GB/s L2 DC ZVA (64B)"},
}

type M4ExtRow struct {
	ID        string
	Extension string
	Status    string
	M4Detail  string
	Oryon     string
	N1X       string
	EngineUse string
}

var m4ExtRows = []M4ExtRow{
	{ID: "sme2", Extension: "SME + SME2 (SVL=512b)", Status: "Present (EL0)", M4Detail: "RDSVL=64B, FMOPA 0.88/c (1 TFLOP/s), SMOPA 4 TOPS, ZERO {za} OK", Oryon: "SME v1 (512b)", N1X: "Absent", EngineUse: "14.20x cloth GEMM; serialized to 1 P-core (single shared unit)"},
	{ID: "rpres", Extension: "FEAT_RPRES (12b FRECPE)", Status: "Present (EL0)", M4Detail: "FPCR_WR=0x3080007 -> AH=1 lifts FRECPE 0-NR to 12b, 1-NR to 23b (1 ULP)", Oryon: "Present (22.5b)", N1X: "Absent (17b)", EngineUse: "Bit-identical Oryon math accuracy & 1.31x FRSQRTE+1NR"},
	{ID: "dczva", Extension: "DC ZVA (64B Zero Line)", Status: "Present (EL0)", M4Detail: "DCZID=0x4 (64B even on 128B cache lines!): 277.7 GB/s L2, 147 GB/s 1P DRAM", Oryon: "Present (64B)", N1X: "Present (64B)", EngineUse: "Fastest zero-allocation cache-line clear on any tested ARM64 CPU"},
	{ID: "cntvct", Extension: "CNTVCT_EL0 / CNTFRQ_EL0", Status: "Present (EL0)", M4Detail: "24.0 MHz (41.67 ns/tick) architectural counter, zero syscall", Oryon: "19.2 MHz (52ns)", N1X: "1.000 GHz (1ns)", EngineUse: "Drives per-tile cost scheduler (emit_sched) & NEON3D_PROF=1"},
	{ID: "lrcpc3", Extension: "LSE + LRCPC/2 + WFxT", Status: "Present (EL0)", M4Detail: "CASAL 3.25c, LDADDAL 7.0c, DMB ISH 1.59c, LDAPUR & WFET OK", Oryon: "Present", N1X: "No LRCPC3", EngineUse: "Ultra-low-overhead 128B-isolated cluster queues & WFE parking"},
	{ID: "jitwx", Extension: "DC CVAU / IC IVAU / MAP_JIT", Status: "Present (W^X)", M4Detail: "DC CVAU & IC IVAU execute in EL0; MAP_JIT requires pthread_jit_write_protect_np", Oryon: "Linux EL0 OK", N1X: "Win32 FlushIC", EngineUse: "24-reg Lua JIT toggles W^X around lua_jit_compile & ljc_flush"},
	{ID: "sve2", Extension: "Non-Streaming SVE / SVE2", Status: "Hardware Absent", M4Detail: "RDVL traps SIGILL in EL0 (SVE only inside SM=1 streaming mode)", Oryon: "Present (128b)", N1X: "Present (128b)", EngineUse: "Skipped cleanly; M4 2–3/c UMOV/INS makes NEON gathers fast"},
	{ID: "sysreg", Extension: "MRS MIDR / CTR / ID_AA64*", Status: "macOS EL0 Trap", M4Detail: "macOS kernel traps EL0 ID register reads (unlike Linux emulation)", Oryon: "Linux EL0 OK", N1X: "Win64 Trap", EngineUse: "emit_cloth skips MRS id_aa64pfr1_el1 on M4 & checks RDSVL directly"},
	{ID: "wback", Extension: "Strict ARMv8 Writeback Trap", Status: "Hardware Strict", M4Detail: "STP x6,x7,[x6,#-16]! (Rt==Rn wback) traps SIGILL on M4!", Oryon: "Tolerates", N1X: "Tolerates", EngineUse: "Found real bug at p4_bk_c+8; automated audit enforces zero hazards"},
	{ID: "unknown", Extension: "SME2 LUTI2 / CSSC / LRCPC3", Status: "Not known yet", M4Detail: "The first probe ran the wrong instruction words; corrected, not run again yet", Oryon: "Not checked again", N1X: "Absent", EngineUse: "None"},
	{ID: "cssc", Extension: "RNDR / HBC", Status: "Hardware Absent", M4Detail: "RNDR, BC.EQ trap SIGILL in EL0", Oryon: "RNDR OK", N1X: "Absent", EngineUse: "Film grain & audio noise use 3.6/c AESE+AESMC instead"},
}

// Chart 1: Apple M4 P-Core vs E-Core Resource Asymmetry
var m4AsymLabels = kit.Lits(
	"Int ALU Pipes",
	"Int MUL Pipes",
	"NEON FP32/c",
	"NEON FP16/c",
	"L1d Load B/c",
	"L1d Size (KiB/4)",
)

var m4AsymValues = []charts.Values{
	{Key: "pcore", Name: kit.Lit("Apple M4 P-Core (4× · 4.413 GHz · 16 MiB Shared L2)"), Slot: 1, Values: []float64{6.0, 2.8, 16.0, 32.0, 48.0, 32.0}},
	{Key: "ecore", Name: kit.Lit("Apple M4 E-Core (6× · 2.730 GHz · 4 MiB Shared L2)"), Slot: 2, Values: []float64{4.0, 1.0, 12.0, 24.0, 32.0, 16.0}},
}

// Chart 2: Sattolo 128B Pointer-Chase Cache & Memory Latency Ladder (4 KiB -> 256 MiB)
var m4CacheSizeLabels = []string{
	"4K", "16K", "64K", "128K", "192K", "256K", "512K", "1M", "2M", "4M", "8M", "12M", "16M", "24M", "32M", "48M", "64M", "128M", "256M",
}

var m4CacheLatencySeries = []charts.Series{
	{
		Key:  "m4_p",
		Name: kit.Lit("M4 P-Core (128K L1d · 16M L2 · 72–90 ns DRAM)"),
		Slot: 1,
		Points: []charts.Point{
			{X: 0, Y: 1.46}, {X: 1, Y: 1.44}, {X: 2, Y: 1.44}, {X: 3, Y: 1.30},
			{X: 4, Y: 6.53}, {X: 5, Y: 5.73}, {X: 6, Y: 5.24}, {X: 7, Y: 5.02},
			{X: 8, Y: 4.87}, {X: 9, Y: 6.03}, {X: 10, Y: 6.72}, {X: 11, Y: 8.96},
			{X: 12, Y: 12.91}, {X: 13, Y: 30.57}, {X: 14, Y: 45.72}, {X: 15, Y: 63.74},
			{X: 16, Y: 72.00}, {X: 17, Y: 84.68}, {X: 18, Y: 89.85},
		},
	},
	{
		Key:  "m4_e",
		Name: kit.Lit("M4 E-Core (64K L1d · 4M L2 · 267–289 ns DRAM)"),
		Slot: 2,
		Points: []charts.Point{
			{X: 0, Y: 1.13}, {X: 1, Y: 1.14}, {X: 2, Y: 1.14}, {X: 3, Y: 5.82},
			{X: 4, Y: 6.26}, {X: 5, Y: 6.24}, {X: 6, Y: 7.00}, {X: 7, Y: 6.80},
			{X: 8, Y: 36.76}, {X: 9, Y: 146.65}, {X: 10, Y: 266.96}, {X: 11, Y: 269.33},
			{X: 12, Y: 268.75}, {X: 13, Y: 266.76}, {X: 14, Y: 270.63}, {X: 15, Y: 273.02},
			{X: 16, Y: 274.75}, {X: 17, Y: 281.49}, {X: 18, Y: 289.15},
		},
	},
}

// Chart 3: 16 KiB-Page TLB Reach Ladder (16 -> 8192 Pages = 256 KiB -> 128 MiB)
var m4TLBLabels = []string{"16p", "32p", "64p", "128p", "256p", "512p", "1024p", "1536p", "2048p", "3072p", "4096p", "6144p", "8192p"}

var m4TLBSeries = []charts.Series{
	{
		Key:  "m4_tlb_p",
		Name: kit.Lit("M4 P-Core (128p=2M L1 · 3072p=48 MiB L2 STLB)"),
		Slot: 1,
		Points: []charts.Point{
			{X: 0, Y: 0.14}, {X: 1, Y: 0.70}, {X: 2, Y: 0.70}, {X: 3, Y: 0.68},
			{X: 4, Y: 2.12}, {X: 5, Y: 2.54}, {X: 6, Y: 2.78}, {X: 7, Y: 7.58},
			{X: 8, Y: 7.19}, {X: 9, Y: 7.60}, {X: 10, Y: 12.86}, {X: 11, Y: 12.76},
			{X: 12, Y: 12.82},
		},
	},
	{
		Key:  "m4_tlb_e",
		Name: kit.Lit("M4 E-Core (128p=2M L1 · 2048p=32 MiB L2 STLB)"),
		Slot: 2,
		Points: []charts.Point{
			{X: 0, Y: 1.13}, {X: 1, Y: 1.08}, {X: 2, Y: 1.11}, {X: 3, Y: 1.13},
			{X: 4, Y: 3.21}, {X: 5, Y: 3.45}, {X: 6, Y: 8.42}, {X: 7, Y: 8.65},
			{X: 8, Y: 9.12}, {X: 9, Y: 16.66}, {X: 10, Y: 19.85}, {X: 11, Y: 27.67},
			{X: 12, Y: 30.05},
		},
	},
}

// Chart 4: Single-Core & Multi-Core Streaming Memory Bandwidth (GB/s)
var m4BWLabels = kit.Lits("1P L1", "1P L2", "1P DRAM", "1E L1", "1E L2", "1E DRAM", "4P DRAM", "10T DRAM")

var m4BWValues = []charts.Values{
	{Key: "ldp", Name: kit.Lit("Read (LDP Q)"), Slot: 1, Values: []float64{209.8, 122.1, 69.2, 147.4, 55.4, 20.8, 53.1, 104.8}},
	{Key: "stp", Name: kit.Lit("Write (STP Q)"), Slot: 4, Values: []float64{139.4, 139.8, 94.0, 55.8, 35.5, 37.1, 82.7, 84.8}},
	{Key: "stnp", Name: kit.Lit("Non-Temp (STNP Q)"), Slot: 2, Values: []float64{139.7, 140.1, 93.4, 34.0, 24.7, 33.6, 82.1, 88.5}},
	{Key: "dczva", Name: kit.Lit("Zero Line (DC ZVA 64B)"), Slot: 3, Values: []float64{271.2, 277.7, 147.0, 68.1, 68.2, 63.4, 125.8, 101.0}},
}

// Chart 5: Hot-Path Micro-Kernel Speedups on Apple M4 P-Core vs E-Core
var m4KernelLabels = kit.Lits(
	"Cloth GEMM: SME FMOPA vs NEON",
	"Film Grain: AESE+AESMC vs Wang",
	"Morton 8->16b: PMULL vs Shift",
	"TAA 1/8 Blend: URHADD vs Widen",
	"XRGB Unpack: 1-Reg TBL vs Shift",
	"Recip: FDIV.4S vs FRECPE+1NR",
	"Inv Sqrt: FRSQRTE+1NR vs FSQRT",
)

var m4KernelValues = []charts.Values{
	{Key: "p_gain", Name: kit.Lit("Apple M4 P-Core Speedup (x)"), Slot: 1, Values: []float64{14.20, 7.30, 4.50, 4.00, 3.75, 2.31, 1.31}},
	{Key: "e_gain", Name: kit.Lit("Apple M4 E-Core Speedup (x)"), Slot: 2, Values: []float64{6.70, 7.80, 3.33, 3.71, 3.33, 1.40, 1.44}},
}

// Chart 6: Coherency Bounce Latency (ns/hop) & Shared SME Unit Scaling
var m4C2CLabels = kit.Lits("P <-> P (16M L2)", "E <-> E (BG)", "P <-> E (Cross-Cluster)")
var m4C2CValues = []charts.Values{
	{Key: "ns", Name: kit.Lit("Atomic Cache-Line Bounce (ns/hop)"), Slot: 3, Values: []float64{31.4, 252.2, 269.1}},
}

var m4SMEScaleLabels = kit.Lits("1 P-Core (4.8M ops)", "2 P-Cores (1.98x)", "4 P-Cores (3.90x)", "1 E-Core (1.60x)")
var m4SMEScaleValues = []charts.Values{
	{Key: "ms", Name: kit.Lit("Time for 4.8M FMOPA per thread (ms): twice the threads, twice the time"), Slot: 2, Values: []float64{1.28, 2.53, 5.00, 2.04}},
}

// Measured on the Mac mini (M4, macOS 26.1) with --bench: rebuilt shoothouse, --fx-ultra.
var m4ThreadLabels = kit.Lits("1", "2", "4", "6", "8", "10")

var m4ThreadValues = []charts.Values{
	{Key: "fps", Name: kit.Lit("Frames per second, 720p"), Slot: 4, Values: []float64{23, 47, 79, 96, 108, 119}},
}

var m4ResLabels = kit.Lits("360p", "720p", "900p", "1080p", "1440p", "4K")

var m4ResValues = []charts.Values{
	{Key: "fps", Name: kit.Lit("Frames per second, 10 threads"), Slot: 4, Values: []float64{152, 120, 97, 80, 53, 27}},
}

var m4PhaseLabels = kit.Lits("Shade and raster", "Cloth banners", "Colour, sharpen, grain", "Temporal filter", "Sort triangles", "Fog and marks: gather", "Vertices", "Fog and marks: mix", "Shadow map", "Rest and hand-over")

var m4Phase720 = []charts.Values{
	{Key: "ms", Name: kit.Lit("Milliseconds per frame, 720p"), Slot: 4, Values: []float64{5.21, 1.70, 0.58, 0.49, 0.33, 0.23, 0.18, 0.14, 0.08, 1.05}},
}

var m4Phase4K = []charts.Values{
	{Key: "ms", Name: kit.Lit("Milliseconds per frame, 4K"), Slot: 4, Values: []float64{25.14, 1.89, 4.66, 4.08, 0.41, 0.81, 0.17, 0.90, 0.09, 1.36}},
}

var m4PortRows = [][]string{
	{"Program file", "ELF64, written by the emitter", "Mach-O with segments, chained fixups and an ad-hoc signature, written by the emitter"},
	{"Operating system", "Linux system calls", "The same calls end in one trampoline that keeps every register and calls libSystem"},
	{"Threads and waiting", "clone, futex, one core per thread", "pthread, os_sync_wait_on_address, service classes: threads 0 to 3 ask for P-cores, 4 to 9 for E-cores"},
	{"Work queues", "Three, one per cluster of six cores", "Two, 128 bytes apart: P-cores get 40 parts of the tiles, six E-cores 24"},
	{"Lua compiler", "Writes and runs the same page", "MAP_JIT: a page is writable or runnable, switched twice per script"},
	{"Window", "Wayland messages over a socket", "The same messages are read in the program and turned into AppKit and Core Animation calls"},
	{"Sound", "PulseAudio messages over a socket", "The same mixer fills Core Audio buffers, 48 kHz stereo"},
	{"Cloth network", "SME unit of each Prime cluster", "One P-core at a time on the SME unit the four P-cores share"},
	{"Register x18", "Used by the engine", "Belongs to the system: never written, checked at build time"},
}

var m4BugRows = [][]string{
	{"Illegal instruction in the shading phase", "A store that also moves the register it stores (stp x6, x7, [x6, #-16]!). Oryon and N1X accept it, Apple's cores do not.", "Two plain stores. The build now refuses any instruction of this kind."},
	{"Crash with --phys-sim --ppm", "Without x18 the colour pass keeps its output address in x22, and x22 was also its last row.", "The last row moved to x25. Same picture as on Oryon, to the bit."},
	{"Crash as soon as a window with sound opened", "The Mac loader wrote the table of sound clips in another layout than the mixer reads.", "The mixer's layout. 300 pictures with sound and a scripted player run through."},
	{"The window crashed at its first event", "The name of the run loop mode was a string that macOS frees when its pool is emptied, before the first event was asked for.", "The program owns the string. The test loader now lets such strings die too."},
	{"15 seconds of standstill at the start", "Core Audio took that long to start on a locked Mac with its display asleep, and the main thread waited.", "A thread of its own starts the sound."},
	{"Another checksum from run to run after shots", "Not a fault of the port: floor reflections read other tiles while bullet marks were still being painted into them. Rare on Oryon, frequent with ten threads.", "Marks are painted with the shading of a tile. 126 runs, one picture."},
	{"Exit handlers of the system ran while threads were still drawing", "The import _exit was bound to C's exit.", "Every import keeps its own name."},
	{"The window waited a fixed 4 ms per picture", "No link to the refresh rate of the screen.", "The rate is asked from the display; 60 Hz if it does not say."},
	{"Showroom with sound, --no-audio without effect", "The Mac host started sound without asking the engine.", "Same rule as on Linux."},
	{"Slow mouse movements got lost", "Movements were cut to whole pixels.", "Fractions of 1/256 pixel are kept."},
}
