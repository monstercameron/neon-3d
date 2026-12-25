package ui

import (
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
)

// N1XISARow captures measured latency & throughput across Cortex-X925, Cortex-A725, and Qualcomm Oryon Prime.
type N1XISARow struct {
	ID       string
	Category string
	Insn     string
	X925Lat  string
	X925TP   string
	A725Lat  string
	A725TP   string
	OryonTP  string
	Verdict  string
	Delta    string
}

var n1xISARows = []N1XISARow{
	{ID: "add", Category: "Scalar ALU", Insn: "ADD reg / #imm (64b)", X925Lat: "1.00c", X925TP: "8.0/c (8 pipes)", A725Lat: "1.00c", A725TP: "4.0/c (4 pipes)", OryonTP: "5.85/c (0.89c fold)", Verdict: "KEEP", Delta: "1.37x wider ALU, no imm fold"},
	{ID: "mul", Category: "Scalar ALU", Insn: "MUL (32b & 64b)", X925Lat: "2.00c", X925TP: "4.0/c (4 pipes)", A725Lat: "2.00c", A725TP: "2.0/c (2 pipes)", OryonTP: "2.00/c (3c lat)", Verdict: "KEEP", Delta: "2.0x MUL tp, 1c lower lat"},
	{ID: "madd", Category: "Scalar ALU", Insn: "MADD (64b, acc-fwd)", X925Lat: "1.00c", X925TP: "2.0/c (2 pipes)", A725Lat: "1.00c", A725TP: "1.0/c", OryonTP: "1.21/c (3c lat)", Verdict: "ADOPT", Delta: "1-cycle accum forward!"},
	{ID: "clz", Category: "Scalar ALU", Insn: "CLZ / RBIT / REV (64b)", X925Lat: "1.00c", X925TP: "8.0/c", A725Lat: "1.00c", A725TP: "4.0/c", OryonTP: "5.85/c", Verdict: "KEEP", Delta: "Full 8-wide ALU"},
	{ID: "bfi", Category: "Scalar ALU", Insn: "BFI / UBFX / CSEL", X925Lat: "2c / 1c", X925TP: "4.0 / 6.0", A725Lat: "1.00c", A725TP: "4.0/c", OryonTP: "5.85 / 3.61", Verdict: "KEEP", Delta: "BFI 2c on X925; CSEL 6-wide"},
	{ID: "crc", Category: "Scalar ALU", Insn: "CRC32CX (8B)", X925Lat: "1.00c", X925TP: "2.0/c (16 B/c)", A725Lat: "1.00c", A725TP: "1.0/c (8 B/c)", OryonTP: "1.00/c (3c lat)", Verdict: "ADOPT", Delta: "2.0x tp, 3x lower lat"},
	{ID: "udiv", Category: "Scalar ALU", Insn: "UDIV (32b / 64b)", X925Lat: "9c / 17c", X925TP: "0.20/c", A725Lat: "9c / 15c", A725TP: "0.20/c", OryonTP: "0.50/c (9c lat)", Verdict: "TRAP / SKIP", Delta: "2.5x slower int div"},
	{ID: "ldadd", Category: "Atomic", Insn: "LDADDAL / CASAL / SWPAL (L1)", X925Lat: "13-14c", X925TP: "0.08/c", A725Lat: "8-16c", A725TP: "0.06-0.13/c", OryonTP: "0.05/c (18.3c)", Verdict: "ADOPT", Delta: "1.4x faster LSE; batch per-phase!"},
	{ID: "ldxr", Category: "Atomic", Insn: "LDXR+ADD+STXR / LDAR / LDAPR", X925Lat: "19c / 4c", X925TP: "0.05/c", A725Lat: "19c / 4c", A725TP: "0.05/c", OryonTP: "7c / 3c", Verdict: "KEEP", Delta: "Always prefer LSE over LL/SC"},
	{ID: "stlr", Category: "Atomic", Insn: "STLR / DMB ISH / ISB", X925Lat: "0.5c / 8c / 24c", X925TP: "2.0 / 0.13 / 0.04", A725Lat: "0.5c / 14c / 31c", A725TP: "2.0 / 0.07 / 0.03", OryonTP: "1.0 / 0.50 (2c)", Verdict: "CONDITIONAL", Delta: "STLR 2x; DMB ISH 4x slower!"},
	{ID: "fpsc", Category: "FP32 Scalar", Insn: "FADD / FMADD / FCSEL (S)", X925Lat: "2.00c", X925TP: "6.0/c", A725Lat: "2.00c", A725TP: "2.0/c", OryonTP: "4.0/c (3c lat)", Verdict: "KEEP", Delta: "1.5x wider, 1c lower lat"},
	{ID: "fdivsc", Category: "FP32 Scalar", Insn: "FDIV (S) / FSQRT (S)", X925Lat: "8.00c", X925TP: "1.0 / 1.0", A725Lat: "8.00c", A725TP: "1.0 / 1.0", OryonTP: "1.0 / 0.5 (8/10c)", Verdict: "KEEP", Delta: "2x faster scalar FSQRT"},
	{ID: "fadd4s", Category: "FP32 NEON", Insn: "FADD.4S / FMAXNM.4S", X925Lat: "2.00c", X925TP: "6.0/c (24 FP32/c)", A725Lat: "2.00c", A725TP: "2.0/c (8 FP32/c)", OryonTP: "4.00/c (16 FP32/c)", Verdict: "KEEP", Delta: "1.50x wider, 1c faster"},
	{ID: "fmul4s", Category: "FP32 NEON", Insn: "FMUL.4S / FADDP.4S", X925Lat: "3.00c", X925TP: "4.0 / 6.0", A725Lat: "3.00c", A725TP: "2.0/c", OryonTP: "4.00/c (4c/3c)", Verdict: "KEEP", Delta: "1c lower FMUL lat"},
	{ID: "fmla4s", Category: "FP32 NEON", Insn: "FMLA.4S (acc-fwd / mul-in)", X925Lat: "2c / 4c", X925TP: "6.0/c (24 FMA/c)", A725Lat: "2c / 4c", A725TP: "2.0/c (8 FMA/c)", OryonTP: "4.00/c (3c/4c)", Verdict: "ADOPT", Delta: "1.50x wider, 1c faster acc"},
	{ID: "fmaxv", Category: "FP32 NEON", Insn: "FMAXV.4S", X925Lat: "6.00c", X925TP: "3.0/c", A725Lat: "6.00c", A725TP: "1.0/c", OryonTP: "4.00/c (3c lat)", Verdict: "CONDITIONAL", Delta: "2x higher horiz-reduce lat"},
	{ID: "fdiv4s", Category: "FP32 NEON", Insn: "FDIV.4S / FSQRT.4S", X925Lat: "11.0c", X925TP: "0.25/c (1 FP32/c)", A725Lat: "11.0c", A725TP: "0.25/c", OryonTP: "1.00 / 0.50", Verdict: "TRAP / SKIP", Delta: "TRAP: 4x slower FDIV.4S!"},
	{ID: "frecpe", Category: "FP32 NEON", Insn: "FRECPE.4S / FRSQRTE.4S", X925Lat: "4.00c", X925TP: "2.0/c (8 FP32/c)", A725Lat: "4.00c", A725TP: "0.50/c", OryonTP: "1.00/c (3c, RPRES)", Verdict: "ADOPT", Delta: "5.15x/8.35x faster than FDIV/FSQRT!"},
	{ID: "frecps", Category: "FP32 NEON", Insn: "FRECPS.4S / FRSQRTS.4S", X925Lat: "4.00c", X925TP: "6.0/c", A725Lat: "4.00c", A725TP: "2.0/c", OryonTP: "4.00/c (4c lat)", Verdict: "ADOPT", Delta: "Full 6-pipe NR step"},
	{ID: "fcvt", Category: "FP32 NEON", Insn: "FCVTZS / SCVTF / FRINTN .4S", X925Lat: "4.00c", X925TP: "2.0/c", A725Lat: "4.00c", A725TP: "0.50/c", OryonTP: "4.00/c (3c lat)", Verdict: "CONDITIONAL", Delta: "BOTTLENECK: 2/c X925, 0.5/c A725!"},
	{ID: "fmla8h", Category: "FP16 / FHM", Insn: "FADD.8H / FMLA.8H / FMLAL", X925Lat: "2.00c", X925TP: "6.0/c (48 FP16/c)", A725Lat: "2.00c", A725TP: "2.0/c (16 FP16/c)", OryonTP: "4.00/c (32 FP16/c)", Verdict: "ADOPT", Delta: "1.50x peak FP16"},
	{ID: "fdiv8h", Category: "FP16 / FHM", Insn: "FDIV.8H / FSQRT.8H", X925Lat: "13.0c", X925TP: "0.13/c (1 FP16/c)", A725Lat: "13.0c", A725TP: "0.13/c", OryonTP: "1.00 / 0.50", Verdict: "TRAP / SKIP", Delta: "TRAP: 8x slower FDIV.8H!"},
	{ID: "frecpe8h", Category: "FP16 / FHM", Insn: "FRECPE.8H / FRSQRTE.8H", X925Lat: "6.00c", X925TP: "1.0/c (8 FP16/c)", A725Lat: "6.00c", A725TP: "0.25/c", OryonTP: "1.00/c (3c)", Verdict: "ADOPT", Delta: "8x faster than FDIV.8H"},
	{ID: "fcvtn", Category: "FP16 / FHM", Insn: "FCVTN (4S->4H) / FCVTL", X925Lat: "4.00c", X925TP: "2.0/c", A725Lat: "4.00c", A725TP: "0.50/c", OryonTP: "4.00/c (3c)", Verdict: "CONDITIONAL", Delta: "2/c X925, 0.5/c A725"},
	{ID: "udot", Category: "DotProd / Matrix", Insn: "UDOT / SDOT / USDOT .4S", X925Lat: "1.00c", X925TP: "4.0/c (64 MAC/c)", A725Lat: "1.00c", A725TP: "2.0/c (32 MAC/c)", OryonTP: "4.00/c (2c lat)", Verdict: "CONDITIONAL", Delta: "1c accum; 1.21x bilinear w/ load+store (0% frame, reverted); USDOT 2.56x 3x3 mat"},
	{ID: "smmla", Category: "DotProd / Matrix", Insn: "UMMLA / SMMLA (32 MAC)", X925Lat: "1.00c", X925TP: "4.0/c (128 MAC/c)", A725Lat: "1.00c", A725TP: "2.0/c (64 MAC/c)", OryonTP: "4.00/c (2c lat)", Verdict: "CONDITIONAL", Delta: "1c accum lat!"},
	{ID: "bfdot", Category: "DotProd / Matrix", Insn: "BFDOT.4S / BFMMLA", X925Lat: "3c / 4c", X925TP: "4.0 / 3.0 (48 FMA/c)", A725Lat: "2c / 3c", A725TP: "2.0 / 2.0", OryonTP: "4.0 / 2.0 (8c)", Verdict: "CONDITIONAL", Delta: "1.50x BFMMLA, 2x lower lat"},
	{ID: "urhadd", Category: "NEON Int / Perm", Insn: "ADD / UMIN / UHADD / URHADD / CNT", X925Lat: "2.00c", X925TP: "6.0/c (96 B/c)", A725Lat: "2.00c", A725TP: "2.0/c (32 B/c)", OryonTP: "4.00/c (64 B/c)", Verdict: "ADOPT", Delta: "1.50x TAA blend width (2.01x)"},
	{ID: "mul4s", Category: "NEON Int / Perm", Insn: "MUL.4S / MLA.4S (acc-fwd)", X925Lat: "4c / 1.5c", X925TP: "2.8 / 4.0", A725Lat: "4c / 1c", A725TP: "1.0 / 1.0", OryonTP: "4.0 / 4.0 (3/2c)", Verdict: "KEEP", Delta: "UDOT only 1.21x w/ load+store (0% frame)"},
	{ID: "umaxv", Category: "NEON Int / Perm", Insn: "UMAXV.16B / UMINV.4S", X925Lat: "6.00c", X925TP: "2.0/c", A725Lat: "6.00c", A725TP: "0.50/c", OryonTP: "4.00/c (2c lat)", Verdict: "CONDITIONAL", Delta: "3x higher lat; beats 2x V->GPR"},
	{ID: "tbl12", Category: "NEON Int / Perm", Insn: "TBL.16B (1-reg & 2-reg)", X925Lat: "2.00c", X925TP: "6.0/c (96 B/c)", A725Lat: "2.00c", A725TP: "2.0/c (32 B/c)", OryonTP: "4.00/c (64 B/c)", Verdict: "ADOPT", Delta: "3.44x vs USHR+AND unpack!"},
	{ID: "tbl34", Category: "NEON Int / Perm", Insn: "TBL.16B (3-reg / 4-reg)", X925Lat: "4.00c", X925TP: "3.0 / 2.0", A725Lat: "4.00c", A725TP: "1.0 / 0.67", OryonTP: "1.33 / 1.33", Verdict: "CONDITIONAL", Delta: "2.2x faster 3-reg TBL"},
	{ID: "ext", Category: "NEON Int / Perm", Insn: "TRN1 / ZIP1 / UZP1 / EXT / DUP(V)", X925Lat: "2.00c", X925TP: "6.0/c", A725Lat: "2.00c", A725TP: "2.0/c", OryonTP: "4.00/c", Verdict: "KEEP", Delta: "Full 6-wide permute"},
	{ID: "umov", Category: "NEON Xfer", Insn: "UMOV (V->W) / INS / DUP (W->V)", X925Lat: "4.00c", X925TP: "1.0/c", A725Lat: "4.00c", A725TP: "2.0 / 1.0", OryonTP: "2.0/c (4.5c)", Verdict: "TRAP / SKIP", Delta: "SINGLE 1/c cross-domain pipe!"},
	{ID: "eor3", Category: "Crypto / Hash", Insn: "EOR3 / BCAX / RAX1 (SHA3)", X925Lat: "2.00c", X925TP: "6.0/c (96 B/c)", A725Lat: "2.00c", A725TP: "2.0/c", OryonTP: "4.00/c", Verdict: "ADOPT", Delta: "1.50x wider"},
	{ID: "aese", Category: "Crypto / Hash", Insn: "AESE+AESMC (fused) / SM4E / SM3", X925Lat: "2c / 4c / 2c", X925TP: "4.0 / 1.0 / 1.0", A725Lat: "2c / 4c / 2c", A725TP: "2.0 / 1.0 / 1.0", OryonTP: "3.56 (3.3c)", Verdict: "ADOPT", Delta: "38.6x vs Wang grain PRNG!"},
	{ID: "pmull", Category: "Crypto / Hash", Insn: "PMULL (8B->8H & 1D->1Q)", X925Lat: "2.00c", X925TP: "4.0/c", A725Lat: "2.00c", A725TP: "1.0/c", OryonTP: "4.00/c (3c lat)", Verdict: "ADOPT", Delta: "3.1x faster Morton than BDEP!"},
	{ID: "rdm", Category: "RDM / FCMA", Insn: "SQRDMLAH.8H / FCMLA.4S", X925Lat: "2.00c", X925TP: "3.5 / 5.5", A725Lat: "3c / 2c", A725TP: "1.0 / 2.0", OryonTP: "4.00/c", Verdict: "CONDITIONAL", Delta: "Fast 2D rotation & Q15"},
	{ID: "sve_fmla", Category: "SVE2 (128b)", Insn: "SVE2 FADD/FMLA.S/H/TBL/EOR3/HISTCNT", X925Lat: "2.00c", X925TP: "6.0/c (24-48/c)", A725Lat: "2.00c", A725TP: "2.0/c", OryonTP: "4.00/c", Verdict: "ADOPT", Delta: "Full 6-pipe SVE2!"},
	{ID: "sve_gath", Category: "SVE2 (128b)", Insn: "SVE2 LD1W / LD1B Gather (4-lane)", X925Lat: "-", X925TP: "0.81/c (3.2 ln/c)", A725Lat: "-", A725TP: "0.26/c", OryonTP: "0.33/c", Verdict: "ADOPT", Delta: "3.02x vs UMOV+LDR+INS!"},
	{ID: "sve_scat", Category: "SVE2 (128b)", Insn: "SVE2 ST1W Scatter / WHILELO", X925Lat: "-", X925TP: "0.28 / 2.0", A725Lat: "-", A725TP: "0.25 / 1.0", OryonTP: "0.48 / 1.0", Verdict: "CONDITIONAL", Delta: "2x faster WHILELO"},
	{ID: "sve_bext", Category: "SVE2-BitPerm", Insn: "SVE2 BEXT / BDEP / BGRP .S", X925Lat: "6.00c", X925TP: "0.50/c", A725Lat: "4.50c", A725TP: "0.50/c", OryonTP: "ABSENT", Verdict: "CONDITIONAL", Delta: "N1X-only (PMULL beats BDEP 3.1x)"},
	{ID: "ldrq", Category: "L1 Load/Store", Insn: "LDR Q / LD1[lane] / LD2 / LD3", X925Lat: "4.0c", X925TP: "4.0 / 4.0 / 2.0 / 1.33", A725Lat: "4.3c", A725TP: "2.8 / 1.9 / 1.0 / 0.34", OryonTP: "3.8 / 3.8 / 1.0 / 1.0", Verdict: "ADOPT", Delta: "Full 64 B/c L1 loads"},
	{ID: "ld4", Category: "L1 Load/Store", Insn: "LD4.16B / ST2 / ST3 / ST4.16B", X925Lat: "-", X925TP: "0.74 / 0.38 / 0.32 / 0.19", A725Lat: "-", A725TP: "0.25 / 1.0 / 0.34 / 0.33", OryonTP: "0.31 / 1.0 / 0.67 / 0.31", Verdict: "TRAP / SKIP", Delta: "NEVER use ST2/ST3/ST4!"},
}

// Graph: Cortex-X925 vs Cortex-A725 Execution & Load Width (3x SIMD asymmetry)
var n1xAsymLabels = kit.Lits(
	"Int ALU Pipes",
	"Int MUL Pipes",
	"NEON FP32/c",
	"NEON FP16/c",
	"L1d Load B/c",
	"ROB Entries / 12",
)

var n1xAsymValues = []charts.Values{
	{
		Key:    "x925",
		Name:   kit.Lit("Cortex-X925 (cpu5-9, 15-19 · 3.61 GHz · 2 MiB L2)"),
		Slot:   1,
		Values: []float64{8, 4, 24, 48, 64.0, 64.0},
	},
	{
		Key:    "a725",
		Name:   kit.Lit("Cortex-A725 (cpu0-4, 10-14 · 2.80 GHz · 512 KiB L2)"),
		Slot:   2,
		Values: []float64{4, 2, 8, 16, 44.8, 18.7},
	},
}

// Graph: Verified Hot-Path ISA Replacements & Proven Traps on Cortex-X925 (Tasks B-H)
var n1xTaskSpeedupLabels = kit.Lits(
	"FRSQRTE+1NR vs FSQRT+FDIV",
	"FRECPE+1NR vs FDIV.4S",
	"1-Reg TBL XRGB Unpack",
	"SVE2 LD1W 3x Tex Gather",
	"1-Reg TBL + UDOT Bilinear (L/S)",
	"PMULL 8->16b Morton",
	"FP16 ACES+Gamma (0-NR)",
	"UHADD/URHADD 3-Insn TAA",
	"FP16 ACES+Gamma (1-NR)",
	"TRAP: SVE2 BDEP vs Shift/OR",
)

var n1xTaskSpeedupValues = []charts.Values{
	{Key: "x", Name: kit.Lit("Measured Cortex-X925 Speedup (x, >1.0 = Faster; AESE Grain = 38.6x)"), Slot: 3, Values: []float64{8.35, 5.15, 3.44, 3.02, 1.21, 2.49, 2.49, 2.01, 1.83, 0.80}},
}

// N1XExtRow captures EL0 ISA extension availability vs Qualcomm Oryon.
type N1XExtRow struct {
	ID        string
	Extension string
	Status    string
	N1XDetail string
	Oryon     string
	EngineUse string
}

var n1xExtRows = []N1XExtRow{
	{ID: "sve2", Extension: "SVE2 (VL=128b)", Status: "Present (EL0)", N1XDetail: "RDVL=16B, 6 pipes X925 / 2 pipes A725", Oryon: "Present (16B)", EngineUse: "2.5x faster LD1W gather on X925"},
	{ID: "bitperm", Extension: "SVE2-BitPerm (BEXT/BDEP)", Status: "Present (EL0)", N1XDetail: "BEXT.S OK (6c lat, 0.5/c)", Oryon: "Absent", EngineUse: "Direct Morton Z-order bit scatter/gather"},
	{ID: "dczva", Extension: "DC ZVA (64B Zero Line)", Status: "Present (EL0)", N1XDetail: "DCZID=0x4, 210.5 GB/s L1d, 187.9 GB/s L2", Oryon: "Present (64B)", EngineUse: "Fast tile/Z-buffer zeroing on Win64"},
	{ID: "cntvct", Extension: "CNTVCT_EL0 / CNTFRQ_EL0", Status: "Present (EL0)", N1XDetail: "1.000 GHz exact 1.00 ns architectural tick", Oryon: "19.2 MHz (52ns)", EngineUse: "52x finer cycle-free wall timer"},
	{ID: "fp16", Extension: "FP16 (.8H) + FHM (FMLAL)", Status: "Present (EL0)", N1XDetail: "6 pipes X925 (48 FP16 FMA/c), 2c lat", Oryon: "Present (32/c)", EngineUse: "Huge post-FX / Kawase Bloom / GTAO win"},
	{ID: "i8mm", Extension: "DotProd + I8MM + BF16", Status: "Present (EL0)", N1XDetail: "1c accum lat UDOT (64/c) & USMMLA (128/c)", Oryon: "Present (2c)", EngineUse: "USDOT 2.56x AoS 3x3 mat; UDOT bilinear (1.21x L/S) reverted (0% frame)"},
	{ID: "crypto", Extension: "AES + PMULL + SHA3 + SM3/SM4", Status: "Present (EL0)", N1XDetail: "AESE+AESMC 2c/3.69/c; EOR3 6/c; SM3/4 OK", Oryon: "Present", EngineUse: "1-round AES film grain PRNG & PMULL Morton"},
	{ID: "wfet", Extension: "FEAT_WFxT (WFET)", Status: "Present (EL0)", N1XDetail: "Executes cleanly in EL0 on X925 + A725", Oryon: "Present", EngineUse: "Timed low-power worker spin wait"},
	{ID: "afp", Extension: "FEAT_AFP (FPCR.AH/FIZ/NEP)", Status: "Present (EL0)", N1XDetail: "FPCR writable mask 0x3080007 (AH/FZ/FZ16)", Oryon: "Present", EngineUse: "FZ/FZ16 prevents denormal microcode stalls"},
	{ID: "rpres", Extension: "FEAT_RPRES (12b FRECPE)", Status: "Hardware Absent", N1XDetail: "ISAR2.RPRES=0 -> FRECPE stays 8.50b / 16.99b", Oryon: "Present (22.5b)", EngineUse: "CRITICAL: 1-NR loses 5.5 bits vs Oryon!"},
	{ID: "sme", Extension: "SME / SME2 (512b ZA)", Status: "Hardware Absent", N1XDetail: "PFR1.SME=0 -> RDSVL & SMSTART trap 0xC000001D", Oryon: "SME v1 (512b)", EngineUse: "NEON-only (already beat Oryon SME 6x)"},
	{ID: "f32mm", Extension: "SVE F32MM (FMMLA.S)", Status: "Hardware Absent", N1XDetail: "FMMLA z0.s traps 0xC000001D in EL0", Oryon: "Absent", EngineUse: "Use NEON/SVE2 6-pipe FMLA.S (24 FMA/c)"},
	{ID: "lrcpc3", Extension: "LRCPC3 / RNDR / CSSC / HBC", Status: "Hardware Absent", N1XDetail: "LRCPC2 OK; LDIAPP, RNDR, SMAX, BC.EQ trap", Oryon: "LRCPC3+RNDR", EngineUse: "Use LDAPR/LDAPUR (RCPC2) & AES PRNG"},
	{ID: "icivau", Extension: "IC IVAU / CTR_EL0 / MIDR_EL1", Status: "Windows EL0 Trap", N1XDetail: "DC CVAU OK; IC IVAU traps (SCTLR.UCI=0)", Oryon: "Linux EL0 OK", EngineUse: "Lua JIT calls Win32 FlushInstructionCache"},
}

// Chart A: Cache & Memory Latency Ladder (4 KiB -> 256 MiB)
var n1xCacheSizeLabels = []string{
	"4K", "16K", "64K", "128K", "256K", "512K", "768K", "1M", "2M", "4M", "8M", "12M", "16M", "24M", "48M", "64M", "128M", "256M",
}

var n1xCacheLatencySeries = []charts.Series{
	{
		Key:  "x925_c0",
		Name: kit.Lit("X925 Cluster 0 (2M L2, 8M L3)"),
		Slot: 1,
		Points: []charts.Point{
			{X: 0, Y: 1.19}, {X: 1, Y: 1.17}, {X: 2, Y: 1.19}, {X: 3, Y: 1.43},
			{X: 4, Y: 1.59}, {X: 5, Y: 2.12}, {X: 6, Y: 4.27}, {X: 7, Y: 4.49},
			{X: 8, Y: 5.40}, {X: 9, Y: 7.06}, {X: 10, Y: 7.31}, {X: 11, Y: 7.92},
			{X: 12, Y: 9.42}, {X: 13, Y: 63.23}, {X: 14, Y: 139.53}, {X: 15, Y: 142.03},
			{X: 16, Y: 143.28}, {X: 17, Y: 140.38},
		},
	},
	{
		Key:  "x925_c1",
		Name: kit.Lit("X925 Cluster 1 (2M L2, 16M L3)"),
		Slot: 2,
		Points: []charts.Point{
			{X: 0, Y: 1.28}, {X: 1, Y: 1.18}, {X: 2, Y: 1.10}, {X: 3, Y: 1.59},
			{X: 4, Y: 1.72}, {X: 5, Y: 1.94}, {X: 6, Y: 4.31}, {X: 7, Y: 4.49},
			{X: 8, Y: 5.16}, {X: 9, Y: 6.66}, {X: 10, Y: 7.31}, {X: 11, Y: 8.08},
			{X: 12, Y: 7.22}, {X: 13, Y: 126.90}, {X: 14, Y: 145.08}, {X: 15, Y: 145.82},
			{X: 16, Y: 132.25}, {X: 17, Y: 131.71},
		},
	},
	{
		Key:  "a725_c0",
		Name: kit.Lit("A725 Cluster 0 (512K L2, 8M L3)"),
		Slot: 3,
		Points: []charts.Point{
			{X: 0, Y: 1.57}, {X: 1, Y: 1.53}, {X: 2, Y: 1.64}, {X: 3, Y: 3.51},
			{X: 4, Y: 3.52}, {X: 5, Y: 3.93}, {X: 6, Y: 4.47}, {X: 7, Y: 5.00},
			{X: 8, Y: 5.95}, {X: 9, Y: 6.42}, {X: 10, Y: 8.50}, {X: 11, Y: 18.47},
			{X: 12, Y: 45.37}, {X: 13, Y: 97.46}, {X: 14, Y: 140.63}, {X: 15, Y: 150.40},
			{X: 16, Y: 171.61}, {X: 17, Y: 180.82},
		},
	},
}

// Chart B: OoO ROB / Execution Window Probe (ns per DRAM miss pair vs NOP distance)
var n1xROBLabels = []string{"0", "64", "128", "192", "256", "320", "384", "448", "512", "640", "768", "896", "1024", "1280", "1536"}

var n1xROBSeries = []charts.Series{
	{
		Key:  "x925_rob",
		Name: kit.Lit("Cortex-X925 (~768-entry ROB)"),
		Slot: 1,
		Points: []charts.Point{
			{X: 0, Y: 26.1}, {X: 1, Y: 42.8}, {X: 2, Y: 55.8}, {X: 3, Y: 45.4},
			{X: 4, Y: 85.6}, {X: 5, Y: 94.6}, {X: 6, Y: 76.9}, {X: 7, Y: 104.1},
			{X: 8, Y: 125.7}, {X: 9, Y: 78.7}, {X: 10, Y: 79.5}, {X: 11, Y: 232.8},
			{X: 12, Y: 288.2}, {X: 13, Y: 282.8}, {X: 14, Y: 317.4},
		},
	},
	{
		Key:  "a725_rob",
		Name: kit.Lit("Cortex-A725 (~224-entry ROB)"),
		Slot: 3,
		Points: []charts.Point{
			{X: 0, Y: 145.8}, {X: 1, Y: 146.0}, {X: 2, Y: 166.1}, {X: 3, Y: 170.3},
			{X: 4, Y: 331.5}, {X: 5, Y: 318.3}, {X: 6, Y: 339.7}, {X: 7, Y: 344.5},
			{X: 8, Y: 362.4}, {X: 9, Y: 371.1}, {X: 10, Y: 401.1}, {X: 11, Y: 410.5},
			{X: 12, Y: 445.6}, {X: 13, Y: 481.1}, {X: 14, Y: 515.3},
		},
	},
}

// Chart C: 4 KiB-Stride TLB Reach Ladder (16 -> 8192 pages)
var n1xTLBLabels = []string{"16p", "32p", "64p", "128p", "192p", "256p", "512p", "1024p", "1536p", "2048p", "3072p", "4096p", "8192p"}

var n1xTLBSeries = []charts.Series{
	{
		Key:  "x925_tlb",
		Name: kit.Lit("Cortex-X925 (2048-entry L2 STLB)"),
		Slot: 1,
		Points: []charts.Point{
			{X: 0, Y: 1.04}, {X: 1, Y: 3.27}, {X: 2, Y: 3.63}, {X: 3, Y: 4.34},
			{X: 4, Y: 5.50}, {X: 5, Y: 4.70}, {X: 6, Y: 4.66}, {X: 7, Y: 5.39},
			{X: 8, Y: 5.23}, {X: 9, Y: 6.27}, {X: 10, Y: 9.41}, {X: 11, Y: 11.72}, {X: 12, Y: 12.96},
		},
	},
	{
		Key:  "a725_tlb",
		Name: kit.Lit("Cortex-A725 (128 fast / ~1536 STLB)"),
		Slot: 3,
		Points: []charts.Point{
			{X: 0, Y: 1.43}, {X: 1, Y: 3.57}, {X: 2, Y: 3.21}, {X: 3, Y: 3.23},
			{X: 4, Y: 10.28}, {X: 5, Y: 13.36}, {X: 6, Y: 19.34}, {X: 7, Y: 22.21},
			{X: 8, Y: 23.26}, {X: 9, Y: 30.05}, {X: 10, Y: 51.55}, {X: 11, Y: 64.81}, {X: 12, Y: 103.62},
		},
	},
}

// Chart D: Single-Core Cache Streaming Bandwidth (GB/s)
var n1xBWLabels = kit.Lits("X925 L1d", "X925 L2", "X925 L3", "X925 DRAM", "A725 L1d", "A725 L2", "A725 L3", "A725 DRAM")

var n1xBWValues = []charts.Values{
	{Key: "ldp", Name: kit.Lit("Read (LDP Q)"), Slot: 1, Values: []float64{183.6, 117.7, 61.4, 26.3, 85.8, 55.5, 30.3, 25.5}},
	{Key: "stnp", Name: kit.Lit("Non-Temp Store (STNP Q)"), Slot: 2, Values: []float64{113.0, 111.8, 81.5, 51.9, 86.0, 85.1, 59.9, 66.8}},
	{Key: "dczva", Name: kit.Lit("Zero Line (DC ZVA)"), Slot: 3, Values: []float64{210.5, 187.9, 71.6, 47.3, 168.8, 168.9, 84.4, 58.9}},
}

// Chart E: Multi-Core Aggregate DRAM Read Bandwidth (GB/s)
var n1xMCBWLabels = kit.Lits("1T X925", "5T X925 (C0)", "10T Cluster 0", "10T X925 (C0+C1)", "10T A725 (C0+C1)", "20T All Cores")

var n1xMCBWValues = []charts.Values{
	{Key: "gbs", Name: kit.Lit("Aggregate DRAM Read (GB/s)"), Slot: 2, Values: []float64{20.6, 43.2, 49.2, 88.5, 89.5, 91.7}},
}

// Chart F: Inter-Core / Inter-Cluster Hop Latency Summary (ns/hop)
var n1xC2CSummaryLabels = kit.Lits("Intra-C X925 <-> X925", "Intra-C A725 <-> X925", "Intra-C A725 <-> A725", "Inter-Cluster C0 <-> C1")

var n1xC2CSummaryValues = []charts.Values{
	{Key: "ns", Name: kit.Lit("Mean Hop Latency (ns)"), Slot: 1, Values: []float64{71.6, 82.7, 109.3, 220.1}},
}

// Chart G: Real neon-3d 720p --fx-ultra Cluster & Core-Type Affinity Scaling on N1X
var n1xAffinityLabels = kit.Lits(
	"1T Baseline",
	"5x A725 C0 (8M L3)",
	"10x A725 (C0+C1)",
	"5x X925 C0 (8M L3)",
	"5x X925 C1 (16M L3)",
	"10T C0 (5A+5X, 8M)",
	"10T C1 (5A+5X, 16M)",
	"10x X925 (C0+C1)",
	"16T Peak (All Cores)",
)

var n1xAffinityValues = []charts.Values{
	{Key: "fps", Name: kit.Lit("720p --fx-ultra FPS (Windows ARM64)"), Slot: 1, Values: []float64{31, 41, 117, 128, 133, 161, 190, 234, 250}},
}

// Chart H: Resolution Scaling Comparison (Oryon 18-Core Linux vs N1X Wave 0 vs N1X Final Optimized)
var n1xResCompareLabels = kit.Lits("360p", "720p", "900p", "1080p", "1440p", "4K UHD")

var n1xResCompareValues = []charts.Values{
	{Key: "oryon", Name: kit.Lit("Qualcomm Oryon 18-Core (Linux -j 17, 8dd4859)"), Slot: 1, Values: []float64{1038, 506, 339, 249, 148, 68}},
	{Key: "n1x_base", Name: kit.Lit("N1X 20-Core Baseline (Oryon Hex, Win64)"), Slot: 3, Values: []float64{514, 239, 181, 141, 92, 42}},
	{Key: "n1x_opt", Name: kit.Lit("N1X 20-Core Optimized (Wave 11 Pure-PE, Win64)"), Slot: 2, Values: []float64{912, 393, 273, 211, 140, 67}},
}

// Chart I: Wave-by-Wave N1X Optimization Progression (Shoothouse 720p --fx-ultra, -j 20)
var n1xWaveLabels = kit.Lits(
	"Wave 0: Oryon Hex",
	"Wave 1: 20C Pin + FRECPE",
	"Wave 2: SVE2 LD1W + Bloom0",
	"Wave 3: 4-Mode DSU + 4-Tile",
	"Wave 4: Same-Texel PCF",
	"Wave 5-8: DC ZVA + 1-FMOV",
	"Wave 9: Merged + Linear p4_vx8",
	"Wave 11: FP16 Shader + Superopt",
)

var n1xWaveValues = []charts.Values{
	{Key: "fps720", Name: kit.Lit("720p --fx-ultra FPS (-j 20)"), Slot: 2, Values: []float64{239, 267, 275, 284, 309, 319, 362, 393}},
}

type N1XOptRow struct {
	ID       string
	Wave     string
	Change   string
	Silicon  string
	Impact720 string
	Impact4K  string
}

var n1xOptRows = []N1XOptRow{
	{ID: "w1", Wave: "Wave 1", Change: "20-core 4-tier affinity + batched LDADDAL + CNTVCT_EL0 + FRECPE/FRSQRTE", Silicon: "C1 16M L3 priority, 1 GHz timer, 2.0/c FRECPE vs 0.25/c FDIV", Impact720: "239 -> 267 FPS (+11.7%)", Impact4K: "42 -> 51 FPS (+21.4%)"},
	{ID: "w2", Wave: "Wave 2", Change: "SVE2 LD1W/LD1B gather (7 sites) + 8-px p4_vx8 + Bloom0 P5/P6 fusion", Silicon: "0.83/c SVE2 gather (2.5x Oryon), 6x NEON + 4x L1d loads", Impact720: "267 -> 275 FPS (Bloom 4.8x)", Impact4K: "51 -> 53 FPS (P4 -643 us)"},
	{ID: "w3", Wave: "Wave 3", Change: "4-tile cache-isolated interleave + 4-mode DSU dispatch + 4-row PCF", Silicon: "Kills 32B OFF_GTAO_HALF false sharing & 3.12x A725 stragglers", Impact720: "275 -> 284 FPS (P5 -233 us)", Impact4K: "P2 -98 us, P3 -40 us"},
	{ID: "w4", Wave: "Wave 4", Change: "Same-texel single-load 4x4 PCF (all-lit/shad box reject + in-reg penumbra)", Silicon: "4x 128b SMAP loads fired once instead of 2x-4x per quad", Impact720: "284 -> 309 FPS (+8.8%)", Impact4K: "52 -> 54 FPS (P4 -552 us)"},
	{ID: "w5", Wave: "Wave 5-8", Change: "Whole-tile DC ZVA Bloom0 + dual-light 6-wide lockstep + 4-texel p10_up4 + P7 hoist + 1-FMOV PCF", Silicon: "210.5 GB/s DC ZVA, 6-wide pipes, single 1/c V->GPR pipe", Impact720: "309 -> 319 FPS (+33.5% tot)", Impact4K: "54 -> 57 FPS (+35.7% tot)"},
	{ID: "w9", Wave: "Wave 9", Change: "Merged ab28068 + 8dd4859: OFF_DEPTH_HALF L2 FP16 GTAO + separable p5s_x + linear-VFADD p4_vx8 + interleaved p4q8_aces", Silicon: "4x less GTAO depth traffic, 6-pipe FP16 ILP, zero FMA in p4_vx8", Impact720: "319 -> 362 FPS (+51.5% tot)", Impact4K: "57 -> 62 FPS (+47.6% tot!)"},
	{ID: "w11", Wave: "Wave 11", Change: "Specialized 8-wide .8H FP16 shaders (Scaled-64x GGX + FP32 unit H) + superopt 6ch_16px_par255 ACES (reverted WFE/DAG/Bloom/A725-split)", Silicon: "6-pipe 48 FP16/c on X925, zero frame-constant branches; pure-PE 126.5 KiB", Impact720: "362 -> 393 FPS (+64.4% tot)", Impact4K: "62 -> 67 FPS (72.5 pk, +59.5%!)"},
}

// N1XTaskRow captures side-by-side neon-3d hot-path replacement benchmarks (Tasks B-H) on X925 & A725.
type N1XTaskRow struct {
	ID        string
	Task      string
	Baseline  string
	Candidate string
	X925Gain  string
	A725Gain  string
	Verdict   string
}

var n1xTaskRows = []N1XTaskRow{
	{ID: "tb", Task: "Task B: Morton (4px)", Baseline: "Shift/OR (2.93c X / 5.61c A)", Candidate: "PMULL (1.17c) vs BDEP (3.65c)", X925Gain: "2.49x (BDEP 0.80x)", A725Gain: "4.48x (BDEP 1.41x)", Verdict: "PMULL beats N1X BDEP 3.1x; keep 1-reg TBL for 4x4"},
	{ID: "tc", Task: "Task C: 2x2 Bilinear (4px)", Baseline: "Engine MUL+MLA (2.14c/px L/S)", Candidate: "UDOT.4S (1.77c/px L/S; 2.52x reg-only)", X925Gain: "1.21x (L/S)", A725Gain: "1.24x (L/S)", Verdict: "REVERTED — 1.21x w/ load+store, 0.00% real frame (~6% viewmodel px)"},
	{ID: "td", Task: "Task D: 3x Tex Gather", Baseline: "UMOV+LDR+INS (10.95c X)", Candidate: "SVE2 LD1W Gather (3.63c X)", X925Gain: "3.02x", A725Gain: "0.99x (tie)", Verdict: "ADOPTED — bypasses 1/c UMOV/INS pipe"},
	{ID: "te1", Task: "Task E1: TAA 1/8 (4px)", Baseline: "USUBL 10-insn (10.93c X)", Candidate: "UHADD+URHADD 3-insn (5.44c X)", X925Gain: "2.01x", A725Gain: "1.98x", Verdict: "ADOPTED — 0/255 bit-exact"},
	{ID: "te2", Task: "Task E2: ACES+Gamma (8px)", Baseline: "FP32 FDIV (57.53c X)", Candidate: "FP16 0-NR (23.1c) / 1-NR (31.4c)", X925Gain: "2.49x / 1.83x", A725Gain: "2.15x / 1.86x", Verdict: "RPRES=0: 0-NR 2/255 (52.4dB); 1-NR 1/255 (94.6%)"},
	{ID: "tf", Task: "Task F: XRGB Unpack (16px)", Baseline: "USHR+AND (3.08c X)", Candidate: "1-reg TBL (0.90c) vs LD4 (1.22c)", X925Gain: "3.44x (LD4 2.53x)", A725Gain: "5.03x (LD4 2.49x)", Verdict: "ADOPTED — 1-reg TBL wins; ST4 (0.19/c) TRAP"},
	{ID: "tg", Task: "Task G: Recip / Rsqrt", Baseline: "FDIV (3.56c) / FSQRT+FDIV (7.18c)", Candidate: "FRECPE-1NR (0.69c) / FRSQRTE-1NR (0.86c)", X925Gain: "5.15x / 8.35x", A725Gain: "1.75x / 3.21x", Verdict: "ADOPTED — opposite of Oryon!"},
	{ID: "th", Task: "Task H: Film Grain (16B)", Baseline: "Wang hash (17.53c X)", Candidate: "AESE+AESMC (0.45c 1rd / 1.79c 2rd)", X925Gain: "38.6x / 9.80x", A725Gain: "35.7x / 8.91x", Verdict: "ADOPTED — full 128-bit avalanche"},
	{ID: "aa", Task: "Audio A: Blast Noise (512s)", Baseline: "Scalar LCG (390.3 ns X)", Candidate: "AESE+AESMC 4-way CTR (8.3 ns X!)", X925Gain: "46.82x", A725Gain: "21.79x", Verdict: "ADOPTED — Crypto AES as 0.064 c/samp audio noise!"},
	{ID: "ab", Task: "Audio B: 8-Partial Modal Osc", Baseline: "Scalar sinf() x8 (8183 ns X)", Candidate: "FCMLA 4x Time-Interl (383.5 ns X)", X925Gain: "21.34x", A725Gain: "33.74x", Verdict: "ADOPTED — 5G Complex FMA damped steel/brass synth!"},
	{ID: "ac", Task: "Audio C: 16-Voice Stereo Mix", Baseline: "Scalar FP32 (1076 ns X)", Candidate: "FMLA.8H (155.7 ns) vs RDM (201 ns)", X925Gain: "6.91x (RDM 5.34x)", A725Gain: "4.04x", Verdict: "ADOPTED — 1.20 c/frame for all 16 stereo voices"},
	{ID: "ad", Task: "Audio D: 8-Tap Room FIR", Baseline: "NEON FMLA.4S (92.9 ns X)", Candidate: "FMLA.8H (46.0 ns) / SDOT (57.4 ns)", X925Gain: "2.02x (SDOT 1.62x)", A725Gain: "2.34x (SDOT 2.09x)", Verdict: "ADOPTED — FP16 wins; AI SDOT beats FP32 2.09x on A725"},
	{ID: "ae", Task: "Audio E: Soft-Clip + int16", Baseline: "FDIV.4S + FCVTZS (271.0 ns X)", Candidate: "FRECPE.8H + FCVTZS + ZIP (72.6 ns)", X925Gain: "3.73x", A725Gain: "1.06x", Verdict: "ADOPTED — 16-voice hyperbolic limiter in 0.56 c/frm"},
	{ID: "af", Task: "Audio F: Pitch Resample", Baseline: "Scalar Linear (393.2 ns X)", Candidate: "SVE2 LD1SH Gather (163.6 ns X)", X925Gain: "2.40x", A725Gain: "1.51x", Verdict: "ADOPTED — Hardware sign-extending 16b SVE2 gather"},
	{ID: "so1", Task: "Superopt: 6-Ch FP16 ACES", Baseline: "3-ch emitter (12.13c X / 34.13c A)", Candidate: "6ch_16px_par255 (11.00c X) vs FSQRT.8H (26.25c A!)", X925Gain: "1.10x (+0.94% 4K)", A725Gain: "1.30x (FSQRT!)", Verdict: "ADOPTED (6-ch) — Opposite silicon winner: FSQRT wins A725, loses X925 (0.55x)"},
	{ID: "so2", Task: "Superopt: Proved TAA 1/8", Baseline: "Naive shift/add", Candidate: "UHADD 2x (0.78c/16B X, 0/65536 proved)", X925Gain: "3.10x", A725Gain: "3.37x", Verdict: "PROVED — Exhaustive 0/65536 bit-exact match"},
}

// Full 20 x 20 Core-to-Core Cache-Line Bounce Latency Matrix (ns/hop) measured on silicon.
var n1xC2CMatrix = [20][20]float64{
	{0, 108.1, 102.9, 136.2, 104.2, 81.4, 78.7, 97.8, 89.7, 83.4, 225.3, 242.3, 249.2, 226.2, 221.1, 227.8, 217.9, 222.5, 214.7, 217.4},
	{108.1, 0, 103.4, 116.2, 103.9, 87.0, 83.8, 96.7, 97.8, 86.5, 223.4, 229.5, 216.7, 221.1, 222.7, 248.6, 216.1, 218.7, 207.4, 216.1},
	{102.9, 103.4, 0, 117.0, 109.1, 84.4, 87.7, 92.8, 91.7, 83.5, 215.6, 218.5, 233.3, 223.9, 222.4, 244.3, 208.4, 215.3, 213.6, 214.8},
	{136.2, 116.2, 117.0, 0, 92.9, 71.3, 71.3, 92.7, 84.1, 75.0, 222.0, 232.6, 214.0, 208.6, 208.9, 249.7, 213.7, 201.0, 193.1, 211.5},
	{104.2, 103.9, 109.1, 92.9, 0, 81.4, 81.6, 98.3, 96.4, 81.8, 212.8, 216.8, 218.0, 208.6, 235.5, 239.5, 226.0, 231.2, 198.4, 200.4},
	{81.4, 87.0, 84.4, 71.3, 81.4, 0, 57.5, 89.5, 70.9, 64.2, 210.2, 218.6, 212.6, 202.4, 196.9, 194.1, 202.8, 208.7, 186.0, 192.4},
	{78.7, 83.8, 87.7, 71.3, 81.6, 57.5, 0, 74.2, 78.1, 67.6, 226.2, 226.6, 223.7, 212.5, 219.0, 235.6, 207.0, 199.5, 203.8, 199.3},
	{97.8, 96.7, 92.8, 92.7, 98.3, 89.5, 74.2, 0, 89.4, 88.1, 229.4, 235.9, 228.8, 222.1, 226.3, 261.2, 221.4, 215.5, 219.1, 220.0},
	{89.7, 97.8, 91.7, 84.1, 96.4, 70.9, 78.1, 89.4, 0, 84.6, 227.4, 224.3, 234.8, 232.8, 230.4, 250.5, 230.6, 226.2, 224.7, 226.3},
	{83.4, 86.5, 83.5, 75.0, 81.8, 64.2, 67.6, 88.1, 84.6, 0, 230.7, 227.2, 224.9, 224.7, 222.8, 216.1, 218.2, 224.0, 210.4, 207.7},
	{225.3, 223.4, 215.6, 222.0, 212.8, 210.2, 226.2, 229.4, 227.4, 230.7, 0, 106.2, 103.2, 89.2, 116.8, 82.1, 88.5, 91.5, 83.8, 74.5},
	{242.3, 229.5, 218.5, 232.6, 216.8, 218.6, 226.6, 235.9, 224.3, 227.2, 106.2, 0, 127.0, 114.5, 109.0, 99.9, 81.7, 84.3, 75.0, 72.8},
	{249.2, 216.7, 233.3, 214.0, 218.0, 212.6, 223.7, 228.8, 234.8, 224.9, 103.2, 127.0, 0, 109.8, 138.7, 87.9, 84.4, 99.7, 62.4, 67.2},
	{226.2, 221.1, 223.9, 208.6, 208.6, 202.4, 212.5, 222.1, 232.8, 224.7, 89.2, 114.5, 109.8, 0, 76.9, 72.7, 77.3, 86.1, 65.2, 61.2},
	{221.1, 222.7, 222.4, 208.9, 235.5, 196.9, 219.0, 226.3, 230.4, 222.8, 116.8, 109.0, 138.7, 76.9, 0, 77.3, 76.2, 77.2, 86.0, 64.9},
	{227.8, 248.6, 244.3, 249.7, 239.5, 194.1, 235.6, 261.2, 250.5, 216.1, 82.1, 99.9, 87.9, 72.7, 77.3, 0, 69.4, 72.3, 61.7, 57.3},
	{217.9, 216.1, 208.4, 213.7, 226.0, 202.8, 207.0, 221.4, 230.6, 218.2, 88.5, 81.7, 84.4, 77.3, 76.2, 69.4, 0, 75.1, 67.4, 58.6},
	{222.5, 218.7, 215.3, 201.0, 231.2, 208.7, 199.5, 215.5, 226.2, 224.0, 91.5, 84.3, 99.7, 86.1, 77.2, 72.3, 75.1, 0, 75.2, 68.4},
	{214.7, 207.4, 213.6, 193.1, 198.4, 186.0, 203.8, 219.1, 224.7, 210.4, 83.8, 75.0, 62.4, 65.2, 86.0, 61.7, 67.4, 75.2, 0, 61.8},
	{217.4, 216.1, 214.8, 211.5, 200.4, 192.4, 199.3, 220.0, 226.3, 207.7, 74.5, 72.8, 67.2, 61.2, 64.9, 57.3, 58.6, 68.4, 61.8, 0},
}
