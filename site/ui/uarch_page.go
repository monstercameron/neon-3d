package ui

import (
	"context"
	"fmt"
	"slices"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/router"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// ISAMatrixRow is one empirically measured instruction entry from
// docs/oryon_isa_matrix.md (Linux PMU PERF_COUNT_HW_CPU_CYCLES on cpu6 vs cpu0).
type ISAMatrixRow struct {
	ID         string
	Class      string
	Mnemonic   string
	PrimeLat   string
	PrimeOps   string
	PerfLat    string
	PerfOps    string
	Verdict    string
	EngineNote string
}

var oryonISARows = []ISAMatrixRow{
	{ID: "i01", Class: "FP16 (.8H)", Mnemonic: "FMLA.8H / FADD.8H", PrimeLat: "3.00 c", PrimeOps: "4.00/c (32/c)", PerfLat: "3.00 c", PerfOps: "2.00/c (16/c)", Verdict: "ADOPT", EngineNote: "2.00x-2.14x speedup on ACES, Phase 7 grading, GTAO & RGBA16F bloom."},
	{ID: "i02", Class: "NEON Int", Mnemonic: "UHADD / URHADD.16B", PrimeLat: "2.00 c", PrimeOps: "4.00/c (64 B/c)", PerfLat: "2.00 c", PerfOps: "2.00/c (32 B/c)", Verdict: "ADOPT", EngineNote: "Bit-exact 3-insn TAA 1/8 blend (0/255 error across all 65,536 byte pairs; 1.21x-1.24x)."},
	{ID: "i03", Class: "Memory / Cache", Mnemonic: "DC ZVA (64B zero)", PrimeLat: "—", PrimeOps: "51.9 B/c L2", PerfLat: "—", PerfOps: "52.8 B/c L2", Verdict: "ADOPT", EngineNote: "216.5 GB/s 720p FB/Z clear (1.99x-2.21x vs STP Q) & 2.84x in DRAM (156 GB/s)."},
	{ID: "i04", Class: "FP32 Math", Mnemonic: "FDIV.4S (IEEE 24b)", PrimeLat: "8.00 c", PrimeOps: "1.00/c (4/c)", PerfLat: "8.00 c", PerfOps: "1.00/c (4/c)", Verdict: "ADOPT", EngineNote: "Oryon bombshell: faster lat (8c vs 11c) & exact 0 ULP vs 1-NR v_rcp (2.0 c/4 on Perf)!"},
	{ID: "i05", Class: "FP32 Math", Mnemonic: "FRECPE.4S (0-NR, AH=1)", PrimeLat: "3.00 c", PrimeOps: "1.00/c (4/c)", PerfLat: "3.00 c", PerfOps: "1.00/c (4/c)", Verdict: "ADOPT", EngineNote: "11.7-bit accuracy in 3c (0/255 error on 99.53% ACES inputs) with FPCR.AH=1."},
	{ID: "i06", Class: "FP32 Math", Mnemonic: "FRSQRTE + 1-NR (AH=1)", PrimeLat: "15.00 c", PrimeOps: "0.85/c", PerfLat: "15.00 c", PerfOps: "0.44/c", Verdict: "KEEP", EngineNote: "21.8-bit precision; still 2.59x faster throughput than FSQRT.4S+FDIV.4S (3.06 c/4)."},
	{ID: "i07", Class: "Crypto / PRNG", Mnemonic: "AESE + AESMC (fused)", PrimeLat: "3.33 c", PrimeOps: "3.56/c (57 B/c)", PerfLat: "3.00 c", PerfOps: "1.97/c (31.5 B/c)", Verdict: "ADOPT", EngineNote: "1.44x faster per-pixel film grain PRNG than Wang hash with cryptographic avalanche."},
	{ID: "i08", Class: "DotProd / I8MM", Mnemonic: "UDOT.4S / SDOT.4S", PrimeLat: "2.00 c", PrimeOps: "4.00/c (64 MAC/c)", PerfLat: "2.00 c", PerfOps: "2.00/c (32 MAC/c)", Verdict: "ADOPT", EngineNote: "1.36x faster 2x2 bilinear RGBA8 texture filter (max 1/255 sRGB delta)."},
	{ID: "i09", Class: "Memory / Cache", Mnemonic: "STNP Q (non-temporal)", PrimeLat: "—", PrimeOps: "30.9 B/c DRAM", PerfLat: "—", PerfOps: "24.8 B/c DRAM", Verdict: "ADOPT", EngineNote: "1.81x DRAM store bandwidth (93.8 GB/s) & 1.25x combined FB write + L2-hot texture reuse."},
	{ID: "i10", Class: "NEON Permute", Mnemonic: "TBL.16B (1-reg / 2-reg)", PrimeLat: "2.00 c", PrimeOps: "4.00/c (64 B/c)", PerfLat: "2.00 c", PerfOps: "2.00/c (32 B/c)", Verdict: "ADOPT", EngineNote: "1.21x faster XRGB8888 unpack & 1.17x faster 1px pack; optimal 4x4 Morton encoder."},
	{ID: "i11", Class: "NEON Permute", Mnemonic: "TBL.16B (3-reg / 4-reg)", PrimeLat: "4.06 c", PrimeOps: "1.33/c (21 B/c)", PerfLat: "4.00 c", PerfOps: "0.67/c (11 B/c)", Verdict: "TRAP / SKIP", EngineNote: "3x slower than 1/2-reg TBL on Oryon; keep lookup tables <= 32 bytes."},
	{ID: "i12", Class: "Memory / Cache", Mnemonic: "LD4.16B / ST4.16B", PrimeLat: "—", PrimeOps: "0.31/c (20 B/c)", PerfLat: "—", PerfOps: "0.20/c (13 B/c)", Verdict: "TRAP / SKIP", EngineNote: "Measured 0.86x-0.90x SLOWER than LDR Q + TBL/shift; avoid 4-way structure ld/st."},
	{ID: "i13", Class: "SME / SVE2", Mnemonic: "SSVE-512 FMLA.S (SM=1)", PrimeLat: "4.07 c", PrimeOps: "0.99/c (15.8/c)", PerfLat: "4.36 c", PerfOps: "0.90/c (14.5/c)", Verdict: "TRAP / SKIP", EngineNote: "Cluster-shared unit (~15 FMA/c total vs 96 NEON FMA/c) + 64.7c SMSTART/SMSTOP -> 0.64x slower."},
	{ID: "i14", Class: "SME / SVE2", Mnemonic: "SME FMOPA FP32 (ZA)", PrimeLat: "5.05 c", PrimeOps: "0.49/c (126.5 FMA/c)", PerfLat: "7.57 c", PerfOps: "0.23/c (58.9 FMA/c)", Verdict: "CONDITIONAL", EngineNote: "Only worthwhile for dense 16x16 matrix outer products (not pixel shading; FA64=0)."},
	{ID: "i15", Class: "SME / SVE2", Mnemonic: "SME SMOPA I8->I32", PrimeLat: "3.04 c", PrimeOps: "0.99/c (1012 MAC/c)", PerfLat: "4.35 c", PerfOps: "0.46/c (470 MAC/c)", Verdict: "CONDITIONAL", EngineNote: "1,012 INT8 MACs/cycle on Prime ZA tiles for future neural denoising / AI upscaling."},
	{ID: "i16", Class: "SME / SVE2", Mnemonic: "SVE2 LD1W Gather (4x32b)", PrimeLat: "—", PrimeOps: "0.33/c (1.3/c)", PerfLat: "—", PerfOps: "0.25/c (1.0/c)", Verdict: "TRAP / SKIP", EngineNote: "Slower than scalar LDR + NEON LD1[lane] (3.81/c on Prime); skip SVE2 gather."},
	{ID: "i17", Class: "FP32 NEON", Mnemonic: "FMLA.4S (accum-fwd)", PrimeLat: "3.00 c", PrimeOps: "4.00/c (16/c)", PerfLat: "3.00 c", PerfOps: "2.00/c (8/c)", Verdict: "KEEP", EngineNote: "Engine workhorse: 96 FP32 FMAs/cycle per 6-core Prime cluster across 4-wide SoA PBR."},
	{ID: "i18", Class: "FP32 Math", Mnemonic: "FCSEL (S, branchless)", PrimeLat: "2.00 c", PrimeOps: "2.00/c", PerfLat: "2.00 c", PerfOps: "1.00/c", Verdict: "ADOPT", EngineNote: "Eliminated unpredictable R.x sign branch (12% frame hotspot) in octant HDRI lookup."},
	{ID: "i19", Class: "FP16 (.8H)", Mnemonic: "FMLAL.4S (4H->4S)", PrimeLat: "3.00 c", PrimeOps: "4.00/c (16/c)", PerfLat: "3.00 c", PerfOps: "2.00/c (8/c)", Verdict: "CONDITIONAL", EngineNote: "Single-insn widening FP16->FP32 FMA (FEAT_FHM) for mixed-precision lighting."},
	{ID: "i20", Class: "Crypto / PRNG", Mnemonic: "PMULL.8H (8b*8b)", PrimeLat: "3.00 c", PrimeOps: "4.00/c (32/c)", PerfLat: "3.00 c", PerfOps: "2.00/c (16/c)", Verdict: "CONDITIONAL", EngineNote: "4.48x speedup (1.23 vs 5.50 c/8px) for full 8-bit->16-bit Z-order Morton encoding."},
	{ID: "i21", Class: "DotProd / I8MM", Mnemonic: "UMMLA / SMMLA (I8)", PrimeLat: "2.00 c", PrimeOps: "4.00/c (128 MAC/c)", PerfLat: "2.00 c", PerfOps: "2.00/c (64 MAC/c)", Verdict: "CONDITIONAL", EngineNote: "2-cycle latency 128 MAC/c on Prime NEON without entering SME streaming mode."},
	{ID: "i22", Class: "Scalar & Atomics", Mnemonic: "ADD #imm (64b)", PrimeLat: "0.89 c", PrimeOps: "5.85/c", PerfLat: "0.75 c", PerfOps: "3.84/c", Verdict: "KEEP", EngineNote: "Sub-1-cycle latency reveals Oryon rename-stage immediate-add folding!"},
	{ID: "i23", Class: "Scalar & Atomics", Mnemonic: "LDADDAL / CASAL (L1)", PrimeLat: "18.3 c", PrimeOps: "0.05/c", PerfLat: "18.8 c", PerfOps: "0.05/c", Verdict: "KEEP", EngineNote: "LSE atomics avoid LL/SC livelock under 18-core contention; batch tile bins to amortize."},
	{ID: "i24", Class: "Scalar & Atomics", Mnemonic: "LDAPR / LDAR (L1)", PrimeLat: "3.00 c", PrimeOps: "3.81/c", PerfLat: "3.00 c", PerfOps: "2.00/c", Verdict: "ADOPT", EngineNote: "FEAT_LRCPC3 acquire loads match plain LDR at exact 3.00c latency for lock-free ticket reads."},
}

// Graph 1: Prime vs Perf Core Microarchitectural Width (2x asymmetry across every major pipe)
var asymLabels = kit.Lits(
	"Int ALU Pipes",
	"Int MUL Pipes",
	"NEON FP32/c",
	"NEON FP16/c",
	"L1d Load B/c",
	"L1d Store B/c",
	"L1d Size (KiB/4)",
)

var asymValues = []charts.Values{
	{
		Key:    "prime",
		Name:   kit.Lit("Prime Core (Cluster 1 & 2, 4.45 GHz)"),
		Slot:   1,
		Values: []float64{6, 2, 16, 32, 60.9, 32.0, 64},
	},
	{
		Key:    "perf",
		Name:   kit.Lit("Perf Core (Cluster 0, 3.61 GHz)"),
		Slot:   2,
		Values: []float64{4, 1, 8, 16, 31.7, 31.7, 16},
	},
}

// Graph 2: Empirically Measured Sattolo 64B Pointer-Chase Latency Ladder (PMU cycles)
var cacheSizes = []string{"16K", "64K", "128K", "256K", "1M", "4M", "8M", "64M"}

var cacheLatencySeries = []charts.Series{
	{
		Key:  "prime_lat",
		Name: kit.Lit("Prime Core cpu6 (~256 KiB L1d, 4-6 MiB L2)"),
		Slot: 1,
		Points: []charts.Point{
			{X: 0, Y: 3.00},
			{X: 1, Y: 3.00},
			{X: 2, Y: 3.34},
			{X: 3, Y: 3.26},
			{X: 4, Y: 18.3},
			{X: 5, Y: 30.2},
			{X: 6, Y: 303.0},
			{X: 7, Y: 680.3},
		},
	},
	{
		Key:  "perf_lat",
		Name: kit.Lit("Perf Core cpu0 (64 KiB L1d, 8-12 MiB L2)"),
		Slot: 2,
		Points: []charts.Point{
			{X: 0, Y: 3.00},
			{X: 1, Y: 3.16},
			{X: 2, Y: 17.2},
			{X: 3, Y: 20.4},
			{X: 4, Y: 23.1},
			{X: 5, Y: 29.0},
			{X: 6, Y: 52.5},
			{X: 7, Y: 521.9},
		},
	},
}

// Graph 3: Prime Memory Streaming Bandwidth (B/cycle) across L1, L2, DRAM
var memBWLabels = kit.Lits("L1 Hot (32 KiB)", "L2 Shared (1 MiB)", "DRAM (32 MiB)")

var memBWValues = []charts.Values{
	{Key: "ldp", Name: kit.Lit("LDP Q Load (B/c)"), Slot: 1, Values: []float64{60.9, 28.5, 17.8}},
	{Key: "stp", Name: kit.Lit("STP Q Store (B/c)"), Slot: 4, Values: []float64{32.0, 26.5, 17.1}},
	{Key: "stnp", Name: kit.Lit("STNP Q Non-Temporal (B/c)"), Slot: 2, Values: []float64{29.3, 29.2, 30.9}},
	{Key: "dczva", Name: kit.Lit("DC ZVA 64B Zero (B/c)"), Slot: 3, Values: []float64{37.7, 51.9, 48.6}},
}

// Graph 4A: 6-Core Cluster Compute Throughput: NEON vs Shared Streaming SVE vs SME FMOPA
var smeLabels = kit.Lits("6-Core NEON FP32", "6-Core SSVE-512 (Shared!)", "SME FMOPA FP32 (ZA)", "SME FMOPA FP16->32")

var smeValues = []charts.Values{
	{Key: "fma", Name: kit.Lit("FP32 FMA Lanes / Cycle (6-Core Prime Cluster)"), Slot: 1, Values: []float64{96.0, 15.8, 126.5, 252.5}},
}

// Graph 4B: Reciprocal & Sqrt Latency (PMU cycles) — FDIV.4S Beats 1-NR v_rcp!
var rcpLabels = kit.Lits(
	"FRECPE 0-NR (AH=1, 11.7b)",
	"FDIV.4S Exact (24.0b, 0 ULP)",
	"v_rcp 1-NR (AH=1, 22.2b)",
	"FRSQRTE 1-NR (AH=1, 21.8b)",
	"FSQRT.4S + FDIV.4S (24.0b)",
)

var rcpValues = []charts.Values{
	{Key: "lat", Name: kit.Lit("Serial Latency (PMU Cycles — Lower Is Faster)"), Slot: 2, Values: []float64{3.0, 8.0, 11.0, 15.0, 18.0}},
}

// Graph 5: Top Verified Hot-Path ISA Replacements & Proven Traps (Prime Speedup Factor)
var isaWinLabels = kit.Lits(
	"PMULL Full 8->16b Morton",
	"FP16 Shadow Map Quad-PCF",
	"8-Wide FP16 ACES/Grade/GTAO",
	"DC ZVA 720p FB/Z Clear",
	"FP32 Quad-PCF (EXT Shift)",
	"RGBA16F Kawase Bloom",
	"AESE+AESMC Film Grain PRNG",
	"UDOT.4S 2x2 Bilinear Tex",
	"STNP Q FB+L2 Texture Reuse",
	"UHADD/URHADD 3-Insn TAA",
	"TRAP: LD4/ST4 Structure",
	"TRAP: SSVE-512 Pixel Shade",
)

var isaWinValues = []charts.Values{
	{Key: "x", Name: kit.Lit("Measured Prime Speedup (x, >1.0 = Faster)"), Slot: 3, Values: []float64{4.48, 2.29, 2.02, 1.99, 1.87, 1.63, 1.44, 1.36, 1.25, 1.21, 0.86, 0.64}},
}

func uarchPage(ctx context.Context, rc *router.Context) h.Node {
	isaRowsSig := rx.NewEqual(oryonISARows, slices.Equal[[]ISAMatrixRow])

	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapXL,
				Items: []func(context.Context) h.Node{
					uarchHeaderSection,
					uarchStatStrip,
					oryonTopologySection,
					uarchFlamegraphSection,
					uarchAsymmetryAndCacheSection,
					uarchBandwidthAndSMESection,
					uarchReplacementsSection,
					func(ctx context.Context) h.Node {
						return uarchMatrixTableSection(ctx, isaRowsSig)
					},
					uarchTrapsAndRegsSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "uarch", "Qualcomm Oryon 18-Core CPU uArch Exploration · NEON-3D", body)
}

func uarchHeaderSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Eyebrow:      kit.Lit("SILICON MICROARCHITECTURE EXPLORATION · LINUX HARDWARE PMU"),
			Title:        kit.Lit("Qualcomm Oryon 18-Core AArch64 Microarchitecture & ISA Matrix"),
			Lead:         kit.Lit("Every cycle latency, pipe width, cache cliff, and instruction replacement below was measured directly on bare Oryon silicon via perf_event_open(PERF_COUNT_HW_CPU_CYCLES), pinned via sched_setaffinity to Prime (cpu6) and Perf (cpu0) — immune to DVFS and Oryon's 0.89c rename-stage ADD folding."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "to-arch", Label: kit.Lit("See Engine uArch Infographic"), Href: "/architecture", Variant: kit.Primary},
				{ID: "to-home", Label: kit.Lit("Back to Thesis & Precedence"), Href: "/", Variant: kit.Outline},
			},
		}),
	)
}

func uarchStatStrip(ctx context.Context) h.Node {
	return widgets.StatGrid(ctx, widgets.StatGridOpts{
		Label:   kit.Lit("Oryon silicon highlights"),
		Columns: 4,
		Strip:   true,
		Items: []widgets.StatItem{
			{Kind: kit.Lit("TOPOLOGY"), Label: kit.Lit("12 Prime + 6 Perf Cores"), Value: kit.Lit("4.45 / 3.61"), Unit: kit.Lit("GHz"), Note: kit.Lit("100% identical 54 HWCAP flags · 2x Prime SIMD/L1d width")},
			{Kind: kit.Lit("L1D CACHE"), Label: kit.Lit("Measured Prime vs Perf L1d"), Value: kit.Lit("256 vs 64"), Unit: kit.Lit("KiB"), Note: kit.Lit("3.26c hit @ 256K Prime! Fits entire 256x256 LUT in L1d")},
			{Kind: kit.Lit("BANDWIDTH"), Label: kit.Lit("L1d Load & 720p DC ZVA"), Value: kit.Lit("60.9 / 216.5"), Unit: kit.Lit("B/c · GB/s"), Note: kit.Lit("4x 128b L1 load pipes · 2.84x DRAM clear via DC ZVA")},
			{Kind: kit.Lit("ISA DISCOVERY"), Label: kit.Lit("FDIV.4S vs 1-NR v_rcp"), Value: kit.Lit("8c vs 11c"), Unit: kit.Lit("0 ULP"), Note: kit.Lit("IEEE FDIV.4S beats 1-NR FRECPE on Oryon; 0-NR AH=1 is 3c")},
		},
	})
}

func uarchAsymmetryAndCacheSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("02 · CORE ASYMMETRY & CACHE HIERARCHY"),
						Title:        kit.Lit("Zero ISA Asymmetry, 2x Microarchitectural Asymmetry"),
						Lead:         kit.Lit("Every EL0 ID register is identical across all 18 cores, yet Prime (Cluster 1 & 2) doubles NEON/FP width, MUL pipes, L1d load width, and quadruples effective L1d capacity (256 KiB vs 64 KiB) compared to Perf (Cluster 0)."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Stack(ctx, widgets.StackOpts{
						Grid:    true,
						Columns: 2,
						Gap:     widgets.GapLG,
						Items: []func(context.Context) h.Node{
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:         kit.Lit("Prime (cpu6-17) vs Perf (cpu0-5) Execution & Load Width"),
									Labels:        func(*rx.Track) []kit.Text { return asymLabels },
									Series:        func(*rx.Track) []charts.Values { return asymValues },
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendBottom,
									CategoryTitle: kit.Lit("Core Resource"),
									ValueTitle:    kit.Lit("Units / Cycle (or KiB/4)"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.1f", v) },
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Line(ctx, charts.LineOpts{
									Title:      kit.Lit("Sattolo 64B Pointer-Chase Latency Ladder (PMU Cycles)"),
									Series:     func(*rx.Track) []charts.Series { return cacheLatencySeries },
									Curve:      charts.CurveLinear,
									Markers:    true,
									DataToggle: true,
									Legend:     charts.LegendBottom,
									XTitle:     kit.Lit("Working Set Footprint"),
									YTitle:     kit.Lit("Pointer-Chase Latency (Cycles)"),
									FormatX: func(v float64) string {
										i := int(v + 0.5)
										if i >= 0 && i < len(cacheSizes) {
											return cacheSizes[i]
										}
										return ""
									},
									FormatY: func(v float64) string { return fmt.Sprintf("%.0fc", v) },
								})
							},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Tone:  widgets.ToneSuccess,
						Title: kit.Lit("Why Prime's 256 KiB L1d Changed NEON-3D's Architecture"),
						Text:  kit.Lit("At 3.26 cycles across 256 KiB, our entire 256x256 Morton-encoded baked floor LUT (256 KiB) AND active 64x64 TBDR V-Buffer tiles (32 KiB) stay 100% L1d-resident on Prime cores. Meanwhile Perf's larger 8-12 MiB shared L2 (52.5c @ 8 MiB vs Prime's 303c cliff) excels at streaming secondary work."),
					})
				},
			},
		}),
	)
}

func uarchBandwidthAndSMESection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("03 · STREAMING BANDWIDTH, SME CLUSTER CONTENTION & FDIV BOMBSHELL"),
						Title:        kit.Lit("Empirical Proofs That Overturned Textbook Assumptions"),
						Lead:         kit.Lit("Benchmarking bare hardware disproved three textbook assumptions: (1) Streaming SVE-512 is 6x slower cluster-wide than 6-core NEON, (2) IEEE FDIV.4S beats 1-NR FRECPE on Oryon, and (3) DC ZVA + STNP Q crush standard STP Q streaming stores."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:         kit.Lit("Prime Memory Streaming Bandwidth: LDP vs STP vs STNP vs DC ZVA (Bytes / Cycle)"),
						Labels:        func(*rx.Track) []kit.Text { return memBWLabels },
						Series:        func(*rx.Track) []charts.Values { return memBWValues },
						ShowValues:    true,
						DataToggle:    true,
						Legend:        charts.LegendBottom,
						CategoryTitle: kit.Lit("Memory Hierarchy Tier"),
						ValueTitle:    kit.Lit("Bytes / Cycle"),
						FormatValue:   func(v float64) string { return fmt.Sprintf("%.1f", v) },
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Stack(ctx, widgets.StackOpts{
						Grid:    true,
						Columns: 2,
						Gap:     widgets.GapLG,
						Items: []func(context.Context) h.Node{
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:         kit.Lit("6-Core Prime Cluster Throughput: NEON vs Shared SSVE vs SME ZA"),
									Labels:        func(*rx.Track) []kit.Text { return smeLabels },
									Series:        func(*rx.Track) []charts.Values { return smeValues },
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendNone,
									ValueTitle:    kit.Lit("FP32 FMA Lanes / Cycle"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.1f", v) },
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:         kit.Lit("FP32 Reciprocal & Sqrt Latency (PMU Cycles — Lower Wins)"),
									Labels:        func(*rx.Track) []kit.Text { return rcpLabels },
									Series:        func(*rx.Track) []charts.Values { return rcpValues },
									Horizontal:    true,
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendNone,
									ValueTitle:    kit.Lit("Serial Latency (Cycles)"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.1fc", v) },
								})
							},
						},
					})
				},
			},
		}),
	)
}

func uarchReplacementsSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("04 · HOT-PATH ISA REPLACEMENT STUDY"),
						Title:        kit.Lit("10 Verified Instruction Wins vs 2 Empirically Proven Traps"),
						Lead:         kit.Lit("Every replacement candidate was microbenchmarked on Prime & Perf cores and verified for exact error bounds (bit-exact or <= 1/255 sRGB) before entering A64HexBuilder."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:         kit.Lit("Measured Prime Core Speedup by Instruction Replacement (1.0x = Baseline)"),
						Labels:        func(*rx.Track) []kit.Text { return isaWinLabels },
						Series:        func(*rx.Track) []charts.Values { return isaWinValues },
						Horizontal:    true,
						ShowValues:    true,
						DataToggle:    true,
						Legend:        charts.LegendNone,
						ValueTitle:    kit.Lit("Measured Prime Speedup (x)"),
						FormatValue:   func(v float64) string { return fmt.Sprintf("%.2fx", v) },
					})
				},
			},
		}),
	)
}

func uarchMatrixTableSection(ctx context.Context, rows *rx.Signal[[]ISAMatrixRow]) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("05 · FULL MEASURED PMU ISA MATRIX"),
						Title:        kit.Lit("Interactive Oryon Instruction Latency, Throughput & Engine Verdict"),
						Lead:         kit.Lit("Filter by instruction class or adoption verdict, or search any mnemonic (e.g., FDIV, UHADD, DC ZVA, LD4, FMOPA, TBL)."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[ISAMatrixRow]{
						Title:      kit.Lit("Qualcomm Oryon PMU Instruction Matrix (Prime cpu6 vs Perf cpu0)"),
						Rows:       rows,
						Key:        func(r ISAMatrixRow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[ISAMatrixRow]{
							{ID: "class", Title: kit.Lit("Class"), Sortable: true, Facet: true, Value: func(r ISAMatrixRow) string { return r.Class }},
							{ID: "mnem", Title: kit.Lit("Instruction"), RowHeader: true, Sortable: true, Value: func(r ISAMatrixRow) string { return r.Mnemonic }},
							{ID: "plat", Title: kit.Lit("Prime Lat"), Numeric: true, Value: func(r ISAMatrixRow) string { return r.PrimeLat }},
							{ID: "pops", Title: kit.Lit("Prime Ops/c"), Numeric: true, Value: func(r ISAMatrixRow) string { return r.PrimeOps }},
							{ID: "elat", Title: kit.Lit("Perf Lat"), Numeric: true, Value: func(r ISAMatrixRow) string { return r.PerfLat }},
							{ID: "eops", Title: kit.Lit("Perf Ops/c"), Numeric: true, Value: func(r ISAMatrixRow) string { return r.PerfOps }},
							{
								ID:       "verdict",
								Title:    kit.Lit("Verdict"),
								Sortable: true,
								Facet:    true,
								Value:    func(r ISAMatrixRow) string { return r.Verdict },
								Cell: func(ctx context.Context, r ISAMatrixRow) h.Node {
									tone := widgets.ToneNeutral
									switch r.Verdict {
									case "ADOPT":
										tone = widgets.ToneSuccess
									case "KEEP":
										tone = widgets.ToneInfo
									case "CONDITIONAL":
										tone = widgets.ToneWarning
									case "TRAP / SKIP":
										tone = widgets.ToneDanger
									}
									return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Verdict), Tone: tone})
								},
							},
							{ID: "note", Title: kit.Lit("NEON-3D Finding"), Value: func(r ISAMatrixRow) string { return r.EngineNote }},
						},
					})
				},
			},
		}),
	)
}

func uarchTrapsAndRegsSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.FeatureGrid(ctx, widgets.FeatureGridOpts{
						Label:   kit.Lit("Critical Oryon Silicon Traps"),
						Columns: 3,
						Ruled:   true,
						Items: []widgets.CardOpts{
							{
								Eyebrow: kit.Lit("TRAP 01 · STRUCTURE LD/ST"),
								Title:   kit.Lit("LD4.16B / ST4.16B Run at 0.31/c"),
								Tone:    widgets.ToneDanger,
								Text:    kit.Lit("At only 20 B/c on Prime and 13 B/c on Perf, ARM's interleaved LD4/ST4 structure loads/stores are 10-14% SLOWER than plain LDR Q + 1-reg TBL.16B (64 B/c) or shift/OR packing."),
							},
							{
								Eyebrow: kit.Lit("TRAP 02 · 3-REG & 4-REG TBL"),
								Title:   kit.Lit("TBL Drops 3x Past 2 Registers"),
								Tone:    widgets.ToneWarning,
								Text:    kit.Lit("1-reg and 2-reg TBL.16B execute at 2.00c latency and 4.00/c on Prime (64 B/c). Adding a 3rd or 4th table register triples cost to 4.06c / 1.33/c — always keep LUT shuffles <= 32 bytes."),
							},
							{
								Eyebrow: kit.Lit("TRAP 03 · FA64=0 IN SME"),
								Title:   kit.Lit("No NEON or SVE Gather in SM=1"),
								Tone:    widgets.ToneDanger,
								Text:    kit.Lit("ID_AA64SMFR0_EL1 reports FA64=0: entering streaming mode disables all NEON instructions and SVE gathers, costs 64.7c round-trip, and serializes all 6 cluster cores onto one shared unit."),
							},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Accordion(ctx, widgets.AccordionOpts{
						Multiple: true,
						Open:     []int{0},
						Sections: []widgets.Section{
							{
								ID:    "reg-id",
								Title: kit.Lit("Decoded EL0 System & ID Registers (CTR_EL0, DCZID_EL0, FPCR, ISAR0-2)"),
								Badge: kit.Lit("54 HWCAP Flags"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("MIDR_EL1: 0x511f0021 (Prime) / 0x512f0021 (Perf). CTR_EL0=0x4b444c004 (64B I/D lines, DIC=1, IDC=1 coherent I/D cache!). DCZID_EL0=0x4 (DZP=0, 64B DC ZVA). CNTFRQ_EL0=19.200 MHz (52.08 ns/tick). FPCR exposes 6 writable EL0 control bits (0x3080007): FIZ, AH (RPRES 12-bit FRECPE/FRSQRTE), NEP, FZ16, FZ, DN. Present: AES+PMULL, SHA3, CRC32, LSE, DotProd, I8MM, BF16, FP16, FHM, RDM, FCMA, LRCPC3, FRINTTS, WFxT, SVE2 (128b), SME v1 (512b ZA). Absent: MOPS, CSSC, LUTI2, MTE, FA64, SME2."))
								},
							},
							{
								ID:    "reg-methodology",
								Title: kit.Lit("PMU Measurement Methodology & Rename-Stage ADD Folding"),
								Badge: kit.Lit("perf_event_open"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("All latencies and throughputs were measured via Linux perf_event_open(PERF_COUNT_HW_CPU_CYCLES, exclude_kernel=1) pinned to cpu6 (Prime) and cpu0 (Perf), completely eliminating schedutil DVFS noise. Measuring immediate ADD revealed 0.89 c/op on Prime and 0.75 c/op on Perf — confirming Oryon folds dependent immediate additions in the register-rename stage!"))
								},
							},
						},
					})
				},
			},
		}),
	)
}
