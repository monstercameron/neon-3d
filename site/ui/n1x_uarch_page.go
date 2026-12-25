package ui

import (
	"context"
	"fmt"
	"slices"

	"github.com/monstercameron/GoWebFrameWerks/css"
	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/router"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/ds"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

var (
	heatmapWrapStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"overflow-x: auto; border: 1px solid var(--fw-border); border-radius: var(--fw-radius-md); padding: var(--fw-space-3); background: var(--fw-surface)",
		))
	}}
	heatmapTableStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"border-collapse: collapse; width: 100%; font-family: var(--fw-font-mono); font-size: 11px; text-align: center; white-space: nowrap",
		))
	}}
	heatmapHeadStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"padding: 4px 5px; font-weight: 700; color: var(--fw-muted); border-bottom: 1px solid var(--fw-border)",
		))
	}}
	heatmapCellBase = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"padding: 3px 4px; border: 1px solid rgba(128,128,128,0.16); font-variant-numeric: tabular-nums",
		))
	}}
	heatmapSelf = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("background: rgba(128,128,128,0.12); color: var(--fw-muted)"))
	}}
	heatmapFast = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("background: rgba(16,185,129,0.28); color: var(--fw-fg)"))
	}}
	heatmapMed = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("background: rgba(56,189,248,0.24); color: var(--fw-fg)"))
	}}
	heatmapWarm = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("background: rgba(245,158,11,0.24); color: var(--fw-fg)"))
	}}
	heatmapCross = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("background: rgba(239,68,68,0.26); color: var(--fw-fg)"))
	}}
)

func n1xUarchPage(ctx context.Context, rc *router.Context) h.Node {
	isaRowsSig := rx.NewEqual(n1xISARows, slices.Equal[[]N1XISARow])
	extRowsSig := rx.NewEqual(n1xExtRows, slices.Equal[[]N1XExtRow])
	optRowsSig := rx.NewEqual(n1xOptRows, slices.Equal[[]N1XOptRow])
	taskRowsSig := rx.NewEqual(n1xTaskRows, slices.Equal[[]N1XTaskRow])

	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapXL,
				Items: []func(context.Context) h.Node{
					n1xHeaderSection,
					n1xStatStrip,
					n1xTopologySection,
					n1xFlamegraphSection,
					n1xAsymmetryAndCacheSection,
					n1xBandwidthAndInterconnectSection,
					func(ctx context.Context) h.Node {
						return n1xReplacementsAndWavesSection(ctx, optRowsSig, taskRowsSig)
					},
					func(ctx context.Context) h.Node {
						return n1xMatrixTableSection(ctx, isaRowsSig, extRowsSig)
					},
					n1xTrapsAndRegsSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "n1x", "NVIDIA RTX Spark N1X 20-Core CPU uArch Exploration · NEON-3D", body)
}

func n1xHeaderSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Eyebrow:      kit.Lit("SILICON MICROARCHITECTURE EXPLORATION · WINDOWS 11 ARM64 NATIVE · CNTVCT_EL0 1.000 GHZ"),
			Title:        kit.Lit("NVIDIA RTX Spark N1X 20-Core (10× X925 + 10× A725) uArch, Flamegraph & ISA Matrix"),
			Lead:         kit.Lit("Every instruction latency, cache cliff, 20x20 inter-cluster hop, hot-path replacement (Tasks B–H), real-silicon superoptimizer search, and 288,520-sample PC flamegraph below was measured directly on bare N1X silicon via 1.000 GHz CNTVCT_EL0 and Win32 thread pinning — driving the parameterized --target n1x meta-emitter (neon3d_n1x.hex: +77.4% 360p, +64.4% 720p at 393 FPS, +59.5% 4K UHD at 67 FPS / 72.5 peak while keeping Oryon's hex at 0-byte diff)."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "n1x-to-oryon", Label: kit.Lit("Compare Qualcomm Oryon uArch"), Href: "/uarch", Variant: kit.Primary},
				{ID: "n1x-to-arch", Label: kit.Lit("Engine uArch Infographic"), Href: "/architecture", Variant: kit.Outline},
				{ID: "n1x-to-home", Label: kit.Lit("Back to Thesis & Precedence"), Href: "/", Variant: kit.Outline},
			},
		}),
	)
}

func n1xStatStrip(ctx context.Context) h.Node {
	return widgets.StatGrid(ctx, widgets.StatGridOpts{
		Label:   kit.Lit("NVIDIA RTX Spark N1X silicon highlights"),
		Columns: 4,
		Strip:   true,
		Items: []widgets.StatItem{
			{Kind: kit.Lit("TOPOLOGY"), Label: kit.Lit("10× X925 + 10× A725"), Value: kit.Lit("3.61 / 2.80"), Unit: kit.Lit("GHz"), Note: kit.Lit("3x SIMD width gap · 768 vs 224 ROB · 51.5 MiB total cache")},
			{Kind: kit.Lit("ASYMMETRIC L3"), Label: kit.Lit("Cluster 0 vs Cluster 1 L3"), Value: kit.Lit("8 vs 16"), Unit: kit.Lit("MiB"), Note: kit.Lit("C1 beats C0 by +18% FPS · 71.6 ns intra vs 220.1 ns cross-hop")},
			{Kind: kit.Lit("BANDWIDTH"), Label: kit.Lit("DRAM Read & L1 DC ZVA"), Value: kit.Lit("91.7 / 210.5"), Unit: kit.Lit("GB/s"), Note: kit.Lit("49.2 GB/s 1-cluster cap · 64 B/c X925 L1d load width")},
			{Kind: kit.Lit("N1X META-EMITTER"), Label: kit.Lit("Waves 1–11 Speedup (-j 20)"), Value: kit.Lit("393 / 67"), Unit: kit.Lit("FPS 720p/4K"), Note: kit.Lit("+64.4% 720p · +59.5% 4K (72.5 pk!) · 550 FPS Soldier · 126.5 KiB PE")},
		},
	})
}

func n1xAsymmetryAndCacheSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("02 · CORE ASYMMETRY, ROB, TLB & ASYMMETRIC L3 HIERARCHY"),
						Title:        kit.Lit("3× SIMD Asymmetry (X925 vs A725) & Asymmetric 8 MiB / 16 MiB Dual-Cluster L3"),
						Lead:         kit.Lit("Cortex-X925 triples Cortex-A725's NEON/SVE2 width (6× vs 2× 128-bit pipes, 24 vs 8 FP32/c, 48 vs 16 FP16/c) and OoO ROB (~768 vs ~224 entries). Even more surprising: Cluster 1 (cpu10–19) carries 2× the shared L3 cache of Cluster 0 (16 MiB vs 8 MiB)."),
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
									Title:         kit.Lit("Cortex-X925 vs Cortex-A725 Execution Width & ROB"),
									Labels:        func(*rx.Track) []kit.Text { return n1xAsymLabels },
									Series:        func(*rx.Track) []charts.Values { return n1xAsymValues },
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendBottom,
									CategoryTitle: kit.Lit("Core Microarchitectural Resource"),
									ValueTitle:    kit.Lit("Units / Cycle (or ROB/12)"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.1f", v) },
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Line(ctx, charts.LineOpts{
									Title:      kit.Lit("Sattolo 64B Pointer-Chase Latency Ladder (4 KiB -> 256 MiB)"),
									Series:     func(*rx.Track) []charts.Series { return n1xCacheLatencySeries },
									Curve:      charts.CurveLinear,
									Markers:    true,
									DataToggle: true,
									Legend:     charts.LegendBottom,
									XTitle:     kit.Lit("Working Set Size"),
									YTitle:     kit.Lit("Latency (ns)"),
									FormatX: func(v float64) string {
										idx := int(v + 0.5)
										if idx >= 0 && idx < len(n1xCacheSizeLabels) {
											return n1xCacheSizeLabels[idx]
										}
										return ""
									},
									FormatY: func(v float64) string { return fmt.Sprintf("%.0f ns", v) },
								})
							},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Stack(ctx, widgets.StackOpts{
						Grid:    true,
						Columns: 2,
						Gap:     widgets.GapLG,
						Items: []func(context.Context) h.Node{
							func(ctx context.Context) h.Node {
								return charts.Line(ctx, charts.LineOpts{
									Title:      kit.Lit("OoO ROB Capacity Probe (DRAM Miss Pair ns vs NOP Separation)"),
									Series:     func(*rx.Track) []charts.Series { return n1xROBSeries },
									Curve:      charts.CurveLinear,
									Markers:    true,
									DataToggle: true,
									Legend:     charts.LegendBottom,
									XTitle:     kit.Lit("Independent NOPs Between Loads"),
									YTitle:     kit.Lit("ns / pair"),
									FormatX: func(v float64) string {
										idx := int(v + 0.5)
										if idx >= 0 && idx < len(n1xROBLabels) {
											return n1xROBLabels[idx]
										}
										return ""
									},
									FormatY: func(v float64) string { return fmt.Sprintf("%.0f ns", v) },
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Line(ctx, charts.LineOpts{
									Title:      kit.Lit("4 KiB-Stride TLB Reach Ladder (16 -> 8192 Pages)"),
									Series:     func(*rx.Track) []charts.Series { return n1xTLBSeries },
									Curve:      charts.CurveLinear,
									Markers:    true,
									DataToggle: true,
									Legend:     charts.LegendBottom,
									XTitle:     kit.Lit("Touched 4 KiB Pages"),
									YTitle:     kit.Lit("Latency (ns)"),
									FormatX: func(v float64) string {
										idx := int(v + 0.5)
										if idx >= 0 && idx < len(n1xTLBLabels) {
											return n1xTLBLabels[idx]
										}
										return ""
									},
									FormatY: func(v float64) string { return fmt.Sprintf("%.0f ns", v) },
								})
							},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Tone:  widgets.ToneSuccess,
						Title: kit.Lit("Why Asymmetric 16 MiB Cluster 1 Changed Our Thread Scheduler"),
						Text:  kit.Lit("At 16 MiB, X925 on Cluster 1 hits L3 in 7.22 ns (26.1 cycles), whereas Cluster 0 is already spilling to DRAM past 8 MiB — giving Cluster 1 an immediate +18.0% FPS advantage (190 vs 161 FPS). Pinning tid 0..4 to C1 X925 keeps P1–P3 geometry, shadow maps, and hot textures resident in the 16 MiB L3."),
					})
				},
			},
		}),
	)
}

func n1xBandwidthAndInterconnectSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("03 · STREAMING BANDWIDTH & 20×20 INTER-CLUSTER COHERENCY FABRIC"),
						Title:        kit.Lit("91.7 GB/s Dual-Cluster DRAM & the 220.1 ns Inter-DSU Bounce Cliff"),
						Lead:         kit.Lit("A single DSU cluster caps out at 49.2 GB/s DRAM read; engaging both clusters unlocks 91.7 GB/s. Meanwhile, atomic cache-line ping-pong across all 190 core pairs maps two crisp 10×10 islands separated by a 3.08× coherency wall (71.6 ns intra-X925 vs 220.1 ns C0↔C1)."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:         kit.Lit("Single-Core Cache & DRAM Streaming Bandwidth: LDP Q vs STNP Q vs DC ZVA (GB/s)"),
						Labels:        func(*rx.Track) []kit.Text { return n1xBWLabels },
						Series:        func(*rx.Track) []charts.Values { return n1xBWValues },
						ShowValues:    true,
						DataToggle:    true,
						Legend:        charts.LegendBottom,
						CategoryTitle: kit.Lit("Core / Memory Hierarchy Tier"),
						ValueTitle:    kit.Lit("GB/s"),
						FormatValue:   func(v float64) string { return fmt.Sprintf("%.0f", v) },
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
									Title:         kit.Lit("Multi-Core Aggregate DRAM Read Scaling (GB/s)"),
									Labels:        func(*rx.Track) []kit.Text { return n1xMCBWLabels },
									Series:        func(*rx.Track) []charts.Values { return n1xMCBWValues },
									Horizontal:    true,
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendNone,
									ValueTitle:    kit.Lit("GB/s"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.1f GB/s", v) },
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:         kit.Lit("Mean Cache-Line Bounce Latency by Coherency Domain (ns/hop)"),
									Labels:        func(*rx.Track) []kit.Text { return n1xC2CSummaryLabels },
									Series:        func(*rx.Track) []charts.Values { return n1xC2CSummaryValues },
									Horizontal:    true,
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendNone,
									ValueTitle:    kit.Lit("ns / hop"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.1f ns", v) },
								})
							},
						},
					})
				},
				func(_ context.Context) h.Node {
					return renderC2CHeatmap()
				},
			},
		}),
	)
}

func n1xReplacementsAndWavesSection(
	ctx context.Context,
	optRowsSig *rx.Signal[[]N1XOptRow],
	taskRowsSig *rx.Signal[[]N1XTaskRow],
) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("04 · HOT-PATH ISA REPLACEMENTS (TASKS B–H), SUPEROPTIMIZER & META-EMITTER WAVES 1–11"),
						Title:        kit.Lit("Opposite Silicon Wins vs Oryon: SVE2 Gather (3.02×), FRECPE (5.15×) & +59.5% 4K Gain (67 FPS)"),
						Lead:         kit.Lit("N1X flips Oryon's playbook upside down: IEEE FDIV.4S drops to 0.25/c (making FRECPE+1NR 5.15× faster and FRSQRTE+1NR 8.35× faster), while SVE2 LD1W hardware gather surges to 0.81/c (3.02× faster than scalar UMOV+LDR+INS because X925 has a single 1/c V->GPR pipe!)."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:         kit.Lit("Measured Cortex-X925 Hot-Path Replacement Speedup (Tasks B–H · 1.0x = Baseline; AESE = 38.6x)"),
						Labels:        func(*rx.Track) []kit.Text { return n1xTaskSpeedupLabels },
						Series:        func(*rx.Track) []charts.Values { return n1xTaskSpeedupValues },
						Horizontal:    true,
						ShowValues:    true,
						DataToggle:    true,
						Legend:        charts.LegendNone,
						ValueTitle:    kit.Lit("Measured X925 Speedup (x)"),
						FormatValue:   func(v float64) string { return fmt.Sprintf("%.2fx", v) },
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
									Title:         kit.Lit("N1X Meta-Emitter Wave Progression (720p --fx-ultra, -j 20)"),
									Labels:        func(*rx.Track) []kit.Text { return n1xWaveLabels },
									Series:        func(*rx.Track) []charts.Values { return n1xWaveValues },
									Horizontal:    true,
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendNone,
									ValueTitle:    kit.Lit("FPS"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.0f FPS", v) },
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:         kit.Lit("Cross-Silicon Resolution Scaling: Oryon 18C vs N1X Wave 0 vs Final"),
									Labels:        func(*rx.Track) []kit.Text { return n1xResCompareLabels },
									Series:        func(*rx.Track) []charts.Values { return n1xResCompareValues },
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendBottom,
									CategoryTitle: kit.Lit("Resolution (--fx-ultra)"),
									ValueTitle:    kit.Lit("FPS"),
									FormatValue:   func(v float64) string { return fmt.Sprintf("%.0f", v) },
								})
							},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[N1XTaskRow]{
						Title:      kit.Lit("Measured Hot-Path Replacement Matrix (Tasks B–H on Cortex-X925 & Cortex-A725)"),
						Rows:       taskRowsSig,
						Key:        func(r N1XTaskRow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[N1XTaskRow]{
							{ID: "task", Title: kit.Lit("Task"), RowHeader: true, Value: func(r N1XTaskRow) string { return r.Task }},
							{ID: "base", Title: kit.Lit("Baseline"), Value: func(r N1XTaskRow) string { return r.Baseline }},
							{ID: "cand", Title: kit.Lit("Candidate"), Value: func(r N1XTaskRow) string { return r.Candidate }},
							{ID: "xg", Title: kit.Lit("X925 Gain"), Numeric: true, Value: func(r N1XTaskRow) string { return r.X925Gain }},
							{ID: "ag", Title: kit.Lit("A725 Gain"), Numeric: true, Value: func(r N1XTaskRow) string { return r.A725Gain }},
							{ID: "verd", Title: kit.Lit("Engineering Verdict"), Value: func(r N1XTaskRow) string { return r.Verdict }},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[N1XOptRow]{
						Title:   kit.Lit("N1X Meta-Emitter Optimization Ledger (scripts/emit_m1_hex.py --target n1x)"),
						Rows:    optRowsSig,
						Key:     func(r N1XOptRow) string { return r.ID },
						Striped: true,
						Columns: []widgets.Column[N1XOptRow]{
							{ID: "wave", Title: kit.Lit("Wave"), RowHeader: true, Value: func(r N1XOptRow) string { return r.Wave }},
							{ID: "chg", Title: kit.Lit("Architecture & ISA Change"), Value: func(r N1XOptRow) string { return r.Change }},
							{ID: "sil", Title: kit.Lit("Target N1X Silicon Trait"), Value: func(r N1XOptRow) string { return r.Silicon }},
							{ID: "i720", Title: kit.Lit("720p Impact"), Value: func(r N1XOptRow) string { return r.Impact720 }},
							{ID: "i4k", Title: kit.Lit("4K UHD Impact"), Value: func(r N1XOptRow) string { return r.Impact4K }},
						},
					})
				},
			},
		}),
	)
}

func n1xMatrixTableSection(
	ctx context.Context,
	isaRowsSig *rx.Signal[[]N1XISARow],
	extRowsSig *rx.Signal[[]N1XExtRow],
) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("05 · FULL MEASURED 102-INSTRUCTION N1X ISA MATRIX & EL0 EXTENSION LEDGER"),
						Title:        kit.Lit("Interactive N1X Instruction Latency, Throughput & Verdict Matrix (X925 vs A725 vs Oryon)"),
						Lead:         kit.Lit("Filter by instruction class or adoption verdict, or search any mnemonic (e.g., FDIV, FRECPE, SVE2, LD1W, UMOV, UDOT, ST4, BDEP, PMULL, DMB)."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[N1XISARow]{
						Title:      kit.Lit("NVIDIA RTX Spark N1X 102-Instruction Empirical Matrix (X925 cpu15 vs A725 cpu0 vs Oryon Prime)"),
						Rows:       isaRowsSig,
						Key:        func(r N1XISARow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[N1XISARow]{
							{ID: "cat", Title: kit.Lit("Class"), Sortable: true, Facet: true, Value: func(r N1XISARow) string { return r.Category }},
							{ID: "insn", Title: kit.Lit("Instruction"), RowHeader: true, Sortable: true, Value: func(r N1XISARow) string { return r.Insn }},
							{ID: "xlat", Title: kit.Lit("X925 Lat"), Numeric: true, Value: func(r N1XISARow) string { return r.X925Lat }},
							{ID: "xtp", Title: kit.Lit("X925 Ops/c"), Numeric: true, Value: func(r N1XISARow) string { return r.X925TP }},
							{ID: "alat", Title: kit.Lit("A725 Lat"), Numeric: true, Value: func(r N1XISARow) string { return r.A725Lat }},
							{ID: "atp", Title: kit.Lit("A725 Ops/c"), Numeric: true, Value: func(r N1XISARow) string { return r.A725TP }},
							{ID: "otp", Title: kit.Lit("Oryon Prime"), Value: func(r N1XISARow) string { return r.OryonTP }},
							{
								ID:       "verdict",
								Title:    kit.Lit("Verdict"),
								Sortable: true,
								Facet:    true,
								Value:    func(r N1XISARow) string { return r.Verdict },
								Cell: func(ctx context.Context, r N1XISARow) h.Node {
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
							{ID: "delta", Title: kit.Lit("NEON-3D Finding"), Value: func(r N1XISARow) string { return r.Delta }},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[N1XExtRow]{
						Title:      kit.Lit("EL0 ISA Extension & System Register Availability (SEH-Probed on Windows 11 ARM64)"),
						Rows:       extRowsSig,
						Key:        func(r N1XExtRow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[N1XExtRow]{
							{ID: "ext", Title: kit.Lit("Extension / Feature"), RowHeader: true, Sortable: true, Value: func(r N1XExtRow) string { return r.Extension }},
							{
								ID:       "status",
								Title:    kit.Lit("N1X Status"),
								Sortable: true,
								Facet:    true,
								Value:    func(r N1XExtRow) string { return r.Status },
								Cell: func(ctx context.Context, r N1XExtRow) h.Node {
									tone := widgets.ToneSuccess
									switch r.Status {
									case "Hardware Absent":
										tone = widgets.ToneDanger
									case "Windows EL0 Trap":
										tone = widgets.ToneWarning
									}
									return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Status), Tone: tone})
								},
							},
							{ID: "det", Title: kit.Lit("Empirical Probe Result"), Value: func(r N1XExtRow) string { return r.N1XDetail }},
							{ID: "ory", Title: kit.Lit("Oryon"), Value: func(r N1XExtRow) string { return r.Oryon }},
							{ID: "use", Title: kit.Lit("NEON-3D Impact"), Value: func(r N1XExtRow) string { return r.EngineUse }},
						},
					})
				},
			},
		}),
	)
}

func n1xTrapsAndRegsSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.FeatureGrid(ctx, widgets.FeatureGridOpts{
						Label:   kit.Lit("Critical N1X Silicon Traps"),
						Columns: 3,
						Ruled:   true,
						Items: []widgets.CardOpts{
							{
								Eyebrow: kit.Lit("TRAP 01 · FDIV.4S / FDIV.8H"),
								Title:   kit.Lit("Vector Div/Sqrt Runs at 0.25/c & 0.13/c"),
								Tone:    widgets.ToneDanger,
								Text:    kit.Lit("The exact opposite of Oryon: FDIV.4S/FSQRT.4S stall at 0.25/c (11c) and FDIV.8H at 0.13/c (13c). Replacing them with FRECPE/FRSQRTE + 1-NR yields 5.15x and 8.35x speedups on Cortex-X925 (even without FEAT_RPRES!)."),
							},
							{
								Eyebrow: kit.Lit("TRAP 02 · SINGLE 1/c V<->GPR PIPE"),
								Title:   kit.Lit("UMOV / INS / DUP (W->V) Bottleneck"),
								Tone:    widgets.ToneWarning,
								Text:    kit.Lit("Cortex-X925 exposes only ONE 1.0/c cross-domain transfer pipe (4c lat). Scalar UMOV+LDR+INS texture gather stalls hard — SVE2 LD1W gather is 3.02x faster, and replacing 1x UMINV+FMOV with 2x V->GPR actually regressed FPS!"),
							},
							{
								Eyebrow: kit.Lit("TRAP 03 · ST2/ST3/ST4 & 1-TILE FALSE SHARING"),
								Title:   kit.Lit("ST4 = 0.19/c & 32B OFF_GTAO_HALF Lines"),
								Tone:    widgets.ToneDanger,
								Text:    kit.Lit("Multi-vector structure stores collapse to 0.38/0.32/0.19/c on X925 — always use STP Q + TBL. And 1-tile cluster interleave caused 64B false sharing across the 220.1 ns C0<->C1 fabric on OFF_GTAO_HALF (32 B/row/tile), fixed by 4-tile (128 B) interleave."),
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
								ID:    "n1x-reg-id",
								Title: kit.Lit("Decoded N1X Silicon Registers & Windows 11 ARM64 EL0 Surface"),
								Badge: kit.Lit("ARMv9.2-A · 1.000 GHz CNTVCT"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Cortex-X925 r0p1 (3.610 GHz, cpu5-9/15-19: 64K L1i + 64K L1d + 2M L2, ~768 ROB, 2048 STLB) + Cortex-A725 r0p1 (2.799 GHz, cpu0-4/10-14: 64K L1i + 64K L1d + 512K L2, ~224 ROB). Shared L3: 8 MiB Cluster 0 + 16 MiB Cluster 1 (51.5 MiB total on-die cache). CNTFRQ_EL0 = 1.000 GHz (exact 1.00 ns/tick). DCZID_EL0 = 0x4 (64B DC ZVA). FPCR writable mask 0x3080007 (AH/FIZ/NEP/FZ16/FZ/DN). Present: SVE2 (128b), SVE2-BitPerm (BEXT/BDEP/BGRP), FP16+FHM, DotProd, I8MM, BF16, AES+PMULL+SHA3+SM3/SM4, LSE, RDM, FCMA, LRCPC2, WFxT. Absent: SME/SME2, FEAT_RPRES, SVE F32MM, LRCPC3, RNDR, CSSC, HBC. Windows traps IC IVAU in EL0 (SCTLR.UCI=0), bridged via Win32 FlushInstructionCache for our 24-reg Lua JIT."))
								},
							},
							{
								ID:    "n1x-reg-meth",
								Title: kit.Lit("CNTVCT_EL0 Normalization & 20-Core PC-Sampling Methodology"),
								Badge: kit.Lit("288,520 PC Samples"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Instruction latencies and throughputs (102 instructions + Tasks B–H) were measured via win32/n1x_isa_matrix_probe.c using unrolled 256-deep dependency chains and 12-way independent streams pinned to cpu15 (X925) and cpu0 (A725), timed with 1.000 GHz CNTVCT_EL0 and normalized to each core's active peak clock. The 20-core flamegraph was captured via opt-in randomized-interval (150–350 us) SuspendThread + GetThreadContext(CONTEXT_CONTROL) sampling across all 20 pinned threads (93,720 samples at 720p + 194,800 at 4K on commit 8dd4859) symbolized against all 1,479 labels in src/aarch64/neon3d_n1x.hex."))
								},
							},
						},
					})
				},
			},
		}),
	)
}

func renderC2CHeatmap() h.Node {
	headCells := make([]h.Item, 0, 21)
	headCells = append(headCells, h.Th(heatmapHeadStyle.Sheet(), h.T("Core")))
	for j := 0; j < 20; j++ {
		lbl := fmt.Sprintf("C%02d", j)
		if j < 5 {
			lbl = fmt.Sprintf("A%d", j)
		} else if j < 10 {
			lbl = fmt.Sprintf("X%d", j)
		} else if j < 15 {
			lbl = fmt.Sprintf("A%d", j)
		} else {
			lbl = fmt.Sprintf("X%d", j)
		}
		headCells = append(headCells, h.Th(heatmapHeadStyle.Sheet(), h.T(lbl)))
	}

	rows := make([]h.Item, 0, 20)
	for i := 0; i < 20; i++ {
		clusterTag := "C0·A"
		if i >= 5 && i < 10 {
			clusterTag = "C0·X"
		} else if i >= 10 && i < 15 {
			clusterTag = "C1·A"
		} else if i >= 15 {
			clusterTag = "C1·X"
		}
		cells := make([]h.Item, 0, 21)
		cells = append(cells, h.Th(heatmapHeadStyle.Sheet(), h.T(fmt.Sprintf("%s%02d", clusterTag, i))))
		for j := 0; j < 20; j++ {
			v := n1xC2CMatrix[i][j]
			if i == j {
				cells = append(cells, h.Td(heatmapCellBase.Sheet(), heatmapSelf.Sheet(), h.T("—")))
				continue
			}
			tone := heatmapFast.Sheet()
			if v >= 180 {
				tone = heatmapCross.Sheet()
			} else if v >= 100 {
				tone = heatmapWarm.Sheet()
			} else if v >= 80 {
				tone = heatmapMed.Sheet()
			}
			cells = append(cells, h.Td(heatmapCellBase.Sheet(), tone, h.T(fmt.Sprintf("%.0f", v))))
		}
		rows = append(rows, h.Tr(cells...))
	}

	return h.Div(
		heatmapWrapStyle.Sheet(),
		h.P(mutedNoteStyle.Sheet(), h.T("20×20 Atomic Cache-Line Ping-Pong Matrix (ns/hop) — Green <80 ns (Intra-X925), Blue 80–99 ns (Intra-A↔X), Amber 100–179 ns (Intra-A725), Red >=180 ns (Inter-Cluster C0↔C1).")),
		h.Table(
			heatmapTableStyle.Sheet(),
			h.Thead(h.Tr(headCells...)),
			h.Tbody(rows...),
		),
	)
}
