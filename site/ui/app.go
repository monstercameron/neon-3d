package ui

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/app"
	"github.com/monstercameron/GoWebFrameWerks/css"
	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/head"
	"github.com/monstercameron/GoWebFrameWerks/i18n"
	"github.com/monstercameron/GoWebFrameWerks/router"
	"github.com/monstercameron/GoWebFrameWerks/rx"

	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/ds"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
	"github.com/monstercameron/GoWebFrameWidgets/widgets/glyph/all"
)

var (
	theme     = ds.Config{}
	rootStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"line-height: var(--fw-leading-normal); transition: var(--fw-transition-fill)",
		))
	}}
	heroImgStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"width: 100%; height: auto; border-radius: var(--fw-radius-md); border: 1px solid var(--fw-border); box-shadow: var(--fw-shadow-md); display: block",
		))
	}}
	sectionPadStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"padding-block: var(--fw-space-8); scroll-margin-top: 4.5rem",
		))
	}}
	mutedNoteStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"color: var(--fw-muted); font-size: var(--fw-text-sm)",
		))
	}}
)

func newBundle() *i18n.Bundle {
	b := i18n.NewBundle("en")
	msgs := map[string]string{}
	for _, src := range []map[string]string{
		kit.Catalog("en"),
		widgets.Catalog("en"),
		charts.Catalog("en"),
	} {
		for k, v := range src {
			msgs[k] = v
		}
	}
	plurals := kit.Plurals("en")
	maps.Copy(plurals, widgets.Plurals("en"))
	b.AddCatalog("en", i18n.Catalog{Messages: msgs, Plurals: plurals})
	return b
}

// NewApp constructs the multi-page GoWebFrameWerks + GoWebFrameWidgets report:
//   - /             Thesis, Causal Optimization Precedence DAG, Benchmarks & Gallery
//   - /uarch        Qualcomm Oryon 18-Core CPU Microarchitecture & PMU ISA Exploration
//   - /n1x          NVIDIA RTX Spark N1X 20-Core CPU uArch, Flamegraph & ISA Matrix
//   - /windowing    Hyprland Wayland vs Windows 11 Win32 Windowing & Input Hooks
//   - /architecture NEON-3D Core Engine Microarchitecture Infographic Walkthrough
func NewApp(opts ...router.MuxOption) *app.App {
	mux := router.New(opts...)
	mux.HandleIndex(reportPage)
	mux.Handle("/uarch", uarchPage)
	mux.Handle("/n1x", n1xUarchPage)
	mux.Handle("/windowing", windowingPage)
	mux.Handle("/architecture", engineArchPage)
	mux.Handle("/precedence", reportPage)
	mux.Handle("/benchmarks", reportPage)
	mux.Handle("/gallery", reportPage)

	global := append([]css.GlobalRule{}, theme.Globals()...)
	global = append(global, all.Globals()...)
	return app.New(mux,
		app.WithGlobalCSS(global...),
		app.WithI18n(i18n.Config{
			DefaultLocale: "en",
			Supported:     []string{"en"},
			Bundle:        newBundle(),
		}),
	)
}

func pageShell(ctx context.Context, _ *router.Context, activePage, pageTitle string, body h.Node) h.Node {
	i18n.SyncDocumentLang(ctx)
	mode := widgets.NewModeToggle(ctx, widgets.ModeToggleOpts{
		Common: kit.Common{ID: "mode-toggle", Size: kit.SizeSm},
		Modes:  []string{"dark", "light"},
	})
	btt := widgets.NewBackToTop(ctx, widgets.BackToTopOpts{})

	isPage := func(p string) rx.Getter[bool] {
		return func(*rx.Track) bool { return activePage == p }
	}

	return mode.Root(
		rootStyle.Sheet(),
		head.BindTitle(kit.Lit(pageTitle).Getter(ctx)),
		btt.Top(),
		widgets.NavBar(ctx, widgets.NavBarOpts{
			Brand:     kit.Lit("NEON-3D"),
			Version:   kit.Lit("145 KiB ELF64"),
			BrandHref: "/",
			Sticky:    true,
			Links: []widgets.NavLink{
				{ID: "nav-home", Label: kit.Lit("Thesis & Precedence"), Href: "/", Current: isPage("home")},
				{ID: "nav-uarch", Label: kit.Lit("Oryon uArch"), Href: "/uarch", Current: isPage("uarch")},
				{ID: "nav-n1x", Label: kit.Lit("N1X uArch"), Href: "/n1x", Current: isPage("n1x")},
				{ID: "nav-win", Label: kit.Lit("Hyprland vs Win32"), Href: "/windowing", Current: isPage("windowing")},
				{ID: "nav-arch", Label: kit.Lit("Engine Infographic"), Href: "/architecture", Current: isPage("architecture")},
			},
			Trailing: func(ctx context.Context) h.Node {
				return mode.Node(ctx)
			},
		}),
		body,
		footerSection(ctx),
		btt.Node(ctx),
		h.Div(h.ID("modal-root")),
	)
}

func reportPage(ctx context.Context, rc *router.Context) h.Node {
	selectedNode := rx.New("N15")
	tableRows := rx.NewEqual(precedenceRows, slices.Equal[[]PrecedenceRow])
	activeTab := rx.New("dag")

	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapXL,
				Items: []func(context.Context) h.Node{
					heroSection,
					statsStripSection,
					deepDiveNavSection,
					thesisSection,
					func(ctx context.Context) h.Node {
						return precedenceSection(ctx, selectedNode, tableRows, activeTab)
					},
					benchmarksSection,
					progressSection,
					gallerySection,
					warStoriesSection,
					reproSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "home", "NEON-3D · Are We Ready to Ditch Programming Languages?", body)
}

func deepDiveNavSection(ctx context.Context) h.Node {
	return widgets.FeatureGrid(ctx, widgets.FeatureGridOpts{
		Label:   kit.Lit("Dedicated technical deep-dive pages"),
		Columns: 2,
		Ruled:   true,
		Items: []widgets.CardOpts{
			{
				Eyebrow: kit.Lit("DEDICATED PAGE · HARDWARE PMU RESEARCH"),
				Title:   kit.Lit("Qualcomm Oryon 18-Core CPU uArch ->"),
				Tone:    widgets.ToneInfo,
				Href:    "#/uarch",
				Text:    kit.Lit("Interactive 18-core silicon die/cluster/cache topology graph (inspect cores, measure hops, overlay NEON-3D phases), 18-core hardware PMU flamegraph (425k samples), Prime vs Perf 2x asymmetry, 256 KiB vs 64 KiB L1d cliffs, SME contention, FDIV.4S vs 1-NR, and 24-instruction PMU matrix."),
			},
			{
				Eyebrow: kit.Lit("DEDICATED PAGE · CROSS-SILICON PROBE"),
				Title:   kit.Lit("NVIDIA RTX Spark N1X 20-Core CPU uArch ->"),
				Tone:    widgets.ToneWarning,
				Href:    "#/n1x",
				Text:    kit.Lit("Interactive 20-core silicon die/cluster/cache topology graph (clickable 20x20 hop arcs + 4-mode DSU phase overlay), 20-core PC-sampled flamegraph (288.5k samples), asymmetric 8/16 MiB L3 cliffs, 220 ns bounce heatmap, 102-instruction ISA matrix, Tasks B–H, and Waves 1–9 (862/362/62 FPS)."),
			},
			{
				Eyebrow: kit.Lit("DEDICATED PAGE · OS DISPLAY & INPUT HOOKS"),
				Title:   kit.Lit("Hyprland Wayland vs Windows 11 Win32 Hooks ->"),
				Tone:    widgets.ToneInfo,
				Href:    "#/windowing",
				Text:    kit.Lit("How one 144.8 KiB bare-metal AArch64 binary opens native windows on both OSes: AF_UNIX + SCM_RIGHTS memfd + wp_viewporter + zwp_relative_pointer on Hyprland vs the 800B x18 TEB syscall trampoline, Per-Monitor V2 DPI, StretchDIBits, DwmFlush & WM_INPUT on Windows 11."),
			},
			{
				Eyebrow: kit.Lit("DEDICATED PAGE · VISUAL WALKTHROUGH"),
				Title:   kit.Lit("Core Engine Microarchitecture Infographic ->"),
				Tone:    widgets.ToneSuccess,
				Href:    "#/architecture",
				Text:    kit.Lit("Visual blueprints of the 10-phase TBDR pipeline, per-phase microsecond budget, 144.8 KiB ELF64 anatomy, 18-core 64-bit ticket barrier, flat zero-malloc mmap slabs, and 32-register SIMD pinning."),
			},
		},
	})
}

func heroSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("thesis"),
		sectionPadStyle.Sheet(),
		widgets.Hero(ctx, widgets.HeroOpts{
			Layout: widgets.HeroVisualEnd,
			Title:  kit.Lit("Are We Ready to Ditch Programming Languages Altogether?"),
			Lead:   kit.Lit("An empirical test: building a full multi-core AAA PBR 3D engine, Jolt rigid-body physics solver, skeletal skinning pipeline, and 24-register Lua JIT in 148,256 bytes (144.8 KiB) of formally checked AArch64 machine code via vercel-labs/zerolang + zero prove — with zero C compiler, zero LLVM, zero assembler, zero linker, zero libc, and zero GPU."),
			Copy: func(ctx context.Context) h.Node {
				return widgets.Stack(ctx, widgets.StackOpts{
					Row:  true,
					Wrap: true,
					Gap:  widgets.GapXS,
					Items: []func(context.Context) h.Node{
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("148,256 B Oryon · 146,752 B N1X"), Tone: widgets.ToneInfo})
						},
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("0 Undefined Insns"), Tone: widgets.ToneSuccess})
						},
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("506–515 FPS Oryon · 362 FPS N1X (720p)"), Tone: widgets.ToneSuccess})
						},
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("68–72 FPS Oryon · 62 FPS N1X (4K)"), Tone: widgets.ToneWarning})
						},
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("39.0x AArch64 Lua JIT"), Tone: widgets.ToneInfo})
						},
					},
				})
			},
			Controls: func(ctx context.Context) h.Node {
				return widgets.Stack(ctx, widgets.StackOpts{
					Row:  true,
					Wrap: true,
					Gap:  widgets.GapSM,
					Items: []func(context.Context) h.Node{
						func(ctx context.Context) h.Node {
							return widgets.Card(ctx, widgets.CardOpts{
								Flat: true,
								Actions: []widgets.Action{
									{ID: "go-uarch", Label: kit.Lit("Oryon uArch"), Href: "/uarch", Variant: kit.Primary},
									{ID: "go-n1x", Label: kit.Lit("N1X uArch"), Href: "/n1x", Variant: kit.Outline},
									{ID: "go-win", Label: kit.Lit("Hyprland vs Win32"), Href: "/windowing", Variant: kit.Outline},
									{ID: "go-arch", Label: kit.Lit("Engine Infographic"), Href: "/architecture", Variant: kit.Outline},
									{ID: "ext-zerolang", Label: kit.Lit("zerolang ↗"), Href: "https://github.com/vercel-labs/zerolang", Variant: kit.Outline},
									{ID: "ext-zeroprove", Label: kit.Lit("zero prove ↗"), Href: "https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md", Variant: kit.Outline},
								},
							})
						},
					},
				})
			},
			Visual: func(_ context.Context) h.Node {
				return h.Figure(
					h.Img(
						heroImgStyle.Sheet(),
						h.Src("images/shoothouse_hero.png"),
						h.Alt("NEON-3D Shoothouse rendered at 1920x1080 on CPU with full PBR, TAA, GTAO, HDR Bloom, CAS, and skeletal pistol"),
						h.Attr("width", "1920"),
						h.Attr("height", "1080"),
					),
					h.Figcaption(mutedNoteStyle.Sheet(), h.T("Captured directly from the 148,256 B zerolang binary (1920x1080 --fx-ultra, CPU-only Qualcomm Oryon).")),
				)
			},
		}),
	)
}

func statsStripSection(ctx context.Context) h.Node {
	return widgets.StatGrid(ctx, widgets.StatGridOpts{
		Label:   kit.Lit("Key empirical measurements"),
		Columns: 4,
		Strip:   true,
		Items: []widgets.StatItem{
			{Kind: kit.Lit("BINARY"), Label: kit.Lit("Complete AAA Engine ELF64"), Value: kit.Lit("144.8"), Unit: kit.Lit("KiB"), Note: kit.Lit("148,256 B Oryon · 146,752 B N1X · lint-offsets clean")},
			{Kind: kit.Lit("CROSS-SILICON 4K"), Label: kit.Lit("720p & Native 4K --fx-ultra"), Value: kit.Lit("506 / 68"), Unit: kit.Lit("FPS"), Note: kit.Lit("Oryon 515/72 peak · N1X 362 FPS 720p / 62 FPS 4K")},
			{Kind: kit.Lit("PHYSICS"), Label: kit.Lit("NEON Jolt Solver Speedup"), Value: kit.Lit("46.0–71.3"), Unit: kit.Lit("x"), Note: kit.Lit("8.9 us chaos · 4.9 us settled (120 bodies)")},
			{Kind: kit.Lit("SCRIPTING"), Label: kit.Lit("Pure-zerolang AArch64 Lua JIT"), Value: kit.Lit("39.0"), Unit: kit.Lit("x"), Note: kit.Lit("2.50 us/frame · 3.08 ns/particle · 24 FP regs")},
		},
	})
}

func thesisSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("THE THESIS"),
						Title:        kit.Lit("What Happens When You Delete the Entire Compiler Stack?"),
						Lead:         kit.Lit("Every layer of abstraction between human intent and silicon carries a tax — binary bloat, opaque register allocation, hidden synchronization, and toolchain friction. NEON-3D tested the extreme limit: emitting raw AArch64 ELF64 machine code directly via zerolang and formally checking layout invariants with zero prove."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.FeatureGrid(ctx, widgets.FeatureGridOpts{
						Label:   kit.Lit("Thesis findings"),
						Columns: 3,
						Ruled:   true,
						Items: []widgets.CardOpts{
							{
								Eyebrow: kit.Lit("01 · WHERE DIRECT SILICON WINS"),
								Title:   kit.Lit("Zero Abstraction Tax, Total Microarchitecture Control"),
								Tone:    widgets.ToneSuccess,
								Text:    kit.Lit("In 98 KiB we fit a 10-phase TBDR rasterizer, Cook-Torrance PBR, TAA, GTAO, 5-stage HDR Bloom, CAS, 180-deg motion blur, 2.5D tiled lights, Jolt physics, skeletal skinning, Wayland client, and a 24-register Lua JIT. Direct machine code let us pin exact registers (s8..s31, x24), enable FPCR.AH=1, align 64B bone slabs, and drop SME after proving 18-core NEON beat it by 6x."),
							},
							{
								Eyebrow: kit.Lit("02 · WHERE LANGUAGES STILL MATTER"),
								Title:   kit.Lit("ABI Discipline, Portability & Human Ergonomics"),
								Tone:    widgets.ToneWarning,
								Text:    kit.Lit("Raw ISA emission has zero safety net. One wrong encoding — like AArch64 ADD (shifted register) treating register 31 as XZR instead of SP — silently corrupts state. Without a type system, debugger symbols, or portable IR, multi-engineer teams and cross-architecture targets pay a steep maintenance cost unless guarded by automated proofs."),
							},
							{
								Eyebrow: kit.Lit("03 · THE HONEST VERDICT"),
								Title:   kit.Lit("Not 'No Languages' — Verified Meta-Emitters + Embedded JITs"),
								Tone:    widgets.ToneInfo,
								Text:    kit.Lit("We are NOT ready to hand-type raw hex for general software. We ARE ready to collapse the 20-layer compiler/runtime stack: high-level intent + AI/Python meta-emitters + formal machine-code verifiers (zero prove) for the hot 98 KiB core, paired with a tiny self-hosted JIT (NLUA -> AArch64) for ergonomic gameplay."),
							},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Tone:  widgets.ToneInfo,
						Title: kit.Lit("Key Architectural Lesson: Separate the 98 KiB Silicon Kernel from Gameplay"),
						Text:  kit.Lit("Once the engine core embedded a 1.1 KiB AArch64 Lua JIT (3.08 ns/particle, 100% bit-exact), gameplay authors stopped touching machine code altogether — writing readable Lua scripts that compile straight to zero-spill 24-register ARM64 at startup."),
					})
				},
			},
		}),
	)
}

func precedenceSection(
	ctx context.Context,
	selectedNode *rx.Signal[string],
	tableRows *rx.Signal[[]PrecedenceRow],
	activeTab *rx.Signal[string],
) h.Node {
	nodes := buildPrecedenceNodes()
	return h.Section(
		h.ID("precedence"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("CAUSAL PRECEDENCE TIMELINE"),
						Title:        kit.Lit("Optimization Order by Precedence — Not Calendar Time"),
						Lead:         kit.Lit("Performance breakthroughs are not isolated points on a wall-clock timeline; they form a strict dependency graph. Click any node in the precedence DAG to inspect its prerequisites, what it unlocked, and its measured impact."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Tabs(ctx, widgets.TabsOpts{
						Label: kit.Lit("Precedence views"),
						Value: activeTab,
						Tabs: []widgets.Tab{
							{
								ID:    "dag",
								Label: kit.Lit("Interactive Precedence DAG"),
								Badge: kit.Lit("16 Nodes · 25 Edges"),
								Body: func(ctx context.Context) h.Node {
									return widgets.Stack(ctx, widgets.StackOpts{
										Gap: widgets.GapMD,
										Items: []func(context.Context) h.Node{
											func(_ context.Context) h.Node {
												return h.P(mutedNoteStyle.Sheet(), h.T("Directed edges flow strictly from prerequisite -> unlocked optimization (Tier 0 on the left to Tier 4 Triple-A release on the right). Click any node to open its telemetry inspector."))
											},
											func(ctx context.Context) h.Node {
												return widgets.NodeEditor(ctx, widgets.NodeEditorOpts{
													Label:    kit.Lit("NEON-3D Optimization Causal Precedence DAG"),
													Nodes:    nodes,
													Edges:    precedenceEdges,
													Selected: selectedNode,
													Lines:    widgets.EditorLinesDrawn,
													ReadOnly: func(*rx.Track) bool { return true },
													MinZoom:  55,
													MaxZoom:  140,
												})
											},
										},
									})
								},
							},
							{
								ID:    "table",
								Label: kit.Lit("Full Precedence Ledger"),
								Badge: kit.Lit("Search & Filter"),
								Body: func(ctx context.Context) h.Node {
									return widgets.DataTable(ctx, widgets.DataTableOpts[PrecedenceRow]{
										Title:      kit.Lit("Optimization Milestones Ordered by Causal Precedence Tier"),
										Rows:       tableRows,
										Key:        func(r PrecedenceRow) string { return r.ID },
										Searchable: true,
										Striped:    true,
										SortBy:     "order",
										Columns: []widgets.Column[PrecedenceRow]{
											{
												ID:       "order",
												Title:    kit.Lit("#"),
												Numeric:  true,
												Sortable: true,
												Value:    func(r PrecedenceRow) string { return fmt.Sprintf("%02d", r.Order) },
												Less:     func(a, b PrecedenceRow) int { return a.Order - b.Order },
											},
											{
												ID:       "tier",
												Title:    kit.Lit("Precedence Tier"),
												Sortable: true,
												Facet:    true,
												Value:    func(r PrecedenceRow) string { return r.Tier },
											},
											{
												ID:        "stage",
												Title:     kit.Lit("Optimization Milestone"),
												RowHeader: true,
												Sortable:  true,
												Value:     func(r PrecedenceRow) string { return r.Stage },
											},
											{
												ID:       "subsystem",
												Title:    kit.Lit("Subsystem"),
												Sortable: true,
												Facet:    true,
												Value:    func(r PrecedenceRow) string { return r.Subsystem },
											},
											{
												ID:    "prereq",
												Title: kit.Lit("Requires"),
												Value: func(r PrecedenceRow) string { return r.Prerequisites },
											},
											{
												ID:    "delta",
												Title: kit.Lit("Before -> After"),
												Value: func(r PrecedenceRow) string { return r.BeforeAfter },
											},
											{
												ID:       "speedup",
												Title:    kit.Lit("Impact"),
												Sortable: true,
												Value:    func(r PrecedenceRow) string { return r.Speedup },
												Cell: func(ctx context.Context, r PrecedenceRow) h.Node {
													return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Speedup), Tone: widgets.ToneSuccess})
												},
											},
											{
												ID:      "size",
												Title:   kit.Lit("ELF Size"),
												Numeric: true,
												Value:   func(r PrecedenceRow) string { return r.BinaryKB },
											},
										},
									})
								},
							},
							{
								ID:    "pipeline",
								Label: kit.Lit("10-Phase Frame Pipeline"),
								Badge: kit.Lit("18-Core Flow"),
								Body: func(ctx context.Context) h.Node {
									return widgets.FlowSteps(ctx, widgets.FlowStepsOpts{
										Label: kit.Lit("10-Phase 18-Core TBDR Frame Execution Flow"),
										Steps: pipelineFlowSteps,
									})
								},
							},
						},
					})
				},
			},
		}),
	)
}

func benchmarksSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("benchmarks"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("MEASURED TELEMETRY · QUALCOMM ORYON 18-CORE & NVIDIA N1X 20-CORE"),
						Title:        kit.Lit("Throughput Progression, Cross-Silicon 4K Scaling & Subsystem Speedups"),
						Lead:         kit.Lit("All figures measured on idle hardware via --bench medians on unified commit 8dd4859 with deterministic CRC32C/PSNR verification against reference scalar builds. Toggle 'Show data' on any chart to inspect the exact underlying table."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Line(ctx, charts.LineOpts{
						Title:      kit.Lit("720p Full --fx-ultra Frame Rate Across Precedence Stages"),
						Series:     func(*rx.Track) []charts.Series { return ultraFPSSeries },
						Curve:      charts.CurveSmooth,
						Markers:    true,
						DataToggle: true,
						Legend:     charts.LegendBottom,
						XTitle:     kit.Lit("Precedence Stage"),
						YTitle:     kit.Lit("Frames per Second (FPS)"),
						Styles:     []charts.LineStyle{{Palette: 1, Fill: 1, FillFade: true}},
						FormatX: func(v float64) string {
							idx := int(v + 0.5)
							if idx >= 0 && idx < len(stageLabels) {
								return stageLabels[idx]
							}
							return fmt.Sprintf("P%d", idx)
						},
						FormatY: func(v float64) string {
							return fmt.Sprintf("%.0f FPS", v)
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
								return charts.Bar(ctx, charts.BarOpts{
									Title:         kit.Lit("Cross-Silicon Resolution Scaling: 360p -> Native 4K UHD (previous range scene)"),
									Labels:        func(*rx.Track) []kit.Text { return resLabels },
									Series:        func(*rx.Track) []charts.Values { return resBarValues },
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendBottom,
									CategoryTitle: kit.Lit("Resolution"),
									ValueTitle:    kit.Lit("Median FPS"),
									FormatValue: func(v float64) string {
										return fmt.Sprintf("%.0f", v)
									},
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:         kit.Lit("Subsystem Optimization Speedups (Measured Multiplier)"),
									Labels:        func(*rx.Track) []kit.Text { return speedupLabels },
									Series:        func(*rx.Track) []charts.Values { return speedupBarValues },
									Horizontal:    true,
									ShowValues:    true,
									DataToggle:    true,
									Legend:        charts.LegendNone,
									ValueTitle:    kit.Lit("Speedup Factor (x)"),
									FormatValue: func(v float64) string {
										return fmt.Sprintf("%.1fx", v)
									},
								})
							},
						},
					})
				},
			},
		}),
	)
}

// progressSection shows the shooting range at each stage of its rebuild, all from the same spot.
func progressSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("progress"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("THE SHOOTING RANGE OVER TIME"),
						Title:        kit.Lit("One Room, Seven Stages"),
						Lead:         kit.Lit("The same spot in the range as it was rebuilt, from the first version to the current one, then the finished demo in action. Every frame is a live capture from the CPU-only engine. Click an image to step through them in order."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.ImageGallery(ctx, widgets.ImageGalleryOpts{
						Label:   kit.Lit("Shooting range rebuild, stage by stage"),
						Images:  progressImages,
						Columns: widgets.GalleryColumnsRoomy,
						Gap:     widgets.GapMD,
					})
				},
			},
		}),
	)
}

func gallerySection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("gallery"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("VERIFIED CPU-ONLY RENDERS"),
						Title:        kit.Lit("Visual Showcase — 100% Pure Machine Code, Zero GPU"),
						Lead:         kit.Lit("Every frame below was rasterized, shaded, shadowed, anti-aliased, bloomed, and tonemapped solely by the 148,256-byte ELF64 binary on Linux AArch64. Click any image to inspect full-resolution detail in the lightbox."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.ImageGallery(ctx, widgets.ImageGalleryOpts{
						Label:   kit.Lit("NEON-3D verified render showcase"),
						Images:  galleryImages,
						Columns: widgets.GalleryColumnsRoomy,
						Gap:     widgets.GapMD,
					})
				},
			},
		}),
	)
}

func warStoriesSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("warstories"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("FIELD NOTES FROM BARE SILICON"),
						Title:        kit.Lit("Five Moments Direct Machine Code Forced Real Understanding"),
						Lead:         kit.Lit("When there is no compiler hiding the hardware, every microarchitectural quirk becomes an immediate empirical discovery."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Accordion(ctx, widgets.AccordionOpts{
						Multiple: true,
						Open:     []int{0, 1},
						Sections: []widgets.Section{
							{
								ID:    "ws-sme",
								Title: kit.Lit("1. Why We Dropped SME After Benchmarking All 18 Oryon Cores"),
								Badge: kit.Lit("6x Cluster Reality"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("On paper, 512-bit Streaming SVE / SME looks like a free 4x win over 128-bit NEON. Microbenchmarking proved the opposite on Qualcomm Oryon: the SME unit is shared across an entire 6-core cluster (~15 FP32 FMA lanes/cycle cluster-wide vs 96 lanes/cycle across 6 NEON cores) and SMSTART/SMSTOP costs ~65 cycles. Dropping SME for 18-core NEON unlocked 6x real shading throughput."))
								},
							},
							{
								ID:    "ws-barrier",
								Title: kit.Lit("2. The Preemption Deadlock & Single-Word 64-Bit Ticket Barrier"),
								Badge: kit.Lit("0/93 Hangs"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Under OS preemption, separating epoch and work-count reads allowed a late worker to pair one phase's epoch with the next phase's item count, causing silent hangs in 7/43 stress runs. Packing (epoch | phase | total) into one atomic 64-bit word and pinning workers to clusters instead of rigid single cores eliminated the deadlock completely (0/93 stress runs)."))
								},
							},
							{
								ID:    "ws-sp-xzr",
								Title: kit.Lit("3. The AArch64 ADD (Shifted Register) SP=XZR Hazard"),
								Badge: kit.Lit("ISA Trap"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("In ARM64, ADD Xd, Xn, Xm, LSL #4 encodes register 31 as XZR — never SP! Using SP as the base in a shifted-register ADD silently computes 0 + offset and dereferences a near-null address. Catching this reinforced our thesis: bare-metal emission requires automated formal lints (zero prove + custom encoder assertions) to replace compiler type safety."))
								},
							},
							{
								ID:    "ws-fpcr",
								Title: kit.Lit("4. Free Precision: One MSR FPCR.AH=1 Instruction"),
								Badge: kit.Lit("16.9 -> 22.5 bits"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Without FPCR.AH=1 (RPRES), one Newton-Raphson step on FRECPE/FRSQRTE delivered only 16.9 / 15.9 bits of mantissa precision. Flipping one control-register bit per worker thread at startup jumped accuracy to 22.5 / 22.2 bits at zero per-pixel cycle cost."))
								},
							},
							{
								ID:    "ws-jit",
								Title: kit.Lit("5. A 1.1 KiB Self-Hosted AArch64 Lua JIT Beating Interpreters by 39x"),
								Badge: kit.Lit("3.08 ns/particle"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Instead of shipping LuaJIT or writing gameplay in raw hex, we emitted a 1.1 KiB compiler directly inside our zerolang binary. It maps 24 live Lua FP locals directly to s8..s31 with zero stack spills, pins the particle array pointer in x24, flushes I-cache via DC CVAU/IC IVAU/DSB/ISB, and runs 640 particles + 32 script calls in 2.50 us — 100% bit-exact with the bytecode interpreter."))
								},
							},
						},
					})
				},
			},
		}),
	)
}

func reproSection(ctx context.Context) h.Node {
	cmds := strings.Join([]string{
		"# 1. Emit & verify both Oryon (148,256 B) and N1X (146,752 B) zerolang targets (zero C/LLVM/libc)",
		"python3 scripts/emit_m1_hex.py --target oryon && ./bin/zero lint-offsets --file src/aarch64/neon3d_m1_obj.hex",
		"python3 scripts/emit_m1_hex.py --target n1x   && ./bin/zero lint-offsets --file src/aarch64/neon3d_n1x.hex",
		"",
		"# 2. Launch the Triple-A Shoothouse live in Wayland (1280x720, 12 threads)",
		"./build/neon3d_m1_obj assets/pistol_fps.obj --fps \\",
		"  --tex assets/pistol_range.n3vt --anim assets/pistol.skl \\",
		"  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \\",
		"  --fx-ultra --res 1280x720 -j 12",
		"",
		"# 3. Benchmark Native 4K UHD (--fx-ultra, 17 threads)",
		"./build/neon3d_m1_obj assets/pistol_fps.obj --fps \\",
		"  --tex assets/pistol_range.n3vt --anim assets/pistol.skl \\",
		"  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \\",
		"  --fx-ultra --res 3840x2160 -j 17 --bench",
	}, "\n")

	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.CodeBlock(ctx, widgets.CodeBlockOpts{
			Title:       kit.Lit("Reproduce Locally on Linux AArch64 (or Win11 ARM64 via win32/)"),
			Language:    "bash",
			Code:        cmds,
			LineNumbers: true,
		}),
	)
}

func footerSection(ctx context.Context) h.Node {
	return widgets.Footer(ctx, widgets.FooterOpts{
		Label: kit.Lit("NEON-3D Project Metadata"),
		Note:  kit.Lit("Built with GoWebFrameWerks & GoWebFrameWidgets · Engine binaries verified via vercel-labs/zerolang + zero prove (148,256 B Oryon · 146,752 B N1X · 0 undefined AArch64 insns)."),
		Cells: []widgets.FooterCell{
			{
				Label: kit.Lit("ENGINE BINARIES"),
				Value: kit.Lit("148,256 B Oryon · 146,752 B N1X"),
				Wide:  true,
			},
			{
				Label: kit.Lit("TOOLCHAIN & STACK"),
				Links: []widgets.FooterLink{
					{Label: kit.Lit("vercel-labs/zerolang"), Href: "https://github.com/vercel-labs/zerolang", External: true},
					{Label: kit.Lit("zero prove (SMT)"), Href: "https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md", External: true},
					{Label: kit.Lit("GoWebFrameWerks"), Href: "https://github.com/monstercameron/GoWebFrameWerks", External: true},
					{Label: kit.Lit("GoWebFrameWidgets"), Href: "https://github.com/monstercameron/GoWebFrameWidgets", External: true},
				},
			},
			{
				Label: kit.Lit("PAGES"),
				Links: []widgets.FooterLink{
					{Label: kit.Lit("Thesis & Precedence"), Href: "/"},
					{Label: kit.Lit("Oryon uArch"), Href: "/uarch"},
					{Label: kit.Lit("N1X uArch"), Href: "/n1x"},
					{Label: kit.Lit("Hyprland vs Win32"), Href: "/windowing"},
					{Label: kit.Lit("Engine Infographic"), Href: "/architecture"},
					{Label: kit.Lit("GitHub Repo"), Href: "https://github.com/monstercameron/neon-3d", External: true},
				},
			},
		},
	})
}
