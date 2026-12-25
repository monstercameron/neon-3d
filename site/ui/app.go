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
			"line-height: var(--fw-leading-normal); transition: var(--fw-transition-fill); --fw-size-title: 100%; --fw-size-lead: 84ch",
		))
	}}
	heroImgStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"width: 100%; height: auto; border-radius: var(--fw-radius-md); border: 1px solid var(--fw-border); box-shadow: var(--fw-shadow-md); display: block",
		))
	}}
	sectionPadStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"padding-block: var(--fw-space-6); scroll-margin-top: 4.5rem",
		))
	}}
	mutedNoteStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"color: var(--fw-muted); font-size: var(--fw-text-sm)",
		))
	}}
	dagWrapStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"background: var(--fw-surface); border: 1px solid var(--fw-border); border-radius: var(--fw-radius-md); padding: var(--fw-space-md); overflow-x: auto",
		))
	}}
	dagSvgStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"width: 100%; height: auto; display: block; min-width: 720px",
		))
	}}
	dagDetailBarStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: var(--fw-space-md); background: var(--fw-surface-elev); border: 1px solid var(--fw-border); border-radius: var(--fw-radius-md); padding: var(--fw-space-md)",
		))
	}}
	dagLabelStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"font-size: var(--fw-text-xs); text-transform: uppercase; letter-spacing: 0.06em; color: var(--fw-muted); margin: 0 0 4px 0",
		))
	}}
	dagValStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"font-size: var(--fw-text-sm); color: var(--fw-fg); font-weight: 600; margin: 0",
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

// NewApp constructs the 6-page GoWebFrameWerks + GoWebFrameWidgets report:
//   - /             Thesis, Live Flamegraph, C vs Bare-Metal Evidence, Precedence DAG & Gallery
//   - /journey      Research Journey & Devlog: "We Built 10 Clever Optimizations and Threw Out 7"
//   - /uarch        Qualcomm Oryon 18-Core CPU Microarchitecture & PMU ISA Exploration
//   - /n1x          NVIDIA RTX Spark N1X 20-Core CPU uArch, Flamegraph & ISA Matrix
//   - /windowing    Hyprland Wayland vs Windows 11 Win32 Windowing & Input Hooks
//   - /architecture NEON-3D Core Engine Microarchitecture Infographic Walkthrough
func NewApp(opts ...router.MuxOption) *app.App {
	mux := router.New(opts...)
	mux.HandleIndex(reportPage)
	mux.Handle("/journey", journeyPage)
	mux.Handle("/devlog", journeyPage)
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
			Brand:      kit.Lit("NEON-3D"),
			Version:    kit.Lit("101.4 KiB ELF64"),
			BrandHref:  "/",
			Sticky:     true,
			Fit:        widgets.FitWide,
			NarrowMode: widgets.NarrowWrap,
			Links: []widgets.NavLink{
				{ID: "nav-home", Label: kit.Lit("Thesis & Proof"), Href: "/", Current: isPage("home")},
				{ID: "nav-journey", Label: kit.Lit("Journey"), Href: "/journey", Current: isPage("journey")},
				{ID: "nav-uarch", Label: kit.Lit("Oryon uArch"), Href: "/uarch", Current: isPage("uarch")},
				{ID: "nav-n1x", Label: kit.Lit("N1X uArch"), Href: "/n1x", Current: isPage("n1x")},
				{ID: "nav-win", Label: kit.Lit("Hyprland vs Win32"), Href: "/windowing", Current: isPage("windowing")},
				{ID: "nav-arch", Label: kit.Lit("Engine uArch"), Href: "/architecture", Current: isPage("architecture")},
			},
			Trailing: func(ctx context.Context) h.Node {
				return mode.Node(ctx)
			},
		}),
		body,
		widgets.Container(ctx, widgets.ContainerOpts{
			Fit: widgets.FitWide,
			Body: func(ctx context.Context) h.Node {
				return footerSection(ctx)
			},
		}),
		btt.Node(ctx),
		h.Div(h.ID("modal-root")),
	)
}

func reportPage(ctx context.Context, rc *router.Context) h.Node {
	selectedNode := rx.New("audio")
	tableRows := rx.NewEqual(precedenceRows, slices.Equal[[]PrecedenceRow])
	cRows := rx.NewEqual(cCompareRows, slices.Equal[[]CCompareRow])
	activeTab := rx.New("dag")
	flameChip := rx.New("oryon")

	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapXL,
				Items: []func(context.Context) h.Node{
					heroSection,
					statsStripSection,
					func(ctx context.Context) h.Node {
						return homeFlamegraphSection(ctx, flameChip)
					},
					func(ctx context.Context) h.Node {
						return cVsAsmSection(ctx, cRows)
					},
					func(ctx context.Context) h.Node {
						return precedenceSection(ctx, selectedNode, tableRows, activeTab)
					},
					crossSiliconSection,
					progressionSection,
					deepDiveNavSection,
					gallerySection,
					warStoriesSection,
					reproSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "home", "NEON-3D · Are We Ready to Ditch Programming Languages?", body)
}

func heroSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("thesis"),
		sectionPadStyle.Sheet(),
		widgets.Hero(ctx, widgets.HeroOpts{
			Layout: widgets.HeroVisualEnd,
			Title:  kit.Lit("Are We Ready to Ditch Programming Languages?"),
			Lead:   kit.Lit("NEON-3D is a 103,864-byte (101.4 KiB) Linux AArch64 ELF64 & 129,536-byte (126.5 KiB) Windows 11 ARM64 PE32+ AAA 3D engine — PBR, TAA, GTAO, Bloom, CAS, Jolt physics, skeletal skinning, 16-voice audio mixer, and a 24-register Lua JIT — that rebuilds byte for byte from source with zero C compiler, zero linker, zero libc, zero CRT, and zero GPU on BOTH Linux and Windows."),
			Copy: func(ctx context.Context) h.Node {
				return widgets.Stack(ctx, widgets.StackOpts{
					Row:  true,
					Wrap: true,
					Gap:  widgets.GapXS,
					Items: []func(context.Context) h.Node{
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("103,864 B Linux ELF64"), Tone: widgets.ToneInfo})
						},
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("506 FPS 720p · 68 FPS 4K"), Tone: widgets.ToneSuccess})
						},
						func(ctx context.Context) h.Node {
							return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("0.97x–1.00x Tie vs Same-Algo C"), Tone: widgets.ToneInfo})
						},
					},
				})
			},
			Controls: func(ctx context.Context) h.Node {
				return widgets.Card(ctx, widgets.CardOpts{
					Flat: true,
					Actions: []widgets.Action{
						{ID: "go-journey", Label: kit.Lit("Research Journey"), Href: "/journey", Variant: kit.Primary},
						{ID: "go-uarch", Label: kit.Lit("Oryon uArch"), Href: "/uarch", Variant: kit.Outline},
						{ID: "go-n1x", Label: kit.Lit("N1X uArch"), Href: "/n1x", Variant: kit.Outline},
						{ID: "go-win", Label: kit.Lit("Hyprland vs Win32"), Href: "/windowing", Variant: kit.Outline},
						{ID: "go-arch", Label: kit.Lit("Engine uArch"), Href: "/architecture", Variant: kit.Outline},
						{ID: "ext-zerolang", Label: kit.Lit("zerolang ↗"), Href: "https://github.com/vercel-labs/zerolang", Variant: kit.Outline},
					},
				})
			},
			Visual: func(_ context.Context) h.Node {
				return h.Figure(
					h.Img(
						heroImgStyle.Sheet(),
						h.Src("images/shoothouse_hero.png"),
						h.Alt("NEON-3D Shoothouse rendered at 1920x1080 on CPU"),
						h.Attr("width", "1920"),
						h.Attr("height", "1080"),
					),
					h.Figcaption(mutedNoteStyle.Sheet(), h.T("1920x1080 --fx-ultra CPU render · real measured 187 FPS | 5.33 ms HUD on N1X.")),
				)
			},
		}),
	)
}

func statsStripSection(ctx context.Context) h.Node {
	return widgets.StatGrid(ctx, widgets.StatGridOpts{
		Label:   kit.Lit("Headline empirical measurements"),
		Columns: 4,
		Strip:   true,
		Items: []widgets.StatItem{
			{Kind: kit.Lit("BINARY"), Label: kit.Lit("Linux AArch64 ELF64"), Value: kit.Lit("101.4"), Unit: kit.Lit("KiB"), Note: kit.Lit("Rebuilds byte for byte from source")},
			{Kind: kit.Lit("4K CPU"), Label: kit.Lit("Native 4K UHD --fx-ultra"), Value: kit.Lit("68 / 62"), Unit: kit.Lit("FPS"), Note: kit.Lit("Oryon 18-core / N1X 20-core")},
			{Kind: kit.Lit("REAL .HEX VS C"), Label: kit.Lit("Same-Algo Audio Kernel"), Value: kit.Lit("6.22 / 6.04"), Unit: kit.Lit("us"), Note: kit.Lit("Tie (0.97x) vs Clang -O3 <arm_neon.h> · 4.6x vs idiomatic C")},
			{Kind: kit.Lit("AUDIO DSP"), Label: kit.Lit("16-Voice Hybrid Mixer"), Value: kit.Lit("1.46"), Unit: kit.Lit("us/blk"), Note: kit.Lit("0.014% of 1 core (Windows waveOut)")},
		},
	})
}

// Live Hardware Flamegraph placed directly under the Hero on the Home Page!
func homeFlamegraphSection(ctx context.Context, flameChip *rx.Signal[string]) h.Node {
	return h.Section(
		h.ID("flamegraph"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapMD,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("01 · SILICON PROOF FIRST"),
						Title:        kit.Lit("Where Every CPU Cycle Goes Across All Cores"),
						Lead:         kit.Lit("Click any frame in the hardware-sampled flamegraph to zoom into the exact AArch64 routine. Switch between Qualcomm Oryon (18 cores, Linux PMU) and NVIDIA N1X (20 cores, Win11 ARM64)."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Tabs(ctx, widgets.TabsOpts{
						Label: kit.Lit("Select CPU flamegraph"),
						Value: flameChip,
						Tabs: []widgets.Tab{
							{
								ID:    "oryon",
								Label: kit.Lit("Qualcomm Oryon 18-Core (Linux PMU)"),
								Badge: kit.Lit("425k Samples"),
								Body: func(ctx context.Context) h.Node {
									return uarchFlamegraphSection(ctx)
								},
							},
							{
								ID:    "n1x",
								Label: kit.Lit("NVIDIA N1X 20-Core (Win11 ARM64)"),
								Badge: kit.Lit("288.5k Samples"),
								Body: func(ctx context.Context) h.Node {
									return n1xFlamegraphSection(ctx)
								},
							},
						},
					})
				},
			},
		}),
	)
}

// Missing Evidence: Real head-to-head Clang -O3 C vs Bare-Metal AArch64 comparison!
func cVsAsmSection(ctx context.Context, cRows *rx.Signal[[]CCompareRow]) h.Node {
	return h.Section(
		h.ID("vs-c"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("02 · THE HONEST EVIDENCE · REAL .HEX BINARY VS SAME-ALGORITHM CLANG -O3 C"),
						Title:        kit.Lit("The Gains Come From Knowing the Chip — Not From Avoiding C"),
						Lead:         kit.Lit("Running the actual shipped SYM_AUDIO_MIX_BLOCK binary against Clang -O3 C on the exact same AESE+FCMLA+FP16 algorithm produces a 3% tie (6.22 vs 6.04 us/block; 112.9 vs 112.6 GB/s on Oryon popcount). Both beat idiomatic portable C by 4.6x–4.7x. Direct emission buys 101.4 KiB binary density and explicit register/ABI control, not secret instructions C intrinsics cannot reach. Source: win32/bench_c_vs_asm.c."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:       kit.Lit("Speedup vs Idiomatic Portable C: Knowing the Chip Beats Avoiding C"),
						Labels:      func(*rx.Track) []kit.Text { return cVsAsmLabels },
						Series:      func(*rx.Track) []charts.Values { return cVsAsmValues },
						Horizontal:  true,
						ShowValues:  true,
						DataToggle:  true,
						Legend:      charts.LegendNone,
						ValueTitle:  kit.Lit("Speedup vs Idiomatic C (x)"),
						FormatValue: func(v float64) string { return fmt.Sprintf("%.2fx", v) },
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[CCompareRow]{
						Title:   kit.Lit("Head-to-Head Kernel Measurements (Real .hex Binary vs Clang/GCC -O3 C)"),
						Rows:    cRows,
						Key:     func(r CCompareRow) string { return r.ID },
						Striped: true,
						Columns: []widgets.Column[CCompareRow]{
							{ID: "kernel", Title: kit.Lit("Benchmark"), RowHeader: true, Value: func(r CCompareRow) string { return r.Kernel }},
							{ID: "c", Title: kit.Lit("Clang / GCC -O3 C"), Value: func(r CCompareRow) string { return r.CompilerC }},
							{ID: "asm", Title: kit.Lit("Real .hex Binary / Same Algo"), Value: func(r CCompareRow) string { return r.BareMetal }},
							{
								ID: "delta", Title: kit.Lit("Result"), Value: func(r CCompareRow) string { return r.Delta },
								Cell: func(ctx context.Context, r CCompareRow) h.Node {
									tone := widgets.ToneInfo
									if strings.Contains(r.Delta, "4.") {
										tone = widgets.ToneSuccess
									}
									return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Delta), Tone: tone})
								},
							},
							{ID: "why", Title: kit.Lit("Takeaway"), Value: func(r CCompareRow) string { return r.Why }},
						},
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Tone:  widgets.ToneInfo,
						Title: kit.Lit("The Verdict: Don't Hand-Write Hex for Apps — Separate a 101 KiB Silicon Core from Gameplay"),
						Text:  kit.Lit("Use reproducible meta-emitters (zerolang, rebuilding byte for byte from source) when ultra-small static binaries and exact ABI control matter, and embed a 1.1 KiB AArch64 Lua JIT (30.7x vs VM on 640 particles) so gameplay stays readable Lua (scripts/range_game.lua)."),
					})
				},
			},
		}),
	)
}

// Responsive, self-fitting interactive SVG Causal Precedence Graph (zero cutoff at 1440px, zero internal IDs!).
func renderCausalDAGSVG(selected *rx.Signal[string]) h.Node {
	const (
		svgW  = 1160.0
		svgH  = 465.0
		colW  = 222.0
		boxW  = 196.0
		boxH  = 64.0
		padX  = 22.0
		topY  = 46.0
		rowSp = 82.0
	)
	posOf := func(r PrecedenceRow) (float64, float64) {
		return padX + float64(r.Col)*colW, topY + float64(r.Row)*rowSp
	}
	byID := make(map[string]PrecedenceRow, len(precedenceRows))
	for _, r := range precedenceRows {
		byID[r.ID] = r
	}
	tierHeads := []struct {
		Label string
		Color string
	}{
		{"T0 · FOUNDATION", "var(--fw-muted)"},
		{"T1 · SILICON & TBDR", "var(--fw-blue)"},
		{"T2 · SHADING & SLABS", "var(--fw-emerald)"},
		{"T3 · FUSION & JIT", "var(--fw-amber)"},
		{"T4 · RELEASE & AUDIO", "var(--fw-signal)"},
	}

	selList := func(t *rx.Track) []string {
		return []string{selected.Get(t)}
	}

	return h.Div(h.ForValues(selList, func(_ context.Context, selID string) h.Node {
		selRow := byID[selID]

		elems := make([]h.Item, 0, 96)
		elems = append(elems,
			dagSvgStyle.Sheet(),
			h.ViewBox("0 0 1160 465"),
			h.Attr("role", "img"),
			h.Attr("aria-label", "NEON-3D Causal Optimization Precedence Graph"),
		)

		// Column tier headers
		for ci, th := range tierHeads {
			cx := padX + float64(ci)*colW + boxW/2
			elems = append(elems, svgMono(int(cx), 24, th.Label, th.Color, 11, "middle"))
		}

		// Directed cubic Bezier edges (highlight connected edges for selected node!)
		for _, e := range precedenceEdges {
			a, okA := byID[e.From]
			b, okB := byID[e.To]
			if !okA || !okB {
				continue
			}
			ax, ay := posOf(a)
			bx, by := posOf(b)
			x1, y1 := ax+boxW, ay+boxH/2
			x2, y2 := bx, by+boxH/2
			mx := (x1 + x2) / 2
			pathD := fmt.Sprintf("M %.1f %.1f C %.1f %.1f, %.1f %.1f, %.1f %.1f", x1, y1, mx, y1, mx, y2, x2, y2)

			stroke := "var(--fw-border)"
			sw := "1.4"
			op := "0.55"
			if e.From == selID {
				stroke = "var(--fw-emerald)"
				sw = "2.5"
				op = "1"
			} else if e.To == selID {
				stroke = "var(--fw-amber)"
				sw = "2.5"
				op = "1"
			}
			elems = append(elems, h.Elem("path",
				h.Attr("d", pathD),
				h.Attr("fill", "none"),
				h.Attr("stroke", stroke),
				h.Attr("stroke-width", sw),
				h.Attr("opacity", op),
			))
		}

		// Interactive node cards
		for _, r := range precedenceRows {
			row := r
			x, y := posOf(row)
			isSel := row.ID == selID
			fill := "var(--fw-surface-elev)"
			stroke := "var(--fw-border)"
			sw := "1.2"
			if isSel {
				fill = "var(--fw-bg)"
				stroke = "var(--fw-signal)"
				sw = "2.4"
			} else if row.Col == 4 {
				stroke = "var(--fw-blue)"
			}
			elems = append(elems, h.Elem("g",
				h.Attr("style", "cursor:pointer"),
				h.On("click", func(_ h.Event) { selected.Set(row.ID) }),
				h.SVGRect(
					h.Attr("x", fmt.Sprintf("%.1f", x)),
					h.Attr("y", fmt.Sprintf("%.1f", y)),
					h.Attr("width", fmt.Sprintf("%.1f", boxW)),
					h.Attr("height", fmt.Sprintf("%.1f", boxH)),
					h.Attr("rx", "8"),
					h.Attr("fill", fill),
					h.Attr("stroke", stroke),
					h.Attr("stroke-width", sw),
				),
				h.Elem("text",
					h.Attr("x", fmt.Sprintf("%.1f", x+10)),
					h.Attr("y", fmt.Sprintf("%.1f", y+22)),
					h.Attr("fill", "var(--fw-fg)"),
					h.Attr("font-size", "12"),
					h.Attr("font-weight", "700"),
					h.T(row.ShortLabel),
				),
				h.Elem("text",
					h.Attr("x", fmt.Sprintf("%.1f", x+10)),
					h.Attr("y", fmt.Sprintf("%.1f", y+40)),
					h.Attr("fill", "var(--fw-emerald)"),
					h.Attr("font-family", "var(--fw-font-mono, monospace)"),
					h.Attr("font-size", "10"),
					h.T(row.Metric),
				),
				h.Elem("text",
					h.Attr("x", fmt.Sprintf("%.1f", x+10)),
					h.Attr("y", fmt.Sprintf("%.1f", y+55)),
					h.Attr("fill", "var(--fw-muted)"),
					h.Attr("font-family", "var(--fw-font-mono, monospace)"),
					h.Attr("font-size", "9"),
					h.T(row.BinaryKB),
				),
			))
		}

		// Clean horizontal telemetry bar directly under the SVG (zero cramped side list!)
		detailBar := h.Div(
			dagDetailBarStyle.Sheet(),
			h.Div(
				h.P(dagLabelStyle.Sheet(), h.T("Selected Milestone · "+selRow.Tier)),
				h.P(dagValStyle.Sheet(), h.T(selRow.Stage)),
				h.P(mutedNoteStyle.Sheet(), h.T(selRow.Summary)),
			),
			h.Div(
				h.P(dagLabelStyle.Sheet(), h.T("Requires (Amber Edges)")),
				h.P(dagValStyle.Sheet(), h.T(selRow.Prerequisites)),
				h.P(dagLabelStyle.Sheet(), h.T("Unlocks (Green Edges)")),
				h.P(dagValStyle.Sheet(), h.T(selRow.Unlocks)),
			),
			h.Div(
				h.P(dagLabelStyle.Sheet(), h.T("Measured Delta")),
				h.P(dagValStyle.Sheet(), h.T(selRow.BeforeAfter)),
				h.P(dagLabelStyle.Sheet(), h.T("Impact · Binary Footprint")),
				h.P(dagValStyle.Sheet(), h.T(selRow.Speedup+" · "+selRow.BinaryKB)),
			),
		)

		return h.Div(
			h.Div(dagWrapStyle.Sheet(), h.Svg(elems...)),
			h.Div(css.Style(css.Decls("margin-top: var(--fw-space-md)")), detailBar),
		)
	}))
}

func precedenceSection(
	ctx context.Context,
	selectedNode *rx.Signal[string],
	tableRows *rx.Signal[[]PrecedenceRow],
	activeTab *rx.Signal[string],
) h.Node {
	return h.Section(
		h.ID("precedence"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("03 · CAUSAL DEPENDENCY GRAPH"),
						Title:        kit.Lit("Every Optimization Strictly Unlocked the Next"),
						Lead:         kit.Lit("Click any milestone below to highlight what it required (amber) and what it unlocked (green) — ordered left-to-right by architectural dependency, not calendar date."),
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
								Label: kit.Lit("Dependency Graph"),
								Badge: kit.Lit("16 Milestones"),
								Body: func(_ context.Context) h.Node {
									return renderCausalDAGSVG(selectedNode)
								},
							},
							{
								ID:    "table",
								Label: kit.Lit("Searchable Ledger"),
								Badge: kit.Lit("Filter"),
								Body: func(ctx context.Context) h.Node {
									return widgets.DataTable(ctx, widgets.DataTableOpts[PrecedenceRow]{
										Title:      kit.Lit("Optimization Milestones by Causal Tier"),
										Rows:       tableRows,
										Key:        func(r PrecedenceRow) string { return r.ID },
										Searchable: true,
										Striped:    true,
										SortBy:     "order",
										Columns: []widgets.Column[PrecedenceRow]{
											{ID: "order", Title: kit.Lit("#"), Numeric: true, Sortable: true, Value: func(r PrecedenceRow) string { return fmt.Sprintf("%02d", r.Order) }, Less: func(a, b PrecedenceRow) int { return a.Order - b.Order }},
											{ID: "tier", Title: kit.Lit("Tier"), Sortable: true, Facet: true, Value: func(r PrecedenceRow) string { return r.Tier }},
											{ID: "stage", Title: kit.Lit("Milestone"), RowHeader: true, Sortable: true, Value: func(r PrecedenceRow) string { return r.Stage }},
											{ID: "prereq", Title: kit.Lit("Requires"), Value: func(r PrecedenceRow) string { return r.Prerequisites }},
											{ID: "delta", Title: kit.Lit("Before -> After"), Value: func(r PrecedenceRow) string { return r.BeforeAfter }},
											{
												ID: "speedup", Title: kit.Lit("Impact"), Sortable: true, Value: func(r PrecedenceRow) string { return r.Speedup },
												Cell: func(ctx context.Context, r PrecedenceRow) h.Node {
													return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Speedup), Tone: widgets.ToneSuccess})
												},
											},
											{ID: "size", Title: kit.Lit("ELF Size"), Numeric: true, Value: func(r PrecedenceRow) string { return r.BinaryKB }},
										},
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

// One claim, one number, one chart: Cross-Silicon Resolution Scaling
func crossSiliconSection(ctx context.Context) h.Node {
	return h.Section(
		h.ID("benchmarks"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("04 · CROSS-SILICON 4K SCALING"),
						Title:        kit.Lit("Over 60 FPS Native 4K UHD on Both ARM64 CPUs — Zero GPU"),
						Lead:         kit.Lit("The same parameterized meta-emitter targets Qualcomm Oryon 18-core (68 FPS 4K) and NVIDIA RTX Spark N1X 20-core (67 FPS med / 72.5 peak 4K) with full PBR, TAA, GTAO, Bloom, and CAS."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:         kit.Lit("Shoothouse --fx-ultra Median FPS: 360p -> Native 4K UHD"),
						Labels:        func(*rx.Track) []kit.Text { return resLabels },
						Series:        func(*rx.Track) []charts.Values { return resBarValues },
						ShowValues:    true,
						DataToggle:    true,
						Legend:        charts.LegendBottom,
						CategoryTitle: kit.Lit("Resolution"),
						ValueTitle:    kit.Lit("Median FPS"),
						FormatValue:   func(v float64) string { return fmt.Sprintf("%.0f", v) },
					})
				},
			},
		}),
	)
}

// One claim, one number, one chart: 720p Progression
func progressionSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("05 · 15.8X FULL-FRAME PROGRESSION"),
						Title:        kit.Lit("From 32 FPS Scalar to 506 FPS at 720p --fx-ultra"),
						Lead:         kit.Lit("Every step along the causal graph was measured on idle Qualcomm Oryon hardware with deterministic CRC32C verification."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Line(ctx, charts.LineOpts{
						Title:      kit.Lit("720p --fx-ultra Frame Rate Across Optimization Milestones"),
						Series:     func(*rx.Track) []charts.Series { return ultraFPSSeries },
						Curve:      charts.CurveSmooth,
						Markers:    true,
						DataToggle: true,
						Legend:     charts.LegendNone,
						XTitle:     kit.Lit("Milestone"),
						YTitle:     kit.Lit("FPS"),
						Styles:     []charts.LineStyle{{Palette: 1, Fill: 1, FillFade: true}},
						FormatX: func(v float64) string {
							idx := int(v + 0.5)
							if idx >= 0 && idx < len(stageLabels) {
								return stageLabels[idx]
							}
							return fmt.Sprintf("P%d", idx)
						},
						FormatY: func(v float64) string { return fmt.Sprintf("%.0f FPS", v) },
					})
				},
			},
		}),
	)
}

func deepDiveNavSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.FeatureGrid(ctx, widgets.FeatureGridOpts{
			Label:   kit.Lit("Dedicated technical deep-dive pages"),
			Columns: 5,
			Ruled:   true,
			Items: []widgets.CardOpts{
				{
					Eyebrow: kit.Lit("DEVLOG · HONEST AUDIT"),
					Title:   kit.Lit("10 Built, 7 Thrown Out ->"),
					Tone:    widgets.ToneSuccess,
					Href:    "#/journey",
					Text:    kit.Lit("The 8% speedup reverted 34 minutes later, ABBA drift charts, why barrier removal backfired, and the 3 survivors."),
				},
				{
					Eyebrow: kit.Lit("CPU UARCH · LINUX"),
					Title:   kit.Lit("Qualcomm Oryon 18-Core ->"),
					Tone:    widgets.ToneInfo,
					Href:    "#/uarch",
					Text:    kit.Lit("Interactive 18-core topology, 256 KiB L1d cliffs, SME vs NEON proof, and 24-instruction PMU matrix."),
				},
				{
					Eyebrow: kit.Lit("CPU UARCH · WIN11"),
					Title:   kit.Lit("NVIDIA N1X 20-Core ->"),
					Tone:    widgets.ToneWarning,
					Href:    "#/n1x",
					Text:    kit.Lit("Interactive 20-core DSU topology, 220 ns cluster-bounce heatmap, 102-instruction ISA matrix, and Waves 1–11."),
				},
				{
					Eyebrow: kit.Lit("OS HOOKS & AUDIO"),
					Title:   kit.Lit("Hyprland vs Win32 ->"),
					Tone:    widgets.ToneInfo,
					Href:    "#/windowing",
					Text:    kit.Lit("Zero-libc Wayland IPC vs standalone 126.5 KiB pure-.hex Win32 PE32+ runtime (zero C/Clang), x18 TEB trampoline, and Windows waveOut audio."),
				},
				{
					Eyebrow: kit.Lit("ENGINE BLUEPRINTS"),
					Title:   kit.Lit("Core Engine uArch ->"),
					Tone:    widgets.ToneSuccess,
					Href:    "#/architecture",
					Text:    kit.Lit("10-phase TBDR pipeline, exact 64-bit ST_EPOCH job word & CASAL ticket barrier, and register partitioning."),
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
						Eyebrow:      kit.Lit("06 · CPU-ONLY RENDERS"),
						Title:        kit.Lit("Visual Showcase — Real Measured FPS on Every HUD"),
						Lead:         kit.Lit("Every frame below was rasterized, shaded, shadowed, and post-processed purely on CPU with zero GPU. Click any image to inspect full resolution."),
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
						Eyebrow:      kit.Lit("07 · FIELD NOTES"),
						Title:        kit.Lit("Five Silicon Lessons From Building Without a Compiler"),
						Lead:         kit.Lit("Expand any note for the exact hardware mechanism and verification outcome."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Accordion(ctx, widgets.AccordionOpts{
						Multiple: true,
						Open:     []int{0},
						Sections: []widgets.Section{
							{
								ID:    "ws-sme",
								Title: kit.Lit("1. Why We Dropped SME After Benchmarking All 18 Oryon Cores"),
								Badge: kit.Lit("6x Cluster Reality"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("512-bit SME is shared across a 6-core Oryon cluster (~15 FP32 FMA lanes/cycle cluster-wide vs 96 across 6 NEON cores) and SMSTART/SMSTOP costs ~65 cycles. Dropping SME for 18-core NEON unlocked 6x real shading throughput."))
								},
							},
							{
								ID:    "ws-barrier",
								Title: kit.Lit("2. Packing Phase, Count & Epoch Into One 64-Bit ST_EPOCH Word"),
								Badge: kit.Lit("0/93 Hangs"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Under OS preemption, split epoch/count reads hung 7/43 stress runs. Packing phase (bits 63..56), item count (55..32), and monotonic epoch/futex word (31..0) into ST_EPOCH with CASAL work-stealing on ST_TICKET eliminated deadlocks (0/93 runs)."))
								},
							},
							{
								ID:    "ws-sp-xzr",
								Title: kit.Lit("3. Guarding the AArch64 ADD (Shifted Register) SP=XZR Hazard"),
								Badge: kit.Lit("Encoder Assert"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("In AArch64, shifted-register ADD encodes register 31 as XZR — never SP. Our emitter now asserts against register-31 misuse in add_reg and sub_reg, demonstrating why direct emitters need automated invariants."))
								},
							},
							{
								ID:    "ws-fpcr",
								Title: kit.Lit("4. Free Precision on Oryon: Flipping FPCR.AH=1 Once per Thread"),
								Badge: kit.Lit("16.9 -> 22.5 bits"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("On Qualcomm Oryon, setting FPCR.AH=1 (RPRES) lifts 1-NR FRECPE/FRSQRTE accuracy from 16.9 to 22.5 bits at zero cycle cost. On NVIDIA N1X, FPCR.AH=1 leaves FRECPE/FRSQRTE precision unchanged — the 4.40x ACES speedup on N1X comes purely from FP16 and skipping Newton-Raphson (reproducible in plain Clang -O3 C)."))
								},
							},
							{
								ID:    "ws-jit",
								Title: kit.Lit("5. Separating Gameplay Into a 1.1 KiB Self-Hosted AArch64 Lua JIT"),
								Badge: kit.Lit("30.7x Lua"),
								Body: func(_ context.Context) h.Node {
									return h.P(h.T("Instead of writing game logic in raw hex, a 1.1 KiB JIT inside the binary maps 24 live Lua FP locals to s8..s31 with zero stack spills (30.7x faster than the VM on 640 particles / 2.50 us pure Lua; 3.08 ns/particle on 6,400-particle stress) and drives real 3D brass shell casing bounces via lock-free audio.play_3d."))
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
		"# 1. Rebuild Oryon .hex + Linux ELF64 (103,864 B), N1X .hex (113,816 B) & pure-.hex Windows PE32+ (129,536 B)",
		"python3 scripts/emit_m1_hex.py --target oryon   # writes src/aarch64/neon3d_m1_obj.hex + build/neon3d_m1_obj",
		"python3 scripts/emit_m1_hex.py --target n1x     # writes src/aarch64/neon3d_n1x.hex",
		"python3 scripts/emit_win32_pe.py                # writes src/aarch64/neon3d_n1x_pe.hex + build/neon3d_n1x.exe (zero C!)",
		"",
		"# 2. Launch the Triple-A Shoothouse live on Linux Wayland (zero C/LLVM/libc)",
		"./build/neon3d_m1_obj assets/pistol_fps.obj --fps \\",
		"  --tex assets/pistol_albedo.ppm --orm assets/pistol_orm.ppm \\",
		"  --normal assets/pistol_normal.ppm --anim assets/pistol.skl \\",
		"  --ecs assets/pistol_range.ecs --lua assets/range_game.nlua \\",
		"  --fx-ultra --res 1280x720 -j 12",
		"",
		"# 3. Launch the pure-.hex Windows 11 ARM64 PE32+ executable with live 16-voice audio (zero C/Clang!)",
		".\\build\\neon3d_n1x.exe assets/pistol_fps.obj --fps --tex assets/pistol_albedo.ppm --orm assets/pistol_orm.ppm --normal assets/pistol_normal.ppm --anim assets/pistol.skl --ecs assets/pistol_range.ecs --lua assets/range_game.nlua --fx-ultra --res 1280x720 -j 20",
	}, "\n")

	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.CodeBlock(ctx, widgets.CodeBlockOpts{
			Title:       kit.Lit("Reproduce Byte for Byte on Linux AArch64 or Windows 11 ARM64"),
			Language:    "bash",
			Code:        cmds,
			LineNumbers: true,
		}),
	)
}

func footerSection(ctx context.Context) h.Node {
	return widgets.Footer(ctx, widgets.FooterOpts{
		Label: kit.Lit("NEON-3D Project Metadata"),
		Note:  kit.Lit("Both Linux ELF64 (103,864 B) and Windows 11 ARM64 PE32+ (129,536 B) rebuild byte for byte from source with zero C compiler, zero assembler, and zero linker (3 leaf-kernel SMT-LIB2 VCs emitted via zero prove with solver: none, checked by zero verify-leaf + oracle tests; MIT code license, see ASSETS_LICENSES.md for third-party models/audio). Note: this interactive Go/Wasm report site itself is ~4.2 MiB gzipped — completely separate from the 101–126.5 KiB engine."),
		Cells: []widgets.FooterCell{
			{
				Label: kit.Lit("PURE-.HEX BINARIES"),
				Value: kit.Lit("103,864 B Linux ELF64 · 129,536 B Win64 PE32+"),
				Wide:  true,
			},
			{
				Label: kit.Lit("TOOLCHAIN & STACK"),
				Links: []widgets.FooterLink{
					{Label: kit.Lit("vercel-labs/zerolang"), Href: "https://github.com/vercel-labs/zerolang", External: true},
					{Label: kit.Lit("zero prove (leaf kernels)"), Href: "https://github.com/vercel-labs/zerolang/blob/main/docs/experimental/prove.md", External: true},
					{Label: kit.Lit("GoWebFrameWerks"), Href: "https://github.com/monstercameron/GoWebFrameWerks", External: true},
					{Label: kit.Lit("GoWebFrameWidgets"), Href: "https://github.com/monstercameron/GoWebFrameWidgets", External: true},
				},
			},
			{
				Label: kit.Lit("PAGES"),
				Links: []widgets.FooterLink{
					{Label: kit.Lit("Thesis & Proof"), Href: "/"},
					{Label: kit.Lit("Research Journey"), Href: "/journey"},
					{Label: kit.Lit("Oryon 18-Core uArch"), Href: "/uarch"},
					{Label: kit.Lit("N1X 20-Core uArch"), Href: "/n1x"},
					{Label: kit.Lit("Hyprland vs Win32"), Href: "/windowing"},
					{Label: kit.Lit("Core Engine uArch"), Href: "/architecture"},
				},
			},
		},
	})
}
