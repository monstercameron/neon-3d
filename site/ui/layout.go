package ui

import (
	"context"
	"strconv"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/css"
	"github.com/monstercameron/GoWebFrameWerks/h"

	"github.com/monstercameron/GoWebFrameWidgets/ds"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// This file is the one place the site defines its own look: the --n3d-* tokens
// (every one a composition of --fw-* tokens), the page grid and the few shared
// blocks. Pages use these instead of writing their own spacing or colours;
// tokens_test.go fails on a raw length, a raw colour or an unknown token.

// chartFill mixes a colour into transparency at one of the chart fill strengths.
func chartFill(color, strength string) string {
	return "color-mix(in srgb, var(" + color + ") calc(var(" + strength + ") * 100%), transparent)"
}

// boxFill is the solid fill of a diagram box tinted with a colour. It is opaque,
// so a line drawn behind the box does not show through it.
func boxFill(color, strength string) string {
	return "color-mix(in srgb, var(" + color + ") calc(var(" + strength + ") * 100%), var(--fw-surface-elev))"
}

// theme is the stock design system plus the site's semantic tokens.
var theme = ds.Config{Extra: []ds.Token{
	// Type and rhythm.
	{Name: "--n3d-text-section", Light: "calc(var(--fw-text-2xl) * var(--fw-leading-tight))"},
	{Name: "--n3d-space-section", Light: "var(--fw-space-hero)"},
	{Name: "--n3d-size-swatch", Light: "var(--fw-space-cell)"},
	// The width under which a 1160-unit diagram scrolls instead of shrinking its text.
	{Name: "--n3d-size-diagram", Light: "var(--fw-bp-title)"},

	// The colour of the page on screen (pageHue sets it) and of one tile or card.
	{Name: "--n3d-page", Light: "var(--fw-chart-6)"},
	{Name: "--n3d-tile", Light: "var(--fw-chart-6)"},

	// One colour per pipeline phase. Shading and raster take a step towards the text
	// colour, which gives the ink on them its 4.5:1. Phases, core types and memory
	// levels look the same in the flamegraphs, the topology maps and the diagrams,
	// and the per-core charts use the matching chart slots.
	{Name: "--n3d-phase-root", Light: "var(--fw-border-strong)"},
	{Name: "--n3d-phase-shading", Light: "color-mix(in srgb, var(--fw-fg) var(--n3d-shade-1), var(--fw-chart-2))"},
	{Name: "--n3d-phase-postfx", Light: "var(--fw-chart-4)"},
	{Name: "--n3d-phase-raster", Light: "color-mix(in srgb, var(--fw-fg) var(--n3d-shade-1), var(--fw-chart-7))"},
	{Name: "--n3d-phase-geom", Light: "var(--fw-chart-3)"},
	{Name: "--n3d-phase-sync", Light: "var(--fw-chart-8)"},
	{Name: "--n3d-core-big", Light: "var(--fw-chart-1)"},
	{Name: "--n3d-core-big-alt", Light: "var(--fw-chart-5)"},
	{Name: "--n3d-core-small", Light: "var(--fw-chart-6)"},
	{Name: "--n3d-core-os", Light: "var(--fw-chart-8)"},
	{Name: "--n3d-mem-cache", Light: "var(--fw-amber)"},
	{Name: "--n3d-mem-fabric", Light: "var(--fw-rose)"},
	{Name: "--n3d-mem-dram", Light: "var(--fw-chart-5)"},
	// Text on any of the solid colours above.
	{Name: "--n3d-ink", Light: "var(--fw-cyan-ink)"},
	// How far neighbouring flamegraph bars of one phase step towards the text colour.
	{Name: "--n3d-shade-1", Light: "calc(var(--fw-chart-fill-light) * 100%)"},
	{Name: "--n3d-shade-2", Light: "calc(var(--fw-chart-fill-opacity) * 100%)"},

	// Tinted fills inside diagrams, and the stronger set for heatmap cells.
	{Name: "--n3d-fill-blue", Light: chartFill("--fw-blue", "--fw-chart-fill-opacity")},
	{Name: "--n3d-fill-emerald", Light: chartFill("--fw-emerald", "--fw-chart-fill-opacity")},
	{Name: "--n3d-fill-amber", Light: chartFill("--fw-amber", "--fw-chart-fill-opacity")},
	{Name: "--n3d-fill-rose", Light: chartFill("--fw-rose", "--fw-chart-fill-opacity")},
	{Name: "--n3d-fill-violet", Light: chartFill("--fw-chart-5", "--fw-chart-fill-opacity")},
	{Name: "--n3d-heat-fast", Light: chartFill("--fw-emerald", "--fw-chart-fill-strong")},
	{Name: "--n3d-heat-medium", Light: chartFill("--fw-blue", "--fw-chart-fill-strong")},
	{Name: "--n3d-heat-warm", Light: chartFill("--fw-amber", "--fw-chart-fill-strong")},
	{Name: "--n3d-heat-cross", Light: chartFill("--fw-rose", "--fw-chart-fill-strong")},
}}

// siteRules are the few rules that reach inside a widget.
func siteRules() []css.GlobalRule {
	return []css.GlobalRule{
		// On a phone the brand, the mode switch and the menu button share one row,
		// and the binary size waits for the page.
		css.GlobalMedia(css.LayerBase, ds.BelowMD, "[data-site-nav] a > svg ~ span", css.Decls("display: none")),
		// The last label of a chart axis is wider than the margin a chart leaves for
		// it, and a clipped number is a wrong number.
		css.Global(css.LayerBase, `[data-chart] > [role="group"][id], [data-chart] > [role="group"][id] > svg[viewBox]`, css.Decls("overflow: visible")),
		// Responsive 16:9 YouTube embed mounted via sanitize.TrustedHTML.
		css.Global(css.LayerBase, `[data-n3d-video] iframe`, css.Decls("display: block; width: 100%; height: 100%; border: 0")),
	}
}

// fontFaces declares the self-hosted Barlow files the --fw-font-* stacks name.
func fontFaces() []css.GlobalRule {
	face := func(family, file, weight string) css.GlobalRule {
		return css.FontFace(css.FontFaceDef{
			Family: `"` + family + `"`, Src: `url("./fonts/` + file + `.woff2") format("woff2")`,
			Weight: weight, Style: "normal", Display: "swap",
		})
	}
	return []css.GlobalRule{
		face("Barlow", "barlow-latin-400-normal", "400"),
		face("Barlow", "barlow-latin-500-normal", "500"),
		face("Barlow", "barlow-latin-600-normal", "600"),
		face("Barlow Condensed", "barlow-condensed-latin-500-normal", "500"),
		face("Barlow Condensed", "barlow-condensed-latin-600-normal", "600"),
	}
}

// pageBand paints a block in a tint of the page's colour from one edge of the
// window to the other, while its content stays on the page grid. A border image
// may overhang its box without making the page wider.
const pageBand = "border-image: conic-gradient(color-mix(in srgb, var(--n3d-page) calc(var(--fw-chart-fill-opacity) * 100%), var(--fw-bg)) 0 0) fill 0 // 0 var(--fw-bp-3xl); " + tintedText

// tintedText darkens the quiet text colours where they stand on a tint.
const tintedText = "--fw-muted: var(--fw-fg-soft); --fw-amber: var(--fw-amber-hi); --fw-emerald: var(--fw-emerald-hi); --fw-rose: var(--fw-rose-hi)"

func hue(name, token string) *ds.Lazy {
	s := sheet(name + ": var(" + token + ")")
	return &s
}

// statHue gives a stat cell a coloured top edge and a figure to match.
func statHue(token string) *ds.Lazy {
	s := sheet("--n3d-tile: var(" + token + "); border-block-start: var(--fw-space-2xs) solid var(--n3d-tile); color: var(--n3d-tile)")
	return &s
}

func pageHue(page string) *ds.Lazy {
	if s, ok := pageHues[page]; ok {
		return s
	}
	return pageHues["home"]
}

func sheet(decls string) ds.Lazy {
	return ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(decls)) }}
}

var (
	rootStyle = sheet("line-height: var(--fw-leading-normal); overflow-wrap: break-word; font-variant-ligatures: none; transition: var(--fw-transition-fill); --fw-signal: var(--n3d-page); --fw-cyan: var(--n3d-page)")

	// ---- Colour --------------------------------------------------------------
	pageToken = map[string]string{
		"home":         "--n3d-core-small",
		"zerolang":     "--n3d-mem-cache",
		"journey":      "--n3d-phase-shading",
		"uarch":        "--n3d-core-big",
		"n1x":          "--n3d-phase-geom",
		"windowing":    "--n3d-core-big-alt",
		"architecture": "--n3d-phase-postfx",
		"cloth":        "--n3d-phase-raster",
		"m4":           "--n3d-mem-fabric",
		"compare":      "--n3d-core-os",
	}
	// Every page has one colour from the pipeline palette. It fills the band behind
	// the title and marks the current link, the main button and the section rules.
	pageHues = func() map[string]*ds.Lazy {
		m := map[string]*ds.Lazy{}
		for page, token := range pageToken {
			m[page] = hue("--n3d-page", token)
		}
		return m
	}()
	statHues       = []*ds.Lazy{statHue("--n3d-phase-shading"), statHue("--n3d-core-big"), statHue("--n3d-phase-postfx"), statHue("--n3d-phase-geom")}
	hueRuleStyle   = sheet("block-size: var(--fw-space-xs); margin-block-end: var(--fw-space-lg); background: linear-gradient(to right, var(--n3d-core-small) 0 10%, var(--n3d-mem-cache) 0 20%, var(--n3d-phase-shading) 0 30%, var(--n3d-core-big) 0 40%, var(--n3d-phase-geom) 0 50%, var(--n3d-mem-fabric) 0 60%, var(--n3d-core-os) 0 70%, var(--n3d-core-big-alt) 0 80%, var(--n3d-phase-postfx) 0 90%, var(--n3d-phase-raster) 0)")
	tileFieldStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("display: none; align-self: end; width: 100%; height: auto"),
			css.Media(ds.AtLG, css.Decls("display: block")))
	}}

	// The cards: rows of three on laptops, pairs on tablets, a list on phones.
	deepDiveGridStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("display: grid; grid-template-columns: var(--fw-cols-one); gap: var(--fw-space-sm)"),
			css.Media(ds.AtMD, css.Decls("grid-template-columns: repeat(2, minmax(0, 1fr))")),
			css.Media("(width >= "+ds.Value("--fw-bp-lg")+")", css.Decls("grid-template-columns: repeat(3, minmax(0, 1fr))")))
	}}
	// The card's words take the ink of its solid colour.
	deepDiveCardStyle = sheet("background: var(--n3d-tile); border-color: var(--n3d-tile); --fw-fg: var(--n3d-ink); --fw-fg-soft: var(--n3d-ink); --fw-muted: var(--n3d-ink); --fw-border-strong: var(--n3d-ink); --fw-focus: var(--n3d-ink)")

	// ---- Page grid ---------------------------------------------------------
	// Pages stack these blocks with no gap: each block carries its own space, so
	// headers, stat strips, sections and the footer share one rhythm.

	// pageTopStyle holds the page title. It alone uses the display size.
	pageTopStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("display: grid; gap: var(--fw-space-column); padding-block: var(--n3d-space-section) var(--fw-space-lg); --fw-size-title: var(--fw-size-note); --fw-size-lead: var(--fw-size-measure); --fw-pad-page-head: 0; "+pageBand),
			css.Media(ds.AtLG, css.Decls("grid-template-columns: var(--fw-cols-hero)")))
	}}
	// stripStyle holds the stat strip under the title.
	stripStyle = sheet("padding-block-end: var(--n3d-space-section); --fw-cols-strip: var(--fw-cols-stats); --fw-line-rule: var(--fw-line-subtle); " + pageBand)
	// sectionPadStyle is a page section: a hairline, one rhythm, a second-level title.
	sectionPadStyle = sheet("padding-block: var(--n3d-space-section); border-block-start: var(--fw-border-width-accent) solid; border-image: linear-gradient(to right, var(--n3d-page) var(--n3d-space-section), var(--fw-border) 0) 1; min-width: 0; --fw-text-display: var(--n3d-text-section); --fw-leading-page: var(--fw-leading-snug); --fw-size-title: var(--fw-size-measure); --fw-text-lead: var(--fw-text-lg); --fw-size-lead: var(--fw-size-measure); --fw-pad-page-head: 0")
	// nestedStyle is a section inside a tab of another section.
	nestedStyle    = sheet("padding-block-start: var(--fw-space-lg); min-width: 0; --fw-text-display: var(--fw-text-xl)")
	footerPadStyle = sheet("padding-block-end: var(--fw-space-block)")

	// ---- Text ----------------------------------------------------------------
	proseStyle     = sheet("margin: 0; max-width: var(--fw-size-measure); line-height: var(--fw-leading-body); text-wrap: pretty; overflow-wrap: break-word")
	mutedNoteStyle = sheet("margin: 0; max-width: var(--fw-size-measure); color: var(--fw-muted); font-size: var(--fw-text-sm); line-height: var(--fw-leading-normal)")

	// clauseListStyle sets numbered findings side by side where they fit.
	clauseListStyle = sheet("display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, var(--fw-size-col-widget)), 1fr)); gap: var(--fw-space-md) var(--fw-space-column); margin: 0; padding: var(--fw-space-xs) 0 0; list-style: none")
	clauseStyle     = sheet("display: grid; grid-template-columns: auto minmax(0, 1fr); gap: var(--fw-space-xs); line-height: var(--fw-leading-body); overflow-wrap: anywhere")
	clauseNumStyle  = sheet("color: var(--fw-fg-soft); font-variant-numeric: tabular-nums; font-weight: var(--fw-weight-semibold)")

	// ---- Diagrams --------------------------------------------------------------
	// A frame scrolls sideways when its diagram does not fit, so the page never does.
	frameStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("position: relative; min-width: 0; max-width: 100%; overflow-x: auto; overscroll-behavior-x: contain; background: var(--fw-surface); border: var(--fw-line-subtle); border-radius: var(--fw-radius-md); padding: var(--fw-space-md)"), ds.FocusRing)
	}}
	svgFullStyle   = sheet("display: block; width: 100%; height: auto; min-width: var(--n3d-size-diagram); " + tintedText)
	frameHintStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("display: none; margin: 0; padding-block-start: var(--fw-space-xs); color: var(--fw-muted); font-size: var(--fw-text-sm)"),
			css.Media("(width < "+ds.Value("--fw-bp-title")+")", css.Decls("display: block")))
	}}
	shrinkStyle    = sheet("min-width: 0")
	clickableStyle = sheet("cursor: pointer")

	markStyle = sheet("flex: none; width: var(--fw-size-bar-mark); height: var(--fw-size-bar-mark)")
)

// SVG font weights, as tokens.
const (
	svgRegular  = "var(--fw-weight-regular)"
	svgSemibold = "var(--fw-weight-semibold)"
	svgBold     = "var(--fw-weight-bold)"
)

// chartPair is two charts side by side from laptops up, and one column below.
var chartPair = widgets.ResponsiveColumns{Base: 1, MD: 1, LG: 2}

// frame is a bordered, keyboard-scrollable box around a wide diagram or table.
func frame(label string, items ...h.Item) h.Node {
	box := []h.Item{frameStyle.Sheet(), h.Role("region"), h.Aria("label", label), h.Attr("tabindex", "0")}
	return h.Div(
		shrinkStyle.Sheet(),
		h.Div(append(box, items...)...),
		h.P(frameHintStyle.Sheet(), h.T("Scroll sideways to see the whole diagram.")),
	)
}

// statStrip is the row of headline figures under a page title.
func statStrip(ctx context.Context, label string, items []widgets.StatItem) h.Node {
	for i := range items {
		items[i].Attrs = append(items[i].Attrs, statHues[i%len(statHues)].Sheet())
	}
	return h.Div(stripStyle.Sheet(), widgets.StatGrid(ctx, widgets.StatGridOpts{
		Label:         kit.Lit(label),
		Columns:       4,
		Strip:         true,
		NarrowColumns: true,
		FigureSize:    widgets.FigureSizeLarge,
		CellPadding:   widgets.CellPaddingRoomy,
		Items:         items,
	}))
}

// deepDiveCard links to a page in that page's own colour.
func deepDiveCard(ctx context.Context, page string, o widgets.CardOpts) h.Node {
	o.Href = "#/" + page
	o.Attrs = append(o.Attrs, hue("--n3d-tile", pageToken[page]).Sheet(), deepDiveCardStyle.Sheet())
	return widgets.Card(ctx, o)
}

// hueRule is the stripe of all the page colours that closes a page.
func hueRule() h.Node { return h.Div(hueRuleStyle.Sheet(), h.Aria("hidden", "true")) }

// tileField is a frame caught halfway: screen tiles in the pipeline's colours,
// finished from the right. The page's own colour leads. It is decoration, and
// only shows where the space beside the words would be empty.
func tileField(rows int) h.Node {
	const cols, step = 14, 32
	others := []string{"--n3d-phase-shading", "--n3d-phase-postfx", "--n3d-phase-raster", "--n3d-phase-geom", "--n3d-core-big", "--n3d-core-big-alt"}
	items := []h.Item{tileFieldStyle.Sheet(), h.ViewBox("0 0 " + strconv.Itoa(cols*step) + " " + strconv.Itoa(rows*step)), h.Aria("hidden", "true")}
	for i := range cols * rows {
		x, y := i%cols, i/cols
		noise := (x*7 + y*13 + x*y*5) % 11 // a fixed scatter, the same on every visit
		if x+noise < 12 {
			continue
		}
		fill := "var(--n3d-page)"
		if (x*5+y*3)%7 == 0 {
			fill = "var(" + others[(x+y*2)%len(others)] + ")"
		} else if noise%3 == 0 {
			fill = "color-mix(in srgb, var(--n3d-page) calc(var(--fw-chart-fill-strong) * 100%), var(--fw-bg))"
		}
		items = append(items, h.SVGRect(
			h.Attr("x", strconv.Itoa(x*step)), h.Attr("y", strconv.Itoa(y*step)),
			h.Attr("width", strconv.Itoa(step-3)), h.Attr("height", strconv.Itoa(step-3)), h.Attr("fill", fill)))
	}
	return h.Svg(items...)
}

// prose is a paragraph held to a readable measure.
func prose(text string) h.Node { return h.P(proseStyle.Sheet(), h.T(text)) }

// calloutProse is the body of a Callout as one readable paragraph.
func calloutProse(text string) func(context.Context) h.Node {
	return func(context.Context) h.Node { return prose(text) }
}

// calloutClauses is the body of a Callout whose text enumerates "(1) ... (2) ...".
// The clauses become a numbered list; words before the first and a closing
// "Result:" sentence stay paragraphs. No words are changed.
func calloutClauses(text string) func(context.Context) h.Node {
	return func(context.Context) h.Node {
		intro, clauses, tail := splitClauses(text)
		var out []h.Item
		out = append(out, ds.ColTight)
		if intro != "" {
			out = append(out, prose(intro))
		}
		list := []h.Item{clauseListStyle.Sheet()}
		for i, c := range clauses {
			body := []h.Item{}
			if name, rest, ok := strings.Cut(c, ": "); ok && len(name) < 72 {
				body = append(body, h.Strong(h.T(name+": ")), h.T(rest))
			} else {
				body = append(body, h.T(c))
			}
			list = append(list, h.Li(clauseStyle.Sheet(),
				h.Span(clauseNumStyle.Sheet(), h.T(strconv.Itoa(i+1)+".")),
				h.Span(body...)))
		}
		out = append(out, h.Ol(list...))
		if tail != "" {
			out = append(out, prose(tail))
		}
		return h.Div(out...)
	}
}

// splitClauses cuts "intro: (1) a; (2) b. Result: c" into its parts.
func splitClauses(text string) (intro string, clauses []string, tail string) {
	mark := func(n int) string { return "(" + strconv.Itoa(n) + ") " }
	intro, rest, ok := strings.Cut(text, mark(1))
	if !ok {
		return text, nil, ""
	}
	for n := 2; ; n++ {
		head, next, more := strings.Cut(rest, mark(n))
		if !more {
			break
		}
		clauses = append(clauses, strings.TrimRight(head, "; "))
		rest = next
	}
	if i := strings.Index(rest, " Result: "); i >= 0 {
		rest, tail = rest[:i], strings.TrimSpace(rest[i:])
	}
	return strings.TrimSpace(intro), append(clauses, rest), tail
}

// brandMark is the site's mark: an N drawn in the 4x4 corner of a tile grid.
func brandMark(context.Context) h.Node {
	items := []h.Item{markStyle.Sheet(), h.ViewBox("0 0 32 32"), h.Aria("hidden", "true")}
	for y, row := range []string{"#..#", "#o.#", "#.o#", "#..#"} {
		for x, c := range row {
			fill := "var(--fw-border)"
			switch c {
			case '#':
				fill = "currentColor"
			case 'o':
				fill = "var(--fw-red)"
			}
			items = append(items, h.SVGRect(
				h.Attr("x", strconv.Itoa(x*8)), h.Attr("y", strconv.Itoa(y*8)),
				h.Attr("width", "7"), h.Attr("height", "7"), h.Attr("fill", fill)))
		}
	}
	return h.Svg(items...)
}
