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

// m4Page is the page of the Apple M4: the chip as measured, and the engine on macOS.
func m4Page(ctx context.Context, rc *router.Context) h.Node {
	isa := rx.NewEqual(m4ISARows, slices.Equal[[]M4ISARow])
	ext := rx.NewEqual(m4ExtRows, slices.Equal[[]M4ExtRow])
	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapNone,
				Items: []func(context.Context) h.Node{
					m4Header,
					m4Stats,
					m4SpeedSection,
					m4PortSection,
					m4TopologySection,
					m4MemorySection,
					m4InstructionSection,
					func(ctx context.Context) h.Node { return m4MatrixSection(ctx, isa, ext) },
				},
			})
		},
	})
	return pageShell(ctx, rc, "m4", "Apple M4 and macOS · NEON-3D", body)
}

func m4Header(ctx context.Context) h.Node {
	return h.Section(
		pageTopStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Eyebrow:      kit.Lit("Mac mini, 10 cores, macOS 26.1"),
			Title:        kit.Lit("Apple M4: the engine as a Mac program"),
			Lead:         kit.Lit("The same emitter now writes a signed Mac program of 265,520 bytes, with no Xcode, compiler, assembler or linker. Before the port, about 72 instructions, the caches, the memory and the matrix unit were measured on the chip itself; the engine for the M4 was built from those numbers."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "m4-to-compare", Label: kit.Lit("Compare with Oryon and N1X"), Href: "/compare", Variant: kit.Primary},
				{ID: "m4-to-uarch", Label: kit.Lit("Oryon uArch"), Href: "/uarch", Variant: kit.Outline},
				{ID: "m4-to-n1x", Label: kit.Lit("N1X uArch"), Href: "/n1x", Variant: kit.Outline},
			},
		}),
		tileField(5),
	)
}

func m4Stats(ctx context.Context) h.Node {
	return statStrip(ctx, "Apple M4 in four numbers", []widgets.StatItem{
		{Kind: kit.Lit("Speed"), Label: kit.Lit("Shoothouse, 10 threads"), Value: kit.Lit("120 / 27"), Unit: kit.Lit("FPS"), Note: kit.Lit("720p / 4K, all effects, --bench")},
		{Kind: kit.Lit("Cores"), Label: kit.Lit("4 P-cores and 6 E-cores"), Value: kit.Lit("4.41 / 2.73"), Unit: kit.Lit("GHz"), Note: kit.Lit("16 MiB and 4 MiB of shared L2")},
		{Kind: kit.Lit("Memory"), Label: kit.Lit("Way to DRAM, P-core"), Value: kit.Lit("72 to 90"), Unit: kit.Lit("ns"), Note: kit.Lit("E-core: 275 to 289 ns")},
		{Kind: kit.Lit("Matrix unit"), Label: kit.Lit("Cloth network, SME over NEON"), Value: kit.Lit("14.2"), Unit: kit.Lit("times"), Note: kit.Lit("one unit for all four P-cores")},
	})
}

func pairOf(items ...func(context.Context) h.Node) func(context.Context) h.Node {
	return func(ctx context.Context) h.Node {
		return widgets.Stack(ctx, widgets.StackOpts{Grid: true, Responsive: chartPair, Gap: widgets.GapLG, Items: items})
	}
}

func callout(tone widgets.Tone, title, text string) func(context.Context) h.Node {
	return func(ctx context.Context) h.Node {
		return widgets.Callout(ctx, widgets.CalloutOpts{Variant: widgets.CalloutTint, Tone: tone, Title: kit.Lit(title), Body: calloutProse(text)})
	}
}

// barChart is a bar chart with a table view; a legend only for more than one series.
func barChart(title, categories, unit, format string, horizontal bool, labels []kit.Text, values []charts.Values) func(context.Context) h.Node {
	return func(ctx context.Context) h.Node {
		legend := charts.LegendNone
		if len(values) > 1 {
			legend = charts.LegendBottom
		}
		return charts.Bar(ctx, charts.BarOpts{
			Title:         kit.Lit(title),
			Labels:        func(*rx.Track) []kit.Text { return labels },
			Series:        func(*rx.Track) []charts.Values { return values },
			Horizontal:    horizontal,
			ShowValues:    !horizontal || len(values) == 1, // two thin bars leave no room for numbers; the table has them
			DataToggle:    true,
			Legend:        legend,
			CategoryTitle: kit.Lit(categories),
			ValueTitle:    kit.Lit(unit),
			FormatValue:   func(v float64) string { return fmt.Sprintf(format, v) },
		})
	}
}

// ladderChart is a line chart over named steps, such as sizes.
func ladderChart(title, x, y, format string, steps []string, series []charts.Series) func(context.Context) h.Node {
	return func(ctx context.Context) h.Node {
		return charts.Line(ctx, charts.LineOpts{
			Title:      kit.Lit(title),
			Series:     func(*rx.Track) []charts.Series { return series },
			Curve:      charts.CurveLinear,
			Markers:    true,
			DataToggle: true,
			Legend:     charts.LegendBottom,
			XTitle:     kit.Lit(x),
			YTitle:     kit.Lit(y),
			FormatX: func(v float64) string {
				i := int(v + 0.5)
				if d := v - float64(i); d < -0.01 || d > 0.01 || i < 0 || i >= len(steps) {
					return "" // the axis may put a mark between two steps
				}
				return steps[i]
			},
			FormatY: func(v float64) string { return fmt.Sprintf(format, v) },
		})
	}
}

func m4SpeedSection(ctx context.Context) h.Node {
	return section(ctx, "speed", "How fast it runs", "The rebuilt shoothouse with every effect on, measured on the Mac with --bench. 1080p stays above 60 pictures a second; 1440p and 4K do not.",
		pairOf(
			barChart("Frames per second by resolution, 10 threads", "Resolution", "FPS", "%.0f", false, m4ResLabels, m4ResValues),
			barChart("Frames per second by number of threads, 720p", "Threads", "FPS", "%.0f", false, m4ThreadLabels, m4ThreadValues),
		),
		callout(widgets.ToneInfo, "The six E-cores add half as much again", "Four P-cores alone reach 79 FPS at 720p, all ten cores 119. The E-cores run at 62 percent of the clock and have half the width for multiply-add, so they take a smaller share of the tiles."),
		pairOf(
			barChart("Where a 720p frame goes (10.0 ms with timers on)", "Phase", "ms", "%.2f", true, m4PhaseLabels, m4Phase720),
			barChart("Where a 4K frame goes (39.5 ms with timers on)", "Phase", "ms", "%.2f", true, m4PhaseLabels, m4Phase4K),
		),
		callout(widgets.ToneNeutral, "What to tune first", "The rest between the phases costs 1.05 ms at 720p; Oryon loses 0.2 ms there. A quarter of all samples fell into Apple's libraries and kernel, so waking and waiting is the likely cause. After that comes the cloth: 1.7 ms at every resolution, because the four P-cores share one matrix unit and one core works out a banner while the others can only wait."),
	)
}

func m4PortSection(ctx context.Context) h.Node {
	return section(ctx, "port", "What had to change for macOS", "The renderer, the physics, the Lua compiler and the sound mixer are the code of the Linux build. New are the program file and about 12 KB of machine code between the engine and Apple's libraries.",
		plainTable("The same duty on two systems", []string{"Duty", "Linux, Oryon", "macOS, M4"}, m4PortRows),
		plainTable("Faults found on the way", []string{"What happened", "Why", "Now"}, m4BugRows),
		callout(widgets.ToneWarning, "What has run on the Mac, and what has not", m4Status),
	)
}

func m4MemorySection(ctx context.Context) h.Node {
	return section(ctx, "memory", "Caches and memory", "A P-core finds 16 MiB within 13 ns and DRAM within 90. An E-core falls out of its 4 MiB early, and then every miss costs more than 260 ns.",
		pairOf(
			ladderChart("Time per dependent load by size of the data", "Size", "ns", "%.0f ns", m4CacheSizeLabels, m4CacheLatencySeries),
			ladderChart("Time per load by number of 16 KiB pages", "Pages touched", "ns", "%.0f ns", m4TLBLabels, m4TLBSeries),
		),
		barChart("Bandwidth by core and level (GB/s)", "Cores and level", "GB/s", "%.0f", false, m4BWLabels, m4BWValues),
		pairOf(
			barChart("Passing a cache line between two cores", "Pair of cores", "ns", "%.1f ns", true, m4C2CLabels, m4C2CValues),
			barChart("Matrix unit: the same work on more cores", "Cores", "ms", "%.2f ms", true, m4SMEScaleLabels, m4SMEScaleValues),
		),
		callout(widgets.ToneNeutral, "How the E-cores were measured", "macOS does not let a program choose a core. The E-core figures come from a process in the background class, which may also run at a lower clock while it waits; the 252 ns between two E-cores may be too high for that reason."),
	)
}

func m4InstructionSection(ctx context.Context) h.Node {
	return section(ctx, "instructions", "Which instructions won", "Seven hot spots of the engine, each with the old and the new sequence on real data. 1.0 means no gain.",
		barChart("Speedup of the chosen sequence", "Hot spot", "times faster", "%.2fx", true, m4KernelLabels, m4KernelValues),
		pairOf(
			callout(widgets.ToneSuccess, "Division is cheap here", "One real FDIV per cycle beats the estimate with a Newton step by 2.3 times. On N1X it is the other way round, by 5 times. The M4 build therefore divides."),
			callout(widgets.ToneWarning, "512 bits are not always faster", "The matrix product (FMOPA) runs at 0.99 trillion multiply-adds a second. Ordinary vector code in the same mode is 4.5 times slower than NEON, so only the cloth network uses it."),
		),
	)
}

func m4MatrixSection(ctx context.Context, isa *rx.Signal[[]M4ISARow], ext *rx.Signal[[]M4ExtRow]) h.Node {
	return section(ctx, "matrix", "Instruction by instruction", "Latency in cycles and operations per cycle on both kinds of core, next to Oryon Prime and the Cortex-X925 of the N1X.",
		func(ctx context.Context) h.Node {
			return widgets.DataTable(ctx, widgets.DataTableOpts[M4ISARow]{
				Title: kit.Lit("Measured instructions"), Rows: isa, Searchable: true, Striped: true,
				PageSize: 12, PageSizes: []int{12, 24, 48},
				Key: func(r M4ISARow) string { return r.ID },
				Columns: []widgets.Column[M4ISARow]{
					{ID: "cat", Title: kit.Lit("Class"), Sortable: true, Facet: true, Value: func(r M4ISARow) string { return r.Category }},
					{ID: "insn", Title: kit.Lit("Instruction"), RowHeader: true, Sortable: true, Value: func(r M4ISARow) string { return r.Insn }},
					{ID: "plat", Title: kit.Lit("P latency"), Numeric: true, Value: func(r M4ISARow) string { return r.PLat }},
					{ID: "ptp", Title: kit.Lit("P per cycle"), Numeric: true, Value: func(r M4ISARow) string { return r.PTP }},
					{ID: "elat", Title: kit.Lit("E latency"), Numeric: true, Value: func(r M4ISARow) string { return r.ELat }},
					{ID: "etp", Title: kit.Lit("E per cycle"), Numeric: true, Value: func(r M4ISARow) string { return r.ETP }},
					{ID: "ory", Title: kit.Lit("Oryon Prime"), Value: func(r M4ISARow) string { return r.OryonTP }},
					{ID: "x925", Title: kit.Lit("X925"), Value: func(r M4ISARow) string { return r.X925TP }},
					{ID: "note", Title: kit.Lit("Note"), Value: func(r M4ISARow) string { return r.Note }},
				},
			})
		},
		func(ctx context.Context) h.Node {
			return widgets.DataTable(ctx, widgets.DataTableOpts[M4ExtRow]{
				Title: kit.Lit("What a normal program may use"), Rows: ext, Searchable: true, Striped: true,
				Key: func(r M4ExtRow) string { return r.ID },
				Columns: []widgets.Column[M4ExtRow]{
					{ID: "ext", Title: kit.Lit("Extension"), RowHeader: true, Sortable: true, Value: func(r M4ExtRow) string { return r.Extension }},
					{ID: "status", Title: kit.Lit("M4"), Facet: true, Value: func(r M4ExtRow) string { return r.Status }},
					{ID: "det", Title: kit.Lit("Measured"), Value: func(r M4ExtRow) string { return r.M4Detail }},
					{ID: "ory", Title: kit.Lit("Oryon"), Value: func(r M4ExtRow) string { return r.Oryon }},
					{ID: "n1x", Title: kit.Lit("N1X"), Value: func(r M4ExtRow) string { return r.N1X }},
					{ID: "use", Title: kit.Lit("In the engine"), Value: func(r M4ExtRow) string { return r.EngineUse }},
				},
			})
		},
	)
}

// m4Status is the honest state of the port; update it when the Mac has run the current build.
const m4Status = "On the Mac: all probes, the speed figures on this page and still pictures that match Oryon to the bit. The window crashed there in two rounds of tests, each time for another reason. All causes were reproduced on Linux with a small test loader that runs the finished Mac file with stand-ins for Apple's libraries, and there the current file draws, sounds, takes input and quits. The Mac was asleep again before it could run this file, so a working window on real macOS is still to be shown."
