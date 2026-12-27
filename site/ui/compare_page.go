package ui

import (
	"context"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/router"

	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// comparePage puts the three processors side by side: Qualcomm Oryon, the N1X with
// Arm's own Cortex cores, and Apple M4. A colour stands for one chip on the whole page:
// slots 1, 2 and 4 stay apart for colour-blind readers in light and dark.
func comparePage(ctx context.Context, rc *router.Context) h.Node {
	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapNone,
				Items: []func(context.Context) h.Node{
					compareHeader,
					compareStats,
					compareSpeedSection,
					compareCoresSection,
					compareMemorySection,
					compareInstructionSection,
					compareEmitterSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "compare", "Oryon, N1X and Apple M4 compared · NEON-3D", body)
}

const (
	oryonName = "Qualcomm Oryon"
	n1xName   = "N1X, stock Arm cores"
	m4Name    = "Apple M4"
)

// perChip is one series for each chip, in the page's order and colours.
func perChip(oryon, n1x, m4 []float64) []charts.Values {
	return []charts.Values{
		{Key: "oryon", Name: kit.Lit(oryonName), Slot: 1, Values: oryon},
		{Key: "n1x", Name: kit.Lit(n1xName), Slot: 2, Values: n1x},
		{Key: "m4", Name: kit.Lit(m4Name), Slot: 4, Values: m4},
	}
}

// line numbers its points 0, 1, 2 ... along the named steps of the chart.
func line(key, name string, slot int, ys ...float64) charts.Series {
	s := charts.Series{Key: key, Name: kit.Lit(name), Slot: slot}
	for i, y := range ys {
		s.Points = append(s.Points, charts.Point{X: float64(i), Y: y})
	}
	return s
}

func compareHeader(ctx context.Context) h.Node {
	return h.Section(
		pageTopStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Eyebrow:      kit.Lit("One engine, one scene, three processors"),
			Title:        kit.Lit("Stock Arm, Oryon and Apple M4"),
			Lead:         kit.Lit("The N1X uses the Cortex cores Arm licenses to everyone; Qualcomm and Apple design their own. The same emitter writes machine code for all three. This page shows what each chip does with it and what had to differ."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "cmp-uarch", Label: kit.Lit("Oryon"), Href: "/uarch", Variant: kit.Outline},
				{ID: "cmp-n1x", Label: kit.Lit("N1X"), Href: "/n1x", Variant: kit.Outline},
				{ID: "cmp-m4", Label: kit.Lit("Apple M4"), Href: "/m4", Variant: kit.Outline},
			},
		}),
		tileField(6),
	)
}

func compareStats(ctx context.Context) h.Node {
	return statStrip(ctx, "The comparison in four numbers", []widgets.StatItem{
		{Kind: kit.Lit("All cores"), Label: kit.Lit("4K, Oryon / N1X / M4"), Value: kit.Lit("49 / 38 / 27"), Unit: kit.Lit("FPS"), Note: kit.Lit("17, 20 and 10 threads")},
		{Kind: kit.Lit("One core"), Label: kit.Lit("720p, Oryon / M4"), Value: kit.Lit("44.5 / 42.5"), Unit: kit.Lit("ms"), Note: kit.Lit("The fast cores are equals")},
		{Kind: kit.Lit("DRAM"), Label: kit.Lit("256 MiB, Oryon / N1X / M4"), Value: kit.Lit("155 / 132 / 90"), Unit: kit.Lit("ns"), Note: kit.Lit("Apple's memory answers first")},
		{Kind: kit.Lit("Division"), Label: kit.Lit("FDIV.4S, Oryon / N1X / M4"), Value: kit.Lit("1 / 0.25 / 1"), Unit: kit.Lit("a cycle"), Note: kit.Lit("The reason for two kinds of arithmetic")},
	})
}

func compareSpeedSection(ctx context.Context) h.Node {
	return section(ctx, "speed", "Speed in the Shooting Range",
		"The rebuilt shoothouse with all effects, as fast as each chip can draw it.",
		barChart("Frames per second by resolution", "Resolution", "FPS", "%.0f", false, m4ResLabels, perChip(
			[]float64{311, 227, 181, 142, 93, 49},
			[]float64{132, 127, 117, 101, 72, 38},
			[]float64{152, 120, 97, 80, 53, 27},
		)),
		plainTable("The same numbers, and Oryon with the version the N1X ran", []string{"Resolution", "Oryon, 17 threads", "Oryon, older version", "N1X, 20 threads, older version", "Apple M4, 10 threads"}, [][]string{
			{"360p", "311 FPS, 3.22 ms", "279 FPS, 3.58 ms", "132 FPS, 7.51 ms", "152 FPS, 6.56 ms"},
			{"720p", "227 FPS, 4.40 ms", "218 FPS, 4.58 ms", "127 FPS, 7.84 ms", "120 FPS, 8.31 ms"},
			{"900p", "181 FPS, 5.53 ms", "176 FPS, 5.69 ms", "117 FPS, 8.53 ms", "97 FPS, 10.26 ms"},
			{"1080p", "142 FPS, 7.06 ms", "133 FPS, 7.54 ms", "101 FPS, 9.88 ms", "80 FPS, 12.42 ms"},
			{"1440p", "93 FPS, 10.72 ms", "90 FPS, 11.06 ms", "72 FPS, 13.72 ms", "53 FPS, 18.68 ms"},
			{"4K", "49 FPS, 20.22 ms", "47 FPS, 21.48 ms", "38 FPS, 25.73 ms", "27 FPS, 35.96 ms"},
		}),
		callout(widgets.ToneWarning, "What is not equal here", "Oryon and M4 ran the version of 27 December. The N1X was last measured on 25 December, 18 commits earlier (61f0a40), so the table gives Oryon with that version too. Oryon runs Linux in a laptop with other programs open, the N1X Windows 11, the M4 macOS in a desktop. Power was not measured."),
	)
}

func compareCoresSection(ctx context.Context) h.Node {
	return section(ctx, "cores", "Core for Core, and Then the Count",
		"With one to four threads Oryon and M4 are within about 5 percent of each other. After that the M4 has no more fast cores to give.",
		ladderChart("Frames per second at 720p by number of threads", "Threads", "FPS", "%.0f", []string{"1", "2", "4", "6", "8", "10", "12", "17"}, []charts.Series{
			line("oryon", "Qualcomm Oryon: 12 Prime cores, then 6 slower ones", 1, 22, 45, 78, 99, 138, 168, 190, 211),
			line("m4", "Apple M4: 4 P-cores, then 6 E-cores", 4, 23, 47, 79, 96, 108, 119),
		}),
		para("This series was measured on its own, so its last value differs a little from the chart above. The N1X has not been measured thread by thread in this scene. In the older range its ten X925 cores alone reached 234 FPS and all twenty threads at most 250."),
		barChart("Where the time of a 720p frame goes", "Phase", "ms", "%.2f", true, comparePhaseLabels, []charts.Values{
			{Key: "oryon", Name: kit.Lit("Qualcomm Oryon, 17 threads"), Slot: 1, Values: comparePhaseOryon},
			{Key: "m4", Name: kit.Lit("Apple M4, 10 threads"), Slot: 4, Values: comparePhaseM4},
		}),
		para("Mean over 120 frames with timers on, so a little slower than the figures above. Shading takes 3.6 ms on Oryon and 5.2 on the M4, closer than 12 fast cores against 4 would suggest. The largest gap in proportion is the last bar: between the phases the M4 loses 1.05 ms per frame, Oryon 0.2, and with 10 threads Oryon loses no more. A quarter of all samples on the Mac fell into Apple's libraries and kernel, so waking and waiting is the likely cause, and the first place to look."),
	)
}

func compareMemorySection(ctx context.Context) h.Node {
	return section(ctx, "memory", "Caches and Memory",
		"Up to 1 MiB Oryon answers first; from 2 to 8 MiB all three lie within 1.3 ns. The N1X and the M4 hold out to 16 MiB, Oryon to 12. Beyond that Apple's DRAM needs about a third less time than the others'.",
		pairOf(
			ladderChart("Time per dependent load, up to 8 MiB", "Size", "ns", "%.0f ns", compareSizes[:10], ladderPart(0, 10)),
			ladderChart("The same from 8 MiB on", "Size", "ns", "%.0f ns", compareSizes[9:], ladderPart(9, 17)),
		),
		pairOf(
			barChart("Reading DRAM (GB/s)", "Cores", "GB/s", "%.0f", false, kit.Lits("One fast core", "All cores"), perChip([]float64{67.0, 156.5}, []float64{26.3, 91.7}, []float64{69.2, 104.8})),
			barChart("Passing a cache line between two cores (ns)", "Pair", "ns", "%.0f", false, kit.Lits("Same cluster", "Other cluster"), perChip([]float64{31.6, 169.6}, []float64{71.6, 220.1}, []float64{31.4, 269.1})),
		),
		para("The way between clusters is why every target has one work queue per cluster and lets a core take work from a neighbour first. On Oryon the way to the slower cluster costs 197 ns, a little more than between the two fast ones."),
	)
}

func compareInstructionSection(ctx context.Context) h.Node {
	return section(ctx, "instructions", "What a Core Finishes per Cycle",
		"Arm's X925 is the widest at plain arithmetic, but runs at 3.6 GHz against 4.4 and has two narrow places: division and moving values out of vector registers.",
		barChart("128-bit operations per cycle, fast core", "Instruction", "per cycle", "%.2f", false,
			kit.Lits("Multiply-add", "Division", "Float to integer", "Table lookup", "Dot product", "Vector to general", "Load"),
			perChip([]float64{4, 1, 4, 4, 4, 2, 3.81}, []float64{6, 0.25, 2, 6, 4, 1, 4}, []float64{3.2, 1, 4, 4, 4, 2, 3})),
		plainTable("Which tools each chip has", []string{"Feature", oryonName, n1xName, m4Name}, [][]string{
			{"Fast cores", "12 Prime, 4.45 GHz", "10 X925, 3.61 GHz", "4 P, 4.41 GHz"},
			{"Other cores", "6 Performance, 3.61 GHz", "10 A725, 2.80 GHz", "6 E, 2.73 GHz"},
			{"Fast core: NEON units", "4", "6", "4"},
			{"Cache line, page", "64 bytes, 4 KiB", "64 bytes, 4 KiB", "128 bytes, 16 KiB"},
			{"Matrix unit (SME)", "One per cluster", "None", "One for the four P-cores; 1.8 times Oryon's rate per cycle"},
			{"SVE2 outside matrix mode", "Yes; its gather is slow", "Yes; its gather is 3 times faster than single loads", "No"},
			{"12-bit estimates (RPRES)", "Yes", "No", "Yes"},
			{"Atomic compare and swap", "18.4 cycles", "14 cycles", "3.3 cycles"},
		}),
	)
}

func compareEmitterSection(ctx context.Context) h.Node {
	return section(ctx, "emitter", "One Emitter, Three Programs",
		"All shaders, the physics, the Lua compiler and the sound mixer have one source. These are the places where it asks which chip it is writing for.",
		plainTable("Where the machine code differs", []string{"Place", oryonName, n1xName, m4Name}, [][]string{
			{"Division", "FDIV", "Estimate and one Newton step", "FDIV"},
			{"Fetching texels", "Single loads into vectors", "SVE2 gather", "Single loads into vectors"},
			{"Cloth network", "SME, one core per cluster", "NEON in half precision", "SME, one P-core at a time"},
			{"Work queues", "3 clusters of 6", "2 clusters of 10", "4 P-cores and 6 E-cores, split 40 to 24"},
			{"Which core a thread gets", "Fixed, with a way out when another program takes it", "Any core of its cluster", "Chosen by macOS after a service class"},
			{"Register x18", "Free to use", "Belongs to Windows", "Belongs to macOS"},
			{"System", "Linux calls, Wayland, PulseAudio", "Windows libraries, waveOut", "Apple's libraries, AppKit, Core Audio"},
			{"Program", "ELF, 223,096 bytes", "PE, 237,056 bytes", "Mach-O with signature, 265,520 bytes"},
		}),
		para("Several speedups made for Oryon after 25 December are in the M4 build but switched off for the N1X, because nobody could test them there."),
		callout(widgets.ToneInfo, "Same picture", "Still pictures of the shoothouse and the torus knot are the same to the bit on Oryon and M4. The N1X differs in the last digits, because it estimates where the others divide."),
	)
}

var comparePhaseLabels = m4PhaseLabels

var (
	comparePhaseOryon = []float64{3.61, 1.28, 0.32, 0.29, 0.31, 0.15, 0.17, 0.09, 0.09, 0.20}
	comparePhaseM4    = m4Phase720[0].Values
)

// The sizes all three were measured with. Oryon: tests/silicon/ladder.c on a Prime core;
// N1X: a Cortex-X925 of the cluster with 16 MiB; M4: scripts/emit_m4_mem_probe.py on a P-core.
var compareSizes = []string{"4K", "16K", "64K", "128K", "256K", "512K", "1M", "2M", "4M", "8M", "12M", "16M", "24M", "48M", "64M", "128M", "256M"}

// ladderPart cuts the ladder down to the steps from a up to b.
func ladderPart(a, b int) []charts.Series {
	var out []charts.Series
	for _, s := range compareLadder {
		var ys []float64
		for _, p := range s.Points[a:b] {
			ys = append(ys, p.Y)
		}
		cut := line(s.Key, "", s.Slot, ys...)
		cut.Name = s.Name
		out = append(out, cut)
	}
	return out
}

var compareLadder = []charts.Series{
	line("oryon", oryonName, 1, 0.67, 0.67, 0.67, 0.74, 0.71, 0.71, 3.83, 6.10, 6.64, 7.50, 10.90, 105.62, 130.89, 145.14, 147.18, 148.99, 155.12),
	line("n1x", n1xName, 2, 1.28, 1.18, 1.10, 1.59, 1.72, 1.94, 4.49, 5.16, 6.66, 7.31, 8.08, 7.22, 126.90, 145.08, 145.82, 132.25, 131.71),
	line("m4", m4Name, 4, 1.46, 1.44, 1.44, 1.30, 5.73, 5.24, 5.02, 4.87, 6.03, 6.72, 8.96, 12.91, 30.57, 63.74, 72.00, 84.68, 89.85),
}
