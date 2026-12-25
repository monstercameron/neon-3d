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
	journeyProseStyle = sheet("display: flex; flex-direction: column; gap: var(--fw-space-md); max-width: var(--fw-size-measure); font-size: var(--fw-text-lg); line-height: var(--fw-leading-body); color: var(--fw-fg)")
	journeyListStyle  = sheet("display: flex; flex-direction: column; gap: var(--fw-space-xs); margin: 0; padding-inline-start: var(--fw-space-lg)")

	ruleListStyle = sheet("display: grid; margin: 0; padding: 0; list-style: none; border-block-end: var(--fw-line-subtle)")
	ruleRowStyle  = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("display: grid; grid-template-columns: var(--fw-cols-spec); gap: var(--fw-space-2xs) var(--fw-space-column); padding-block: var(--fw-space-md); border-block-start: var(--fw-line-subtle)"),
			css.Media(ds.BelowMD, css.Decls("grid-template-columns: var(--fw-cols-one)")))
	}}
	ruleNumStyle   = sheet("color: var(--n3d-page)")
	ruleTitleStyle = sheet("margin: 0; font-family: var(--fw-font-display); font-size: var(--fw-text-xl); font-weight: var(--fw-weight-semibold); line-height: var(--fw-leading-tight)")
)

// SmallTestRow tracks how each Wave 10 micro-benchmark shrank as tests became realistic.
type SmallTestRow struct {
	ID         string
	Trick      string
	FirstSmall string
	FairSmall  string
	RealFrame  string
}

var journeySmallTestRows = []SmallTestRow{
	{
		ID:         "udot",
		Trick:      "Dot-product texture blend (UDOT.4S)",
		FirstSmall: "2.52x faster (reg-only)",
		FairSmall:  "1.21x faster (with L1d load/store)",
		RealFrame:  "No change (0.00%, 2.610 ms)",
	},
	{
		ID:         "sqrt",
		Trick:      "Integer square root ((bits>>1)+0x1DE4)",
		FirstSmall: "4.33x faster (vs FSQRT)",
		FairSmall:  "1.11x faster vs FRSQRTE+FMUL, 10x error",
		RealFrame:  "3.4% slower (2.700 ms)",
	},
	{
		ID:         "aes",
		Trick:      "Encryption-based grain (1r AESE+AESMC)",
		FirstSmall: "13.9x faster (vs SplitMix64)",
		FairSmall:  "15% slower (0.85x vs engine 2r AES)",
		RealFrame:  "1.1% slower (2.640 ms)",
	},
	{
		ID:         "bloom",
		Trick:      "Shorter glow skip check",
		FirstSmall: "Fewer insns on dark tiles",
		FairSmall:  "Already branch-predicted / DC ZVA",
		RealFrame:  "1.1% slower (2.640 ms, noise)",
	},
}

// ScorecardRow summarizes all 10 built optimizations across Waves 10 and 11.
type ScorecardRow struct {
	ID     string
	Round  string
	Idea   string
	Result string
	Impact string
	Why    string
}

var journeyScorecardRows = []ScorecardRow{
	{
		ID:     "fp16",
		Round:  "Wave 11",
		Idea:   "16-bit (.8H) FP16 core lighting",
		Result: "Kept",
		Impact: "+11.44% 4K / +5.11% 720p (bundled)",
		Why:    "Targets the biggest cost in the frame (57% Phase 4); Scaled-64x GGX + FP32 unit H preserve highlights",
	},
	{
		ID:     "spec",
		Round:  "Wave 11",
		Idea:   "Specialized shaders per scene type",
		Result: "Kept",
		Impact: "Won 25/25 ABBA rounds (with FP16)",
		Why:    "Removes frame-constant branches (FPS/TAA/GTAO/DoF/2048) that never change mid-frame",
	},
	{
		ID:     "superopt",
		Round:  "Wave 11",
		Idea:   "Machine-searched 6-ch FP16 tone mapping",
		Result: "Kept",
		Impact: "+10% micro / +0.94% 4K frame",
		Why:    "Interleaves 6 Even+Odd FP16 channels + parallel *255 to saturate all 6 big-core pipes",
	},
	{
		ID:     "udot",
		Round:  "Wave 10",
		Idea:   "Dot-product texture blend (UDOT.4S)",
		Result: "Thrown out",
		Impact: "0.00% 720p / -0.12% 4K",
		Why:    "Only runs on ~6% of pixels (close-up pistol and gloves); real load/store cut kernel gain to 1.21x",
	},
	{
		ID:     "aes",
		Round:  "Wave 10",
		Idea:   "Chained 1-round AES film grain",
		Result: "Thrown out",
		Impact: "-1.15% 720p / -1.39% 1080p",
		Why:    "Loop-carried dependency forces each step to wait for the last one on 6-wide out-of-order X925",
	},
	{
		ID:     "sqrt",
		Round:  "Wave 10",
		Idea:   "Integer bit-shift square root",
		Result: "Thrown out",
		Impact: "-3.45% 720p / -0.79% 1080p",
		Why:    "10x worse accuracy (max 0.0292) for zero real-frame gain over existing FRSQRTE.8H + FMUL.8H",
	},
	{
		ID:     "glow",
		Round:  "Wave 10",
		Idea:   "Shorter glow skip check",
		Result: "Thrown out",
		Impact: "-1.15% 720p / -0.99% 1080p",
		Why:    "No measurable gain over existing whole-tile dark skip + DC ZVA zeroing",
	},
	{
		ID:     "barriers",
		Round:  "Wave 11",
		Idea:   "Removing pass barriers (P4->P5 DAG & fused Bloom)",
		Result: "Thrown out",
		Impact: "-1.1% to -5.7% DAG · -18.0% Bloom",
		Why:    "18,360 cross-cluster atomics/4K broke L3 locality; static-TID Bloom stalled all peers when Windows paused 1 core",
	},
	{
		ID:     "wfet",
		Round:  "Wave 11",
		Idea:   "Sleeping idle cores (WFE / WFET)",
		Result: "Thrown out",
		Impact: "-0.73% to -4.01% across all suites",
		Why:    "Synthetic clocks rose +151–247 MHz, but microsecond waits cannot bank boost and A725 hit 307 us p99 wake tails",
	},
	{
		ID:     "a725",
		Round:  "Wave 11",
		Idea:   "Separate small-core (A725) scalar gather",
		Result: "Thrown out",
		Impact: "0.00% 720p / -2.09% 4K",
		Why:    "Replacing 1 SVE2 LD1W with ~16 scalar instructions overflowed Cortex-A725's 224-entry ROB",
	},
}

// Chart 1: Non-interleaved thermal drift illusion vs 5-round interleaved ABBA at 720p.
var journeyDriftLabels = kit.Lits(
	"Before (1-shot)",
	"All 4 (1-shot, +8% claim)",
	"ABBA: Plain Engine",
	"ABBA: +UDOT Blend",
	"ABBA: +AES Grain",
	"ABBA: +Glow Check",
	"ABBA: All 4 Tricks",
	"ABBA: +Int Sqrt",
)

var journeyDriftValues = []charts.Values{
	{
		Key:    "fps",
		Name:   kit.Lit("Shoothouse 720p --fx-ultra (-j 20, FPS — higher is faster)"),
		Slot:   1,
		Values: []float64{327, 354, 382, 382, 378, 378, 374, 370},
	},
}

// Chart 2: All measured scenes per optimization (Cleveland dot plot — zero cherry-picking).
type sceneDelta struct {
	Scene string
	Pct   float64
}

type abbaDotRow struct {
	ID      string
	Name    string
	Kept    bool
	Summary string
	Points  []sceneDelta
}

var journeySceneColors = map[string]string{
	"SH-720p":  "var(--n3d-core-big)",
	"SH-1080p": "var(--n3d-phase-geom)",
	"SH-4K":    "var(--n3d-phase-shading)",
	"FER-720p": "var(--n3d-core-big-alt)",
	"FER-4K":   "var(--n3d-phase-postfx)",
}

var journeySceneOrder = []string{"SH-720p", "SH-1080p", "SH-4K", "FER-720p", "FER-4K"}

var journeyABBADotRows = []abbaDotRow{
	{
		ID: "fp16", Name: "FP16 + Spec. Shaders", Kept: true, Summary: "+2.97% to +11.44%",
		Points: []sceneDelta{
			{"SH-720p", 5.11}, {"SH-1080p", 8.38}, {"SH-4K", 11.44}, {"FER-720p", 2.97}, {"FER-4K", 3.65},
		},
	},
	{
		ID: "superopt", Name: "Superopt 6-ch ACES", Kept: true, Summary: "+0.41% to +0.94%",
		Points: []sceneDelta{
			{"SH-1080p", 0.41}, {"SH-4K", 0.94},
		},
	},
	{
		ID: "udot", Name: "UDOT Texture Blend", Kept: false, Summary: "-0.40% to 0.00%",
		Points: []sceneDelta{
			{"SH-720p", 0.00}, {"SH-1080p", -0.40}, {"SH-4K", -0.12},
		},
	},
	{
		ID: "glow", Name: "Shorter Glow Check", Kept: false, Summary: "-1.15% to -0.99%",
		Points: []sceneDelta{
			{"SH-720p", -1.15}, {"SH-1080p", -0.99},
		},
	},
	{
		ID: "aes", Name: "Chained AES Grain", Kept: false, Summary: "-1.39% to -1.15%",
		Points: []sceneDelta{
			{"SH-720p", -1.15}, {"SH-1080p", -1.39},
		},
	},
	{
		ID: "a725", Name: "A725 Scalar Split", Kept: false, Summary: "-2.09% to +0.40%",
		Points: []sceneDelta{
			{"SH-720p", 0.00}, {"SH-1080p", 0.40}, {"SH-4K", -2.09},
		},
	},
	{
		ID: "sqrt", Name: "Integer Square Root", Kept: false, Summary: "-3.45% to -0.79%",
		Points: []sceneDelta{
			{"SH-720p", -3.45}, {"SH-1080p", -0.79},
		},
	},
	{
		ID: "wfet", Name: "WFE / WFET Sleep", Kept: false, Summary: "-4.01% to -0.73%",
		Points: []sceneDelta{
			{"SH-720p", -4.01}, {"SH-4K", -2.47}, {"FER-720p", -2.67},
		},
	},
	{
		ID: "dag", Name: "P4->P5 3x3 Tile DAG", Kept: false, Summary: "-5.70% to +2.62%",
		Points: []sceneDelta{
			{"SH-720p", -5.70}, {"SH-1080p", 2.62}, {"SH-4K", -1.12}, {"FER-720p", -1.60}, {"FER-4K", -2.87},
		},
	},
	{
		ID: "bloom", Name: "Static-TID Bloom", Kept: false, Summary: "-18.04% to -2.28%",
		Points: []sceneDelta{
			{"SH-720p", -2.28}, {"FER-720p", -18.04},
		},
	},
}

// Chart 3: Same chip, same routine (p16_aces), opposite winner on big X925 vs small A725.
var journeySuperoptLabels = kit.Lits(
	"3-ch Baseline",
	"Topo Reordering",
	"6-ch Parallel (*255)",
	"Exact FSQRT.8H",
	"FDIV.8H + FSQRT.8H",
)

var journeySuperoptValues = []charts.Values{
	{
		Key:    "x925",
		Name:   kit.Lit("Cortex-X925 Big Core (cpu15 · 768 ROB · 6 NEON pipes)"),
		Slot:   1,
		Values: []float64{1.00, 1.03, 1.10, 0.55, 0.28},
	},
	{
		Key:    "a725",
		Name:   kit.Lit("Cortex-A725 Small Core (cpu0 · 224 ROB · 2 NEON pipes)"),
		Slot:   3,
		Values: []float64{1.00, 1.01, 1.07, 1.30, 0.73},
	},
}

func journeyPage(ctx context.Context, rc *router.Context) h.Node {
	smallRowsSig := rx.NewEqual(journeySmallTestRows, slices.Equal[[]SmallTestRow])
	scoreRowsSig := rx.NewEqual(journeyScorecardRows, slices.Equal[[]ScorecardRow])
	scaleRowsSig := rx.NewEqual(scaleRows, slices.Equal[[]ScorecardRow])
	speedRowsSig := rx.NewEqual(speedRows, slices.Equal[[]ScorecardRow])

	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapNone,
				Items: []func(context.Context) h.Node{
					journeyHeaderSection,
					journeyStatStrip,
					journeyThirtyFourMinutesSection,
					journeyTakingTurnsSection,
					func(ctx context.Context) h.Node {
						return journeySmallTestsSection(ctx, smallRowsSig)
					},
					journeyBackfiredSection,
					journeySurvivorsSection,
					func(ctx context.Context) h.Node {
						return journeyScorecardSection(ctx, scoreRowsSig)
					},
					func(ctx context.Context) h.Node {
						return journeyScaleSection(ctx, scaleRowsSig)
					},
					func(ctx context.Context) h.Node {
						return journeySpeedSection(ctx, speedRowsSig)
					},
					journeyRulesAndPostscriptSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "journey", "We Built 10 Clever Optimizations and Threw Out 7 · NEON-3D Journey", body)
}

func journeyHeaderSection(ctx context.Context) h.Node {
	return h.Section(
		pageTopStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Eyebrow:      kit.Lit("Dec 24, 2026, commits b8eacdd -> 5c2c42f -> 671f2ee -> c7e10fe"),
			Title:        kit.Lit("We Built 10 Clever Optimizations and Threw Out 7"),
			Lead:         kit.Lit("What happened when we stopped trusting isolated micro-benchmarks, ran interleaved ABBA tests on real NVIDIA N1X silicon, reverted an announced 8% win 34 minutes later, and discovered why the biggest architectural idea on paper backfired while 16-bit math and a real-silicon superoptimizer survived."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "jr-to-n1x", Label: kit.Lit("N1X 20-Core uArch"), Href: "/n1x", Variant: kit.Primary},
				{ID: "jr-to-home", Label: kit.Lit("Thesis & Proof"), Href: "/", Variant: kit.Outline},
				{ID: "jr-to-devlog", Label: kit.Lit("Raw Devlog §§59–60 ↗"), Href: "https://github.com/monstercameron/neon-3d/blob/main/devlog.md", Variant: kit.Outline},
			},
		}),
		tileField(8),
	)
}

func journeyStatStrip(ctx context.Context) h.Node {
	return statStrip(ctx, "Wave 10 and Wave 11 research scorecard highlights", []widgets.StatItem{
		{Kind: kit.Lit("Survival rate"), Label: kit.Lit("Built vs Kept"), Value: kit.Lit("3 / 10"), Unit: kit.Lit("kept"), Note: kit.Lit("4 Wave 10 tricks + 3 Wave 11 ideas thrown out after ABBA")},
		{Kind: kit.Lit("Drift trap"), Label: kit.Lit("Untouched Baseline Swing"), Value: kit.Lit("+17%"), Unit: kit.Lit("327 -> 382 FPS"), Note: kit.Lit("2x larger than the 8% win we reverted 34 minutes later")},
		{Kind: kit.Lit("Biggest real win"), Label: kit.Lit("FP16 + Spec. Shaders (4K)"), Value: kit.Lit("+11.44%"), Unit: kit.Lit("-1.91 ms"), Note: kit.Lit("16.69 -> 14.78 ms across 25/25 rounds (67 FPS med / 72.5 pk)")},
		{Kind: kit.Lit("Silicon surprise"), Label: kit.Lit("FSQRT.8H: A725 vs X925"), Value: kit.Lit("1.30x / 0.55x"), Unit: kit.Lit("same chip"), Note: kit.Lit("Same instruction wins on small cores and loses on big cores")},
	})
}

func journeyThirtyFourMinutesSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapMD,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("Wave 10, 21:04 -> 21:38 EST"),
						Title:        kit.Lit("The 8% That Lasted 34 Minutes"),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node {
					return h.Div(
						journeyProseStyle.Sheet(),
						h.P(proseStyle.Sheet(), h.Strong(h.T("At 9:04 pm on Christmas Eve (commit b8eacdd) we committed an 8% speedup. At 9:38 pm (commit 5c2c42f) we committed its removal."))),
						h.P(proseStyle.Sheet(), h.T("NEON-3D is a 3D engine that draws everything on the CPU, with no GPU and no compiler. A Python script emits the ARM64 machine code directly, so we choose every instruction ourselves. That makes it tempting to try strange ones.")),
						h.P(proseStyle.Sheet(), h.T("So we did. We borrowed four tricks from domains that have nothing to do with 3D games:")),
						h.Ul(
							journeyListStyle.Sheet(),
							h.Li(h.Strong(h.T("An AI dot-product instruction (UDOT.4S)")), h.T(" to blend 2×2 texture pixels")),
							h.Li(h.Strong(h.T("An encryption instruction (1-round chained AESE+AESMC)")), h.T(" to generate film grain")),
							h.Li(h.Strong(h.T("Integer math on floating-point bits ((bits >> 1) + 0x1DE4)")), h.T(" to fake a square root")),
							h.Li(h.Strong(h.T("A shorter check")), h.T(" for skipping dark tiles with no bloom glow")),
						),
						h.P(proseStyle.Sheet(), h.T("With all four in, our indoor Shoothouse scene on an NVIDIA N1X went from 327 to about 354 frames per second at 720p (+8.0%). Every trick had looked great on paper, and now the whole engine looked faster. We wrote it up as a win.")),
					)
				},
			},
		}),
	)
}

func journeyTakingTurnsSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Taking Turns Changed the Answer"),
						Lead:         kit.Lit("A laptop CPU does not run at one fixed clock. It heats up, cools down, and shifts frequency between runs — so timing the old binary first and the new binary later can measure the clock instead of the code."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:       kit.Lit("Non-Interleaved Drift Illusion (327 -> 354 FPS) vs 5-Round Interleaved ABBA (720p Ultra)"),
						Labels:      func(*rx.Track) []kit.Text { return journeyDriftLabels },
						Series:      func(*rx.Track) []charts.Values { return journeyDriftValues },
						Horizontal:  true,
						ShowValues:  true,
						DataToggle:  true,
						Legend:      charts.LegendNone,
						ValueTitle:  kit.Lit("FPS (higher is faster)"),
						FormatValue: func(v float64) string { return fmt.Sprintf("%.0f FPS", v) },
					})
				},
				func(_ context.Context) h.Node {
					return h.Div(
						journeyProseStyle.Sheet(),
						h.P(proseStyle.Sheet(), h.T("So we built six isolated pure-.hex binaries: the plain engine, one with each trick, and one with all four. Then we ran them in turns, round after round (5 interleaved rounds × 120 frames = 600 frames each), so any thermal or clock drift hit all six equally.")),
						h.P(
							proseStyle.Sheet(),
							h.T("The plain engine — which had scored 327 FPS half an hour earlier (with only the x18 register cleanup in between) — now scored 382 FPS (2.610 ms). "),
							h.Strong(h.T("It had gained 17% with none of the tricks in it.")),
							h.T(" That swing was twice the size of the 8% win we had just announced."),
						),
						h.P(proseStyle.Sheet(), h.T("We cannot claim the tricks made things dramatically worse, either: the square root alone looked slower (370 FPS) than all four combined (374 FPS), which only makes sense if a few percent at 720p is run-to-run noise. At 4K UHD (5 ABBA rounds), BASE and ALL4 tied to the hundredth of a millisecond (16.430 ms vs 16.430 ms). The fair reading is that they did nothing — so all four came out.")),
					)
				},
			},
		}),
	)
}

func journeySmallTestsSection(ctx context.Context, smallRowsSig *rx.Signal[[]SmallTestRow]) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Why the Small Tests Looked So Good"),
						Lead:         kit.Lit("Each trick had been timed alone in a tight register-only loop, and the numbers were spectacular. The closer the benchmark got to the real engine, the less survived."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[SmallTestRow]{
						Title:   kit.Lit("How Spectacular Micro-Benchmarks Shrank to Zero in the Real Frame (Cortex-X925)"),
						Rows:    smallRowsSig,
						Key:     func(r SmallTestRow) string { return r.ID },
						Striped: true,
						Columns: []widgets.Column[SmallTestRow]{
							{ID: "trick", Title: kit.Lit("Trick"), RowHeader: true, Value: func(r SmallTestRow) string { return r.Trick }},
							{ID: "first", Title: kit.Lit("First Small Test"), Value: func(r SmallTestRow) string { return r.FirstSmall }},
							{ID: "fair", Title: kit.Lit("Fairer Small Test (Load+Store)"), Value: func(r SmallTestRow) string { return r.FairSmall }},
							{ID: "real", Title: kit.Lit("Real Frame (720p ABBA)"), Value: func(r SmallTestRow) string { return r.RealFrame }},
						},
					})
				},
				func(_ context.Context) h.Node {
					return h.Div(
						journeyProseStyle.Sheet(),
						h.P(proseStyle.Sheet(), h.T("Two methodological mistakes did most of the damage:")),
						h.Ul(
							journeyListStyle.Sheet(),
							h.Li(h.Strong(h.T("We left out the memory work. ")), h.T("The first tests ran on data already sitting in registers. Real code has to load inputs from L1d and store outputs back, and that work stays fixed no matter how clever the arithmetic is.")),
							h.Li(h.Strong(h.T("We compared against the wrong baseline. ")), h.T("The integer square-root trick beat the chip's slow, exact FSQRT instruction by 4.33×. The engine had already replaced FSQRT with FRSQRTE + FMUL, and against what we actually shipped there was almost nothing left to win (1.11× at 10× the error).")),
						),
						h.P(proseStyle.Sheet(), h.T("Then there is Amdahl's Law: the dot-product texture blend really is 21% faster with loads and stores, but bilinear filtering only runs on about 6% of the screen (the close-up pistol and gloves). Speeding up 6% of the frame by 21% disappears into noise.")),
					)
				},
			},
		}),
	)
}

func journeyBackfiredSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("Wave 11, architecture and ISA campaign"),
						Title:        kit.Lit("The Best Idea on the List Backfired"),
						Lead:         kit.Lit("For round two we audited the entire engine profile and ranked nine engine-level, ISA-level, and superoptimizer ideas. We built six, dropped three on paper (surface cache, temporal triangle-ID reuse, and pixel compaction), and ABBA-tested every build on both still and moving cameras."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node {
					return h.Div(
						journeyProseStyle.Sheet(),
						h.P(proseStyle.Sheet(), h.T("The #1 suggestion on paper was to stop making cores wait at barriers between passes. At 720p, 36.8% (~37%) of all core time on the N1X flamegraph was spent waiting. We even had hard precedent: in an earlier experiment on an 18-core Qualcomm Oryon (devlog EXP 6B), letting cores flow from pass to pass was 2.78× faster (0.698 ms -> 0.251 ms).")),
						h.P(proseStyle.Sheet(), h.T("On the real N1X engine under Windows 11, both barrier-removal designs lost:")),
						h.Ul(
							journeyListStyle.Sheet(),
							h.Li(h.Strong(h.T("Tile-ready 3×3 neighbor DAG (P4 -> P5): ")), h.T("Letting each tile advance as soon as its 3×3 neighbors finished required 9 atomic LDADDAL updates per tile — 18,360 extra cross-cluster messages per 4K frame — and broke the FLAG_INTERLEAVE4 cluster-sticky order that keeps tiles in local L3. Shoothouse 1080p gained +2.62%, while 720p, 4K, and moving Ferrari all regressed (-1.12% to -5.70%).")),
							h.Li(h.Strong(h.T("Merging glow passes (static-TID Bloom S1..S4): ")), h.T("Up to 18.0% slower (Ferrari 720p jumped from 4.99 to 5.89 ms). Static thread-ID barriers are not preemption-proof: whenever Windows paused a single core, every other core stood still waiting for it, whereas dynamic work-stealing absorbs OS preemptions.")),
							h.Li(h.Strong(h.T("Sleeping idle cores (WFE / WFET): ")), h.T("Failed in a subtler way. In a 150 ms synthetic test, sleeping idle cores did exactly what we hoped — active X925 clocks rose by +151 to +247 MHz. Inside real frames, waits last microseconds (too short to bank thermal/DVFS headroom), while Cluster 1 A725 cores hit a 307 us p99 wakeup tail (-0.73% to -4.01% slower).")),
							h.Li(h.Strong(h.T("Separate small-core (A725) scalar gather: ")), h.T("Even though scalar gather tied SVE2 LD1W on A725 in isolation (0.99×), replacing 1 hardware gather instruction with ~16 scalar instructions overflowed A725's tiny 224-entry reorder buffer (-2.09% at 4K).")),
						),
					)
				},
				func(ctx context.Context) h.Node {
					return journeyAllScenesDotChart(ctx)
				},
			},
		}),
	)
}

func journeySurvivorsSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("What Survived — and Opposite Winners on One Chip"),
						Lead:         kit.Lit("Three ideas survived controlled ABBA testing (two shipped together as one shader pass). Together they took N1X from ~60 FPS to 67 FPS median / 72.5 FPS peak at Native 4K UHD — and our micro-superoptimizer revealed that the exact same instruction can win on a small core while losing on a big core."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node {
					return h.Div(
						journeyProseStyle.Sheet(),
						h.P(
							proseStyle.Sheet(),
							h.Strong(h.T("16-bit lighting + specialized shaders won all 25 ABBA rounds. ")),
							h.T("At 4K UHD, frame time dropped from 16.69 ms to 14.78 ms (+11.44%, -1.91 ms); 1080p gained +8.38%, 720p gained +5.11%, and moving Ferrari gained +2.97% (720p) and +3.65% (4K). It attacked the actual 57% Phase 4 bottleneck directly in two ways:"),
						),
						h.Ul(
							journeyListStyle.Sheet(),
							h.Li(h.Strong(h.T("Smaller numbers (8-wide .8H FP16): ")), h.T("Positions, UVs, and edge weights stayed in 32-bit float, while lighting moved to 16-bit math — eight pixels per vector instruction instead of four on X925's 6 NEON pipes.")),
							h.Li(h.Strong(h.T("Fewer questions (specialized per-scene shaders): ")), h.T("The old shader re-checked settings that never change mid-frame. Separate emitted paths (p4q16_fps_fp16 and p4q8_proc_fp16) answer those branches once at compile time.")),
						),
						h.P(proseStyle.Sheet(), h.T("It was not free. On glossy Ferrari car paint (roughness 0.08), a² = 4.1×10⁻⁵ underflowed FP16's smallest normal (6.1×10⁻⁵) and flattened specular highlights. Scaling the GGX denominator by 64 brought the highlight right back (36.7 dB PSNR — visually indistinguishable). Precomputing the point-light half-vector H in FP32 eliminated 10-bit cancellation on overhead lights (40.0 dB Shoothouse).")),
						h.P(proseStyle.Sheet(), h.T("The third survivor came from scripts/n1x_superopt.py, a script that generates candidate schedules and instruction choices and times them on pinned N1X cores with real L1d loads and stores. Pure instruction reordering gained only 2–3% on X925's 768-entry ROB, but interleaving 6 Even+Odd FP16 channels plus parallel *255 gained 10% in the kernel (12.13 -> 11.00 c/8px) and +0.94% of a full 4K frame (60.86 dB).")),
						h.P(proseStyle.Sheet(), h.Strong(h.T("The script also turned up our favourite result: in the exact same tone-mapping routine, hardware FSQRT.8H is 1.30× faster on N1X's small Cortex-A725 cores (offloading to their dedicated sqrt pipe) and 1.82× slower (0.55×) on its big Cortex-X925 cores. Same chip, same instruction, opposite answer."))),
					)
				},
				func(ctx context.Context) h.Node {
					return charts.Bar(ctx, charts.BarOpts{
						Title:         kit.Lit("Same Chip, Same Routine (p16_aces), Opposite Winner: Big X925 vs Small A725 Speedup (x)"),
						Labels:        func(*rx.Track) []kit.Text { return journeySuperoptLabels },
						Series:        func(*rx.Track) []charts.Values { return journeySuperoptValues },
						ShowValues:    true,
						DataToggle:    true,
						Legend:        charts.LegendBottom,
						CategoryTitle: kit.Lit("Candidate (7 Trials, Real L1d Load -> Compute -> Store)"),
						ValueTitle:    kit.Lit("Speedup vs 3-ch Baseline (x)"),
						FormatValue:   func(v float64) string { return fmt.Sprintf("%.2fx", v) },
					})
				},
			},
		}),
	)
}

func journeyScorecardSection(ctx context.Context, scoreRowsSig *rx.Signal[[]ScorecardRow]) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("The 10-Optimization Scorecard"),
						Lead:         kit.Lit("Every optimization we actually built and ABBA-tested across Wave 10 and Wave 11 — 3 kept, 7 thrown out."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[ScorecardRow]{
						Title:      kit.Lit("Searchable Scorecard: 3 Survivors vs 7 Reverted Experiments (NVIDIA N1X, Windows 11 ARM64)"),
						Rows:       scoreRowsSig,
						Key:        func(r ScorecardRow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[ScorecardRow]{
							{ID: "round", Title: kit.Lit("Wave"), Value: func(r ScorecardRow) string { return r.Round }},
							{ID: "idea", Title: kit.Lit("Idea"), RowHeader: true, Value: func(r ScorecardRow) string { return r.Idea }},
							{ID: "result", Title: kit.Lit("Result"), Value: func(r ScorecardRow) string { return r.Result }},
							{ID: "impact", Title: kit.Lit("ABBA Real Frame"), Value: func(r ScorecardRow) string { return r.Impact }},
							{ID: "why", Title: kit.Lit("Why"), Value: func(r ScorecardRow) string { return r.Why }},
						},
					})
				},
			},
		}),
	)
}

func journeyRulesAndPostscriptSection(ctx context.Context) h.Node {
	rules := []struct {
		Num   string
		Title string
		Body  string
	}{
		{"1", "Take turns.", "Never compare today's run with yesterday's (or even thirty minutes ago). Alternate the binaries round after round so thermal and clock drift hit every build equally."},
		{"2", "Time the whole frame.", "A micro-benchmark can suggest an idea, but only the full rendered frame (on both still and moving cameras) can approve it."},
		{"3", "Compare with what you ship.", "Beating a slow textbook instruction proves nothing if your engine already replaced it with a fast estimate."},
		{"4", "Test one change at a time.", "A bundle hides which part actually helped. We still broke this rule in Wave 11: 16-bit FP16 lighting and specialized shaders shipped together, so we cannot separate each half's exact share of the +11.44% 4K win."},
		{"5", "Delete what doesn't help.", "Code with no measured gain is just more machine code to debug, maintain, and break."},
	}

	ruleRows := []h.Item{ruleListStyle.Sheet()}
	for _, r := range rules {
		ruleRows = append(ruleRows, h.Li(ruleRowStyle.Sheet(),
			h.P(ruleTitleStyle.Sheet(), h.Span(ruleNumStyle.Sheet(), h.T(r.Num+". ")), h.T(r.Title)),
			prose(r.Body)))
	}

	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("The 5 Rules We Use Now"),
						Lead:         kit.Lit("These results come from one 20-core NVIDIA RTX Spark N1X machine running Windows 11 ARM64. Other chips can — and did — give different answers."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return h.Ol(ruleRows...)
				},
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Variant: widgets.CalloutTint,
						Tone:    widgets.ToneInfo,
						Title:   kit.Lit("Post-Audit Engineering Postscript (Commit c7e10fe)"),
						Body:    calloutProse("Right after Wave 11, an external code and visual audit caught two real bugs we fixed without changing FPS: (1) moving N1X worker stacks into a dedicated 64 KiB OFF_WSTACK slab (0x5C000000), raising Phase 2 stack headroom from ~7 KiB to 60 KiB with zero overlap with binning staging lists; and (2) fixing a p4_vx8 register clobber (v29 -> v14) that had overwritten neon_0123 (0,1,2,3) after triangle #0 per tile, eliminating all 161 dotted ceiling/wall crack pixels at zero cycle cost. Full raw measurements live in devlog.md sections 59 and 60."),
					})
				},
			},
		}),
	)
}

var (
	dotReadoutStyle = sheet("display: flex; flex-wrap: wrap; align-items: center; gap: var(--fw-space-xs) var(--fw-space-md); padding: var(--fw-space-sm) var(--fw-space-md); background: var(--fw-surface-elev); border: var(--fw-line-subtle); border-radius: var(--fw-radius-md); font-size: var(--fw-text-sm)")
	dotChipStyle    = sheet("display: inline-flex; align-items: center; gap: var(--fw-space-2xs); font-family: var(--fw-font-code); font-variant-numeric: tabular-nums; color: var(--fw-fg)")
)

func journeyAllScenesDotChart(ctx context.Context) h.Node {
	selectedRow := rx.New("fp16")

	// Plot geometry inside a 1160 x 510 SVG coordinate system.
	const (
		svgW     = 1160
		svgH     = 510
		plotL    = 255.0
		plotR    = 965.0
		minPct   = -20.0
		maxPct   = 15.0
		topY     = 84
		rowStep  = 38
		axisBotY = topY + 10*rowStep - 12
	)
	xOf := func(pct float64) float64 {
		return plotL + ((pct-minPct)/(maxPct-minPct))*(plotR-plotL)
	}

	selList := func(t *rx.Track) []string { return []string{selectedRow.Get(t)} }

	return widgets.Stack(ctx, widgets.StackOpts{
		Gap: widgets.GapSM,
		Items: []func(context.Context) h.Node{
			func(_ context.Context) h.Node {
				return frame("All measured scenes per optimization in controlled 5-round ABBA benchmarks",
					h.ForValues(selList, func(_ context.Context, selID string) h.Node {
						els := []h.Item{
							svgFullStyle.Sheet(),
							h.ViewBox(fmt.Sprintf("0 0 %d %d", svgW, svgH)),
							h.Role("img"),
							h.Aria("label", "All measured scenes per optimization in controlled 5-round ABBA benchmarks"),
						}

					// Title and subtitle inside SVG header.
					els = append(els,
						svgTxt(16, 26, "Every Measured Scene Across All 10 Built Optimizations (5-Round Interleaved ABBA)", "var(--fw-fg)", 15, svgBold, "start"),
						svgMono(16, 46, "NO CHERRY-PICKING: EVERY DOT IS ONE FULL-SCENE 5-ROUND MEDIAN (% VS BASELINE) · CLICK ANY ROW TO INSPECT", "var(--fw-muted)", 11, "start"),
					)

					// Scene legend across top-right (circles = Shoothouse, diamonds = moving Ferrari).
					legX := 540
					for _, sc := range journeySceneOrder {
						col := journeySceneColors[sc]
						if sc == "FER-720p" || sc == "FER-4K" {
							els = append(els, h.Elem("polygon",
								h.Attr("points", fmt.Sprintf("%d,60 %d,65 %d,70 %d,65", legX, legX+5, legX, legX-5)),
								h.Attr("fill", col),
								h.Attr("stroke", "var(--fw-surface)"),
								h.Attr("stroke-width", "1.5"),
							))
						} else {
							els = append(els, h.Elem("circle",
								h.Attr("cx", fmt.Sprintf("%d", legX)),
								h.Attr("cy", "65"),
								h.Attr("r", "5"),
								h.Attr("fill", col),
								h.Attr("stroke", "var(--fw-surface)"),
								h.Attr("stroke-width", "1.5"),
							))
						}
						els = append(els, svgMono(legX+10, 69, sc, "var(--fw-fg)", 11, "start"))
						legX += 112
					}

					// Vertical percentage grid lines (-20% .. +15%) with bold 0% reference axis.
					for _, tick := range []float64{-20, -15, -10, -5, 0, 5, 10, 15} {
						tx := int(xOf(tick) + 0.5)
						stroke := "var(--fw-border)"
						sw := "1"
						dash := "3 4"
						lblCol := "var(--fw-muted)"
						if tick == 0 {
							stroke = "var(--fw-fg-soft)"
							sw = "2"
							dash = ""
							lblCol = "var(--fw-fg)"
						}
						lineAttrs := []h.Item{
							h.Attr("x1", fmt.Sprintf("%d", tx)),
							h.Attr("y1", fmt.Sprintf("%d", topY-12)),
							h.Attr("x2", fmt.Sprintf("%d", tx)),
							h.Attr("y2", fmt.Sprintf("%d", axisBotY+6)),
							h.Attr("stroke", stroke),
							h.Attr("stroke-width", sw),
						}
						if dash != "" {
							lineAttrs = append(lineAttrs, h.Attr("stroke-dasharray", dash))
						}
						els = append(els,
							h.Elem("line", lineAttrs...),
							svgMono(tx, axisBotY+24, fmt.Sprintf("%+.0f%%", tick), lblCol, 11, "middle"),
						)
					}
					els = append(els,
						svgMono(int(xOf(-10)+0.5), axisBotY+42, "<- SLOWER THAN BASELINE", "var(--fw-rose)", 10, "middle"),
						svgMono(int(xOf(7.5)+0.5), axisBotY+42, "FASTER THAN BASELINE ->", "var(--fw-emerald)", 10, "middle"),
					)

					// Rows + min..max range spans + per-scene dots.
					for i, row := range journeyABBADotRows {
						row := row
						cy := topY + i*rowStep + 14
						isSel := row.ID == selID

						rowFill := "transparent"
						if isSel {
							rowFill = "var(--n3d-fill-blue)"
						} else if i%2 == 1 {
							rowFill = "var(--fw-surface-elev)"
						}

						rowItems := []h.Item{
							clickableStyle.Sheet(),
							h.OnClick(func(h.Event) { selectedRow.Set(row.ID) }),
							h.SVGRect(
								h.Attr("x", "8"),
								h.Attr("y", fmt.Sprintf("%d", cy-17)),
								h.Attr("width", fmt.Sprintf("%d", svgW-16)),
								h.Attr("height", fmt.Sprintf("%d", rowStep-4)),
								h.Attr("rx", "6"),
								h.Attr("fill", rowFill),
							),
						}

						// Kept vs Thrown out accent marker + row label.
						markCol := "var(--fw-rose)"
						if row.Kept {
							markCol = "var(--fw-emerald)"
						}
						rowItems = append(rowItems,
							h.SVGRect(
								h.Attr("x", "16"),
								h.Attr("y", fmt.Sprintf("%d", cy-9)),
								h.Attr("width", "4"),
								h.Attr("height", "18"),
								h.Attr("rx", "2"),
								h.Attr("fill", markCol),
							),
							svgTxt(28, cy+4, row.Name, "var(--fw-fg)", 13, svgSemibold, "start"),
						)

						// Span line from min to max scene dot.
						lo, hi := row.Points[0].Pct, row.Points[0].Pct
						for _, pt := range row.Points {
							if pt.Pct < lo {
								lo = pt.Pct
							}
							if pt.Pct > hi {
								hi = pt.Pct
							}
						}
						spanStroke := "var(--fw-border-strong)"
						if row.Kept {
							spanStroke = "var(--fw-emerald)"
						}
						rowItems = append(rowItems, h.Elem("line",
							h.Attr("x1", fmt.Sprintf("%.1f", xOf(lo))),
							h.Attr("y1", fmt.Sprintf("%d", cy)),
							h.Attr("x2", fmt.Sprintf("%.1f", xOf(hi))),
							h.Attr("y2", fmt.Sprintf("%d", cy)),
							h.Attr("stroke", spanStroke),
							h.Attr("stroke-width", "3"),
							h.Attr("stroke-linecap", "round"),
						))

						// Plot every measured scene dot (with slight vertical jitter only if two dots are within 0.2%).
						for pi, pt := range row.Points {
							px := xOf(pt.Pct)
							py := float64(cy)
							for prev := 0; prev < pi; prev++ {
								d := pt.Pct - row.Points[prev].Pct
								if d < 0 {
									d = -d
								}
								if d < 0.35 {
									if pi%2 == 0 {
										py -= 5
									} else {
										py += 5
									}
									break
								}
							}
							col := journeySceneColors[pt.Scene]
							tip := h.Elem("title", h.T(fmt.Sprintf("%s · %s: %+.2f%%", row.Name, pt.Scene, pt.Pct)))
							if pt.Scene == "FER-720p" || pt.Scene == "FER-4K" {
								rowItems = append(rowItems, h.Elem("polygon",
									h.Attr("points", fmt.Sprintf("%.1f,%.1f %.1f,%.1f %.1f,%.1f %.1f,%.1f", px, py-7, px+7, py, px, py+7, px-7, py)),
									h.Attr("fill", col),
									h.Attr("stroke", "var(--fw-surface)"),
									h.Attr("stroke-width", "1.8"),
									tip,
								))
							} else {
								rad := "6"
								if pt.Scene == "SH-4K" {
									rad = "7"
								}
								rowItems = append(rowItems, h.Elem("circle",
									h.Attr("cx", fmt.Sprintf("%.1f", px)),
									h.Attr("cy", fmt.Sprintf("%.1f", py)),
									h.Attr("r", rad),
									h.Attr("fill", col),
									h.Attr("stroke", "var(--fw-surface)"),
									h.Attr("stroke-width", "1.8"),
									tip,
								))
							}
						}

						// Right-hand full range summary.
						rowItems = append(rowItems, svgMono(svgW-18, cy+4, row.Summary, "var(--fw-muted)", 11, "end"))
						els = append(els, h.Elem("g", rowItems...))
					}

						return h.Svg(els...)
					}),
				)
			},
			func(_ context.Context) h.Node {
				return h.ForValues(selList, func(_ context.Context, selID string) h.Node {
					cur := journeyABBADotRows[0]
					for _, r := range journeyABBADotRows {
						if r.ID == selID {
							cur = r
							break
						}
					}
					status := "Thrown out"
					if cur.Kept {
						status = "Kept"
					}
					items := []h.Item{
						dotReadoutStyle.Sheet(),
						h.Strong(h.T(cur.Name + " (" + status + "):")),
					}
					for _, pt := range cur.Points {
						items = append(items, h.Span(
							dotChipStyle.Sheet(),
							h.T(fmt.Sprintf("%s %+.2f%%", pt.Scene, pt.Pct)),
						))
					}
					return h.Div(items...)
				})
			},
		},
	})
}
