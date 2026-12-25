package ui

import (
	"context"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// The steps of devlog section 65. Impact is still / moving camera at 720p, against the build right before the step.
var speedRows = []ScorecardRow{
	{ID: "s14", Round: "14", Idea: "Shade half of the picture per frame", Result: "Kept (switch: no-half)", Impact: "-23.1% / -18.2%", Why: "A checkerboard that moves with the picture. The temporal filter supplies the other half. Not the same picture: 33 to 36 dB."},
	{ID: "s2", Round: "1, 2", Idea: "Texture tiles in rows, lighting in half precision", Result: "Kept", Impact: "-16.2% / -12.1%", Why: "Four texels blend in one UDOT, and eight pixels are lit at once instead of four. Also 96 MiB less memory."},
	{ID: "s4", Round: "4", Idea: "Anti-aliasing in rows of 16", Result: "Kept", Impact: "0% / -8.9%", Why: "One guess per 16 pixels instead of one per step along an edge."},
	{ID: "s5", Round: "5", Idea: "Motion blur in blocks of 16", Result: "Kept", Impact: "-1.1% / -8.7%", Why: "Neighbours nearly always move alike, so one offset serves them all."},
	{ID: "s10", Round: "10", Idea: "Collect left-over pixels", Result: "Kept", Impact: "-7.1% / -4.1%", Why: "The rim of a triangle fills vectors only partly. Collecting raised the lanes in use from 74% to 90%."},
	{ID: "s7", Round: "7-9", Idea: "Light in the air, contact shadows, haze in half precision", Result: "Kept", Impact: "-7% / -6.4% together", Why: "Eight values per instruction and coarser cells at high resolutions."},
	{ID: "s17", Round: "17", Idea: "Banners: solve only what was hit", Result: "Kept", Impact: "-0.3% / -5.4%", Why: "The full solver runs where a bullet struck, nothing runs out of sight."},
	{ID: "s15", Round: "15", Idea: "Effects of calm tiles every other frame", Result: "Kept", Impact: "-3.6% / -0.7%", Why: "Up to a speed of eight pixels per frame, beyond that it shows."},
	{ID: "s19", Round: "19", Idea: "Colour grading in planes", Result: "Kept", Impact: "-2.7% / -3.3%", Why: "16 pixels at a time. At most one step of 255 apart."},
	{ID: "s18", Round: "18", Idea: "Waiting cores rest", Result: "Kept", Impact: "-2.3% / -2.4%", Why: "Heat sets the clock on this machine. A core that rests leaves more of it to the others."},
	{ID: "s11", Round: "11", Idea: "Relief under 1.4 mm counts as flat", Result: "Kept", Impact: "-2.3% / -2.8%", Why: "Nobody sees it, and the march through the height map is not cheap."},
	{ID: "s20", Round: "20", Idea: "Fetch texels ahead", Result: "Kept", Impact: "-2.0% / -1.9%", Why: "With a register offset the same instruction walks the page table each time and costs up to 28%."},
	{ID: "sx1", Round: "-", Idea: "Banners on a core of their own", Result: "Dropped", Impact: "+7% to +28%", Why: "The drawing cores miss it more than the banners gain."},
	{ID: "sx2", Round: "-", Idea: "More or fewer threads", Result: "Dropped", Impact: "+3% to +20%", Why: "17 of 18 cores stay the best number at 720p."},
	{ID: "sx3", Round: "-", Idea: "Shared pool of cheap tiles at the end", Result: "Dropped", Impact: "-0.8% to +1.7%", Why: "The wait at the end shrank from 110 to 43 µs, but the clusters stopped sharing texels."},
	{ID: "sx4", Round: "-", Idea: "Four triangles set up at once", Result: "Dropped", Impact: "-0.3% / +0.2%", Why: "Same picture to the bit, same time."},
}

func journeySpeedSection(ctx context.Context, rows *rx.Signal[[]ScorecardRow]) h.Node {
	return h.Section(
		h.ID("speed"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Five Hours of Nothing but Speed"),
						Lead:         kit.Lit("The shooting range takes less than half the time it took that morning: 8.9 to 4.2 ms at 720p, 73 to 32 ms at 4K. With every pixel shaded in every frame it is still 36% to 46% faster. Then an hour of enlarging the worst spots, which found six bugs no average had shown."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[ScorecardRow]{
						Title:      kit.Lit("What it took, 720p, still / moving camera (Qualcomm Oryon, Linux)"),
						Rows:       rows,
						Key:        func(r ScorecardRow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[ScorecardRow]{
							{ID: "topic", Title: kit.Lit("Step"), Value: func(r ScorecardRow) string { return r.Round }},
							{ID: "idea", Title: kit.Lit("Idea"), RowHeader: true, Value: func(r ScorecardRow) string { return r.Idea }},
							{ID: "result", Title: kit.Lit("Result"), Value: func(r ScorecardRow) string { return r.Result }},
							{ID: "impact", Title: kit.Lit("Measured"), Value: func(r ScorecardRow) string { return r.Impact }},
							{ID: "why", Title: kit.Lit("Why"), Value: func(r ScorecardRow) string { return r.Why }},
						},
					})
				},
			},
		}),
	)
}
