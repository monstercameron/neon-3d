package ui

import (
	"context"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// The twelve questions of devlog section 64, in the order they were worked on.
var scaleRows = []ScorecardRow{
	{ID: "q12", Round: "12", Idea: "Scaling and stress tests", Result: "Kept", Impact: "Five sweeps", Why: "Charts frame time against pixels, cores, triangles, objects and lights. Everything else was judged with it."},
	{ID: "q1", Round: "1", Idea: "Draw at 1440p, rebuild 4K", Result: "Kept (option)", Impact: "-44.8% still, -34.6% moving", Why: "Shifted small frames add up to a big one over time. Off unless asked for: native is still the better picture."},
	{ID: "q2", Round: "2", Idea: "Cached shadows", Result: "Kept", Impact: "-21.9% on a parked car", Why: "A car that stands still casts the shadow it cast last frame. The range did this already."},
	{ID: "q6", Round: "6", Idea: "Level of detail", Result: "Kept", Impact: "-17% to -31% at a distance", Why: "Vertices snap to a one-pixel grid once the model is far away. Close up nothing changes. Culling whole groups: 2% at best, dropped."},
	{ID: "q11", Round: "11", Idea: "Streaming without waiting", Result: "Kept", Impact: "-3.1% moving; stall 2.6 ms to 0.003 ms", Why: "Workers unpack texture tiles next to the shading instead of the main thread before it."},
	{ID: "q4", Round: "4", Idea: "Large memory pages", Result: "Reversed", Impact: "-502 MiB at 4K, same speed", Why: "2 MiB pages made nearly empty triangle lists real memory and gained no speed there."},
	{ID: "q3", Round: "3", Idea: "Overlapping frames", Result: "Dropped", Impact: "0.35 ms at most", Why: "The next frame would read the mouse 2 to 19 ms earlier."},
	{ID: "q5", Round: "5", Idea: "Quarter-resolution effects", Result: "Dropped", Impact: "1% to 3% at most", Why: "Smoke and light already run at a sixteenth of the pixels; the wet floor would lose its sharpness."},
	{ID: "q7", Round: "7", Idea: "Early occlusion culling", Result: "Dropped", Impact: "Under 2.7%", Why: "Finding the visible triangle is that small a part of shading, hidden ones included."},
	{ID: "q8", Round: "8", Idea: "More objects", Result: "Dropped for now", Impact: "Stops at 255", Why: "The tables end there. At 1,000 physics on one core would be next, at over 2 ms (extrapolated)."},
	{ID: "q9", Round: "9", Idea: "More lights", Result: "Dropped for now", Impact: "0.050 ms per big lamp", Why: "A straight line up to the limit of 20. The range uses 17."},
	{ID: "q10", Round: "10", Idea: "Smaller data", Result: "Dropped", Impact: "5.6% to 7.1% at most", Why: "That is the gain if a quarter of the texture data came without any unpacking."},
}

const scaleChartWidth, scaleChartHeight = "1860", "1752"

func journeyScaleSection(ctx context.Context, rows *rx.Signal[[]ScorecardRow]) h.Node {
	return h.Section(
		h.ID("scale"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Twelve Questions About Speed and Scale"),
						Lead:         kit.Lit("Later, on the laptop: twelve ideas, each estimated from a profile first and built only if it could win 2%. Five rounds of old against new, still and moving. Six stayed, six did not."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.DataTable(ctx, widgets.DataTableOpts[ScorecardRow]{
						Title:      kit.Lit("Twelve questions, Qualcomm Oryon, Linux"),
						Rows:       rows,
						Key:        func(r ScorecardRow) string { return r.ID },
						Searchable: true,
						Striped:    true,
						Columns: []widgets.Column[ScorecardRow]{
							{ID: "topic", Title: kit.Lit("No."), Value: func(r ScorecardRow) string { return r.Round }},
							{ID: "idea", Title: kit.Lit("Idea"), RowHeader: true, Value: func(r ScorecardRow) string { return r.Idea }},
							{ID: "result", Title: kit.Lit("Result"), Value: func(r ScorecardRow) string { return r.Result }},
							{ID: "impact", Title: kit.Lit("Measured"), Value: func(r ScorecardRow) string { return r.Impact }},
							{ID: "why", Title: kit.Lit("Why"), Value: func(r ScorecardRow) string { return r.Why }},
						},
					})
				},
				func(_ context.Context) h.Node {
					return h.Figure(
						figureStyle.Sheet(),
						h.Img(
							heroImgStyle.Sheet(),
							h.Src("images/scaling.png"),
							h.Alt("Five line charts of frame time against resolution, cores, triangles, objects and lights, typical frame and slowest one percent"),
							h.Attr("width", scaleChartWidth),
							h.Attr("height", scaleChartHeight),
							h.Attr("loading", "lazy"),
						),
						h.Figcaption(mutedNoteStyle.Sheet(), h.T("About 8.4 ms per million pixels; half a million triangles cost less than half a million pixels.")),
					)
				},
			},
		}),
	)
}
