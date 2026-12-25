package ui

import (
	"context"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/router"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// The cloth banners of the shooting range: devlog sections 63 to 66, scripts/emit_cloth.py,
// scripts/cloth_assets.py and the banner functions of scripts/range_game.lua.
// The pictures are frames of the running engine, drawn with --no-half at 1920x1080.

var clothTickSteps = []widgets.FlowStep{
	{Kind: widgets.FlowStart, Label: kit.Lit("Predict"), Detail: kit.Lit("Gravity, wind, gusts and drag give each vertex a target; the first guess adds the last tick's correction. The rod holds the top row.")},
	{Kind: widgets.FlowAction, Label: kit.Lit("Energy gradient"), Detail: kit.Lit("How wrong is this guess: inertia, wind, stretch (Neo-Hookean) and bending (the angle across each edge).")},
	{Kind: widgets.FlowAction, Label: kit.Lit("9 numbers per vertex"), Detail: kit.Lit("Gradient, last gradient and last update, scaled and squashed with tanh.")},
	{Kind: widgets.FlowAction, Label: kit.Lit("Encoder 9:96:96"), Detail: kit.Lit("Run on every vertex on its own.")},
	{Kind: widgets.FlowAction, Label: kit.Lit("Graph block"), Detail: kit.Lit("Mean over the mesh neighbours, a 96:96 projection, then a 96:384:96 block.")},
	{Kind: widgets.FlowAction, Label: kit.Lit("Two heads"), Detail: kit.Lit("96:96:3 gives a direction per vertex; a second 96:96:3, fed by the whole mesh pooled, gives the step length.")},
	{Kind: widgets.FlowCondition, Label: kit.Lit("Move"), Detail: kit.Lit("At most 8 mm, never further from the rod than the threads reach, never through the wall. Then again: 10 times, or 6 for a quiet banner.")},
	{Kind: widgets.FlowEnd, Label: kit.Lit("Commit"), Detail: kit.Lit("Velocity comes from the two positions and is capped at 5 m/s.")},
}

func clothPage(ctx context.Context, rc *router.Context) h.Node {
	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapNone,
				Items: []func(context.Context) h.Node{
					clothHeaderSection,
					clothStatStrip,
					clothTickSection,
					clothKernelSection,
					clothScheduleSection,
					clothMeshSection,
					clothBulletSection,
					clothLimitsSection,
					clothCostSection,
					clothLooserSection,
					clothSourceSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "cloth", "NEON-3D · Cloth Physics on the CPU", body)
}

func clothHeaderSection(ctx context.Context) h.Node {
	return h.Section(
		pageTopStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Title:        kit.Lit("Seven Banners, Solved by a Neural Network on the CPU"),
			Lead:         kit.Lit("The cloth in the shooting range is moved by NeDO, a learned optimiser that proposes each step of an implicit cloth solve. The network and its weights come from the NeDO compute shader in the dungeonflux project (upstream zhojyu/nedo). There it runs on the GPU; here it is AArch64 machine code on the CPU cores, next to the renderer."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "cloth-arch", Label: kit.Lit("Engine uArch"), Href: "/architecture", Variant: kit.Primary},
				{ID: "cloth-dungeonflux", Label: kit.Lit("dungeonflux ↗"), Href: "https://github.com/dungeonfluxgame/dungeonfluxGame", Variant: kit.Outline},
				{ID: "cloth-nedo", Label: kit.Lit("zhojyu/nedo ↗"), Href: "https://github.com/zhojyu/nedo", Variant: kit.Outline},
			},
		}),
		picture("images/cloth_hall.jpg",
			"The shooting range from the firing line: a blue silk banner with chevrons, a linen target banner, a green brocade one, a navy one and a red one on the side wall, above tables with bottles and gas cylinders",
			"Five of the seven banners from the hall: silk, linen, brocade and two velvets. All stir in the draught.", 1920, 1080)(ctx),
	)
}

func clothStatStrip(ctx context.Context) h.Node {
	return statStrip(ctx, "Cloth solver in numbers", []widgets.StatItem{
		{Kind: kit.Lit("Network"), Label: kit.Lit("Learned optimiser"), Value: kit.Lit("113,574"), Unit: kit.Lit("parameters"), Note: kit.Lit("Half floats, about 224 KiB, stored inside the scene file")},
		{Kind: kit.Lit("Work"), Label: kit.Lit("One banner, one tick"), Value: kit.Lit("394"), Unit: kit.Lit("million"), Note: kit.Lit("Multiply-adds at 10 passes; 60 ticks a second")},
		{Kind: kit.Lit("SME"), Label: kit.Lit("10-pass tick, one Prime core"), Value: kit.Lit("1.18"), Unit: kit.Lit("ms"), Note: kit.Lit("3.38 ms with FP16 NEON (Oryon)")},
		{Kind: kit.Lit("Frame"), Label: kit.Lit("All seven, drawing included"), Value: kit.Lit("~1.5"), Unit: kit.Lit("ms"), Note: kit.Lit("Added to a 1080p frame on Oryon, as measured when cloth went in")},
	})
}

func clothTickSection(ctx context.Context) h.Node {
	return section(ctx, "tick", "What a Tick Is",
		"Each banner is a grid of 16 x 24 vertices and is advanced 60 times a second. A tick asks for the positions that balance inertia against the forces in the cloth. A classic implicit solver would get there with a linear solver; here the network looks at the energy gradient and proposes the next move.",
		func(ctx context.Context) h.Node {
			return widgets.FlowSteps(ctx, widgets.FlowStepsOpts{Label: kit.Lit("One tick of one banner; the middle steps repeat"), Steps: clothTickSteps})
		},
		para("Almost all of the 394 million multiply-adds are matrix products in half precision. All network data is laid out as channel by 32 vertices, so layer norm, activations and the neighbour mean are plain vertical vector code."),
	)
}

func clothKernelSection(ctx context.Context) h.Node {
	return section(ctx, "kernels", "Two Kernels, One Weight File",
		"Oryon has SME, an outer-product unit shared by each cluster of six cores. The renderer does not use it, because for pixel shading one shared unit lost to NEON on all six cores. Dense matrix products are what it is for.",
		plainTable("The matrix product, 10-pass tick of one 16 x 24 banner on one Oryon Prime core", []string{"Kernel", "Instruction", "Shape per step", "Time", "Used on"}, [][]string{
			{"SME", "FMOPA ZA.S, Zn.H, Zm.H (FP16 in, FP32 sum)", "32 vertices x 32 channels x 2 inputs per four instructions", "1.18 ms", "Oryon"},
			{"FP16 NEON", "FMLA .8H by element", "16 vertices x 12 channels, 24 accumulators", "3.38 ms", "N1X, and any core without 512-bit SME"},
		}),
		para("The weight file stores its half floats in the pairs FMOPA wants, so nothing is repacked. Both kernels follow a C reference (used only for testing) to within 1 cm after 40 ticks. The motion is chaotic, so the last digits always part."),
	)
}

func clothScheduleSection(ctx context.Context) h.Node {
	return section(ctx, "schedule", "A Tick Nobody Waits For",
		"Solving inside the frame would put a barrier in front of the renderer. Instead the main thread only writes down which ticks the next frame will need.",
		plainTable("From one frame to the next", []string{"When", "Who", "What happens"}, [][]string{
			{"Start of a frame", "Main thread", "Takes the last two ticks of each banner, builds the meshes (one work item per banner), then lists the ticks the next frame needs, at most 4 per banner."},
			{"While the frame is drawn", "Workers", "Without a pause between frames, a worker on its way into a render phase picks up a waiting tick: at most one per cluster, because a cluster has one SME unit."},
			{"After the picture is out", "Workers", "With a display clock and a long enough pause (Oryon), the ticks wait until here, so they take no core from the shading: a 720p frame at 60 Hz is ready 12 to 15% sooner. The engine times each pause to decide."},
			{"Start of the next frame", "Main thread", "Normally the list is long done. If not, the main thread helps and waits."},
		}),
		para("The renderer draws a position between the last two ticks, so motion stays smooth at any frame rate. A banner that is out of sight and moving slowly gets no tick at all (Oryon). A banner gets 10 passes while anything on it moves faster than 1 m/s and 6 while it hangs quietly: 6 move as smoothly as 10, 4 come apart. Skipping work that nobody sees or needs took 0.3% off a still 720p frame and 5.4% off a moving one on Oryon (0.7% and 6.9% at 4K). Giving the banners a core of their own was tried and dropped: 7% to 11% slower still, 28% moving."),
	)
}

func clothMeshSection(ctx context.Context) h.Node {
	return section(ctx, "mesh", "From 384 Points to Fabric",
		"The solver grid is coarse, about 9 cm between vertices on the velvet. What is drawn is a smoothed surface with two sides and a fabric shader.",
		para("Cubic B-spline subdivision turns 16 x 24 into 31 x 47 vertices. Front and back are 2.4 mm apart and carry real motion vectors, so anti-aliasing and motion blur treat cloth like everything else. Normals of the folds are drawn twice as steep as they are: the light of the hall is soft and shallow folds vanished in it. The shader adds a pile that catches grazing light, strong on velvet and weak on silk, and lets light from the other side through the weave, more for thin silk than for wool."),
		picture("images/cloth_weave.jpg",
			"Close view of the blue silk banner: the woven pattern of the cloth over white chevrons and a dark centre stripe, bent by a fold",
			"The silk close up: weave, print and the fold down the middle. Cut out of a 3840 x 2160 frame.", 1920, 1080),
		picture("images/cloth_backlight.jpg",
			"Two views of the silk banner from behind, its number mirrored: dim blue on the left, brightly glowing on the right while a fireball burns on the other side",
			"Seen from behind, before and during a blast on the other side. The light comes through the weave and the print shows mirrored.", 1920, 1080),
		plainTable("The banners and their fabrics (scripts/cloth_assets.py)", []string{"Fabric", "Banners", "Area density", "Bending", "Response to the draught"}, [][]string{
			{"Silk", "1", "0.11 kg/m2", "0.4e-4 J", "1.75"},
			{"Linen", "1", "0.17 kg/m2", "0.85e-4 J", "1.45"},
			{"Velvet", "3", "0.22 kg/m2", "1.05e-4 J", "1.25"},
			{"Brocade", "1", "0.25 kg/m2", "1.55e-4 J", "1.10"},
			{"Wool", "1", "0.26 kg/m2", "1.80e-4 J", "1.05"},
		}),
	)
}

func clothBulletSection(ctx context.Context) h.Node {
	return section(ctx, "bullets", "Bullets and Blasts",
		"cloth.shoot intersects the path of a bullet with the solver grid, writes a hole and leaves an impulse. The bullet carries on through.",
		picture("images/cloth_bullet.jpg",
			"Three views of a red velvet banner with a gold star: untouched, then creased and dented with one black hole just after a shot, then hanging again with several holes",
			"Before a shot, four frames after it, and hanging again after six more shots. Not every hole falls inside the crop.", 1920, 640),
		para("A banner keeps 16 holes and the oldest is replaced. A hole is drawn per pixel from its place in the texture, so it stays on the same thread however the cloth moves: solid to a radius of 8.5 mm and frayed to 1.4 times that. The push reaches 35 cm around the hit at 5.0 to 9.5 m/s before the speed cap, and lint in the colour of the banner flies off. Blasts push the same way over a wider ball, the draught in the hall comes and goes, and a passer-by drags the air along."),
		picture("images/cloth_blast.jpg",
			"A gas cylinder exploding on a table with sparks and fire while the blue silk banner above it is flung up almost flat under the ceiling",
			"A gas bottle goes off under the silk.", 1920, 1080),
		para("A known gap: a shot at a banner that is still swinging has left two holes or none for one round (seen three times in about 45 shots). The likely cause, not confirmed, is that the path is tested piece by piece against a cloth that moves in between. Seven shots at one banner leave 8 to 10 holes."),
	)
}

func clothLimitsSection(ctx context.Context) h.Node {
	return section(ctx, "limits", "Why It Needs Two Limits",
		"A test put a gas bottle right under a hem. The solver reached 6,486 m/s and never came back.",
		para("A tick can straighten out about 8 cm, and a close blast moved neighbouring vertices further apart than that. The network was asked to repair a mesh it could not repair in one step, and each tick made it worse."),
		plainTable("The two limits", []string{"Limit", "Value", "Evidence"}, [][]string{
			{"Speed cap", "5 m/s", "An offline sweep of 18 blasts broke 7 times at 8 m/s and never at 6 or below."},
			{"Tether to the rod", "1.05 x the thread length", "No vertex gets further from the rod than its thread allows. It also cured a visible flaw: the top rows used to stretch by 19% under their own weight."},
		}),
	)
}

func clothCostSection(ctx context.Context) h.Node {
	return section(ctx, "cost", "What It Costs",
		"Timers around each phase showed that drawing the banners cost almost nothing. The solver was taking workers away from the shading phase.",
		para("Cutting a quiet banner from 10 passes to 6 brought the cost of all seven from 2.3 ms to about 1.5 ms of a 1080p frame on Oryon. That was measured when the banners went in; the renderer has since become much faster and the sum was not measured again. The later change to skip hidden banners is the percentage above."),
		para("The N1X Windows ARM64 build runs the FP16 NEON solver in a single-pass 32v x 6c kernel with hidden-banner culling (+2.67% 720p, bit-exact) on background cores while the primary cluster shades. Verified live on N1X silicon across all 7 banners, bullet holes, and blasts (devlog §72)."),
	)
}

func clothLooserSection(ctx context.Context) h.Node {
	return section(ctx, "looser", "Looser Banners",
		"The banners looked too stiff. Their constants sit in a header per banner, so they were changed in the running game and the movement measured frame by frame with a fixed time step.",
		plainTable("One shot at the middle of the cloth, before and after", []string{"Measure", "Before", "Now"}, [][]string{
			{"Velvet, furthest point", "7 cm after 1.9 s", "24 cm after 0.6 s"},
			{"Velvet, share of the cloth that moves more than 3 cm", "29%", "79%"},
			{"Velvet, fastest point", "1.0 m/s", "2.5 m/s"},
			{"Silk, furthest point (draught included)", "11 cm", "19 cm"},
			{"Walking past the silk, mean movement", "12 cm", "23 cm"},
			{"Hanging in the draught, mean speed", "0.06 m/s", "0.10 m/s"},
		}),
		para("It was not the stiffness. A third of the bending stiffness alone took the velvet from 7 to 9 cm. The punch of a bullet died within a tick or two: it reached 22 cm around the hole, two or three vertices of the grid, and the cloth around them swallowed it. The push now reaches 35 cm, which alone doubles the speed the velvet gets. Damping went from 2.4 to 0.9 per second, bending was halved, the push of a shot raised, a passer-by drags more, and the draught has short gusts on top."),
		para("Not taken: a 50 cm push with a damping of 0.6 swings heavy velvet by 49 cm, and a stronger draught carries the silk almost a metre when somebody walks past. Neither looks like a pistol range. The cost of the change cannot be measured at 720p (-1.0% still, +0.1% moving)."),
	)
}

func clothSourceSection(ctx context.Context) h.Node {
	return section(ctx, "source", "Where It Comes From",
		"The solver idea, the network and its weights come from the NeDO compute shader in dungeonflux (crates/df-battlefield/src/cloth_sim.wgsl), which in turn follows zhojyu/nedo. NEON-3D ports it to machine code and adds the scheduling, the mesh, the fabric shading, the holes and the limits.",
		para("The code is in scripts/emit_cloth.py, the fabrics in scripts/cloth_assets.py, the game's calls (cloth.shoot, cloth.push, cloth.wind, cloth.mend) in scripts/range_game.lua. The banners and their limits are covered by the banners scenario in tests/range. The screenshots were taken with half shading switched off (--no-half)."),
	)
}
