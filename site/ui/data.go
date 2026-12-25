package ui

import (
	"context"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// PrecedenceRow captures one optimization milestone in causal dependency order
// (Tier T0 -> T4) rather than wall-clock timestamps.
type PrecedenceRow struct {
	ID           string
	Tier         string
	Order        int
	Stage        string
	Subsystem    string
	Prerequisites string
	Unlocks      string
	BeforeAfter  string
	Speedup      string
	BinaryKB     string
	Summary      string
}

var precedenceRows = []PrecedenceRow{
	{
		ID:            "N0",
		Tier:          "T0 · Foundation",
		Order:         1,
		Stage:         "Bare-Metal ELF64 + Zero Prove",
		Subsystem:     "Core / ISA",
		Prerequisites: "None (Root)",
		Unlocks:       "N1, N2, N3, N6, N7, N8",
		BeforeAfter:   "0 -> 614 B smoke ELF (no C/LLVM/libc)",
		Speedup:       "Zero toolchain",
		BinaryKB:      "0.6 KiB",
		Summary:       "Direct AArch64 machine-code emission via zerolang + formal verification via zero prove; direct Linux syscalls + Wayland wl_shm client.",
	},
	{
		ID:            "N1",
		Tier:          "T0 · Foundation",
		Order:         2,
		Stage:         "18-Core Affinity & Single-Word Barrier",
		Subsystem:     "Concurrency",
		Prerequisites: "N0",
		Unlocks:       "N2, N6",
		BeforeAfter:   "Preemption deadlocks -> 0/93 hangs (64-bit ticket)",
		Speedup:       "11.6x scaling",
		BinaryKB:      "34.2 KiB",
		Summary:       "Cluster-aware affinity (Prime C1/C2 + Perf C0) and a single atomic 64-bit (epoch|phase|total) work-stealing ticket barrier immune to phase skew.",
	},
	{
		ID:            "N2",
		Tier:          "T1 · Silicon & TBDR",
		Order:         3,
		Stage:         "64x64 TBDR V-Buffer & Split Shadow Pass",
		Subsystem:     "Raster / TBDR",
		Prerequisites: "N0, N1",
		Unlocks:       "N4, N5, N8, N10",
		BeforeAfter:   "Monolithic -> 10-phase tiled deferred pipeline",
		Speedup:       "4.8x overdraw cut",
		BinaryKB:      "48.6 KiB",
		Summary:       "Decouples rasterization from PBR shading via compact 64x64 V-Buffer tiles, batched per-worker binlists, and 64-band branchless shadow maps.",
	},
	{
		ID:            "N3",
		Tier:          "T1 · Silicon & TBDR",
		Order:         4,
		Stage:         "Oryon ISA Matrix & FPCR.AH=1",
		Subsystem:     "Core / ISA",
		Prerequisites: "N0",
		Unlocks:       "N4, N5, N11, N12",
		BeforeAfter:   "16.9-bit rcp / branchy HDRI -> 22.5-bit + FCSEL",
		Speedup:       "1.25x + SME dropped",
		BinaryKB:      "54.1 KiB",
		Summary:       "Measured Oryon microarchitecture: dropped cluster-shared SME (6x slower at scale than 18-core NEON), enabled FPCR.AH=1 RPRES, made octant HDRI branchless.",
	},
	{
		ID:            "N4",
		Tier:          "T2 · Shading & Slabs",
		Order:         5,
		Stage:         "4-Wide SoA PBR + 16-Slot L1d Tri-Cache",
		Subsystem:     "Shading / NEON",
		Prerequisites: "N2, N3",
		Unlocks:       "N9, N13",
		BeforeAfter:   "Ferrari 8.68 -> 3.45 ms | Ultra 4.30 -> 3.06 ms",
		Speedup:       "2.52x Ferrari",
		BinaryKB:      "68.4 KiB",
		Summary:       "Unified 4-wide NEON SoA shader for all materials (lx=0..3) with plane-equation caching in a 16-slot L1d triangle cache (75.1% hit rate) and 4-load CAS.",
	},
	{
		ID:            "N5",
		Tier:          "T2 · Shading & Slabs",
		Order:         6,
		Stage:         "Baked 256 KiB Floor LUT + Shadow Mask",
		Subsystem:     "Caching",
		Prerequisites: "N2, N3",
		Unlocks:       "N9",
		BeforeAfter:   "Full PBR per floor px -> 1 table load on 88% quads",
		Speedup:       "1.71x floor pass",
		BinaryKB:      "71.0 KiB",
		Summary:       "Pre-bakes unshadowed PBR floor albedo/normal/IBL into a 256 KiB Morton LUT gated by a 64x64 dilated shadow occupancy bitmask.",
	},
	{
		ID:            "N6",
		Tier:          "T2 · Shading & Slabs",
		Order:         7,
		Stage:         "SoA ECS + 64B Physics Body Slab",
		Subsystem:     "Physics / ECS",
		Prerequisites: "N0, N1",
		Unlocks:       "N10",
		BeforeAfter:   "AoS scatter -> 64B cache-line aligned SoA slab",
		Speedup:       "Zero-copy layout",
		BinaryKB:      "76.8 KiB",
		Summary:       "Cache-line-aligned Jolt-style rigid-body ECS slab with compact 16B broadphase AABBs shared directly between physics and renderer.",
	},
	{
		ID:            "N7",
		Tier:          "T2 · Shading & Slabs",
		Order:         8,
		Stage:         "NLUA v2 Optimizing Bytecode Compiler",
		Subsystem:     "Lua JIT",
		Prerequisites: "N0",
		Unlocks:       "N11",
		BeforeAfter:   "115 -> 54 VM insns | 95.3 -> 77.6 us/frame",
		Speedup:       "1.23x VM + IR",
		BinaryKB:      "81.2 KiB",
		Summary:       "Eliminates redundant register copies, folds constants, and fuses multiply-add / array-indexing bytecode ops to prepare straight-line SSA-like IR for JIT.",
	},
	{
		ID:            "N8",
		Tier:          "T2 · Shading & Slabs",
		Order:         9,
		Stage:         "64B Column-Major Skeletal Bone Slab",
		Subsystem:     "Animation",
		Prerequisites: "N0, N2",
		Unlocks:       "N12",
		BeforeAfter:   "Row-major transpose/vert -> 48B col-major + pad",
		Speedup:       "1.35x skinning",
		BinaryKB:      "84.5 KiB",
		Summary:       "Pre-transposes 3x4 affine bone matrices into 64B cache-line-aligned column-major blocks with zero-copy ping-pong vertex buffers.",
	},
	{
		ID:            "N9",
		Tier:          "T3 · Fusion & Carmack",
		Order:         10,
		Stage:         "Decoupled 8px Shading, 2.5D Z-Bands & 3-Barrier Fusion",
		Subsystem:     "Caching",
		Prerequisites: "N4, N5",
		Unlocks:       "N13, N14",
		BeforeAfter:   "720p Ultra 322 -> 501 FPS (1.99 ms/frame)",
		Speedup:       "1.56x full frame",
		BinaryKB:      "89.4 KiB",
		Summary:       "8-bit 2.5D depth-band tiled light culling, decoupled 8px horizontal shading, 2x2 GTAO/Bloom LUTs, and fused Phase 5/7/9 post-processing removing 5 barriers.",
	},
	{
		ID:            "N10",
		Tier:          "T3 · Fusion & Carmack",
		Order:         11,
		Stage:         "46x NEON Jolt Physics & Shared Gfx<->Phys Frustum Cull",
		Subsystem:     "Physics / ECS",
		Prerequisites: "N6, N2",
		Unlocks:       "N14",
		BeforeAfter:   "Chaos 410 -> 8.9 us | Settled 350 -> 4.9 us",
		Speedup:       "46.0x / 71.3x",
		BinaryKB:      "92.1 KiB",
		Summary:       "4-wide NEON contact constraints, velocity-threshold body sleeping, and zero-copy shared AABB frustum culling cutting P1/P2 vertex work by 1.32x.",
	},
	{
		ID:            "N11",
		Tier:          "T3 · Fusion & Carmack",
		Order:         12,
		Stage:         "24-Reg Zero-Spill AArch64 Lua JIT",
		Subsystem:     "Lua JIT",
		Prerequisites: "N7, N3",
		Unlocks:       "N14",
		BeforeAfter:   "95.3 -> 2.50 us (640 particles + 32 calls)",
		Speedup:       "39.0x Lua",
		BinaryKB:      "94.3 KiB",
		Summary:       "1.1 KiB pure-zerolang AArch64 native JIT keeping 24 live FP vars in s8..s31 with pinned x24 array base and DC CVAU/IC IVAU cache maintenance (3.08 ns/particle).",
	},
	{
		ID:            "N12",
		Tier:          "T3 · Fusion & Carmack",
		Order:         13,
		Stage:         "Fused 4-Wide NEON Skinning + 1-Bone Fast Path",
		Subsystem:     "Animation",
		Prerequisites: "N8, N3",
		Unlocks:       "N14",
		BeforeAfter:   "Soldier P1 1.64x faster | 720p Ultra 510 -> 527 FPS",
		Speedup:       "1.64x P1 skin",
		BinaryKB:      "96.2 KiB",
		Summary:       "Fuses 4-wide NEON matrix-vector skinning with exact pose caching, cmp w5,#255 1-bone rigid skip (67% of pistol mesh), and 8-insn NEON shadow transforms.",
	},
	{
		ID:            "N13",
		Tier:          "T4 · Triple-A Polish",
		Order:         14,
		Stage:         "3D Sutherland-Hodgman Near-Plane Clipping",
		Subsystem:     "Visuals",
		Prerequisites: "N4, N9",
		Unlocks:       "N14",
		BeforeAfter:   "Wrap-around wall skew -> exact z_near=0.08 clip",
		Speedup:       "Zero artifacts",
		BinaryKB:      "97.4 KiB",
		Summary:       "Exact 3D near-plane triangle clipping (1->1 or 1->2 split) preserving world position, normals, UVs, and tangents at extreme close camera angles.",
	},
	{
		ID:            "N14",
		Tier:          "T4 · Triple-A Polish",
		Order:         15,
		Stage:         "Sub-Texel 4x4 NEON PCF + Indoor Warehouse IBL",
		Subsystem:     "Visuals",
		Prerequisites: "N9, N10, N11, N12, N13",
		Unlocks:       "N15 (Flamegraph + Dual-Silicon)",
		BeforeAfter:   "Stair-step shadows -> smooth penumbra @ 462 FPS",
		Speedup:       "AAA @ 462 FPS",
		BinaryKB:      "95.7 KiB",
		Summary:       "Endpoint-verified bilinear 4x4 NEON PCF shadows, indoor overhead industrial bay frustum, interior warehouse IBL, and full-screen interior point-light tiles.",
	},
	{
		ID:            "N15",
		Tier:          "T4 · Triple-A Polish",
		Order:         16,
		Stage:         "PMU Flamegraph Pass + Dual-Silicon Meta-Emitter",
		Subsystem:     "Shading / NEON",
		Prerequisites: "N14",
		Unlocks:       "Production Dual-Silicon Release",
		BeforeAfter:   "Oryon 462->506-515 FPS (68-72 4K) · N1X 239->362 FPS (62 4K)",
		Speedup:       "3.04x 4K GTAO",
		BinaryKB:      "96.5 KiB",
		Summary:       "L2-hot FP16 half-res depth pyramid (3.04x 4K GTAO), always-fused Bloom0, same-texel 4x4 PCF, separable TAA min/max, linear VFADD raster, and parameterized --target oryon|n1x emission.",
	},
}

// buildPrecedenceNodes constructs the 15-node Causal Precedence DAG laid out
// strictly by dependency tier (left-to-right), never by calendar date.
func buildPrecedenceNodes() []widgets.EditorNode {
	node := func(id, title, subtitle string, x, y int, hasIn, hasOut bool, row PrecedenceRow) widgets.EditorNode {
		var ins, outs []widgets.NodePort
		if hasIn {
			ins = []widgets.NodePort{{ID: "in", Label: kit.Lit("Requires"), Type: "dep", Direction: widgets.PortInput, Multiple: true}}
		}
		if hasOut {
			outs = []widgets.NodePort{{ID: "out", Label: kit.Lit("Unlocks"), Type: "dep", Direction: widgets.PortOutput, Multiple: true}}
		}
		r := row
		return widgets.EditorNode{
			ID:      id,
			Label:   kit.Lit(title),
			Detail:  kit.Lit(subtitle),
			X:       x,
			Y:       y,
			Inputs:  ins,
			Outputs: outs,
			Details: func(ctx context.Context) h.Node {
				return widgets.Stack(ctx, widgets.StackOpts{
					Gap: widgets.GapSM,
					Items: []func(context.Context) h.Node{
						func(ctx context.Context) h.Node {
							return widgets.Stack(ctx, widgets.StackOpts{
								Row:  true,
								Wrap: true,
								Gap:  widgets.GapXS,
								Items: []func(context.Context) h.Node{
									func(ctx context.Context) h.Node {
										return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Tier), Tone: widgets.ToneInfo})
									},
									func(ctx context.Context) h.Node {
										return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Subsystem), Tone: widgets.ToneNeutral})
									},
									func(ctx context.Context) h.Node {
										return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit(r.Speedup), Tone: widgets.ToneSuccess})
									},
									func(ctx context.Context) h.Node {
										return widgets.Badge(ctx, widgets.BadgeOpts{Label: kit.Lit("ELF: " + r.BinaryKB), Tone: widgets.ToneWarning})
									},
								},
							})
						},
						func(_ context.Context) h.Node {
							return h.P(h.T(r.Summary))
						},
						func(_ context.Context) h.Node {
							return h.P(
								h.Strong(h.T("Measured Delta: ")),
								h.T(r.BeforeAfter),
							)
						},
						func(_ context.Context) h.Node {
							return h.P(
								h.Strong(h.T("Prerequisites: ")),
								h.T(r.Prerequisites+"  |  "),
								h.Strong(h.T("Unlocks: ")),
								h.T(r.Unlocks),
							)
						},
					},
				})
			},
		}
	}

	byID := map[string]PrecedenceRow{}
	for _, r := range precedenceRows {
		byID[r.ID] = r
	}

	return []widgets.EditorNode{
		// Tier 0 (Column X = 1)
		node("N0", "T0 · ELF64 + Zero Prove", "0.6 KiB bare-metal root", 1, 2, false, true, byID["N0"]),
		node("N1", "T0 · 18-Core Ticket Barrier", "0/93 deadlocks · 11.6x", 1, 4, true, true, byID["N1"]),

		// Tier 1 (Column X = 2)
		node("N2", "T1 · 64x64 TBDR V-Buffer", "10-phase split pipeline", 2, 2, true, true, byID["N2"]),
		node("N3", "T1 · Oryon ISA + FPCR.AH", "Drop SME · 22.5-bit rcp", 2, 4, true, true, byID["N3"]),

		// Tier 2 (Column X = 3)
		node("N4", "T2 · 4-Wide SoA + Tri-Cache", "2.52x Ferrari · 75% hit", 3, 1, true, true, byID["N4"]),
		node("N5", "T2 · Baked 256K Floor LUT", "88% floor fast-path", 3, 2, true, true, byID["N5"]),
		node("N6", "T2 · SoA ECS + 64B Slab", "Zero-copy rigid bodies", 3, 3, true, true, byID["N6"]),
		node("N7", "T2 · NLUA v2 Optimizer", "115 -> 54 VM insns", 3, 4, true, true, byID["N7"]),
		node("N8", "T2 · 64B Col-Major Bones", "Pre-transposed 3x4", 3, 5, true, true, byID["N8"]),

		// Tier 3 (Column X = 4)
		node("N9", "T3 · 8px Shade + Z-Bands", "501 FPS · 3-barrier post", 4, 1, true, true, byID["N9"]),
		node("N10", "T3 · 46x NEON Jolt + Cull", "71.3x sleep · 1.32x P1", 4, 3, true, true, byID["N10"]),
		node("N11", "T3 · 24-Reg Lua JIT", "39.0x · 3.08 ns/part", 4, 4, true, true, byID["N11"]),
		node("N12", "T3 · 4-Wide NEON Skinning", "1.64x P1 · 527 FPS", 4, 5, true, true, byID["N12"]),

		// Tier 4 (Column X = 5)
		node("N13", "T4 · 3D Near-Plane Clip", "z_near=0.08 · zero skew", 5, 1, true, true, byID["N13"]),
		node("N14", "T4 · 4x4 PCF + Indoor IBL", "95.7 KiB AAA @ 462 FPS", 5, 3, true, true, byID["N14"]),
		node("N15", "T4 · Flamegraph + Dual-Silicon", "Oryon 506/68 · N1X 362/62", 5, 5, true, false, byID["N15"]),
	}
}

var precedenceEdges = []widgets.EditorEdge{
	{ID: "e01", FromNode: "N0", FromPort: "out", ToNode: "N1", ToPort: "in"},
	{ID: "e02", FromNode: "N0", FromPort: "out", ToNode: "N2", ToPort: "in"},
	{ID: "e03", FromNode: "N0", FromPort: "out", ToNode: "N3", ToPort: "in"},
	{ID: "e12", FromNode: "N1", FromPort: "out", ToNode: "N2", ToPort: "in"},
	{ID: "e16", FromNode: "N1", FromPort: "out", ToNode: "N6", ToPort: "in"},
	{ID: "e24", FromNode: "N2", FromPort: "out", ToNode: "N4", ToPort: "in"},
	{ID: "e25", FromNode: "N2", FromPort: "out", ToNode: "N5", ToPort: "in"},
	{ID: "e28", FromNode: "N2", FromPort: "out", ToNode: "N8", ToPort: "in"},
	{ID: "e34", FromNode: "N3", FromPort: "out", ToNode: "N4", ToPort: "in"},
	{ID: "e35", FromNode: "N3", FromPort: "out", ToNode: "N5", ToPort: "in"},
	{ID: "e311", FromNode: "N3", FromPort: "out", ToNode: "N11", ToPort: "in"},
	{ID: "e312", FromNode: "N3", FromPort: "out", ToNode: "N12", ToPort: "in"},
	{ID: "e49", FromNode: "N4", FromPort: "out", ToNode: "N9", ToPort: "in"},
	{ID: "e59", FromNode: "N5", FromPort: "out", ToNode: "N9", ToPort: "in"},
	{ID: "e610", FromNode: "N6", FromPort: "out", ToNode: "N10", ToPort: "in"},
	{ID: "e210", FromNode: "N2", FromPort: "out", ToNode: "N10", ToPort: "in"},
	{ID: "e711", FromNode: "N7", FromPort: "out", ToNode: "N11", ToPort: "in"},
	{ID: "e812", FromNode: "N8", FromPort: "out", ToNode: "N12", ToPort: "in"},
	{ID: "e913", FromNode: "N9", FromPort: "out", ToNode: "N13", ToPort: "in"},
	{ID: "e914", FromNode: "N9", FromPort: "out", ToNode: "N14", ToPort: "in"},
	{ID: "e1014", FromNode: "N10", FromPort: "out", ToNode: "N14", ToPort: "in"},
	{ID: "e1114", FromNode: "N11", FromPort: "out", ToNode: "N14", ToPort: "in"},
	{ID: "e1214", FromNode: "N12", FromPort: "out", ToNode: "N14", ToPort: "in"},
	{ID: "e1314", FromNode: "N13", FromPort: "out", ToNode: "N14", ToPort: "in"},
	{ID: "e1415", FromNode: "N14", FromPort: "out", ToNode: "N15", ToPort: "in"},
}

// Chart 1: 720p Full --fx-ultra FPS progression across causal precedence stages.
var stageLabels = []string{
	"P0 Scalar",
	"P1 TBDR",
	"P2 TAA/AO",
	"P3 4W SoA",
	"P4 TriCache",
	"P5 Z-Band",
	"P6 3-Barr",
	"P7 8px",
	"P8 Jolt",
	"P9 LuaJIT",
	"P10 AAA",
	"P11 PMU",
}

var ultraFPSSeries = []charts.Series{
	{
		Key:  "fps",
		Name: kit.Lit("720p --fx-ultra FPS (17T Oryon)"),
		Slot: 1,
		Points: []charts.Point{
			{X: 0, Y: 32},
			{X: 1, Y: 144},
			{X: 2, Y: 233},
			{X: 3, Y: 327},
			{X: 4, Y: 368},
			{X: 5, Y: 393},
			{X: 6, Y: 446},
			{X: 7, Y: 501},
			{X: 8, Y: 510},
			{X: 9, Y: 527},
			{X: 10, Y: 462},
			{X: 11, Y: 506},
		},
	},
}

// Chart 2: Cross-Silicon Resolution Scaling from 360p to Native 4K (previous range scene, commit 8dd4859).
var resLabels = kit.Lits("360p", "720p", "900p", "1080p", "1440p", "4K UHD")

var resBarValues = []charts.Values{
	{
		Key:    "oryon",
		Name:   kit.Lit("Qualcomm Oryon 18-Core (Linux -j 17, 98,768 B)"),
		Slot:   1,
		Values: []float64{1038, 506, 339, 249, 148, 68},
	},
	{
		Key:    "n1x",
		Name:   kit.Lit("NVIDIA RTX Spark N1X 20-Core (Win11 -j 20, 98,640 B)"),
		Slot:   2,
		Values: []float64{862, 362, 244, 193, 126, 62},
	},
}

// Chart 3: Subsystem Breakthrough Speedup Multipliers (horizontal bar).
var speedupLabels = kit.Lits(
	"Jolt Physics (Settled Sleep)",
	"Jolt Physics (Chaos 120 Bodies)",
	"AArch64 Lua JIT (640 Particles)",
	"Ferrari 458 (4-Wide SoA PBR)",
	"Camera-Moving --fx-ultra",
	"Skeletal Skinning Phase 1",
)

var speedupBarValues = []charts.Values{
	{
		Key:    "mult",
		Name:   kit.Lit("Measured Speedup (x)"),
		Slot:   3,
		Values: []float64{71.3, 46.0, 39.0, 2.52, 1.97, 1.64},
	},
}

// Shooting range rebuild, oldest first, all captured from the same spot; then the finished demo in action.
var progressImages = []widgets.GalleryImage{
	{
		Src:     "images/range_progress_0.jpg",
		Alt:     kit.Lit("First version of the shooting range: two benches, a few bottles and cans, dark blue walls"),
		Caption: kit.Lit("1 · Where it started: the first range, flat light and repeating textures"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_1.jpg",
		Alt:     kit.Lit("Range rebuilt with a new layout and moving targets, still dark and flat"),
		Caption: kit.Lit("2 · New layout: stalls, rail targets, hanging gongs, wheel, bullseye and plate rack"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_2.jpg",
		Alt:     kit.Lit("Range with conveyor, drums, stacked crates and cleaner surfaces"),
		Caption: kit.Lit("3 · Conveyor, new props and first material pass, new score and ammo display"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_3.jpg",
		Alt:     kit.Lit("Range with light shafts under the ceiling strips and detailed bolts and planks"),
		Caption: kit.Lit("4 · Volumetric lamps, self-shadowing, stronger anti-aliasing, normal and parallax maps"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_4.jpg",
		Alt:     kit.Lit("Range with much sharper planks, floor and labels"),
		Caption: kit.Lit("5 · Photoscanned surfaces in a streamed 8K virtual texture, anisotropic filtering"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_5.jpg",
		Alt:     kit.Lit("Range with room reflections in floor, steel and bottles"),
		Caption: kit.Lit("6 · HDR probe of the room itself: polished floor, refracting glass"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_6.jpg",
		Alt:     kit.Lit("Finished range seen from the firing line"),
		Caption: kit.Lit("7 · Current version: 85-degree lens, longer hall"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_shockwave.jpg",
		Alt:     kit.Lit("Fireball on the right table with a refracting blast wave crossing the ceiling"),
		Caption: kit.Lit("Exploding propane: the shock front bends the room as it travels"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/range_ads.jpg",
		Alt:     kit.Lit("Pistol sights in focus on a far target, foreground softly blurred"),
		Caption: kit.Lit("Aiming down the sights, with depth of field"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/range_conveyor.jpg",
		Alt:     kit.Lit("Conveyor belt with bottles, cans and cartons"),
		Caption: kit.Lit("The conveyor carries real physics bodies and feeds them back"),
		Width:   1920,
		Height:  1080,
	},
}

// Showcase Gallery Images (relative paths so GitHub Pages /<repo>/ resolves cleanly).
var galleryImages = []widgets.GalleryImage{
	{
		Src:     "images/shoothouse_hero.png",
		Alt:     kit.Lit("Shooting range seen from the firing line: pistol, two benches with bottles and cans, hanging targets, light shafts"),
		Caption: kit.Lit("Shooting Range (1920x1080 --fx-ultra) · Photoscanned PBR, 8K virtual texture, volumetric lamps, HDR probe & skeletal viewmodel"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/shoothouse_muzzle_flash.png",
		Alt:     kit.Lit("Live dynamic HDR muzzle flash illuminating the Shoothouse bay with active Jolt rigid-body physics and Lua score HUD"),
		Caption: kit.Lit("HDR Muzzle Flash (1920x1080) · Different on every shot, lights benches and steel; the spent case is a physics body"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/shoothouse_360_interior.png",
		Alt:     kit.Lit("View back from the far end of the shooting range past the target backs and the wheel"),
		Caption: kit.Lit("The Far End of the Hall, Looking Back (1280x720) · Target backs, wheel and light shafts under every strip"),
		Width:   1280,
		Height:  720,
	},
	{
		Src:     "images/ferrari_458_ultra.png",
		Alt:     kit.Lit("High-poly Ferrari 458 Italia rendered on CPU with clearcoat PBR paint, specular HDRI reflections, and soft shadows"),
		Caption: kit.Lit("Ferrari 458 Italia High-Poly PBR (1920x1080 --fx-ultra) · 2.52x speedup via unified 4-wide SoA NEON shader"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/soldier_skeletal_ultra.png",
		Alt:     kit.Lit("Rigged Vanguard Soldier with skeletal animation, tangent-space normal mapping, and soft floor shadow"),
		Caption: kit.Lit("Vanguard Soldier Skeletal Skinning (1280x720 --fx-ultra) · 64B column-major bones, 4-wide NEON skinning (84.24 dB PSNR)"),
		Width:   1280,
		Height:  720,
	},
	{
		Src:     "images/camaro_fleet_10.png",
		Alt:     kit.Lit("Fleet of ten Camaro 3D vehicles rendered simultaneously with instanced transforms and full shadows"),
		Caption: kit.Lit("10-Vehicle Camaro Fleet (1280x720) · Instanced multi-object TBDR binning & batched shadow rasterization"),
		Width:   1280,
		Height:  720,
	},
}

var pipelineFlowSteps = []widgets.FlowStep{
	{Kind: widgets.FlowStart, Label: kit.Lit("P0 · Lua JIT + Jolt Physics + Skeletal Skin"), Detail: kit.Lit("2.50 us native AArch64 Lua JIT + 4.9-8.9 us NEON Jolt solver + 64B col-major bone skinning")},
	{Kind: widgets.FlowAction, Label: kit.Lit("P1–P2 · Vertex Xform, 3D Near-Clip & Tile Bin"), Detail: kit.Lit("Shared physics AABB frustum cull, Sutherland-Hodgman z_near=0.08 clipping, lock-free 64x64 tile bins")},
	{Kind: widgets.FlowAction, Label: kit.Lit("P3 · 64-Band Branchless Shadow Map"), Detail: kit.Lit("8-insn NEON shadow transform, 64 horizontal bands, 64x64 dilated shadow occupancy bitmask")},
	{Kind: widgets.FlowCondition, Label: kit.Lit("P4 · 4-Wide SoA PBR + 16-Slot Tri-Cache"), Detail: kit.Lit("Baked 256 KiB floor LUT on 88% unshadowed quads; else full Cook-Torrance PBR, 4x4 sub-texel PCF & 2.5D Z-band tiled lights")},
	{Kind: widgets.FlowEnd, Label: kit.Lit("P5–P10 · 3-Barrier Fused TAA + GTAO + Bloom + CAS"), Detail: kit.Lit("Vectorized motion blur, 2x2 GTAO, 5-stage HDR bloom, 4-load CAS sharpening, direct wl_shm Wayland commit")},
}
