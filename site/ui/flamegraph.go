package ui

import (
	"context"
	"fmt"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/css"
	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/ds"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

var (
	flameControlsStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--fw-space-sm)",
		))
	}}
	flameInspectorStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"background: var(--fw-surface-elev); border: 1px solid var(--fw-border); border-radius: var(--fw-radius-md); padding: var(--fw-space-md); display: grid; gap: var(--fw-space-xs)",
		))
	}}
	flameMetricsRowStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"display: flex; flex-wrap: wrap; align-items: center; gap: var(--fw-space-md); font-family: var(--fw-font-mono, monospace); font-size: var(--fw-text-sm)",
		))
	}}
	flameBreadcrumbStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"font-family: var(--fw-font-mono, monospace); font-size: var(--fw-text-xs); color: var(--fw-muted); word-break: break-word",
		))
	}}
	flameLegendStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"display: flex; flex-wrap: wrap; align-items: center; gap: var(--fw-space-md); font-size: var(--fw-text-xs); color: var(--fw-fg-soft)",
		))
	}}
	flameLegendItemStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls(
			"display: inline-flex; align-items: center; gap: 0.4rem",
		))
	}}
	flameBarCursorStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("cursor: pointer"))
	}}
	flameLabelNoSelStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("pointer-events: none; user-select: none"))
	}}
	swatchBase = "display: inline-block; width: 11px; height: 11px; border-radius: 3px; flex-shrink: 0; background: "
	swatchShading = ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(swatchBase + "#d94e1f")) }}
	swatchPostFX  = ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(swatchBase + "#be185d")) }}
	swatchRaster  = ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(swatchBase + "#b45309")) }}
	swatchGeom    = ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(swatchBase + "#059669")) }}
	swatchSync    = ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(swatchBase + "#475569")) }}
	swatchPrime   = ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(swatchBase + "#2563eb")) }}
	swatchPerf    = ds.Lazy{Build: func() css.Sheet { return css.Style(css.Decls(swatchBase + "#0d9488")) }}
	flameTitleStrongStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("color: var(--fw-fg); font-family: var(--fw-font-body, sans-serif); font-size: var(--fw-text-base)"))
	}}
	flamePctTotalStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("color: var(--fw-amber); font-weight: 600"))
	}}
	flamePctParentStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("color: var(--fw-blue); font-weight: 600"))
	}}
	flameSamplesStyle = ds.Lazy{Build: func() css.Sheet {
		return css.Style(css.Decls("color: var(--fw-emerald); font-weight: 600"))
	}}
)

// flameNode represents one hierarchical frame in the real hardware-PMU flamegraph.
type flameNode struct {
	ID       string
	Name     string
	Category string // root, cluster1, cluster2, cluster0, shading, postfx, raster, geom, sync
	Samples  int
	Note     string
	Children []flameNode
}

// flameRect is a laid-out rectangle ready for SVG rendering.
type flameRect struct {
	ID         string
	Name       string
	Path       string
	Category   string
	Fill       string
	Depth      int
	X          float64
	Y          float64
	W          float64
	H          float64
	Samples    int
	Total      int
	ParentSamp int
	Dimmed     bool
	Selected   bool
	Note       string
	FrameMS    float64
}

type flameWorkload struct {
	Key        string
	Label      string
	Summary    string
	Total      int
	FrameMS    float64
	FPS        int
	Merged     flameNode
	ByCluster  flameNode
	PerCPUData []charts.Values
}

var cpu18Labels = kit.Lits(
	"cpu0 (C0)", "cpu1 (C0)", "cpu2 (C0)", "cpu3 (C0)", "cpu4 (C0)", "cpu5 (C0)",
	"cpu6 (C1)", "cpu7 (C1)", "cpu8 (C1)", "cpu9 (C1)", "cpu10 (C1)", "cpu11 (C1)",
	"cpu12 (C2)", "cpu13 (C2)", "cpu14 (C2)", "cpu15 (C2)", "cpu16 (C2)", "cpu17 (C2)",
)

// All numbers below come directly from Linux perf_event_open(PERF_COUNT_HW_CPU_CYCLES)
// across all 18 Qualcomm Oryon cores (lost=0) symbolized against all 1,437 labels in
// src/aarch64/neon3d_m1_obj.hex (steady-state frames after warmup).
var flameWorkloads = map[string]flameWorkload{
	"720p": {
		Key:     "720p",
		Label:   "720p Ultra · 471 FPS · 2.12 ms",
		Summary: "1280x720 --fx-ultra -j 17 · 108,704 steady-state hardware PMU cycle samples (0 lost)",
		Total:   108704,
		FrameMS: 2.12,
		FPS:     471,
		Merged: flameNode{
			ID: "root", Name: "Oryon 18-Core Silicon (17 Active Workers · 720p Ultra · 471 FPS)", Category: "root", Samples: 108704,
			Note: "Full steady-state hardware cycle profile across 12 Prime (4.45 GHz) + 5 active Perf (3.61 GHz) cores; cpu5 reserved for Hyprland/OS. P0 Physics + Lua JIT accounted for just 7 samples (0.006%).",
			Children: []flameNode{
				{
					ID: "p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 64625,
					Note: "59.45% of all silicon cycles: 64x64 L1d-resident TBDR tile shading running 4-wide NEON SoA Cook-Torrance PBR, 2K textures, 6 tiled room lights + muzzle flash, 4x4 bilinear PCF shadows, and 8-wide FP16 ACES.",
					Children: []flameNode{
						{
							ID: "p4_pbr", Name: "4-Wide SoA PBR + 2K Tex", Category: "shading", Samples: 35236,
							Note: "Core 4-wide NEON SoA material evaluation: perspective-correct barycentric interpolation, 2K albedo/ORM/normal sampling, Fresnel/GGX BRDF, and environment reflection.",
							Children: []flameNode{
								{ID: "l_p4q_nobump", Name: "p4q_nobump", Category: "shading", Samples: 3392, Note: "Fast-path normal interpolation & roughness setup for non-bumped surfaces."},
								{ID: "l_p4q_tx_done", Name: "p4q_tx_done", Category: "shading", Samples: 2716, Note: "Post-fetch RGBA8->FP32 channel unpack & sRGB linearization."},
								{ID: "l_p4q_2k_pt", Name: "p4q_2k_pt", Category: "shading", Samples: 2332, Note: "2048x2048 PBR texture address wrapping & L2/DRAM gather."},
								{ID: "l_p4q_env_ok", Name: "p4q_env_ok", Category: "shading", Samples: 2126, Note: "Metallic/roughness IBL specular energy conservation & Fresnel blend."},
								{ID: "l_p4q_fps_view", Name: "p4q_fps_view", Category: "shading", Samples: 1902, Note: "View-vector normalization (FRSQRTE + 1-NR with FPCR.AH=1) & half-vector setup."},
								{ID: "l_p4q_ggx", Name: "p4q_ggx_done", Category: "shading", Samples: 1540, Note: "GGX Trowbridge-Reitz NDF + Smith geometry attenuation."},
								{ID: "l_p4q_pbr_other", Name: "other SoA PBR (ndotl/uv/mv/sun)", Category: "shading", Samples: 21228, Note: "Remaining 4-wide SoA PBR micro-stages: NdotL clamp, bilinear mip blending, sun direct specular, and per-pixel motion vector emission."},
							},
						},
						{
							ID: "p4_lights", Name: "Tiled Lights (6 Room + Muzzle)", Category: "shading", Samples: 10794,
							Note: "2.5D Z-band culled multi-light loop evaluating overhead shoothouse fluorescent tubes and dynamic HDR muzzle flash with inverse-square falloff.",
							Children: []flameNode{
								{ID: "l_dl_nospot", Name: "p4q_dl_nospot", Category: "shading", Samples: 3366, Note: "Omnidirectional point-light diffuse + specular accumulation."},
								{ID: "l_dl_grp", Name: "p4q_dl_grp", Category: "shading", Samples: 2454, Note: "4-light batched NEON distance/attenuation group loop."},
								{ID: "l_dl_l1", Name: "p4q_dl_l1", Category: "shading", Samples: 1652, Note: "Light lane 1 specular lobe evaluation."},
								{ID: "l_dl_l23", Name: "p4q_dl_l2 + l3", Category: "shading", Samples: 2129, Note: "Light lanes 2 & 3 quadratic falloff & visibility blend."},
								{ID: "l_dl_other", Name: "p4q_lights setup", Category: "shading", Samples: 1193, Note: "Per-tile 2.5D light bitmask dispatch & early-out checks."},
							},
						},
						{
							ID: "p4_pcf", Name: "Shadows (4x4 Bilinear PCF)", Category: "shading", Samples: 9237,
							Note: "Hardware-verified sub-texel bilinear 4x4 PCF shadow filtering with normal-offset bias; eliminates stair-stepping on shoothouse walls and floor.",
							Children: []flameNode{
								{ID: "l_pcf_fn", Name: "sample_shadow_pcf", Category: "shading", Samples: 6605, Note: "4-wide NEON 4x4 bilinear shadow-map gather and sub-texel weighting."},
								{ID: "l_p4q_shadow", Name: "p4q_shadow", Category: "shading", Samples: 2632, Note: "World->light-space projection, 64x64 occupancy check, and PCF dispatch."},
							},
						},
						{
							ID: "p4_aces", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 4582,
							Note: "8-wide IEEE FP16 (.8H) ACES filmic tonemapping and HDR RGBA16F/XRGB8888 tile store using Oryon's 32 FP16 FMAs/cycle Prime pipes.",
							Children: []flameNode{
								{ID: "l_p4q8_aces", Name: "p4q8_aces", Category: "shading", Samples: 3326, Note: "8-pixel FP16 fast path (0-NR FRECPE with FPCR.AH=1, 2.02x speedup)."},
								{ID: "l_p4q_aces", Name: "p4q_aces + tail", Category: "shading", Samples: 1256, Note: "4-pixel residual path and linear-to-sRGB gamma pack."},
							},
						},
						{
							ID: "p4_hdri", Name: "IBL / Octant HDRI", Category: "shading", Samples: 2653,
							Note: "Branchless FCSEL octahedral HDRI environment lookup — eliminated a 12% mispredicted R.x sign branch on floor bump noise.",
							Children: []flameNode{
								{ID: "l_p4q_hdri", Name: "p4q_hdri", Category: "shading", Samples: 2653, Note: "Branchless octant fold + 4-wide NEON HDRI bilinear tap."},
							},
						},
						{
							ID: "p4_tc", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 1702,
							Note: "16-slot direct-mapped L1d triangle plane-equation cache (75.1% hit rate) avoiding per-quad edge recomputation and 40+ reloads.",
							Children: []flameNode{
								{ID: "l_p4_oid", Name: "p4_oid_st", Category: "shading", Samples: 1142, Note: "Material/object ID tag dispatch & TBN basis unpack."},
								{ID: "l_p4_tc_fill", Name: "p4_tc_fill + miss", Category: "shading", Samples: 560, Note: "Plane-equation setup (A*x + B*y + C) on triangle-cache miss."},
							},
						},
						{
							ID: "p4_zcull", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 421,
							Note: "Per-tile min/max depth scan building the 2.5D light Z-band bitmask before shading.",
							Children: []flameNode{
								{ID: "l_p4_zscan", Name: "p4_zscan", Category: "shading", Samples: 421, Note: "Vectorized tile depth min/max reduction."},
							},
						},
					},
				},
				{
					ID: "p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 17067,
					Note: "15.70% at 720p (jumps to 29.91% at 4K UHD): 3-barrier fused post-processing stack covering TAA, 180-deg Motion Blur, Tiled GTAO, 5-stage Kawase HDR Bloom, and 8-wide FP16 Grade/CAS/AESE Film Grain.",
					Children: []flameNode{
						{
							ID: "p7_grade", Name: "P7 8W FP16 Grade + CAS + Grain", Category: "postfx", Samples: 8958,
							Note: "Final display pass: 4-load Contrast Adaptive Sharpening, chromatic aberration, bloom composite, 8-wide FP16 color grading, AESE+AESMC film grain PRNG, and STNP Q streaming stores.",
							Children: []flameNode{
								{ID: "l_p7_ca", Name: "p7_ca_done", Category: "postfx", Samples: 4959, Note: "4-load CAS neighborhood sharpen + radial chromatic aberration."},
								{ID: "l_p7_bloom", Name: "p7_bloom_done", Category: "postfx", Samples: 1635, Note: "HDR bloom upsample composite & exposure blend."},
								{ID: "l_p7_grain", Name: "p7_grain_done", Category: "postfx", Samples: 760, Note: "Fused AESE+AESMC crypto film grain PRNG (1.44x faster than Wang hash)."},
								{ID: "l_p7_other", Name: "p7_do_grade + pack", Category: "postfx", Samples: 1604, Note: "FP16 color matrix grade, sRGB pack & STNP Q framebuffer write."},
							},
						},
						{
							ID: "p9_gtao", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 3188,
							Note: "Horizon-based screen-space ambient occlusion sampling the 64x64 tile depth slab directly in L1/L2.",
							Children: []flameNode{
								{ID: "l_p9_tap", Name: "p9_tap", Category: "postfx", Samples: 2719, Note: "Multi-angle horizon elevation taps & FP16 occlusion integrate."},
								{ID: "l_p9_x", Name: "p9_x setup", Category: "postfx", Samples: 469, Note: "2x2 pixel block depth/normal reconstruct."},
							},
						},
						{
							ID: "p10_bloom", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 2978,
							Note: "5-stage RGBA16F Dual-Kawase downsample + tent upsample pyramid (1.63x faster in FP16).",
							Children: []flameNode{
								{ID: "l_p10_s0", Name: "p10_s0_x", Category: "postfx", Samples: 1568, Note: "Half-res bright-pass prefilter & karis threshold."},
								{ID: "l_p10_up", Name: "p10_up_x + dn_x", Category: "postfx", Samples: 1410, Note: "Kawase pyramid downsample & tent upsample stages."},
							},
						},
						{
							ID: "p6_mblur", Name: "P6 Motion Blur", Category: "postfx", Samples: 1411,
							Note: "180-degree shutter-angle velocity-guided motion blur with shared quad offsets (61-67 dB PSNR).",
							Children: []flameNode{
								{ID: "l_p6_q", Name: "p6_q_nz + loop", Category: "postfx", Samples: 1411, Note: "Vectorized multi-tap velocity reconstruction."},
							},
						},
						{
							ID: "p5_taa", Name: "P5 TAA + Fused", Category: "postfx", Samples: 532,
							Note: "Bit-exact 3-instruction UHADD/URHADD.16B temporal resolve + fused GTAO/Bloom0 pre-pass.",
							Children: []flameNode{
								{ID: "l_p5_move", Name: "p5_q_move", Category: "postfx", Samples: 532, Note: "3x3 neighborhood YCoCg clamp & temporal history blend."},
							},
						},
					},
				},
				{
					ID: "sync_bar", Name: "Sync / Ticket Barrier", Category: "sync", Samples: 13013,
					Note: "11.97% at 720p (collapses 4.7x to just 2.55% at 4K UHD!): single-word 64-bit ST_EPOCH job word (phase<<56 | total<<32 | epoch) + CASAL work-stealing on ST_TICKET synchronizing 17 workers across 9 phase transitions per 2.12 ms frame.",
					Children: []flameNode{
						{
							ID: "bar_core", Name: "64-Bit Ticket Barrier", Category: "sync", Samples: 13013,
							Note: "Deadlock-free (0/93 stress hangs) cluster-pinned spin-then-futex phase join.",
							Children: []flameNode{
								{ID: "l_wl_spin", Name: "wl_spin", Category: "sync", Samples: 12126, Note: "Worker tail wait at end of phase (last 1-2 tiles finishing before barrier release)."},
								{ID: "l_dp_wait", Name: "dp_wait", Category: "sync", Samples: 887, Note: "Main thread phase dispatch & completion join."},
							},
						},
					},
				},
				{
					ID: "p4_rast", Name: "P4 · Raster", Category: "raster", Samples: 7007,
					Note: "6.45% of cycles: 4-wide NEON edge-equation V-Buffer rasterizer writing packed (depth, triID) into a 32 KiB L1d-hot 64x64 tile buffer.",
					Children: []flameNode{
						{
							ID: "p4_vrast", Name: "4-Wide NEON V-Buffer Raster", Category: "raster", Samples: 7007,
							Note: "Evaluates 4-pixel spans in parallel with branchless min/max early-Z write.",
							Children: []flameNode{
								{ID: "l_p4_vx", Name: "p4_vx", Category: "raster", Samples: 5766, Note: "Inner 4-pixel horizontal edge-test & Z-buffer compare/store loop."},
								{ID: "l_p4_vny", Name: "p4_vny + tri setup", Category: "raster", Samples: 1241, Note: "Triangle bounding-box clip to 64x64 tile & edge step advance."},
							},
						},
					},
				},
				{
					ID: "p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 6985,
					Note: "6.43% at 720p (drops 5.4x to 1.19% at 4K!): vertex transform + 4W NEON skeletal skinning, 3D near-plane clip + lock-free 64x64 tile binning, and 64-band shadow map rasterization.",
					Children: []flameNode{
						{
							ID: "p2_bin", Name: "P2 Near-Clip + Bin", Category: "geom", Samples: 3224,
							Note: "Sutherland-Hodgman 3D near-plane clipping (z=0.08) + worker-batched lock-free 64x64 tile binning.",
							Children: []flameNode{
								{ID: "l_p2_sh", Name: "p2_sh_vtx + setup", Category: "geom", Samples: 1418, Note: "8-insn NEON shadow vertex projection & camera frustum setup."},
								{ID: "l_p2_bin", Name: "p2_bin_ready + emit", Category: "geom", Samples: 1806, Note: "Tile bounding-box scatter into per-worker batched bins."},
							},
						},
						{
							ID: "p3_smap", Name: "P3 Shadow Map", Category: "geom", Samples: 1947,
							Note: "64 horizontal shadow bands with branchless depth rasterizer + 64x64 dilated occupancy mask.",
							Children: []flameNode{
								{ID: "l_p3_cb", Name: "p3_cb_lp + p3_tri", Category: "geom", Samples: 1947, Note: "Branchless shadow-map span fill across 64 bands."},
							},
						},
						{
							ID: "p1_vtx", Name: "P1 Vertex + Skin", Category: "geom", Samples: 1814,
							Note: "64B column-major bone slabs with 1-bone rigid skip (67% of pistol vertices) + shared physics AABB frustum cull.",
							Children: []flameNode{
								{ID: "l_p1_fvm", Name: "p1_fvm_prj + skin", Category: "geom", Samples: 1814, Note: "4-wide NEON MVP projection and 1/4-bone skeletal transform."},
							},
						},
					},
				},
			},
		},
		ByCluster: buildClusterTree720p(),
		PerCPUData: []charts.Values{
			{Key: "shading", Name: kit.Lit("P4 · Shading (TBDR)"), Slot: 1, Values: []float64{3.05, 3.10, 2.88, 3.05, 3.05, 0.18, 3.55, 3.57, 3.67, 3.62, 3.60, 3.43, 3.83, 3.84, 3.66, 3.85, 3.84, 3.68}},
			{Key: "postfx", Name: kit.Lit("P5–P10 · Post-FX"), Slot: 2, Values: []float64{0.82, 0.86, 0.81, 0.86, 0.84, 0.05, 0.99, 1.01, 1.05, 0.99, 0.99, 1.01, 0.94, 0.91, 0.88, 0.91, 0.91, 0.88}},
			{Key: "raster", Name: kit.Lit("P4 · Raster (V-Buffer)"), Slot: 3, Values: []float64{0.39, 0.36, 0.35, 0.38, 0.41, 0.02, 0.47, 0.50, 0.44, 0.49, 0.51, 0.48, 0.30, 0.28, 0.26, 0.28, 0.26, 0.29}},
			{Key: "geom", Name: kit.Lit("P1–P3 · Geom & Shadow"), Slot: 4, Values: []float64{0.35, 0.33, 0.31, 0.40, 0.36, 0.02, 0.40, 0.41, 0.42, 0.41, 0.41, 0.39, 0.37, 0.38, 0.35, 0.39, 0.37, 0.36}},
			{Key: "sync", Name: kit.Lit("Sync / Ticket Barrier"), Slot: 5, Values: []float64{0.49, 0.57, 0.55, 0.54, 0.55, 0.06, 0.74, 0.75, 0.71, 0.78, 0.77, 0.73, 0.79, 0.80, 0.74, 0.80, 0.81, 0.81}},
		},
	},
	"4k": {
		Key:     "4k",
		Label:   "4K UHD Ultra · 67 FPS · 14.81 ms",
		Summary: "3840x2160 --fx-ultra -j 17 · 275,333 steady-state hardware PMU cycle samples (0 lost)",
		Total:   275333,
		FrameMS: 14.81,
		FPS:     67,
		Merged: flameNode{
			ID: "root", Name: "Oryon 18-Core Silicon (17 Active Workers · Native 4K UHD · 67 FPS)", Category: "root", Samples: 275333,
			Note: "Native 3840x2160 (8.29 Mpix/frame, 9x 720p pixel count) hardware cycle profile across 17 active cores; cpu0 reserved for Hyprland/OS. Barrier stall drops 4.7x to 2.55% while Post-FX rises to 29.91%!",
			Children: []flameNode{
				{
					ID: "p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 161394,
					Note: "58.62% of all silicon cycles — identical ratio to 720p (59.45%), proving our 64x64 L1d-hot TBDR tile architecture scales linearly across 9x more pixels without L1/L2 thrashing.",
					Children: []flameNode{
						{
							ID: "p4_pbr", Name: "4-Wide SoA PBR + 2K Tex", Category: "shading", Samples: 88876,
							Note: "32.28% of 4K frame: 4-wide NEON SoA PBR material pipeline evaluating 8.29M shaded pixels per frame.",
							Children: []flameNode{
								{ID: "l_p4q_nobump", Name: "p4q_nobump", Category: "shading", Samples: 8787, Note: "Fast-path normal interpolation & roughness setup."},
								{ID: "l_p4q_2k_pt", Name: "p4q_2k_pt", Category: "shading", Samples: 8526, Note: "2K PBR texture fetch & L2/DRAM gather at 4K density."},
								{ID: "l_p4q_tx_done", Name: "p4q_tx_done", Category: "shading", Samples: 6443, Note: "RGBA8->FP32 channel unpack & sRGB linearization."},
								{ID: "l_p4q_env_ok", Name: "p4q_env_ok", Category: "shading", Samples: 5795, Note: "Metallic/roughness IBL specular Fresnel blend."},
								{ID: "l_p4q_fps_view", Name: "p4q_fps_view", Category: "shading", Samples: 4970, Note: "View-vector FRSQRTE+1-NR normalize & half-vector setup."},
								{ID: "l_p4q_tx_sq", Name: "p4q_tx_sq", Category: "shading", Samples: 4606, Note: "Square-mipmap texel coordinate wrap & Morton offset."},
								{ID: "l_p4q_pbr_other", Name: "other SoA PBR (ggx/ndotl/mv/sun)", Category: "shading", Samples: 49749, Note: "GGX BRDF, NdotL clamp, sun direct highlight, and motion vectors across 8.29M pixels."},
							},
						},
						{
							ID: "p4_lights", Name: "Tiled Lights (6 Room + Muzzle)", Category: "shading", Samples: 29043,
							Note: "10.55% of 4K frame: 2.5D Z-band culled multi-light accumulation across 2,040 screen tiles.",
							Children: []flameNode{
								{ID: "l_dl_nospot", Name: "p4q_dl_nospot", Category: "shading", Samples: 9276, Note: "Omnidirectional point-light diffuse + specular accumulation."},
								{ID: "l_dl_grp", Name: "p4q_dl_grp", Category: "shading", Samples: 6409, Note: "4-light batched NEON attenuation loop."},
								{ID: "l_dl_l1", Name: "p4q_dl_l1", Category: "shading", Samples: 4240, Note: "Light lane 1 specular evaluation."},
								{ID: "l_dl_l23", Name: "p4q_dl_l2 + l3", Category: "shading", Samples: 6147, Note: "Light lanes 2 & 3 quadratic falloff."},
								{ID: "l_dl_other", Name: "p4q_lights setup", Category: "shading", Samples: 2971, Note: "2.5D light bitmask dispatch."},
							},
						},
						{
							ID: "p4_pcf", Name: "Shadows (4x4 Bilinear PCF)", Category: "shading", Samples: 20451,
							Note: "7.43% of 4K frame: sub-texel 4x4 bilinear PCF with 64x64 occupancy early-skip.",
							Children: []flameNode{
								{ID: "l_pcf_fn", Name: "sample_shadow_pcf", Category: "shading", Samples: 13381, Note: "4-wide NEON 4x4 bilinear shadow-map gather."},
								{ID: "l_p4q_shadow", Name: "p4q_shadow", Category: "shading", Samples: 7070, Note: "Light-space projection & occupancy mask dispatch."},
							},
						},
						{
							ID: "p4_aces", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 13762,
							Note: "5.00% of 4K frame: 8-wide FP16 ACES filmic tonemap + HDR buffer pack.",
							Children: []flameNode{
								{ID: "l_p4q8_aces", Name: "p4q8_aces", Category: "shading", Samples: 11700, Note: "8-pixel FP16 fast path (0-NR FRECPE with FPCR.AH=1)."},
								{ID: "l_p4q_aces", Name: "p4q_aces + tail", Category: "shading", Samples: 2062, Note: "4-pixel tail path and sRGB pack."},
							},
						},
						{
							ID: "p4_hdri", Name: "IBL / Octant HDRI", Category: "shading", Samples: 6524,
							Note: "2.37% of 4K frame: branchless FCSEL octant HDRI lookup.",
							Children: []flameNode{
								{ID: "l_p4q_hdri", Name: "p4q_hdri", Category: "shading", Samples: 6524, Note: "Branchless octant fold + 4-wide bilinear HDRI sample."},
							},
						},
						{
							ID: "p4_tc", Name: "Tri-Cache + Z-Cull", Category: "shading", Samples: 2738,
							Note: "Just 1.00% combined at 4K: each triangle spans 9x more pixels, amortizing 16-slot L1d plane-equation fills even further!",
							Children: []flameNode{
								{ID: "l_p4_tc", Name: "16-Slot Tri-Cache", Category: "shading", Samples: 1453, Note: "Plane-equation setup & material tag dispatch."},
								{ID: "l_p4_zscan", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 1285, Note: "Per-tile depth min/max scan across 2,040 tiles."},
							},
						},
					},
				},
				{
					ID: "p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 82365,
					Note: "29.91% at 4K UHD (nearly 2x its 15.70% 720p share!): at 8.29M pixels (33 MB/frame XRGB + 66 MB RGBA16F), full-screen Post-FX transitions from L2-hot to DRAM-bandwidth-bound — where STNP Q (1.81x) & FP16 (2x) pay massive dividends.",
					Children: []flameNode{
						{
							ID: "p7_grade", Name: "P7 8W FP16 Grade + CAS + Grain", Category: "postfx", Samples: 35002,
							Note: "12.71% of 4K frame: 4-load CAS sharpening, bloom composite, 8-wide FP16 grade, AESE+AESMC film grain, and non-temporal STNP Q display write.",
							Children: []flameNode{
								{ID: "l_p7_ca", Name: "p7_ca_done", Category: "postfx", Samples: 21398, Note: "4-load CAS + chromatic aberration across 8.29M pixels."},
								{ID: "l_p7_bloom", Name: "p7_bloom_done", Category: "postfx", Samples: 5389, Note: "HDR bloom upsample composite."},
								{ID: "l_p7_grain", Name: "p7_grain_done", Category: "postfx", Samples: 2536, Note: "AESE+AESMC hardware crypto film grain."},
								{ID: "l_p7_other", Name: "p7_do_grade + cas + gtao", Category: "postfx", Samples: 5679, Note: "FP16 color matrix grade, GTAO multiply & STNP Q streaming store."},
							},
						},
						{
							ID: "p9_gtao", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 24205,
							Note: "8.79% of 4K frame (3x its 720p share!): full-screen 33 MB Z-buffer spills out of shared L2 into DRAM at 4K.",
							Children: []flameNode{
								{ID: "l_p9_tap", Name: "p9_tap", Category: "postfx", Samples: 19251, Note: "Horizon elevation taps & FP16 AO integration."},
								{ID: "l_p9_x", Name: "p9_x", Category: "postfx", Samples: 4954, Note: "2x2 block depth reconstruction."},
							},
						},
						{
							ID: "p10_bloom", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 15888,
							Note: "5.77% of 4K frame: 5-stage RGBA16F Dual-Kawase pyramid.",
							Children: []flameNode{
								{ID: "l_p10_s0", Name: "p10_s0_x", Category: "postfx", Samples: 8570, Note: "1920x1080 bright-pass prefilter."},
								{ID: "l_p10_dn", Name: "p10_dn_x", Category: "postfx", Samples: 3867, Note: "Kawase downsample pyramid."},
								{ID: "l_p10_up", Name: "p10_up_x + blend", Category: "postfx", Samples: 3451, Note: "Tent upsample reconstruction."},
							},
						},
						{
							ID: "p6_mblur", Name: "P6 Motion Blur", Category: "postfx", Samples: 4427,
							Note: "1.61% of 4K frame: shared-offset 180-deg velocity blur.",
							Children: []flameNode{
								{ID: "l_p6_q", Name: "p6_q_nz + p6_x", Category: "postfx", Samples: 4427, Note: "Vectorized multi-tap velocity blur."},
							},
						},
						{
							ID: "p5_taa", Name: "P5 TAA + Fused", Category: "postfx", Samples: 2843,
							Note: "1.03% of 4K frame: 3-instruction UHADD/URHADD.16B temporal resolve.",
							Children: []flameNode{
								{ID: "l_p5_move", Name: "p5_q_move + nbh", Category: "postfx", Samples: 2843, Note: "Neighborhood clamp & history blend."},
							},
						},
					},
				},
				{
					ID: "p4_rast", Name: "P4 · Raster", Category: "raster", Samples: 21285,
					Note: "7.73% of 4K frame: 4-wide NEON V-Buffer edge-equation rasterizer filling 2,040 tiles (64x64 each) in L1d.",
					Children: []flameNode{
						{
							ID: "p4_vrast", Name: "4-Wide NEON V-Buffer Raster", Category: "raster", Samples: 21285,
							Note: "Scales cleanly from 6.45% (720p) to 7.73% (4K) across 9x pixel area.",
							Children: []flameNode{
								{ID: "l_p4_vx", Name: "p4_vx", Category: "raster", Samples: 18935, Note: "Inner 4-pixel horizontal edge-test & Z write loop."},
								{ID: "l_p4_vny", Name: "p4_vny + setup", Category: "raster", Samples: 2350, Note: "Tile clip & row edge advance."},
							},
						},
					},
				},
				{
					ID: "sync_bar", Name: "Sync / Barrier", Category: "sync", Samples: 7019,
					Note: "Only 2.55% at 4K UHD (down 4.7x from 11.97% at 720p!): 97.45% of all 17-core Oryon cycles do pure graphics compute at native 4K!",
					Children: []flameNode{
						{
							ID: "bar_core", Name: "64-Bit Ticket Barrier", Category: "sync", Samples: 7019,
							Note: "Single-word 64-bit ST_EPOCH (phase|total|epoch) + CASAL ST_TICKET barrier across 2,040 tiles.",
							Children: []flameNode{
								{ID: "l_wl_spin", Name: "wl_spin + dp_wait", Category: "sync", Samples: 7019, Note: "Tail spin waiting for final tile per phase (wl_spin=6,576, dp_wait=395)."},
							},
						},
					},
				},
				{
					ID: "p13_geom", Name: "P1–P3 Geom", Category: "geom", Samples: 3264,
					Note: "Only 1.19% at 4K UHD (down 5.4x from 6.43% at 720p!): geometry transform, skinning, clipping, binning, and shadow-map raster are resolution-independent.",
					Children: []flameNode{
						{
							ID: "p2_bin", Name: "P2 Bin", Category: "geom", Samples: 1631,
							Note: "3D near-plane clip + lock-free 64x64 tile binning across 2,040 tiles.",
							Children: []flameNode{{ID: "l_p2_all", Name: "p2_bin + clip", Category: "geom", Samples: 1631, Note: "Worker-batched tile binning."}},
						},
						{
							ID: "p3_smap", Name: "P3 Shadow", Category: "geom", Samples: 863,
							Note: "Fixed 1024x1024 64-band shadow map.",
							Children: []flameNode{{ID: "l_p3_all", Name: "p3_cb_lp", Category: "geom", Samples: 863, Note: "64-band branchless shadow depth fill."}},
						},
						{
							ID: "p1_vtx", Name: "P1 Vtx", Category: "geom", Samples: 770,
							Note: "Vertex MVP + 4-wide NEON skeletal skinning.",
							Children: []flameNode{{ID: "l_p1_all", Name: "p1_fvm_prj", Category: "geom", Samples: 770, Note: "64B bone-slab skinning + AABB frustum cull."}},
						},
					},
				},
			},
		},
		ByCluster: buildClusterTree4K(),
		PerCPUData: []charts.Values{
			{Key: "shading", Name: kit.Lit("P4 · Shading (TBDR)"), Slot: 1, Values: []float64{0.00, 3.03, 3.02, 3.03, 3.03, 3.03, 3.55, 3.53, 3.54, 3.54, 3.56, 3.53, 3.70, 3.73, 3.69, 3.72, 3.70, 3.69}},
			{Key: "postfx", Name: kit.Lit("P5–P10 · Post-FX"), Slot: 2, Values: []float64{0.00, 1.45, 1.45, 1.46, 1.45, 1.45, 1.96, 1.96, 1.97, 1.97, 1.95, 1.93, 1.80, 1.82, 1.82, 1.85, 1.83, 1.80}},
			{Key: "raster", Name: kit.Lit("P4 · Raster (V-Buffer)"), Slot: 3, Values: []float64{0.00, 0.47, 0.44, 0.47, 0.46, 0.47, 0.53, 0.54, 0.54, 0.55, 0.52, 0.55, 0.39, 0.36, 0.36, 0.37, 0.39, 0.33}},
			{Key: "geom", Name: kit.Lit("P1–P3 · Geom & Shadow"), Slot: 4, Values: []float64{0.00, 0.07, 0.06, 0.07, 0.07, 0.06, 0.08, 0.08, 0.07, 0.08, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.07}},
			{Key: "sync", Name: kit.Lit("Sync / Ticket Barrier"), Slot: 5, Values: []float64{0.00, 0.11, 0.12, 0.11, 0.11, 0.12, 0.15, 0.16, 0.17, 0.15, 0.16, 0.17, 0.17, 0.16, 0.17, 0.17, 0.16, 0.17}},
		},
	},
}

func buildClusterTree720p() flameNode {
	return flameNode{
		ID: "root", Name: "Oryon 18-Core Silicon by Hardware Cluster (720p Ultra · 108,704 PMU Cycles)", Category: "root", Samples: 108704,
		Note: "Per-cluster breakdown proving exact hardware frequency proportionality (Prime 6.21%/core vs Perf 5.13%/core = 1.21x vs 4.45/3.61 GHz = 1.23x) and cluster-sticky tile band spatial locality.",
		Children: []flameNode{
			{
				ID: "c1", Name: "Cluster 1 · Prime (cpu6–11 · 4.45 GHz)", Category: "cluster1", Samples: 40524,
				Note: "37.28% of total cycles across 6 Prime cores (6.21%/core). Handles middle screen tile bands (heaviest shadow PCF + pistol viewmodel raster + TAA primary band).",
				Children: []flameNode{
					{
						ID: "c1_shade", Name: "P4 · Shading", Category: "shading", Samples: 23317,
						Note: "Cluster 1 Prime shading: 256 KiB L1d keeps active 64x64 tile V-buffer + 16-slot Tri-Cache + floor LUT 100% L1-hot.",
						Children: []flameNode{
							{ID: "c1_pbr", Name: "4W SoA PBR + 2K Tex", Category: "shading", Samples: 12961, Note: "Prime 4-pipe NEON (16 FP32 FMA/c/core) PBR + 2K texture sampling."},
							{ID: "c1_pcf", Name: "Shadows 4x4 PCF", Category: "shading", Samples: 4385, Note: "Cluster 1 handles the mid-frame shadow-heavy shoothouse walls & targets."},
							{ID: "c1_dl", Name: "Tiled Lights", Category: "shading", Samples: 3181, Note: "2.5D Z-band room & muzzle-flash lighting."},
							{ID: "c1_aces", Name: "8W FP16 ACES", Category: "shading", Samples: 1219, Note: "8-wide FP16 ACES tonemap."},
							{ID: "c1_misc", Name: "Tri-Cache + HDRI + Z", Category: "shading", Samples: 1571, Note: "16-slot Tri-Cache (818), IBL HDRI (577), 2.5D Z-Cull (176)."},
						},
					},
					{
						ID: "c1_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 6567,
						Note: "Cluster 1 Post-FX: Grade/CAS (3,295), Bloom (1,138), GTAO (1,101), TAA+Fused (520), MBlur (513).",
						Children: []flameNode{
							{ID: "c1_p7", Name: "P7 Grade+CAS", Category: "postfx", Samples: 3295, Note: "8-wide FP16 grade, 4-load CAS & AESE grain."},
							{ID: "c1_p10", Name: "P10 Bloom", Category: "postfx", Samples: 1138, Note: "RGBA16F Kawase pyramid."},
							{ID: "c1_p9", Name: "P9 GTAO", Category: "postfx", Samples: 1101, Note: "Tiled horizon AO."},
							{ID: "c1_p56", Name: "P5 TAA + P6 MBlur", Category: "postfx", Samples: 1033, Note: "UHADD/URHADD TAA (520) + 180-deg motion blur (513)."},
						},
					},
					{
						ID: "c1_sync", Name: "Sync Barrier", Category: "sync", Samples: 4856,
						Note: "64-bit ticket barrier tail wait on Cluster 1 Prime cores.",
						Children: []flameNode{{ID: "c1_bar", Name: "wl_spin + dp_wait", Category: "sync", Samples: 4856, Note: "Includes main thread dispatch on cpu8."}},
					},
					{
						ID: "c1_rast", Name: "P4 Raster", Category: "raster", Samples: 3131,
						Note: "Highest raster share of the 3 clusters due to high-poly skeletal pistol & props in mid-screen bands.",
						Children: []flameNode{{ID: "c1_vr", Name: "4W V-Buffer Raster", Category: "raster", Samples: 3131, Note: "NEON edge-test rasterization."}},
					},
					{
						ID: "c1_geom", Name: "P1–P3 Geom", Category: "geom", Samples: 2653,
						Note: "P2 Bin (1,251), P1 Vtx+Skin (728), P3 Shadow Map (667), P0 (7).",
						Children: []flameNode{{ID: "c1_g", Name: "P1–P3 Geom & Shadow", Category: "geom", Samples: 2653, Note: "Geometry + shadow bands."}},
					},
				},
			},
			{
				ID: "c2", Name: "Cluster 2 · Prime (cpu12–17 · 4.45 GHz)", Category: "cluster2", Samples: 39946,
				Note: "36.75% of total cycles across 6 Prime cores (6.12%/core). Mirrors Cluster 1 throughput within 1.4% while covering lower floor/target bands.",
				Children: []flameNode{
					{
						ID: "c2_shade", Name: "P4 · Shading", Category: "shading", Samples: 24670,
						Note: "Cluster 2 Prime shading: heavy PBR floor/wall bands + 4x4 PCF shadows + 6 room lights.",
						Children: []flameNode{
							{ID: "c2_pbr", Name: "4W SoA PBR + 2K Tex", Category: "shading", Samples: 13206, Note: "Prime 4-pipe NEON PBR + 2K texture fetch."},
							{ID: "c2_pcf", Name: "Shadows 4x4 PCF", Category: "shading", Samples: 4110, Note: "Sub-texel 4x4 bilinear shadow PCF on lower bands."},
							{ID: "c2_dl", Name: "Tiled Lights", Category: "shading", Samples: 4018, Note: "Overhead light pools & muzzle-flash falloff."},
							{ID: "c2_aces", Name: "8W FP16 ACES", Category: "shading", Samples: 1608, Note: "8-wide FP16 ACES tonemapping."},
							{ID: "c2_misc", Name: "HDRI + Tri-Cache + Z", Category: "shading", Samples: 1728, Note: "IBL HDRI (917), Tri-Cache (667), Z-Cull (144)."},
						},
					},
					{
						ID: "c2_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 5892,
						Note: "Cluster 2 Post-FX: Grade/CAS (3,300), GTAO (1,087), Bloom (1,036), MBlur (465).",
						Children: []flameNode{
							{ID: "c2_p7", Name: "P7 Grade+CAS", Category: "postfx", Samples: 3300, Note: "8W FP16 grade, CAS & film grain."},
							{ID: "c2_p9", Name: "P9 GTAO", Category: "postfx", Samples: 1087, Note: "Tiled horizon AO."},
							{ID: "c2_p10", Name: "P10 Bloom", Category: "postfx", Samples: 1036, Note: "Kawase bloom pyramid."},
							{ID: "c2_p6", Name: "P6 MBlur", Category: "postfx", Samples: 469, Note: "180-deg motion blur."},
						},
					},
					{
						ID: "c2_sync", Name: "Sync Barrier", Category: "sync", Samples: 5162,
						Note: "64-bit ticket barrier tail wait on Cluster 2 Prime cores.",
						Children: []flameNode{{ID: "c2_bar", Name: "wl_spin", Category: "sync", Samples: 5162, Note: "Waiting for slower Perf cluster tail tiles at phase boundaries."}},
					},
					{
						ID: "c2_geom", Name: "P1–P3 Geom", Category: "geom", Samples: 2415,
						Note: "P2 Bin (1,230), P3 Shadow Map (695), P1 Vtx+Skin (490).",
						Children: []flameNode{{ID: "c2_g", Name: "P1–P3 Geom & Shadow", Category: "geom", Samples: 2415, Note: "Geometry + shadow bands."}},
					},
					{
						ID: "c2_rast", Name: "P4 Raster", Category: "raster", Samples: 1807,
						Note: "4-wide NEON V-Buffer raster on lower screen bands.",
						Children: []flameNode{{ID: "c2_vr", Name: "4W V-Buffer", Category: "raster", Samples: 1807, Note: "NEON edge-test rasterization."}},
					},
				},
			},
			{
				ID: "c0", Name: "Cluster 0 · Perf (cpu0–5 · 3.61 GHz · 5 Active)", Category: "cluster0", Samples: 28234,
				Note: "25.97% of total cycles across 5 active Perf cores (5.13%/core; cpu5 reserved for Hyprland/OS). Half NEON width (2 pipes) and 64 KiB L1d, backed by larger 8-12 MiB L2; cluster-sticky banding steers it to upper ceiling/IBL tiles with 5.9x less shadow PCF!",
				Children: []flameNode{
					{
						ID: "c0_shade", Name: "P4 · Shading", Category: "shading", Samples: 16638,
						Note: "Cluster 0 Perf shading: upper shoothouse ceiling & HDRI bands (1,159 HDRI vs only 742 PCF!).",
						Children: []flameNode{
							{ID: "c0_pbr", Name: "4W SoA PBR + 2K Tex", Category: "shading", Samples: 9069, Note: "Perf 2-pipe NEON (8 FP32 FMA/c) PBR shading."},
							{ID: "c0_dl", Name: "Tiled Lights", Category: "shading", Samples: 3595, Note: "Ceiling fixture direct lights."},
							{ID: "c0_aces", Name: "8W FP16 ACES", Category: "shading", Samples: 1755, Note: "8-wide FP16 ACES tonemap."},
							{ID: "c0_hdri", Name: "IBL HDRI", Category: "shading", Samples: 1159, Note: "Highest HDRI share of all 3 clusters (upper sky/ceiling bands)."},
							{ID: "c0_pcf", Name: "PCF + TC", Category: "shading", Samples: 1060, Note: "Shadows PCF (742), Tri-Cache (217), Z-Cull (101)."},
						},
					},
					{
						ID: "c0_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 4608,
						Note: "Cluster 0 Post-FX: Grade/CAS (2,363), GTAO (1,000), Bloom (804), MBlur (433).",
						Children: []flameNode{
							{ID: "c0_p7", Name: "P7 Grade+CAS", Category: "postfx", Samples: 2363, Note: "FP16 grade + CAS + AESE grain."},
							{ID: "c0_p9", Name: "P9 GTAO", Category: "postfx", Samples: 1000, Note: "Tiled horizon AO."},
							{ID: "c0_p10", Name: "Bloom+MBlur", Category: "postfx", Samples: 1245, Note: "Kawase bloom (804) + motion blur (433)."},
						},
					},
					{
						ID: "c0_sync", Name: "Sync", Category: "sync", Samples: 2995,
						Note: "Lowest barrier wait of all 3 clusters (10.6% of C0 vs 12.9% of C2): slower Perf cores are usually the final tiles completing a phase!",
						Children: []flameNode{{ID: "c0_bar", Name: "wl_spin", Category: "sync", Samples: 2995, Note: "Barrier sync wait."}},
					},
					{
						ID: "c0_rast", Name: "Raster", Category: "raster", Samples: 2069,
						Note: "4-wide NEON V-Buffer raster on upper bands.",
						Children: []flameNode{{ID: "c0_vr", Name: "4W V-Buffer", Category: "raster", Samples: 2069, Note: "Edge-equation rasterization."}},
					},
					{
						ID: "c0_geom", Name: "Geom", Category: "geom", Samples: 1924,
						Note: "P2 Bin (743), P1 Vtx+Skin (596), P3 Shadow Map (585).",
						Children: []flameNode{{ID: "c0_g", Name: "P1–P3 Geom", Category: "geom", Samples: 1924, Note: "Geometry + shadow bands."}},
					},
				},
			},
		},
	}
}

func buildClusterTree4K() flameNode {
	return flameNode{
		ID: "root", Name: "Oryon 18-Core Silicon by Hardware Cluster (Native 4K UHD · 275,333 PMU Cycles)", Category: "root", Samples: 275333,
		Note: "Native 4K UHD per-cluster breakdown: razor-flat work-stealing symmetry (C1 Prime 37.65%, C2 Prime 36.76%, C0 Perf 25.59% across 5 active cores; cpu0 reserved for Hyprland/OS).",
		Children: []flameNode{
			{
				ID: "c1", Name: "Cluster 1 · Prime (cpu6–11 · 4.45 GHz)", Category: "cluster1", Samples: 103652,
				Note: "37.65% of total 4K cycles across 6 Prime cores (6.27%/core).",
				Children: []flameNode{
					{
						ID: "c1_shade", Name: "P4 · Shading", Category: "shading", Samples: 58489,
						Note: "Cluster 1 4K shading: PBR (33,668), 4x4 PCF Shadows (10,627), Tiled Lights (8,691), 8W FP16 ACES (3,205).",
						Children: []flameNode{
							{ID: "c1_pbr", Name: "4W SoA PBR + 2K Tex", Category: "shading", Samples: 33668, Note: "Prime 4-pipe NEON PBR shading."},
							{ID: "c1_pcf", Name: "Shadows 4x4 PCF", Category: "shading", Samples: 10627, Note: "Sub-texel bilinear PCF on mid-frame shadow bands."},
							{ID: "c1_dl", Name: "Tiled Lights", Category: "shading", Samples: 8691, Note: "2.5D Z-band multi-light loop."},
							{ID: "c1_aces", Name: "ACES+HDRI+TC", Category: "shading", Samples: 5503, Note: "8W FP16 ACES (3,205), HDRI (1,042), Tri-Cache (789), Z-Cull (467)."},
						},
					},
					{
						ID: "c1_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 32320,
						Note: "Cluster 1 4K Post-FX: Grade/CAS (13,068), GTAO (8,616), Bloom (5,948), TAA+Fused (2,814), MBlur (1,874).",
						Children: []flameNode{
							{ID: "c1_p7", Name: "P7 Grade+CAS", Category: "postfx", Samples: 13068, Note: "8W FP16 grade, 4-load CAS & AESE grain."},
							{ID: "c1_p9", Name: "P9 GTAO", Category: "postfx", Samples: 8616, Note: "Tiled horizon AO across 4K depth."},
							{ID: "c1_p10", Name: "P10 Bloom", Category: "postfx", Samples: 5948, Note: "RGBA16F Kawase pyramid."},
							{ID: "c1_p56", Name: "TAA + MBlur", Category: "postfx", Samples: 4688, Note: "TAA+Fused (2,814) + MBlur (1,874)."},
						},
					},
					{
						ID: "c1_rast", Name: "P4 Raster", Category: "raster", Samples: 8916,
						Note: "4-wide NEON V-Buffer raster across mid-frame high-poly bands.",
						Children: []flameNode{{ID: "c1_vr", Name: "4W V-Buffer", Category: "raster", Samples: 8916, Note: "Edge-equation rasterization."}},
					},
					{
						ID: "c1_sync", Name: "Sync+Geom", Category: "sync", Samples: 3927,
						Note: "Ticket Barrier (2,683) + P1-P3 Geom (1,238) + P0 (6) = just 3.8% combined!",
						Children: []flameNode{
							{ID: "c1_bar", Name: "Barrier", Category: "sync", Samples: 2683, Note: "64-bit ticket barrier."},
							{ID: "c1_g", Name: "Geom", Category: "geom", Samples: 1244, Note: "P1-P3 geometry & shadow map."},
						},
					},
				},
			},
			{
				ID: "c2", Name: "Cluster 2 · Prime (cpu12–17 · 4.45 GHz)", Category: "cluster2", Samples: 101210,
				Note: "36.76% of total 4K cycles across 6 Prime cores (6.13%/core).",
				Children: []flameNode{
					{
						ID: "c2_shade", Name: "P4 · Shading", Category: "shading", Samples: 61238,
						Note: "Cluster 2 4K shading: PBR (32,061), Tiled Lights (11,551), Shadows PCF (8,658), 8W FP16 ACES (5,469).",
						Children: []flameNode{
							{ID: "c2_pbr", Name: "4W SoA PBR + 2K Tex", Category: "shading", Samples: 32061, Note: "Prime 4-pipe NEON PBR shading."},
							{ID: "c2_dl", Name: "Tiled Lights", Category: "shading", Samples: 11551, Note: "2.5D Z-band multi-light accumulation."},
							{ID: "c2_pcf", Name: "Shadows PCF", Category: "shading", Samples: 8658, Note: "4x4 bilinear shadow PCF."},
							{ID: "c2_aces", Name: "ACES+HDRI+TC", Category: "shading", Samples: 8968, Note: "8W FP16 ACES (5,469), HDRI (2,502), Z-Cull (523), Tri-Cache (474)."},
						},
					},
					{
						ID: "c2_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 30057,
						Note: "Cluster 2 4K Post-FX: Grade/CAS (13,009), GTAO (9,771), Bloom (5,873), MBlur (1,380).",
						Children: []flameNode{
							{ID: "c2_p7", Name: "P7 Grade+CAS", Category: "postfx", Samples: 13009, Note: "8W FP16 grade, CAS & AESE grain."},
							{ID: "c2_p9", Name: "P9 GTAO", Category: "postfx", Samples: 9771, Note: "Tiled horizon AO."},
							{ID: "c2_p10", Name: "P10 Bloom", Category: "postfx", Samples: 5873, Note: "Kawase bloom pyramid."},
							{ID: "c2_p6", Name: "MBlur", Category: "postfx", Samples: 1404, Note: "Motion blur (1,380) + TAA (24)."},
						},
					},
					{
						ID: "c2_rast", Name: "Raster", Category: "raster", Samples: 6039,
						Note: "4-wide NEON V-Buffer raster on lower bands.",
						Children: []flameNode{{ID: "c2_vr", Name: "4W V-Buffer", Category: "raster", Samples: 6039, Note: "Edge-equation rasterization."}},
					},
					{
						ID: "c2_sync", Name: "Sync+Geom", Category: "sync", Samples: 3876,
						Note: "Ticket Barrier (2,762) + P1-P3 Geom (1,114).",
						Children: []flameNode{
							{ID: "c2_bar", Name: "Barrier", Category: "sync", Samples: 2762, Note: "64-bit ticket barrier."},
							{ID: "c2_g", Name: "Geom", Category: "geom", Samples: 1114, Note: "P1-P3 geometry & shadow map."},
						},
					},
				},
			},
			{
				ID: "c0", Name: "Cluster 0 · Perf (cpu0–5 · 3.61 GHz · 5 Active)", Category: "cluster0", Samples: 70471,
				Note: "25.59% of total 4K cycles across 5 active Perf cores (5.12%/core; cpu0 reserved for Hyprland/OS).",
				Children: []flameNode{
					{
						ID: "c0_shade", Name: "P4 · Shading", Category: "shading", Samples: 41667,
						Note: "Cluster 0 4K shading: PBR (23,147), Tiled Lights (8,801), 8W FP16 ACES (5,088), HDRI (2,980), PCF (1,166).",
						Children: []flameNode{
							{ID: "c0_pbr", Name: "4W SoA PBR + 2K Tex", Category: "shading", Samples: 23147, Note: "Perf 2-pipe NEON PBR shading."},
							{ID: "c0_dl", Name: "Tiled Lights", Category: "shading", Samples: 8801, Note: "2.5D room light accumulation."},
							{ID: "c0_aces", Name: "8W ACES", Category: "shading", Samples: 5088, Note: "8-wide FP16 ACES tonemapping."},
							{ID: "c0_hdri", Name: "HDRI+PCF", Category: "shading", Samples: 4631, Note: "IBL HDRI (2,980), PCF (1,166), Z-Cull (295), Tri-Cache (190)."},
						},
					},
					{
						ID: "c0_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 19988,
						Note: "Cluster 0 4K Post-FX: Grade/CAS (8,925), GTAO (5,818), Bloom (4,067), MBlur (1,173).",
						Children: []flameNode{
							{ID: "c0_p7", Name: "P7 Grade+CAS", Category: "postfx", Samples: 8925, Note: "FP16 grade, CAS & grain."},
							{ID: "c0_p9", Name: "P9 GTAO", Category: "postfx", Samples: 5818, Note: "Tiled horizon AO."},
							{ID: "c0_p10", Name: "Bloom+MB", Category: "postfx", Samples: 5245, Note: "Kawase bloom (4,067) + MBlur (1,173)."},
						},
					},
					{
						ID: "c0_rast", Name: "Raster", Category: "raster", Samples: 6330,
						Note: "4-wide NEON V-Buffer raster on upper bands.",
						Children: []flameNode{{ID: "c0_vr", Name: "4W V-Buffer", Category: "raster", Samples: 6330, Note: "Edge-equation rasterization."}},
					},
					{
						ID: "c0_sync", Name: "Sync", Category: "sync", Samples: 2486,
						Note: "Ticket Barrier (1,574) + P1-P3 Geom (912).",
						Children: []flameNode{
							{ID: "c0_bar", Name: "Bar", Category: "sync", Samples: 1574, Note: "64-bit ticket barrier."},
							{ID: "c0_g", Name: "G", Category: "geom", Samples: 912, Note: "P1-P3 geometry & shadow map."},
						},
					},
				},
			},
		},
	}
}

// Color palette for classic flamegraph bars — high-contrast deep hues legible in both dark & light themes.
func flameColor(category string, depth int, variant int) string {
	switch category {
	case "root":
		return "#334155"
	case "cluster1":
		return "#2563eb"
	case "cluster2":
		return "#4f46e5"
	case "cluster0":
		return "#0d9488"
	case "shading":
		shades := []string{"#c2410c", "#d94e1f", "#ea580c", "#b45309", "#d95d1e", "#c84b18", "#9a3412"}
		return shades[(depth+variant)%len(shades)]
	case "postfx":
		shades := []string{"#be185d", "#db2777", "#9d174d", "#c02669", "#a21caf"}
		return shades[(depth+variant)%len(shades)]
	case "raster":
		shades := []string{"#a16207", "#ca8a04", "#b45309"}
		return shades[(depth+variant)%len(shades)]
	case "geom":
		shades := []string{"#047857", "#059669", "#0f766e"}
		return shades[(depth+variant)%len(shades)]
	case "sync":
		shades := []string{"#475569", "#64748b", "#52525b"}
		return shades[(depth+variant)%len(shades)]
	default:
		return "#475569"
	}
}

// findPath returns the chain of nodes from root down to targetID (or nil if not found).
func findFlamePath(node *flameNode, targetID string) []*flameNode {
	if node.ID == targetID {
		return []*flameNode{node}
	}
	for i := range node.Children {
		if sub := findFlamePath(&node.Children[i], targetID); sub != nil {
			return append([]*flameNode{node}, sub...)
		}
	}
	return nil
}

const (
	flameSVGWidth = 1160.0
	flamePadX     = 16.0
	flameUsableW  = flameSVGWidth - 2*flamePadX
	flameRowH     = 38.0
	flameRowGap   = 6.0
	flameMaxDepth = 3 // depths 0, 1, 2, 3 (4 rows)
	flameTopPad   = 44.0
)

func flameRowY(depth int) float64 {
	// Bottom-up classic flamegraph: depth 0 at bottom, depth 3 at top.
	return flameTopPad + float64(flameMaxDepth-depth)*(flameRowH+flameRowGap)
}

func layoutFlameRects(root flameNode, zoomID, selectedID string, totalSamples int, frameMS float64) ([]flameRect, flameRect) {
	chain := findFlamePath(&root, zoomID)
	if len(chain) == 0 {
		chain = []*flameNode{&root}
	}
	zoomDepth := len(chain) - 1
	zoomNode := chain[zoomDepth]
	scaleSamples := zoomNode.Samples
	if scaleSamples <= 0 {
		scaleSamples = 1
	}

	var rects []flameRect
	var selectedRect flameRect
	foundSelected := false

	// 1. Ancestors (0 .. zoomDepth-1): full width, dimmed, clickable to zoom back out!
	pathStr := ""
	for d := 0; d < zoomDepth; d++ {
		n := chain[d]
		if pathStr == "" {
			pathStr = n.Name
		} else {
			pathStr += " -> " + n.Name
		}
		parentSamp := totalSamples
		if d > 0 {
			parentSamp = chain[d-1].Samples
		}
		r := flameRect{
			ID:         n.ID,
			Name:       n.Name,
			Path:       pathStr,
			Category:   n.Category,
			Fill:       flameColor(n.Category, d, d),
			Depth:      d,
			X:          flamePadX,
			Y:          flameRowY(d),
			W:          flameUsableW,
			H:          flameRowH,
			Samples:    n.Samples,
			Total:      totalSamples,
			ParentSamp: parentSamp,
			Dimmed:     true,
			Selected:   n.ID == selectedID,
			Note:       n.Note,
			FrameMS:    frameMS,
		}
		rects = append(rects, r)
		if r.Selected {
			selectedRect = r
			foundSelected = true
		}
	}

	// 2. Recursive layout from zoomNode upward.
	var walk func(n *flameNode, depth int, x0, availW float64, parentPath string, parentSamp int, siblingIdx int)
	walk = func(n *flameNode, depth int, x0, availW float64, parentPath string, parentSamp int, siblingIdx int) {
		if depth > flameMaxDepth || availW < 1.0 {
			return
		}
		curPath := n.Name
		if parentPath != "" {
			curPath = parentPath + " -> " + n.Name
		}
		r := flameRect{
			ID:         n.ID,
			Name:       n.Name,
			Path:       curPath,
			Category:   n.Category,
			Fill:       flameColor(n.Category, depth, siblingIdx),
			Depth:      depth,
			X:          x0,
			Y:          flameRowY(depth),
			W:          availW,
			H:          flameRowH,
			Samples:    n.Samples,
			Total:      totalSamples,
			ParentSamp: parentSamp,
			Dimmed:     false,
			Selected:   n.ID == selectedID,
			Note:       n.Note,
			FrameMS:    frameMS,
		}
		rects = append(rects, r)
		if r.Selected {
			selectedRect = r
			foundSelected = true
		}

		// Sum children to handle any minor residual cleanly.
		childSum := 0
		for i := range n.Children {
			childSum += n.Children[i].Samples
		}
		denom := n.Samples
		if childSum > denom {
			denom = childSum
		}
		if denom <= 0 {
			return
		}
		cx := x0
		for i := range n.Children {
			ch := &n.Children[i]
			cw := availW * (float64(ch.Samples) / float64(denom))
			walk(ch, depth+1, cx, cw, curPath, n.Samples, i)
			cx += cw
		}
	}

	parentSamp := totalSamples
	if zoomDepth > 0 {
		parentSamp = chain[zoomDepth-1].Samples
	}
	walk(zoomNode, zoomDepth, flamePadX, flameUsableW, pathStr, parentSamp, 0)

	if !foundSelected && len(rects) > 0 {
		selectedRect = rects[zoomDepth]
	}
	return rects, selectedRect
}

func truncateFlameLabel(name string, pct float64, width float64) string {
	if width < 40 {
		return ""
	}
	full := fmt.Sprintf("%s (%.1f%%)", name, pct)
	maxChars := int((width - 12) / 6.7)
	if maxChars <= 2 {
		return ""
	}
	fullRunes := []rune(full)
	if len(fullRunes) <= maxChars {
		return full
	}
	// Try name without percentage first (slice by runes so UTF-8 '·' / '–' never split!)
	nameRunes := []rune(name)
	if len(nameRunes) <= maxChars {
		return name
	}
	if maxChars <= 4 {
		return string(nameRunes[:maxChars])
	}
	return string(nameRunes[:maxChars-1]) + "…"
}

func legendSwatch(swatch *ds.Lazy, label string) h.Node {
	return h.Span(
		flameLegendItemStyle.Sheet(),
		h.Span(swatch.Sheet()),
		h.T(label),
	)
}

type flameViewModel struct {
	Caption string
	Rects   []flameRect
}

func uarchFlamegraphSection(ctx context.Context) h.Node {
	workloadSig := rx.New("720p")
	modeSig := rx.New("merged")
	zoomSig := rx.New("root")
	selectedSig := rx.New("root")

	activeWorkload := func(t *rx.Track) flameWorkload {
		k := workloadSig.Get(t)
		if wl, ok := flameWorkloads[k]; ok {
			return wl
		}
		return flameWorkloads["720p"]
	}

	viewModelGetter := func(t *rx.Track) []flameViewModel {
		wl := activeWorkload(t)
		root := wl.Merged
		modeLabel := "MERGED CALL TREE (PHASE -> KERNEL -> HEX LABEL)"
		if modeSig.Get(t) == "cluster" {
			root = wl.ByCluster
			modeLabel = "CLUSTER-SHARDED (CLUSTER -> PHASE -> KERNEL)"
		}
		rects, _ := layoutFlameRects(root, zoomSig.Get(t), selectedSig.Get(t), wl.Total, wl.FrameMS)
		caption := fmt.Sprintf("HARDWARE PMU FLAMEGRAPH · %s · %s · CLICK ANY BAR TO ZOOM", strings.ToUpper(wl.Label), modeLabel)
		return []flameViewModel{{Caption: caption, Rects: rects}}
	}

	selectedRectGetter := func(t *rx.Track) flameRect {
		wl := activeWorkload(t)
		root := wl.Merged
		if modeSig.Get(t) == "cluster" {
			root = wl.ByCluster
		}
		_, sel := layoutFlameRects(root, zoomSig.Get(t), selectedSig.Get(t), wl.Total, wl.FrameMS)
		return sel
	}

	// Legend swatches matching our flamegraph categories (using css.Style sheets, zero raw inline style).
	legendBar := h.Div(
		flameLegendStyle.Sheet(),
		legendSwatch(&swatchShading, "P4 · Shading (TBDR)"),
		legendSwatch(&swatchPostFX, "P5–P10 · Post-FX"),
		legendSwatch(&swatchRaster, "P4 · Raster (V-Buffer)"),
		legendSwatch(&swatchGeom, "P1–P3 · Geom & Shadow"),
		legendSwatch(&swatchSync, "Sync / Ticket Barrier"),
		legendSwatch(&swatchPrime, "Cluster 1–2 Prime (4.45 GHz)"),
		legendSwatch(&swatchPerf, "Cluster 0 Perf (3.61 GHz)"),
	)

	// Interactive controls toolbar
	controls := h.Div(
		flameControlsStyle.Sheet(),
		kit.Segmented(ctx, kit.SegmentedOpts{
			Common: kit.Common{ID: "flame-workload", Size: kit.SizeSm},
			Label:  kit.Lit("PMU Workload Resolution"),
			Value:  workloadSig,
			Options: []kit.Option{
				{Value: "720p", Label: kit.Lit("720p Ultra (471 FPS · 108.7k PMU)")},
				{Value: "4k", Label: kit.Lit("4K UHD Ultra (67 FPS · 275.3k PMU)")},
			},
			OnChange: func(v string) {
				workloadSig.Set(v)
				zoomSig.Set("root")
				selectedSig.Set("root")
			},
		}),
		kit.Segmented(ctx, kit.SegmentedOpts{
			Common: kit.Common{ID: "flame-hierarchy", Size: kit.SizeSm},
			Label:  kit.Lit("Flamegraph Hierarchy Mode"),
			Value:  modeSig,
			Options: []kit.Option{
				{Value: "merged", Label: kit.Lit("Merged 18-Core Call Tree")},
				{Value: "cluster", Label: kit.Lit("By Cluster (Prime C1/C2 · Perf C0)")},
			},
			OnChange: func(v string) {
				modeSig.Set(v)
				zoomSig.Set("root")
				selectedSig.Set("root")
			},
		}),
		kit.Button(ctx, kit.ButtonOpts{
			Common:  kit.Common{ID: "flame-reset", Size: kit.SizeSm},
			Label:   kit.Lit("Reset Zoom (100%)"),
			Variant: kit.Outline,
			OnClick: func() {
				zoomSig.Set("root")
				selectedSig.Set("root")
			},
		}),
	)

	// Bottom-up interactive SVG flamegraph:
	// Wrapping the complete h.Svg inside h.ForValues guarantees every reactive zoom/toggle
	// creates all SVG elements inside the proper SVG XML namespace (http://www.w3.org/2000/svg).
	flameSVG := h.Div(
		infographicBoxStyle.Sheet(),
		h.ForValues(viewModelGetter, func(_ context.Context, vm flameViewModel) h.Node {
			svgItems := []h.Item{
				svgFullStyle.Sheet(),
				h.ViewBox("0 0 1160 264"),
				h.Attr("role", "img"),
				h.Attr("aria-label", "Interactive 18-Core Qualcomm Oryon Hardware PMU Compute Flamegraph"),
				h.Elem("text",
					h.Attr("x", "16"),
					h.Attr("y", "24"),
					h.Attr("fill", "var(--fw-muted)"),
					h.Attr("font-size", "11.5"),
					h.Attr("font-family", "var(--fw-font-mono, monospace)"),
					h.T(vm.Caption),
				),
				flameAxisLine(0.0, "0%"),
				flameAxisLine(0.25, "25%"),
				flameAxisLine(0.50, "50%"),
				flameAxisLine(0.75, "75%"),
				flameAxisLine(1.0, "100%"),
			}

			for _, r := range vm.Rects {
				pctTotal := 100.0 * float64(r.Samples) / float64(r.Total)
				pctParent := 100.0
				if r.ParentSamp > 0 {
					pctParent = 100.0 * float64(r.Samples) / float64(r.ParentSamp)
				}
				msShare := r.FrameMS * float64(r.Samples) / float64(r.Total)
				label := truncateFlameLabel(r.Name, pctTotal, r.W)
				opacity := "1"
				if r.Dimmed {
					opacity = "0.52"
				}
				stroke := "var(--fw-bg)"
				strokeW := "1.5"
				if r.Selected {
					stroke = "var(--fw-fg)"
					strokeW = "2.5"
				}
				tooltip := fmt.Sprintf("%s\n%.2f%% of total silicon cycles (%.1f%% of parent)\n%d / %d hardware PMU samples (~%.2f ms/frame)\nClick to zoom",
					r.Name, pctTotal, pctParent, r.Samples, r.Total, msShare)

				frameID := r.ID
				gItems := []h.Item{
					flameBarCursorStyle.Sheet(),
					h.Attr("opacity", opacity),
					h.Attr("data-flame-id", frameID),
					h.Click(func() {
						selectedSig.Set(frameID)
						zoomSig.Set(frameID)
					}),
					h.Elem("title", h.T(tooltip)),
					h.SVGRect(
						h.Attr("x", fmt.Sprintf("%.2f", r.X)),
						h.Attr("y", fmt.Sprintf("%.2f", r.Y)),
						h.Attr("width", fmt.Sprintf("%.2f", r.W)),
						h.Attr("height", fmt.Sprintf("%.2f", r.H)),
						h.Attr("rx", "4"),
						h.Attr("fill", r.Fill),
						h.Attr("stroke", stroke),
						h.Attr("stroke-width", strokeW),
					),
				}
				if label != "" {
					gItems = append(gItems, h.Elem("text",
						flameLabelNoSelStyle.Sheet(),
						h.Attr("x", fmt.Sprintf("%.2f", r.X+6)),
						h.Attr("y", fmt.Sprintf("%.2f", r.Y+23)),
						h.Attr("fill", "#ffffff"),
						h.Attr("font-size", "11.5"),
						h.Attr("font-weight", "600"),
						h.Attr("font-family", "var(--fw-font-body, sans-serif)"),
						h.T(label),
					))
				}
				svgItems = append(svgItems, h.G(gItems...))
			}

			return h.Svg(svgItems...)
		}),
	)

	// Reactive Inspector Panel beneath the flamegraph
	inspector := h.Div(
		flameInspectorStyle.Sheet(),
		h.Div(
			flameBreadcrumbStyle.Sheet(),
			h.Text(func(t *rx.Track) string {
				return "PATH: " + selectedRectGetter(t).Path
			}),
		),
		h.Div(
			flameMetricsRowStyle.Sheet(),
			h.Strong(
				flameTitleStrongStyle.Sheet(),
				h.Text(func(t *rx.Track) string { return selectedRectGetter(t).Name }),
			),
			h.Span(
				flamePctTotalStyle.Sheet(),
				h.Text(func(t *rx.Track) string {
					r := selectedRectGetter(t)
					return fmt.Sprintf("%.2f%% of total silicon cycles", 100.0*float64(r.Samples)/float64(r.Total))
				}),
			),
			h.Span(
				flamePctParentStyle.Sheet(),
				h.Text(func(t *rx.Track) string {
					r := selectedRectGetter(t)
					pctP := 100.0
					if r.ParentSamp > 0 {
						pctP = 100.0 * float64(r.Samples) / float64(r.ParentSamp)
					}
					return fmt.Sprintf("%.1f%% of parent", pctP)
				}),
			),
			h.Span(
				flameSamplesStyle.Sheet(),
				h.Text(func(t *rx.Track) string {
					r := selectedRectGetter(t)
					return fmt.Sprintf("%s / %s PMU samples (~%.2f ms/frame)", formatIntCommas(r.Samples), formatIntCommas(r.Total), r.FrameMS*float64(r.Samples)/float64(r.Total))
				}),
			),
		),
		h.P(
			mutedNoteStyle.Sheet(),
			h.Text(func(t *rx.Track) string { return selectedRectGetter(t).Note }),
		),
	)

	// Per-core stacked compute bar chart across all 18 Oryon cores (cpu0..cpu17)
	perCoreChart := charts.Bar(ctx, charts.BarOpts{
		Title: kit.Fn(func(t *rx.Track) string {
			wl := activeWorkload(t)
			return fmt.Sprintf("Per-Core Compute Share Across All 18 Oryon Cores (cpu0–cpu17 · %s)", wl.Label)
		}),
		Labels: func(*rx.Track) []kit.Text { return cpu18Labels },
		Series: func(t *rx.Track) []charts.Values {
			return activeWorkload(t).PerCPUData
		},
		Stacked:       true,
		ShowValues:    false,
		DataToggle:    true,
		Legend:        charts.LegendBottom,
		CategoryTitle: kit.Lit("Physical Oryon Core & Cluster (C0 Perf 3.61 GHz · C1/C2 Prime 4.45 GHz)"),
		ValueTitle:    kit.Lit("Share of Total 18-Core PMU Cycles (%)"),
		FormatValue:   func(v float64) string { return fmt.Sprintf("%.2f%%", v) },
	})

	return h.Section(
		h.ID("flamegraph"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("01 · REAL 18-CORE HARDWARE PMU FLAMEGRAPH & PER-CORE COMPUTE"),
						Title:        kit.Lit("Live-Sampled Qualcomm Oryon Silicon Flamegraph (425,305 PMU Samples)"),
						Lead:         kit.Lit("Captured directly from all 18 Oryon cores via 18 per-CPU perf_event_open(PERF_COUNT_HW_CPU_CYCLES) ring buffers (0 lost samples) and symbolized against all 1,437 machine-code labels in neon3d_m1_obj.hex. Click any bar to zoom in, toggle 720p vs Native 4K UHD, or inspect the cluster-sharded view."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node { return controls },
				func(_ context.Context) h.Node { return legendBar },
				func(_ context.Context) h.Node { return flameSVG },
				func(_ context.Context) h.Node { return inspector },
				func(_ context.Context) h.Node { return perCoreChart },
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Tone:  widgets.ToneInfo,
						Title: kit.Lit("Three Empirical Proofs Revealed by the 18-Core Oryon Flamegraph"),
						Text:  kit.Lit("(1) Exact Clock-Ratio Saturation: Prime cores average 6.21% cycles/core vs Perf's 5.12% (1.21x-1.23x), matching the exact 4.45 / 3.61 GHz frequency ratio while leaving 1 core free for Hyprland/OS (-j 17). (2) 4.7x Barrier Collapse at 4K: Sync/Ticket Barrier drops from 11.97% at 720p to 2.55% at Native 4K UHD (97.45% pure compute!). (3) Cluster-Sticky Spatial Locality: Switching to 'By Cluster' exposes Cluster 0 handling upper HDRI/ceiling bands while Clusters 1 & 2 absorb the shadow-heavy mid/lower bands — and P0 Jolt Physics + 24-Reg Lua JIT register just 0.006% of total silicon cycles."),
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Tone:  widgets.ToneSuccess,
						Title: kit.Lit("Flamegraph-Driven Optimization Pass (515 FPS 720p · 72 FPS Native 4K UHD · +9.1% 4K Speedup)"),
						Text:  kit.Lit("Directly acting on the top PMU bars above yielded 7 targeted silicon wins in +736 bytes (98,768 B ELF64, 0 undefined insns): (1) L2-hot 4.1 MiB FP16 depth pyramid (OFF_DEPTH_HALF, 0.20% cost) cut P9 GTAO 3.04x at 4K (8.79% -> 2.89% — 29.5x ROI!); (2) Fused Bloom Stage 0 even during motion blur / muzzle flash eliminated the 33.2 MiB 4K DRAM pass & barrier (Bloom 5.77% -> 3.07%, 1.88x); (3) Single-load 4x4 shadow block + min/max early-exit + inlined zero-BL penumbra cut sample_shadow_pcf 1.72x at 4K; (4) Linear VFADD depth stepping + running pointers cut P4 Raster 1.20x; (5) Zero-SP-shift STP/LDP Q + hoisted row ptrs accelerated P7 CAS; (6) Separable 2D 3x3 min/max + 4K LDNP Q cut P5 TAA ops 42%; (7) 3-channel interleaved FP16 ACES + hoisted light constants saturated all 4 Oryon FP16 pipes. Result: 720p Ultra 472 -> 496–515 FPS (1.93 ms peak), Native 4K UHD 62 -> 68–72 FPS (13.84 ms peak), winning 9/9 interleaved runs."),
					})
				},
			},
		}),
	)
}

func flameAxisLine(frac float64, label string) h.Node {
	x := flamePadX + frac*flameUsableW
	anchor := "middle"
	if frac <= 0.01 {
		anchor = "start"
	} else if frac >= 0.99 {
		anchor = "end"
	}
	return h.G(
		h.Line(
			h.Attr("x1", fmt.Sprintf("%.2f", x)),
			h.Attr("y1", "42"),
			h.Attr("x2", fmt.Sprintf("%.2f", x)),
			h.Attr("y2", "228"),
			h.Attr("stroke", "var(--fw-border)"),
			h.Attr("stroke-width", "1"),
			h.Attr("stroke-dasharray", "3 3"),
		),
		h.Elem("text",
			h.Attr("x", fmt.Sprintf("%.2f", x)),
			h.Attr("y", "246"),
			h.Attr("fill", "var(--fw-muted)"),
			h.Attr("font-size", "10.5"),
			h.Attr("font-family", "var(--fw-font-mono, monospace)"),
			h.Attr("text-anchor", anchor),
			h.T(label),
		),
	)
}

func formatIntCommas(n int) string {
	s := fmt.Sprintf("%d", n)
	if len(s) <= 3 {
		return s
	}
	var out []byte
	rem := len(s) % 3
	if rem > 0 {
		out = append(out, s[:rem]...)
	}
	for i := rem; i < len(s); i += 3 {
		if len(out) > 0 {
			out = append(out, ',')
		}
		out = append(out, s[i:i+3]...)
	}
	return string(out)
}
