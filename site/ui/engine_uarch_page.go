package ui

import (
	"context"
	"fmt"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/router"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// 18-Core Oryon 720p --fx-ultra (-j 17) PMU-Derived Phase Time Breakdown (sums to 2,120 us = 471 FPS PMU capture;
// Section 56 optimizations cut total frame time to 1,976 us / 506 FPS and P9 GTAO from 62.2 us -> ~37 us).
var phaseBudgetLabels = kit.Lits(
	"P4 · TBDR Shading (PBR+Lights+PCF)",
	"Sync · 64-Bit Ticket Barrier",
	"P7 · 8W FP16 Grade + CAS + Grain",
	"P4 · 4W NEON V-Buffer Raster",
	"P2 · Near-Clip + 64x64 Tile Bin",
	"P9 · Tiled GTAO (~37 us post-opt)",
	"P10 · 5-Stage Kawase HDR Bloom",
	"P3 · 64-Band Shadow Map",
	"P1 · Vertex + Skeletal Skinning",
	"P6 · 180-deg Motion Blur",
	"P5 · Vectorized TAA + Fused",
)

var phaseBudgetValues = []charts.Values{
	{
		Key:    "us",
		Name:   kit.Lit("PMU Cycle Share @ 720p --fx-ultra -j 17 (us of 2.12 ms capture)"),
		Slot:   1,
		Values: []float64{1260.3, 253.8, 174.7, 136.7, 62.9, 62.2, 58.1, 38.0, 35.4, 27.5, 10.4},
	},
}

// 217,720-Byte ELF64 Binary Anatomy (KiB per subsystem)
var binaryAnatomyLabels = kit.Lits(
	"P4 PBR + PCF + Tri-Cache",
	"P5-P10 TAA/GTAO/Bloom/CAS",
	"P1-P3 Vtx/Clip/Bin/Shadow",
	"Jolt Physics + SoA ECS",
	"NLUA VM + 24-Reg Lua JIT",
	"Wayland wl_shm + Input",
	"Skeletal Skinning + Bones",
	"16-Voice Hybrid Audio DSP",
	"18-Core Barrier + Threading",
	"ELF64 Header + OBJ/PPM/HUD",
	"Shooting Range Rebuild (VT, Volumetrics, Probe, FX, Lua/Physics)",
	"NeDO Cloth (Neural Solver, Mesh, Fabric Shading)",
	"Bullet Marks (Relief Decals)",
	"Temporal Upscaling + Level of Detail",
	"First Person: FP16, Blocks, Half Shading",
)

var binaryAnatomyValues = []charts.Values{
	{
		Key:    "kib",
		Name:   kit.Lit("Code Footprint Inside 212.6 KiB Binary (KiB)"),
		Slot:   3,
		Values: []float64{25.2, 13.8, 15.2, 11.4, 8.8, 6.2, 5.1, 5.1, 3.2, 3.9, 54.1, 20.5, 2.3, 6.8, 26.1},
	},
}

// Helper builders for crisp, theme-aware inline SVG infographics using --fw-* tokens.
func svgBox(x, y, w, hgt int, fill, stroke string, rxRad int) h.Node {
	return h.SVGRect(
		h.Attr("x", fmt.Sprintf("%d", x)),
		h.Attr("y", fmt.Sprintf("%d", y)),
		h.Attr("width", fmt.Sprintf("%d", w)),
		h.Attr("height", fmt.Sprintf("%d", hgt)),
		h.Attr("rx", fmt.Sprintf("%d", rxRad)),
		h.Attr("fill", fill),
		h.Attr("stroke", stroke),
		h.Attr("stroke-width", "1.5"),
	)
}

func svgTxt(x, y int, text, fill string, size int, weight, anchor string) h.Node {
	return h.Elem("text",
		h.Attr("x", fmt.Sprintf("%d", x)),
		h.Attr("y", fmt.Sprintf("%d", y)),
		h.Attr("fill", fill),
		h.Attr("font-size", fmt.Sprintf("%d", size)),
		h.Attr("font-weight", weight),
		h.Attr("font-family", "var(--fw-font-body)"),
		h.Attr("text-anchor", anchor),
		h.T(text),
	)
}

func svgMono(x, y int, text, fill string, size int, anchor string) h.Node {
	return h.Elem("text",
		h.Attr("x", fmt.Sprintf("%d", x)),
		h.Attr("y", fmt.Sprintf("%d", y)),
		h.Attr("fill", fill),
		h.Attr("font-size", fmt.Sprintf("%d", size)),
		h.Attr("font-family", "var(--fw-font-code)"),
		h.Attr("text-anchor", anchor),
		h.T(text),
	)
}

func svgArrow(x1, y1, x2, y2 int, stroke string) h.Node {
	return h.G(
		h.Line(
			h.Attr("x1", fmt.Sprintf("%d", x1)),
			h.Attr("y1", fmt.Sprintf("%d", y1)),
			h.Attr("x2", fmt.Sprintf("%d", x2)),
			h.Attr("y2", fmt.Sprintf("%d", y2)),
			h.Attr("stroke", stroke),
			h.Attr("stroke-width", "2"),
		),
		h.Polygon(
			h.Attr("points", fmt.Sprintf("%d,%d %d,%d %d,%d", x2, y2, x2-8, y2-4, x2-8, y2+4)),
			h.Attr("fill", stroke),
		),
	)
}

func svgDownArrow(x, y1, y2 int, stroke string) h.Node {
	return h.G(
		h.Line(
			h.Attr("x1", fmt.Sprintf("%d", x)),
			h.Attr("y1", fmt.Sprintf("%d", y1)),
			h.Attr("x2", fmt.Sprintf("%d", x)),
			h.Attr("y2", fmt.Sprintf("%d", y2)),
			h.Attr("stroke", stroke),
			h.Attr("stroke-width", "2"),
		),
		h.Polygon(
			h.Attr("points", fmt.Sprintf("%d,%d %d,%d %d,%d", x, y2, x-4, y2-8, x+4, y2-8)),
			h.Attr("fill", stroke),
		),
	)
}

// Infographic 1: 10-Phase 18-Core TBDR Engine Pipeline Schematic
func pipelineInfographicSVG() h.Node {
	return frame("NEON-3D 10-Phase 18-Core TBDR Engine Pipeline Infographic",
		h.Svg(
			svgFullStyle.Sheet(),
			h.ViewBox("0 0 1160 390"),
			h.Attr("role", "img"),
			h.Attr("aria-label", "NEON-3D 10-Phase 18-Core TBDR Engine Pipeline Infographic"),

			// Title bar
			svgMono(20, 26, "NEON-3D · 10-PHASE 18-CORE TILE-BASED DEFERRED PIPELINE (217,720 B ELF64 · ZERO GPU)", "var(--fw-muted)", 12, "start"),

			// Stage 1: P0 Simulation
			svgBox(20, 48, 200, 140, boxFill("--n3d-core-big-alt", "--fw-chart-fill-light"), "var(--n3d-core-big-alt)", 10),
			svgMono(34, 70, "PHASE 0 · SIMULATION", "var(--fw-fg)", 11, "start"),
			svgTxt(34, 92, "Lua JIT + Jolt + Skin", "var(--fw-fg)", 15, svgBold, "start"),
			svgTxt(34, 114, "• 24-Reg Lua JIT (2.5 us)", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(34, 132, "• 4W NEON Jolt (5.1-17.6 us)", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(34, 150, "• 64B Col-Major Bones", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(34, 168, "• 1-Bone Rigid Skip (67%)", "var(--fw-fg-soft)", 11, svgRegular, "start"),

			svgArrow(220, 118, 250, 118, "var(--n3d-core-big-alt)"),

			// Stage 2: P1-P2 Geometry & Binning
			svgBox(252, 48, 208, 140, boxFill("--n3d-phase-geom", "--fw-chart-fill-light"), "var(--n3d-phase-geom)", 10),
			svgMono(266, 70, "PHASE 1–2 · GEOMETRY", "var(--fw-fg)", 11, "start"),
			svgTxt(266, 92, "Cull, 3D Clip & Bin", "var(--fw-fg)", 15, svgBold, "start"),
			svgTxt(266, 114, "• Shared Phys AABB Cull", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(266, 132, "• 3D Near-Clip (z=0.08)", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(266, 150, "• Lock-Free 64x64 Bins", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(266, 168, "• 8-Insn NEON Shadow Xfm", "var(--fw-fg-soft)", 11, svgRegular, "start"),

			svgArrow(460, 118, 490, 118, "var(--n3d-phase-geom)"),

			// Stage 3: P3 Shadow Map
			svgBox(492, 48, 200, 140, boxFill("--n3d-phase-geom", "--fw-chart-fill-light"), "var(--n3d-phase-geom)", 10),
			svgMono(506, 70, "PHASE 3 · SHADOWS", "var(--fw-fg)", 11, "start"),
			svgTxt(506, 92, "64-Band Shadow Map", "var(--fw-fg)", 15, svgBold, "start"),
			svgTxt(506, 114, "• 64 Horizontal Bands", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(506, 132, "• Branchless Rasterizer", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(506, 150, "• 64x64 Dilated Mask", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(506, 168, "• Indoor Bay Frustum", "var(--fw-fg-soft)", 11, svgRegular, "start"),

			svgArrow(692, 118, 722, 118, "var(--n3d-phase-geom)"),

			// Stage 4: P4 Deferred Shading (Highlighted hot core)
			svgBox(724, 48, 212, 140, boxFill("--n3d-phase-shading", "--fw-chart-fill-light"), "var(--n3d-phase-shading)", 10),
			svgMono(738, 70, "PHASE 4 · 4-WIDE SHADE", "var(--fw-fg)", 11, "start"),
			svgTxt(738, 92, "SoA PBR + Tri-Cache", "var(--fw-fg)", 15, svgBold, "start"),
			svgTxt(738, 114, "• 16-Slot L1d Cache (75%)", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(738, 132, "• 256K Floor LUT (88%)", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(738, 150, "• 4x4 Sub-Texel NEON PCF", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(738, 168, "• 2.5D Z-Band Point Lights", "var(--fw-fg-soft)", 11, svgRegular, "start"),

			svgArrow(936, 118, 966, 118, "var(--n3d-phase-shading)"),

			// Stage 5: P5-P10 Post + Wayland Present
			svgBox(968, 48, 172, 140, boxFill("--n3d-phase-postfx", "--fw-chart-fill-light"), "var(--n3d-phase-postfx)", 10),
			svgMono(982, 70, "PHASE 5–10 · POST", "var(--fw-fg)", 11, "start"),
			svgTxt(982, 92, "3-Barrier FX + shm", "var(--fw-fg)", 14, svgBold, "start"),
			svgTxt(982, 114, "• TAA + 180° MBlur", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(982, 132, "• 2x2 GTAO + 5x Bloom", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(982, 150, "• 4-Load CAS + ACES", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgTxt(982, 168, "• Raw Wayland Socket", "var(--fw-fg-soft)", 11, svgRegular, "start"),

			// Downward dataflow connectors into shared cache-resident slabs
			svgDownArrow(120, 188, 232, "var(--fw-border-strong)"),
			svgDownArrow(356, 188, 232, "var(--fw-border-strong)"),
			svgDownArrow(592, 188, 232, "var(--fw-border-strong)"),
			svgDownArrow(830, 188, 232, "var(--fw-border-strong)"),
			svgDownArrow(1054, 188, 232, "var(--fw-border-strong)"),

			// Shared Zero-Copy Data Fabric Strip
			svgBox(20, 234, 1120, 134, "var(--fw-bg)", "var(--fw-border)", 10),
			svgMono(36, 258, "ZERO-COPY SHARED DATA FABRIC (FLAT MMAP · 64B CACHE-LINE ALIGNED · ZERO MALLOC / ZERO LIBC)", "var(--fw-muted)", 11, "start"),

			svgBox(36, 274, 200, 78, "var(--fw-surface-alt)", "var(--fw-border)", 6),
			svgTxt(48, 296, "SoA ECS + Bone Slabs", "var(--fw-fg)", 13, svgSemibold, "start"),
			svgMono(48, 315, "0x0DA00000 · 64B/joint", "var(--fw-muted)", 10, "start"),
			svgMono(48, 333, "16B AABBs (Phys <-> Gfx)", "var(--fw-muted)", 10, "start"),

			svgBox(254, 274, 206, 78, "var(--fw-surface-alt)", "var(--fw-border)", 6),
			svgTxt(266, 296, "64x64 TBDR Tile Bins", "var(--fw-fg)", 13, svgSemibold, "start"),
			svgMono(266, 315, "32 KiB V-Buf + Depth", "var(--fw-muted)", 10, "start"),
			svgMono(266, 333, "100% L1d-Hot per Core", "var(--fw-muted)", 10, "start"),

			svgBox(478, 274, 206, 78, "var(--fw-surface-alt)", "var(--fw-border)", 6),
			svgTxt(490, 296, "Shadow + Occupancy", "var(--fw-fg)", 13, svgSemibold, "start"),
			svgMono(490, 315, "1024x1024 Depth Map", "var(--fw-muted)", 10, "start"),
			svgMono(490, 333, "64x64 Bitmask (Studio 88%)", "var(--fw-muted)", 10, "start"),

			svgBox(702, 274, 214, 78, "var(--fw-surface-alt)", "var(--fw-border)", 6),
			svgTxt(714, 296, "Studio LUT + 16-Slot Cache", "var(--fw-fg)", 13, svgSemibold, "start"),
			svgMono(714, 315, "256K LUT (Studio Floors)", "var(--fw-muted)", 10, "start"),
			svgMono(714, 333, "Plane Eqns · 75.1% Hit", "var(--fw-muted)", 10, "start"),

			svgBox(934, 274, 190, 78, "var(--fw-surface-alt)", "var(--fw-border)", 6),
			svgTxt(946, 296, "FP16 HDR + wl_shm", "var(--fw-fg)", 13, svgSemibold, "start"),
			svgMono(946, 315, "STNP Q Streaming Writes", "var(--fw-muted)", 10, "start"),
			svgMono(946, 333, "Zero libwayland / X11", "var(--fw-muted)", 10, "start"),
		),
	)
}

// Infographic 2: 18-Core Cluster Scheduling & Single-Word 64-Bit Ticket Barrier
func barrierClusterInfographicSVG() h.Node {
	return frame("18-Core Qualcomm Oryon Cluster Pinning and Single-Word 64-Bit Ticket Barrier Infographic",
		h.Svg(
			svgFullStyle.Sheet(),
			h.ViewBox("0 0 1160 320"),
			h.Attr("role", "img"),
			h.Attr("aria-label", "18-Core Qualcomm Oryon Cluster Pinning and Single-Word 64-Bit Ticket Barrier Infographic"),

			svgMono(20, 26, "18-CORE CLUSTER TOPOLOGY & PREEMPTION-IMMUNE 64-BIT ATOMIC TICKET BARRIER (0/93 STRESS HANGS)", "var(--fw-muted)", 12, "start"),

			// Cluster 1
			svgBox(20, 48, 340, 112, "var(--fw-surface-elev)", "var(--fw-emerald)", 10),
			svgMono(36, 70, "CLUSTER 1 · MASK 0x0FC0", "var(--fw-emerald)", 11, "start"),
			svgTxt(36, 94, "6x Prime Cores (cpu6–11)", "var(--fw-fg)", 16, svgBold, "start"),
			svgTxt(36, 116, "4.45 GHz · 4x NEON · 256 KiB L1d · 96 FP32/c", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgMono(36, 138, "Pinned to Cluster (OS migrates idle sibling)", "var(--fw-muted)", 10, "start"),

			// Cluster 2
			svgBox(410, 48, 340, 112, "var(--fw-surface-elev)", "var(--fw-emerald)", 10),
			svgMono(426, 70, "CLUSTER 2 · MASK 0x3F000", "var(--fw-emerald)", 11, "start"),
			svgTxt(426, 94, "6x Prime Cores (cpu12–17)", "var(--fw-fg)", 16, svgBold, "start"),
			svgTxt(426, 116, "4.45 GHz · 4x NEON · 256 KiB L1d · 96 FP32/c", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgMono(426, 138, "12 Prime Cores = 192 FP32 FMA/cycle total", "var(--fw-muted)", 10, "start"),

			// Cluster 0
			svgBox(800, 48, 340, 112, "var(--fw-surface-elev)", "var(--fw-amber)", 10),
			svgMono(816, 70, "CLUSTER 0 · MASK 0x003F", "var(--fw-amber)", 11, "start"),
			svgTxt(816, 94, "6x Perf Cores (cpu0–5)", "var(--fw-fg)", 16, svgBold, "start"),
			svgTxt(816, 116, "3.61 GHz · 2x NEON · 64 KiB L1d · 0.63x Prime", "var(--fw-fg-soft)", 11, svgRegular, "start"),
			svgMono(816, 138, "Default -j 17 leaves 1 core free for Hyprland", "var(--fw-muted)", 10, "start"),

			svgDownArrow(190, 160, 198, "var(--fw-emerald)"),
			svgDownArrow(580, 160, 198, "var(--fw-emerald)"),
			svgDownArrow(970, 160, 198, "var(--fw-amber)"),

			// Single-Word 64-Bit Atomic Job Word (ST_EPOCH @ 0x200) — exact bit layout from emit_m1_hex.py:661,1824-1827!
			svgBox(20, 200, 740, 102, "var(--fw-bg)", "var(--fw-blue)", 10),
			svgMono(36, 222, "SINGLE ATOMIC 64-BIT JOB WORD (ST_EPOCH @ 0x200 · ONE 64B LINE · ZERO PHASE SKEW)", "var(--fw-blue)", 11, "start"),

			svgBox(36, 236, 156, 48, "var(--fw-surface-alt)", "var(--fw-blue)", 6),
			svgMono(114, 256, "BITS 63..56 (8b)", "var(--fw-blue)", 10, "middle"),
			svgTxt(114, 274, "Phase ID (1..13)", "var(--fw-fg)", 13, svgSemibold, "middle"),

			svgBox(200, 236, 236, 48, "var(--fw-surface-alt)", "var(--fw-emerald)", 6),
			svgMono(318, 256, "BITS 55..32 (24 bits)", "var(--fw-emerald)", 10, "middle"),
			svgTxt(318, 274, "Total Work Items", "var(--fw-fg)", 13, svgSemibold, "middle"),

			svgBox(444, 236, 300, 48, "var(--fw-surface-alt)", "var(--fw-signal)", 6),
			svgMono(594, 256, "BITS 31..0 (32b · futex word)", "var(--fw-signal)", 10, "middle"),
			svgTxt(594, 274, "Monotonic Phase Epoch", "var(--fw-fg)", 13, svgSemibold, "middle"),

			// Separate Cache-Line Work-Stealing & Completion Atomics
			svgBox(784, 200, 356, 102, "var(--fw-bg)", "var(--fw-border)", 10),
			svgMono(800, 222, "SEPARATE 64B LINES (NO FALSE SHARING)", "var(--fw-muted)", 11, "start"),
			svgTxt(800, 248, "ST_TICKET (0x240): CASAL work-stealing", "var(--fw-fg)", 12, svgSemibold, "start"),
			svgTxt(800, 268, "ST_ITEMS_DONE (0x700): LDADDAL count", "var(--fw-fg)", 12, svgSemibold, "start"),
			svgMono(800, 288, "ST_SLEEPERS (0x740): futex wait on idle", "var(--fw-muted)", 10, "start"),
		),
	)
}

// Infographic 3: AArch64 32-Register SIMD/GPR Partitioning Map (Lua JIT vs 4-Wide SoA PBR)
func registerPinningInfographicSVG() h.Node {
	return frame("AArch64 Register File Partitioning for Native 24-Reg Lua JIT and 4-Wide SoA PBR Shader",
		h.Svg(
			svgFullStyle.Sheet(),
			h.ViewBox("0 0 1160 280"),
			h.Attr("role", "img"),
			h.Attr("aria-label", "AArch64 Register File Partitioning for Native 24-Reg Lua JIT and 4-Wide SoA PBR Shader"),

			svgMono(20, 26, "AARCH64 32-REGISTER SIMD/FP PARTITIONING — ZERO SPILLS IN LUA JIT · EXPLICIT L1d STACK FRAME IN PBR", "var(--fw-muted)", 12, "start"),

			// Lane 1: Lua JIT
			svgTxt(20, 58, "1.1 KiB Self-Hosted Native AArch64 Lua JIT (30.7x vs VM · Zero Stack Spills for R[0..23])", "var(--fw-fg)", 14, svgBold, "start"),

			svgBox(20, 72, 220, 58, "var(--fw-surface-elev)", "var(--fw-amber)", 8),
			svgMono(130, 95, "s0 .. s7  (8 regs)", "var(--fw-amber)", 11, "middle"),
			svgTxt(130, 115, "Scratch / ABI Args", "var(--fw-fg)", 12, svgSemibold, "middle"),

			svgBox(252, 72, 650, 58, "var(--fw-surface-elev)", "var(--fw-emerald)", 8),
			svgMono(577, 95, "s8 .. s31  (24 LIVE FP LOCALS — ZERO STACK SPILLS)", "var(--fw-emerald)", 11, "middle"),
			svgTxt(577, 115, "Directly Mapped Lua Registers R[0..23] (pos/vel/life/dt/score)", "var(--fw-fg)", 12, svgSemibold, "middle"),

			svgBox(914, 72, 226, 58, "var(--fw-surface-elev)", "var(--fw-signal)", 8),
			svgMono(1027, 95, "x24 (Pinned GPR)", "var(--fw-signal)", 11, "middle"),
			svgTxt(1027, 115, "Particle Array Base Ptr", "var(--fw-fg)", 12, svgSemibold, "middle"),

			// Lane 2: 4-Wide SoA PBR Shader
			svgTxt(20, 168, "Phase 4 4-Wide SoA PBR Shader (Manual Register Partitioning + Fixed L1d Stack Frame for Masks/Intermediates)", "var(--fw-fg)", 14, svgBold, "start"),

			svgBox(20, 182, 260, 62, "var(--fw-surface-elev)", "var(--fw-blue)", 8),
			svgMono(150, 205, "v0 .. v7  (8 Q-regs)", "var(--fw-blue)", 11, "middle"),
			svgTxt(150, 225, "4-Pixel R / G / B / Z + UV", "var(--fw-fg)", 12, svgSemibold, "middle"),

			svgBox(292, 182, 280, 62, "var(--fw-surface-elev)", "var(--fw-emerald)", 8),
			svgMono(432, 205, "v8 .. v15 (8 Q-regs)", "var(--fw-emerald)", 11, "middle"),
			svgTxt(432, 225, "TBN Normals + View/Half Vecs", "var(--fw-fg)", 12, svgSemibold, "middle"),

			svgBox(584, 182, 280, 62, "var(--fw-surface-elev)", "var(--fw-amber)", 8),
			svgMono(724, 205, "v16 .. v23 (8 Q-regs)", "var(--fw-amber)", 11, "middle"),
			svgTxt(724, 225, "4x4 Sub-Texel PCF + IBL Octant", "var(--fw-fg)", 12, svgSemibold, "middle"),

			svgBox(876, 182, 264, 62, "var(--fw-surface-elev)", "var(--fw-signal)", 8),
			svgMono(1008, 205, "v24 .. v31 (8 Q-regs)", "var(--fw-signal)", 11, "middle"),
			svgTxt(1008, 225, "Plane Eqns + ACES / Pack Mask", "var(--fw-fg)", 12, svgSemibold, "middle"),
		),
	)
}

func engineArchPage(ctx context.Context, rc *router.Context) h.Node {
	body := widgets.Container(ctx, widgets.ContainerOpts{
		Tag: "main",
		Fit: widgets.FitWide,
		Body: func(ctx context.Context) h.Node {
			return widgets.Stack(ctx, widgets.StackOpts{
				Gap: widgets.GapNone,
				Items: []func(context.Context) h.Node{
					archHeaderSection,
					archStatStrip,
					archPipelineInfographicSection,
					archPhaseBudgetAndBinarySection,
					archClusterAndBarrierSection,
					archRegisterPinningSection,
					archDeepWalkthroughSection,
					archRangeSection,
				},
			})
		},
	})
	return pageShell(ctx, rc, "architecture", "NEON-3D Core Engine Microarchitecture Infographic · 212.6 KiB ELF64", body)
}

func archHeaderSection(ctx context.Context) h.Node {
	return h.Section(
		pageTopStyle.Sheet(),
		widgets.PageHeader(ctx, widgets.PageHeaderOpts{
			Title:        kit.Lit("Inside the 217,720-Byte Machine-Code Engine"),
			Lead:         kit.Lit("A visual walkthrough of how NEON-3D turns raw Linux syscalls (and a standalone 231.5 KiB pure-.hex PE32+ Win32 runtime on Windows 11 ARM64), 18 Qualcomm Oryon / 20 NVIDIA N1X cores, cache-line-aligned data slabs, a 4.5 KiB hybrid audio mixer, and a self-hosted 1.1 KiB AArch64 Lua JIT — rebuilding byte for byte from source via vercel-labs/zerolang — into CPU rendering with zero GPU and zero C/Clang/libc on both OSes: on the rebuilt, far heavier shooting range, Oryon takes 4.15 ms at 720p and 32.05 ms at 4K (17 threads), while N1X Wave 13 takes 7.85 ms (127 FPS) at 720p, 9.58 ms (104 FPS still / 9.31 ms 107 FPS slow turn) at 1080p, and 24.99 ms (40 FPS, 2.22× over baseline) at 4K UHD (20 threads)."),
			HeadingLevel: 1,
			Actions: []widgets.Action{
				{ID: "to-uarch", Label: kit.Lit("Explore Oryon CPU uArch"), Href: "/uarch", Variant: kit.Primary},
				{ID: "to-n1x", Label: kit.Lit("Explore N1X CPU uArch"), Href: "/n1x", Variant: kit.Outline},
				{ID: "to-home", Label: kit.Lit("Back to Thesis & Precedence"), Href: "/", Variant: kit.Outline},
				{ID: "arch-zerolang", Label: kit.Lit("zerolang ↗"), Href: "https://github.com/vercel-labs/zerolang", Variant: kit.Outline},
			},
		}),
		tileField(8),
	)
}

func archStatStrip(ctx context.Context) h.Node {
	return statStrip(ctx, "Core engine architecture invariants", []widgets.StatItem{
		{Kind: kit.Lit("Footprint"), Label: kit.Lit("Complete Static ELF64"), Value: kit.Lit("217,720"), Unit: kit.Lit("bytes"), Note: kit.Lit("212.6 KiB Oryon ELF64 · 218,936 B N1X hex · 231.5 KiB Win64 PE")},
		{Kind: kit.Lit("Pipeline"), Label: kit.Lit("Tile-Based Deferred (TBDR)"), Value: kit.Lit("64x64"), Unit: kit.Lit("px tiles"), Note: kit.Lit("32 KiB tile V-Buffer + Z · 100% L1d-resident per core")},
		{Kind: kit.Lit("Cache hit"), Label: kit.Lit("16-Slot L1d Triangle Cache"), Value: kit.Lit("75.1%"), Unit: kit.Lit("hit rate"), Note: kit.Lit("Caches plane eqns (Ax+By+C) · skips 40+ reloads/quad")},
		{Kind: kit.Lit("JIT core"), Label: kit.Lit("Embedded AArch64 Lua JIT"), Value: kit.Lit("1.1"), Unit: kit.Lit("KiB"), Note: kit.Lit("24 live FP regs (s8..s31) · 3.08 ns/particle · 100% exact")},
	})
}

func archPipelineInfographicSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("10-Phase Tile-Based Deferred Pipeline & Shared Data Fabric"),
						Lead:         kit.Lit("Every frame flows left-to-right across 10 deterministic phases backed by flat mmap slabs aligned to Oryon's 64-byte cache lines and 256 KiB Prime L1d. The rebuilt first-person range adds three more: world effects, the cloth mesh and, on request, upscaling (below)."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node { return pipelineInfographicSVG() },
				func(ctx context.Context) h.Node {
					return widgets.FlowSteps(ctx, widgets.FlowStepsOpts{
						Label: kit.Lit("Step-by-step frame walkthrough"),
						Steps: pipelineFlowSteps,
					})
				},
			},
		}),
	)
}

func archPhaseBudgetAndBinarySection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Per-Phase Frame Budget & 212.6 KiB Binary Anatomy"),
						Lead:         kit.Lit("Profiling every phase in microseconds (on the previous range scene) explains why our optimization precedence attacked Phase 4 shading first — while keeping the entire engine binary smaller than a single JPEG."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Stack(ctx, widgets.StackOpts{
						Grid:       true,
						Responsive: chartPair,
						Gap:        widgets.GapLG,
						Items: []func(context.Context) h.Node{
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:       kit.Lit("PMU Cycle Share per Phase (us @ 720p --fx-ultra, -j 17, 2.12 ms capture)"),
									Labels:      func(*rx.Track) []kit.Text { return phaseBudgetLabels },
									Series:      func(*rx.Track) []charts.Values { return phaseBudgetValues },
									Horizontal:  true,
									ShowValues:  true,
									DataToggle:  true,
									Legend:      charts.LegendNone,
									ValueTitle:  kit.Lit("Microseconds (us)"),
									FormatValue: func(v float64) string { return fmt.Sprintf("%.1f us", v) },
								})
							},
							func(ctx context.Context) h.Node {
								return charts.Bar(ctx, charts.BarOpts{
									Title:       kit.Lit("217,720-Byte ELF64 Code Footprint by Subsystem (KiB)"),
									Labels:      func(*rx.Track) []kit.Text { return binaryAnatomyLabels },
									Series:      func(*rx.Track) []charts.Values { return binaryAnatomyValues },
									Horizontal:  true,
									ShowValues:  true,
									DataToggle:  true,
									Legend:      charts.LegendNone,
									ValueTitle:  kit.Lit("Code Size (KiB)"),
									FormatValue: func(v float64) string { return fmt.Sprintf("%.1f KiB", v) },
								})
							},
						},
					})
				},
			},
		}),
	)
}

func archClusterAndBarrierSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Cluster-Aware Pinning & the Single-Word 64-Bit Ticket Barrier"),
						Lead:         kit.Lit("Instead of rigid core pinning or split epoch/count barriers that stall when Wayland preempts a worker, NEON-3D pins to 6-core clusters and packs epoch, phase, and item count into one atomic 64-bit word."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node { return barrierClusterInfographicSVG() },
			},
		}),
	)
}

func archRegisterPinningSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Manual AArch64 Register Partitioning Across Lua JIT and Phase 4 PBR"),
						Lead:         kit.Lit("The 1.1 KiB Lua JIT keeps 24 live locals in s8..s31 with zero stack spills. Phase 4 PBR partitions v0..v31 manually and stores masks and intermediates in an explicit L1d-hot stack frame."),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node { return registerPinningInfographicSVG() },
			},
		}),
	)
}

func archDeepWalkthroughSection(ctx context.Context) h.Node {
	return h.Section(
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("How Each Core Mechanism Achieves Hardware Peak"),
						Lead:         kit.Lit("Expand any architectural pillar to inspect the exact memory layout, bitmath, and syscall mechanics."),
						HeadingLevel: 2,
					})
				},
				func(ctx context.Context) h.Node {
					return widgets.Accordion(ctx, widgets.AccordionOpts{
						Multiple: true,
						Open:     []int{0, 1},
						Sections: []widgets.Section{
							{
								ID:    "arch-vbuf",
								Title: kit.Lit("1. 64x64 TBDR V-Buffer, 16-Slot L1d Tri-Cache & Studio Floor LUT"),
								Badge: kit.Lit("75.1% Hit · Studio Scenes"),
								Body: func(_ context.Context) h.Node {
									return prose("Rasterization writes compact (tri_id, depth) pairs into a 32 KiB 64x64 tile V-Buffer — zero wasted PBR work on occluded triangles. During Phase 4 shading, a 16-slot direct-mapped L1d triangle cache stores screen-space plane equations (Ax+By+C), hitting 75.1% on Ferrari. In turntable studio scenes (Ferrari, Soldier, Camaro where ST_FPS_ON=0), an L1d-resident 256 KiB Morton-encoded floor LUT replaces full PBR on 88% of unshadowed studio floor quads; the flagship Shoothouse scene (ST_FPS_ON=1) does not use this shortcut and shades its textured concrete warehouse floor with full PBR and tiled point lights.")
								},
							},
							{
								ID:    "arch-clip-pcf",
								Title: kit.Lit("2. 3D Sutherland-Hodgman Near-Plane Clipping & Endpoint-Verified 4x4 NEON PCF"),
								Badge: kit.Lit("Zero Skew · Smooth Penumbra"),
								Body: func(_ context.Context) h.Node {
									return prose("Triangles straddling z_near = 0.08 are clipped in 3D view space into 1 or 2 perspective-correct triangles via lock-free atomic scratch slots, preserving exact world position, normals, UVs, and motion vectors with zero overhead on the 99.95% unclipped fast path. For shadows, sample_shadow_pcf evaluates a 16-tap bilinear 4x4 NEON tent filter (wx=[1-fx,1,1,fx], wy=[1-fy,1,1,fy], /9) and checks both lane 0 and lane 3 endpoints so uniform lit/occluded quads broadcast for free while 100% of shadow penumbra edges get smooth per-pixel sub-texel filtering.")
								},
							},
							{
								ID:    "arch-phys-skin",
								Title: kit.Lit("3. Shared Gfx<->Physics AABBs, 46x–71x NEON Jolt & 64B Column-Major Skeletal Bones"),
								Badge: kit.Lit("5.1–17.6 us Physics · 1.64x Skin"),
								Body: func(_ context.Context) h.Node {
									return prose("Physics rigid bodies live in a 64B cache-line-aligned SoA slab with compact 16B broadphase AABBs read directly (zero-copy) by Phase 1 vertex frustum culling, cutting P1/P2 work by 1.32x. A 4-wide NEON sequential-impulse solver + velocity sleeping accelerates 103-entity (76 dynamic) simulation 46.0x (chaos: 810.4 -> 17.63 us) to 50x–71x (settled: 259–365 -> 5.12 us marginal). Skeletal animation transposes 3x4 affine bones into 64B column-major cache lines at 0x0DA00000, swaps cur/prev buffers via 1-insn EOR (zero copy), and hits a 1-bone pure-rigid fast path on 67% of the pistol mesh.")
								},
							},
							{
								ID:    "arch-jit-wayland",
								Title: kit.Lit("4. 1.1 KiB Self-Hosted AArch64 Lua JIT & Raw Wayland wl_shm Syscalls"),
								Badge: kit.Lit("Zero libc (Linux) · 3.08 ns/particle"),
								Body: func(_ context.Context) h.Node {
									return prose("At startup, the engine allocates an RWX page via raw mmap, compiles NLUA v2 bytecode directly into native AArch64 instructions mapping 24 live FP variables to s8..s31 and pinning the particle array pointer in x24, executes DC CVAU / IC IVAU / DSB ISH / ISB cache synchronization, and runs 640 particles + 32 calls in 2.50 us pure Lua (30.7x faster than the interpreter, 100% bit-exact; 3.08 ns/particle on 6,400-particle JIT stress). On Linux, display output speaks the Wayland wire protocol directly over AF_UNIX sockets (sendmsg SCM_RIGHTS + memfd_create wl_shm) — zero libwayland, zero SDL, zero X11, zero libc.")
								},
							},
						},
					})
				},
			},
		}),
	)
}
