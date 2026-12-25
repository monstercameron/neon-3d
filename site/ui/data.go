package ui

import (
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

// PrecedenceRow captures one optimization milestone in causal dependency order
// (Tier T0 -> T4) with human-readable prerequisite and unlock names.
type PrecedenceRow struct {
	ID            string
	Tier          string
	Order         int
	Stage         string
	ShortLabel    string
	Metric        string
	Subsystem     string
	Prerequisites string
	Unlocks       string
	BeforeAfter   string
	Speedup       string
	BinaryKB      string
	Summary       string
	Col           int // 0..4 (T0..T4)
	Row           int // row inside column
}

type dagEdge struct {
	From string
	To   string
}

var precedenceRows = []PrecedenceRow{
	{
		ID:            "elf64",
		Tier:          "T0 · Foundation",
		Order:         1,
		Stage:         "Bare-Metal ELF64 Emitter",
		ShortLabel:    "Bare-Metal ELF64",
		Metric:        "614 B smoke ELF",
		Subsystem:     "Core / ISA",
		Prerequisites: "None (Root)",
		Unlocks:       "Ticket Barrier · 64x64 TBDR · ISA Matrix",
		BeforeAfter:   "0 -> 614 B Linux ELF64 (rebuilds byte for byte)",
		Speedup:       "Zero libc",
		BinaryKB:      "0.6 KiB",
		Summary:       "Direct AArch64 ELF64 emission via zerolang; 3 standalone leaf micro-kernels ship SMT-LIB2 VCs from zero prove (checked via zero verify-leaf + oracle tests, solver: none), full binary verified for zero undefined instructions.",
		Col:           0, Row: 1,
	},
	{
		ID:            "barrier",
		Tier:          "T0 · Foundation",
		Order:         2,
		Stage:         "18-Core Affinity & 64-Bit Job Word",
		ShortLabel:    "64-Bit Job Barrier",
		Metric:        "0/93 hangs · 11.6x",
		Subsystem:     "Concurrency",
		Prerequisites: "Bare-Metal ELF64",
		Unlocks:       "64x64 TBDR · SoA ECS Slab",
		BeforeAfter:   "7/43 preemption hangs -> 0/93 hangs",
		Speedup:       "11.6x scaling",
		BinaryKB:      "34.2 KiB",
		Summary:       "Packs phase (63..56), item count (55..32), and monotonic epoch/futex word (31..0) into one atomic 64-bit ST_EPOCH word, with CASAL work-stealing on ST_TICKET.",
		Col:           0, Row: 3,
	},
	{
		ID:            "tbdr",
		Tier:          "T1 · Silicon & TBDR",
		Order:         3,
		Stage:         "64x64 TBDR V-Buffer & Split Shadows",
		ShortLabel:    "64x64 TBDR V-Buffer",
		Metric:        "4.8x overdraw cut",
		Subsystem:     "Raster / TBDR",
		Prerequisites: "Bare-Metal ELF64 · 64-Bit Job Barrier",
		Unlocks:       "4-Wide SoA PBR · Studio Floor LUT · Col-Major Bones",
		BeforeAfter:   "Monolithic -> 32 KiB L1d-resident V-Buffer",
		Speedup:       "4.8x overdraw",
		BinaryKB:      "48.6 KiB",
		Summary:       "Decouples rasterization from PBR shading via 32 KiB 64x64 V-Buffer tiles, per-worker binlists, and 64-band branchless shadow maps.",
		Col:           1, Row: 1,
	},
	{
		ID:            "isa",
		Tier:          "T1 · Silicon & TBDR",
		Order:         4,
		Stage:         "Oryon ISA Matrix & FPCR.AH=1",
		ShortLabel:    "ISA Matrix + FPCR.AH",
		Metric:        "22.5-bit rcp · no SME",
		Subsystem:     "Core / ISA",
		Prerequisites: "Bare-Metal ELF64",
		Unlocks:       "4-Wide SoA PBR · 24-Reg Lua JIT · NEON Skinning",
		BeforeAfter:   "SME 6x slower -> 18-core NEON + FPCR.AH=1",
		Speedup:       "1.25x + 6x vs SME",
		BinaryKB:      "54.1 KiB",
		Summary:       "Dropped cluster-shared SME after proving 18-core NEON beat it by 6x; enabled FPCR.AH=1 RPRES for 22.5-bit FRECPE/FRSQRTE and branchless octant HDRI.",
		Col:           1, Row: 3,
	},
	{
		ID:            "pbr",
		Tier:          "T2 · Shading & Slabs",
		Order:         5,
		Stage:         "4-Wide SoA PBR + 16-Slot Tri-Cache",
		ShortLabel:    "4W SoA PBR + Cache",
		Metric:        "2.52x Ferrari",
		Subsystem:     "Shading / NEON",
		Prerequisites: "64x64 TBDR V-Buffer · ISA Matrix + FPCR.AH",
		Unlocks:       "8px Shade & 3-Barrier Fusion · Near-Plane Clip",
		BeforeAfter:   "Ferrari 8.68 -> 3.45 ms (75.1% cache hit)",
		Speedup:       "2.52x Ferrari",
		BinaryKB:      "68.4 KiB",
		Summary:       "Unified 4-wide NEON SoA PBR shader with a 16-slot direct-mapped L1d triangle plane-equation cache (75.1% hit rate).",
		Col:           2, Row: 0,
	},
	{
		ID:            "floorlut",
		Tier:          "T2 · Shading & Slabs",
		Order:         6,
		Stage:         "Studio Floor 256 KiB LUT (Non-FPS Scenes)",
		ShortLabel:    "Studio Floor LUT",
		Metric:        "1.71x studio floor",
		Subsystem:     "Caching",
		Prerequisites: "64x64 TBDR V-Buffer · ISA Matrix + FPCR.AH",
		Unlocks:       "8px Shade & 3-Barrier Fusion",
		BeforeAfter:   "Studio turntable floors -> 1 load on 88% quads",
		Speedup:       "1.71x studio floor",
		BinaryKB:      "71.0 KiB",
		Summary:       "Pre-bakes unshadowed studio floor PBR into a 256 KiB Morton LUT for turntable scenes (Ferrari, Soldier, Camaro). Not used in Shoothouse, which shades a textured concrete floor with full PBR.",
		Col:           2, Row: 1,
	},
	{
		ID:            "ecs",
		Tier:          "T2 · Shading & Slabs",
		Order:         7,
		Stage:         "SoA ECS + 64B Physics Body Slab",
		ShortLabel:    "SoA ECS + 64B Slab",
		Metric:        "Zero-copy AABBs",
		Subsystem:     "Physics / ECS",
		Prerequisites: "Bare-Metal ELF64 · 64-Bit Job Barrier",
		Unlocks:       "NEON Jolt Physics",
		BeforeAfter:   "AoS scatter -> 64B cache-line SoA slab",
		Speedup:       "Zero-copy layout",
		BinaryKB:      "76.8 KiB",
		Summary:       "Cache-line-aligned rigid-body slab with compact 16B broadphase AABBs shared directly between physics and renderer frustum culling.",
		Col:           2, Row: 2,
	},
	{
		ID:            "nlua",
		Tier:          "T2 · Shading & Slabs",
		Order:         8,
		Stage:         "NLUA v2 Optimizing Bytecode Compiler",
		ShortLabel:    "NLUA v2 Compiler",
		Metric:        "1.23x VM + FMA IR",
		Subsystem:     "Lua JIT",
		Prerequisites: "Bare-Metal ELF64",
		Unlocks:       "24-Reg Lua JIT",
		BeforeAfter:   "297 -> 166 ops on 640-particle benchmark",
		Speedup:       "1.23x VM + IR",
		BinaryKB:      "81.2 KiB",
		Summary:       "Folds constants, eliminates redundant temp MOVs, and emits fused FMADD/FMSUB/FORLOOP super-opcodes for straight-line JIT lowering.",
		Col:           2, Row: 3,
	},
	{
		ID:            "bones",
		Tier:          "T2 · Shading & Slabs",
		Order:         9,
		Stage:         "64B Column-Major Skeletal Bone Slab",
		ShortLabel:    "64B Col-Major Bones",
		Metric:        "1.35x skinning",
		Subsystem:     "Animation",
		Prerequisites: "Bare-Metal ELF64 · 64x64 TBDR V-Buffer",
		Unlocks:       "NEON Skinning",
		BeforeAfter:   "Row-major per-vert transpose -> 64B col-major",
		Speedup:       "1.35x skinning",
		BinaryKB:      "84.5 KiB",
		Summary:       "Pre-transposes 3x4 affine bones into 64B cache-line-aligned column-major blocks with 1-instruction EOR ping-pong buffers.",
		Col:           2, Row: 4,
	},
	{
		ID:            "fusion",
		Tier:          "T3 · Fusion & Carmack",
		Order:         10,
		Stage:         "8px Shading, 2.5D Z-Bands & 3-Barrier Fusion",
		ShortLabel:    "8px + 3-Barrier Post",
		Metric:        "322 -> 501 FPS",
		Subsystem:     "Caching",
		Prerequisites: "4W SoA PBR + Cache · Studio Floor LUT",
		Unlocks:       "Near-Plane Clip · 4x4 PCF + Warehouse IBL",
		BeforeAfter:   "720p Ultra 322 -> 501 FPS (removed 5 barriers)",
		Speedup:       "1.56x frame",
		BinaryKB:      "89.4 KiB",
		Summary:       "8-bit 2.5D depth-band tiled light culling, decoupled 8px shading, and fused Phase 5/7/9 post-processing cutting 5 worker barriers per frame.",
		Col:           3, Row: 0,
	},
	{
		ID:            "jolt",
		Tier:          "T3 · Fusion & Carmack",
		Order:         11,
		Stage:         "46x–71x NEON Jolt Physics & Shared Cull",
		ShortLabel:    "NEON Jolt Physics",
		Metric:        "46x chaos · 71x sleep",
		Subsystem:     "Physics / ECS",
		Prerequisites: "SoA ECS + 64B Slab · 64x64 TBDR V-Buffer",
		Unlocks:       "4x4 PCF + Warehouse IBL",
		BeforeAfter:   "Chaos 810.4 -> 17.63 us | Settled 365 -> 5.12 us",
		Speedup:       "46x–71x",
		BinaryKB:      "89.2 KiB",
		Summary:       "4-wide NEON sequential-impulse solver + velocity sleeping across 103 entities (76 dynamic), plus shared AABB frustum culling.",
		Col:           3, Row: 2,
	},
	{
		ID:            "luajit",
		Tier:          "T3 · Fusion & Carmack",
		Order:         12,
		Stage:         "24-Reg Zero-Spill AArch64 Lua JIT",
		ShortLabel:    "24-Reg Lua JIT",
		Metric:        "30.7x Lua (2.50 us)",
		Subsystem:     "Lua JIT",
		Prerequisites: "NLUA v2 Compiler · ISA Matrix + FPCR.AH",
		Unlocks:       "4x4 PCF + Warehouse IBL · Hybrid Audio",
		BeforeAfter:   "76.82 -> 2.50 us pure Lua (640p); 3.08 ns/p (6,400p)",
		Speedup:       "30.7x Lua",
		BinaryKB:      "93.5 KiB",
		Summary:       "1.1 KiB self-hosted AArch64 JIT pinning 24 live Lua locals in s8..s31 with zero stack spills and x24 pinned to the array base.",
		Col:           3, Row: 3,
	},
	{
		ID:            "skin",
		Tier:          "T3 · Fusion & Carmack",
		Order:         13,
		Stage:         "Fused 4-Wide NEON Skinning + 1-Bone Skip",
		ShortLabel:    "4W NEON Skinning",
		Metric:        "1.64x P1 skin",
		Subsystem:     "Animation",
		Prerequisites: "64B Col-Major Bones · ISA Matrix + FPCR.AH",
		Unlocks:       "4x4 PCF + Warehouse IBL",
		BeforeAfter:   "Soldier P1 1.64x faster (84.24 dB PSNR)",
		Speedup:       "1.64x P1 skin",
		BinaryKB:      "93.6 KiB",
		Summary:       "Fuses 4-wide NEON skinning with a 1-bone rigid skip (67% of pistol mesh) and 8-instruction NEON shadow transforms.",
		Col:           3, Row: 4,
	},
	{
		ID:            "clip",
		Tier:          "T4 · Release & Audio",
		Order:         14,
		Stage:         "3D Near-Plane Clip & 4x4 PCF + IBL",
		ShortLabel:    "Near-Clip + 4x4 PCF",
		Metric:        "AAA @ 462 FPS",
		Subsystem:     "Visuals",
		Prerequisites: "8px + 3-Barrier Post · NEON Jolt · Lua JIT · Skinning",
		Unlocks:       "PMU Flamegraph + Dual-Silicon",
		BeforeAfter:   "Exact z_near=0.08 clip + bilinear 4x4 PCF",
		Speedup:       "Zero artifacts",
		BinaryKB:      "95.7 KiB",
		Summary:       "Sutherland-Hodgman 3D near-plane clipping, endpoint-verified 4x4 bilinear NEON PCF shadows, and indoor warehouse IBL.",
		Col:           4, Row: 1,
	},
	{
		ID:            "pmu",
		Tier:          "T4 · Release & Audio",
		Order:         15,
		Stage:         "PMU Flamegraph Pass + Dual-Silicon Targets",
		ShortLabel:    "PMU Pass + N1X Target",
		Metric:        "506/68 Oryon · 362/62 N1X",
		Subsystem:     "Shading / NEON",
		Prerequisites: "Near-Clip + 4x4 PCF",
		Unlocks:       "Hybrid Audio + Lua 3D SFX",
		BeforeAfter:   "4K GTAO 3.04x faster; >60 FPS 4K on both CPUs",
		Speedup:       "3.04x 4K GTAO",
		BinaryKB:      "96.5 KiB",
		Summary:       "L2-hot FP16 half-res depth pyramid, always-fused Bloom0, same-texel shadow block, linear VFADD raster, and parameterized --target oryon|n1x emission.",
		Col:           4, Row: 2,
	},
	{
		ID:            "audio",
		Tier:          "T4 · Release & Audio",
		Order:         16,
		Stage:         "4.5 KiB Hybrid Audio + Lua 3D Shell Physics",
		ShortLabel:    "Hybrid Audio + 3D SFX",
		Metric:        "1.46 us / 512f (Win)",
		Subsystem:     "Audio / DSP",
		Prerequisites: "PMU Pass + N1X Target · 24-Reg Lua JIT",
		Unlocks:       "Current Release (101.4 KiB ELF64)",
		BeforeAfter:   "25 ElevenLabs WAVs + AESE/FCMLA fallback -> 7,306x RT",
		Speedup:       "7,306x RT DSP",
		BinaryKB:      "101.4 KiB",
		Summary:       "16-voice AArch64 mixer (LD2.8H, FMLA.8H, AESE+AESMC, FCMLA.4S, FRECPE.8H) + lock-free Lua audio.play_3d driving real 3D brass shell casing bounces. Live playback on Windows waveOut and, since the range rebuild, on Linux through the PulseAudio socket.",
		Col:           4, Row: 3,
	},
}

var precedenceEdges = []dagEdge{
	{From: "elf64", To: "barrier"},
	{From: "elf64", To: "tbdr"},
	{From: "elf64", To: "isa"},
	{From: "barrier", To: "tbdr"},
	{From: "barrier", To: "ecs"},
	{From: "tbdr", To: "pbr"},
	{From: "tbdr", To: "floorlut"},
	{From: "tbdr", To: "bones"},
	{From: "isa", To: "pbr"},
	{From: "isa", To: "floorlut"},
	{From: "isa", To: "luajit"},
	{From: "isa", To: "skin"},
	{From: "pbr", To: "fusion"},
	{From: "floorlut", To: "fusion"},
	{From: "ecs", To: "jolt"},
	{From: "nlua", To: "luajit"},
	{From: "bones", To: "skin"},
	{From: "fusion", To: "clip"},
	{From: "jolt", To: "clip"},
	{From: "luajit", To: "clip"},
	{From: "skin", To: "clip"},
	{From: "clip", To: "pmu"},
	{From: "pmu", To: "audio"},
	{From: "luajit", To: "audio"},
}

// Head-to-head evidence: ACTUAL .hex binary (SYM_AUDIO_MIX_BLOCK) vs same-algorithm Clang -O3 C
// (measured on Cortex-X925 via win32/bench_c_vs_asm.c and Oryon popcount via devlog.md §4).
var cVsAsmLabels = kit.Lits(
	"4-Voice Audio: Same-Algo C vs Idiomatic C (X925)",
	"4-Voice Audio: Real .hex vs Idiomatic C (X925)",
	"720p ACES: FP16 0-NR C vs FP32 C (X925)",
	"16 MiB Popcount: .hex vs <arm_neon.h> C (Oryon)",
)

var cVsAsmValues = []charts.Values{
	{
		Key:    "speedup",
		Name:   kit.Lit("Speedup vs Idiomatic Portable C (or vs Same-Algo C on Popcount)"),
		Slot:   1,
		Values: []float64{4.72, 4.58, 4.40, 1.00},
	},
}

type CCompareRow struct {
	ID        string
	Kernel    string
	CompilerC string
	BareMetal string
	Delta     string
	Why       string
}

var cCompareRows = []CCompareRow{
	{
		ID:        "audio-hex",
		Kernel:    "4-Voice Audio + 4-Tap Reverb (512f @ 48 kHz, X925)",
		CompilerC: "28.50 us idiomatic C · 6.04 us same-algo <arm_neon.h> C",
		BareMetal: "6.22 us (ACTUAL SYM_AUDIO_MIX_BLOCK from engine blob)",
		Delta:     "4.58x vs idiom. C · 0.97x tie vs same-algo C",
		Why:       "Proves the 4.6x win comes from knowing the chip (AESE+FCMLA+FP16); same-algo Clang -O3 C ties our .hex within 3%.",
	},
	{
		ID:        "popcount",
		Kernel:    "16 MiB NEON Popcount (devlog.md §4, Oryon)",
		CompilerC: "352 B · 112.6 GB/s (<arm_neon.h> GCC -O3)",
		BareMetal: "312 B · 112.9 GB/s (popcount_neon.hex)",
		Delta:     "1.00x tie (3.5x vs scalar C)",
		Why:       "Dead heat with C intrinsics on streaming SIMD; bare-metal emission saves 40 bytes of code footprint.",
	},
	{
		ID:        "aces-algo",
		Kernel:    "720p ACES Tonemap (921K px, X925, Clang -O3 C vs C)",
		CompilerC: "2,578 us idiomatic FP32 C (fdiv + sqrtf)",
		BareMetal: "586 us FP16 0-NR <arm_neon.h> C (no FPCR.AH!)",
		Delta:     "4.40x (algorithm/precision win in plain C)",
		Why:       "Gain comes from FP16 and skipping Newton-Raphson (FPCR.AH=1 does not change FRECPE/FRSQRTE on N1X).",
	},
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
		Name:   kit.Lit("Qualcomm Oryon 18-Core (Linux -j 17)"),
		Slot:   1,
		Values: []float64{1038, 506, 339, 249, 148, 68},
	},
	{
		Key:    "n1x",
		Name:   kit.Lit("NVIDIA RTX Spark N1X 20-Core (Win11 Pure-PE -j 20)"),
		Slot:   2,
		Values: []float64{912, 393, 273, 211, 140, 67},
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
		Caption: kit.Lit("7 · 85-degree lens, longer hall"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_7.jpg",
		Alt:     kit.Lit("Range with crimson, blue, linen, green and navy cloth banners hanging under the beams"),
		Caption: kit.Lit("8 · Seven cloth banners, moved by a neural solver on the CPU"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_progress_8.jpg",
		Alt:     kit.Lit("Range with teal shadows and haze, orange wood and lamps, deep blacks"),
		Caption: kit.Lit("9 · Current version: film grade, teal shadows against orange lamps"),
		Width:   1672,
		Height:  940,
	},
	{
		Src:     "images/range_grade.jpg",
		Alt:     kit.Lit("The same view of the range split in two: flat and grey on the left, teal and orange with deep blacks on the right"),
		Caption: kit.Lit("Without and with the film grade"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/bullet_marks.jpg",
		Alt:     kit.Lit("Close view of bullet craters in a concrete wall, splintered holes in planks and lead splashes on a red steel disc"),
		Caption: kit.Lit("Bullet marks with relief: concrete chips, wood splinters, lead splashes on steel"),
		Width:   1920,
		Height:  640,
	},
	{
		Src:     "images/bullet_impacts.jpg",
		Alt:     kit.Lit("Four bullet impacts: grey dust from concrete, splinters from wood, sparks from steel, orange shards from a cone"),
		Caption: kit.Lit("Each material throws off its own bits and has its own sound"),
		Width:   1920,
		Height:  640,
	},
	{
		Src:     "images/banners.jpg",
		Alt:     kit.Lit("Blue silk banner with a star and chevrons, linen target banner and wheel behind it"),
		Caption: kit.Lit("Silk and linen: folds, sheen and weave, stirred by the draught of the hall"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/banners_blast.jpg",
		Alt:     kit.Lit("Blue banner billowing up as gas bottles explode on the table below it"),
		Caption: kit.Lit("A gas bottle goes off under the silk"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/banners_holes.jpg",
		Alt:     kit.Lit("Linen banner with bullet holes, seen from close below"),
		Caption: kit.Lit("Every bullet leaves a hole and a punch in the cloth"),
		Width:   1920,
		Height:  1080,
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
		Thumb:   "images/shoothouse_hero_1280.webp",
		Alt:     kit.Lit("Shooting range seen from the firing line: pistol, two benches with bottles and cans, hanging targets, light shafts"),
		Caption: kit.Lit("Shooting Range (1920x1080 --fx-ultra) · Photoscanned PBR, 8K virtual texture, volumetric lamps, HDR probe & skeletal viewmodel"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/shoothouse_muzzle_flash.png",
		Thumb:   "images/shoothouse_muzzle_flash_1280.webp",
		Alt:     kit.Lit("Live dynamic HDR muzzle flash illuminating the Shoothouse bay with active Jolt rigid-body physics and Lua score HUD"),
		Caption: kit.Lit("HDR Muzzle Flash (1920x1080) · Different on every shot, lights benches and steel; the spent case is a physics body"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/shoothouse_360_interior.png",
		Thumb:   "images/shoothouse_360_interior_1280.webp",
		Alt:     kit.Lit("View back from the far end of the shooting range past the target backs and the wheel"),
		Caption: kit.Lit("The Far End of the Hall, Looking Back (1280x720) · Target backs, wheel and light shafts under every strip"),
		Width:   1280,
		Height:  720,
	},
	{
		Src:     "images/ferrari_458_ultra.png",
		Thumb:   "images/ferrari_458_ultra_1280.webp",
		Alt:     kit.Lit("Ferrari 458 Italia rendered on CPU with clearcoat PBR"),
		Caption: kit.Lit("Ferrari 458 Italia · 1920x1080 --fx-ultra (2.52x 4-wide SoA PBR)"),
		Width:   1920,
		Height:  1080,
	},
	{
		Src:     "images/soldier_skeletal_ultra.png",
		Thumb:   "images/soldier_skeletal_ultra_1280.webp",
		Alt:     kit.Lit("Rigged Vanguard Soldier with 4-wide NEON skeletal animation"),
		Caption: kit.Lit("Vanguard Soldier · 64B column-major bones (84.24 dB PSNR)"),
		Width:   1280,
		Height:  720,
	},
	{
		Src:     "images/camaro_fleet_10.png",
		Thumb:   "images/camaro_fleet_10_1280.webp",
		Alt:     kit.Lit("Fleet of ten Camaro 3D vehicles rendered simultaneously"),
		Caption: kit.Lit("10-Vehicle Camaro Fleet · Instanced 64x64 TBDR binning"),
		Width:   1280,
		Height:  720,
	},
}

var pipelineFlowSteps = []widgets.FlowStep{
	{Kind: widgets.FlowStart, Label: kit.Lit("P0 · Lua JIT + Jolt Physics + Skeletal Skin"), Detail: kit.Lit("5.1–17.6 us NEON Jolt solver + 24-reg Lua JIT + 64B col-major bones")},
	{Kind: widgets.FlowAction, Label: kit.Lit("P1–P2 · Vertex Xform, 3D Near-Clip & Tile Bin"), Detail: kit.Lit("Shared physics AABB frustum cull, z_near=0.08 clip, 64x64 tile bins")},
	{Kind: widgets.FlowAction, Label: kit.Lit("P3 · 64-Band Branchless Shadow Map"), Detail: kit.Lit("8-insn NEON shadow transform, 64 bands, dilated shadow occupancy mask")},
	{Kind: widgets.FlowCondition, Label: kit.Lit("P4 · 4-Wide SoA PBR + 16-Slot Tri-Cache"), Detail: kit.Lit("Cook-Torrance PBR, 4x4 PCF & tiled lights (studio scenes add 256K floor LUT)")},
	{Kind: widgets.FlowEnd, Label: kit.Lit("P5–P10 · 3-Barrier Fused TAA + GTAO + Bloom + CAS"), Detail: kit.Lit("Half-res FP16 GTAO, fused Bloom0, 4-load CAS, wl_shm / Win32 present")},
}
