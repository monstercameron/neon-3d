package ui

import (
	"context"
	"fmt"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

var (
	topoSwatchX925 = swatch("--n3d-core-big")
	topoSwatchA725 = swatch("--n3d-core-small")
	topoSwatchL3   = swatch("--n3d-mem-cache")
	topoSwatchFab  = swatch("--n3d-mem-fabric")
	topoSwatchDram = swatch("--n3d-mem-dram")
)

type topoCoreSpec struct {
	ID         string // e.g. "cpu15"
	CPUIndex   int
	Label      string // short text inside box
	SubLabel   string // e.g. "2M L2" or "256K L1d"
	Tier       string // "big" or "small" or "os"
	ClusterIdx int
	X, Y, W, H float64
	Clock      string
	Pipes      string
	Caches     string
	EngineRole string
	ActiveGeom bool
	ActiveP4   bool
	ActiveP720 bool
	ActiveP4K  bool
}

type topoClusterSpec struct {
	ID         string
	Name       string
	Badge      string
	X, Y, W, H float64
	SharedID   string
	SharedName string
	SharedSub  string
	SharedLat  string
	SharedNote string
	SharedY    float64
	SharedH    float64
}

type topoChipSpec struct {
	Key        string
	Title      string
	Lead       string
	Caption    string
	AriaLabel  string
	Clusters   []topoClusterSpec
	Cores      []topoCoreSpec
	FabricName string
	FabricSub  string
	FabricNote string
	DramName   string
	DramSub    string
	DramNote   string
	BigLegend  string
	SmLegend   string
	CacheLeg   string
	HopLookup  func(a, b topoCoreSpec) (label string, detail string, isCross bool)
}

type topoInspectorInfo struct {
	Path    string
	Title   string
	Metric1 string
	Metric2 string
	Metric3 string
	Note    string
}

type topoViewModel struct {
	Spec       topoChipSpec
	Mode       string // "inspect", "hop", "phase"
	Phase      string // "all", "geom", "p4", "post720", "post4k"
	SelectedID string
	HopSrcID   string
	HopDstID   string
	HasHop     bool
	HopSrcCore topoCoreSpec
	HopDstCore topoCoreSpec
	HopLabel   string
	HopDetail  string
	HopCross   bool
	Inspector  topoInspectorInfo
}

func buildN1XTopologySpec() topoChipSpec {
	// Two 10-core DSU clusters side-by-side inside 1160x436 viewBox:
	// Cluster 0 (left: x=24..552, 8 MiB L3) and Cluster 1 (right: x=608..1136, 16 MiB L3)
	// Each cluster has 2 rows of 5 cores: top row = 5x Cortex-X925 (2M L2), bottom row = 5x Cortex-A725 (512K L2),
	// sitting directly over the shared L3 cache bar!
	c0 := topoClusterSpec{
		ID: "cluster0", Name: "CLUSTER 0 · DSU-0 (10 CORES)", Badge: "8 MiB Shared L3 · 49.2 GB/s cap",
		X: 24, Y: 44, W: 528, H: 256,
		SharedID: "l3_c0", SharedName: "CLUSTER 0 SHARED L3 CACHE · 8 MiB",
		SharedSub:  "7.31 ns @ 8M -> spills past 8M (45 ns @ 16M A725)",
		SharedLat:  "7.3 ns L3 hit · 161 FPS 10T",
		SharedNote: "Measured 8 MiB shared L3 serving cpu0–cpu9 (5× A725 + 5× X925). Spills to DRAM earlier than Cluster 1 — our 4-tier scheduler places tid 5–9 (X925) and tid 15–19 (A725) here.",
		SharedY:    236, SharedH: 52,
	}
	c1 := topoClusterSpec{
		ID: "cluster1", Name: "CLUSTER 1 · DSU-1 (10 CORES · PRIMARY)", Badge: "16 MiB Shared L3 (2×!) · +18% FPS",
		X: 608, Y: 44, W: 528, H: 256,
		SharedID: "l3_c1", SharedName: "CLUSTER 1 SHARED L3 CACHE · 16 MiB (2× C0!)",
		SharedSub:  "7.22 ns @ 16M (26.1c!) · holds full 720p V-Buf + textures",
		SharedLat:  "7.2 ns @ 16M · 190 FPS 10T (+18%)",
		SharedNote: "Measured 16 MiB shared L3 (2× Cluster 0!) serving cpu10–cpu19. Pinning tid 0–4 (C1 X925) here keeps 100% of P1–P3 geometry, shadow maps, and hot textures resident in L3 with zero 220.1 ns fabric hops.",
		SharedY:    236, SharedH: 52,
	}

	var cores []topoCoreSpec
	// Cluster 0: X925 cpu5..9 (top row), A725 cpu0..4 (second row)
	for i := 0; i < 5; i++ {
		cpu := 5 + i
		tid := 5 + i
		cores = append(cores, topoCoreSpec{
			ID: fmt.Sprintf("cpu%d", cpu), CPUIndex: cpu,
			Label: fmt.Sprintf("X925 #%d", cpu), SubLabel: fmt.Sprintf("t%d · 2M L2", tid),
			Tier: "big", ClusterIdx: 0,
			X: 40 + float64(i)*100, Y: 82, W: 92, H: 66,
			Clock: "3.61–4.00 GHz", Pipes: "8 ALU · 6×128b SIMD · ~768 ROB",
			Caches:     "64K L1i + 64K L1d (1.19 ns, 64 B/c) + 2 MiB L2 (4.49 ns) + 8 MiB C0 L3",
			EngineRole: fmt.Sprintf("Worker tid %d (Tier 2): joins P4 TBDR Shading, 10× X925 Post-FX at 720p/1080p, and all-20-core 4K; skips C1-local P1–P3 to avoid 220.1 ns cross-DSU bounces.", tid),
			ActiveGeom: false, ActiveP4: true, ActiveP720: true, ActiveP4K: true,
		})
	}
	for i := 0; i < 5; i++ {
		cpu := i
		tid := 15 + i
		cores = append(cores, topoCoreSpec{
			ID: fmt.Sprintf("cpu%d", cpu), CPUIndex: cpu,
			Label: fmt.Sprintf("A725 #%d", cpu), SubLabel: fmt.Sprintf("t%d · 512K L2", tid),
			Tier: "small", ClusterIdx: 0,
			X: 40 + float64(i)*100, Y: 158, W: 92, H: 66,
			Clock: "2.80 GHz", Pipes: "4 ALU · 2×128b SIMD · ~224 ROB",
			Caches:     "64K L1i + 64K L1d (1.57 ns, 48 B/c) + 512 KiB L2 (3.52 ns) + 8 MiB C0 L3",
			EngineRole: fmt.Sprintf("Worker tid %d (Tier 4): joins P4 TBDR Shading & 4K Post-FX (4-tile 128B interleave); parks on <=128-tile 720p Post-FX and bows out on last 8 items (Anti-A725-Tail Guard).", tid),
			ActiveGeom: false, ActiveP4: true, ActiveP720: false, ActiveP4K: true,
		})
	}

	// Cluster 1: X925 cpu15..19 (top row), A725 cpu10..14 (second row)
	for i := 0; i < 5; i++ {
		cpu := 15 + i
		tid := i
		cores = append(cores, topoCoreSpec{
			ID: fmt.Sprintf("cpu%d", cpu), CPUIndex: cpu,
			Label: fmt.Sprintf("X925 #%d", cpu), SubLabel: fmt.Sprintf("t%d · 2M L2", tid),
			Tier: "big", ClusterIdx: 1,
			X: 624 + float64(i)*100, Y: 82, W: 92, H: 66,
			Clock: "3.61–4.00 GHz", Pipes: "8 ALU · 6×128b SIMD · ~768 ROB",
			Caches:     "64K L1i + 64K L1d (1.10 ns, 64 B/c) + 2 MiB L2 (4.49 ns) + 16 MiB C1 L3",
			EngineRole: fmt.Sprintf("Worker tid %d (Tier 1 · Primary): runs 100%% of 5-core P1–P3 geometry/binning/shadow inside C1's 16 MiB L3, plus P4 Shading & Post-FX (92.1%% active compute at 4K!).", tid),
			ActiveGeom: true, ActiveP4: true, ActiveP720: true, ActiveP4K: true,
		})
	}
	for i := 0; i < 5; i++ {
		cpu := 10 + i
		tid := 10 + i
		cores = append(cores, topoCoreSpec{
			ID: fmt.Sprintf("cpu%d", cpu), CPUIndex: cpu,
			Label: fmt.Sprintf("A725 #%d", cpu), SubLabel: fmt.Sprintf("t%d · 512K L2", tid),
			Tier: "small", ClusterIdx: 1,
			X: 624 + float64(i)*100, Y: 158, W: 92, H: 66,
			Clock: "2.80 GHz", Pipes: "4 ALU · 2×128b SIMD · ~224 ROB",
			Caches:     "64K L1i + 64K L1d (1.57 ns, 48 B/c) + 512 KiB L2 (3.52 ns) + 16 MiB C1 L3",
			EngineRole: fmt.Sprintf("Worker tid %d (Tier 3): shares C1's 16 MiB L3; joins P4 Shading & 4K Post-FX, parks during small 720p Post-FX passes, and bows out on final 8 tiles so X925 finishes the tail.", tid),
			ActiveGeom: false, ActiveP4: true, ActiveP720: false, ActiveP4K: true,
		})
	}

	return topoChipSpec{
		Key:        "n1x",
		Title:      "Explore NVIDIA RTX Spark N1X: 20 Cores, Asymmetric 8/16 MiB L3 & 220 ns Fabric",
		Lead:       "Click any core, L3 slab, fabric, or DRAM bus to inspect its measured specs — switch to 'Measure Core-to-Core Hop' to click any two of the 20 cores for exact silicon bounce latency, or toggle 'Engine Phase Overlay' to see our 4-Mode Heterogeneous DSU Scheduler light up.",
		Caption:    "NVIDIA RTX SPARK N1X DIE MAP · 51.5 MiB TOTAL CACHE (2.5M L1 + 25M L2 + 8M/16M L3) · CLICK ANY ELEMENT",
		AriaLabel:  "Interactive NVIDIA RTX Spark N1X 20-Core CPU, Cache, and Dual-Cluster Topology Graph",
		Clusters:   []topoClusterSpec{c0, c1},
		Cores:      cores,
		FabricName: "INTER-CLUSTER COHERENT FABRIC (DSU-0 <-> DSU-1)",
		FabricSub:  "Intra-C X925: 71.6 ns · Intra A<->X: 82.7 ns · Cross-Cluster C0<->C1: 220.1 ns (3.08× cliff!)",
		FabricNote: "100 cross-cluster core pairs measured 186–261 ns/hop (220.1 ns mean), 3.08× slower than intra-cluster X925 snoop (71.6 ns). Keeping P1–P3 inside C1 and using 4-tile (128 B) interleave avoids cross-DSU false sharing.",
		DramName:   "UNIFIED LPDDR5X MEMORY CONTROLLER (DUAL-CLUSTER)",
		DramSub:    "1-Cluster Cap: 49.2 GB/s · Dual-Cluster Peak: 91.7 GB/s Read · 131–145 ns DRAM Latency · 210.5 GB/s L1 DC ZVA",
		DramNote:   "Single cluster saturates at 49.2 GB/s; engaging both C0 and C1 unlocks 91.7 GB/s aggregate read bandwidth. STNP Q hits 51.9–66.8 GB/s DRAM store bandwidth per core.",
		BigLegend:  "Cortex-X925 (3.61–4.0 GHz · 6× SIMD · 2M L2)",
		SmLegend:   "Cortex-A725 (2.80 GHz · 2× SIMD · 512K L2)",
		CacheLeg:   "Asymmetric Shared L3 (8 MiB C0 vs 16 MiB C1)",
		HopLookup: func(a, b topoCoreSpec) (string, string, bool) {
			ns := n1xC2CMatrix[a.CPUIndex][b.CPUIndex]
			cross := a.ClusterIdx != b.ClusterIdx
			domain := "Intra-Cluster Same-DSU Snoop"
			if cross {
				domain = "Cross-Cluster C0<->C1 Coherent Fabric (3.08× Cliff)"
			} else if a.Tier == "big" && b.Tier == "big" {
				domain = fmt.Sprintf("Intra-Cluster %d X925 <-> X925 Fast Snoop", a.ClusterIdx)
			} else if a.Tier == "small" && b.Tier == "small" {
				domain = fmt.Sprintf("Intra-Cluster %d A725 <-> A725 Snoop", a.ClusterIdx)
			} else {
				domain = fmt.Sprintf("Intra-Cluster %d X925 <-> A725 Snoop", a.ClusterIdx)
			}
			return fmt.Sprintf("%.1f ns / hop", ns),
				fmt.Sprintf("%s -> %s: measured %.1f ns atomic cache-line bounce (%s).", a.Label, b.Label, ns, domain),
				cross
		},
	}
}

func buildOryonTopologySpec() topoChipSpec {
	// Three 6-core Oryon clusters side-by-side inside 1160x436 viewBox:
	// Cluster 0 (Perf: cpu0..5, x=24..376), Cluster 1 (Prime: cpu6..11, x=404..756), Cluster 2 (Prime: cpu12..17, x=784..1136)
	c0 := topoClusterSpec{
		ID: "ory_c0", Name: "CLUSTER 0 · 6× PERF (3.61 GHz)", Badge: "64K L1d · 8–12 MiB Shared L2",
		X: 24, Y: 44, W: 352, H: 256,
		SharedID: "ory_l2_c0", SharedName: "CLUSTER 0 SHARED L2 · 8–12 MiB",
		SharedSub:  "17.2c @ 128K · 29.0c @ 4M · 52.5c @ 8M",
		SharedLat:  "52.5c @ 8 MiB (larger L2!)",
		SharedNote: "Perf cluster trades a smaller 64 KiB L1d for a larger 8–12 MiB shared L2 (52.5c @ 8 MiB vs Prime's 303c cliff). 5 cores (cpu0–cpu4) run NEON-3D workers while cpu5 stays free for Hyprland/OS (-j 17).",
		SharedY:    236, SharedH: 52,
	}
	c1 := topoClusterSpec{
		ID: "ory_c1", Name: "CLUSTER 1 · 6× PRIME (4.45 GHz)", Badge: "256K L1d (4×!) · 4–6 MiB L2",
		X: 404, Y: 44, W: 352, H: 256,
		SharedID: "ory_l2_c1", SharedName: "CLUSTER 1 SHARED L2 · 4–6 MiB + SME",
		SharedSub:  "18.3c @ 1M · 30.2c @ 4M · 96 NEON FP32/c",
		SharedLat:  "3.26c @ 256K L1d · 30.2c @ 4M",
		SharedNote: "Primary 6-core Prime cluster: each core has 256 KiB L1d (4× Perf & 4× N1X!) hitting in 3.26 cycles — fitting our entire 256×256 Morton floor LUT + active 64×64 V-Buffer tile inside L1d! Shared SME unit intentionally skipped (6× slower than 6-core NEON).",
		SharedY:    236, SharedH: 52,
	}
	c2 := topoClusterSpec{
		ID: "ory_c2", Name: "CLUSTER 2 · 6× PRIME (4.45 GHz)", Badge: "256K L1d (4×!) · 4–6 MiB L2",
		X: 784, Y: 44, W: 352, H: 256,
		SharedID: "ory_l2_c2", SharedName: "CLUSTER 2 SHARED L2 · 4–6 MiB + SME",
		SharedSub:  "18.3c @ 1M · 30.2c @ 4M · 96 NEON FP32/c",
		SharedLat:  "3.26c @ 256K L1d · 36.8% PMU share",
		SharedNote: "Second 6-core Prime cluster mirroring Cluster 1 (36.8% of total 18-core PMU cycles vs Cluster 1's 37.3%). Absorbs shadow-heavy lower screen bands with cluster-sticky spatial locality.",
		SharedY:    236, SharedH: 52,
	}

	var cores []topoCoreSpec
	// Cluster 0: 6 Perf cores in 2x3 grid (cpu0..5, cpu5 = Hyprland/OS reserved under -j 17)
	for i := 0; i < 6; i++ {
		col, row := i%3, i/3
		tier := "small"
		role := fmt.Sprintf("Perf worker cpu%d (5.12%% avg PMU share): handles upper HDRI/ceiling bands with 8–12 MiB shared L2 & 1.0/c exact FDIV.4S.", i)
		sub := "64K L1d · 2× SIMD"
		active := true
		if i == 5 {
			tier = "os"
			sub = "Hyprland / OS"
			role = "Reserved for Linux Wayland / Hyprland compositor under -j 17 — eliminates OS preemption jitter on all 17 render workers!"
			active = false
		}
		cores = append(cores, topoCoreSpec{
			ID: fmt.Sprintf("ory_cpu%d", i), CPUIndex: i,
			Label: fmt.Sprintf("Perf #%d", i), SubLabel: sub,
			Tier: tier, ClusterIdx: 0,
			X: 40 + float64(col)*110, Y: 82 + float64(row)*76, W: 100, H: 66,
			Clock: "3.61 GHz", Pipes: "4 ALU (0.75c fold) · 2×128b SIMD · 1× MUL",
			Caches:     "64 KiB L1d (3.00–3.16c, 31.7 B/c) + 8–12 MiB Shared L2 (52.5c @ 8M)",
			EngineRole: role,
			ActiveGeom: active, ActiveP4: active, ActiveP720: active, ActiveP4K: active,
		})
	}
	// Cluster 1 (cpu6..11) and Cluster 2 (cpu12..17): 2x3 grids of Prime cores
	for cl := 1; cl <= 2; cl++ {
		baseX := 420.0
		if cl == 2 {
			baseX = 800.0
		}
		for i := 0; i < 6; i++ {
			cpu := cl*6 + i
			col, row := i%3, i/3
			cores = append(cores, topoCoreSpec{
				ID: fmt.Sprintf("ory_cpu%d", cpu), CPUIndex: cpu,
				Label: fmt.Sprintf("Prime #%d", cpu), SubLabel: "256K L1d · 4× SIMD",
				Tier: "big", ClusterIdx: cl,
				X: baseX + float64(col)*110, Y: 82 + float64(row)*76, W: 100, H: 66,
				Clock: "4.45 GHz", Pipes: "6 ALU (0.89c fold) · 4×128b SIMD · 2× MUL",
				Caches:     "256 KiB L1d (3.00–3.26c, 60.9 B/c!) + 4–6 MiB Cluster L2 (18.3–30.2c)",
				EngineRole: fmt.Sprintf("Prime worker cpu%d (Cluster %d · 6.21%% avg PMU share): 256 KiB L1d keeps entire 256×256 floor LUT + V-Buffer hot; 1.0/c IEEE FDIV.4S & 32 FP16/c.", cpu, cl),
				ActiveGeom: true, ActiveP4: true, ActiveP720: true, ActiveP4K: true,
			})
		}
	}

	return topoChipSpec{
		Key:        "oryon",
		Title:      "Explore Qualcomm Oryon 18-Core: 12 Prime (256K L1d) + 6 Perf & Cluster L2 Hierarchy",
		Lead:       "Click any Prime or Perf core, shared cluster L2, coherent interconnect, or DRAM controller to inspect hardware PMU measurements — switch to 'Compare Two Cores' to contrast intra-cluster vs cross-cluster snoop & asymmetry, or toggle 'Engine Phase Overlay' to inspect -j 17 worker residency.",
		Caption:    "QUALCOMM ORYON 18-CORE DIE MAP · 12 PRIME (256K L1d, 4.45 GHz) + 6 PERF (64K L1d, 3.61 GHz) · CLICK ANY ELEMENT",
		AriaLabel:  "Interactive Qualcomm Oryon 18-Core CPU, Cache, and 3-Cluster Topology Graph",
		Clusters:   []topoClusterSpec{c0, c1, c2},
		Cores:      cores,
		FabricName: "3-CLUSTER COHERENT INTERCONNECT & 64-BIT TICKET BARRIER",
		FabricSub:  "Identical 54 HWCAP EL0 ISA across all 18 cores · 18.3c uncontended LSE LDADDAL · 3.00c FEAT_LRCPC3 LDAPR",
		FabricNote: "Cluster-sticky tile scheduling keeps adjacent 64×64 screen bands inside the same 6-core L2 cluster. Packing (phase|total|epoch) into one 64-bit ST_EPOCH job word with CASAL work-stealing on ST_TICKET eliminated preemption deadlocks (0/93 stress hangs) and collapsed barrier wait to 2.55% at 4K!",
		DramName:   "SYSTEM CACHE & HIGH-BANDWIDTH LPDDR5X DRAM",
		DramSub:    "Prime L1d Load: 60.9 B/c · L2 DC ZVA: 216.5 GB/s (51.9 B/c) · DRAM DC ZVA: 156 GB/s · STNP Q: 93.8 GB/s",
		DramNote:   "DC ZVA zero-allocation line clears beat STP Q by 1.99×–2.84× in L2/DRAM, while STNP Q streaming stores preserve L2-hot textures during 4K Phase 7 framebuffer writes (+25% combined throughput).",
		BigLegend:  "Oryon Prime (4.45 GHz · 4× SIMD · 256K L1d)",
		SmLegend:   "Oryon Perf (3.61 GHz · 2× SIMD · 64K L1d)",
		CacheLeg:   "Cluster Shared L2 (8–12M C0 · 4–6M C1/C2)",
		HopLookup: func(a, b topoCoreSpec) (string, string, bool) {
			cross := a.ClusterIdx != b.ClusterIdx
			if !cross {
				return fmt.Sprintf("Same Cluster %d (Shared L2)", a.ClusterIdx),
					fmt.Sprintf("%s <-> %s share Cluster %d's L2 ring (18.3c L2 hit, 18.3c LSE LDADDAL; zero cross-cluster snoop hop).", a.Label, b.Label, a.ClusterIdx),
					false
			}
			ratio := "1.00× symmetric (Prime <-> Prime)"
			if a.Tier != b.Tier {
				ratio = "2.00× SIMD width / 1.23× clock asymmetry (Prime <-> Perf)"
			}
			return fmt.Sprintf("Cross-Cluster C%d <-> C%d", a.ClusterIdx, b.ClusterIdx),
				fmt.Sprintf("%s (C%d) <-> %s (C%d): traverses coherent inter-cluster fabric; %s — cluster-sticky tile scheduling minimizes cross-L2 bouncing.", a.Label, a.ClusterIdx, b.Label, b.ClusterIdx, ratio),
				true
		},
	}
}

// phaseColor is the colour of the cores that work in a phase: the phase's own, as
// in the flamegraph, or none for "all", where each core keeps its type's colour.
func phaseColor(phase string) string {
	switch phase {
	case "geom":
		return "var(--n3d-phase-geom)"
	case "p4":
		return "var(--n3d-phase-shading)"
	case "post720", "post4k":
		return "var(--n3d-phase-postfx)"
	}
	return ""
}

// phaseReadout counts the cores that work in a phase. A phase that uses every
// worker looks like the one before it, so the map says so in words.
func phaseReadout(spec topoChipSpec, phase string) string {
	names := map[string]string{"all": "All phases", "geom": "P1–P3 Geom", "p4": "P4 Shading", "post720": "Post-FX 720p", "post4k": "Post-FX 4K"}
	active := 0
	for _, c := range spec.Cores {
		if coreActiveInPhase(c, phase) {
			active++
		}
	}
	return fmt.Sprintf("%s: %d of %d cores active", names[phase], active, len(spec.Cores))
}

func coreActiveInPhase(c topoCoreSpec, phase string) bool {
	switch phase {
	case "geom":
		return c.ActiveGeom
	case "p4":
		return c.ActiveP4
	case "post720":
		return c.ActiveP720
	case "post4k":
		return c.ActiveP4K
	default:
		return c.Tier != "os"
	}
}

func resolveTopoInspector(vm *topoViewModel) topoInspectorInfo {
	spec := vm.Spec
	if vm.Mode == "hop" && vm.HasHop {
		hopKind := "INTRA-CLUSTER FAST SNOOP"
		if vm.HopCross {
			hopKind = "INTER-CLUSTER FABRIC HOP"
		}
		return topoInspectorInfo{
			Path:    fmt.Sprintf("HOP PATH: %s (Cluster %d) <-> %s (Cluster %d)", vm.HopSrcCore.Label, vm.HopSrcCore.ClusterIdx, vm.HopDstCore.Label, vm.HopDstCore.ClusterIdx),
			Title:   fmt.Sprintf("%s <-> %s", vm.HopSrcCore.Label, vm.HopDstCore.Label),
			Metric1: vm.HopLabel,
			Metric2: hopKind,
			Metric3: fmt.Sprintf("%s vs %s", vm.HopSrcCore.Clock, vm.HopDstCore.Clock),
			Note:    vm.HopDetail,
		}
	}
	if vm.Mode == "hop" {
		for _, c := range spec.Cores {
			if c.ID == vm.HopSrcID {
				return topoInspectorInfo{
					Path:    fmt.Sprintf("HOP SOURCE SELECTED: %s (Cluster %d) — CLICK ANY SECOND CORE TO MEASURE", c.Label, c.ClusterIdx),
					Title:   c.Label + " -> Select Destination Core",
					Metric1: c.Clock,
					Metric2: c.Pipes,
					Metric3: "Click a 2nd core on the die",
					Note:    "Select any other core in the same cluster or across clusters to draw the coherency arc and inspect exact hop latency.",
				}
			}
		}
	}

	// Check cores
	for _, c := range spec.Cores {
		if c.ID == vm.SelectedID {
			return topoInspectorInfo{
				Path:    fmt.Sprintf("SILICON: %s -> Cluster %d -> %s", strings.ToUpper(spec.Key), c.ClusterIdx, c.Label),
				Title:   fmt.Sprintf("%s (%s)", c.Label, c.SubLabel),
				Metric1: c.Clock,
				Metric2: c.Pipes,
				Metric3: c.Caches,
				Note:    c.EngineRole,
			}
		}
	}
	// Check clusters / shared caches
	for _, cl := range spec.Clusters {
		if cl.ID == vm.SelectedID || cl.SharedID == vm.SelectedID {
			return topoInspectorInfo{
				Path:    fmt.Sprintf("SILICON: %s -> %s", strings.ToUpper(spec.Key), cl.Name),
				Title:   cl.SharedName,
				Metric1: cl.Badge,
				Metric2: cl.SharedLat,
				Metric3: cl.SharedSub,
				Note:    cl.SharedNote,
			}
		}
	}
	if vm.SelectedID == "fabric" {
		return topoInspectorInfo{
			Path:    fmt.Sprintf("SILICON: %s -> COHERENT INTERCONNECT", strings.ToUpper(spec.Key)),
			Title:   spec.FabricName,
			Metric1: "Cache-Coherent Fabric",
			Metric2: spec.FabricSub,
			Metric3: "Click any core/cache to inspect",
			Note:    spec.FabricNote,
		}
	}
	if vm.SelectedID == "dram" {
		return topoInspectorInfo{
			Path:    fmt.Sprintf("SILICON: %s -> MEMORY SUBSYSTEM", strings.ToUpper(spec.Key)),
			Title:   spec.DramName,
			Metric1: "Unified Memory Bus",
			Metric2: spec.DramSub,
			Metric3: "Zero-malloc mmap slabs",
			Note:    spec.DramNote,
		}
	}
	// Default: first big core
	c := spec.Cores[0]
	return topoInspectorInfo{
		Path:    fmt.Sprintf("SILICON: %s -> Cluster %d -> %s", strings.ToUpper(spec.Key), c.ClusterIdx, c.Label),
		Title:   fmt.Sprintf("%s (%s)", c.Label, c.SubLabel),
		Metric1: c.Clock,
		Metric2: c.Pipes,
		Metric3: c.Caches,
		Note:    c.EngineRole,
	}
}

func renderInteractiveTopologySection(ctx context.Context, spec topoChipSpec, defaultSelectID, defaultHopA, defaultHopB string) h.Node {
	modeSig := rx.New("inspect")
	phaseSig := rx.New("all")
	selectedSig := rx.New(defaultSelectID)
	hopSrcSig := rx.New(defaultHopA)
	hopDstSig := rx.New(defaultHopB)

	buildVM := func(t *rx.Track) topoViewModel {
		vm := topoViewModel{
			Spec:       spec,
			Mode:       modeSig.Get(t),
			Phase:      phaseSig.Get(t),
			SelectedID: selectedSig.Get(t),
			HopSrcID:   hopSrcSig.Get(t),
			HopDstID:   hopDstSig.Get(t),
		}
		if vm.Mode == "hop" && vm.HopSrcID != "" && vm.HopDstID != "" && vm.HopSrcID != vm.HopDstID {
			var foundA, foundB bool
			for _, c := range spec.Cores {
				if c.ID == vm.HopSrcID {
					vm.HopSrcCore = c
					foundA = true
				}
				if c.ID == vm.HopDstID {
					vm.HopDstCore = c
					foundB = true
				}
			}
			if foundA && foundB {
				vm.HasHop = true
				vm.HopLabel, vm.HopDetail, vm.HopCross = spec.HopLookup(vm.HopSrcCore, vm.HopDstCore)
			}
		}
		vm.Inspector = resolveTopoInspector(&vm)
		return vm
	}

	viewModelList := func(t *rx.Track) []topoViewModel {
		return []topoViewModel{buildVM(t)}
	}
	inspectorGetter := func(t *rx.Track) topoInspectorInfo {
		return buildVM(t).Inspector
	}

	controls := h.Div(
		flameControlsStyle.Sheet(),
		kit.Segmented(ctx, kit.SegmentedOpts{
			Wrap: true, Joined: true,
			Common: kit.Common{ID: "topo-mode-" + spec.Key, Size: kit.SizeSm},
			Label:  kit.Lit("Topology Interaction Mode"),
			Value:  modeSig,
			Options: []kit.Option{
				{Value: "inspect", Label: kit.Lit("Inspect Core / Cache")},
				{Value: "hop", Label: kit.Lit("Measure Core-to-Core Hop")},
				{Value: "phase", Label: kit.Lit("NEON-3D Phase Overlay")},
			},
			OnChange: func(v string) {
				modeSig.Set(v)
				if v == "hop" && hopSrcSig.Get(nil) == "" {
					hopSrcSig.Set(defaultHopA)
					hopDstSig.Set(defaultHopB)
				}
			},
		}),
		kit.Segmented(ctx, kit.SegmentedOpts{
			Wrap: true, Joined: true,
			Common: kit.Common{ID: "topo-phase-" + spec.Key, Size: kit.SizeSm},
			Label:  kit.Lit("Active NEON-3D Phase Highlight"),
			Value:  phaseSig,
			Options: []kit.Option{
				{Value: "all", Label: kit.Lit("All Active")},
				{Value: "geom", Label: kit.Lit("P1–P3 Geom")},
				{Value: "p4", Label: kit.Lit("P4 Shading")},
				{Value: "post720", Label: kit.Lit("Post-FX 720p")},
				{Value: "post4k", Label: kit.Lit("Post-FX 4K")},
			},
			OnChange: func(v string) {
				phaseSig.Set(v)
				modeSig.Set("phase")
			},
		}),
	)

	legendBar := h.Div(
		flameLegendStyle.Sheet(),
		legendSwatch(&topoSwatchX925, spec.BigLegend),
		legendSwatch(&topoSwatchA725, spec.SmLegend),
		legendSwatch(&topoSwatchL3, spec.CacheLeg),
		legendSwatch(&topoSwatchFab, "Coherent Inter-Cluster Fabric"),
		legendSwatch(&topoSwatchDram, "Unified LPDDR5X DRAM"),
	)

	// Full <svg> inside h.ForValues guarantees proper SVG XML namespace on every reactive state change.
	topoSVG := frame(spec.AriaLabel,
		h.ForValues(viewModelList, func(_ context.Context, vm topoViewModel) h.Node {
			items := []h.Item{
				svgFullStyle.Sheet(),
				h.ViewBox("0 0 1160 444"),
				h.Attr("role", "img"),
				h.Attr("aria-label", vm.Spec.AriaLabel),
				h.Elem("text",
					h.Attr("x", "24"),
					h.Attr("y", "26"),
					h.Attr("fill", "var(--fw-muted)"),
					h.Attr("font-size", "11.5"),
					h.Attr("font-family", "var(--fw-font-code)"),
					h.T(vm.Spec.Caption),
				),
			}
			if vm.Mode == "phase" {
				items = append(items, h.Elem("text",
					h.Attr("x", "1136"),
					h.Attr("y", "26"),
					h.Attr("fill", "var(--fw-fg)"),
					h.Attr("font-size", "13"),
					h.Attr("font-weight", svgBold),
					h.Attr("font-family", "var(--fw-font-body)"),
					h.Attr("text-anchor", "end"),
					h.T(phaseReadout(vm.Spec, vm.Phase)),
				))
			}

			// 1. Cluster enclosures & shared L2/L3 cache slabs
			for _, cl := range vm.Spec.Clusters {
				clID := cl.ID
				shID := cl.SharedID
				clStroke := "var(--fw-border)"
				clStrokeW := "1.5"
				if vm.SelectedID == clID || vm.SelectedID == shID {
					clStroke = "var(--fw-fg)"
					clStrokeW = "2.5"
				}
				items = append(items, h.G(
					h.SVGRect(
						h.Attr("x", fmt.Sprintf("%.1f", cl.X)),
						h.Attr("y", fmt.Sprintf("%.1f", cl.Y)),
						h.Attr("width", fmt.Sprintf("%.1f", cl.W)),
						h.Attr("height", fmt.Sprintf("%.1f", cl.H)),
						h.Attr("rx", "10"),
						h.Attr("fill", "var(--fw-surface-elev)"),
						h.Attr("stroke", clStroke),
						h.Attr("stroke-width", clStrokeW),
					),
					h.Elem("text",
						h.Attr("x", fmt.Sprintf("%.1f", cl.X+14)),
						h.Attr("y", fmt.Sprintf("%.1f", cl.Y+22)),
						h.Attr("fill", "var(--fw-fg)"),
						h.Attr("font-size", "12"),
						h.Attr("font-weight", svgBold),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.T(cl.Name),
					),
					h.Elem("text",
						h.Attr("x", fmt.Sprintf("%.1f", cl.X+cl.W-14)),
						h.Attr("y", fmt.Sprintf("%.1f", cl.Y+22)),
						h.Attr("fill", "var(--fw-amber)"),
						h.Attr("font-size", "10.5"),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.Attr("text-anchor", "end"),
						h.T(cl.Badge),
					),
				))

				// Clickable Shared L2/L3 Slab inside cluster
				shStroke := "var(--n3d-mem-cache)"
				shStrokeW := "1.5"
				if vm.SelectedID == shID {
					shStroke = "var(--fw-fg)"
					shStrokeW = "2.5"
				}
				sharedIDCopy := shID
				items = append(items, h.G(
					clickableStyle.Sheet(),
					h.Click(func() {
						modeSig.Set("inspect")
						selectedSig.Set(sharedIDCopy)
					}),
					h.Elem("title", h.T(cl.SharedName+"\n"+cl.SharedSub+"\nClick to inspect cache hierarchy")),
					h.SVGRect(
						h.Attr("x", fmt.Sprintf("%.1f", cl.X+14)),
						h.Attr("y", fmt.Sprintf("%.1f", cl.SharedY)),
						h.Attr("width", fmt.Sprintf("%.1f", cl.W-28)),
						h.Attr("height", fmt.Sprintf("%.1f", cl.SharedH)),
						h.Attr("rx", "6"),
						h.Attr("fill", "var(--n3d-fill-amber)"),
						h.Attr("stroke", shStroke),
						h.Attr("stroke-width", shStrokeW),
					),
					h.Elem("text",
						flameLabelNoSelStyle.Sheet(),
						h.Attr("x", fmt.Sprintf("%.1f", cl.X+cl.W/2)),
						h.Attr("y", fmt.Sprintf("%.1f", cl.SharedY+22)),
						h.Attr("fill", "var(--fw-fg)"),
						h.Attr("font-size", "11.5"),
						h.Attr("font-weight", svgBold),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.Attr("text-anchor", "middle"),
						h.T(cl.SharedName),
					),
					h.Elem("text",
						flameLabelNoSelStyle.Sheet(),
						h.Attr("x", fmt.Sprintf("%.1f", cl.X+cl.W/2)),
						h.Attr("y", fmt.Sprintf("%.1f", cl.SharedY+40)),
						h.Attr("fill", "var(--fw-muted)"),
						h.Attr("font-size", "10"),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.Attr("text-anchor", "middle"),
						h.T(cl.SharedSub),
					),
				))

				// Vertical bus connector down to Coherent Fabric
				cx := cl.X + cl.W/2
				items = append(items, h.Line(
					h.Attr("x1", fmt.Sprintf("%.1f", cx)),
					h.Attr("y1", fmt.Sprintf("%.1f", cl.Y+cl.H)),
					h.Attr("x2", fmt.Sprintf("%.1f", cx)),
					h.Attr("y2", "324"),
					h.Attr("stroke", "var(--n3d-mem-cache)"),
					h.Attr("stroke-width", "2.5"),
					h.Attr("stroke-dasharray", "4 3"),
				))
			}

			// 2. Clickable Coherent Inter-Cluster Fabric bar
			fabStroke := "var(--n3d-mem-fabric)"
			fabStrokeW := "1.5"
			if vm.SelectedID == "fabric" {
				fabStroke = "var(--fw-fg)"
				fabStrokeW = "2.5"
			}
			items = append(items, h.G(
				clickableStyle.Sheet(),
				h.Click(func() {
					modeSig.Set("inspect")
					selectedSig.Set("fabric")
				}),
				h.Elem("title", h.T(vm.Spec.FabricName+"\n"+vm.Spec.FabricSub+"\nClick to inspect fabric")),
				h.SVGRect(
					h.Attr("x", "24"), h.Attr("y", "324"), h.Attr("width", "1112"), h.Attr("height", "44"), h.Attr("rx", "7"),
					h.Attr("fill", "var(--n3d-fill-rose)"), h.Attr("stroke", fabStroke), h.Attr("stroke-width", fabStrokeW),
				),
				h.Elem("text",
					flameLabelNoSelStyle.Sheet(),
					h.Attr("x", "580"), h.Attr("y", "343"), h.Attr("fill", "var(--fw-fg)"),
					h.Attr("font-size", "11.5"), h.Attr("font-weight", svgBold), h.Attr("text-anchor", "middle"),
					h.Attr("font-family", "var(--fw-font-body)"),
					h.T(vm.Spec.FabricName),
				),
				h.Elem("text",
					flameLabelNoSelStyle.Sheet(),
					h.Attr("x", "580"), h.Attr("y", "359"), h.Attr("fill", "var(--fw-muted)"),
					h.Attr("font-size", "10"), h.Attr("text-anchor", "middle"),
					h.Attr("font-family", "var(--fw-font-body)"),
					h.T(vm.Spec.FabricSub),
				),
			))

			// Connector down to Unified DRAM bar
			items = append(items, h.Line(
				h.Attr("x1", "580"), h.Attr("y1", "368"), h.Attr("x2", "580"), h.Attr("y2", "384"),
				h.Attr("stroke", "var(--n3d-mem-dram)"), h.Attr("stroke-width", "2.5"),
			))

			// 3. Clickable Unified DRAM Controller bar
			dramStroke := "var(--n3d-mem-dram)"
			dramStrokeW := "1.5"
			if vm.SelectedID == "dram" {
				dramStroke = "var(--fw-fg)"
				dramStrokeW = "2.5"
			}
			items = append(items, h.G(
				clickableStyle.Sheet(),
				h.Click(func() {
					modeSig.Set("inspect")
					selectedSig.Set("dram")
				}),
				h.Elem("title", h.T(vm.Spec.DramName+"\n"+vm.Spec.DramSub+"\nClick to inspect memory bandwidth")),
				h.SVGRect(
					h.Attr("x", "24"), h.Attr("y", "384"), h.Attr("width", "1112"), h.Attr("height", "46"), h.Attr("rx", "7"),
					h.Attr("fill", "var(--n3d-fill-violet)"), h.Attr("stroke", dramStroke), h.Attr("stroke-width", dramStrokeW),
				),
				h.Elem("text",
					flameLabelNoSelStyle.Sheet(),
					h.Attr("x", "580"), h.Attr("y", "403"), h.Attr("fill", "var(--fw-fg)"),
					h.Attr("font-size", "11.5"), h.Attr("font-weight", svgBold), h.Attr("text-anchor", "middle"),
					h.Attr("font-family", "var(--fw-font-body)"),
					h.T(vm.Spec.DramName),
				),
				h.Elem("text",
					flameLabelNoSelStyle.Sheet(),
					h.Attr("x", "580"), h.Attr("y", "420"), h.Attr("fill", "var(--fw-muted)"),
					h.Attr("font-size", "10"), h.Attr("text-anchor", "middle"),
					h.Attr("font-family", "var(--fw-font-body)"),
					h.T(vm.Spec.DramSub),
				),
			))

			// 4. Clickable Individual CPU Core Tiles
			for _, c := range vm.Spec.Cores {
				fill := "var(--n3d-core-big)"
				if c.Tier == "small" {
					fill = "var(--n3d-core-small)"
				} else if c.Tier == "os" {
					fill = "var(--n3d-core-os)"
				}
				if color := phaseColor(vm.Phase); vm.Mode == "phase" && color != "" && coreActiveInPhase(c, vm.Phase) {
					fill = color
				}

				opacity := "1"
				if vm.Mode == "phase" && !coreActiveInPhase(c, vm.Phase) {
					opacity = "0.24"
				} else if vm.Mode == "hop" && vm.HasHop && c.ID != vm.HopSrcID && c.ID != vm.HopDstID {
					opacity = "0.52"
				}

				stroke := "var(--fw-bg)"
				strokeW := "1.5"
				if (vm.Mode != "hop" && vm.SelectedID == c.ID) ||
					(vm.Mode == "hop" && (vm.HopSrcID == c.ID || vm.HopDstID == c.ID)) {
					stroke = "var(--fw-fg)"
					strokeW = "3"
				}

				coreID := c.ID
				items = append(items, h.G(
					clickableStyle.Sheet(),
					h.Attr("opacity", opacity),
					h.Attr("data-topo-core", coreID),
					h.Click(func() {
						if modeSig.Get(nil) == "hop" {
							src := hopSrcSig.Get(nil)
							dst := hopDstSig.Get(nil)
							if src == "" || (src != "" && dst != "") {
								hopSrcSig.Set(coreID)
								hopDstSig.Set("")
							} else if src != coreID {
								hopDstSig.Set(coreID)
							}
						} else {
							selectedSig.Set(coreID)
						}
					}),
					h.Elem("title", h.T(fmt.Sprintf("%s (%s)\n%s\n%s\nClick to inspect or measure hop", c.Label, c.Clock, c.Pipes, c.Caches))),
					h.SVGRect(
						h.Attr("x", fmt.Sprintf("%.1f", c.X)),
						h.Attr("y", fmt.Sprintf("%.1f", c.Y)),
						h.Attr("width", fmt.Sprintf("%.1f", c.W)),
						h.Attr("height", fmt.Sprintf("%.1f", c.H)),
						h.Attr("rx", "6"),
						h.Attr("fill", fill),
						h.Attr("stroke", stroke),
						h.Attr("stroke-width", strokeW),
					),
					h.Elem("text",
						flameLabelNoSelStyle.Sheet(),
						h.Attr("x", fmt.Sprintf("%.1f", c.X+c.W/2)),
						h.Attr("y", fmt.Sprintf("%.1f", c.Y+27)),
						h.Attr("fill", "var(--n3d-ink)"),
						h.Attr("font-size", "11.5"),
						h.Attr("font-weight", svgBold),
						h.Attr("text-anchor", "middle"),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.T(c.Label),
					),
					h.Elem("text",
						flameLabelNoSelStyle.Sheet(),
						h.Attr("x", fmt.Sprintf("%.1f", c.X+c.W/2)),
						h.Attr("y", fmt.Sprintf("%.1f", c.Y+48)),
						h.Attr("fill", "var(--n3d-ink)"),
						h.Attr("font-size", "9.5"),
						h.Attr("text-anchor", "middle"),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.T(c.SubLabel),
					),
				))
			}

			// 5. Interactive Core-to-Core Hop Latency Arc (when Mode == "hop" and 2 cores chosen)
			if vm.Mode == "hop" && vm.HasHop {
				x1 := vm.HopSrcCore.X + vm.HopSrcCore.W/2
				y1 := vm.HopSrcCore.Y + vm.HopSrcCore.H/2
				x2 := vm.HopDstCore.X + vm.HopDstCore.W/2
				y2 := vm.HopDstCore.Y + vm.HopDstCore.H/2
				mx := (x1 + x2) / 2
				cy := (y1+y2)/2 - 78.0
				if cy < 48 {
					cy = 48
				}
				arcColor := "var(--fw-emerald)"
				if vm.HopCross {
					arcColor = "var(--fw-rose)"
				}
				pathD := fmt.Sprintf("M %.1f %.1f Q %.1f %.1f %.1f %.1f", x1, y1, mx, cy, x2, y2)
				badgeY := (y1+y2)/4 + cy/2
				items = append(items, h.G(
					flameLabelNoSelStyle.Sheet(),
					h.Elem("path",
						h.Attr("d", pathD),
						h.Attr("fill", "none"),
						h.Attr("stroke", arcColor),
						h.Attr("stroke-width", "3.5"),
						h.Attr("stroke-dasharray", "6 4"),
					),
					h.Elem("circle", h.Attr("cx", fmt.Sprintf("%.1f", x1)), h.Attr("cy", fmt.Sprintf("%.1f", y1)), h.Attr("r", "6"), h.Attr("fill", "var(--fw-yellow)"), h.Attr("stroke", "var(--fw-yellow-ink)"), h.Attr("stroke-width", "1.5")),
					h.Elem("circle", h.Attr("cx", fmt.Sprintf("%.1f", x2)), h.Attr("cy", fmt.Sprintf("%.1f", y2)), h.Attr("r", "6"), h.Attr("fill", "var(--fw-yellow)"), h.Attr("stroke", "var(--fw-yellow-ink)"), h.Attr("stroke-width", "1.5")),
					h.SVGRect(
						h.Attr("x", fmt.Sprintf("%.1f", mx-76)),
						h.Attr("y", fmt.Sprintf("%.1f", badgeY-15)),
						h.Attr("width", "152"),
						h.Attr("height", "28"),
						h.Attr("rx", "14"),
						h.Attr("fill", arcColor),
						h.Attr("stroke", "var(--fw-bg)"),
						h.Attr("stroke-width", "2"),
					),
					h.Elem("text",
						h.Attr("x", fmt.Sprintf("%.1f", mx)),
						h.Attr("y", fmt.Sprintf("%.1f", badgeY+4)),
						h.Attr("fill", "var(--n3d-ink)"),
						h.Attr("font-size", "11.5"),
						h.Attr("font-weight", svgBold),
						h.Attr("text-anchor", "middle"),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.T(vm.HopLabel),
					),
				))
			}

			return h.Svg(items...)
		}),
	)

	inspector := h.Div(
		flameInspectorStyle.Sheet(),
		h.Div(
			flameBreadcrumbStyle.Sheet(),
			h.Text(func(t *rx.Track) string { return inspectorGetter(t).Path }),
		),
		h.Div(
			flameMetricsRowStyle.Sheet(),
			h.Strong(
				flameTitleStrongStyle.Sheet(),
				h.Text(func(t *rx.Track) string { return inspectorGetter(t).Title }),
			),
			h.Span(
				flamePctTotalStyle.Sheet(),
				h.Text(func(t *rx.Track) string { return inspectorGetter(t).Metric1 }),
			),
			h.Span(
				flamePctParentStyle.Sheet(),
				h.Text(func(t *rx.Track) string { return inspectorGetter(t).Metric2 }),
			),
			h.Span(
				flameSamplesStyle.Sheet(),
				h.Text(func(t *rx.Track) string { return inspectorGetter(t).Metric3 }),
			),
		),
		h.P(
			mutedNoteStyle.Sheet(),
			h.Text(func(t *rx.Track) string { return inspectorGetter(t).Note }),
		),
	)

	return h.Section(
		h.ID("topology-"+spec.Key),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit(spec.Title),
						Lead:         kit.Lit(spec.Lead),
						HeadingLevel: 2,
					})
				},
				func(_ context.Context) h.Node { return controls },
				func(_ context.Context) h.Node { return legendBar },
				func(_ context.Context) h.Node { return topoSVG },
				func(_ context.Context) h.Node { return inspector },
			},
		}),
	)
}

func buildM4TopologySpec() topoChipSpec {
	// Two asymmetric clusters inside 1160x436 viewBox:
	// Cluster 0 (left: x=24..544, 4x P-cores @ 4.413 GHz + 16 MiB Shared L2 + 1x Shared 512-bit SME2)
	// Cluster 1 (right: x=576..1136, 6x E-cores @ 2.730 GHz + 4 MiB Shared L2)
	c0 := topoClusterSpec{
		ID: "m4_p", Name: "PERFORMANCE CLUSTER · 4× P-CORE (4.413 GHz)", Badge: "16 MiB Shared L2 · 1× Shared 512b SME",
		X: 24, Y: 44, W: 520, H: 256,
		SharedID: "m4_l2_p", SharedName: "P-CLUSTER SHARED L2 · 16 MiB + SINGLE 512-BIT SME UNIT",
		SharedSub:  "4.87–6.72 ns L2 · 277.7 GB/s DC ZVA · 992 GFLOP/s FMOPA (14.2× cloth!)",
		SharedLat:  "4.87 ns L2 · 31.4 ns P↔P · 1× SME",
		SharedNote: "16 MiB shared L2 serving 4× 4.413 GHz P-cores (192K L1i + 128K L1d each, 1.30–1.44 ns hit). Holds the entire 720p/1080p V-Buffer, shadow map, and hot textures with 48 MiB L2 STLB reach (3,072 × 16 KiB pages). One shared 512-bit SME unit runs neural cloth 14.2× faster than NEON (serialized to 1 P-core at a time via CC_BUSY).",
		SharedY:    236, SharedH: 52,
	}
	c1 := topoClusterSpec{
		ID: "m4_e", Name: "EFFICIENCY CLUSTER · 6× E-CORE (2.730 GHz)", Badge: "4 MiB Shared L2 · 90.4 GB/s Read BW",
		X: 576, Y: 44, W: 560, H: 256,
		SharedID: "m4_l2_e", SharedName: "E-CLUSTER SHARED L2 · 4 MiB",
		SharedSub:  "5.82–6.80 ns L2 · 90.4 GB/s 6E DRAM read · 8.0× slower SME (P-only guard!)",
		SharedLat:  "5.82 ns L2 · 267 ns DRAM (3.2× P)",
		SharedNote: "6× 2.730 GHz E-cores (128K L1i + 64K L1d, 1.13 ns hit) sharing a 4 MiB L2. Delivers 90.4 GB/s aggregate DRAM read bandwidth (helping push 10-core total to 104.8 GB/s), but suffers 267–289 ns DRAM pointer-chase latency and 269.1 ns P↔E coherency hops — so M4's scheduler isolates its queue 128 B apart (+0x80) and guards SME cloth to P-cores only.",
		SharedY:    236, SharedH: 52,
	}

	var cores []topoCoreSpec
	// 4 P-cores in a 2x2 grid inside left cluster (x=40..528)
	for i := 0; i < 4; i++ {
		col, row := i%2, i/2
		role := fmt.Sprintf("P-core worker tid %d (QOS_CLASS_USER_INTERACTIVE): runs 128B-isolated cl0 queue, 100%% of 512-bit SME neural cloth (14.2× vs NEON), 1.0/c IEEE FDIV.4S/8H, and 3.25c CASAL.", i)
		if i == 0 {
			role = "Main P-core thread tid 0 (QOS_CLASS_USER_INTERACTIVE): runs game logic, 24-reg MAP_JIT Lua JIT, Jolt Physics, dispatches cl0/cl1 queues, and participates directly in every parallel phase."
		}
		cores = append(cores, topoCoreSpec{
			ID: fmt.Sprintf("m4_p%d", i), CPUIndex: i,
			Label: fmt.Sprintf("P-Core #%d", i), SubLabel: fmt.Sprintf("t%d · 128K L1d · 4× SIMD", i),
			Tier: "big", ClusterIdx: 0,
			X: 48 + float64(col)*242, Y: 82 + float64(row)*76, W: 228, H: 66,
			Clock: "4.413 GHz", Pipes: "6 ALU · 4×128b SIMD · 4× FCVT · 2× UMOV",
			Caches:     "192K L1i + 128K L1d (1.30–1.44 ns, 128B line) + 16 MiB Shared L2 + 48 MiB STLB",
			EngineRole: role,
			ActiveGeom: true, ActiveP4: true, ActiveP720: true, ActiveP4K: true,
		})
	}
	// 6 E-cores in a 2x3 grid inside right cluster (x=592..1120)
	for i := 0; i < 6; i++ {
		col, row := i%3, i/3
		tid := 4 + i
		cores = append(cores, topoCoreSpec{
			ID: fmt.Sprintf("m4_e%d", i), CPUIndex: tid,
			Label: fmt.Sprintf("E-Core #%d", i), SubLabel: fmt.Sprintf("t%d · 64K L1d · 2–3× SIMD", tid),
			Tier: "small", ClusterIdx: 1,
			X: 594 + float64(col)*178, Y: 82 + float64(row)*76, W: 166, H: 66,
			Clock: "2.730 GHz", Pipes: "4 ALU · 2×128b SIMD · 40% P-core speed",
			Caches:     "128K L1i + 64K L1d (1.13 ns, 128B line) + 4 MiB Shared L2 (5.82 ns)",
			EngineRole: fmt.Sprintf("E-core worker tid %d (QOS_CLASS_USER_INITIATED): pulls 128B-isolated cl1 queue (+0x80, 40:24 weight split) for P4 shading & 4K post-FX; explicitly barred from SME neural cloth (8.0× slower on E-cores).", tid),
			ActiveGeom: false, ActiveP4: true, ActiveP720: false, ActiveP4K: true,
		})
	}

	return topoChipSpec{
		Key:        "m4",
		Title:      "Explore Apple M4 (10-Core): 4× P-Core (16M L2 + SME) + 6× E-Core & 269 ns P↔E Cliff",
		Lead:       "Click any P-core, E-core, shared L2, coherent fabric, or unified memory bus to inspect bare-silicon measurements — switch to 'Measure Core-to-Core Hop' to compare 31.4 ns P↔P against the 269.1 ns P↔E cliff (8.57×!), or toggle 'Engine Phase Overlay'.",
		Caption:    "APPLE M4 (T8132 · MAC16,10) DIE MAP · 4× P (4.41 GHz, 16M L2) + 6× E (2.73 GHz, 4M L2) + 512b SME · CLICK ANY ELEMENT",
		AriaLabel:  "Interactive Apple M4 10-Core CPU, Cache, SME, and Unified Memory Topology Graph",
		Clusters:   []topoClusterSpec{c0, c1},
		Cores:      cores,
		FabricName: "APPLE SILICON COHERENT FABRIC (P-CLUSTER <-> E-CLUSTER · 128 B LINES)",
		FabricSub:  "P↔P Bounce: 31.4 ns (2.3× faster than N1X!) · P↔E Bounce: 269.1 ns (8.57× cliff!) · CASAL: 3.25c · DMB ISH: 1.59c",
		FabricNote: "Measured 31.4 ns atomic ping-pong inside the 4-core P-cluster vs 269.1 ns across P↔E (8.57× cliff). Placing cl0 and cl1 queues 128 bytes apart (+0x00 and +0x80) eliminates false sharing across M4's 128 B cache lines.",
		DramName:   "UNIFIED LPDDR5X MEMORY FABRIC (16 GiB · 120 GB/s PEAK)",
		DramSub:    "1P Read: 69.2 GB/s · 6E Read: 90.4 GB/s · 10T Read: 104.8 GB/s · 1P DRAM Lat: 72–90 ns (2× lower than Oryon/N1X!) · 1P DC ZVA: 147 GB/s",
		DramNote:   "P-core DRAM latency (72.0–89.9 ns) is nearly 2× lower than Qualcomm Oryon (153 ns) and NVIDIA N1X (142 ns), and 16 KiB OS pages yield 48 MiB L2 STLB reach (6× N1X). E-cores see 267–289 ns DRAM latency.",
		BigLegend:  "Apple M4 P-Core (4.413 GHz · 4× SIMD · 128K L1d · 16M L2)",
		SmLegend:   "Apple M4 E-Core (2.730 GHz · 2× SIMD · 64K L1d · 4M L2)",
		CacheLeg:   "Cluster Shared L2 (16 MiB P + 512b SME · 4 MiB E)",
		HopLookup: func(a, b topoCoreSpec) (string, string, bool) {
			cross := a.ClusterIdx != b.ClusterIdx
			if cross {
				return "269.1 ns / hop (8.57×)",
					fmt.Sprintf("%s <-> %s: measured 269.1 ns cross-cluster P↔E atomic cache-line bounce (8.57× slower than P↔P).", a.Label, b.Label),
					true
			}
			if a.ClusterIdx == 0 {
				return "31.4 ns / hop (P↔P)",
					fmt.Sprintf("%s <-> %s: measured 31.4 ns intra-P-cluster bounce inside the 16 MiB shared L2 (2.3× faster than N1X X925).", a.Label, b.Label),
					false
			}
			return "252.2 ns / hop (E↔E BG)",
				fmt.Sprintf("%s <-> %s: measured 252.2 ns E↔E atomic bounce under PRIO_DARWIN_BG inside the 4 MiB E-cluster L2.", a.Label, b.Label),
				false
		},
	}
}

func n1xTopologySection(ctx context.Context) h.Node {
	return renderInteractiveTopologySection(ctx, buildN1XTopologySpec(), "cpu15", "cpu15", "cpu5")
}

func oryonTopologySection(ctx context.Context) h.Node {
	return renderInteractiveTopologySection(ctx, buildOryonTopologySpec(), "ory_cpu6", "ory_cpu6", "ory_cpu0")
}

func m4TopologySection(ctx context.Context) h.Node {
	return renderInteractiveTopologySection(ctx, buildM4TopologySpec(), "m4_p0", "m4_p0", "m4_e0")
}
